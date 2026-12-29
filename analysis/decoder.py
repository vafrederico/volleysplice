from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DecoderConfig
from .schema import Interval


@dataclass(frozen=True)
class DecodedInterval:
    start: float
    end: float
    confidence: float

    def to_dict(self) -> dict[str, float]:
        return {"start": self.start, "end": self.end, "confidence": self.confidence}


def smooth_probabilities(probabilities: np.ndarray, window_samples: int) -> np.ndarray:
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if len(probabilities) == 0 or window_samples <= 1:
        return probabilities.astype(np.float32, copy=True)
    window_samples = min(window_samples, len(probabilities))
    kernel = np.ones(window_samples, dtype=np.float32) / window_samples
    left_padding = window_samples // 2
    right_padding = window_samples - 1 - left_padding
    padded = np.pad(probabilities, (left_padding, right_padding), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def hysteresis_mask(
    probabilities: np.ndarray,
    enter_threshold: float,
    exit_threshold: float,
) -> np.ndarray:
    # Between thresholds, carry the most recent decisive sample forward.
    # Index zero represents the initial inactive state, including an empty grid.
    enter = probabilities >= enter_threshold
    decisive = enter | (probabilities < exit_threshold)
    latest = np.where(decisive, np.arange(1, len(probabilities) + 1), 0)
    np.maximum.accumulate(latest, out=latest)
    return np.concatenate(([False], enter))[latest]


def _runs(mask: np.ndarray, value: bool) -> list[tuple[int, int]]:
    # Each pair of transitions delimits a half-open run, including edge runs.
    matches = np.asarray(mask, dtype=bool) == value
    edges = np.flatnonzero(np.diff(matches, prepend=False, append=False)).tolist()
    return list(zip(edges[::2], edges[1::2]))


def clean_mask(
    mask: np.ndarray,
    *,
    min_live_samples: int,
    bridge_gap_samples: int,
    scores: np.ndarray | None = None,
    short_event_min_samples: int | None = None,
    short_event_threshold: float = 1.0,
) -> np.ndarray:
    result = mask.astype(bool, copy=True)
    if scores is not None and (scores.ndim != 1 or len(scores) != len(result)):
        raise ValueError("scores must be a one-dimensional array aligned with mask")
    if bridge_gap_samples > 0:
        for start, end in _runs(result, False):
            if start > 0 and end < len(result) and end - start <= bridge_gap_samples:
                result[start:end] = True
    if min_live_samples > 1:
        for start, end in _runs(result, True):
            if end - start < min_live_samples:
                keep_short = bool(
                    scores is not None
                    and end - start >= (short_event_min_samples or min_live_samples)
                    and float(np.max(scores[start:end])) >= short_event_threshold
                )
                if not keep_short:
                    result[start:end] = False
    return result


def decode_probabilities(
    times: np.ndarray,
    probabilities: np.ndarray,
    duration: float,
    config: DecoderConfig,
    analysis_fps: float,
) -> tuple[list[DecodedInterval], np.ndarray]:
    config.validate()
    if times.ndim != 1 or probabilities.ndim != 1 or len(times) != len(probabilities):
        raise ValueError("times and probabilities must be aligned one-dimensional arrays")
    if len(times) == 0:
        return [], probabilities.astype(np.float32, copy=True)
    smoothing_samples = max(1, round(config.smoothing_seconds * analysis_fps))
    smoothed = smooth_probabilities(probabilities, smoothing_samples)
    mask = hysteresis_mask(smoothed, config.enter_threshold, config.exit_threshold)
    mask = clean_mask(
        mask,
        min_live_samples=max(1, round(config.min_live_seconds * analysis_fps)),
        bridge_gap_samples=max(0, round(config.bridge_gap_seconds * analysis_fps)),
        scores=smoothed,
        short_event_min_samples=max(
            1, round(config.short_event_min_seconds * analysis_fps)
        ),
        short_event_threshold=config.short_event_threshold,
    )
    sample_width = 1.0 / analysis_fps
    intervals: list[DecodedInterval] = []
    for start_index, end_index in _runs(mask, True):
        start = max(0.0, float(times[start_index] - sample_width / 2))
        end = min(duration, float(times[end_index - 1] + sample_width / 2))
        if end <= start:
            continue
        confidence = float(np.mean(smoothed[start_index:end_index]))
        intervals.append(DecodedInterval(start=start, end=end, confidence=confidence))
    return intervals, smoothed


def decode_neural(timeline: np.ndarray, valid: np.ndarray, duration: float,
                  scores: np.ndarray, settings: dict) -> list[Interval]:
    """Apply the 4 Hz rally decoder and refine boundaries inside each valid segment."""
    config = DecoderConfig(smoothing_seconds=settings["smoothing"], enter_threshold=settings["enter"],
                           exit_threshold=settings["enter"]-0.1, min_live_seconds=settings["minimum"],
                           bridge_gap_seconds=0.5, short_event_min_seconds=0.25, short_event_threshold=0.9)
    result = []
    for left, right in _runs(valid, True):
        times = timeline[left:right]
        rows, _ = decode_probabilities(times, scores[left:right, 0], duration, config, 4.0)
        segment_start = max(0.0, float(times[0]) - 0.125)
        segment_end = min(duration, float(times[-1]) + 0.125)
        ordered = settings["boundary"] and np.all(times[1:] >= times[:-1])
        for row in rows:
            start, end = max(segment_start, row.start), min(segment_end, row.end)
            if settings["boundary"]:
                for channel, boundary in ((1, start), (2, end)):
                    # Bound each scan on sorted grids. Leave a margin so the
                    # original subtraction still decides exact 0.75 s ties.
                    lo = times.searchsorted(boundary - 1.) if ordered else 0
                    hi = times.searchsorted(boundary + 1., side="right") if ordered else len(times)
                    local = scores[left+lo:left+hi, channel]
                    indices = np.flatnonzero((np.abs(times[lo:hi]-boundary) <= 0.75) & (local >= 0.65))
                    if len(indices):
                        peak = lo + indices[int(np.argmax(local[indices]))]
                        value = float(times[peak])
                        if channel == 1:
                            start = value
                        else:
                            end = value
            if end > start:
                result.append(Interval(start, end))
    return result
