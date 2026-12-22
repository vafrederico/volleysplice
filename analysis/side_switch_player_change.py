"""Offline team changes from raw, unassigned player detections.

The contact tracker requires a known side schedule. This model runs *before*
roster assignment. Its inputs are rally intervals in seconds and the two raw
arrays from the contact detector. No player IDs, setup frames or score are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .contact_identity import _appearance, _unit
from .side_switch_full_union_ranker import fit_weighted_logistic
from .side_switch_full_video import monotonic_interval_match
from .side_switch_training_policy import validate_side_switch_fit_recordings
from .side_switch_v3 import V3Event
from .side_switch_v6 import V6Model

FEATURES = (
    "separation",
    "adjacentContrast",
    "weakerEndpoint",
    "weakestRally",
    "directionAgreement",
    "teamDistance",
    "playerMatchMargin",
    "weakerPlayerSupport",
)


@dataclass(frozen=True)
class TrainingGame:
    recording_index: str
    gaps: list[dict]
    markers: Sequence[float]


def _profiles(boxes, crops, times, rallies):
    """Compare people to an anonymous, evenly sampled gallery from this game."""
    x1, y1, x2, y2, confidence = np.moveaxis(boxes, -1, 0)
    valid = (
        (confidence > .28)
        & (y2 - y1 > 45)
        & (x2 - x1 > 10)
        & (np.abs((x1 + x2) / 2 - 480) < 415)
    )
    frames, slots = np.nonzero(valid)
    if not len(frames):
        return None

    # Feet and apparent height are complementary depth cues for end-line views.
    # A soft split tolerates a jump and players passing each other at the net.
    depth = (y2 - .36 * y1)[frames, slots]
    band = np.percentile(depth, [30, 70])
    near = np.clip(.5 + (depth - band.mean()) / max(38, np.ptp(band)), 0, 1)
    weights = near * confidence[frames, slots] ** 2

    people = _unit(_appearance(crops, valid)[frames, slots])
    indices = np.linspace(0, len(people) - 1, min(256, len(people))).astype(int)
    # Kernel averages preserve multiple distinct outfits on the same team.
    gallery = people[indices]
    sample_times = times[frames]
    profiles = np.zeros((len(rallies), len(gallery)))
    observed = np.zeros(len(rallies), dtype=bool)
    samples = []
    for i, (start, end) in enumerate(rallies):
        first = np.searchsorted(sample_times, start - 3)
        last = np.searchsorted(sample_times, end + 3, side="right")
        w = weights[first:last]
        samples.append(people[first:last][w > .12])
        if w.sum() >= .25:
            similarities = np.exp(8 * (people[first:last] @ gallery.T - 1))
            profiles[i] = w @ similarities / w.sum()
            observed[i] = True
    return _unit(profiles), observed, samples


def _best_matches(query, gallery):
    """Bound the temporary matrix even for unusually long plays."""
    return np.concatenate([
        np.max(query[i:i+128] @ gallery.T, axis=1)
        for i in range(0, len(query), 128)
    ])


def _player_support(samples, left, right):
    # Compare each endpoint person with two disjoint sets of *rallies*. Avoid
    # using the endpoint itself as a template for either team.
    x, y = samples[left[0]], samples[right[0]]
    a = np.concatenate([samples[i] for i in left[1:]])
    b = np.concatenate([samples[i] for i in right[1:]])
    if not all(map(len, (x, y, a, b))):
        return 0., 0.
    before = _best_matches(x, a) - _best_matches(x, b)
    after = _best_matches(y, b) - _best_matches(y, a)
    return (
        (before.mean() + after.mean()) / 2,
        min(np.mean(before > .02), np.mean(after > .02)),
    )


def _contrast(before, after, support):
    """Estimate the two teams without the rallies immediately beside the gap."""
    a, b = before[1:].mean(0), after[1:].mean(0)
    direction = a - b
    distance = direction @ direction
    noise = (
        np.square(before - a).sum(1).mean() + np.square(after - b).sum(1).mean()
    ) / 2
    scale = distance + noise + 1e-4
    midpoint = (a + b) / 2
    left = (before - midpoint) @ direction
    right = (midpoint - after) @ direction
    adjacent = before[0] - after[0]
    agreement = adjacent @ direction
    values = (
        distance / scale,
        agreement / scale,
        2 * min(left[0], right[0]) / scale,
        2 * min(left.min(), right.min()) / scale,
        agreement / np.sqrt((distance + 1e-5) * (adjacent @ adjacent + 1e-5)),
        np.sqrt(distance),
        *support,
    )
    return dict(zip(FEATURES, map(float, values), strict=True))


def _intervals(rows):
    values = np.asarray(rows, dtype=float)
    if values.shape == (0,):
        return np.empty((0, 2))
    if (values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all()
            or np.any(values[:, 0] < 0) or np.any(values[:, 0] >= values[:, 1])
            or np.any(values[1:, 0] < values[:-1, 1])):
        raise ValueError("Expected ordered, non-overlapping intervals in seconds")
    return values


def player_gaps(boxes, crops, rallies, *, ignored=(), sample_hz=10, use_hz=2) -> list[dict]:
    """Scoreable adjacent rally gaps. Input arrays start at t=0 on the same grid.

    Boxes have shape [time, slots, 5] with 960x540 xyxy and confidence.
    Crops are [time, slots, 32, 16, 3] uint8 BGR. Default consumption is 2 Hz.
    """
    rallies = _intervals(rallies)
    ignored = _intervals(ignored)
    if (boxes.ndim != 3 or boxes.shape[-1] != 5
            or crops.shape != (*boxes.shape[:2], 32, 16, 3) or crops.dtype != np.uint8):
        raise ValueError("Expected aligned raw person boxes and BGR crops")
    if (not isinstance(sample_hz, int) or not isinstance(use_hz, int)
            or use_hz <= 0 or sample_hz < use_hz or sample_hz % use_hz):
        raise ValueError("Requested rate must evenly divide input rate in Hz")
    if len(rallies) and rallies[-1, 1] > len(boxes) / sample_hz:
        raise ValueError("Rally outside detection timeline")
    if len(rallies) < 4:
        return []
    stride = sample_hz // use_hz
    ticks = np.arange(0, len(boxes), stride)
    times = ticks / sample_hz
    # Split even the local gallery at ignored cuts. Never infer a switch across
    # missing footage, or use an overlapping rally for either team's evidence.
    rows = []
    starts = np.r_[0., ignored[:, 1]]
    ends = np.r_[ignored[:, 0], len(boxes) / sample_hz]
    for start, end in zip(starts, ends, strict=True):
        indices = np.flatnonzero((rallies[:, 0] >= start) & (rallies[:, 1] <= end))
        if len(indices) < 4:
            continue
        selected = ticks[(times >= start) & (times < end)]
        segment = rallies[indices]
        result = _profiles(boxes[selected], crops[selected], selected / sample_hz, segment)
        if result is not None:
            rows.extend(_gaps(segment, int(indices[0]), *result))
    return rows


def _gaps(rallies, offset, profiles, usable, samples):
    rows = []
    for i in range(2, len(rallies) - 1):
        start, end = rallies[i - 1, 1], rallies[i, 0]
        if start >= end or not usable[i-1:i+1].all():
            continue
        left = np.arange(i - 1, max(-1, i - 5), -1)
        right = np.arange(i, min(len(rallies), i + 4))
        left, right = left[usable[left]], right[usable[right]]
        if len(left) < 2 or len(right) < 2:
            continue
        rows.append({
            "gapIndex": offset + i - 1,
            "gapStart": float(start),
            "gapEnd": float(end),
            "transitionTime": float((start + end) / 2),
            "features": _contrast(profiles[left], profiles[right], _player_support(samples, left, right)),
        })
    return rows


def fit_player_change(games: Sequence[TrainingGame]) -> V6Model:
    """Fit on reviewed, consented development games only."""
    validate_side_switch_fit_recordings([game.recording_index for game in games])
    events = []
    for game in games:
        match = monotonic_interval_match(
            game.gaps, [{"time": t} for t in game.markers], padding_seconds=4
        )
        positives = {pair.proposal_index for pair in match.pairs}
        for i, gap in enumerate(game.gaps):
            events.append(V3Event(
                str(gap["gapIndex"]), game.recording_index, "train", gap["gapIndex"],
                int(i in positives), gap,
            ))
    return fit_weighted_logistic(events, .05, FEATURES, class_balance_exponent=.5)


def predict_player_changes(model: V6Model, gaps: list[dict]) -> list[dict]:
    """Return change proposals. The anchor is the midpoint of the rally gap."""
    if model.feature_names != FEATURES:
        raise ValueError("Expected the player-change classifier")
    if not gaps:
        return []
    matrix = np.array([[row["features"][name] for name in FEATURES] for row in gaps])
    scores = model.predict_proba(matrix)
    return [
        dict(row, probability=float(score))
        for row, score in zip(gaps, scores, strict=True)
        if score >= model.threshold
    ]
