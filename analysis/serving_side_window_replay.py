"""Replay a fixed serving-side policy at automatic rally starts.

Training and cutoffs use reviewed windows outside the current source.
Every valid automatic start participates in formation and full ball ranks.
Selective ball ranks use all player deferrals in the same video. The matched
subset is used only to report paired outcomes, never to choose features.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .interaction_labels import match_frames
from .serving_side_ball_peaks import features_from_peaks
from .serving_side_formation import features_from_players
from .serving_side_selective_metrics import evaluate
from .serving_side_tracking import confidence_calls, fit, recording_features, recover


@dataclass
class _Recording:
    key: str
    source: str
    starts: np.ndarray
    bounds: list[tuple[float, float]]
    features: np.ndarray
    calls: np.ndarray
    matched: np.ndarray


@dataclass
class _Replay:
    rows: list[dict]
    player: np.ndarray
    allowed: np.ndarray
    groups: np.ndarray
    labels: np.ndarray
    recordings: list[_Recording]
    truth: np.ndarray
    reference_serves: int
    candidates: int


def prepare_replay(rows, tasks, auto_dir, player, allowed, player_cuts):
    """Cache the fixed player decisions and the ordered one-second matches."""
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["sourceGroup"] for r in rows])
    allowed = np.asarray(allowed)
    if allowed.dtype != bool or allowed.shape != labels.shape or len(player) != len(rows):
        raise ValueError("Unaligned player training rows or permission mask")
    recordings = []
    truth = []
    anchors = detected = 0
    fits = {}
    for file in sorted(Path(auto_dir).glob("*.npz")):
        task = tasks[file.stem]
        source = task["group"]
        refs = task["rows"]
        if any(not 0 <= i < len(rows) or rows[i]["recordingIndex"] != file.stem
               or groups[i] != source for i, *_ in refs):
            raise ValueError("Recording and training fold do not match")
        if source not in fits:
            train = allowed & (groups != source)
            fits[source] = fit([player[train]], labels[train], groups[train])
        with np.load(file) as cache:
            times, left, right = cache["rows"].T
            bounds = list(zip(left, right))
            valid = {(lo, hi) for _, _, lo, hi in refs}
            if not set(bounds).issubset(valid) or int(cache["total"]) < len(times):
                raise ValueError("Automatic candidates disagree with the allowed intervals")
            raw = features_from_players(times, cache["ticks"], cache["raw"], bounds)
            detected += int(cache["total"])
        x = recording_features(raw)
        calls = confidence_calls(fits[source].near(x), player_cuts[source]["coverage"])
        pairs = match_frames([round(r[1] * 1000) for r in refs],
                             [round(t * 1000) for t in times], 1000)
        matched = []
        for i, j in pairs:
            if refs[i][2] <= times[j] < refs[i][3]:
                truth.append(refs[i][0])
                matched.append(j)
        anchors += len(refs)
        recordings.append(_Recording(file.stem, source, times, bounds, x, calls,
                                     np.asarray(matched, dtype=int)))
    if not truth or len(set(truth)) != len(truth):
        raise ValueError("Expected one-to-one matches for automatic replay")
    return _Replay(rows, player, allowed, groups, labels, recordings,
                   np.asarray(truth, dtype=int), anchors, detected)


def _load_peaks(path, rec, window):
    """A missing cached prediction is distinct from a detected missing ball."""
    with np.load(path) as cache:
        ticks, values = cache["ticks"], cache["peaks"]
    if (ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer)
            or len(np.unique(ticks)) != len(ticks) or values.shape != (len(ticks), 12, 3)):
        raise ValueError("Malformed automatic ball evidence")
    peaks = dict(zip(ticks, values, strict=True))
    lo, hi = window
    for center, (left, right) in zip(np.rint(rec.starts * 10).astype(int), rec.bounds, strict=True):
        for tick in range(center + lo, center + hi + 1):
            if (tick - 1) / 10 >= left and (tick + 1) / 10 < right and tick not in peaks:
                raise ValueError("Missing a legal ball prediction in the automatic replay window")
    return peaks


def replay_joint_scores(p, ball, peaks_dir, *, window, offset):
    """Yield per-video scores for all eligible starts before matching or recovery."""
    if len(ball) != len(p.rows):
        raise ValueError("Unaligned ball training rows")
    fits = {}
    for rec in p.recordings:
        if rec.source not in fits:
            train = p.allowed & (p.groups != rec.source)
            fits[rec.source] = fit([p.player[train], ball[train]], p.labels[train], p.groups[train])
        model = fits[rec.source]
        peaks = _load_peaks(Path(peaks_dir) / f"{rec.key}-ball.npz", rec, window)
        raw = features_from_peaks(rec.starts, peaks, bounds=rec.bounds, window=window, offset=offset)
        near = model.near(np.column_stack((rec.features, recording_features(raw))))
        yield rec, near, model, raw


def evaluate_replay(prepared, ball, combined_cuts, peaks_dir, *, window=(-15, 25),
                    offset=0, reference=None):
    """Score one window using its reviewed ball matrix and outer source cutoffs.

    Optional reference maps policy names to decisions aligned with all reviewed
    rows. Reviewed timing is compared only on the same one-to-one matches.
    """
    p = prepared
    predictions = {"players": [], "full": [], "selective": []}
    for rec, near, model, raw in replay_joint_scores(p, ball, peaks_dir, window=window, offset=offset):
        cutoff = combined_cuts[rec.source]["coverage"]
        both = confidence_calls(near, cutoff)
        selective = rec.calls.copy()
        review = rec.calls < 0
        if review.any():
            x = np.column_stack((rec.features[review], recording_features(raw[review])))
            selective[review] = confidence_calls(model.near(x), cutoff)
        predictions["players"].append(rec.calls[rec.matched])
        predictions["full"].append(recover(rec.calls, both)[rec.matched])
        predictions["selective"].append(selective[rec.matched])

    subset = [p.rows[i] for i in p.truth]
    decisions = {key: np.concatenate(parts) for key, parts in predictions.items()}
    report = dict(recordings=len(p.recordings), referenceServes=p.reference_serves,
                  candidates=p.candidates, validCandidates=sum(len(r.starts) for r in p.recordings),
                  matched=len(subset), toleranceSeconds=1)
    for key, calls in decisions.items():
        report[key] = evaluate(subset, calls)["pooled"]
    if reference is not None:
        report["reviewedTiming"] = {}
        report["changedDecisions"] = {}
        for key, values in reference.items():
            if key not in decisions or np.shape(values) != (len(p.rows),):
                raise ValueError("Unaligned reviewed decision reference")
            ref = np.asarray(values)[p.truth]
            report["reviewedTiming"][key] = evaluate(subset, ref)["pooled"]
            report["changedDecisions"][key] = int(np.count_nonzero(ref != decisions[key]))
    return report
