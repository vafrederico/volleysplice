"""Train a serving-side verifier without features derived from annotated identities.

All columns must be generated without serve-side labels. Use source-excluded
detectors wherever their training footage overlaps serving development data.
All new fits and recording ranks are independent of the baseline predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from . import serving_side_selective_metrics as metrics


def recording_features(block: np.ndarray) -> np.ndarray:
    """Absolute observations and within-video ranks over unlabeled candidates."""
    block = np.asarray(block, dtype=float)
    if block.ndim != 2 or not len(block) or not np.isfinite(block).all():
        raise ValueError("Expected finite observations from a single recording")
    relative = (rankdata(block, axis=0) - .5) / len(block) - .5
    return np.column_stack((block, relative))


@dataclass(frozen=True)
class Verifier:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float

    def near(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.weights) or not np.isfinite(x).all():
            raise ValueError("Invalid tracking features")
        return expit(np.clip((x - self.mean) / self.scale, -4, 4) @ self.weights + self.intercept)


def fit(blocks, labels, groups) -> Verifier:
    """L2 logistic model giving both detector families comparable feature energy."""
    y = np.asarray(labels)
    groups = np.asarray(groups)
    if (y.ndim != 1 or groups.shape != y.shape or set(y) != {0, 1}
            or not blocks or any(b.ndim != 2 or not b.shape[1] or len(b) != len(y) for b in blocks)):
        raise ValueError("Both serving directions and aligned feature matrices required")
    x = np.column_stack(blocks).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-7] = 1.
    norm = np.concatenate([np.full(b.shape[1], np.sqrt(len(blocks) * b.shape[1])) for b in blocks])
    z = np.clip((x - mu) / scale, -4, 4) / norm
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1 / np.sqrt(counts[ids])
    weight /= weight.sum()

    def loss(theta):
        a = z @ theta[:-1] + theta[-1]
        residual = (expit(a) - y) * weight
        penalty = .0003
        value = weight @ (np.logaddexp(0., a) - a * y) + penalty * (theta[:-1] @ theta[:-1]) / 2
        return value, np.r_[z.T @ residual + penalty * theta[:-1], residual.sum()]

    result = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return Verifier(mu, scale, result.x[:-1] / norm, float(result.x[-1]))


def _scores(near):
    return np.column_stack((near, np.ones_like(near)))


def _choose(rows, train, near):
    choice = metrics.select([rows[i] for i in train], {1: _scores(near[train])}, .98)
    # Exploratory alternative. Learn a common review budget from the other
    # sources' cross-fitted margins without looking at any held scores.
    confidence = np.maximum(near[train], 1 - near[train])
    return {"precision": (choice["farCutoff"], choice["nearCutoff"]),
            "coverage": float(np.quantile(confidence, .20)),
            "coverage85": float(np.quantile(confidence, .15)),
            "coverage90": float(np.quantile(confidence, .10))}


def crossfit(rows, blocks, fit_allowed):
    """Hold out each complete source for scoring and two at once for tuning.

    Inference-only records can receive outer predictions but contribute neither
    training examples nor inner threshold-selection examples.
    """
    allowed = np.asarray(fit_allowed)
    groups = np.array([r["sourceGroup"] for r in rows])
    y = np.array([r["label"] for r in rows])
    if (allowed.dtype != bool or allowed.shape != y.shape or set(y) != {0, 1}
            or any(len(b) != len(rows) for b in blocks)):
        raise ValueError("Need one training permission and feature row per labeled serve")
    sources = np.unique(groups)
    if len(sources) < 4:
        raise ValueError("At least four independent sources required")
    outputs = np.full(len(rows), np.nan)
    decisions = np.full(len(rows), -1, np.int8)
    inner = {s: np.full(len(rows), np.nan) for s in sources}
    cuts = {}
    for width in (1, 2):
        for excluded in combinations(sources, width):
            held = np.isin(groups, excluded)
            train = allowed & ~held
            model = fit([b[train] for b in blocks], y[train], groups[train])
            prediction = model.near(np.column_stack([b[held] for b in blocks]))
            if width == 1:
                outputs[held] = prediction
            else:
                for s in excluded:
                    inner[s][held & (groups != s)] = prediction[groups[held] != s]
    for source in sources:
        held = groups == source
        cuts[source] = _choose(rows, np.flatnonzero(allowed & ~held), inner[source])
        decisions[held] = metrics.decisions(_scores(outputs[held]), *cuts[source]["precision"])
    if not np.isfinite(outputs).all():
        raise ValueError("Missing held-out scores")
    eligible = np.flatnonzero(allowed)
    cuts["refit"] = _choose(rows, eligible, outputs)
    refit = fit([b[eligible] for b in blocks], y[eligible], groups[eligible])
    return outputs, decisions, cuts, refit


def confidence_calls(near, cutoff):
    """Return near, far or review with one cutoff or one per aligned score."""
    near, cutoff = np.asarray(near), np.asarray(cutoff)
    if (near.ndim != 1 or cutoff.shape not in ((), near.shape)
            or not np.all((0 <= near) & (near <= 1))
            or not np.all((.5 <= cutoff) & (cutoff <= 1))):
        raise ValueError("Expected probabilities and aligned confidence cutoffs")
    return np.where(np.maximum(near, 1 - near) >= cutoff, near >= .5, -1).astype(np.int8)


def recover(player_calls, combined_calls, *, prefer_combined=False):
    """Merge aligned, thresholded known-serve calls. A review never vetoes a call."""
    players, combined = np.asarray(player_calls), np.asarray(combined_calls)
    if (players.ndim != 1 or players.shape != combined.shape
            or not np.isin(players, (-1, 0, 1)).all() or not np.isin(combined, (-1, 0, 1)).all()):
        raise ValueError("Expected aligned review/far/near decisions")
    first, second = (combined, players) if prefer_combined else (players, combined)
    return np.where(first < 0, second, first).astype(np.int8)


def review_only_ball(rows, player_calls, player, ball, fit_allowed, cuts, *, training_ball=None):
    """Replay the combined head with ball detection limited to player reviews.

    The development inputs hold both raw and ranked columns. For each held
    recording keep all player ranks, but discard the existing ball ranks.
    Only reviews contribute to the new ball ranks. Recreate each original
    outer fit on its unchanged training features and keep its inner cutoff.
    Supply training_ball separately to test a changed window at inference only.
    """
    groups = np.asarray([r["sourceGroup"] for r in rows])
    recordings = np.asarray([r["recordingIndex"] for r in rows])
    labels = np.asarray([r["label"] for r in rows])
    allowed = np.asarray(fit_allowed)
    players = np.asarray(player_calls)
    if training_ball is None:
        training_ball = ball
    if (players.shape != groups.shape or not np.isin(players, (-1, 0, 1)).all()
            or allowed.dtype != bool or allowed.shape != groups.shape
            or ball.ndim != 2 or ball.shape[1] % 2 or len(ball) != len(rows) or len(player) != len(rows)
            or training_ball.shape != ball.shape):
        raise ValueError("Expected aligned calls, training mask and raw/ranked features")
    result = players.copy()
    for source in np.unique(groups):
        held = (groups == source) & (players < 0)
        if not held.any():
            continue
        train = allowed & (groups != source)
        model = fit([player[train], training_ball[train]], labels[train], groups[train])
        cutoff = cuts[source]["coverage"]
        for rec in np.unique(recordings[held]):
            ix = held & (recordings == rec)
            partial = recording_features(ball[ix, :ball.shape[1] // 2])
            p = model.near(np.column_stack((player[ix], partial)))
            result[ix] = confidence_calls(p, cutoff)
    return result


def augment(seed_near, seed_decisions, verifier_near=None, *, minimum_votes=2, veto=False):
    """Take an extra automatic decision only with unanimous underlying direction.

    This is a known-serve research experiment. A separate serve gate, an explicit
    'not serve' or any manual override must be handled before applying this rule.
    """
    p = np.asarray(seed_near)
    d = np.asarray(seed_decisions)
    if (p.ndim != 2 or p.shape[1] != 3 or p.shape != d.shape or not np.isin(d, (-1, 0, 1)).all()
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or minimum_votes not in (1, 2, 3)):
        raise ValueError("Invalid three-seed evidence")
    near = p >= .5
    if np.any((d >= 0) & (d != near)):
        raise ValueError("Decision contradicts direction")
    side = near[:, 0]
    agree = np.all(near == side[:, None], axis=1)
    count = np.sum(d >= 0, axis=1)
    accepted = agree & (count == 3)
    extras = agree & (count >= minimum_votes)
    if verifier_near is not None:
        v = np.asarray(verifier_near)
        if v.shape != side.shape or not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
            raise ValueError("Invalid verifier evidence")
        evidence = np.where(side, v, 1 - v)
        extras &= evidence >= .95
        if veto:
            accepted &= evidence > .05
    return np.where(accepted | extras, side.astype(np.int8), -1).astype(np.int8)
