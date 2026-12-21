"""Offline actor refinement from jersey appearance, playing roles and local motion.

Roster indices are local to the recording. The appearance model learns from
the supplied tracker, and role counts come from predicted contacts alone.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.special import softmax


def load_model(path):
    """Open the action-conditioned player scorer on CPU."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _smooth(values, valid, near, sigma):
    """Avoid smoothing through ignored ticks or a change of ends."""
    cuts = np.flatnonzero((valid[1:] != valid[:-1]) | (near[1:] != near[:-1]).any(1)) + 1
    out = values.copy()
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(values)]):
        if valid[lo]:
            out[lo:hi] = gaussian_filter1d(values[lo:hi], sigma, axis=0, mode="nearest")
    return out


def _colors(crops):
    """Brightness and chromaticity in seven bands down the center of the body."""
    pixels = crops[:, 2:30, 4:12].reshape(len(crops), 7, 32, 3).astype(np.float32) / 255
    blue, green, red = pixels.transpose(3, 0, 1, 2)
    value = (blue + green + red) / 3
    color = np.stack(
        [value, (red - green) / (value + 0.25), (blue - green) / (value + 0.25)], axis=-1
    )
    bins = np.linspace([0.0, -0.4, -0.4], [1.0, 0.4, 0.4], 8, dtype=np.float32)
    hist = np.maximum(1 - np.abs(color[:, :, :, None] - bins) * 6, 0).mean(2)
    bands = [
        color.mean(2),
        color[:, :, 2::4].mean(2),
        color.std(2),
        hist.reshape(len(crops), 7, -1),
    ]
    return np.concatenate(bands, axis=2).reshape(len(crops), -1)


def _jersey_scores(crops, ids, valid, near):
    """Fit ridge classifiers separately for near and distant views."""
    ticks, players = ids.shape
    out = np.zeros((ticks, players, players), np.float32)
    for side in (False, True):
        t, p = np.nonzero((ids >= 0) & (near == side) & valid[:, None])
        if not len(t):
            continue
        slots = ids[t, p]
        features = np.concatenate(
            [_colors(crops[t[i : i + 512], slots[i : i + 512]]) for i in range(0, len(t), 512)]
        )
        scale = np.maximum(0.035, features.std(0))
        features = ((features - features.mean(0)) / scale).clip(-4, 4)
        design = np.column_stack([np.ones(len(t), np.float32), features])
        target = np.eye(players, dtype=np.float32)[p]
        ridge = np.eye(design.shape[1], dtype=np.float32) * (0.01 * len(t))
        weights = np.linalg.solve(design.T @ design + ridge, design.T @ target)
        out[t, p] = design @ weights
    return out


def _roster_order(scores, valid, near):
    """Map corrected roster slots to original ones, preserving team membership."""
    scores = _smooth(scores, valid, near, 7)
    scores = np.where(near[:, None, :] == near[:, :, None], scores, -10.0)
    players = np.arange(scores.shape[-1])
    # Charge for each reassigned player. Ties should retain the original IDs.
    scores[:, players, players] += 0.07
    order = np.broadcast_to(players, near.shape).copy()
    possible = (scores.max(-1) > scores[:, players, players]).any(-1) & valid
    for t in np.flatnonzero(possible):
        old, new = linear_sum_assignment(scores[t], maximize=True)
        order[t, new] = old
    return order


def _roles(p, a, u, valid, near):
    """Estimate setter and net-player tendencies within each valid interval."""
    out = p.copy()
    cuts = np.flatnonzero(valid[1:] != valid[:-1]) + 1
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(p)]):
        if not valid[lo]:
            continue
        action, heat, prob = a[lo:hi], u[lo:hi], p[lo:hi]
        peaks = find_peaks(heat[:, 0], distance=4, height=0.55)[0]
        if not len(peaks):
            continue
        # Team roles can persist after changing ends. Smooth local evidence
        # independently on either side of that change.
        count = action[peaks].T @ (prob[peaks, 0] * heat[peaks, :1])
        setter = np.log((count[2] + 0.7) / (count.sum(0) + 3.5))
        blocker = np.log((count[2] + 2) / (count[1] + count[2] + 4))
        adjustment = np.zeros_like(prob)
        adjustment[:, 0] = 1.65 * action[:, 2, None] * setter
        adjustment[:, 1] = 2.0 * blocker
        local = _smooth(prob, valid[lo:hi], near[lo:hi], 1.0)
        for side in (False, True):
            team = near[lo] == side
            logits = np.log(np.maximum(local[:, :, team], 1e-7)) + adjustment[:, :, team]
            out[lo:hi, :, team] = softmax(logits, axis=-1) * prob[:, :, team].sum(-1, keepdims=True)
    return out


def _conditional_scores(model, x, near, valid, action):
    """Condition a local 19-tick pose and motion window on the predicted action."""
    out = np.zeros(near.shape, np.float32)
    ticks = np.flatnonzero(valid)
    groups = np.cumsum(~valid | np.r_[False, (near[1:] != near[:-1]).any(1)])
    for i in range(0, len(ticks), 96):
        t = ticks[i : i + 96]
        index = (t[:, None] + np.arange(-9, 10)).clip(0, len(x) - 1)
        local = x[index].astype(np.float32, copy=False)
        local[~valid[index] | (groups[index] != groups[t, None])] = 0
        side = np.where(near[index], 1.0, -1.0).astype(np.float32)
        window = np.concatenate([local, side[..., None]], axis=-1)
        scores = model.run(["scores"], {"window": window})[0]
        if scores.shape != (len(t), near.shape[1], 6) or not np.isfinite(scores).all():
            raise ValueError("Expected five action scores and one general score per player")
        out[t] = 0.7 * (scores[..., :5] * action[t, None]).sum(-1) + 0.3 * scores[..., 5]
    return out


def _blend_passes(p, action, team_mask, conditional, supported):
    """Use a bounded pass vote only when both candidate players have visual support."""
    out = p.copy()
    ticks = np.arange(len(p))
    for side in (False, True):
        team = team_mask == side
        prior = p[:, 0, team]
        scores = conditional[:, team]
        scores = np.maximum(scores, scores.max(-1, keepdims=True) - 4)
        visible = supported[:, team]
        both = visible[ticks, prior.argmax(-1)] & visible[ticks, scores.argmax(-1)]
        weight = 0.25 * action[:, 1, None] * both[:, None]
        logits = (1 - weight) * np.log(prior.clip(1e-7)) + weight * scores
        out[:, 0, team] = softmax(logits, axis=-1) * prior.sum(-1, keepdims=True)
    return out


def refine(d, ids, crops, x, model):
    """Return a copy of the 10 Hz decoder inputs with updated player probabilities.

    The mapping contains heat u[T,2], action a[T,5], actor p[T,2,P], a valid
    mask [T] and camera-side flags near[T,P]. Teams may swap ends as a unit.
    ids[T,P] holds detector slots or -1. crops[T,N,32,16,3] contains uint8
    BGR detections. x[T,P,199] follows the original tracker order. Pass an
    ONNX session from load_model. Geometry and source arrays remain unchanged.
    """
    near, valid = d["near"], d["valid"]
    if ids.ndim != 2:
        raise ValueError("Expected one detection index per tick and player")
    ticks, players = ids.shape
    if (
        not 2 <= players <= 12
        or not np.issubdtype(ids.dtype, np.signedinteger)
        or near.shape != ids.shape
        or near.dtype != bool
        or valid.shape != (ticks,)
        or valid.dtype != bool
        or d["p"].shape != (ticks, 2, players)
        or d["u"].shape != (ticks, 2)
        or d["a"].shape != (ticks, 5)
        or x.shape != (ticks, players, 199)
        or crops.ndim != 5
        or crops.shape[0] != ticks
        or crops.shape[2:] != (32, 16, 3)
        or crops.dtype != np.uint8
        or np.any((ids < -1) | (ids >= crops.shape[1]))
    ):
        raise ValueError("Expected aligned player, detector and contact arrays")
    if not ticks:
        return dict(d, p=d["p"].copy())
    changed = near != near[0]
    if not near[0].any() or near[0].all() or np.any(changed != changed[:, :1]):
        raise ValueError("Expected two teams with fixed membership")

    order = _roster_order(_jersey_scores(crops, ids, valid, near), valid, near)
    aligned = np.take_along_axis(d["p"], order[:, None, :], axis=-1)
    prior = _roles(aligned, d["a"], d["u"], valid, near)
    scores = _conditional_scores(model, x, near, valid, d["a"])
    scores = np.take_along_axis(scores, order, axis=-1)
    visible = np.take_along_axis(ids >= 0, order, axis=-1)
    supported = _smooth(visible.astype(np.float32), valid, near, 2.0) > 0.05
    return dict(d, p=_blend_passes(prior, d["a"], near[0], scores, supported))
