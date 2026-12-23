"""Offline, 10 Hz player probabilities from raw roster features and predicted contacts.

The input is a whole game. The model sees 25 ticks centered on each target
tick, with edge replication. Context comes from the previous and next
predicted contacts plus per-game role counts. No event or rally annotations
are needed. Requires NumPy, SciPy and ONNX Runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.special import softmax


def _context(logits, heads, near, probability, actions):
    """Apply possession, consecutive-touch, role, technique and server priors."""
    ticks = np.arange(len(logits))
    peaks = find_peaks(probability, height=0.5, distance=5)[0]
    if not len(peaks):
        return logits

    team = np.where(near, 1.0, -1.0)
    people = softmax(0.8 * logits, axis=-1)
    side = (people * team).sum(axis=1)
    # Passes and sets usually leave possession on the same side.
    stay = 2 * (actions[:, 1] + actions[:, 2]) - 1
    possession = np.zeros_like(logits)
    consecutive = np.zeros_like(logits)
    for previous in (True, False):
        if previous:
            j = np.searchsorted(peaks, ticks - 3) - 1
            index = peaks[j.clip(0, len(peaks) - 1)]
            continuation = (1 - actions[:, 0]) * (index < ticks - 3)
            relation = stay[index]
        else:
            j = np.searchsorted(peaks, ticks + 4)
            index = peaks[j.clip(0, len(peaks) - 1)]
            continuation = (1 - actions[index, 0]) * (index > ticks + 3)
            relation = stay
        # Taper the transition prior from two seconds to zero at 2.5 s.
        gap = np.abs(ticks - index)
        weight = np.clip((25 - gap) / 5, 0, 1) * continuation * probability[index]
        possession += team * (relation * side[index] * weight)[:, None]
        consecutive -= people[index] * weight[:, None]

    # Only the two team-aware heads contribute action probabilities.
    actor_actions = np.maximum(heads[:, :2, :, 1:].mean(axis=1), 1.0e-6)
    compatibility = (actor_actions * actions[:, None]).sum(axis=-1).clip(0.01)
    counts = (actions[peaks] * probability[peaks, None]).T @ people[peaks]
    role = actions @ (np.log(counts + 2) - np.log((counts + 2).sum(axis=0, keepdims=True)))

    servers = peaks[actions[peaks, 0] > 0.65]
    repeat = np.zeros_like(logits)
    if len(servers) > 1:
        # A player may serve repeatedly. Avoid reinforcing the same peak.
        for offset in (
            np.searchsorted(servers, ticks - 5) - 1,
            np.searchsorted(servers, ticks + 6),
        ):
            valid = (offset >= 0) & (offset < len(servers))
            index = servers[offset.clip(0, len(servers) - 1)]
            weight = actions[:, 0] * valid * (np.abs(ticks - index) < 650)
            repeat += people[index] * weight[:, None]
    return logits + 2 * possession + 2 * consecutive + role + np.log(compatibility) + 3 * repeat


def predict(
    x: np.ndarray,
    near: np.ndarray,
    base: Mapping[str, np.ndarray],
    model_path: str | Path,
    *,
    prior_weight: float = 0.20,
) -> np.ndarray:
    """Return float32 primary actor probabilities [T, P] in input roster order.

    x is [T, P, 199] with normalized motion (89), pose (62) and ball cues
    (48). Missing observations must have zeroed features. near is a [T, P]
    boolean side map. base contains predicted contact probabilities u [T, 2],
    action probabilities a [T, 5] in serve/pass/set/attack/freeball order,
    and earlier actor probabilities p [T, 2, P]. Only channel zero (primary
    contact) is used. Additional fields such as kind are ignored.
    """
    import onnxruntime as ort

    x = np.asarray(x, dtype=np.float32)
    near = np.asarray(near, dtype=bool)
    if x.ndim != 3 or x.shape[2] != 199 or near.shape != x.shape[:2]:
        raise ValueError("Expected features [T, P, 199] and side map [T, P]")
    ticks, players = near.shape
    if not players or (ticks and (near.all(axis=1).any() or not near.any(axis=1).all())):
        raise ValueError("Expected roster members on both sides at every tick")
    prob, actions, prior = (np.asarray(base[k], dtype=np.float32) for k in ("u", "a", "p"))
    if (
        prob.shape != (ticks, 2)
        or actions.shape != (ticks, 5)
        or prior.shape != (ticks, 2, players)
    ):
        raise ValueError("Expected predictions u [T, 2], a [T, 5] and p [T, 2, P]")
    if not ticks:
        return np.empty((0, players), dtype=np.float32)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    heads = np.empty((ticks, 3, players, 6), dtype=np.float32)
    for start in range(0, ticks, 64):
        end = min(ticks, start + 64)
        t = (np.arange(start, end)[:, None] + np.arange(-12, 13)).clip(0, ticks - 1)
        windows = np.empty((end - start, 25, players, 200), dtype=np.float32)
        windows[..., :199] = x[t]
        windows[..., 199] = np.where(near[t], 1.0, -1.0)
        (heads[start:end],) = session.run(["heads"], {"windows": windows})
    logits = heads[:, :, :, 0].mean(axis=1) * 0.8 + np.log(prior[:, 0].clip(0.00001)) * prior_weight
    logits = gaussian_filter1d(logits, 1.0, axis=0)
    adjusted = _context(logits, heads, near, prob[:, 0], actions)
    return softmax(adjusted, axis=-1).astype(np.float32, copy=False)
