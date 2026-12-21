"""Optional offline contact decoder with local heat calibration and a free-ball classifier."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import expit, logit

from . import contact_onset, contact_sequence
from .contact_decode import ACTIONS, peaks


def load_head(head):
    """Validate the 22-feature classifier from a JSON path or a decoded mapping."""
    if isinstance(head, (str, Path)):
        head = json.loads(Path(head).read_text(encoding="utf-8"))
    if not isinstance(head, Mapping):
        raise ValueError("Expected a free-ball classifier mapping or path")
    result = {}
    for field in ("center", "scale", "weights", "bias"):
        shape = () if field == "bias" else (22,)
        v = np.asarray(head.get(field), dtype=float)
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError(f"Invalid free-ball classifier {field}")
        result[field] = v
    if (result["scale"] <= 0).any():
        raise ValueError("Free-ball feature scales must be positive")
    return result


def _segments(valid, near):
    boundary = (valid[1:] != valid[:-1]) | (near[1:] != near[:-1]).any(1)
    edges = np.r_[0, np.flatnonzero(boundary) + 1, len(valid)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if a < b and valid[a]]


def _calibrate(u, valid, segments):
    """Raise primary odds near independent peaks only on low-confidence recordings."""
    primary = u[:, 0]
    maxima = primary[list(peaks(primary, valid, gap=3))]
    strong = maxima[maxima > 0.80]
    if len(strong) < 25:
        return u, False
    strength = 3.5 * np.clip((np.mean(strong < 0.96) - 0.25) / 0.15, 0, 1)
    if not strength:
        return u, False

    # A contact may support another one 3 to 25 ticks earlier or later.
    support = np.zeros_like(primary)
    for start, end in segments:
        if end - start <= 4:
            continue
        v = primary[start:end]
        left = maximum_filter1d(v, size=23, origin=11, mode="constant")
        right = maximum_filter1d(v[::-1], size=23, origin=11, mode="constant")[::-1]
        local = support[start:end]
        local[3:] = left[:-3]
        local[:-3] = np.maximum(local[:-3], right[3:])
    heat = u.copy()
    odds = logit(np.clip(primary, 1e-7, 1 - 1e-7))
    heat[:, 0] = expit(odds + np.where(support >= 0.08, strength, 0.0))
    return heat, True


def _trim(rows, step, heat):
    """Remove weak primary fragments without deleting simultaneous block events."""
    primary = [i for i, row in enumerate(rows) if row["action"] != "block"]
    if not primary:
        return rows
    ticks = np.array([rows[i]["frame"] // step for i in primary])
    starts = np.array([rows[i]["action"] == "serve" for i in primary])
    gaps = (np.diff(ticks) > 24) | starts[1:]
    keep = np.ones(len(rows), bool)
    for group in np.split(np.asarray(primary), np.flatnonzero(gaps) + 1):
        if max(heat[rows[i]["frame"] // step] for i in group) < 0.10:
            keep[group] = False
    return [r for i, r in enumerate(rows) if keep[i]]


def _possession(rows, d, players, step):
    """Distinguish dumps, overpasses, failed sets and returns using adjacent touches."""
    primary = [r for r in rows if r["action"] != "block"]
    ticks = [r["frame"] // step for r in primary]
    sides = [d["near"][t, players.index(r["actor"])] for t, r in zip(ticks, primary)]
    actions = [r["action"] for r in primary]
    for i, row in enumerate(primary):
        t = ticks[i]
        prev = i > 0 and ticks[i] - ticks[i - 1] <= 26 and actions[i] != "serve"
        nxt = i + 1 < len(primary) and ticks[i + 1] - t <= 26 and actions[i + 1] != "serve"
        same = prev and sides[i - 1] == sides[i]
        crosses = nxt and sides[i] != sides[i + 1]
        flight = ticks[i + 1] - t if nxt else None
        _, reception, setting, swing, free = d["a"][t]
        action = actions[i]
        if action == "attack" and same and actions[i - 1] == "set" and crosses:
            if flight >= 8 and free > swing:
                action = "freeball"
        elif action == "freeball" and same and actions[i - 1] == "pass":
            if crosses and (swing > 0.55 or (setting > 0.6 and flight <= 12)):
                action = "attack"
            elif not nxt and setting > 0.8:
                action = "set"
        elif action == "set" and crosses and actions[i + 1] == "pass":
            action = "freeball" if flight >= 13 else "attack"
        elif action == "pass" and prev and not same and actions[i - 1] == "pass":
            if nxt and not crosses and actions[i + 1] == "attack" and setting > reception:
                action = "set"
        if action != actions[i]:
            row.update(action=action, actionScore=float(d["a"][t, ACTIONS.index(action)]))


def _features(x, scene, ticks, people):
    """Summarize jump, wrist motion, trajectory and sound over seven 10 Hz ticks."""
    idx = (ticks[:, None] + np.arange(-3, 4)).clip(0, len(x) - 1)
    z = x[idx, people[:, None]]
    audio = scene[idx[:, 2:5], -36:]
    # Channel order follows contact_attribution.features and contact_audio.FEATURE_NAMES.
    values = [
        z[:, :, 0].mean(1),
        z[:, :, 9].max(1), z[:, :, 10].max(1),
        z[:, :, 112].min(1), z[:, :, 113].max(1), z[:, :, 105].min(1),
        z[:, :, 145].min(1), z[:, :, 148].min(1),
        z[:, :, 39].max(1), z[:, :, 37].max(1), z[:, :, 44].max(1), z[:, :, 49].max(1),
        z[:, :, 171].max(1), z[:, :, 170].max(1), z[:, :, 170].min(1),
        z[:, :, 159].max(1), z[:, :, 195].max(1), z[:, :, 198].max(1),
        audio[:, :, 31].max(1), audio[:, :, 21:28].max(1).mean(1),
        audio[:, :, 14:21].max(1).mean(1), audio[:, :, 32].max(1),
    ]
    return np.stack(values, axis=1).astype(float)


def _resolve(rows, d, players, step, x, scene, model):
    selected = [i for i, r in enumerate(rows) if r["action"] in ("attack", "freeball")]
    if not selected:
        return
    ticks = np.array([r["frame"] // step for r in rows])
    people = np.array([players.index(r["actor"]) for r in rows])
    times, actors = ticks[selected], people[selected]
    features = _features(x, scene, times, actors)
    z = ((features - model["center"]) / model["scale"]).clip(-4, 4)
    score = z @ model["weights"] + model["bias"]
    q = d["a"][times]
    # The classifier used balanced classes. Mix in the original attack prior.
    score += 0.5 * np.log((q[:, 3] + 0.04) / (q[:, 4] + 0.04)) + 0.7
    for j, i in enumerate(selected):
        if i + 1 < len(rows):
            gap = ticks[i + 1] - ticks[i]
            after = rows[i + 1]["action"]
            if after == "block" and gap <= 3:
                continue
            near = d["near"][times[j]]
            if after == "pass" and gap < 20 and near[actors[j]] != near[people[i + 1]]:
                score[j] += np.clip((10 - gap) * 0.22, -1.1, 1.1)
        if rows[i]["action"] == "attack" and score[j] < -0.5:
            rows[i].update(action="freeball", actionScore=float(q[j, 4]))
        elif rows[i]["action"] == "freeball" and score[j] > 0.5:
            rows[i].update(action="attack", actionScore=float(q[j, 3]))


def predict(*, u, a, p, valid, near, players, fps, x, scene, head, **params):
    """Decode the team model and actor output with optional exchange refinements.

    Supply the same probabilities and settings as contact_sequence.predict,
    local features x[T,P,199], scene[T,88] and a JSON classifier path or mapping.
    Input grids run at 10 Hz. Output frames use source fps. Rosters larger than
    eight use the original decoder. Scores are local evidence before refinement.
    """
    players = list(players)
    valid, near = np.asarray(valid, bool), np.asarray(near, bool)
    n, size = len(valid), len(players)
    if (
        fps not in (30, 60) or valid.shape != (n,) or near.shape != (n, size)
        or x.shape != (n, size, 199) or scene.shape != (n, 88)
        or u.shape != (n, 2) or a.shape != (n, 5) or p.shape != (n, 2, size)
    ):
        raise ValueError("Expected aligned 10 Hz exchange inputs at 30 or 60 source fps")
    model = load_head(head)
    stream = dict(u=u, a=a, p=p, valid=valid, near=near)
    if size > 8 or not n:
        return contact_sequence.predict(**stream, players=players, fps=fps, **params)
    segments = _segments(valid, near)
    heat, boosted = _calibrate(u, valid, segments)
    decoded = contact_sequence.predict(
        **dict(stream, u=heat), players=players, fps=fps, **params
    )
    # Preserve the original decoder's timeline and serve history. Local checks
    # and the feature windows must never bridge ignored spans or swapped ends.
    step = fps // 10
    result = []
    index = 0
    for start, end in segments:
        offset = int(start) * step
        rows = []
        while index < len(decoded) and decoded[index]["frame"] < end * step:
            row = decoded[index]
            rows.append(dict(row, frame=row["frame"] - offset))
            index += 1
        if not rows:
            continue
        d = {key: value[start:end] for key, value in stream.items()}
        local, context = x[start:end], scene[start:end]
        if boosted:
            rows = _trim(rows, step, d["u"][:, 0])
        _possession(rows, d, players, step)
        rows = contact_onset.refine(rows, d, players, fps, local, context)
        _resolve(rows, d, players, step, local, context, model)
        result.extend(dict(row, frame=int(row["frame"]) + offset) for row in rows)
    return result
