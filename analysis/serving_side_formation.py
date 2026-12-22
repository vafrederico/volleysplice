"""Anonymous player formation and motion at an independently supplied serve anchor.

The input grid is the 2 Hz Android player detector's raw NCHW output. Time
is measured in tenths of seconds throughout the detection caches. No player
identity, expected side, score, switch schedule or court annotation is used.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import expit

# Relative to the closest half-second clock tick, with earlier ties.
_PHASES = ((-6, -2), (-2, 1), (1, 4), (4, 7))


def _formation(raw: np.ndarray) -> np.ndarray:
    # Match Android's offset and width/height scales, size filters and NMS.
    iy, ix = np.where(raw[0] > np.log(.38 / .62))
    z, dx, dy, w, h = raw[:, iy, ix]
    cx, cy = (ix + .5 + dx) * 4, (iy + .5 + dy) * 4
    left = np.maximum(cx - 6 * w, 0)
    top = np.maximum(cy - 15 * h, 0)
    width = np.minimum(cx + 6 * w, 224) - left
    height = np.minimum(cy + 15 * h, 96) - top
    valid = ((width > 10 * 224 / 960) & (height > 45 * 224 / 960)
             & (np.abs(left + width / 2 - 112) < 415 * 224 / 960))
    prob = np.sqrt(expit(z[valid]))
    boxes = np.column_stack((left, top, width, height))[valid]
    if not len(boxes):
        return np.zeros(36)
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), prob.tolist(), 0., .4)[:20]
    left, top, width, height = boxes[keep].T
    prob = prob[keep]
    x = (left + .5 * width - 112) / 96
    y = (top + height) / 96
    h = height / 96
    # Fold the horizontal axis. Either corner can be occupied by the server.
    lateral = np.abs(x)
    depth = .64 * y + .36 * h
    center = np.exp(-4 * x ** 2)
    span = (width / height).clip(0, 2)
    result = [len(y), prob.sum(), y.max(), y.min(), h.max(), h.min(),
              depth.max(), depth.min(), np.ptp(x), lateral.mean(),
              np.std(y), span.mean()]
    for weight in (expit((depth - .49) * 20), expit((.49 - depth) * 20)):
        weight = weight * prob
        total = weight.sum()
        mean = weight / max(.5, total)
        result.extend((total, weight @ center, mean @ y, mean @ h,
                       mean @ lateral, mean @ span, mean @ (y * center),
                       mean @ (y * lateral), mean @ np.abs(y - mean @ y),
                       mean @ np.abs(x - mean @ x), (weight * y).max(),
                       (weight * h).max()))
    return np.asarray(result)


def features_from_players(starts_seconds, ticks, grids, bounds) -> np.ndarray:
    """Pool phases and their differences within each uninterrupted time interval."""
    ticks = np.asarray(ticks)
    grids = np.asarray(grids)
    if (ticks.ndim != 1 or grids.shape != (len(ticks), 5, 24, 56)
            or not np.isfinite(grids).all() or not np.all(np.diff(ticks) > 0)
            or np.any(ticks % 5)):
        raise ValueError("Expected a strictly ordered 2 Hz player grid")
    formed = {int(t): _formation(g) for t, g in zip(ticks, grids)}
    result = []
    for anchor, (left, right) in zip(starts_seconds, bounds, strict=True):
        if not 0 <= left <= anchor < right or not np.isfinite(anchor):
            raise ValueError("Invalid or excluded serve anchor")
        origin = int(np.ceil(anchor * 2 - .5)) * 5
        blocks = []
        for lo, hi in _PHASES:
            # Motion uses the preceding sample. It must also be inside the mask.
            times = range(origin + lo * 5, origin + hi * 5, 5)
            items = [formed[t] for t in times
                     if (t - 5) / 10 >= left and t / 10 < right and t in formed]
            blocks.append(np.mean(items, axis=0) if items else np.zeros(36))
        before, launch, receive, after = blocks
        result.append(np.concatenate([*blocks, launch - before, receive - launch,
                                      after - receive, receive - before]))
    return np.asarray(result, dtype=np.float32).reshape(-1, 288)
