"""Offline 10 Hz trajectory cues for contact attribution.

Compact changes between frames are projected through partial occlusions.
The hypotheses can include moving hands, other courts and background noise.
Each frame uses ten samples of context on each side when available.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

K, B, R = 12, 4, 7
SOURCE = ("in", "out", "turn")
POINT = (
    "support",
    "near",
    "margin",
    "share",
    "dx",
    "dy",
    "vx",
    "vy",
    "speed",
    "quality",
    "span",
    "offset",
)
FIELDS = tuple(f"{s}_{v}" for s in SOURCE for v in POINT) + (
    "sum",
    "pair",
    "mix",
    "blend",
    "bidir",
    "strong",
    "conf",
    "closure",
    "change",
    "winner",
    "high",
    "tangent",
)


TRAJECTORY_FEATURES = FIELDS


def _stabilize(frames, origin=None):
    # Registration is unnecessary while the upper background stays still.
    # For shaken frames, use its translation only if doing so reduces error.
    n, h, w = frames.shape
    offsets = np.zeros((n, 2), "f")
    if origin is not None:
        # Continue the same float32 cumulative sum across a block boundary.
        offsets[0] = origin
    for i in range(1, n):
        a, b = frames[i - 1, : h // 3], frames[i, : h // 3]
        err = cv.mean(cv.absdiff(a, b))[0]
        if err < 5:
            continue
        d, conf = cv.phaseCorrelate(np.float32(a), np.float32(b))
        if conf < 0.15 or max(map(abs, d)) > w * 0.08 or max(map(abs, d)) < 0.35:
            continue
        reg = cv.warpAffine(
            a, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (w, h // 3), borderMode=cv.BORDER_REPLICATE
        )
        if cv.mean(cv.absdiff(reg, b))[0] < 0.85 * err:
            offsets[i] = d
    return offsets.cumsum(axis=0)


def _candidates(gray, boxes, camera=None):
    n, h, w = gray.shape
    scale = 960 / w
    cam = _stabilize(gray) if camera is None else camera
    allpeaks = np.zeros((n, K * 5, 3), "f")
    small = 3
    large = 5
    kernel = np.ones((small * 2 + 1,) * 2, np.uint8)

    def registered(t, i):
        if cam[t, 0] == cam[i, 0] and cam[t, 1] == cam[i, 1]:
            return gray[i]
        dx, dy = cam[t] - cam[i]
        return cv.warpAffine(
            gray[i],
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (w, h),
            borderMode=cv.BORDER_REPLICATE,
        )

    for t in range(1, n - 1):
        current = gray[t]
        diff = cv.min(
            cv.absdiff(current, registered(t, t - 1)), cv.absdiff(current, registered(t, t + 1))
        )
        fine = cv.blur(diff, (small, small))
        broad = cv.blur(diff, (large, large))
        bg = cv.blur(diff, (large * 3, large * 3))
        dense = cv.blur(diff, (large * 5, large * 5))
        score = cv.max(
            cv.addWeighted(fine, 1, bg, -1.1, 0), cv.addWeighted(broad, 1.4, dense, -1.6, 0)
        )
        # Avoid duplicate paths through flat maxima on larger patches.
        score = cv.addWeighted(score, 1.0, fine, 0.08, 0, dtype=cv.CV_32F)
        ids = np.flatnonzero((score > 8) & (score == cv.dilate(score, kernel)))
        if not len(ids):
            continue
        response = score.ravel()[ids] / (1 + dense.ravel()[ids] * 0.045)
        order = np.argsort(-response)[: allpeaks.shape[1]]
        y, x = np.divmod(ids[order], w)
        allpeaks[t, : len(order)] = np.stack(
            ((x + 0.5) * scale, (y + 0.5) * scale, response[order]), -1
        )
    peaks = np.zeros((n, K, 3), "f")
    for i in range(0, n, 192):
        p = allpeaks[i : i + 192]
        x, y, _ = np.moveaxis(p[:, :, None], -1, 0)
        l, u, r, d, c = np.moveaxis(boxes[i : i + 192, None], -1, 0)
        inside = ((x > l) & (x < r) & (y > u) & (y < d) & (c > 0)).any(-1)
        low = ((x > l - 4) & (x < r + 4) & (y > u + 0.6 * (d - u)) & (y < d + 6) & (c > 0)).any(-1)
        p[..., 2] = np.minimum(1, np.sqrt(p[..., 2] / 46)) * (1 - 0.58 * inside) * (1 - 0.45 * low)
        p[..., :2] -= cam[i : i + 192, None] * scale
        keep = np.argsort(-p[..., 2])[:, :K]
        peaks[i : i + 192] = p[np.arange(len(p))[:, None], keep]
    return peaks, cam * scale


def _fit(p):
    # For each end point, infer velocity from the preceding two frames.
    # Fit earlier hits with a gravity prior, skipping missing observations.
    # All positions are in camera-corrected 960x540 pixels.
    n = len(p)
    anchor = p[R:]
    seeds = np.concatenate((p[R - 1 : -1], p[R - 2 : -2]), axis=1)
    x, y, q = np.moveaxis(anchor[:, :, None], -1, 0)
    ax, ay, aq = np.moveaxis(seeds[:, None], -1, 0)
    d = np.repeat(np.float32([1, 2]), K)[None, None]
    g = 4.5
    vx = (x - ax) / d
    vy = (y - ay) / d + g * d * 0.5
    speed = np.sqrt(vx * vx + vy * vy)
    gate = np.clip((speed - 1.5) / 10, 0, 1) * np.clip((168 - speed) / 50, 0, 1)
    quality = np.sqrt(q * aq) * gate * (1 - 0.16 * (d - 1))
    # Limit work on rejected seeds, retaining the best initial directions.
    take = np.argsort(-quality, axis=2)[:, :, :8]
    idx = np.arange(n - R)[:, None, None], np.arange(K)[None, :, None], take
    vx, vy, quality = vx[idx], vy[idx], quality[idx]
    dt = (take >= K).astype("f") + 1
    support = np.zeros_like(vx)
    mass = dt * dt
    rows = np.arange(n - R)[:, None, None]
    hits = np.zeros_like(vx)
    for j in range(1, R + 1):
        a = p[R - j : -j]
        sx, sy, signal = np.moveaxis(a[:, None, None], -1, 0)
        dx = (x - j * vx)[..., None] - sx
        dy = (y - j * vy + 0.5 * g * j * j)[..., None] - sy
        sigma = 4 + 0.095 * np.sqrt(vx * vx + vy * vy) + 1.4 * j
        # A sample must lie close to the projected parabola. A second
        # source is allowed after an omitted or occluded frame.
        v = (dx * dx + dy * dy) / (sigma[..., None] ** 2)
        evidence = signal / (1 + v + v * v * 0.2)
        pick = evidence.argmax(axis=-1)
        weight = evidence.max(axis=-1) * (dt != j)
        support += weight * (0.9 ** (j - 1))
        hits += weight > 0.16
        # Weighted least-squares velocity update uses the fixed end point.
        # Dampen older measurements to accommodate perspective acceleration.
        gain = weight * j * (0.82**j)
        mass += gain * j
        vx += gain / mass * (x - j * vx - a[rows, pick, 0])
        vy += gain / mass * (y - j * vy + 0.5 * g * j * j - a[rows, pick, 1])
    quality *= np.minimum(1.25, (0.12 + support) / 2.35) * np.minimum(1, 0.42 + 0.48 * hits)
    j = quality.argmax(-1)
    rank = np.argsort(-quality.max(-1))[:, :B]
    t = np.arange(len(anchor))[:, None]
    idx = t, rank, j[t, rank]
    vx, vy = vx[idx], vy[idx]
    out = np.zeros((n, B, 7), "f")
    out[R:] = np.stack(
        (
            anchor[t, rank, 0],
            anchor[t, rank, 1],
            vx,
            vy,
            quality[idx],
            hits[idx] / 6,
            np.zeros_like(vx),
        ),
        -1,
    )
    return out


def _project(p, cam):
    # Ball may already overlap the body at the nearest observation.
    # Carry hypotheses across one extra missing tick into the encounter.
    src = _fit(p)
    paths = []
    for d, weight in ((1, 1.0), (2, 0.66)):
        q = np.zeros_like(src)
        q[d:] = src[:-d]
        q[..., 0] += cam[:, None, 0] + q[..., 2] * d
        q[..., 1] += cam[:, None, 1] + q[..., 3] * d + 2.25 * d * d
        q[..., 3] += 4.5 * d
        q[..., 4] *= weight
        paths.append(q)
    return np.concatenate(paths, 1)


def _turn(a, b):
    # Closest approach in space and time, allowing sub-frame contact.
    a, b = a[:, :, None], b[:, None]
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    vx, vy = a[..., 2] - b[..., 2], a[..., 3] - b[..., 3]
    change = vx * vx + vy * vy
    off = np.clip((dx * vx + dy * vy) / (change + 144), -0.75, 0.75)
    err = (dx - off * vx) ** 2 + (dy - off * vy) ** 2
    weight = np.sqrt(a[..., 4] * b[..., 4]) * np.exp(-0.5 * err / 18**2)
    weight *= np.clip(np.sqrt(change) / 30, 0.1, 1)
    x, y = ((a[..., j] + b[..., j] + (a[..., j + 2] + b[..., j + 2]) * off) * 0.5 for j in range(2))
    span = 0.5 * (a[..., 5] + b[..., 5])
    data = np.stack((x, y, -vx, -vy, weight, span, off), -1).reshape(len(a), -1, 7)
    order = np.argsort(-data[..., 4], axis=1)[:, :8]
    return data[np.arange(len(a))[:, None], order]


def _assign(path, boxes, intersection=False):
    x, y, vx, vy, q, _, off = np.moveaxis(path[:, None], -1, 0)
    l, u, r, d, c = np.moveaxis(boxes[:, :, None], -1, 0)
    h = np.maximum(44, d - u)
    dx = x - 0.5 * (l + r)
    dy = y - u - 0.14 * h
    sx = np.clip(0.38 * (r - l) + 0.075 * h, 0.19 * h, 0.39 * h) + 5
    sy = 0.29 * h + 4
    if not intersection:
        off = np.clip(
            -(dx * vx / sx**2 + dy * vy / sy**2) / (0.4 + (vx / sx) ** 2 + (vy / sy) ** 2),
            -0.65,
            0.65,
        )
        dx = dx + vx * off
        dy = dy + vy * off
    dist = (dx / sx) ** 2 + (dy / sy) ** 2 + 0.55 * (off / 0.6) ** 2
    near = np.exp(-0.5 * dist) * (c > 0)
    raw = near * q
    rank = raw.argmax(-1)
    ix = np.arange(len(path))[:, None], np.arange(boxes.shape[1])[None, :], rank
    score = raw[ix]
    quality = path[ix[0], rank]
    share = score / (0.018 + raw.sum(1)[ix[0], rank])
    margin = score - score.max(1, keepdims=True)
    speed = np.linalg.norm(quality[..., 2:4], axis=-1) / 70
    output = np.stack(
        (
            score,
            near[ix],
            margin,
            share,
            (dx / h)[ix],
            (dy / h)[ix],
            quality[..., 2] / 70,
            quality[..., 3] / 70,
            speed,
            quality[..., 4],
            quality[..., 5],
            quality[..., 6] if intersection else off[ix],
        ),
        -1,
    )
    output[..., 4:][score < 0.001] = 0
    return output


def _attributes(peaks, cam, boxes):
    n = len(boxes)
    output = np.zeros((*boxes.shape[:2], len(FIELDS)), "f")
    for start in range(0, n, 160):
        lo = max(0, start - R - 2)
        sl = slice(lo, start + 160 + R + 2)
        dest = slice(start, start + 160)
        core = slice(start - lo, start - lo + 160)
        incoming = _project(peaks[sl], cam[sl])[core]
        outgoing = _project(peaks[sl][::-1], cam[sl][::-1])[::-1][core]
        outgoing[..., 2:4] *= -1
        bb = boxes[dest]
        a, b = _assign(incoming, bb), _assign(outgoing, bb)
        point = _assign(_turn(incoming, outgoing), bb, True)
        i, j, k = a[..., 0], b[..., 0], point[..., 0]
        pair = np.sqrt(i * j)
        blend = i + j + k
        strong = np.maximum(i, j)
        closure = pair * np.exp(-4 * ((a[..., 4:6] - b[..., 4:6]) ** 2).sum(-1))
        change = pair * np.linalg.norm(a[..., 6:8] - b[..., 6:8], axis=-1)
        mix = strong + 0.6 * pair + 1.2 * k
        tangent = i * (a[..., 7] > 0) + j * (b[..., 7] < 0)
        rest = np.stack(
            (
                blend,
                pair,
                mix,
                i + j,
                np.minimum(i, j),
                strong,
                blend / (0.02 + blend.sum(1, keepdims=True)),
                closure,
                change,
                blend / (0.01 + blend.max(1, keepdims=True)),
                i * a[..., 10] + j * b[..., 10],
                tangent,
            ),
            -1,
        )
        output[dest] = np.concatenate((a, b, point, rest), axis=-1)
    output[boxes[..., 4] <= 0] = 0
    return output


def trajectory_features(gray: np.ndarray, boxes: np.ndarray, *, camera=None) -> np.ndarray:
    """Return float32 [T,S,48] in TRAJECTORY_FEATURES order.

    Supply 10 Hz uint8 [T,144,256] grayscale frames and [T,S,5] detections
    in 960x540 xyxy pixels plus confidence. S indexes detections within a
    frame, so no stable tracking order is required. Pass the corresponding
    _stabilize offsets when processing a block of a longer clip. Missing and invalid
    boxes get zero features. The caller owns the inputs.
    """
    if (
        gray.ndim != 3
        or gray.shape[1:] != (144, 256)
        or gray.dtype != np.uint8
        or boxes.ndim != 3
        or boxes.shape[0] != len(gray)
        or boxes.shape[2] != 5
    ):
        raise ValueError("Expected uint8 [T,144,256] frames and [T,S,5] detections")
    if not boxes.size:
        return np.zeros((*boxes.shape[:2], len(FIELDS)), dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    valid = (
        np.isfinite(boxes).all(-1)
        & (boxes[..., 4] > 0)
        & (boxes[..., 2] > boxes[..., 0])
        & (boxes[..., 3] > boxes[..., 1])
    )
    boxes = np.where(valid[..., None], boxes, 0)
    peaks, offsets = _candidates(gray, boxes, camera)
    return _attributes(peaks, offsets, boxes)
