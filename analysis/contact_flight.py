"""Offline 10 Hz airborne-object evidence at each candidate player's hands.

Trajectory scores are cues rather than ball detections. A path can be split
at an invisible impact. No stable player order or future annotations required.
"""
from __future__ import annotations

import cv2
import numpy as np


_K = 14
_BEAM = 4
_DEPTH = 5
_FIELDS = ("body", "wrist", "support", "share", "lead", "dx", "dy", "vx", "vy",
           "speed", "quality", "offset")
FLIGHT_FEATURES = tuple(f"{path}_{field}" for path in ("in", "out", "turn")
                        for field in _FIELDS) + (
    "blob_body", "blob_wrist", "blob_support", "blob_share", "blob_lead",
    "two_sided", "balanced", "change", "closure", "wrist_pair",
)


def _peaks(gray, box):
    """Suppress background, trails and motion within moving torsos."""
    n, h, w = gray.shape
    scale = 960 / w
    aperture = 3 if w == 256 else 5
    surround = aperture * 4 + 1
    kernel = np.ones((aperture * 2 + 1,) * 2, np.uint8)
    peaks = np.zeros((n, 4 * _K, 3), np.float32)
    for t in range(1, n - 1):
        frame = gray[t]
        change = cv2.min(cv2.absdiff(frame, gray[t-1]), cv2.absdiff(frame, gray[t+1]))
        response = cv2.addWeighted(cv2.blur(change, (aperture, aperture)), 1.,
                                   cv2.blur(change, (surround, surround)), -1.35, 0)
        # Stable sorting breaks ties between equally bright local maxima.
        maxima = cv2.compare(response, cv2.dilate(response, kernel), cv2.CMP_EQ)
        ids = np.flatnonzero((response >= 10) & (maxima != 0))
        score = response.ravel()[ids]
        order = np.argsort(-score.astype(np.int16), kind="stable")[:peaks.shape[1]]
        y, x = np.divmod(ids[order], w)
        peaks[t, :len(order)] = np.stack(((x+.5)*scale, (y+.5)*scale, score[order]), axis=-1)
    # The ball is easier to track in free flight than at contact. Penalize
    # interior peaks softly so occluded trajectories can still be joined.
    out = np.zeros((n, _K, 3), np.float32)
    for i in range(0, n, 256):
        p = peaks[i:i+256]
        x, y, _ = np.moveaxis(p[:, :, None], -1, 0)
        l, top, r, b, _ = np.moveaxis(box[i:i+256, None], -1, 0)
        inside = ((x > l) & (x < r) & (y > top) & (y < b)).any(-1)
        p[..., 2] = np.sqrt(np.minimum(p[..., 2] / 75., 1.)) * (1 - .67 * inside)
        idx = np.argsort(-p[..., 2], axis=1, kind="stable")[:, :_K]
        out[i:i+256] = p[np.arange(len(p))[:, None], idx]
    return out


def _project(p):
    """Project supported trajectories one step beyond their final observation.

    Pair states remember velocity. Extend each state with its best predecessor
    for up to five observations, decaying support at every implausible bend.
    The same recurrence on reversed video predicts departure points.
    """
    a, b, c = p[:-2, :, None, None], p[1:-1, None, :, None], p[2:, None, None, :]
    x, y = (c[..., k] - b[..., k] for k in (0, 1))
    vx, vy = x[:, 0], y[:, 0]
    speed = np.sqrt(vx*vx + vy*vy)
    # Units are pixels per 100 ms at 960 x 540. Perspective and depth
    # vary, so allow more acceleration on faster trajectories.
    gate = np.clip((speed-2) / 9, 0, 1) * np.clip((155-speed) / 45, 0, 1)
    err = (x + a[..., 0] - b[..., 0])**2 + (y + a[..., 1] - b[..., 1] - 4)**2
    likelihood = np.exp(-.5 * err / (5.4 + .12 * speed[:, None])**2)
    prev = np.sqrt((b[..., 0]-a[..., 0])**2 + (b[..., 1]-a[..., 1])**2)
    likelihood *= np.clip(prev / 8, 0, 1)
    history = np.zeros_like(speed)
    for _ in range(_DEPTH - 2):
        weighted = likelihood * (a[..., 2] + .85 * history[..., None])
        history[1:] = weighted[:-1].max(axis=1) * gate[:-1]
    support = weighted.max(axis=1)
    quality = gate * np.sqrt(b[:, 0, :, :, 2] * c[:, 0, :, :, 2]) * support / (1+.85+.85**2)
    # Every final point gets at most one trajectory, retaining alternatives
    # from separate objects when the background has adjacent active courts.
    best = quality.argmax(axis=1)
    rows = np.arange(len(quality))[:, None]
    last = np.arange(_K)[None, :]
    q = quality[rows, best, last]
    take = np.argsort(-q, axis=1)[:, :_BEAM]
    index = (rows, best[rows, take], take)
    dx, dy = vx[index], vy[index]+4
    endpoint = p[2:][rows, take]
    out = np.zeros((len(p), _BEAM, 6), np.float32)
    out[3:] = np.stack((endpoint[..., 0]+dx, endpoint[..., 1]+dy,
                        dx, dy, q[rows, take], np.zeros_like(dx)), axis=-1)[:-1]
    return out


def _turn(arrival, departure):
    """Intersect a pair of paths up to 70 ms either side of the tick."""
    a, b = arrival[:, :, None], departure[:, None, :]
    dx, dy = b[..., 0]-a[..., 0], b[..., 1]-a[..., 1]
    vx, vy = a[..., 2]-b[..., 2], a[..., 3]-b[..., 3]
    delta = vx*vx + vy*vy
    offset = np.clip((dx*vx + dy*vy) / (delta + 64), -.7, .7)
    error = (dx-offset*vx)**2 + (dy-offset*vy)**2
    weight = np.sqrt(a[..., 4]*b[..., 4]) * np.exp(-.5*error / 22**2)
    weight *= np.clip((np.sqrt(delta)-4) / 24, 0, 1)
    x, y = ((a[..., k]+b[..., k]+offset*(a[..., k+2]+b[..., k+2])) * .5
            for k in (0, 1))
    return np.stack((x, y, -vx, -vy, weight, offset), axis=-1).reshape(len(a), -1, 6)


def _assign(path, box, wrists, *, projection=False):
    """Compute competing soft assignments for paths, including crossed players."""
    px, py, _, _, q, _ = np.moveaxis(path[:, None], -1, 0)
    left, top, right, bottom, conf = np.moveaxis(box[:, :, None], -1, 0)
    h = np.maximum(bottom-top, 40)
    rx, ry = (px-(left+right)*.5)/h, (py-top)/h
    body = np.exp(-.5*((rx/.33)**2 + ((ry-.17)/.38)**2))
    wrist = np.zeros_like(body)
    if wrists is not None:
        for hand in (0, 1):
            x, y, c = np.moveaxis(wrists[:, :, hand, None], -1, 0)
            d2 = ((px-x)**2 + (py-y)**2) / (9+.115*h)**2
            wrist = np.maximum(wrist, np.exp(-.5*d2) * np.clip(c*1.7, 0, 1))
    affinity = np.maximum(.55*body, wrist) * (conf > 0)
    support = q * affinity
    share = support / (.05 + support.sum(axis=1, keepdims=True))
    pick = support.argmax(axis=2)
    rows = np.arange(len(box))[:, None]
    idx = (rows, np.arange(box.shape[1])[None], pick)
    strength = support[idx]
    lead = strength-strength.max(axis=1, keepdims=True)
    selected = path[rows, pick]
    vx, vy = selected[..., 2]/64, selected[..., 3]/64
    offset = selected[..., 5]
    if projection:
        # Signed tick offset to the closest approach to the upper body.
        dist = rx[idx] * vx + (ry[idx]-.17) * vy
        offset = np.clip(-dist * h[..., 0] / 64 / (vx*vx+vy*vy+.01), -.7, .7)
    fields = np.stack(((body*q)[idx], (wrist*q)[idx], strength, share[idx], lead,
                       rx[idx], ry[idx], vx, vy, np.sqrt(vx*vx+vy*vy),
                       selected[..., 4], offset), axis=-1)
    fields[..., 5:][strength < .005] = 0
    return fields


def flight_features(gray: np.ndarray, boxes: np.ndarray, pose: np.ndarray | None = None) -> np.ndarray:
    """Return float32 [T,N,len(FLIGHT_FEATURES)] using a 10 Hz gray sequence.

    Input gray is uint8 [T,144,256] or [T,270,480]. Boxes contain xyxy and
    confidence in 960x540 coordinates. Optional COCO pose [T,N,17,3] uses
    x, y, confidence at the same scale. Missing detections yield zero rows.
    """
    if (gray.dtype != np.uint8 or gray.shape[1:] not in ((144, 256), (270, 480))
            or boxes.ndim != 3 or boxes.shape[0] != len(gray) or boxes.shape[2] != 5
            or (pose is not None and pose.shape != (*boxes.shape[:2], 17, 3))):
        raise ValueError("Invalid frames, boxes or pose")
    result = np.zeros((*boxes.shape[:2], len(FLIGHT_FEATURES)), np.float32)
    if not result.size or len(gray) < 3:
        return result
    valid = (np.isfinite(boxes).all(-1) & (boxes[..., 4] > 0)
             & (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1]))
    box = np.where(valid[..., None], boxes, 0).astype(np.float32)
    peaks = _peaks(gray, box)
    for i in range(0, len(gray), 256):
        start = max(i-_DEPTH, 0)
        p = peaks[start:i+256+_DEPTH]
        core = slice(i-start, i-start+256)
        incoming = _project(p)[core]
        outgoing = _project(p[::-1])[::-1][core]
        outgoing[..., 2:4] *= -1
        blob = np.zeros((len(incoming), _K, 6), np.float32)
        blob[..., :2], blob[..., 4] = p[core, :, :2], p[core, :, 2]
        hands = None
        if pose is not None:
            hands = np.asarray(pose[i:i+256, :, 9:11], dtype=np.float32)
            hands = np.where(np.isfinite(hands).all(-1, keepdims=True), hands, 0)
        players = box[i:i+256]
        a = _assign(incoming, players, hands, projection=True)
        b = _assign(outgoing, players, hands, projection=True)
        turn = _assign(_turn(incoming, outgoing), players, hands)
        near = _assign(blob, players, hands)
        pair = np.sqrt(a[..., 2]*b[..., 2])
        extra = np.stack((pair, np.minimum(a[..., 2], b[..., 2]),
                          pair * np.linalg.norm(a[..., 7:9]-b[..., 7:9], axis=-1),
                          pair * np.exp(-4*((a[..., 5:7]-b[..., 5:7])**2).sum(-1)),
                          np.sqrt(a[..., 1]*b[..., 1])), axis=-1)
        result[i:i+256] = np.concatenate((a, b, turn, near[..., :5], extra), axis=-1)
    result[~valid] = 0
    return result
