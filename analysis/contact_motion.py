"""Offline player motion and compact-object cues on the 10 Hz contact grid.

Motion peaks are hypotheses, not verified volleyball locations. Small objects,
hands and background movement can all contribute. Both earlier and later
samples are used. There are no action annotations or learned parameters here.
"""
from __future__ import annotations

import cv2
import numpy as np


_HEIGHT, _WIDTH = 144, 256
_CHUNK, _PEAKS = 96, 10
_LAGS = (-4, -1, 1, 4)
_ZONES = {
    # Horizontal offsets from the center and vertical offsets from the top,
    # expressed in units of box height.
    "above": (-.46, -.52, .46, .04),
    "upper": (-.27, .04, .27, .43),
    "middle": (-.26, .43, .26, .72),
    "feet": (-.24, .72, .24, 1.05),
    "left": (-.60, -.07, -.18, .62),
    "right": (.18, -.07, .60, .62),
}
_MAPS = ("before", "after", "compact", "contrast")
_PATHS = ("observed", "incoming", "outgoing")
_POOLED = ("present", "head_rise", "foot_rise", "accel_y", "before_above",
           "after_upper", "compact_upper", "observed_near", "path_pair", "turn")
PLAYER_FEATURES = (
    ("present", "confidence", "x", "top", "bottom", "width", "height", "aspect",
     "relative_height", "head_rise", "foot_rise")
    + tuple(f"{key}_{lag:+d}" for lag in _LAGS for key in ("valid", "dx", "dy", "dfoot", "dw", "dh"))
    + ("accel_x", "accel_y")
    + tuple(f"{key}_{zone}" for key in _MAPS for zone in _ZONES)
    + tuple(f"{path}_{key}" for path in _PATHS
            for key in ("near", "score", "dx", "dy", "vx", "vy", "speed", "distance"))
    + ("path_pair", "turn", "speed_change", "path_continuity")
)
GLOBAL_FEATURES = (
    tuple(f"{key}_{y}_{x}" for key in ("motion", "compact") for y in range(3) for x in range(4))
    + tuple(f"{path}_{key}" for path in _PATHS for key in ("score", "x", "y", "vx", "vy", "speed"))
    + tuple("pool_" + key for key in _POOLED)
)


def _kinematics(box, valid):
    x1, top, x2, bottom, score = np.moveaxis(box, -1, 0)
    x = (x1 + x2) / 2
    width = x2 - x1
    height = bottom - top
    scale = np.maximum(8, height)
    t = np.arange(len(box))
    # Centered reference posture ignores missing observations.
    data = np.stack((valid, height, top, bottom), axis=-1)
    sums = np.pad(np.cumsum(data, axis=0, dtype=np.float64), ((1, 0), (0, 0), (0, 0)))
    window = sums[np.minimum(t + 11, len(t))] - sums[np.maximum(0, t - 10)]
    mean_h, mean_top, mean_bottom = np.moveaxis(
        (window[..., 1:] / np.maximum(1, window[..., :1])).astype(np.float32), -1, 0)
    fields = [valid, score, x / _WIDTH, top / _HEIGHT, bottom / _HEIGHT,
              width / _WIDTH, height / _HEIGHT, width / scale, height / np.maximum(8, mean_h),
              (mean_top - top) / scale, (mean_bottom - bottom) / scale]
    positions = np.stack((x, (top + bottom) / 2, bottom, width, height), axis=-1)
    shifts = {}
    for lag in _LAGS:
        index = np.clip(t + lag, 0, len(box) - 1)
        mask = valid & valid[index] & ((t + lag == index)[:, None])
        shift = (positions[index] - positions) / scale[..., None]
        # Very large discontinuities typically indicate an identity switch.
        mask &= np.abs(shift[..., 0]) <= .8 * abs(lag)
        shift *= mask[..., None]
        fields.extend([mask, *np.moveaxis(shift, -1, 0)])
        shifts[lag] = shift, mask
    (past, vp), (future, vf) = shifts[-1], shifts[1]
    accel = (past + future)[..., :2] * (vp & vf)[..., None]
    fields.extend(np.moveaxis(accel, -1, 0))
    return np.stack(fields, axis=-1), x, top, scale


def _measure_maps(gray, player_x, player_y, height):
    """Find peaks per frame and pool zone intensities using integral images."""
    n, players = player_x.shape
    local = np.empty((n, players, len(_MAPS), len(_ZONES)), np.float32)
    scene = np.empty((n, 2, 3, 4), np.float32)
    peaks = np.zeros((n, _PEAKS, 3), np.float32)
    kernel = np.ones((7, 7), np.uint8)
    zones = np.array(list(_ZONES.values()), np.float32)
    for start in range(0, n, _CHUNK):
        stop = min(n, start + _CHUNK)
        m = stop - start
        maps = np.empty((4, m, _HEIGHT, _WIDTH), np.uint8)
        for i in range(start, stop):
            before, after, compact, contrast = maps[:, i - start]
            frame = gray[i]
            cv2.absdiff(frame, gray[max(0, i - 1)], dst=before)
            cv2.absdiff(frame, gray[min(i + 1, n - 1)], dst=after)
            # Motion on both sides of the current frame rejects trails left by
            # the previous position. Center-surround filtering favors small peaks.
            transient = cv2.min(before, after)
            cv2.subtract(cv2.blur(transient, (3, 3)), cv2.blur(transient, (11, 11)), dst=compact)
            cv2.absdiff(frame, cv2.blur(frame, (9, 9)), dst=contrast)
            cv2.addWeighted(compact, .7, cv2.min(compact, contrast), .6, 0, dst=compact)
            mask = (compact >= 12) & (compact == cv2.dilate(compact, kernel))
            ids = np.flatnonzero(mask)
            strength = compact.ravel()[ids]
            best = np.argsort(-strength.astype(np.int16), kind="stable")[:_PEAKS]
            y, x = np.divmod(ids[best], _WIDTH)
            peaks[i, :len(best)] = np.stack((x, y, strength[best] / 128.), axis=-1)
        # Stack frames vertically. The pooling boundaries divide the image
        # dimensions exactly, so no region straddles two different samples.
        scale = height[start:stop, :, None, None]
        coords = np.stack((player_x[start:stop], player_y[start:stop]), axis=-1)
        corners = np.rint(coords[:, :, None, :] + scale * zones[:, :2]).astype(np.int32)
        far = np.rint(coords[:, :, None, :] + scale * zones[:, 2:]).astype(np.int32)
        x1, y1 = np.moveaxis(np.clip(corners, 0, [_WIDTH, _HEIGHT]), -1, 0)
        x2, y2 = np.moveaxis(np.clip(far, 0, [_WIDTH, _HEIGHT]), -1, 0)
        area = np.maximum(1, (x2 - x1) * (y2 - y1)) * 64.
        offset = np.arange(m)[:, None, None] * _HEIGHT
        y1, y2 = y1 + offset, y2 + offset
        for k, images in enumerate(maps):
            stacked = images.reshape(-1, _WIDTH)
            # _CHUNK * 144 * 256 * 255 fits in signed 32 bits.
            integral = cv2.integral(stacked, sdepth=cv2.CV_32S)
            local[start:stop, :, k] = ((integral[y2, x2] - integral[y2, x1])
                                        - (integral[y1, x2] - integral[y1, x1])) / area
            if k in (0, 2):
                grid = cv2.resize(stacked, (4, 3*m), interpolation=cv2.INTER_AREA)
                scene[start:stop, k // 2] = grid.reshape(m, 3, 4) / 32.
    return scene.reshape(n, 24), local.reshape(n, players, 24), peaks


def _paths(peaks):
    """Score near-linear triples and extrapolate a tick into possible occlusions."""
    n, count = peaks.shape[:2]
    # A path stores (x, y, vx, vy, score) in gray pixels per 100 ms.
    observed = np.zeros((n, count, 5), np.float32)
    observed[..., :2] = peaks[..., :2]
    observed[..., 4] = peaks[..., 2]
    incoming, outgoing = np.zeros_like(observed), np.zeros_like(observed)
    for start in range(0, n - 2, _CHUNK):
        stop = min(n - 2, start + _CHUNK)
        a, b, c = [peaks[start + dt:stop + dt] for dt in range(3)]
        # All combinations of one candidate per frame. Evaluate in small chunks.
        ax, ay, sa = np.moveaxis(a[:, :, None, None], -1, 0)
        bx, by, sb = np.moveaxis(b[:, None, :, None], -1, 0)
        cx, cy, sc = np.moveaxis(c[:, None, None, :], -1, 0)
        speed = np.hypot(cx - ax, cy - ay) * .5
        error = (ax + cx - 2*bx)**2 + (ay + cy - 2*by)**2
        weight = np.clip((speed - 1) / 4, 0, 1) * np.clip((75 - speed) / 25, 0, 1)
        score = weight * np.cbrt(sa * sb * sc) * np.exp(-.5 * error / (3 + .18*speed)**2)
        # Center-frame candidates get a velocity when a coherent triple exists.
        rows = np.arange(len(a))[:, None]
        grid = score.transpose(0, 2, 1, 3).reshape(len(a), count, -1)
        first, last = np.divmod(grid.argmax(axis=-1), count)
        observed[start+1:stop+1, :, 2:4] = (
            (c[rows, last, :2] - a[rows, first, :2]) * .5
            * np.minimum(1, grid.max(axis=-1, keepdims=True) * 6))
        # Project both endpoints of each triple one step farther in time.
        for dest, endpoint, score_grid, sign, tick in (
            (incoming, c, score.transpose(0, 3, 2, 1), 1, np.arange(start, stop) + 3),
            (outgoing, a, score, -1, np.arange(start, stop) - 1),
        ):
            best = score_grid.max(axis=-1)
            index = best.argmax(axis=-1)
            step = endpoint[..., :2] - b[rows, index, :2]
            valid = (tick >= 0) & (tick < n)
            dest[tick[valid], :, :2] = (endpoint[..., :2] + step)[valid]
            dest[tick[valid], :, 2:4] = sign * step[valid]
            dest[tick[valid], :, 4] = best.max(axis=-1)[valid]
    return observed, incoming, outgoing


def _relative_paths(paths, x, top, height):
    n, players = x.shape
    scene = np.zeros((n, 3, 6), np.float32)
    local = np.zeros((n, players, 3, 8), np.float32)
    rows = np.arange(n)
    for i, path in enumerate(paths):
        best = path[rows, path[..., 4].argmax(axis=1)]
        px, py, vx, vy, score = best.T
        scene[:, i] = np.stack((score, px / _WIDTH, py / _HEIGHT, vx / 32, vy / 32,
                                np.hypot(vx, vy) / 32), axis=-1)
        scene[score < .01, i] = 0
        # Weight proximity to the head and arms, allowing for lateral reach.
        dx = (path[:, None, :, 0] - x[..., None]) / height[..., None]
        dy = (path[:, None, :, 1] - top[..., None]) / height[..., None] - .2
        near = path[:, None, :, 4] * np.exp(-.5 * ((dx / .48)**2 + (dy / .43)**2))
        index = near.argmax(axis=-1)
        strength = near.max(axis=-1)
        selected = path[rows[:, None], index]
        px, py, vx, vy, score = np.moveaxis(selected, -1, 0)
        rx, ry = (px - x) / height, (py - top) / height - .2
        local[:, :, i] = np.stack((strength, score, rx, ry, vx / 32, vy / 32,
                                   np.hypot(vx, vy) / 32, np.hypot(rx, ry)), axis=-1)
        local[:, :, i][strength < .01] = 0
    incoming, outgoing = local[:, :, 1], local[:, :, 2]
    pair = np.sqrt(incoming[..., 0] * outgoing[..., 0])
    dot = (incoming[..., 4:6] * outgoing[..., 4:6]).sum(axis=-1)
    cosine = np.clip(dot / np.maximum(1e-5, incoming[..., 6] * outgoing[..., 6]), -1, 1)
    gap = ((incoming[..., 2:4] - outgoing[..., 2:4])**2).sum(axis=-1)
    interaction = np.stack((pair, pair * (1 - cosine), pair * (outgoing[..., 6] - incoming[..., 6]),
                            pair * np.exp(-gap * 4)), axis=-1)
    return scene.reshape(n, 18), np.concatenate((local.reshape(n, players, 24), interaction), axis=-1)


def measure_slots(gray, boxes):
    """Measure motion zones for each detection before the roster is assigned."""
    xy = boxes[..., :4].astype(np.float32) * (_WIDTH / 960)
    left, top, right, bottom = np.moveaxis(xy, -1, 0)
    return _measure_maps(gray, (left + right) / 2, top, np.maximum(8, bottom - top))


def extract_motion(gray: np.ndarray | None, boxes: np.ndarray, tracks: np.ndarray, *,
                   measurements=None) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 features [T,52] and [T,P,89], in the named column orders.

    Supply uint8 [T,144,256] gray frames, [T,N,5] xyxy + confidence boxes in
    960x540 pixels, and [T,P] integer slot assignments (-1 for missing). Missing
    players have all-zero features. Optional measurements come from measure_slots
    on the same gray frames and boxes. With these measurements the original
    gray frames may be omitted. This function does not modify the inputs.
    """
    n = len(tracks)
    if ((gray is None and measurements is None)
            or (gray is not None and (gray.shape != (n, _HEIGHT, _WIDTH) or gray.dtype != np.uint8))
            or boxes.ndim != 3 or boxes.shape[0] != n or boxes.shape[2] != 5
            or tracks.ndim != 2 or tracks.shape[0] != n or not np.issubdtype(tracks.dtype, np.integer)
            or np.any(tracks < -1) or np.any(tracks >= boxes.shape[1])):
        raise ValueError("Invalid gray frame, detection, or track array")
    players = tracks.shape[1]
    if not n:
        return (np.empty((0, len(GLOBAL_FEATURES)), np.float32),
                np.empty((0, players, len(PLAYER_FEATURES)), np.float32))
    box = np.zeros((n, players, 5), np.float32)
    time, player = np.nonzero(tracks >= 0)
    box[time, player] = boxes[time, tracks[time, player]]
    valid = (np.isfinite(box).all(axis=-1) & (box[..., 4] > 0)
             & (box[..., 2] > box[..., 0]) & (box[..., 3] > box[..., 1]))
    box[~valid] = 0
    box[..., :4] *= _WIDTH / 960
    motion, x, top, height = _kinematics(box, valid)
    if measurements is None:
        grid, zones, peaks = _measure_maps(gray, x, top, height)
    else:
        grid, slot_zones, peaks = measurements
        zones = slot_zones[np.arange(n)[:, None], tracks.clip(0)]
    scene_paths, player_paths = _relative_paths(_paths(peaks), x, top, height)
    local = np.concatenate((motion, zones, player_paths), axis=-1)
    local[~valid] = 0
    pooled = np.abs(local[:, :, [PLAYER_FEATURES.index(k) for k in _POOLED]]).max(axis=1, initial=0)
    pooled[:, 0] = valid.sum(axis=1)
    scene = np.concatenate((grid, scene_paths, pooled), axis=-1)
    return np.ascontiguousarray(scene, dtype=np.float32), np.ascontiguousarray(local, dtype=np.float32)
