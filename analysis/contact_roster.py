"""Offline, recording-local roster matching for 10 Hz person detections.

Only boxes, BGR person crops and appearance anchors are used here. There is no
cross-recording ID vocabulary. Output indices refer to the original box slots.
This module requires OpenCV, numpy and scipy.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from . import _replay_kernels as _kernels
except ImportError:
    _kernels = None


Anchor = tuple[int, int, Sequence[float]]


def _hist(values, weights, bins):
    offsets = np.arange(len(values), dtype=np.int32)[:, None] * bins
    counts = np.bincount((values + offsets).ravel(), weights=np.broadcast_to(weights, values.shape).ravel(),
                         minlength=len(values) * bins)
    return np.sqrt(counts.reshape(len(values), bins) / weights.sum()).astype(np.float32)


def _appearance(crops, valid):
    """Center-weighted torso and leg histograms in square-root (Hellinger) space."""
    frames, slots = valid.shape
    result = np.zeros((frames * slots, 2 * (18 + 8)), dtype=np.float32)
    flat = crops.reshape(-1, 32, 16, 3)
    ids = np.flatnonzero(valid)
    # The edges of a box often include a net, a teammate or the floor.
    weights = np.tile([1, 2, 3, 4, 5, 5, 4, 3, 2, 1], 11)
    for start in range(0, len(ids), 2048):
        chunk = ids[start:start + 2048]
        pixels = flat[chunk, 6:28, 3:13].reshape(-1, 110, 3)
        hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
        hue, sat, value = np.moveaxis(hsv, -1, 0)
        # Use intensity instead of unstable hue for black/gray/white uniforms.
        color = np.where((sat < 58) | (value < 52), value // 43, 6 + (hue + 7) % 180 // 15)
        descriptor = np.concatenate((_hist(color, weights, 18) * .8,
                                     _hist(value // 32, weights, 8) * .6), axis=1)
        result[chunk] = (descriptor.reshape(-1, 2, 26)
                         * np.sqrt([.62, .38])[None, :, None]).reshape(-1, 52)
    return result.reshape(frames, slots, -1)


def _anchor_matches(boxes, valid, anchors):
    """Attach reference boxes to distinct detections, tolerating short dropouts."""
    grouped = defaultdict(list)
    for t, player, rect in anchors:
        grouped[t].append((player, rect))
    # Match all exact samples before offering the remaining detections as fallbacks.
    used = set()
    for delta in (0, -1, 1, -2, 2):
        # A manual reference can fall between samples or on a missed detection.
        for t, group in grouped.items():
            frame = t + delta
            if not group or not 0 <= frame < len(boxes):
                continue
            a = np.array([rect for _, rect in group], np.float32)[:, None, :]
            b = boxes[frame, None, :, :4]
            intersection = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:])
                                      - np.maximum(a[..., :2], b[..., :2])).prod(-1)
            area_a = (a[..., 2:] - a[..., :2]).prod(-1)
            area_b = (b[..., 2:] - b[..., :2]).prod(-1)
            iou = intersection / np.maximum(area_a + area_b - intersection, 1)
            quality = np.where(valid[frame], iou, 0)
            for j in range(len(quality[0])):
                if (frame, j) in used:
                    quality[:, j] = 0
            matched = set()
            for row, slot in zip(*linear_sum_assignment(quality, maximize=True)):
                if quality[row, slot] >= .2 + .04 * abs(delta):
                    yield frame, slot, group[row][0]
                    used.add((frame, slot))
                    matched.add(row)
            grouped[t] = [pair for row, pair in enumerate(group) if row not in matched]


def _track_links(boxes, valid, appearance):
    """One-to-one adjacent-frame links with a soft break for uncertain matches."""
    frames, slots = valid.shape
    center = (boxes[..., :2] + boxes[..., 2:4]) * .5
    height = np.maximum(1, boxes[..., 3] - boxes[..., 1])
    previous = np.zeros((frames, slots), np.int32)
    following = np.zeros_like(previous)
    backward_weight = np.zeros((frames, slots), np.float32)
    forward_weight = np.zeros_like(backward_weight)
    for start in range(1, frames, 512):
        stop = min(start + 512, frames)
        old, new = slice(start - 1, stop - 1), slice(start, stop)
        x, y = np.moveaxis(center[old, :, None] - center[new, None], -1, 0)
        h, k = height[old, :, None], height[new, None]
        movement = np.sqrt(x*x + .65*y*y) * 2 / (h + k)
        difference = 1 - appearance[old] @ appearance[new].transpose(0, 2, 1)
        cost = movement + .25 * np.abs(np.log(h/k)) + .55 * difference
        cost = np.where(valid[old, :, None] & valid[new, None], np.minimum(.55, cost), .55)
        # Each matrix is square, so SciPy returns rows in slot order.
        # Gather matched costs for the entire block before scattering by
        # destination slot, retaining float32 weights in both directions.
        dest = np.stack([linear_sum_assignment(matrix)[1] for matrix in cost])
        rows = np.arange(stop - start)[:, None]
        src = np.arange(slots)
        weight = .91 * np.clip((.55 - cost[rows, src, dest]) / .4, 0, 1)
        previous[rows + start, dest] = src
        following[start-1:stop-1] = dest
        backward_weight[rows + start, dest] = weight
        forward_weight[start-1:stop-1] = weight
    return previous, following, backward_weight, forward_weight


def _typed_links(links):
    """The compiled loops accept the exact dtypes produced by _track_links."""
    previous, following, past, future = links
    return (previous.dtype == following.dtype == np.int32
            and past.dtype == future.dtype == np.float32)


def _smooth(features, links):
    """Aggregate information along tracks in both directions, with decaying influence."""
    if _kernels is not None and features.dtype == np.float32 and _typed_links(links):
        return _kernels.smooth(features, links)
    previous, following, past, future = links
    total = features.copy()
    for t in range(1, len(features)):
        total[t] += past[t, :, None] * total[t - 1, previous[t]]
    right = features[-1].copy()
    for t in range(len(features) - 2, -1, -1):
        contribution = future[t, :, None] * right[following[t]]
        total[t] += contribution
        right = features[t] + contribution
    return total


def _associate(cost, links):
    """Prefer continuing a reliable track, without assuming detector slot order is stable."""
    frames, slots, players = cost.shape
    previous, following, past, future = links
    output = np.full((frames, players), -1, dtype=np.int32)
    # Private dummy columns let any player abstain without consuming a detection.
    matrix = np.full((players, slots + players), .53, np.float32)
    # Use a reverse provisional assignment to avoid making a hard commitment
    # based on just the first frame after a break in the trajectory.
    next_vote = np.zeros_like(cost)
    for order, neighbors, trust in ((range(frames - 1, -1, -1), following, future),
                                    (range(frames), previous, past)):
        vote = np.zeros((slots, players), np.float32)
        for t in order:
            continuity = vote[neighbors[t]] * trust[t, :, None]
            matrix[:, :slots] = (cost[t] - next_vote[t] - continuity).T
            i, j = linear_sum_assignment(matrix)
            keep = j < slots
            vote.fill(0)
            vote[j[keep], i[keep]] = .085
            if order.step < 0:
                next_vote[t] = continuity
            else:
                output[t, i[keep]] = j[keep]
    return output


def match_roster(boxes: np.ndarray, crops: np.ndarray, anchors: Sequence[Anchor],
                 player_count: int) -> np.ndarray:
    """Match a roster to detections, returning [time, player] slot indices or -1.

    boxes is float xyxy + score in a 960x540 frame. crops is uint8 BGR with
    shape [time, slot, 32, 16, 3]. Anchors are (sample, player, xyxy). A player
    with no usable reference stays unassigned. Multiple references are welcome.
    """
    if (boxes.ndim != 3 or boxes.shape[-1] != 5 or crops.shape != (*boxes.shape[:2], 32, 16, 3)
            or crops.dtype != np.uint8 or player_count < 0):
        raise ValueError("Invalid detection or crop shape, dtype or player count")
    frames, slots = boxes.shape[:2]
    output = np.full((frames, player_count), -1, dtype=np.int32)
    anchors = list(anchors)
    for t, p, rect in anchors:
        if (not 0 <= t < frames or not 0 <= p < player_count or len(rect) != 4
                or not np.isfinite(rect).all() or rect[2] <= rect[0] or rect[3] <= rect[1]):
            raise ValueError("Invalid roster anchor")
    if not anchors or not slots:
        return output
    valid = (np.isfinite(boxes).all(-1) & (boxes[..., 4] > 0)
             & (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1]))
    refs = list(_anchor_matches(boxes, valid, anchors))
    if not refs:
        return output
    # Suppress distant stands and adjacent courts using the local roster scale.
    observed = np.stack([boxes[t, j] for t, j, _ in refs])
    heights = observed[:, 3] - observed[:, 1]
    h = np.maximum(1, boxes[..., 3] - boxes[..., 1])
    cx = (boxes[..., 0] + boxes[..., 2]) / 2
    feet = boxes[..., 3]
    valid &= (h >= .45 * heights.min()) & (h <= 2.7 * heights.max())
    valid &= (feet >= observed[:, 3].min() - heights.max()) & (feet <= observed[:, 3].max() + 1.6 * heights.max())
    valid &= (cx >= observed[:, 0].min() - 300) & (cx <= observed[:, 2].max() + 300)
    appearance = _appearance(crops, valid)
    links = _track_links(boxes, valid, appearance)
    descriptors = _smooth(appearance, links)
    descriptors /= np.maximum(1e-6, np.linalg.norm(descriptors, axis=-1, keepdims=True))
    # Keep each player's best reference. Viewpoint and clothing can change across ends.
    cost = np.full((frames, slots, player_count), 2, np.float32)
    for t, j, p in refs:
        distance = np.sqrt(np.maximum(0, 1 - np.einsum('ijd,d->ij', descriptors, descriptors[t, j])))
        distance += .075 * np.abs(np.log(h / h[t, j]))
        np.minimum(cost[..., p], distance, out=cost[..., p])
    cost += (.10 * (1 - boxes[..., 4]) + .20 * np.maximum(0, 1 - h / heights.min()))[..., None]
    # A sparse reference also supplies a temporal identity constraint within its track.
    identity = np.zeros_like(cost)
    for t, j, p in refs:
        identity[t, j, p] = 1
    cost -= np.minimum(_smooth(identity, links), 1)
    cost[~valid] = 2
    return _associate(cost, links)
