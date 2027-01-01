"""Offline roster assignment with a known court-side schedule.

The appearance gallery and camera calibration are local to one recording.
There is no semantic meaning to player indices outside the supplied roster.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .contact_appearance import RosterAppearance, _exact, _pool, _roster_adjustment
from .contact_occlusion import (
    DEFAULT_WINDOW, drop_excursions, motion_cost, recurring_background, select_paths, stationary_background,
)
from .contact_roster import Anchor, _anchor_matches, _hist, _kernels, _smooth, _track_links, _typed_links


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def _histograms(pixels):
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    if _kernels is not None:
        return _kernels.histograms(hsv, gray)
    weights = np.tile([1, 2, 3, 4, 5, 5, 4, 3, 2, 1], 7)
    h, s, v = np.moveaxis(hsv, -1, 0)
    color = np.where((s < 57) | (v < 54), v // 43, 6 + (h + 7) % 180 // 15)
    gray = gray.reshape(-1, 7, 10).astype(np.int16)
    # Local contrast is useful on striped or patterned uniforms.
    grad = np.abs(np.diff(gray, axis=2, prepend=gray[:, :, :1]))
    grad += np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    return np.concatenate([
        .78 * _hist(color, weights, 18),
        .55 * _hist(v // 32, weights, 8),
        .30 * _hist(np.minimum(grad.reshape(-1, 70) // 18, 5), weights, 6),
    ], axis=1)


def _appearance(crops, valid):
    """Hellinger descriptors for shirt, shorts, legs and shoes including texture."""
    # Distinguish shorts from legs even when teammates wear identical tops.
    regions = np.array([5, 11, 16, 23])[:, None] + np.arange(7)
    region_weights = np.sqrt(np.array([.34, .26, .26, .14], np.float32))
    result = np.zeros((valid.size, 4 * 32), np.float32)
    ids = np.flatnonzero(valid)
    for start in range(0, len(ids), 1024):
        batch = ids[start:start + 1024]
        # Gather just the four patches, including their overlapping rows.
        tick, slot = np.unravel_index(batch[:, None, None], valid.shape)
        pixels = crops[tick, slot, regions, 3:13].reshape(-1, 70, 3)
        desc = _histograms(pixels)
        result[batch] = (desc.reshape(-1, 4, 32) * region_weights[None, :, None]).reshape(-1, 128)
    return result.reshape(*valid.shape, -1)


def _geometry(boxes, near, refs):
    """Infer camera depth bands in pixels from matched examples on both sides."""
    t, slot, p = np.asarray(refs).T
    sample = boxes[t, slot]
    side = near[t, p]
    heights = sample[:, 3] - sample[:, 1]
    # Head heights are comparatively stable in a level endline camera. Use
    # height as a second depth cue to tolerate jumps that lift both feet.
    level = np.median(sample[:, 1])
    height = np.maximum(1, boxes[..., 3] - boxes[..., 1])
    depth = .64 * (boxes[..., 3] - level) + .36 * height
    depth_ref = depth[t, slot]
    mid = np.median(heights)
    front = np.median(depth_ref[side]) if side.any() else mid * 1.8
    back = np.median(depth_ref[~side]) if (~side).any() else mid / 1.8
    spread = max(front - back, .33 * mid)
    split = (front + back) * .5
    relative = (depth - split) / spread
    # The two bands overlap at the net. Avoid hard exclusions there or while
    # diving. Distinguish tiny people on neighboring courts from back row.
    penalty = np.stack([np.clip((relative + .15) * .56, 0, .59),
                        np.clip((.15 - relative) * .56, 0, .59)], axis=-1)
    plausible = (height > .42 * np.percentile(heights, 10)) & (height < 3.1 * heights.max())
    plausible &= depth > .25 * back
    common = (.14 * (1 - np.clip(boxes[..., 4], 0, 1))
              + .35 * np.clip(1.5 - height / max(1, back) * 1.6, 0, 1))
    # A court narrows with distance. Penalize bystanders outside a broad
    # angular margin while retaining players chasing a ball near the camera.
    cx = (boxes[..., 0] + boxes[..., 2]) * .5
    center = .5 * (480 + np.median(cx[t, slot]))
    lateral = np.abs(cx - center) / np.maximum(1, (height + depth) * .5)
    common += .24 * np.clip(lateral - max(4., np.percentile(lateral[t, slot], 95)), 0, 2.)
    return plausible, penalty, common


def _filter_background(boxes, crops, valid, cuts, ticks, refs):
    """Remove scenery before appearance pooling, preserving matched roster boxes."""
    boundaries = cuts | (ticks[1:] != ticks[:-1])
    remove = recurring_background(boxes, crops, valid & ticks[:, None], boundaries)
    t, j, _ = np.asarray(refs).T
    remove[t, j] = False
    valid &= ~remove
    return remove.any(1) if remove.any() else None


def _gallery_cost(appearance, embeddings, refs, near, valid, *, filtered=None):
    """Keep several views per identity, discounting examples from the opposite end."""
    t, j, p = np.asarray(refs).T
    gallery = appearance[t, j]
    side = near[t, p]
    members = {player: p == player for player in np.unique(p)}
    has_other_side = np.zeros(len(p), bool)
    for mask in members.values():
        has_other_side[mask] = side[mask].any() and not side[mask].all()
    if embeddings is not None:
        vectors = _unit(np.asarray(embeddings[t, j], np.float32))
        available = (vectors * vectors).sum(1) > .5
    cost = np.full((*valid.shape, near.shape[1]), 3., np.float32)
    rows, cols = np.nonzero(valid)
    for start in range(0, len(rows), 4096):
        a, b = rows[start:start+4096], cols[start:start+4096]
        dist = np.sqrt(np.maximum(0., 1 - appearance[a, b] @ gallery.T))
        if embeddings is not None:
            query = _unit(np.asarray(embeddings[a, b], np.float32))
            visual = np.sqrt(np.maximum(0., 1 - query @ vectors.T))
            usable = (query * query).sum(1)[:, None] > .5
            dist = np.where(usable & available, .55 * dist + .45 * visual, dist)
        dist += .075 * ((near[a[:, None], p] != side) & has_other_side)
        for player, mask in members.items():
            views = dist[:, mask]
            best = views.min(1)
            if filtered is not None and views.shape[1] > 1:
                # Removing a false competitor can reshuffle lookalike teammates.
                # At those ticks, ask a second reference to corroborate the best.
                check = filtered[a]
                second = np.partition(views[check], 1, axis=1)[:, 1]
                best[check] += .1 * (second - best[check])
            cost[a, b, player] = best
    return cost


def _assign(cost, boxes, links, near):
    """Bidirectional one-to-one matching, carrying short gaps across occlusion."""
    if (_kernels is not None and cost.dtype == boxes.dtype == np.float32
            and near.dtype == np.bool_ and _typed_links(links)):
        return _kernels.assign(cost, boxes, links, near)
    n, slots, players = cost.shape
    previous, following, past, future = links
    out = np.full((n, players), -1, np.int32)
    # Both a track link and the last actual location carry evidence. The
    # latter bridges detector dropouts, but expires quickly after a cut.
    reverse = np.zeros_like(cost)
    center = (boxes[..., :2] + boxes[..., 2:4]) * .5
    heights = np.maximum(1, boxes[..., 3] - boxes[..., 1])
    matrix = np.full((players, slots + players), .65, np.float32)
    for order, neighbors, trust in ((range(n-1, -1, -1), following, future),
                                    (range(n), previous, past)):
        vote = np.zeros((slots, players), np.float32)
        age = np.full(players, 10, np.int32)
        last = np.zeros((players, 2), np.float32)
        velocity = np.zeros_like(last)
        scale = np.ones(players, np.float32)
        for t in order:
            age += 1
            if t != order.start:
                age[near[t] != near[t-order.step]] = 10
            expected = last + velocity * np.minimum(age, 3)[:, None]
            delta = center[t, :, None] - expected
            distance = np.sqrt(delta[..., 0]**2 + .7 * delta[..., 1]**2)
            radius = (.17 + .11 * age) * (scale + heights[t, :, None]) * .5
            spatial = .14 / (1 + (distance / radius)**2) * np.maximum(0, 1.15 - age * .15)
            continuity = vote[neighbors[t]] * trust[t, :, None] + spatial
            matrix[:, :slots] = (cost[t] - reverse[t] - continuity).T
            i, j = linear_sum_assignment(matrix)
            keep = j < slots
            i, j = i[keep], j[keep]
            vote.fill(0)
            vote[j, i] = .09
            if order.step < 0:
                reverse[t] = continuity
            else:
                out[t, i] = j
            shift = center[t, j] - last[i]
            reliable = (age[i] == 1) & ((shift * shift).sum(-1) < (.45 * scale[i])**2)
            velocity[i] = np.where(reliable[:, None], .55 * shift + .45 * velocity[i], 0)
            last[i] = center[t, j]
            scale[i] = heights[t, j]
            age[i] = 0
    return out


def _formation_cost(boxes, near, refs):
    """Bounded distance from each player's usual zone on each end of the court."""
    t, j, players = np.asarray(refs).T
    cx = (boxes[..., 0] + boxes[..., 2]) * .5
    bottom = boxes[..., 3]
    height = np.maximum(1, bottom - boxes[..., 1])
    result = np.zeros((*boxes.shape[:2], near.shape[1]), np.float32)
    for player in np.unique(players):
        for side in (False, True):
            mask = (players == player) & (near[t, players] == side)
            if mask.sum() < 2:
                continue
            index = (t[mask], j[mask])
            h = np.median(height[index])

            # Median absolute deviation adapts to rotation and roaming, with
            # a minimum spread proportional to the player's apparent size.
            def distance(feature, scale):
                center = np.median(feature[index])
                mad = np.median(np.abs(feature[index] - center))
                z = (feature - center) / max(scale * h, 2 * mad, 1.)
                return 1 - np.exp(-.5 * z * z)

            depth = .68 * distance(bottom, .18) + .32 * distance(height, .20)
            cost = .67 * depth + .33 * distance(cx, .9)
            active = near[:, player] == side
            result[active, :, player] = cost[active]
    return result


def track_players(boxes: np.ndarray, crops: np.ndarray, anchors: Sequence[Anchor],
                  player_count: int, *, near: np.ndarray,
                  embeddings: np.ndarray | None = None, formation_weight: float = 0.,
                  motion_ticks: np.ndarray | None = None, window=DEFAULT_WINDOW,
                  background_ticks: np.ndarray | None = None,
                  roster_appearance: RosterAppearance | None = None) -> np.ndarray:
    """Return int32 detection slots per tick and player, or -1 if unassigned.

    Input detections use [time, slot, xyxy + confidence] at 960x540 and
    corresponding 32x16 uint8 BGR crops. Anchors are (tick, player index, xyxy).
    near[t,p] indicates the team on the camera side at tick t. Optional
    per-detection embedding vectors should encode visual appearance only.
    A positive formation_weight favors typical positions when a player has
    at least two references on that side. Zero disables this prior.
    Pass a boolean valid-tick mask as motion_ticks to refine 2s or 4s assignments.
    Independently pass background_ticks to reject recurring scenery on valid ticks.
    Pass roster_appearance to learn identity differences from the lineup.
    """
    near = np.asarray(near, bool)
    if roster_appearance is not None:
        roster_appearance.validate(boxes)
        if player_count not in (4, 8) or not np.all(near.sum(1) == player_count // 2):
            raise ValueError("Single-view appearance requires two or four players per side")
    if background_ticks is not None and (background_ticks.shape != (len(boxes),)
                                         or background_ticks.dtype != bool):
        raise ValueError("Background filtering requires a boolean valid-tick mask")
    if motion_ticks is not None and (player_count not in (4, 8) or motion_ticks.shape != (len(boxes),)
                                     or motion_ticks.dtype != bool):
        raise ValueError("Motion refinement requires four or eight players and a valid-tick mask")
    if not np.isfinite(formation_weight) or formation_weight < 0:
        raise ValueError("Expected a finite nonnegative formation weight")
    if (boxes.ndim != 3 or boxes.shape[-1] != 5 or player_count < 0
            or near.shape != (len(boxes), player_count)
            or crops.shape != (*boxes.shape[:2], 32, 16, 3) or crops.dtype != np.uint8
            or (embeddings is not None and (embeddings.ndim != 3
                                            or embeddings.shape[:2] != boxes.shape[:2]))):
        raise ValueError("Invalid detection, crop, side schedule or embedding shape")
    anchors = list(anchors)
    for t, p, rect in anchors:
        if (not 0 <= t < len(boxes) or not 0 <= p < player_count or len(rect) != 4
                or not np.isfinite(rect).all() or rect[2] <= rect[0] or rect[3] <= rect[1]):
            raise ValueError("Invalid roster anchor")
    empty = np.full(near.shape, -1, np.int32)
    if not anchors or not boxes.shape[1]:
        return empty
    valid = (np.isfinite(boxes).all(-1) & (boxes[..., 4] > 0)
             & (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1]))
    # Detector slots are padded with zeros. Avoid allocating descriptors and
    # pairwise matching costs for the unused tail, preserving slot indices.
    occupied = np.flatnonzero(valid.any(0))
    if not len(occupied):
        return empty
    width = occupied[-1] + 1
    valid, boxes = valid[:, :width], boxes[:, :width]
    boxes = np.where(valid[..., None], boxes, 0).astype(np.float32)
    refs = list(_anchor_matches(boxes, valid, anchors))
    if not refs:
        return empty
    plausible, sides, common = _geometry(boxes, near, refs)
    valid &= plausible
    cuts = np.any(near[1:] != near[:-1], axis=1)
    if roster_appearance is not None:
        cuts |= roster_appearance.valid[1:] != roster_appearance.valid[:-1]
    if motion_ticks is not None:
        cuts |= motion_ticks[1:] != motion_ticks[:-1]
        # A server waiting at the edge or a distant player can also be
        # stationary. Leave the detection available to strong identity evidence.
        common += .18 * stationary_background(boxes, valid, cuts)
    filtered = None
    if background_ticks is not None:
        filtered = _filter_background(boxes, crops, valid, cuts, background_ticks, refs)
    t, j, p = np.asarray(refs).T
    valid[t, j] = True
    raw = _appearance(crops, valid)
    links = _track_links(boxes, valid, raw)
    # A side change can coincide with a camera cut. Never pass an anchor
    # constraint into the next period via the player in the old location.
    links[2][1:][cuts] = 0
    links[3][:-1][cuts] = 0
    # Pool longer over reliable links than over fast or uncertain movement.
    for weight in links[2:]:
        weight *= .959 / .91
    appearance = _unit(_smooth(raw, links))
    cost = _gallery_cost(appearance, embeddings, refs, near, valid, filtered=filtered)
    del raw
    if roster_appearance is not None:
        exact = _exact(refs, boxes, anchors)
        features = _pool(roster_appearance.landmarks[:, :width], roster_appearance.pose[:, :width],
                         valid, links)
        adjustment = _roster_adjustment(features, appearance, exact, valid, roster_appearance.valid, near)
        if adjustment is not None:
            cost += adjustment
        del features, adjustment
    del appearance
    geometry = np.where(near[:, None], sides[..., 1:2], sides[..., :1])
    mass = _smooth(np.ones((*valid.shape, 1), np.float32), links)
    side_cost = .26 * geometry + .74 * _smooth(geometry, links) / mass
    pins = np.zeros_like(cost)
    pins[t, j, p] = 1.
    pin_bonus = np.minimum(_smooth(pins, links), 1.) * .38
    if formation_weight:
        cost += side_cost + common[..., None] - pin_bonus
        cost += formation_weight * _formation_cost(boxes, near, refs)
    else:
        # Preserve the original floating-point ordering for unweighted runs.
        cost += common[..., None]
        cost += side_cost
        cost -= pin_bonus
    cost[~valid] = 3.
    cost[t, j, p] = -2.
    if motion_ticks is None:
        return _assign(cost, boxes, links, near)
    return _motion_assign(cost, boxes, links, near, valid, cuts, motion_ticks, window)


def _motion_assign(cost, boxes, links, near, valid, cuts, motion_ticks, window):
    """Refine one appearance view without changing its anchors or admissible slots."""
    # Split both passes at exclusions so even the short-range assignment
    # state cannot carry an identity from one side of an ignored span to the other.
    ids = np.full(near.shape, -1, np.int32)
    bounds = np.r_[0, np.flatnonzero(cuts) + 1, len(boxes)]
    for lo, hi in zip(bounds, bounds[1:]):
        if not motion_ticks[lo]:
            continue
        s = slice(lo, hi)
        local = tuple(link[s] for link in links)
        initial = _assign(cost[s], boxes[s], local, near[s])
        adjustment = motion_cost(boxes[s], initial, window)
        # Roster anchors and rejected detector slots remain authoritative.
        adjustment[(cost[s] == -2.) | ~valid[s, :, None]] = 0
        proposed = _assign(cost[s] + adjustment, boxes[s], local, near[s])
        selected = select_paths(boxes[s], cost[s], initial, proposed, window)
        ids[s] = drop_excursions(boxes[s], cost[s], selected)
    return ids


def recover_tracks(boxes: np.ndarray, ids: np.ndarray, *, near: np.ndarray,
                   max_gap: int = 5, pad: float = .05,
                   valid_ticks: np.ndarray | None = None) -> np.ndarray:
    """Return per-player xyxy + score, interpolating short bounded gaps only.

    The original ids remain the authority for measured slots, poses and crops.
    ids == -1 and output score > 0 denotes interpolation. Zero rows are missing.
    max_gap is in 10 Hz ticks and pad is the fractional expansion on each edge.
    Excluded ticks cannot be interpolation endpoints or part of a bridge.
    """
    near = np.asarray(near, bool)
    if (boxes.ndim != 3 or boxes.shape[-1] != 5 or ids.ndim != 2
            or len(ids) != len(boxes) or near.shape != ids.shape
            or not np.issubdtype(ids.dtype, np.signedinteger)
            or np.any((ids < -1) | (ids >= boxes.shape[1]))
            or not isinstance(max_gap, (int, np.integer)) or max_gap < 0
            or not np.isfinite(pad) or pad < 0):
        raise ValueError("Invalid track shapes, detection index or gap recovery settings")
    if valid_ticks is not None:
        if valid_ticks.shape != (len(ids),) or valid_ticks.dtype != bool:
            raise ValueError("Expected a boolean tick mask")
        ids = np.where(valid_ticks[:, None], ids, -1)
    tracks = np.zeros((*ids.shape, 5), np.float32)
    rows, players = np.nonzero(ids >= 0)
    tracks[rows, players] = boxes[rows, ids[rows, players]]
    for p in range(ids.shape[1]):
        ticks = np.flatnonzero(ids[:, p] >= 0)
        gap = np.diff(ticks) - 1
        keep = (gap >= 1) & (gap <= max_gap)
        if not np.any(keep):
            continue
        left, right = ticks[:-1][keep], ticks[1:][keep]
        a, b = tracks[left, p], tracks[right, p]
        h, k = a[:, 3] - a[:, 1], b[:, 3] - b[:, 1]
        shift = .5 * np.linalg.norm(a[:, :2] + a[:, 2:4] - b[:, :2] - b[:, 2:4], axis=1)
        # Reject side changes and implausible jumps in scale or position.
        cuts = near[1:, p] != near[:-1, p]
        if valid_ticks is not None:
            cuts |= valid_ticks[1:] != valid_ticks[:-1]
        period = np.cumsum(np.r_[False, cuts])
        plausible = period[left] == period[right]
        plausible &= np.maximum(h, k) < 2.1 * np.minimum(h, k)
        plausible &= shift < (.4 + .19 * (right-left)) * .5 * (h+k)
        for lag in range(1, int(gap[keep].max()) + 1):
            use = plausible & (left+lag < right)
            tick = left[use] + lag
            w = lag / (right[use]-left[use])[:, None]
            tracks[tick, p] = a[use] * (1-w) + b[use] * w
            tracks[tick, p, 4] *= .5
    if pad:
        extent = tracks[..., 2:4] - tracks[..., :2]
        tracks[..., :2] = np.maximum(0, tracks[..., :2] - extent * pad)
        tracks[..., 2:4] = np.minimum([960, 540], tracks[..., 2:4] + extent * pad)
    return tracks


def predict_tracks(boxes: np.ndarray, crops: np.ndarray, anchors: Sequence[Anchor],
                   player_count: int, *, near: np.ndarray, max_gap: int = 5,
                   pad: float = .05, formation_weight: float = 0.,
                   motion_ticks: np.ndarray | None = None, window=DEFAULT_WINDOW,
                   background_ticks: np.ndarray | None = None,
                   roster_appearance: RosterAppearance | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return raw slot indices [T,P] and recovered 960x540 boxes [T,P,5]."""
    ids = track_players(boxes, crops, anchors, player_count, near=near,
                        formation_weight=formation_weight, motion_ticks=motion_ticks, window=window,
                        background_ticks=background_ticks, roster_appearance=roster_appearance)
    return ids, recover_tracks(boxes, ids, near=near, max_gap=max_gap, pad=pad, valid_ticks=motion_ticks)
