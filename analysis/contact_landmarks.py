"""Pose-aligned appearance for offline roster assignment on crowded courts.

Use extract() with the same 10 Hz frames and detector slots as the pose
cache, or describe_frame() during decoding. Only an appearance summary is
retained for each detection. No contact times or rally labels are needed.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.special import softmax

from .contact_identity import (
    _appearance, _assign, _filter_background, _formation_cost, _gallery_cost, _geometry, _motion_assign, _unit,
)
from .contact_occlusion import stationary_background
from .contact_roster import _anchor_matches, _smooth, _track_links

DESCRIPTOR_SHAPE = (7, 13)

# Width and height as fractions of box height, with paired left and right
# patches for the shorts, knees and shoes.
_EXTENT = np.array([
    (.105, .085), (.17, .13), (.15, .10), (.15, .09),
    (.074, .096), (.074, .096), (.05, .095), (.05, .095),
    (.07, .053), (.07, .053),
], np.float32)
_AXIS = (np.arange(8, dtype=np.float32) - 3.5) / 8
_GRID = np.stack(np.meshgrid(_AXIS, _AXIS), -1)


def _describe(pixels):
    """Encode texture, brightness and chroma for each aligned 8x8 patch."""
    b, g, r = np.moveaxis(pixels.astype(np.float32), -1, 0)
    v = (r + b + g) / 3
    features = []
    for channel in (v * (1 / 46), (r - g) / (v + 60) * 16, (b - g) / (v + 60) * 15):
        features.extend([
            channel.mean((2, 3)), channel.std((2, 3)) * .75,
            channel[:, :, 2:6, 2:6].mean((2, 3)) * .65,
        ])
    features.extend(np.abs(np.diff(v, axis=j)).mean((2, 3)) / 34 for j in (2, 3))
    features.extend([(v < 46).mean((2, 3)), (v > 136).mean((2, 3))])
    result = np.stack(features, axis=-1).clip(-5, 7).astype(np.float32)
    # Averaging left and right makes a turn less likely to change identity.
    legs = result[:, 4:].reshape(len(result), 3, 2, 13)
    return np.concatenate([result[:, :4], legs.mean(2)], axis=1)


def describe_frame(image, boxes, pose):
    """Summarize one 960x540 BGR frame using COCO keypoints in pixel units."""
    if (image.shape != (540, 960, 3) or image.dtype != np.uint8
            or boxes.shape != (len(boxes), 5) or pose.shape != (len(boxes), 17, 3)):
        raise ValueError("Expected a 960x540 BGR frame with aligned boxes and poses")
    out = np.zeros((len(boxes), *DESCRIPTOR_SHAPE), np.float32)
    active = np.flatnonzero(boxes[:, 4] > 0)
    if not len(active):
        return out
    q = pose[active, :, :2].astype(np.float32, copy=False)
    scale = (boxes[active, 3] - boxes[active, 1]).clip(18).astype(np.float32)
    shoulders = (q[:, 5] + q[:, 6]) * .5
    hip = (q[:, 11] + q[:, 12]) * .5
    skull = .25 * (q[:, 3] + q[:, 4]) + .5 * q[:, 0]
    skull[:, 1] -= .04 * scale
    centers = np.stack([
        skull, .7 * shoulders + .3 * hip, .25 * shoulders + .75 * hip, hip,
        .65 * q[:, 11] + .35 * q[:, 13], .65 * q[:, 12] + .35 * q[:, 14],
        q[:, 13], q[:, 14], q[:, 15], q[:, 16],
    ], axis=1)
    centers[:, 8:, 1] += .017 * scale[:, None]
    sizes = scale[:, None, None] * _EXTENT
    points = centers[:, :, None, None] + sizes[:, :, None, None] * _GRID
    pixels = cv2.remap(image, points.reshape(-1, 8, 2), None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    out[active] = _describe(pixels.reshape(len(active), 10, 8, 8, 3))
    return out


def extract(frames, boxes, pose, *, out=None):
    """Consume one BGR frame per tick. A float32 memory map can serve as out."""
    if (boxes.ndim != 3 or boxes.shape[2] != 5
            or pose.shape != (*boxes.shape[:2], 17, 3)):
        raise ValueError("Expected aligned [T,N,5] boxes and [T,N,17,3] poses")
    shape = (*boxes.shape[:2], *DESCRIPTOR_SHAPE)
    if out is None:
        out = np.empty(shape, np.float32)
    if out.shape != shape or out.dtype != np.float32:
        raise ValueError("Expected float32 [T,N,7,13] output")
    for t, frame in zip(range(len(boxes)), frames, strict=True):
        out[t] = describe_frame(frame, boxes[t], pose[t])
    return out


def _batches(valid, size):
    t, j = np.nonzero(valid)
    for i in range(0, len(t), size):
        yield t[i:i + size], j[i:i + size]


def _stripes(crops):
    """Six narrow horizontal stripes retain even small differences in shirt hue."""
    # Vectorize over stripes and crops while summing each stripe's 30
    # pixels in the same float32 order as the original interleaved RGB.
    n = len(crops)
    pixels = crops[:, 2:32, 5:11].reshape(n, 6, 30, 3)
    b, g, r = np.ascontiguousarray(pixels.transpose(3, 2, 0, 1), dtype=np.float32)
    v = (b + g + r) / 3
    a = np.stack([v / 38, (r - g) / 7, (b - g) / 7], axis=-1)
    v = np.ascontiguousarray(v.transpose(1, 2, 0))
    # Linear percentiles on 30 values. Match NumPy's float32 difference
    # and float64 interpolation from the nearer endpoint at each rank.
    ordered = np.sort(v, axis=-1)
    low = ordered[..., 6] - (ordered[..., 6] - ordered[..., 5]).astype(np.float64) * (6 - .2 * 29)
    high = ordered[..., 23] + (ordered[..., 24] - ordered[..., 23]).astype(np.float64) * (.8 * 29 - 23)
    v = v.reshape(n, 6, 5, 6)
    return np.concatenate([
        a.mean(0), a.std(0) * .7,
        low[..., None] / 40, high[..., None] / 40,
        np.abs(np.diff(v, axis=2)).mean((2, 3))[..., None] / 20,
        np.abs(np.diff(v, axis=3)).mean((2, 3))[..., None] / 20,
    ], -1).reshape(n, 60)


def _distance(query, ref):
    sq = (query * query).sum(-1)[:, None] + (ref * ref).sum(-1) - 2 * (query @ ref.T)
    return np.sqrt(np.maximum(0, sq))


def _stripe_cost(boxes, crops, valid, refs, players):
    """Pool over short visual links, independently of the court-depth filter."""
    raw = _appearance(crops, valid)
    links = _track_links(boxes, valid, raw)
    coarse = _unit(_smooth(raw, links))
    del raw
    color = np.zeros((*valid.shape, 60), np.float32)
    for rc in _batches(valid, 512):
        color[rc] = _stripes(crops[rc])
    mass = _smooth(np.ones((*valid.shape, 1), np.float32), links)
    color = _smooth(color, links) / mass
    weights = np.tile([1., 1., 1., .65, .65, .65, .5, .5, .45, .45], 6)
    weights *= np.repeat([.55, 1.6, 1.6, .9, .6, .4], 10)
    color *= weights.astype(np.float32)
    np.clip(color, -5, 8, out=color)
    t, j, p = refs.T
    cost = np.full((*valid.shape, players), .8, np.float32)
    for a, b in _batches(valid, min(4096, max(1, 524288 // len(refs)))):
        rgb = _distance(color[a, b], color[t, j])
        hue = np.sqrt((1 - coarse[a, b] @ coarse[t, j].T).clip(0)) * 22
        for player in np.unique(p):
            mask = p == player
            cost[a, b, player] = (.055 * rgb[:, mask].min(1) + .012 * hue[:, mask].min(1))
    return np.minimum(cost, .8)


def _pool(marks, pose, valid, links):
    """Less certain joints contribute less to the running appearance template."""
    q = pose[..., 2]
    shoulder, hip = q[..., 5:7].mean(-1), q[..., 11:13].mean(-1)
    quality = np.stack([q[..., :5].max(-1), shoulder, shoulder, hip, hip,
                        q[..., 13:15].mean(-1), q[..., 15:17].mean(-1)], -1)
    weight = (.15 + quality) * valid[..., None]
    mass = _smooth(weight, links)
    weighted = (marks * weight[..., None]).reshape(*valid.shape, -1)
    out = _smooth(weighted, links).reshape(marks.shape)
    out /= np.maximum(.01, mass[..., None])
    return out


def _part_costs(features, valid, refs, players):
    """Score two views of each template, emphasizing legs or torso respectively."""
    t, j, p = refs.T
    ref = features[t, j]
    weights = np.array([[1.3, 1., 1., .8, 1., 1.4, 1.3],
                        [.5, 2.6, 2.6, .7, .8, .4, .3]], np.float32)
    weights /= weights.sum(1, keepdims=True)
    costs = np.ones((2, *valid.shape, players), np.float32)
    for a, b in _batches(valid, min(3072, max(1, 393216 // len(refs)))):
        q = features[a, b]
        distances = np.stack([_distance(q[:, k], ref[:, k]).clip(0, 6)
                              for k in range(7)], axis=-1)
        for cost, weight in zip(costs, weights):
            dist = distances @ weight
            for player in np.unique(p):
                cost[a, b, player] = dist[:, p == player].min(-1)
    for cost in costs:
        typical = np.median(cost[valid].min(-1))
        cost *= .28 / max(typical, 1e-5)
        np.minimum(cost, 1, out=cost)
    return costs


def _exact(refs, boxes, anchors):
    """Keep only high-overlap, same-tick matches for fine appearance templates."""
    lookup = {(t, p): rect for t, p, rect in anchors}
    keep = []
    for t, j, p in refs:
        if (t, p) not in lookup:
            continue
        a, b = np.asarray(lookup[t, p]), boxes[t, j, :4]
        overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
        union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap
        if overlap / max(1, union) > .39:
            keep.append((t, j, p))
    return np.asarray(keep, dtype=np.intp).reshape(-1, 3)


def _normalize(x):
    return x / np.maximum(x.sum(axis=-1, keepdims=True), 1e-6)


def _templates(features, base, visible, valid, votes):
    """Score each 12-second window with reliable examples from other windows."""
    t, j = np.nonzero(visible & valid[:, None])
    if not len(t) or t[-1] // 120 == t[0] // 120:
        return None
    x = features[t, j].reshape(len(t), -1)
    x = ((x - x.mean(0)) / np.maximum(x.std(0), .18)).clip(-3, 3)
    confidence = (votes[0][t, j] * votes[1][t, j]) ** 1.5
    confidence[confidence < .4] = 0
    posterior = np.zeros_like(base)
    # Three interleaved time folds keep each observation out of its own
    # template. Abstain when any roster member lacks reliable examples.
    folds = (t // 120) % 3
    for fold in range(3):
        query = folds == fold
        if not query.any():
            continue
        weights = confidence[~query]
        count = weights.sum(0)[:, None]
        if np.any(count < 1):
            continue
        train = x[~query]
        mean = (weights.T @ train) / count
        var = (weights.T @ (train ** 2)) / count - mean ** 2
        # Shrink diagonal variances toward one for rarely seen uniforms.
        inv = 1 / (.58 + .42 * np.maximum(var, .03))
        y = x[query]
        distance = ((y * y) @ inv.T - 2 * y @ (mean * inv).T
                    + ((mean ** 2) * inv - np.log(inv)).sum(1))
        index = (t[query], j[query])
        posterior[index] = softmax(-distance / 15 - base[index] * 13, axis=1)
    return posterior


def _template_maps(features, base, visible, valid, links, assignments):
    """Map a view's actor scores to identities supported by the same physical box."""
    # Use shorter visual links than the original tracker. Do not carry
    # agreement votes through ignored intervals or across changes of ends.
    cuts = valid[1:] != valid[:-1]
    short = links[:2] + tuple(a * (.91 / .959) for a in links[2:])
    short[2][1:][cuts] = 0
    short[3][:-1][cuts] = 0
    mass = _smooth(np.ones((*visible.shape, 1), np.float32), short)
    votes = []
    for ids in assignments:
        t, p = np.nonzero(ids >= 0)
        one = np.zeros_like(base)
        one[t, ids[t, p], p] = 1
        votes.append(_smooth(one, short) / mass)
    posterior = _templates(features, base, visible, valid, votes)
    if posterior is None:
        return None
    vote = _normalize((.12 + .5 * (votes[0] + votes[1])) * posterior)
    eye = np.eye(base.shape[-1], dtype=np.float32)
    result = []
    for ids in assignments:
        m = vote[np.arange(len(base))[:, None], ids.clip(0)]
        # Missing slots and unsupported observations retain their original
        # labels. Even a strong template keeps some of the model's own vote.
        blend = .8 * np.minimum(m.sum(-1, keepdims=True), 1) * (ids[..., None] >= 0)
        result.append(blend * _normalize(m) + (1 - blend) * eye)
    return tuple(result)


def combine(p_leg, p_torso, maps):
    """Fuse [T,2,P] actor probabilities for primary contacts and blocks.

    Apply only to actor probabilities. Average heat and action scores as usual.
    """
    if p_leg.shape != p_torso.shape or p_leg.ndim != 3 or p_leg.shape[1] != 2:
        raise ValueError("Expected two aligned actor probability arrays [T,2,P]")
    if maps is None:
        return .5 * (p_leg + p_torso)
    ticks, _, players = p_leg.shape
    if len(maps) != 2 or any(m.shape != (ticks, players, players) for m in maps):
        raise ValueError("Expected two aligned actor projections [T,P,P]")
    return _normalize((p_leg @ maps[0]) + (p_torso @ maps[1]))


def track_views(boxes, crops, pose, anchors, near, marks, *, templates=False, valid=None,
                motion_window=None, filter_background=False):
    """Return leg- and torso-weighted [T,P] slot indices. Missing slots are -1.

    Inputs share a 10 Hz grid. Anchors are (tick, player index, xyxy) on the
    960x540 image and near[t, p] selects the camera-side team. Crops are
    32x16 BGR, with landmarks from extract() in the same detector slot order.
    With templates=True, return a third item to pass to combine(). Optional
    valid[T] excludes ignored ticks from fitting the appearance templates.
    motion_window gives past and future horizons in ticks for both sixes views.
    """
    near = np.asarray(near, bool)
    if (boxes.ndim != 3 or boxes.shape[-1] != 5
            or crops.shape != (*boxes.shape[:2], 32, 16, 3) or crops.dtype != np.uint8
            or pose.shape != (*boxes.shape[:2], 17, 3)
            or marks.shape != (*boxes.shape[:2], *DESCRIPTOR_SHAPE)
            or near.ndim != 2 or len(near) != len(boxes) or not 2 <= near.shape[1] <= 12):
        raise ValueError("Invalid detection, crop, pose, descriptor or side schedule shape")
    players = near.shape[1]
    if motion_window is not None and (players != 12 or not np.all(near.sum(1) == 6)):
        raise ValueError("Paired motion refinement requires six players per side")
    timeline = np.ones(len(boxes), bool) if valid is None else np.asarray(valid)
    if timeline.shape != (len(boxes),) or timeline.dtype != bool:
        raise ValueError("Expected a boolean validity mask per tick")
    anchors = list(anchors)
    for t, p, rect in anchors:
        if (not 0 <= t < len(boxes) or not 0 <= p < players or len(rect) != 4
                or not np.isfinite(rect).all() or rect[2] <= rect[0] or rect[3] <= rect[1]):
            raise ValueError("Invalid roster anchor")

    def missing_views():
        empty = np.full(near.shape, -1, np.int32)
        return (empty, empty.copy(), None) if templates else (empty, empty.copy())

    visible = (np.isfinite(boxes).all(-1) & (boxes[..., 4] > 0)
               & (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1]))
    if not anchors or not visible.any():
        return missing_views()
    width = np.flatnonzero(visible.any(0))[-1] + 1
    visible = visible[:, :width]
    boxes = np.where(visible[..., None], boxes[:, :width], 0)
    refs = list(_anchor_matches(boxes, visible, anchors))
    if not refs:
        return missing_views()
    exact = _exact(refs, boxes, anchors)
    if len(exact):
        stripes = _stripe_cost(boxes, crops, visible, exact, players)

    plausible, sides, common = _geometry(boxes, near, refs)
    t, j, p = np.asarray(refs).T
    visible &= plausible
    cuts = np.any(near[1:] != near[:-1], axis=1)
    if motion_window is not None:
        cuts |= timeline[1:] != timeline[:-1]
        common += .18 * stationary_background(boxes, visible, cuts)
    filtered = None
    if filter_background:
        filtered = _filter_background(boxes, crops, visible, cuts, timeline, refs)
    visible[t, j] = True
    raw = _appearance(crops, visible)
    links = _track_links(boxes, visible, raw)
    links[2][1:][cuts] = 0
    links[3][:-1][cuts] = 0
    for weight in links[2:]:
        weight *= .959 / .91
    gallery = _gallery_cost(_unit(_smooth(raw, links)), None, refs, near, visible, filtered=filtered)
    del raw
    geometry = np.where(near[:, None], sides[..., 1:2], sides[..., :1])
    mass = _smooth(np.ones((*visible.shape, 1), np.float32), links)
    base = .26 * geometry + .74 * _smooth(geometry, links) / mass
    base += common[..., None]
    pins = np.zeros_like(base)
    pins[t, j, p] = 1
    base -= np.minimum(_smooth(pins, links), 1) * .38
    layout = _formation_cost(boxes, near, refs)
    if len(exact):
        features = _pool(marks[:, :width], pose[:, :width], visible, links)
        legs, torso = _part_costs(features, visible, exact, players)
        if not templates:
            del features
        # If a player only has a fallback anchor, keep the original gallery.
        missing = np.setdiff1d(np.arange(players), exact[:, 2])
        legs[..., missing] = torso[..., missing] = stripes[..., missing] = gallery[..., missing]
    else:
        legs = torso = stripes = gallery

    def assign(cost):
        cost[~visible] = 3.
        cost[t, j, p] = -2.
        if motion_window is not None:
            return _motion_assign(cost, boxes, links, near, visible, cuts, timeline, motion_window)
        return _assign(cost, boxes, links, near)

    first = assign(base + .55 * gallery + .16 * layout + .45 * legs)
    second = assign(base + .35 * gallery + .08 * layout + .35 * torso + .30 * stripes)
    if templates:
        maps = None
        if len(exact):
            del gallery, legs, torso, stripes, layout, pins, geometry
            maps = _template_maps(features, base, visible, timeline, links, (first, second))
        return first, second, maps
    return first, second
