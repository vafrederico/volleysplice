"""Recording-local appearance cues shared by the single and paired trackers."""

from dataclasses import dataclass

import numpy as np

from .contact_roster import _smooth

DESCRIPTOR_SHAPE = (7, 13)


@dataclass(frozen=True)
class RosterAppearance:
    """Pose-aligned descriptors, joint confidence and usable ticks for one recording."""

    landmarks: np.ndarray
    pose: np.ndarray
    valid: np.ndarray

    def validate(self, boxes):
        if self.landmarks is None:
            raise ValueError("Roster appearance requires observations generated with --roster-appearance")
        if (self.landmarks.shape != (*boxes.shape[:2], *DESCRIPTOR_SHAPE)
                or self.pose.shape != (*boxes.shape[:2], 17, 3)
                or self.valid.shape != (len(boxes),) or self.valid.dtype != bool):
            raise ValueError("Expected aligned appearance descriptors, poses and valid ticks")


def _batches(valid, size):
    t, j = np.nonzero(valid)
    for i in range(0, len(t), size):
        yield t[i:i + size], j[i:i + size]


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


def _roster_adjustment(features, appearance, exact, visible, timeline, near):
    """Fit a small kernel ridge classifier to this recording's lineup examples.

    Closest-example matching can confuse two players with similar shirts. Use
    all identities together to learn which combinations of pose-aligned patches
    and clothing histograms distinguish them. Do not train on predicted IDs.
    """
    active = visible & timeline[:, None]
    refs = exact[active[exact[:, 0], exact[:, 1]]]
    players = near.shape[1]
    counts = np.bincount(refs[:, 2], minlength=players)
    # If a teammate is underrepresented, boosting the others can make that
    # player disappear. Retain the original costs for that entire side.
    sparse = near[:, counts < 5]
    supported = np.where(near, ~sparse.any(1, keepdims=True), sparse.all(1, keepdims=True))
    if not supported.any():
        return None
    # Bound both the solve and the query matrices even for dense manual labels.
    if counts.max() > 32:
        keep = []
        for player, count in enumerate(counts):
            indices = np.flatnonzero(refs[:, 2] == player)
            keep.extend(indices[np.linspace(0, count - 1, min(count, 32), dtype=int)])
        refs = refs[sorted(keep)]
    t, j, p = refs.T
    parts = features.reshape(*visible.shape, -1)
    samples = np.concatenate((parts[t, j], appearance[t, j]), axis=1)
    # Floor the per-channel scales to avoid magnifying tiny color differences.
    scale = samples.std(0)
    scale[:parts.shape[2]] = scale[:parts.shape[2]].clip(.18)
    scale[parts.shape[2]:] = scale[parts.shape[2]:].clip(.028)
    center = samples.mean(0)
    train = ((samples - center) / scale).clip(-3, 3)

    def kernel(x):
        similarity = (x @ train.T) / train.shape[1]
        return similarity + .5 * similarity * similarity

    gram = kernel(train) + .35 * np.eye(len(train))
    weights = np.linalg.solve(gram, np.eye(players)[p]).astype(np.float32)
    adjustment = np.zeros((*visible.shape, players), np.float32)
    for a, b in _batches(active, 4096):
        x = np.concatenate((parts[a, b], appearance[a, b]), axis=1)
        scores = (kernel(((x - center) / scale).clip(-3, 3)) @ weights).clip(-.2, 1.)
        # A uniform bonus makes a weak detection too appealing relative to
        # leaving a slot missing. Give most of the weight to separating IDs.
        adjustment[a, b] = .4 * (.65 * scores.max(1, keepdims=True) - scores) * supported[a]
    return adjustment
