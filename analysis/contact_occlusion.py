"""Offline motion evidence for Replay, on the 10 Hz detection grid."""

import numpy as np


DEFAULT_WINDOW = (25, 25)  # past and future ticks, respectively


def window_ticks(seconds):
    """Convert seconds without silently rounding a CLI experiment to another window."""
    if len(seconds) != 2 or any(not np.isfinite(x) or x <= 0 or not (10. * x).is_integer()
                                for x in seconds):
        raise ValueError("Use positive before and after times in multiples of 0.1 seconds")
    return tuple(int(10 * x) for x in seconds)


def stationary_background(boxes, valid, cuts):
    """Find recurring weak or edge-clipped boxes before they seed a trajectory.

    A spectator can make an excellent stationary track. Require repeated
    observations at almost the same location and scale over multiple seconds.
    A clear, full-body detection is never rejected for standing still.
    """
    suspect = valid & ((boxes[..., 4] < .40) | (boxes[..., 0] <= 2) | (boxes[..., 2] >= 958))
    t, j = np.nonzero(suspect)
    center = (boxes[..., :2] + boxes[..., 2:4]) * .5
    height = boxes[..., 3] - boxes[..., 1]
    period = np.cumsum(np.r_[False, cuts])
    hits = np.zeros(len(t), np.uint8)
    for lag in range(10, 61, 10):
        for step in (-lag, lag):
            other = t + step
            use = np.flatnonzero((other >= 0) & (other < len(boxes)))
            a, b, slot = t[use], other[use], j[use]
            size = height[a, slot, None]
            dx, dy = np.moveaxis(center[a, slot, None] - center[b], -1, 0)
            same = (suspect[b] & (np.abs(height[b] - size) < .15 * size)
                    & (dx*dx + dy*dy < (.08 * size)**2))
            hits[use] += same.any(1) & (period[a] == period[b])
    background = np.zeros_like(valid)
    background[t, j] = hits >= 6
    return background


def recurring_background(boxes, crops, valid, cuts):
    """Identify weak detections that repeatedly show the same fixed scenery.

    Foreground players can hide equipment for several seconds at a time. Look
    beyond the motion window for the same outline *and* pixels, without using
    any player's ID. Only compare within a continuous camera/validity period.
    """
    weak = valid & (boxes[..., 4] < .35)
    t, j = np.nonzero(weak)
    hits = np.zeros_like(weak, dtype=np.uint8)
    period = np.cumsum(np.r_[False, cuts])

    def matches(lag, tolerance, pixel_limit):
        stop = np.searchsorted(t, len(boxes) - lag)
        a, i = t[:stop], j[:stop]
        b = a + lag
        height = boxes[a, i, 3] - boxes[a, i, 1]
        # Check the left edge first to avoid building all pairs of image crops.
        row, k = np.nonzero(weak[b] & (period[a] == period[b])[:, None]
                            & (np.abs(boxes[a, i, None, 0] - boxes[b, :, 0]) < tolerance * height[:, None]))
        a, i, b = a[row], i[row], b[row]
        size = np.minimum(height[row], boxes[b, k, 3] - boxes[b, k, 1])
        same = np.max(np.abs(boxes[a, i, :4] - boxes[b, k, :4]), axis=1) < tolerance * size
        a, i, b, k = a[same], i[same], b[same], k[same]
        # A subsample of the original 32x16 BGR crop preserves spatial detail
        # that a clothing histogram discards. Empty crops are missing evidence.
        left, right = crops[a, i, ::2, ::2], crops[b, k, ::2, ::2]
        axes = (1, 2, 3)
        match = (left.any(axes) & right.any(axes)
                 & (np.abs(left.astype(np.int16) - right).mean(axes) < pixel_limit))
        return (a[match], i[match]), (b[match], k[match])

    # Brief glimpses between occlusions need finer sampling. Keep votes
    # at least ten seconds apart in each direction, as in the web tracker.
    next_lag = np.zeros((2, *weak.shape), np.int32)
    for lag in range(300, min(len(boxes), 3301), 10):
        earlier, later = matches(lag, .08, 12)
        for allowed, index in zip(next_lag, (earlier, later)):
            count = allowed[index] <= lag
            selected = index[0][count], index[1][count]
            hits[selected] += 1
            allowed[selected] = lag + 100
    fixed = hits >= 4
    if not fixed.any():
        return fixed
    # A passing player changes the pixels just as the equipment disappears.
    # Allow two ticks of jitter only at the same tightly matched outline.
    # Never propagate from these extra matches or through a cut.
    result = fixed.copy()
    for lag in (1, 2):
        earlier, later = matches(lag, .05, 32)
        for source, target in ((earlier, later), (later, earlier)):
            use = fixed[source]
            result[target[0][use], target[1][use]] = True
    return result


def _clear(box, measured):
    """Exclude overlapping bodies from the motion history, including partial boxes."""
    lo = np.maximum(box[:, :, None, :2], box[:, None, :, :2])
    hi = np.minimum(box[:, :, None, 2:4], box[:, None, :, 2:4])
    area = np.maximum(0, hi - lo).prod(-1)
    size = (box[..., 2:4] - box[..., :2]).prod(-1)
    overlap = area > .30 * np.minimum(size[:, :, None], size[:, None, :])
    overlap &= measured[:, None, :]
    overlap[:, np.arange(box.shape[1]), np.arange(box.shape[1])] = False
    return measured & ~overlap.any(-1) & (box[..., 4] >= .25)


def _project(center, height, clear, horizon):
    """Estimate motion from three clear samples preceding each tick, never the tick itself."""
    n, players = clear.shape
    tick = np.arange(n)[:, None]
    slot = np.arange(players)
    velocity = np.zeros_like(center)
    stable = np.zeros_like(clear)
    delta = np.diff(center, axis=0)
    linked = clear[1:] & clear[:-1] & ((delta * delta).sum(-1) < (.38 * height[:-1]) ** 2)
    stable[2:] = linked[1:] & linked[:-1]
    # Limit acceleration from a noisy centre (jump, dive or partial box).
    change = delta[1:] - delta[:-1]
    limit = .05 * height[1:-1, :, None]
    velocity[2:] = delta[:-1] + .6 * np.clip(change, -limit, limit)
    last = np.full((n, players), -1, np.int32)
    last[1:] = np.maximum.accumulate(np.where(stable[:-1], tick[:-1], -1), axis=0)
    age = tick - last
    active = (last >= 0) & (age <= horizon)
    # Damping avoids extrapolating a sprint at full speed for the whole gap.
    travel = (1 - .88 ** age) / .12
    prediction = center[last, slot] + velocity[last, slot] * travel[..., None]
    return prediction, height[last, slot], np.where(active, age, 0)


def motion_cost(boxes, ids, window=DEFAULT_WINDOW):
    """Re-score one uninterrupted court period from both trajectory endpoints.

    A missing player has no slot. Predictions can favor a plausible reappearance
    or penalize a distant one, but never become measurements or new anchors.
    """
    rows, players = np.nonzero(ids >= 0)
    box = np.zeros((*ids.shape, 5), np.float32)
    box[rows, players] = boxes[rows, ids[rows, players]]
    clear = _clear(box, ids >= 0)
    center = (box[..., :2] + box[..., 2:4]) * .5
    height = box[..., 3] - box[..., 1]
    observed = (boxes[..., :2] + boxes[..., 2:4]) * .5
    scale = boxes[..., 3] - boxes[..., 1]
    result = np.zeros((*boxes.shape[:2], ids.shape[1]), np.float32)
    for step, horizon in zip((1, -1), window, strict=True):
        predicted, size, age = _project(center[::step], height[::step], clear[::step], horizon)
        predicted, size, age = predicted[::step], size[::step], age[::step]
        # Uncertainty grows in body heights, so a distant player gets a
        # correspondingly smaller search area than a player near the camera.
        for start in range(0, len(ids), 512):
            s = slice(start, start + 512)
            elapsed = age[s, None, :]
            radius = (.15 + .075 * elapsed) * np.maximum(1, .5 * (size[s, None, :] + scale[s, :, None]))
            dx, dy = np.moveaxis(observed[s, :, None] - predicted[s, None, :], -1, 0)
            d2 = (dx * dx + .7 * dy * dy) / (radius * radius)
            weight = (elapsed > 0) * (1 - elapsed / (horizon + 1))
            result[s] += weight * (.16 * d2 / (4 + d2) - .08 / (1 + d2))
    return result


def select_paths(boxes, cost, initial, proposed, window=DEFAULT_WINDOW):
    """Keep a correction only if it improves the path through the disputed interval.

    Compare whole one-to-one assignments together. Choosing a different pass for
    each player could give two players the same detection. The original gallery
    cost is used here so a motion prediction cannot confirm itself.
    """
    changed = initial != proposed
    if not changed.any():
        return initial
    rows = np.arange(len(initial))[:, None]
    players = np.arange(initial.shape[1])

    def path_cost(ids):
        measured = ids >= 0
        # Missing costs the assignment's .65 plus .20 to discourage dropping
        # a player just to remove a difficult transition.
        score = np.where(measured, cost[rows, ids, players], .85)
        last = np.maximum.accumulate(np.where(measured, rows, -1), axis=0)
        t, p = np.nonzero(measured[1:])
        a = last[t, p]
        t += 1
        keep = (a >= 0) & (t - a <= max(window))
        t, p, a = t[keep], p[keep], a[keep]
        before, after = boxes[a, ids[a, p]], boxes[t, ids[t, p]]
        delta = .5 * (after[:, :2] + after[:, 2:4] - before[:, :2] - before[:, 2:4])
        height = .5 * (before[:, 3] - before[:, 1] + after[:, 3] - after[:, 1])
        radius = (.10 + .14 * (t - a)) * height
        penalty = .20 * np.log1p((delta * delta).sum(-1) / radius**2)
        # Count both boundary transitions, but charge an internal edge once.
        penalty[changed[t, p] & changed[a, p]] *= .5
        score[t, p] += penalty
        score[a, p] += penalty
        return np.where(changed, score, 0).sum(1)

    difference = path_cost(proposed) - path_cost(initial)
    prefix = np.r_[0., np.cumsum(difference, dtype=float)]
    edges = np.flatnonzero(np.diff(np.r_[False, changed.any(1), False]))
    result = initial.copy()
    for start, stop in edges.reshape(-1, 2):
        if prefix[stop] < prefix[start]:
            result[start:stop] = proposed[start:stop]
    return result


def drop_excursions(boxes, cost, ids):
    """Remove short out-and-back jumps within one uninterrupted court period.

    Both assignment passes can attach the same distant teammate to a missing
    player. Abstain between the two jumps and let track recovery interpolate.
    """
    for player, slots in enumerate(ids.T):
        ticks = np.flatnonzero(slots >= 0)
        b = boxes[ticks, slots[ticks]]
        center = .5 * (b[:, :2] + b[:, 2:4])
        height = b[:, 3] - b[:, 1]
        delta = np.diff(center, axis=0)
        jumps = np.flatnonzero((delta * delta).sum(1) >= (.5 * (height[:-1] + height[1:])) ** 2)
        skip = -1
        for a, b in zip(jumps, jumps[1:]):
            if a < skip or ticks[a + 1] - ticks[a] > 2 or b - a > 10:
                continue
            start, stop = ticks[a + 1], ticks[b + 1]
            if stop - start != b - a:  # Only a continuous run of detections.
                continue
            distance = np.linalg.norm(center[b + 1] - center[a])
            if distance > .35 * (height[b + 1] + height[a]):
                continue
            if np.any(cost[start:stop, :, player] == -2):
                continue
            slots[start:stop] = -1
            skip = b + 1
    return ids
