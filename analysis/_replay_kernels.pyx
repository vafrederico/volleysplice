# cython: language_level=3
# distutils: extra_compile_args = -ffp-contract=off

"""Optional typed loops for the replay roster. Keep the SciPy assignment solver."""
from libc.math cimport sqrt
from libc.stdint cimport int64_t
import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(const float[:, :, :] cost, boxes, links, const unsigned char[:, :] near):
    """Mirror contact_identity._assign, preserving float32 state and double spatial math."""
    cdef int n = cost.shape[0], slots = cost.shape[1], players = cost.shape[2]
    cdef int t, p, s, j, step, start, end, age
    cdef float dx, dy, limit, carry, diff
    cdef double ex, ey, x, y, distance, radius, spatial, continuity
    cdef const float[:, :, :] center = (boxes[..., :2] + boxes[..., 2:4]) * .5
    cdef const float[:, :] heights = np.maximum(1, boxes[..., 3] - boxes[..., 1])
    cdef float[:, :, :] reverse = np.zeros((n, slots, players), np.float32)
    output = np.full((n, players), -1, np.int32)
    cdef int[:, :] out = output
    matrix = np.full((players, slots + players), .65, np.float32)
    cdef float[:, :] scores = matrix
    cdef const int[:, :] neighbors
    cdef const float[:, :] trust
    cdef float[:, :] last, velocity, vote
    cdef float[:] scale
    cdef int[:] ages
    cdef const int64_t[:] selected
    for step in (-1, 1):
        if step < 0:
            start, end = n - 1, -1
            neighbors, trust = links[1], links[3]
        else:
            start, end = 0, n
            neighbors, trust = links[0], links[2]
        vote = np.zeros((slots, players), np.float32)
        ages = np.full(players, 10, np.int32)
        last = np.zeros((players, 2), np.float32)
        velocity = np.zeros((players, 2), np.float32)
        scale = np.ones(players, np.float32)
        t = start
        while t != end:
            for p in range(players):
                age = ages[p] + 1
                if t != start and near[t, p] != near[t-step, p]:
                    age = 10
                ages[p] = age
                ex = last[p, 0] + <double>velocity[p, 0] * min(age, 3)
                ey = last[p, 1] + <double>velocity[p, 1] * min(age, 3)
                for s in range(slots):
                    x, y = center[t, s, 0] - ex, center[t, s, 1] - ey
                    distance = sqrt(x*x + .7 * (y*y))
                    radius = (.17 + .11 * age) * (scale[p] + heights[t, s]) * .5
                    spatial = .14 / (1 + (distance / radius)**2) * max(0., 1.15 - age * .15)
                    carry = vote[neighbors[t, s], p] * trust[t, s]
                    continuity = carry + spatial
                    diff = cost[t, s, p] - reverse[t, s, p]
                    scores[p, s] = diff - continuity
                    if step < 0:
                        reverse[t, s, p] = continuity
            # The rectangular solve returns every row in player order.
            selected = linear_sum_assignment(matrix)[1]
            vote[:, :] = 0
            for p in range(players):
                j = selected[p]
                if j >= slots:
                    continue
                vote[j, p] = .09
                if step > 0:
                    out[t, p] = j
                dx = center[t, j, 0] - last[p, 0]
                dy = center[t, j, 1] - last[p, 1]
                limit = <float>.45 * scale[p]
                if ages[p] == 1 and dx*dx + dy*dy < limit*limit:
                    velocity[p, 0] = <float>.55 * dx + <float>.45 * velocity[p, 0]
                    velocity[p, 1] = <float>.55 * dy + <float>.45 * velocity[p, 1]
                else:
                    velocity[p, 0] = velocity[p, 1] = 0
                last[p, 0], last[p, 1] = center[t, j, 0], center[t, j, 1]
                scale[p], ages[p] = heights[t, j], 0
            t += step
    return output


def smooth(const float[:, :, :] features, links):
    """Accumulate links in the original order with two rows for backward state."""
    cdef const int[:, :] previous = links[0], following = links[1]
    cdef const float[:, :] past = links[2], future = links[3]
    cdef int n = features.shape[0], slots = features.shape[1], width = features.shape[2]
    cdef int t, s, i, k
    cdef float contribution
    result = np.array(features, copy=True)
    cdef float[:, :, :] total = result
    cdef float[:, :] right = np.array(features[n-1], copy=True)
    cdef float[:, :] update = np.empty((slots, width), np.float32)
    for t in range(1, n):
        for s in range(slots):
            i = previous[t, s]
            for k in range(width):
                total[t, s, k] += past[t, s] * total[t-1, i, k]
    for t in range(n-2, -1, -1):
        for s in range(slots):
            i = following[t, s]
            for k in range(width):
                contribution = future[t, s] * right[i, k]
                total[t, s, k] += contribution
                update[s, k] = features[t, s, k] + contribution
        right, update = update, right
    return result


def histograms(const unsigned char[:, :, :] hsv, const unsigned char[:, :] gray):
    """Accumulate the three weighted histograms for each 7 by 10 pixel patch."""
    cdef int i, j, col, h, s, v, tone, edge, weight
    counts = np.zeros((hsv.shape[0], 32), np.int32)
    cdef int[:, :] bins = counts
    for i in range(hsv.shape[0]):
        for j in range(70):
            col = j % 10
            weight = min(col + 1, 10 - col)
            h, s, v = hsv[i, j, 0], hsv[i, j, 1], hsv[i, j, 2]
            tone = v // 43 if s < 57 or v < 54 else 6 + (h + 7) % 180 // 15
            edge = abs(<int>gray[i, j] - gray[i, j-1]) if col else 0
            if j >= 10:
                edge += abs(<int>gray[i, j] - gray[i, j-10])
            bins[i, tone] += weight
            bins[i, 18 + v // 32] += weight
            bins[i, 26 + min(edge // 18, 5)] += weight
    # Seven rows of weights 1, 2, 3, 4, 5, 5, 4, 3, 2, 1. Match _hist's float64 sqrt.
    desc = np.sqrt(counts / 210).astype(np.float32)
    desc[:, :18] *= .78
    desc[:, 18:26] *= .55
    desc[:, 26:] *= .30
    return desc
