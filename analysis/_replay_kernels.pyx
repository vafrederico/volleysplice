# cython: language_level=3
# distutils: extra_compile_args = -ffp-contract=off

"""Optional typed loops for replay resizing and the roster."""
import cython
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


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def histograms(const unsigned char[:, :, :] hsv, const unsigned char[:, :] gray):
    """Accumulate the three weighted histograms for each 7 by 10 pixel patch."""
    if (hsv.shape[1] != 70 or hsv.shape[2] != 3 or gray.shape[0] != hsv.shape[0]
            or gray.shape[1] != 70):
        raise ValueError("Expected aligned HSV and grayscale patches of 70 pixels")
    # Seven rows of weights 1, 2, 3, 4, 5, 5, 4, 3, 2, 1. Each bin has
    # only 211 possible counts. Retain _hist's float64 sqrt and float32 scaling.
    roots = np.sqrt(np.arange(211) / 210).astype(np.float32)
    cdef const float[:, ::1] scale = np.stack((roots * .78, roots * .55, roots * .30))
    desc = np.empty((hsv.shape[0], 32), np.float32)
    cdef float[:, ::1] out = desc
    cdef int bins[32]
    cdef Py_ssize_t i
    cdef int j, col, h, s, v, tone, edge, weight
    for i in range(hsv.shape[0]):
        for j in range(32):
            bins[j] = 0
        for j in range(70):
            col = j % 10
            weight = min(col + 1, 10 - col)
            h, s, v = hsv[i, j, 0], hsv[i, j, 1], hsv[i, j, 2]
            tone = v // 43 if s < 57 or v < 54 else 6 + (h + 7) % 180 // 15
            edge = abs(<int>gray[i, j] - gray[i, j-1]) if col else 0
            if j >= 10:
                edge += abs(<int>gray[i, j] - gray[i, j-10])
            bins[tone] += weight
            bins[18 + v // 32] += weight
            bins[26 + min(edge // 18, 5)] += weight
        for j in range(18):
            out[i, j] = scale[0, bins[j]]
        for j in range(18, 26):
            out[i, j] = scale[1, bins[j]]
        for j in range(26, 32):
            out[i, j] = scale[2, bins[j]]
    return desc


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def resize_area(const unsigned char[:, :, ::1] frame, unsigned char[:, :, ::1] output):
    """Exact 15:8 ball and 15:4 motion area averages from a 960x540 BGR proxy.

    A group of 15 source pixels contributes to 8 or 4 output pixels.
    Along either axis, output k in the group has integer overlap weights
    (k, 8, 7-k) or (k, 4, 4, 4, 3-k). The weights sum to 15 per pass.
    The final divisor is odd, so rounding to nearest has no ties.
    """
    cdef int y, row, x, c, k, p, j, v
    cdef unsigned short temp[2880]
    cdef const unsigned char *a
    cdef const unsigned char *b
    cdef const unsigned char *d
    cdef unsigned char *out
    if (frame.shape[0] != 540 or frame.shape[1] != 960 or frame.shape[2] != 3
            or output.shape[2] != 3):
        raise ValueError("Expected a 540x960 BGR frame and three-channel output")
    # Sum vertically first so the inner loop runs over contiguous bytes.
    # Clamp the zero-weight outer taps at the two frame boundaries.
    if output.shape[0] == 288 and output.shape[1] == 512:
        with nogil:
            for y in range(288):
                k = y % 8
                row = y // 8 * 15 + 2*k
                a = &frame[max(row-1, 0), 0, 0]
                b = &frame[row, 0, 0]
                d = &frame[min(row+1, 539), 0, 0]
                for j in range(2880):
                    temp[j] = k*a[j] + 8*b[j] + (7-k)*d[j]
                out = &output[y, 0, 0]
                for x in range(64):
                    for k in range(8):
                        p = 45*x + 6*k
                        for c in range(3):
                            v = (k*temp[max(p-3, 0)+c] + 8*temp[p+c]
                                 + (7-k)*temp[min(p+3, 2877)+c])
                            out[24*x + 3*k + c] = (v + 112) // 225
    elif output.shape[0] == 144 and output.shape[1] == 256:
        with nogil:
            for y in range(144):
                k = y % 4
                row = y // 4 * 15 + 4*k
                a = &frame[max(row-1, 0), 0, 0]
                b = &frame[row, 0, 0]
                d = &frame[min(row+3, 539), 0, 0]
                for j in range(2880):
                    temp[j] = k*a[j] + 4*(b[j] + b[j+2880] + b[j+5760]) + (3-k)*d[j]
                out = &output[y, 0, 0]
                for x in range(64):
                    for k in range(4):
                        p = 45*x + 12*k
                        for c in range(3):
                            v = (k*temp[max(p-3, 0)+c] + 4*(temp[p+c] + temp[p+3+c] + temp[p+6+c])
                                 + (3-k)*temp[min(p+9, 2877)+c])
                            out[12*x + 3*k + c] = (v + 112) // 225
    else:
        raise ValueError("Expected a 512x288 or 256x144 output")
