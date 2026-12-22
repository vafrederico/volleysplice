"""Camera-relative flight features from automatic ball detector peaks.

Use one detection every 100 ms, with the timeline starting at frame zero.
Each detection contains 12 peaks, strongest first, as (x, y, confidence)
in 960 by 540 coordinates. No roster, team schedule or contact labels enter
the tracker. The three-frame detector needs one neighboring tick on each
side, included by ticks() and clipped by features_from_peaks().

The first 12 columns form a compact model input. The remaining columns
describe six temporal phases and projected arcs at three time offsets.
Positive flightDepth indicates a ball traveling away from the camera.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

LO, HI = -15, 25


def _centers(starts_seconds):
    values = np.asarray(starts_seconds, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected a sequence of nonnegative finite seconds")
    return np.rint(10 * values).astype(np.int64)


def _window(window, offset):
    lo, hi = window
    if (any(not isinstance(i, (int, np.integer)) or isinstance(i, bool)
            for i in (lo, hi, offset)) or not lo <= offset <= hi or lo >= hi):
        raise ValueError("Expected ordered integer tick bounds containing the feature origin")
    return int(lo), int(hi)


def ticks(starts_seconds: Sequence[float], *, window=(LO, HI)) -> np.ndarray:
    """Sorted 10 Hz video ticks needed for all anchors, including triplet context."""
    lo, hi = _window(window, 0)
    points = _centers(starts_seconds)[:, None] + np.arange(lo - 1, hi + 2)
    return np.unique(points[points >= 0])


_PHASES = (("before", -11, -4), ("toss", -4, 1), ("launch", 1, 6),
           ("flight", 6, 11), ("arrival", 11, 16), ("after", 16, 22))
_PHASE_NAMES = ("coverage", "confidence", "height", "lateral", "rise",
                "inward", "speed", "lateralSpeed", "weightedHeight")
_ARC_NAMES = ("support", "depth", "trend", "lateralTrend", "slope",
              "horizontalSpeed", "drop", "inward", "quality")
_COMPACT = ("missing", "flightDepth", "flightTrend", "flightSlope", "inwardMotion",
            "speedLoss", "lateralSpeedLoss", "confidenceGain", "heightGain",
            "towardCenter", "earlyLateRise", "launchArrivalHeight")
# The compact prefix already includes depth and trend for the middle arc.
_EXTRA_ARC = [(i, j) for i in range(3) for j in range(len(_ARC_NAMES))
              if not (i == 0 and j in (1, 2))]
_ARC_AREAS = ("arc", "earlyArc", "lateArc")
NAMES = _COMPACT + tuple(
    f"{phase}_{name}" for phase, _, _ in _PHASES for name in _PHASE_NAMES
) + tuple(f"{_ARC_AREAS[i]}_{_ARC_NAMES[j]}" for i, j in _EXTRA_ARC)


def _track(samples):
    """Second-order Viterbi with an explicit missing state; never impute gaps."""
    n = len(samples)
    pts = np.zeros((n + 2, 5, 3))
    pts[2:, 1:] = samples[:, :4]
    xy, q = pts[:, :, :2], pts[:, :, 2]
    visible = q >= .09
    reward = np.where(visible, q - .22, -np.inf)
    reward[:, 0] = 0.
    # Shape [time, source, destination, dimension].
    velocity = xy[1:, None, :, :] - xy[:-1, :, None, :]
    speed = np.linalg.norm(velocity, axis=-1)
    allowed = visible[:-1, :, None] & visible[1:, None, :]
    jump = np.where(allowed, np.where(speed < 162, .0009 * speed, np.inf),
                    .25 * visible[1:, None, :])
    bend = np.linalg.norm(velocity[1:, None, :, :, :] - velocity[:-1, :, :, None, :], axis=-1)
    valid = allowed[1:, None, :, :] & allowed[:-1, :, :, None]
    bend_cost = np.where(valid, np.minimum(.65, .013 * np.maximum(0, bend - 12)), 0)
    utility = reward[2:, None, None, :] - jump[1:, None] - bend_cost
    score = np.full((5, 5), -np.inf)
    score[0, 0] = 0.
    links = []
    for u in utility:
        all_scores = score[:, :, None] + u
        links.append(all_scores.argmax(0))
        score = all_scores.max(0)
    j, k = np.unravel_index(score.argmax(), score.shape)
    out = np.zeros((n, 3))
    for i in reversed(range(n)):
        out[i] = pts[i + 2, k]
        j, k = links[i][j, k], j
    seen = out[:, 2] > 0
    out[~(np.r_[seen[1:], False] | np.r_[False, seen[:-1]])] = 0
    return out


def _phase(xyq):
    """Normalize heights and lateral distance by a third and quarter image.

    Velocities are in units of 40 pixels per 100 ms. Pairs with a missed ball
    contribute zero weight. Horizontal motion is invariant to camera mirroring.
    """
    xy, q = xyq[:, :2], xyq[:, 2]
    valid = q > 0
    if not valid.any():
        return np.zeros(len(_PHASE_NAMES))
    w = q ** 2
    h = (270 - xy[:, 1]) / 180
    side = np.abs(xy[:, 0] - 480) / 240
    dt = np.diff(xy, axis=0)
    velocity_weight = q[1:] * q[:-1]
    velocity_weight /= max(velocity_weight.sum(), 1e-8)
    return np.array([valid.mean(), q[valid].mean(), w @ h / w.sum(), w @ side / w.sum(),
                     -velocity_weight @ dt[:, 1] / 40,
                     -velocity_weight @ np.diff(side) * 6,
                     velocity_weight @ np.linalg.norm(dt, axis=-1) / 40,
                     velocity_weight @ np.abs(dt[:, 0]) / 40,
                     (w @ h) / len(q)])


_CENTERS = np.arange(1, 12)
_D = np.arange(-5, 6)
_DEPTH = np.array([-.09, -.05, 0., .05, .09])
_OFFSET = _D / (1 + _DEPTH[:, None] * _D)
_BASIS = np.stack((np.ones_like(_OFFSET), _OFFSET, _OFFSET * _D), axis=-1)


def _fit(A, pos, w):
    # A trajectory is x=a+b*t/(1+k*t), y=c+(d*t+e*t*t)/(1+k*t).
    # For positive k both horizontal velocity and apparent gravity decrease.
    # Ridge keeps empty or very short spans well defined. Their weight is zero.
    atw = np.swapaxes(A * w[..., None], -1, -2)
    co = np.linalg.solve(atw @ A + np.eye(A.shape[-1]) * 1e-5, atw @ pos)
    return co[..., 0], (A @ co)[..., 0]


def _arcs(track, sampled):
    """Fit all one-second spans to five possible relative depth changes.

    Reweight residuals once to limit the influence of false detections. Pool
    fits by support, visual quality and proximity to each expected flight time.
    """
    ids = _CENTERS[:, None] + _D - LO
    p = track[ids]
    quality = p[:, :, 2]
    w = quality ** 2
    good = (quality > 0).sum(axis=1) >= 6
    good &= sampled[ids].all(axis=1)
    if not good.any():
        return np.zeros((3, len(_ARC_NAMES)))
    xy = p[:, None, :, :2] - np.array([480, 270])
    w = w[:, None]
    weights = w
    for _ in range(2):
        x, fx = _fit(_BASIS[:, :, :2], xy[..., :1], weights)
        y, fy = _fit(_BASIS, xy[..., 1:], weights)
        err = (fx - xy[..., 0]) ** 2 + (fy - xy[..., 1]) ** 2
        weights = w / (1 + err / 110)
    denom = np.maximum(1e-6, w.sum(axis=-1))
    loss = (np.minimum(err, 400) * w).sum(axis=-1) / denom
    # Magnitude of vertical acceleration measured at the middle of each span.
    accel = 2 * (y[..., 2] - _DEPTH * y[..., 1])
    loss += 5 * np.maximum(0, 1 - accel) ** 2 + np.maximum(0, accel - 13) ** 2
    base = loss.min(axis=1)
    likelihood = np.exp((base[:, None] - loss) / 13)
    likelihood /= likelihood.sum(axis=1, keepdims=True)
    depth = likelihood @ (_DEPTH / .09)
    change = np.tanh((loss[:, 0] - loss[:, -1]) / 45)
    speed = np.abs(x[:, 2, 1])
    side = -np.sign(x[:, 2, 0]) * x[:, 2, 1]
    slope = -y[:, 2, 1] / 35
    dx = np.diff(p[:, :, 0], axis=1)
    pair = quality[:, :-1] * quality[:, 1:]
    def horizontal(s):
        return np.sum(np.abs(dx[:, s]) * pair[:, s], axis=1) / np.maximum(1e-6, pair[:, s].sum(axis=1))

    decay = (horizontal(slice(0, 5)) - horizontal(slice(5, 10))) / 25
    weight = np.exp(-base / 75) * good * quality.mean(axis=1)
    values = np.stack((depth, change, decay, slope, speed / 35,
                       np.clip(accel[:, 2] / 6, -2., 3.), side / 35, np.exp(-base / 75)), 1)
    out = []
    for center in (5, 2, 9):
        importance = np.exp(-.5 * ((_CENTERS - center) / (4.5 if center == 5 else 2.4)) ** 2)
        score = weight * importance
        out.append(np.r_[score.sum() / importance.sum(), score @ values / max(.05, score.sum())])
    return np.asarray(out)


def _row(center, peaks, bounds, lo, hi, offset):
    left, right = bounds
    data = np.zeros((hi - lo + 1, 12, 3))
    sampled = np.zeros(len(data), bool)
    grid = np.arange(center + lo, center + hi + 1)
    legal = np.flatnonzero(((grid - 1) / 10 >= left) & ((grid + 1) / 10 < right))
    if len(legal) == 0:
        return np.r_[1., np.zeros(len(NAMES) - 1)]
    for index in legal:
        tick = int(grid[index])
        if tick not in peaks:
            continue
        row = np.asarray(peaks[tick])
        if row.shape != (12, 3):
            raise ValueError("Malformed peaks")
        data[index] = row
        sampled[index] = True
    if not np.isfinite(data).all() or (data < 0).any() or (data > [960, 540, 1]).any():
        raise ValueError("Invalid coordinates or scores in peaks")
    # Use only the connected interval around the anchor. If triplet context
    # cannot fit at a boundary, use the closest admissible tick inside it.
    anchor = int(np.clip(offset - lo, legal[0], legal[-1]))
    if not sampled[anchor]:
        return np.r_[1., np.zeros(len(NAMES) - 1)]
    gap = np.flatnonzero(~sampled)
    if (gap < anchor).any():
        sampled[:gap[gap < anchor][-1] + 1] = False
    if (gap > anchor).any():
        sampled[gap[gap > anchor][0]:] = False
    data[~sampled] = 0
    # Fit on exactly the requested evidence. Keep the learned phase durations
    # and arc units fixed when shortening the window. Extra context can change
    # path selection, but cannot shift the feature clock unless requested.
    tracked = _track(data)
    path = np.zeros((HI - LO + 1, 3))
    observed = np.zeros(len(path), bool)
    first = max(lo, offset + LO)
    last = min(hi, offset + HI) + 1
    src = slice(first - lo, last - lo)
    dst = slice(first - offset - LO, last - offset - LO)
    path[dst] = tracked[src]
    observed[dst] = sampled[src]
    if np.count_nonzero(path[-LO - 4:-LO + 16, 2]) < 3:
        return np.r_[1., np.zeros(len(NAMES) - 1)]
    phases = np.array([_phase(path[a-LO:b-LO]) for _, a, b in _PHASES])
    early = _phase(path[-LO-2:-LO+5])
    late = _phase(path[-LO+6:-LO+13])
    flight = _phase(path[-LO:-LO+12])
    arcs = _arcs(path, observed)
    core = [0, arcs[0, 1], arcs[0, 2], flight[4], flight[5],
            early[6]-late[6], early[7]-late[7], late[1]-early[1], late[2]-early[2],
            early[3]-late[3], early[4]+late[4], phases[2, 2]-phases[4, 2]]
    return np.concatenate([core, phases.ravel(), [arcs[i, j] for i, j in _EXTRA_ARC]])


def features_from_peaks(
    starts_seconds: Sequence[float],
    peaks: Mapping[int, np.ndarray],
    bounds: Sequence[tuple[float, float]] | None = None,
    *,
    window: tuple[int, int] = (LO, HI),
    offset: int = 0,
) -> np.ndarray:
    """Return float32 rows in anchor order, with column names in NAMES.

    Map each sampled center tick to an array of shape (12, 3). Zero scores mean
    the ball was absent at that tick. An omitted tick marks a sampling boundary.
    Supply a separate [lo, hi) interval in seconds for each anchor to isolate
    allowed footage. No triplet may cross a boundary. Missing evidence gives
    one in the first column and zeros elsewhere.

    Window endpoints are inclusive detector ticks relative to the original
    rounded anchor, at 10 Hz. Offset moves the feature origin in the same
    units without altering which ticks the detector reads.
    """
    if not isinstance(peaks, Mapping):
        raise TypeError("Expected a mapping from integer ticks to peaks")
    lo, hi = _window(window, offset)
    centers = _centers(starts_seconds)
    if bounds is None:
        bounds = [(0., np.inf)] * len(centers)
    samples = np.empty((len(centers), len(NAMES)), np.float32)
    for i, (t, bound) in enumerate(zip(centers, bounds, strict=True)):
        left, right = bound
        if not 0 <= left <= starts_seconds[i] < right:
            raise ValueError("Anchor must fall in its allowed interval")
        samples[i] = _row(int(t), peaks, bound, lo, hi, int(offset))
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite ball features")
    return samples
