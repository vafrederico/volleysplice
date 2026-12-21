"""Display-only ball trajectory decoding from the model's 10 Hz local peaks."""
from math import hypot


def trajectory(peaks):
    """Choose a continuous path with a missing state and a cost to reacquire.

    A second-order score penalizes sudden changes of velocity. Cap that
    penalty to allow real deflections at a touch. Scores are heuristic,
    not calibrated probabilities or inputs to the contact classifier.
    """
    previous = [None]
    before = [None]
    states = {(0, 0): 0.0}
    history = []
    for row in peaks:
        options = [None] + [(x, y, s) for x, y, s in row[:5] if s >= .08]
        scores, links = {}, {}
        for (i, j), score in states.items():
            a, b = before[i], previous[j]
            for k, c in enumerate(options):
                value = score
                if c:
                    value += c[2] - .19
                    if b:
                        travel = hypot(c[0]-b[0], c[1]-b[1])
                        if travel >= 155:
                            continue
                        value -= travel * .0008
                        if a:
                            bend = hypot(c[0]-2*b[0]+a[0], c[1]-2*b[1]+a[1])
                            value -= min(.32, .006*max(0, bend-12))
                    else:
                        value -= .36
                if value > scores.get((j, k), float("-inf")):
                    scores[j, k] = value
                    links[j, k] = i
        history.append((options, links))
        states, before, previous = scores, previous, options
    path = {}
    j, k = max(states, key=states.get)
    for tick in range(len(history)-1, -1, -1):
        options, links = history[tick]
        if k:
            path[tick] = list(options[k][:2])
        j, k = links[j, k], j

    # Keep sustained tracks. Only bridge one or two samples with support
    # on both sides and compatible neighboring motion.
    kept = {i: p for i, p in path.items() if i-1 in path or i+1 in path}
    ordered = sorted(kept)
    for i, j in zip(ordered, ordered[1:]):
        if not 2 <= j-i <= 3 or i-1 not in kept or j+1 not in kept:
            continue
        x, y = kept[i]
        u, v = kept[j]
        dx, dy = (u-x)/(j-i), (v-y)/(j-i)
        if hypot(dx, dy) > 100:
            continue
        if (hypot(x-kept[i-1][0]-dx, y-kept[i-1][1]-dy) > 45 or
                hypot(kept[j+1][0]-u-dx, kept[j+1][1]-v-dy) > 45):
            continue
        for t in range(i+1, j):
            kept[t] = [round(x+(t-i)*dx, 2), round(y+(t-i)*dy, 2), 1]
    return kept


def prepare_ball(path, video):
    import numpy as np
    step = video["fps"] // 10
    with np.load(path, allow_pickle=False) as data:
        peaks = data["peaks"]
    ticks = (video["frames"]+step-1)//step
    if (peaks.shape != (ticks, 12, 3) or not np.isfinite(peaks).all()
            or (peaks < 0).any() or (peaks > [960, 540, 1]).any()):
        raise ValueError("Invalid 10 Hz ball detections")
    samples = {}
    for i, (start, end) in enumerate(video["rallies"]):
        # Process each rally independently, including the viewer's context.
        left = 0 if not i else (video["rallies"][i-1][1]+start)//(2*step)+1
        right = ticks if i+1 == len(video["rallies"]) else (end+video["rallies"][i+1][0])//(2*step)+1
        lo, hi = max(left, start//step-21), min(right, end//step+22)
        samples.update({lo+t: p for t, p in trajectory(peaks[lo:hi].tolist()).items()})
    return {"step":step, "samples":samples}
