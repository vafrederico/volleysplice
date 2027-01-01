"""Paired 2s, 4s and 6s diagnostics on the same verified Replay observations.

Run with a single observation-cache entry, its roster and the Lab metadata.
Only aggregate counts are printed. The reference roster is sparse, so a
discontinuity is a symptom and is never counted as a labeled identity error.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import replay_cache
from .contact_appearance import RosterAppearance
from .contact_identity import predict_tracks, recover_tracks
from .contact_landmarks import track_views
from .contact_occlusion import DEFAULT_WINDOW, window_ticks
from .contact_tracking_predict import _roster


def continuity(tracks, measured, periods):
    """Count jumps and coverage on 10 Hz rally ticks, respecting cuts and exclusions."""
    center = (tracks[..., :2] + tracks[..., 2:4]) * .5
    height = tracks[..., 3] - tracks[..., 1]
    visible = (tracks[..., 4] > 0) & (periods[:, None] >= 0)
    transitions = visible[1:] & visible[:-1] & (periods[1:] == periods[:-1])[:, None]
    distance = np.linalg.norm(np.diff(center, axis=0), axis=-1)
    jumps = transitions & (distance > .25 * (height[1:] + height[:-1]))
    result = Counter(slots=int((periods >= 0).sum()) * measured.shape[1],
                     visible=int(visible.sum()), measured=int((measured & visible).sum()),
                     transitions=int(transitions.sum()), jumps=int(jumps.sum()))
    # A swap is a stricter symptom: two measured players both jump into
    # each other's previous space in a tenth of a second. Count the pair once.
    left, right = np.triu_indices(measured.shape[1], 1)
    abrupt = jumps & measured[1:] & measured[:-1]
    t, pair = np.nonzero(abrupt[:, left] & abrupt[:, right])
    a, b = left[pair], right[pair]

    def exchanged(i, j):
        distance = np.linalg.norm(center[t+1, i] - center[t, j], axis=-1)
        return distance < .125 * (height[t+1, i] + height[t, j])

    result["swaps"] = int((exchanged(a, b) & exchanged(b, a)).sum())
    # A gap must not conceal a teleport. Compare measured endpoints only,
    # allowing a further quarter body height per missing sample.
    for p in range(measured.shape[1]):
        ticks = np.flatnonzero(measured[:, p] & visible[:, p])
        a, b = ticks[:-1], ticks[1:]
        dt = b - a
        gap = (dt > 1) & (dt <= 25) & (periods[a] == periods[b])
        shift = np.linalg.norm(center[b, p] - center[a, p], axis=-1)
        limit = (.5 + .25 * (dt - 1)) * .5 * (height[a, p] + height[b, p])
        result.update(returns=int(gap.sum()), distant_returns=int((gap & (shift > limit)).sum()))
    return result


def holdouts(anchors, boxes, valid):
    """Withhold whole lineup times. Never reveal another box from the same instant."""
    times = sorted({t for t, _, _ in anchors})
    for fold in range(3):
        hidden = set(times[fold::3])
        train = [a for a in anchors if a[0] not in hidden]
        known = {p for _, p, _ in train}
        targets = []
        for t, p, rect in anchors:
            if t not in hidden or not valid[t] or p not in known:
                continue
            # Require one unambiguous detection on the exact tick. A missed
            # detection cannot distinguish the two assignment algorithms.
            a = np.asarray(rect)
            b = boxes[t, :, :4]
            area = np.maximum(0, np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])).prod(-1)
            union = (a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(-1) - area
            slots = np.flatnonzero((boxes[t, :, 4] > 0) & (area > .5 * union))
            if len(slots) == 1:
                targets.append((t, p, slots[0]))
        if targets:
            yield train, np.asarray(targets).T


def similar_shirts(crops, near, targets):
    """Flag held-out players with a similarly colored teammate at the same tick.

    Use only the supplied boxes for this diagnostic, never the predicted IDs.
    """
    t, p, j = targets
    colors = np.median(crops[t, j, 6:15, 5:11], axis=(1, 2))
    result = np.zeros(len(t), bool)
    for tick in np.unique(t):
        indices = np.flatnonzero(t == tick)
        team = near[tick, p[indices]]
        color = colors[indices]
        delta = color[:, None] - color[None, :]
        close = (delta * delta).mean(-1) <= 25**2
        teammates = (team[:, None] == team[None, :]) & (p[indices, None] != p[indices])
        result[indices] = (teammates & close).any(1)
    return result


def recent_overlap(boxes, near, valid, targets):
    """Look back 1.5 s from each held-out target using detection geometry alone.

    Stop when a predecessor is ambiguous. Overlap is a crowding proxy, not a
    label for which player was occluded.
    """
    result = np.zeros(targets.shape[1], bool)
    for i, (tick, _, slot) in enumerate(targets.T):
        for t in range(tick, max(-1, tick - 16), -1):
            row = boxes[t]
            box = row[slot, :4]
            area = (box[2:] - box[:2]).prod()

            def intersection(other):
                extent = np.minimum(box[2:], other[:, 2:4]) - np.maximum(box[:2], other[:, :2])
                return np.maximum(extent, 0).prod(1)

            sizes = (row[:, 2:4] - row[:, :2]).prod(1)
            overlap = (row[:, 4] >= .25) & (intersection(row) > .3 * np.minimum(area, sizes))
            overlap[slot] = False
            if overlap.any():
                result[i] = True
                break
            if t == 0 or not valid[t-1] or np.any(near[t] != near[t-1]):
                break
            prev = boxes[t-1]
            shared = intersection(prev)
            union = area + (prev[:, 2:4] - prev[:, :2]).prod(1) - shared
            match = np.flatnonzero((prev[:, 4] >= .25) & (shared > .3 * union))
            if len(match) != 1:
                break
            slot = match[0]
    return result


def dropouts(boxes, periods, anchors, gap=10):
    """Hide detections on isolated paths found without either tracker's IDs.

    Use one moving player per three-second block of live play. The two exposed
    endpoints are (gap + 1) ticks apart. Reject ambiguous links, low-confidence boxes
    and windows close enough to change an anchor match.
    """
    masked = boxes.copy()
    blocked = np.zeros(len(boxes), bool)
    for t, _, _ in anchors:
        blocked[max(0, t-2):t+3] = True
    probes = []
    span = gap + 1
    for start in np.flatnonzero((periods >= 0) & np.r_[True, periods[1:] != periods[:-1]]):
        for t in range(start, len(boxes) - span, max(30, gap + 20)):
            if periods[t+span] != periods[start]:
                break
            if blocked[t:t+span+1].any():
                continue
            window = boxes[t:t+span+1]
            a, b = window[:-1, :, None, :4], window[1:, None, :, :4]
            area = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) -
                              np.maximum(a[..., :2], b[..., :2])).prod(-1)
            union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - area
            overlap = area / np.maximum(1, union)
            links = ((overlap >= .45) & ((overlap > .3).sum(2, keepdims=True) == 1)
                     & ((overlap > .3).sum(1, keepdims=True) == 1))
            slots = [np.arange(boxes.shape[1])]
            good = window[0, :, 4] >= .4
            for i, matrix in enumerate(links):
                row = matrix[slots[-1]]
                slots.append(row.argmax(1))
                good &= row.any(1) & (window[i+1, slots[-1], 4] >= .4)
            if not good.any():
                continue
            first, last = window[0], window[-1, slots[-1]]
            delta = first[:, :2] + first[:, 2:4] - last[:, :2] - last[:, 2:4]
            movement = np.linalg.norm(delta, axis=1) / np.maximum(1, first[:, 3] - first[:, 1])
            j = np.argmax(np.where(good, movement, -1))
            masked[np.arange(t+1, t+span), np.asarray(slots)[1:-1, j]] = 0
            probes.append((t, j, slots[-1][j]))
    return masked, probes


def recovery(ids, probes, gap=10):
    score = Counter(probes=len(probes), recovered=0, changed=0, unassigned=0)
    for t, first, last in probes:
        a, b = ids[t] == first, ids[t+gap+1] == last
        if not a.any() or not b.any():
            score["unassigned"] += 1
        elif (a & b).any():
            score["recovered"] += 1
        else:
            score["changed"] += 1
    return score


def inputs(data, roster, meta):
    if meta["fps"] not in (30, 60):
        raise ValueError("Expected a 30 or 60 fps Replay clock")
    step = meta["fps"] // 10
    players, anchors, near, valid = _roster(roster, meta["frames"], step)
    boxes = data["boxes"]
    if (len(players) not in (4, 8, 12) or not np.all(near.sum(1) == len(players) // 2)
            or len(valid) != len(boxes)):
        raise ValueError("Expected matching 2s, 4s or 6s observations, roster and frame count")
    rallies = np.full(len(valid), -1)
    for i, (start, end) in enumerate(meta["rallies"]):
        # Lab stores inclusive source-frame endpoints. Only score ticks
        # whose source frame actually falls within the specified range.
        rallies[(start + step - 1) // step:end // step + 1] = i
    rallies[~valid] = -1
    cuts = (rallies[1:] != rallies[:-1]) | (near[1:] != near[:-1]).any(1)
    periods = np.where(rallies >= 0, np.cumsum(np.r_[True, cuts]), -1)
    return boxes, anchors, near, valid, periods


def track(data, boxes, anchors, near, valid, window, release, *, filter_background=False,
          roster_appearance=False):
    """Match the release's displayed track, including sixes cross-view recovery."""
    mask = None if window is None else valid
    if near.shape[1] in (4, 8):
        appearance = RosterAppearance(data["landmarks"], data["pose"], valid) if roster_appearance else None
        return predict_tracks(boxes, data["crops"], anchors, near.shape[1], near=near,
                              formation_weight=.20, motion_ticks=mask, window=window,
                              background_ticks=valid if filter_background else None,
                              roster_appearance=appearance)
    if release is None:
        raise ValueError("Supply the same trusted --bundle for sixes gap recovery")
    pair = track_views(boxes, data["crops"], data["pose"], anchors, near,
                       data["landmarks"], valid=valid, motion_window=window,
                       filter_background=filter_background, sixes_appearance=roster_appearance)
    ids, _ = release.recover(boxes, pair, valid, near)
    return ids, recover_tracks(boxes, ids, near=near, valid_ticks=mask)


def evaluate(data, roster, meta, *, window=DEFAULT_WINDOW, release=None, gap=10, filter_background=False,
             roster_appearance=False):
    boxes, anchors, near, valid, periods = inputs(data, roster, meta)
    masked, probes = dropouts(boxes, periods, anchors, gap)
    result = {}
    runs = [("baseline", None), ("motion", window)]
    if roster_appearance:
        runs.append(("appearance", window))
    for name, horizon in runs:
        def predict(observations, refs):
            return track(data, observations, refs, near, valid, horizon, release,
                         filter_background=filter_background and name != "baseline",
                         roster_appearance=name == "appearance")

        ids, tracks = predict(boxes, anchors)
        score = continuity(tracks, ids >= 0, periods)
        if probes:
            interrupted, _ = predict(masked, anchors)
            score.update(recovery(interrupted, probes, gap))
        for train, (t, p, slot) in holdouts(anchors, boxes, valid):
            predicted, _ = predict(boxes, train)
            assigned = predicted[t, p]
            score.update(targets=len(t), correct=int((assigned == slot).sum()),
                         missing=int((assigned < 0).sum()))
            if roster_appearance:
                targets = np.stack((t, p, slot))
                similar = similar_shirts(data["crops"], near, targets)
                crowded = recent_overlap(boxes, near, valid, targets)
                for key, mask in (("similar", similar), ("crowded", crowded), ("both", similar & crowded)):
                    score.update({key + "_targets": int(mask.sum()),
                                  key + "_correct": int((mask & (assigned == slot)).sum())})
        result[name] = score
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("observations", "roster", "meta"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="trusted replay release (required for 6s)")
    parser.add_argument("--occlusion-window", type=float, nargs=2, default=(2.5, 2.5),
                        metavar=("BEFORE", "AFTER"), help="motion horizons in seconds")
    parser.add_argument("--filter-background", action="store_true", help="filter scenery in motion runs")
    parser.add_argument("--roster-appearance", "--sixes-appearance", action="store_true",
                        help="also score the same motion run with a recording-local roster classifier")
    parser.add_argument("--gap-ticks", type=int, default=10, help="detections to hide at 10 Hz")
    args = parser.parse_args()
    if args.gap_ticks < 1:
        parser.error("Expected a positive dropout length")
    from .replay_inference import _load_release
    release = _load_release(args.bundle.resolve(strict=True)) if args.bundle else None
    path = args.observations
    if path.suffix != ".npz" or not path.is_file():
        parser.error("Supply a Replay observation cache file")
    data = replay_cache.load(path.parent, path.stem)
    if data is None:
        parser.error("Replay observation cache verification failed")
    result = evaluate(data, json.loads(args.roster.read_bytes()), json.loads(args.meta.read_bytes()),
                      window=window_ticks(args.occlusion_window), release=release, gap=args.gap_ticks,
                      filter_background=args.filter_background, roster_appearance=args.roster_appearance)
    if args.filter_background:
        result["filter_background"] = True
    print(json.dumps(dict(result, window_seconds=args.occlusion_window, gap_ticks=args.gap_ticks)))


if __name__ == "__main__":
    main()
