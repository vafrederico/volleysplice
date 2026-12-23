"""Resolve blocks near predicted attacks using existing 10 Hz player features."""

import numpy as np

# Columns in the normalized player features from contact_attribution.features.
_VISIBLE, _HEAD_RISE, _WRIST_Y = 0, 9, 112
_INCOMING, _OUTGOING, _TURN = 151, 163, 175


def _touch(stream, x, t, start, stop, hitter, rebound, follow, gap, players, step):
    opposite = stream["near"][t] != stream["near"][t, hitter]
    ticks = np.arange(t, stop)
    heat = stream["u"][ticks, 1]
    delay = int(heat.argmax())
    peak = float(heat[delay])
    pool = stream["p"][ticks, 1].T @ (heat + 0.001)
    pool *= opposite
    pool = pool / max(1e-9, pool.sum())

    local = x[start:stop]
    seen = local[:, :, _VISIBLE] > 0.5
    visibility = seen.mean(0)
    jump = np.where(seen, local[:, :, _HEAD_RISE], 0).max(0)
    wrists = np.where(seen, -local[:, :, _WRIST_Y], 0).max(0)
    rank = np.log(pool + 0.015) + 0.45 * np.clip(0.22 * jump + 0.24 * wrists, -0.25, 1.2)
    rank[~opposite] = -1e4
    person = int(rank.argmax())
    confidence = float(pool[person])
    airborne = (jump >= 2) & (wrists >= 2)

    # At hand overlap a one-frame identity switch can split the jumper's track.
    # Keep the original touch evidence but prefer a sustained airborne track.
    actor = person
    stable = opposite & (visibility >= 0.8) & airborne & (pool >= 0.2)
    if 0 < visibility[person] < 0.5 and stable.any():
        actor = int(np.where(stable, rank, -1e4).argmax())

    if peak < 0.95:
        hidden = visibility[person] == 0 and peak >= 0.9 and confidence >= 0.8
        if confidence < 0.5 or not (airborne[person] or hidden):
            return None
        flight = np.maximum(local[:, :, _INCOMING], local[:, :, _OUTGOING]).max(0)
        if rebound:
            # Next touch is back on the attacker's side.
            if peak < 0.4:
                return None
        elif follow:
            # Before a dig, require a distinct outgoing path at the blocker.
            turn = local[:, person, _TURN].max()
            quick = gap <= 8 and min(flight[person], turn) >= 3 and flight[hitter] < 2
            if x[t:stop, person, _OUTGOING].max() < 3 or not (quick or (peak >= 0.7 and delay > 0)):
                return None
        elif not hidden:
            if peak < 0.7 or (visibility[person] < 0.5 and actor == person):
                return None
            if flight[person] < 2 or (jump[hitter] <= 0 and peak < 0.85):
                return None

    other = next(int(i) for i in np.argsort(-pool) if i != actor)
    score = peak + 0.1 * (confidence - 0.65)
    score += 0.22 * rebound - 0.12 * follow
    return dict(
        frame=int(min(t + (1 if delay <= 1 else 2), stop - 1) * step),
        action="block",
        actor=players[actor],
        score=float(np.clip(score, 0, 1)),
        actionScore=peak,
        actorScore=float(pool[actor]),
        alternative=players[other],
        alternativeScore=float(pool[other]),
    )


def decode(events, stream, players, fps, x):
    """Return sorted touches with at most one block per predicted attack.

    Pass the chronological events and 10 Hz stream used by contact_sequence,
    the same ordered player roster, source frame rate and normalized player
    features [ticks, players, 199]. Keep strong isolated block predictions.
    """
    near, valid = stream["near"], stream["valid"]
    if fps not in (30, 60) or x.shape != (len(valid), len(players), 199):
        raise ValueError("Expected aligned 10 Hz features and source fps 30 or 60")
    step = fps // 10
    ids = {name: j for j, name in enumerate(players)}
    primary = [e for e in events if e["action"] != "block"]
    associated = set()
    blocks = []
    for i, event in enumerate(primary):
        if event["action"] != "attack" or event["actor"] not in ids:
            continue
        t = round(event["frame"] / step)
        hitter = ids[event["actor"]]
        if not valid[t] or np.all(near[t] == near[t, hitter]):
            continue
        start, stop = t, t + 1
        while (
            start > max(0, t - 2)
            and valid[start - 1]
            and np.array_equal(near[t], near[start - 1])
        ):
            start -= 1
        while stop < min(len(valid), t + 4) and valid[stop] and np.array_equal(near[t], near[stop]):
            stop += 1
        associated.update(range(t - 2, stop))

        rebound = follow = False
        gap = None
        if i + 1 < len(primary):
            nxt = primary[i + 1]
            gap = round(nxt["frame"] / step) - t
            if (
                0 <= gap <= 17
                and nxt["action"] != "serve"
                and nxt["actor"] in ids
                and np.all(valid[t : t + gap + 1])
                and np.all(near[t : t + gap + 1] == near[t])
            ):
                rebound = bool(near[t, ids[nxt["actor"]]] == near[t, hitter])
                follow = not rebound
        row = _touch(stream, x, t, start, stop, hitter, rebound, follow, gap, players, step)
        if row is not None:
            blocks.append(row)

    isolated = [
        e
        for e in events
        if e["action"] == "block"
        and e.get("score", 0) >= 0.9
        and round(e["frame"] / step) not in associated
    ]
    return sorted(primary + isolated + blocks, key=lambda e: (e["frame"], e["action"] == "block"))
