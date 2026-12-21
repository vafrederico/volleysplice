"""Resolve volleyball contact labels from predicted possession and local motion."""

import numpy as np
from scipy.special import expit, logit

from .contact_decode import ACTIONS

SERVE, PASS, SET, ATTACK, FREE, BLOCK = range(len(ACTIONS))
MAX_FLIGHT = 26  # ticks at 10 Hz


def calibrate(stream):
    """Adjust primary peak log-odds without changing the block channel."""
    heat = stream["u"].copy()
    p = heat[:, 0]
    a = stream["a"]
    server = (a[:, SERVE] > .95) & (p > .12) & (stream["p"][:, 0].max(1) > .45)
    setting = (a[:, SET] > .45) & (p > .15)
    sustained = p > .88
    # Low-scoring dig motions are common even after the ball lands.
    uncertain = (p < .76) & (a[:, PASS] > .60)
    for mask, shift in ((server, 2.1), (setting, .8), (sustained, .8), (uncertain, -1.15)):
        p[mask] = expit(logit(p[mask]) + shift)
    return heat


def _local_scores(model, x, scene, near, groups, ticks, actors):
    """Run the second classifier only where motion could change the decision."""
    idx = (ticks[:, None] + np.arange(-9, 10)).clip(0, len(x) - 1)
    side = near[idx, actors[:, None], None] * 2.0 - 1.0
    features = np.concatenate([x[idx, actors[:, None]], side, scene[idx]], -1).astype("f")
    features[groups[idx] != groups[ticks, None]] = 0
    return model.run(["prob"], {"windows": features})[0]


def refine(events, stream, players, fps, x, scene, model):
    """Resolve primary touches on the same 10 Hz timeline as the team model."""
    rows = [dict(event) for event in events]
    main = [row for row in rows if row["action"] != "block"]
    if not main:
        return rows
    ticks = np.array([round(row["frame"] * 10 / fps) for row in main])
    actors = np.array([players.index(row["actor"]) for row in main])
    action = np.array([ACTIONS.index(row["action"]) for row in main])
    q = stream["a"][ticks]
    near, valid = stream["near"], stream["valid"]
    side = near[ticks, actors]
    boundary = (valid[1:] != valid[:-1]) | (near[1:] != near[:-1]).any(1)
    groups = np.cumsum(np.r_[True, boundary])
    linked = (np.diff(groups[ticks]) == 0) & (action[1:] != SERVE)
    linked &= np.diff(ticks) <= MAX_FLIGHT
    gap = np.where(linked, np.diff(ticks), MAX_FLIGHT + 1)
    incoming = np.r_[MAX_FLIGHT + 1, gap]
    flight = np.r_[gap, MAX_FLIGHT + 1]
    same = np.r_[False, linked & (side[:-1] == side[1:])]
    crosses = np.r_[linked & (side[:-1] != side[1:]), False]
    prev, nxt = np.r_[-1, action[:-1]], np.r_[action[1:], -1]
    end = flight > MAX_FLIGHT
    second = (prev == PASS) & same
    third = (prev == SET) & same
    result = action.copy()

    # Distinguish a setter dump from a slow ball sent directly across the net.
    dump = second & (action == FREE) & crosses
    result[dump & ((q[:, ATTACK] > .55) | ((q[:, SET] > .6) & (flight <= 12)))] = ATTACK
    sent = (action == SET) & crosses & (nxt == PASS)
    result[sent] = np.where(flight[sent] >= 13, FREE, ATTACK)
    result[second & (action == FREE) & end & (q[:, SET] > .8)] = SET
    received_overpass = (prev == PASS) & (incoming <= MAX_FLIGHT) & ~same
    assist = received_overpass & (action == PASS) & (nxt == ATTACK) & ~end & ~crosses
    result[assist & (q[:, SET] > q[:, PASS])] = SET

    # Check ambiguous returns using visual features of the apparent actor.
    failed_set = end & second & np.isin(action, [ATTACK, FREE]) & (q[:, SET] > .5)
    soft = (action == ATTACK) & third & crosses & (flight >= 8)
    result[soft & (q[:, FREE] > q[:, ATTACK])] = FREE
    hands = soft & (q[:, FREE] > .02)
    over = (action == PASS) & (prev == PASS) & (nxt == SET) & (q[:, FREE] > .5)
    over &= (incoming <= MAX_FLIGHT) & ~end
    following = np.r_[False, over[:-1]]
    needs = failed_set | hands | following
    if needs.any():
        visual = np.zeros_like(q)
        visual[needs] = _local_scores(model, x, scene, near, groups, ticks[needs], actors[needs])
        result[failed_set & (visual[:, SET] > .8)] = SET
        result[hands & (visual[:, ATTACK] < .2)] = FREE
        received = following & (visual[:, PASS] > .75)
        result[np.r_[received[1:], False]] = FREE
        result[received] = PASS
    # A short cover can follow a swing into the net.
    cover = (action == FREE) & third & (incoming <= 10) & end & (q[:, PASS] > .8)
    result[np.r_[cover[1:], False]] = ATTACK
    for i in np.flatnonzero(result != action):
        main[i].update(action=ACTIONS[result[i]], actionScore=float(q[i, result[i]]))
    return rows


def terminal_returns(events, stream, players, fps):
    """A third-touch overhead return with little swing evidence can end play."""
    main = [row for row in events if row["action"] != "block"]
    for i, row in enumerate(main):
        if i == 0 or row["action"] not in ("attack", "freeball"):
            continue
        before = main[i - 1]
        tick = round(row["frame"] * 10 / fps)
        start = round(before["frame"] * 10 / fps)
        if before["action"] != "set" or tick - start > MAX_FLIGHT:
            continue
        near = stream["near"]
        if not stream["valid"][start:tick+1].all() or (near[start:tick+1] != near[tick]).any():
            continue
        if near[tick, players.index(row["actor"])] != near[tick, players.index(before["actor"])]:
            continue
        if i + 1 < len(main):
            after = main[i + 1]
            if after["action"] != "serve" and (after["frame"] - row["frame"]) * 10 <= MAX_FLIGHT * fps:
                continue
        q = stream["a"][tick]
        if q[SET] > .7 and q[ATTACK] < .1 and q[FREE] > q[ATTACK]:
            row.update(action="freeball", actionScore=float(q[FREE] + q[SET]))
    return events
