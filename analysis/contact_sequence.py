"""Offline joint decoding of 10 Hz volleyball touch, action and player scores."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .contact_decode import ACTIONS, decode, peaks, proposals

# Previous and next action indices, same team, typical travel time and
# tolerance (10 Hz ticks), relative support. Rare transitions remain possible.
_TRANSITIONS = (
    (0, 1, False, 12, 2.4, 0.0),  # serve to reception
    (1, 2, True, 16, 3.2, 0.0),
    (1, 3, True, 14, 3.4, -1.8),
    (1, 4, True, 14, 3.4, -2.0),
    (1, 1, False, 15, 3.9, -1.8),
    (2, 3, True, 15, 2.8, 0.0),
    (2, 4, True, 15, 3.4, -1.45),
    (3, 1, False, 7, 3.0, 0.0),  # attack to dig
    (3, 1, True, 7, 3.2, -2.7),
    (4, 1, False, 12, 3.2, 0.0),
)
_HORIZON = 26
_FLIGHT = {
    (1, 3): (14, 3.6, -1.3),
    (1, 4): (14, 3.6, -1.7),
    (2, 4): (15, 3.4, -1.15),
    (3, 1): (6.5, 2.45, 0.0),
    (4, 1): (12.7, 2.4, 0.0),
}


def _log(x):
    return np.log(np.maximum(x, 1e-6))


def _transitions(near, bonus, strength, width, flight):
    # State order = action * roster size + player.
    n = len(near)
    action, who = np.repeat(np.arange(5), n), np.tile(np.arange(n), 5)
    team = near[who]
    same = team[:, None] == team
    dt = np.arange(_HORIZON + 1)
    out = np.full((len(dt), 5 * n, 5 * n), -5.0, np.float32)
    for before, after, own, mu, sigma, support in _TRANSITIONS:
        if flight:
            mu, sigma, support = _FLIGHT.get((before, after), (mu, sigma, support))
        allowed = (
            (action[:, None] == before) & (action == after) & (same == own) & (who[:, None] != who)
        )
        z = (dt - mu) / (sigma * width)
        out[:, allowed] = np.maximum(-5.0, support - 0.5 * z * z)[:, None]
    out[:3] = -20.0
    return out * strength + bonus


def _path(ts, unary, near, bonus, strength, width, flight):
    """Viterbi over peaks. A skipped peak consumes no state or score."""
    n = len(near)
    begin = strength * np.repeat([1.25, -1.0, -2.3, -1.3, -1.8], n)
    # A set normally leads to another hit. Keep terminal sets possible.
    end = strength * np.repeat([-0.6, -0.55, -3.9 if flight else -1.7, 0.0, -0.4], n)
    edges = _transitions(near, bonus, strength, width, flight)
    prev = np.full(unary.shape, -1, np.int32)
    score = np.empty_like(unary)
    best = np.full(len(ts), -1, int)
    best_value = np.zeros(len(ts))
    states = unary.shape[1]
    left = 0
    for i, t in enumerate(ts):
        while left < i and t - ts[left] > _HORIZON:
            left += 1
        values = begin.copy()
        if left:
            values += best_value[left - 1]
            prev[i] = best[left - 1]
        if i > left:
            candidates = (edges[t - ts[left:i]] + score[left:i, :, None]).reshape(-1, states)
            indices = candidates.argmax(axis=0)
            gains = candidates[indices, np.arange(states)]
            better = gains > values
            values[better] = gains[better]
            prev[i, better] = left * states + indices[better]
        score[i] = values + unary[i]
        final = score[i] + end
        at = final.argmax()
        if i:
            best[i], best_value[i] = best[i - 1], best_value[i - 1]
        if final[at] > best_value[i]:
            best[i], best_value[i] = i * states + at, final[at]
    result = []
    idx = best[-1]
    while idx >= 0:
        i, state = divmod(idx, states)
        result.append((i, *divmod(state, n)))
        idx = int(prev[i, state])
    return result[::-1]


def _rotation_votes(run_scores, strength):
    """Infer a cyclic order, allowing missed turns, for small teams only."""
    count, n = run_scores.shape
    votes = np.zeros_like(run_scores)
    if not 2 <= n <= 5 or count < n:
        return votes
    bonus = np.roll(np.eye(n), 1, 1) * 3.5 * strength
    best = -np.inf
    # Fix the first slot to eliminate cyclic symmetry.
    for sequence in permutations(range(1, n)):
        order = np.array([0, *sequence])
        scores = run_scores[:, order].copy()
        back = []
        for i in range(1, count):
            choices = scores[i - 1, :, None] + bonus
            back.append(choices.argmax(0))
            scores[i] += choices.max(0)
        if scores[-1].max() > best:
            best = float(scores[-1].max())
            path = [scores[-1].argmax()]
            for link in reversed(back):
                path.append(link[path[-1]])
            votes.fill(0)
            votes[np.arange(count), order[path[::-1]]] = 1.0
    return votes


def _servers(events, team, strength):
    """Use only predicted serves, grouped by team possession across side swaps."""
    runs = []
    for event in events:
        if event[1] != 0:
            continue
        side = team[event[2]]
        if not runs or runs[-1][0] != side:
            runs.append((side, []))
        runs[-1][1].append(event)
    for side in (False, True):
        group = [run for s, run in runs if s == side]
        if not group:
            continue
        members = np.flatnonzero(team == side)
        logs = [_log(np.stack([event[4][members] for event in run]) + 0.02) for run in group]
        scores = np.stack([x.sum(0) for x in logs])
        scores -= scores.max(1, keepdims=True)
        votes = _rotation_votes(scores, strength)
        for log, score, vote, run in zip(logs, scores, votes, group):
            for row, event in zip(log, run):
                posterior = row + strength * (score - row + 3.0 * vote)
                event[2] = members[posterior.argmax()]


def _primary(u, a, p, near, offset, bonus, strength, width, weak, penalty, flight):
    valid = np.ones(len(u), bool)
    ts = np.asarray(sorted(t for t in peaks(u[:, 0], valid, gap=3) if u[t, 0] >= 0.045), int)
    if not len(ts):
        return []
    window = (ts[:, None] + np.arange(-1, 2)).clip(0, len(u) - 1)
    weights = u[window, 0]
    weights /= weights.sum(1, keepdims=True)
    actions = (a[window] * weights[..., None]).sum(1)
    adj = np.clip(ts + int(np.sign(offset)), 0, len(u) - 1)
    actors = (1 - abs(offset)) * p[ts, 0] + abs(offset) * p[adj, 0]
    unary = (0.72 if flight else 0.85) * _log(actions[:, :, None] + 0.002) + 0.60 * _log(
        actors[:, None, :] + 0.001
    )
    if flight:
        unary[:, 4] += 0.10
    unary = unary.reshape(len(ts), -1)
    unary -= 0.40 * unary.max(1, keepdims=True)
    heat = u[ts, 0].astype(np.float32)
    odds = (_log(heat) - _log(1 - heat)).clip(-5.0, 4.3)
    # Allow plausible neighboring touches to rescue a weak local maximum.
    unary += np.where(odds < 0, odds * weak, odds)[:, None] - penalty
    return [
        [int(ts[i]), action, actor, actions[i, action], actors[i]]
        for i, action, actor in _path(ts, unary, near, bonus, strength, width, flight)
    ]


def _streaks(events, team, rotation):
    """Use a repeated server only where the local visual evidence permits it."""
    serves = [row for row in events if row[1] == 0]
    _servers(serves, team, rotation)
    chosen = [r[2] for r in serves]
    for i in range(1, len(serves) - 1):
        candidate = chosen[i - 1]
        prob = serves[i][4]
        if (
            candidate == chosen[i + 1]
            and serves[i + 1][0] - serves[i - 1][0] <= 800
            and prob[candidate] >= 0.25 * max(prob)
        ):
            serves[i][2] = candidate


def _block_threshold(tick, person, plays, team):
    # A rebound to the attacking side supports a block. Ordinary digs on
    # the defending side are weak evidence even if a blocker jumped.
    for i, (start, action, hitter, _, _) in enumerate(plays):
        if start > tick:
            break
        if action != 3 or start < tick - 3 or team[hitter] == team[person]:
            continue
        if i + 1 == len(plays) or plays[i + 1][0] > start + 16:
            return 0.70
        return 0.40 if team[hitter] == team[plays[i + 1][2]] else 0.90
    return 0.97


def predict(
    u,
    a,
    p,
    valid,
    near,
    players,
    fps,
    *,
    offset=-0.55,
    bonus=2.1,
    rotation=0.75,
    strength=1.0,
    width=1.0,
    weak=1.0,
    penalty=1.05,
    block=0.97,
    flight=False,
    streaks=False,
    rebounds=False,
):
    """Decode aligned heat [T,2], action [T,5] and actor [T,2,P] probabilities.

    near[t,p] marks camera-side membership. Excluded ticks reset all history.
    A swap of ends resets play transitions. The streaks setting also resets
    the estimated service order at a swap. Rebounds enables a contextual
    block cutoff in place of the global block threshold.
    Actor and alternative scores are local evidence before sequence constraints.
    """
    players = list(players)
    n = len(players)
    valid = np.asarray(valid, bool)
    near = np.asarray(near, bool)
    t = len(valid)
    if (
        fps not in (30, 60)
        or n < 2
        or len(set(players)) != n
        or valid.shape != (t,)
        or u.shape != (t, 2)
        or a.shape != (t, 5)
        or p.shape != (t, 2, n)
        or near.shape != (t, n)
        or not -1 <= offset <= 1
        or width <= 0
        or weak < 0
        or strength < 0
        or not 0 <= block <= 1
    ):
        raise ValueError("Expected aligned 10 Hz model outputs, roster and side schedule")
    if not t:
        return []
    result = []
    # Slice before peak suppression, temporal averaging and rotation inference.
    changes = np.flatnonzero(valid[1:] != valid[:-1]) + 1
    for start, stop in zip(np.r_[0, changes], np.r_[changes, t]):
        if not valid[start]:
            continue
        turns = (
            start + 1 + np.flatnonzero((near[start + 1 : stop] != near[start : stop - 1]).any(1))
        )
        events = []
        team = near[start]
        for lo, hi in zip(np.r_[start, turns], np.r_[turns, stop]):
            if not (np.array_equal(team, near[lo]) or np.array_equal(team, ~near[lo])):
                raise ValueError("Camera-side changes must preserve team membership")
            plays = _primary(
                u[lo:hi],
                a[lo:hi],
                p[lo:hi],
                near[lo],
                offset,
                bonus,
                strength,
                width,
                weak,
                penalty,
                flight,
            )
            if rotation and streaks:
                _streaks(plays, near[lo], rotation)
            for event in plays:
                event[0] += int(lo)
                events.append(event)
            # Blocks are independent, including when no main touch was detected.
            heat = np.column_stack((np.zeros(hi - lo), u[lo:hi, 1]))
            rows = proposals((heat, a[lo:hi], p[lo:hi]), valid[lo:hi], players, fps)
            for row in decode(rows, 2.0, 0.40 if rebounds else block):
                row["frame"] += int(lo) * (fps // 10)
                if rebounds and row["score"] < _block_threshold(
                    row["frame"] // (fps // 10), players.index(row["actor"]), plays, near[lo]
                ):
                    continue
                result.append(row)
        if rotation and not streaks:
            _servers(events, team, rotation)
        for tick, action, actor, confidence, scores in events:
            order = np.argsort(-scores, kind="stable")
            alt = order[1] if actor == order[0] else order[0]
            result.append(
                dict(
                    frame=tick * (fps // 10),
                    score=float(u[tick, 0]),
                    action=ACTIONS[action],
                    actionScore=float(confidence),
                    actor=players[actor],
                    actorScore=float(scores[actor]),
                    alternative=players[alt],
                    alternativeScore=float(scores[alt]),
                )
            )
    return sorted(result, key=lambda r: (r["frame"], r["action"] == "block"))
