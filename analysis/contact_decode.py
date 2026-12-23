"""NumPy-only decoder for independent primary and block contact streams."""

import numpy as np

ACTIONS = ("serve", "pass", "set", "attack", "freeball", "block")


def peaks(prob, valid, gap=4):
    """Local maxima with a per-stream refractory interval, in descending score order."""
    a = np.where(valid, prob, -1.0)
    cand = np.flatnonzero((a >= 0.025) & (a > np.r_[-1.0, a[:-1]]) & (a >= np.r_[a[1:], -1.0]))
    blocked = np.zeros(len(a), bool)
    for tick in cand[np.argsort(-a[cand], kind="stable")]:
        if not blocked[tick]:
            blocked[max(0, tick - gap + 1) : tick + gap] = True
            yield int(tick)


def proposals(outputs, valid, players, fps):
    """Decode event candidates without using any rally intervals or contact labels."""
    prob, kinds, actors = outputs
    result = []
    for j in range(2):
        for t in peaks(prob[:, j], valid):
            zone = slice(max(0, t - 1), t + 2)
            weights = prob[zone, j]
            kind = np.average(kinds[zone], axis=0, weights=weights)
            person = np.average(actors[zone, j, : len(players)], axis=0, weights=weights)
            order = np.argsort(-person, kind="stable")
            result.append(
                dict(
                    frame=round(t * fps / 10),
                    score=float(prob[t, j]),
                    action="block" if j else ACTIONS[kind.argmax()],
                    actor=players[order[0]],
                    actorScore=float(person.max()),
                    alternative=players[order[1]] if len(players) > 1 else None,
                    alternativeScore=float(person[order[1]]) if len(players) > 1 else None,
                    actionScore=None if j else float(kind.max()),
                )
            )
    return sorted(result, key=lambda r: r["frame"])


def decode(candidates, threshold, block_threshold):
    return [
        r for r in candidates if r["score"] >= (block_threshold if r["action"] == "block" else threshold)
    ]
