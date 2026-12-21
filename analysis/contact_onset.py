"""Check 10 Hz contact predictions against audio onsets and outgoing ball motion."""

import numpy as np

# Last 36 scene channels are normalized contact_audio.FEATURE_NAMES.
# Player channels follow contact_attribution.features.
_VISIBLE, _OUTGOING, _TURN = 0, 163, 175


def _impact(scene, start, end):
    audio = scene[start:end, -36:]
    return (
        audio[:, 31].max(),  # peak spectral flux
        audio[:, 21:25].max(0).mean(),  # onset below 1 kHz
        audio[:, 14:21].max(0).mean(),  # contrast with local median
    )


def refine(events, d, players, fps, x, scene):
    """Refine chronological events after the sequence, action and block passes.

    Use their original stream, ordered roster, frame rate, standardized player
    features [T,P,199] and scene features [T,88]. Does not modify the inputs.
    """
    ids = {player: i for i, player in enumerate(players)}
    near, valid = d["near"], d["valid"]
    if fps not in (30, 60) or x.shape != (*near.shape, 199) or scene.shape != (len(x), 88):
        raise ValueError("Expected aligned 10 Hz features and source fps 30 or 60")
    step = fps // 10
    heat, actor = d["u"][:, 0], d["p"][:, 0]
    passes = d["a"][:, 1]
    tick = [round(e["frame"] / step) for e in events]
    keep = [True] * len(events)

    # Quiet, uncertain final contacts without an outgoing ball can be a
    # defender moving toward a ball that has already hit the floor.
    for i, e in enumerate(events):
        if i == 0 or e["action"] in ("serve", "block"):
            continue
        if i + 1 < len(events) and events[i + 1]["action"] != "serve":
            if events[i + 1]["frame"] - e["frame"] <= 2.6 * fps:
                continue
        t = tick[i]
        if not 0 < t < len(x) - 1 or heat[t] >= 0.95 or not valid[t - 1 : t + 2].all():
            continue
        flux, rise, _ = _impact(scene, t - 1, t + 2)
        if max(flux, rise) >= 1:
            continue
        p = ids[e["actor"]]
        local = x[t - 1 : t + 2, p]
        attempt = events[i - 1]["action"] in ("attack", "freeball", "pass")
        weak = local[:, _OUTGOING].max() < 2 and (attempt or not local[:, _VISIBLE].any())
        if weak or actor[t, p] < 0.5:
            keep[i] = False

    recovered = []
    for i, e in enumerate(events):
        if not keep[i] or e["action"] not in ("serve", "attack"):
            continue
        serve = e["action"] == "serve"
        nxt = events[i + 1] if i + 1 < len(events) else None
        if nxt and nxt["action"] == "block":
            continue
        t = tick[i]
        stop = tick[i + 1] if nxt else len(x)
        if serve and (not nxt or nxt["action"] != "pass" or stop - t > 26):
            continue
        start = t + (6 if serve else 3)
        end = min(t + (17 if serve else 9), stop - 3, len(x) - 1)
        context = slice(t, stop + 1 if serve else end + 2)
        if end <= start or not valid[context].all() or not (near[context] == near[t]).all():
            continue

        # Pick the most likely pass first. Two of three acoustic cues must
        # then support this peak at the same tick or one tick later.
        candidates = []
        for j in range(start, end):
            p = int(actor[j].argmax())
            if near[t, p] == near[t, ids[e["actor"]]]:
                continue
            h, a, c = float(heat[j]), float(passes[j]), float(actor[j, p])
            if h >= 0.15 and a >= 0.9 and c >= 0.9:
                candidates.append((h * a * c, j, p, h, a, c))
        if not candidates:
            continue
        _, j, p, h, a, c = max(candidates)
        if np.median(_impact(scene, j, j + 2)) < 1:
            continue
        if serve:
            # Move a late reception to an earlier turn by the same player.
            if nxt["actor"] != players[p] or not keep[i + 1] or stop - j > 7:
                continue
            if min(x[j - 1 : j + 2, p, col].max() for col in (_OUTGOING, _TURN)) < 1:
                continue
            keep[i + 1] = False
        other = int(np.argsort(-actor[j])[1])
        recovered.append(
            dict(
                frame=j * step,
                actor=players[p],
                action="pass",
                score=h,
                actorScore=c,
                actionScore=a,
                alternative=players[other],
                alternativeScore=float(actor[j, other]),
            )
        )
    out = [e for i, e in enumerate(events) if keep[i]] + recovered
    return sorted(out, key=lambda e: (e["frame"], e["action"] == "block"))
