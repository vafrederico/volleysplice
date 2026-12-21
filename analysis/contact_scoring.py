"""Contact-only diagnostics, independent of rally/interval model selection."""

from __future__ import annotations
from collections import Counter

from .interaction_labels import match_frames


def align(references, outputs, tolerance):
    """Ordered one-to-one nearest time assignment. Split at guaranteed unmatched gaps."""
    left = [r["frame"] for r in references]
    right = [r["frame"] for r in outputs]
    if left != sorted(left) or right != sorted(right) or tolerance < 0:
        raise ValueError("Expected sorted contacts and nonnegative tolerance")
    i = j = 0
    pairs = []
    while i < len(left) and j < len(right):
        if left[i] < right[j] - tolerance:
            i += 1
            continue
        if right[j] < left[i] - tolerance:
            j += 1
            continue
        a, b = i, j
        i += 1
        j += 1
        while True:
            if i < len(left) and left[i] <= right[j - 1] + tolerance:
                i += 1
            elif j < len(right) and right[j] <= left[i - 1] + tolerance:
                j += 1
            else:
                break
        if (i - a, j - b) == (1, 1):
            pairs.append((a, b))
        else:
            pairs.extend((a + x, b + y) for x, y in match_frames(left[a:i], right[b:j], tolerance))
    return pairs


def counts(ref, pred, tolerance):
    pairs = align(ref, pred, tolerance)
    result = Counter(ref=len(ref), pred=len(pred), tp=len(pairs))
    known = lambda v: v not in (None, "unknown", "other", "?")
    result["joint_ref"] = sum(known(r["actor"]) and known(r["action"]) for r in ref)
    for i, j in pairs:
        r, p = ref[i], pred[j]
        for key in ("actor", "action"):
            if known(r[key]):
                result[key + "_n"] += 1
                result[key] += int(p[key] == r[key])
        if known(r["actor"]) and known(r["action"]):
            result["joint_n"] += 1
            result["joint"] += int(p["action"] == r["action"] and p["actor"] == r["actor"])
    return result


def ratio(n, d):
    return n / d if d else 0.0


def metrics(c):
    # Leave matched unknowns ungraded. Unmatched predictions count against precision.
    joint_pred = c["pred"] - c["tp"] + c["joint_n"]
    return dict(
        reference=c["ref"],
        predicted=c["pred"],
        matched=c["tp"],
        precision=ratio(c["tp"], c["pred"]),
        recall=ratio(c["tp"], c["ref"]),
        f1=ratio(2 * c["tp"], c["ref"] + c["pred"]),
        action=ratio(c["action"], c["action_n"]),
        player=ratio(c["actor"], c["actor_n"]),
        both=ratio(c["joint"], c["joint_n"]),
        jointRecall=ratio(c["joint"], c["joint_ref"]),
        jointF1=ratio(2 * c["joint"], c["joint_ref"] + joint_pred),
        actionN=c["action_n"],
        playerN=c["actor_n"],
        bothN=c["joint_n"],
        jointCorrect=c["joint"],
        jointReference=c["joint_ref"],
    )
