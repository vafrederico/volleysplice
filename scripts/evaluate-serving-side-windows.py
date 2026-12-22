"""Compare 10 Hz ball windows for player-first recovery or standalone joint scoring.

Pass the same prepared rows and output directory used for the original tracking
experiment as --prepared and --reference. --evidence holds source-excluded ball
peaks over the union of requested windows. --automatic is the optional folder
of automatic-start player grids. Keep all outputs private.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.serving_side_ball_peaks import NAMES, features_from_peaks
from analysis.serving_side_selective_metrics import evaluate
from analysis.serving_side_tracking import confidence_calls, crossfit, fit, recording_features, recover, review_only_ball
from analysis.serving_side_window_replay import evaluate_replay, prepare_replay, replay_joint_scores

# Inclusive detector centers and feature clock offset, in 100 ms units.
WINDOWS = {
    "current": (-15, 25, 0), "primary": (-5, 15, 0),
    "trim": (-10, 20, 0), "skip-before": (-5, 25, 0), "skip-after": (-15, 15, 0),
    "centered": (-10, 10, 0), "after": (0, 20, 0),
    "short": (-5, 10, 0), "launch": (0, 15, 0), "first-second": (0, 10, 0),
    "shift-primary-early": (-10, 10, -5), "shift-primary-late": (0, 20, 5),
    "long": (-25, 35, 0), "earliest": (-25, 15, -10), "earlier": (-20, 20, -5),
    "later": (-10, 30, 5), "latest": (-5, 35, 10),
}


def read(path):
    return json.loads(path.read_bytes())


def window_matrix(tasks, peaks_dir, players, window, offset):
    size = sum(len(task["rows"]) for task in tasks.values())
    if players is not None and len(players) != size:
        raise ValueError("Unaligned player calls and windows")
    matrix = np.empty((size, 2 * len(NAMES)))
    visited = np.zeros(size, dtype=bool)
    counts = {"full": 0, "selective": 0}
    for key, task in tasks.items():
        ids, starts, left, right = zip(*task["rows"], strict=True)
        ids = np.asarray(ids)
        if (ids < 0).any() or (ids >= size).any() or visited[ids].any() or len(np.unique(ids)) != len(ids):
            raise ValueError("Invalid or duplicate candidate index")
        visited[ids] = True
        with np.load(peaks_dir / f"{key}-ball.npz") as f:
            ticks, peaks = f["ticks"], f["peaks"]
        if (len(np.unique(ticks)) != len(ticks) or peaks.shape != (len(ticks), 12, 3)
                or not np.issubdtype(ticks.dtype, np.integer)):
            raise ValueError("Inconsistent ball evidence")
        stream = dict(zip(ticks, peaks, strict=True))
        requested = set()
        deferred = set()
        for i, t, a, b in task["rows"]:
            center = round(t * 10)
            needed = {k for k in range(center + window[0], center + window[1] + 1)
                      if a <= (k - 1) / 10 and (k + 1) / 10 < b}
            requested.update(needed)
            if players is not None and players[i] < 0:
                deferred.update(needed)
        if not requested.issubset(stream):
            raise ValueError(f"Missing required ball evidence for {key}, window {window}")
        counts["full"] += len(requested)
        counts["selective"] += len(deferred)
        raw = features_from_peaks(starts, stream, list(zip(left, right, strict=True)),
                                  window=window, offset=offset)
        matrix[ids] = recording_features(raw)
    if not visited.all():
        raise ValueError("Incomplete recording list")
    return matrix, counts


def frozen_scores(rows, player, original_ball, test_ball, allowed):
    groups = np.asarray([r["sourceGroup"] for r in rows])
    labels = np.asarray([r["label"] for r in rows])
    result = np.empty(len(rows))
    for source in np.unique(groups):
        test = groups == source
        train = allowed & ~test
        model = fit([player[train], original_ball[train]], labels[train], groups[train])
        result[test] = model.near(np.column_stack((player[test], test_ball[test])))
    return result


def summarize(rows, players, calls, reference, allowed):
    reviewed = players < 0
    if not np.array_equal(players[~reviewed], calls[~reviewed]):
        raise ValueError("A player decision was overridden")
    original = reference[reviewed]
    now = calls[reviewed]
    y = np.asarray([r["label"] for r in rows])[reviewed]
    changed = np.flatnonzero(calls != reference)
    def counts(mask):
        selected = [row for row, take in zip(rows, mask, strict=True) if take]
        return evaluate(selected, calls[mask])["pooled"]
    return dict(all=evaluate(rows, calls), recovered=counts(reviewed),
                trainingEligible=counts(allowed),
                newlyRight=int(np.sum((now == y) & (original != y))),
                lostRight=int(np.sum((original == y) & (now != y))),
                newlyWrong=int(np.sum((now >= 0) & (now != y) & (now != original))),
                fixedOrDeferred=int(np.sum((original >= 0) & (original != y) & (now != original))),
                changedRows=changed.tolist(),
                changedRecordings=len({rows[i]["recordingIndex"] for i in changed}),
                changedSources=len({rows[i]["sourceGroup"] for i in changed}))


def standalone_study(rows, tasks, evidence, output, replay, names, player, original, allowed, baseline):
    """Fit each joint window independently and pair calls before looking at labels."""
    groups = np.asarray([r["sourceGroup"] for r in rows])
    reviewed, automatic, configs = {}, {}, {}
    if replay:
        auto_groups = np.concatenate([np.repeat(rec.source, len(rec.starts)) for rec in replay.recordings])
        starts = np.cumsum([0] + [len(rec.starts) for rec in replay.recordings[:-1]])
        matched = np.concatenate([rec.matched + start
                                  for rec, start in zip(replay.recordings, starts, strict=True)])
        np.testing.assert_array_equal(auto_groups[matched], groups[replay.truth])

    for name in names:
        lo, hi, offset = WINDOWS[name]
        ball, counts = window_matrix(tasks, evidence, None, (lo, hi), offset)
        if name == "current":
            np.testing.assert_array_equal(ball, original)
        near, _, cuts, model = crossfit(rows, [player, ball], allowed)
        configs[name] = dict(window=[lo, hi], offset=offset, predictions=counts["full"], cutoffs=cuts)
        arrays = dict(near=near, **vars(model))
        if replay:
            arrays["autoNear"] = np.concatenate([
                scores for _, scores, _, _ in replay_joint_scores(
                    replay, ball, evidence, window=(lo, hi), offset=offset)])
        for target, field in ((80, "coverage"), (85, "coverage85"), (90, "coverage90")):
            key = f"{name}-{target}"
            reviewed[key] = confidence_calls(near, [cuts[g][field] for g in groups])
            if replay:
                automatic[key] = confidence_calls(arrays["autoNear"], [cuts[g][field] for g in auto_groups])
        np.savez(output / f"joint-{name}.npz", **arrays)
        print(name, counts["full"], flush=True)

    np.testing.assert_array_equal(reviewed["current-80"], baseline)
    # Both heads rank all starts within each recording. A fallback only changes
    # the decision on a deferral. Its ball evidence is never ranked on that subset.
    for calls in (reviewed, automatic):
        for first in ("current-80", "primary-85", "skip-before-85"):
            if first in calls and "shift-primary-late-80" in calls:
                calls[first + "+shift80"] = recover(calls[first], calls["shift-primary-late-80"])
    results = {}
    for key, calls in reviewed.items():
        row = results[key] = {"reviewed": evaluate(rows, calls)}
        if replay:
            subset = [rows[i] for i in replay.truth]
            row.update(pairedReviewed=evaluate(subset, calls[replay.truth])["pooled"],
                       pairedAutomatic=evaluate(subset, automatic[key][matched])["pooled"],
                       allAutomaticReviews=int((automatic[key] < 0).sum()))
    np.savez(output / "joint-reviewed.npz", **reviewed)
    if replay:
        np.savez(output / "joint-automatic.npz", matched=matched, truth=replay.truth, **automatic)
    report = dict(windows=configs, policies=results)
    (output / "joint-results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                               encoding="utf8")


def run(prepared, reference, evidence, output, automatic=None, cases=None, standalone=False):
    rows = read(prepared / "rows.json")
    tasks = read(prepared / "tasks.json")
    cuts = read(reference / "results.json")["thresholds"]
    with np.load(reference / "tracking.npz") as f:
        player, original, allowed = f["player"], f["ball"], f["allowed"]
    with np.load(reference / "held-predictions.npz") as f:
        players = f["coverage-players"]
        baseline = f["coverage-both"]
        old = {"selective": f["review-only-ball"], "full": f["recover-both"]}
        base_near = f["near-both"]
    if (len(rows) != 968 or len(tasks) != 26 or len(players) != len(rows)
            or allowed.dtype != bool or allowed.sum() != 902 or (players < 0).sum() != 194):
        raise ValueError("Wrong study population")
    for rec, task in tasks.items():
        for i, *_ in task["rows"]:
            if (rows[i]["rowIndex"] != i or rows[i]["recordingIndex"] != rec
                    or rows[i]["sourceGroup"] != task["group"] or task["allow"] != allowed[i]):
                raise ValueError("Mismatched source or training permission")
    replay = prepare_replay(rows, tasks, automatic, player, allowed, cuts["players"]) if automatic else None
    if replay and (len(replay.recordings) != 10 or replay.reference_serves != 390
                   or sum(len(r.starts) for r in replay.recordings) != 420 or len(replay.truth) != 324):
        raise ValueError("Expected the complete matched automatic-start population")
    output.mkdir(exist_ok=True, parents=True)
    names = dict.fromkeys(["current", *(cases or WINDOWS)])
    if standalone:
        return standalone_study(rows, tasks, evidence, output, replay, names, player, original, allowed, baseline)
    for name in names:
        lo, hi, offset = WINDOWS[name]
        ball, workload = window_matrix(tasks, evidence, players, (lo, hi), offset)
        if name == "current":
            np.testing.assert_array_equal(ball, original)
        report = dict(window=[lo, hi], offset=offset, predictions=workload,
                      missingReviews=int(ball[players < 0, 0].sum()))
        arrays = {}
        for mode in ("frozen", "refit"):
            if mode == "frozen":
                training, cut = original, cuts["both"]
                near = frozen_scores(rows, player, training, ball, allowed)
            else:
                training = ball
                near, _, cut, _ = crossfit(rows, [player, ball], allowed)
            thresholds = np.array([cut[r["sourceGroup"]]["coverage"] for r in rows])
            joint = confidence_calls(near, thresholds)
            calls = dict(full=recover(players, joint),
                         selective=review_only_ball(rows, players, player, ball, allowed, cut,
                                                    training_ball=training))
            if name == "current":
                np.testing.assert_allclose(near, base_near, atol=1e-10, rtol=0)
                for k, v in calls.items():
                    np.testing.assert_array_equal(v, old[k])
            summary = {k: summarize(rows, players, v, old[k], allowed) for k, v in calls.items()}
            if replay:
                summary["automatic"] = evaluate_replay(
                    replay, training, cut, evidence, window=(lo, hi), offset=offset,
                    reference={"players": players, **calls})
            report[mode] = summary
            arrays.update({f"{mode}-{k}": v for k, v in calls.items()})
            arrays[mode + "-near"] = near
            arrays[mode + "-cutoff"] = thresholds
            print(name, mode, workload["selective"], *[
                (summary[k]["recovered"]["correct"], summary[k]["recovered"]["errors"],
                 summary[k]["recovered"]["reviewed"]) for k in ("selective", "full")], flush=True)
        (output / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        np.savez(output / f"{name}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared", "reference", "evidence", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--automatic", type=Path)
    p.add_argument("--standalone", action="store_true",
                   help="Evaluate refitted joint heads directly, without player-only overrides")
    p.add_argument("--cases", nargs="+", choices=list(WINDOWS))
    run(**vars(p.parse_args()))
