"""Compare tracking features with frozen source-held serving-side decisions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.private_ledger import private_value
from analysis import serving_side_selective_metrics as metrics

ARM = "09-neural-centered"
SEEDS = (3407, 1729, 20260918)


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(out):
    """Freeze reviewed directions, source masks and the three seed predictions."""
    original = Path(private_value("private-reference-0240"))
    inputs = read(Path(private_value("private-reference-0225")) / "inputs.json")
    source = Path(private_value("private-reference-0226"))
    registration = read(original / "registration.json")["contract"]
    require(sha256(source.read_bytes()).hexdigest() == registration["inputs"]["dataset"]["sha256"],
            "Unexpected serving dataset")
    dataset = read(source)
    require(dataset["scope"] == "development" and dataset["dataPolicy"]["protectedTestIncluded"] is False,
            "Expected development data only")
    aliases = read(inputs["ledger"])["originalToAlias"]
    labels = read(inputs["reviews"])["decisions"] | read(inputs["corrections"])["corrections"]
    quality = {r["recordingId"]: r["intervals"] for r in read(inputs["quality"])["records"]}
    catalog = {r["id"]: r for r in read(private_value("private-reference-0228"))["records"]}
    rows = read(original / "rows.json")
    tasks = {}
    groups = {}
    population = (s for s in dataset["rows"] if s["environment"] != "beach")
    for i, (x, row) in enumerate(zip(population, rows, strict=True)):
        rec = x["recordingId"]
        item = catalog[rec]
        key = aliases[rec]
        group = aliases[x["sourceGroup"]]
        require(x["sourceSplit"] != "test" and not item["protected"] and item["consent"]["analyze"]
                and x["sourceGroup"] not in dataset["dataPolicy"]["protectedSourceGroupsExcluded"],
                "Protected or unauthorized record")
        require(labels[x["rallyId"]] == x["decision"] and x["decision"] in ("near", "far")
                and i == row["rowIndex"] and key == row["recordingIndex"] and group == row["sourceGroup"]
                and int(x["decision"] == "near") == x["label"] == row["label"], "Misaligned serving labels")
        require(groups.setdefault(item["sourceGroup"], group) == group, "Recording family crosses folds")
        anchor = float(x["serveAnchor"])
        left, right = 0., item["durationSeconds"]
        for span in item.get("ignoredIntervals", []) + quality.get(rec, []):
            start, end = float(span["start"]), float(span["end"])
            require(not start <= anchor < end, "Excluded anchor")
            if end <= anchor:
                left = max(left, end)
            if start > anchor:
                right = min(right, start)
        require(left <= anchor < right, "Out-of-range serve")
        allowed = item["consent"]["train"] and not item.get("inferenceOnly", False)
        task = tasks.setdefault(key, dict(group=group, allow=allowed, rows=[]))
        task["rows"].append([i, anchor, left, right])
    require(len(tasks) == 26 and len(rows) == 968, "Original serve population changed")
    seeds, decisions = [], []
    source_ids = np.array([r["sourceGroup"] for r in rows])
    with np.load(original / "results" / ARM / "predictions.npz") as predictions:
        for seed in SEEDS:
            scores = predictions[f"{seed}-0.98-scores"]
            action = predictions[f"{seed}-0.98-decisions"]
            for group in np.unique(source_ids):
                folder = original / "fits" / ARM / str(seed) / group
                meta = read(folder / "completed.json")
                ix = np.flatnonzero(source_ids == group)
                require(meta["heldRows"] == ix.tolist() and meta["excludedGroups"] == [group]
                        and not np.isin(meta["trainingRows"], ix).any(), "Outer fold mismatch")
                policy = read(original / "selection" / ARM / str(seed) / "0.98" / f"{group}.json")["selected"]
                with np.load(folder / "scores.npz") as archive:
                    logits = archive[str(policy["epoch"])][:, :2].astype(float)
                raw = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
                mass = raw.sum(axis=1)
                replay = np.column_stack((raw[:, 1] / mass, np.minimum(1, mass)))
                np.testing.assert_allclose(scores[ix], replay, rtol=0, atol=1e-12)
                calls = metrics.decisions(replay, policy["farCutoff"], policy["nearCutoff"])
                np.testing.assert_array_equal(calls, action[ix])
            seeds.append(scores)
            decisions.append(action)
        baseline = predictions["consensus-0.98-decisions"]
    out.mkdir(exist_ok=True, parents=True)
    write(out / "tasks.json", tasks)
    write(out / "rows.json", rows)
    np.savez(out / "baseline.npz", seeds=np.stack(seeds, 1), decisions=np.stack(decisions, 1),
             baseline=baseline)
    print("Verified development cohort and 24 held-source policies")


def features(root, tasks, rows):
    from analysis.serving_side_ball_peaks import NAMES, features_from_peaks
    from analysis.serving_side_formation import features_from_players
    from analysis.serving_side_tracking import recording_features

    player = np.full((len(rows), 576), np.nan)
    ball = np.full((len(rows), 2 * len(NAMES)), np.nan)
    allowed = np.zeros(len(rows), bool)
    seen = set()
    for key, task in tasks.items():
        positions, starts, left, right = zip(*task["rows"])
        ids = list(positions)
        require(not seen.intersection(ids) and len(set(ids)) == len(ids)
                and all(rows[i]["recordingIndex"] == key and rows[i]["sourceGroup"] == task["group"]
                        for i in ids), "Misaligned detector rows")
        seen.update(ids)
        bounds = list(zip(left, right))
        allowed[ids] = task["allow"]
        with np.load(root / f"{key}-player.npz") as cache:
            p = features_from_players(starts, cache["ticks"], cache["raw"], bounds)
        with np.load(root / f"{key}-ball.npz") as cache:
            peaks = dict(zip(cache["ticks"], cache["peaks"], strict=True))
            b = features_from_peaks(starts, peaks, bounds=bounds)
        player[ids] = recording_features(p)
        ball[ids] = recording_features(b)
    require(len(seen) == len(rows) and allowed.sum() == 902, "Training scope changed")
    return player, ball, allowed


def standalone_checks(rows, probabilities, cuts, budget):
    """Exploratory controls. The pooled ranking is a diagnostic only."""
    more = {}
    recs = np.array([r["recordingIndex"] for r in rows])
    for name in ("players", "ball", "both", "mean"):
        p = probabilities[name]
        high = np.maximum(p, 1 - p)
        side = (p >= .5).astype(np.int8)
        more["fixed-" + name] = np.where(high >= (.90 if name == "mean" else .95), side, -1)
        rank = np.argsort(np.argsort(-high, kind="stable"))
        more["pooled-" + name] = np.where(rank < budget, side, -1)
        if name != "mean":
            limits = np.array([cuts[name][r["sourceGroup"]]["coverage"] for r in rows])
            more["coverage-" + name] = np.where(high >= limits, side, -1)
            calls = np.full(len(rows), -1, np.int8)
            for rec in np.unique(recs):
                ix = np.flatnonzero(recs == rec)
                take = ix[np.argsort(-high[ix], kind="stable")[:round(.8 * len(ix))]]
                calls[take] = side[take]
            more["clip-" + name] = calls
    p = probabilities["players"]
    for name in ("ball", "both"):
        q = probabilities[name]
        agree = (p >= .5) == (q >= .5)
        confident = np.maximum(np.abs(p - .5), np.abs(q - .5)) >= .45
        more["agree-" + name] = np.where(agree & confident, (p >= .5).astype(np.int8), -1)
    return more


def automatic_timing(rows, tasks, folder, player, allowed, cuts, reference):
    """Freeze the standalone classifier and replace only its candidate windows."""
    from analysis.interaction_labels import match_frames
    from analysis.serving_side_formation import features_from_players
    from analysis.serving_side_tracking import fit, recording_features

    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["sourceGroup"] for r in rows])
    matched, calls = [], []
    anchors = detected = valid = 0
    recordings = []
    for file in sorted(folder.glob("*.npz")):
        key = file.stem
        task = tasks[key]
        recordings.append(key)
        source = task["group"]
        train = allowed & (groups != source)
        model = fit([player[train]], labels[train], groups[train])
        with np.load(file) as a:
            times, left, right = a["rows"].T
            p = features_from_players(times, a["ticks"], a["raw"], list(zip(left, right)))
            detected += int(a["total"])
        near = model.near(recording_features(p))
        high = np.maximum(near, 1 - near) >= cuts[source]["coverage"]
        pred = np.where(high, (near >= .5).astype(int), -1)
        truth = task["rows"]
        anchors += len(truth)
        valid += len(times)
        pairs = match_frames([round(q[1] * 1000) for q in truth], [round(t * 1000) for t in times], 1000)
        for i, j in pairs:
            if truth[i][2] <= times[j] < truth[i][3]:
                matched.append(truth[i][0])
                calls.append(pred[j])
    require(len(matched) > 0, "No matched serve windows")
    subset = [rows[i] for i in matched]
    return dict(recordings=recordings, referenceServes=anchors, candidates=detected,
                validCandidates=valid, matched=len(matched), toleranceSeconds=1,
                changedDecisions=int(np.count_nonzero(reference[matched] != calls)),
                reviewedTiming=metrics.evaluate(subset, reference[matched]),
                automaticTiming=metrics.evaluate(subset, np.asarray(calls)))


def transitions(labels, first, second):
    """Rows represent the first policy, columns the second, both in review/correct/wrong order."""
    def state(calls):
        return np.where(calls < 0, 0, np.where(calls == labels, 1, 2))

    return np.bincount(3 * state(first) + state(second), minlength=9).reshape(3, 3).tolist()


def paired_recovery(rows, models, player_near):
    players = models["coverage-players"]
    combined = models["coverage-both"]
    labels = np.asarray([row["label"] for row in rows])
    reviews = players < 0
    reviewed_rows = [row for row, review in zip(rows, reviews, strict=True) if review]
    recordings = np.asarray([r["recordingIndex"] for r in rows])
    disagreements = ~reviews & (combined >= 0) & (players != combined)
    recovered = {}
    for name in ("recover-both", "review-only-ball"):
        calls = models[name]
        extra = reviews & (calls >= 0)
        # Diagnostic only. Match each video's number of recovered calls using
        # player confidence alone. This budget is unknown at deployment.
        matched = players.copy()
        for rec in np.unique(recordings):
            pool = np.flatnonzero(reviews & (recordings == rec))
            count = int(extra[pool].sum())
            order = np.argsort(-np.abs(player_near[pool] - .5), kind="stable")
            chosen = pool[order[:count]]
            matched[chosen] = player_near[chosen] >= .5
        recovered[name] = dict(
            fromPlayerReviews=metrics.evaluate(reviewed_rows, calls[reviews]),
            playersAtMatchedReviewCount=metrics.evaluate(rows, matched)["pooled"],
            recordings=len({rows[i]["recordingIndex"] for i in np.flatnonzero(extra)}),
            sourceGroups=len({rows[i]["sourceGroup"] for i in np.flatnonzero(extra)}),
        )
    return dict(playersVsBothReviewCorrectWrong=transitions(labels, players, combined),
                automaticDisagreements=int(disagreements.sum()),
                playersRightOnDisagreements=int(np.sum(disagreements & (players == labels))),
                combinedRightOnDisagreements=int(np.sum(disagreements & (combined == labels))),
                recovery=recovered)


def compare(root, evidence, out, automatic=None):
    from analysis.serving_side_tracking import augment, crossfit, recover, review_only_ball, Verifier

    rows = read(root / "rows.json")
    tasks = read(root / "tasks.json")
    with np.load(root / "baseline.npz") as archive:
        near, mass = archive["seeds"].transpose(2, 0, 1)
        decisions, original = archive["decisions"], archive["baseline"]
    np.testing.assert_array_equal(augment(near, decisions, minimum_votes=3), original)
    player, ball, allowed = features(evidence, tasks, rows)
    y = np.asarray([r["label"] for r in rows])
    out.mkdir(exist_ok=True, parents=True)
    models = {"baseline": original, "twoVotes": augment(near, decisions)}
    probabilities = {"baseline": near.mean(axis=1)}
    cutoffs = {}
    for name, blocks in (("players", [player]), ("ball", [ball]), ("both", [player, ball])):
        p, calls, cuts, model = crossfit(rows, blocks, allowed)
        cutoffs[name] = cuts
        probabilities[name] = p
        models[name] = calls
        models["verify-" + name] = augment(near, decisions, p)
        path = out / f"{name}.npz"
        np.savez(path, **asdict(model))
        with np.load(path) as params:
            loaded = Verifier(**dict(params))
        x = np.column_stack(blocks)
        np.testing.assert_allclose(loaded.near(x), model.near(x), atol=1e-12)
    both = probabilities["both"]
    models["veto"] = augment(near, decisions, both, veto=True)
    models["oneVote"] = augment(near, decisions, both, minimum_votes=1)

    # Label-free comparator. Take the strongest unanimous reviews by the
    # weakest seed's evidence until reaching the primary hybrid's coverage.
    margin = np.min(mass * np.maximum(near, 1 - near), axis=1)
    sides = near >= .5
    pool = np.flatnonzero((original == -1) & (sides == sides[:, :1]).all(axis=1))
    amount = np.sum((original < 0) & (models["verify-both"] >= 0))
    picked = pool[np.argsort(-margin[pool], kind="stable")[:amount]]
    matched = original.copy()
    matched[picked] = sides[picked, 0]
    models["matchedBudget"] = matched
    probabilities["mean"] = np.mean([probabilities[n] for n in ("players", "ball", "both")], axis=0)
    models.update(standalone_checks(rows, probabilities, cutoffs, int((original >= 0).sum())))
    players, combined = models["coverage-players"], models["coverage-both"]
    models["recover-both"] = recover(players, combined)
    models["prefer-both"] = recover(players, combined, prefer_combined=True)
    models["review-only-ball"] = review_only_ball(rows, players, player, ball, allowed, cutoffs["both"])
    if automatic:
        timing = automatic_timing(rows, tasks, automatic, player, allowed, cutoffs["players"],
                                  models["coverage-players"])
        write(out / "timing.json", timing)
    results = {}
    for name, calls in models.items():
        summary = metrics.evaluate(rows, calls, probabilities.get(name))
        summary["eligible"] = metrics.evaluate([r for r, ok in zip(rows, allowed) if ok], calls[allowed])["pooled"]
        summary["byRecording"] = {
            key: metrics.evaluate([rows[i] for i in ix], calls[ix])["pooled"]
            for key, task in tasks.items() for ix in [[r[0] for r in task["rows"]]]
        }
        summary["transitionReviewCorrectWrong"] = transitions(y, original, calls)
        results[name] = summary
        s = summary["pooled"]
        print(name, s["correct"], s["errors"], s["reviewed"], s["precision"],
              s["nearPrecision"], s["farPrecision"], summary["sourceGroupMacroPrecision"],
              s.get("underlyingErrors", ""))
    write(out / "results.json", dict(primary="verify-both", population="reviewed non-beach development serves",
                                      missingBall=int(ball[:, 0].sum()), models=results, thresholds=cutoffs,
                                      pairedRecovery=paired_recovery(rows, models, probabilities["players"])))
    np.savez(out / "held-predictions.npz", **models, **{"near-" + k: v for k, v in probabilities.items()})
    np.savez(out / "tracking.npz", player=player, ball=ball, allowed=allowed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Read and verify the private development archives")
    parser.add_argument("--evidence", type=Path, help="Directory of source-excluded player grids and ball peaks")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--automatic", type=Path, help="Additional player grids at predicted rally starts")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepared)
    if args.evidence and args.output:
        compare(args.prepared, args.evidence, args.output, args.automatic)
    elif not args.prepare or args.evidence or args.output:
        parser.error("Supply --prepare and/or both --evidence and --output")
