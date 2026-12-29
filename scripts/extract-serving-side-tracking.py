"""Regenerate player and ball evidence for the reviewed serving-side study.

Input media paths are resolved by the private catalog. Supply the archived
source-excluded ONNX exports separately. Never substitute the refit detector
for a held source. No frame cache, descriptors or images are written.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.frame_pipeline import DEFAULT_WORKERS, ordered_map
from analysis.private_ledger import private_value
from analysis.serving_side_ball_peaks import ticks

# Each row of the detector training manifest held out the listed source groups.
HELD = (("source-group-012", "source-group-013"), ("source-group-003", "source-group-007"),
        ("source-group-010", "source-group-005"))
DIGESTS = {
    "player": ("121727309f5c92a600433a2e37a963b4be5a3597c0ff82107cdcd3d9e101587e",
               "b664b081a540428fd2ec614aadaf947ffe0971eb0c3865a3ac2fabe6fc2f437e",
               "a619629c498fa3c02a3930b301a9dd02ad53a7faf334ada5c6e9c33275fef3c1",
               "fc8a0a4291c0e4726504cf94a56b81dc5a25ccd006a80b56fb4e8a350e19cbef"),
    "ball": ("42e2b1cb6c1196617b828813716d90f9bfc3639d96d00d536b870871f7811072",
             "db200b282618baefa943911b79a68911e0542db9fd39daa4601754d892bf9925",
             "55acefb2c8196ff3dfe165a294882876d99fd1b8b17156bbe016b2f49111c4f6",
             "34731b18ce8e0531aeacb77b232d1ecbc96bc41de0888772f98d22f54e3ef897"),
}


def session(graphs, kind, fold):
    import onnxruntime as ort

    data = (graphs / f"{kind}-{fold}.onnx").read_bytes()
    if sha256(data).hexdigest() != DIGESTS[kind][fold]:
        raise ValueError("Detector weights differ from the registered export")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])


def decode(path, wanted):
    """Sample nearest presentation times, allowing for variable-rate footage."""
    import av

    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        step = float(stream.time_base)
        i = 0
        while i < len(wanted):
            first = wanted[i] / 10
            if first > 1:
                clip.seek(int((first - .3) / step), stream=stream, backward=True)
            previous = None
            for frame in clip.decode(stream):
                time = frame.pts * step
                goal = wanted[i] / 10
                if time + 1e-7 >= goal:
                    choose = frame if previous is None or time - goal < goal - previous.pts * step else previous
                    if abs(choose.pts * step - goal) > .06:
                        raise ValueError("Missing presentation time")
                    yield wanted[i], choose.reformat(width=512, height=288, format="bgr24",
                                                     interpolation="BILINEAR").to_ndarray()
                    i += 1
                    if i == len(wanted) or wanted[i] - wanted[i - 1] > 50:
                        break
                previous = frame
            else:
                if previous and i + 1 == len(wanted) and wanted[i] / 10 - previous.pts * step < .05:
                    yield wanted[i], previous.reformat(width=512, height=288, format="bgr24").to_ndarray()
                    return
                raise ValueError("Incomplete video")


def _batches(frames, starts, use_player, centers_needed):
    """Resolve history on the reader. Keep the original groups of four centers."""
    needed = set(ticks(starts)) if centers_needed is None else {
        t + delta for t in centers_needed for delta in (-1, 0, 1)
    }
    last, small = {}, {}
    batch, centers = [], []

    def pack():
        # Neighboring triplets share frame references until this single copy.
        return "ball", centers, np.stack(batch).reshape(len(centers), 3, *batch[0].shape)

    for t, frame in frames:
        if use_player and t % 5 == 0:
            image = cv2.resize(frame, (224, 126), interpolation=cv2.INTER_LINEAR)[30:]
            if t - 5 in small:
                rgb = np.dstack((image, cv2.absdiff(image, small[t - 5])))
                x = rgb.transpose(2, 0, 1).astype("f") / 128
                x[:3] -= 1
                yield "player", [t], x[None]
            small = {t: image}
        if t in needed:
            if t - 1 not in last:
                last.clear()
            last[t] = frame
            if t - 2 in last:
                first = last.pop(t - 2)
                if centers_needed is not None and t - 1 not in centers_needed:
                    continue
                batch.extend((first, last[t - 1], last[t]))
                centers.append(t - 1)
                if len(centers) == 4:
                    yield pack()
                    batch, centers = [], []
    if batch:
        yield pack()


def extract(frames, starts, player, ball, *, centers_needed=None, workers=DEFAULT_WORKERS):
    def predict(job):
        kind, indices, images = job
        if kind == "player":
            values = player.run(None, {"image": images})[0]
        else:
            values, = ball.run(["peaks"], {"images": images})
        return kind, indices, values

    maps, peaks = {}, {}
    jobs = _batches(frames, starts, player is not None, centers_needed)
    for kind, indices, values in ordered_map(predict, jobs, workers=workers):
        target = maps if kind == "player" else peaks
        target.update(zip(indices, values, strict=True))
    return maps, peaks


def run(prepared, graphs, output, automatic=None, ball_windows=False, workers=DEFAULT_WORKERS):
    catalog = {r["id"]: r for r in json.loads(Path(private_value("private-reference-0228")).read_bytes())["records"]}
    tasks = json.loads((prepared / "tasks.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    for key, task in tasks.items():
        has_auto = automatic and (automatic / f"{key}.json").is_file()
        if automatic and not has_auto and not ball_windows:
            continue
        item = catalog[private_value(key)]
        if item["protected"] or not item["consent"]["analyze"]:
            raise ValueError("Unauthorized recording")
        group = task["group"]
        if group not in (*sum(HELD, ()), "source-group-002", "source-group-009"):
            raise ValueError("Unrecognized serving group")
        fold = next((j for j, held in enumerate(HELD) if group in held), 3)
        rows = []
        if has_auto:
            replay = json.loads((automatic / f"{key}.json").read_bytes())
            if (replay["model"] != "distilled-large-recall-v1"
                    or abs(replay["duration"] - item["durationSeconds"]) >= .25):
                raise ValueError("Unexpected replay model or timeline")
            # Match the comparison's unbroken time segments. Ranking uses
            # every candidate inside them before any serve labels are joined.
            segments = sorted({(l, h) for _, _, l, h in task["rows"]})
            rows = [(t, l, h) for t, _ in replay["rallies"] for l, h in segments if l <= t < h]
        if ball_windows:
            rows.extend((a, l, h) for _, a, l, h in task["rows"])
            centers = {tick for a, l, h in rows
                       for tick in range(round(a * 10) - 25, round(a * 10) + 36)
                       if l <= (tick - 1) / 10 and (tick + 1) / 10 < h}
            wanted = sorted({t + delta for t in centers for delta in (-1, 0, 1)})
            _, peaks = extract(decode(item["video"], wanted), [], None, session(graphs, "ball", fold),
                               centers_needed=centers, workers=workers)
            if set(peaks) != centers:
                raise ValueError("Incomplete expanded ball detector coverage")
            np.savez(output / f"{key}-ball.npz", ticks=list(peaks), peaks=np.stack(list(peaks.values())))
            continue
        if automatic:
            wanted = sorted({5 * round(j / 5) for t, l, h in rows
                             for j in range(round(t * 10) - 40, round(t * 10) + 41, 5)
                             if l <= round(j / 5) / 2 < h})
            maps, _ = extract(decode(item["video"], wanted), [], session(graphs, "player", fold), None,
                              workers=workers)
            np.savez(output / f"{key}.npz", rows=rows, ticks=list(maps), raw=np.stack(list(maps.values())),
                     total=len(replay["rallies"]))
            continue
        wanted = sorted({t for _, a, left, right in task["rows"]
                         for t in range(round(a * 10) - 40, round(a * 10) + 41) if left <= t / 10 < right})
        maps, peaks = extract(decode(item["video"], wanted), [r[1] for r in task["rows"]],
                              session(graphs, "player", fold), session(graphs, "ball", fold), workers=workers)
        np.savez(output / f"{key}-player.npz", ticks=list(maps), raw=np.stack(list(maps.values())))
        np.savez(output / f"{key}-ball.npz", ticks=list(peaks), peaks=np.stack(list(peaks.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared", "graphs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--automatic", type=Path, help="Compute only player grids at automatic rally starts")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="CPU inference workers per recording (default %(default)s, use 1 for serial execution)")
    parser.add_argument("--ball-windows", action="store_true",
                        help="Generate expanded ball peaks for reviewed starts plus any --automatic starts")
    run(**vars(parser.parse_args()))
