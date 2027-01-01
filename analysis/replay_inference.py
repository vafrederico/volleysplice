"""Run the selected Rally Replay bundle against a local 960x540 proxy.

Use a trusted, extracted release as --bundle. Its private models and decoder
stay outside this checkout. The repository supplies the contact feature code.
"""

import argparse
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from copy import copy
from functools import partial
import importlib.util
import json
from multiprocessing import get_context, shared_memory
from pathlib import Path
import shutil
import sys
from time import perf_counter

import cv2
import numpy as np

from . import contact_pose as pose, devices, features, replay_cache
from .contact_motion import measure_slots
from .contact_occlusion import DEFAULT_WINDOW, window_ticks
from .contact_tracking_predict import _audio, _roster, _visual, _write
from .replay_cpu import pose_model
from .replay_features import FeatureBlocks


def _load_release(root):
    # Only the CLI imports the bundle. Keep the checkout's analysis package
    # loaded, including any improvements since the release was packaged.
    # A spawned trajectory worker must also resolve this checkout's analysis
    # package before the older copy inside the bundle.
    sys.path.append(str(root))
    spec = importlib.util.spec_from_file_location("replay_release", root / "run.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    return release


def _timed(times, name, fn, *args, **kwargs):
    start = perf_counter()
    value = fn(*args, **kwargs)
    times[name] = times.get(name, 0.) + perf_counter() - start
    return value


def _requested(peaks, media, model, wanted, n, **kwargs):
    """The passer check sees only requested samples, even when all were scored."""
    indices = sorted(set(wanted))
    if len(peaks) != n or (indices and (indices[0] < 0 or indices[-1] >= n)):
        raise ValueError("Ball samples disagree with the contact grid")
    selected = np.zeros_like(peaks)
    selected[indices] = peaks[indices]
    return selected


def _compute_paths(name, boxes):
    from .contact_trajectory import trajectory_features

    cv2.setNumThreads(1)
    segment = shared_memory.SharedMemory(name)
    try:
        gray = np.ndarray((len(boxes), 144, 256), np.uint8, buffer=segment.buf)
        return trajectory_features(gray, boxes)
    finally:
        segment.close()


@contextmanager
def _paths(data, workers):
    """Overlap trajectories with roster features without copying the video through a pipe."""
    gray = data["gray"]
    if "paths" in data or workers == 1 or len(gray) < 1200:
        yield data.pop("paths", None)
        return
    # A small container tmpfs can accept the allocation and SIGBUS on write.
    # Leave the serial path in place on hosts without sufficient shared memory.
    try:
        if sys.platform == "linux" and shutil.disk_usage("/dev/shm").free < 2 * gray.nbytes:
            segment = None
        else:
            segment = shared_memory.SharedMemory(create=True, size=gray.nbytes)
    except OSError:
        segment = None
    if segment is None:
        yield None
        return
    try:
        np.ndarray(gray.shape, gray.dtype, buffer=segment.buf)[:] = gray
        # Never fork a process that owns CUDA, codec or ONNX Runtime threads.
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            yield pool.submit(_compute_paths, segment.name, data["boxes"])
    finally:
        segment.close()
        segment.unlink()


def _visible_setters(rows, stream, players, ids, tracks, step):
    """Break a close setter vote only with three measured teammate poses."""
    result = list(rows)
    ticks = [round(row["frame"] / step) for row in rows]
    near, valid = stream["near"], stream["valid"]
    for j, (row, t) in enumerate(zip(rows, ticks)):
        if row["action"] != "set" or not 0 < t < len(ids) - 1:
            continue
        window = slice(t - 1, t + 2)
        if not valid[window].all() or np.any(near[window] != near[t]):
            continue
        i = players.index(row["actor"])
        if np.any(ids[window, i] >= 0):
            continue
        votes = stream["p"][window, 0].astype(float)
        first, k = np.argsort(-votes[1], kind="stable")[:2]
        if first != i or votes[1, k] < .4 or near[t, i] != near[t, k] or np.any(ids[window, k] < 0):
            continue
        if any(rows[a]["actor"] == players[k] and abs(ticks[a] - t) <= 26
               for a in (j - 1, j + 1) if 0 <= a < len(rows)):
            continue
        if (votes[:, k] - votes[:, i]).sum() <= 0:
            continue
        box = tracks[t, k, :4]
        result[j] = dict(row, actor=players[k], actorScore=float(votes[1, k]),
                         alternative=players[i], alternativeScore=float(votes[1, i]),
                         boxFrame=t * step, interpolated=False, bbox960=box.tolist(),
                         center960=((box[:2] + box[2:]) * .5).tolist())
    return result


@contextmanager
def _release_hooks(release, peaks, times, paths=None, measurements=None, *, motion_window=None, valid=None,
                   filter_background=False, sixes_appearance=False, appearance_marks=None):
    # The selected offline release imports detect inside the pass decoder.
    # Scope its overrides to one invocation of this single-recording CLI.
    import passmix.runtime as passes

    hooks = [(passes, "detect", partial(_requested, peaks))]
    if motion_window is not None and hasattr(passes, "finish"):
        finish = passes.finish

        def finish_contacts(rows, stream, players, boxes, pose, views, tracks, **options):
            events = finish(rows, stream, players, boxes, pose, views, tracks, **options)
            return _visible_setters(events, stream, players, views[0][0], tracks, options["fps"] // 10)

        hooks.append((passes, "finish", finish_contacts))
    if motion_window is not None and hasattr(release, "recover_tracks"):
        # The paired sixes branch interpolates after borrowing from the other view.
        hooks.append((release, "recover_tracks", partial(release.recover_tracks, valid_ticks=valid)))
    for name in ("track_features", "track_views", "features", "team_outputs",
                 "adaptive", "refine_local", "checked", "sixes"):
        fn = getattr(release, name)
        if motion_window is not None and name in ("track_features", "track_views"):
            fn = partial(fn, motion_window=motion_window)
        if filter_background and name in ("track_features", "track_views"):
            fn = partial(fn, filter_background=True)
        if sixes_appearance and name == "track_views":
            fn = partial(fn, sixes_appearance=True)
        if appearance_marks is not None and name == "track_features":
            fn = partial(fn, appearance_marks=appearance_marks)
        if paths is not None and name == "track_features":
            fn = partial(fn, trajectories=paths)
        if measurements is not None and name in ("features", "track_features"):
            fn = partial(fn, measurements=measurements)
        hooks.append((release, name, partial(_timed, times, name, fn)))
    if paths is not None:
        # Sixes calls this separately before scoring both roster assignments.
        def trajectories(gray, boxes):
            return paths.result() if isinstance(paths, Future) else paths

        hooks.append((release, "trajectory_features", trajectories))
    originals = [(module, name, getattr(module, name)) for module, name, _ in hooks]
    try:
        for module, name, override in hooks:
            setattr(module, name, override)
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


def _far_detector(release, anchors, near, *, archive=False):
    # The published sixes pass was scored on CPU with one inference thread.
    crop, region = release.geometry(anchors, near)
    part, = region["parts"]
    path = release.ROOT / "wide.onnx"
    if archive:
        # The archived CPU pass used planar convolutions. Newer ORT builds
        # can fuse the FP16 model into a different blocked CPU graph.
        import onnxruntime as ort

        options = pose._cpu_options(1)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    else:
        session = pose_model(path, 1)
    model = pose._Runtime(session, 1, pose._WIDE_SIZE)

    def detect(image, boxes, points):
        pixels = release.preprocess([image], crop)[0]
        tensor = np.empty((1, 3, *pose._WIDE_SIZE), np.uint16)
        for channel, plane in zip(cv2.split(pixels), tensor[0, ::-1]):
            cv2.LUT(channel, pose._HALF_BITS, dst=plane)
        extra = release._extra_pose(model.run(tensor.view(np.float16)), part)
        padded = np.zeros((20, 5), np.float32)
        skeletons = np.zeros((20, 17, 3), np.float32)
        padded[:len(boxes)] = boxes
        skeletons[:len(points)] = points
        return release.merge(padded, skeletons, *extra)

    return detect


def _observe(release, args, cap, count, step, anchors, near, times, cuda):
    ticks, players = near.shape
    root = release.ROOT
    marks = None
    if players == 12 or getattr(args, "roster_appearance", False):
        marks = np.empty((ticks, 20, *release.DESCRIPTOR_SHAPE), np.float32)
    extra = {}
    with ThreadPoolExecutor(2) as pool:
        audio = pool.submit(_timed, times, "audio", _audio, args.audio or args.video, ticks)
        if cuda is not None:
            far = None
            frames = nullcontext()
            if players == 12:
                from .replay_cuda import sixes_frames

                mode = getattr(args, "sixes_pass", "batch")
                far = _far_detector(release, anchors, near, archive=mode == "archive")
                if mode != "linear":
                    frames = closing(sixes_frames(args.video, ticks, step))
            worker = nullcontext()
            if ticks >= 1200 and args.workers > 1:
                worker = ProcessPoolExecutor(1, mp_context=get_context("spawn"),
                                             initializer=cv2.setNumThreads, initargs=(1,))
            with worker as executor, frames as far_frames:
                features = FeatureBlocks(executor) if executor is not None else None
                with devices.cuda_operation("Replay visual inference"):
                    arrays, peaks = _timed(times, "visual", cuda.visual, cap, count, step, times,
                                           marks=marks, far=far, far_frames=far_frames,
                                           workers=args.workers, features=features)
                if features is not None:
                    extra["paths"], extra["measurements"] = _timed(
                        times, "feature_wait", features.result
                    )
                    times["slot_features"] = features.seconds
        else:
            from passcpu.detect import detect

            ball = pool.submit(_timed, times, "ball", detect, args.video, root / "ball.onnx",
                               range(ticks), ticks, fps=step * 10, threads=2)
            models = (pose_model(root / "wide.onnx", 2, workers=args.workers),
                      pose_model(root / "center.onnx", 2, workers=args.workers), 2)
            detector = (release.SixesDetector(*models, anchors, near) if players == 12
                        else pose.DualPoseDetector(*models))
            arrays = _timed(times, "visual", _visual, cap, detector, count, step,
                            landmarks=marks, workers=args.workers)
            peaks = ball.result()
        boxes, crops, gray, points = arrays
        return dict(boxes=boxes, crops=crops, gray=gray, pose=points, peaks=peaks,
                    audio=audio.result(), landmarks=marks, **extra)


def _observations(release, args, cap, count, step, anchors, near, times, roster, cuda):
    cuda_ops = getattr(args, "cuda_ops", None)
    if cuda is not None:
        if cuda_ops is not None and cuda_ops != cuda.cuda_ops:
            raise ValueError("CUDA library does not match the initialized runner")
        cuda_ops = getattr(cuda, "cuda_ops", None)
    if args.cache:
        key = _timed(times, "fingerprint", replay_cache.observation_key, args, release.ROOT, roster,
                     cuda_ops=cuda_ops)
        data = _timed(times, "cache_read", replay_cache.load, args.cache, key)
        if data is not None:
            return data
    if args.device == "cuda" and cuda is None:
        from .replay_cuda import ReplayCuda

        with devices.cuda_operation("Replay model setup"):
            cuda = _timed(times, "model_setup", ReplayCuda, release.ROOT, cuda_ops=cuda_ops)
    data = _observe(release, args, cap, count, step, anchors, near, times, cuda)
    if args.cache:
        if "paths" not in data:
            data["paths"] = _timed(times, "trajectory", release.trajectory_features,
                                   data["gray"], data["boxes"])
            data["measurements"] = _timed(times, "motion_maps", measure_slots,
                                          data["gray"], data["boxes"])
        if key != replay_cache.observation_key(args, release.ROOT, roster, cuda_ops=cuda_ops):
            raise ValueError("Replay inputs changed during feature generation")
        _timed(times, "cache_write", replay_cache.save, args.cache, key, data)
    return data


def predict(release, args, cuda=None):
    requested = getattr(args, "device", "auto")
    if (cuda is not None or getattr(args, "cuda_ops", None) is not None
            or getattr(args, "sixes_pass", "batch") != "batch"):
        if requested == "cpu":
            raise ValueError("CUDA-specific options cannot be used with CPU")
        requested = "cuda"

    def execute(device):
        # Start from a fresh decoder and the appropriate cache on a retry.
        resolved = copy(args)
        resolved.device = device
        return _predict(release, resolved, cuda)

    def long_enough():
        duration = features._ffprobe_info(args.video).get("duration")
        return duration is None or duration >= 15

    report, decision = devices.run_with_device(requested, execute, prefer_cuda=long_enough)
    report.update(decision)
    return report


def _predict(release, args, cuda):
    times = {}
    start = perf_counter()
    roster = json.loads(args.roster.read_text(encoding="utf-8-sig"))
    cap = cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 5])
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = round(rate)
        if (count <= 0 or fps not in (30, 60) or abs(rate - fps) > .01
                or cap.get(cv2.CAP_PROP_FRAME_WIDTH) != 960
                or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) != 540):
            raise ValueError("Expected a 960x540 replay proxy at constant 30 or 60 fps")
        step = fps // 10
        players, anchors, near, valid = _roster(roster, count, step)
        roster_appearance = getattr(args, "roster_appearance", False)
        if getattr(args, "sixes_appearance", False):
            if len(players) != 12:
                raise ValueError("Sixes appearance requires six players per side")
            roster_appearance = True
        if roster_appearance and (len(players) not in (4, 8, 12)
                                  or not np.all(near.sum(1) == len(players) // 2)):
            raise ValueError("--roster-appearance requires two, four or six players per side")
        fours_occlusion = getattr(args, "fours_occlusion", False)
        if fours_occlusion and (len(players) != 8 or not np.all(near.sum(1) == 4)):
            raise ValueError("--fours-occlusion requires four players per side")
        seconds = getattr(args, "occlusion_window", None)
        window = DEFAULT_WINDOW if fours_occlusion else None
        if seconds is not None:
            if len(players) not in (4, 8, 12) or not np.all(near.sum(1) == len(players) // 2):
                raise ValueError("--occlusion-window requires two, four or six players per side")
            window = window_ticks(seconds)
        sixes = args.device == "cuda" and len(players) == 12
        mode = getattr(args, "sixes_pass", "batch")
        if mode != "batch" and not sixes:
            raise ValueError("--sixes-pass requires CUDA and a twelve-player roster")
        if (len(valid) < 2 or len(players) not in (*range(2, 9), 12)
                or (len(players) == 12 and not np.all(near.sum(1) == 6))):
            raise ValueError("Expected at least two ticks and 2–8 players or six per side")
        data = _observations(release, args, cap, count, step, anchors, near, times, roster, cuda)
    finally:
        cap.release()
    if roster_appearance and data.get("landmarks") is None:
        raise ValueError("Roster appearance requires pose-aligned descriptors")
    # The release sends landmarks only to the paired tracker. Forward them
    # explicitly to the single tracker without enabling the sixes far detector.
    single_marks = data.pop("landmarks") if roster_appearance and len(players) != 12 else None
    peaks = data.pop("peaks")
    measurements = data.pop("measurements", None)
    filter_background = getattr(args, "filter_background", False)
    with _paths(data, args.workers) as paths, _release_hooks(
            release, peaks, times, paths, measurements, motion_window=window, valid=valid,
            filter_background=filter_background, sixes_appearance=roster_appearance and len(players) == 12,
            appearance_marks=single_marks):
        events, ids, tracks = _timed(
            times, "contacts", release.predict_cached, players=players, fps=fps,
            anchors=anchors, near=near, valid=valid, roster=roster, **data,
            borrow=True, formation=True, body_motion=True, service_check=True,
            court_checks="labels", pass_checks=True, pass_media=args.video, threads=2,
        )
    before = perf_counter()
    _write(args.output, events, ids, tracks, players, step)
    with (args.output / "ball-peaks.npz").open("xb") as f:
        np.savez_compressed(f, peaks=peaks)
    times["write"] = perf_counter() - before
    times["total"] = perf_counter() - start
    report = dict(ticks=len(valid), contacts=len(events), seconds=times, reused="visual" not in times)
    if filter_background:
        report["filter_background"] = True
    if roster_appearance:
        report["roster_appearance"] = True
        if len(players) == 12:
            report["sixes_appearance"] = True
    if fours_occlusion:
        report["fours_occlusion"] = True
    if window is not None:
        report["occlusion_window_seconds"] = [t / 10 for t in window]
    if sixes:
        report["sixes_pass"] = mode
    return report


def verify_outputs(expected, actual):
    """Compare the full action stream and all array bytes, ignoring ZIP metadata."""
    if (expected / "events.jsonl").read_bytes() != (actual / "events.jsonl").read_bytes():
        raise ValueError("Replay events changed")
    for filename in ("tracks.npz", "ball-peaks.npz"):
        with np.load(expected / filename) as before, np.load(actual / filename) as after:
            if set(before.files) != set(after.files):
                raise ValueError(f"Different arrays in {filename}")
            for name in before.files:
                a, b = before[name], after[name]
                if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                    raise ValueError(f"Replay values changed in {filename} ({name})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "video", "roster", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--verify", type=Path, help="require exact parity with this output directory")
    parser.add_argument("--cache", type=Path, help="private directory for verified input observations")
    parser.add_argument("--filter-background", action="store_true",
                        help="reject recurring scenery during player identification, with or without motion")
    parser.add_argument("--roster-appearance", "--sixes-appearance", action="store_true",
                        help="learn appearance differences from this recording's lineup examples")
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--fours-occlusion", action="store_true",
                        help="four-a-side shortcut for --occlusion-window 2.5 2.5")
    motion.add_argument("--occlusion-window", nargs=2, type=float, metavar=("BEFORE", "AFTER"),
                        help="motion horizons in seconds for two, four or six players per side")
    devices.add_device_argument(parser)
    parser.add_argument("--cuda-ops", type=Path, help="trusted compiled replay CUDA operator library")
    parser.add_argument("--sixes-pass", choices=("batch", "archive", "linear"), default="batch",
                        help="CUDA sixes far view: release seeks, older planar CPU + seeks, or sequential")
    parser.add_argument("--workers", type=int, default=4, help="concurrent CPU pose frames")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.cuda_ops is not None:
        if args.device == "cpu" or not args.cuda_ops.is_file():
            parser.error("--cuda-ops requires auto or cuda and a library file")
        args.cuda_ops = args.cuda_ops.resolve()
    if args.output.exists():
        parser.error("Choose a new output directory")
    start = perf_counter()
    cv2.setNumThreads(1)
    release = _load_release(args.bundle.resolve(strict=True))
    report = predict(release, args)
    report.update(elapsed=perf_counter() - start)
    if args.verify:
        verify_outputs(args.verify, args.output)
        report["verified"] = True
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
