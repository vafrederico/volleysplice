"""Predict 10 Hz player tracks and volleyball contacts with local ONNX models.

Choose --team with a compatible decoder or the --motion and --actor pair.
For the compact team model, --exchange loads the free-ball classifier and
adapts contact thresholds on rosters with at most eight players.
Either works with --pose-packed or with --pose-wide and --pose-center.
Optionally supply --role and --shot together to refine the team model.
With --team, --landmarks scores two roster assignments based on body-part
appearance. This mode works with or without the --context model.
Add --templates to refine the player votes using stable tracks elsewhere in the recording.
For crowded far courts, --far-zoom reuses the wide model on a crop from
far-side roster anchors. Include anchors across the width of that court.

Supply a constant 30 or 60 fps video, aligned audio (embedded by default), and
a JSON roster. Frame numbers are zero-based source frames. Boxes are xyxy in
960x540. Provide representative anchors for each player, ideally from both ends.
Each side entry gives the first frame and the players nearest the camera.

{"players":["A","B"],"anchors":[[0,"A",[110,250,190,455]],[0,"B",[390,260,440,355]]],
 "sides":[[0,["A"]],[900,["B"]]],"ignored":[[600,660]]}

Ignored intervals are optional and half-open. The output directory receives
events.jsonl and tracks.npz. Each track row corresponds to source frame
row * step. A box with positive score and measured=false was interpolated.
Requires ffmpeg on PATH, NumPy, SciPy, OpenCV and ONNX Runtime.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from .contact_audio import contact_features
from .contact_pose import DualPoseDetector, PackedPoseDetector

try:
    from ._replay_kernels import resize_area as _area_kernel
except ImportError:
    _area_kernel = None


def _roster(roster, count, step):
    """Map source frame references, camera sides and exclusions to the tick grid."""
    if not isinstance(roster, dict):
        raise ValueError("Expected a JSON object containing players, anchors and sides")
    players = roster.get("players")
    if (
        not isinstance(players, list)
        or not 2 <= len(players) <= 12
        or not all(isinstance(p, str) and p.strip() for p in players)
        or len(set(players)) != len(players)
    ):
        raise ValueError("Expected 2 to 12 unique player names")
    ticks = np.arange(0, count, step)
    anchors = []
    for frame, name, rect in roster.get("anchors", []):
        x1, y1, x2, y2 = rect
        if (
            type(frame) is not int
            or not 0 <= frame < count
            or name not in players
            or not (0 <= x1 < x2 <= 960 and 0 <= y1 < y2 <= 540)
        ):
            raise ValueError("Expected a source frame, known player and 960x540 xyxy anchor")
        anchors.append((min(len(ticks) - 1, round(frame / step)), players.index(name), rect))
    if not anchors:
        raise ValueError("Supply roster anchors for player identification")

    near = np.zeros((len(ticks), len(players)), bool)
    last = -1
    for frame, names in roster.get("sides", []):
        if (
            type(frame) is not int
            or not last < frame < count
            or (last < 0 and frame != 0)
            or not isinstance(names, list)
            or not 0 < len(names) < len(players)
            or not all(p in players for p in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "Expected increasing side changes from frame 0 with unique near players"
            )
        near[ticks.searchsorted(frame) :] = np.isin(players, names)
        last = frame
    if last < 0:
        raise ValueError("Provide sides starting at frame 0")

    valid = np.ones(len(ticks), bool)
    for start, end in roster.get("ignored", []):
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= count:
            raise ValueError("Invalid half-open ignored interval in source frames")
        valid[(ticks >= start) & (ticks < end)] = False
    if not valid.any():
        raise ValueError("All sampled frames are ignored")
    return players, anchors, near, valid


def _audio(path, ticks):
    # Preserve the container start offset when the audio stream begins late.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-copyts",
            "-start_at_zero",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    pcm = np.frombuffer(raw, dtype="<f4")
    if abs(len(pcm) / 16000 - ticks / 10) >= 0.5:
        raise ValueError("Audio and video durations disagree by at least 0.5 s")
    return contact_features(pcm, ticks)


def _visual_arrays(ticks):
    boxes = np.zeros((ticks, 20, 5), np.float32)
    pose = np.zeros((ticks, 20, 17, 3), np.float32)
    crops = np.zeros((ticks, 20, 32, 16, 3), np.uint8)
    gray = np.empty((ticks, 144, 256), np.uint8)
    return boxes, crops, gray, pose


def _samples(cap, count, step):
    for frame in range(count):
        if not cap.grab():
            raise ValueError(f"Early end of video at frame {frame} of {count}")
        if frame % step:
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError(f"Failed to decode frame {frame}")
        if image.shape[:2] != (540, 960):
            image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        yield image


def _area_resize(image, output):
    """Resize a proxy to the ball or motion grid, including strided inputs."""
    if (_area_kernel is not None and image.shape == (540, 960, 3)
            and image.dtype == np.uint8 and image.flags.c_contiguous and output.flags.c_contiguous):
        _area_kernel(image, output)
    else:
        cv2.resize(image, (output.shape[1], output.shape[0]), dst=output, interpolation=cv2.INTER_AREA)


def _store_gray(image, gray):
    small = np.empty((144, 256, 3), np.uint8)
    _area_resize(image, small)
    cv2.cvtColor(small, cv2.COLOR_BGR2GRAY, dst=gray)


def _store_detections(arrays, landmarks, t, image, det, points):
    boxes, crops, _, pose = arrays
    n = min(20, len(det))
    boxes[t, :n] = det[:n]
    pose[t, :n] = points[:n]
    if landmarks is not None:
        from .contact_landmarks import describe_frame

        landmarks[t] = describe_frame(image, boxes[t], pose[t])
    for j, (x1, y1, x2, y2, _) in enumerate(det[:n].astype(int)):
        if x1 < x2 and y1 < y2:
            # Match the two resizes used in the appearance gallery.
            patch = cv2.resize(image[y1:y2, x1:x2], (40, 80), interpolation=cv2.INTER_LINEAR)
            crops[t, j] = cv2.resize(patch, (16, 32), interpolation=cv2.INTER_AREA)


def _visual(cap, detector, count, step, *, landmarks=None, workers=1):
    arrays = _visual_arrays((count + step - 1) // step)

    def process(t, image):
        _store_gray(image, arrays[2][t])
        _store_detections(arrays, landmarks, t, image, *detector.detect(image))

    samples = enumerate(_samples(cap, count, step))
    if workers == 1:
        for t, image in samples:
            process(t, image)
    else:
        # The reader owns the codec. Workers share the CPU sessions and write
        # disjoint ticks. Bound queued images even on multi-hour recordings.
        pending = deque()
        with ThreadPoolExecutor(workers) as pool:
            for t, image in samples:
                pending.append(pool.submit(process, t, image))
                if len(pending) >= 2 * workers:
                    pending.popleft().result()
            for future in pending:
                future.result()
    return arrays


def _write(output, events, ids, tracks, players, step):
    text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in events)
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        path = output / "events.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            created.append(path)
            handle.write(text)
        path = output / "tracks.npz"
        with path.open("xb") as handle:
            created.append(path)
            np.savez_compressed(
                handle,
                box=tracks,
                center=(tracks[..., :2] + tracks[..., 2:4]) * 0.5,
                measured=ids >= 0,
                roster=np.array(players),
                step=step,
            )
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, help="separate audio aligned to the same timeline")
    parser.add_argument("--roster", type=Path, required=True)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--motion", type=Path, help="motion and audio ONNX model, requires --actor")
    models.add_argument("--team", type=Path, help="team ONNX model for joint contact inference")
    parser.add_argument("--actor", type=Path, help="player attribution ONNX model for --motion")
    parser.add_argument("--context", type=Path, help="context ONNX model for --team")
    parser.add_argument("--exchange", type=Path, help="adaptive decoder and free-ball JSON weights")
    parser.add_argument("--landmarks", action="store_true",
                        help="combine two pose-aligned appearance trackers with --team")
    parser.add_argument("--templates", action="store_true",
                        help="adapt roster appearance from reliable tracks with --landmarks")
    parser.add_argument("--role", type=Path, help="optional player role scorer for --team")
    parser.add_argument("--shot", type=Path, help="optional action classifier for --team")
    parser.add_argument("--onset", action="store_true",
                        help="check impact sounds and outgoing motion after --role and --shot")
    pose = parser.add_mutually_exclusive_group(required=True)
    pose.add_argument("--pose-wide", type=Path, help="wide pose ONNX model, requires --pose-center")
    pose.add_argument("--pose-packed", type=Path, help="single stacked-view pose ONNX model")
    parser.add_argument("--pose-center", type=Path, help="center pose ONNX model for --pose-wide")
    parser.add_argument("--far-zoom", action="store_true",
                        help="extra wide-model pass on the far court, requires far-side anchors")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per pose session")
    parser.add_argument("--workers", type=int, default=1, help="concurrent CPU pose frames")
    parser.add_argument("--output", type=Path, required=True, help="output directory")
    args = parser.parse_args(argv)
    if bool(args.motion) != bool(args.actor) or bool(args.team) != bool(
        args.context or args.landmarks or args.exchange
    ):
        parser.error(
            "Supply --motion and --actor or --team with --context, --landmarks or --exchange"
        )
    if args.exchange and (args.role or args.shot or args.onset):
        parser.error("--exchange has its own action and onset checks")
    if args.templates and not args.landmarks:
        parser.error("--templates requires --landmarks")
    if bool(args.role) != bool(args.shot) or (args.role and not args.team):
        parser.error("--role and --shot require each other and --team")
    if args.onset and not args.role:
        parser.error("--onset requires --role and --shot")
    if bool(args.pose_wide) != bool(args.pose_center):
        parser.error("Supply --pose-wide and --pose-center together, or --pose-packed alone")
    if args.far_zoom and not args.pose_wide:
        parser.error("--far-zoom requires --pose-wide and --pose-center")
    if args.threads < 1 or args.workers < 1:
        parser.error("--threads and --workers must be positive")
    if args.output.exists() and not args.output.is_dir():
        parser.error("--output must be a directory")
    for name in ("events.jsonl", "tracks.npz"):
        if (args.output / name).exists():
            parser.error(f"{name} already exists in the output directory")
    for path in (
        args.video,
        args.audio,
        args.roster,
        args.motion,
        args.actor,
        args.team,
        args.context,
        args.exchange,
        args.role,
        args.shot,
        args.pose_packed,
        args.pose_wide,
        args.pose_center,
    ):
        if path is not None and not path.is_file():
            parser.error(f"Missing input file {path}")
    if args.team:
        from .contact_joint import predict_cached

        model_paths = dict(team_path=args.team, context_path=args.context)
        if args.exchange:
            model_paths["exchange_path"] = args.exchange
        if args.templates:
            model_paths["templates"] = True
        if args.role:
            model_paths.update(role_path=args.role, shot_path=args.shot)
            if args.onset:
                model_paths["onset"] = True
    else:
        from .contact_attribution import predict_cached

        model_paths = dict(motion_path=args.motion, actor_path=args.actor)

    cv2.setNumThreads(1)
    roster = json.loads(args.roster.read_text(encoding="utf-8-sig"))
    cap = cv2.VideoCapture(str(args.video))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = round(rate)
        if count < 1 or fps not in (30, 60) or abs(rate - fps) > 0.01:
            parser.error("Expected readable constant 30/60 fps video with known frame count")
        step = fps // 10
        players, anchors, near, valid = _roster(roster, count, step)
        if args.pose_packed:
            detector = PackedPoseDetector(args.pose_packed, threads=args.threads)
        else:
            options = {}
            if args.far_zoom:
                far = [box for t, p, box in anchors if valid[t] and not near[t, p]]
                if not far:
                    parser.error("--far-zoom requires far-side roster anchors outside ignored time")
                options["far_anchors"] = far
            detector = DualPoseDetector(
                args.pose_wide, args.pose_center, threads=args.threads, **options
            )
        audio = _audio(args.audio or args.video, len(valid))
        visual_options = {} if args.workers == 1 else {"workers": args.workers}
        if args.landmarks:
            from .contact_landmarks import DESCRIPTOR_SHAPE

            marks = np.empty((len(valid), 20, *DESCRIPTOR_SHAPE), np.float32)
            visual_options["landmarks"] = model_paths["landmarks"] = marks
        boxes, crops, gray, points = _visual(cap, detector, count, step, **visual_options)
    finally:
        cap.release()
    events, ids, tracks = predict_cached(
        **model_paths,
        players=players,
        fps=fps,
        anchors=anchors,
        near=near,
        valid=valid,
        boxes=boxes,
        crops=crops,
        gray=gray,
        pose=points,
        audio=audio,
    )
    _write(args.output, events, ids, tracks, players, step)
    print(f"Wrote {len(events)} contact(s) and {len(tracks)} track samples to {args.output}")


if __name__ == "__main__":
    main()
