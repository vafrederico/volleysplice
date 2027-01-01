"""Local inference from time-aligned person, pose and audio measurements.

Both temporal models are ONNX graphs. All recognition is relative to a supplied
roster. A missing observation is never a measurement of a zero-sized person.
"""

from __future__ import annotations

from concurrent.futures import Future

import numpy as np

from .contact_appearance import RosterAppearance
from .contact_decode import decode, proposals
from .contact_identity import predict_tracks
from .contact_motion import extract_motion
from .contact_trajectory import trajectory_features


def joint_features(box, pose):
    """Normalized skeleton geometry. Distances are in units of body height."""
    size = np.maximum(box[..., 3:4] - box[..., 1:2], 40)
    x = (pose[..., 0] - (box[..., :1] + box[..., 2:3]) * 0.5) / size
    y = (pose[..., 1] - box[..., 1:2]) / size
    c = pose[..., 2]
    out = []
    for pt in ([0], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16]):
        for v in (x[..., pt], y[..., pt], c[..., pt]):
            out.extend([v.mean(-1), v.max(-1) - v.min(-1)])
        out.append(abs(x[..., pt]).max(-1))
    for a, b in ((9, 10), (9, 5), (10, 6), (5, 11), (6, 12), (7, 9), (8, 10)):
        out.append(np.hypot(x[..., a] - x[..., b], y[..., a] - y[..., b]))
    for wrist in (9, 10):
        out.extend(
            [y[..., wrist] - y[..., 0], abs(x[..., wrist] - x[..., 0]), c[..., wrist] * c[..., 0]]
        )
    return np.stack(out, -1)


def _normalize(x, mask):
    sample = x[mask]
    if not len(sample) or not np.isfinite(sample).all():
        raise ValueError("Expected nonempty finite measurements in the selected interval")
    v = np.clip((x - sample.mean(0)) / np.maximum(sample.std(0), 1e-5), -6, 6).astype(np.float32)
    v[~mask] = 0
    return v


def features(gray, boxes, pose, audio, ids, valid, *, trajectories=None, measurements=None):
    """Scene and player features, optionally sharing completed or pending trajectories."""
    if gray is None and (trajectories is None or measurements is None):
        raise ValueError("Missing gray frames require both trajectories and motion measurements")
    visible = valid[:, None] & (ids >= 0)
    global_motion, local = extract_motion(gray, boxes, ids, measurements=measurements)
    local = _normalize(local, visible)
    local[..., 0] = visible
    scene = np.concatenate([_normalize(global_motion, valid), _normalize(audio, valid)], -1)
    t, slot = np.arange(len(ids))[:, None], ids.clip(0)
    skeleton = joint_features(boxes[t, slot], pose[t, slot])
    if trajectories is None:
        trajectories = trajectory_features(gray, boxes)
    elif isinstance(trajectories, Future):
        # The independent detector-slot calculation can run throughout
        # roster tracking, motion extraction and skeleton normalization.
        trajectories = trajectories.result()
    trajectory = trajectories[t, slot]
    x = np.concatenate([local, _normalize(skeleton, visible), _normalize(trajectory, visible)], -1)
    return scene, x


def _session(path):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])


def motion_outputs(session, scene, x):
    """Keep sufficient context on both sides of a chunk, including across rallies."""
    n, p = x.shape[:2]
    roster = (np.arange(12) < p)[None]
    blocks = []
    for start in range(0, n, 2048):
        a, b = max(0, start - 64), min(n, start + 2048 + 64)
        local = np.pad(x[a:b, :, :89], ((0, 0), (0, 12 - p), (0, 0)))
        outputs = session.run(None, dict(scene=scene[None, a:b], local=local[None], roster=roster))
        blocks.append([v[0, start - a : start - a + 2048] for v in outputs])
    heat, action, prior = (np.concatenate(z) for z in zip(*blocks))
    return heat, action, prior[:, :, :p]


def actor_scores(session, x, prior, ticks):
    """Rescore the primary touch only. A block can coexist at the same time."""
    t, p = x.shape[:2]
    result = np.empty((len(ticks), p), dtype=np.float32)
    for start in range(0, len(ticks), 32):
        index = np.asarray(ticks[start : start + 32], dtype=int)
        grid = (index[:, None] + np.arange(-8, 9)).clip(0, t - 1)
        windows = np.pad(x[grid].transpose(0, 2, 1, 3), ((0, 0), (0, 12 - p), (0, 0), (0, 0)))
        v = np.pad(prior[index, 0], ((0, 0), (0, 12 - p)))
        batch = dict(window=windows, prior=v, roster=np.tile(np.arange(12) < p, (len(index), 1)))
        result[start : start + len(index)] = session.run(None, batch)[0][:, :p]
    return result


def track_features(*, players, fps, anchors, near, valid, boxes, crops, gray, pose, audio,
                   trajectories=None, measurements=None, motion_window=None, filter_background=False,
                   appearance_marks=None):
    """Build the shared track and feature grid for either temporal model pair."""
    if fps not in (30, 60) or not 2 <= len(players) <= 12:
        raise ValueError("Expected a roster of 2–12 players and a 30/60 fps recording")
    n = len(boxes)
    if (
        n < 2
        or valid.shape != (n,)
        or valid.dtype != bool
        or (gray is not None and gray.shape != (n, 144, 256))
        or audio.shape != (n, 36)
        or pose.shape != (*boxes.shape[:2], 17, 3)
    ):
        raise ValueError("Invalid 10 Hz input shapes")
    ids, tracks = predict_tracks(
        boxes, crops, anchors, len(players), near=near, max_gap=5, pad=0.05, formation_weight=0.20,
        motion_ticks=valid if motion_window is not None else None, window=motion_window,
        background_ticks=valid if filter_background else None,
        roster_appearance=RosterAppearance(appearance_marks, pose, valid) if appearance_marks is not None else None,
    )
    scene, x = features(gray, boxes, pose, audio, ids, valid,
                        trajectories=trajectories, measurements=measurements)
    return ids, tracks, scene, x


def predict_cached(
    *, motion_path, actor_path, players, fps, anchors, near, valid, boxes, crops, gray, pose, audio
):
    """Return decoded event records, raw identity slots and recovered player boxes."""
    ids, tracks, scene, x = track_features(
        players=players,
        fps=fps,
        anchors=anchors,
        near=near,
        valid=valid,
        boxes=boxes,
        crops=crops,
        gray=gray,
        pose=pose,
        audio=audio,
    )
    raw = motion_outputs(_session(motion_path), scene, x)
    events = decode(proposals(raw, valid, players, fps), 0.65, 0.97)
    ticks = [row["frame"] // (fps // 10) for row in events]
    scores = actor_scores(_session(actor_path), x, raw[2], ticks)
    for row, post in zip(events, scores, strict=True):
        if row["action"] != "block":
            a, b = np.argsort(-post, kind="stable")[:2]
            row.update(
                actor=players[a],
                actorScore=float(post[a]),
                alternative=players[b],
                alternativeScore=float(post[b]),
            )
    attach_boxes(events, players, fps, tracks, ids >= 0)
    return events, ids, tracks


def attach_boxes(events, players, fps, tracks, measured):
    """Attach the sampled player's box to each event in place, retaining gaps."""
    for row in events:
        t = row["frame"] // (fps // 10)
        p = players.index(row["actor"])
        box = tracks[t, p, :4] if tracks[t, p, 4] > 0 else None
        row.update(
            seconds=t / 10,
            bbox960=box.tolist() if box is not None else None,
            center960=((box[:2] + box[2:]) * 0.5).tolist() if box is not None else None,
            interpolated=bool(box is not None and not measured[t, p]),
        )
