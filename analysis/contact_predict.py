"""Offline contact inference for constant 30 or 60 fps footage.

Run python -m analysis.contact_predict --help. Requires ffmpeg on PATH, scipy
and the trusted detector assets and dependencies described in contact_people.
Roster JSON uses source frame numbers (zero-based), 960x540 xyxy coordinates
and optional half-open ignored intervals, for example
{"players":["A","B"],"anchors":[[0,"A",[10,20,65,150]],[0,"B",[260,120,300,210]]],
 "ignored":[[100,200]]}. Use clear, representative boxes for each player.
Separate audio must have the same timeline origin and duration as the video.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch

from .contact_audio import contact_features
from .contact_motion import extract_motion
from .contact_network import ACTIONS, ContactNet, decode, proposals
from .contact_people import PersonDetector
from .contact_roster import match_roster


def load_net(path, device):
    cfg = torch.load(path, map_location="cpu", weights_only=True)
    if (cfg.get("mode") != "motion" or cfg.get("hz") != 10
            or cfg.get("classes") != list(ACTIONS)
            or not {"threshold", "block"} <= cfg.get("chosen", {}).keys()):
        raise ValueError("Expected a selected 10 Hz motion + audio checkpoint with thresholds")
    net = ContactNet(cfg["global_width"], cfg["player_width"])
    net.load_state_dict(cfg["weights"])
    return net.to(device).eval(), cfg["chosen"]


def _audio(path, ticks):
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-copyts",
        "-start_at_zero", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1",
        "-af", "aresample=16000:async=1:first_pts=0", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    pcm = np.frombuffer(raw, dtype="<f4")
    if abs(len(pcm) / 16000 - ticks / 10) >= 0.5:
        raise ValueError("Audio and video durations disagree by at least 0.5 s")
    return contact_features(pcm, ticks)


def _visual(cap, detector, count, stride):
    """Only retain the boxes, miniature crops and motion images after each batch."""
    ticks = (count + stride - 1) // stride
    boxes = np.zeros((ticks, 20, 5), np.float32)
    crops = np.zeros((ticks, 20, 32, 16, 3), np.uint8)
    gray = np.empty((ticks, 144, 256), np.uint8)
    batch = []
    for frame in range(count):
        if not cap.grab():
            raise ValueError(f"Video ended before frame {frame} of {count}")
        if frame % stride:
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError(f"Failed to decode frame {frame}")
        if image.shape[:2] != (540, 960):
            image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        batch.append(image)
        if len(batch) < 24 and frame + stride < count:
            continue
        start = frame // stride + 1 - len(batch)
        for i, (img, det) in enumerate(zip(batch, detector.detect(batch), strict=True), start):
            small = cv2.resize(img, (256, 144), interpolation=cv2.INTER_AREA)
            gray[i] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            det = det[:20]
            boxes[i, :len(det)] = det
            for j, (x1, y1, x2, y2, _) in enumerate(det.astype(int)):
                if x2 > x1 and y2 > y1:
                    crops[i, j] = cv2.resize(img[y1:y2, x1:x2], (16, 32))
        batch.clear()
    return boxes, crops, gray


def _normalize(x, mask):
    data = x[mask]
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected finite, non-ignored features and matched roster detections")
    return np.clip((x - data.mean(0)) / np.maximum(data.std(0), 1e-5), -6, 6).astype("f")


@torch.inference_mode()
def _infer(net, scene, local):
    device = next(net.parameters()).device
    roster = np.arange(12) < local.shape[1]
    local = np.pad(local, ((0, 0), (0, 12 - local.shape[1]), (0, 0)))
    pieces = []
    for i in range(0, len(scene), 2048):
        # Retain context on both sides of each temporal convolution window.
        lo, hi = max(0, i - 64), min(len(scene), i + 2048 + 64)
        arrays = (scene[None, lo:hi], local[None, lo:hi], roster[None])
        u, t, p = net(*(torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in arrays))
        pieces.append([v[0, i-lo:i-lo+2048].cpu().numpy()
                       for v in (u.sigmoid(), t.softmax(-1), p.softmax(-1))])
    return tuple(np.concatenate(seq) for seq in zip(*pieces))


def predict_cached(net, chosen, roster, fps, boxes, crops, gray, audio):
    """Run tracking through decoding from aligned 10 Hz detector and audio features."""
    players = roster["players"]
    if (not isinstance(players, list) or not 1 <= len(players) <= 12
            or not all(isinstance(p, str) and p for p in players) or len(set(players)) != len(players)):
        raise ValueError("Expected 1 to 12 unique player names")
    if fps not in (30, 60) or not len(boxes) or any(len(x) != len(boxes) for x in (crops, gray, audio)):
        raise ValueError("Expected aligned 10 Hz features from a 30 or 60 fps source")
    step = fps // 10
    anchors = []
    for frame, name, rect in roster["anchors"]:
        x1, y1, x2, y2 = rect
        if not (0 <= frame < len(boxes) * step and 0 <= x1 < x2 <= 960 and 0 <= y1 < y2 <= 540):
            raise ValueError("Anchor outside recording or 960x540 image")
        anchors.append((min(len(boxes)-1, round(frame/step)), players.index(name), rect))
    ticks = np.arange(len(boxes)) * step
    valid = np.ones(len(boxes), bool)
    for start, end in roster.get("ignored", []):
        if start < 0 or end <= start:
            raise ValueError("Expected nonempty half-open ignored intervals in source frames")
        valid[(ticks >= start) & (ticks < end)] = False
    if not valid.any():
        return []

    ids = match_roster(boxes, crops, anchors, len(players))
    motion, local = extract_motion(gray, boxes, ids)
    local = _normalize(local, valid[:, None] & (ids >= 0))
    local[ids < 0] = 0
    local[:, :, 0] = ids >= 0
    local[~valid] = 0
    scene = np.concatenate([_normalize(z, valid) for z in (motion, audio)], -1)
    scene[~valid] = 0
    outputs = _infer(net, scene, local)
    events = decode(proposals(outputs, valid, players, fps), chosen["threshold"], chosen["block"])
    for row in events:
        t = row["frame"] // step
        idx = ids[t, players.index(row["actor"])]
        box = [round(float(v), 2) for v in boxes[t, idx, :4]] if idx >= 0 else None
        center = [round((a+b)/2, 2) for a, b in zip(box[:2], box[2:])] if box else None
        row.update(seconds=round(t/10, 2), fps=fps, bbox960=box, center960=center)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, help="aligned external audio, otherwise use video audio")
    parser.add_argument("--roster", type=Path, required=True, help="roster JSON")
    parser.add_argument("--checkpoint", type=Path, required=True, help="selected motion checkpoint")
    parser.add_argument("--assets", type=Path, required=True, help="trusted YOLOX-Nano assets directory")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL output file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    roster = json.loads(args.roster.read_text(encoding="utf-8-sig"))
    net, chosen = load_net(args.checkpoint, args.device)
    cap = cv2.VideoCapture(str(args.video))
    try:
        rate, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = round(rate)
        if count < 1 or fps not in (30, 60) or abs(rate - fps) > 0.01:
            parser.error("Expected readable constant 30/60 fps video with known frame count")
        step = fps // 10
        audio = _audio(args.audio or args.video, (count + step - 1) // step)
        features = _visual(cap, PersonDetector(args.assets, args.device), count, step)
    finally:
        cap.release()
    events = predict_cached(net, chosen, roster, fps, *features, audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for event in events:
            output.write(json.dumps(event, allow_nan=False) + "\n")
    print(f"Wrote {len(events)} contacts")


if __name__ == "__main__":
    main()
