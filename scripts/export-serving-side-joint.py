"""Package the frozen two-window serving model from --standalone study results.

Only the intercept, means, scales and coefficients of each final refit are
exported. The candidate predictions, source folds and fixtures stay private.
The original ball graph is an optional input when rebuilding from scratch.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models/serving-side/joint-v1"
PLAYER = ROOT / "android/app/src/main/assets/player-appearance-fp32.onnx"
COLUMNS = 2 * (288 + 91)
SHA256 = {
    "primary.bin": "b9d39f4151da2de0268c7f38214a7e7dec807a8575f71b288be98e7b634385b1",
    "shift-primary-late.bin": "b681de0a963f63efe0fc00790baf4dac8dfc12f294dd7138df63362ed4adca0b",
    "ball.onnx": "34731b18ce8e0531aeacb77b232d1ecbc96bc41de0888772f98d22f54e3ef897",
    "player-appearance-fp32.onnx": "fc8a0a4291c0e4726504cf94a56b81dc5a25ccd006a80b56fb4e8a350e19cbef",
}


def checked_file(name: str, data: bytes) -> dict:
    digest = sha256(data).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"Unexpected frozen model hash for {name}")
    return dict(name=name, sizeBytes=len(data), sha256=digest)


def encode_head(path: Path) -> bytes:
    """Match the Android ByteBuffer layout with no NumPy header or padding."""
    with np.load(path, allow_pickle=False) as refit:
        intercept = refit["intercept"]
        vectors = [refit[key] for key in ("mean", "scale", "weights")]
    if intercept.shape != () or any(a.shape != (COLUMNS,) for a in vectors):
        raise ValueError("Expected one intercept and three 758-column vectors")
    if any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (intercept, *vectors)):
        raise ValueError("Invalid classifier parameters")
    if (vectors[1] <= 0).any():
        raise ValueError("Invalid scale")
    return np.concatenate((intercept.reshape(1), *vectors)).astype(">f8").tobytes()


def export(results: Path, output: Path, ball: Path, *, check: bool = False) -> None:
    windows = json.loads((results / "joint-results.json").read_bytes())["windows"]
    payload = {"ball.onnx": ball.read_bytes()}
    files = {"ball": checked_file("ball.onnx", payload["ball.onnx"])}
    heads = {}
    for role, name, ticks, offset, target, field, cutoff in (
        ("primary", "primary", [-5, 15], 0, .85, "coverage85", 0.8525897879388634),
        ("fallback", "shift-primary-late", [0, 20], 5, .80, "coverage", 0.8713402639200895),
    ):
        config = windows[name]
        if (config["window"] != ticks or config["offset"] != offset
                or config["cutoffs"]["refit"][field] != cutoff):
            raise ValueError(f"Unexpected window or confidence cutoff for {role}")
        filename = name + ".bin"
        payload[filename] = encode_head(results / f"joint-{name}.npz")
        files[role] = checked_file(filename, payload[filename])
        heads[role] = dict(windowTicks=ticks, phaseOffsetTicks=offset,
                           coverageTarget=target, confidenceCutoff=cutoff)
    manifest = {
        "schemaVersion": 1,
        "id": "serving-side-joint-v1",
        "policy": "primary-then-fallback-on-review",
        "heads": heads,
        "files": files,
        "playerDetector": checked_file(PLAYER.name, PLAYER.read_bytes()),
        "sampling": {
            "playerHz": 2, "ballHz": 10, "ballAnchorRounding": "nearest-even",
            "inclusiveBallTicks": [-5, 20], "tripletOffsets": [-1, 0, 1],
            "ballInput": "images", "ballInputType": "uint8-bgr",
            "ballInputShape": [1, 3, 288, 512, 3],
            "ballOutput": "peaks", "ballOutputShape": [1, 12, 3],
            "peakCoordinates": [960, 540],
        },
        "features": {
            "columns": COLUMNS,
            "order": ["player", "playerRank", "ball", "ballRank"],
            "widths": [288, 288, 91, 91],
            "rankPopulation": "all-candidates-in-recording-per-head",
            "rank": "(oneBasedMidrank - 0.5) / count - 0.5",
        },
        "classifier": {
            "encoding": "float64-big-endian",
            "order": ["intercept", "mean", "scale", "weights"],
            "standardizedClip": [-4, 4],
            "activation": "sigmoid", "nearAtOrAbove": .5,
            "accept": "max(pNear, 1 - pNear) >= confidenceCutoff",
        },
    }
    payload["manifest.json"] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf8")
    if output.exists() and {p.name for p in output.iterdir()} - payload.keys():
        raise ValueError("Unexpected files in joint model output directory")
    if not check:
        output.mkdir(exist_ok=True, parents=True)
    for name, data in payload.items():
        path = output / name
        if check:
            actual = path.read_bytes()
            if name == "manifest.json":
                actual = actual.replace(b"\r\n", b"\n")
            if data != actual:
                raise ValueError(f"Joint model differs from export: {name}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Output of evaluate-serving-side-windows.py --standalone")
    parser.add_argument("--output", type=Path, default=BUNDLE)
    parser.add_argument("--ball", type=Path, default=BUNDLE / "ball.onnx", help="Registered refit ball detector")
    parser.add_argument("--check", action="store_true", help="Verify the bundle without writing files")
    export(**vars(parser.parse_args()))
