"""Offline CPU benchmark for the shipped web rally graphs on a full-frame recording.

Run python -m analysis.distilled_inference --help. This measures Python and
ONNX Runtime, including media decode, without modifying any saved predictions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import features as av, mobile_visual_features as mobile
from .config import FeatureConfig, NOISE_NORMALIZED_AUDIO_FEATURE_SET
from .features import ABSOLUTE_FEATURE_NAMES, percentile_rank_values
from .frame_pipeline import DEFAULT_WORKERS


MODELS = Path(__file__).resolve().parents[1] / "prod/public/runtime/rally-models"


def rank_av(raw: np.ndarray, names: list[str]) -> np.ndarray:
    if raw.ndim != 2 or raw.shape[1] != 104 or len(names) != 104:
        raise ValueError("AV104 dimensions differ")
    values = percentile_rank_values(raw)
    for column, name in enumerate(names):
        if name in ABSOLUTE_FEATURE_NAMES:
            values[:, column] = raw[:, column]
    return values


def fused_inputs(times, ranked, embedding_times, tokens, quality, config):
    cache = mobile.MobileVisualCache(Path("unused"), embedding_times, tokens.reshape(-1, 4, 960),
                                    quality, embedding_times + quality[:, 5], {})
    aligned = mobile.align_mobile_features(cache, times)
    if not np.all(aligned["available"] == 1):
        raise ValueError("Incomplete encoder coverage on AV grid")
    values = np.concatenate((ranked, aligned["tokens"].reshape(len(times), -1), aligned["quality"],
                             aligned["feature_age_seconds"][:, None], aligned["available"][:, None]), axis=1).astype(np.float32)
    mean, scale = (np.asarray(config[name], np.float32) for name in ("mean", "scale"))
    if mean.shape != (112,) or scale.shape != (112,) or np.any(scale <= 0):
        raise ValueError("Frozen scaler dimensions differ")
    values[:, :104] = np.clip((values[:, :104] - mean[:104]) / scale[:104], -10, 10)
    values[:, -8:] = np.clip((values[:, -8:] - mean[104:]) / scale[104:], -10, 10)
    return values


def cpu_session(path: Path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def replay_temporal(session, fused):
    expected = np.empty((len(fused), 4), np.float32)
    for core in range(0, len(fused), 128):
        end = min(len(fused), core + 128)
        left, right = max(0, core - 62), min(len(fused), end + 62)
        logits = session.run(None, {"features": fused[None, left:right]})[0][0]
        expected[core:end] = (1 / (1 + np.exp(-logits)))[core - left:end - left]
    return expected


def load_graphs(variant):
    entry = json.loads((MODELS / "manifest.json").read_bytes())["variants"][variant]
    if entry["embeddingPrecision"] != "fp16-rounded":
        raise ValueError("Expected web embedding precision")
    paths = {}
    for kind, asset in entry["files"].items():
        path = MODELS / entry["directory"] / asset["name"]
        if mobile.sha256_file(path) != asset["sha256"]:
            raise ValueError(f"Incorrect {kind} artifact")
        paths[kind] = path
    return cpu_session(paths["encoder"]), cpu_session(paths["temporal"]), json.loads(paths["pipeline"].read_bytes())


def visual_inputs(video, pts, indices, times, cfg, encoder, workers=DEFAULT_WORKERS):
    """Decode once. Compute AV features at 4 Hz and encode the even ticks at 2 Hz."""
    import cv2

    visual, rows = [], []
    cap = cv2.VideoCapture(str(video))

    def samples():
        frames = mobile.selected_frames(cap, indices, pts, cv2.CAP_PROP_POS_MSEC)
        for i, (_, image, actual) in enumerate(frames):
            yield (i, actual - times[i]), image

    def embed(key, image):
        i, offset = key
        if i % 2:
            return None
        normalized, bounds, quality = mobile.preprocess_frame(image)
        quality[5] = offset
        pool = mobile.regional_pool_weights(bounds[None], 7, 7)
        raw, = encoder.run(None, {"image": normalized[None], "pool_weights": pool})
        return raw[0], quality

    try:
        for _, values, embedding in av.visual_rows(samples(), cfg, encode=embed, workers=workers):
            visual.append(values)
            if embedding is not None:
                rows.append(embedding)
    finally:
        cap.release()
    tokens, quality = (np.stack(column) for column in zip(*rows))
    return np.stack(visual).astype(np.float32, copy=False), tokens, quality


def benchmark(video: Path, variant: str, workers: int) -> dict:
    from .neural_development import decode
    from .neural_generalization_feature_stage import audio_on_grid

    if workers < 1:
        raise ValueError("workers must be positive")
    start = perf_counter()
    encoder, temporal, config = load_graphs(variant)
    cfg = FeatureConfig(audio_feature_set=NOISE_NORMALIZED_AUDIO_FEATURE_SET)
    loaded = perf_counter()
    meta = av.probe_video(video)
    pts, inventory = mobile.presentation_inventory(video)
    duration = float(inventory["stream"]["duration"])
    times, indices = mobile.sample_selection(pts, duration, 4.)
    ready = perf_counter()

    def audio_features():
        began = perf_counter()
        values, _ = audio_on_grid(video, meta, times, cfg)
        return values, perf_counter() - began

    # One worker is the fully sequential reference. The two streams share
    # the same timeline, but have independent FFmpeg and OpenCV readers.
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(audio_features) if workers > 1 else None
        matrix, tokens, quality = visual_inputs(video, pts, indices, times, cfg, encoder, workers)
        pixels_done = perf_counter()
        audio, audio_seconds = job.result() if job else audio_features()
    streams_done = perf_counter()
    extra = av._temporal_visual_features(matrix, av._frame_feature_names(cfg), cfg)
    raw = np.concatenate((matrix, extra, audio), axis=1).astype(np.float32, copy=False)
    ranked = rank_av(raw, av.feature_names(cfg))
    rounded = tokens.astype(np.float16).astype(np.float32)
    fused = fused_inputs(times, ranked, times[::2], rounded, quality, config)
    scores = replay_temporal(temporal, fused)
    example = SimpleNamespace(times=times, valid=np.ones(len(times), bool), duration=duration)
    rallies = decode(example, scores, config["decoder"])
    end = perf_counter()
    ranges = np.array([(r.start, r.end) for r in rallies], dtype=np.float64).reshape(-1, 2)
    outputs = dict(times=times, tokens=tokens, quality=quality, av=raw, fused=fused, scores=scores, ranges=ranges)
    if any(not np.isfinite(x).all() for x in outputs.values()):
        raise ValueError("Nonfinite model input or result")
    return dict(variant=variant, workers=workers, videoSeconds=duration, rallies=len(ranges), samples=len(tokens),
                seconds=dict(models=loaded-start, probe=ready-loaded, visual=pixels_done-ready,
                             audioWait=streams_done-pixels_done, ranksAndPrediction=end-streams_done,
                             total=end-start),
                audioTaskSeconds=audio_seconds, realtime=duration/(end-start),
                sha256={k: sha256(x.tobytes()).hexdigest() for k, x in outputs.items()})


def main():
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--variant", choices=("high-recall", "high-f1"), default="high-recall")
    parser.add_argument("--workers", type=int, default=2, help="Encoder workers. One also serializes audio.")
    parser.add_argument("--verify", action="store_true", help="Check all output hashes against a serial pass")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = benchmark(args.video, args.variant, args.workers)
    if args.verify:
        serial = benchmark(args.video, args.variant, 1)
        if result["sha256"] != serial["sha256"]:
            raise ValueError("Parallel results differ from serial execution")
        result["verifiedSerialSeconds"] = serial["seconds"]["total"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
