"""Offline benchmark for the shipped web rally graphs on a full-frame recording.

Run python -m analysis.distilled_inference --help. This measures Python and
ONNX Runtime, including media decode, without modifying any saved predictions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from . import devices, features as av, mobile_visual_features as mobile
from .config import DEFAULT_RALLY_VARIANT, FeatureConfig, NOISE_NORMALIZED_AUDIO_FEATURE_SET
from .decoder import decode_neural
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
    return devices.onnx_session(path, "cpu")


class _CudaEncoder:
    """Reuse one fixed-shape graph. Never let two workers update its buffers at once."""

    def __init__(self, path, *, capture):
        import onnxruntime as ort

        self.session = devices.onnx_session(path, "cuda", capture=capture)
        self.lock = Lock()
        self.binding = None
        if capture:
            with devices.cuda_operation("encoder buffer allocation"):
                self.binding = self.session.io_binding()
                self.inputs = {}
                for item in self.session.get_inputs():
                    value = ort.OrtValue.ortvalue_from_shape_and_type(item.shape, np.float32, "cuda", 0)
                    self.inputs[item.name] = value
                    self.binding.bind_ortvalue_input(item.name, value)
                for output in self.session.get_outputs():
                    self.binding.bind_output(output.name, "cuda")

    def run(self, outputs, feeds):
        with self.lock, devices.cuda_operation("encoder inference"):
            if self.binding is None:
                # Serial verification runs the ordinary CUDA graph without capture.
                return self.session.run(outputs, feeds)
            for name, value in self.inputs.items():
                value.update_inplace(np.ascontiguousarray(feeds[name]))
            self.session.run_with_iobinding(self.binding)
            return self.binding.copy_outputs_to_cpu()


def replay_temporal(session, fused):
    expected = np.empty((len(fused), 4), np.float32)
    for core in range(0, len(fused), 128):
        end = min(len(fused), core + 128)
        left, right = max(0, core - 62), min(len(fused), end + 62)
        logits = session.run(None, {"features": fused[None, left:right]})[0][0]
        expected[core:end] = (1 / (1 + np.exp(-logits)))[core - left:end - left]
    return expected


def verified_assets(variant):
    entry = json.loads((MODELS / "manifest.json").read_bytes())["variants"][variant]
    if entry["embeddingPrecision"] != "fp16-rounded":
        raise ValueError("Expected web embedding precision")
    paths = {}
    for kind, asset in entry["files"].items():
        path = MODELS / entry["directory"] / asset["name"]
        if mobile.sha256_file(path) != asset["sha256"]:
            raise ValueError(f"Incorrect {kind} artifact")
        paths[kind] = path
    return entry, paths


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


@dataclass
class RallyResult:
    """Unrounded observations and model scores for subsequent research passes."""
    times: np.ndarray
    av: np.ndarray
    tokens: np.ndarray
    quality: np.ndarray
    scores: np.ndarray
    duration: float
    decoder: dict
    report: dict

    def decode(self, *, valid=None, **settings):
        """Rerun only the decoder, optionally excluding ignored ticks."""
        if valid is None:
            valid = np.ones(len(self.times), bool)
        if np.shape(valid) != self.times.shape or not settings.keys() <= self.decoder.keys():
            raise ValueError("Incorrect validity mask or unknown decoder setting")
        return decode_neural(self.times, valid, self.duration, self.scores, self.decoder | settings)

    def arrays(self):
        return {k: getattr(self, k) for k in ("times", "av", "tokens", "quality", "scores")}


def run_on_device(video, device, run):
    def prefer_cuda():
        # Startup outweighed the gain on short clips, and decoding dominated
        # both 1080p60 runs. Stay within the measured 540p30 workload.
        info = av._ffprobe_info(video)
        pixels = (info.get("width") or 0) * (info.get("height") or 0)
        return ((info.get("duration") or 0) >= 600 and 0 < pixels <= 960 * 540
                and 0 < (info.get("fps") or 0) <= 30)

    result, decision = devices.run_with_device(device, run, prefer_cuda=prefer_cuda)
    result.report.update(decision, stages=dict(encoder=decision["device"], temporal="cpu",
                                               audiovisual="cpu"))
    return result


def predict(video: Path, variant: str, workers: int, *, device="auto") -> RallyResult:
    started = perf_counter()
    result = run_on_device(video, device, lambda selected: predict_resolved(video, variant, workers, selected))
    result.report["wallSeconds"] = perf_counter() - started
    return result


def predict_resolved(video: Path, variant: str, workers: int, device: str) -> RallyResult:
    """Run after device selection so the caller can check its cache first."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected a resolved device")
    if workers < 1:
        raise ValueError("workers must be positive")
    start = perf_counter()
    _, paths = verified_assets(variant)
    encoder = (_CudaEncoder(paths["encoder"], capture=workers > 1)
               if device == "cuda" else cpu_session(paths["encoder"]))
    temporal = cpu_session(paths["temporal"])
    config = json.loads(paths["pipeline"].read_bytes())
    cfg = FeatureConfig(audio_feature_set=NOISE_NORMALIZED_AUDIO_FEATURE_SET)
    loaded = perf_counter()
    meta = av.probe_video(video)
    pts, inventory = mobile.presentation_inventory(video)
    duration = float(inventory["stream"]["duration"])
    times, indices = mobile.sample_selection(pts, duration, 4.)
    ready = perf_counter()

    def audio_features():
        began = perf_counter()
        values, _ = av.audio_on_grid(video, meta, times, cfg)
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
    result = RallyResult(times, raw, tokens, quality, scores, duration, config["decoder"], {})
    rallies = result.decode()
    end = perf_counter()
    ranges = np.array([(r.start, r.end) for r in rallies], dtype=np.float64).reshape(-1, 2)
    outputs = dict(result.arrays(), fused=fused, ranges=ranges)
    if any(not np.isfinite(x).all() for x in outputs.values()):
        raise ValueError("Nonfinite model input or result")
    result.report = dict(variant=variant, workers=workers, videoSeconds=duration, rallies=len(ranges), samples=len(tokens),
                seconds=dict(models=loaded-start, probe=ready-loaded, visual=pixels_done-ready,
                             audioWait=streams_done-pixels_done, ranksAndPrediction=end-streams_done,
                             total=end-start),
                audioTaskSeconds=audio_seconds, realtime=duration/(end-start),
                sha256={k: sha256(x.tobytes()).hexdigest() for k, x in outputs.items()})
    return result


def benchmark(video: Path, variant: str = DEFAULT_RALLY_VARIANT, workers: int = DEFAULT_WORKERS,
              *, device="auto") -> dict:
    return predict(video, variant, workers, device=device).report


def main():
    import cv2
    from .cli import add_research_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    add_research_arguments(parser)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = benchmark(args.video, args.variant, args.workers, device=args.device)
    if args.verify:
        serial = benchmark(args.video, args.variant, 1, device=result["device"])
        if result["sha256"] != serial["sha256"]:
            raise ValueError("Parallel results differ from serial execution")
        result["verifiedSerialSeconds"] = serial["seconds"]["total"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
