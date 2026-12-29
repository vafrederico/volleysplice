"""Shared entry point for new research on full-frame video.

Use analyze() for production observations, features.visual_rows for a new
frame model and frame_pipeline.ordered_map for independently sampled batches.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import array_cache, distilled_inference as rally
from .config import DEFAULT_RALLY_VARIANT, DEFAULT_RESEARCH_CACHE
from .frame_pipeline import DEFAULT_WORKERS
from .mobile_visual_features import canonical_sha256, sha256_file


def _key(video: Path, variant: str, device: str) -> str:
    entry, _ = rally.verified_assets(variant)
    sources = ("research", "array_cache", "devices", "distilled_inference", "frame_pipeline",
               "features", "mobile_visual_features", "config", "decoder")
    return canonical_sha256({
        "source": sha256_file(video),
        "variant": variant,
        "assets": entry,
        "device": device,
        "runtime": array_cache.runtime_identity(device),
        "code": {name: sha256_file(Path(__file__).with_name(name + ".py")) for name in sources},
    })


def _restore(arrays, variant):
    metadata = json.loads(arrays.pop("metadata").item())
    result = rally.RallyResult(**arrays, duration=metadata["duration"], decoder=metadata["decoder"], report={})
    result.report = dict(variant=variant, videoSeconds=result.duration, samples=len(result.tokens),
                         rallies=len(result.decode()), sha256=metadata["sha256"])
    return result


def analyze(video: str | Path, *, variant: str = DEFAULT_RALLY_VARIANT,
            workers: int = DEFAULT_WORKERS, cache_dir: str | Path | None = DEFAULT_RESEARCH_CACHE,
            verify: bool = False, device: str = "auto") -> rally.RallyResult:
    """Return reusable 4 Hz AV and scores plus raw 2 Hz embeddings and quality.

    Cache only label-independent observations. No model sessions or media
    decoders start on a hit. Set cache_dir=None for a fresh, read-only run.
    Verification always runs both requested and serial paths from source.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    started = perf_counter()
    video = Path(video).expanduser().resolve(strict=True)
    before = video.stat()
    result = rally.run_on_device(video, device, lambda selected: _analyze(
        video, before, variant, workers, cache_dir, verify, selected))
    result.report["wallSeconds"] = perf_counter() - started
    return result


def _analyze(video, before, variant, workers, cache_dir, verify, device):
    saved = None
    if cache_dir is not None:
        directory = Path(cache_dir).expanduser()
        key = _key(video, variant, device)
        saved = array_cache.load(directory, key)

    if saved is not None and not verify:
        result = _restore(saved, variant)
    else:
        result = rally.predict_resolved(video, variant, workers, device)
    if verify:
        serial = rally.predict_resolved(video, variant, 1, device).report
        if result.report["sha256"] != serial["sha256"]:
            raise ValueError("Parallel results differ from serial execution")
        if saved is not None and _restore(saved, variant).report["sha256"] != serial["sha256"]:
            raise ValueError("Cached results differ from serial execution")
        result.report["verifiedSerialSeconds"] = serial["seconds"]["total"]

    after = video.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("Source changed during analysis")
    if cache_dir is not None and saved is None:
        metadata = dict(duration=result.duration, decoder=result.decoder, sha256=result.report["sha256"])
        array_cache.save(directory, key, dict(result.arrays(), metadata=np.asarray(json.dumps(metadata))))
    result.report["cache"] = ("disabled" if cache_dir is None else "miss" if saved is None
                              else "verified" if verify else "hit")
    return result
