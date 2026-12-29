# Shared analysis for new experiments

This is the default for new research. Reuse decoding, frame preparation,
bounded scheduling and verified storage wherever inputs agree.
Each model still owns its timestamp policy, tensor contract, numerical
precision and decoder. A useful test for sharing a stage is whether replacing
it preserves the exact tensors entering the next stage on the same backend.

## Start here

Use a full-frame recording with a zero-origin video timeline, one presentation
timestamp per display frame, and sufficient coverage at 4 Hz. Install
FFmpeg and ffprobe, then run `npm run analysis:setup` and activate the
environment. Resolve private inputs from the [ledger](private-research-ledger.md)
or ignored local configuration. The public model on an explicitly supplied
video requires no training dataset. Run from the repository root.

~~~sh
python -m analysis research --video "$VIDEO"
python -m analysis research --video "$VIDEO" --variant high-f1 --verify
~~~

Maximum coverage and two CPU workers are the defaults. Use `--workers 1`
for serial scheduling. Use `--no-cache` for a fresh pass without cache I/O.
`python -m analysis.distilled_inference` remains an uncached benchmark.

For a new downstream experiment, load the same result in Python.

~~~python
import os
from analysis.research import analyze

run = analyze(os.environ["VIDEO"])
times, audiovisual, scores = run.times, run.av, run.scores
image_times, tokens, quality = times[::2], run.tokens, run.quality
original = run.decode()
candidate = run.decode(enter=0.35)
~~~

The [research API](../../analysis/research.py) exposes 104 audiovisual
features and four probabilities per 4 Hz tick. It also returns the raw
encoder tokens and quality at 2 Hz. `decode` applies overrides to a copy
of the selected decoder settings. Supply `valid=` with a boolean mask on
the 4 Hz grid to split decoding at ignored intervals. Model selection
still follows the [ranking protocol](../model-ranking-metric.md).

The default cache is under the ignored `data/features/research` directory.
Set `--cache-dir` or `cache_dir=` to reuse a private location across
worktrees. In Python, `cache_dir=None` disables I/O. Entries include no
video frames or labels. Keep them private. A hit verifies the source bytes,
selected model assets, code, runtime and array checksum. A corrupt entry
raises an error. A changed input or implementation creates a different key.
Decoder overrides reuse the saved scores. The report distinguishes a
cache hit from fresh inference and reports `wallSeconds` including checks,
cache I/O and any requested verification.

For another encoder, supply an iterable of `(key, BGR frame)` pairs to
`analysis.features.visual_rows(frames, config, encode=encoder)`. The optional
`encoder(key, frame)` can return `None` outside its sampling grid. The
iterator returns `(key, visual_features, encoder_output)` in input order.
For models with different inputs use `analysis.frame_pipeline.ordered_map`
on independent work. Both paths bound the queue and support `workers=1`.
Use [array_cache](../../analysis/array_cache.py) to atomically save and
check arrays against a study-specific key. Include the input, code, model
and runtime identities described below.

## Running the production rally graphs offline

The [runner](../../analysis/distilled_inference.py) checks the shipped web
encoder, temporal graph and pipeline against their manifest. It uses one
sequential video decoder. The reader pairs adjacent motion frames in
display order at 4 Hz. Workers compute visual features and send the even
ticks to the encoder at 2 Hz. Audio runs concurrently.
The independent [browser evaluator](../../scripts/evaluate-distilled-large-browser.py)
uses the same Python ranking, feature fusion, and temporal replay routines.
The web contract rounds embeddings through FP16. Native FP32 embeddings
and the other variant's tokens require separate comparisons.

The JSON result contains timings and SHA-256 digests of times, raw encoder
tokens, quality, audiovisual features, fused inputs, scores and unpadded
ranges. `--verify` executes fresh parallel and serial passes and compares
both with any saved entry. A mismatch prevents cache publication.
That checks scheduling. For an algorithm change, compare against saved
digests from the previous revision too. Keep receipts private.

`seconds.total` measures wall time from model verification through the
rally decoder. The model, probe, visual, remaining audio wait, and final
ranking and prediction times partition that total. `audioTaskSeconds`
overlaps the visual pass. Hashing the outputs and the optional verification
run fall outside the total. Real-time speed is video duration divided by
that total. The scope ends before serving direction, team switches, Replay
contacts, playback and media export.

## Measured CPU results

One full 409-second, 960 by 540, 30 fps, already-cut video, with sound,
on a Ryzen 9 5900X in WSL. Python 3.12.3, NumPy 2.2.4, OpenCV 4.12,
ONNX Runtime CPU 1.22.1. OpenCV and each ONNX call used one thread.
Each cell is one pass. The control ran the serial Python operations from
the Replay merge in the same single-decode benchmark, before the new
image and audio work. This is a throughput check on the packaged models.
The recording supplies no ground truth for judging rally quality.

| Full run | Maximum coverage | Balanced |
| --- | ---: | ---: |
| Serial control | 25.39 s (16.1×) | 25.23 s (16.2×) |
| Faster image preparation and two encoder workers | 16.57 s | 16.69 s |
| Also overlap audio | 15.66 s | 15.57 s |
| Also batch audio operations | 13.92 s (29.4×) | 13.86 s (29.5×) |
| Shared motion and encoder workers | 11.34 s (36.1×) | 11.29 s (36.2×) |
| Final speedup over control | 2.24× | 2.23× |

All seven digests matched within each variant across those runs, covering
818 encoder samples and 1,636 scoring ticks. The final code also passed its
serial verification for each variant. Loading a verified result for
another experiment took 0.46 s and 0.52 s respectively on local storage.
Those cache hits include source hashing and exclude inference. Most fresh
work remains in video decode, visual features and the encoder.

### Where the savings come from

For the image measurements, take 60 frames at 2 Hz from each of three
960 by 540 proxies. Alternate old and new calls on the same decoded frames.
Report the median of five totals for the 180 frames. The audio row is the
median of three passes over the full recording's decoded mono PCM.
These measurements isolate individual operations and overlap with the
full runs above.

| Operation | Control | New | Speedup |
| --- | ---: | ---: | ---: |
| Mobile image, quality and normalization | 889 ms | 65 ms | 13.6× |
| Stage Mobile training bytes and quality | 926 ms | 49 ms | 19.0× |
| Prepare DINO 336 RGB input | 720 ms | 29 ms | 24.8× |
| Prepare and encode Maximum coverage | 1,964 ms | 1,137 ms | 1.73× |
| Prepare and encode Balanced | 1,851 ms | 1,021 ms | 1.81× |
| Audio feature extraction from PCM | 1,479 ms | 322 ms | 4.59× |

The [serving extractor](../../scripts/extract-serving-side-tracking.py)
now defaults to two inference workers. Pass `--workers 1` to serialize.
On three 30-second clips, using the shipped detector weights in an
engineering benchmark with PyAV 19.1, the median timings including decode
were as follows. Sessions were already loaded. Every tick, map and peak
matched the original script in order and bytes.

| Serving evidence | Control | Two workers | Speedup |
| --- | ---: | ---: | ---: |
| Players and ball, starts every eight seconds from second three | 3.66 s | 2.10 s | 1.74× |
| Ball at every interior 10 Hz tick | 4.91 s | 2.28 s | 2.15× |
| Players at 2 Hz | 1.72 s | 1.64 s | 1.05× |

Four and six workers offered little additional benefit in a short pilot.
The actual serving study still selects its registered source-excluded
weights. Preserve that selection for any new accuracy study.

## How to add another model

1. Choose the timeline first. [Media PTS selection](../../analysis/mobile_visual_features.py)
   resolves variable-rate video. Replay uses a fixed proxy grid. The
   serving extractor uses sparse requests with explicit triplet context.
   Only share a decoded sample when the source, timing, ROI and pixel
   interpretation agree. In particular, area and bilinear resizes differ.
2. Make the reader own decoder state, previous-frame differences and
   neighbor selection. Let [ordered_map](../../analysis/frame_pipeline.py)
   dispatch independent frames or whole batches. Each task must own its
   inputs until completion. The queue holds at most two tasks per worker.
   Set one worker for a serial reference and avoid nesting large thread
   pools. Give each stateful consumer its results in timestamp order.
3. For MobileNet inputs, use `preprocess_pixels` to stage CHW RGB bytes
   and `preprocess_frame` to get normalized floats. Both return the same
   content bounds and quality. Fill the timestamp offset after sampling.
   [Distillation](../../analysis/distillation_image_inputs.py) and both
   generalization stagers use the byte path. DINO retains its own crop
   and patch geometry. [Audio](../../analysis/features.py) processes spectra
   and trailing percentiles in bounded blocks and carries the preceding
   spectrum across block boundaries.
4. Reuse observations before fitting or scoring. Key caches by content,
   time grid, crop, preprocessing code, model weights, precision and runtime.
   Keep label-dependent outputs separate. Follow the existing
   [Replay cache](../../analysis/replay_cache.py) and
   [generalization checks](../../analysis/neural_generalization_reuse.py).
   A changed source digest can trigger a cold cache. Leave old registrations,
   receipts and frozen experiments on their original revisions.
5. Measure wall time, memory, serial parity and old-versus-new parity on
   representative media. Include short final batches, missing ticks and
   any temporal context at block edges. For CUDA, compare with the CUDA
   reference. The current Replay graph rewrites, compiled kernels, tensor
   shapes and capture rules remain specific to their qualified graphs.

Web already [resizes before color conversion](../../prod/src/lib/on-device/neural-image.ts)
and [uses normalization tables](../../prod/src/lib/on-device/neural-contract.ts).
Android and iOS have their own decoder and worker lifetimes. Share test
fixtures and model contracts across clients. Measure client performance
on each target device before changing its runtime. The Python timings
above do not measure browser, native app, GPU or training throughput.
