# Native neural benchmark

Standalone research app (`com.volleycut.neuralbenchmark`) with no internet permission, WebView, or training code.

## Build

Run `:neuralbenchmark:assembleDebug` with the Gradle wrapper, setting `GRADLE_USER_HOME`, `TEMP`, `TMP`, `-Djava.io.tmpdir`, `--project-cache-dir`, and `VOLLEYCUT_BENCH_BUILD_DIR` to NAS. On Windows, if a network share blocks executing downloaded AAPT2, pass `-Pandroid.aapt2FromMavenOverride=<SDK>/build-tools/37.0.0/aapt2.exe`.

## Scripts and probe types

- **Prepare graphs (`scripts/prepare-pixel-neural-benchmark.py`):** Converts frozen highest-recall DINO-TCN (seed `3407`, epoch `30`) and Mobile-TCN (seed `3407`, epoch `15`) checkpoints without retraining and checks FP32 ONNX against PyTorch.
  - Temporal probes use synthetic standardized tensors; encoder probes use a real video frame.
  - Quantization details differ across models (not interchangeable "all INT8"): Mobile INT8 uses static QDQ on 32 unlabeled pilot frames, DINO uses mixed dynamic INT8, and TCN INT8 quantizes only `MatMul`/`Gemm` (leaving convolutions FP32).
- **Run benchmarks (`scripts/benchmark-pixel-neural.py`):** Push verified models/inputs into `files/benchmark` via `adb run-as`, send a plan, wait for the matching run ID, and pull results + profiles. Failures are logged per case; inspect profiles for NNAPI (which can silently fall back nodes to CPU). `webgpu` uses ONNX Runtime's **native** graphics provider (no Chrome/WebView).
  - **Tensor cases:** `id`, `model`, `provider`, `inputs` (name/file/shape/dtype), `warmup`, `runs`. Init and input loading are timed separately; outputs materialize before stopping the clock. Use `profile: true` only for placement audits, never timing rankings.
  - **Video cases:** `video`, `imageSize`, `sampleFps`, `seconds`, `roi: [x,y,width,height]`, optional `poolWeights`. Sequential MediaCodec decode + ROI letterbox + encoder tokens (DINO: 336 px at 4 Hz; Mobile: 224 px at 2 Hz). Measures **encoder-stage video work only** (does not share the production AV pass, compute Mobile quality scalars, or run the TCN).
- **Production baseline (`scripts/benchmark-pixel-production.py`):** Runs the installed debug app on the same clip with cold features (1 warmup + `>= 3` measured runs), recording app version, model hashes, battery, and thermal state, and separating rally time from score specialists.

Always report precision, actual provider placement, numerical drift, cold/warm latency, video-stage cost, and unsupported backends separately—passing a graph conversion or tensor benchmark does not prove rally recall, browser parity, or release readiness.
