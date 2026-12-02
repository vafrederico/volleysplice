# Native macOS analysis benchmark

`VolleySpliceBenchmark` is a headless macOS XCTest host that compiles the same media readers, feature extractors, OpenCV bridges, ONNX Runtime sessions, and project serializer as the iOS app (sharing `NeuralPipelineIntegrationTests` and frozen ONNX goldens, with no editor or export UI).

It lets AVFoundation use macOS hardware video decoders outside the iOS Simulator (verify hardware decoder activity externally; ONNX stays on the 4-thread CPU provider, not Core ML).

## Build

Stage source with `scripts/prepare-source.py` (macOS 14+, Xcode, CMake, Ninja). The pinned ONNX Runtime `1.24.2` package includes a macOS slice, but native OpenCV `4.12.0` must be built from upstream `opencv/opencv` commit `49486f61fb25722cbcf586b7f4320921d46fb38e` (the iOS framework cannot be reused):

```sh
cmake -S "$OPENCV_SOURCE" -B "$OPENCV_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -DCMAKE_INSTALL_PREFIX="$VOLLEYCUT_MACOS_OPENCV_ROOT" \
  -DBUILD_LIST=core,imgproc,video -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DBUILD_opencv_apps=OFF -DBUILD_opencv_dnn=OFF \
  -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENCL=OFF \
  -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF -DWITH_PROTOBUF=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF
cmake --build "$OPENCV_BUILD" -j 4
cmake --install "$OPENCV_BUILD"
bash scripts/build-macos-benchmark.sh
```

Pass extra `xcodebuild` flags (e.g. `-clonedSourcePackagesDirPath "$PACKAGE_CACHE"`) directly to `build-macos-benchmark.sh`. Both Debug targets use Swift `-O` to match the simulator benchmark.

## Correctness and timed runs

Run correctness checks first (synthetic pipeline, cache, cancellation, and ONNX goldens; the optional real-video test skips unless `BENCHMARK_SOURCE` is set):

```sh
xcodebuild -project VolleySplice.xcodeproj -scheme VolleySpliceBenchmark \
  -configuration Debug -destination "platform=macOS,arch=$(uname -m)" \
  -derivedDataPath build/macos-benchmark -parallel-testing-enabled NO \
  test-without-building
```

Timed 120-second run across all three models (fresh cache per model, includes serving-side, side-switch, and project round-trip; excludes MP4 export; resolves `BENCHMARK_SOURCE` / `RECORDING_INDEX` via the external private ledger and keeps `.private.log` outside Git):

```sh
python3 scripts/run-neural-benchmark.py --platform macos \
  --xctestrun "$XCTESTRUN" --source "$BENCHMARK_SOURCE" \
  --source-index "$RECORDING_INDEX" --seconds 120 --output "$BENCHMARK_REPORT"
```

Pass `--platform simulator --destination "$SIMULATOR_UDID"` for Simulator runs. Lab macOS timings don't predict iPhone throughput or isolate GPU decode from CPU library differences.

## Exact decoder parity

Pass `--retain-outputs "$PRIVATE_OUTPUTS"` (new external dir) to save each model's `AnalysisResult`, project document, and cache plists after timing, then compare software vs. hardware decoding:

```sh
python3 scripts/compare-decoder-parity.py "$PRIVATE_SOFTWARE_OUTPUTS" \
  "$PRIVATE_HARDWARE_OUTPUTS" --output "$PARITY_REPORT"
```

Requires exact numeric equality across all probabilities, labels, boundaries, confidences, specialist outputs, features, timestamps, and cache plists/embeddings (excluding only `stageSeconds`, `allLabels.profileMilliseconds`, and `previous.profileMilliseconds`). On 2026-11-15 (`20eb7ac5`), all three models matched bit-for-bit on `recording-2026111401` (0–120 s) between simulator software decoding and both the original and pipelined shared-allocator macbox hardware bridges.

## Reference benchmark run (2026-11-14)

macOS 26.7.3 x86-64, GTX 970M / NVIDIA `580.196.07`, 4 vCPUs, 8 GiB RAM, commit `20eb7ac5`, `recording-2026111401` (0–120 s, fresh caches, specialists on):

| Model | iOS Simulator (s) | Native macOS (s) | Video stage (Sim vs. macOS) |
| --- | ---: | ---: | ---: |
| Legacy | 150.95 | 78.08 | 78.66 s vs. 38.50 s |
| Maximum coverage | 131.08 | 70.46 | 77.99 s vs. 41.14 s |
| Balanced | 119.41 | 61.44 | 79.88 s vs. 41.12 s |

NVIDIA logged 19 decode sessions, 34,205 frames, 0 failures, and 59% peak decoder utilization (ONNX stayed on CPU). Every model emitted 480 rows and 7 / 3 / 3 rallies; 5 correctness tests and 26 tooling tests passed.
