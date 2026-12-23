# iOS testing

Use portable tests for math, inference, and project formats; hosted tests for AVFoundation/PhotoKit; and UI/device tests for rendered workflows. Matching interval counts or passing a self-roundtrip alone does not prove cross-platform parity.

## Automated test suites

| Area | Suites |
| --- | --- |
| DSP & frozen inference | `AudioFeatureTests`, `FeatureMathTests`, `ModelRunnerTests`, `ServingSideInferenceTests`, `SideSwitchInferenceTests`, `SuppressionTests` |
| Editing, scoring, & export timing | `ProjectContractTests`, `RallyStartMarkerTests`, `EditorReviewTests`, `RallyReviewTests`, `RallyTrimTests`, `ScoreTrackingTests`, `ScoreOverlayTests`, `ChaptersTests`, `ExportTimelineTests` |
| Storage, queue, & progress | `ProjectPersistenceTests`, `PortableReviewPreferencesTests`, `AppStorageTests`, `ProcessingJobTests`, `AnalysisProgressTests` |
| Layout & tutorial | `EditorLayoutTests`, `InterfaceScaleTests`, `GuidedTourTests` |
| Hosted media & persistence | `FeatureExtractionIntegrationTests`, `RenderingIntegrationTests`, `SourceVideoAccessTests`, `PhotoKitVideoSourceTests`, `QueueSnapshotTests`, `EditorProjectBindingTests` |
| Orientation plist | `AppOrientationDeclarationTests` (checks processed plist including device-qualified keys) |
| SwiftUI UI tests | `WorkspaceUITests`, `EditorParityUITests`, `EditorTutorialUITests`, `CourtsideDeckUITests`, `TimelineScoreVisibilityUITests`, `ReferenceProjectUITests`, `IPhoneDuoUITests` |

- **Portable tests:** Run `scripts/test-core.ps1` on the lab or `swift test` after staging canonical fixtures (skips due to missing fixtures don't count as passing). `PortableReviewPreferencesTests` stages [`tests/fixtures/portable-review-preferences.json`](../tests/fixtures/portable-review-preferences.json) and tests the [portable preferences contract](../docs/portable-review-preferences.md), including legacy v8 manual-ID cleanup, lossless opaque future envelopes, archive export rejection on dangling future IDs, and `renderScoreOnFinalVideo` mapping (while preserving web preview flag). See also [Courtside Deck](COURTSIDE-DECK.md) and [the Tokamak probe](Previews/CourtsideDeck/README.md).
- **Hosted & UI tests on Mac Simulator:**

```sh
xcrun simctl list devices available
bash scripts/build-simulator.sh <SIMULATOR-UDID> tests
xcodebuild -project VolleySplice.xcodeproj -scheme VolleySplice \
  -configuration Debug -destination id=<SIMULATOR-UDID> \
  -derivedDataPath build/simulator -parallel-testing-enabled NO \
  -resultBundlePath artifacts/<UNIQUE-RUN>.xcresult test-without-building
```

The lab OpenCV framework uses `x86_64` for Simulator and `arm64` for physical devices. Grant Simulator Photos permissions before Photos tests (they skip otherwise). Synthetic UI tests pass `--parity-editor` in Debug Simulator builds ([fixture provenance](Tests/Fixtures/README.md)).

- **Opt-in `ReferenceProjectImportTests`:** Stage `Reference-iPad-full.model-feedback.json` and its matching video in Simulator `Documents` and set `VOLLEYCUT_IOS_REFERENCE_VIDEO_NAME` via the private ledger (skips if absent; never commit personal media or snapshots).

## iPhone Duo simulator CI (`xcode-27`)

Because Intel labs can't run the Apple Silicon-only iOS 27 iPhone Duo simulator, use the manual GitHub Actions workflow [`.github/workflows/ios-iphone-duo.yml`](../.github/workflows/ios-iphone-duo.yml) on `xcode-27`:

1. Builds and caches a minimal `arm64` Simulator `opencv2.framework` (`core`, `imgproc`, `video`) from pinned OpenCV 4.12.0 via `scripts/build-opencv-simulator-framework.py`.
2. Runs `scripts/ci-iphone-duo.py` using `duoctl` for hinge posture switches and active-display screenshots (avoiding black folded captures from `simctl io screenshot`).
3. Runs `IPhoneDuoUITests` across folded portrait/landscape (phone UI), unfolded landscape/portrait (iPad UI), and a live fold/unfold/refold sequence, verifying every PNG is non-black and uploading screenshots, `index.html`, `report.json`, and logs.

## Native macOS benchmark

Headless `VolleySpliceBenchmark` compiles the same iOS analysis sources on macOS so AVFoundation can use hardware decoding while ONNX stays on CPU. See [native benchmark setup](NATIVE-BENCHMARK.md).

## Physical device checks

Run lab WDA scripts serially (all return to iOS Lab Parking and verify idle-timer disablement on teardown):

```powershell
python ios/scripts/device-smoke.py --media-check
python ios/scripts/device-smoke.py --recording <RECORDING-NAME> --export-check
python ios/scripts/physical-parity-smoke.py --project <OBSERVED-PROJECT-BUTTON-ID>
python ios/scripts/physical-settings-smoke.py --project <OBSERVED-PROJECT-BUTTON-ID> --orientation-only
```

- `physical-settings-smoke.py` tests 60–125% scaling, relaunch persistence, and `--layout --udid <PAIRED-UDID>` via read-only AFC (`--recover` restores preferences if interrupted).
- `queue-smoke.py` (analysis queue), `export-queue-smoke.py` (export interrupt/resume), `physical-icon-smoke.py` (launcher check); `editor-smoke.py` provides shared helpers (its old Undo scenario is retired).
- **Debug Developer checks:** Expose frozen inference, the 4 canonical rotation clips, and paired 13.5 s overlay-on/off exports (from `>= 20 s` videos).
- **Standalone verification tools:** `scripts/verify-chapter-container.py` & `Tests/Container/MP4ChapterWriterProbe.swift` (chapters/offsets), `scripts/validate-feedback.mts` (web validator), `swift run VolleyProjectCheck <FILE>` (Swift round-trips), `scripts/compare-device.py` & [Android cache replay](scripts/android-reference/README.md).

## HDR score export checks (CPU-only lab)

- `ScoreColorSpaceTests` (portable): ST.2084 luminance, HLG 203-nit white at 75%, HLG OOTF, sRGB->BT.2020, premultiplied alpha, linear fades, NV12/P010 strides, compact color palette, and bit-exact untouched background pixels.
- Standalone macOS AVFoundation probe (creates 3-frame 64×48 synthetic SDR/HLG/PQ clips, exports with/without scores, verifies 10-bit HEVC, color tags, decoded luminance, untouched background, and all 8/16/32-bit rotation/mirror permutations; directory must not exist beforehand):

```sh
xcrun swiftc -Onone -whole-module-optimization -D DEBUG -parse-as-library Sources/VolleyCore/*.swift \
  App/VideoExportColor.swift App/YUVScoreCompositor.swift \
  Tests/Container/HDRScoreProbe.swift -o artifacts/hdr-score-probe
python3 -c 'import subprocess; subprocess.run(["artifacts/hdr-score-probe", "artifacts/hdr-score-samples"], timeout=240, check=True)'
```

Lab results: 165 portable tests passed, unsigned build-for-testing compiled cleanly, and all 3 pixel-buffer + 6 SDR/HLG/PQ exports passed (`ffprobe` confirmed H.264 8-bit Rec.709 and HEVC Main 10 BT.2020 HLG/PQ; synthetic HLG fixture disables DV metadata insertion because it failed in the lab—real iPhone Dolby Vision and HDR display look still need hardware testing).

## Player and ball scoring

`JointVideo.swift` verifies the serving catalog and ONNX payloads staged from the [shared manifest](../models/serving-side/joint-v1/manifest.json). A fresh analysis feeds the player detector from the main 2 Hz sample grid. It resizes to 224 × 126, drops the top 30 rows and packs normalized BGR plus absolute change from the previous sample. Optional team-switch scoring also extracts small patches and compares appearance profiles across neighboring rallies. It exports eight features per eligible interior gap, including gaps with no marker. At least two supported rallies on either side are required. The fallback uses 34 features per candidate.

`JointScoreRuntime.swift` samples nearest source frames on a 10 Hz grid from −0.6 to +2.1 seconds relative to each rounded start, clipping at the game window. Triplets of 512 × 288 BGR images supply peaks for trajectories over −0.5 to +1.5 seconds and 0 to +2 seconds. Overlapping windows share frames and inference. Indexed video uses grouped VideoToolbox seeks. The AVFoundation path uses bounded reads with pre-roll, including for HDR conversion. The serving matrix contains 288 formation features and 91 features per trajectory, totaling 470 Float64 columns. Each calibrated linear head uses one window and its recording-wide ranks. The second head is consulted only when the first one has low confidence. Existing independent serve gates still apply.

The Release resource audit verifies the shared player detector, ball detector, both binary heads and catalog alongside the existing neural assets. `JointServingModelTests` and `PlayerSwitchTests` cover head parity, candidate decisions and feedback. `JointVideoTests` exercises the bundled detectors, sparse ticks, out-of-order player frames, invalid inputs and triplet discontinuities in an iOS test host. Run the portable suite after staging fixtures with `scripts/prepare-source.py`.

For optimized simulator measurements build the app and hosted tests in Release with `ENABLE_TESTABILITY=YES SWIFT_OPTIMIZATION_LEVEL=-O GCC_OPTIMIZATION_LEVEL=3`. Run [the benchmark helper](scripts/run-neural-benchmark.py) with `--platform simulator --seconds 122 --maximum-coverage-only`, a simulator destination, the private source and ledger index, the generated test plan and a private output path. The runner accepts up to 180 seconds. Use a limit above the actual clip duration to include fractional final seconds. Trimming can change late rally predictions and trigger extra image extraction by the centered fallback. Repeat with `--no-switches` and a new output path. Check `serveModel`, `switchModel`, `switchesEnabled`, cold cache and matching rally counts in the receipts. Timing includes source fingerprinting, all feature generation, rally detection and score preparation. It excludes app launch, test-runner teardown, project serialization and video export.

The ball detector runs up to three independent triplets concurrently. Each worker owns a reusable tensor and at most four queued or in-flight jobs. They share one CPU session. `score/ballSample` covers reading, decoding and resizing frames. `score/ballWait` measures time spent submitting frames, including backpressure, and draining remaining detections. `score/ballInferenceWorkerSum` sums ONNX wall times across overlapping workers. Compare total `allReadySeconds` directly. Adding worker seconds to sample time would double-count overlapped work.

The [original ball detector](../models/serving-side/joint-v1/ball.onnx) supplies the learned weights. On iOS, `vc_ball_pack` combines the operations before the first convolution into one pass. It normalizes each BGR channel as `(value - 114) / 60` and writes the middle frame, mean absolute difference from each neighbor and the smaller difference to six Float32 planes. The [derived graph](Models/ball-head.onnx) starts at the original first convolution. Both graphs are packaged and pinned by SHA-256. The hosted test compares every output logit and peak byte with the original graph on non-uniform input. To verify regeneration from the repository root, run `python ios/scripts/export-ball-head.py` with the optional Python `onnx` package. Adding `--write` replaces the derived graph after both hashes match. Normal builds use the checked-in graph and require no Python ONNX library.

## Paired neural serving checks

Portable tests verify encoder-specific 3-seed consensus, independent serve-gate reviews, recording-wide Float64 ranks, nearest-grid ties, and video-edge masks; the packager and Release audit pin both serving graphs and their catalog.

On device, **Debug Settings > Developer checks > Check paired serving models** reads an opt-in `Documents/serving-validation.json` plan (`{"source":"validation-source.mp4","projects":["balanced-feedback.json","coverage-feedback.json"]}` transferred privately into the app container), runs the synthetic ONNX golden, a fresh 30 s run per model, full saved-anchor extraction, and saved-feature replay, writing `Documents/serving-validation-output.json` without modifying user projects. Keep the app in the foreground during the run.

## Known validation gaps

- The GPU-less Mac VM can show clipped/black iPhone landscape framebuffers; Simulator checks don't certify hardware pixels, video playback, or touch latency.
- Still need physical hardware coverage for smaller iPhones, max player resize, notch-side dragging, Dynamic Type, real cloud Files/iCloud eviction/Photos denial, full-match HDR/Dolby Vision export across all rotations/resolutions, and independent compressed-audio PCM fixtures (current DSP goldens start post-decode). See [Project interoperability](PROJECT-INTEROPERABILITY.md) for cross-platform round-trip gaps.
