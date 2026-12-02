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

## Paired neural serving checks

Portable tests verify encoder-specific 3-seed consensus, independent serve-gate reviews, recording-wide Float64 ranks, nearest-grid ties, and video-edge masks; the packager and Release audit pin both serving graphs and their catalog.

On device, **Debug Settings > Developer checks > Check paired serving models** reads an opt-in `Documents/serving-validation.json` plan (`{"source":"validation-source.mp4","projects":["balanced-feedback.json","coverage-feedback.json"]}` transferred privately into the app container), runs the synthetic ONNX golden, a fresh 30 s run per model, full saved-anchor extraction, and saved-feature replay, writing `Documents/serving-validation-output.json` without modifying user projects. Keep the app in the foreground during the run.

## Known validation gaps

- The GPU-less Mac VM can show clipped/black iPhone landscape framebuffers; Simulator checks don't certify hardware pixels, video playback, or touch latency.
- Still need physical hardware coverage for smaller iPhones, max player resize, notch-side dragging, Dynamic Type, real cloud Files/iCloud eviction/Photos denial, full-match HDR/Dolby Vision export across all rotations/resolutions, and independent compressed-audio PCM fixtures (current DSP goldens start post-decode). See [Project interoperability](PROJECT-INTEROPERABILITY.md) for cross-platform round-trip gaps.
