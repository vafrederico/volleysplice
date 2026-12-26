# VolleySplice for Android

Native Android app for on-device volleyball rally detection, cut editing, score tracking, and exact-boundary MP4 export. Runs completely offline—no internet permission, WebView, WebCodecs, JavaScript, or WASM.

UI work follows [`DESIGN_LANGUAGE.md`](DESIGN_LANGUAGE.md) (extending [`../DESIGN_LANGUAGE.md`](../DESIGN_LANGUAGE.md) for phones, tablets, foldables, and desktop windows).

## Analysis pipeline and model options

New projects default to **Maximum coverage · BETA** (highest recall), with **Balanced · BETA** (highest F1) and **Legacy model** (two-model ensemble) as options; your choice is remembered. Each analysis runs only the selected rally model:

- **Neural models:** Both FP32 bundles (encoder, TCN, scalar normalizer, decoder) ship offline without the DINO teacher. They add 2 Hz 224-px image embeddings to ranked AV104 + 8 quality scalars (sharing one MediaCodec decode pass on fresh runs, or a separate image pass when AV is cached). Partial game windows include only the preceding 2 Hz image as context; output rallies stay clipped to the window. Switching models keeps existing projects and model provenance intact without reusing incompatible embeddings.
- **Game window:** Mark the game start and end in setup preview before queueing. Only globally aligned 4 Hz ticks inside that window generate features; bounds belong to the project and cache identity and constrain the editor, playback, padding, and export (older full-video projects keep their legacy identity).
- **Legacy model pipeline:**

```text
video URI
  -> MediaExtractor presentation-order sample plan
  -> async MediaCodec decode (unsampled inputs marked decode-only)
  -> 192x108 ROI samples at 4 Hz
  -> bounded FIFO worker for native OpenCV visual features
  -> MediaCodec audio decode + native resampling/FFT features
  -> 104 base features
  -> game-window percentile ranks + +/-2 s context (520 columns)
  -> all-labels-v2 + previous-production rally/serve/dead-state stacks
  -> overlap-union-disagreement-v1 ensemble
  -> frozen overlap-safe suppression + Conservative/Balanced/Aggressive suggestions
  -> two-window player and ball serving on compatible video
     (Legacy fallback uses fixed-flight SERVSIDE237)
  -> independent serve gate and optional team-switch analysis
  -> unpadded candidates with agreement provenance + stage timings
```

### Automatic team switches

When automatic switches are enabled, new Android analysis uses the bundled
FP32 player appearance detector on the CPU for full-frame 16:9 landscape video
at 224 × 126 or larger after rotation. The detector takes two images per second
regardless of the source frame rate. On fresh neural runs it shares the rally
encoder's decoded frames. A later request for score tracking can sample the
same game window during the serving pass. HDR requires device support for
decoding to SDR, as it does for rally analysis.

The detector uses a 224 × 96 color crop and its change from the previous
sample. It compares anonymous clothing descriptors across rally gaps with
at least two supported rallies on each side. A selected gap produces a marker
at the midpoint between rallies. No team schedule or player names are inputs.

The previous detector handles other aspect ratios, partial-frame analysis,
fewer than four rallies, missing player evidence and unavailable player inference.
A valid player result with zero switches is final. Existing saved results and
manual corrections remain available. Project feedback carries eight features
per eligible player gap or 34 per legacy proposal, with distinct feature and
candidate versions. Neither format stores player images or descriptors.

### Project export/import & cacheless cleanup compatibility

- Project exports include model ID, all four raw neural probability heads (`live`, `serve`, `end`, `keep`) for new neural runs, AV features, and score edits—never image embeddings. Import restores results without re-analyzing video (older projects without saved neural scores import with a warning).
- Legacy cleanup events, suggestions, and review decisions survive export/import even after the AV feature cache is evicted: schema v3's aligned traces stay empty, while optional `initialInference.suppression.retainedProbabilities` archives saved native suppression values for Android re-export (note: web import/re-export currently drops `retainedProbabilities`, though cleanup suggestions and final cuts remain separate). Neural imports ignore Legacy cleanup.
- Strict parsing: if `corrections.suppressionInitialBehavior` is present, it must be `"highlight-only"` or `"disable-initially"` (other strings, types, or `null` fail parsing before publishing caches or projects; absent defaults to `"disable-initially"`).

## Serving-side and score tracking

For new scoring runs on full-frame, unrotated 16:9 video of at least 224 × 126,
Android uses the [two-window serving model](../models/serving-side/README.md)
with all three rally models. It shares the 2 Hz player detector with automatic
team switches and collects 10 Hz ball observations near rally starts. Turning
switches off skips clothing descriptors and switch inference. Serving still
uses player locations. The second window can resolve a low-confidence call.
The independent serve checks and recovery reviews still apply.

The app preserves existing predictions, manual edits and model-specific
feedback. Joint outputs store 470 raw values per start. Unsupported inputs or
unavailable joint inference use the earlier 237-column serving pipeline.
An intentional review stays a review.

- **Fallback models** for **Balanced** and **Maximum coverage** use their encoder-paired centered serving heads (13-frame windows and 249 specialist/quality features, requiring all three seeds to accept the same side). **Legacy model** falls back to fixed-flight v3. Fresh runs reuse matching image embeddings. Deferred scoring generates sparse half-second samples. Cache reuse checks the producing model ID and fingerprint.
- **Frame selection & open-GOP HEVC:** The 237-column fallback's motion features pick the latest presentation timestamp at or before each requested time (matching web). Planned images must decode at that exact timestamp or fail closed. For open-GOP HEVC clips where Android's previous-sync seek lands after the first planned image, the sampler backs up until the sync sample is at or before that image and decodes forward without substituting a later frame.
- **Deferred & recoverable:** **Prepare score tracking** defaults on at project creation; turning it off skips serving-side sampling until you turn score tracking on later (which queues only the missing specialist pass in the foreground worker, reusing rallies and serve-head outputs). Specialist failures never discard valid rally results.
- **Editor & export:** Seeds editable serve markers (manual serves, not-serve, replays, side switches), reduces them to score for both preview and optional Media3 MP4 overlay, and exports/imports browser-compatible schema v3 feedback. Normative contract: [`../docs/serving-side-score-tracking-android-spec.md`](../docs/serving-side-score-tracking-android-spec.md). Pixel instrumentation verifies real H.264 exports across 0°/90°/180°/270° rotations (full cross-runtime corpus gate stays required before signed parity release claims).

## Target device and toolchain

- **Target device:** Pixel 10 Pro (`arm64-v8a`)
- **SDK:** `compileSdk 37`, `targetSdk 37`, `minSdk 34` (Android 14)
- **Build tools:** AGP `9.1.1`, Gradle `9.3.1`, Java 17 bytecode, OpenCV Android AAR `4.12.0`, Android NDK `29.0.14206865` (native AV area-resampling kernel)
- **ABIs:** Defaults to `arm64-v8a`. For native x86 emulator runs, pass `"-Pvolleycut.abis=x86_64"` (or comma-separated ABIs; quote in PowerShell). Always compare benchmarks on the same ABI.

## Build and install

1. Prepare the pinned neural models per [`../models/distilled-large/README.md`](../models/distilled-large/README.md) (from a public checkout, use `scripts/prepare-android-neural-assets.py` to reconstruct Android graphs from the checked-in web graphs) and keep `VOLLEYCUT_NEURAL_ASSETS_DIR` set (~24.2 MB uncompressed for both models, verified against the manifest at build time).
2. Install Android 17 SDK Platform `37.0` and Build-Tools `37.0.0`.
3. Open `android/` in Android Studio or build from a terminal with `JAVA_HOME` and `ANDROID_HOME`:

```powershell
cd android
.\gradlew.bat --configuration-cache :app:testDebugUnitTest :app:assembleDebug
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

For repeated local JVM checks, run `./gradlew --configuration-cache :app:testDebugUnitTest`
(`.\gradlew.bat` on Windows). Leave the Gradle daemon enabled between runs.
Gradle can reuse the configured task graph and still checks the model inputs.
Use `:app:testDebugUnitTest --rerun` when you need fresh test execution.
The CI regression gate has its own fresh-run and cache settings.

- **Native YUV kernel (`libvolleycut_yuv`):** Built with `ndk-build` for the selected ABI. Averages clipped RGB pixels directly from decoder YUV planes (matching the Java reference—including fractional areas, crop/rotation, and round-to-even—without allocating a full-size RGB frame). `NativeYuvAreaInstrumentedTest` checks Java equivalence; `YuvAreaResamplerInstrumentedTest` checks OpenCV area resize. `VOLLEYCUT_BENCH_BUILD_DIR` redirects native staging and ProGuard outputs; on Windows, keep `TEMP`/`TMP` on a local executable drive if a network share blocks `ndk-build` launchers.
- **Release signing (manual, key owner only):** Build unsigned artifacts, then sign locally with `sign-release.sh` (uses `.android-keystores/volleycut-release.jks` under user profile/`$HOME`, alias `volleycut-release`, prompts interactively—never pass passwords on the CLI or commit keystores; use `--keystore`/`--alias` for a separate Play upload key; `sign-apk.ps1`/`sign-aab.ps1` also remain available):

```bash
cd android
bash ./sign-release.sh app/build/outputs/apk/release/app-release-unsigned.apk \
  --output app/build/outputs/apk/release/VolleySplice-v0.10.13-arm64-release-signed.apk
bash ./sign-release.sh app/build/outputs/bundle/release/app-release.aab \
  --output app/build/outputs/bundle/release/VolleySplice-v0.10.13-arm64-release-signed.aab
```

For GitHub Actions builds and Google Play uploads (which use a separate resettable upload key), see [`RELEASING.md`](RELEASING.md).

### HDR / SDR color handling and tests

- **Score export:** Keeps source transfer, primaries, and range—H.264 for SDR, HEVC Main10 for BT.2020 HLG/PQ (converting sRGB scoreboard artwork to BT.2020 at 203-nit white including the HLG OOTF). Fails explicitly if the device lacks HDR editing or if an encoder alters color tags. Rejects full-range HDR (pinned Media3 sampler requires limited range). iPhone Dolby Vision exports retain the HLG base space (Media3 doesn't regenerate DV dynamic metadata). SDR fades composite premultiplied Canvas colors once to avoid Media3 double-darkening.
- **HDR analysis:** Verified Dolby Vision 8.4 (profile 8, BT.2020 HLG) decodes its HEVC Main10 base layer (other DV profiles keep their original MIME type). HLG/PQ analysis requests decoder SDR tone mapping across fresh shared, cached independent neural, sync, and specialist decoders and verifies support and output transfer (failing on unsupported tone mapping). `opencv-v4-hdr-sdr-nearest-frame` invalidates older visual caches. Export still reads the original source directly.
- **Color & device instrumentation tests:**
  - Pass `softwareDecoder=true` on emulators with a broken host H.264 decoder (tests only).
  - `ExportColorSmokeInstrumentedTest` reads optional `sdr-export-input.mp4` / `hdr-export-input.mp4` from debug app cache (never bundled).
  - `RuntimeHdrDeviceInstrumentedTest` takes runtime args `hdrInput`, `sdrInput`, `sampleDurationMs` (default `60000`), and ledger `hdrSourceIndex`/`sdrSourceIndex` to compare fresh vs. cached predictions and scored/unscored exports, saving receipts to external app files.

## Native editor and export

After analysis completes, tap **Open native cut editor**. Unpadded inferred intervals stay immutable cores:

- Global before/after output padding and short-gap joining (`0–10 s`, default `3 s`), matching preview and export
- Game-window timeline and focused range timeline with draggable handles, exact seeking, `1x/2x/4x/8x` playback, and final-cut-only preview
- Keep/Remove review, single-model disagreement review, confidence review, `0.1 s` / `1 s` nudges, per-range reset, manual cuts, and ignored sections
- **Legacy cleanup:** Defaults to **Strong** (`aggressive` + `disable-initially`) when cleanup output exists; **Off / Light / Recommended / Strong** map to `none`, `conservative`, `balanced`, `aggressive`. Manual cuts and edited rallies stay protected; **Off** keeps saved decisions dormant; older `highlight-only` / `veto-region` settings remain readable for compatibility. Balanced and Maximum coverage neural models don't apply Legacy cleanup (Legacy projects without cleanup output show **Not added** + **Add automatic cleanup**).
- Score tracking (near/far/review serves, replays, manual serves, side switches, timeline markers, reversible edits)
- Atomic draft saves, **Resume native cut editor**, and validated source relinking preserving inference/caches/edits
- Edit-list JSON, schema v3 model-feedback export/import (no raw video), and exact-boundary MP4 export
- **Picker safety:** MP4, project, and chapter saves snapshot their payload to private files before opening the system picker (activity state holds only request IDs), so edits made during picking or activity recreation don't corrupt the export; cancelling deletes the pending file.
- **Media3 player & export service:** ExoPlayer plays video; Transformer encodes AVC/AAC MP4 inside a `mediaProcessing` foreground service using a direct seekable-FD muxer factory (no temp copy for normal local storage; cache-and-copy fallback for streaming providers). Failed/cancelled exports delete incomplete files and log a `VolleySpliceExport` JSON telemetry record. All UI/media libraries (Jetpack Compose, AndroidX, Media3, OpenCV) are Apache-2.0.

## Benchmarks

### Interactive benchmark

1. Tap **Choose video** (keep **Use full frame** off only for legacy canonical filename-profile tests; keep 1,000-frame limit on for quick perf checks or off for full videos).
2. Use **Reuse saved video + audio features** (or **Clear cache**) and tap **Run native analysis** (keeps screen awake, requests sustained-performance mode, shows live FPS, real-time ratio, elapsed/ETA, frames, heap; **Copy result JSON** copies raw timings and ranges).

### Automated ADB benchmark

```powershell
cd android
.\benchmark.bat -VideoName "1080p60.mp4" -FrameLimit 1000 -Runs 3

# Single-stage example (60s fresh batched audio over wireless ADB):
.\benchmark.ps1 -DeviceSerial "<device-ip>:<adb-port>" -VideoName "1080p60.mp4" `
  -Stages Audio -DurationSeconds 60 -CacheMode Bypass -AudioDecoderMode Batched -Runs 5
```

- `-Stages`: `All`, `Video`, `Audio`, `Inference`, `VideoAudio`, `VideoInference`, `AudioInference` (`-DurationSeconds 0` = full clip; inference-only stages fail if required feature caches are missing).
- `-AudioDecoderMode`: `Single`, `Batched`, or `Auto` (auto-batches on API 35+ when `FEATURE_MultipleFrames` is advertised).
- `-CacheMode`: `Use`, `Bypass`, or `Refresh`; `-SkipBuild`, `-SkipInstall`, `-SummaryOnly`; `-OperatingRate -1 -CodecPriority -1` disables the production 240 FPS best-effort codec hint.
- Each run writes `benchmarkStatus`, `benchmarkRunId`, and hierarchical `profileMilliseconds` (overlapping parent/child rows—don't sum them). Feature speed = `generatedFrames / 4 Hz / videoFeatureWallSeconds`. Compare native vs. WebCodecs using the same clip, ROI, model, charging state, warmup + 3+ runs, and record codec names (thermal throttling can switch codecs).

### Retained Pixel 10 Pro optimizations

- **240 FPS video operating rate:** Cut 5,000-frame 1080p60 median video time 29,102.5 ms -> 19,749.0 ms (-32.1%) with identical outputs.
- **Async decode-only output:** Cut further to 14,683.5 ms (-25.6%, -49.5% vs. baseline; 334 output frames for 5,000 decoded; warm 4K60 1,000-frame median 5,884 ms).
- **Precomputed YUV offsets & integer LUTs:** 14,683.5 ms -> 13,429.5 ms (-8.5%; 1,000-frame 3,026 -> 2,837 ms; 4K60 5,884 -> 5,797 ms). Batched compressed video input was rejected because it altered visual features.
- **Audio 4× real-time priority:** 60 s `recording-026` median 6,276 ms -> 5,277 ms (-15.9%; 8× regressed to 6,354 ms; 4× best-effort 5,877 ms).
- **Android 17 async multi-access-unit audio batching:** Full 885.1 s clip 160,381 ms (5.52×) -> 61,062 ms (14.50×, -61.9%, collapsing 41,489 submissions into 2,680 batches); 60 s median 6,213 ms -> 1,970 ms (-68.3%) with identical feature SHA-256. Remaining bottleneck is `MediaExtractor.advance()` (39.3 s of 61.1 s; codec queue 3.8 s, output release 1.4 s, reductions ~300 ms).
- **Checkpointing:** Visual rows checkpoint every 16 rows for restart-safe resume; completed runs compact into one file plus audio/context caches. (Note: historical 128-AU CFR skip saved 3.2% on 1080p60 / 2.1% on 4K60, now superseded by full actual-PTS planning below.)

## Parity status and key files

JVM `GoldenModelTest` reproduces all 42 canonical ranges from the frozen 3,474×104 Y9 fixture, plus model-hash and ensemble-contract tests. Known front-end differences vs. desktop/web:

- AV extraction averages clipped RGB pixels from decoder YUV planes (`opencv-v4-hdr-sdr-nearest-frame` invalidates older caches); nearest actual PTS with earlier ties replaces CFR extrapolation.
- Audio uses Android MediaCodec PCM + linear 16 kHz resampling (no `libswresample`), validated AAC-LC framing with sync fallback, and corrected startup noise quantiles ([audio fix](../docs/research/android-web-audio-fix.md), [root cause](../docs/research/android-audio-timeline-root-cause.md)).
- Native OpenCV SIMD/float reductions can introduce small numerical deltas. Historical single-model full-video comparison: [`FULL_INFERENCE_PARITY.md`](FULL_INFERENCE_PARITY.md).

Key source files (all under `app/src/main/java/com/volleycut/nativeanalysis/` unless noted):
- Extraction & cache: `NativeVideoDecoder.java`, `VisualFeatureExtractor.java`, `NativeAudioDecoder.java`, `AudioFeatureExtractor.java`, `NativeFeatureCache.java`
- Inference & editor: `ModelRunner.java`, `ProductionEnsemble.java`, `EditorActivity.kt`, `EditorModels.kt`, `EditorDraftStore.kt`, `EditorProjectStore.kt`
- Export & tests: `DirectUriMp4MuxerFactory.kt`, `ExportService.kt`, `app/src/test/.../EditorMathTest.kt`, `app/src/test/.../GoldenModelTest.java`

## Paired serving validation

- `NeuralServingContractTest` (JVM): encoder pairing, catalog tampering, 3-seed consensus, review reasons, ranks, sparse sampling, persistence, and cross-encoder cache rejection.
- `NeuralServingInstrumentedTest`: runs the shared ONNX raw-logit golden for both heads. Optional runtime args `servingSource`, `balancedFeedback`, and `coverageFeedback` add a 30-second fresh run per model plus full saved-anchor native replay (run golden-only once first to create the app's external dir; receipts save to `serving-validation/`).
  - `skipFresh=true` runs only saved-anchor checks; `servingEmbeddingCache` caches verified native embeddings (checks source, encoder, tensor hashes, and exact timestamps); `importFeedbackOnly=true` validates complete imports + head goldens without video analysis.
  - The Android serving manifest pins Android's original encoder graph hashes alongside the shared web head bytes, trained weights, and fingerprints. Imported model range IDs persist independently of score caches and feed both specialists during rescoring while preserving user edits and tombstones.
