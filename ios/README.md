# VolleySplice for iOS and iPadOS

Available for iPhone and iPad on [the App Store](https://apps.apple.com/us/app/volleysplice/id6812621538).

Native Swift/SwiftUI port of the Android app. `Sources/VolleyCore` holds portable DSP, model inference, project formats, scoring, and editor math. `App` holds SwiftUI views, AVFoundation, PhotoKit, and thin Objective-C++ bridges for OpenCV and ONNX Runtime. Android is the behavioral reference for analysis and editing.

The default rally-review workspace is documented in [Courtside Deck](COURTSIDE-DECK.md). The full Editor stays available via the **Editor** pill; all tabs share one draft and AVPlayer. Restoring original model ranges preserves their saved rally IDs and score edits (linked serve markers follow restored bounds and later edits, and removing a restored rally removes its linked serve from scoring).

## Testing phone layouts on iPad

In Debug builds, open **Settings > Developer testing**, enable **Test as iPhone**, and pick an **iPhone model**:

| Model | Portrait size (pt) |
| --- | --- |
| iPhone SE (3rd gen) | 375 × 667 |
| iPhone 13 / 14 (default) | 390 × 844 |
| iPhone 16 Pro | 402 × 874 |
| iPhone 16 Pro Max | 440 × 956 |

This renders a centered viewport with approximate safe areas and phone layout rules (rotate the iPad for landscape). The setting also appears in setup Settings, persists across launches, and preserves your active project, edits, tab, and player when toggled or switched. System modals, keyboards, alerts, and pickers still belong to iPadOS, and Release builds strip the toggle completely.

For repeatable UI checks, launch Debug with `--device-ui-fixture` to open the bundled 20-second synthetic test project (normal launches never create it, and existing user projects and queues stay untouched).

## Build

For signed App Store / TestFlight builds without a local Mac, use [the GitHub Actions release workflow](RELEASING.md).

- **Target:** iOS/iPadOS 17+, Swift 5 mode, Xcode 26.3 for local Mac builds (`xcode-27` / Xcode 27.2 for App Store releases).
- **Bundle ID:** `com.volleysplice.VolleySplice`.
- **Project generation:** `scripts/generate-project.py` generates `VolleySplice.xcodeproj`—edit the generator when adding targets, resources, or build settings.

On the configured Windows/macOS lab (`${VOLLEYCUT_IOS_SSH_HOST}` and `${VOLLEYCUT_IOS_LAB_ROOT}`):

```powershell
./ios/scripts/prepare-opencv.ps1
./ios/scripts/test-core.ps1
./ios/scripts/build-device.ps1 -Unsigned
./ios/scripts/build-device.ps1 -Install
```

- `scripts/prepare-source.py` uploads the source manifest to `${VOLLEYCUT_IOS_REMOTE_PROJECT_ROOT}` and stages legacy models from `android/app/src/main/assets`, neural bundles verified against `models/distilled-large/ios-manifest.json`, licenses, and test inputs into generated `Fixtures/` (never commit `Fixtures/`, recordings, signing files, or build output; checked-in synthetic inputs live under `Tests/Fixtures`—see [provenance](Tests/Fixtures/README.md)).
- Requires official static OpenCV 4.12.0 at `~/wslmac-dependencies/opencv-4.12.0/opencv2.framework` (`prepare-opencv.ps1` checks its download hash; keep upstream Apache-2.0 notices when distributing). Swift owns reductions, DSP, and models; OpenCV provides color conversion, flow, filtering, phase correlation, and morphology.
- Run builds, installs, and device tests serially. The Mac lab has no GPU acceleration, so test real-video analysis and export on the physical iPad. See [Testing](TESTING.md).

## Recording access and storage

- **Files & Camera Roll:** Files videos open in place via a local security-scoped bookmark; Camera Roll videos use PhotoKit's original `AVURLAsset` via its local identifier without copying movies into private storage (iCloud originals download on demand; non-destructive Photos edits aren't applied). If access expires, relink from Files or Camera Roll—fingerprint and duration checks protect edits from mismatched files (unfinished queue items also support relinking). New runs use full-frame ROI; saved projects keep their original ROI.
- **Folders & cleanup:** `Documents/` (exposed via Files sharing) holds local projects and small draft journals; `Library/Caches/` holds feature checkpoints. **Manage storage** (in setup Settings and editor More) tracks projects, legacy recording copies, exports, caches, temp files, and `Documents/.Trash` while protecting active projects and queue items and never deleting external Files/Photos originals. Deleting a project removes only its local project and journal.

## Analysis, models, and project formats

New analyses default to **Maximum coverage · BETA**, with **Balanced · BETA** and **Legacy model** selectable (each neural option carries its own encoder, TCN, normalizer, and decoder; older projects default to Legacy). Changing models from More -> setup saves a separate project without overwriting prior edits.

- **Pipeline:** All modes extract 4 Hz AV features for exchange and score specialists. Neural modes add 2 Hz image embeddings and four temporal heads, using legacy heads for serve-gate and side-switch evidence (every neural rally is a serving candidate). **Balanced** and **Maximum coverage** run their paired centered serving heads (13-frame windows + 249 features, requiring all three seeds to agree; serve-gate recovery reasons still require review). **Legacy** keeps fixed-flight v3. Deferred scoring generates sparse matching samples; fresh runs reuse embeddings when they cover full serve windows; enabling score prep verifies serving-model fingerprints and preserves manual edits/tombstones on refresh.
- **CPU execution:** Neural ONNX graphs run in FP32 on CPU (hardware acceleration and physical-device speed/accuracy are not yet qualified; see [Neural parity](NEURAL-PARITY.md)).
- **Background queue:** A durable serial queue runs analysis, deferred scoring, and export while another project stays editable (inputs/export snapshots freeze at queue time; completed scoring merges into live edits; removing active work drains its worker before releasing the queue slot; interrupted jobs mark for manual resume). On iOS 26+, analysis requests continued background processing; older OS versions and video exports require the foreground.
- **Formats:** Local projects use `volleycut-ios-project`; cross-platform export/import uses `volleycut-model-feedback` schema v3 (including neural model ID and 4 score traces, never embeddings, video bytes, or local bookmarks). See [Project interoperability](PROJECT-INTEROPERABILITY.md) for known round-trip limits.

## Editor layout

- **Orientations & breakpoints:** iPad supports both landscape orientations (`App/Info.plist`). iPhone portrait stacks vertically; iPhone landscape uses three panes at `>= 640 × 300 pt` (normal wide breakpoint `840 × 360 pt`). Unfolded foldable phones (e.g. iPhone Duo's `951 × 669` / `669 × 951 pt` inner display) automatically use the iPad layout at 100% scale while the folded outer screen keeps iPhone layout and scaling.
- **UI scaling:** Shared across setup and editor from `60%` to `125%` in `5%` steps (`Default` = `75%` on landscape iPhones, `100%` elsewhere), preserving Dynamic Type and leaving native system pickers at system size.
- **Phone vs. iPad:** Phone landscape fits the player around transport, timeline, and legend (draggable up to `1,200 pt`; long-press handle -> **Fit video and timeline** to reset; phone preferences stay separate from iPad/portrait, and right sidebar width reclaims notch space safely). Phones show compact controls and a 4-row marker list; iPad keeps detailed headings. Display preferences never affect features or export dimensions.

## Video export

- **Destinations:** Choose **Camera Roll** or **Files** before queueing. Files writes directly to the chosen folder; Camera Roll encodes to a private file and imports with `shouldMoveFile = true` (delivery receipts guard against duplicates on crashes, and failed imports stay saved for recovery). Source videos are never modified.
- **Format & chapters:** Upright H.264/AAC MP4 for SDR, 10-bit HEVC/AAC MP4 for HDR, with embedded chapters and a UTF-8 YouTube chapter sidecar (chapter writing preserves media packets and byte offsets without re-applying fast-start).
- **Color & score overlay:** The CPU compositor leaves pixels outside the scoreboard (and shared 2×2 chroma blocks) untouched and never converts full NV12/P010 frames through RGB. Supports tagged SDR (Rec.709/601, BT.2020, P3-D65) and BT.2020 HLG/PQ HDR across right-angle rotations and mirrors (sRGB artwork converted to source gamut/transfer, linear-light alpha/fades, 203-nit white and 1000-nit HLG reference). Rejects full-range inputs; untagged SDR exports without scores via AVFoundation defaults; editing pixels drops original Dolby Vision dynamic metadata while keeping HLG/PQ color. See [HDR export validation](../docs/hdr-score-export.md) and [Testing](TESTING.md).

## Analysis references

- [Same-source Android/iPad comparison](PARITY.md) — frozen diagnostic results, padding sweep, and audio gap
- [Reference serve-marker comparison](REFERENCE-SERVE-PARITY.md) — raw rally anchors vs. edited markers, analysis-window effects, padding, and joining
