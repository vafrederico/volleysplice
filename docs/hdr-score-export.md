# Score export with source color preserved

VolleySplice keeps the source video's transfer function, color primaries, and range when burning the scoreboard into an export:

- **HDR exports:** 10-bit HEVC. Scoreboard artwork starts in sRGB and converts to the video's HDR color space at **203-nit** reference white before compositing.
- **SDR exports:** 8-bit H.264. Android keeps its electrical RGB blend with corrected premultiplied alpha.
- **Fail closed:** If no suitable HDR encoder is available, report an error instead of silently downgrading to SDR.

Native exporters live in [`ExportService.kt`](../android/app/src/main/java/com/volleycut/nativeanalysis/ExportService.kt) and [`VideoExporter.swift`](../ios/App/VideoExporter.swift) (the reported iPhone error came from the native iOS exporter's old SDR-only guard; the web editor rejects iOS in [`App.tsx`](../prod/src/App.tsx)).

## Analysis vs. export

- **Android analysis:** Reads the HEVC base layer for verified Dolby Vision 8.4 (profile 8, BT.2020 HLG) rather than requiring a Dolby Vision decoder (other Dolby Vision profiles are not reinterpreted). Async, sync, specialist, and independent neural decoders request SDR tone mapping for HLG/PQ and verify both decoder support and the decoded SDR transfer before extracting 8-bit YUV features; unsupported tone mapping fails explicitly, and the visual cache version bumped so older HDR caches aren't reused.
- **Separate export read:** Export reads the original video directly, so analysis tone mapping doesn't affect export color or bit depth. iOS analysis conversion is unchanged.
- **Format constraints:**
  - Preserving the HLG base layer of an iPhone Dolby Vision file does not preserve Dolby Vision dynamic metadata (though no-score transmuxing can keep it).
  - Both iOS and Android require **limited-range** input for HDR and explicitly reject full-range HDR (Android's pinned Media3 HDR shader assumes a video-range luma offset).
  - Private Dolby Vision test footage is supplied at runtime outside Git/APKs. HDR model accuracy stays a separate check.

## Generating reproducible fixtures

[`prepare-hdr-export-fixtures.py`](../scripts/prepare-hdr-export-fixtures.py) builds SDR, HLG, and PQ fixtures from tagged limited-range BT.709 inputs resolved via `VOLLEYCUT_PRIVATE_LEDGER` (never overwriting sources or existing outputs):

```sh
python scripts/prepare-hdr-export-fixtures.py \
  --source-index hdr-export-source-01-windows \
  --output-index hdr-export-artifacts-01-windows \
  --profile hlg --start 60 --duration 6 --encoder libx265 --name source-hlg
```

- Omit `--start` and `--duration` for the full clip. Use `--profile pq` or `--profile sdr` for the other profiles, or `--conversion libplacebo --encoder hevc_nvenc` for GPU encoding where supported.
- Both HDR recipes map SDR white to 203 nits (without inventing new highlight detail) and write a receipt with SHA-256, color metadata, and ledger indexes.
- Prepared set: 6-second SDR/HLG/PQ samples plus a full-length HLG copy (1920×1080, 60 fps, 66,349 frames, 1,105.816 s, HEVC Main10 limited-range BT.2020 HLG; 203-nit white within 2 10-bit code values of target).

## Validation results and remaining checks

- **Physical Pixel 10 Pro:** 1-minute SDR and original Dolby Vision 8.4 clips passed analysis (fresh shared, cached independent, sync, and specialists) and exported with scores on/off. Scored HDR exported in ~15 s as HEVC Main10 limited-range BT.2020 HLG (no-score transmux preserved Dolby Vision); SDR stayed 8-bit H.264/Rec.709. First-frame white measured 725 in 10-bit luma (target ~721) for HDR and 237 (target 235) for SDR; 9 score GPU/pixel/rotation checks and 220 JVM decoder tests passed.
- **Android JVM & emulator:** 217 JVM tests, 11 emulator tests, a PQ smoke check, and 3 full-range HDR preflight policy tests passed (covering SDR pixels/rotation, HLG/PQ float GPU pixels, opaque colors, fades, untouched background pixels, and the unsupported-encoder error—the emulator lacks an HDR hardware encoder and uses a test-only software decoder override). See [`android/README.md`](../android/README.md).
- **iOS (CPU-only lab, [`ios/TESTING.md`](../ios/TESTING.md)):** 165 portable tests passed, CoreVideo buffer checks passed for SDR/HLG/PQ, and all six 3-frame 64×48 AVFoundation exports passed with scores on/off (verifying 10-bit HEVC tags and decoded pixels; plain HLG only because Dolby Vision metadata writing failed in the lab). Unsigned ARM64 build-for-testing compiled cleanly (hosted/UI tests not run; real iOS Dolby Vision untested).
- **Before release:** Test short and long clips on real Android and iOS devices across SDR, HLG, PQ, and original iPhone Dolby Vision with scores on/off, rotation, partial fades, and a calibrated HDR display—verifying color tags, HEVC bit depth, audio, cut timing, chapters, and side-by-side comparison against the HDR-to-SDR worktree using identical source and score state.
