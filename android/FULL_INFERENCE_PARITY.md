# Historical single-model native A/V inference validation

**Date:** 2026-08-14

Historical parity check for the previous-production model (`model-9c92b8e9333f`) and native feature/cache pipeline, predating the two-model ensemble and neural models. This checks implementation parity of one frozen model—not model selection.

## Setup

- **Source:** `indoor-source-05` (`source-group-008`, 1,105.817 s, 4,424 rows at 4 Hz; original media mapping kept in the external private ledger)
- **Model & ROI:** `model-9c92b8e9333f`, ROI `(0.03, 0.12, 0.94, 0.86)`
- **Primary web ref:** `model-browser-on-device-libswresample-wasm-9c92b8e9333f--indoor-source-05`
- **Secondary web ref:** `model-browser-on-device-9c92b8e9333f--indoor-source-05`

Small differences are expected because Android uses linear 16 kHz audio resampling (not `libswresample`), native YUV conversion, and native OpenCV reductions.

## Resume & cache timings

The first run was intentionally interrupted at 18 s (208 visual rows saved across 13 atomic chunks). Resuming reported `resumedVisualRows = 208`, completed all 4,424 rows + full audio, and emitted 59 ranges cleanly (note: resuming still feeds video through MediaCodec from the start for codec state, skipping OpenCV on cached rows):

| Metric | Result |
| --- | ---: |
| Resumed completion pass (excl. 18 s prefix) | 481.465 s (2.297× real time) |
| Video / Audio / Context / Inference | 359.937 s / 121.230 s / 0.147 s / 0.107 s |
| Thermal status (start / end) | 0 / 0 |
| Feature cache size | 11,007,398 bytes |
| Warm full rerun | 0.980 s (video 0.010 s, audio 0.001 s, context 0.016 s) |

The warm rerun reproduced all 59 ranges from cache; the 1,000-frame cold/warm check matched range `4.375-9.125` (confidence `0.8420774341`) identically.

## Unpadded range parity

| Metric | vs. Web `libswresample` WASM | vs. Web default audio |
| --- | ---: | ---: |
| Native / web range count | 59 / 55 | 59 / 56 |
| Native / web total duration | 423.000 / 404.800 s | 423.000 / 418.217 s |
| Intersection / Union / Sym diff | 382.000 / 445.800 / 63.800 s | 386.000 / 455.217 / 69.217 s |
| Time precision / recall / F1 / IoU | 0.9031 / 0.9437 / 0.9229 / 0.8569 | 0.9125 / 0.9230 / 0.9177 / 0.8479 |
| Overlapping ranges (native / web) | 55/59 / 54/55 | 55/59 / 53/56 |

- Greedy 1:1 matching against `libswresample` WASM gave 54 overlapping pairs (50 at IoU >= 0.5), median `|Δstart|` / `|Δend|` of `0.250 s` / `0.275 s`, and median pair IoU `0.8518`.
- **Native-only ranges:** `179.750-182.250`, `723.875-728.875`, `791.500-794.000`, `849.625-853.125`.
- **Web-only range:** `700.983-703.483`.
- **Largest structural split:** Web's `146.117-174.350` split on Android into `146.375-160.375` and `162.375-174.375` (a 2 s gap).

## Takeaway

Android runs the full AV model reliably (`0.9229` time F1 and `0.9437` time recall against the primary `libswresample` WASM reference), though not range-identically. Follow-up parity work should compare base feature matrices channel by channel (starting with audio resampling and YUV visual features); warm reruns take `< 1 s` from cache.
