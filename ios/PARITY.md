# Same-source Android vs. iPad diagnostic (2026-09-11)

Frozen implementation diagnostic comparing a recovered Android cache and a full iPad run on the **exact same source bytes, game window, and ROI**. All 4,424 timestamps match, both legacy ensembles emit 59 ranges (55 identical, 4 differing by one 0.25 s tick), and unpadded time IoU is **0.997523**. Audio features account for all observed interval differences.

Note: `indoor-source-05` (`source-group-008`) is historically protected test footage—this is strictly an implementation diagnostic, not model or threshold selection. Target product padding stays **2 s before/after**; the other padding cases are sensitivity checks.

## Provenance

- **Source:** `indoor-source-05` (`source-group-008`), 3840×2160, rotation 0°, audio present, 1,105.817 s, ROI `(0.03, 0.12, 0.94, 0.86)` (private mappings in ledger `private-reference-0224`; separate 720p30 cache excluded).
- **Android cache:** 66,349 source frames (under 1M cap), 4,424 rows, decoder `c2.android.avc.decoder`, copied via binary `adb exec-out run-as` and replayed offline with compiled Android JVM code—all **2,300,480** reconstructed contextual Float32 values matched bit-for-bit. (Android decoded PTS weren't stored; only requested timestamps compare.)
- **iPad cache:** Same source, decoded PTS equal to requested timestamps. Cold timings: video 111.969 s, audio 9.007 s, context 0.949 s, inference 0.016 s (single device run, not a direct hardware comparison with emulator/historical runs).
- **Models (`overlap-union-disagreement-v1`):** `model-1ca43e38eefc` (SHA-256 `d2c2c11e8fed8b6c6ad77d244b613e81d5bab101939a8f57be5166b45ebca78f`) and `model-9c92b8e9333f` (SHA-256 `d8cc42f70bc10576a5e03251b05981ceeee1a61a15c61cc5dfb68dd631e6f90d`).
- **Artifacts:** `${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/android-reference/` (`provenance.json`, cache binaries, `CacheInference.java`, `compare_cached.py`, `android-ipad-native-comparison.json`, `same-source-padding-report.json`, `audio-attribution.json`, `AudioAttribution.java`, `android-analysis.json`). Replay instructions: [`scripts/android-reference/README.md`](scripts/android-reference/README.md).

## Feature, probability, and interval comparison

| Feature group | Values | Exact matches | Mean abs error | Max abs error |
| --- | ---: | ---: | ---: | ---: |
| Visual (73 cols) | 322,952 | 224,088 | `6.84e-9` | `0.000350446` |
| Temporal (4 cols) | 17,696 | 11,989 | `2.53e-9` | `0.000005915` |
| Audio (27 cols) | 119,448 | 12,353 | `0.016447` | `4.500000` |
| Contextual (520 cols) | 2,300,480 | 1,738,524 | `0.001800` | `0.842754` |

- Mean abs rally/serve/dead probability errors: `0.004305 / 0.001746 / 0.001992` (all-labels) and `0.004469 / 0.003687 / 0.001746` (previous prod); max single error `0.175033` (all-labels serve).
- **Audio isolation proof (`AudioAttribution.java`):** Running Android JVM inference on iPad's contextual matrix reproduced all **26,544 probabilities bit-for-bit** and every interval. Swapping in iPad's 27 audio columns reproduced every iPad interval; swapping in Android's audio reproduced every Android interval. Every boundary difference comes from audio inputs, not visual extraction or inference math.

| Output | Android / iPad ranges | Identical bounds | Unpadded IoU | Sym diff (s) |
| --- | ---: | ---: | ---: | ---: |
| Ensemble | 59 / 59 | 55 | `0.997523` | `1.250` |
| Previous prod | 59 / 59 | 56 | `0.993522` | `2.750` |
| All-labels v2 | 54 / 53 | 47 | `0.993045` | `3.000` |

Four ensemble boundary differences (Android vs. iPad, seconds): `111.375–116.375` vs. `111.625–116.375`; `257.875–261.125` vs. `258.125–261.125`; `655.375–662.375` vs. `655.625–662.375`; `1006.500–1010.000` vs. `1006.750–1010.250`. All-labels also splits `455.875–464.625` + `466.375–476.625` on Android where iPad merges `455.875–476.625`.

## Padding sweep against reviewed gold

Evaluated against the reviewed `indoor-source-05` gold (39 rallies, 322.419 s core, 0 ignored intervals, proxy duration 1,105.800 s, gaps `< 3 s` joined, unreviewed model outputs before suppression):

| Output | Runtime | Pad (s) | `P_pad` | `R_core` | `F1_padP_coreR` | Model (s) | Human (s) | Diff (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ensemble | Android | 0 | `0.605129` | `0.962115` | `0.742964` | 512.625 | 322.419 | +190.206 |
| Ensemble | Android | 1 | `0.614093` | `0.994417` | `0.759292` | 633.000 | 400.419 | +232.581 |
| Ensemble | Android | **2 (target)** | `0.628570` | `0.998983` | `0.771625` | 745.375 | 478.419 | +266.956 |
| Ensemble | Android | 3 | `0.654784` | `1.000000` | `0.791383` | 836.375 | 556.419 | +279.956 |
| Ensemble | iPad | 0 | `0.605719` | `0.962115` | `0.743410` | 512.125 | 322.419 | +189.706 |
| Ensemble | iPad | 1 | `0.617262` | `0.994417` | `0.761710` | 629.750 | 400.419 | +229.331 |
| Ensemble | iPad | **2 (target)** | `0.628780` | `0.998983` | `0.771784` | 745.125 | 478.419 | +266.706 |
| Ensemble | iPad | 3 | `0.654784` | `1.000000` | `0.791383` | 836.375 | 556.419 | +279.956 |
| Previous | Android | 0 | `0.700983` | `0.933248` | `0.800610` | 429.250 | 322.419 | +106.831 |
| Previous | Android | 1 | `0.681586` | `0.987315` | `0.806447` | 557.250 | 400.419 | +156.831 |
| Previous | Android | 2 | `0.689766` | `0.998753` | `0.815988` | 667.000 | 478.419 | +188.581 |
| Previous | Android | 3 | `0.715286` | `1.000000` | `0.834014` | 752.250 | 556.419 | +195.831 |
| Previous | iPad | 0 | `0.701298` | `0.933667` | `0.800970` | 429.250 | 322.419 | +106.831 |
| Previous | iPad | 1 | `0.681829` | `0.987315` | `0.806617` | 557.250 | 400.419 | +156.831 |
| Previous | iPad | 2 | `0.689710` | `0.998753` | `0.815949` | 667.250 | 478.419 | +188.831 |
| Previous | iPad | 3 | `0.715228` | `1.000000` | `0.833974` | 752.500 | 556.419 | +196.081 |
| All-labels | Android | 0 | `0.659459` | `0.895862` | `0.759694` | 438.000 | 322.419 | +115.581 |
| All-labels | Android | 1 | `0.681073` | `0.950285` | `0.793466` | 538.625 | 400.419 | +138.206 |
| All-labels | Android | 2 | `0.698808` | `0.969292` | `0.812120` | 639.250 | 478.419 | +160.831 |
| All-labels | Android | 3 | `0.720220` | `0.981149` | `0.830676` | 740.375 | 556.419 | +183.956 |
| All-labels | iPad | 0 | `0.660071` | `0.896182` | `0.760215` | 437.750 | 322.419 | +115.331 |
| All-labels | iPad | 1 | `0.681581` | `0.951061` | `0.794081` | 538.375 | 400.419 | +137.956 |
| All-labels | iPad | 2 | `0.699243` | `0.970067` | `0.812686` | 639.000 | 478.419 | +160.581 |
| All-labels | iPad | 3 | `0.720359` | `0.981924` | `0.831046` | 740.375 | 556.419 | +183.956 |

At 2 s padding, Android and iPad ensemble durations differ by `0.250 s`; at 1 s padding the difference jumps to `3.250 s` because a single 0.25 s tick crosses the `< 3 s` join threshold.

Unpadded event guardrails (IoU `>= 0.5`, max-cardinality chronological matching):

| Output | Runtime | Matched / 39 | Event F1 | Median `|Δstart|` / `|Δend|` (s) |
| --- | --- | ---: | ---: | ---: |
| Ensemble | Android / iPad | 23 / 23 | `0.469388` / `0.469388` | `0.432 / 0.951` (both) |
| Previous | Android / iPad | 32 / 32 | `0.653061` / `0.653061` | `0.534 / 0.528` vs `0.447 / 0.557` |
| All-labels | Android / iPad | 21 / 22 | `0.451613` / `0.478261` | `0.459 / 0.972` vs `0.470 / 1.022` |

## Audio diagnosis and next check

Both DSP pipelines match on timestamp rounding, priming trim, gap/overlap handling, 16 kHz resampling, 800-sample FFTs, and `±0.125 s` pooling. Median iPad/Android RMS ratio is `0.999915` (no global gain bug); largest channel deltas are peak-to-RMS, seconds-since-transient, and high-band SNR/flux—likely from AAC decoder differences (Android signed 16-bit PCM vs. iOS Float32) and fine buffer timing. Next step is capturing a short shared raw-PCM fixture with buffer PTS/rate/channels/encoding and running both DSPs on it.

`compare-device.py` matches the canonical repo evaluators within `1e-9`. Separate checks for orientations, score specialists, interop, rotated pixels, and export colors live in [Testing](TESTING.md). (The older [Android/browser report](../android/FULL_INFERENCE_PARITY.md) compared one model against a 960×540 web proxy and is unrelated to this cache run.)
