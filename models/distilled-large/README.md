# Distilled Large production bundles

New projects default to **Maximum coverage · BETA** (Distilled MobileNetV3-Large + TCN, highest recall). Two other options are available:

- **Balanced · BETA** — highest-F1 neural model, separately frozen.
- **Legacy model** — the older two-model audiovisual ensemble.

Each analysis runs only the selected rally model. Switching models swaps the image encoder, temporal head, 112-column scalar normalizer, and decoder together. The apps never retrain or search for thresholds at runtime.

All three apps first try the [two-window player and ball model](../serving-side/README.md) for new scoring on compatible video. If it cannot run, **Maximum coverage** and **Balanced** fall back to the centered ensemble paired with their own rally encoder. **Legacy model** falls back to fixed-flight v3. A joint review remains a review. Each centered ensemble is a 633,333-byte ONNX graph with three temporal heads and a frozen 98%-target agreement policy. See the [serving model registry](../../MODELS.md#encoder-paired-serving-side-models-in-web-android-and-ios) for the encoder pairings and limitations. Payload totals below cover rally bundles only.

| Option | Model ID | Selection draw / TCN epoch | Decoder (smoothing / entry / min length / boundary refine) |
| --- | --- | --- | --- |
| Highest F1 (`Balanced · BETA`) | `distilled-large-f1-v1` | 20260918 / 60 | 1 s / 0.9 / 0.25 s / disabled |
| Highest recall (`Maximum coverage · BETA`, default) | `distilled-large-recall-v1` | 3407 / 15 | 0.5 s / 0.2 / 1 s / enabled |

Both variants come from the target-99% calibration study, which is a training target rather than a guarantee of 99% recall on new videos. Full training and selection details live in [MODELS.md](../../MODELS.md) and [the Distilled Mobile Large study](../../docs/research/distilled-mobile-large-results.md). Packaging these models into the apps does not fit new weights or re-select thresholds on evaluation videos.

## Payload sizes and platform formats

The checked-in [Android manifest](android-manifest.json), [web manifest](web-manifest.json), and [iOS manifest](ios-manifest.json) pin the SHA-256 hash and byte size of every runtime asset.

- **Bundle size:** Both rally models together are about 24.2 MB uncompressed (excluding ONNX Runtime).
  - **Web:** Downloads only the selected model (~12.1 MB) plus ONNX Runtime. Image embedding caches are scoped to the selected model, source video, crop, and game window.
  - **Android & iOS:** Bundle both models for offline use. Android also copies a verified bundle into app-private storage for file-backed inference, so using both models can take another ~24.2 MB of local storage. Temporary video embeddings are deleted after each run.
- **Graph & precision differences:**
  - **Web:** Replaces the original encoder's `Einsum` regional pool with a portable `Reshape`/`Transpose`/`MatMul` sequence using the exact same trained weights. Temporal heads run in FP32; cached embeddings use FP16 rounding.
  - **Android:** Keeps the original `Einsum` ONNX graph, FP32 temporal heads, and FP32 embeddings.
  - **iOS:** Reuses the portable web graph bytes with FP32 image tokens, pinned in `ios-manifest.json`, running on CPU via ONNX Runtime 1.24.2 (Core ML, GPU, and Neural Engine need separate physical-device validation). The iOS source-preparation script verifies and stages the public graphs and licenses without needing a private asset directory; see [the iOS neural parity doc](../../ios/NEURAL-PARITY.md).
- Neither DINO nor the training projection head ships in any app. Because web (FP16) and native (FP32) caches differ by design, their embedding caches are not interchangeable.

## Prepare build inputs

### Web

The web rally models are checked in under [`prod/public/runtime/rally-models`](../../prod/public/runtime/rally-models), so `npm ci && npm run build` in `prod/` needs no private assets directory. The build verifies every file against `web-manifest.json`, copies them to `dist/`, and bundles the pinned ONNX Runtime and license notices. No private ledger, raw video, embeddings, or research receipts are included.

### Android

Android bundles are generated outside Git:

1. Configure the private ledger environment (see [private research references](../../docs/research/private-research-ledger.md)) and set `VOLLEYCUT_NEURAL_ASSETS_DIR` to an external output directory. The source resolves through `private-reference-0223` (or set `VOLLEYCUT_DEVICE_ARTIFACT_ROOT` when the host path differs, while keeping the ledger entry).
2. Run:

```sh
python scripts/prepare-production-neural-assets.py
```

To build Android from a public checkout (including GitHub Actions) without private assets, reconstruct the exact pinned Android graphs from the checked-in web graphs using `onnx==1.23.0`:

```sh
python scripts/prepare-android-neural-assets.py --output /external/model-bundle
export VOLLEYCUT_NEURAL_ASSETS_DIR=/external/model-bundle
```

This converts the web `Reshape`/`Transpose`/`MatMul` pooling back to the original Android `Einsum` op and verifies every input and output against both manifests. If any Android SHA-256 does not match, the script fails.

For repeated local preparation, add `--reuse` with the same output directory.
The script still checks every web input. It reuses only Android encoders whose
size and digest match the pinned manifest and reconstructs missing or damaged
encoders. Omit the flag to exercise the conversion itself.

Keep `VOLLEYCUT_NEURAL_ASSETS_DIR` set for Android builds. Its generated directory layout is:

```text
android/rally-models/manifest.json
android/rally-models/{recall,f1}/{encoder.onnx,temporal.onnx,pipeline.json}
web/rally-models/manifest.json
web/rally-models/{recall,f1}/{encoder.onnx,temporal.onnx,pipeline.json}
```

The preparation scripts validate the frozen selection, strip research-only config fields, and check every output file against the public manifests. Builds fail if a bundle is missing, incomplete, or mismatched—they never silently ship the legacy ensemble under a neural model name. Private ledgers, labels, raw media, and research receipts are never packaged into the apps.

## Updating models and reusing caches

- Shipping a new model requires a new model ID, updated manifests, and fresh qualification. Swapping a graph file while keeping an old model or cache ID is unsupported.
- AV feature caches can be reused for the same file only when the ROI, game window, audio contract, and AV sampling contract match.
- Recall and F1 image embeddings cannot be shared because their distilled encoders have different weights.
