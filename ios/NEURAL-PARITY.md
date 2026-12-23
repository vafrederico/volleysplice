# iOS neural pipeline contract

iOS offers the same three rally models as web and Android: **Maximum coverage · BETA** (default), **Balanced · BETA**, and **Legacy model**. Both neural bundles are the already-frozen distilled MobileNetV3-Large + TCN models (no on-device training or retuning).

## Runtime, caching, and progress

- Each bundle pairs its own encoder, temporal head, scalar normalizer, and decoder, pinned by size and SHA-256 in [`models/distilled-large/ios-manifest.json`](../models/distilled-large/ios-manifest.json). Switching models runs only the selected bundle, reusing compatible AV base features without ever sharing image embeddings across variants.
- Inference runs FP32 ONNX Runtime on CPU (GPU, Core ML, and Neural Engine are off and unqualified). Mac Simulator checks validate logic and short clips only; full-video speed, thermals, and device parity require physical iPhone/iPad runs.
- New runs use full-frame ROI (saved projects keep their original ROI). Progress tracks source prep, video scan, audio features, encoder embeddings, rally inference, and score specialists separately. Every neural rally becomes a serving-side candidate. The [player and ball model](TESTING.md#player-and-ball-scoring) and optional player appearance switches share 2 Hz player detections. Legacy serve/dead heads supply serve gates and fallback evidence without altering the neural rally list.

## Projects and schema v3 interchange

- The chosen model locks in at queue time and survives interruptions; older jobs default to Legacy. **More > Change model or analyze again** creates a new project so prior edits stay intact.
- `volleycut-model-feedback` v3 exports include: model ID/label/selection/analysis ID, immutable rallies, serving-side results, score edits, base AV features, auxiliary legacy trace provenance (clearly marked as score support), and `initialInference.neuralScores` (timestamps + row-major float32 `[rows, 4]` in `live`, `serve`, `end`, `keep` order). Embeddings and source video are never included.
- Imports validate model ID, head order, shape, finite values, increasing timestamps, and window bounds. Older exports without `neuralScores` still keep their model ID and rally ranges; recipients must reconnect the source video.
- Covered by `ProcessingJobTests`, `ProjectContractTests`, `AnalysisProgressTests`, `EditorProjectBindingTests`, and [the iOS neural validation report](../docs/research/ios-neural-port-validation.md). (Historical [interoperability](PROJECT-INTEROPERABILITY.md) and [Android/iPad](PARITY.md) audits remain frozen snapshots.)

## Release packaging

Only the two pinned model bundles and required notices may ship in Release (no DINOv2 ViT-S/14 teacher weights, training projector, or test fixtures; see [third-party notices](../THIRD_PARTY_NOTICES.md)). The archive/IPA audit verifies every graph/config hash and size, manifests, licenses, privacy declarations, and `MinimumOSVersion` across all Mach-O slices after the Xcode packaging phase fixes the ONNX Runtime stub metadata ([release guide](RELEASING.md)).
