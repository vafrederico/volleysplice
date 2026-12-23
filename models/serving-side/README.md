# Serving-side models

The serving-side specialist estimates which end of the court served at a
candidate rally start. Near and far are relative to the camera. An independent
serve gate can still reject a candidate or require review.

## Player and ball model

[`serving-side-joint-v1`](joint-v1/manifest.json) is the default for new
Android, web and iOS scoring runs on compatible full-frame, unrotated 16:9 video with any
rally model. The minimum dimensions are 224×126. It uses the same 2 Hz player detector as team-switch analysis
and a 10 Hz ball detector near rally starts. Disabling team-switch analysis
does not disable the player inputs to this model.

| Artifact | Runtime use |
| --- | --- |
| [Player detector](../../android/app/src/main/assets/player-appearance-fp32.onnx) | Shared detector for anonymous formation features |
| [Ball detector](joint-v1/ball.onnx) | Three consecutive frames to 12 candidate ball locations |
| [Primary head](joint-v1/primary.bin) | Player features with ball observations from −0.5 to +1.5 seconds |
| [Shifted head](joint-v1/shift-primary-late.bin) | Same player features with ball observations from 0 to +2 seconds and phases 0.5 seconds later |

Each binary contains big-endian float64 values in order, one intercept
followed by 758 means, 758 scales and 758 coefficients. The manifest pins
the file sizes, SHA-256 digests, sampling, column order, confidence cutoffs
and decision policy. Its own SHA-256 uses LF line endings. Always compute
both heads' ranks over the entire recording's candidate set. Only consult
the shifted decision when the primary head defers.

See [input construction](../../FEATURE_PIPELINE.md#player-and-ball-serving-features),
[decision logic](../../MODEL_ARCHITECTURE.md#player-and-ball-serving-side-model),
[training and selection](../../MODELS.md#joint-player-and-ball-serving-side-model),
[evaluation](../../docs/research/serving-side-joint-windows-2026-12-22.md)
and [Android processing time](../../docs/research/serving-side-android-timing-2026-12-21.md).

### Reproduce and verify

Follow the [window study](../../docs/research/serving-side-joint-windows-2026-12-22.md)
with authorized private inputs. Set `OUTPUT` to the resulting directory
containing the selected refits. Verify the checked-in package with

```sh
python scripts/export-serving-side-joint.py --results "$OUTPUT" --check
```

To regenerate the package, omit `--check`. Use `--output "$TARGET"` for a
separate staging directory. The [exporter](../../scripts/export-serving-side-joint.py)
uses the checked-in ball graph by default. To supply the registered source
graph explicitly, add `--ball "$GRAPHS/ball-3.onnx"`. Keep training inputs,
per-recording features and decision files outside Git.

## Encoder-paired and fixed-flight models

The [Android](android-manifest.json) and [web](web-manifest.json) manifests
describe centered temporal heads for Maximum coverage and Balanced.
All three platforms retain fallback models and pair each head with its own rally
encoder. Legacy uses fixed-flight v3 on those paths. The
[export validation](export-validation.json) covers the centered heads.
These models retain their original 237-column feature contract and their
own fingerprints. Existing project results retain the model that produced them.
The [web runtime](../../prod/src/lib/on-device/tracking-inference.ts) and [iOS runtime](../../ios/App/JointScoreRuntime.swift) use the same learned weights as Android. iOS also packages a [derived ball graph](../../ios/Models/ball-head.onnx) that accepts six planes from native preprocessing. See [iOS verification](../../ios/TESTING.md#player-and-ball-scoring). See [platform measurements](../../docs/research/serving-side-platform-timing-2026-12-22.md).
