# VolleySplice model registry

This registry tracks every model trained for VolleySplice: what inputs it takes, which recordings fitted its weights, which recordings were held for selection or evaluation, what predecessor it compared against, what changed, and whether it shipped.

- Feature formulas and profiles: [`FEATURE_PIPELINE.md`](FEATURE_PIPELINE.md)
- Inference topology, decoders, and ensemble rules: [`MODEL_ARCHITECTURE.md`](MODEL_ARCHITECTURE.md)
- Optional web analysis after review: [Match Insights models](#match-insights-models)

Entries were reconstructed from checked-in bundles, private artifacts, manifests, and research reports. Fields marked "not recorded" are genuinely unknown—never infer lineage from a version number.

## Registry rules

Every durable trained artifact and every report-only training study needs an entry here. Multi-head bundles must list every head. Ephemeral cross-validation folds can be summarized by their parent study as long as the folds, source set, and feature signature are recorded.

Each new entry must record:

- Immutable model ID/version and artifact path
- Learned target/head and algorithm
- Ordered feature signature, feature profile, and feature config
- **Fit sources** (videos whose labels or frames affected weights, calibration, adapters, or learned preprocessing)
- **Selection sources** (used for thresholds, epochs, seeds, decoders, or promotion—never weight fitting)
- **Evaluation-only and protected-test sources** (kept strictly separate from fit and selection)
- Content hashes, label/manifest hash, code commit, seed, and artifact hash when available
- `Compared with`, `Change`, `Reason`, and `Result/disposition` (write `not recorded` rather than guessing)

A validation or protected-test video is never a training source just because a report shows its score. A final refit that intentionally pulls in former development data must register a new source set and artifact.

Scope: covers VolleySplice-trained heads, adapters, and learned suppression/side-switch/serving-side classifiers. Excludes fixed decoders/heuristics, untouched third-party pretrained backbones, cached feature matrices, and predictions (YOLOX, MobileNet, and DINOv2 appear only where VolleySplice trained a downstream head or ran a study).

## Feature profile keys

The profile key is shorthand only; the ordered `featureNames` inside an artifact are authoritative. `SERVSIDE-CENTERED249` is registry shorthand for the serving manifest's `centered-13x3843-plus-249-v1` tensor contract (not a replacement for persisted `SERVSIDE237-FLIGHT` raw features). For the 34-input switch fallback, [`data/side-switch-current-research-winner-production-port-v1.json`](data/side-switch-current-research-winner-production-port-v1.json) pins the authoritative 34-name order and source hashes as an implementation spec.

| Key | Model inputs | Meaning |
| --- | ---: | --- |
| `F28` | 140 | 28 appearance/frame-diff base features × 5 offsets (historical no-flow ablation) |
| `F42` | 210 | 42 court-motion/flow base features × 5 offsets (historical v1) |
| `F42-raw` | 210 | `F42` without within-recording percentile ranking |
| `F90` | 450 | 90 audiovisual v2 base features × 5 offsets |
| `F104` | 520 | 104 noise-normalized audiovisual v3 base features × 5 offsets (production) |
| `F90+serve` | 451 | `F90` + 1 cross-fitted serve-contact probability |
| `F90+peaks` | 454 | `F90` + 4 decoded serve-peak-window features |
| `SIDE36` | 36 | Side-switch v1 marker appearance/context signature |
| `SERVSIDE38` | 38 | 19 serving-side motion/palette/HOG scalars + 19 missingness flags |
| `SERVSIDE237-FLIGHT` | 237 | 82 court-flow ranks + 155 fixed-anchor residual-flight grid ranks |
| `SERVSIDE-CENTERED249` | 13×3,843 temporal + 249 scalars | Encoder-matched FP16-rounded four-region Large tokens over `-3..+3 s`, valid-window centering, 3 mask/time scalars, 237 ranks + 12 raw phase-quality values (`centered-13x3843-plus-249-v1`) |
| `serving-side-player-ball-2hz-10hz-v1` | 470 stored, 758 per head | 288 formation values shared across heads and 91 ball values per window. Each head uses player values, player ranks, ball values and ball ranks, in that order. |
| `SIDE34-V2` | 34 | 17 adaptive side-conditioned/derived scalars + 17 missingness flags (side-switch v2) |
| `LOWRES12` | 12 | Detector-free 192×108 HSV/motion/blur/luma/edge features (side-switch v3) |
| `MULTIFRAME-NORMALIZED19` | 19 | 7-frame 256×144 court-normalized broad/tight side identity, motion, and alignment (side-switch v4) |
| `PLAYER-ORIENTATION22` | 22 | 6 v4 scalars + 16 motion-component player identity, proposal support, and quality (side-switch v5) |
| `DETECTED-ADAPTIVE29` | 29 | 6 v4 scalars + 20 quantized-person torso features + 3 adaptive team-orientation features (side-switch v6) |
| `PRODUCTION-STATE20` | 20 | 10 rally/dead-state/agreement/gap + 10 serve-anchor summaries from both shipped legacy bundles |
| `FULL-UNION-V5-STATE42` | 42 stored / 34 selected | `PLAYER-ORIENTATION22` + `PRODUCTION-STATE20` across 704 union candidates; winner `union34` uses visual 22 + state 10 + candidate metadata 2 (10 serve-anchor unused) |
| `FULL-UNION-EXPANDED-V5-STATE42` | 42 | Same contract over 852 candidates (internal dead-state `>= 0.80`, 10 s NMS; 703 reused + 149 new) |
| `PRODUCTION-CONTEXT19` | 19 | 9 rally/dead-state/agreement + 10 serve-anchor summaries (no raw gap duration or suppression) |
| `PLAYER-ORIENTATION22+STATE10` | 32 | Validation-selected V5 + 10 state/gating inputs (suppression excluded) |
| `V5-RALLY-PARITY2` | 2 | Diagnostic per-rally V5 orientation coordinate and quality (no learned head) |
| `CONTINUITY1` | 1 | Recording-normalized V5 `playerSwapMargin` strong same-side continuity veto |
| `RAW-VLM` | n/a | Raw video windows and text targets (no handcrafted features) |
| `NEURAL-AV104` | 104 per 4 Hz tick | Fold-standardized base AV stream (no 5-offset expansion) |
| `NEURAL-DINO` | 104 AV + 10×384 tokens/tick | Frozen DINOv2 tokens + learned temporal projection (encoder precision is part of identity) |
| `NEURAL-MOBILE` | 104 AV + 4×576 tokens + 8 quality/tick | Frozen or distilled MobileNetV3-Small regional tokens aligned from 2 Hz to 4 Hz |
| `NEURAL-MOBILE-LARGE` | 104 AV + 4×960 tokens + 8 quality/tick | Frozen or DINO-distilled MobileNetV3-Large regional tokens aligned from 2 Hz to 4 Hz (selected distilled variants integrated on this branch) |

## Current production system

### Distilled Large rally models

Web, Android, and iOS default to `distilled-large-recall-v1` (**Maximum coverage**), with `distilled-large-f1-v1` (**Balanced**) as the other option. Each analysis runs only the chosen rally variant (the paired experiment is retired), existing projects keep their provenance, and switching models doesn't reuse incompatible embeddings. Packaging these already-frozen models is not a new training run, recalibration, or physical-device qualification.

| Runtime model | Source selection | Features | Fit / selection sources | Status |
| --- | --- | --- | --- | --- |
| `distilled-large-recall-v1` | `expanded-large`, draw 3407, TCN epoch 15, target-99 calibration | `NEURAL-MOBILE-LARGE`, FP32 encoder/TCN; native FP32 tokens, web FP16-rounded tokens | Same indexed membership and label hashes as `distilled-mobile-large-v1` (`private-reference-0222`); common exact-label panel selects recall | Default **Maximum coverage** choice (user request). No refit or threshold change. |
| `distilled-large-f1-v1` | `expanded-large`, draw 20260918, TCN epoch 60, target-99 calibration | Same shape; distinct encoder, TCN weights, normalizer, and decoder | Same study, this draw's distinct fit/calibration split; common exact-label panel selects `F1_padP_coreR` | Explicit **Balanced** choice; switching invalidates embeddings and keeps separate project results. |

- **Manifests & runtimes:** Exact hashes and byte sizes live in [Android](models/distilled-large/android-manifest.json), [web](models/distilled-large/web-manifest.json), and [iOS](models/distilled-large/ios-manifest.json) manifests (details in [bundle contract](models/distilled-large/README.md)). Web and iOS use the portable regional-pooling export; Android keeps the original `Einsum` export. iOS runs FP32 CPU execution via ONNX Runtime (simulator/numerical checks don't qualify GPU/Neural Engine or physical speed; see [iOS validation](docs/research/ios-neural-port-validation.md)).
- **Serving-side selection.** Android, web and iOS use the [joint model](#joint-player-and-ball-serving-side-model) on compatible video with any rally model. All three fallbacks pair each neural rally model with its own centered ensemble. Serve confirmation and rally recovery remain separate from camera-side inference.
- **Known limits:** Selection-panel metrics below are development metrics; beach recall remains poor, retained-core recall differs from wholly missed events, and target 99% is not a guarantee on new videos. See [Pixel shared decoding](docs/research/pixel-shared-video-decoding.md), [browser qualification](docs/research/distilled-large-browser-experiment.md), and [integration checks](docs/research/distilled-large-production-integration.md).

### Joint player and ball serving-side model

[`serving-side-joint-v1`](models/serving-side/README.md) predicts camera-relative near (1) or far (0) at a supplied start. Android, web and iOS select it for new scoring runs on full-frame unrotated 16:9 input. The [manifest](models/serving-side/joint-v1/manifest.json) pins both detector hashes, both head hashes and the `serving-side-player-ball-2hz-10hz-v1` feature contract. Its canonical LF SHA-256 is `262ec12c495dbb41e811f0fc7f668e9c74447bacbf4f754387d25728fe4dd141`.

| Head | Ball span relative to start | Phase offset | Calibration coverage target | Minimum confidence |
| --- | --- | ---: | ---: | ---: |
| [Primary](models/serving-side/joint-v1/primary.bin) | −0.5 to +1.5 s | 0 s | 85% | 0.8525897879388634 |
| [Shifted](models/serving-side/joint-v1/shift-primary-late.bin) | 0 to +2 s | +0.5 s | 80% | 0.8713402639200895 |

- **Fit.** Both heads are independent L2 logistic regressions on `SERVSIDE-JOINT24`. The [trainer](analysis/serving_side_tracking.py) uses deterministic zero initialization, L-BFGS-B, penalty 0.0003 on coefficients, and normalized row weights proportional to the inverse square root of source-group size. Preprocessing is fit within each fold. See [feature scaling](FEATURE_PIPELINE.md#player-and-ball-serving-features). A training code commit and separate label hash for these refits were not recorded.
- **Selection.** After the [player-only, ball-only and combined experiments](docs/research/serving-side-tracking-2026-12-21.md) and [player-first recovery study](docs/research/serving-side-ball-windows-2026-12-22.md), the [window study](docs/research/serving-side-joint-windows-2026-12-22.md) compared 17 spans and phase offsets at three targets, then three paired policies on development data. Each outer prediction excludes one of eight source groups. Inner calibration excludes that group and the inner validation group. The packaged refits use all 902 eligible rows. The primary cutoff is the 15th percentile of eligible held-source confidence and the shifted cutoff is the 20th percentile for that head. Neither sets a per-video review quota. Detector predictions for each development row excluded that source, but detector training was not nested inside the direction folds.
- **Change and reason.** The selected `primary-85+shift80` policy keeps primary automatic calls and consults the shifted joint head on deferrals to recover late cues. Both windows use full-recording ranks. The research policy called **Full** accepts confident *player-only* calls first. **Selective** additionally restricts ball observations and ranks to player deferrals.
- **Development result.** On 968 reviewed starts the selected pair produced 825 correct automatic calls, 141 side reviews and 2 errors, compared with 736/223/9 for the prior Maximum coverage centered model, 715/251/2 for the four-second joint model and 860/102/6 for Full four-second recovery. These are source-held-out predictions on data used to choose the policy. On 324 matched automatic starts the pair returned 291/33/0 after ranking all 420 candidates.
- **Frozen follow-up.** Two additional indoor recordings from one source (39 protected and 40 challenge serves) yielded 77/2/0. Across 1,047 reviewed starts in 28 videos, that brings the total to 902 correct automatic calls, 143 reviews and two errors (99.78% accepted precision, 5.11 reviews per video). Both errors came from one video. All 50 extra decisions from the second window were in development. The [grass](docs/research/serving-side-external-2026-12-22.md) and [beach](docs/research/serving-side-beach-2026-12-22.md) project markers have weaker provenance and stay separate. No additional recording trained or calibrated either head or selected the policy. These figures measure direction at known or matched starts. The independent serve gate and unmatched starts can add review work.

### Encoder-paired serving-side models in web, Android and iOS

These are the final all-development refits of experiment `09-neural-centered`, exported under the **98% target, all-three-seeds-agree** policy. Each 633,333-byte ONNX graph bundles three separately fitted epoch-5 heads in seed order **3407, 1729, 20260918**—no runtime training, threshold search, best-seed pick, or cross-encoder voting. Each head uses `SERVSIDE-CENTERED249`, a fold-fitted logistic prior, and bounded temporal corrections trained with a 49× false-acceptance cost ([architecture](MODEL_ARCHITECTURE.md), [features](FEATURE_PIPELINE.md)).

| Serving model | Paired rally model | Lineage | Public ONNX SHA-256 | Status |
| --- | --- | --- | --- | --- |
| `serving-side-centered-recall-v1` | `distilled-large-recall-v1` (Max coverage) | `SERVSIDE-NB26`; exp 09 (`private-reference-0240`) | `9c9f303e5cc2553d0358bc1f84fb4f3b4f1cc9d506c433bba0a3971c2356412e` | Maximum coverage fallback on all three platforms, with the fixed-flight extractor and serve gate. |
| `serving-side-centered-f1-v1` | `distilled-large-f1-v1` (Balanced) | Same `SERVSIDE-NB26` protocol on Balanced embeddings (`private-reference-0242`) | `e22852a02e99c85cb157de86f97769cecb5f4af5e9eeb809e0b5f55093b17cdf` | Balanced fallback on all three platforms, using its own encoder and weights. |

Graph paths: [`recall/head.onnx`](prod/public/runtime/serving-models/recall/head.onnx) and [`f1/head.onnx`](prod/public/runtime/serving-models/f1/head.onnx). Manifests: [`models/serving-side/web-manifest.json`](models/serving-side/web-manifest.json) (copied byte-for-byte to [`prod/public/runtime/serving-models/manifest.json`](prod/public/runtime/serving-models/manifest.json) and staged for iOS) and [`models/serving-side/android-manifest.json`](models/serving-side/android-manifest.json) (pins the original Android encoder graph hashes with identical weights, serving heads, cutoffs, and fingerprints).

Per-seed **far / near evidence cutoffs** (seeds `3407`, `1729`, `20260918`):

| Pairing | Seed 3407 | Seed 1729 | Seed 20260918 |
| --- | --- | --- | --- |
| Maximum coverage | `0.31 / 0.33` | `0.34 / 0.30` | `0.24 / 0.38` |
| Balanced | `0.41 / 0.19` | `0.30 / 0.32` | `0.31 / 0.47` |

- These cutoffs apply to each side's evidence mass (not `0.98` on displayed near probability). All three seeds must accept the same side, otherwise `side-score` review is requested. Displayed `nearProbability` is the mean of the three conditional near routes.
- Independent serve/recovery reviews still apply, a neural side answer cannot clear `not-serve`, manual edits stay separate, and missing/mismatched graphs fail explicitly (no silent fallback to legacy side scores). Cache reuse requires matching serving ID/fingerprint and unchanged anchors; persisted raw features remain `SERVSIDE237-FLIGHT`.
- [Exporter](scripts/export-neural-serving-side-runtime.py) checks registration, encoder, and checkpoint hashes before writing. [Export validation](models/serving-side/export-validation.json) confirms parity on all 968 cached rows per graph: max logit error `2.87e-6` (native ONNX) / `3.82e-6` (pinned Web WASM under Node) and identical acceptance decisions. The web centered fallback runs on single-threaded WASM even when the image encoder uses WebGPU. Export parity checks saved tensors, not fresh video decoding or production generalization.

### Serving-side precision evidence and limits

Dataset: **968 reviewed true non-beach serves from 26 recordings and 8 source groups** (`SERVSIDE-NB26`: 480 near, 488 far). Eight outer source folds exclude the held source from fitting, scaling, and inner epoch/cutoff selection (3 seeds, checkpoints 5/15/30/60; inner selector requires `>= 20` accepted predictions and `>= 4` groups per side, passes both-side and source-average precision guards, and maximizes source-average automatic coverage; infeasible policies review all). Final policies were picked from held-source predictions **before** fitting exported heads on all 968 rows.

- **Accepted precision** = correct automatic answers / all accepted answers.
- **Review rate** = reviews / all 968 true serves.
- **Correct automatic coverage** = correct automatic answers / 968.
- Excludes fresh rally detection, false serves, and the serve/recovery gate.

| Encoder (3-seed agreement) | Target | Held-source accepted precision | Reviews / 968 | Wrong auto answers | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Maximum coverage | 95% | 96.19% | 49 (5.06%) | 35 | Research comparison |
| Maximum coverage | **98%** | **98.79%** | **223 (23.04%)** | **9** | Exported; all-dev heads shipped |
| Maximum coverage | 99% | 98.52% | 631 (65.19%) | 5 | Research comparison (misses 99%) |
| Balanced | 95% | 96.75% | 45 (4.65%) | 30 | Research comparison |
| Balanced | **98%** | **98.53%** | **220 (22.73%)** | **11** | Exported; all-dev heads shipped |
| Balanced | 99% | 98.69% | 585 (60.43%) | 5 | Research comparison (misses 99%) |

At 98%, 3-seed agreement passes pooled, near, far, and source-average empirical guards—individual-head means do not (Max coverage source avg 97.97%; Balanced far/source avg 97.97%/97.73%). For context, the legacy fixed-flight rule on the same held-source population measured **95.17%** precision with **37 / 968 (3.82%)** reviews and **45** wrong auto answers (a different operating point).

Limits: the 98% target is not a guarantee—weakest sources sit at 94.12% / 94.29%, pooled Wilson lower bounds are 97.72% / 97.39%, and Balanced shares all 9 confident Max coverage errors plus 2 more. Prior encoder exposure, reused development comparisons, and reviewed-candidate ranks still leave untouched-source and full production-candidate evaluation open. Historical snapshots: [ten-experiment results](docs/research/serving-side-precision-iterations-results-2026-10-14.md), [Balanced comparison](docs/research/serving-side-balanced-precision-results-2026-10-14.md).

### Score tracking and historical artifacts

Web assets are prepared under `prod/public/runtime/`. Android includes `android/app/src/main/assets/`. The [iOS staging script](ios/scripts/joint_assets.py) validates the shared package and its [derived ball graph](ios/Models/ball-head.onnx) before bundling them. The [exporter](ios/scripts/export-ball-head.py) removes only pixel preprocessing, preserving the detector weights.

| Artifact | Learned models | Features | Fit set | Comparison and change | Status |
| --- | --- | --- | --- | --- | --- |
| `model-1ca43e38eefc` (`environment-specialists-v2-all-labels`) | Rally, serve, dead-state linear heads | `F104` | `ENV2-ALL11` | vs. v1 all-labels and prev prod: added 3 indoor videos with walking/retrieval hard negatives; refit all 3 heads on 6 grass + 5 indoor | Score tracking support (SHA-256 `1ca43e38eefc…`). |
| `model-9c92b8e9333f` | `full-audiovisual-audio-normalized-v3` rally, `serve-specialist-audio-normalized-v5` serve, `dead-state-transition-audio-normalized-v5-no-legacy-final` dead-state | `F104` | `GOLD-NB-T4` | vs. prior `F90` models: added 14 noise-normalized audio features; tested legacy/new audio ablations | Score tracking support (SHA-256 `9c92b8e9333f…`). |
| `suppression-overlap-exclusion-retrained` | Binary FP suppression head | `F104` | `FEEDBACK16` | vs. original suppression v3: excluded FPs overlapping included rally cores from positive targets; decoder fixed | Retired, research replay only (SHA-256 `39eddf581639…`; weights `a943…`). |
| `serving-side-fixed-flight-v3` | Camera-space near/far class-balanced logistic head | `SERVSIDE237-FLIGHT` | 1,027 clean rows (28 videos, 9 dev groups, protected excluded) | Adds 155 fixed-anchor flight ranks to 82 court-flow ranks | Centered models reuse its extractor and gate (`serving-side-85bc3325fbd4.json`, file SHA-256 `14f18bf0b0f326ccd7ef4b3d614a96a53dd9675df61813fd375677489d0e5a7c`, fingerprint `85bc3325fbd4…`). |

## Match Insights models

**Web beta · `replay-v1`**. This optional second pass estimates player tracks,
contacts and actions for the reviewed project. Rally cutting, serving-side
classification and side-switch detection run independently. The project
supplies the kept intervals, serving sides, replays and changes of ends.
Match Insights leaves those decisions intact.

The [browser release](models/replay-v1/) packages these artifacts from Rally
Replay. See the [ordered feature layout](FEATURE_PIPELINE.md#match-insights-features)
and [decoder branches](MODEL_ARCHITECTURE.md#match-insights-architecture).
In the table, `P` is the number of players across both teams.

| Artifact | Learned target and algorithm | Where it runs |
| --- | --- | --- |
| `wide.onnx`, `center.onnx` | Convolutional pose detectors. Each candidate has four box coordinates, a score and 17 keypoints with confidence. | Two views at 10 Hz. Sixes also uses the wide graph on a far-court crop. |
| [`joint-v1/ball.onnx`](models/serving-side/joint-v1/ball.onnx) | Shared three-frame ball detector. Outputs a 72 × 128 heatmap and up to 12 peak triples. | Missing observations only. The [joint serving heads](#joint-player-and-ball-serving-side-model) stay in the scoring pass. |
| `team.onnx` | Temporal convolutional model. Two contact scores (primary and block), five primary action probabilities (serve, pass, set, attack, free ball), and two distributions over `P` actors. | Every match, once per identity hypothesis. |
| `motion.onnx` | Temporal convolutional actor classifier over a 13-tick player window. Outputs one probability per player. | Refines actor assignments in doubles, triples and fours. |
| `check.onnx` | Temporal convolutional verifier with scene context. Seven logits per player for the five primary actions, block and no contact. | Checks proposed contacts and additional peaks in doubles, triples and fours. |
| `return-head.json` | Standardized linear classifier over 22 local motion, pose, trajectory and audio summaries. | Helps distinguish attacks from free balls in the same verification branch. |

**Release identity.** The [ONNX inventory](models/replay-v1/sha256.json)
pins all five Replay graphs by byte size and SHA-256. The shared ball graph
is pinned by the [joint manifest](models/serving-side/joint-v1/manifest.json).
The return classifier is bundled with the decoder. Its SHA-256 is
`f3fee35aede59896b91580cb73c5bcddee4a0b1ed5b3ad3fed2d3ebda35e400d`.
The [release check](scripts/verify-replay-release.py) compares all seven
artifacts with the configured Replay archive and checks pose batch specialization.
On hardware without shader-f16, the [browser converter](prod/src/lib/on-device/replay-fp32.ts)
widens the verified pose graphs to FP32 in memory. Both paths use the
same downloaded weights. FP32 arithmetic may produce different predictions.

**Lineage and disposition.** The web port introduced these assets in
`479cf523`. Compared with the offline Replay release, the browser uses the
same weights with local TypeScript and WebAssembly processing and an automatic
roster so a user can run it offline without supplying reference boxes.
The port performs no weight fitting or model selection. For the Replay-specific
artifacts, original fit, selection, evaluation-only and protected-test sources,
training revision, label hashes and seeds are not recorded in the public
bundle. Browser parity fixtures check implementation behavior and do not
establish accuracy on unseen matches.

## Named artifact lineage

### Earliest excerpt models

Stored under ledger `private-reference-0105` (separate runs from no-beach sensitivity refits).

| Artifact | Target / features | Fit; selection | Comparison and change | Status |
| --- | --- | --- | --- | --- |
| `real-rally-v0` | Rally, `F42` | `V0-T3`; `V0-V1` | First fixed-camera rally classifier (predecessor not recorded) | Historical baseline. |
| `real-rally-v0-no-flow` | Rally, `F28` | `V0-T3`; `V0-V1` | Dropped all 14 optical-flow base columns (210 -> 140 inputs) | Historical diagnostic. |
| no-beach `real-rally-v0` | Rally, `F42` | `V0-NB-T2`; `V0-V1` | Refit without the beach excerpt | Historical sensitivity. |
| no-beach `real-rally-v0-no-flow` | Rally, `F28` | `V0-NB-T2`; `V0-V1` | No-beach scope + 140-input no-flow ablation | Historical diagnostic. |

### Full-gold and specialist artifact family

Unless noted, stored under `private-reference-0102`, fit on `GOLD-T6`, and selected on `GOLD-V2`. "Same weights" means metadata/re-export finalization, not a refit. Full names of abbreviated final aliases: `dead-state-transition-audio-normalized-v3-legacy-only-final`, `dead-state-transition-audio-normalized-v4-full-final`, `dead-state-transition-audio-normalized-v5-no-legacy-final`, and `dead-state-global-audio-normalized-v2-full-final`.

| Artifact(s) | Target / features | Comparison and change | Status |
| --- | --- | --- | --- |
| `pilot-baseline-v0` | Rally, `F42-raw`; fit `PILOT-T6` | 6 × 90 s pilot clips, no percentile ranking | Historical pilot baseline. |
| `pilot-percentile-v1` | Rally, `F42`; fit `PILOT-T6` | Added tied within-recording percentile ranking | Normalization retained. |
| `full-percentile-v1` | Rally, `F42` | Upgraded from 90 s clips to 6 full videos | Historical full baseline. |
| `full-audiovisual-v2`; `-final` | Rally, `F90` | Expanded 42/210 -> 90/450 (quality, camera-comp motion, formation proxies, 13 audio). `-final` keeps same weights. | Superseded v2 reference. |
| `audiovisual-v2-targeted-pruned-diagnostic` | Rally, `F90` (365 active inputs) | Zeroed ablated feature groups while keeping signature | Rejected (live-recall guardrail failed). |
| `serve-specialist-v1`; `v2` | Serve contact, `F42` | Dedicated serve head; `v2` keeps same weights + tie-break metadata | Historical baseline. |
| `serve-specialist-audiovisual-v3`; `v4` | Serve contact, `F90` | Upgraded serve head to `F90`; `v4` keeps same weights + parity metadata | Superseded by v5. |
| `full-audiovisual-audio-normalized-v3` | Rally, `F104` | Appended 14 noise-normalized audio columns (+70 contextual) | Previous prod rally head. |
| `serve-specialist-audio-normalized-v5` | Serve contact, `F104` (all audio) | Added v3 normalized audio bank | Previous prod serve head. |
| `serve-specialist-audio-normalized-v6-no-legacy` | Serve contact, `F104` (65 legacy audio off) | Visual + new audio only | Ablation; not promoted. |
| `serve-specialist-audio-normalized-v7-new-only` | Serve contact, `F104` (70 new audio only) | New audio only | Ablation; not promoted. |
| `full-audiovisual-serve-prob-stack-v1-control` | Rally, `F90` | Matched control for serve-stacking study | Control. |
| `full-audiovisual-serve-prob-stack-v1-exploratory` | Rally, `F90+serve` | Appended 1 cross-fitted serve probability | Rejected. |
| `full-audiovisual-serve-peak-window-v1-exploratory` | Rally, `F90+peaks` | Appended 4 decoded serve-peak features | Rejected. |
| `dead-ball-specialist-audiovisual-v1`; `v2` | Local dead-ball, `F90` | Local end-boundary head; v1 picked no-op, v2 same weights | Historical diagnostic. |
| `dead-ball-specialist-audio-normalized-v2-legacy-only` | Local dead-ball, `F104` (legacy audio) | Control for normalized-audio boundary study | Ablation. |
| `dead-ball-specialist-audio-normalized-v3` | Local dead-ball, `F104` full | Enabled legacy + new normalized audio | Research candidate. |
| `dead-ball-specialist-audio-normalized-v4-no-legacy` | Local dead-ball, `F104` (no legacy audio) | Visual + new audio | Ablation. |
| `dead-ball-specialist-audio-normalized-v5-new-only` | Local dead-ball, `F104` (new audio only) | New audio only | Ablation. |
| `dead-state-transition-audio-normalized-v0-legacy-only`; `…-v3-legacy-only-final` | Global dead-state transition, `F104` (legacy audio) | Control; `v3-final` keeps same weights | Historical control. |
| `dead-state-transition-audio-normalized-v1-full`; `…-v4-full-final` | Global dead-state transition, `F104` full | Full normalized audio; `v4-final` keeps same weights | Research candidate. |
| `dead-state-transition-audio-normalized-v2-no-legacy`; `…-v5-no-legacy-final` | Global dead-state transition, `F104` (no legacy audio) | Visual + new audio; `v5-final` keeps same weights | Previous prod dead-state head. |
| `dead-state-global-audio-normalized-v1-full-final`; `…-v2-full-final` | Inverse-rally dead-state control, `F104` | Global inverse-rally targets; `v2` same weights | Control; not promoted. |
| `side-switch-specialist-v1` | Side-switch, `SIDE36`; fit `SIDE4`, select `GOLD-V2` | First learned side-switch ranker vs. heuristics | Rejected for auto use; review ranker. |
| `serving-side-specialist-v1` | Serving side, `SERVSIDE38`; fit 6 train, select 2 val | Whole-half/baseline/HOG bank vs. 9 signed-score heuristics | Baseline only (90.41% raw BA, 62.30% protected indoor; SHA-256 `97356fe4ad38…`; [report](docs/research/serving-side-specialist-v1-2026-08-20.md)). |
| `serving-side-fixed-flight-v3` | Serving side, `SERVSIDE237-FLIGHT`, clean dev fit, LOGO selection | Added 155 fixed-anchor flight ranks to 82 court-flow ranks | Legacy fallback on all three platforms (94.12% macro / 94.05% pooled BA, fingerprint `85bc3325fbd4…`, 3.90% review band, 24-row audit confirmed labels). |
| `serving-side-hybrid-serve-gate-v2` | Deterministic gate (2 serve heads + `both-models` rally recovery) | vs. serve-head-only gate: recovers `both-models` misses for mandatory review | Shipped with fixed-flight v3 (recovers 34/56 missed serves, +1 FP; all 35 reviewed). |
| `side-switch-specialist-v1-no-blurry-beach-2026-08-20` | Side-switch, `SIDE36`; fit `SIDE3-NO-BLUR` | v1 refit removing `beach-source-02` (L2 1.0, thresh `0.432488`) | Rejected (F1 17.57%->17.02%, AUC 0.538->0.524, AP 0.110->0.106). |
| `side-switch-specialist-v2` | Side-switch, `SIDE34-V2`; fit `SIDE-V2-T5`, sel `SIDE-V2-V2`, eval `SIDE-V2-E4` | Adaptive near/far costs, consistency, stability interactions; Viterbi decoder tuned to no-op | Review ranker only (v1->v2 F1 19.05%->32.73%, AUC 0.590->0.796, AP 0.124->0.373, precision 20.45%). |
| `side-switch-specialist-v3-reanchored-capped6` | Side-switch, `LOWRES12`; `SIDE-V3-T6`/`V4`/`E11` | 192×108 HSV/motion/blur/edge + 7-point re-anchored cadence decoder (cap 6, ±1..±4) | Rejected (exact F1 7.59%, ±2 F1 32.91%; cadence-only 12.12%/42.42%). |
| `side-switch-specialist-v4-multiframe-normalized` | Side-switch, `MULTIFRAME-NORMALIZED19`; same split | 7-frame 256×144 net-normalized broad/tight palettes + translation comp | Positive visual gain (exact F1 7.59%->16.67%, ±2 32.91%->41.67%, AP 18.41%->26.92%, 6/37 exact); rejected. |
| `side-switch-specialist-v5-player-orientation` | Side-switch, `PLAYER-ORIENTATION22`; same split | Motion-component player proposals, foot assignment, score-zero anchors (L2 1.0, ±1, dist 0.25, orient 0) | Best base visual (exact F1 27.85%, ±2 45.57%, AP 43.40%, 44 proposals); not promoted. |
| `side-switch-specialist-v6-detected-adaptive` + `detectedFixedPrototypeAblation` | Side-switch, `DETECTED-ADAPTIVE29` & 26-input fixed ablation; same split | Frozen 3.48 MB block-int8 Apache-2.0 MediaPipe person detector + online prototypes | Rejected (AP 43.40%->45.47%, but exact F1 27.85%->24.10%, ±2 45.57%->40.96%, 48 proposals). |
| `side-switch-v5-production-state-v1` | Side-switch, `PLAYER-ORIENTATION22+STATE10` | V5 visuals + 10 soft prod state/gating summaries (suppression quarantined) | Exploratory gain (exact F1 27.85%->30.14%, proposals 44->38, ±2 46.58%, exact count acc 3/11->0/11). |
| `side-switch-v5-no-cadence-v1` | Side-switch, `PLAYER-ORIENTATION22+STATE10` | Exact V5/V5-state weights, independent all-gap threshold (no cadence/cap) | Diagnostic (recall 31.43%->80.00%, F1 30.14%->44.44%, proposals 38->91, FP 27->63). |
| `side-switch-v5-peak-cleanup-v1` | V5-state + `PRODUCTION-CONTEXT19` + cadence-free NMS/count | 8 combinations of NMS, soft post-six penalty, soft context (val picked peak+context 0.25) | Former winner (`local-peak-soft-count`: 44.64% ±4 F1, 25 TP/37 FP/25 FN, 62 proposals); superseded 2026-08-23. |
| `side-switch-v6-production-state-v1` | Side-switch, serve-grounded `DETECTED-ADAPTIVE29+PRODUCTION-STATE20` | Same state/serve ablation on V6 | Rejected (exact F1 24.10%->17.91%, ±2 40.96%->38.81%, AP 45.47%->36.23%). |
| `side-switch-continuity-verifier-v1` | Proposal veto, `CONTINUITY1` (11-video LOO) | Strong same-side continuity tail veto (90% fit-TP guardrail) | Historical layer (25 TP kept, -5 FP, F1 44.64%->46.73%; raw gate drops recall to 14%). |
| `side-switch-full-union-ranker-v1` | Side-switch, `FULL-UNION-V5-STATE42` (nested 11-video LOO) | Scored all 704 union candidates; final all-dev picked `union34`, L2 0.1, adj NMS, 0.5 post-six | Predecessor to winner (27 TP/29 FP/23 FN, 50.94% ±4 F1, 39.62% strict; continuity veto rejected). |
| `side-switch-full-union-calibrated-v1` | Same scope; natural/sqrt/full weighting + recording calibration | Fixed L2 0.1 + adj/soft-count; final picked sqrt weighting, raw `primary32`, thresh `0.446270` | Diagnostic (-2 FP at 27 TP, F1 50.94%->51.92%; calibration rejected; no-switch head = complement to `2.22e-16`). |
| `side-switch-internal-peak-penalty-v1` | Same scope; sqrt-balanced + soft internal-peak logit offset | Offset 0–3 logits; final `primary32`, penalty 1.0, thresh `0.424653` | Rejected (F1 53.47%->54.90%, but 6/11 folds picked 0 and lost the 1 internal TP; model `1719ca433cb9…`, eval `4e0cc9a4050a…`). |
| `side-switch-full-union-expanded-ranker-v1` | `FULL-UNION-EXPANDED-V5-STATE42` (852 candidates) | Internal thresh 0.98->0.80, NMS 14->10 s (228 internal, 100% coverage) | Rejected (F1 50.94%->42.74%, 25 TP/42 FP/25 FN, strict 32.48%, 1/13 internal TP; model `1e1a33bfc84e…`, eval `85e2b2e3998a…`). |
| `side-switch-hard-negative-mining-v1` | `FULL-UNION-V5-STATE42`; fit-only per-recording top-N negative upweighting | Upweights top 0/2/4/8 negatives by 2×/4×; final `union34` top-2 at 2×, L2 0.1, thresh `0.398850` | **Earlier model retained for fallback.** 29 TP/23 FP/21 FN, **56.86%** ±4 F1 (model `c2570481c30d…`, eval `e67088b36d17…`; [port contract](docs/research/side-switch-current-winner-production-port-contract-2026-08-23.md)). |
| `side-switch-pairwise-ranking-v1` | `union34`/top-2/2× + within-video pairwise logistic loss | Pair strength 0.25–2, margins 0/0.5; final selector returns 0 | Rejected (AP 44.73% vs 44.50%, +7 FP, F1 53.21%, nested 54.72%; model `3fa593b9abed…`, eval `e95c529ba676…`). |
| `side-switch-recording-reliability-v1` | Winner + 13-input per-video ridge threshold offset | Nested reliability targets (no direct blur) | Rejected (11/11 folds chose 0; best fixed +1 TP/+6 FP -> 55.05% F1; model `076bc7081a89…`, eval `9b6ca0eb3460…`). |
| `side-switch-rare-event-losses-v1` | `union34`/top-2/2× + focal (γ=1/2) or effective-number (β=0.9/0.99/0.999) | Swapped final loss under nested LOO | Rejected (focal AP 44.66%, F1 53.85%; eff-num 54.90%; nested 53.47%; model `bca760af4f8f…`, eval `cfd89de98636…`). |
| `side-switch-soft-score-prior-v1` | Winner + non-reanchored `+0/+1/+2` latent point-count prior | Modulo-7 hazard (exact, symmetric-uncertain, redo-heavy) | Rejected (only 6/46 positives at mod 0; exact 23.81%, best uncertain 54.21%, nested 54.90%, 8/11 no prior; model `293edc871580…`, eval `2fd5f6719352…`). |
| `side-switch-internal-specialist-v1` | Winner + separate head on 228 expanded internal candidates | Tested transition12, geometry12, combined24, boundary-only | Learned branch rejected (best internal AP 6.87%, 0 new internal TP). Boundary-only hit 57.73% F1 (28 TP/19 FP/22 FN, 47.42% strict; unpromoted; model `cbbbc0966c28…`, eval `004bd4e5754c…`). |

Note: `V5-RALLY-PARITY2` (no learned head; fixed persistence-2 got 21.32% swapped recall, 5 TP/13 FP/45 FN; [report](docs/research/side-switch-parity-feasibility-2026-08-23.md)) and the full-trace candidate union (fixed generator, 92% recall; [report](docs/research/side-switch-candidate-union-2026-08-23.md)) are non-learned stages tracked in [`FEATURE_PIPELINE.md`](FEATURE_PIPELINE.md).

### Production side-switch contract

When enabled, Android, web and iOS first try [player appearance](docs/research/side-switch-player-change-2026-12-21.md) on compatible recordings. The shipped `side-switch-player-appearance-v1/tiny-fp32` uses the same 2 Hz player detections as joint serving. Its logistic classifier scores eight team and individual comparison features per eligible gap with a threshold of 0.35. The project retains all scored rows and the selected midpoints. No positive gaps is a valid result. Without enough observations to score any gap the earlier model remains available.

Web retains the fallback `side-switch-hard-negative-mining-v1/union34-top2-x2` in `prod/public/runtime/side-switch-c2570481c30d.json` (`SIDE-SWITCH-UNION34-V1`, fingerprint `sha256:c2570481c30dec62f56ac3284cd4028763ffd8e72a9ad07e9908fec10df387e3`), freezing all 34 inputs, preprocessing, weights, threshold, candidate generator (`deadState >= 0.98`), adjacent NMS, and post-six logit cost. The web switch setting defaults off. Enabling it adds appearance processing while preserving serving decisions. If both earlier models are needed, they share one sequential video pass.

### Temporal serving-side research lineage

All studies below share `SERVSIDE-NB26` (summarized at study level rather than per fold). None fine-tunes an image encoder or alters rally decoders.

| Study & ledger | Comparison / change | Outcome & status |
| --- | --- | --- |
| [Temporal vs. anchor-only](docs/research/serving-side-temporal-head-2026-10-13.md) (`private-reference-0225`) | 13-frame embeddings vs. anchor-only (BA selection, Max coverage encoder) | 77.37% vs. 70.54% macro BA (both below fixed-flight 93.97%); research only. |
| [Temporal hybrid & controls](docs/research/serving-side-hybrid-head-2026-10-13.md) (`private-reference-0231`) | Added 237 specialist ranks + fold-fitted logistic skip | 93.51% macro BA vs. 93.41% logistic / 93.33% specialist-only neural; predecessor. |
| [Learned-rejection prototype](docs/research/serving-side-selective-head-2026-10-14.md) (`private-reference-0234`) | Added learned review option + rejection cost | Stopped after 20 partitions (acceptance collapsed); incomplete, no claims. |
| [Asymmetric-cost & agreement](docs/research/serving-side-precision-head-2026-10-14.md) (`private-reference-0236`) | Separate far/near evidence (FP cost 49) vs. BCE/logistic/agreement controls at 95/98/99% | At 98%: mean head 97.49% / 28.44% rev; consensus 97.87% / 37.09% rev (missed guards); predecessor. |
| [Ten precision experiments](docs/research/serving-side-precision-iterations-results-2026-10-14.md) (`private-reference-0240`) | Quality, phase quality, raw flow, embedding diffs, interactions, correctness heads, 3 temporal views | **Exp 09** (`09-neural-centered`) + 3-seed agreement ships as Max coverage serving model. |
| [Balanced matched comparison](docs/research/serving-side-balanced-precision-results-2026-10-14.md) (`private-reference-0242`) | Repeated exp 09 on Balanced encoder (same splits/seeds/loss) | Ships as Balanced serving model (98.53% precision / 22.73% review). |

- **Ten arms** ([aggregate JSON](docs/research/serving-side-precision-iterations-2026-10-14.json)): `01-quality-mean`, `02-quality-phases`, `03-raw-court`, `04-embedding-changes`, `05-quality-interactions`, `06-correctness-linear`, `07-correctness-interactions`, `08-neural-quality`, `09-neural-centered`, `10-neural-differences`.
- **Audit & compute:** Main registration SHA-256 `6dddbd097a11b1d37825e2d99929da1563b5d10092be24cd3f08660a7b301796` (324 nested + 9 all-dev fits; peak RSS 2.09 GiB; [main audit](docs/research/serving-side-precision-iterations-audit-2026-10-14.json)); Balanced registration SHA-256 `33ad21271ebb2f00fc4349e8fcb3b729d50365704cb1af90e19998df9261ea40` (108 nested + 3 all-dev fits; peak RSS 1.77 GiB; [Balanced audit](docs/research/serving-side-balanced-precision-audit-2026-10-14.json)); both ran sequentially on 2 CPU threads with zero sampled swap. An initial stopped run is archived at `private-reference-0238` and was fully restarted.

### Fixed-flight serving-side and shared serve-gate contract

Registers the **Legacy fixed-flight fallback classifier** (`serving-side-fixed-flight-v3`) and the **shared hybrid serve gate** (`serving-side-hybrid-serve-gate-v2`), treated as one indivisible Legacy unit (never ship fixed-flight v3 with the old serve-head-only gate, and note these metrics describe Legacy, not the centered neural heads). Android's implementation still requires physical-device golden-video and corpus parity gates before release claims.

- **Side model:** Class-balanced logistic regression (`near = 1`, `far = 0`), inputs `SERVSIDE237-FLIGHT` (82 court-flow + 155 flight ranks), fit on 1,027 clean rows (507 near, 520 far; 28 videos, 9 dev groups; 15 quality-affected rows, all `not-serve`/unclear rows, and the protected video excluded). Median imputation, mean/std scaling, L2 `0.1`, 237 weights + 1 bias, identity calibration, fingerprint `85bc3325fbd43abba6ba3726ac091dc6a3a1eafc68d63d979cb2a7450eb49e06`.
  - Side threshold: `>= 0.4783744762021848` -> `near`, else `far`.
  - Review band: auto `far` `< 0.3121748736511044`; review `[0.3121748736511044, 0.5028396703865513)`; auto `near` `>= 0.5028396703865513` (does not flip side).
  - Dev LOGO metrics: 94.1186% macro BA, 94.0483% pooled BA, 85.8289% worst-group BA, 94.0604% accuracy; near P/R 94.7791%/93.0966%, far P/R 93.3837%/95.0000%. At 95% review band: 95.1368% selective accuracy, 96.1052% coverage, 3.8948% review rate.
- **Hybrid gate (fingerprint `21395cc10390eefd14e120b3d7078191ddc9bb7ba1b6852fa4471658a7ff7af0`):**
  1. Either legacy serve head `>= 0.85` within `±1 s` -> expose side (`serve-head`).
  2. Else, inside a `both-models` legacy rally -> expose side + mandatory review (`production-rally-recovery`).
  3. Else -> `not-serve` (`none`).
  - Neural paths on web/Android/iOS append `neural-rally-recovery`: every independently decoded neural rally gets a serve marker (mandatory review if unconfirmed by serve heads; saved neural `not-serve` rows upgrade without re-decoding; manual edits/tombstones respected), then replace only side evidence with the paired neural ensemble while keeping recovery review reasons.
  - Legacy post-hoc diagnostic (1,114 corrected rows including a historically opened protected video): 99.6324% serve precision, 98.0108% recall, missed serves 56 -> 22, 35 recoveries (34 true + 1 false; side right on 30/34). Reports: [`serving-side-improvement-todo.md`](docs/research/serving-side-improvement-todo.md), [`serving-side-hybrid-serve-gate-2026-08-21.md`](docs/research/serving-side-hybrid-serve-gate-2026-08-21.md).

Authoritative private JSON artifacts (all under ledger root `private-reference-0102`):

| Role | SHA-256 |
| --- | --- |
| Development feature bank | `c4ddf9f94bec00ba0fa62f8267dc166fdeeb6f9419180acad2e7eadf4910af7d` |
| Fitted model, 237 names/params, selection, dev predictions | `c867e8a2a141a5231fb1ceb5a0ba289457ac353fab6a9115dc672b84046f2414` |
| Frozen calibration / review policy | `68e6429e104f1cd76464eb2c786ceebc88406301b6743d6e1236d26227393c77` |
| All-video dev/unprotected features | `8bdf003a2fbb1295609e6051e14767614c4915006fcb2cfcac764d25bfdcb895` |
| Post-selection protected features | `58fdb6b0aa7c57fc77ec4393334daf1637f5175b8d11b86e5b6c7e417308ce2e` |
| Hybrid gate evidence | `9ac4071f125030b0a8f1de037e48aa48b73f30f71fa6df8a302b70ed2db5344f` |
| Composed all-video UI inference | `a7135cd509df3b0063e4634c99d314afb06d1df5552e292b5c17339a1671e722` |

### Side-switch research provenance hashes

Every future side-switch trainer must call [`validate_side_switch_fit_recordings`](analysis/side_switch_training_policy.py) to exclude blurry `beach-source-02` from v3+ fitting, preprocessing, thresholds, margins, and decoder selection (historical `SIDE4` stays as-is).

| Stage | Fingerprint / Model SHA-256 | Provenance Manifest SHA-256 & Commit | Notes & Report |
| --- | --- | --- | --- |
| v1 no-blur counterfactual | fp `cf761aaaea6f87ec9c5ad0be2320145c728d08d4b85cc71eeef9d89bd61393ae` | — | [Report](docs/research/side-switch-v1-blur-exclusion-counterfactual-2026-08-20.md) |
| v2 (`SIDE34-V2`) | fp `b24265fdac554eece6d8e1e446290be1797e9f3669005fa4f1c392fb72c1671f`; model `376425c2d70d3e2418de9592e376e40a6f2a6c5b398ac9f8f65278c0839b3216`; feat `8cad75f8800ca84544751980420ccd6bdf7ddac0ab61f0450eb6c5dcf1a6f321` | `3b97b66745b9cddf236448022dc49f33565809fb28a53af6d1cc3452b712caa4` (`private-reference-0102`), rev `9382fb932fdd873f7b6e0907645a97add2e5fa05` | [Report](docs/research/side-switch-specialist-v2-2026-08-20.md) |
| v3 (`LOWRES12`) | fp `54a31e37b0b89883582a4070d54fd72e76424ce3852b6a8662ef83ae8ab29621` | `9bcc8d33f3a268f991d311a719205b5657544c23943096629c18e3ca70ba598e`, rev `ecadbdd1cbfb4c0d88455a0bd329a495b17ce2d3` | 21-video provenance; [Report](docs/research/side-switch-specialist-v3-2026-08-20.md) |
| v4 (`MULTIFRAME-NORMALIZED19`) | fp `54447d6dbb3db1c2ab281f3cfef0e5ef05e4cfa374cae21aa6f287508e9a98ae` | `bd7841b73427f292c864ae5e070bf54a94a276114e93ac335c4949cd8e0e90d1`, rev `c53a0159e39c9f8f4bdb5b0fb9a2e593f340fa64` | [Report](docs/research/side-switch-specialist-v4-2026-08-20.md) |
| v5 (`PLAYER-ORIENTATION22`) | fp `c5bc3c86b9b2d35ea05a204929c2d496fdf85e01402c461a634a07c8b4441dff` | `479ac49e1aefa0d0e4af841834b9a434575250ec566c58a86e3f57884c01b148`, rev `d0ac779a42d0672cfed29ec1d8fe0239fbd9e2bc` | [Report](docs/research/side-switch-specialist-v5-2026-08-20.md) |
| v6 (`DETECTED-ADAPTIVE29`) | fp `3abf18c01bff4c68bcbc805d45d302407a7495ad6dfaefb0a78ba856b56a41d4`; fixed-proto fp `df1f9498c21c27b10602baa0632a967fde59bde54afa8d5a2dc0fcf2653e0e33` | `28541061320879877cb348355f92c6a1a80980b3fda754513667b1574c0e2fc5`, rev `2cccddb7420bf845f99162fb09c841edca4a1d58` | 59-event V5/V6 union in [review UI](docs/research/side-switch-v5-v6-review-ui-2026-08-20.md); [Report](docs/research/side-switch-specialist-v6-2026-08-20.md) |
| Prod-state V5 / V6 | V5 fp `dc5ea15a4455ac06af9e1d71d81dbd0fbe1886e2b2d0eb708d60f1ab9647e5dd`; V6 fp `5909cfb20b975f416973b42bd7426e7b4c5fa42e4441caa2dd83c76d50937032` | `174fe3980cdd55fa14dda00c7e27d1b01882f303ec3ece6b6d709276e88643e7`, rev `5221c74f51356e993ebfcad8326469fd6bb80124` | [Report](docs/research/side-switch-production-state-experiment-2026-08-20.md) |
| No-cadence V5-state | fp `c8e6014892b0012971d288fd60eadb81150a9646ec0b4c5ce6c77e76eeca76ab` | `b0a6d21df15c4c5f7f968efa600836bd1b13c6d72791ce746c0c89c7725d64e2`, rev `b7c732d61b2d242ee50f28af1686f9fab73d6a21` | [Report](docs/research/side-switch-v5-no-cadence-2026-08-20.md) |
| Peak/count/context cleanup | peak+context fp `d37839e0031facd6913d904fd7c81624b7f3d9ce57567a1b2f182d3c0aac0190`; `local-peak-soft-count` fp `053fde3b92c971542ac9b644bfa8ab7ce70f5e37e0469ed229ac64b8727c0a07` | `0782d18b53741ba8f63270986c432278ac2d43ff7d8088babfe349acd07d47f9`, rev `8926e69e12bee18b4fd64cea92f621ede81bc201` | Pointer: [`side-switch-current-research-winner-v1.json`](data/side-switch-current-research-winner-v1.json); [Report](docs/research/side-switch-v5-peak-cleanup-2026-08-20.md) |

Exhaustive 11-recording raw-phone audit (50 human switch points): at ±4 s tolerance, old gaps covered only 33/50 (no-cadence V5-state 56.36% macro recall, soft count 55.91% macro precision, local-peak+soft-count 44.64% pooled F1). The later 704-candidate hard-negative winner hit **56.86%** pooled F1 (29 TP / 23 FP / 21 FN) and stays development scope because the fixed variant was chosen after label opening ([promotion report](docs/research/side-switch-hard-negative-winner-promotion-2026-08-23.md)).

### No-beach full-gold refits

All fresh refits under `private-reference-0102`, fit on `GOLD-NB-T4` (except pilots on `PILOT-NB-T4`), selected on `GOLD-V2` (removing both beach videos from `GOLD-T6`).

| Family | Artifact names | Notes |
| --- | --- | --- |
| Rally foundations | `pilot-baseline-v0`, `pilot-percentile-v1`, `full-percentile-v1`, `full-audiovisual-v2`, `full-audiovisual-v2-final`, `audiovisual-v2-targeted-pruned-diagnostic`, `full-audiovisual-audio-normalized-v3` | No-beach sensitivity for raw/percentile, F42->F90, pruning, F90->F104 (pilots fit `PILOT-NB-T4`). |
| Serve specialist | `serve-specialist-v1`, `serve-specialist-v2`, `serve-specialist-audiovisual-v3`, `serve-specialist-audiovisual-v4`, `serve-specialist-audio-normalized-v5`, `serve-specialist-audio-normalized-v6-no-legacy`, `serve-specialist-audio-normalized-v7-new-only` | No-beach serve profile progression and audio ablations. |
| Rally + serve evidence | `full-audiovisual-serve-prob-stack-v1-control`, `full-audiovisual-serve-prob-stack-v1-exploratory`, `full-audiovisual-serve-peak-window-v1-exploratory` | Matched no-beach controls and rejected stack/peak runs. |
| Local dead-ball | `dead-ball-specialist-audiovisual-v1`, `dead-ball-specialist-audiovisual-v2`, `dead-ball-specialist-audio-normalized-v2-legacy-only`, `dead-ball-specialist-audio-normalized-v3`, `dead-ball-specialist-audio-normalized-v4-no-legacy`, `dead-ball-specialist-audio-normalized-v5-new-only` | No-beach local boundary and audio ablations. |
| Dead-state transition/global | `dead-state-transition-audio-normalized-v0-legacy-only`, `dead-state-transition-audio-normalized-v1-full`, `dead-state-transition-audio-normalized-v2-no-legacy`, `dead-state-transition-audio-normalized-v3-legacy-only-final`, `dead-state-transition-audio-normalized-v4-full-final`, `dead-state-transition-audio-normalized-v5-no-legacy-final`, `dead-state-global-audio-normalized-v1-full-final`, `dead-state-global-audio-normalized-v2-full-final` | No-beach transition and inverse-rally controls. |

### Environment-specialist refits

Stored under `private-reference-0105`; each fits rally, serve, and dead-state heads on `F104`. No v2 grass-only bundle exists—never synthesize one from v1.

| Bundle / heads | Fit set | Comparison and change | Status |
| --- | --- | --- | --- |
| `environment-specialists-v1/models/all-labels/{rally,serve,dead-state}` | `ENV1-ALL8` | Refit on all grass/indoor labels with environment/hard-negative weighting | Predecessor to v2. |
| `environment-specialists-v1/models/grass-only/{rally,serve,dead-state}` | `ENV1-GRASS6` | Grass-only v1 | Research specialist. |
| `environment-specialists-v1/models/indoor-only/{rally,serve,dead-state}` | `ENV1-INDOOR2` | Indoor-only v1 | Superseded by v2 indoor. |
| `environment-specialists-v2/models/all-labels/{rally,serve,dead-state}` | `ENV2-ALL11` | Added `indoor-indoor-source-06`, `04`, `08` (walking/retrieval hard negatives) | Promoted as `model-1ca43e38eefc`. |
| `environment-specialists-v2/models/indoor-only/{rally,serve,dead-state}` | `ENV2-INDOOR5` | Expanded indoor fit from 2 to 5 videos | Research specialist. |

### Feedback suppression experiments

Fit on `FEEDBACK16` (11 environment + 5 corrected raw-user feedback videos) with production decoder fixed.

| Artifact / head | Comparison and change | Status |
| --- | --- | --- |
| `feedback-suppression-v3-2026-08-16/models/v3-candidate1-three-head/{rally,serve,dead-state}` | Refit 3 primary heads on `FEEDBACK16` | Not promoted. |
| `feedback-suppression-v3-2026-08-16/models/v3-candidate2-four-head/suppression` | Added 4th suppression head | Superseded (overlap-positive bug fixed below). |
| `feedback-suppression-v3-corrected-2026-08-18/models/v3-candidate1-three-head/{rally,serve,dead-state}` | Weight-equivalent rerun of candidate 1 | Control; not promoted. |
| `feedback-suppression-v3-corrected-2026-08-18/models/v3-candidate2-four-head/suppression` | Excluded FPs overlapping included rally cores from suppression positives | Weights match promoted retrain. |
| `feedback-suppression-v3-2026-08-16/models/suppression-overlap-exclusion-retrained` | Standalone export of corrected suppression head | Promoted production suppression. |

### Raw-video VLM adapters

| Artifact | Inputs & split | Comparison and change | Status |
| --- | --- | --- | --- |
| `qwen3vl2b-unsloth-wsl-v1/seed-1729` | Qwen3-VL-2B LoRA on 32 s raw windows (`RAW-VLM`); fit `GOLD-T6`, sel `GOLD-V2`, eval-only `GOLD-TEST1` | First raw-video VLM run (no handcrafted features) | Research only. |
| `qwen3vl2b-unsloth-wsl-v1/seed-3407` | Same | Matched second seed (`3407` vs `1729`) | Research reproducibility. |

### Neural rally research and device benchmark lineage

Study-level registrations (resolve private paths via [`private-research-ledger.md`](docs/research/private-research-ledger.md)).

| Family | Inputs & model | Comparison, outcome, and status |
| --- | --- | --- |
| DINO-TCN | `NEURAL-DINO`; frozen DINOv2 ViT-S/14 + TCN | vs. AV104 TCN; editor-lab option, not shipped ([dev](docs/research/neural-development-execution-2026-09-18.md), [strict-99](docs/research/neural-recall-operating-point-results-2026-09-23.md), [UI](docs/research/neural-comparison-ui-2026-09-24.md)). |
| Mobile-TCN | `NEURAL-MOBILE`; frozen ImageNet MobileNetV3-Small + TCN | Better precision, lower retained play vs. AV104 TCN; editor-lab option ([recognition](docs/research/neural-recognition-results-2026-09-22.md), [UI](docs/research/neural-comparison-ui-2026-09-24.md)). |
| Distilled Mobile-TCN | `NEURAL-MOBILE`; DINO-distilled Small + TCN | Only strict-99 seed gained core time but cut primary F1 via extra FP; research only ([results](docs/research/distilled-mobile-results-2026-09-23.md), [qualification](docs/research/distilled-mobile-qualification-2026-09-23.md)). |
| DINO-transformer (FP32 / mixed INT8) | `NEURAL-DINO`; local-attention temporal head | Original recipe regressed; mixed INT8 (INT8 encoder, FP32 head) failed web numerical parity ([recognition](docs/research/neural-recognition-results-2026-09-22.md), [precision](docs/research/dino-precision-results-2026-09-23.md), [UI](docs/research/neural-comparison-ui-2026-09-24.md)). |
| Frozen MobileNetV3-Large | `NEURAL-MOBILE-LARGE`; frozen `IMAGENET1K_V1` + FP32 TCN | 24 fits (98%/99% cal); selected `original-medium` (F1 draw `20260918`/ep 30, recall draw `3407`/ep 15, seed `3407`); published on 42 videos (`private-reference-0211`, [`experiment-mobile-large.py`](scripts/experiment-mobile-large.py), [`report-mobile-large.py`](scripts/report-mobile-large.py)). Beach inference on 2 videos (`private-reference-0215`, 2 s pad): F1 `99.80% / 15.42% / 26.71%`, recall `99.21% / 40.14% / 57.15%`—not beach-qualified. |

#### Distilled MobileNetV3-Large (`distilled-mobile-large-v1`, `private-reference-0222`)

- **Training & selection:** Same 24 split configurations as frozen Large, 8 student epochs, seed `3407`, training-only 384-d DINO projector; strict 99% calibration (no 98% fallback; 15/24 feasible). Both selected choices use `expanded-large`:
  - **F1 (Balanced):** draw `20260918` / epoch 60 -> 1-video common exact-label panel `P_pad / R_core / F1_padP_coreR` = **97.76% / 97.68% / 97.72%** (1 wholly missed rally).
  - **Recall (Max coverage):** draw `3407` / epoch 15 -> **70.88% / 100.00% / 82.96%** (0 wholly missed).
- **Coverage & beach limits:** Validated across 44 videos (36 scored, 8 counts-only). Beach stays unqualified: F1 core recall **7.63%** (62 wholly missed), Recall **78.01%** (16 wholly missed). Selection panel is development selection data (not an independent test; [experiment](docs/research/distilled-mobile-large-experiment.md), [results](docs/research/distilled-mobile-large-results.md), [UI selections](docs/research/neural-comparison-ui-2026-09-24.md)).

#### Native Android & web runtime qualification milestones (`recording-044`, 17m41s, 37 saved human rallies)

Code: [`android/neuralbenchmark`](android/neuralbenchmark), [`scripts/summarize-pixel-complete-pipeline.py`](scripts/summarize-pixel-complete-pipeline.py), [`scripts/benchmark-shared-video-decoding.py`](scripts/benchmark-shared-video-decoding.py), [`scripts/validate-shared-video-decoding.py`](scripts/validate-shared-video-decoding.py).

- **Initial prototype timings (`private-reference-0210`, `private-reference-0212`, `private-reference-0213`, MediaCodec + 4-thread CPU ONNX):**
  - 2-min pilot medians: Legacy 52.338 s, Small 63.902 s, DINO 253.528 s, Frozen Large 70.217 s (7 rallies).
  - Full video (incl. both score specialists): Legacy 499.300 s (56 rallies), Small 647.150 s (37 rallies), DINO 2,361.555 s (rallies ready 2,220.998 s, 35 rallies—further DINO work halted at user request), Frozen Large 656.983 s (37 rallies, 2 wholly missed).
  - Initial Distilled Large on Pixel 10 Pro (`private-reference-0223`): 2-min median 67.272 s (F1) / 69.669 s (Recall) vs. 70.431 s frozen Large / 43.142 s Legacy; full video rallies ready 604.768 s / 602.463 s, total with specialists 712.924 s / 734.295 s; native `P_pad / R_core / F1` = 90.69% / 86.35% / 88.46% (6 wholly missed) and 87.66% / 93.84% / 90.65% (2 wholly missed) ([benchmark](docs/research/distilled-mobile-large-native-benchmark.md)).
- **Input drift & audio/visual repairs:**
  - Counterfactuals (`private-reference-0217`, [drift report](docs/research/native-small-tcn-input-drift.md)) and audio substitution ([audio check](docs/research/distilled-mobile-large-recall-audio-check.md): 2 -> 0 missed, F1 92.29% / 98.75% / 95.41%, 1 rally still 1.62 s short) traced misses to cropped ROI, limited-range BT.601 on BT.709, point sampling, first-after PTS, and the batched AAC packet-gap bug ([root cause](docs/research/android-audio-timeline-root-cause.md), [audio fix](docs/research/android-web-audio-fix.md)).
  - After color/full-frame ROI fixes (all 165 normal-app unit tests passing; [follow-up](docs/research/mobile-tcn-follow-up.md)): Small 40 rallies (78.20% / 97.93% / 86.96%, rallies 556.871 s, total 724.430 s), Large 39 rallies (86.84% / 96.99% / 91.63%, rallies 595.719 s, total 746.346 s, replay parity `<= 7.75e-7`), Legacy 60 rallies / 1 missed (66.21% / 96.01% / 78.37% vs. prior 61.94% / 96.77% / 75.53%, total 488.151 s). Normal-app 2-min full-frame editor check: 6 rallies in 27.732 s, total 44.929 s.
  - After RGB-before-area + nearest-PTS repair ([visual repair](docs/research/android-visual-feature-repair.md)): expected 1 (F1) / 0 (Recall) wholly missed rallies restored.
- **Native JNI area kernel & shared decoding:**
  - C++ JNI area kernel ([optimization](docs/research/android-native-area-optimization.md)): bit-identical outputs, 2-min emulator total dropped 339.33 s -> 278.93 s. Full emulator validation ([report](docs/research/android-native-area-full-video.md)): 2,100.003 s rallies / 2,458.964 s total, 37 intervals, 0 missed, **87.90% / 99.26% / 93.23%** (`2 s` pad). Legacy-only full emulator comparison ([report](docs/research/production-emulator-full-comparison.md)): 1,510.506 s (point) vs. 2,083.872 s (Java area) vs. 1,572.423 s (native area, exact boundary/score match).
  - Shared AV/MobileNet decoding on emulator ([report](docs/research/android-shared-video-decoding.md)): identical tensors/37 rallies/87.90% / 99.26% / 93.23% F1; total time 2,458.964 s -> **1,448.682 s**.
  - Optimized physical Pixel run ([report](docs/research/pixel-shared-video-decoding.md), wirelessly charging, light thermal): **62.119 s** (2-min) and **643.055 s** (full video; rallies ready **449.292 s**), 37 rallies, 0 missed, exact tensor/decision match to earlier corrected Pixel output.
- **Browser WebGPU portability ([report](docs/research/distilled-large-browser-experiment.md)):** ONNX Runtime Web 1.22.0 WebGPU fails the `Einsum` regional pool; the portable `Reshape`/`Transpose`/`MatMul` export keeps identical weights, TCN, scaler, and decoder (original WASM graphs remain valid).

## Report-only trained studies

Studies that fit temporary/fold-local heads without shipping standalone artifacts:

| Study | Features & fit set | Comparison & change | Outcome |
| --- | --- | --- | --- |
| [Audiovisual v2 ablation](docs/research/audiovisual-feature-ablation-2026-08-11.md) | `F90` fold-local; `GOLD-DEV8` | Dropped feature groups vs. full `F90` | Produced targeted-pruned diagnostic; not promoted. |
| [Multiscale transition & interactions](docs/research/feature-experiment-order-execution-2026-08-12.md) | `F90` + 0.5/1/2/4/8 s summaries + 7 interactions; `GOLD-DEV8` | vs. `F90` and component selectors | 1,084-input dev winner; research only. |
| [Rectangle court-relative](docs/research/feature-experiment-order-execution-2026-08-12.md) | Court-relative grid reductions; `GOLD-DEV8` | Orientation-invariant & fixed-endline vs. transition ref | Rejected. |
| [Multistate & follow-ups](docs/research/multistate-followup-execution-2026-08-12.md) | Fold-local DEAD/SETUP/SERVE/LIVE + transitions; `GOLD-DEV8` | Multistate vs. transition winner | Research only. |
| [High-res MobileNetV2](docs/research/feature-experiment-order-execution-2026-08-12.md) | Frozen 1 Hz projected crop embeddings; `GOLD-DEV8` | Added 4 high-res crops to transition ref | Rejected in all dev groups. |
| [Component selector v1/v2](docs/research/feature-experiment-order-execution-2026-08-12.md) | Fold-local diagnostic selectors; `GOLD-DEV8` | v2 standardized diagnostic vs. full ref | Diagnostic only. |
| [DINOv2 temporal dev study](docs/research/dinov2-temporal-execution-2026-08-13.md) | Frozen DINOv2 ViT-S/14 + AV boundary heads; `GOLD-DEV8` | vs. transition ref | Passed dev gate; no checkpoint published, test closed. |
| DINOv2 no-beach sensitivity | Same; fit `GOLD-NB-T4`, sel `GOLD-V2` | Removed beach from training | Research only; no checkpoint. |

(The ball-presence pilot only evaluated a third-party YOLOX detector and trained no VolleySplice model after detector gates failed.)

## Source video catalog

Resolve every stable ID below through the external private manifest and ledger at runtime; verify content hashes when rebuilding (historical manifests did not always record hashes).

- **Early excerpts & pilot clips:** `v0-beach-JXM`, `v0-grass-qpd`, `v0-indoor-9lc`, `v0-grass-rSs`, `v0-test-indoor-tds`, `pilot-beach-JXM`, `pilot-beach-ey`, `pilot-grass-Dm`, `pilot-grass-GYU`, `pilot-grass-qpd`, `pilot-grass-rSs`, `pilot-indoor-9lc`, `pilot-indoor-Y9`, `pilot-test-indoor-tds`
- **Fully labeled proxy recordings:** `beach-beach-source-02`, `beach-beach-source-01`, `grass-grass-source-04`, `grass-grass-source-01`, `grass-grass-source-09`, `grass-grass-source-10`, `indoor-indoor-source-01`, `indoor-indoor-source-07`, `test-indoor-indoor-source-05`
- **Intake & corrected-feedback recordings:** `grass-grass-source-03`, `grass-grass-source-05`, `indoor-indoor-source-06`, `indoor-indoor-source-04`, `indoor-indoor-source-08`, `recording-033`, `recording-029`, `recording-027`, `recording-034`, `recording-032`

## Source-set definitions

Only **Fit** members affect learned weights; **Selection** and **Protected test** sets remain strictly separate.

| Set | Members and role |
| --- | --- |
| `V0-T3` | Fit: `v0-beach-JXM`, `v0-grass-qpd`, `v0-indoor-9lc` |
| `V0-NB-T2` | Fit: `v0-grass-qpd`, `v0-indoor-9lc` |
| `V0-V1` | Selection: `v0-grass-rSs` |
| `V0-TEST1` | Protected test: `v0-test-indoor-tds` |
| `PILOT-T6` | Fit: `pilot-beach-JXM`, `pilot-beach-ey`, `pilot-grass-GYU`, `pilot-grass-qpd`, `pilot-indoor-9lc`, `pilot-indoor-Y9` |
| `PILOT-NB-T4` | Fit: `pilot-grass-GYU`, `pilot-grass-qpd`, `pilot-indoor-9lc`, `pilot-indoor-Y9` |
| `PILOT-V2` | Selection: `pilot-grass-Dm`, `pilot-grass-rSs` |
| `PILOT-TEST1` | Protected test: `pilot-test-indoor-tds` |
| `GOLD-T6` | Fit: `beach-beach-source-02`, `beach-beach-source-01`, `grass-grass-source-01`, `grass-grass-source-09`, `indoor-indoor-source-01`, `indoor-indoor-source-07` |
| `GOLD-NB-T4` | Fit: `grass-grass-source-01`, `grass-grass-source-09`, `indoor-indoor-source-01`, `indoor-indoor-source-07` |
| `GOLD-V2` | Selection: `grass-grass-source-04`, `grass-grass-source-10` |
| `GOLD-DEV8` | Dev folds only: `GOLD-T6` + `GOLD-V2` (each held source group excluded from its fold fit) |
| `GOLD-TEST1` | Protected test: `test-indoor-indoor-source-05` |
| `ENV1-GRASS6` | Fit: `grass-grass-source-04`, `01`, `09`, `10`, `03`, `05` |
| `ENV1-INDOOR2` | Fit: `indoor-indoor-source-01`, `07` |
| `ENV1-ALL8` | Fit: `ENV1-GRASS6` + `ENV1-INDOOR2` |
| `ENV2-INDOOR5` | Fit: `ENV1-INDOOR2` + `indoor-indoor-source-06`, `04`, `08` |
| `ENV2-ALL11` | Fit: `ENV1-GRASS6` + `ENV2-INDOOR5` |
| `FEEDBACK16` | Fit: `ENV2-ALL11` + `recording-033`, `029`, `027`, `034`, `032` |
| `SIDE4` | Fit: `beach-beach-source-02`, `beach-beach-source-01`, `grass-grass-source-01`, `grass-grass-source-09` |
| `SERVSIDE-NB26` | Frozen (`private-reference-0226`): 968 reviewed true non-beach serves (480 near / 488 far), 26 recordings, 8 source groups (`source-group-002`, `003`, `005`, `007`, `009`, `010`, `012`, `013`). Outer/inner folds exclude held groups. The original centered refits used all 968 after policy selection. Protected, unclear/not-serve, beach, and excluded intervals omitted. |
| `SERVSIDE-JOINT24` | The 902 fit-eligible rows of `SERVSIDE-NB26` in 24 recordings. Two inference-only recordings contribute 66 rows to development reporting and zero to fitting or confidence calibration. |
| `SIDE3-NO-BLUR` | Counterfactual fit: `beach-beach-source-01`, `grass-grass-source-01`, `grass-grass-source-09` (`beach-source-02` removed) |
| `SIDE-V2-T5` | Fit: `recording-028`, `029`, `032`, `030`, `031` |
| `SIDE-V2-V2` | Selection: `recording-035`, `033` |
| `SIDE-V2-E4` | Confirmation eval: `recording-026`, `027`, `034`, `036` |
| `SIDE-V3-T6` | Fit/selection: `beach-beach-source-01`, `grass-grass-source-02`, `06`, `01`, `05`, `09` |
| `SIDE-V3-V4` | Threshold/decoder selection: `grass-grass-source-03`, `04`, `08`, `10` |
| `SIDE-V3-E11` | Retrospective eval: all 11 indexed recordings in `FROZEN_RECORDING_SPLIT` (source-disjoint from T6/V4) |

## Rebuild checklist

1. Resolve every source-set ID and verify its content hash.
2. Verify label/ignored-interval revision and split role—never touch a protected test split during model selection.
3. Rebuild exact ordered features under the artifact's feature profile.
4. Reproduce preprocessing, targets, class/hard-negative weights, seed, optimizer, and calibration.
5. Record both weight and full-artifact hashes (state clearly when an alias reuses weights vs. a fresh refit).
6. Evaluate rally models with [`F1_padP_coreR`](docs/model-ranking-metric.md) across all four padding cases on the declared dev scope. Evaluate selective serving-side heads by accepted precision, both-side/source guards, wrong auto answers, and review rate (not padded rally F1).
7. Register the new row here in the same change, including predecessor, change, reason, and disposition.
