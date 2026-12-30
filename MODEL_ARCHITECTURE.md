# VolleySplice model architecture

VolleySplice runs neural rally detection, temporal decoding, serving-side classification and side-switch detection on device. The historical sections document earlier project formats and research baselines.

- Feature formulas and profiles: [`FEATURE_PIPELINE.md`](FEATURE_PIPELINE.md)
- Trained artifacts, datasets, hashes, and lineage: [`MODELS.md`](MODELS.md)
- Optional web analysis after review: [Match Insights architecture](#match-insights-architecture)

Editor UI, project storage, playback, decoding, and MP4 export live in the client READMEs (`prod/README.md`, `android/README.md`, `ios/README.md`).

## Distilled Large neural rally path

New web, Android and iOS projects default to **Maximum coverage** (highest recall). **Balanced** prioritizes F1. Each run executes only the selected rally model.

The following table describes model selection in this source tree. Deployment and mobile release qualification are tracked separately.

| Client and rally option | Serving-side model |
| --- | --- |
| All three platforms, any rally option on compatible video | [`serving-side-joint-v1`](#player-and-ball-serving-side-model) |
| All three fallbacks, Maximum coverage | `serving-side-centered-recall-v1`, paired with `distilled-large-recall-v1` |
| All three fallbacks, Balanced | `serving-side-centered-f1-v1`, paired with `distilled-large-f1-v1` |

```text
Video -> 2 Hz 224-pixel image encoder -> four 960-value regional pools
AV104 -> 4 Hz ranked AV values        -> 112-column frozen scalar normalization
                 aligned tokens + eight quality/age/availability values
                                       |
                               3,952 values per tick
                                       |
                            FP32 four-head temporal CNN
                                       |
                          selected frozen rally decoder
                                       |
                        core rallies -> score specialists
```

### Key neural inference details

- **Temporal window & heads:** The TCN processes 128 core ticks with 62 ticks of context on each side and outputs four sigmoids: `live`, `start/serve`, `end`, and `keep`.
- **Frozen decoders:**
  - **Maximum coverage (highest recall):** 0.5 s smoothing, entry threshold `0.2`, minimum duration `1 s`, boundary refinement enabled.
  - **Balanced (highest F1):** 1 s smoothing, entry threshold `0.9`, minimum duration `0.25 s`, boundary refinement disabled.
  - The apps never retune thresholds against the user's video. Export padding and short-gap joining happen later in the editor, separate from core rally boundaries.
- **Atomic switching.** Changing models swaps the image encoder, TCN weights, scalar normalizer and decoder together, along with the paired serving-side bundle where applicable. Because Recall and F1 encoders have different weights, their image embeddings cannot be reused across choices. The joint serving model has its own detectors but still depends on the selected rally starts. See [the bundle manifests](models/distilled-large/README.md) and [the production feature contract](FEATURE_PIPELINE.md#production-profile).
- **iOS execution:** iOS runs the portable regional-pooling graph with FP32 tokens on CPU via ONNX Runtime 1.24.2, keeping the same frozen weights and decoders. GPU, Core ML, and Neural Engine providers still need physical-device validation (simulator benchmarks don't measure real mobile speed).
- **Score tracking.** The serve heads supply independent gate evidence. The 34-input switch fallback uses state traces. The player switch model uses rally boundaries and appearance. A failed rally model reports an error. Serving and switch fallbacks operate separately.

## Audiovisual score evidence

Two three-head bundles supply rally, serve and dead-state evidence to score tracking. The [original Android serving specification](docs/serving-side-score-tracking-android-spec.md) describes the fixed-flight baseline and independent hybrid gate. The apps no longer combine these bundles into a rally detector or generate suppression suggestions.

## What the models look for

Every 250 ms (4 Hz), VolleySplice computes low-resolution video and audio signals:

- Motion magnitude and active court fraction
- Whether motion spreads across multiple court regions
- Motion onset, collapse, and synchronized stand-down
- Shifts in player-relative motion location and spread
- Raw camera motion vs. residual motion after camera compensation
- Frame difference, optical flow, brightness, sharpness, obstruction, and visibility
- Contact-like audio transients, repeated live-play onset cadence, and post-play cadence collapse
- Frequency-band energy relative to the recording's background noise

The fixed-flight serving-side branch measures court-end residual flow and concentrated post-contact motion across launch, early-flight, and late-flight phases to infer `near` vs. `far` even when the server is partly offscreen. The centered serving variant adds image embeddings from `-3 s` to `+3 s` around the anchor plus 12 raw phase-quality values. The [joint model](#player-and-ball-serving-side-model) uses explicit player and ball detections.

All of these are statistical cues rather than semantic rules: a sharp sound isn't always a serve, and court motion isn't always live play. Confusing dead time (walking, chasing balls, switching sides, lining up to serve) is explicitly represented in training and evaluation.

## Feature pipeline overview

### Shared audiovisual path (legacy heads)

```text
Video sampled at 4 fps and reduced to 192x108
                |
                |-- 73 appearance and motion features
                |--  4 temporal-motion features
                `-- 27 audio features
                          |
                     104 base features
                          |
          whole-game-window percentile normalization
                          |
           context at -2s, -1s, 0s, +1s, and +2s
                          |
                     520 model inputs
```

At time `t`, the model sees `t - 2s`, `t - 1s`, `t`, `t + 1s`, and `t + 2s`—enough to capture sequences like `quiet setup -> serve transient -> distributed motion -> motion/audio collapse`.

Most columns are converted to percentile ranks within the game window so the model is less sensitive to exposure, camera distance, background noise, and absolute motion scale. Signals whose raw magnitude matters (like visibility and camera-response quality) keep their raw values.

Reference code: [`prod/src/lib/on-device/feature-schema.ts`](prod/src/lib/on-device/feature-schema.ts) and [`prod/src/lib/on-device/feature-math.ts`](prod/src/lib/on-device/feature-math.ts).

### Candidate-conditioned serving-side branch

The fixed-flight and centered fallback heads share the following branch. The [joint serving path](#player-and-ball-serving-side-model) has its own inputs.

```text
Saved rally/serve anchor and ROI
             |
             |-- 8-frame court-flow window -> 82 values
             `-- 9-frame 192x108 affine-compensated 4x6 flight window -> 155 values
                                      |
                  tied percentile ranks within the recording
                                      |
                         237 ordered visual inputs
                                      |
            fixed-flight v3, or neural serving fusion below
```

The 82 court-flow values summarize near/far residual flow across pre/contact/post phases and their differences. The 155 flight values capture grid energy, vertical flow, centroid/spread, entropy, connected-component concentration, direction/divergence, and phase-to-phase trajectory deltas. No audio or human visibility labels are used. These 237 features are separate from F104/520; serve-head scores and ensemble agreement are used only in the downstream gate, not as inputs to the side classifier. Exact formulas live in [`FEATURE_PIPELINE.md`](FEATURE_PIPELINE.md).

### Optional web side-switch branch

```text
Production range boundaries + retained internal dead-state peaks
                              |
       two seven-frame 256x144 comparison windows -> V5 visual22
                              |
            both production bundles -> production state10
                              |
                 candidate kind + generator score2
                              |
                    34 ordered runtime inputs
                              |
        union34 logistic score -> adjacent NMS -> post-six cost
```

On web, serving-side and side-switch timestamps are unioned and decoded in a single sequential video pass, converting each requested timestamp into that model's exact pixel format before running extraction and inference independently. Sharing the decode pass saves time without changing features, caches, or outputs. Centered serving also consumes the rally encoder's 2 Hz image tokens, reusing in-memory buffers during a fresh run or running a separate sequential encode pass when rerun later.

## Legacy three-head rally bundles

Each legacy bundle has three independent, class-weighted logistic-regression heads, each with one bias and 520 weights:

```text
score = sigmoid(bias + sum(standardized_feature[i] * weight[i]))
```

There are no hidden layers, convolutions, recurrence, or attention. Decoding and feature extraction dominate runtime, so linear heads keep mobile CPU inference nearly free.

| Head | Training target | Role |
| --- | --- | --- |
| Rally | Sample is during live play | Produces primary and permissive rally intervals |
| Serve | Sample is near serve-ball contact | Anchors rally starts and helps rescue short rallies |
| Dead state | Sample is a transition out of live play | Refines proposed rally ends |

Raw sigmoid scores are uncalibrated evidence, not true probabilities.

## Legacy temporal decoding

The heads score every 250 ms tick. The decoder turns those traces into rally intervals:

1. Smooth the rally trace over 2 seconds.
2. Enter live play at `0.50` and stay live until it drops below `0.45`.
3. Bridge internal gaps up to 1.5 seconds.
4. Require normal live runs to be at least 3 seconds long.
5. Keep very short runs if they are at least 0.25 seconds long and peak at `>= 0.90`.
6. Detect serve peaks at `>= 0.85` with at least 10 seconds between peaks.
7. Use serve peaks to anchor or rescue permissive rally candidates.
8. Use strong dead-state evidence to trim the proposed end within the end window (or leave it untouched if no qualifying transition occurs).

Code: [`prod/src/lib/on-device/model.ts`](prod/src/lib/on-device/model.ts) and [`android/app/src/main/java/com/volleycut/nativeanalysis/ModelRunner.java`](android/app/src/main/java/com/volleycut/nativeanalysis/ModelRunner.java).

## Historical recall-safety ensemble

The retired ensemble combined both three-head bundles on the same feature matrix. Older projects retain these agreement values.

| Model | Role |
| --- | --- |
| `model-1ca43e38eefc` | All-labels v2; trained on 6 grass + 5 indoor recordings including walking and ball-retrieval hard negatives |
| `model-9c92b8e9333f` | Previous production; kept because it still catches some rallies the newer refit misses |

Both bundles share the same architecture and decoder structure with different weights. Overlapping intervals are unioned:

- Supported by both models -> `both-models`
- Found only by all-labels v2 -> `all-labels-v2-only`
- Found only by previous production -> `previous-production-only`
- One-model-only clips stay included, with displayed confidence capped at `0.49` so the editor flags them for human review.

Disagreement never auto-deletes footage; it biases toward recall and surfaces uncertain clips for review. Code: [`prod/src/lib/on-device/ensemble.ts`](prod/src/lib/on-device/ensemble.ts).

## Historical false-positive suppression specialist

The retired ensemble could also run `suppression-overlap-exclusion-retrained` (a single logistic head over the same 520 inputs). It is trained to flag false-positive dead time emitted by the ensemble—ball retrieval/tossing, walking between points, side switches, and other reviewed dead-time mistakes—against human rally samples.

Its score is smoothed over 1 second and decoded with `0.75` enter / `0.65` exit thresholds, `0.5 s` minimum duration, and `0.5 s` gap bridging.

A **one-model-only eligibility gate** protects real rallies: suppression can only suggest cuts inside spans supported by a single rally model. Spans supported by both models are off-limits (removing this gate boosted aggregate precision in testing but cut too much real play).

| Policy | How eligible spans are built | Effect |
| --- | --- | --- |
| No suppression | Disabled | Default and safest |
| Conservative | Agreement components padded by `2.0 s`, joined below `0.5 s` | Maximum protection near cross-model support |
| Balanced | Agreement components padded by `1.5 s`, joined below `0.5 s` | Middle ground |
| Aggressive | Raw overlap-connected agreement components | Most one-model-only footage eligible |

Every suggestion is reviewable and reversible. Accepting a suggestion removes the whole affected rally by default, with an option to cut only the veto region. Suppression is a review-assisted veto, not a fourth rally vote.

The [replay code and weights](scripts/legacy-replay/) are for historical comparisons only. Older projects retain their saved decisions and suggestions.

## Side-switch specialist evolution and production use

Side-switch detection is separate from rally detection. The earlier research treated indoor matches as no-switch and excluded them from model selection. In the apps, the switch setting controls whether to run the [player appearance model](#player-appearance-and-switch-fallback). The research history below describes the 34-input fallback.

- **v2 (`side-switch-specialist-v2`):** Class-balanced logistic head on 34 inputs (17 adaptive near/far and derived appearance features + 17 missingness flags) with unsupervised global-then-local court-depth calibration. Its optional Viterbi parity decoder tuned all temporal weights to zero on validation (making it an exact no-op). Beats v1 in ranking, but 20.45% precision is too low for automation; research/review only. ([report](docs/research/side-switch-specialist-v2-2026-08-20.md))
- **v3:** Detector-free 12-input linear head over 192×108 frames with a re-anchored seven-point cadence decoder (margins ±1 to ±4, monotonic 1:1 assignment for overlapping ±4 windows, capped at 6 per set). Failed source-held-out evaluation at 7.59% exact-gap F1 (±4 identical); research only. ([report](docs/research/side-switch-specialist-v3-2026-08-20.md))
- **v4:** Same cadence decoder, upgraded visuals—seven 256×144 frames per adjacent rally, net-height calibration from the first 7 rallies, vertical normalization, camera-translation alignment, and broad/tight palettes. Raised raw-phone exact F1 from 7.59% to 16.67%; still too weak, research only. ([report](docs/research/side-switch-specialist-v4-2026-08-20.md))
- **v5:** Isolates up to 6 player-like motion components per frame, builds near/far palettes from foot positions, and compares against team anchors from the first 3 rallies. Orientation weight again tuned to zero, but player isolation lifted raw-phone exact F1 to 27.85% (row AP 43.40%, precision 25.00%); research only. ([report](docs/research/side-switch-specialist-v5-2026-08-20.md))
- **v6:** Replaced motion blobs with a frozen 3.48 MB block-int8 MediaPipe person localizer (3 frames/rally across 4 overlapping tiles, pose-landmark torso palettes, online team-prototype updates; 29-input full head and 26-input fixed-prototype ablation). Row AP rose to 45.47%, but exact F1 dropped to 24.10% and ±2 F1 dropped to 40.96% (both variants picked the same 48 events). Not promoted; V5 stayed the strongest base visual extractor. (The 61-gap V5/V5-state/V6 proposal union is viewable in the dev review UI.) ([report](docs/research/side-switch-specialist-v6-2026-08-20.md))
- **V5 + production state:** Appended soft rally/serve/dead-state/agreement summaries (20 scalars) from the shipped bundles; validation chose original V5 visuals + 10 state/gating inputs, raising exact F1 to 30.14%. Hard gates and V6 variants failed, and the suppression head was quarantined because it was trained on side-switch positives. ([report](docs/research/side-switch-production-state-experiment-2026-08-20.md))
- **No-cadence diagnostic:** Kept exact V5/V5-state weights and dropped the re-anchored seven-point cadence decoder in favor of thresholding every gap independently. Kept all 11 cadence TPs and recovered 17 more (exact recall 31.43% -> 80.00%, F1 30.14% -> 44.44%), while proposals jumped 38 -> 91. Proved cadence re-anchoring was hurting recall. ([report](docs/research/side-switch-v5-no-cadence-2026-08-20.md))
- **Peak + soft-count cleanup:** Compared 8 cadence-free post-decoders (adjacent/time NMS, soft post-six logit penalty, and a 19-input production-context auxiliary head excluding raw gap duration). Historical validation picked peak+context (91 -> 60 proposals, flat 44.21% exact F1); after exhaustive review, adjacent-gap suppression + a `0.25` post-six logit penalty (no context weight) reached 44.64% end-to-end pooled F1 with 62 proposals and served as the former winner until 2026-08-23. ([report](docs/research/side-switch-v5-peak-cleanup-2026-08-20.md))
- **Full-video marker audit:** Exhaustive review showed only 33 of 50 true switches fell inside any existing gap even with ±4 s tolerance (capping recall at 66%). The no-cadence head's 22 misses split into 17 missing candidates and 5 decoder misses—showing candidate generation had to look inside long ranges too. ([report](docs/research/side-switch-full-video-marker-audit-2026-08-21.md))
- **Full-trace candidate union (`side-switch-full-union-ranker-v1`):** Expanded candidates to all 624 adjacent production boundaries plus 80 strong internal dead-state peaks (`>= 0.98`), raising ±4 s coverage to 46/50. Boundaries compare whole adjacent rallies; internal peaks at `t` compare `[t-4, t-1]` vs. `[t+1, t+4]` inside the same range. All 42 stored features match the 352 legacy rows exactly. Nested recording LOO over 32-input and 34-input logistic heads reached 50.94% ±4 s F1 (27 TP, 29 FP, 23 FN, 56 proposals) using adjacent NMS and a `0.5` post-six penalty; refitting a continuity veto regressed to 49.52% and was rejected. ([report](docs/research/side-switch-full-union-ranker-2026-08-23.md))
- **Imbalance, internal penalty, and expanded-candidate diagnostics:**
  - Square-root class balancing cut 2 FP at unchanged TP (50.94% -> 51.92% F1); robust-logit/percentile transforms failed, and a symmetric no-switch head proved numerically identical to `1 - P(switch)`. ([report](docs/research/side-switch-imbalance-calibration-2026-08-23.md))
  - An internal-peak logit penalty nudged nested F1 from 53.47% to 54.90%, but 6/11 folds picked zero penalty and it killed the only correct internal TP—rejected. ([report](docs/research/side-switch-internal-peak-penalty-2026-08-23.md))
  - Lowering the internal dead-state threshold (`0.98 -> 0.80`) and spacing (`14 s -> 10 s`) grew internal candidates from 80 to 228 (100% coverage) but crashed nested ±4 s F1 to 42.74% (1/13 internal TPs)—rejected. ([report](docs/research/side-switch-expanded-internal-candidates-2026-08-23.md))
- **Hard-negative mining (web fallback):** Kept the exact 704-candidate graph. Training fits an initial square-root-weighted head, upweights each recording's top scoring labeled negatives, and refits. Nested selection reached 54.00% ±4 s F1, and fixed `union34/top-2/2×` reached **56.86%**—promoted as the research winner and shipped as the web score-tracking fallback with zero extra inference cost. ([report](docs/research/side-switch-hard-negative-winner-promotion-2026-08-23.md))
- **Later rejected follow-ups:** Within-recording pairwise ranking (+7 FP, nested F1 regressed; [report](docs/research/side-switch-pairwise-ranking-2026-08-23.md)), 13-feature recording-reliability ridge threshold offsets (all 11 outer folds chose zero, fixed offsets traded 1 TP for >= 6 FP; [report](docs/research/side-switch-recording-reliability-2026-08-23.md)), focal and effective-number losses (no outer F1 gain; [report](docs/research/side-switch-rare-event-losses-2026-08-23.md)), soft `+0/+1/+2` latent-count cadence priors (both exact and uncertain hazards regressed; [report](docs/research/side-switch-soft-score-prior-2026-08-23.md)), and a separate internal-peak specialist head over 228 expanded peaks (no held-out internal TP added; dropping the internal branch entirely removed 4 FP and 1 TP and stays an unpromoted precision option; [report](docs/research/side-switch-internal-specialist-2026-08-23.md)).

### Player appearance and switch fallback

The [Android](android/app/src/main/java/com/volleycut/nativeanalysis/PlayerSwitchInference.kt), [web](prod/src/lib/on-device/player-switch-model.ts) and [iOS](ios/Sources/VolleyCore/PlayerSwitch.swift) implementations share the 2 Hz player detector with serving. Switching adds an appearance descriptor to each player observation and compares groups of rallies across each eligible gap. A frozen eight-input logistic head selects adjacent boundaries at probability ≥0.35. It uses no supplied team identities or switch labels at inference. [Input construction and eligibility](FEATURE_PIPELINE.md#production-browser-side-switch-pipeline) and [validation limits](docs/research/serving-side-android-timing-2026-12-21.md) describe why the control remains optional.

### Side-switch fallback contract

```text
existing production range union + 4 Hz rally/dead-state traces
                              |
       624 adjacent boundaries + deadState>=0.98 internal peaks
                              |
        seven 256x144 frames in each of two candidate windows
                              |
          V5 visual22 + production state10 + candidate metadata2
                              |
        stored impute/mean/scale -> 34-input logistic classifier
                              |
 threshold 0.3988497395 -> candidate-index NMS -> post-six logit cost
                              |
                   team-side switch proposals
```

- **Windows & features:** Boundaries compare the full ranges before and after the gap; internal peaks compare `[t-4, t-1]` vs. `[t+1, t+4]` inside the containing range. Visuals use recording net calibration, court normalization, translation alignment, motion-weighted HSV palettes, and motion-component player proposals (22 features), plus 10 production rally/dead-state gap summaries and 2 metadata values (candidate kind and generator score).
- **Decoder:** Sorts by score, keeps candidate indices at least 2 apart, applies no penalty to the first 6 outputs, and subtracts `0.5` logits for each additional output. No cadence, re-anchoring, time-distance NMS, or hard cap. Excludes serve-anchor features, suppression, recording reliability, expanded union, internal specialist, and boundary-only ablations.
- **Browser fallback:** Pinned in [`side-switch-current-research-winner-production-port-v1.json`](data/side-switch-current-research-winner-production-port-v1.json). Runs when enabled and player-based scoring is unavailable. The two earlier models share one sequential pass if both are needed. Device profiling and independent exhaustive validation are still needed.

## Player and ball serving-side model

For new scoring runs on full-frame, unrotated 16:9 video at least 224×126,
Android, web and iOS use [`serving-side-joint-v1`](models/serving-side/README.md) with
Maximum coverage and Balanced. The joint model depends on candidate timings.
It has no input for a player's identity, team-switch decision, court
assignment, score or rally encoder embedding.

```text
merged rally starts
    ├─ player boxes at 2 Hz ── formation and motion ─────────┐
    └─ ball peaks at 10 Hz ── two independent trajectories ─┤
                 per-window features + whole-video ranks ──┘
                    ├─ primary joint head → accept or defer
                    └─ shifted joint head → resolve deferrals or review
                                         ↓
                      independent serve gate + recovery checks
```

The [feature pipeline](FEATURE_PIPELINE.md#player-and-ball-serving-features)
builds 758 inputs per head. Each head applies a frozen affine transform
to clipped standardized values, then a sigmoid. Predict near for
`pNear >= 0.5`, far otherwise. Accept if `max(pNear, 1 − pNear)` reaches
that head's [registered cutoff](models/serving-side/joint-v1/manifest.json).
The primary head reads a two-second ball window starting half a second
before the anchor. The second head moves the window and its phases half
a second later. Keep every accepted primary call. Consult the shifted
head only on primary deferrals. A double deferral retains the primary
probability and marks the side for `side-score` review. Serve evidence
and recovery reasons still apply independently.

The detectors supply both heads. A single set of ball peaks supports
both trajectory fits, and player boxes can also support team-switch
analysis. Form both sets of ranks over all candidates before deciding
which calls need the second head. This makes the model an offline scorer.
The second stage saves reviews, while ball detection is still required at
every candidate. See [training and limits](MODELS.md#joint-player-and-ball-serving-side-model)
and [Android measurements](docs/research/serving-side-android-timing-2026-12-21.md).

### Compatibility and fallback

The [Android scoring coordinator](android/app/src/main/java/com/volleycut/nativeanalysis/ScoreSpecialistInference.kt)
uses the previous serving path when video geometry is unsupported, there
are no candidate starts, player evidence is unavailable for the recording
or joint inference fails. Maximum coverage and Balanced then use their own
encoder-matched centered heads. The stored
model ID and feature version identify the path that actually ran. A joint
review stays a review. Individual deferrals never request a third opinion
from an older classifier. Cancellation stops processing.

The [web coordinator](prod/src/lib/on-device/score-specialists.ts) makes this decision separately for serving and switches. It checkpoints valid outputs and only samples earlier-model frames for missing stages. The [web build](prod/scripts/prepare-neural-assets.mjs) verifies the same graphs and weights against the joint manifest. The [iOS coordinator](ios/App/ScoreAnalysis.swift) selects the same heads and independently retries missing stages. The [iOS detector](ios/App/JointVideo.swift) computes six input planes in native code and runs the original convolutions and peak decoder in ONNX Runtime. The [Swift model](ios/Sources/VolleyCore/JointServingModel.swift) computes both recording-wide rank matrices and passes the chosen probabilities to the existing serve gate. See [platform timings](docs/research/serving-side-platform-timing-2026-12-22.md).

## Web temporal serving-side heads

For the web serving fallback, **Maximum coverage** and **Balanced** each pair with their own frozen DINO-distilled MobileNetV3-Large encoder and centered serving bundle (same architecture, distinct encoder and serving weights). [The web serving manifest](models/serving-side/web-manifest.json) pins the rally model ID, encoder ONNX and weight hashes, serving graph hash, three seed checkpoints, and per-side cutoffs. Loading verifies the catalog, encoder pairing, and graph bytes.

```text
Selected encoder: 13 samples at anchor + [-3, -2.5, ..., +3] seconds
       four 960-value tokens + validity / relative time / sample offset
                              |
                FP32 window [batch, 13, 3843]
                              |
          subtract each token channel's valid-frame window mean
                              |
   per-token LayerNorm -> shared 960-to-16 projection -> ReLU -> mask
                              |
           64 projected values + three time/validity scalars
                              |
      64-wide temporal CNN, kernel 3, residual dilations 1 / 2 / 3
                              |
                     center-tick 64 values
                              |                   237 specialist ranks
                              |                  + 12 raw phase-quality values
                              |                   fitted scaling -> 249-to-32 ReLU
                              +-------------------------+
                                        |
                              96-to-64-to-2 correction
                                        |
              bounded residuals + frozen 237-input logistic base
                                        |
                         two logits per seed: far, near
                                        |
                   all three seeds accept and agree, or review
```

### Mechanics and decision rule

- **Ensemble & inputs:** Three seeds (`3407`, `1729`, `20260918`), each using its epoch-5 all-development refit with its own logistic base and scaler (not the legacy fixed-flight v3 weights). Inputs combine the 237 tied recording-candidate ranks with 12 raw phase-quality values (`energyMean`, `activeFraction`, `smallComponentEnergyFraction`, and `|flowY|` across launch, early, and late phases). No audio or serve-head score is fed in.
- **Sampling & runtime:** Image tokens are FP16-rounded then stored as FP32. Sampling uses the global 0.5-second grid (ties go to the earlier sample, 0.25 s tolerance); out-of-range slots are masked and the center frame must be valid. Window centering happens inside the ONNX graph over valid frames only, and the temporal CNN uses both past and future frames (offline, non-causal). The graph outputs `[batch, 3, 2]` logits and runs on ONNX Runtime WASM in batches of up to 8 candidates—even when the image encoder uses WebGPU.
- **Evidence & three-seed consensus:** For each seed with logistic base `b` and residual correction `r`, logits are `[-b, b] + 3*tanh(r) - log(49)` (trained with a 49× false-acceptance penalty plus bounded-residual regularization). At inference, the two sigmoids represent cost-transformed evidence: their ratio picks `near` or `far`, and that side's evidence must clear the seed's frozen cutoff. Automatic acceptance requires all three seeds to accept the same side; otherwise the candidate keeps its side guess with a `side-score` review flag. Stored `nearProbability` is the mean of the three routing ratios—neither it nor the evidence score is a calibrated correctness probability.

### Evaluation scope and limits

The shipped policy targets **98% accepted precision** (95% and 99% were research comparisons, not runtime options; neither 99%-target policy actually hit 99% pooled precision).

In nested source-held-out evaluation across 968 reviewed true non-beach serves (26 recordings, 8 source groups):

- **Maximum coverage:** **98.79%** accepted precision, **23.04%** review rate (9 wrong automatic answers)
- **Balanced:** **98.53%** accepted precision, **22.73%** review rate (11 wrong automatic answers, including all 9 errors made by Maximum coverage)

Caveats: review rate divides by all 968 serves, and these numbers come from reused development comparisons on corrected anchors before the serve gate. They don't guarantee 98% on every recording or prove end-to-end performance on fresh production rally candidates and untouched sources.

Historical research reports ([Maximum coverage](docs/research/serving-side-precision-iterations-results-2026-10-14.md), [Balanced](docs/research/serving-side-balanced-precision-results-2026-10-14.md)) predate the web integration. [Export validation](models/serving-side/export-validation.json) verifies all 968 cached rows per encoder with zero acceptance differences and max logit error `2.87e-6` (native ONNX) / `3.82e-6` (pinned Web WASM under Node)—checking numerical parity, not browser video decoding or fresh-video accuracy.

Code: [`export-neural-serving-side-runtime.py`](scripts/export-neural-serving-side-runtime.py), [`neural-serving.ts`](prod/src/lib/on-device/neural-serving.ts), [`neural-serving-model.ts`](prod/src/lib/on-device/neural-serving-model.ts).

## Fixed-flight serving-side reference and hybrid serve gate

`serving-side-fixed-flight-v3` superseded the 38-input v1 baseline. The centered heads reuse its extractor and gate. At a source-aligned anchor, the classifier maps 237 tied recording ranks to a near-side score.

```text
filled[i] = feature[i], or the fitted median when missing
z[i]      = (filled[i] - fitted_mean[i]) / fitted_scale[i]
score     = sigmoid(clamp(bias + sum(z[i] * weight[i]), -30, 30))
side      = near when score >= 0.4783744762021848, otherwise far
```

- Class-balanced linear model: 237 weights, 1 bias, L2 `0.1`, identity calibration, fingerprint `85bc3325fbd43abba6ba3726ac091dc6a3a1eafc68d63d979cb2a7450eb49e06`.
- Review band: scores in `[0.3121748736511044, 0.5028396703865513)` trigger human review; lower scores are automatic `far`, higher scores are automatic `near`.

### Hybrid serve gate (`serving-side-hybrid-serve-gate-v2`)

Both side architectures always produce a `near`/`far` estimate; `not-serve` decisions come from the separate hybrid gate:

```text
either production serve head >= 0.85 inside anchor +/- 1 second
    -> keep side estimate; decision source = serve-head

otherwise, anchor falls inside a selected neural rally
    -> keep side estimate; decision source = production-rally-recovery (mandatory review)

otherwise
    -> not-serve; decision source = none
```

- The gate never alters rally intervals or uses the side score to decide whether a serve happened. Side uncertainty and rally recovery are independent review flags.
- For neural rallies, web and Android keep unconfirmed starts as `review` serves with reason `neural-rally-recovery`. The selected side classifier runs on every valid rally. On web, the neural side policy replaces only the `side-score` review reason—`production-rally-recovery` and `neural-rally-recovery` still require review even when all three seeds agree, and existing `not-serve` verdicts stay intact. Within a matching cached model, saved neural `not-serve` entries can be recovered from stored side predictions without re-extracting features.
- Development metrics (1,027 correction-clean rows, 28 recordings, 9 source groups): leave-one-source-group-out balanced accuracy is **94.12%** source-group macro and **94.05%** pooled. On the 1,114-row corrected-label set, the hybrid gate shows **99.63%** serve precision and **98.01%** serve recall, cutting missed serves from 56 to 22 while adding 1 false serve (post-hoc assisted diagnostic, not held-out selection).

Code & lineage: [`MODELS.md`](MODELS.md), [`serving-side-model.ts`](prod/src/lib/on-device/serving-side-model.ts), [`serving-side.ts`](prod/src/lib/on-device/serving-side.ts), [`analysis/serving_side_v2.py`](analysis/serving_side_v2.py), [`analysis/serving_side_flight.py`](analysis/serving_side_flight.py), [`analysis/production_serve_gate.py`](analysis/production_serve_gate.py), and [v1 non-promotion report](docs/research/serving-side-specialist-v1-2026-08-20.md).

## End-to-end web inference, scoring, and export flow

```text
Decode audiovisual features and neural images
    -> selected encoder + TCN + frozen decoder
                         |
              core rally intervals
                         |
        2 Hz player observations on compatible footage
        (reuse fresh neural frames or sample the source)
               /                            \
        serving side                   optional team switches
        10 Hz ball triplets            player appearance
        near each rally start          across eligible gaps
               |                             |
        primary + shifted heads        eight-input gap score
               |                             |
        independent serve gate         selected gap midpoints
               |                             |
        editable serve markers         editable switch markers
                \                           /
       derive point winners from each following server
                               |
            human review and manual corrections
                               |
        add export padding and join short positive gaps
                               |
             preview or export MP4, optionally with score
```

When a specialist cannot produce evidence, only that stage uses its earlier model. Serving falls back to the selected encoder's centered ensemble. Switches fall back to the 34-input classifier. When both stages need fallback, they share a sequential decode over the requested timestamps. An intentional review or a scored game with zero selected switches is complete.

### Default draft settings and specialist lifecycle

- **Defaults:** `2 s` padding before and after each retained rally, overlapping/touching padded ranges merged, positive gaps `< 3 s` joined. Manual edits, ignored intervals, and any saved suppression overrides are applied before preview and export.
- **Caching & failure handling:**
  - Specialist candidates run after rally analysis before opening the editor (every included rally start is a serving anchor; side-switch candidates run only if enabled). Ignored ranges and disabled/suppressed rallies filter markers downstream without reprocessing video.
  - Serving results store 470 raw values per joint candidate or 237 for either fallback. The centered fallback uses matching encoder embeddings in memory or re-encodes the required frames. Switch results store eight values per scored player gap or 34 per fallback candidate.
  - Cache reuse checks model identity, feature and anchor contracts, and candidate IDs, bounds and agreement. Existing fixed-flight results keep their original provenance. Centered results require the matching encoder. Refreshing markers preserves manual serves, corrected sides, restored timestamps and replay flags.
  - A missing or mismatched neural serving bundle fails the specialist stage explicitly (never silently falling back to fixed-flight). On any specialist failure, the browser reports the error, opens the editor with completed rally results, refuses to save an invalid cache, and lets you rerun just the specialist pass once the source is connected.
- **Score reduction rule:** The first visible serve sets the initial server without awarding a point. Each subsequent serve awards the previous rally to the next server unless marked `review`, `replay`, or ignored. Team 1 starts `near` and Team 2 starts `far`; side-switch markers flip that mapping for serves at or after the switch. The final rally needs a manual following serve to award its point. (This is a deterministic product convention, not a learned score model.)

Code pointers:
- Web orchestration & specialists: [`production-inference.ts`](prod/src/lib/on-device/production-inference.ts), [`App.tsx`](prod/src/App.tsx), [`score-specialists.ts`](prod/src/lib/on-device/score-specialists.ts), [`specialist-frame-sampling.ts`](prod/src/lib/on-device/specialist-frame-sampling.ts), [`side-switch-model.ts`](prod/src/lib/on-device/side-switch-model.ts), [`side-switch.ts`](prod/src/lib/on-device/side-switch.ts)
- Web scoring & export: [`score-tracking.ts`](prod/src/lib/score-tracking.ts), [`score-overlay.ts`](prod/src/lib/score-overlay.ts), [`export.ts`](prod/src/lib/on-device/export.ts)
- Native clients: [`AnalysisEngine.java`](android/app/src/main/java/com/volleycut/nativeanalysis/AnalysisEngine.java), [`android/README.md`](android/README.md), [`ios/README.md`](ios/README.md) (check the native READMEs and [`MODELS.md`](MODELS.md) for current native serving integration status)

## Match Insights architecture

**Web beta.** Users can generate Match Insights in Rallies or Editor once
they have resolved all rally and serving-side decisions and kept at least
one rally. Skipping this step leaves the normal cutting, scoring and export
workflow unchanged. The [model registry](MODELS.md#match-insights-models)
lists the weights. The [feature contract](FEATURE_PIPELINE.md#match-insights-features)
defines the channel order, normalization and shared cache.

```text
Source media + match boundaries + reviewed changes of ends
  ├─ 10 Hz pose views → appearance → roster → player tracks
  ├─ grayscale motion and trajectories + 16 kHz audio
  └─ cached and missing ball detections ────────────────┐
                                                       │
Tracks + scene + player features + court membership     │
  → team graph → sequence and actor refinement          │
  → contact timing and reception checks ←───────────────┘
  → saved predictions, roster, tracks and ball peaks

Saved predictions + reviewed rally cores, serves and replays
  → action corrections → outcomes → named statistics and timeline markers
```

### Match boundaries and player identity

The [review planner](prod/src/designs/taste/replay-model.ts) resolves score
changes and side switches to a near-team schedule. A new match starts a
fresh roster and temporal context. When a recording starts a new match,
tracking starts at the recording cut even if the scoring marker is attached
to its first rally. A set in the same match keeps the roster.

The [automatic roster](prod/src/lib/on-device/replay-core/roster.ts)
estimates two, three, four or six players per team from persistent detections,
or uses the user's team size. It seeds letters from a clear lineup ordered by
court depth and horizontal position, then collects additional confident
reference boxes. [Identity matching](prod/src/lib/on-device/replay-core/identity.ts)
uses appearance, geometry and links between detections in both time directions.
Changing ends breaks motion links while retaining the player's appearance
examples. A letter is an estimate within the match. Similar clothing, poor
lighting, crowded views and occlusion can cause identity swaps.

### Contact inference and decoding

1. The [worker](prod/src/lib/on-device/replay-worker.ts) prepares the scene
   and per-player tensors for each identity hypothesis. The team graph
   scores chunks of 1,024 ticks with up to 96 context ticks on either side.
   Only the central predictions are retained. Primary contacts and blocks
   have independent timing and actor outputs so an attack and an opposing
   block can share a frame.
2. **Doubles, triples and fours** use one assignment. The [sequence decoder](prod/src/lib/on-device/replay-core/sequence.ts)
   selects peaks and evaluates action order within segments of consistent
   court membership. [Exchange rules](prod/src/lib/on-device/replay-core/exchange.ts)
   refine possessions and combine the learned return score with attack and
   free-ball probabilities. The motion graph helps reassign actors. The
   check graph evaluates candidate contacts and additional local peaks.
3. **Sixes** needs roster anchors to define a third pose crop. Automatic
   roster selection therefore requires a second video pass, reusing audio
   features and available ball detections. The worker scores [two identity
   hypotheses](prod/src/lib/on-device/replay-core/templates.ts) with the same
   team graph. [Rotation constraints](prod/src/lib/on-device/replay-core/rotation.ts)
   and [body motion](prod/src/lib/on-device/replay-core/body.ts) refine the
   combined sequence. This branch skips the motion and check graphs.
4. Both paths [refine contact timing and receptions](prod/src/lib/on-device/replay-core/finish.ts)
   using the source clock, track geometry, receive roles and ball evidence.
   The stored stream identifies the action, estimated actor, time and side.

### Review, statistics and invalidation

[`applyReview`](prod/src/lib/on-device/replay.ts) selects events inside
kept rally cores. Padding and joined export gaps add no contacts. The
project supplies serve timestamps and sides. A nearby same-side model serve
may identify the server, otherwise the serve remains unattributed. Replayed
rallies stay available for seeking but contribute no attempts or outcomes.
Only a counted point links the following serve to the previous rally.
The [shared outcome rules](analysis/contact_viewer/court.mjs) compute set
pairs, kill rate, serving and passing from these events.

| Project edit | Effect |
| --- | --- |
| Keep/remove, rally trim, corrected serve time or serving side, redo | Reapply the project review to saved contacts. Resolve any new pending decisions first. |
| Correct the actor on one contact | Update the action, markers and statistics. Undo restores the model assignment. A new run resets contact corrections. |
| Name a player or change the statistics scope | Update presentation and aggregation. A set override takes precedence over the match name. Across sets or matches, only unambiguous matching names combine, ignoring case and extra spaces. Unnamed players remain separate. |
| Change the game window, match partition, roster size or effective court-side schedule | Regenerate predictions. These inputs change the observation window, roster or side mask. Check names again if player letters change. |

### Browser execution

The [inference coordinator](prod/src/lib/on-device/replay-inference.ts)
uses a dedicated browser worker, TypeScript, OpenCV.js and ONNX Runtime Web.
WebGPU runs pose and missing ball inference. The batched pose path
specializes both graphs to eight frames with shader-f16, or two frames
with FP32 to limit GPU memory. The scheduler adjusts
the number of batches in flight. Ordered submission preserves ball triplets
across batch boundaries. The sixes pass with a known roster uses single-frame
pose inference. GPU failures can retry once using FP32 at reduced concurrency.
The browser stops if WebGPU is unavailable or the retry fails. Team, motion
and check graphs use FP32 WebAssembly.
The installed browser models and dependencies support offline operation.
No Python process, CUDA installation or inference server is required.

## Design philosophy and limitations

```text
selected neural rally model
              +
joint player and ball model on compatible video
or encoder-matched centered consensus elsewhere
              +
independent serve confirmation and recovery review gates
              +
human review and padding protect the final export
```

The joint serving model tracks short ball trajectories around candidate starts. Legal contacts, possession and match outcomes remain outside this classifier's scope. Treat every prediction as an editable starting point. Rally models are compared on source-separated data with recall guardrails, ignored-interval subtraction and [`F1_padP_coreR`](docs/model-ranking-metric.md). Serving-side models compare accepted precision and review load and still need untouched-source and full production-candidate validation, including false serves and recovery gates.
