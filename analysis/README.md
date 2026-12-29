# Python analysis package

## Start new research

Use the [shared analysis pipeline](../docs/research/shared-analysis-pipeline.md)
for new work. From the repo root with FFmpeg and ffprobe on PATH, run

```bash
npm run analysis:setup
.venv/bin/python -m analysis doctor
.venv/bin/python -m analysis research --video "$VIDEO"
```

This runs the shipped Maximum coverage graphs with automatic device selection
and caches verified features and scores. Use `--device cpu` or `--device cuda`
to pin the image encoder. See the [selection rules and benchmarks](../docs/research/shared-analysis-pipeline.md#device-selection).
Use `--variant high-f1` for Balanced, `--verify` for
an additional serial check, or `--no-cache` to disable reads and writes.
In Python, `analysis.research.analyze` returns arrays for further experiments.
Use `analysis.features.visual_rows` for a different encoder and
`analysis.frame_pipeline.ordered_map` for independent batches.

## Legacy baseline and training

The original training, inference, and evaluation commands support continuous, fixed-camera volleyball video.

At its core, the baseline classifies each 4 Hz sample as `live` or `dead`. The default `audiovisual-v2` extractor computes 90 base features (low-res appearance, frame diff, optical flow, camera motion, focus/blur/visibility/occlusion, camera-compensated court motion, stand-down/formation proxies, and audio energy/transients/cadence) and stacks five offsets (`-2, -1, 0, +1, +2 s`) into 450 inputs for a class-weighted logistic model. (Production bundles request the 104-column `noise-normalized-bands-v3` profile -> 520 inputs.)

Most columns use tied within-recording percentile ranks to reduce camera/court scale shift, while availability and quality columns keep raw values. A validation-selected hysteresis decoder tunes smoothing, thresholds, minimum rally length, gap bridging, and a high-confidence short-event rule; pre-roll and post-roll padding remain separate export settings. The extractor/classifier boundary keeps manifests, splits, decoders, metrics, and `analysis.json` reusable for newer neural backbones.

## Setup and video normalization

From the repo root:

```bash
npm run analysis:setup
.venv/bin/python -m analysis doctor
.venv/bin/python -m analysis smoke
```

Audio extraction (enabled by default) and normalization require `ffmpeg` and `ffprobe`. Always normalize phone video to a constant-frame-rate analysis master before labeling—OpenCV timestamps on variable-frame-rate phone clips drift:

```bash
.venv/bin/python -m analysis normalize \
  --video data/videos/original/match.mov \
  --output data/videos/indoor/match-001-set-01.mp4
```

This leaves the source file untouched and writes a SHA-256 provenance sidecar. Always label timestamps against the normalized file.

- For a short clip, add `--start <seconds> --duration <seconds>` (the sidecar records the range while hashing the full source; excerpts from the same match must share `sourceGroup` and split).
- Add `--preset fast --threads 2` on memory-constrained machines (default preset is `medium`).

## Annotate, split, and freeze labels

Create a starter manifest (full schema in [`examples/dataset.example.json`](examples/dataset.example.json)):

```bash
.venv/bin/python -m analysis init-manifest --output data/videos/manifest.json
```

Label rules:
- `start`: serve-ball contact; `end`: first instant live play stops. Intervals are half-open `[start, end)` seconds on the normalized video.
- Celebrations, resets, timeouts, warmups, neighboring courts, and replays stay dead time unless the video is unusable.
- Every set, excerpt, proxy, or re-encode from one match must share the same `sourceGroup` and split (validation rejects cross-split groups). Pick splits before training, tune on validation, and keep test closed until final evaluation. Train/val rows require `consent.train: true`.
- Optional `game` metadata: `playersPerTeam` (`1..6`) and `targetPoints` (`1..100` or `null` when unknown—don't guess from filenames or defaults). Reports stratify by both, including an `unknown` bucket.
- Mark partial/censored rallies, camera gaps, or unresolvable spans in `ignoredIntervals` so they are excluded from training, tuning, and evaluation rather than becoming dead-time negatives. Check exports with `validate-labels` and combine them with `build-manifest` ([`../docs/labeling-guide.md`](../docs/labeling-guide.md)).
- Optional normalized court ROI `{x, y, width, height}` should cover the full playing area plus both service zones with a small margin.

Freeze reviewed drafts into a read-only snapshot before training (never overwrites an existing snapshot, rewrites relative paths, emits a SHA-256 ledger, and rejects zero-gap touching rallies):

```bash
.venv/bin/python -m analysis freeze-labels \
  --labels-dir data/labels/full \
  --output-dir data/completed/full-v1 \
  --annotator "Reviewer name"
```

Pass `--drop-touching-duplicate-tails` only to strip exact split-shortcut duplicate tails (logged verbatim in `snapshot.json`; all other touching intervals still fail validation).

Validate a manifest before extracting features:

```bash
.venv/bin/python -m analysis validate --manifest data/videos/manifest.json
```

## Train, infer, and evaluate

```bash
.venv/bin/python -m analysis train \
  --manifest data/videos/manifest.json \
  --model data/models/rally-v0

.venv/bin/python -m analysis infer \
  --model data/models/rally-v0 \
  --video data/videos/indoor/unseen-set.mp4 \
  --roi 0.05,0.12,0.90,0.86 \
  --output data/analyses/unseen-set-v0

.venv/bin/python -m analysis evaluate \
  --manifest data/videos/manifest.json \
  --model data/models/rally-v0 \
  --split test \
  --output data/reports/rally-v0-test.json
```

Batch inference across a manifest (writes `model-<version>--<recording-id>`, skips completed runs, rejects partial/ambiguous destinations) and padding sweep:

```bash
npm run infer:model-dataset -- \
  --model "$MODEL_DIR"

npm run evaluate:model-padding -- \
  --model-version full-percentile-v1 \
  --padding-seconds 0 1 2 3 \
  --output "$REPORT_DIR/full-model-padding-v1.json"
```

Key flags & invariants:
- `--sequence-normalization none` disables tied percentile ranking for raw ablations (saved in the model artifact; older models without the field keep raw behavior).
- `--no-audio` and `--no-advanced-visual` run extractor ablations; `--audio-sample-rate` overrides the 16 kHz mono default. Missing audio fills all audio columns with `0` and sets `audio_available=0`.
- Feature caches key on source SHA-256, ROI, extractor version, and config. Artifacts store JSON metadata + NumPy weights (no pickle) and never overwrite existing outputs.
- **Metrics:** Evaluation reports interval P/R/F1 at IoU 0.5, temporal IoU, live recall, retained dead time, exact rally-count rate, and boundary error. Primary model-ranking metric is pooled **`F1_padP_coreR`** across all four symmetric padding sweeps `(0,0)`, `(1,1)`, `(2,2)`, `(3,3)` s with `< 3 s` short-gap joining and ignored-interval subtraction (rank on the predeclared target padding on dev/val only; keep test closed). See [`../docs/model-ranking-metric.md`](../docs/model-ranking-metric.md).

## Feature & architecture studies

### Grouped feature ablation

Nested leave-one-`sourceGroup`-out dev study over `audiovisual-v2` (full, legacy-only, added-only, full-minus-family, circular-shift importance, coefficients, short-event ablation, outcome slices, 0–3 s padding):

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate-model-features.py development \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --padding-seconds 0 1 2 3 \
  --output data/reports/audiovisual-v2-development.json

# Only after dev report is frozen:
PYTHONPATH=. .venv/bin/python scripts/evaluate-model-features.py final-test \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --development-report data/reports/audiovisual-v2-development.json \
  --model data/models/audiovisual-v2-final \
  --output data/reports/audiovisual-v2-final-test.json \
  --open-test
```

`final-test` verifies manifest, snapshot, feature, and code hashes. Importance labels are exploratory directional checks, not significance tests.

### Multiscale transition & interaction study

Appends centered 0.5/1/2/4/8 s summaries and 7 cross-modal interactions to cached `audiovisual-v2` features (offline only—uses future context):

```bash
npm run evaluate:transition-features -- development \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --output data/reports/multiscale-interactions-v1-development.json

npm run evaluate:transition-features -- retrospective-test \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --development-report data/reports/multiscale-interactions-v1-development.json \
  --output data/reports/multiscale-interactions-v1-retrospective-test.json \
  --open-test
```

### Court-relative feature study

Tests reflection-invariant, signed fixed-endline, and combined summaries from ROI + 3×3 motion grids against the transition-study winner (no environment, player-count, side-switch, or label metadata inputs):

```bash
npm run evaluate:court-relative-features -- development \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --step1-development-report data/reports/multiscale-interactions-v1-development.json \
  --output data/reports/court-relative-v1-development.json

npm run evaluate:court-relative-features -- retrospective-test \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --development-report data/reports/court-relative-v1-development.json \
  --output data/reports/court-relative-v1-retrospective-test.json \
  --open-test
```

### Serve-anchored multistate studies

Compares binary logistic control vs. four OVR heads decoded over `DEAD -> SETUP -> SERVE -> LIVE -> DEAD` with fold-fit duration priors and transition bonuses (retrospective stays locked unless all objective/slice/recall guardrails pass):

```bash
npm run evaluate:multistate-features -- development \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --upstream-report data/reports/court-relative-v1-development.json \
  --output data/reports/multistate-v1-development.json

npm run evaluate:multistate-features -- retrospective-test \
  --manifest data/manifests/full-gold-v1.json \
  --cache-dir data/features/audiovisual-v2 \
  --development-report data/reports/multistate-v1-development.json \
  --output data/reports/multistate-v1-retrospective-test.json \
  --open-test
```

Follow-up dev-only commands (none open protected test; all verify upstream fingerprints and hashes):

- **Diagnostics & OOF cache** (state P/R, Brier, log loss, calibration, durations, non-promotable boundary upper bounds):
  ```bash
  npm run evaluate:multistate-followup -- diagnostics \
    --manifest data/manifests/full-gold-v1.json \
    --feature-cache-dir data/features/audiovisual-v2 \
    --multistate-report data/reports/multistate-v1-development.json \
    --oof-cache-output data/models/multistate-followup-oof-v1 \
    --output data/reports/multistate-followup-diagnostics-v1.json
  ```
- **Conservative hybrid** (4 modes: binary no-op, snapping, isolated short rescue, both; inner OOF selection):
  ```bash
  npm run evaluate:multistate-followup -- hybrid-development \
    --manifest data/manifests/full-gold-v1.json \
    --feature-cache-dir data/features/audiovisual-v2 \
    --multistate-report data/reports/multistate-v1-development.json \
    --output data/reports/multistate-conservative-hybrid-v1-development.json
  ```
- **Existing-label ablation** (2×2 grid: OVR vs. fold-prior-corrected emissions × geometric vs. empirical SETUP / two-geometric LIVE durations):
  ```bash
  npm run evaluate:multistate-followup -- existing-label-ablation \
    --manifest data/manifests/full-gold-v1.json \
    --feature-cache-dir data/features/audiovisual-v2 \
    --multistate-report data/reports/multistate-v1-development.json \
    --output data/reports/multistate-existing-label-ablation-v1-development.json
  ```
- **Immediate-result proxy** (splits ordinary-LIVE vs. result-LIVE using ace/fault tags as targets only—first prevalence-only, then a 17-feature cross-fitted proxy; no direct `SERVE -> DEAD`):
  ```bash
  npm run evaluate:multistate-followup -- immediate-result-development \
    --manifest data/manifests/full-gold-v1.json \
    --feature-cache-dir data/features/audiovisual-v2 \
    --multistate-report data/reports/multistate-v1-development.json \
    --existing-label-report data/reports/multistate-existing-label-ablation-v1-development.json \
    --output data/reports/multistate-immediate-result-proxy-v1-development.json
  ```
- **Joint softmax emissions** (4-state linear softmax with native cross-entropy + balanced/prior-corrected diagnostic; requires unanimous outer selection + all guardrails):
  ```bash
  npm run evaluate:multistate-followup -- joint-emissions-development \
    --manifest data/manifests/full-gold-v1.json \
    --feature-cache-dir data/features/audiovisual-v2 \
    --multistate-report data/reports/multistate-v1-development.json \
    --existing-label-report data/reports/multistate-existing-label-ablation-v1-development.json \
    --immediate-result-report data/reports/multistate-immediate-result-proxy-v1-development.json \
    --output data/reports/multistate-joint-emissions-v1-development.json
  ```
- **Edge evidence** (4 arms: none, serve-edge `SETUP -> SERVE` 1 s pulse, terminal-edge `LIVE -> DEAD` 2 s window + 1 s pre-serve negative, both; fixed `2p - 1` weight 1, no threshold search):
  ```bash
  npm run evaluate:multistate-followup -- edge-evidence-development \
    --manifest data/manifests/full-gold-v1.json \
    --feature-cache-dir data/features/audiovisual-v2 \
    --multistate-report data/reports/multistate-v1-development.json \
    --existing-label-report data/reports/multistate-existing-label-ablation-v1-development.json \
    --immediate-result-report data/reports/multistate-immediate-result-proxy-v1-development.json \
    --joint-emissions-report data/reports/multistate-joint-emissions-v1-development.json \
    --output data/reports/multistate-edge-evidence-v1-development.json
  ```

### Transition-label experiment gate

Checks cue/hard-negative readiness across the 8 dev recordings (5 rallies + 3 hard negatives per recording = 40 dev pilot rallies; 5 protected rallies stay sealed) without reading video:

```bash
npm run report:transition-label-gate -- \
  --labels-dir "$LABELS_DIR" \
  --output data/reports/transition-label-experiment-gate-v2.json
```

Add `--require-development-ready` to fail closed in CI. Once ready, freeze **only** the 8 dev docs, rebuild a dev-only manifest, and run preflight for any of the 4 registered candidates (rejects test/challenge rows and checks exact hashes and `>= 2` source groups):

```bash
npm run preflight:transition-pilot -- \
  --candidate reaction-supervised-serve-edge \
  --baseline-manifest data/manifests/full-gold-v1.json \
  --manifest data/manifests/transition-pilot-development-v1.json \
  --snapshot-ledger data/labels/transition-pilot-development-v1/snapshot.json \
  --transition-gate data/reports/transition-label-experiment-gate-v2.json \
  --output data/reports/transition-pilot-reaction-preflight-v1.json
```

### Out-of-fold component selector

Rebuilds fold-specific v4/v5 rally and serve candidates (config only from template artifacts, protected rows excluded) and evaluates on a generator-held grass validation source (no retrospective-test path):

```bash
npm run evaluate:component-selector -- prepare-oof \
  --manifest data/manifests/full-gold-v1.json \
  --output-dir data/models/component-selector-oof-v1

npm run evaluate:component-selector -- development \
  --manifest data/manifests/full-gold-v1.json \
  --oof-cache data/models/component-selector-oof-v1 \
  --output data/reports/component-selector-v1-development.json
```

### Frozen high-resolution MobileNetV2 embeddings

Extracts 1 fps crops through a SHA-pinned OpenCV Zoo MobileNetV2 ONNX graph (1,280-d pool -> 64-d deterministic projection, centered 2/8 s summaries; never downloads models or overwrites caches):

```bash
npm run extract:highres-embeddings -- \
  --manifest data/manifests/full-gold-v1.json \
  --backbone data/models/image_classification_mobilenetv2_2022apr.onnx \
  --backbone-sha256 <pinned-sha256> \
  --cache-dir data/features/highres-mobilenetv2 \
  --output data/reports/highres-development-extraction.json

npm run evaluate:highres-embeddings -- development \
  --manifest data/manifests/full-gold-v1.json \
  --warm-cache-dir data/features/audiovisual-v2 \
  --highres-cache-dir data/features/highres-mobilenetv2 \
  --upstream-report data/reports/court-relative-v1-development.json \
  --backbone data/models/image_classification_mobilenetv2_2022apr.onnx \
  --backbone-sha256 <pinned-sha256> \
  --output data/reports/highres-mobilenetv2-v1-development.json
```

Protected caches stay unextracted unless the full nested gate passes, in which case extract with `--splits test --allow-protected-splits` and pass `--open-test`.

## Serve, fusion, and dead-state specialists

### Opt-in serve specialist

Trains a second logistic head around rally starts on the rally model's cached features (`predictionTask` recorded; legacy defaults to `rally-live`, mismatched pairs rejected). Opt-in—didn't improve strict held-out event recall ([v1](../docs/research/serve-specialist-experiment-2026-08-11.md), [AV](../docs/research/serve-specialist-audiovisual-experiment-2026-08-11.md)):

```bash
.venv/bin/python -m analysis train-serve \
  --manifest data/videos/manifest.json \
  --rally-model data/models/rally-v0 \
  --model data/models/serve-v0 \
  --output data/reports/serve-v0-validation.json

.venv/bin/python -m analysis evaluate-serve \
  --manifest data/videos/manifest.json \
  --rally-model data/models/rally-v0 \
  --serve-model data/models/serve-v0 \
  --split test \
  --output data/reports/serve-v0-test.json

.venv/bin/python -m analysis infer \
  --model data/models/rally-v0 \
  --serve-model data/models/serve-v0 \
  --video data/videos/indoor/unseen-set.mp4 \
  --output data/analyses/unseen-set-paired
```

### Serve stacking & peak-window evidence (research only)

Appends cross-fitted serve probability ([report](../docs/research/rally-with-serve-feature-experiment-2026-08-11.md)) or compares a zero-fallback serve gate vs. 4 decoded 2-second peak-window features ([report](../docs/research/serve-evidence-gate-and-peak-window-2026-08-11.md)):

```bash
.venv/bin/python -m analysis train-rally-with-serve \
  --manifest data/videos/manifest.json \
  --baseline-rally-model data/models/rally-v0 \
  --serve-model data/models/serve-v0 \
  --control-model data/models/rally-stack-control-v0 \
  --model data/models/rally-stack-v0 \
  --output data/reports/rally-stack-v0-validation.json

.venv/bin/python -m analysis evaluate-rally-with-serve \
  --manifest data/videos/manifest.json \
  --baseline-rally-model data/models/rally-v0 \
  --serve-model data/models/serve-v0 \
  --control-model data/models/rally-stack-control-v0 \
  --model data/models/rally-stack-v0 \
  --split test \
  --output data/reports/rally-stack-v0-test.json

.venv/bin/python -m analysis train-serve-evidence \
  --manifest data/videos/manifest.json \
  --baseline-rally-model data/models/rally-v0 \
  --serve-model data/models/serve-v0 \
  --control-model data/models/rally-stack-control-v0 \
  --model data/models/rally-peak-window-v0 \
  --output data/reports/serve-evidence-v0-validation.json

.venv/bin/python -m analysis evaluate-serve-evidence \
  --manifest data/videos/manifest.json \
  --baseline-rally-model data/models/rally-v0 \
  --serve-model data/models/serve-v0 \
  --control-model data/models/rally-stack-control-v0 \
  --model data/models/rally-peak-window-v0 \
  --split test \
  --output data/reports/serve-evidence-v0-test.json
```

### Dual v4/v5 fusion & dashboard materialization

Compares older vs. newer rally+serve pairs (`--decision` locks validation thresholds before test; [report](../docs/research/dual-serve-v4-v5-fusion-experiment-2026-08-11.md)):

```bash
.venv/bin/python -m analysis evaluate-dual-serve-fusion \
  --manifest data/videos/manifest.json \
  --v4-rally-model data/models/rally-v4 --v4-serve-model data/models/serve-v4 --v4-cache-dir data/features/v4 \
  --v5-rally-model data/models/rally-v5 --v5-serve-model data/models/serve-v5 --v5-cache-dir data/features/v5 \
  --split validation --output data/reports/dual-fusion-validation.json

.venv/bin/python -m analysis evaluate-dual-serve-fusion \
  --manifest data/videos/manifest.json \
  --v4-rally-model data/models/rally-v4 --v4-serve-model data/models/serve-v4 --v4-cache-dir data/features/v4 \
  --v5-rally-model data/models/rally-v5 --v5-serve-model data/models/serve-v5 --v5-cache-dir data/features/v5 \
  --split test --retrospective --decision data/reports/dual-fusion-validation.json \
  --output data/reports/dual-fusion-test.json
```

Materialize frozen fusion and specialist outputs for the review dashboard (validates dependencies/manifests, skips verified outputs, rejects partial destinations, hashes long names into short dir IDs while keeping full lineage in `analysis.json`):

```bash
npm run infer:dual-serve-fusion-dataset
npm run infer:specialist-model-dataset
```

### Dead-ball and dead-state specialists (research only)

`train-dead-ball` targets narrow rally-end pulses; `train-dead-state` targets live-to-dead transitions (`end-transition`, default) or inverse-rally (`global-dead`). Both support audio ablations via `--dead-state-input-profile` ([report](../docs/research/end-and-dead-state-audio-experiment-2026-08-12.md)):

```bash
.venv/bin/python -m analysis train-dead-state \
  --manifest data/videos/manifest.json \
  --rally-model data/models/rally-v5 \
  --serve-model data/models/serve-v5 \
  --model data/models/dead-state-v0 \
  --dead-state-input-profile visual-plus-legacy-audio \
  --output data/reports/dead-state-v0-validation.json

.venv/bin/python -m analysis evaluate-dead-state \
  --manifest data/videos/manifest.json \
  --rally-model data/models/rally-v5 \
  --serve-model data/models/serve-v5 \
  --model data/models/dead-state-v0 \
  --split test --retrospective \
  --output data/reports/dead-state-v0-test.json
```

## Side-switch specialist commands

Every side-switch command writes to an immutable NAS destination (refusing overwrites). Starting with v3, all trainers must call `validate_side_switch_fit_recordings` from [`side_switch_training_policy.py`](side_switch_training_policy.py) to exclude blurry `beach-source-02` (v1 also accepts repeatable `--exclude-fit-recording` for counterfactuals; [blur report](../docs/research/side-switch-v1-blur-exclusion-counterfactual-2026-08-20.md)).

### v2 through v6 visual progression

- **v2** (11-video SHA-256 provenance, review ranker; [report](../docs/research/side-switch-specialist-v2-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-v2.py
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v2.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v2.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v2-provenance.py
  ```
- **v3** (7-point cadence ±1..±4, cap 6, rejected; [report](../docs/research/side-switch-specialist-v3-2026-08-20.md), [plan](../docs/research/side-switch-v3-on-device-plan-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-v3.py
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v3.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v3.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v3-provenance.py
  ```
- **v4** (7-frame 256×144 net-normalized palettes, rejected; [report](../docs/research/side-switch-specialist-v4-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-v4.py
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v4.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v4.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v4-provenance.py
  ```
- **v5** (motion-component players + score-zero anchors, orient weight 0, best base visuals; [report](../docs/research/side-switch-specialist-v5-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-v5.py
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v5.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v5.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v5-provenance.py
  ```
- **v6** (pinned 3.48 MB block-int8 MediaPipe person detector, 4 tiles, 26-input fixed ablation, rejected; 61-gap V5/V5-state/V6 union in [review UI](../docs/research/side-switch-v5-v6-review-ui-2026-08-20.md); [report](../docs/research/side-switch-specialist-v6-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/install-side-switch-player-detector.py
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-v6.py
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v6.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v6.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v6-provenance.py
  ```

### Production-state, no-cadence, and peak cleanup

- **Production state** (replays both legacy bundles; V5 + 10 state inputs kept for review, suppression quarantined; [report](../docs/research/side-switch-production-state-experiment-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-production-state.py prepare
  # Plus documented V5/V6 grounded extraction and four augment commands
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-production-state.py freeze --family v5
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-production-state.py evaluate --family v5
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-production-state.py attribute --family v5
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-production-state.py freeze --family v6
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-production-state.py evaluate --family v6
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-production-state.py attribute --family v6
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-production-state-provenance.py
  ```
- **V5 no-cadence** (exact weight parity, recall 31.43%->80.00%, F1 30.14%->44.44%, proposals 38->91; [report](../docs/research/side-switch-v5-no-cadence-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v5-no-cadence.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v5-no-cadence.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v5-no-cadence-provenance.py
  ```
- **Peak/count/context cleanup** (local-peak + soft post-six hit 49.48% exact / 57.73% ±2 F1 at 62 proposals; soft 19-input context failed to transfer; [report](../docs/research/side-switch-v5-peak-cleanup-2026-08-20.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v5-peak-cleanup.py freeze
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-v5-peak-cleanup.py evaluate
  PYTHONPATH=. .venv/bin/python scripts/build-side-switch-v5-peak-cleanup-provenance.py \
    --implementation-revision 8926e69
  ```

### Full-union ranker, hard-negative winner, and rejected objectives

- **Full-union features & ranker** (352 legacy rows match all 42 features within `1e-8`, max diff `0`; nested 50.94% ±4 F1 at 56 proposals; [report](../docs/research/side-switch-full-union-ranker-2026-08-23.md)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/evaluate-side-switch-candidate-union.py
  PYTHONPATH=. .venv/bin/python scripts/extract-side-switch-full-union-features.py
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-full-union-ranker.py
  ```
  (The rejected 852-candidate expanded run reuses these tools with `--fixed-config-id`, `--reuse-features`, `--expected-candidate-count`, `--expected-features-sha256`, and `--expected-positive-candidates`; [report](../docs/research/side-switch-expanded-internal-candidates-2026-08-23.md).)
- **Hard-negative mining winner (`union34`/top-2/2× -> 56.86% fixed-variant pooled opened-development F1, vs. 54.00% under nested variant selection)** and **port verification** ([promotion](../docs/research/side-switch-hard-negative-winner-promotion-2026-08-23.md), [port contract](../docs/research/side-switch-current-winner-production-port-contract-2026-08-23.md), [spec JSON](../data/side-switch-current-research-winner-production-port-v1.json)):
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-hard-negative-mining.py
  python scripts/verify-side-switch-current-winner-production-port.py
  ```
- **Rejected follow-up objectives:**
  ```bash
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-full-union-calibration.py   # sqrt weighting kept; calibration rejected
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-internal-peak-penalty.py    # rejected
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-pairwise-ranking.py         # rejected
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-recording-reliability.py    # 11/11 zero offset; rejected
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-rare-event-losses.py        # focal/eff-num rejected
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-soft-score-prior.py         # cadence prior rejected
  PYTHONPATH=. .venv/bin/python scripts/train-side-switch-internal-specialist.py      # internal head rejected; boundary-only unpromoted
  ```
  Decisions: [imbalance/calibration](../docs/research/side-switch-imbalance-calibration-2026-08-23.md), [internal penalty](../docs/research/side-switch-internal-peak-penalty-2026-08-23.md), [pairwise](../docs/research/side-switch-pairwise-ranking-2026-08-23.md), [reliability](../docs/research/side-switch-recording-reliability-2026-08-23.md), [rare-event losses](../docs/research/side-switch-rare-event-losses-2026-08-23.md), [soft prior](../docs/research/side-switch-soft-score-prior-2026-08-23.md), [internal specialist](../docs/research/side-switch-internal-specialist-2026-08-23.md).

## Ball-presence pilot

Kept separate from the production extractor until a detector passes quality gates. Samples 15 fps dev frames, keeps Human/Sol/detector labels distinct, rejects test/challenge rows, excludes human frames that saw proposals before finalization, and can aggregate validated sidecars into 8 raw 4 fps signals. Downstream training is deferred until independent labels exist ([report](../docs/research/minimum-ball-presence-pilot-2026-08-11.md)). The old ball-presence review UI has been removed.

## Limitations of the baseline model

- Doesn't verify full-court visibility—a human must check capture framing.
- Doesn't semantically detect players, poses, formations, ball paths, aces, or faults; motion/formation/occlusion features are statistical proxies.
- No reliable ball tracking yet (blocked on detector/label validation).
- Short-event decoding is a generic high-confidence duration rule; ace/fault tags are evaluation slices, not outcome-aware inference.
- Logistic outputs are ranking scores, not calibrated probabilities.
- Uses centered (`±2 s`) context—offline cutting, not low-latency live detection.
- Serves as a reproducible baseline and data-quality probe, not a substitute for unseen indoor, grass, and beach benchmarks.
