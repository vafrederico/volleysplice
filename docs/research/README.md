# Research index

Research notes record experiment decisions—not product guarantees. Availability dates reflect when each external dataset or repo was checked.

Private dataset and artifact IDs come from the [private research ledger](./private-research-ledger.md). Resolve them via ignored local config; they are not public download links.

## Starting a study

Use the [shared analysis pipeline](shared-analysis-pipeline.md) for all new studies.
Run `python -m analysis research --video "$VIDEO"` for the current rally baseline.
Other models can reuse the same frame scheduler, image and audio preparation,
and verified array storage. Keep frozen experiments on their registered revisions.

## Player and ball serving-side studies

- [Formation, flight and player-first recovery](serving-side-tracking-2026-12-21.md) compares the earlier Android centered model with standalone classifiers and recovery policies on 968 reviewed serves.
- [Ball window sensitivity](serving-side-ball-windows-2026-12-22.md) and [two overlapping joint windows](serving-side-joint-windows-2026-12-22.md) compare changes in review workload and automatic errors at reviewed and detected starts.
- [Additional indoor and grass recordings](serving-side-external-2026-12-22.md) and [beach references](serving-side-beach-2026-12-22.md) distinguish reviewed directions from saved project markers.
- [Platform measurements](serving-side-platform-timing-2026-12-22.md) compare the old scoring passes with shared player detection and joint serving.
- [Android processing time](serving-side-android-timing-2026-12-21.md) covers on-device feature generation and inference. The [model package](../../models/serving-side/README.md) links to the frozen weights and input contract.

## Recent neural & editor studies

The [mobile recognition and transformer proposal](./mobile-recognition-and-transformer-plan-2026-09-22.md) prioritizes court-aware player movement, a small regional visual CNN, and a matched-input tiny temporal transformer. It separates ball visibility from recall utility, keeps retained play distinct from rally boundaries, and lays out label, evaluation, and phone/browser qualification gates (planning only).

The [production editor model lab](./production-editor-lab-2026-09-20.md) hosts an isolated copy of Rally Desk for `recording-044`, letting you compare legacy production, suppression, compact guidance, automatic boundary/removal review, compact standalone, and a separate Human export reference with real playback, editable rallies/serves, undo, and isolated browser drafts. Fresh serving-side inference at neural rally starts resolves 32 sides for compact standalone and 37 for the boundary variant outside ignored time.

The [automatic-boundary and removal-review experiment](./neural-boundary-default-review-2026-09-20.md) applies frozen compact edits and lets a reviewer undo harmful removals. Perfect individual-removal review lifts dev `F1_padP_coreR` from 83.76% to 87.79% and event F1 from 66.47% to 75.48% (retained recall 99.23% vs. 99.27%, no new wholly missed rallies) at a cost of ~592 decisions across 296 parents (55.90 min with context); `recording-044` also improves (60 decisions, 6:24 context). Reviewing only removed exports hides most proposed internal splits, so score tracking still needs explicit split/serve-boundary review.

The [compact standalone miss investigation](./compact-standalone-misses-2026-09-20.md) compares `recording-044` production rallies against compact standalone and human cuts. The single human-kept production rally with zero compact overlap (`R015` at 4:33–4:41) is found by both primary rally heads without serve fallback; seven production-only clips are pure serve fallback with zero human overlap. Compact standalone is selectable in `/labelv2` with its own exports and four signals.

The [recording-044 labeling review](./recording-044-labeling-review.md) imports manually reviewed feedback as an editable draft and adds production-preserving compact boundary guidance to `/labelv2`, flagging 9 review regions (84.76 s total) with four neural signals and a provisional boundary preview.

The [typed start and separate-end experiment](./neural-typed-boundary-results-2026-09-19.md) raises automatic rally-event F1 from 66.47% to 71.22% with compact head refinement, but drops 269.61 seconds of real play from event records (exports unchanged). Ideal full-parent review of flagged regions reaches 73.56% event F1 in 13.09 minutes of playback across 84.67 parent jobs and 82 real rallies with zero new core loss. Keep first-start fixes, extra-rally proposals, and independent ends separate, and review full parents since proposal-only checks miss unproposed rallies.

The [production-preserving compact split-adviser experiment](./neural-split-advisor-results-2026-09-19.md) keeps all export footage while refining rally identities. Perfect cleanup review raises event F1 from 66.47% to 69.90% in 8.01 minutes with no extra rally loss. Corroborated automatic splits hit only 38.89% precision on 7 true missing boundaries, so treat them as review suggestions rather than automatic score points; a split-only queue takes 3.25 minutes to confirm 2.33 boundaries on average.

The [rally-preserving review proposal experiment](./neural-rally-review-proposals-results-2026-09-19.md) tests 432 budgeted policies across export, event, and observed-start metrics. Standalone DINO local proposals raise event F1 from 80.95% to 85.37% while cutting review playback from 13.56 to 12.31 minutes at the 10% cap. Production combinations trade off rally separation vs. serve-start timing; keep rally IDs independent of padded export joins.

The [perfect-human review study](./neural-perfect-human-review-results-2026-09-19.md) evaluates 120 fixed policies plus 30 earlier disagreement queues. Low-effort production/DINO review lifts binary keep/remove F1 from 83.76% to 87.28% (14.22 min); boundary editing hits 95.88% (54.80 min; compact 95.75% in 57.76 min). Standalone DINO flags ~27 uncertain clips in 4.12 minutes for 93.69% binary F1, keeping its lower rally recall.

The [production/neural combination study](./neural-production-combinations-results-2026-09-19.md) audits 107 automatic configs and 30 review policies. Strict production/DINO intersection hits 94.00% F1 but loses too many rallies; guarded compact suppression saves only 6.5 s; DINO disagreement is a strong review signal with a large playback load.

The [variable-frame-rate PTS amendment](./neural-transfer-pts-amendment-2026-09-19.md) documents a timestamp bug in 7 Pixel training feature pairs and retrains the affected baseline (exact/draft features unaffected).

### Neural TCN & architecture studies (2026-09-18 to 2026-09-19)

- [Shorter temporal context (2026-09-19)](./neural-short-context-results-2026-09-19.md) — 60-fit paired check: cutting receptive field from 125 to 33 ticks hurt F1 in every seed and source group for compact TCN and DINO+TCN. Keep the longer context.
- [Keep-head short-rally rescue (2026-09-19)](./neural-keep-rescue-results-2026-09-19.md) — 36-cell decoder-only check: cut wholly missed rallies by 20.6% (compact TCN) and 28.6% (DINO) on reviewed exports, but failed standard F1 screens (compact recall `< 0.95`).
- [Short-rally boosting & DINO transfer (2026-09-19)](./neural-short-boost-transfer-results-2026-09-19.md) ([execution](./neural-short-boost-transfer-execution-2026-09-19.md)) — 54-cell check with repaired PTS: DINO+TCN cut complete rally losses by 34.9%, compact TCN failed recovery, and all standard F1 screens failed.
- [Per-rally live-loss experiment (2026-09-19)](./neural-event-balanced-execution-2026-09-19.md) — 144 fits: cut complete-point losses across all 9 seeds (-31% on reviewed exports), but hurt long-rally coverage and event F1.
- [Expanded neural supervision (2026-09-19)](./neural-expanded-execution-2026-09-19.md) — 18-video / 288-fit study: reviewed drafts boosted TCN F1 at the cost of rally retention; reviewed exports added no F1 gain; includes 126 `source-group-005` ONNX check.
- [Neural corpus expansion (2026-09-19)](./neural-corpus-expansion-2026-09-19.md) — reconciles 8 exact-label recordings (11 with reviewed drafts), reusable AV caches, weak coverage/event supervision, and fixes a narrow consent lookup.
- [Grass and indoor neural experiment (2026-09-19)](./neural-nonbeach-execution-2026-09-19.md) — beach excluded: DINO+TCN led the 6-video set, but every neural arm failed the recall screen.
- [Neural development execution (2026-09-18)](./neural-development-execution-2026-09-18.md) — 3-seed nested run: compact TCN raised dev F1 but dropped rally coverage; includes browser parity and failure pack.
- [Neural-network proposal (2026-09-18)](./neural-network-investigation-and-proposal-2026-09-18.md) — planning doc covering architecture/label audit, phone/browser models, richer labels, and an RTX 3080 inference path.

### Side-switch feature loop (T1–T20, M1, and handoff)

- [Side-switch feature loop handoff (2026-08-25)](./side-switch-feature-loop-handoff-2026-08-25.md) — machine-transfer record for T4–T9 (including interrupted/atomic T9 recovery and completion).
- [Provisional recording-held gold result (2026-08-25)](./side-switch-provisional-recording-held-gold-result-2026-08-25.md) — blind native evaluation of deployed/T0 + T2/T4/T14/T16/T18/T19/T20 on 2 new draft-labeled videos; all 7 markers covered, only 1 selected, none promoted.
- [Side-switch feature plan (2026-08-24)](./side-switch-feature-development-plan-2026-08-24.md) — shared extraction plan covering swap interactions, gap shape, directional quality, confounders, persistence, and promotion gates.
- [M1 foreground motion (2026-08-24)](./side-switch-m1-foreground-motion-plan-2026-08-24.md) — residual-flow boundaries: AP +4.11 pp, 0 TP gain, +7 FP, F1 -3.27 pp; rejected.
- [T1 endpoint-identity transport (2026-08-24)](./side-switch-t1-endpoint-identity-transport-plan-2026-08-24.md) — failed redundancy gate (`ρ = 0.9931`) before labels.
- [T2 conditional identity transport (2026-08-24)](./side-switch-t2-conditional-identity-transport-plan-2026-08-24.md) — unchanged recall, +2 FP, F1 -0.98 pp; rejected.
- [T3 team-isolated jersey transport (2026-08-24)](./side-switch-t3-team-isolated-jersey-transport-plan-2026-08-24.md) — rejected before labels (both-team endpoint coverage 44.57%, 4-team boundary coverage 26.12%).
- [T4 selective far-court high-res detection (2026-08-24)](./side-switch-t4-selective-far-court-detection-plan-2026-08-24.md) — recall 52%->56% at 50% precision; +1.85 pp F1 missed the +2 pp gate; rejected.
- [T5 court-constrained temporal team tracking (2026-08-24)](./side-switch-t5-court-constrained-temporal-team-tracking-plan-2026-08-24.md) — recall 52%->56%, precision 50%->49.12%, negative swap weight in 11/11 folds; rejected.
- [T6 robust dominant-jersey consensus (2026-08-25)](./side-switch-t6-dominant-jersey-consensus-plan-2026-08-25.md) — separation 0.3196->0.5010, positive margins 19.87%->28.04%, but visibility fell to 61.57% and reliable swap to 14.42%; rejected before labels.
- [T7 soft robust jersey consensus (2026-08-25)](./side-switch-t7-soft-robust-jersey-consensus-plan-2026-08-25.md) — restored visibility, but separation 0.3387 missed 0.3796 gate; rejected before labels.
- [T8 explicit two-mode jersey transport (2026-08-25)](./side-switch-t8-two-mode-jersey-transport-plan-2026-08-25.md) — positive margins 18.43%, reliable swap 14.58%; rejected before labels.
- [T9 mass-preserving mode transport (2026-08-25)](./side-switch-t9-mass-preserving-mode-transport-plan-2026-08-25.md) — separation 0.4178 passed, but positive margins 20.51% and reliable swap 16.51% missed T7 gates; rejected before labels.
- [T10 tracklet-unit jersey transport (2026-08-25)](./side-switch-t10-tracklet-unit-jersey-transport-plan-2026-08-25.md) — separation 0.5845 passed, but 23.72% margins / 17.15% reliable swap missed T7 gates; rejected before labels.
- [T11 empty-side fallback tracklet transport (2026-08-25)](./side-switch-t11-empty-side-fallback-tracklet-transport-plan-2026-08-25.md) — separation 0.5726 and 19.55% reliable swap passed; 24.36% margins missed by 7 boundaries; rejected before labels.
- [T12 type-consistent hierarchical transport (2026-08-25)](./side-switch-t12-type-consistent-hierarchical-transport-plan-2026-08-25.md) — 26.92% margins, 19.87% reliable swap, 0.5348 separation passed, but correlated 0.9866 with T11; rejected before labels.
- [T13 source-symmetric routing (2026-08-25)](./side-switch-t13-source-symmetric-routing-plan-2026-08-25.md) — margins fell to 23.72% and remained redundant; rejected before labels.
- [T14 dominant tracklet medoid (2026-08-25)](./side-switch-t14-dominant-tracklet-medoid-plan-2026-08-25.md) — boundary F1 50.98%->55.24%, but swap/continuity weights negative in 11/11 fits; failed semantic gate.
- [T15 bilateral medoid consensus (2026-08-25)](./side-switch-t15-bilateral-medoid-consensus-plan-2026-08-25.md) — bilateral agreement on 48/624 boundaries (7.69% vs. 10% gate, 451 disagreements/ties); rejected before labels.
- [T16 source-resolved medoid transport (2026-08-25)](./side-switch-t16-source-resolved-medoid-plan-2026-08-25.md) — F1 50.98%->53.70% (trailed T14); near positive 11/11, far positive 4/11; rejected.
- [T17 relative source contrast (2026-08-25)](./side-switch-t17-relative-source-contrast-plan-2026-08-25.md) — redundant with T16 (`ρ = 0.9907` vs. `< 0.98` gate); rejected before labels.
- [T18 medoid representativeness (2026-08-25)](./side-switch-t18-medoid-representativeness-plan-2026-08-25.md) — positive 10/11 folds, but F1 flat at 50.94% and strict F1 regressed; rejected.
- [T19 cross-representation jersey consensus (2026-08-25)](./side-switch-t19-cross-representation-consensus-plan-2026-08-25.md) — signs 11/11, F1 50.98%->53.47%, trailed T14 and missed false slice; rejected.
- [T20 compact medoid/disagreement (2026-08-25)](./side-switch-t20-compact-medoid-disagreement-plan-2026-08-25.md) — 36-input profile, signs 11/11, F1 50.98%->53.85%, trailed T14 and missed false slice; rejected.
- [Side-switch feature importance & error attribution (2026-08-24)](./side-switch-feature-importance-2026-08-24.md) — nested ablations, coefficient/permutation importance, internal-regime analysis, and missing-feature roadmap.

### Android specialist port & earlier side-switch development (2026-08-20 to 2026-08-23)

- [Android team-switch production port (2026-08-23)](./android-team-switch-production-port-2026-08-23.md) — 34-input port, shared 5 s gap-aware decode, tombstones, and Pixel 10 Pro verification.
- [Android serving-side feature benchmark (2026-08-23)](./android-serving-side-feature-benchmark-2026-08-23.md) — Pixel 10 Pro timing: 52-seek control cut midpoint time by 23.2% with exact parity, motivating gap-aware shared decode.
- [Independent production-head precision/recall (2026-08-20)](./production-head-independent-evaluation-2026-08-20.md) — standalone P/R for both rally/serve/dead-state bundles and suppression.
- [Side-switch production-port contract (2026-08-23)](./side-switch-current-winner-production-port-contract-2026-08-23.md) — exact candidate generator, `visual22`/`state10`/`metadata2` order, decoder rules, and gates shipped on web/Android.
- [Side-switch internal-candidate specialist (2026-08-23)](./side-switch-internal-specialist-2026-08-23.md) — separate heads on 228 internal peaks (6.87% max internal AP, 0 new TP); boundary-only hit 57.73% F1 (unpromoted).
- [Side-switch uncertain score/cadence prior (2026-08-23)](./side-switch-soft-score-prior-2026-08-23.md) — `+0/+1/+2` latent count regressed; keep cadence-free winner.
- [Side-switch focal & effective-number losses (2026-08-23)](./side-switch-rare-event-losses-2026-08-23.md) — both regressed event F1; keep square-root BCE.
- [Side-switch recording-reliability head (2026-08-23)](./side-switch-recording-reliability-2026-08-23.md) — 13-feature ridge threshold offset picked 0 in 11/11 folds; rejected.
- [Side-switch pairwise ranking (2026-08-23)](./side-switch-pairwise-ranking-2026-08-23.md) — +7 FP at unchanged TP, regressed event F1; rejected.
- [Side-switch hard-negative winner promotion (2026-08-23)](./side-switch-hard-negative-winner-promotion-2026-08-23.md) — promotes `union34`/top-2/2× (56.86% pooled F1) as research winner.
- [Side-switch hard-negative mining (2026-08-23)](./side-switch-hard-negative-mining-2026-08-23.md) — fit-only mining reaches 29 TP / 23 FP (56.86% F1) at zero extra inference cost.
- [Side-switch expanded internal candidates (2026-08-23)](./side-switch-expanded-internal-candidates-2026-08-23.md) — 92%->100% coverage, but nested F1 fell 50.94%->42.74% (1/13 internal TP); rejected.
- [Side-switch internal-peak penalty (2026-08-23)](./side-switch-internal-peak-penalty-2026-08-23.md) — 53.47%->54.90% F1, but 6/11 folds picked 0 and it dropped the 1 internal TP; rejected.
- [Side-switch imbalance & calibration (2026-08-23)](./side-switch-imbalance-calibration-2026-08-23.md) — sqrt weighting lifted F1 50.94%->51.92%; recording calibration rejected; no-switch head = switch complement.
- [Side-switch full-union ranker (2026-08-23)](./side-switch-full-union-ranker-2026-08-23.md) — scored all 704 union candidates (352 legacy rows exact match); nested 27 TP / 29 FP / 23 FN (50.94% ±4 F1).
- [Side-switch full-trace candidate union (2026-08-23)](./side-switch-candidate-union-2026-08-23.md) — 624 boundaries + 80 `deadState >= 0.98` internal peaks lifted ±4 candidate recall 66%->92%.
- [Side-switch continuity verifier (2026-08-23)](./side-switch-continuity-verifier-2026-08-23.md) — LOO continuity tail veto cut 5 FP with 25/25 TP kept (F1 44.64%->46.73%).
- [Side-switch parity feasibility (2026-08-23)](./side-switch-parity-feasibility-2026-08-23.md) — truth parity brackets 50/50 switches, but V5 emissions are asymmetric; persistence decoders failed.
- [Side-switch rare-event plan (2026-08-23)](./side-switch-rare-event-improvement-plan-2026-08-23.md) — roadmap for parity, continuity, candidate recovery, imbalance, calibration, and soft priors.
- [Side-switch full-video marker audit (2026-08-21)](./side-switch-full-video-marker-audit-2026-08-21.md) — exhaustive 50-event truth showing 66% gap-coverage ceiling and ranking 19 decoders.
- [Side-switch production state & serve grounding (2026-08-20)](./side-switch-production-state-experiment-2026-08-20.md) — V5 + 10 state inputs nudged precision; V6/hard gates rejected; suppression quarantined.
- [Side-switch V5 no-cadence (2026-08-20)](./side-switch-v5-no-cadence-2026-08-20.md) — exact weight parity, recall 31.43%->80.00%, proving cadence re-anchoring caused misses.
- [Side-switch V5 peak/count/context cleanup (2026-08-20)](./side-switch-v5-peak-cleanup-2026-08-20.md) — local-peak + soft-count former winner; 19-input context failed to transfer.
- [Side-switch v3 (2026-08-20)](./side-switch-specialist-v3-2026-08-20.md) ([plan](./side-switch-v3-on-device-plan-2026-08-20.md)) — 192×108 detector-free + cadence; rejected.
- [Side-switch v4 (2026-08-20)](./side-switch-specialist-v4-2026-08-20.md) — 7-frame net-normalized palettes; improved over v3, not promoted.
- [Side-switch v5 (2026-08-20)](./side-switch-specialist-v5-2026-08-20.md) — motion-component player isolation + score-zero anchors; strongest raw visuals, not promoted.
- [Side-switch v6 (2026-08-20)](./side-switch-specialist-v6-2026-08-20.md) — quantized MediaPipe person detector; higher AP, worse event F1; not promoted.
- [Side-switch V5/V5-state/V6 review UI (2026-08-20)](./side-switch-v5-v6-review-ui-2026-08-20.md) — 61-gap 3-variant proposal review timelines.
- [Side-switch v1 blur counterfactual (2026-08-20)](./side-switch-v1-blur-exclusion-counterfactual-2026-08-20.md) — removing blurry beach video lowered v1 primary metric.
- [Side-switch v2 (2026-08-20)](./side-switch-specialist-v2-2026-08-20.md) ([handoff](./side-switch-v2-execution-handoff-2026-08-20.md)) — adaptive near/far assignment; improved v1 ranking, decoder tuned to no-op.

### Foundational rally, audio, browser & baseline studies (2026-08-07 to 2026-08-19)

- [Production 2-model ensemble + disagreement review (2026-08-15)](./production-ensemble-review-evaluation-2026-08-15.md) — old prod + all-labels-v2 union, oracle disagreement review, 0–3 s `F1_padP_coreR`.
- [Environment-specialist rally experiment (2026-08-14)](./environment-specialist-experiment-2026-08-14.md) — all-label, grass-only, and indoor-only refits with walking/retrieval hard negatives.
- [All-model `F1_padP_coreR` ranking & score sweep (2026-08-13)](./all-models-f1-padp-corer-score-thresholds-2026-08-13.md) — validation ranking of 32 models across 0–3 s padding and 0.50–0.90 export filters.
- [Offline vs. browser padding comparison (2026-08-13)](./browser-on-device-padding-comparison-2026-08-13.md) — 2 s and 3 s offline vs. browser containment and F1.
- [Browser libswresample-WASM evaluation (2026-08-13)](./browser-libswresample-wasm-evaluation-2026-08-13.md) — 3-runtime PCM parity and 0–3 s containment lift.
- [WSL DINOv2 temporal execution (2026-08-13)](./dinov2-temporal-execution-2026-08-13.md) — Track T GPU study, primary and no-beach dev results.
- [Mobile browser cut-editor evaluation (2026-08-13)](./mobile-browser-cut-editor-evaluation-2026-08-13.md) — open-source editor/media engine survey and mobile timeline contract.
- [End-boundary & dead-state audio (2026-08-12)](./end-and-dead-state-audio-experiment-2026-08-12.md) — audio ablations and transition vs. global-dead control.
- [Small VLM feasibility & RTX 3080 plan (2026-08-12)](./small-multimodal-model-feasibility-rtx-3080-2026-08-12.md) — 12 GB WSL2 fit and staged hybrid plan.
- [Future feature backlog (2026-08-12)](./future-feature-experiment-backlog-2026-08-12.md) — prioritized non-ball and ball-dependent hypotheses.
- [Feature experiment order execution (2026-08-12)](./feature-experiment-order-execution-2026-08-12.md) — ordered run ledger and measured gates.
- [Multistate follow-up execution (2026-08-12)](./multistate-followup-execution-2026-08-12.md) — OOF diagnostics, conservative hybrid, duration, immediate-result, joint-emission, and edge-evidence studies.
- [Unsloth rally-window dataset (2026-08-12)](./unsloth-rally-window-dataset-2026-08-12.md) — deterministic 32 s video-conversation JSONL dataset.
- [Model-training execution handoff (2026-08-12)](./model-training-execution-handoff-2026-08-12.md) — Windows Unsloth and WSL DINOv2 training plans.
- [Full-video inference & crop padding (2026-08-11)](./model-inference-and-crop-padding-2026-08-11.md) — 27 artifacts and 0–3 s export-padding tradeoff.
- [Intel iGPU acceleration (2026-08-11)](./gpu-acceleration-2026-08-11.md) — CPU vs. VAAPI timings and opt-in fidelity gates.
- [Audiovisual feature ablation & pruning (2026-08-11)](./audiovisual-feature-ablation-2026-08-11.md) — 90-signal importance, nested ablations, and targeted pruning.
- [Serve-specialist experiments (2026-08-11)](./serve-specialist-experiment-2026-08-11.md) ([AV](./serve-specialist-audiovisual-experiment-2026-08-11.md), [stacking](./rally-with-serve-feature-experiment-2026-08-11.md), [gate/peaks](./serve-evidence-gate-and-peak-window-2026-08-11.md), [noise-normalized audio](./noise-normalized-audio-serve-experiment-2026-08-11.md), [v4/v5 fusion](./dual-serve-v4-v5-fusion-experiment-2026-08-11.md)).
- [Ball-presence pilot (2026-08-11)](./minimum-ball-presence-pilot-2026-08-11.md) ([model/effort screen](./ball-review-effort-screen-2026-08-11.md)) — 2,160-frame review, YOLOX-S/tiled detector gates failed, Sol-high benchmark.
- [Full-corpus labeling & training (2026-08-10)](./full-corpus-labeling-increment-2026-08-10.md) ([blind Sol prelabels](./blind-sol-prelabels-2026-08-10.md), [full-corpus training](./full-corpus-training-2026-08-10.md)) — 2.52 h / 151-min gold set, blind Sol passes, baseline training.
- [Real-footage v0 & completed-label pilot (2026-08-09)](./real-footage-v0-evaluation-2026-08-09.md) ([pilot training](./completed-label-training-2026-08-09.md)).
- [Beach cutting & VNL-STES reuse decision](./volleyball-cutting-vnl-reuse-decision.md) and [source-access log (2026-08-07)](./source-access-2026-08-07.md).

## Related context

- [Volleyball video app feasibility](./volleyball-video-app-feasibility.md) — initial product and capture feasibility (predates the source audit).
- [Full-NAS serving-side & side-switch diagnostics (2026-08-19)](./full-nas-side-diagnostics-2026-08-19.md) — 30-recording deduplicated corpus and review contract.
- [Serving-side review freeze (2026-08-20)](./serving-side-review-freeze-2026-08-20.md) — 1,424-rally near/far/ignore review freeze and split guardrails.
- [Serving-side specialist v1 (2026-08-20)](./serving-side-specialist-v1-2026-08-20.md) — 38-input baseline; failed on protected indoor video.
- [Serving-side specialist v2 (2026-08-20)](./serving-side-specialist-v2-2026-08-20.md) — court-relative phase-aware flow; 94.84% protected balanced accuracy.
- [Serving-side hybrid serve gate (2026-08-21)](./serving-side-hybrid-serve-gate-2026-08-21.md) — `both-models` rally recovery for missed serve-head detections.
- [Side-switch specialist v1 (2026-08-20)](./side-switch-specialist-v1-2026-08-20.md) — initial marker review freeze and 36-input baseline.
