# Serving-side score tracking and video overlay: Android spec

**Android default** for compatible footage is [serving-side-joint-v1](../models/serving-side/README.md).
The [feature pipeline](../FEATURE_PIPELINE.md) defines its 2 Hz player inputs,
10 Hz ball windows, offline ranks and confidence rules. The existing serve
gate, review reasons, anchors and score editor apply to both paths.

The fixed-flight extraction, asset, ranking and flow details below describe the
237-column fallback for unavailable joint inference or unsupported video.
The neural fallback pairs these features with the selected rally encoder.
The Android joint model has a separate feature and cache contract.

## Scope and non-goals

Android must implement:
1. Serving-side inference for every included merged production rally.
2. The hybrid serve gate and review reasons.
3. Persistent, editable serve and side-switch markers.
4. Deterministic score reduction and point history.
5. Conditional score editor UI and guided-tour steps.
6. Source-timeline marker rendering and click/seek handling.
7. Optional live preview and burned-in MP4 score overlay.
8. Model-feedback schema v3 export/import parity.
9. Cross-platform parity fixtures for features, inference, scoring, and overlay layout.

Android shares player detections when both serving and switch scoring use
them. The legacy specialists can combine frame requests in one decode.
Neither client infers set boundaries, match format, serving player, penalty
points, or the winner of the final rally without a later serve. The point
history rail requires `renderScoreTimeline`. Serving features stay outside F104/520.

## Canonical web reference files

| Area | Web file |
| --- | --- |
| Runtime identity, feature names, ranking, logistic model, gate | `prod/src/lib/on-device/serving-side-model.ts` |
| Raw 82 + 155 extraction & orchestration | `prod/src/lib/on-device/serving-side.ts` |
| Cache identity | `prod/src/lib/on-device/serving-side-cache.ts` |
| Runtime artifact | `prod/public/runtime/serving-side-85bc3325fbd4.json` |
| Score schema & reducer | `prod/src/lib/score-tracking.ts` |
| Editor controls & timeline | `prod/src/designs/taste/index.tsx` (`ScorePanel`, `RallyDeskEventRail`, `RallyDesk`, `RallyDeskTimeline`) |
| Overlay layout & Canvas export | `prod/src/lib/score-overlay.ts`, `prod/src/lib/on-device/export.ts` |
| Persistence & feedback v3 | `prod/src/lib/cut-draft.ts`, `prod/src/lib/project-store.ts`, `prod/src/lib/model-feedback.ts`, `prod/src/lib/model-feedback-import.ts` |
| Guided tour | `prod/src/components/GuidedTour.tsx` |

## End-to-end lifecycle

The joint path collects players during the rally scan, then samples the
union of two ball windows around the sorted anchors. Only a deferral from
the first classifier can use the second answer. Both classifiers compute
ranks over every start. The following diagram covers legacy fallback.

```text
decode game window -> F104 rows
  -> run both 3-head rally bundles (retain both serve probability traces & decoded contacts)
  -> build overlap-union production intervals + agreement provenance
  -> run suppression specialist
  -> build serving-side timestamps + optional side-switch timestamps
  -> decode union in one shared specialist video pass
  -> extract raw 237-column rows -> tied-rank per column -> fixed-flight v3 + hybrid gate
  -> persist raw matrix, model ID, evidence, verdicts
  -> open editor and seed model serve markers
```

- Serving-side runs during initial inference before opening a new project. The default-off side-switch option is a distinct persisted per-project preference on both clients (and never disables serving-side): enabling it adds side-switch requests and inference to the shared specialist stage, while disabling it must skip side-switch inference and suppress only model-origin side-switch markers while preserving manual switch markers.
- Failures are recoverable: report the error, open the editor with completed rally/suppression results, never save a missing result as a valid cache, and let the user rerun just the specialist stage once source + serve traces are available (same for upgrading older projects after relinking).
- Ignored intervals, disabled rallies, suppression changes, team names, verdict edits, and side-switch markers must never re-trigger feature extraction.

## Candidate and cache identity

Anchor contract `merged-production-interval-start-v1`: take every valid included production interval, sort by `start`, `end`, then unique non-empty `id`, use `interval.start` as anchor, and keep `id`, `start`, `end`, and `agreement`.

The joint cache requires `serving-side-joint-v1`, the SHA-256 of its
[manifest](../models/serving-side/joint-v1/manifest.json) normalized to LF,
`serving-side-player-ball-2hz-10hz-v1`, and 470 raw float64 columns per anchor.
The 288 formation values precede 91 primary and 91 shifted trajectory values.
All paths check source, window, anchor and candidate identity. Restore
cached predictions under the model that produced them. Never relabel a
237-column result as a joint one.

The legacy fixed-flight cache requires all of the following.
- Model ID `serving-side-fixed-flight-v3`
- Fingerprint `85bc3325fbd43abba6ba3726ac091dc6a3a1eafc68d63d979cb2a7450eb49e06`
- Feature version `SERVSIDE237-FLIGHT` and anchor contract `merged-production-interval-start-v1`
- 237 columns, 1 row per candidate, exact matching candidate IDs, anchors, bounds, and agreement
- Source identity, display geometry/rotation, normalized ROI, game window, decode/runtime variant, and feature signature (separate from F104 cache; editor ignored ranges are NOT part of cache identity)

## Runtime asset validation

Package parameters matching `prod/public/runtime/serving-side-85bc3325fbd4.json` (SHA-256 `14f18bf0b0f326ccd7ef4b3d614a96a53dd9675df61813fd375677489d0e5a7c`). Fail hard on load if any of these mismatch:
- `schemaVersion: 1`, `kind: volleycut-serving-side-fixed-flight-runtime-v1`
- Model ID, fingerprint, feature version
- Exact 8 court-flow + 9 flight offsets, `192×108` resize, `4×6` grid
- Exact 237 ordered feature names, 237 finite imputation/mean/weight values, 237 strictly positive scales
- Finite bias and L2 values, plus exact side threshold, review band, and hybrid-gate policy

## Frame sampling and features

All timestamps are source-relative seconds. Crop display-oriented source coordinates by normalized ROI, stretch (`fit: fill`) to `192×108`, sample at `anchor + offset` clamped to `[0, duration - 0.01]`, and deduplicate equal clamped timestamps across candidates. Frame selection must be specified and parity-tested: if native MediaExtractor/MediaCodec cannot return the same visual sample as web `VideoSampleSink`, record the timestamp/frame-selection delta and prove final score/verdict acceptance on the release corpus rather than assuming compatibility.

- **Court-flow offsets (8):** `[-1.25, -0.75, -0.35, -0.10, 0.10, 0.30, 0.55, 0.85]`
- **Flight offsets (9):** `[-0.15, 0.05, 0.20, 0.35, 0.55, 0.80, 1.10, 1.40, 1.75]`

### Court-flow bank (columns 0–81, `v2:` prefix)

Farnebäck flow `(0.5, 2, 13, 2, 5, 1.1, 0)` on pairs `pre` (`0→1`, `1→2`), `contact` (`2→3`, `3→4`, `4→5`), `post` (`5→6`, `6→7`). Subtract full-frame median flow, threshold residual magnitude `>= 1` px, apply 3×3 morphological open, take 8-connected components, and summarize bottom 32% (`near`) and top 32% (`far`)—never use calibrated service-zone ellipses without a new feature version. Emit all 82 finite values matching `courtFlowFeatureNames()` (`flowMean`, `flowP90`, `activeFraction`, `largestComponentFraction`, `componentCountDensity`, `centroidX`, `centroidY`, `flowX`, `flowY` per phase/side plus near-minus-far and phase deltas).

### Fixed-flight bank (columns 82–236, `flight:` prefix)

Eight Farnebäck fields `(0.5, 3, 15, 3, 5, 1.1, 0)`. Fit affine x/y flow on the sparse sampling grid, keep the smallest 75% residuals and refit if `>= 6` samples remain, subtract affine field, normalize x/y by width/height and magnitude by diagonal, set `energy = max(normMag - max(0.00075, p90(normMag)), 0)`. Average pairs into `launch` (0–2), `early` (3–5), `late` (6–7). Per phase emit 24 normalized 4×6 cell energies, 4 energy-weighted row vertical flows, and 15 `FLIGHT_GLOBAL_STATISTICS`, plus 13 deltas each for `launchToEarly` and `earlyToLate` (155 finite values).

### Ranking, logistic classifier, and hybrid gate

Concatenate `[82 court-flow, 155 flight]`, reject non-finite values, and tied-midrank each column across all candidates (`((first + last) / 2) / (rowCount - 1)`, or `0.5` for 1 row):

```text
filled[i] = ranked[i] when finite, else impute[i]
z         = bias + sum(((filled[i] - mean[i]) / scale[i]) * weight[i])
nearProb  = sigmoid(clamp(z, -30, 30))
side      = near if nearProb >= 0.4783744762021848 else far
```

Then run the hybrid gate using both production bundles' serve traces within inclusive `±1 s` of the anchor (first peak wins ties; nearest sample if window empty; store model ID, threshold, peak prob/time, crossing, and nearest decoded contact):

1. Either head peak `>= 0.85` -> `isServe = true`, source `serve-head`.
2. Else, `agreement == "both-models"` -> `isServe = true`, source `production-rally-recovery`, add mandatory review reason `production-rally-recovery`.
3. Else -> `isServe = false`, source `none`, verdict `not-serve`.

Independently add review reason `side-score` when `0.3121748736511044 <= nearProb < 0.5028396703865513`. When `isServe` is true, any review reason sets verdict to `review` (otherwise verdict is the underlying `near` or `far`); when `isServe` is false, verdict stays `not-serve` even if `side-score` applies. Preserve underlying `near`/`far` and `nearProb` even under review, and never modify rally intervals.

## Score state, marker seeding, and reducer

Persisted schema v2: `enabled` (default `true`), `team1Name` (non-blank, default `"Team 1"`), `team2Name` (default `"Team 2"`), `serveMarkers` (id, timestamp, editable `near|far|review`, origin `model|manual`, optional immutable `modelSide`, `ignorePreviousPoint`, optional `rallyId`), `sideSwitchMarkers`, `removedModelMarkerIds` (unique tombstones).

- **Seeding:** One marker per non-`not-serve` candidate (`serve-<candidateId>`, timestamp = anchor, `rallyId = candidateId`, `side` and `modelSide` set to verdict). Reapplying cached output keeps user edits, replay flags, manual markers, and tombstones without resurrecting deleted predictions.
- **Filtering before reduction:** Drop serve markers in ignored intervals and model-linked serves on disabled/suppressed rallies (without mutating cached inference; unlinked manual serves survive). Never drop side-switch markers just because a provenance `sourceRangeId` is disabled/suppressed—only ignored intervals or explicit deletion remove them.
- **Deterministic reducer:** Team 1 starts `near`, Team 2 starts `far`. Sort by timestamp then ID. First visible serve sets server (no point). Each next serve awards 1 point to the next server unless `ignorePreviousPoint = true` (replayed/ignored) or `side = review` (unresolved). Odd count of switches with `switch.timestamp <= serve.timestamp` flips near/far mapping; switches never award points. Final rally needs a manual serve after it to award a point. Intentionally rules-light (no cap, win-by-2, sets, rotations, or sanctions).
- **Preview/export time boundary:** During dead time and leading padding, look up score/server using the closest next visible serve timestamp (so upcoming server shows through pre-serve padding); during core and trailing padding, use real source time. If a serve falls inside leading padding or dead time just before first-rally padding, use it before the marker and return to real time at/after it (never skip from serve 1 to serve 2 during rally 1 padding). When padding or a short joined gap merges multiple rallies into one final-cut interval, treat the internal bridge as the same rally unless a visible serve marker falls strictly inside that bridge.

## Editor UI, timeline, and video overlay

- **Controls (**BETA**, default on):** When off, hide all score UI/markers and reclaim layout width. Show editable team names, score, current server, **Review next** (cycles unresolved active serves excluding ignored/suppressed rallies, wrapping around), Near/Far correction (no separate Review button), ignore/replay previous point, add serve at playhead, add side switch at playhead, scrollable marker list (seek/remove), and point timeline rail above the list. Guided tutorial includes score steps only when enabled.
- **Timeline markers:** Thin vertical lines with clickable ball (serve) or two-arrows (side switch) icons that seek/select and scroll the marker list into view; lines never block drag/seek gestures on the rail.
- **Video overlay toggles:** `renderScoreOverlay` (per-project boolean, default `false`, indented under **Play final cut only**) toggles both preview and MP4 export without claiming a speed difference. `renderScoreTimeline` (per-project boolean, default `false`, shown only while `renderScoreOverlay` is on; cleared when `renderScoreOverlay` turns off) toggles the timed point-history rails.
- **Scoreboard layout (top-left):** `Team 1 name 🏐 | 00 | Team 2 name | 00`, 1–2 px black border, only bottom-right corner rounded, Team 1 `#d9342b` / Team 2 `#2367c9` with centered white text, volleyball icon right of serving team's name, white score cells with centered black 2+ digit scores, max width 96% of frame width (shrink name cells proportionally down to min width).
- **Point-history rail:** Appears right of the scoreboard when a point becomes visible at leading padding—two transparent stacked rails (`>= 2 px`, Team 1 `#d9342b` above Team 2 `#2367c9`) with winning-team circles containing white point numbers, dropping oldest circles from the left when full (no rally-number rail). Fades in `250 ms`, holds `2 s`, fades out `350 ms` using the exact same source-timeline boundary in preview and export.
- **Export freeze & rotation:** Freeze score state, filtered rally IDs, ignored intervals, active ranges, names, and render flags into the export job at queue time (never read a live draft from the foreground service), map clip timestamps back to source time, and verify 0°/90°/180°/270° rotation without double-rotating.

## Persistence, feedback v3, and Android map

- Migrate project/editor schemas atomically (existing projects keep cuts/suppression, default score tracking on, overlay off). Persist stage timings and profiler breakdown in **Analysis measurements**, and mirror web's live step panel (video, audio, rally, serving side, optional side-switch) with progress, elapsed time, rate, and ETA.
- Export and import [feedback schema v3](../prod/docs/model-feedback-bundle.md)
  with both serve traces, the serving model identity, its 237- or 470-column
  float64 matrix, anchor contract, candidates, probabilities, review reasons
  and both heads' evidence. Retain complete score state, tombstones, excluded
  rally IDs, point history, ignored ranges and final materialization provenance.
  Restore a project without running inference again. Large numeric arrays use
  base64 little-endian bytes with explicit dtype and shape. Exclude raw video.
  Keep `renderScoreOverlay` and `renderScoreTimeline` in edit-list JSON and
  portable UI v1 where adopted.
- **Android modules:** `ServingSideRuntime`, `ServingSideFeatureExtractor`, `ServingSideModelRunner`, `ServingSideCache`, `ScoreTrackingModels`, `ScoreReducer`, `ScoreOverlayLayout`, Compose controls/preview, and Media3 `CanvasOverlay`/`OverlayEffect`—wired through `ProjectAnalysisService.kt`, `NativeProjectStore.kt`, `EditorDraftStore.kt`, `EditorActivity.kt`, `ModelFeedbackExporter.kt`, `GuidedTour.kt`, and `ExportService.kt`.

## Acceptance gates

All 13 must pass before claiming Android parity:
1. Exact 82, 155, and 237 feature names and ordering.
2. Runtime asset hash validation and malformed-JSON rejection.
3. Raw feature fixtures for normal anchors and start/end clamping.
4. Tied-rank parity (ties + singleton `0.5`).
5. Logistic score parity (all-0.5 row -> `0.5428339645988896`).
6. Inclusive `±1 s` serve evidence, first-peak tie, and `both-models` recovery tests.
7. Cache invalidation on model/feature/source/ROI/window/candidate changes; no invalidation on ignored ranges.
8. Score reducer tests (first serve, winners, review, replay, equal-timestamp switch, disabled/suppressed rallies, ignored spans, missing final serve, dead-time/bridge bounds).
9. Migration, tombstone, edit-list, and feedback v3 round-trip tests.
10. Compose UI tests (conditional visibility, timeline drag-through).
11. Overlay layout/golden tests (SD/1080p/4K, long names, `> 9` scores, colors, centering, 96% width cap, rotation).
12. Encoded MP4 tests (A/V sync, duration, multi-interval score changes, cancel cleanup, playability).
13. Side-by-side web/Android run on identical physical videos, ROI, game window, intervals, and anchors, documenting any material drift.
