# Suppression product implementation plan

> Historical plan. The apps no longer run suppression. Older projects retain their saved rallies, edits and cleanup decisions. New analyses never generate cleanup suggestions.

**Status:** Historical implementation plan. Both web and Android now ship cleanup—the default and label choices below reflect the original plan rather than current settings. Today's Legacy editors default to aggressive cleanup (`disable-initially`) when cleanup output exists; Android labels the levels **Off / Light / Recommended / Strong**, and neural rally models do not apply Legacy cleanup. See [Android editor docs](../android/README.md#native-editor-and-export).

## Goal and policy levels

Add the overlap-safe suppression specialist to the two-model Legacy rally ensemble (previous-production + all-labels-v2; neither v3 candidate is used) as an optional, review-first veto with four levels:

| UI label (plan) | Policy name | Agreement construction | Effect |
| --- | --- | --- | --- |
| No suppression | None | Disabled | Unchanged production output |
| Conservative | Zero non-exempt misses | `2.0 s` agreement padding; join gaps `< 0.5 s` | Fewest suggestions |
| Balanced | Aggressive intermediate | `1.5 s` agreement padding; join gaps `< 0.5 s` | Moderate suggestions |
| Aggressive | Raw connected | No agreement padding or joining | Most suggestions |

Keep historical policy names in diagnostics, feedback JSON, and help text. When all three active policies produce identical suggestion spans on a video, collapse the selector to one **Suppression suggestions** toggle backed by `conservative`.

## Fixed model and interval math

- **Artifact:** `suppression-overlap-exclusion-retrained` (artifact SHA-256 `39eddf58163901930434ea422a802686ae921ae1e8fe23c20a3c12e5f453da93`, weights SHA-256 `a943749b69c98a1bc926f8efc9fe60c67c1226534fe09a892c632519217aa3bb`).
- **Frozen decoder:** `1.0 s` smoothing, `0.75` enter / `0.65` exit, `0.5 s` min duration, `0.5 s` bridge gap, `0.25 s` short-event min, `0.9` short-event threshold. Do not swap in the re-tuned decoder or v3 candidates.
- **One-model-only gate:** Keep this gate on every policy—[the gate ablation](research/suppression-eligibility-gate-ablation-2026-08-18.md) showed removing it collapses all policies together and causes 75 full + 101 partial non-exempt rally losses. Any connected component containing intervals from both models is protected in full (including non-overlapping heads/tails).
- Let `P` = raw union of both models, `S` = decoded suppression clipped to `P`, `E_policy` = raw production time in one-model-only components. Suggested removal spans are `C_policy = P ∩ S ∩ E_policy`. Do all boundary math in integer milliseconds; a gap equal to the threshold is never joined.

## Product and UI behavior

- **Defaults & overrides:** New/migrated projects open on **No suppression** (exact match to prior exports). Activating a level highlights `C_policy` in red and pre-disables untouched suggestions. Toggling a suggestion between **Suppress** and **Keep** writes an explicit override. Switching to **No suppression** or another level preserves overrides by `logicalId` (absent spans turn dormant, never deleted).
- **Protecting user edits:** If the user already edited an overlapping inferred rally (enable/disable, trim, or manual replacement—not merely opening/seeking/selecting), keep the suggestion visible as **Edited rally—kept** (red outline + light hatch) instead of auto-suppressing. On legacy drafts, infer touched cuts by comparing against seed bounds and global padding. Manual ranges always win over automatic suppression.
- **Timeline styling:** Reserve red for suppression; move ignored intervals to neutral charcoal crosshatch. Use solid red + diagonal hatch (**Suppressed**), red outline + light hatch (**Suggestion kept**), and **Edited rally—kept** badges so color is never the sole cue. Clicking a red span selects the suggestion; show active policy, counts, and net export duration from the final materializer.
- **Next suppression queue:** When active suggestions exist, show **Next suppression** (`current / total`, plus Previous in the card or overflow menu). Cycles through all active suggestions (including kept/edited ones) in source order, wrapping around, pausing playback, centering the focused timeline, and seeking to `max(gameStart, suggestionStart - 2 s)` without changing Keep/Suppress state. Hide when empty (**No suppression suggestions for this game**) or when suppression is off.

## Shared data contract and final materialization

Freeze the algebra in one language-neutral golden fixture shared by TypeScript and JVM tests.

- **Analysis fields:** `productionComponents.{allLabelsV2, previousProduction}` (raw scored intervals), `suppression` (`modelId`, `artifactSha256`, `weightsSha256`, `decoderVersion`, `probabilities` aligned to `inferenceTimes`, decoded scored intervals, `suggestions[]` with `logicalId`, `start`, `end`, `score`, `sourceProductionIds`, `eligiblePolicyIds`), and `policyContractVersion`. Derive `logicalId` independently of the selected policy from the decoded suppression event identity plus intersecting raw production component IDs with millisecond-normalized boundaries, so user overrides survive policy switches even when displayed spans clip differently. Keep `suppression` identity separate from the base model ID so cached features can backfill old analyses.
- **Draft layer (separate from `EditableCut`):** `selectedSuppressionPolicy` (`none | conservative | balanced | aggressive`), `suppressionDecisionOverrides` (`logicalId -> keep | suppress`; tri-state where absent = default), `userTouchedCutIds`, and `suppressionContractVersion`.
- **Ordered materialization** (shared by web `buildFinalCutIntervals` and Android `EditorMath.finalIntervals`):
  1. Start with enabled inferred **raw cores**.
  2. Subtract applied `C_policy` spans (if active).
  3. Apply before/after padding (if a rally splits, outer edges keep custom padding and new internal edges get global padding), clip to game window, merge overlaps/touches.
  4. Union enabled manual ranges (never cut by automatic suppression).
  5. Join positive gaps `<` export join threshold (default `3 s`; exact `3 s` stays a cut).
  6. Subtract `ignoredIntervals` and never rejoin across them.
  Return provenance segments alongside intervals so timelines and JSON exports explain every second.

## Implementation checklist (web & Android)

- **Web (`prod/`):** Export deterministic runtime JSON + SHA manifest to `prod/public/runtime/`; add single-head runner beside `model.ts`; update `pipeline.ts`, `suppression-policy.ts`, `types.ts`, `product-analysis.ts`, `project-store.ts` (backfill older projects from cached base features without re-decoding); bump `CUT_DRAFT_VERSION` in `cut-draft.ts`; add controls, red overlays, navigation, and feedback/edit-list export in `CutEditor.tsx` / `CutEditor.module.css`.
- **Android (`android/`):** Bundle weights in `android/app/src/main/assets/` with hash verification and separate ID in `FeatureSchema.java`; add single-head mode in `ModelRunner.java`; extend `AnalysisEngine.java`, `AnalysisTypes.AnalysisResult`, `NativeProjectStore.kt` (augment from cache without re-extracting), `EditorSeed`, `EditorModels.kt` (bump `EDITOR_DRAFT_VERSION`), `EditorDraftStore.kt`, `EditorMath`, `ExportService`, `EditorActivity.kt`, `WholeTimeline`/`FocusTimeline` (with Compose semantics), and `ModelFeedbackExporter.kt`.

## Verification, rollout, and done criteria

- **Golden fixture & tests:** Cover partial overlaps, connected heads/tails, gaps (`0`, `0.499`, `0.5`, `2.999`, `3.0 s`), split rallies, padding-rescued spans, touched cuts, Keep/Suppress overrides, policy switches, manual overlaps, ignored intervals, identical-policy collapse, and empty/single suggestions across web unit/component tests, Android JVM (`ProductionEnsembleTest`, `EditorMathTest`, `EditorDraftStore`) and Compose tests, plus a real-recording web-vs-Android millisecond-exact parity check.
- **Rollout:** Land fixture + pure math -> package weights + storage behind flag -> add UI behind flag -> enable internally defaulting to No suppression (local feedback counters only, no telemetry) -> ship to production with an emergency hide flag once parity, migration, and preview-vs-export consistency pass.
- **Done when:** Both clients share the held model/decoder/math/wire format; No suppression matches prior exports identically; active policies pre-disable untouched spans without overwriting user edits; restart/policy switches preserve overrides; preview, duration, edit-list, feedback JSON, and MP4 export consume the same materialized intervals; and v3 candidates / re-tuned decoder are absent.

(Canonical metrics and model decision live in the shared-memory note **VolleyCut Suppression Product Options**.)
