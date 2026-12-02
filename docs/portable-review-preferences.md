# Portable review preferences (UI extension v1)

Feedback/project JSON remains `volleycut-model-feedback` schema **version 3**, with an additive `corrections.ui` object matching iOS's `corrections.ui.preferences.chapterOptions` structure. Web local drafts stay at version **16** and keep this envelope in `portableUi`. Suppression, markers, scoring, padding, and export math do not change.

```json
{
  "corrections": {
    "ui": {
      "schemaVersion": 1,
      "preferences": {
        "cutPreviewEnabled": false,
        "renderScoreOnPreviewVideo": true,
        "renderScoreOnFinalVideo": true,
        "renderScoreTimeline": false,
        "fadeScoreOverlay": false,
        "playbackRate": 1,
        "confidenceReviewThreshold": 0.7,
        "reviewedCutIds": []
      }
    }
  }
}
```

## Fields, defaults, and precedence

Every preference is optional on input; v1 writers emit all known fields. Explicit values always override device/client defaults. For legacy files without a versioned UI envelope (including unversioned iOS UI objects, which web upgrades to v1 on export), keep each platform's historical defaults: web = preview/final score on, timeline off; Android = final score/timeline off; iOS = final score/timeline on.

| Key under `preferences` | Type & allowed values | v1 default | Meaning |
| --- | --- | --- | --- |
| `cutPreviewEnabled` | boolean | `false` | Play final cut instead of full source in the editor |
| `renderScoreOnPreviewVideo` | boolean | `true` | Show score overlay on editor preview (independent of export) |
| `renderScoreOnFinalVideo` | boolean | `true` | Burn score overlay into exported video |
| `renderScoreTimeline` | boolean | `false` | Include point timeline in score overlays (preview & export) |
| `fadeScoreOverlay` | boolean | `false` | Fade score overlay around point events instead of keeping it always visible |
| `playbackRate` | finite number in `[0.25, 8]` | `1` | Speed multiplier (`1.5` = 1.5× speed; never percent or ms) |
| `confidenceReviewThreshold` | finite number in `[0, 1]` | `0.7` | Confidence cutoff below which inferred rallies require review |
| `reviewedCutIds` | unique nonempty strings (`<= 2048` IDs, each `<= 256` UTF-16 code units) | `[]` | Reviewed inferred (`cached-label`) cut IDs from `correctedRanges` (not display labels or marker IDs) |

Platform mapping rules:

- **Score flags:** Web maps `renderScoreOnPreviewVideo` to `draft.renderScoreOverlay`. Native clients must map **`renderScoreOnFinalVideo`** (never `renderScoreOnPreviewVideo`) to their native `renderScoreOverlay` switch. Score tracking `enabled` is a separate gate—disabling it hides output without clearing preferences, and timeline/fade preferences persist even when score output is off.
- **Compatibility alias:** Root `editorPreferences.renderScoreOnFinalVideo` (PR8) is a legacy alias. Validate it even when shadowed. Priority: canonical `corrections.ui.preferences.renderScoreOnFinalVideo` -> alias -> default. Web writes the alias from the same active value.
- **Playback speed:** Web accepts any speed in `[0.25, 8]` and adds imported speeds to the standard `1, 1.5, 2, 4, 8` menu. If a native client cannot play an exact speed, it must keep the exact wire value intact, disclose any nearest-rate substitution, and re-export the original value unless the user changes it (never silently rewrite `1.5` to `1`).

## Unknown extensions and future versions

- `ui` and `ui.preferences` must be plain JSON objects (never arrays or `null`). Recursively preserve all unknown keys—including nested arrays and `null`s—at both levels. In particular, web keeps `preferences.chapterOptions` opaque without letting web chapter controls overwrite it.
- In web, active draft fields own supported preferences while `portableUi` acts as the transport envelope. On export, copy the envelope and overlay current known values while keeping unknown siblings. Preserve `portableUi` across reconnects, saves, resets, and undo/redo (reset resets supported settings to model defaults without touching unknown extensions or future versions). Saved project fade overrides device-local fade on open/reopen and participates in undo/redo; playback rate and cut-preview stay outside review undo.
- `ui.schemaVersion` must be a positive safe integer (absent = legacy unversioned layout). Retain unsupported newer versions **whole and opaque** without activating, editing, or downgrading them—fall back to legacy consumer defaults (plus the PR8 alias) locally, while still validating reserved field types/ranges and envelope size limits.

## Validation limits and fixtures

Reject invalid values before creating or saving a project—never coerce bad types into defaults, and never spread unvalidated JSON into app objects. Both import and export enforce:

- `<= 65,536` bytes compact UTF-8 JSON
- `<= 4,096` total JSON value nodes (counting `ui` itself), max nesting depth `16` (`ui` = depth 0)
- `<= 16,384` UTF-16 code units per string value
- Only JSON `null`, booleans, finite numbers, strings, arrays, and plain objects; reject `__proto__`, `constructor`, and `prototype` keys at every depth
- Export fails rather than truncating extension data.
- On import and export, every `reviewedCutIds` entry (including in future UI versions) must match a current `cached-label` cut in `correctedRanges` (manual cuts and `initialInference`-only IDs don't count; absent list is valid). If a reset removes a referenced cut in a future-version draft, keep the future envelope intact locally and fail archive export with a clear error rather than stripping IDs or downgrading the envelope.

Shared synthetic fixture & tests:
- [`tests/fixtures/portable-review-preferences.json`](../tests/fixtures/portable-review-preferences.json) — UI fragments to overlay onto a synthetic v3 project with inferred cut `R001` (`portableUi`, `legacyIosUi`, `futureUi`, `invalidUi`).
- [`tests/web/prod-model-feedback-project-import.test.mts`](../tests/web/prod-model-feedback-project-import.test.mts) — full export/import/re-export tests.
- [`prod/scripts/test-review-persistence-ui.mjs`](../prod/scripts/test-review-persistence-ui.mjs) — RallyDesk persistence harness (no inference or video encoding; physical playback and encoded MP4 remain manual release checks).
