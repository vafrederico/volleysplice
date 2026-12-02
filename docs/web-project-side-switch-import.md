# Web project side-switch evidence

Feedback versions 1–3 may include `initialInference.sideSwitch`. Missing or `null` means no raw switch output was saved; a valid object with zero candidates (including a zero-row matrix) is a completed result, not missing data.

## Parsing and `source.generateSideSwitchMarkers`

- The web parser preserves model ID, fingerprint, feature version, candidate contract, the full Float64 feature matrix (all proposals), and selected switch events (IDs, timestamps, probabilities, kinds, source-range IDs). Selected events may be fewer than matrix rows.
- Validation fails with a field-specific error on unsupported feature/candidate contracts, wrong dimensions, non-finite values, duplicate event IDs, invalid kinds/probabilities/timestamps, or bad numeric encodings. Imported model identity is kept even if the current runtime can't reuse it.
- `source.generateSideSwitchMarkers` records the original analysis toggle (mapped to `sideSwitchEnabled` on the local project and re-exported under the same native feedback key). It is independent of raw output presence: an explicit `false` survives import, storage, and re-export even when raw evidence exists; an absent field defaults to `true` (historical web behavior).

## Restoration, reset, and tests

- Draft restore preserves edited automatic timestamps, manual markers, and deleted-model-marker tombstones.
- **Reset project changes** rebuilds markers from raw inference (restoring original automatic timestamps/provenance, clearing manual edits and tombstones, recalculating score). When `sideSwitchEnabled` is `false`, saved corrections survive until reset, and restoration/reset create no automatic switch markers. Legacy bundles without raw output stay editable, though reset can't recreate missing automatic switches.
- Synthetic fixture [`tests/fixtures/web-side-switch-project.ts`](../tests/fixtures/web-side-switch-project.ts) (3 proposal rows, 2 selected switches of different kinds, a moved auto marker, a removed auto marker, and a manual marker) plus `npm run test:side-switch-import` in `prod/` cover import, download, reimport, reset, undo/redo, scoring, and IndexedDB reopen without source video or inference.
- **Integration notes:** Pass the project's `sideSwitchEnabled` (never infer it from raw output presence) into `withModelScoreMarkers`, `createModelReviewDraft`, and `useDesignReview`'s `scoreRecovery` refresh path. Keep `generateSideSwitchMarkers` under `source` (separate from `corrections.ui`). Only the three corresponding lab helper/type/exporter copies and their LF-normalized hashes update here.
