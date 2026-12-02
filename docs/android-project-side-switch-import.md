# Android project side-switch evidence

Android preserves `initialInference.sideSwitch` when importing schema v3 feedback bundles into a native project and editor seed. This includes the model ID, feature and candidate contracts, every Float64 proposal row, selected switch events (timestamps, probabilities, kinds, source-range IDs), and bundle warnings across saves and re-exports.

## `source.generateSideSwitchMarkers` and readiness

- `source.generateSideSwitchMarkers` is a boolean independent of whether raw switch output is present.
  - Missing field -> defaults to `true` (historical web behavior).
  - `null`, strings, or other non-booleans -> rejected.
  - Android always writes the boolean explicitly on export, including `false` when a disabled project still holds raw switch output. Existing native saved-project migrations keep their historical defaults.
- Missing or `null` raw output means evidence is unavailable; a valid zero-row matrix with no candidates counts as healthy, completed output.
- Once serving-side output is present, score preparation is ready if switch output is complete or switch generation is off; an enabled project missing switch output still needs preparation.

## Edits, tombstones, and reset

- Import and draft restore preserve moved automatic markers, manual markers, their provenance, and deleted-model-marker tombstones.
- **Reset** builds a fresh draft from the saved seed (`ScoreReducer.seedModelMarkers` receives the project's explicit detector preference): it clears manual edits and tombstones and restores original automatic switches if generation is enabled.
- When generation is disabled, existing edits survive until reset, and reset adds no automatic switches. Legacy edits without raw switch evidence stay usable, though reset can't rebuild automatic events that were never saved.

## Strict import validation

Before creating a project, changing selection, or touching caches, the parser checks:

- Supported 34-column feature contract and candidate contract
- Integer dimensions, `<= 25,000,000` numeric values, exact little-endian Float64 shape, and canonical base64 byte length before allocating the matrix
- Finite feature values, valid non-duplicate events, in-range numeric timestamps and probabilities, and well-formed source-range ID arrays

Archived model IDs and fingerprints are kept as stored evidence for a valid data contract—they don't enable or qualify a detector for fresh analyses.

## Interop, tests, and integration notes

- Follows web implementation `fb060369488a0a5a7c04d13996046e756db3317b`. The shared synthetic fixture `android/app/src/test/resources/side-switch-web-project.json` was generated and validated by that revision's web exporter/validator (using production component IDs and rally agreements so it also passes Android serving-side checks).
- `SideSwitchFeedbackTest` exercises the parser, exporter, stored-project and editor-seed codecs, marker reducer, and reset path, writing both preference variants to ignored build output for web-parser validation.
- `SideSwitchFeedbackInstrumentedTest` tests disk persistence, reopen, metadata relinking, reset, and pre-publication rejection (not physical document providers, source fingerprints, MP4 export, or fresh inference).
- Keep this importer/exporter support independent of `corrections.ui` when integrating with portable review preferences. This work builds on the Android cacheless-cleanup archive base and stays separate from unreadable-draft and draft-save-error changes.
