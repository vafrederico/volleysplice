# Android portable review preferences

Android implements the [shared UI v1 contract](portable-review-preferences.md) without changing feedback schema v3 or cleanup/export geometry. The contract doc and synthetic fixture match the web implementation verbatim and should stay identical.

## Platform behavior

- **Score overlay:** `corrections.ui.preferences.renderScoreOnFinalVideo` controls burned-in score export. Because Android shares one switch for preview and export, the web-only preview preference is preserved untouched on round-trip. Score tracking itself stays a separate toggle; turning off score rendering still keeps timeline and fade choices.
- **Playback speed & confidence:** Imported speeds in `[0.25, 8]` are stored as doubles, added to both speed menus, passed straight to Media3's float playback API (never snapped to the nearest preset), and survive local drafts and export. The confidence slider keeps the original wire probability until changed.
- **Reset:** Restores Android's normal new-edit defaults while keeping unknown extension keys and the web-only preview preference.
- **Local drafts (v9) & unsupported UI versions:** Local drafts store the raw UI JSON. Saved project fade preferences override device defaults on reopen (`PortableReviewPreferences.onOpen` must stay in the initial draft path, and draft copies must keep the envelope and fade priority). Unsupported UI schema versions pass through persistence, edits, reset, and export unchanged, with a notice in the editor that they aren't applied locally.

## `reviewedCutIds` validation on export

Archive export validates reserved future `reviewedCutIds` against the inferred cuts currently in `correctedRanges`:

- An absent list is valid; IDs pointing to removed cuts, manual cuts, or initial inference alone fail with a clear error.
- Reset (even repeated resets) keeps the full future envelope, including stale IDs, in local storage—export never silently strips them or downgrades the envelope.
- Validation and serialization finish before opening the output stream, so a validation error never overwrites an existing file. The editor catches it, shows a dismissible error dialog in every layout (including the desktop Export tab), and leaves the local project intact.

## Test coverage

- `PortableReviewPreferencesTest` covers feedback parse/export/reimport, shared fragments, bounds and strict validation, alias precedence, local persistence, legacy migration, source revision changes, reset, stale future IDs after reset, unchanged future reimport, malformed IDs, nested opaque data, destination safety on failure, and a control test confirming the importer rejects the old dangling-ID archive.
- `PortableReviewPreferencesInstrumentedTest` tests Android file persistence, fractional speed menus, Media3 speed calls, and the future-ID export error dialog with synthetic state (no inference or private media required).
- Physical-device playback, web round-trip exchange, and encoded MP4 output remain manual release checks.
