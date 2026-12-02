# Android rally-start and serve-marker sync validation

Validated on 2026-09-08 against baseline `ee7a339` (0.10.13) on the `Pixel_10_Pro_API_37_24G` Android 17 emulator (debug build).

## Bug and reproduction

`RallyStartMarkerInstrumentedTest` opens `EditorActivity` on a 1-second fixture with one inferred rally (`0.500–0.900 s`) and its linked model serve (`0.500 s`), seeks on the timeline, and taps **Set rally start here** (starting from a fresh draft for each direction):

| Action | Saved rally start | Baseline serve time | Fixed serve time |
| --- | ---: | ---: | ---: |
| Move start forward to playhead | `0.650 s` | `0.500 s` | `0.650 s` |
| Move start backward to playhead | `0.125 s` | `0.500 s` | `0.125 s` |

The baseline failed both assertions and left the volleyball icon stuck at `0.500 s` while the green rally core moved (a persisted data bug, not just rendering). Seeking without tapping the start-edit button leaves markers unchanged.

## Root cause history

- `c4d8092` (2026-08-18, v0.10.2) added core trimming for cut bounds only.
- `dd90646` (2026-08-22) added serving-side markers with `rallyId` links, without syncing them to start-boundary edits.
- `64a5356` (2026-08-23) fixed score display across padding/joined gaps, but didn't update persisted marker timestamps.
- Draft loads and feedback imports also reseeded model markers from the original model anchor, overwriting edits with stale times.

## Fix

`EditorMath.alignRallyServeMarkers` syncs every marker with a matching `rallyId` to its cut's `coreStartMs`. It runs in start/range setters, draft reconciliation (covering manual handles, restored drafts, and async reseeding), and feedback import after cut reconstruction.

- Updates **only** the marker timestamp—ID, side edits, replay flags, tombstones, and original model evidence stay intact.
- Unlinked manual serves and side-switch markers keep independent timestamps.
- Padding edits, end-only edits, and splits don't move aligned serves or invent new ones. Older drafts with stale linked markers are repaired on load.

## Verification

- **Android unit tests (`testDebugUnitTest`):** 144 passed, including 5 new tests for bidirectional edits, clamping, range edits, padding, splits, disabled scoring, independent markers, manual linked rallies, tombstones, and legacy repair.
- **Emulator (`assembleDebug`, `assembleDebugAndroidTest`):** Both `RallyStartMarkerInstrumentedTest` cases and all 3 `ScoreTrackingUiInstrumentedTest` cases passed, verifying activity recreation, feedback export/import, the serialized MP4-export score snapshot, and stale legacy draft repair. (Tests verify source-timeline consistency and the export score state, not a fresh MP4 encode.)
- **Web & Python training follow-up:**
  - Importing the Android feedback fixtures into the web app (`importModelFeedbackProject`) originally reset `0.650 s` / `0.125 s` back to `0.500 s` on editor open; `scoreTrackingWithServingSideOutput` now preserves existing linked timestamps, and score-reducer tests confirm activation at the moved time.
  - Web validation also previously rejected cacheless Android exports whose zero-length numeric arrays encode as empty base64 strings; the validator now allows empty base64 strictly when the declared array length is 0.
  - 23 web tests, web TypeScript/static build, and 5 Python training-normalizer tests passed (the normalizer keeps `rawTime` and `time` at the moved timestamp with no timing adjustment; the 1-second emulator fixture was checked with only the `0.500 s` micro-range filter off because moving forward creates a `0.250 s` rally).
- **Build & artifacts:** Unsigned release AAB built as **0.10.14** (`versionCode` **28**) via `testDebugUnitTest assembleDebug bundleRelease` in `android/app/build/outputs/bundle/release/app-release.aab` (signing done by key owner; web fixes local/undeployed). Local logs/evidence under ignored `android/app/build/`: `rally-marker-before.log`, `rally-marker-before-evidence/`, `rally-marker-after.log`, `rally-marker-after-evidence/`, `rally-marker-roundtrip.log`, `reports/tests/testDebugUnitTest/index.html`, `moved-marker-web-before.json`, `moved-marker-web-after.json`, `moved-marker-training-parse.json`, `moved-marker-web-tests.log`, `moved-marker-prod-build.log`.
