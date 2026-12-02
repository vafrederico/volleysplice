# Project interoperability audit (2026-09-11)

Frozen snapshot auditing cross-platform exchange via `volleycut-model-feedback` schema v3 (no app code changed during this audit). Note: iOS's `volleycut-ios-project` file in `Documents` is local-only, not an interchange format. Source media, Photos IDs, and Files bookmarks are never exported—the receiving device relinks its local video.

## Confirmed exchange coverage

| Direction | Verified evidence | Known limit |
| --- | --- | --- |
| iPad -> Android | Real file-picker import of full iPad export + relink: 59 ranges, 52 logical clips, 688.375 s final union | Didn't verify lossless re-export or all prefs |
| iPad -> web | `importModelFeedbackProject` accepts full exports and PhotoKit projects (`DE210934`, `11F6841F`), keeping features/cuts/scores | Parser test, not browser file-picker/relink UI; drops `chapterOptions` |
| Android -> web | Real Android export accepted (`docs/android-rally-start-marker-validation.md`) | Parser check only, not full editor/re-export |
| Android -> iPad / web -> iPad / web -> Android | Shared v3 implementation and unit/importer tests | Full real-device UI + re-export cycle not yet run |

Test run at audit time: 17/17 web project import/store tests passed; a 50×104 iPad payload with `corrections.ui.preferences.chapterOptions` passed Swift `VolleyProjectCheck` (retaining options, features, and inference), while web accepted the file and dropped `corrections.ui`. Artifacts: `${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/project-interop-audit/`.

## Confirmed round-trip gaps (as of audit date)

1. **Android drops imported raw side-switch inference:** `ModelFeedbackImporter.kt:133` only checked payload presence to set `sideSwitchEnabled`, omitting raw switch output from `NativeProject`, so `ModelFeedbackExporter.kt:268` emitted `null`—causing a second import to disable switching and drop model switch markers (`ScoreTrackingModels.kt:132–137`). *(Source-confirmed; see later side-switch import docs for subsequent fixes.)*
2. **Chapter preferences dropped by web and Android:** iOS writes `corrections.ui.preferences.chapterOptions`; web dropped it and Android omitted it when rebuilding corrections.
3. **Overlay toggles default differently:** Shared v3 lacked score/timeline render flags—Android imported both as `false` (`ModelFeedbackImporter.kt:453–454`), while iOS defaulted them to `true` (`ProjectDocument.swift:101–102`).
4. **Review progress & UI settings reset:** Reviewed cut IDs, confidence threshold, playback rate, and final-preview preferences were omitted from v3 exchange.
5. **Legacy `suppressionInitialBehavior` drift:** Android exported it but defaulted to `disable-initially` on import (whereas iOS restored `highlight-only`), potentially altering untouched suppression spans (nested policy, overrides, scopes, and touched IDs did import).

True cross-platform acceptance requires checking features, inference, cuts/padding/gaps, ignored spans, suppression, scores/tombstones, review state, and export prefs after **import + relink + re-export**—not just parser acceptance or single-platform round-trips.
