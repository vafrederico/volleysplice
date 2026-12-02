# Reference project: serve-marker parity (2026-09-11)

Diagnostic comparing a saved iPad partial-window project for `indoor-source-05` (`6:28.065–11:38.938`, i.e. `388.065–698.938 s` inside the `1,105.817 s` video; ledger `private-reference-0224`) against compiled Android JVM code (`FeatureMath.contextualize`, `ModelRunner`, `ProductionEnsemble.merge`, `ServingSideModelRunner`, `ScoreReducer.seedModelMarkers`). No video was decoded and no model or project was modified.

## Result

**Android code reproduces all 16 original iPad serve markers identically when given the same saved features.** The extra markers compared to the full-recording Android reference come from different rally boundaries and ranking populations inside the partial window—not an iOS classifier or seeding bug.

| Input | Matrix size | Rally candidates in/overlapping window | Accepted original serves |
| --- | ---: | ---: | ---: |
| Exact iPad partial-window base + specialist features (Android JVM replay) | 1,243 × 104; 17 × 237 | 17 | 16 |
| Native Android full cache sliced to same window and reranked | 1,243 × 104 | 16 | 14 |
| Same native Android full cache evaluated over full video | 4,424 × 104 | 13 | 12 |

- On exact iPad inputs, all 17 rally starts/ends/agreements/Float32 confidences, all 17 serving-side probabilities, both serve-head peaks, sides, gate decisions, and verdicts match with **0** numeric difference. Reseeding the edited score state reproduces the saved state identically (including 4 tombstones and the manual side edit at `10:18.875`).
- Note: slicing the native full-recording cache keeps full-source temporal/audio edge context and skips regenerating specialist frames (so it tests the serve gate, not Near/Far classification or a fresh partial decode).

## Why marker counts differ

Both platforms anchor serve candidates to unpadded legacy ensemble rally starts (before suppression and gap joining):

- Either serve head `>= 0.85` within `±1 s` -> serve marker (`serve-head`).
- Else `both-models` rally -> **Review** marker (`production-rally-recovery`).
- Else single-model rally -> `not-serve` (no marker).

The iPad partial window yielded 13 `serve-head`, 3 recovery, and 1 rejected candidate (16 total; 4 were later deleted by the user, leaving 12 saved—and 11 visible since `R012` at `9:09.125` is excluded, alongside `R006` which had no marker; suppression suggestions are empty):

| Deleted marker | Source time | Reason | Original verdict |
| --- | --- | --- | --- |
| `serve-R002` | `6:44.875` | Both-model rally recovery | Review |
| `serve-R003` | `6:54.375` | Previous-prod serve peak `0.89936` | Far |
| `serve-R004` | `7:00.875` | Previous-prod serve peak `0.99041` | Near |
| `serve-R008` | `7:47.875` | Both-model rally recovery | Review |

Compared to the full-recording Android reference, 12 anchors match within 1 s (exact matches at `8:05.625`, `10:40.000`, `11:09.000`). The four extra iPad anchors (`6:44.875`, `6:54.375`, `7:47.875`, `9:09.125`) come from rally splitting when features are ranked over the shorter window:
- `6:27.625–6:58.375` -> starts at `6:28.500`, `6:44.875`, `6:54.375`
- `7:35.625–7:56.625` -> starts at `7:35.500`, `7:47.875`
- `8:59.500–9:17.625` -> starts at `8:59.875`, `9:09.125` (native had a single-model candidate at `9:11.875` rejected by the gate)

Because both F104 contextualization and serving-side ranking normalize over the active window's rows, changing the analysis window shifts predictions throughout the window.

## Padding and joining

Both clients share the same export rules: 2 s default before/after padding clipped to the game window (manual ranges use their stored keep bounds without adding padding again), configurable 0–10 s join threshold (default 3 s; positive gaps strictly below the configured threshold are joined), overlaps/touches merged even at 0 s join, suppression barriers preventing bridging, ignored spans subtracted without rejoining, and export unions never collapsing serve markers.

One edge difference exists: iOS explicitly clamps repadded veto fragments to source/game bounds (`EditorMath.swift:187`), whereas Android uses `coreEnd + afterPadding` without that clamp (`EditorModels.kt:438`). This didn't affect the reference project (no suppression suggestions).

Replaying `EditorMath.applyPadding` + `materialize` (`PaddingParityReplay.java`) and Swift `PaddingParityProbe.swift` (compiled with `ios/Sources/VolleyCore/*.swift` on the Mac, taking three arguments in order: saved native project, Android cases JSON, and output JSON) on the saved edited draft (source `0–1,105,817 ms`, window `388,065–698,938 ms`, join `3,000 ms`, `R006`/`R012` excluded) produced **exact matches across all four padding cases** (interval order, cut IDs, joined gaps, and score state):

| Padding | Intervals | Union duration | Joined-gap duration |
| --- | ---: | ---: | ---: |
| 0 s | 12 | 142.125 s | 7.000 s |
| 1 s | 11 | 167.060 s | 2.500 s |
| 2 s | 10 | 189.560 s | 1.500 s |
| 3 s | 10 | 208.560 s | 0 s |

(`ProjectContractTests.testStrictJoinThresholdAndIgnoredGapAreNotRejoined` separately tests the exact 3.000 s boundary.)

## Evidence and replay commands

Artifacts live in `${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/serve-parity/` (`comparison-summary.json`, `ServeParityReplay.java`, `replay.ps1`, `android-on-ipad-partial-input.json`, `android-native-same-window.json`, `android-native-full-replay.json`, `android-edited-padding-cases.json`, `swift-edited-padding-cases.json`). Note that the full-project Android editor snapshot is an imported project (matching native cache on 55/59 ranges), so native replay uses the archived Android cache.

```powershell
& ${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/serve-parity/replay.ps1 -Repo (Get-Location).Path -Mode ipad
& ${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/serve-parity/replay.ps1 -Repo (Get-Location).Path -Mode native-slice
& ${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/serve-parity/replay.ps1 -Repo (Get-Location).Path -Mode native-full
```

Code pointers: Android `ServingSideModels.kt:269–400`, `ScoreTrackingModels.kt:93–131`, `EditorModels.kt:393–540`; iOS `ServingSideInference.swift:118–246`, `ScoreTracking.swift:239–256`, `EditorMath.swift:187–249`.
