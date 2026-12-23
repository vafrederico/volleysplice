# Courtside Deck rally review (iOS)

**Rallies** is the default workspace. **Rallies**, the full **Editor**, and **Export** share one `ProjectDocument.draft`, score state, AVPlayer, playhead, and playback rate (only tab and list scroll position are view-local).

Follows Android Courtside Deck C1 (including the linear timeline restored before `91b6e6d3`; see [`RallyReviewWorkspace.kt`](../android/app/src/main/java/com/volleycut/nativeanalysis/RallyReviewWorkspace.kt), [`RallyReviewModels.kt`](../android/app/src/main/java/com/volleycut/nativeanalysis/RallyReviewModels.kt), and [native captures](../artifacts/design-experiments/courtside-deck/native/verification.json)). Uses C1 tokens (`#eef3f4` ground, `#131416` ink, `#5d5f60` muted, `#1b6c80` teal, `#cdced1` control, `#f4f6f8` raised) with system sans typography scoped to Rallies; the full Editor keeps its own palette.

## Workflow and interaction rules

- **Focused review:** Real video is the primary region. `RallyReview` groups clip, cleanup, and serve review by rally (orphan cleanup/serve items remain reachable; ignored footage is skipped). **Next review** enables only once the current rally's clip, cleanup, and serve decisions are resolved, and never auto-resolves other rallies. It advances from the selected rally in list order and wraps at the end, regardless of playback position or overlapping padding. **Previous rally** and **Next rally** include removed rallies so a removal can be undone.
  - **Keep/Remove** resolves logical cleanup fragments together while leaving serve decisions independent. **Near/Far** edits or creates a serve marker; **Not a serve** removes/tombstones it.
  - **Keep/Remove** shows the rally's current inclusion when navigating, including automatically kept rallies. Both buttons stay unselected while clip or cleanup review is pending. A pending serve alone leaves the clip choice visible and still blocks **Next review**.
  - Rallies shows `Reviewing # rallies` with `All rallies (#)` (`->`); **All rallies**, **Add missing rally**, and **Editing rally #** each show `<- Review rallies`. Opening a rally with pending decisions enters Review mode; ready rallies enter Editing mode (resolving a review stays in Review mode). No progress bar or checked fraction in Rallies; root review metrics appear only in Editor and Export.
- **Top bar, settings, & playback:**
  - Centered pills between equal side lanes; project picker (up to 2 lines, showing ready/queue/processing/attention status in the menu), arrow/trash, and trailing Settings stay inside horizontal safe areas. Landscape puts review metrics immediately left of Settings (multi-line labels); narrow portrait uses a full-width summary row with three equal review buttons.
  - Both team names edit inline at the top of **Settings > Project settings** alongside **Save project** (no nested navigation, and the duplicate team/score strip above the video is removed—the video keeps its score overlay). Queue opens from Settings (no persistent bottom strip).
  - **Previous rally**, **Next review**, and **Next rally** sit below the scrolling controls (full touch targets even when scaled) and preserve play/pause/waiting intent. Focused views stop playback at the rally's retained end via AVPlayer's boundary observer (Play restarts at the rally when needed); **All rallies**, **Add missing rally**, **Editor**, and **Export** release that boundary.
  - Tablet portrait prioritizes video height; tablet landscape has a draggable video/detail divider shared by focus and browser (suspended in Add mode so it doesn't steal timeline touches). Both Rallies and Editor render the same score overlay, point history, and fade inside video bounds.
- **Linear trim timeline:**
  - Shows one linear source-time scale containing the selected rally, its padding, and both adjacent rallies, including removed ones (real proportional gaps, symmetric context around core midpoint, never compressing gaps or auto-zooming short cores; 1 s nudge buttons handle tiny cores). Full Editor keeps its core detail scale on wide layouts; phone portrait Editor and both Rallies workspaces use half-height core handles with full-height touch targets.
  - Trimming pauses playback, uses frozen drag geometry (touching off-center never jumps), keeps the viewed frame if still inside the updated padded range (clamping only if excluded), re-resolves merged groups after writes (serves and unresolved reviews still block merges), and keeps linked serve markers aligned.
- **All rallies (Browse) & 2-column source sidebar:**
  - Scrollable rows (rally #, score, source time—no thumbnails). Tap an unselected row to select and seek while staying in Browse; tap the already-selected row to open its controls (no timed double-tap; explicit **Edit** button remains). Manual scrolling suspends follow; source seeking selects rallies and resumes follow (gaps keep selection and highlight **Add missing**). On iOS 18+, native scroll phases observe drags without fighting the scroll view.
  - 96-pt sidebar holds two chronological source-timeline columns (left = first half, right = second half; 44-pt touch targets; cross-midpoint rallies draw in both; **Hide/Show timeline** toggles both). A filled dot marks playback; matching 14-pt white-filled dark-outlined diamonds (`5 pt` radius, `2 pt` stroke, `6 pt` after the rally number) mark the list-center rally on both the sidebar and list row without seeking or altering selection.
- **Inline Add missing rally:** Replaces the detail pane while keeping player and transport visible. Wraps its direct-seek timeline across 3 compact rows (no extra slider/nudges). Top row has `Start` (anchored), `End` (follows playhead), and `Reset`; bottom button switches from `Mark start at [playhead]` to `Mark end & add rally` (rejecting overlaps with existing rallies/ignored spans, reverse ranges, and `< 500 ms` ranges; **Cancel** discards cleanly).
- **Compact phone portrait Editor:** Keeps **Play only final video** under **Now reviewing**; top review buttons seek without jumping outer scroll; **Current rally** heading holds prev/#/next buttons; omits Preview rally, Reset extra time, 0.1 s nudges, and redundant confidence/timestamps (Android portrait also omits Preview rally and Reset extra time).
- **Settings, Export, & Tutorial:** Export owns score visibility/fade, point history, MP4 save, chapters, and project save; Settings owns options, queue/storage, version, reanalysis, and tutorial replay (tutorial points to real controls, only changes navigation, migrates unfinished legacy steps). Debug [Test as iPhone](README.md#testing-phone-layouts-on-ipad) applies phone bounds/rules on iPad while preserving state.

## Validation history and commands

Serial validation commands (Mac/WSL `xtool` lab):

```powershell
& "$env:VOLLEYCUT_IOS_LAB_ROOT/xtool/test-xctests.ps1" -SourceRoot $PWD -Target portable
& "$env:VOLLEYCUT_IOS_LAB_ROOT/xtool/test-app.ps1" -SourceRoot $PWD
& "$env:VOLLEYCUT_IOS_LAB_ROOT/xtool/test-app.ps1" -SourceRoot $PWD -Configuration release -NoInstall
```

- **Latest Android-parity pass:** 259 portable XCTests passed (`RallyReviewTests`, `RallyTrimTests`, `PhoneTestLayoutTests`), ARM64 Debug build/sign/install, and physical iPad checks (`440×956`, `375×667`, iPad landscape) covering both source columns, matching diamonds, scroll/follow, row taps, inline 3-row Add, and divider locking. Hosted/UI tests typechecked for ARM64 (not executed).
- **Build 1.0.0 (4) (team settings):** 207 portable XCTests + 10 physical iPad checks + Android `0.10.34-debug` (250 JVM tests + Pixel checks; [receipt](Previews/CourtsideDeck/team-settings-verification.json)).
- **Build 1.0.0 (3) (refinements):** 207 portable XCTests + 32 physical iPad checks across all 4 phone presets and iPad orientations; Release built/signed with `-NoInstall` confirming debug keys stripped; Android `0.10.33-debug` (250 JVM tests + 2 Pixel checks; [receipt](Previews/CourtsideDeck/refinement-verification.json)).
- **Baseline:** 206 portable XCTests + 76 physical iPad checks across 4 layouts ([receipt](Previews/CourtsideDeck/device-verification.json)); production bundle ID remains `com.volleysplice.VolleySplice`.
- **Limits:** All device checks above used the short synthetic fixture—real iPhone hardware, long-video decode/export, VoiceOver, Dynamic Type, multitasking, and hosted/UI XCTest execution still need separate hardware runs.

## Local Tokamak preview

See [the preview harness](Previews/CourtsideDeck/README.md). Compiles the real decision/serve/nudge/navigation SwiftUI controls locally via Tokamak StaticHTML (synthetic layout/score/video; `CoreTrimSurface` is ARM64-only) and saves three HTML probes. Tokamak is not Apple's SwiftUI renderer—actions don't run and layout widths differ—so treat it only as a local compile/content aid, not layout verification.
