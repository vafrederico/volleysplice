# Scoreboard, sets and multiple matches in one video

**Status** — Product specification for Rallies and Editor. The interactive web mock illustrates the flows. This document describes the target behavior. Decisions marked **Proposed** cover cases the mock does not settle.

Someone reviewing a recording should be able to fix a missed point, follow the same teams into another set, start over with different teams, or finish a cut without labeling serves. All four flows stay in the existing workspaces. No new tab is needed.

The behavior is shared across web, Android and iOS. The web mock supplies the layout reference. Use platform menus, sheets and color pickers on mobile.

| Scope | Applies to | Ends when |
| --- | --- | --- |
| Video | Scoreboard visibility and whether serve labels need review | The switch changes |
| Match | Team identities, names, colors, row layout, scoreboard size and whether to display tracked wins | The next match starts |
| Set | Starting points and court assignment | A point, correction, side switch or new boundary changes the relevant value |
| Correction | Absolute points going into a rally, followed by normal counting | The next correction, set or match starts |

## Which action should I use?

| What happened in the recording? | Action | What changes? |
| --- | --- | --- |
| A point was missed or the score is wrong | **Correct score** | Enter the score going into this rally. Count forward from those values. |
| The same teams changed ends during a set | **Add team switch** | Swap the near and far teams. Keep all points and sets. |
| The same teams are playing another set | **Start new set** | Reset points, record the previous winner if known, and keep or swap ends. |
| A new game starts, with the same or different teams | **Start new match** | Start independent points, set totals, team assignments and appearance. |
| The recording starts partway through play | **Edit starting score** | Enter the teams, sides, points and optional sets already won before the first rally. |
| A team name or color is wrong throughout a match | **Team names & appearance** | Update that match, including its earlier sets. |
| Only the cut matters | Turn **Scoreboard** off | Hide the overlay and skip serve-only review work. Preserve all score data. |

## 1. One menu on the video

Keep one dropdown inside the video picture in both **Rallies** and **Editor**. When scoring is enabled, show just the chevron beside the score, or just below when space is tight or the point history is visible. Tapping the score also opens the menu. When scoring is disabled, show **Scoreboard ▾** in the same corner where the score normally appears, inside the picture even with letterboxing. Fading or hiding the preview while scoring is enabled keeps the chevron alone. Controls never appear in the exported video.

The menu shows the target rally and source time, for example **Before rally 68 · 28:36**. Its order is **Scoreboard** switch, **Correct score**, **Start new set**, **Start new match**, **Score changes**, then **Team names & appearance**. At an existing change, offer **Edit correction**, **Edit set start** or **Edit match start**. At the first rally, offer **Edit starting score** instead of inserting another start.

| Surface | Behavior |
| --- | --- |
| Rallies | Keep trimming, splitting, side switches and replay tools in **More editing tools**. Open score changes through the video dropdown or **All rallies**. Keep the review controls in place by omitting change rows from the current rally. |
| Editor | Use the on-video dropdown for corrections, sets and matches. Keep the score and team names read-only in **Serves & sides**. Show saved changes in the event list and on the game timeline. Selecting a saved change opens its form. |
| Both | Edit names and style only through the video dropdown, with name entry also available during match setup. Remove duplicate scoreboard switches from the sidebar, player transport and settings. Keep the same selection and saved state when switching workspaces. |
| Compact screens | Place the video above the Editor's score marker list so a long match cannot push the dropdown out of view. Open the platform's anchored menu or sheet from the same trigger. Keep the score preview visible while editing. Allow scrolling to reach every action. |

Opening a score form pauses playback and fixes the target until the form closes. In Rallies use the selected rally. In Editor use the rally under the playhead. **Proposed** — In a gap, show the next rally and its time explicitly. After the last rally or without a target, disable insertion and explain how to select a rally. The project switch and history remain available.

## 2. Scoreboard switch and review

**Scoreboard** applies to the entire video, including every set and match. Toggling it takes effect immediately, keeps the menu open and preserves the playhead. Opening the dropdown alone changes nothing.

| Behavior | On | Off |
| --- | --- | --- |
| Player and export | Show the score for the current match and set. | Hide score, server, sets and point history. The player keeps the menu button. |
| Rally decisions | Show Keep/Remove and Near/Far/Not a serve. | Show Keep/Remove only. Hide serve decisions and disable their shortcuts. |
| Next review | Include unresolved clip or serve decisions. | Include unresolved clip decisions. Ignore missing serve sides. |
| Saved work | Use existing markers, names, styles and score changes. | Retain all of them. Skipping a label never marks it reviewed. |

Keep score changes and names accessible while off. In the appearance form, show a temporary preview labeled **Preview only. The scoreboard is off.** Applying a style leaves the switch off. Closing the form restores the hidden state.

### Review eligibility

Calculate eligibility from the outstanding decisions each time the switch, a label or clip inclusion changes. Use the same result for **Next review**, its **R** shortcut, pending counts, review highlights, completion and serve-related export warnings. Preserve existing eligibility rules for ignored, excluded and suppressed material.

| Outstanding work on a rally | On | Off |
| --- | --- | --- |
| Nothing | Skip | Skip |
| Near/Far only | Review serve | Skip |
| Keep/Remove only | Review clip | Review clip |
| Both | Review once and require both decisions | Review clip only |

- Count a rally once even if several serves need labels. While on, each unresolved active serve must be resolved. Keep existing handling for unassigned serve markers while on and skip them while off. Other review categories retain their current rules.
- Stay on the current rally when the switch changes. Disable **Next review** while it still needs an active decision. If only a side is missing, turning the switch off immediately lets the reviewer advance. Never auto-advance after a decision.
- Go to the next eligible rally in source order, wrapping once. Label the button **Next review** without a rally number. Keep the current rally number in the rally heading. With nothing pending, show **All checked**. **Previous rally**, **Next rally**, the timeline and **All rallies** still reach every rally.
- Re-enabling restores unresolved serve tasks, including those on clips reviewed while off. Preserve completed clip decisions. Unresolved serve labels alone cannot block a score-free export.

**Review example** — Rally 68 is complete. Rallies 69 and 105 need only a side, 84 and 116 need only a clip decision, and 97 needs both. With the switch on, five rallies need review and the next is 69. With it off, the queue is 84, 97, 116. Choose Keep at 97 while off and its side is still pending when scoring returns.

## 3. Score changes take effect before a rally

Use **the score before the selected serve** everywhere. A change at rally 68 is already visible as rally 68 starts. It cannot affect rally 67. The timestamp and rally number in the form, history and preview must identify the same event.

### Correct score

1. Show each team's name, court side and counted points. Prefill both absolute point totals. Allow direct entry and plus/minus controls. Accept whole, nonnegative points. Disable Apply for invalid or unchanged input.
2. Preview the current and following rally when available. Show the affected range and where counting resumes from another saved value. If the very next rally has a change, only this rally is affected.
3. **Apply from rally 68** saves one correction. Use the entered values at that rally, then count subsequent eligible serves normally. Keep team identity, serving-side labels, side switches, sets and style intact.
4. Stop carrying the correction at the next correction, set start, match start or end of the video. Earlier serve edits may change the score leading up to a correction. The correction itself stays absolute.

In this scoring example the reviewer has confirmed Cedar serves at 69. An unconfirmed serve cannot award the point.

| Rally | Before correction | After adding one point for Cedar at rally 68 |
| --- | --- | --- |
| 67 | Earlier score | Unchanged |
| 68 | 12–11 | 13–11 |
| 69, if Cedar serves and the point counts | 13–11 | 14–11 |
| 74, existing correction | 14–15 | 14–15 |

### Start new set

- Keep the two teams, their order, names and appearance. Show **Who won set 1?** with both teams and **Unsure**. Require an explicit choice. A known winner adds exactly one set win. **Unsure** adds none and can be corrected later. Never infer a winner from the last visible score.
- Show **Keep sides** and **Swap sides** with a preview of who will be near and far. Swapping changes the court assignment only. An ordinary mid-set switch remains a separate action.
- Default starting points to 0–0. Allow a different starting score when footage is missing. Preview the next set number, sets won, points and sides before saving.
- Enabling **Track sets won** also shows the set totals in every earlier set of that match, including the opening set. Each point shows only the wins recorded by then. For example, starting set 2 with a winner shows 0–0 throughout set 1 and 1–0 or 0–1 at the start of set 2, unless the match already had starting wins.
- When a later set requires tracking, show the earlier switch checked and explain why it is locked. Undoing or removing that later start restores the previous choices. An untracked later set keeps its recorded results but omits the totals unless tracking is enabled again in the same match. **Unsure** adds no win. **Show sets won on video** still controls visibility in the video and export.

For example, Cedar started on the near side and won the first set. If the teams swap, Harbor now serves from near. With sets visible, the opening scoreboard reads **Cedar · 1 · 0** and **Harbor · 0 · 0**. A side swap never moves Cedar's win to Harbor.

### Start new match or edit the starting score

- Start a new match with fresh team identities, no carried wins, 0–0 points, points-only scoring and the saved appearance defaults. Enter two names or choose **Use same teams** to copy the previous names and court assignment. The new match remains independent even when both names match.
- Allow swapping near/far, entering starting points and turning on **Track sets won** to enter existing set wins. For a recording that starts at one set to zero and 8–5, show set 2, wins 1–0 and points 8–5 at the opening serve.
- Never credit a point or set to the previous match merely because another match starts. The new match owns its own names, appearance and later set results. Later edits in either match cannot change the other.
- The first match start is editable and cannot be deleted. Starting a set or match is always an explicit action. No automatic reset at 15, 21, 25, a side switch or a long gap.

### Find, edit, remove and undo

**Score changes** lists starting scores, corrections, set starts and match starts in source order, with rally, source time and a meaningful summary. Selecting an entry seeks to it and opens its saved values. The Editor timeline markers and **All rallies** change rows open the same form.

- Allow one score change per rally boundary. To adjust points at an existing start, edit its starting points. Changing the kind of event must identify what will be replaced before save.
- Show the downstream effect before removing or replacing a boundary. Removing a correction reconnects normal counting. Removing a set start also removes the win it recorded. Removing a match start joins its rallies to the preceding match until the next match. **Proposed** — Require confirmation when this would discard match-specific names, styling or results.
- Recompute later results from saved events. Editing a previous winner replaces that single award. Reopening, seeking and saving twice must never add another win.
- Back, Cancel, Escape and outside dismissal discard the draft. A save or removal is a single undoable action. Undo restores the prior event, affected score, names, style and court mapping together.

## 4. Team names and appearance

Open **Team names & appearance** from the video dropdown. Preview edits live on the video. **Apply to match** updates the whole current match, including earlier rallies and later sets. **Reset style** restores visual defaults and keeps names and scoring history. Changing names never reassigns points to another team.

Applying changes to colors, size or row layout also saves those three settings on this device or browser for future projects and matches. Size scales both text and boxes. Copy the defaults into each new match so later edits leave existing projects, imported projects and other matches intact. Applying a reset restores the factory defaults for future matches too. Previewing, canceling, editing only names or changing set visibility leaves the saved defaults alone.

Team names belong to a single match within a project. Start new projects with **Team 1** and **Team 2**. **Use same teams** copies the names once. Each match keeps its own names, set visibility and scoring decisions.

| Control | Behavior in the mock |
| --- | --- |
| Team names | Two editable fields beside each team's colors. Trim whitespace. Require distinct, nonempty names ignoring case. Allow up to 18 characters for new entries. |
| Layout | Default to **One row**. **Two rows** stacks one team per row with aligned set and point columns. Keep the serving ball next to the serving team's name. |
| Scoreboard size | One slider scales the text and its boxes together. Default to 100%. Adjust from 75% to 160% in 5% steps. Show the percentage and update the video as the slider moves. |
| Colors | Separate background and text pickers for Team 1, Team 2, Sets won and Points. Display hex values. Warn when contrast is low. |
| Show sets won on video | Available when tracking sets. Hiding this column preserves win totals in the Editor and does not interrupt counting. |

Each team reads **name → sets won → current points**. Use a smaller, contrasting cell for wins and a larger number for points. A tracked zero is visible. When hidden or untracked, remove the set cell and its space.

### Sizing the overlay

Scale the team-name, sets-won and points boxes from the same 100% layout. At 125%, text, row height, box widths, padding, gaps and the serving ball all grow by 25% where space permits. Reducing the percentage shrinks them together. Keep text centered vertically and columns aligned in both layouts. The upper-left anchor, dropdown button, touch target and Editor controls stay fixed in size.

Use the same match percentage in Rallies, Editor and export. If the scaled scoreboard would exceed the video width, constrain the name boxes first and truncate long names with an ellipsis. Preserve full names for assistive technology and keep the score digits visible. Suggest two rows or a smaller scoreboard. Keep the saved percentage and chosen layout unchanged.

| Cell | Default background | Default text |
| --- | --- | --- |
| Team 1 | `#D9342B` | `#FFFFFF` |
| Team 2 | `#2367C9` | `#FFFFFF` |
| Sets won | `#20292B` | `#FFFFFF` |
| Points | `#FFFFFF` | `#121517` |

Support keyboard and touch operation. Announce the switch state, team names, sets won, points and serving team without relying on color. Keep focus inside an open form and return it to its trigger on close. Do not run review shortcuts while typing.

## 5. Scoring, timing and saved projects

Use the same ordered source events to derive the score in Rallies, Editor, history, final-cut playback and export. Keep the existing [serve and side-switch rules](../prod/src/lib/score-tracking.ts) except where a saved score change supplies a starting value.

1. Resolve the active match, set, court assignment and latest point correction at the requested source position. Team identity is stable within a match. Position on the court can change.
2. The first serve of a match or set establishes the server. The serve at a correction identifies the server too. In all three cases the entered score already includes everything before that serve. Do not add one more point.
3. Each subsequent eligible serve awards a point to the serving team after applying the current side mapping. Replays, unresolved sides and **Not a serve** add no point. An unresolved side remains unresolved when review is skipped. Do not invent a final point without evidence of the next serve.
4. **Proposed** — An explicit starting side assignment takes precedence over a switch at the same boundary. Use the chosen assignment directly, with no additional flip. For a points-only correction, preserve the ordinary switch before resolving the server. A correction never changes sides.
5. Use the existing leading-padding and joined-gap lookup for preview and export. Show the upcoming starting values when the corresponding rally becomes visible. Never leak a later match's names, colors or points into the previous rally's active play. Separate history at set and match starts. A correction is a labeled change, never a run of invented point events.

### Persistence and compatibility

- Save the video switch, match identities, names, style, starting values, set results, side assignments and corrections with the project. Preserve serve labels, replay flags, removals and side-switch history. No score edit requires rerunning analysis.
- **Proposed** — Anchor changes to stable source rally identity and source time. Recompute display numbers after edits. A trim follows its rally and a split keeps the change on the first part. Excluding a rally from the cut keeps the change at its original source boundary for subsequent play. If an anchor is deleted or ambiguous, flag it in **Score changes** for reassignment or removal. Never silently attach it by display number.
- **Proposed** — Load an older project as one match with its original names, side switches and score history. Preserve independent [preview and final rendering preferences](portable-review-preferences.md) on open. Use the saved tracking state for the switch and review eligibility. If tracking is enabled but either output is hidden, describe the active exception under the switch as **Preview only**, **Export only** or **Review only**. Keep the compact menu trigger whenever the preview is hidden. An explicit switch off suppresses both outputs. Explain before switching back on that this will enable both preview and export. Preserve timeline and fade preferences.
- **Proposed** — New projects use the mock's enabled default. Version the stored changes and verify project save, reopen and supported cross-client round trips. Preserve unrecognized portable preferences and existing names that exceed new entry limits.
- Freeze the score, appearance and active ranges when an export is queued. Subsequent edits affect future exports. Preserve [source color and HDR behavior](hdr-score-export.md). Never burn in the dropdown, editing controls, warnings or draft values.

### YouTube chapters

With scoring enabled, show the following optional fields in the chapter export. They start unchecked. Keep point score and serving team independently selectable.

| Option | When available | Result |
| --- | --- | --- |
| Match starts | There is more than one match | Mark the first retained rally of each match with its number and both team names. |
| Set starts | A match tracks set wins or has a set boundary | Mark each retained set in that match, including its opening set. |
| Match/set on each point | Either option is available | Add the applicable match and set numbers to the point at the serve. |

Use the scoreboard's numbering, including any initial set wins. Omit sections with no retained rallies and preserve the original numbers of later sections. Seek to the beginning of the first retained rally's padding, even when that rally has no serve label. When events share a second, combine them in one line in match, set, point, side switch order. Omit a point prefix already supplied by the start markers. For example **0:00 Match 2 · Pine vs Tide / Set 1 / 5–3 - Pine serving**.

Selecting only starts and turning off the individual point fields produces a section list without fallback rally entries. Team names, appearance changes and score corrections alone never create a new section. Preview, copy and text export use the same chapter list.

## 6. Acceptance checks

Run the applicable checks in both workspaces at desktop and phone widths. Use the same project across workspace changes.

| Test | Expected result |
| --- | --- |
| Open the menu with the scoreboard on, off and faded | The same corner always opens it. More editing tools has no duplicate score entry. |
| Toggle off at rally 68 and press Next review or R | Jump to 84. Next rally still goes from 68 to 69. Switching back on restores unresolved sides. |
| Resolve only the clip decision at 97 while off | The rally leaves the active queue. On re-enable it needs only a serve side. No completed clip decision returns. |
| Turn off while paused on a serve-only task | Keep the rally selected. Allow advancing. When only side tasks remain, show All checked and allow score-free export. |
| Correct 12–11 to 13–11 at 68, then edit a serve before 68 | The correction stays 13–11. The next counted Cedar serve gives 14–11. The correction at 74 stays 14–15. |
| Start another set with Cedar winning, once keeping sides and once swapping | Both start 0–0 with Cedar up 1–0 in sets. The same physical serving side maps to different teams in the two cases. |
| Turn on set tracking at set 3, then revisit the opening two sets | Both earlier sets show their own totals in preview and export. Set 1 starts at 0–0 unless starting wins were entered. No earlier match changes. Undo restores the previous visibility. |
| Save Unsure, then supply and later change the winner | Add zero wins, then exactly one. Changing the winner transfers that win. Hiding wins and showing them again preserves the result. |
| Begin a new match, reuse names, then rename and recolor one team | The second match starts fresh. Earlier sets keep their original names, totals and appearance. |
| Apply custom colors, size and layout, then create another project | The new scoreboard uses the saved appearance and fresh team names. Reopening either project preserves its own match settings. |
| Try blank or duplicate names, cancel a preview, then apply a two-row style | Invalid names block Apply. Cancel leaves no change. The applied style follows the teams through a side swap. Reset style preserves names. |
| Move Scoreboard size from 75% through 100% to 160% in both layouts, then apply and export | Text and all visible boxes grow together, including their padding. Shrinking reverses the change. Points stay visible on narrow screens. The menu button stays the same size. Reset style returns the overlay to 100%. |
| Replace or remove a boundary, then undo | Only one change occupies the boundary. Recalculation stops at the appropriate later start or correction. Undo restores all affected state. |
| Seek backward, reopen the project and export across a padded set or match boundary | The same source position produces the same names, score, set totals, server and colors. No duplicate point or set win appears. |
| Open a project with different preview and export preferences | Opening it does not change which outputs contain scores. The dropdown discloses the existing difference. |
