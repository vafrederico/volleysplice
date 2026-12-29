# VolleySplice Editor Design Language

This guide defines the visual and interaction style for the production web editor. New UI should feel like one compact, dependable match-review console—not a loose stack of cards.

## Principles

1. **Keep the match primary.** Video, score, timeline, current rally, and review tasks take priority over explanations or decoration.
2. **Show real state.** Controls, counts, highlights, and exports must reflect the current project and playhead—never use placeholder review data.
3. **Be dense, not cramped.** Favor compact controls and short labels while keeping type readable, contrast strong, and touch targets comfortable.
4. **Use structure before decoration.** Separate major areas with surface color changes and thin rules instead of nested cards, heavy rounding, drop shadows, or faint gray text.
5. **Make the next action obvious.** Playback state, pending review work, and destructive actions need distinct labels and colors.

## Layout

- Ready projects expose **Rallies**, **Editor**, and **Export**. **Rallies** is the default view, and the browser remembers your choice between **Rallies** and **Editor**. Both views edit the same draft and share undo history, score tracking, export settings, and keyboard shortcuts.
- The full **Editor** has three columns:
  - **Left:** match events and scrollable clip register.
  - **Center:** video player and seekable game timeline.
  - **Right:** current-rally controls and range tools.
- Columns use solid light surfaces and `1px` dividers—don't wrap the center or right regions in big cards.
- Keep the project selector, workspace switcher, review counts, settings, and **Export** in the top bar to save vertical space.
- Put secondary fine-tuning inside the settings modal opened from the cogwheel beside **Export**.
- **Setup** and **Analyze** share the same shell, project selector, grid, ruled surfaces, type scale, and action colors as the editor. Setup can have one short orientation heading; analysis progress stays flat and operational rather than turning into a marketing screen.
- On mobile, place **Serves & sides** above the video and the **Clip register** below the editor controls. Keep lists bounded and scrollable.

### Focused Rallies workspace

- **Layout & resizing:** Matches the Android Courtside review layout and native tablet layout—video on the left, compact decision panel on the right at `>= 720px`, and stacked video/controls on phones. Short landscape windows keep the two-pane layout with a scrollable control panel. On wide screens, the Rallies sidebar defaults to `416px` and can be dragged via the divider beside the video; its width persists with the workspace layout, clamps to keep room for the player on smaller screens, and hides the divider when stacked. Support keyboard resizing, double-click to reset, and **Reset layout** in the app menu.
- **Tokens (Rallies view only):** Native IBM Plex Sans font, solid `#eef3f4` background, white panels, `#131416` primary ink, `#5d5f60` secondary text, `#1b6c80` timeline accent, `16px` panel corners, `6px` control corners, and a pill switcher for workspace navigation. The full **Editor** uses the palette and tokens below.
- **Review flow:** Keep the selected rally open through **Keep/Remove** and serve decisions; **Next review** enables once that rally's decisions are resolved. Review uncertain serves outside detected rallies as footage instead of silently dropping them.
- **Rally controls:** Show neighboring rally context, draggable core boundaries, one-second trim buttons, equal-width **Keep**/**Remove** buttons, **Near**/**Far**/**Not a serve**, and **Previous rally**/**Next review**/**Next rally**. A trim drag counts as one undo step. Tuck split and playhead-boundary commands under **More editing tools**.
- **Playback & shortcuts:** The focused rally view plays from the rally's padded start through its padded end. **All rallies** and **Add missing rally** play the continuous source video. Keep existing web shortcuts for Space, navigation, trimming, score edits, marking ranges, and undo/redo.
- **All rallies & overview markers:** Pair a scrollable rally list with a two-column recording overview. Playback and seeking auto-scroll to the current rally; manual list scrolling pauses auto-follow until you seek or pick a rally. Keep **Edit rally** and **Add missing rally** pinned below the list.
  - Show one filled playback circle across the overview's two columns (the exact midpoint belongs to the second column).
  - Show matching outlined diamonds for the centered list rally and its core midpoint on the source timelines; scrolling the list moves these diamonds without seeking or editing.
  - Focused trim and full Editor timelines also mark the selected rally with a diamond.
- **Tutorial:** Follow the native Rallies flow (decisions, trim, serving side when enabled, navigation, list and source markers, missing rallies, full Editor, Export, and settings). Open each view without making edits, preserve unfinished ranges, support Back and Escape, allow restarting from the app menu, and respect saved completion/dismissal state.
- **Source reconnection:** Reuse the existing local persistence, reconnection, and export paths. When disconnected, show a centered reconnect prompt with the expected filename, a prominent file-picker button, and any checking/rejection messages. Disable Play and speed controls, ignore Space, hide the video scoreboard, and stop playback—never fake playback with a simulated timer. Reconnecting preserves all edits and re-enables playback once the source verifies.

## Color roles

| Role | Value | Use |
| --- | --- | --- |
| Workspace | `#edf0ec` | Page grid and background |
| Primary surface | `#f8faf6` | Columns, controls, modal |
| Secondary surface | `#e2e8e2` | Hover states, selected regions, grouped controls |
| Primary ink | `#17201d` | Headings and primary values |
| Muted ink | `#5b6863` | Supporting text only |
| Rule | `#c8d0cb` | Dividers and control outlines |
| Action green | `#8ccf45` | Primary actions, active retained footage |
| Alert orange | `#df7048` | Review-needed and excluded-footage cues |
| Team 1 red | `#d9342b` | Team 1 score and timeline |
| Team 2 blue | `#2367c9` | Team 2 score and timeline |
| Remove red | `#b42318` | Explicit rally removal and destructive states |
| Review amber | `#f3b43f` | Clips or serves requiring review |
| Cleanup yellow | `#f4dc78` | Lower-priority cleanup review |

Always pair color with a second cue—text, icon, border, pattern, or state label. Buttons must have a visible background or border; never use colored text alone.

## Typography

- **UI font:** `Manrope`, falling back to `Avenir Next`, then system sans-serif.
- **Weight & tracking:** Headings and primary numbers are heavy (`800–850`) with slightly tight tracking.
- **Monospace:** Use for timestamps, rally IDs, counts, scores, and compact uppercase kickers.
- **Labels:** Keep them short and direct (`Keep rally`, `Remove rally`, `Review clips`, `Export`).
- **Minimum sizes:**
  - Headings: `18–25px`
  - Controls/body: `10–12px`
  - Metadata: `9px`
  - Kickers: `10px`, uppercase, tracked out
- Avoid large weak headings and tiny low-contrast helper text.

## Shape and spacing

- `4px` base rhythm; common gaps are `8`, `12`, `14`, `18`, and `22px`.
- Column padding: `14–22px`.
- Control height: at least `34px`; primary actions and mobile touch targets should be `40–42px`.
- Border radius: `6px` for controls, `10px` for panels. Large pill shapes do not belong in the full editor.
- Drop shadows are only for overlays like the settings modal; use dividers and surface colors for in-workspace hierarchy.

## Components and states

- **Top bar:** Transparent VolleySplice mark, current-project selector, Rallies/Editor/Export tabs, and settings. The full Editor also shows review counters.
- **Timelines:** Green for retained rally core, pale green for padding, red/blue for teams, volleyball icons for serves, and arrows for side switches. Every marker is clickable and seeks immediately.
- **Scrollable registers:** Auto-scroll and highlight the event or rally at the playhead—avoid a separate sticky selection that makes controls go stale.
- **Current rally:** Follows the rally at the playhead (or the previous rally when between plays). **Keep** and **Remove** are joined equal-width buttons: green for kept, red for explicitly removed, pale red for removed only by a saved cleanup decision in an older project.
- **Review CTAs:** Amber for required clip/serve review; yellow for optional cleanup review. Clicking cycles through remaining items.
- **Score:** Team 1 and Team 2 names edit inline. Keep team colors consistent across the scoreboard, video overlay, point timeline, and exports.
- **Modal:** Dark translucent backdrop, one light panel, clear title, close button, and primary **Done** action. Both Escape and clicking the backdrop close it.
- **Destructive actions:** Label clearly, style in red, and require confirmation before deleting stored edits and analysis.

## Interaction rules

- Clicking the video toggles play/pause.
- Clicking any rally, serve, side switch, or timeline position seeks immediately.
- Editing follows the playhead—don't require a separate "selected" rally or serve.
- Final-cut playback and Keep/Remove states must apply the exact same suppression rules as export.
- New projects go through **Setup**, then **Analyze**, then open in the user's saved review workspace (`Rallies` or `Editor`) when finished.
- Save draft edits automatically and keep source reconnection local to the browser.

## Accessibility and responsive behavior

- Keep a visible `3px` keyboard focus outline, semantic labels, and keyboard-closeable dialogs.
- Disabled controls must stay readable—never rely on opacity alone to convey state.
- Pair red/blue team colors with text labels and score values for color-blind users.
- At narrow widths, rearrange sections instead of shrinking fonts below minimum sizes.
- Dense timelines and registers may scroll internally, but the page itself should never overflow horizontally.

## Avoid

- Large card shells wrapping whole columns or the center workspace.
- Decorative gradients, oversized hero type, or marketing copy inside the editor.
- Mock data, simulated exports, or controls that aren't wired to real state.
- Hidden review status, cryptic icon-only destructive buttons, or faint outline buttons.
- Duplicating the same setting in multiple columns.
