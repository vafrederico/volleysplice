# VolleySplice Android Design Language

Extends [`../DESIGN_LANGUAGE.md`](../DESIGN_LANGUAGE.md) for Jetpack Compose across phones, tablets, foldables, and Android desktop/freeform windows. Android is one responsive app—compact and desktop layouts edit the exact same project state and only reorganize layout and density.

## Shared rules

Follow [`../DESIGN_LANGUAGE.md`](../DESIGN_LANGUAGE.md) whenever this file is silent:

- Video, score, timeline, current rally, and pending review tasks come first.
- Always display real project state—never mock data or stale copies.
- Use flat surfaces, thin dividers, compact labels, and restrained rounding instead of nested cards or decoration.
- Pair every color cue with text, an icon, outline, pattern, or state label.
- Keep destructive actions red and explicit; keep required review clearly distinct from optional cleanup.
- Drop redundant headings, subtitles, and helper text whenever structure already explains the control.
- Playback, final-cut ranges, Keep/Remove states, and export must match identically.

## Palette and surfaces

| Token | Hex | Role |
| --- | --- | --- |
| Paper | `#f8f7ee` | App, column, card, and modal surface |
| Ink | `#17382e` | Primary text, values, active outlines |
| Muted | `#65766f` | Secondary metadata only |
| Green | `#2f6855` | Primary controls and retained footage |
| Acid | `#d9ee9e` | Review navigation and active attention state |
| Pale green / Rail | `#c8d6ca` | Dividers, padding, secondary tracks, outlines |
| Orange | `#de7959` | Review-needed labels and excluded-footage actions |
| Danger | `#b3261e` | Explicit removal and destructive actions |
| Warning | `#e8a317` | Required review emphasis |

Keep the same off-white Paper surface across setup, review, export, and sidebars—don't add white card islands just to divide sections.

## Responsive breakpoints

Chosen strictly by **usable window size** (no device allowlist or manual tablet toggle):

- **`DESKTOP`:** width `>= 840dp` and height `>= 360dp` (wide tablets, foldables, external displays, desktop/freeform windows).
- **`COMPACT`:** everything else (phones, narrow split-screen windows).

Recompose between modes on resize—never scale a phone layout up to fill a tablet.

## Top app shell

Ready projects share one top bar in every layout (wide editing and export views never repeat a header inside their content):

- **Wide / landscape:** Logo, content-sized project selector (wrapping name + padding + fixed chevron, capped to fit; status lives inside the menu so it never pushes the chevron away), and adjacent `44dp` trash button on the left; `Rallies`, `Editor`, and `Export` centered; trailing right group with included clip count, total time, compact two-line review counters (cleanup/clips/serves), and Settings cog. In tight wide windows, the metric strip scrolls internally while tabs and Settings stay fixed.
- **Very narrow portrait:** Wraps project controls and tabs into two rows inside the same bar so short names stay legible (landscape always stays single-row).
- **Insets & height:** Applies system, cutout, and waterfall insets plus horizontal padding so controls clear curved edges in either rotation. Workspace classification uses window height *before* the bar so moving controls into the bar never collapses landscape mode.

## Desktop and tablet workspace

Mirrors the web editor's three-column layout (flat Paper columns with horizontal rules; section toggles on heading rows; small cards only for modals, timeline tracks, or bounded focused items):

| Pane | Contents |
| --- | --- |
| Left (`292dp` default, `180–520dp`) | Score tracking, serve & side-switch markers, point timeline, team names/scores (names above boxes, allowed to wrap), selected serve, clip register |
| Center (`>= 220dp` min + chrome) | Resizable video player (`320dp` default, `180–1200dp`), one-row transport, two-row game timeline, full legend |
| Right (`292dp` default, `220–560dp`) | Current rally & focused trim timeline -> missed/extra footage -> left-out footage -> `Play only final cut` -> `Render scores` & `Render point timeline` -> privacy & open-source links |

- **Resizing:** Narrow drag handles between panes matching the dragged edge direction. The video player keeps its full dragged height even when letterboxed (never clamped by aspect ratio); tapping the video toggles play/pause with an accessible label.
- **Timeline:** Always two sequential rows split at the source midpoint, both seekable, with complete legend directly below (rally core, padding, needs review, serve, side switch, excluded, joined gap). Low-confidence/review rallies keep their own review boundary until explicitly kept; explicit Keep = green, explicit Remove = red, saved cleanup in older projects = separate pale removal state.
- **Score defaults:** `Render scores` and `Render point timeline` start enabled for new projects; disabling score rendering also disables point-timeline rendering.
- **Export tab:** Top-level flat workspace with three equal sections—**MP4 video** (duration, clip count, score toggles, persisted saved-video status that survives restarts, progress, Save MP4), **YouTube chapters** (ready count, Get YouTube chapters), and **Project file** (Save project without source media).

## Compact phone UI & Courtside Deck (`Rallies`)

### Courtside Deck (`Rallies` tab)

Opens by default for new projects/sessions (selected tab survives rotation/recreation outside project exports; all tabs share the same draft, score state, and player). Uses the C1 framed-sheet palette (seed `18391`) scoped strictly to `Rallies` (`#eef3f4` ground, white decision sheet, `#131416` ink, `#5d5f60` secondary text, `#1b6c80` accent, Courtside Sans 400/500/600 subset of IBM Plex Sans; based on [prototype](../artifacts/design-experiments/courtside-deck/v4/index.html)):

- **Header & layout:** Needs-review and checked counts sit above the player outside the sheet. Portrait places the sheet below the video; wide windows place it alongside (scrollable for short screens and large fonts). Portrait Editor reuses the single top bar with no duplicate header/save/chapter controls (Export owns **Add scores to the final video**, **Score visibility** Always/Fade, and **Show the point history**; Settings owns project options, app version, and **Reset tutorial**).
- **Tutorial (12 steps):** Opens real Rallies, list, missing-rally, Editor, and Export views without making edits; survives recreation; respects completion/dismissal (unfinished legacy Editor tours restart at rally review; empty projects skip focused-rally steps).
- **Transport & scoreboard:** Playback speed (`1x/2x/4x/8x`) sits after duration; play/pause uses centered vector geometry; both scoreboard team names open the shared rename dialog.
- **Trimming & focused timeline:** Starts with `Start −1s/+1s`, rally number, `End −1s/+1s`, plus continuous drag handles on the selected rally (no thumbnail strip). Shows adjacent rallies, including removed ones, as muted bars (edge chevrons for distant neighbors; proportional context for short rallies; fixed window during drags; local scale tracks core length; off-view playhead uses an edge arrow). Trimming keeps the current frame if still inside the updated padded range, otherwise clamps to the nearest retained edge, and re-resolves group membership after trimming (serve/unresolved boundaries prevent auto-joining). Dragging enables ExoPlayer scrubbing mode, pauses for frame inspection, and finishes on the exact frame.
- **Decisions & navigation:** Keep/Remove and Near/Far/**Not a serve** share Editor callbacks (removing a serve keeps Not a serve selected and lets Near/Far restore it). Clip, cleanup, and serving flags must all resolve before **Next review** enables; orphan cleanup/serve items stay reviewable. **Next review** advances in rally list order even when padding overlaps, wrapping at the end. **Previous rally** and **Next rally** include removed rallies so you can restore them. Footer has **Previous rally**, **Next review**, **Next rally** (preserving play/pause intent across buffered seeks; **All rallies** returns to the list; native Back returns/cancels).
- **All rallies (Browse) & Add missing rally:** Scrollable list showing rally number, source time, score, and status (short wide windows compact the header and place current time over the video). Seeking inside a rally selects it; seeking a gap keeps selection and highlights **Add missing rally** without switching tabs. Collapsible source rail shows playback (filled dot) and list-center rally midpoint (outlined diamond)—manual scrolling suspends follow until explicit seek/scrubbing. **Add missing rally** uses Editor's accessible source timeline to create a manual cut strictly inside a non-ignored gap, then returns to Browse.

### Compact Full Editor

Vertical adaptation of the desktop editor: score markers, point timeline, team names/scores, and selected serve sit above the resizable player (`176dp` default, `140–720dp`), followed by transport, review queues, timeline, focused controls, and a bounded scrollable clip register. Use Paper-filled outlined cards only to bound phone-sized tasks (with consistent internal padding), toggles on heading rows, and `>= 40–42dp` touch targets.

## Setup screens and global layout preferences

Setup uses the same shell, Paper surface, and responsive trigger with one short orientation heading and numbered workflow. Setup preview player resizes independently of review (`176dp` default / `140–720dp` compact; `320dp` default / `140–1200dp` desktop).

Persist all six layout dimensions locally in `desktop_editor_layout` (re-clamped on read; never written to project JSON or cleared on project deletion): compact/desktop review player heights, compact/desktop setup player heights, and desktop left/right sidebar widths.

## Accessibility & verification checklist

- Semantic descriptions on all drag handles (plus button fallbacks where essential), immediate seek/navigation on tap, readable disabled states (not opacity alone), safe font-scaling without clipping, proper Android Back handling, and full system-bar/cutout/split-screen inset support.
- Before merging UI changes, check: compact/desktop breakpoint edges, split-screen & short-wide layouts, setup/review player resizing, sidebar drag directions/clamps, persistence across restarts/projects, zero clipped labels/counters, two-row desktop timeline + legend, color-vs-export agreement, clean Export tab with no duplicates, and flat Paper hierarchy.

Code: [`EditorActivity.kt`](app/src/main/java/com/volleycut/nativeanalysis/EditorActivity.kt) and [`EditorLayoutModeTest.kt`](app/src/test/java/com/volleycut/nativeanalysis/EditorLayoutModeTest.kt).
