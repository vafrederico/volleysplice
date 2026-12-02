# Rally labeling guide

`/labelv2` is the local annotation workstation. Prepared tasks and MP4 proxies stream from your configured local workspace (browser file pickers are also available as a fallback). Nothing is uploaded to the cloud or copied into the app bundle.

## Core labeling rules

Review every continuous video from start to finish and mark every live-play interval:

- **Start:** the exact moment the server hits the ball.
- **End:** the first moment live play stops (ball down/out, fault complete, or whistle/stoppage).
- **Timestamps:** half-open `[start, end)` seconds on the task's normalized proxy.
- **Short plays & replays:** Include aces and service faults, even if they last only a couple of seconds. If a point is interrupted and replayed, label both serve-to-dead-ball sequences and tag the interrupted one `interrupted-replay`.
- **Exclude dead time:** Don't include celebrations, ball retrieval, walking to position, scorekeeping, or pre-serve setup.
- **Accuracy:** Aim within `0.25 s` using `J`/`K` (±0.1 s) and slow playback. If a clip edge, camera gap, or obstruction makes a boundary impossible to determine, mark the whole ambiguous span as **ignored** instead of guessing—ignored spans are excluded from training and evaluation.

Confirm for every video: annotator name, players per team, target points for the game/set (leave blank with a note if unknown—never guess from filenames), scoring format when the target alone is ambiguous, and that the entire video was reviewed.

## Court geometry (4–8 clicks)

Pause on a clear full-court frame and use **Court geometry · 4–8 clicks** below the video (`near` always means the camera side, regardless of who serves):

- **Required (4 corners):** `near-left`, `near-right`, `far-left`, `far-right`.
- **Optional pairs (6 or 8 total):** left/right net anchors, and one representative service-zone anchor on the near and far sides.

You can save a partial draft, but you cannot mark the document complete until all four corners and both points of any started optional pair are placed. Coordinates are normalized to frame dimensions so they transfer across resolutions. Never guess through crops or obstructions—leave optional pairs blank and explain in notes.

## Optional per-rally transition cues

In the **Optional transition cues** panel on the current-rally card (supports serve-anchored multistate and end-state experiments):

- **Receiver reaction time:** absolute timestamp of the first coordinated receiving-side response (`<= 5 s` after rally start).
- **Collective stand-down time:** absolute timestamp of the first clear collective exit from live posture (within `5 s` of rally end).
- **Terminal cue:** `ball-down-or-out`, `whistle-or-stoppage`, `no-recovery`, or `unobservable`.
- **End observability:** `observable`, `partially-observable`, or `unobservable`.
- **Start / end confidence:** independent `0` (guess) to `1` (frame-clear) scores.
- **Immediate result verified:** `yes` for immediate serve outcomes (ace/service fault), `no` for visibly continued rallies, or unlabeled if unclear.

Pilot target: 5 fully cued rallies per recording, mixing immediate outcomes (aces/faults), normal multi-touch rallies, and at least one uncertain or partly unobservable endpoint.

## Optional sparse anonymous player tracklets

Supports the step-6 player-motion experiment without blocking normal rally labeling. Pilot target: 5 stratified rallies per video (normal, ace/fault, visually hard), covering both `serve` (`[-2 s, +3 s]` around serve contact) and `rally-end` (`[-3 s, +2 s]` around rally end) windows with at least 2 visible players and 2+ frames per track:

- Use temporary per-window IDs like `P1`, `P2` (reusable across windows; names and persistent player IDs are rejected by schema).
- Tag anonymous team (`team-a`, `team-b`, `unknown`) and camera-relative side (`near`, `far`, `outside`, `unknown`).
- Use **Click footpoints** or **Draw boxes** (normalized coordinates) across two or more paused frames, plus optional state (`ready`, `playing`, `jumping`, `stand-down`, `walking`).
- One-frame drafts save cleanly, but readiness counts a track as usable at 2+ observations and a window as ready at 2+ usable tracks.

## Optional hard negatives

Unlabeled dead time is automatically negative, so only mark 3–5 especially confusing dead-time spans per video: `adjacent-court play`, `foreground player crossing`, `walking or ball retrieval`, `celebration-huddle` (preserve legacy `celebration` labels as-is), `setup between points`, `timeout`, `camera motion`, and `warmup`. Tag model false positives as `model-false-positive` and random dead-time controls as `random-dead-control` so failure suites stay balanced.

Do **not** label player identities, individual ball touches, ball trajectories, per-rally scores, winners, kills, errors, or rotations.

## Workstation workflow & shortcuts

1. Run `npm run dev -- --hostname 0.0.0.0` and open `/labelv2` (`/` redirects there).
2. Pick **Full corpus** or **Pilot**, then open a task (loads task JSON + NAS proxy; local file pickers are available for resuming downloaded drafts).
   - If no human draft exists yet, `/labelv2` opens an existing completed human doc as an editable copy (saving writes a separate draft without altering the completed file). Otherwise it seeds from production model `model-1ca43e38eefc` (falling back to blind GPT-5.6 Sol prelabels if unavailable), showing both read-only below the editable track.
   - Live production rows recompute `P_pad`, `R_core`, and `F1_padP_coreR` at 2 s and 3 s symmetric padding (merging overlaps and gaps `< 3 s` default). Export rails show retained footage (black), joined short gaps (light gray), and missed core rally time (red). Always inspect and correct AI boundaries—never accept them blindly.
3. Pause on a full-court frame to click court anchors (**Finish court clicks** returns to playback).
4. **Marking & editing rallies:**
   - `S` = serve contact / move current rally start; `E` = rally end / move current rally end (in dead time after a rally, `E` extends the preceding rally unless blocked by overlap with the next rally, hard negative, or player window).
   - `Shift+S` moves the closest later rally start and its linked serve marker to the playhead (blocked if it would overlap another rally, hard negative, player window, or serve marker).
   - Opening a new `S` and pressing `E` inside an existing rally splits it at the playhead (first part starts at new `S`; remainder keeps old end/metadata and stays selected for cleanup; sparse tracklets repartition). Zero-gap touching rallies cannot be marked complete.
   - Use the rally card beside the video to inspect/classify the active (or immediately preceding) rally and click **Near**, **Far**, **Review**, or **Remove** on its serve marker (clicking any serve dot seeks to and selects that marker).
   - `Shift`-click 2+ consecutive rallies and click **Merge selected** to combine them (keeps earliest start metadata, latest end metadata, combined tags/notes, and earliest serve marker moved to merged start if needed; blocked if it would consume a hard negative or break internal player tracks).
   - `Delete` / `Backspace` deletes the highlighted rally (disabled inside form inputs).
   - `X` adds a side-switch point marker (editable in **Side switches**).
   - `[` then `]` marks an ignored span (may overlap rallies/hard negatives without deleting them); `H` twice marks a hard negative.
   - `Space` = play/pause; `J`/`K` = ±0.1 s; `Shift+J`/`Shift+K` or `←`/`→` = ±1 s.
   - For player tracklets, click **Finish player clicks** to restore native video controls.
5. Click **Save draft to NAS** often (writes atomically to `labels/full/<recording-id>.labels.json` or `labels/pilot/<recording-id>.labels.json`; never edits `tasks/`). The browser remembers your last prepared task and playhead in `localStorage`. When done, check the full-review box and export completed labels.

Production seeds load from `model-1ca43e38eefc--<recording-id>/analysis.json`; Sol prelabels live under `prelabels/sol-xhigh/` or `blind-sol/prelabels/`. Once you save a human draft under `labels/full/`, it always takes precedence while keeping provenance, confidence tags, and ambiguity notes.

## CLI validation, manifests, and proxy prep

Validate a completed label file against its proxy:

```bash
npm run analyze -- validate-labels --labels /path/to/recording.labels.json
```

Build an immutable dataset manifest (preserves source groups, splits, court geometry, transition cues, sparse tracklets, hard-negative categories, and side switches; rejects incomplete docs, hash mismatches, overlaps, invalid categories, duplicates, and cross-split groups):

```bash
npm run analyze -- build-manifest \
  --labels-dir /mnt/freenas/volleycut/labeling-v1-2026-08-09/labels/pilot \
  --output /mnt/freenas/volleycut/labeling-v1-2026-08-09/manifests/pilot-gold.json \
  --name volleycut-pilot-gold-v1
```

Read-only readiness audit (never modifies files or overwrites `--output`; omit `--output` to print JSON to stdout):

```bash
PYTHONPATH=. .venv/bin/python scripts/report-label-readiness.py \
  --labels-dir /mnt/freenas/volleycut/labeling-v1-2026-08-09/labels/full \
  --output /path/to/new-label-readiness.json
```

Prepare seekable 30 fps annotation proxies for the full corpus (resumable, ~2.5 h on the NAS; raw 1080p/4K originals stay untouched for later training):

```bash
npm run analyze -- prepare-labeling-workspace \
  --plan /mnt/freenas/volleycut/labeling-v1-2026-08-09/manifests/full-corpus-plan.json \
  --workspace /mnt/freenas/volleycut/labeling-v1-2026-08-09 \
  --fps 30 --max-width 960 --crf 24 --preset ultrafast --threads 2
```
