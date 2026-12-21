# Contact review

Run `python -m analysis.contact_review "$REVIEW_FOLDER"` at the repository root and open http://127.0.0.1:8765. This is a separate loopback research tool. It needs Python 3.10 or newer and a browser that can play the supplied MP4s. Use `--port` or `--database` to change the listener or choose a separate reviewer database. Keep the folder and decision history outside Git.

## Review a touch

The queue starts with unresolved disagreements. Select a recording or filter by the reason for review. A higher priority means a bigger difference between proposals or more uncertainty. It does not measure the probability of an error. The recording menu also scopes Results. Timeline order is useful for finding touches that every model missed.

- Press **R** to replay around a contact. **Space** pauses or plays. **L** toggles looping, **M** toggles audio and **S** changes speed. Use **,** and **.** to step a frame, **J/K** to move 100 ms and the left and right arrows to move one second.
- **1–5** accepts the numbered model, including its time. Hold **Shift** with the number to preview and edit instead. Field defaults use a majority of available proposals. Ties show unknown. The proposed frame defaults to the rounded median.
- **P/A/T** choose a player, action or technique. **I** edits the frame and **U** copies the playhead into it. **N** focuses the note. Use **Enter** to save a corrected touch. Player IDs are local to one recording.
- **D** rejects a proposal as no touch, **F** flags it for later, **+** adds a missed touch at the playhead, and **Z** undoes the latest change in this tab. **Esc** leaves a field or cancels an edit. Navigating away drops unsaved edits.
- Up/down moves through the queue. Brackets move to adjacent contacts in the rally, expanding filters when needed. **V/Q/B/O** select recording, review state, reason and order. **G** shows reviewed results and **X** downloads the latest saved decisions for all recordings as JSON Lines. **?** opens the key guide.

The timing display spans one second around the original median. A white tick shows each prediction, a gray bar shows its uncertainty radius and a green line follows the playhead. An offset of +3 f means three frames later than the median.

### Player guides and boxes

Hover a model call with playback paused to see a labeled roster still. **H** pins the reference, **Y** selects a model and the semicolon and apostrophe keys step through reference frames. Hovering another model temporarily previews its player. Moving away restores the pinned selection. Choose **Your call** to highlight the draft player. **Boxes only** shows geometry from a run without a corresponding contact proposal. The badge identifies the active model and player, including when a player has no box on that still.

Check the reference timestamp. A different frame can illustrate clothing and identity, but cannot tell you the player's position at contact. Contact-only recordings use a shared estimated roster, so changing the model changes the highlight only when the proposed player differs.

**W** pauses the video for drawing. **Y** picks a target. Drag a rectangle on the paused frame to save it. Redraw to replace it, **Delete** removes it and **Z** undoes a change. **Esc** leaves drawing mode. **E** exports the latest manual boxes with native pixel edges and centers. The ball uses the separate identifier `@ball` because a player can have the letter B. Manual boxes are shared across methods for the same recording index and frame. They are never propagated to another frame.

### Close contacts

Use **C** when a single group contains multiple touches, such as an attack followed by a block. Each part has its own player, frame, action and technique. **/** cycles through the parts. **U** copies the playhead into the selected part. **−** removes a part. A model number loads the selected part while splitting. **Enter** saves the sequence together. If proposed timing reverses an attack and block, the starting suggestion uses one frame for both. Check the order and adjust the frames as needed. If both touches already have separate queue entries, review each entry individually to avoid duplication.

The first touch uses the usual fields and further touches appear in `decision.additional`. Equal frames are allowed. Progress counts groups while Results counts confirmed touches. Within a split group each model proposal can match one touch, preferring its action and then the closest time. This preference can inflate action agreement. The export preserves original proposals for independent scoring.

## Input and grouping

The local folder contains a JSON manifest, browser-compatible constant frame rate videos, and raw model submissions. An optional local Inter variable font named `inter.woff2` enables the preferred typography. Use a recording index from the external ledger. Resolve sources before staging local inputs. The server exposes the source index and neutral display name, never the file mapping.

Example of the manifest shape with synthetic values

```json
{
  "models": ["One", "Two", "Three"],
  "sources": {
    "example": {
      "index": "example-index", "name": "Example", "fps": 30, "frames": 900,
      "rallies": [[90, 240], [390, 510]], "roster": {"A": "Green shirt"},
      "media": "example.mp4",
      "labels": {"One": ["one.txt"], "Two": ["two.txt"], "Three": ["three.txt"]}
    }
  }
}
```

Use one submission row per one-based rally, such as `1 100,A,serve,swing,h,2 129,?,receive,bump,m,4` and `2 NONE`. Coordinates in time are zero-based video frames. Each contact carries frame, actor, action, technique, confidence and uncertainty radius in frames. The vocabulary is defined in [interaction_labels.py](../../analysis/interaction_labels.py). A missing row fails import. An explicit NONE means the worker proposed no touches.

Within each rally, nearest adjacent groups merge if their total span is at most 200 ms and each model contributes at most once. Very close deflections and larger timing errors can cause grouping errors. Compare neighboring contacts, reject duplicate proposals, and add missed touches as needed. Human edits can extend three seconds beyond either labeled boundary, clipped to video duration.

The queue adds 40 points plus 8 per missing model, 40 for an action split, 35 for a player split, 25 for a technique split, 15 for unknowns, 18 for at least 100 ms of separation, and 20 for low confidence or at least 200 ms uncertainty. Otherwise medium confidence adds 5. A rally with no proposals receives one check worth 65 points.

Optional source-level `runs` override the default model list. A `coverage` entry lists which one-based groups the model inspected. An absent entry means all groups for that source. Only covered models count toward disagreements and results. Mark alternate surveys with `alternate: true` to exclude them from the main queue. They remain selectable in the recording menu. Exports can include multiple methods for one recording. Keep them separate when counting unique touches.

## Decisions and comparison

When rebuilding a queue after removing a model, a source can supply `itemNumbers` to preserve decision IDs. For example, `{"1": [0, 2]}` keeps the original first and third IDs for two remaining groups in rally 1. Each listed rally needs one distinct nonnegative integer per group in chronological order. Leave retired numbers unused. Match retained groups by their proposals before transferring decisions into the new database.

Each save appends a revision to SQLite. A stale tab receives a conflict and must reload. Undo writes a compensating revision. For staged imports, set the source's optional `includeRallies` to a list of one-based rally numbers and supply only those submission rows. The full rally boundary list stays constant. Expand the selection and restart the tool to add new groups. Changing or dropping existing groups or changing recording metadata requires a fresh database. Keep the same media with the same source indexes. The dataset check covers normalized proposals and metadata, not media bytes.

The export includes the source index, frame rate, rally, proposals, revision, UTC save time and a separate human decision. Confirmed labels carry a frame, nullable actor, action, technique, note and optional chosen model. Added touches have an empty proposal map. Flags and rejections are distinct. Use only confirmed decisions for positive training examples. Unreviewed time cannot be assumed negative.

Results count a model as found if it proposed a touch in the confirmed group. Timing is scored separately within 100 ms. Player, action and technique each use known reviewed fields where the model made a proposal. Flagged and pending items are excluded. The disagreement-first queue deliberately oversamples hard cases. Use independently reviewed complete rallies for unbiased evaluation, including contacts missed by every model.
