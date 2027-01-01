# Rally Replay in Lab

See [offline inference and benchmarks](rally-replay-performance.md) for
generating the underlying contacts, tracks and ball peaks on CPU or CUDA.

Open **Rally replay** in Editor Lab or use `/editor-lab/replay`. Choose a
video group to narrow the video list. **All groups** keeps the current game
selected. The group picker appears when there are at least two groups.
Pick a video, then select a rally, an action in the sidebar, or a heatmap cell to seek.
The detail panel follows the most recent contact. Actions on the same frame
retain separate entries.

**Compare** lists only videos with multiple tracking versions of the same
media. For a solo recording without a second version, choose an eligible
video from the comparison picker. Turning Compare off restores all groups.
**Disagreements only** shows changes to the assigned player or action and
marks one-sided predictions with **No contact** in the opposite list.

Use **O** for the ball and **B** for player boxes. **V** cycles through
**Rally boxes**, **Always on** and **Contact only**. Always on shows valid
player tracks before, between and after rallies. Each comparison pane has
its own setting. The ring and short trail follow detections
sampled at 10 Hz. A dashed ring marks a gap filled from neighboring samples.
Long gaps stay blank. These are predictions and can be wrong during occlusion.

Use **H** to toggle set traces independently of the ball ring. Choose **Both**,
**Near** (teal) or **Far** (gold) to filter by the setter's side of the net
at contact, relative to the camera. Paths accumulate across rallies up to
the playhead. Scrub backward to remove later
paths. A coral dot marks the attack when the ball position is available.
Click or tap the dot to seek to two seconds before the corresponding set.
Playback stays paused if you were paused and continues if you were playing.
When dots coincide, the most recent visible attack is selected first.
The next touch must be an attack in the same rally to count as a pairing.
**No attack** includes free balls and sets with no recorded follow-up.
Use **J** for the setter and **K** for the attacker. Hold Shift to cycle
backward. Switching videos resets the side and player filters.

Open **Statistics** (**G**) and select any count to seek two seconds before
the matching contact, or to the start of the video if less time is available.
Set pairs use the set as the contact. Select the same count again to cycle
through plays. Seeking preserves the current play or pause state.

Choose **Kill rate** to review attack results by player and for the full game.
The last attack earns a point if the attacker's team serves next. An **attack
error** requires the attack to be the final touch of the rally and the
opponents to serve next. Any later touch, including a block, rules out an
error. Both rates use all attacks as the denominator. Team membership is
compared at the attack frame so switching ends does not change the result.
Outside attacks and attacks without a known next serve count as attempts only.

Choose **Serving** for per-player and full-game estimates. Select a count
to cycle through the corresponding serves. The next rally's server indicates
the point winner, accounting for teams switching ends.

- A **no-touch ace** wins the point without a receiving touch. A **serve
  error** loses it without a receiving touch.
- A **touched ace** wins after one or two receiving touches with no attack
  and no return to the serving team.
- A **free ball** counts when the receiving team's first possession ends
  with a free ball that the serving team touches next. The eventual point
  winner does not matter.
- **Effectiveness** is the sum of no-touch aces, touched aces and returned
  free balls divided by all recorded serves.

Only rallies that begin with a single serve can earn an outcome. Outside
serves and ambiguous rallies still count toward attempts. A missing next
serve prevents credit for aces and errors but leaves observed returns intact.

Choose **Passing** to review each player’s passes and the full-game totals.
Select any count to cycle through the matching passes.

- A **dig** starts with a pass of an opposing attack, including an attack
  deflected by a teammate’s block. It counts if the passing team sets or
  attacks, or if the opponents play the ball again in the same rally.
- A **receive** requires the passing team to set or attack on its first
  possession after an opposing serve. Both successes count regardless of
  who wins the rally.
- An unsuccessful pass counts as a **dig error** or **receive error** only
  when the opponents serve in the next rally. Without a known next serve,
  the unsuccessful pass stays unclassified.
- **Made** and **Errors** show counts and percentages for digs and receives.
  Each percentage divides its count by the combined made and error counts
  for that category. Unclassified passes are excluded. A dash means there
  were no classified attempts. The **All** row uses the combined counts.
- **Passes** includes all recorded passes, including free-ball receptions
  and passes outside labeled rallies. The four categories can therefore
  add up to fewer than the total.

For side colors and point estimates, include the roster's `sides` array
in each replay video or offline input record. Each entry gives the first
frame and the letters on the near side, for example
`[[0, ["A", "C"]], [900, ["B", "D"]]]`. Start at frame zero and list changes
in increasing order. For existing predictions, supply the same array in
`replay.sides[videoKey]` in the release ledger or on the cut catalog's video
entry as `sides`. Keep all other roster fields private. Without side data
the viewer uses a single trace color and marks point estimates unavailable.

## Serving a release

Only the server needs read access to the private share. Set
`VOLLEYCUT_REPLAY_LEDGER` in the Lab host's ignored environment to the mounted
catalog file, then restart Lab. If unset, Lab checks the configured private
ledger for the same replay entry. Keep the viewer assets under
`analysis/contact_viewer` available to the server at runtime.

To remove recordings from Replay, set `VOLLEYCUT_REPLAY_EXCLUDE` to a
comma-separated list of recording indexes in the host's ignored environment
and restart Lab. This excludes each index from the library and all comparison
groups and blocks direct media, prediction and track requests. The original
release, its checksums and the footage remain intact.

For a replay-only host, use Node.js 22 or newer from the release root.
The distributed `lab` directory includes the server and UI with no package
install or inference environment required.

```sh
node lab/scripts/serve-rally-replay.mjs ledger.json
```

The default listener is loopback on port 8766. Append the host's LAN address
and a port to share playback. Use only on a trusted network or behind access
controls. Anyone who can reach the listener can view the selected videos and
predictions. The standalone server exposes no write operations.

## Already-cut games

Set `VOLLEYCUT_REPLAY_SOURCES` in the host's ignored environment to a separate
JSON file alongside the cut games. Restart Lab after changing the environment.
The standalone server also accepts this variable in its process environment.
Use the normal release for the main library and font. Keep cut games out of
the research ledger, training splits and full-video evaluation.

The file has this shape. Replace the example digest with the lowercase
SHA-256 of the exact replay JSON bytes.

```json
{
  "schemaVersion": 1,
  "groups": [{
    "id": "cuts-example",
    "name": "Example tournament",
    "videos": [{
      "id": "video-01",
      "name": "Game 1",
      "media": "game-01/original.mp4",
      "inference": "game-01/replay.json",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
    }]
  }]
}
```

- Use unique `cuts-` group IDs with lowercase letters, digits and hyphens.
  Video keys are unique within each group. Keep the catalog trusted and both
  paths relative to its directory. Only register titles safe for Lab viewers.
- Each replay file contains one `prepare_video` result with the matching
  `id` and no `src`. Supply inclusive rally frame pairs at the replay frame
  rate. Playback media must have the same timeline and framing as the input
  proxy. Add optional `chapterTitles` in rally order and set
  `automaticRoster` to true for estimated per-game player letters.
- Lab fetches the selected game's predictions on demand. It checks the
  digest and key before returning them. Source metadata and raw model outputs
  remain on the share. An unavailable catalog leaves the main library usable.
- Main-library games use the replay item's `group` or `sourceGroup`. For
  older releases, the text before a numbered title such as `Indoor 01`
  supplies the group. Other titles default to **Library**.

New replay exports include all valid player samples. For older exports that
only include rally windows, the optional top-level `fullTracks` map in the
cut catalog supplies extra samples on demand. Key each entry by the release
or group ID followed by `/` and the video key. Give it a catalog-relative
JSON `file`, its `sha256`, and the `sourceSha256` of the matching release
inference or cut replay. The file holds the extra `tracks.samples` entries
on the original tick grid in the same roster order. Verify the overlapping
samples against the original before exporting the remaining ticks.

## Release layout

- Keep the catalog, model archive, outputs, media, and checksums outside Git.
  All artifact values in `privateValues` are relative to the catalog directory.
- The `replay` object has `schemaVersion` 1, a versioned `id`, an ordered
  `videos` array of anonymous keys such as `video-01`, and `font`, `model`,
  and `inference` keys. Record the archive SHA-256 in `modelSha256` and
  the inference JSON SHA-256 in `sha256`.
- The inference JSON is an array in video order. Use the output of
  `prepare_video` in `analysis/contact_viewer/build.py`, remove `src`, set
  `id` to the corresponding video key, and use anonymous display names.
  Retain the raw actions, rosters, player tracks, and ball peaks on the share
  for reproducibility.
- Verify the copied files before switching the catalog to a new release.
  Lab checks the inference digest and video order and serves the MP4 proxies
  with byte ranges. The browser receives only replay data, the font and
  selected media. The model archive and raw inference files have no HTTP route.
