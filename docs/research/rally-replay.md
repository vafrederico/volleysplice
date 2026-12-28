# Rally Replay in Lab

See [offline inference and benchmarks](rally-replay-performance.md) for
generating the underlying contacts, tracks and ball peaks on CPU or CUDA.

Open **Rally replay** in Editor Lab or use `/editor-lab/replay`. Choose a
video group to narrow the video list. **All groups** keeps the current game
selected. The group picker appears when there are at least two groups.
Pick a video, then select a rally, an action in the sidebar, or a heatmap cell to seek.
The detail panel follows the most recent contact. Actions on the same frame
retain separate entries.

Use **O** for the ball and **B** for player boxes. **V** switches between
full-rally and contact-only boxes. The ring and short trail follow detections
sampled at 10 Hz. A dashed ring marks a gap filled from neighboring samples.
Long gaps stay blank. These are predictions and can be wrong during occlusion.

Use **H** to toggle set traces independently of the ball ring. Teal paths
accumulate across rallies up to the playhead. Scrub backward to remove later
paths. A coral dot marks the attack when the ball position is available.
Click or tap the dot to seek to two seconds before the corresponding set.
Playback stays paused if you were paused and continues if you were playing.
When dots coincide, the most recent visible attack is selected first.
The next touch must be an attack in the same rally to count as a pairing.
**No attack** includes free balls and sets with no recorded follow-up.
Use **J** for the setter and **K** for the attacker. Hold Shift to cycle
backward. Both filters start at All and reset when switching videos.

## Serving a release

Only the server needs read access to the private share. Set
`VOLLEYCUT_REPLAY_LEDGER` in the Lab host's ignored environment to the mounted
catalog file, then restart Lab. If unset, Lab checks the configured private
ledger for the same replay entry. Keep the viewer assets under
`analysis/contact_viewer` available to the server at runtime.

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
