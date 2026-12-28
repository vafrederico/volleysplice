# Rally Replay in Lab

See [offline inference and benchmarks](rally-replay-performance.md) for
generating the underlying contacts, tracks and ball peaks on CPU or CUDA.

Open **Rally replay** in Editor Lab or use `/editor-lab/replay`. Pick a video,
then select a rally, an action in the sidebar, or a heatmap cell to seek.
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
