# VolleySplice

**Bump. Set. Splice.**

[Open the web app](https://www.volleysplice.com/) ·
[Get the Android app on Google Play](https://play.google.com/store/apps/details?id=com.volleycut.nativeanalysis) ·
[Download for iPhone and iPad on the App Store](https://apps.apple.com/us/app/volleysplice/id6812621538)

VolleySplice is a local-first volleyball video editor. It finds likely rallies in a match recording, lets you review and adjust the cuts, and exports the highlight video. All analysis and editing run on your device—the production apps never upload your video.

Formerly VolleyCut. See [brand assets and compatibility notes](docs/brand.md).

## Apps

| App | What it does | Where it runs |
| --- | --- | --- |
| [`prod/`](prod/) | Static web app for local analysis, review, and MP4 export | [volleysplice.com](https://www.volleysplice.com/) |
| [`android/`](android/) | Native Android app for on-device analysis, editing, and MP4 export | [Google Play](https://play.google.com/store/apps/details?id=com.volleycut.nativeanalysis) |
| [`ios/`](ios/) | Native Swift/SwiftUI app for iPhone and iPad | [App Store](https://apps.apple.com/us/app/volleysplice/id6812621538) |
| Root Next.js app | V2 labeling and model-feedback import | Local dev tool |

Model suggestions and confidence scores are editing aids, not ground truth or calibrated probabilities. Always check the proposed cuts before exporting.

### Joining recordings

When starting a project, choose several videos at once or use **Add videos** after choosing one. Arrange the clips in **Playback order**. For each video after the first, choose **Append** to continue a recording, **New set** to reset points, or **New match** to reset points and sets. These choices follow the videos when you reorder them. Choose **Use videos**, then set the game window on the combined timeline. Only export creates a combined MP4.

The editor marks each new set or match at its first detected rally, or at the recording boundary if no rally is detected. Set starts switch court ends and leave the previous winner undecided. You can adjust the teams, sides, scores and winner or remove the marker in the scoreboard menu.

Keep all the original recordings available for playback, analysis and export. When a saved project asks for the recordings, choose all the originals together. New project exports include the ordered filenames, durations and content fingerprints so the editor can restore playback order even if files are renamed or selected out of order.

### Continue editing in another video editor

In **Export**, choose **XML** (legacy Final Cut Pro XML for Premiere Pro, DaVinci Resolve, Filmora and OpenShot) or **FCPXML** (Final Cut Pro for Mac and Resolve). Keep the originals connected so VolleySplice can read their timing and audio tracks. Transfer the timeline and all original recordings to the editing computer. Import the timeline and relink the media if prompted.

Both formats preserve the reviewed ranges, padding and joins as consecutive editable clips. Cuts spanning recordings split at the file boundary. Each piece refers to its original filename and local in and out points. Use distinct filenames so the editor can identify each recording. No video is rendered and score graphics are omitted. Cuts snap to the nearest frame at the estimated source rate. Check timing with variable-frame-rate footage or recordings with nonzero embedded timecode.

In OpenShot 4.3, choose a project profile that matches the recording’s frame rate before importing the XML. OpenShot uses the project frame rate to interpret the cut points.

### Web

The web app is a standalone Vite static site with no backend API, media catalog, database, or upload endpoint. Pick a local video, run the rally model, review the suggested clips, and export an MP4 or JSON edit list. Projects and edit drafts live in browser storage, while the source video stays on disk.

```bash
cd prod
npm ci
npm run build
npm run preview
```

See [`prod/README.md`](prod/README.md) for browser support, local development, storage, export behavior, runtime assets, and deployment.

### Android

The native Android app runs feature extraction, inference, editing, draft saving, source relinking, model-feedback export, score tracking, and exact-boundary MP4 export on-device without requesting internet access. It targets `arm64-v8a`.

See [`android/README.md`](android/README.md) for SDK requirements, debug builds, testing, editor behavior, performance, and release steps.

### iOS and iPadOS

[`ios/`](ios/) contains the native Swift/SwiftUI app and shared `VolleyCore` library, implementing the same local analysis, project, editing, scoring, and export architecture as the other clients.

The app is on [the Apple App Store](https://apps.apple.com/us/app/volleysplice/id6812621538). Use the native app on iPhone and iPad—the web editor does not run on iOS. See [`ios/README.md`](ios/README.md) for supported platforms, layout, build setup, tests, and limitations.

## Labeling workspace

The root Next.js app is a local tool for dataset labeling. `/` redirects to `/labelv2` (the maintained V2 labeling UI). `/model-feedback` imports model-feedback JSON exported from the web or Android app, lets you link its source video, and opens it for labeling.

Requirements: Node.js 24, Python 3 with `venv`, and FFmpeg/FFprobe with H.264 support.

```bash
npm install
npm run analysis:setup
cp .env.example .env.local
npm run dev -- --hostname 0.0.0.0
```

Set `VOLLEYCUT_DATA_ROOT` in your ignored `.env.local`. Also set `VOLLEYCUT_LABELING_WORKSPACE`, `VOLLEYCUT_INTAKE_WORKSPACE`, or `VOLLEYCUT_MODEL_FEEDBACK_ROOT` if those directories live outside `VOLLEYCUT_DATA_ROOT`. Large videos, labels, caches, and training outputs stay outside Git.

See [`docs/labeling-guide.md`](docs/labeling-guide.md) for the rally boundary rules, ignored intervals, hard negatives, court geometry, anonymous player tracks, sparse cues, and save workflow.

## Production models

New analyses default to **Maximum coverage** (highest recall). Choose **Balanced** for the highest F1. Both models combine audiovisual features with image embeddings. Serving-side and team-side-switch models seed editable score markers when enabled.

**Match Insights (web beta)** is a separate, optional step after review.
It tracks players and the ball, estimates actions and calculates statistics
for kept rallies. See the [model inventory](MODELS.md#match-insights-models),
[feature layout](FEATURE_PIPELINE.md#match-insights-features) and
[inference and review flow](MODEL_ARCHITECTURE.md#match-insights-architecture).

### Model documentation

- [`MODEL_ARCHITECTURE.md`](MODEL_ARCHITECTURE.md) — rally detection, temporal decoding and score tracking
- [`FEATURE_PIPELINE.md`](FEATURE_PIPELINE.md) — feature formulas, profiles, and rebuild/parity rules
- [`MODELS.md`](MODELS.md) — trained artifacts, lineage, comparisons, and status
- [`docs/model-ranking-metric.md`](docs/model-ranking-metric.md) — the `F1_padP_coreR` ranking and reporting metric

Start new research with `python -m analysis research --video "$VIDEO"`.
The [shared pipeline](docs/research/shared-analysis-pipeline.md) chooses CPU or
CUDA for the image encoder and caches verified observations for reuse. See the
[Python guide](analysis/README.md) for training and evaluation and the
[research index](docs/research/README.md) for experiment logs.

## Verification

```bash
npm test
npm run lint
npm run build
```

Verify the production web app on its own:

```bash
cd prod
npm ci
npm run build
```

Android and iOS build steps and tests are in their respective README files. Release signing is handled separately from automated builds.

### Repeated checks in trusted local worktrees

From the repository root, use these shortcuts in a fresh worktree on the same
volume as the Git checkout. Run one command at a time. The root web suite
uses dependencies from both projects, so start with both installs absent.

```sh
node scripts/worktree-web.mjs root test:web
node scripts/worktree-web.mjs prod build
```

On the first run the helper runs `npm ci`. After a successful check it moves
the installed directory into `web-dependencies` under the Git common directory.
A matching worktree can move it back and run `npm ls --all` before use.
The cache key covers project manifests, the project npm configuration, Node,
npm, OS and architecture. Use consistent user npm settings across worktrees.
Failed checks leave the installation local for debugging. If `node_modules`
already exists, use the regular npm commands in that checkout.

Only use this shortcut for code you trust. Installed files are writable and
`npm ls` checks the dependency tree without authenticating individual files.
Use clean installs for untrusted changes, dependency investigations and releases.
CI keeps its separate installation and validation steps.

## Repository layout

- `prod/` — published static web app and runtime assets
- `android/` — published native Android app
- `ios/` — published native iOS/iPadOS app
- `app/`, `components/`, `lib/` — V2 labeling UI and model-feedback import
- `analysis/`, `scripts/` — feature extraction, training, evaluation, and reporting
- `tests/` — web, model, and cross-runtime tests
- `docs/` — specs, guides, and research records
- `public/on-device/` and `android/app/src/main/assets/` — runtime model assets
- `data/` — small checked-in reports and fixtures
- external `$VOLLEYCUT_*` roots — private media, labels, caches, and feedback bundles

## License

VolleySplice code and project-owned assets are licensed under the [MIT License](LICENSE). Third-party components and brand assets keep their original terms; see [third-party notices](THIRD_PARTY_NOTICES.md) and [asset provenance](ASSET_PROVENANCE.md).
