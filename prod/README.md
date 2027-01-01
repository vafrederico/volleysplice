# VolleySplice production web app

A standalone static browser app for local video loading, audiovisual feature extraction, rally detection, editing, and MP4 export. It has no backend API, database, media catalog, mounted media paths, or file uploads—everything runs in the browser.

## Rally models and game window

New analyses default to **Maximum coverage** (highest recall). Choose **Balanced** for the highest F1.

- Neural options load their matched image encoder, temporal head, scalar normalizer, and decoder together. Recall and F1 embeddings are not interchangeable, and changing models creates separate results rather than overwriting an existing edit.
- If the selected model fails to load or run, the app reports the error.

Before queueing analysis, you can preview the video and mark the game start and end. That window becomes part of the project and feature-cache identity: AV features are extracted inside it, rallies are clipped to it, padding cannot cross it, and the overview rail zooms to it. Older projects without explicit bounds migrate to the full video duration.

Neural runs also sample 2 Hz image context from 3 seconds before the game window through 3 seconds after it (clipped to the video), starting on the global 0.5-second grid at or before that extended start. Those extra frames feed the temporal serving head and the first rally tick's preceding image, without creating rallies or export footage outside the game window. See [the feature contract](../FEATURE_PIPELINE.md#encoder-paired-temporal-serving-inputs).

## Local storage, source matching, and export

### Browser execution and persistence

- **Workers & WASM:** OpenCV runs in a dedicated worker; feature reductions and FFmpeg-compatible audio resampling run in bundled WASM; neural inference runs in a worker using the portable ONNX graph (WebGPU when available, falling back to WASM). Auxiliary score models run on CPU.
- **Video processing** shares one decode between 2 Hz neural images and 4 Hz motion features. Their sampling windows and caches remain independent. Browsers reporting at least 8 GiB of memory and 8 logical processors can split motion processing across two workers. Progressive AVC in MP4 and QuickTime can skip disposable pictures between samples and seek across unused groups of pictures. Other inputs and decoder failures use the regular Mediabunny path.
- **HDR video in HEVC or AV1** uses the browser's existing color conversion once per selected picture and shares it between motion and neural image processing. For opaque HLG or PQ video with square pixels, eligible browsers run conversions in parallel on 4–10 workers. The pool uses at most half the reported logical processors and 24 million canvas pixels in total. It requires at least 8 GiB of reported memory. Unsupported inputs, insufficient capacity, and conversion failures use the original per-consumer draws.
- **Queueing:** Multiple projects can be queued; one extracts features at a time while completed projects stay openable from the top-bar project selector.
- **Storage:** Visual checkpoints, completed audio features, project metadata, and inference results live in IndexedDB; edit drafts live in `localStorage`. Deleting a project removes its cached features, inference, and draft.
- **Source identity & reconnecting:** Browser project storage contains no video bytes. After a browser restart, reconnect the original file or, for a multi-video project, all of the original recordings together. New project files preserve their order using per-video fingerprints. Older projects without this list still need the original selection order. No reanalysis is needed.
  - Whenever a project has a `sampled-sha256-v1` fingerprint, reconnection checks it (even if a replacement file shares the same name, size, and mtime, or if a valid copy was renamed). Older projects without a fingerprint fall back to exact metadata matching.
  - Starting a new analysis that reuses a saved project verifies the source identity first. Once saved, the fingerprint survives requeues, read errors, and retries, and cannot be cleared or replaced by later metadata writes.
  - Attachment and setup reuse read and confirm the persisted identity transactionally; source-bound queue and inference writes reject concurrent identity changes, while review/background saves preserve the latest identity.
  - Recreating a deleted project allocates a fresh browser-local instance token that scopes drafts, undo history, and writes (with legacy restore kept for migrated records), preventing stale work from a deleted project from overwriting a new one for the same video.

### Editing, padding, and export

- **MP4 & JSON export:** Exports the final padded, edited intervals as an MP4 at the source display dimensions directly from the local video (via File System Access when supported), or as a JSON edit list. Exact cuts require a single AVC/AAC transcode using the very-high-quality preset. Both analysis and MP4 export display live elapsed time and ETA.
- **Rounding & bounds:** Ordinary time boundaries round to milliseconds, but exact fractional source, game-window, and core bounds take priority—padding can never pull in out-of-bounds video or trim a surviving core (even one shorter than 1 ms). Fractional veto and ignored boundaries stay exact, and saved corrected ranges remain valid on import.
- **Short-gap joining:** Positive gaps shorter than the join threshold (default `3` seconds) merge into one continuous export clip; a gap of exactly `3` seconds stays a cut. Retained gaps appear in light gray on the overview rail.
- **Model-feedback JSON:** The editor can export and import versioned `<source>.model-feedback.json` bundles (104-column base features, timestamps, probability traces, raw and corrected ranges, FP/FN labels, ignored intervals, serving-side matrix/verdicts, score edits, and export ranges—never video bytes). Importing creates a new ready project; reconnect the original video to enable playback and export. See [`docs/model-feedback-bundle.md`](docs/model-feedback-bundle.md).
- **Portable preferences:** Project JSON includes an additive `corrections.ui` block (`schemaVersion: 1`) for portable review and output preferences, preserving unknown fields (such as iOS chapter options) across import/re-export. `editorPreferences.renderScoreOnFinalVideo` remains a compatibility alias (`corrections.ui` wins if both exist), and missing legacy fields keep their historical defaults. See [the shared UI contract](../docs/portable-review-preferences.md).

## Score tracking and serving-side models

- **Serving side** runs by default. New analyses of full-frame, unrotated 16:9 video at least 224×126 use [the two-window player and ball model](../models/serving-side/README.md) with Maximum coverage or Balanced. The independent serve gate still applies. Changing ignored ranges filters stored markers without recomputing the model.
- **Team switches** are optional. When enabled, [the player model](src/lib/on-device/player-switch-model.ts) reuses the 2 Hz detections and compares player appearance around rally gaps. A completed scan with zero selected switches is a valid result.
- **Feature generation** overlaps detection with the neural encoder's resized frames. Restored analyses can regenerate player observations from the source. Ball inference samples at 10 Hz near starts using up to three CPU workers. [Build preparation](scripts/prepare-neural-assets.mjs) checks the manifest, both heads and both detectors before packaging.
- **Compatibility** is independent per stage. If player evidence is unavailable, the previous models remain available for both stages. A missing ball model only affects serving. Maximum coverage and Balanced fall back to their respective centered heads. Switches fall back to the previous 34-input classifier. A low-confidence serving review never reruns an older model. Earlier projects retain valid results under their original fingerprints.
- **Failure recovery:** If score-specialist extraction fails, the browser shows the error and still opens the editor with the completed rally analysis. You can rerun just the missing specialist stage from the score panel without repeating AV extraction.
- **Score display & burn-in:** Score tracking is enabled by default per project. Ignored, disabled, and suppressed rallies are filtered out of the score without modifying stored model output. **Preview score on video** toggles the editor preview overlay; **Render score on final video** (default on when score tracking is enabled, including for older drafts) composites the Team 1 / Team 2 scoreboard onto the top-left of every exported MP4 frame through a reusable canvas using the same decode/AVC encode pipeline.

## Match Insights

**Beta.** Results depend on how well the tracker can distinguish individual
players. Larger teams, poor lighting and overlapping players make this harder.
See the [models](../MODELS.md#match-insights-models),
[features](../FEATURE_PIPELINE.md#match-insights-features) and
[architecture](../MODEL_ARCHITECTURE.md#match-insights-architecture)
for the web implementation.

Expand **Match Insights** below the controls in **Rallies** or above
**Current rally** in **Editor**. Both views share the same results. Finish any
pending rally and serving-side decisions in **Rallies** and keep at least one
rally. Then choose **Generate match insights**. Processing runs locally and
can take several minutes depending on your device’s speed. Review
the estimated contacts, select an action or a timeline mark to seek, or select
a statistics count repeatedly to cycle through its plays with two seconds of
lead-in. Set traces accumulate up to the playhead. Their filters use the
setter's physical side at contact and the immediately following attack, if any.

The project supplies the kept rally cores, serve decisions, replays and court
changes. Ignored and suppressed footage, export padding and joined gaps do not
add attempts. A replayed rally stays visible in the action list but contributes
no statistics. A missing serve or a score reset cannot award an inferred point.
The statistics use the same outcome rules as the Rally Replay viewer.
For projects with multiple sets or matches, choose a set, a whole match
or all matches under **Statistics**. The selection applies to all four
tabs and their play shortcuts. The action list, overlays and timelines
continue to show the full game.

Under **Player names**, name the roster for a match or override a name for
one set. Clear a set override to use the match default again. The tracker
aims to keep letters stable across sets. Each new match starts a fresh roster.
Combined statistics link players by name, ignoring case and extra spaces.
Unnamed players and duplicate names within a set stay separate. Give
different players distinct names. Selecting an action or statistic from
**All checked** opens its rally and timeline.

Use the arrows beside an action and player to correct either independently.
**No contact** keeps a row for undo and omits the touch from statistics,
overlays and timeline markers. These edits stay with the saved insights run
on this device. They leave the project's serve markers and score unchanged.

Match Insights runs in a dedicated browser worker using TypeScript, the
shared OpenCV WebAssembly runtime and ONNX Runtime Web. No Python runtime,
server inference or media upload is required. Replay adds about 14 MB of
model weights. The ball model is shared with serving-side analysis.

In the static build, starting Match Insights checks for verified offline files.
If any are missing, confirm the download of models and dependencies (about
100 MB for a fresh install). Canceling or failing verification stops the run.
Regular rally analysis does not trigger this download. Reopen the same URL
in the same browser and reconnect the local video to work offline. Project
data and videos are excluded from the offline download.

The progress panel lists the steps in execution order. Speed is the selected
game duration covered by a step divided by its elapsed time. ETA is the
remaining time for that step, estimated after enough work has completed.
Setup and storage have no video speed. Cached and skipped steps are labeled.

Match Insights reuses compatible 10 Hz ball peaks from the main pass. It builds
its roster from Replay's own 10 Hz pose detections and appearance descriptors.
The 2 Hz serving-side player scan stays separate. Choose a team size to override
the estimated count. The worker checks candidate lineups against other kept
rallies, accounting for reviewed side changes. A clear view between points
can win if the players' appearances agree across rallies. If no frame shows
everyone during play, the worker falls back to the clearest full lineup.
Replay's identity tracker then collects additional examples.
When torso landmarks are available, it checks shirt colors against teammates
in the initial lineup before accepting a new reference. Supplied rosters skip
this step. Both roster paths feed the same feature and scoring code. For
automatic sixes the first pass can locate the far court from partial lineups.
If no rally shows all twelve players clearly, the worker assigns identities
after the second pass adds the zoomed view.
For two, four and six players per team, the tracker uses up to five seconds
of clear motion on either side of a moment to resolve ambiguous assignments.
It filters weak detections of recurring scenery and learns which clothing
and body patches distinguish teammates in this match. Each side needs at
least five matched roster examples per player for that extra appearance cue.
Shorter or less visible lineups still use the existing appearance gallery.
The tracker drops brief jumps away from and back to a player's position
unless they include a roster reference. On a close setter vote, a teammate
measured throughout the three samples around contact can win over a missing
player if the teammate also wins the combined vote.

For cross-run comparisons, align player letters once across the recording.
Letters follow the selected lineup. A different video encode, sampling clock
or roster can change detections and contacts even with the same tracker.
To rerun tracking, change **Players per team** and select **Update match insights**.
Recheck saved names because the new run can assign different letters.
Match Insights requires WebGPU. Batched pose inference uses eight
frames with shader-f16 and two with FP32. The worker widens the installed
weights in memory when needed. A bounded queue adjusts how many batches
can be in flight based on completed batches per second. It starts at two when memory allows. Submissions stay in source
order so ball triplets span batches. Independent readbacks allow the GPU
to keep working while the worker processes earlier frames. A failed queue
can retry once with FP32 and one batch in flight. A shader resizes
the input and selects pose candidates on the GPU. Missing ball inputs share
the pose video decode. In sixes, automatic rosters need a second video pass
once the far court is located. That pass reuses the worker, wide model,
first-pass poses, grayscale frames and appearance features. Only the extra
crop goes through batched pose inference. With a supplied roster, all three
views run in one video pass.
The device check runs before the model download. If WebGPU is unavailable
or FP32 inference also fails, processing stops. Slower devices can finish
processing at any speed. Rally editing and previously saved results remain
available.
The original Replay decoder uses two 10 Hz pose views, aligned appearance,
grayscale motion, trajectories and 16 kHz audio. Sixes adds a far-court view.
Model predictions use the whole match window for temporal context.
The model clock runs at 30 or 60 fps. For joined recordings, the browser
uses each source's frame rate and first timestamp to refine contact times. Browser video
conversion, audio resampling, inference backends and automatic roster anchors
can change results compared with an offline run with human roster boxes.

Names, tracks, raw contacts and ball observations stay in project-local
IndexedDB and are removed with the project. Keep/remove, boundary, serving-side
and replay edits regroup existing observations. Changes to match boundaries,
court switches, team size or the analysis window require another inference pass. Labels identify
estimated player tracks and can be wrong when players cross or are occluded.
In Actions, use the arrow beside a player's name to correct a single contact.
For serves, choose a player on the reviewed serving side. Undo restores the
original assignment. Corrections stay with the saved analysis on this device
and reset when you run a new analysis. Names, corrections and Replay results
are excluded from regular project exports and feedback files.

## Testing

- `npm run test:review-persistence` — storage tests and headless real-editor regression tests (score preference save, unmount, reopen, export queue options) using JSDOM and Vite middleware without serving the app or encoding video.
- `npm run build` — TypeScript check and verified static build (checks serving-head assets, policies, and encoder pairings; `models/serving-side/export-validation.json` records export parity).
- `npm run test:web` (from repo root) — shared web unit test suite.

For an optional cross-language feature check, activate the local analysis
environment and run `node scripts/check-replay-features.mjs` from `prod/`.
This developer test uses the original Python reference on synthetic inputs
to check all 128 clothing, 91 pose-aligned appearance, 88 scene and 199 player channels. The browser
build and its offline inference worker have no Python dependency.

### Timing local analysis

From `prod/`, run `npm run prepare-assets` and then `node scripts/benchmark-analysis.mjs`.
Set `WEB_BENCH_INPUT` to a local video, `WEB_BENCH_BROWSER` to a Chromium executable
and `WEB_BENCH_HARNESS` to a directory containing an installation of `playwright-core`.
The runner bundles the pipeline in memory, intercepts the browser's requests locally and
starts with fresh storage. It times rally analysis and score specialists, excluding file
selection, probing, editor persistence and output hashing. Use the same browser, video,
model, and window for each revision. Compare the per-field hashes before comparing times.
Set `WEB_BENCH_CACHE=1` to check a repeat run in the same browser context.
In the feature profile, `hdrFrames` counts pictures converted by the pool.
`hdrWaitMs` measures time waiting for those pictures in presentation order
and excludes conversion time that overlaps other work.
Keep inputs and benchmark output outside Git.

### Benchmarking Match Insights

Set `WEB_BENCH_REPLAY_RANGES` to a JSON array of ordered, non-overlapping
`[start, end]` pairs in source seconds and use the runner above. This mode
uses Maximum coverage over the full file, substitutes the specified ranges
before scoring to hold the workload fixed, and assigns alternating serve sides.
It compares no tracking cache, normal serving, early appearance extraction,
switch detection and an additional whole-window pass. Each scenario checks
fresh, repeated and restored outputs. Hashes must agree across scenarios.

`first.totalMs` includes media opening, observation reads and writes, tracking,
contact estimates and result storage. `repeat` reruns with cached observations.
`restoreMs` reads the completed result. `decodeWaitMs` measures time waiting
for samples and excludes decoding that overlaps other work. `preprocessMs`
covers drawing, readback, resizing and pixel conversion. Worker times are
summed across concurrent workers and overlap those stages. Use `wallMs` for
elapsed time. The whole-window scenario runs after the main pass and measures
the cost of a separate precomputation, without sharing a video decoder.

The stage breakdown includes runtime startup, audio decoding and the
release decoder's feature and scoring functions. In the optimized run
`pose.wallMs` covers the 10 Hz video passes, including the automatic sixes
zoom when applicable. `farMs` measures that second pass alone. Video decoding
overlaps GPU work. `batches` records queue limits during the first pass.
`peakBatches` is the highest number actually in flight. `queueWaitMs`
measures time the frame producer spent waiting for space in the queue.
`pose.workerInferenceMs` sums elapsed times for all views, including GPU
preparation and candidate readback. `ball.workerInferenceMs` measures missing triplets
within the same pass. `stages.postprocessMs` covers pose decoding, crops and
pose-aligned appearance and grayscale features. `stages.identityMs` measures
the final identity assignment and track recovery after roster selection.
Nested times overlap. The repeat benchmark forces
model inference again to measure its cost, while the editor restores a saved
result directly.

For one run with the production queue, set `WEB_BENCH_INPUT` and
`WEB_BENCH_REPLAY_DEPTHS=auto`. Use `WEB_BENCH_REPLAY_TEAM_SIZE` to select
2, 3, 4 or 6 players per team while keeping roster selection automatic.
To compare tracking concurrency on a local video, set `WEB_BENCH_INPUT`
and `WEB_BENCH_REPLAY_DEPTHS=1,2,3,4,6,8,auto`. Optionally set
`WEB_BENCH_START` and `WEB_BENCH_END` to select the same window. The first run uses
one batch and waits for each readback. Every later run must match its
model input tensors, roster, player tracks, ball peaks and raw contacts
byte for byte. These checks require WebGPU and fail on a fallback. Use
`pose.wallMs` and `totalMs` for comparisons. With concurrent work the sum
of individual inference latencies can exceed wall time.

Set `WEB_BENCH_HEADED=1` for a visible browser and `WEB_BENCH_REPLAY_FP32=1`
to exercise FP32 on hardware that supports both precisions. The tracking
sweep accepts `WEB_BENCH_REPLAY_SERVES` as a JSON array of absolute serve
times in seconds to populate the usual ball windows before timing.
Benchmarks record the selected pose precision.
Compare exact output hashes within one precision and backend.

Set `WEB_BENCH_REPLAY_SERIAL=1` for the separate WASM ball pass and original
single-frame pose path in reference mode. Set `WEB_BENCH_REPLAY_COMPARE_BALL=1`
to compare against the separate ball pass after the timed run. Track hashes
cover the entire returned player track array.

For a reference comparison, set `VOLLEYCUT_REPLAY_LEDGER` and
`WEB_BENCH_REPLAY_KEY` instead of the input and range variables. This uses
the reference roster and reports one-to-one action and actor matches at the
exact frame and within 200 ms, over both the full stream and the labeled
half-open intervals. No reference predictions are sent to the inference worker.

Add `WEB_BENCH_REPLAY_AUTOMATIC=1` to withhold player counts, identities and
anchor boxes. The browser receives the clock, rally ranges and side-switch times.
Set `WEB_BENCH_REPLAY_PROJECT` to a matching full-video feedback file to score
on its kept rally cores. These ranges also guide automatic roster selection. Use a project
with the same court switches as the reference. The comparison scores raw
contacts before editor serve and redo rules.

For identity scoring, match unique measured reference boxes at IoU of at
least 0.75, excluding competing overlaps above 0.5. A single one-to-one
letter mapping maximizes agreement across all scored rallies. Report
`consistent / matched` alongside `matched / measured` to expose missing tracks.
A switch requires two adjacent runs of at least five samples each on the
same browser track within one rally. Each affected track counts separately.

### Sixes performance check

The web benchmark compared the previous two-pass implementation (b3c4c727)
with the batched far view on the three full sixes recordings (3,630.5 s).
Each version ran once per recording in a fresh Chrome 159 process on an
RTX 3080 using WebGPU FP16, automatic queue depth, 10 Hz sampling and no
prefilled ball peaks. Both runs used six players per side, automatic player
identification and the same reviewed rallies and side switches. No run
retried. The benchmark timed media opening through contact prediction,
excluding editor persistence. The far interval runs from the start of
“Tracking far court” to the start of “Matching players”.

| Wall time across recordings | Previous | Batched far view |
| --- | ---: | ---: |
| Far interval | 3,545.5 s | 241.6 s |
| Complete analysis | 4,511.7 s | 1,198.5 s |

The roster, track array, ball peaks, four contact model input arrays and
all 928 raw contacts matched exactly per recording. These are same-device
regression measurements. They do not establish player attribution accuracy.

A separate forced-FP32 check on 40.7 seconds of sixes matched all the same
outputs, including 16 contacts. The roster uses the GPU's native half packing.
The final sixes decoder requires round-to-nearest-even, as in the original
single-frame pass. On FP32 the worker can produce both candidate sets from
one inference and retain only the ticks where decoded poses differ.

## Run locally

Requires Node.js 24 and a current Chrome or Edge browser (Safari is unsupported).

iPhone and iPad users must use the native [App Store app](https://apps.apple.com/us/app/volleysplice/id6812621538); all iOS browsers (including iPad desktop mode) display an App Store landing screen instead of the editor. Android browsers show a Google Play banner.

Rally and scoring assets are checked in under `public/runtime/`, so local dev, builds, and Cloudflare deploys need no private ledger, dataset, or `VOLLEYCUT_NEURAL_ASSETS_DIR`. Missing or altered weights fail integrity checks. The build copies ONNX Runtime and license notices from installed dependencies and checked-in sources.

```sh
npm install
npm run dev
```

Open the printed `localhost` URL. WebCodecs and workers require a secure context (`localhost` in dev, HTTPS in production). For LAN-device testing, point `VOLLEYCUT_DEV_HTTPS_KEY` and `VOLLEYCUT_DEV_HTTPS_CERT` at a locally trusted key and certificate.

## Build static files

```sh
npm ci
npm run build
```

Serve `dist/` over HTTPS from any static host. Asset URLs are relative, so the build works at a domain root or subpath without config changes. Do not open `dist/index.html` via `file://`—WebCodecs and module workers require an HTTP origin.

To keep build output outside the repo, set `VOLLEYCUT_PROD_PUBLIC_DIR` (generated public staging dir) and `VOLLEYCUT_PROD_BUILD_DIR` (final output dir). Asset prep, Vite, and integrity checks all honor both variables. Keep those directories dedicated to the build with no private inputs.

`npm run preview` serves the built site on `0.0.0.0:3000`. Use `VOLLEYCUT_APP_BASE_URL` for a reverse-proxy URL and `VOLLEYCUT_DEV_ORIGINS` to allow its hostname during development.

## Cloudflare Workers Static Assets

Run from `prod/` with Node.js 24. Cloudflare serves only the static files in `dist/`—no Worker script, SSR, database, or server-side video processing, and no Cloudflare Git integration or remote builds.

Build and dry-run locally before uploading:

```sh
npm ci
npm run deploy:check
```

This checks TypeScript and asset integrity, enforces Workers Free static limits (20,000 files, 25 MiB per file), and runs a Wrangler dry run (Wrangler is pinned in `devDependencies`).

First deploy:

```sh
npx wrangler login
npx wrangler whoami
npm run deploy
```

`npm run deploy` builds, verifies, and uploads `dist/` to the `volleysplice` Worker defined in `wrangler.jsonc`, printing its URLs including `https://volleysplice.com`. Rename `name` if another project in your account already uses it. Set `CLOUDFLARE_ACCOUNT_ID` to choose among multiple accounts, or use a scoped `CLOUDFLARE_API_TOKEN` from your shell's secret store on headless machines (never commit credentials).

For updates, check out the commit, run `npm ci` if dependencies changed, and run `npm run deploy`. Open browser tabs stay on their loaded version until refreshed—finish active video work before reloading. HTML, the export service worker, and runtime files revalidate, while fingerprinted `/assets/` files cache for one year. Cloudflare applies `public/_headers` and `public/_redirects` from `dist/` (redirecting legacy `/android/` links to Google Play).

### Branch previews

Upload a branch build without touching production:

```sh
npm run deploy:preview
```

By default the preview name matches the current Git branch; pass `-- --name beta` for a stable `beta` preview URL. Wrangler prints both a stable branch URL and a unique per-deploy URL on `workers.dev`. Previews are public unless gated with Cloudflare Access and have separate browser storage from production.

`previews` in `wrangler.jsonc` is intentionally empty (no server variables, secrets, or bindings). `preview_urls` enables `workers.dev` preview URLs on the next production deploy; custom-domain previews require separate DNS, TLS, and routing because production already claims subdomains. See [Worker Previews](https://developers.cloudflare.com/workers/previews/) and [Preview configuration](https://developers.cloudflare.com/workers/previews/configuration/).

### Custom domain and wildcard subdomains

`wrangler.jsonc` binds `volleysplice.com` as a Custom Domain and routes `*.volleysplice.com/*` to the same app (Cloudflare manages DNS and TLS for the apex domain). Keep the domain entry in `wrangler.jsonc` so future deploys preserve it. After deploying, check video analysis, playback, MP4 export, privacy/terms pages, and Android redirects on `https://volleysplice.com`. Because IndexedDB and `localStorage` are scoped per origin, projects created on `workers.dev` or older hostnames won't appear on `volleysplice.com`—export/import model-feedback JSON to migrate them.

Because Cloudflare Custom Domains don't support wildcards, subdomains rely on a Worker route plus one manual DNS record (Wrangler's OAuth token can't edit DNS):

- In **volleysplice.com > DNS > Records**, add an `AAAA` record with name `*`, content `100::`, **Proxied** (orange cloud), TTL **Auto**.

This originless placeholder routes undefined subdomains like `www.volleysplice.com` and `app.volleysplice.com` straight to static assets. Explicit DNS records take precedence and must be proxied if you want the Worker route to serve them. Free Universal SSL covers the apex and first-level subdomains (deeper names like `one.two.volleysplice.com` need separate TLS). Each hostname has isolated browser storage, so stick to `https://volleysplice.com`. See [wildcard DNS records](https://developers.cloudflare.com/dns/manage-dns-records/reference/wildcard-dns-records/), [Worker routes](https://developers.cloudflare.com/workers/configuration/routing/routes/), [static asset billing](https://developers.cloudflare.com/workers/static-assets/billing-and-limitations/), [SPA routing](https://developers.cloudflare.com/workers/static-assets/routing/single-page-application/), and [custom domains](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/)—this setup runs on Cloudflare's free tier with no `run_worker_first`, Workers Cache, R2, or build minutes.

## Docker

Set `VOLLEYCUT_APP_HOST` to the public hostname without the scheme or path.
Compose builds from the repository root so the model files, shared viewer
logic and license files are available to the builder. The Dockerfile-specific
ignore file limits the build context to the public app inputs.

```sh
docker compose config --quiet
docker compose up -d --build
```

The Compose file attaches to the external `websecure` network and exposes nginx through Traefik at `VOLLEYCUT_APP_BASE_URL` with compression and Let's Encrypt labels. The route is intentionally public (no Authentik labels, ForwardAuth middleware, callback router, or published host port), with TLS terminating at Traefik.

The multi-stage image builds the static site in Node and serves it from nginx on container port `8080`. Verify after deploying that unauthenticated requests return the app rather than a login redirect:

```sh
curl -I "$VOLLEYCUT_APP_BASE_URL"
```

## Runtime assets

The build stages the following resources locally. At runtime the browser loads them from the app's own origin.

- `public/google-play-badge.png` — official [Google Play badge](https://play.google.com/intl/en_us/badges/static/images/badges/en_badge_web_generic.png) linking to [VolleySplice on Google Play](https://play.google.com/store/apps/details?id=com.volleycut.nativeanalysis). APKs are never bundled; nginx redirects legacy `/android/` URLs to Google Play.
- `public/runtime/rally-models/` — Balanced and Maximum coverage encoders, temporal heads, configs, and manifest (~24.2 MB total; browsers fetch only the selected model, ~12.1 MB).
- `public/runtime/model-1ca43e38eefc.json` and `public/runtime/model-9c92b8e9333f.json` provide auxiliary serve, rally and dead-state evidence for score tracking.
- `public/runtime/joint-v1/` contains the 2 Hz player detector, 10 Hz ball detector and both serving heads. The [build script](scripts/prepare-neural-assets.mjs) checks them against the [shared manifest](../models/serving-side/joint-v1/manifest.json).
- `public/runtime/serving-models/` contains the centered fallback heads paired to the two neural rally encoders.
- `public/runtime/serving-side-85bc3325fbd4.json` — frozen 237-input fixed-flight serving-side fallback, thresholds, feature order, image geometry, and hybrid serve-gate policy (SHA-256 `14f18bf0b0f326ccd7ef4b3d614a96a53dd9675df61813fd375677489d0e5a7c`).
- `public/runtime/side-switch-c2570481c30d.json` — fallback 34-input full-union side-switch classifier and decoder (SHA-256 `ab4197545fb916a37ee6ac1d69e74ddfc0123c09039cdfa88c4ef378dd3e27fc`).
- `public/runtime/feature-reductions.wasm` — fused visual feature reductions.
- `public/runtime/libswresample.*` — filtered local audio resampling.
- `public/runtime/opencv*.js` — copied from the pinned npm package by `prepare-assets` before dev/prod builds.
- `licenses/` — VolleySplice MIT license, third-party notices, Mediabunny/React/fft.js/OpenCV licenses, and redistributed FFmpeg license and wrapper source, copied into `dist/` and linked from the footer.

### Saved analyses

Older projects retain their saved rallies, edits and cleanup decisions. New analyses never generate cleanup suggestions. Compatible audiovisual features can be reused across model changes. The two encoders use separate embedding caches.

## Team-side switch marker model

Team switching is off by default. The [player appearance model](src/lib/on-device/player-switch-model.ts) compares up to four usable rallies on either side of each gap. It needs at least two supported rallies per side. A probability of 0.35 or higher places a marker at the gap midpoint. If it scores gaps and selects none, the scan is complete. Predicted markers keep their confidence, source-range IDs, and deletion tombstones so filtering ignored/suppressed footage never mutates cached inference and deleted predictions don't come back.

If player evidence is unavailable or no gap can be scored, the 34-input fallback combines 22 visual features from seven 256×144 frames per side, ten rally and dead-state features, and two candidate metadata features. See the fallback [`side-switch-current-research-winner-production-port-v1.json`](../data/side-switch-current-research-winner-production-port-v1.json) and [the port contract note](../docs/research/side-switch-current-winner-production-port-contract-2026-08-23.md). Device runtime/memory profiling and an independent exhaustive review set are still needed.
