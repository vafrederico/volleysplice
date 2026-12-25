# VolleySplice production web app

A standalone static browser app for local video loading, audiovisual feature extraction, rally detection, editing, and MP4 export. It has no backend API, database, media catalog, mounted media paths, or file uploads—everything runs in the browser.

## Rally models and game window

New projects default to **Maximum coverage · BETA** (highest recall). You can also pick **Balanced · BETA** (highest F1) or **Legacy model** (the two-model ensemble). Each run executes only the chosen model:

- Neural options load their matched image encoder, temporal head, scalar normalizer, and decoder together. Recall and F1 embeddings are not interchangeable, and changing models creates separate results rather than overwriting an existing edit.
- If a neural model fails to load or run, the app surfaces the error directly; switch to **Legacy model** if you want the fallback.

Before queueing analysis, you can preview the video and mark the game start and end. That window becomes part of the project and feature-cache identity: AV features are extracted inside it, rallies are clipped to it, padding cannot cross it, and the overview rail zooms to it. Older projects without explicit bounds migrate to the full video duration.

Neural runs also sample 2 Hz image context from 3 seconds before the game window through 3 seconds after it (clipped to the video), starting on the global 0.5-second grid at or before that extended start. Those extra frames feed the temporal serving head and the first rally tick's preceding image, without creating rallies or export footage outside the game window. See [the feature contract](../FEATURE_PIPELINE.md#encoder-paired-temporal-serving-inputs).

## Local storage, source matching, and export

### Browser execution and persistence

- **Workers & WASM:** OpenCV runs in a dedicated worker; feature reductions and FFmpeg-compatible audio resampling run in bundled WASM; neural inference runs in a worker using the portable ONNX graph (WebGPU when available, falling back to WASM). The legacy ensemble runs on CPU.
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

- **Serving side** runs by default. New analyses of full-frame, unrotated 16:9 video at least 224×126 use [the two-window player and ball model](../models/serving-side/README.md) with Maximum coverage, Balanced or Legacy. The independent serve gate still applies. Changing ignored ranges filters stored markers without recomputing the model.
- **Team switches** are optional. When enabled, [the player model](src/lib/on-device/player-switch-model.ts) reuses the 2 Hz detections and compares player appearance around rally gaps. A completed scan with zero selected switches is a valid result.
- **Feature generation** overlaps detection with the neural encoder's resized frames. Legacy or restored analyses can regenerate player observations from the source. Ball inference samples at 10 Hz near starts using up to three CPU workers. [Build preparation](scripts/prepare-neural-assets.mjs) checks the manifest, both heads and both detectors before packaging.
- **Compatibility** is independent per stage. If player evidence is unavailable, the previous models remain available for both stages. A missing ball model only affects serving. Maximum coverage and Balanced fall back to their respective centered heads. Legacy falls back to fixed-flight. Switches fall back to the previous 34-input classifier. A low-confidence serving review never reruns an older model. Earlier projects retain valid results under their original fingerprints.
- **Failure recovery:** If score-specialist extraction fails, the browser shows the error and still opens the editor with the completed rally analysis. You can rerun just the missing specialist stage from the score panel without repeating AV extraction.
- **Score display & burn-in:** Score tracking is enabled by default per project. Ignored, disabled, and suppressed rallies are filtered out of the score without modifying stored model output. **Preview score on video** toggles the editor preview overlay; **Render score on final video** (default on when score tracking is enabled, including for older drafts) composites the Team 1 / Team 2 scoreboard onto the top-left of every exported MP4 frame through a reusable canvas using the same decode/AVC encode pipeline.

## Testing

- `npm run test:review-persistence` — storage tests and headless real-editor regression tests (score preference save, unmount, reopen, export queue options) using JSDOM and Vite middleware without serving the app or encoding video.
- `npm run build` — TypeScript check and verified static build (checks serving-head assets, policies, and encoder pairings; `models/serving-side/export-validation.json` records export parity).
- `npm run test:web` (from repo root) — shared web unit test suite.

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

## Run locally

Requires Node.js 24 and a current Chrome or Edge browser (Safari is unsupported).

iPhone and iPad users must use the native [App Store app](https://apps.apple.com/us/app/volleysplice/id6812621538); all iOS browsers (including iPad desktop mode) display an App Store landing screen instead of the editor. Android browsers show a Google Play banner.

Neural and legacy model assets are checked in under `public/runtime/`, so local dev, builds, and Cloudflare deploys need no private ledger, dataset, or `VOLLEYCUT_NEURAL_ASSETS_DIR`. Missing or altered weights fail integrity checks. The build copies ONNX Runtime and license notices from installed dependencies and checked-in sources.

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
- `public/runtime/model-1ca43e38eefc.json` — promoted all-labels v2 legacy heads and decoders.
- `public/runtime/model-9c92b8e9333f.json` — previous production legacy heads used in the two-model consensus pass.
- `public/runtime/suppression-39eddf581639.json` — corrected suppression specialist (neighboring manifest pins source artifact, weights, decoder, and asset hashes).
- `public/runtime/joint-v1/` contains the 2 Hz player detector, 10 Hz ball detector and both serving heads. The [build script](scripts/prepare-neural-assets.mjs) checks them against the [shared manifest](../models/serving-side/joint-v1/manifest.json).
- `public/runtime/serving-models/` contains the centered fallback heads paired to the two neural rally encoders.
- `public/runtime/serving-side-85bc3325fbd4.json` — frozen 237-input fixed-flight serving-side fallback, thresholds, feature order, image geometry, and hybrid serve-gate policy (SHA-256 `14f18bf0b0f326ccd7ef4b3d614a96a53dd9675df61813fd375677489d0e5a7c`).
- `public/runtime/side-switch-c2570481c30d.json` — fallback 34-input full-union side-switch classifier and decoder (SHA-256 `ab4197545fb916a37ee6ac1d69e74ddfc0123c09039cdfa88c4ef378dd3e27fc`).
- `public/runtime/feature-reductions.wasm` — fused visual feature reductions.
- `public/runtime/libswresample.*` — filtered local audio resampling.
- `public/runtime/opencv*.js` — copied from the pinned npm package by `prepare-assets` before dev/prod builds.
- `licenses/` — VolleySplice MIT license, third-party notices, Mediabunny/React/fft.js/OpenCV licenses, and redistributed FFmpeg license and wrapper source, copied into `dist/` and linked from the footer.

### Legacy ensemble, caching, and suppression

- In **Legacy model** mode, features are extracted once, both stacks run, and overlapping rallies are unioned. One-model-only clips stay in the cut but are marked as disagreements, capped below 50% review confidence, and given an orange stripe so **Review next** visits them before export.
- Feature caches are keyed by feature schema, extraction settings, source, media metadata, ROI, and runtime variant—not model version—so compatible features survive model upgrades. Saved inference is keyed separately by both browser-bundle SHA-256 hashes and the merge version; stale single-model or older-ensemble results show **Needs source** on load.
- Optional suppression runs on the same cached features. **No suppression** is the default; **Conservative**, **Balanced**, and **Aggressive** control how one-model-only spans turn into reviewable, reversible suggestions. Regenerate the checked-in suppression asset with:

```sh
python scripts/export-browser-suppression-model.py \
  /path/to/suppression-overlap-exclusion-retrained \
  public/runtime/suppression-39eddf581639.json \
  public/runtime/suppression-39eddf581639.manifest.json
```

## Team-side switch marker model (beta)

Team switching is off by default. The [player appearance model](src/lib/on-device/player-switch-model.ts) compares up to four usable rallies on either side of each gap. It needs at least two supported rallies per side. A probability of 0.35 or higher places a marker at the gap midpoint. If it scores gaps and selects none, the scan is complete. Predicted markers keep their confidence, source-range IDs, and deletion tombstones so filtering ignored/suppressed footage never mutates cached inference and deleted predictions don't come back.

If player evidence is unavailable or no gap can be scored, the 34-input fallback combines 22 visual features from seven 256×144 frames per side, ten rally and dead-state features, and two candidate metadata features. See the fallback [`side-switch-current-research-winner-production-port-v1.json`](../data/side-switch-current-research-winner-production-port-v1.json) and [the port contract note](../docs/research/side-switch-current-winner-production-port-contract-2026-08-23.md). Device runtime/memory profiling and an independent exhaustive review set are still needed before dropping the beta tag.
