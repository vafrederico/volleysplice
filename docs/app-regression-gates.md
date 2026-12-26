# Automatic app regression gates

`.github/workflows/app-regression.yml` runs on pushes to `main`, PR open/reopen/sync, and manual dispatch (no path filters, so shared runtime code, fixtures, build helpers, and workflows all get tested). Newer runs cancel older runs for the same event and PR/branch; manual release workflows use separate concurrency groups.

## Web gate

Restores `node_modules` only on an exact match of OS, architecture, Node `24.15.0`, both `package.json`/lockfiles, npm config, and the install helper, verifying both installs with `npm ls --all` (falling back independently to `npm ci` backed by cached npm downloads; no prefix restore for `node_modules`). Then runs:

```sh
bash scripts/ci-web-dependencies.sh
npm run test:web
node --test scripts/browser-distilled-large-contract.test.mjs
npm --prefix prod run test:ci
npm --prefix prod run build
```

The root suite includes project setup and sparse AVC. The production `test:ci` command runs the UI scripts, export encoders, review persistence, score specialists and player models through Node's test runner. Up to three files run at once, each in a separate process with its own browser globals. The shared [headless Vite setup](../prod/scripts/ui-test-server.mjs) disables file watching, WebSockets and client dependency optimization. Concurrent tests therefore do not contend for a port or rewrite the same optimizer cache. The individual `test:*` commands still work for debugging.

This tests unit/numerical contracts, IndexedDB/`localStorage` recovery, real React UI flows (JSDOM + Vite middleware, no listening server), TypeScript, static build, asset hashes, encoder/head pairing, licenses, relative URLs, and asset size limits. Two optional editor-lab tests skip when their private fixture is absent. No private ledger or media is required.

## Android gate

Runs on Linux with JDK 17, Gradle wrapper, Android platform `37.0`, build tools `37.0.0`, and Python 3 (`venv` + `pip`). Installs `onnx==1.23.0` from cached pip downloads, runs bootstrap rejection tests, and reconstructs the pinned Android ONNX graphs from the public checked-in web graphs via `scripts/prepare-android-neural-assets.py --output <job-temp-dir>` (reversing only the web pooling rewrite and checking every byte against the Android manifest—no downloads or private inputs).

With `VOLLEYCUT_NEURAL_ASSETS_DIR` pointed at that temp dir:

```sh
python3 -m unittest discover -s scripts -p test_android_regression_gate.py -v
python3 scripts/android-regression-gate.py
```

How the gate enforces real execution (a zero Gradle exit code alone never passes):

- Runs Gradle with `--no-daemon --stacktrace --console=plain --max-workers=2 --build-cache --no-configuration-cache` (`VOLLEYCUT_GRADLE_WORKERS` sets 1–8 workers, default 2; configuration cache stays off because the listener reads the task graph API, with synchronized receipt appends).
- Forces `:app:prepareNeuralAssets`, `:app:prepareServingAssets`, `:app:testDebugUnitTest`, and the three `preBuild` frozen-JSON checks to execute freshly (`--rerun` plus up-to-date and build-cache reuse disabled on all six mandatory tasks, while other compile tasks can use Gradle's build cache).
- Writes JUnit XML and task receipts with a unique run ID into a fresh ignored directory under `android/build/regression-gate`.
- Rejects missing, duplicate, skipped, `NO-SOURCE`, cached, up-to-date, failed, or no-work outcomes for the six tasks, plus empty/stale XML, zero executed tests, mismatched counts, or any skipped/failed/errored test cases.
- Only the synthetic self-tests reuse a small Gradle daemon (256 MiB heap, 15-second idle timeout). They include four negative Gradle projects (empty tests, disabled test task, disabled asset prep, excluded asset prep—all exiting 0, all rejected by the gate), report-tampering fixtures, and a positive JUnit 4.13.2 build-cache probe that deletes compiled classes, restores them from cache, and confirms all six mandatory tasks still run freshly.
- This gate does not build APKs, run devices, sign, publish, or deploy.

## Test review

The [December test review](test-review.md) lists good tests, the evidence for keeping them, and the cases consolidated or removed.

## Forgejo setup and security

- **Pinned fully qualified actions:** All actions use full URLs (short names depend on the host mirror; see [Forgejo action resolution](https://forgejo.org/docs/v16.0/user/actions/actions/#using-actions)), matching existing workflows plus commit-pinned `setup-node` (Node 24). When running GitHub-oriented `actionlint`, normalize URL prefixes in a temp copy and still check the raw Forgejo YAML. Avoids GitHub-only artifact wrappers and release environments.
- **Token & fork safety:** Checkout doesn't persist its automatic token, and shell steps unset token env vars before running repo code. Forks run under `pull_request` (with host trust approval), never `pull_request_target`. Note that `contents: read` has different semantics on Forgejo than on GitHub, so runner isolation and fork-trust policy are still mandatory ([Forgejo 16 workflow reference](https://forgejo.org/docs/v16.0/user/actions/reference/), [compatibility](https://forgejo.org/docs/v16.0/user/actions/github-actions/), [fork trust](https://forgejo.org/docs/v16.0/user/actions/security-pull-request/)). The standalone Gitleaks and manual release workflows stay separate.
- **Caching:** Commit-pinned Forgejo cache actions cache Node, JDK, Android SDK (cold path installs platform `37.0`, build tools `36.0.0`/`37.0.0`, NDK `29.0.14206865`), npm/pip downloads, `node_modules`, and Gradle caches (requires a configured [Forgejo cache service](https://forgejo.org/docs/v16.0/user/actions/advanced-features/#cache)). Python venvs, reconstructed models, JUnit reports, and task receipts are never cached. Only successful `main` pushes or manual runs save caches; PRs read them read-only. Cache misses or backend failures fall back cleanly to cold setup without waiving checks.
- **Host check before branch protection:** Local runs don't prove Forgejo runner behavior. Before marking these checks required, watch real PR and `main` runs on the Forgejo host to verify PR checkout revision, action/Node/SDK support, cache hit rates, run cancellation, and an approved fork PR without release secrets.

## Pending iOS follow-up

An automatic iOS unit-test gate is still pending a macOS runner and public fixture setup (the manual iOS release workflow isn't an automatic regression gate).
