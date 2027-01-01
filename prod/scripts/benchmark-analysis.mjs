// After npm run prepare-assets in prod, run node scripts/benchmark-analysis.mjs.
// Set WEB_BENCH_INPUT (local video), WEB_BENCH_BROWSER (Chromium executable)
// and WEB_BENCH_HARNESS (external directory with playwright-core installed).
// Optional WEB_BENCH_START and WEB_BENCH_END are absolute seconds. Set
// WEB_BENCH_MODEL to high-recall (default) or high-f1, and
// WEB_BENCH_SIDE_SWITCH=1 for both score specialists. WEB_BENCH_CACHE=1
// repeats in the same tab and checks parity. Each run prints one JSON line.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { referenceVideo, compareIdentities, compareReplay } from "./replay-parity.mjs";

const env = process.env;
const depths = env.WEB_BENCH_REPLAY_DEPTHS?.split(",");
const teamSize = env.WEB_BENCH_REPLAY_TEAM_SIZE ? Number(env.WEB_BENCH_REPLAY_TEAM_SIZE) : undefined;
if (depths) {
  assert(env.WEB_BENCH_INPUT && !env.WEB_BENCH_REPLAY_KEY, "Use a local video for the tracking sweep.");
  assert(teamSize === undefined || [2, 3, 4, 6].includes(teamSize), "Select 2, 3, 4 or 6 players per team.");
  assert((depths[0] === "1" || env.WEB_BENCH_REPLAY_DEPTHS === "auto") &&
    depths.every(d => ["1","2","3","4","6","8","auto"].includes(d)),
    "Use auto alone or start with depth 1, then select from 2,3,4,6,8,auto.");
}
const validation = env.WEB_BENCH_REPLAY_KEY
  ? await referenceVideo(env.WEB_BENCH_REPLAY_KEY, env.VOLLEYCUT_REPLAY_LEDGER, env.WEB_BENCH_REPLAY_AUTOMATIC === "1") : null;
if (!validation && !env.WEB_BENCH_INPUT) throw new Error("WEB_BENCH_INPUT is required.");
for (const key of ["WEB_BENCH_BROWSER", "WEB_BENCH_HARNESS"]) {
  if (!env[key]) throw new Error(`${key} is required.`);
}
const require = createRequire(resolve(env.WEB_BENCH_HARNESS, "package.json"));
const { chromium } = require("playwright-core");
const root = fileURLToPath(new URL("..", import.meta.url));
const replayRanges = env.WEB_BENCH_REPLAY_RANGES ? JSON.parse(env.WEB_BENCH_REPLAY_RANGES) : null;
const options = {
  model: env.WEB_BENCH_MODEL,
  start: Number(env.WEB_BENCH_START ?? 0),
  end: env.WEB_BENCH_END === undefined ? undefined : Number(env.WEB_BENCH_END),
  sideSwitch: env.WEB_BENCH_SIDE_SWITCH === "1",
};

// Bundle only the analysis entry and its workers in memory. Never launch the
// app or start an HTTP listener. The browser gets a fresh storage context.
const { output } = await build({
  root, configFile: false, envFile: false, publicDir: false, base: "./", logLevel: "error",
  build: {
    target: "es2022", write: false, assetsInlineLimit: 0,
    rolldownOptions: {
      input: join(root, validation || depths ? "scripts/validate-replay-entry.mjs" : replayRanges ? "scripts/benchmark-replay-entry.mjs" : "scripts/benchmark-analysis-entry.mjs"),
      preserveEntrySignatures: "strict",
      output: { entryFileNames: "bench.js" },
    },
  },
});
const files = new Map(output.map((item) => [
  `/${item.fileName}`, item.type === "chunk" ? item.code : Buffer.from(item.source),
]));
files.set("/", '<!doctype html><input type="file"><script type="module" src="./bench.js"></script>');
const types = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm" };
// Exercise production recovery without altering the installed model assets.
const missing = env.WEB_BENCH_MISSING_DETECTOR;
if (missing && missing !== "ball" && missing !== "player") throw new Error("Unknown detector");
const origin = "https://benchmark.invalid";
const browser = await chromium.launch({ executablePath: env.WEB_BENCH_BROWSER, headless: env.WEB_BENCH_HEADED !== "1" });
try {
  const page = await browser.newPage({ serviceWorkers: "block" });
  page.on("console", message => {
    if (message.type() === "warning" || message.type() === "error") console.error(message.text());
  });
  await page.context().route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.origin !== origin || route.request().method() !== "GET") return route.abort();
    const path = url.pathname;
    if (missing && path.startsWith(`/runtime/joint-v1/${missing}`) && path.endsWith(".onnx")) return route.abort();
    let body = files.get(path);
    if (/^\/runtime\/(?:[\w-]+\/)*[\w-][\w.-]*$/.test(path)) {
      body = await readFile(join(root, "public", path)).catch(() => undefined);
    }
    if (body === undefined) return route.abort();
    const contentType = path === "/" ? "text/html" : types[extname(path)] ?? "application/octet-stream";
    return route.fulfill({ contentType, body });
  });
  await page.goto(origin);
  if (!replayRanges && !validation && !depths) await page.waitForFunction(() => typeof window.runAnalysis === "function");
  await page.setInputFiles("input", validation?.file ?? env.WEB_BENCH_INPUT);
  let cold;
  if (depths) {
    let baseline;
    for (const depth of depths) {
      const result = await page.evaluate(async config => {
        const { benchmarkReplay } = await import("/bench.js");
        return benchmarkReplay(document.querySelector("input").files[0], config);
      }, { teamSize, concurrency: depth === "auto" ? undefined : Number(depth), verifyFeatures: true,
        forceFp32: env.WEB_BENCH_REPLAY_FP32 === "1", start: options.start, end: options.end,
        serveStarts: env.WEB_BENCH_REPLAY_SERVES && JSON.parse(env.WEB_BENCH_REPLAY_SERVES) });
      assert.equal(result.profile.provider, "webgpu");
      assert.equal(result.profile.fallbackMs, 0, "Unexpected fallback during tracking sweep.");
      assert.ok(result.outputs.features?.length >= 2);
      baseline ??= result.outputs;
      assert.deepEqual(result.outputs, baseline, "Tracking outputs changed at depth " + depth);
      console.log(JSON.stringify({ browser: browser.version(), depth, ...result }));
    }
  } else if (validation) {
    const { config, reference } = validation;
    let rallies = validation.rallies;
    if (env.WEB_BENCH_REPLAY_PROJECT) {
      const project = JSON.parse(await readFile(env.WEB_BENCH_REPLAY_PROJECT, "utf8"));
      const { start, end } = project.source.gameWindow;
      assert(start === 0 && Math.abs(end * config.fps - config.count) < 2, "Expected a full-length project on the reference clock.");
      rallies = project.finalExportProvenance
        .filter(s => s.kind === "inferred-core" || s.kind === "manual")
        .map(s => [s.start * config.fps, s.end * config.fps]);
      assert(rallies.length, "No kept rallies in project.");
    }
    const { events, profile, comparison: ball, tracks, identity } = await page.evaluate(async config => {
      const { benchmarkReplay } = await import("/bench.js");
      return benchmarkReplay(document.querySelector("input").files[0], config);
    }, { ...config, rallies, forceFp32: env.WEB_BENCH_REPLAY_FP32 === "1", serial: env.WEB_BENCH_REPLAY_SERIAL === "1", compareBall: env.WEB_BENCH_REPLAY_COMPARE_BALL === "1" });
    const automatic = identity && compareIdentities(validation.tracks, rallies, identity.players, identity.boxes);
    const aligned = automatic ? events.map(([f,p,a]) => [f, automatic.mapping[p] ?? "unknown", a]) : events;
    console.log(JSON.stringify({ browser: browser.version(), profile, ball, tracks, automatic,
      comparison: compareReplay(reference, aligned, rallies, config.fps, validation.sides) }));
  } else if (replayRanges) {
    let baseline;
    for (const [scenario, switches] of [["shared", false], ["appearance", false], ["shared", true], ["cold", false], ["full", true]]) {
      const result = await page.evaluate(async ({ ranges, scenario, switches }) => {
        const { benchmarkReplay } = await import("/bench.js");
        return benchmarkReplay(document.querySelector("input").files[0], ranges, { scenario, switches });
      }, { ranges: replayRanges, scenario, switches });
      baseline ??= result.hash;
      assert.equal(result.hash, baseline, "Replay outputs changed with cache coverage.");
      console.log(JSON.stringify({ browser: browser.version(), ...result }));
    }
  } else for (const run of env.WEB_BENCH_CACHE === "1" ? ["cold", "repeat"] : ["cold"]) {
    const result = await page.evaluate((config) => window.runAnalysis(config), options);
    console.log(JSON.stringify({ run, browser: browser.version(), ...result }));
    if (cold) assert.deepEqual(result.hashes, cold.hashes, "Cached results differ from the cold run.");
    else cold = result;
  }
} finally {
  await browser.close();
}
