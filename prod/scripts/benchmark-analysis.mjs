// After npm run prepare-assets in prod, run node scripts/benchmark-analysis.mjs.
// Set WEB_BENCH_INPUT (local video), WEB_BENCH_BROWSER (Chromium executable)
// and WEB_BENCH_HARNESS (external directory with playwright-core installed).
// Optional WEB_BENCH_START and WEB_BENCH_END are absolute seconds. Set
// WEB_BENCH_MODEL to high-recall (default), high-f1 or ensemble, and
// WEB_BENCH_SIDE_SWITCH=1 for both score specialists. WEB_BENCH_CACHE=1
// repeats in the same tab and checks parity. Each run prints one JSON line.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const env = process.env;
for (const key of ["WEB_BENCH_INPUT", "WEB_BENCH_BROWSER", "WEB_BENCH_HARNESS"]) {
  if (!env[key]) throw new Error(`${key} is required.`);
}
const require = createRequire(resolve(env.WEB_BENCH_HARNESS, "package.json"));
const { chromium } = require("playwright-core");
const root = fileURLToPath(new URL("..", import.meta.url));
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
      input: join(root, "scripts/benchmark-analysis-entry.mjs"),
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
const browser = await chromium.launch({ executablePath: env.WEB_BENCH_BROWSER, headless: true });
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
  await page.waitForFunction(() => typeof window.runAnalysis === "function");
  await page.setInputFiles("input", env.WEB_BENCH_INPUT);
  let cold;
  for (const run of env.WEB_BENCH_CACHE === "1" ? ["cold", "repeat"] : ["cold"]) {
    const result = await page.evaluate((config) => window.runAnalysis(config), options);
    console.log(JSON.stringify({ run, browser: browser.version(), ...result }));
    if (cold) assert.deepEqual(result.hashes, cold.hashes, "Cached results differ from the cold run.");
    else cold = result;
  }
} finally {
  await browser.close();
}
