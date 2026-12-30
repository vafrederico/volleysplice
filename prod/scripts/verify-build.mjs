import { prepareReplayAssets } from "./prepare-replay-assets.mjs";
import { verifyNeuralAssets } from "./prepare-neural-assets.mjs";
import { createHash } from "node:crypto";
import { readFile, readdir, stat, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const buildDirectory = process.env.VOLLEYCUT_PROD_BUILD_DIR
  ? resolve(process.env.VOLLEYCUT_PROD_BUILD_DIR) : resolve(appRoot, "dist");

await verifyNeuralAssets(appRoot, resolve(buildDirectory, "runtime"));
await prepareReplayAssets(appRoot, resolve(buildDirectory, "runtime"), true);
if ((await readdir(resolve(buildDirectory, "runtime"))).some(name => name.startsWith("suppression-"))) {
  throw new Error("Retired suppression assets must not ship in the static build.");
}

const expectedHashes = new Map([
  [
    "runtime/model-1ca43e38eefc.json",
    "d2c2c11e8fed8b6c6ad77d244b613e81d5bab101939a8f57be5166b45ebca78f",
  ],
  [
    "runtime/model-9c92b8e9333f.json",
    "d8cc42f70bc10576a5e03251b05981ceeee1a61a15c61cc5dfb68dd631e6f90d",
  ],
  [
    "runtime/serving-side-85bc3325fbd4.json",
    "14f18bf0b0f326ccd7ef4b3d614a96a53dd9675df61813fd375677489d0e5a7c",
  ],
  [
    "runtime/side-switch-c2570481c30d.json",
    "ab4197545fb916a37ee6ac1d69e74ddfc0123c09039cdfa88c4ef378dd3e27fc",
  ],
  [
    "runtime/feature-reductions.wasm",
    "2b11060145a38e598df5ffdc15e8a8ef6783b05217445d8bc579552788d45446",
  ],
  [
    "runtime/libswresample.mjs",
    "022782d1e08e483d8c67de30f68177eff5904998c410df028f26e342c793ae48",
  ],
  [
    "runtime/libswresample.wasm",
    "c7ed95ed8b6f5e11ea9e86262214b978bd145a6ec1f648dd56616af298449f90",
  ],
]);

const canonicalLfAssets = new Set([
  "runtime/side-switch-c2570481c30d.json",
]);

for (const [asset, expected] of expectedHashes) {
  const bytes = await readFile(resolve(buildDirectory, asset));
  const hashInput = canonicalLfAssets.has(asset)
    ? Buffer.from(bytes.toString("utf8").replaceAll("\r\n", "\n"), "utf8")
    : bytes;
  const actual = createHash("sha256").update(hashInput).digest("hex");
  if (actual !== expected) {
    throw new Error(`${asset} integrity mismatch: expected ${expected}, got ${actual}`);
  }
}

for (const asset of [
  "privacy.html",
  "terms.html",
  "support.html",
  "_headers",
  "_redirects",
  "google-play-badge.png",
  "app-store-badge.svg",
  "runtime/opencv.js",
  "runtime/opencv-worker.js",
  "runtime/volleysplice-logo.png",
  "runtime/volleysplice-icon-transparent.png",
  "licenses/FFmpeg-LGPL-2.1.txt",
  "licenses/VolleySplice-MIT.txt",
  "licenses/THIRD_PARTY_NOTICES.md",
  "licenses/mediabunny-MPL-2.0.txt",
  "licenses/aac-encoder/README.md",
  "licenses/aac-encoder/src/bridge.c",
  "licenses/react-MIT.txt",
  "licenses/react-dom-MIT.txt",
  "licenses/fft.js-MIT.txt",
  "licenses/libswresample-wrapper-source.c",
  "licenses/opencv-js.txt",
]) {
  const metadata = await stat(resolve(buildDirectory, asset));
  if (!metadata.isFile() || metadata.size === 0) throw new Error(`${asset} is missing.`);
}

const index = await readFile(resolve(buildDirectory, "index.html"), "utf8");
if (!index.includes('src="./assets/') || !index.includes('href="./assets/')) {
  throw new Error("The static build does not use deployment-portable relative assets.");
}

// Fail locally before uploading an asset set that exceeds Workers Free limits.
const distEntries = await readdir(resolve(buildDirectory), {
  recursive: true,
  withFileTypes: true,
});
const files = distEntries.filter((entry) => entry.isFile());
// Keep the existing export worker and scope. Embed the public inventory
// only in the static build, never in the development server.
const offline = [];
for (const entry of files) {
  const file = resolve(entry.parentPath, entry.name);
  const name = file.slice(buildDirectory.length + 1).replaceAll("\\", "/");
  if (!/^(?:assets|runtime|fonts)\//.test(name) &&
      !["index.html", "app-store-badge.svg", "google-play-badge.png"].includes(name)) continue;
  offline.push([name, createHash("sha256").update(await readFile(file)).digest("hex")]);
}
offline.sort(([a],[b]) => a < b ? -1 : a > b ? 1 : 0);
const version = createHash("sha256").update(JSON.stringify(offline)).digest("hex");
const script = "volleycut-export-sw.js";
const baseWorker = await readFile(resolve(appRoot,"public",script), "utf8");
const extension = await readFile(resolve(appRoot,"scripts/offline-worker.js"), "utf8");
await writeFile(resolve(buildDirectory,script), baseWorker + "\n" +
  extension.replace("/* ASSET_MANIFEST */ {}", () => JSON.stringify({ version, files: offline })));

if (files.length > 20_000) {
  throw new Error(`Static build contains ${files.length} files; maximum is 20,000.`);
}
for (const entry of files) {
  const metadata = await stat(resolve(entry.parentPath, entry.name));
  if (metadata.size > 25 * 1024 * 1024) {
    throw new Error(`${entry.name} exceeds Cloudflare's 25 MiB per-file limit.`);
  }
}

console.log("Verified portable build assets, integrity hashes, relative paths, and Cloudflare asset limits.");
