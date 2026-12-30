import { createHash } from "node:crypto";
import { readdir, unlink, mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const digest = (data) => createHash("sha256").update(data).digest("hex");

// Preparation and post-build checks share the pinned distribution inventory.
export async function prepareReplayAssets(app, runtime, verifyOnly = false) {
  const base = resolve(app, "../models/replay-v1");
  const out = resolve(runtime, "replay-v1");
  if (!verifyOnly) await mkdir(out, { recursive: true });
  const check = async (name, hash) => {
    if (digest(await readFile(resolve(out, name))) !== hash)
      throw new Error("Replay integrity failure for " + name);
  };
  const hashes = JSON.parse(await readFile(resolve(base, "sha256.json")));
  for (const [name, expected] of Object.entries(hashes)) {
    if (verifyOnly) {
      await check(name, expected.sha256);
      continue;
    }
    const data = await readFile(resolve(base, name));
    if (data.byteLength !== expected.sizeBytes || digest(data) !== expected.sha256)
      throw new Error("Replay model integrity failure for " + name);
    await writeFile(resolve(out, name), data);
  }
  // The generated directory may still contain files from a pre-port build.
  for (const name of await readdir(out)) {
    if (Object.hasOwn(hashes, name)) continue;
    const legacy = /^(?:decoder\.zip|python_stdlib\.zip|libopenblas-[\d.]+\.zip|pyodide(?:-lock\.json|\.asm\.(?:js|wasm)|\.mjs)|(?:numpy|scipy|opencv_python)-.*-pyodide_.*\.whl)$/;
    if (verifyOnly || !legacy.test(name))
      throw new Error("Unexpected Replay runtime asset " + name);
    await unlink(resolve(out, name));
  }
}
