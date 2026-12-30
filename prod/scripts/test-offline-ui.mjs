import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";

const scope = "https://example.invalid/app/";
const source = await readFile(new URL("offline-worker.js", import.meta.url), "utf8");

function fixture() {
  const handlers = {};
  const storage = new Map();
  const files = ["index.html", "assets/worker.js", "runtime/model.onnx"].map(path => [
    path, createHash("sha256").update(scope + path).digest("hex"),
  ]);
  const network = { online: true, corrupt: false };
  runInNewContext(source.replace("/* ASSET_MANIFEST */ {}", JSON.stringify({ files, version: "v1" })), {
    URL, Response, crypto,
    self: { registration: { scope }, addEventListener: (name, handle) => { handlers[name] = handle; } },
    fetch: async input => {
      if (!network.online) throw new Error("Offline");
      const url = input.url ?? input;
      return new Response(network.corrupt && url.endsWith(".onnx") ? "invalid" : url);
    },
    caches: {
      match: async (url, { cacheName }) => storage.get(cacheName)?.get(url)?.clone(),
      keys: async () => [...storage.keys()],
      delete: async key => storage.delete(key),
      open: async key => {
        const rows = new Map();
        storage.set(key, rows);
        return { put: async (url, response) => rows.set(url, response) };
      },
    },
  });
  async function message(save) {
    let done, last;
    handlers.message({
      data: { protocol: "volleysplice-offline", save },
      ports: [{ postMessage: data => { last = data; }, close() {} }],
      waitUntil: task => { done = task; },
    });
    await done;
    return last;
  }
  function request(path, mode = "cors", headers = {}) {
    let result;
    handlers.fetch({
      request: { url: scope + path, method: "GET", mode, headers: new Headers(headers) },
      respondWith: response => { result = response; },
    });
    return result;
  }
  return { message, request, network, storage };
}

test("offline install requires explicit opt-in, caches app assets and leaves downloads alone", async () => {
  const { message, request, network, storage } = fixture();
  assert.equal((await message(false)).ready, false);
  assert.equal(storage.size, 0);
  assert.equal((await message(true)).ready, true);
  network.online = false;
  assert.equal(await (await request("?project=local", "navigate")).text(), scope + "index.html");
  assert.equal(await (await request("runtime/model.onnx")).text(), scope + "runtime/model.onnx");
  assert.equal(request("__volleycut_export_download__/session"), undefined);
  assert.equal(request("runtime/model.onnx", "cors", { Range: "bytes=0-5" }), undefined);
  assert.equal(request("private.mp4"), undefined);
});

test("corrupt offline assets cannot mark the installation complete", async () => {
  const { message, network, storage } = fixture();
  network.corrupt = true;
  assert.equal((await message(true)).error, true);
  assert.equal((await message(false)).ready, false);
  assert.equal(storage.size, 0);
  network.corrupt = false;
  assert.equal((await message(true)).ready, true);
});
