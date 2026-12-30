import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";

const scope = "https://example.invalid/app/";
const source = await readFile(new URL("offline-worker.js", import.meta.url), "utf8");

function fixture(script = "assets/worker.js") {
  const handlers = {};
  const storage = new Map();
  const files = ["index.html", script, "runtime/model.onnx"].map(path => [
    path, createHash("sha256").update(scope + path).digest("hex"),
  ]);
  const network = { online: true, corrupt: false, cached: false, requests: 0, entryRequests: [] };
  runInNewContext(source.replace("/* ASSET_MANIFEST */ {}", JSON.stringify({ files, version: "v1" })), {
    URL, Response, crypto,
    self: { registration: { scope }, addEventListener: (name, handle) => { handlers[name] = handle; } },
    fetch: async (input, options = {}) => {
      if (options.cache === "only-if-cached") {
        assert.equal(options.mode, "same-origin");
        if (!network.cached) return new Response(null, { status: 504 });
      } else {
        network.requests++;
        if (!network.online) throw new Error("Offline");
      }
      const url = input.url ?? input;
      if (url === scope || url === scope + "index.html") {
        network.entryRequests.push([url, options.redirect]);
        if (url !== scope) throw new TypeError("307 redirect to scope root");
        return new Response(network.staleEntry ? "stale HTML" : scope + "index.html");
      }
      if (network.htmlFallback && url.endsWith(".js"))
        return new Response("<html>New build</html>", { headers: { "Content-Type": "text/html" } });
      return new Response(network.corrupt && url.endsWith(".onnx") ? "invalid" : url);
    },
    caches: {
      match: async (url, { cacheName } = {}) => cacheName
        ? storage.get(cacheName)?.get(url)?.clone()
        : [...storage.values()].find(cache => cache.has(url))?.get(url)?.clone(),
      keys: async () => [...storage.keys()],
      delete: async key => storage.delete(key),
      open: async key => {
        const rows = storage.get(key) ?? new Map();
        storage.set(key, rows);
        return {
          put: async (url, response) => rows.set(url, response),
          keys: async () => [...rows.keys()].map(url => ({ url })),
        };
      },
    },
  });
  async function message(save, localOnly = false) {
    let done, last;
    handlers.message({
      data: { protocol: "volleysplice-offline", save, localOnly },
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
  return { message, request, network, storage, handlers };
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

test("canonical scope root serves the verified entry without following redirects", async () => {
  const { message, network, request } = fixture();
  network.staleEntry = true;
  assert.deepEqual({ ...await message(true) }, { changed: true });
  network.staleEntry = false;
  assert.equal((await message(true)).ready, true);
  assert.ok(network.entryRequests.length > 0);
  for (const [url, redirect] of network.entryRequests) assert.deepEqual([url, redirect], [scope, "error"]);
  network.online = false;
  for (const path of ["", "index.html", "?project=local"]) {
    assert.equal(await (await request(path, "navigate")).text(), scope + "index.html");
  }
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

test("a 200 HTML fallback for a removed script reports a changed build and never completes the cache", async () => {
  const { message, network, storage } = fixture();
  network.htmlFallback = true;
  assert.deepEqual({ ...await message(true) }, { changed: true });
  assert.equal(storage.size, 0);
});

test("a local probe can install from HTTP cache without downloading any missing files", async () => {
  const { message, network, storage } = fixture();
  assert.equal((await message(false, true)).ready, false);
  assert.equal(network.requests, 0);
  network.cached = true;
  assert.equal((await message(false, true)).ready, true);
  assert.equal(network.requests, 0);
  network.cached = false;
  assert.equal((await message(false, true)).ready, true);
  storage.values().next().value.delete(scope + "runtime/model.onnx");
  assert.equal((await message(false, true)).ready, false);
  assert.equal(network.requests, 0);
});

test("Match Insights requires consent and a verified download before returning ready", async t => {
  const { createTestServer } = await import("./ui-test-server.mjs");
  const server = await createTestServer({ plugins: [{
    name: "simulate-built-module-url",
    transform(code, id) {
      if (id.endsWith("/offline-app.ts"))
        return code.replace("import.meta.url", JSON.stringify(scope + "assets/worker.js"));
    },
  }] });
  t.after(() => server.close());
  const { prepareAnalysisDownload } = await server.ssrLoadModule("/src/lib/offline-app.ts");
  const { handlers, network } = fixture();
  let accepted = false;
  const prompts = [], notices = [];
  const worker = {
    scriptURL: scope + "volleycut-export-sw.js", state: "activated",
    addEventListener() {}, removeEventListener() {},
    postMessage(data, ports) { handlers.message({ data, ports, waitUntil() {} }); },
  };
  const stale = fixture("assets/old.js");
  const oldWorker = { ...worker,
    postMessage(data, ports) { stale.handlers.message({ data, ports, waitUntil() {} }); },
  };
  let updates = 0;
  const registration = {
    active: oldWorker,
    async update() { updates++; this.active = worker; return this; },
  };
  const serviceWorker = { getRegistration: async () => registration };
  const confirm = text => { prompts.push(text); return accepted; };
  const original = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", {
    configurable: true, value: { caches: {}, location: { href: scope }, confirm, setTimeout, clearTimeout },
  });
  Object.defineProperty(navigator, "serviceWorker", { configurable: true, value: serviceWorker });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "window", original);
    else delete globalThis.window;
    delete navigator.serviceWorker;
  });
  const check = () => prepareAnalysisDownload(new AbortController().signal, value => notices.push(value));
  assert.equal(await check(), false);
  assert.equal(updates, 1);
  assert.equal(stale.network.requests, 0);
  assert.equal(network.requests, 0);
  assert.match(prompts[0], /models and dependencies.*100 MB/s);
  assert.match(prompts[0], /Match Insights/);
  assert.doesNotMatch(prompts[0], /\bapp\b/i);
  accepted = true;
  network.corrupt = true;
  await assert.rejects(check(), /Couldn’t load models/);
  network.corrupt = false;
  assert.equal(await check(), true);
  assert.match(notices.at(-1), /100%/);
  const requests = network.requests;
  assert.equal(prompts.length, 3);
  network.online = false;
  const beforeOffline = updates;
  assert.equal(await check(), true);
  assert.equal(updates, beforeOffline);
  assert.equal(prompts.length, 3);
  assert.equal(network.requests, requests);

  // The open tab itself is stale. Never download a different build or
  // silently reload a tab that may still have a local video attached.
  registration.active = oldWorker;
  registration.update = async () => registration;
  await assert.rejects(check(), /Refresh this tab/);
  assert.equal(prompts.length, 3);
  assert.equal(stale.network.requests, 0);
});
