// Appended to the export service worker at build time. Only explicitly
// listed, integrity-checked public assets can enter this cache.
{
  const inventory = /* ASSET_MANIFEST */ {};
  const root = self.registration.scope;
  const prefix = "volleysplice-offline:" + root + ":";
  const cacheName = prefix + inventory.version;
  const urls = new Map(inventory.files.map(([path, hash]) => [new URL(path, root).href, hash]));
  const entry = new URL("index.html", root).href;
  const complete = new URL(".offline-complete", root).href;
  const listeners = new Set();
  let saving;

  async function installed() {
    return !!(await caches.match(complete, { cacheName }));
  }

  async function save() {
    const cache = await caches.open(cacheName);
    const jobs = [...urls];
    let done = 0;
    async function copy() {
      while (jobs.length) {
        const [url, expected] = jobs.pop();
        const response = await fetch(url, { cache: "no-store", redirect: "error" });
        if (!response.ok) throw new Error("Offline download failed.");
        const hash = await crypto.subtle.digest("SHA-256", await response.clone().arrayBuffer());
        if (Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, "0")).join("") !== expected)
          throw new Error("Offline files changed during download.");
        await cache.put(url, response);
        done++;
        for (const port of listeners) port.postMessage({ progress: done / urls.size });
      }
    }
    const workers = await Promise.allSettled([copy(), copy(), copy()]);
    if (workers.some(w => w.status === "rejected")) {
      await caches.delete(cacheName);
      throw new Error("Could not save the offline app.");
    }
    await cache.put(complete, new Response("ready"));
    for (const name of await caches.keys()) {
      if (name.startsWith(prefix) && name !== cacheName) await caches.delete(name);
    }
  }

  self.addEventListener("message", event => {
    const port = event.ports[0];
    if (!port || event.data?.protocol !== "volleysplice-offline") return;
    event.waitUntil((async () => {
      try {
        if (await installed()) return port.postMessage({ ready: true });
        if (event.data.save) {
          listeners.add(port);
          saving ??= save().finally(() => { saving = undefined; });
          await saving;
          port.postMessage({ ready: true });
        } else port.postMessage({ ready: false });
      } catch {
        port.postMessage({ error: true });
      } finally {
        listeners.delete(port);
        port.close();
      }
    })());
  });

  self.addEventListener("fetch", event => {
    const req = event.request;
    if (req.method !== "GET" || req.headers.has("Range")) return;
    const url = new URL(req.url);
    const navigation = req.mode === "navigate";
    if (navigation) url.search = "";
    const key = url.href === root ? entry : url.href;
    // A previous installation can still be used offline after the browser
    // updates the worker, until the new inventory has been saved.
    if (!urls.has(key) && !key.startsWith(new URL("assets/", root).href)) return;
    event.respondWith((async () => {
      const cached = await installed().then(ok => ok && caches.match(key, { cacheName })).catch(() => undefined);
      if (cached) return cached;
      try {
        return await fetch(req);
      } catch (error) {
        for (const name of await caches.keys()) {
          if (!name.startsWith(prefix) || !await caches.match(complete, { cacheName: name })) continue;
          const previous = await caches.match(key, { cacheName: name });
          if (previous) return previous;
        }
        throw error;
      }
    })());
  });
}
