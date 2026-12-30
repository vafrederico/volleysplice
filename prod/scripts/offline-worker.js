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
  const ready = { ready: true, version: inventory.version };
  const listeners = new Set();
  let saving;

  async function installed() {
    return !!(await caches.match(complete, { cacheName }));
  }

  async function hasAllFiles() {
    if (!await installed()) return false;
    const cached = new Set((await (await caches.open(cacheName)).keys()).map(request => request.url));
    return [...urls.keys()].every(url => cached.has(url));
  }

  async function verifiedCopy(url, expected, localOnly) {
    // Cloudflare redirects index.html to the scope root. Request the
    // canonical URL directly, keeping the existing cache key and file hash.
    const source = url === entry ? root : url;
    // Stable runtime URLs can point to new weights. Check both the previous
    // offline install and the ordinary browser cache before forcing a reload.
    const sources = localOnly ? [null, "only-if-cached"] : [null, "force-cache", "reload"];
    for (const cache of sources) {
      const response = cache
        ? await fetch(source, { cache, mode: "same-origin", redirect: "error", priority: "low" })
        : await caches.match(url);
      if (!response?.ok) continue;
      const hash = await crypto.subtle.digest("SHA-256", await response.clone().arrayBuffer());
      if (Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, "0")).join("") === expected)
        return response;
    }
    // A deployment can replace the entry page and remove fingerprinted
    // scripts while this tab is open. Static hosts may return HTML with 200.
    if (!localOnly && (url === entry || url.startsWith(new URL("assets/", root).href)))
      throw new BuildChanged();
    throw new Error("Offline files failed verification.");
  }

  class BuildChanged extends Error {}

  async function save(localOnly) {
    const cache = await caches.open(cacheName);
    const jobs = [...urls];
    let done = 0;
    async function copy() {
      while (jobs.length) {
        const [url, expected] = jobs.pop();
        await cache.put(url, await verifiedCopy(url, expected, localOnly));
        done++;
        for (const port of listeners) port.postMessage({ progress: done / urls.size });
      }
    }
    const workers = await Promise.allSettled([copy(), copy(), copy()]);
    const failure = workers.find(w => w.status === "rejected");
    if (failure) {
      await caches.delete(cacheName);
      throw failure.reason;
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
        if (event.data.clientAsset && !urls.has(event.data.clientAsset))
          return port.postMessage({ changed: true });
        if (await hasAllFiles()) return port.postMessage(ready);
        if (event.data.save || event.data.localOnly) {
          listeners.add(port);
          saving ??= save(!event.data.save).finally(() => { saving = undefined; });
          await saving;
          port.postMessage(ready);
        } else port.postMessage({ ready: false });
      } catch (error) {
        if (error instanceof BuildChanged) port.postMessage({ changed: true });
        else port.postMessage(event.data.localOnly ? { ready: false } : { error: true });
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
