import { createHash } from "node:crypto";
import { open, readFile, realpath, stat } from "node:fs/promises";
import path from "node:path";

const base = "/editor-lab/replay";
const headers = {
  "Cache-Control": "private, no-store",
  "Cross-Origin-Resource-Policy": "same-origin",
  "X-Content-Type-Options": "nosniff",
  "Content-Security-Policy": "default-src 'none'; connect-src 'self'; media-src 'self'; font-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'self'; base-uri 'none'",
};

function byteRange(value, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(value);
  if (!match || !(match[1] || match[2])) return null;
  const first = Number(match[1]);
  const last = Number(match[2]);
  if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last)) return null;
  const start = match[1] ? first : Math.max(0, size - last);
  const end = match[1] && match[2] ? Math.min(size - 1, last) : size - 1;
  return start <= end ? {start, end} : null;
}

async function video(request, filename) {
  const {size} = await stat(filename);
  const range = request.headers.get("range");
  const part = range === null ? {start: 0, end: size - 1} : byteRange(range, size);
  if (!part) return new Response(null, {
    status: 416, headers: {...headers, "Content-Range": "bytes */" + size},
  });
  const {start, end} = part;
  const meta = new Headers(headers);
  meta.set("Content-Type", "video/mp4");
  meta.set("Accept-Ranges", "bytes");
  meta.set("Content-Length", String(end - start + 1));
  if (range) meta.set("Content-Range", "bytes " + start + "-" + end + "/" + size);
  const init = {status: range ? 206 : 200, headers: meta};
  if (request.method === "HEAD") return new Response(null, init);

  // Browsers cancel open-ended ranges whenever the playhead jumps. Close the
  // file on web stream cancellation without throwing an abort into Next.
  const file = await open(/* turbopackIgnore: true */ filename, "r");
  let position = start;
  const close = () => {
    request.signal.removeEventListener("abort", close);
    return file.close();
  };
  // Some hosts signal a disconnect without cancelling the response body.
  request.signal.addEventListener("abort", close, {once: true});
  return new Response(new ReadableStream({
    async pull(controller) {
      try {
        if (request.signal.aborted) {
          await close();
          controller.close();
          return;
        }
        const buffer = new Uint8Array(Math.min(256 * 1024, end - position + 1));
        const {bytesRead} = await file.read(buffer, 0, buffer.length, position);
        if (!bytesRead) throw new Error("Incomplete media");
        position += bytesRead;
        controller.enqueue(buffer.subarray(0, bytesRead));
        if (position > end) {
          await close();
          controller.close();
        }
      } catch (error) {
        await close();
        controller.error(error);
      }
    },
    cancel: close,
  }), init);
}

async function confined(root, value) {
  if (!value || typeof value !== "string" || path.isAbsolute(value) || value.includes(":"))
    throw new Error("Invalid artifact");
  const name = await realpath(/* turbopackIgnore: true */ path.resolve(root, value));
  const relative = path.relative(root, name);
  if (relative.startsWith("..") || path.isAbsolute(relative)) throw new Error("Invalid path");
  return name;
}

async function verified(filename, digest) {
  const raw = await readFile(/* turbopackIgnore: true */ filename);
  if (createHash("sha256").update(raw).digest("hex") !== digest)
    throw new Error("Inference checksum mismatch");
  return JSON.parse(raw);
}

// Cut games have their own catalog. Only explicitly registered games can be
// read, and raw metadata, inputs and filesystem locations stay on the host.
async function cuts(file, release) {
  const manifest = JSON.parse(await readFile(/* turbopackIgnore: true */ file, "utf8"));
  if (manifest?.schemaVersion !== 1 || !Array.isArray(manifest.groups))
    throw new Error("Invalid replay sources");
  const root = await realpath(/* turbopackIgnore: true */ path.dirname(file));
  const seen = new Set([release.id]);
  const entries = new Map();
  const mediaKeys = new Map();
  for (const group of manifest.groups) {
    if (typeof group.id !== "string" || !/^cuts-[a-z0-9-]{1,59}$/.test(group.id) ||
        seen.has(group.id) || typeof group.name !== "string" || !group.name.trim() ||
        !Array.isArray(group.videos)) throw new Error("Invalid cut group");
    seen.add(group.id);
    for (const item of group.videos) {
      const key = group.id + "/" + item.id;
      if (typeof item.id !== "string" || !/^video-[0-9]{2,4}$/.test(item.id) || entries.has(key) ||
          typeof item.name !== "string" || !item.name.trim() ||
          typeof item.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(item.sha256) ||
          typeof item.media !== "string" || !item.media.endsWith(".mp4") ||
          typeof item.inference !== "string" || !item.inference.endsWith(".json"))
        throw new Error("Invalid cut game");
      const src = base + "/" + key;
      // Display IDs repeat across collections. Only pair versions of the same
      // registered media, without exposing its private path in the page.
      if (!mediaKeys.has(item.media)) mediaKeys.set(item.media, mediaKeys.size + 1);
      entries.set(key, {
        item, root,
        preview: {id: item.id, name: item.name, group: group.name, groupId: group.id,
          comparisonKey: mediaKeys.get(item.media), src, dataUrl: src + "/data"},
      });
    }
  }
  // Older exports contain only rally windows. Accept additional samples only
  // for an exact registered version, leaving the original predictions intact.
  const extensions = new Map();
  for (const [key, extra] of Object.entries(manifest.fullTracks ?? {})) {
    const [id, video] = key.split("/");
    const digest = id === release.id && release.videos.includes(video)
      ? release.sha256 : entries.get(key)?.item.sha256;
    if (digest && extra?.sourceSha256 === digest && /^[a-f0-9]{64}$/.test(extra.sha256)
        && typeof extra.file === "string" && extra.file.endsWith(".json"))
      extensions.set(key, extra);
  }
  return {entries, extensions, root};
}

function ledgerGroup(item) {
  // Earlier releases use display names such as "Indoor 01 · Fours".
  const group = item.group || item.sourceGroup || item.name?.match(/^(.+?)\s+\d+(?:\s|$)/)?.[1];
  return typeof group === "string" && group.trim() ? group.trim() : "Library";
}

// Expose only frame numbers and anonymous player letters, never raw roster data.
function replaySides(sides, frames) {
  if (!Array.isArray(sides) || !sides.length) return;
  for (const [i, entry] of sides.entries()) {
    if (!Array.isArray(entry) || entry.length !== 2) return;
    const [frame, near] = entry;
    if (!Number.isSafeInteger(frame) || frame >= frames ||
        (i === 0 ? frame !== 0 : frame <= sides[i - 1][0]) ||
        !Array.isArray(near) || !near.length || new Set(near).size !== near.length ||
        !near.every(p => typeof p === "string" && /^[A-Z]$/.test(p))) return;
  }
  return sides;
}

export async function replayResponse(request, asset, ui, ledgerPath, sourcesPath = process.env.VOLLEYCUT_REPLAY_SOURCES) {
  const missing = () => new Response("Not found", {status: 404, headers});
  if (asset && !/^(?:font|[a-z0-9-]{1,64}\/video-[0-9]{2,4}(?:\/(?:data|tracks))?)$/.test(asset)) return missing();
  try {
    const excluded = new Set((process.env.VOLLEYCUT_REPLAY_EXCLUDE || "").split(",")
      .map(key => key.trim()).filter(Boolean));
    for (const key of excluded) {
      if (!/^video-[0-9]{2,4}$/.test(key)) throw new Error("Invalid replay exclusion");
    }
    if (asset && excluded.has(asset.split("/")[1])) return missing();
    const os = process.platform === "win32" ? "WINDOWS" : "POSIX";
    const file = ledgerPath || process.env.VOLLEYCUT_REPLAY_LEDGER ||
      process.env["VOLLEYCUT_PRIVATE_LEDGER_" + os] || process.env.VOLLEYCUT_PRIVATE_LEDGER;
    if (!file) throw new Error("Missing ledger");
    const ledger = JSON.parse(await readFile(/* turbopackIgnore: true */ file, "utf8"));
    const root = await realpath(/* turbopackIgnore: true */ path.dirname(file));
    const resolve = key => confined(root, ledger.privateValues?.[key]);
    const release = ledger.replay;
    if (release?.schemaVersion !== 1 || typeof release.id !== "string" || !/^[a-z0-9-]{1,64}$/.test(release.id) ||
        !Array.isArray(release.videos) || !release.videos.length ||
        release.videos.some(id => !/^video-[0-9]{2,4}$/.test(id))) throw new Error("Invalid release");
    if (asset === "font") {
      return new Response(await readFile(await resolve(release.font)), {
        headers: {...headers, "Content-Type": "font/woff2"},
      });
    }
    if (asset) {
      const [id, key, data] = asset.split("/");
      if (data === "tracks") {
        if (!sourcesPath) return missing();
        const catalog = await cuts(sourcesPath, release);
        const extra = catalog.extensions.get(id + "/" + key);
        if (!extra) return missing();
        const samples = await verified(await confined(catalog.root, extra.file), extra.sha256);
        // Only sparse, numeric player boxes may leave the private catalog.
        if (!samples || Array.isArray(samples) || typeof samples !== "object" ||
            Object.entries(samples).some(([tick, row]) => !/^\d+$/.test(tick) || !Array.isArray(row) ||
              row.some(box => box !== null && (!Array.isArray(box) || ![4, 5].includes(box.length) ||
                !box.every(Number.isFinite))))) throw new Error("Invalid track samples");
        return Response.json(samples, {headers});
      }
      if (id === release.id) {
        if (data || !release.videos.includes(key)) return missing();
        return await video(request, await resolve(key));
      }
      if (!sourcesPath || !id.startsWith("cuts-")) return missing();
      const catalog = await cuts(sourcesPath, release);
      const entry = catalog.entries.get(id + "/" + key);
      if (!entry) return missing();
      const {item} = entry;
      if (!data) return await video(request, await confined(entry.root, item.media));
      const result = await verified(await confined(entry.root, item.inference), item.sha256);
      const {fps, frames, rallies, chapterTitles, tracks, events, ball, automaticRoster} = result;
      if (result.id !== key || !Number.isFinite(fps) || fps <= 0 || !Number.isSafeInteger(frames) ||
          !Array.isArray(events) || !Array.isArray(rallies) || !rallies.length ||
          rallies.some(pair => !Array.isArray(pair) || pair.length !== 2 ||
            !pair.every(Number.isSafeInteger) || pair[0] < 0 || pair[1] < pair[0] || pair[1] >= frames))
        throw new Error("Invalid cut replay");
      const sides = replaySides(result.sides ?? item.sides, frames);
      const tracksUrl = catalog.extensions.has(id + "/" + key) ? entry.preview.src + "/tracks" : undefined;
      return Response.json({fps, frames, rallies, chapterTitles, tracks, tracksUrl, events, ball, automaticRoster, sides}, {headers});
    }
    const [videos, template, css, court, js] = await Promise.all([
      verified(await resolve(release.inference), release.sha256),
      readFile(path.join(ui, "index.html"), "utf8"),
      readFile(path.join(ui, "viewer.css"), "utf8"),
      readFile(path.join(ui, "court.mjs"), "utf8"),
      readFile(path.join(ui, "viewer.js"), "utf8"),
    ]);
    if (videos.length !== release.videos.length) throw new Error("Incomplete release");
    for (const [i, item] of videos.entries()) {
      if (item.id !== release.videos[i]) throw new Error("Recording mismatch");
      item.src = [base, release.id, item.id].join("/");
      item.model = release.id;
      item.sides = replaySides(item.sides ?? release.sides?.[item.id], item.frames);
      item.group = ledgerGroup(item);
      item.groupId = "ledger-" + item.group;
      delete item.dataUrl;
      delete item.tracksUrl;
      delete item.comparisonKey;
    }
    if (sourcesPath) {
      try {
        const {entries, extensions} = await cuts(sourcesPath, release);
        for (const item of videos) {
          if (extensions.has(release.id + "/" + item.id)) item.tracksUrl = item.src + "/tracks";
        }
        for (const entry of entries.values()) videos.push(entry.preview);
      } catch {
        // A disconnected supplemental share must not take the main library offline.
        console.warn("Cut replays unavailable. Check VOLLEYCUT_REPLAY_SOURCES.");
      }
    }
    // Check the complete signed-off release before filtering the library and
    // every supplemental version. A missing cuts catalog must not undo this.
    const available = videos.filter(item => !excluded.has(item.id));
    if (!available.length) return missing();
    const html = template.replace("{{FONT}}", base + "/font")
      .replace("{{STYLE}}", () => css).replace("{{SCRIPT}}", () => court + "\n" + js)
      .replace("{{VIDEOS}}", () => JSON.stringify(available).replaceAll("<", "\\u003c"));
    return new Response(html, {headers: {...headers, "Content-Type": "text/html; charset=utf-8"}});
  } catch {
    return new Response("Replay unavailable. Check the Lab host's ledger and mounted artifacts.", {status: 503, headers});
  }
}
