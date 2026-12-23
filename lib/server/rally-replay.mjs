import { createHash } from "node:crypto";
import { open, readFile, realpath, stat } from "node:fs/promises";
import path from "node:path";

const base = "/editor-lab/replay";
const headers = {
  "Cache-Control": "private, no-store",
  "Cross-Origin-Resource-Policy": "same-origin",
  "X-Content-Type-Options": "nosniff",
  "Content-Security-Policy": "default-src 'none'; media-src 'self'; font-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'self'; base-uri 'none'",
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

// Only the active, server-configured release is addressable. Neither arbitrary
// ledger keys nor paths from a URL can be passed through to the filesystem.
export async function replayResponse(request, asset, ui, ledgerPath) {
  const missing = () => new Response("Not found", {status: 404, headers});
  if (asset && !/^(?:font|[a-z0-9-]{1,64}\/video-[0-9]{2,4})$/.test(asset)) return missing();
  try {
    const os = process.platform === "win32" ? "WINDOWS" : "POSIX";
    const file = ledgerPath || process.env.VOLLEYCUT_REPLAY_LEDGER ||
      process.env["VOLLEYCUT_PRIVATE_LEDGER_" + os] || process.env.VOLLEYCUT_PRIVATE_LEDGER;
    if (!file) throw new Error("Missing ledger");
    const ledger = JSON.parse(await readFile(/* turbopackIgnore: true */ file, "utf8"));
    const root = await realpath(/* turbopackIgnore: true */ path.dirname(file));
    async function resolve(key) {
      const value = ledger.privateValues?.[key];
      if (!value || typeof value !== "string" || path.isAbsolute(value)) throw new Error("Missing artifact");
      const name = await realpath(/* turbopackIgnore: true */ path.resolve(root, value));
      const relative = path.relative(root, name);
      if (relative.startsWith("..") || path.isAbsolute(relative)) throw new Error("Invalid path");
      return name;
    }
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
      const [id, key] = asset.split("/");
      if (id !== release.id || !release.videos.includes(key)) return missing();
      return await video(request, await resolve(key));
    }
    const [raw, template, css, js] = await Promise.all([
      readFile(/* turbopackIgnore: true */ await resolve(release.inference)),
      readFile(path.join(ui, "index.html"), "utf8"),
      readFile(path.join(ui, "viewer.css"), "utf8"),
      readFile(path.join(ui, "viewer.js"), "utf8"),
    ]);
    if (createHash("sha256").update(raw).digest("hex") !== release.sha256)
      throw new Error("Inference checksum mismatch");
    const videos = JSON.parse(raw);
    if (videos.length !== release.videos.length) throw new Error("Incomplete release");
    for (const [i, item] of videos.entries()) {
      if (item.id !== release.videos[i]) throw new Error("Recording mismatch");
      item.src = [base, release.id, item.id].join("/");
      item.model = release.id;
    }
    const html = template.replace("{{FONT}}", base + "/font")
      .replace("{{STYLE}}", () => css).replace("{{SCRIPT}}", () => js)
      .replace("{{VIDEOS}}", () => JSON.stringify(videos).replaceAll("<", "\\u003c"));
    return new Response(html, {headers: {...headers, "Content-Type": "text/html; charset=utf-8"}});
  } catch {
    return new Response("Replay unavailable. Check the Lab host's ledger and mounted artifacts.", {status: 503, headers});
  }
}
