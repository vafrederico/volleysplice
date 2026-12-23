// Read-only Lab entry point for a host that only needs the replay routes.
import { createServer } from "node:http";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";
import { replayResponse } from "../lib/server/rally-replay.mjs";

const ui = fileURLToPath(new URL("../analysis/contact_viewer/", import.meta.url));
const [ledger, host = "127.0.0.1", port = "8766"] = process.argv.slice(2);
if (!ledger) throw new Error("Usage: node scripts/serve-rally-replay.mjs LEDGER [HOST] [PORT]");
const base = "/editor-lab/replay";
const server = createServer(async (req, res) => {
  if (!["GET", "HEAD"].includes(req.method)) return res.writeHead(405).end();
  if (req.url === "/") return res.writeHead(302, {Location: base}).end();
  if (req.url !== base && !req.url.startsWith(base + "/")) return res.writeHead(404).end();
  const abort = new AbortController();
  res.once("close", () => abort.abort());
  try {
    const request = new Request("http://localhost" + req.url, {
      headers: req.headers, method: req.method, signal: abort.signal,
    });
    const reply = await replayResponse(request, req.url.slice(base.length + 1), ui, ledger);
    res.writeHead(reply.status, Object.fromEntries(reply.headers));
    if (reply.body && req.method !== "HEAD") await pipeline(Readable.fromWeb(reply.body), res);
    else res.end();
  } catch {
    if (!res.headersSent) res.writeHead(503).end();
    else res.destroy();
  }
});
server.listen(Number(port), host, () => console.log("Rally replay listening at http://" + host + ":" + port + base));
