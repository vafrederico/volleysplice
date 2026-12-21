import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import assert from "node:assert/strict";
import { replayResponse } from "../../lib/server/rally-replay.mjs";

test("Lab serves only registered replay streams and verifies inference integrity", async t => {
  const root = await mkdtemp(path.join(tmpdir(), "replay-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const ledger = path.join(root, "ledger.json");
  const json = JSON.stringify([{ id: "video-01", name: "Example", src: "file:///never-expose" }]);
  const config = {
    privateValues: { "video-01": "sample.mp4", data: "data.json", hidden: "unlisted" },
    replay: {
      schemaVersion: 1, id: "trial", videos: ["video-01"], inference: "data",
      sha256: createHash("sha256").update(json).digest("hex"),
    },
  };
  await writeFile(ledger, JSON.stringify(config));
  await writeFile(path.join(root, "data.json"), json);
  await writeFile(path.join(root, "sample.mp4"), "0123456789");
  const ui = path.resolve("analysis/contact_viewer");
  const get = (asset: string, range?: string, method = "GET") =>
    replayResponse(new Request("http://localhost", {method, headers: range ? {range} : {}}), asset, ui, ledger);
  const page = await get("");
  const html = await page.text();
  assert.equal(page.status, 200);
  assert.ok(html.includes("/editor-lab/replay/trial/video-01"));
  assert.ok(!html.includes(root) && !html.includes("never-expose") && !html.includes("sample.mp4"));
  const clip = "trial/video-01";
  const head = await get(clip, undefined, "HEAD");
  assert.equal(head.headers.get("content-length"), "10");
  assert.equal(head.body, null);
  const part = await get(clip, "bytes=2-6");
  assert.equal(part.status, 206);
  assert.equal(part.headers.get("content-range"), "bytes 2-6/10");
  assert.equal(await part.text(), "23456");
  assert.equal(await (await get(clip, "bytes=-3")).text(), "789");
  assert.equal(await (await get(clip, "bytes=9-")).text(), "9");
  for (const range of ["bytes=-0", "bytes=10-", "bytes=2-1", "bytes=0-1,3-4"]) {
    assert.equal((await get(clip, range)).status, 416);
  }
  for (const asset of ["other/video-01", "trial/video-02", "trial/hidden", "../data.json"]) {
    assert.equal((await get(asset)).status, 404);
  }
  await writeFile(path.join(root, "data.json"), "[]");
  assert.equal((await get("")).status, 503);
  config.privateValues["video-01"] = "../missing.mp4";
  await writeFile(ledger, JSON.stringify(config));
  assert.equal((await get(clip)).status, 503);
});
