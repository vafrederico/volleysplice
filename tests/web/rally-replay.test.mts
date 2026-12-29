import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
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
    replayResponse(new Request("http://localhost", {method, headers: range ? {range} : {}}), asset, ui, ledger, "");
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

test("Cut games use a separate, confined catalog with on-demand checked predictions", async t => {
  const root = await mkdtemp(path.join(tmpdir(), "replay-catalog-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const catalog = path.join(root, "games");
  await mkdir(catalog);
  const ledger = path.join(root, "ledger.json"), sources = path.join(catalog, "sources.json");
  const sha = (json: string) => createHash("sha256").update(json).digest("hex");
  const library = [
    {id: "video-01", name: "Indoor 01 · Fours"},
    {id: "video-02", name: "Indoor 02 · Sixes", group: "Division A"},
    {id: "video-03", name: "Example", sourceGroup: "Pool B"},
  ];
  const json = JSON.stringify(library);
  await writeFile(path.join(root, "library.json"), json);
  await writeFile(path.join(root, "private.mp4"), "private");
  await writeFile(ledger, JSON.stringify({
    privateValues: {data: "library.json", "video-01": "private.mp4"},
    replay: {schemaVersion: 1, id: "release", inference: "data", sha256: sha(json),
      videos: library.map(v => v.id)},
  }));
  const result = {id: "video-01", fps: 30, frames: 90, rallies: [[0, 89]], events: [],
    automaticRoster: true, chapterTitles: ["0–0"], src: "file:///secret"};
  const inference = path.join(catalog, "predictions.json");
  await writeFile(inference, JSON.stringify(result));
  await writeFile(path.join(catalog, "movie.mp4"), "abcdef");
  const item = {id: result.id, name: "</script>Game", media: "movie.mp4",
    inference: "predictions.json", sha256: sha(JSON.stringify(result))};
  const group = {id: "cuts-test", name: "Indoor", videos: [item]};
  const save = (groups = [group]) => writeFile(sources, JSON.stringify({schemaVersion: 1, groups}));
  await save();
  const get = (asset = "") => replayResponse(new Request("http://localhost", {
    headers: {range: "bytes=1-3"},
  }), asset, path.resolve("analysis/contact_viewer"), ledger, sources);
  const html = await (await get()).text();
  assert.match(html, /id="videoGroup"/);
  assert.doesNotMatch(html, /movie\.mp4|predictions\.json|<\/script>Game|file:\/\/\/secret|0–0/);
  const entries = JSON.parse(html.match(/id="data"[^>]*>(.*?)<\/script>/s)![1]);
  assert.deepEqual(entries.map((v: {group: string}) => v.group), ["Indoor", "Division A", "Pool B", "Indoor"]);
  assert.notEqual(entries[0].groupId, entries[3].groupId);
  const clip = "cuts-test/video-01";
  assert.equal(entries[3].name, item.name);
  assert.equal(entries[3].dataUrl, "/editor-lab/replay/" + clip + "/data");
  const stream = await get(clip);
  assert.equal(stream.status, 206);
  assert.equal(await stream.text(), "bcd");
  assert.equal(await (await get("release/video-01")).text(), "riv");
  const response = await get(clip + "/data");
  const data = await response.json();
  assert.deepEqual(data.chapterTitles, result.chapterTitles);
  assert.equal(data.src, undefined);
  assert.equal(data.automaticRoster, true);
  for (const asset of ["cuts-test/video-02", clip + "/metadata", "release/video-01/data", "cuts-unknown/video-01/data"]) {
    assert.equal((await get(asset)).status, 404);
  }
  await writeFile(inference, "{}");
  assert.equal((await get(clip + "/data")).status, 503);
  const wrong = JSON.stringify({...result, id: "video-02"});
  await writeFile(inference, wrong);
  item.sha256 = sha(wrong);
  item.media = "../private.mp4";
  await save();
  assert.equal((await get(clip)).status, 503);
  assert.equal((await get(clip + "/data")).status, 503);
  await save([group, group]);
  assert.equal((await get(clip)).status, 503);
  assert.doesNotMatch(await (await get()).text(), /cuts-test\/video-01/);
  await rm(sources);
  assert.equal((await get()).status, 200);
  assert.equal((await get("release/video-01")).status, 206);
});
