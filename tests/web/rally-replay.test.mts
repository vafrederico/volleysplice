import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import assert from "node:assert/strict";
import { attackOutcomes, courtSide, eventDisagreements, passOutcomes, passStats, percentage, readRoster, rosterKey, serveOutcomes, serveStats, trackingDifferences } from "../../analysis/contact_viewer/court.mjs";
import { replayResponse } from "../../lib/server/rally-replay.mjs";

test("event comparisons distinguish changed players, changed actions and one-sided contacts", () => {
  const event = (f: number, p: string, a = "pass", number = 1) => ({f, p, a, group: {number}});
  const a = [event(10,"A"), event(20,"B"), event(30,"C"), event(40,"D"), event(50,"E"), event(60,"F")];
  const b = [event(11,"A"), event(23,"C"), event(30,"D","set"), event(44,"E"), event(50,"F","pass",2)];
  assert.deepEqual(eventDisagreements(a,b,30), [
    {frame: 23, a: a[1], b: b[1]},
    {frame: 30, a: a[2], b: b[2]},
    {frame: 40, a: a[3], b: null},
    {frame: 44, a: null, b: b[3]},
    {frame: 50, a: a[4], b: null},
    {frame: 50, a: null, b: b[4]},
    {frame: 60, a: a[5], b: null},
  ]);
  assert.equal(eventDisagreements(a,b,60).length,6);
  assert.deepEqual(eventDisagreements(a,[],30), a.map(e=>({frame:e.f,a:e,b:null})));
  assert.deepEqual(eventDisagreements([],b,30), b.map(e=>({frame:e.f,a:null,b:e})));
});

test("contact matching uses each prediction once and resolves simultaneous blocks by player", () => {
  const block = (f: number, p: string) => ({f, p, a: "block", group: {number: 1}});
  const a = [block(5,"A"), block(5,"B"), block(12,"D"), block(14,"E")];
  const b = [block(5,"B"), block(5,"C"), block(14,"E")];
  assert.deepEqual(eventDisagreements(a,b,30), [
    {frame: 5, a: a[0], b: b[1]},
    {frame: 12, a: a[2], b: null},
  ]);
  assert.deepEqual(eventDisagreements(a,a,30), []);
});

test("player names belong to one video and tracking version, independent of display order", () => {
  const clip = {id: "video-01", groupId: "cuts-original", name: "First", frames: 90, comparisonKey: 1};
  const moved = {...clip, name: "New label", comparisonKey: 3};
  assert.equal(rosterKey(clip), rosterKey(moved));
  assert.notEqual(rosterKey(clip), rosterKey({...clip, groupId: "cuts-other"}));
  assert.notEqual(rosterKey(clip), rosterKey({...clip, id: "video-02"}));
  assert.notEqual(rosterKey(clip), rosterKey({...clip, model: "new"}));
});

test("saved names tolerate invalid storage and only label players in the current roster", () => {
  const players = ["A", "B", "C", "D"];
  assert.equal(readRoster(null, players).size, 0);
  assert.equal(readRoster("broken", players).size, 0);
  const raw = JSON.stringify({A: "  Alice  ", B: " ", C: false, D: "x".repeat(40), E: "Unknown"});
  assert.deepEqual([...readRoster(raw, players)], [["A", "Alice"], ["D", "x".repeat(32)]]);
});

test("comparison groups consecutive differences by player and ignores cuts and gaps", () => {
  const box = (x: number) => [x, 0, x + 4, 20];
  const game = (xs: (number | null)[], reversed = false) => ({
    fps: 30, frames: 30, rallies: [[0, 12], [18, 27]],
    tracks: {
      players: reversed ? ["B", "A"] : ["A", "B"], step: 3,
      samples: xs.map(x => {
        const row = [x === null ? null : box(x), box(40)];
        return reversed ? row.reverse() : row;
      }),
    },
  });
  const a = game([0, 10, 30, 30, 30, 0, 0, null, null, 60]);
  const b = game([0, 10, 10, 10, 10, 90, 10, 10, 10, 10], true);
  assert.deepEqual(trackingDifferences(a, b), [
    {frame: 6, player: "A", kind: "jumpA"},
    {frame: 9, player: "A", kind: "position"},
    {frame: 21, player: "A", kind: "missingA"},
    {frame: 27, player: "A", kind: "position"},
  ]);
  assert.deepEqual(trackingDifferences(b, a).map(d => d.kind), ["jumpB", "position", "missingB", "position"]);
  assert.deepEqual(trackingDifferences(a, a), []);
  for (const replacement of [{fps: 60}, {frames: 29}, {rallies: [[0, 29]]},
    {tracks: {...b.tracks, players: ["A", "C"]}}, {tracks: {...b.tracks, step: 6}}]) {
    assert.throws(() => trackingDifferences(a, {...b, ...replacement}), /Incompatible/);
  }
});
const sides = [[0, ["A", "C"]], [100, ["B", "D"]]];

test("traces follow the setter across court changes, including the switch frame", () => {
  assert.equal(courtSide(sides, "A", 99), "near");
  assert.equal(courtSide(sides, "A", 100), "far");
  assert.equal(courtSide(sides, "D", 100), "near");
  assert.equal(courtSide(undefined, "D", 100), null);
});

test("one point per rally for the final attacker if a teammate serves next", () => {
  const attack = (p: string, f: number) => ({ a: "attack", p, f });
  const serve = (p: string, f: number) => ({ a: "serve", p, f });
  const winner = attack("A", 90);
  const error = attack("C", 160);
  const second = attack("D", 450);
  const groups = [
    { core: [0, 99], events: [attack("C", 30), attack("D", 60), winner] },
    { events: [attack("A", 101)] },
    { core: [110, 199], events: [serve("C", 120), error] },
    { core: [200, 299], events: [serve("B", 200), attack("D", 250)] },
    { core: [300, 399], events: [] },
    { core: [400, 499], events: [serve("D", 400), second] },
    { core: [500, 599], events: [serve("D", 500), attack("B", 550)] },
  ];
  assert.deepEqual([...attackOutcomes(groups, sides)], [[winner, "point"], [error, "error"], [second, "point"]]);
  assert.equal(attackOutcomes(groups, undefined).size, 0);
  assert.equal(percentage(2, 8), "25.0%");
  assert.equal(percentage(1, 3), "33.3%");
  assert.equal(percentage(0, 2), "0.0%");
  assert.equal(percentage(0, 0), "—");
});

test("attack errors require the final touch and an opposing next server, even across a side switch", () => {
  const hit = { a: "attack", p: "A", f: 80 };
  function result(touches: typeof hit[], server = "D") {
    return attackOutcomes([
      { core: [0, 99], events: [hit, ...touches] },
      { core: [110, 199], events: server ? [{ a: "serve", p: server, f: 120 }] : [] },
    ], sides).get(hit);
  }
  assert.equal(result([]), "error");
  assert.equal(result([], "C"), "point");
  assert.equal(result([], ""), undefined);
  assert.equal(result([{ a: "block", p: "B", f: 80 }]), undefined);
  assert.equal(result([{ a: "pass", p: "D", f: 85 }]), undefined);
  assert.equal(result([{ a: "pass", p: "C", f: 85 }]), undefined);
  assert.equal(result([{ a: "pass", p: "D", f: 85 }], "C"), "point");
});

test("serving distinguishes both ace types, errors, and first-return free balls", () => {
  const serve = { a: "serve", p: "A", f: 10 };
  const pass = { a: "pass", p: "B", f: 20 };
  const set = { a: "set", p: "D", f: 30 };
  const attack = { a: "attack", p: "B", f: 40 };
  const free = { a: "freeball", p: "B", f: 40 };
  const home = { a: "pass", p: "C", f: 50 };
  // The teams change ends between the serve and the next rally.
  function outcome(contacts: typeof pass[], next = "C") {
    const groups = [
      { core: [0, 99], events: [serve, ...contacts] },
      { events: [{ ...serve, p: "D", f: 105 }] },
      { core: [110, 199], events: next ? [{ ...serve, p: next, f: 120 }] : [] },
      { core: [200, 299], events: [{ ...serve, f: 210 }] },
    ];
    return serveOutcomes(groups, sides).get(serve);
  }
  assert.equal(outcome([]), "noTouch");
  assert.equal(outcome([], "B"), "error");
  assert.equal(outcome([pass]), "touched");
  assert.equal(outcome([pass, set]), "touched");
  assert.equal(outcome([pass, set, free]), undefined);
  assert.equal(outcome([pass], "B"), undefined);
  assert.equal(outcome([pass, attack]), undefined);
  assert.equal(outcome([pass, home]), undefined);
  assert.equal(outcome([pass, set, free, home], "D"), "freeBall");
  assert.equal(outcome([pass, free, home], ""), "freeBall");
  assert.equal(outcome([pass, attack, home, free, home]), undefined);
  assert.equal(outcome([pass, home, free, home]), undefined);
  assert.equal(outcome([], ""), undefined);
  assert.equal(outcome([serve]), undefined);
});

test("effectiveness counts both types of aces and free balls over all recorded serves", () => {
  const serves = Array.from({ length: 5 }, (_, i) => ({ a: "serve", p: "A", f: i * 100 }));
  const outcomes = new Map([
    [serves[0], "noTouch"], [serves[1], "touched"], [serves[2], "freeBall"], [serves[3], "error"],
  ]);
  const stats = serveStats(serves, outcomes);
  assert.deepEqual(stats.noTouch, [serves[0]]);
  assert.deepEqual(stats.touched, [serves[1]]);
  assert.deepEqual(stats.freeBall, [serves[2]]);
  assert.deepEqual(stats.error, [serves[3]]);
  assert.equal(stats.effectiveness, "60.0%");
  assert.equal(serveStats([serves[1]], outcomes).effectiveness, "100.0%");
  assert.equal(serveStats([], outcomes).effectiveness, "—");
  assert.equal(serveStats(serves.slice(3), outcomes).effectiveness, "0.0%");
  const rally = { core: [0, 99], events: [serves[0]] };
  assert.equal(serveOutcomes([rally], sides).size, 0);
  assert.equal(serveOutcomes([rally, rally], undefined).size, 0);
});

test("opponents keeping a pass in play earns a dig only against an attack", () => {
  const pass = { a: "pass", p: "A", f: 30 };
  const set = { a: "set", p: "C", f: 40 };
  const attack = { ...set, a: "attack" };
  const opponent = { a: "attack", p: "B", f: 10 };
  const serve = { ...opponent, a: "serve" };
  const block = { a: "block", p: "C", f: 20 };
  function result(before: typeof pass[], after: typeof pass[], next = "D") {
    const groups = [
      { core: [0, 99], events: [...before, pass, ...after] },
      { events: [{ ...serve, p: "A", f: 101 }] },
      { core: [110, 199], events: next ? [{ ...serve, p: next, f: 120 }] : [] },
      { core: [200, 299], events: [{ ...serve, f: 210 }] },
    ];
    return passOutcomes(groups, sides).get(pass);
  }
  // Teams switch ends after frame 99. A and C remain teammates.
  assert.equal(result([opponent], [set]), "dig");
  assert.equal(result([opponent, block], [attack], ""), "dig");
  assert.equal(result([serve], [attack]), "receive");
  assert.equal(result([serve], [set], ""), "receive");
  assert.equal(result([opponent], []), "digError");
  assert.equal(result([serve], []), "receiveError");
  assert.equal(result([serve], [{ ...set, a: "freeball" }]), "receiveError");
  const overpass = { ...pass, p: "D", f: 50 };
  const freeBall = { ...set, a: "freeball" };
  assert.equal(result([opponent], [overpass]), "dig");
  assert.equal(result([opponent], [freeBall, overpass]), "dig");
  assert.equal(result([opponent], [{ ...set, p: "B" }, { ...attack, f: 60 }]), "dig");
  assert.equal(result([opponent], [overpass], "C"), "dig");
  assert.equal(result([opponent], [overpass], ""), "dig");
  assert.equal(result([opponent], [{ ...serve, f: 40 }, overpass]), undefined);
  assert.equal(result([opponent], [freeBall]), "digError");
  assert.equal(result([opponent], [set, overpass]), "dig");
  assert.equal(result([serve], [overpass]), "receiveError");
  assert.equal(result([serve], [], "C"), undefined);
  assert.equal(result([opponent], [], ""), undefined);
  assert.equal(result([serve], [{ ...serve, f: 70 }]), undefined);
  assert.equal(result([{ ...opponent, p: "C" }], [set]), undefined);
  assert.equal(result([{ ...opponent, a: "freeball" }], [set]), undefined);
  assert.equal(result([], [set]), undefined);
});

test("each pass is credited once across multiple exchanges and only in labeled rallies", () => {
  const serve = { a: "serve", p: "B", f: 1 };
  const receive = { a: "pass", p: "A", f: 10 };
  const secondPass = { a: "pass", p: "C", f: 20 };
  const attack = { a: "attack", p: "A", f: 30 };
  const dig = { a: "pass", p: "D", f: 40 };
  const set = { a: "set", p: "B", f: 50 };
  const events = [serve, receive, secondPass, attack, dig, set];
  const groups = [{ core: [0, 90], events }];
  assert.deepEqual([...passOutcomes(groups, sides)], [[receive, "receive"], [dig, "dig"]]);
  assert.equal(passOutcomes(groups, undefined).size, 0);
  assert.equal(passOutcomes([{ events }], sides).size, 0);
  assert.equal(passOutcomes([{ core: [0, 15], events: [serve, receive] },
    { core: [20, 90], events: [attack] }], sides).size, 0);
});

test("passing rates use separate classified attempts and pool counts across players", () => {
  const passes = ["A", "A", "B", "A", "B", "B"].map((p, f) => ({ a: "pass", p, f }));
  const outcomes = new Map([
    [passes[0], "dig"], [passes[1], "dig"], [passes[2], "digError"],
    [passes[3], "receiveError"], [passes[4], "receive"],
  ]);
  const all = passStats(passes, outcomes);
  assert.equal(all.digRate, "66.7%");
  assert.equal(all.digErrorRate, "33.3%");
  assert.equal(all.receiveRate, "50.0%");
  assert.equal(all.receiveErrorRate, "50.0%");
  const player = passStats(passes.filter(e => e.p === "A"), outcomes);
  assert.equal(player.digRate, "100.0%");
  assert.equal(player.digErrorRate, "0.0%");
  assert.equal(player.receiveRate, "0.0%");
  assert.equal(player.receiveErrorRate, "100.0%");
  assert.equal(passStats([passes[5]], outcomes).receiveRate, "—");
  assert.equal(passStats([passes[5]], outcomes).receiveErrorRate, "—");
  assert.equal(passStats([], outcomes).digRate, "—");
  assert.equal(passStats([], outcomes).digErrorRate, "—");
});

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
    {id: "video-01", name: "Indoor 01 · Fours", frames: 200},
    {id: "video-02", name: "Indoor 02 · Sixes", group: "Division A"},
    {id: "video-03", name: "Example", sourceGroup: "Pool B"},
  ];
  const json = JSON.stringify(library);
  await writeFile(path.join(root, "library.json"), json);
  await writeFile(path.join(root, "private.mp4"), "private");
  await writeFile(ledger, JSON.stringify({
    privateValues: {data: "library.json", "video-01": "private.mp4"},
    replay: {schemaVersion: 1, id: "release", inference: "data", sha256: sha(json),
      videos: library.map(v => v.id), sides: {"video-01": sides, "video-02": [[0, ["private"]]]}},
  }));
  const result = {id: "video-01", fps: 30, frames: 90, rallies: [[0, 89]], events: [],
    automaticRoster: true, chapterTitles: ["0–0"], src: "file:///secret"};
  const inference = path.join(catalog, "predictions.json");
  await writeFile(inference, JSON.stringify(result));
  await writeFile(path.join(catalog, "movie.mp4"), "abcdef");
  const item = {id: result.id, name: "</script>Game", media: "movie.mp4",
    inference: "predictions.json", sha256: sha(JSON.stringify(result)), sides: [[0, ["B"]]]};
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
  assert.deepEqual(entries[0].sides, sides);
  assert.equal(entries[1].sides, undefined);
  assert.equal(entries[3].sides, undefined);
  assert.deepEqual(entries.map((v: {group: string}) => v.group), ["Indoor", "Division A", "Pool B", "Indoor"]);
  assert.notEqual(entries[0].groupId, entries[3].groupId);
  const clip = "cuts-test/video-01";
  assert.equal(entries[3].name, item.name);
  assert.equal(entries[3].dataUrl, "/editor-lab/replay/" + clip + "/data");
  await save([group, {...group, id: "cuts-variant"},
    {...group, id: "cuts-unrelated", videos: [{...item, media: "other.mp4"}]}]);
  const paired = await (await get()).text();
  const clips = JSON.parse(paired.match(/id="data"[^>]*>(.*?)<\/script>/s)![1]);
  assert.equal(clips[0].comparisonKey, undefined);
  assert.equal(typeof clips[3].comparisonKey, "number");
  assert.equal(clips[3].comparisonKey, clips[4].comparisonKey);
  assert.notEqual(clips[3].comparisonKey, clips[5].comparisonKey);
  assert.doesNotMatch(paired, /movie\.mp4|other\.mp4/);
  await save();
  const stream = await get(clip);
  assert.equal(stream.status, 206);
  assert.equal(await stream.text(), "bcd");
  assert.equal(await (await get("release/video-01")).text(), "riv");
  const response = await get(clip + "/data");
  const data = await response.json();
  assert.deepEqual(data.chapterTitles, result.chapterTitles);
  assert.deepEqual(data.sides, item.sides);
  assert.equal(data.src, undefined);
  assert.equal(data.automaticRoster, true);
  assert.equal(data.tracksUrl, undefined);
  assert.equal((await get(clip + "/tracks")).status, 404);
  const samples = {"0": [[12, 20, 30, 40]]};
  const extra = {file: "extra.json", sha256: sha(JSON.stringify(samples)), sourceSha256: item.sha256};
  const saveTracks = () => writeFile(sources, JSON.stringify({schemaVersion: 1, groups: [group], fullTracks: {
    [clip]: extra, "release/video-01": {...extra, sourceSha256: sha(json)},
    "release/video-09": {...extra, sourceSha256: sha(json)},
  }}));
  await writeFile(path.join(catalog, extra.file), JSON.stringify(samples));
  await saveTracks();
  const extended = await (await get()).text();
  assert.match(extended, /release\/video-01\/tracks/);
  assert.doesNotMatch(extended, /extra\.json/);
  assert.equal((await (await get(clip + "/data")).json()).tracksUrl, "/editor-lab/replay/" + clip + "/tracks");
  assert.deepEqual(await (await get(clip + "/tracks")).json(), samples);
  assert.deepEqual(await (await get("release/video-01/tracks")).json(), samples);
  assert.equal((await get("release/video-09/tracks")).status, 404);
  const previous = process.env.VOLLEYCUT_REPLAY_EXCLUDE;
  try {
    process.env.VOLLEYCUT_REPLAY_EXCLUDE = "video-01, video-03";
    const filtered = await (await get()).text();
    assert.doesNotMatch(filtered, /video-01|video-03/);
    assert.match(filtered, /release\/video-02/);
    for (const asset of ["release/video-01", "release/video-01/tracks", clip, clip + "/data", clip + "/tracks"]) {
      assert.equal((await get(asset)).status, 404);
    }
    process.env.VOLLEYCUT_REPLAY_EXCLUDE = "bad-index";
    assert.equal((await get()).status, 503);
  } finally {
    if (previous === undefined) delete process.env.VOLLEYCUT_REPLAY_EXCLUDE;
    else process.env.VOLLEYCUT_REPLAY_EXCLUDE = previous;
  }
  extra.sourceSha256 = sha("old version");
  await saveTracks();
  assert.equal((await get(clip + "/tracks")).status, 404);
  await writeFile(path.join(catalog, extra.file), "{}");
  assert.equal((await get("release/video-01/tracks")).status, 503);
  const invalid = JSON.stringify({metadata: "unrelated"});
  await writeFile(path.join(catalog, extra.file), invalid);
  extra.sha256 = sha(invalid);
  await saveTracks();
  assert.equal((await get("release/video-01/tracks")).status, 503);
  await save();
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
