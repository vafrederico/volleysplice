import assert from "node:assert/strict";
import test from "node:test";
import { createTestServer } from "./ui-test-server.mjs";
import { applyReview, boxesAt, playersAt, withPlayerOverrides } from "../src/lib/on-device/replay.ts";
import { replayProfile } from "../src/lib/on-device/replay-profile.ts";

// Keep planning, clock selection, cache slicing, roster mapping and review real.
const server = await createTestServer({ plugins: [{
  name: "record-tracking-calls", enforce: "pre",
  load(id) {
    if (id.endsWith("/on-device/media.ts")) return `
      export const openLocalMedia = (file, options) => file.open(options);
    `;
    if (id.endsWith("/replay-inference.ts")) return `
      export const predict = (media, ...args) => media.predict(...args);
    `;
  },
}] });
const { processReplay, trackMatches } = await server.ssrLoadModule("/src/lib/on-device/replay-processing.ts");
const { contactFrame } = await server.ssrLoadModule("/src/lib/on-device/replay-core/finish.ts");
const { reviewedPlan, summarize } =
  await server.ssrLoadModule("/src/designs/taste/replay-model.ts");
await server.close();

function fixture() {
  const parts = [60, 30, 25].map((averagePacketRate, i) => ({
    start: i * 10, info: { duration: 10 },
    videoTrack: { computePacketStats: async () => ({ averagePacketRate }), getFirstTimestamp: async () => 0 },
  }));
  const ordered = [1, 11, 21].map((start, i) => ({ start, end: start + 7, id: "r" + i }));
  const state = {
    gameStart: 0, gameEnd: 30, reviewQueue: { items: [], ordered },
    recordings: [undefined, "set", "match"].map(startMode => ({ durationMs: 10000, startMode })),
    provenance: ordered.map(c => ({ ...c, cutIds: [c.id], kind: "manual" })),
    activeScoreTracking: {
      scoreChanges: [
        { id: "recording-10000", timestamp: 11, kind: "set", nearTeam: 2, winner: 0 },
        { id: "recording-20000", timestamp: 21, kind: "match", nearTeam: 1 },
      ],
      sideSwitchMarkers: [{ timestamp: 26 }],
      serveMarkers: ordered.map(c => ({ timestamp: c.start, rallyId: c.id, id: "s" + c.id, side: "near" })),
    },
  };
  const calls = [];
  const media = { parts, info: { duration: 30 }, videoTrack: parts[0].videoTrack,
    predict(grid, config, peaks, signal, report) {
      calls.push({ grid, config, cached: [...peaks.keys()] });
      report("models");
      const { count, fps, teamSize, switches } = config;
      const size = teamSize ?? (grid.start === 0 ? 2 : 4);
      const players = Array.from("ABCDEFGHIJKL").slice(0, size * 2);
      const sides = [[0, players.slice(0, size)], ...switches.map(t => [t, players.slice(size)])];
      const tracks = new Float32Array(Math.ceil(count * 10 / fps) * players.length * 5);
      for (let t = 0; t < tracks.length; t += 5) tracks.set([grid.start + 1, 1, 2, 3, 1], t);
      peaks.set(Math.round(grid.start * 10) + 2, Float32Array.of(1));
      return { roster: { players, sides, anchors: [] }, tracks, events: [[2 * fps, "A", "pass"]] };
    } };
  return { state, calls, media };
}

test("Match Insights opts into the shared audio reader and releases it after all matches", async () => {
  const { state, calls, media } = fixture();
  const { signal } = new AbortController();
  let disposed = false;
  const file = { open(options) {
    assert.equal(options.analyzeAudio, true);
    assert.equal(options.signal, signal);
    return { ...media, input: { dispose() { disposed = true; } } };
  } };
  await processReplay(file, undefined, reviewedPlan(state), signal, () => {});
  assert.equal(calls.length, 2);
  assert.equal(disposed, true);
});

test("sets reuse tracking, matches start fresh at the file cut and keep separate cache context", async () => {
  const { state, calls, media } = fixture();
  const plan = reviewedPlan(state);
  const cache = new Map([1, 198, 199, 200, 201].map(k => [k, Float32Array.of(k)]));
  const progress = [];
  const data = await trackMatches(media, plan, cache, new AbortController().signal,
    (_, __, ___, part) => progress.push(part), replayProfile());
  assert.deepEqual(calls.map(c => [c.grid.start, c.grid.end, c.config.fps, c.config.switches, c.cached]),
    [[0, 20, 60, [660], [1, 198]], [20, 30, 30, [180], [201]]]);
  assert.deepEqual(calls.map(c => c.config.sources.map(s => s.fps)), [[60, 30], [25]]);
  assert.deepEqual(calls.map(c => c.config.rallies), [[[60, 480], [660, 1080]], [[30, 240]]]);
  assert.deepEqual(progress.map(p => [p.index, p.total, p.duration]), [[1, 2, 20], [2, 2, 10]]);
  assert.deepEqual([...data.peaks.keys()], [1, 198, 2, 201, 202]);
  assert.equal(cache.has(2), false);
  const game = summarize(applyReview(plan, structuredClone(data)));
  assert.equal(playersAt(game, 5).length, 4);
  assert.equal(playersAt(game, 20).length, 8);
  assert.equal(boxesAt(game, 1, "play")[0].p, "M1-A");
  assert.equal(boxesAt(game, 12, "play")[0].side, "far");
  assert.equal(boxesAt(game, 20, "always")[0].left, 21);
  assert.equal(boxesAt(game, 22, "play")[0].p, "M2-A");
  assert.equal(boxesAt(game, 27, "play")[0].side, "far");
  const action = game.groups[2].events.at(-1);
  assert.equal(action.f, 22);
  const corrected = p => withPlayerOverrides(game, { [action.id]: p }).groups[2].events.at(-1).p;
  assert.equal(corrected("M1-A"), "M2-A");
  assert.equal(corrected("M2-B"), "M2-B");
  assert.deepEqual(game.statEvents.filter(e => e.a === "pass").map(e => e.p), ["M1-A", "M2-A"]);
  assert.equal(game.serving.has(game.groups[1].events[0]), false);
});

test("manual match reset without a side change splits tracking and accepts separate lineup sizes", async () => {
  const { state, calls, media } = fixture();
  state.activeScoreTracking.scoreChanges = [{ kind: "match", id: "manual", timestamp: 15, nearTeam: 1 }];
  const plan = reviewedPlan(state);
  const data = await trackMatches(media, plan, new Map(), new AbortController().signal,
    () => {}, replayProfile(), { 1: 3, 2: 2 });
  assert.deepEqual(data.matches.map(m => [m.start, m.end, m.players.length]), [[0, 15, 6], [15, 30, 4]]);
  assert.deepEqual(calls.map(c => c.config.sources.map(s => s.fps)), [[60, 30], [30, 25]]);
  assert.deepEqual(calls.map(c => c.config.switches), [[], [330]]);
  assert.deepEqual(calls.map(c => c.config.rallies), [[[60, 480], [660, 900]], [[0, 90], [180, 390]]]);
  assert.equal(applyReview(plan, data).groups.length, 4);
});

test("a continuation retains one roster and quantizes contacts to each source's own frame cadence", async () => {
  const { state, media, calls } = fixture();
  state.activeScoreTracking.scoreChanges = [];
  const data = await trackMatches(media, reviewedPlan(state), new Map(), new AbortController().signal,
    () => {}, replayProfile());
  assert.equal(calls.length, 1);
  assert.equal(data.players[0], "A");
  const grid = { step: 6, sources: data.inference.sources };
  assert.equal(contactFrame(grid, 60, 1.3), 61);
  assert.ok(Math.abs(contactFrame(grid, 660, 1.3) - 662) < 1e-8);
  assert.ok(Math.abs(contactFrame(grid, 1260, 1.3) - 1262.4) < 1e-8);
  assert.equal(contactFrame(grid, 600, -2), 600);
  const shifted = { step: 6, sources: [{ start: 0.03, end: 1, first: 0.03, fps: 30000 / 1001 }] };
  assert.ok(Math.abs(contactFrame(shifted, 6, 0) / 60 - (0.03 + 2 * 1001 / 30000)) < 1e-8);
});

test("cancelling a multi-match run does not start another worker or publish partial detections", async () => {
  const { state, media, calls } = fixture();
  const controller = new AbortController(), cache = new Map();
  await assert.rejects(trackMatches(media, reviewedPlan(state), cache, controller.signal,
    () => controller.abort(), replayProfile()), { name: "AbortError" });
  assert.equal(calls.length, 1);
  assert.equal(cache.size, 0);
});
