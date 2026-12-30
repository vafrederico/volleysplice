import assert from "node:assert/strict";
import test from "node:test";
import { createTestServer } from "./ui-test-server.mjs";
import { boxesAt, automaticRoster, applyReview, modelData, missingBallTicks } from "../src/lib/on-device/replay.ts";
import { ballPeaks } from "../src/lib/on-device/replay-ball.ts";
import { decodeBatch } from "../src/lib/on-device/replay-pose.ts";

const server = await createTestServer();
const { reviewedPlan, summarize, playerName } = await server.ssrLoadModule("/src/designs/taste/replay-model.ts");
await server.close();

function review() {
  const ordered = [1, 5, 9, 13].map((start, i) => ({ start, end: start + 3, id: "r" + i }));
  return {
    gameStart: 0, gameEnd: 18,
    reviewQueue: { items: [], ordered },
    provenance: [
      { kind: "padding", start: 0, end: 1, cutIds: ["r0"] },
      ...ordered.filter((_, i) => i !== 1).map(({ id, start, end }, i) => ({
        kind: i ? "inferred-core" : "manual", start, end, cutIds: [id],
      })),
    ],
    activeScoreTracking: {
      serveMarkers: ordered.map(({ id, start }, i) => ({
        id: "s" + i, timestamp: start, rallyId: id, side: i === 2 ? "far" : "near", ignorePreviousPoint: false,
      })),
      sideSwitchMarkers: [{ id: "change", timestamp: 9 }],
    },
  };
}

test("review queue, orphan reviews, removed rallies, manual cores and ignored gaps", () => {
  const state = review();
  state.reviewQueue.items.push({ kind: "cleanup" });
  assert.equal(reviewedPlan(state), null);
  state.reviewQueue.items = [];
  state.activeScoreTracking.serveMarkers.push({ id: "orphan", timestamp: 17, side: "review" });
  assert.equal(reviewedPlan(state), null);
  state.activeScoreTracking.serveMarkers.pop();
  state.provenance[2].end = 10;
  const plan = reviewedPlan(state);
  assert.deepEqual(plan.rallies.map(r => [r.id,r.start,r.end]), [["r0",1,4], ["r2",9,10], ["r3",13,16]]);
  assert.deepEqual(plan.switches, [9]);
  const ticks = missingBallTicks(plan, new Map());
  assert.equal(ticks.length, 180); // Whole-game context for the temporal decoder.
  assert.equal(plan.rallies[1].serves[0].countsPrevious, true);
  const cached = new Map(ticks.map(t => [t, new Float32Array(36)]));
  assert.deepEqual(missingBallTicks(plan, cached), []);
  cached.delete(96);
  assert.deepEqual(missingBallTicks(plan, cached), [95,96,97]);
});

function people() {
  const result = [];
  for (let tick = 0; tick < 36; tick++) {
    for (let i = 0; i < 4; i++) {
      const near = (i < 2) !== (tick >= 18);
      const left = i % 2 ? 600 : 250;
      result.push({ time: tick/2, top: near ? 280 : 135, bottom: near ? 460 : 230,
        left, right: left + 60, confidence: .95, descriptor: Float32Array.from([0,1,2,3], j => Number(i === j)) });
    }
  }
  return result;
}

function fixture(plan, peaks = new Map(), events = []) {
  const roster = automaticRoster(people(), plan, 30);
  const tracks = new Float32Array(180 * 4 * 5);
  for (let tick = 0; tick < 180; tick++) tracks.set([250,280,310,460,.95], tick * 20);
  return applyReview(plan, modelData(roster, 30, 0, peaks, { events, tracks }));
}

test("reuses the contact stream across review edits without leaking removed contacts or inferred serves", () => {
  const plan = reviewedPlan(review());
  const game = fixture(plan, new Map(), [[32,"A","serve"], [70,"B","set"], [120,"C","attack"],
    [150,"B","pass"], [271,"D","serve"], [290,"C","block"], [290,"A","attack"]]);
  assert.deepEqual(game.groups[0].events.map(e => [e.f,e.p,e.a]), [[1,"A","serve"], [70/30,"B","set"]]);
  assert.deepEqual(game.groups[1].events.map(e => e.p), ["?1","C","A"]);
  assert.equal(game.frames.has(50), false);
  assert.equal(game.groups[1].events[1].side, "near");
  plan.rallies[0].serves = [];
  assert.deepEqual(fixture(plan, new Map(), [[31,"B","serve"]]).groups[0].events, []);
});

test("a retimed serve can identify a reviewed server without extending the rally", () => {
  const plan = reviewedPlan(review());
  const game = fixture(plan, new Map(), [[26,"B","serve"], [27,"A","pass"], [31,"D","serve"]]);
  assert.deepEqual(game.groups[0].events, [{ f: 1, side: "near", p: "B", a: "serve", rally: "r0" }]);
  assert.equal(game.groups[0].start, 1);
  assert.equal(game.frames.has(9), false);
});

test("low-confidence spectators do not promote a four-player team to sixes", () => {
  const plan = reviewedPlan(review());
  const lineup = people().slice(0, 4);
  const crowd = Array.from({ length: 11 }, (_, i) => ({ ...lineup[i % 4],
    left: 80*i, right: 80*i+50, confidence: i < 8 ? .91 : .65 }));
  assert.equal(automaticRoster(crowd, plan, 30).players.length, 8);
  assert.equal(automaticRoster(crowd, plan, 30, 6).players.length, 12);
  assert.equal(automaticRoster(crowd.map(p => ({ ...p, confidence: .93 })), plan, 30).players.length, 12);
});

test("reviewed serve and switch control team identity even without server identification", () => {
  const state = review();
  const plan = reviewedPlan(state);
  const game = fixture(plan);
  assert.equal(boxesAt(game.frames, 1.1).find(b => b.p === "A").side, "near");
  assert.equal(boxesAt(game.frames, 9).find(b => b.p === "A").side, "far");
  assert.equal(playerName({ A: "Ari" }, "A"), "Ari");
  assert.equal(playerName({ A: " " }, "A"), "A");
  assert.equal(playerName({}, game.groups[1].events[0].p), "Unknown");
  const attack = { f: 3, p: "A", a: "attack" };
  game.groups[0].events.push(attack);
  assert.equal(summarize(game).kills.get(attack), "point");
  state.activeScoreTracking.serveMarkers[2].side = "near";
  const corrected = fixture(reviewedPlan(state));
  corrected.groups[0].events.push(attack);
  assert.equal(summarize(corrected).kills.get(attack), "error");
});

test("redo stays seekable but its actions do not contribute to any statistic", () => {
  const state = review();
  state.activeScoreTracking.serveMarkers[2].ignorePreviousPoint = true;
  const game = fixture(reviewedPlan(state));
  game.groups[0].events.push({ f: 2, p: "A", a: "set" }, { f: 3, p: "B", a: "attack" });
  const summary = summarize(game);
  assert.equal(summary.events.length, 5);
  assert.equal(summary.statEvents.length, 2);
  assert.equal(summary.sets.length, 1);
  assert.equal(summary.statSets.length, 0);
  assert.equal(summary.kills.size, 0);
});

test("score resets break point attribution and set boundaries reset court assignment", () => {
  const state = review();
  state.activeScoreTracking.scoreChanges = [{ kind: "set", timestamp: 9, nearTeam: 1, team1Score: 0, team2Score: 0 }];
  const plan = reviewedPlan(state);
  assert.deepEqual(plan.switches, []);
  assert.equal(plan.rallies[1].serves[0].countsPrevious, false);
  const game = fixture(plan);
  assert.equal(summarize(game).serving.has(game.groups[0].events[0]), false);
  state.activeScoreTracking.serveMarkers.splice(2,1);
  assert.equal(reviewedPlan(state).rallies[1].serves.length, 0);
});

test("ball path bridges brief gaps, preserves long gaps and never crosses a rally boundary", () => {
  const plan = reviewedPlan(review());
  const peaks = new Map();
  for (const tick of [10,11,13,14,21,22]) {
    const row = new Float32Array(36);
    row.set([280,270,.95]);
    peaks.set(tick,row);
  }
  const game = fixture(plan, peaks, [[30, "A", "serve"]]);
  assert.equal(game.groups[0].ball[2].filled, true);
  assert.equal(game.groups[0].ball[7], null);
  assert.equal(game.groups[0].events[0].p, "A");
  assert.equal(game.groups[1].ball[0], null);
});

test("ball heatmaps use pixel centers, 5x5 suppression and stable tied scores per frame", () => {
  const area = 128 * 72;
  const logits = new Float32Array(2 * area).fill(-10);
  logits[0] = logits[3] = logits[2*area-1] = 0;
  logits[2*128+2] = -1;
  const peaks = ballPeaks(logits, 2);
  assert.deepEqual([...peaks.slice(0,6)], [3.75,3.75,.5,26.25,3.75,.5]);
  assert.ok(peaks[8] < .001);
  assert.deepEqual([...peaks.slice(36,39)], [956.25,536.25,.5]);
  logits[3] = NaN;
  assert.throws(() => ballPeaks(logits, 2), /Nonfinite/);
  assert.throws(() => ballPeaks(logits, 1), /heatmap/);
});

test("compact pose output restores tie order, suppresses duplicates and isolates batch rows", () => {
  const stride = 1 + 12600/2 + 3*29;
  const wide = new Uint32Array(2*stride);
  const center = new Uint32Array(2*(1+8820/2));
  const scores = new Uint16Array(wide.buffer,4,12600);
  wide[0] = 3;
  for (const [i,id] of [2,1,0].entries()) {
    const start = 1 + 12600/2 + i*29;
    scores[id] = 0x3800;
    wide[start] = id;
    // FP16 x = 256 or 512, y = 256, width = 64, height = 128, score = .5
    new Uint16Array(wide.buffer,(start+1)*4,56).set([id === 2 ? 0x6000 : 0x5c00,0x5c00,0x5400,0x5800,0x3800]);
  }
  const rows = decodeBatch(wide, center, 2, values => {
    assert.deepEqual([...values.slice(0,3)], [.5,.5,.5]);
    return Uint32Array.of(0,1,2);
  });
  assert.deepEqual([...rows.slice(0,5)], [168,324,216,420,.5]);
  assert.equal(rows[56],360);
  assert.ok(rows.slice(112).every(x => x === 0));
});
