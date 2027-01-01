import assert from "node:assert/strict";
import test from "node:test";
import { createTestServer } from "./ui-test-server.mjs";
import { boxesAt, applyReview, modelData, missingBallTicks, reviewActions, withPlayerOverrides } from "../src/lib/on-device/replay.ts";
import { ballPeaks } from "../src/lib/on-device/replay-ball.ts";
import { decodeBatch } from "../src/lib/on-device/replay-pose.ts";
import { placeMarkers } from "../src/designs/taste/replay-markers.ts";
import { gunzipSync } from "node:zlib";
import { compareReplay } from "./replay-parity.mjs";

test("rally labels follow teams through switches and stay apart even on a narrow rail", () => {
  const roster = ["A", "B", "?1"];
  const lineup = ["A", "B", "A", "C", "D", "?2", "B", "A", "?1", "C", "D", "C", "A", "B", "C"];
  const markers = [0, .05, .07, .12, .25, .26, .27, .28, .3, .49, .5, .75, .97, .99, 1]
    .map((ratio, i) => ({
      ratio, player: i % 3 === 0 ? "Long player name" : lineup[i], action: i % 2 ? "Pass" : "Attack",
      event: { p: lineup[i], side: roster.includes(lineup[i]) === (ratio < .5) ? "near" : "far" },
    }));
  for (const width of [190, 300, 780]) {
    const { placements, depth } = placeMarkers(markers, width, roster);
    assert.ok(depth > 1);
    const edges = new Map();
    placements.forEach(({ above, lane, size, offset }, i) => {
      assert.equal(above, ["C", "D", "?2"].includes(lineup[i]));
      const stem = markers[i].ratio * width;
      const left = stem + offset;
      const right = left + size;
      assert.ok(left >= 0 && right <= width && left <= stem && right >= stem);
      const key = above + "/" + lane;
      if (edges.has(key)) assert.ok(left >= edges.get(key) + 4);
      edges.set(key, right);
    });
  }
});

const server = await createTestServer();
const { attackStats, reviewedPlan, summarize, playerName, statisticsScopes, scopedStatistics } =
  await server.ssrLoadModule("/src/designs/taste/replay-model.ts");
const { comparisonFile } = await server.ssrLoadModule("/src/designs/taste/replay-export.ts");
const { replayFrameRange } = await server.ssrLoadModule("/src/lib/on-device/replay-processing.ts");
await server.close();

test("audio padding cannot add a tracking tick past the last video picture", async () => {
  const media = {
    info: { duration: 10.12 },
    videoTrack: { computePacketStats: async () => ({ averagePacketRate: 30 }), computeDuration: async () => 302 / 30 },
  };
  const window = { start: 0, end: media.info.duration };
  const { fps, count, origin } = await replayFrameRange(media, window);
  assert.deepEqual({ fps, count, origin }, { fps: 30, count: 302, origin: 0 });
  assert.equal(missingBallTicks({ start: origin, end: origin + count / fps }, new Map()).at(-1), 100);
  assert.equal(window.end, media.info.duration);
  assert.deepEqual(await replayFrameRange(media, { start: 1.02, end: 8.1 }), { origin: 1.1, count: 210, fps: 30 });
});

test("tracking covers all joined recordings even when the first video track is shorter", async () => {
  const parts = [30, 59.94].map((averagePacketRate, i) => ({
    start: i * 4, info: { duration: 4 + i },
    videoTrack: { computePacketStats: async () => ({ averagePacketRate }), getFirstTimestamp: async () => 0 },
  }));
  const media = { parts, info: { duration: 9 }, videoTrack: parts[0].videoTrack };
  assert.deepEqual(await replayFrameRange(media, { start: 0, end: 9 }), { origin: 0, count: 540, fps: 60,
    sources: [{ start: 0, end: 4, first: 0, fps: 30 }, { start: 4, end: 9, first: 4, fps: 59.94 }] });
  assert.equal((await replayFrameRange(media, { start: 0, end: 4 })).fps, 30);
  assert.equal((await replayFrameRange(media, { start: 5, end: 9 })).sources[0].first, -1);
});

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

function exampleRoster(plan) {
  return { players: ["A","B","C","D"], sides: [[0,["A","B"]],
    ...plan.switches.map(t => [Math.round((t - plan.start) * 30),["C","D"]])], anchors: [[0,"A",[250,280,310,460]]] };
}

function fixture(plan, peaks = new Map(), events = []) {
  const roster = exampleRoster(plan);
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
  assert.deepEqual(boxesAt(game, 5, "play"), []);
  assert.equal(game.groups[1].events[1].side, "near");
  plan.rallies[0].serves = [];
  assert.deepEqual(fixture(plan, new Map(), [[31,"B","serve"]]).groups[0].events, []);
});

test("a retimed serve can identify a reviewed server without extending the rally", () => {
  const plan = reviewedPlan(review());
  const game = fixture(plan, new Map(), [[26,"B","serve"], [27,"A","pass"], [31,"D","serve"]]);
  assert.deepEqual(game.groups[0].events, [{ id: "serve:s0", predictionIndex: 0,
    f: 1, side: "near", p: "B", a: "serve", rally: "r0" }]);
  assert.equal(game.groups[0].start, 1);
  assert.deepEqual(boxesAt(game, .9, "play"), []);
});

test("player boxes can follow the full game, kept play or the corrected contact alone", () => {
  const game = fixture(reviewedPlan(review()), new Map(), [[60,"A","pass"]]);
  for (let tick = 0; tick < 180; tick++) game.tracks.set([420,200,500,390,.95], tick * 20 + 5);
  const visible = (time, mode, replay = game) => boxesAt(replay, time, mode).map(box => box.p);
  for (const time of [.9, 4, 5, 8.5]) {
    assert.deepEqual(visible(time, "always"), ["A","B"]);
    assert.deepEqual(visible(time, "play"), []);
    assert.deepEqual(visible(time, "contact"), []);
  }
  assert.deepEqual(visible(2, "play"), ["A","B"]);
  assert.deepEqual(visible(2.3, "contact"), ["A"]);
  assert.deepEqual(visible(2.4, "contact"), []);
  const pass = game.groups[0].events.find(e => e.a === "pass");
  assert.deepEqual(visible(2, "contact", withPlayerOverrides(game, { [pass.id]: "B" })), ["B"]);
  assert.deepEqual(visible(2, "contact", reviewActions(game, { [pass.id]: "none" }).game), []);
  assert.deepEqual(visible(19, "always"), []);
  game.tracks[51 * 20] = 270;
  assert.ok(Math.abs(boxesAt(game, 5.05, "always")[0].left - 260) < .001);
  game.tracks[90 * 20] = 350;
  assert.equal(boxesAt(game, 8.94, "always")[0].left, 250);
});

test("action edits rebuild statistics without mutating the original stream", () => {
  const plan = reviewedPlan(review());
  const initial = fixture(plan, new Map(), [[300,"C","pass"], [315,"D","block"], [330,"C","attack"]]);
  const [, pass, block, attack] = initial.groups[1].events;
  const edits = { [pass.id]: "set", [block.id]: "none" };
  const corrected = reviewActions(withPlayerOverrides(initial, { [pass.id]: "A" }), edits);
  const summary = summarize(corrected.game);
  assert.equal(summary.statSets[0].event.p, "A");
  assert.equal(summary.statSets[0].attack, attack);
  assert.equal(summary.events.includes(block), false);
  assert.equal(corrected.rows[1][2].dismissed, true);
  assert.equal(corrected.rows[1][2].original, block);
  assert.equal(pass.a, "pass");
  assert.deepEqual(reviewActions(initial).game.groups, initial.groups);
  assert.equal(reviewActions(initial, { [pass.id]: "freeball" }).game.groups[1].events[1].a, "freeball");
  assert.equal(reviewActions(initial, { [pass.id]: "invalid" }).game.groups[1].events[1].a, "pass");
});

test("action corrections follow the source contact and respect reviewed serving sides after switches", () => {
  const plan = reviewedPlan(review());
  const events = [[60,"A","pass"], [300,"C","set"], [330,"D","attack"]];
  const original = fixture(plan, new Map(), events);
  const [serve, set, attack] = original.groups[1].events;
  const changes = { [serve.id]: "B", [set.id]: "A", [attack.id]: "invalid" };
  const corrected = summarize(withPlayerOverrides(original, changes));
  assert.deepEqual(corrected.groups[1].events.map(e => [e.p, e.side, e.originalPlayer]),
    [["B","far","?1"], ["A","far","C"], ["D","near",undefined]]);
  assert.equal(corrected.statSets[0].event.p, "A");
  assert.equal(corrected.statSets[0].attack, attack);
  assert.equal(set.p, "C");
  assert.equal(serve.p, "?1");
  plan.rallies.shift();
  plan.rallies[0].serves[0].side = "near";
  const regrouped = withPlayerOverrides(fixture(plan, new Map(), events), changes);
  assert.deepEqual(regrouped.groups[0].events.map(e => e.p), ["?2", "A", "D"]);
});

test("reviewed serve and switch control team identity even without server identification", () => {
  const state = review();
  const plan = reviewedPlan(state);
  const game = fixture(plan);
  assert.equal(boxesAt(game, 1.1, "play").find(b => b.p === "A").side, "near");
  assert.equal(boxesAt(game, 9, "play").find(b => b.p === "A").side, "far");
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

test("statistics follow project match and set numbering without counting corrections or removed rallies", () => {
  const state = review();
  const score = state.activeScoreTracking;
  assert.deepEqual(statisticsScopes(score, 0, 18), []);
  score.scoreChanges = [
    { id: "second", kind: "match", timestamp: 13, nearTeam: 1, team1Score: 0, team2Score: 0 },
    { id: "first", kind: "match", timestamp: 0, nearTeam: 1, team1Score: 0, team2Score: 0, team2Sets: 1 },
    { id: "fix", kind: "correction", timestamp: 6, team1Score: 3, team2Score: 1 },
    { id: "third", kind: "set", timestamp: 9, nearTeam: 1, team1Score: 0, team2Score: 0 },
  ];
  const ranges = statisticsScopes(score, 0, 18);
  assert.deepEqual(ranges.map(s => s.label),
    ["All matches", "Match 1 · All sets", "Match 1 · Set 2", "Match 1 · Set 3", "Match 2"]);
  assert.deepEqual(statisticsScopes(score, 1, 13).map(s => s.label), ["All sets", "Set 2", "Set 3"]);
  const plan = reviewedPlan(state);
  const game = summarize(fixture(plan, new Map(), [[60,"A","set"], [90,"B","attack"], [155,"B","pass"],
    [300,"C","set"], [315,"D","attack"], [415,"D","pass"]]));
  assert.deepEqual(ranges.map(range => scopedStatistics(game, range).statEvents.length), [8,6,3,3,2]);
  assert.deepEqual(ranges.map(range => scopedStatistics(game, range).statSets.length), [2,2,1,1,0]);
  assert.equal(scopedStatistics(game, ranges[2]).kills.size, 0);
  assert.equal(scopedStatistics(game, ranges[3]).kills.size, 0);
  plan.rallies[1].replayed = true;
  const withRedo = summarize(fixture(plan));
  assert.equal(scopedStatistics(withRedo, ranges[1]).statEvents.length, 1);
  assert.equal(scopedStatistics(withRedo, ranges[3]).statEvents.length, 0);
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

test("hit percentage subtracts errors and includes attacks with unknown outcomes", () => {
  const [kill, error, unknown, secondError] = Array.from({ length: 4 }, () => ({ a: "attack" }));
  const outcomes = new Map([[kill, "point"], [error, "error"], [secondError, "error"]]);
  const hitRate = (...events) => attackStats(events, outcomes).hitRate;
  assert.equal(hitRate(kill, unknown, { a: "set" }), "50.0%");
  assert.equal(hitRate(kill, error), "0.0%");
  assert.equal(hitRate(kill, error, secondError, unknown), "-25.0%");
  assert.equal(hitRate(), "—");
});

test("comparison export preserves full tracking precision, model frames and reviewed outcomes separately", async () => {
  const plan = reviewedPlan(review());
  plan.start = .5;
  plan.rallies[0].id = "private-rally";
  plan.rallies[0].serves[0].id = "private-marker";
  const observations = people();
  const roster = exampleRoster(plan);
  const events = [[12,"A","serve"], [45,"B","set"], [75,"A","attack"], [150,"B","pass"]];
  const tracks = new Float32Array(175 * 4 * 5);
  tracks.set([42.1,21,55,73,.98], 170 * 20 + 5);
  const peaks = new Map();
  for (const tick of [14, 13, 11, 10]) {
    const row = new Float32Array(36);
    row.set([280,270,.95]);
    peaks.set(tick, row);
  }
  const data = modelData(roster, 30, .5, peaks, { events, tracks });
  data.inference = { fps: 30, count: 525, roster, profile: { provider: "test" } };
  const game = summarize(withPlayerOverrides(applyReview(plan, data), { "event:1": "A" }));
  const file = await comparisonFile({ data, game, plan, names: { A: "Ari", Z: "unused" },
    requestedTeamSize: 2, people: observations });
  assert.equal(file.name, "match-insights.json.gz");
  const json = gunzipSync(await file.arrayBuffer()).toString();
  assert.doesNotMatch(json, /private-rally|private-marker|unused/);
  const output = JSON.parse(json);
  assert.deepEqual(output.inference.roster, roster);
  assert.deepEqual(output.nearSideByTime, data.sides);
  assert.deepEqual(output.playerObservations2Hz[0].descriptor, [...observations[0].descriptor]);
  assert.equal(output.tracks.length, 175);
  assert.equal(output.tracks[170].tick, 175);
  assert.deepEqual(output.tracks[170].boxes[1], [...tracks.slice(3405,3410)]);
  assert.deepEqual(output.ballPeaks.map(row => row.tick), [10,11,13,14]);
  assert.deepEqual(output.ballPeaks[0].values, [...peaks.get(10)]);
  const predicted = output.rawActions.map(({ frame, actor, action }) => [frame, actor, action]);
  assert.deepEqual(predicted, events);
  const tally = compareReplay(events, predicted, [[15,105]], 30, roster.sides);
  assert.equal(tally.all.exactActionAndPlayer, 4);
  assert.deepEqual(output.rallies[0].ball, game.groups[0].ball);
  assert.equal(output.rallies[0].ball[2].filled, true);
  assert.equal(output.rallies[0].actions[0].time, 1);
  assert.equal(output.rallies[0].actions[0].rawActionIndex, 0);
  assert.equal(output.rallies[0].actions[1].originalActor, "B");
  assert.equal(output.rallies[0].actions[1].actor, "A");
  assert.equal(output.rallies[0].actions[1].attackIndex, 2);
  assert.equal(output.statistics.byPlayer.A.setsTo.A, 1);
  assert.equal(output.statistics.total.passing.attempts, 0);
  assert.equal(output.statistics.total.attacking.kills, 1);
  assert.equal(output.statistics.total.attacking.hitRate, "100.0%");
  assert.equal(output.statistics.byPlayer.B.attacking.hitRate, "—");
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
