import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";
import { createTestServer } from "./ui-test-server.mjs";
import { compareIdentities } from "./replay-parity.mjs";

const server = await createTestServer();
const load = (name) => server.ssrLoadModule("/src/lib/on-device/replay-core/" + name + ".ts");
const { assign, recoverTracks, trackingGrid } = await load("identity");
const { playerViews } = await load("templates");
const { motionCost, selectPaths, dropExcursions } = await load("occlusion");
const { filterBackground, sampleBackground } = await load("background");
const { rosterAdjustment } = await load("appearance");
const { automaticRoster, farView, prepareSixes, rosterSize } = await load("roster");
const { trajectories } = await load("trajectory");
const { Samples, Grid, range, round } = await load("grid");
const { contactAudio } = await load("audio");
const { sequence } = await load("sequence");
const { retime, visibleSetter } = await load("finish");
const { team } = await load("features");
const { sixes } = await load("rotation");
const { originalPoses, mergeFar, observe, serialPose } = await load("visual");
const { poseCoefficients } = await server.ssrLoadModule("/src/lib/on-device/replay-gpu.ts");
await server.close();

test("far-view gamma and resize coefficients reproduce the OpenCV single-frame input", async () => {
  const cv = createRequire(import.meta.url)("@techstark/opencv-js");
  await new Promise(resolve => cv.then(() => resolve()));
  const frame = Uint8Array.from({ length: 960 * 540 * 3 }, (_, i) => (i * 87 ^ (i >> 9)) & 255);
  for (const far of [{ x: 233, y: 123, w: 416 }, { x: 0, y: 60, w: 960 }]) {
    const coeff = poseCoefficients("wide.onnx", far);
    const lookup = (1280 + 480) * 4;
    const pixel = i => coeff[lookup + 256 + frame[i]];
    let input;
    await serialPose(cv, frame, new Samples({ fps: 30, count: 3 }), async (name, values) => {
      input = values;
      return new Uint16Array((name === "wide.onnx" ? 12600 : 8820) * 56);
    }, far);
    // Evaluate the integer WGSL operations on all rows, including both
    // borders. Gamma must be applied to each source pixel before blending.
    const expected = new Uint16Array(input.length);
    for (let y = 0; y < 480; y++) {
      const row = (1280 + y) * 4;
      for (let c = 0; c < 3; c++) {
        const base = (far.y * 960 + far.x) * 3 + 2 - c;
        const horizontal = (r, i) =>
          (pixel(r + coeff[i]) * coeff[i+2] + pixel(r + coeff[i+1]) * coeff[i+3]) >> 4;
        for (let x = 0; x < 1280; x++) {
          const a = (horizontal(base + coeff[row], x*4) * coeff[row+2]) >> 16;
          const b = (horizontal(base + coeff[row+1], x*4) * coeff[row+3]) >> 16;
          expected[(c*480+y)*1280+x] = coeff[lookup + ((a+b+2) >> 2)];
        }
      }
    }
    assert.equal(expected.findIndex((v, i) => v !== input[i]), -1);
  }
});

test("a zoom reorders existing poses without repeating appearance work or losing the sixes crops", async () => {
  const cv = createRequire(import.meta.url)("@techstark/opencv-js");
  await new Promise(resolve => cv.then(() => resolve()));
  const frame = new Uint8Array(960*540*3).fill(80);
  const rows = new Float32Array(20*56);
  rows.set([120,230,180,375,.25]);
  const far = { x: 0, y: 0, w: 960 };
  const stride = 1+12600/2+29;
  // Second tick of a compact batch, one candidate at score .5.
  const data = new Uint32Array(stride*2).subarray(stride);
  data[0] = 1;
  new Uint16Array(data.buffer,data.byteOffset+4,12600)[0] = 0x3800;
  new Uint16Array(data.buffer,data.byteOffset+(2+12600/2)*4,56)
    .set([0x6000,0x5c00,0x5400,0x5800,0x3800]);
  for (const size of [6, undefined]) {
    const samples = new Samples({ count: 3, fps: 30 });
    observe(cv, samples, 0, frame, rows, size);
    const [original] = samples.detections[0];
    const gray = samples.gray[0];
    const merged = mergeFar(originalPoses(samples.detections[0]), data, far);
    assert.deepEqual([...merged.slice(0,5)], [360,240,408,336,.5]);
    assert.deepEqual(merged.slice(56,112), rows.slice(0,56));
    observe(cv, samples, 0, frame, merged, 6, true);
    const reference = new Samples({ count: 3, fps: 30 });
    observe(cv, reference, 0, frame, merged, 6);
    assert.deepEqual(samples.detections, reference.detections);
    assert.equal(samples.detections[0][1].marks, original.marks);
    assert.equal(samples.gray[0], gray);
    assert.equal(samples.detections[0][1].crop.length, 16*32*3);
    assert.deepEqual(mergeFar(merged.slice(), data, far), merged);
  }
});

function observations(size, n = 70, fps = 30) {
  const samples = new Samples({ count: n * fps / 10, fps });
  samples.detections = range(n).map(t => range(size * 2).map(i => {
    const near = (i < size) !== (t >= n / 2);
    const left = 150 + i % size * 100;
    const box = Float32Array.of(left, near ? 240 : 180, left + 50, near ? 420 : 260, .94);
    const appearance = new Float32Array(128);
    appearance[i] = 1;
    return { box, appearance };
  }));
  return samples;
}

test("roster uses the original Replay observations, ignores brief bystanders and respects switches", () => {
  const options = { count: 210, fps: 30, switches: [105] };
  for (const size of [2,3,4,6]) {
    const samples = observations(size);
    samples.detections[8].push(...observations(6, 2).detections[0].slice(-4));
    samples.detections[15] = [];
    const roster = automaticRoster(samples, options);
    assert.equal(roster.players.length, 2 * size);
    assert.deepEqual(roster.sides, [[0,roster.players.slice(0,size)], [105,roster.players.slice(size)]]);
    const g = new Grid({ ...options, roster }, samples);
    assert.equal(g.detections, samples.detections);
    assert.equal(g.gray, samples.gray);
    assert.ok(roster.anchors.length > 2 * size);
    for (const [frame, player, rect] of roster.anchors) {
      const i = roster.players.indexOf(player);
      assert.deepEqual(rect, [...samples.detections[frame/3][i].box.slice(0,4)]);
    }
  }
});

test("a manual count still uses Replay poses and refuses missing lineup evidence", () => {
  const options = { count: 210, fps: 30, switches: [105], teamSize: 4 };
  assert.throws(() => automaticRoster(observations(2), options), /clear lineup/);
  const samples = observations(4);
  for (const frame of samples.detections.slice(10)) frame.splice(6);
  assert.equal(automaticRoster(samples, options).players.length, 8);
});

test("a walk across the net before play cannot seed the teams, even at higher confidence", () => {
  const samples = observations(4, 70, 60);
  for (const frame of samples.detections.slice(0, 10)) {
    [frame[1].appearance, frame[5].appearance] = [frame[5].appearance, frame[1].appearance];
    for (const d of frame) d.box[4] = .99;
  }
  const options = { count: 420, fps: 60, switches: [210], teamSize: 4 };
  const seed = rallies => automaticRoster(samples, { ...options, rallies }).anchors[0][0];
  assert.equal(seed([]), 0);
  assert.equal(seed([[60, 150], [252, 360]]), 60);
  assert.equal(seed([[210, 216]]), 210);
  // No complete in-play group, even with relaxed support.
  for (const frame of samples.detections.slice(10, 25)) frame.pop();
  assert.equal(seed([[60, 150]]), 0);
});

test("independent lineups overrule a crossed pair during a rally and respect side switches", () => {
  const samples = observations(2, 100);
  const options = { count: 300, fps: 30, switches: [150], teamSize: 2,
    rallies: [[0, 30], [90, 120], [165, 210], [240, 285]] };
  for (const frame of samples.detections.slice(0, 10)) {
    [frame[0].appearance, frame[2].appearance] = [frame[2].appearance, frame[0].appearance];
    for (const d of frame) d.box[4] = .99;
  }
  assert.equal(automaticRoster(samples, options).anchors[0][0], 90);
  // A clean view between points can win when both teams corroborate it.
  for (const d of samples.detections[42]) d.box[4] = 1;
  assert.equal(automaticRoster(samples, options).anchors[0][0], 126);
});

test("partial lineups locate the extra sixes view before a complete roster exists", () => {
  const rallies = [[0, 120], [150, 270], [300, 420]];
  const samples = observations(6, 300);
  const options = { count: 900, fps: 30, switches: [450], rallies };
  assert.deepEqual(prepareSixes(samples, options), { roster: automaticRoster(samples, options) });
  for (const frame of samples.detections) {
    frame.pop();
    frame[9].box[4] = .12;
    frame[10].box[4] = .12;
  }
  assert.equal(rosterSize(samples, rallies), 6);
  const crop = farView(samples, rallies);
  assert.deepEqual(prepareSixes(samples, options), { farView: crop });
  assert.equal(crop.w % 32, 0);
  assert.ok(crop.x >= 0 && crop.y >= 0 && crop.x + crop.w <= 960 && crop.y + crop.w / 2 <= 540);
  for (const frame of samples.detections.slice(150)) frame.length = 0;
  assert.deepEqual(farView(samples, rallies), crop);
  assert.throws(() => farView(observations(2), []), /far court/);
});

test("weak detections on a single crowded point cannot trigger a sixes pass", () => {
  const samples = observations(4, 300);
  for (const frame of samples.detections.slice(0, 40)) {
    for (const { box } of observations(2, 2).detections[0]) {
      box[4] = .1;
      frame.push({ box });
    }
  }
  assert.equal(rosterSize(samples, [[0, 120], [150, 270], [300, 420]]), 4);
});

test("moderate but persistent poses can complete a lineup during kept rallies", () => {
  const rallies = [[0, 120], [150, 270], [300, 420]];
  const samples = observations(4, 300);
  for (const frame of samples.detections) {
    frame[6].box[4] = .28;
    frame[7].box[4] = .24;
  }
  const roster = automaticRoster(samples, { count: 900, fps: 30, switches: [450], rallies });
  assert.equal(roster.players.length, 8);
  assert.equal(roster.anchors[0][0], 0);
  assert.equal(rosterSize(observations(3, 300), rallies), 3);
});

test("occluded fours need repeated clear lineups to override a typical count of six", () => {
  const samples = observations(4, 600);
  const options = { count: 3600, fps: 60, switches: [1800] };
  for (const [t, row] of samples.detections.entries()) {
    if (t % 100 >= 16) row.splice(6);
    else if (t % 100 >= 4) row.splice(7);
  }
  assert.equal(automaticRoster(samples, options).players.length, 8);
  assert.equal(automaticRoster(samples, { ...options, teamSize: 3 }).players.length, 6);
  // One brief full lineup or repeated detections of a sideline spectator
  // should not be enough evidence to promote a three-player team.
  for (const row of samples.detections.slice(100)) {
    if (row[7]) row[7].box = Float32Array.of(5, 200, 20, 250, .95);
  }
  assert.equal(automaticRoster(samples, options).players.length, 6);
  for (const row of samples.detections.slice(100)) row.splice(7);
  assert.equal(automaticRoster(samples, options).players.length, 6);
});

test("a persistent spectator at the edge does not displace a player in the seed lineup", () => {
  const samples = observations(4);
  for (const [t, row] of samples.detections.entries()) {
    if (t >= 22 && t < 35) continue;
    row.push({ box: Float32Array.of(25,180,40,224,.99), appearance: new Float32Array(128) });
  }
  const roster = automaticRoster(samples, { count: 210, fps: 30, switches: [105] });
  assert.equal(roster.players.length, 8);
  const seed = roster.anchors.slice(0, 8);
  assert.deepEqual(seed.map(([, , rect]) => rect[0]), [150, 250, 350, 450, 150, 250, 350, 450]);
});

function grid(n, p = 4, switches = [], ignored = []) {
  const players = range(p).map(String);
  return new Grid({
    count: n * 3,
    fps: 30,
    roster: {
      players,
      anchors: [[0, "0", [1, 1, 51, 151]]],
      sides: [[0, players.slice(0, p / 2)], ...switches.map((t) => [t, players.slice(p / 2)])],
      ignored,
    },
  });
}
function stream(g) {
  return {
    u: range(g.n).map(() => [0, 0]),
    a: range(g.n).map(() => [1, 0, 0, 0, 0]),
    p: range(g.n).map(() => [0, 1].map(() => range(g.p).map((i) => +(i === 0)))),
  };
}

// Mirrors the lookalike and cut fixtures in analysis/tests/test_replay_occlusion.py.
function lookalikes(p, references = 6) {
  const g = grid(8, p, [], [[18, 21]]);
  g.anchors.length = 0;
  g.detections = range(g.n).map(t => range(p).map(i => {
    const x = 95 + 65 * i;
    const box = Float32Array.of(x, 200, x + 40, i < p / 2 ? 365 : 280, .95);
    if (t < references) g.anchors.push([t, i, [...box.slice(0, 4)]]);
    const marks = new Float32Array(91);
    for (let j = 0; j < 7; j++) marks[j * 13 + (t === 7 && i < 2 ? 1 - i : i)] = 2;
    const appearance = new Float32Array(128);
    appearance[0] = 1;
    return { box, marks, appearance, crop: new Uint8Array(1536).fill(110), pose: new Float32Array(51).fill(1) };
  }));
  return g;
}

test("identical shirts after a cut use the roster patches in beach, fours and both sixes views", () => {
  for (const p of [4, 8, 12]) {
    const g = lookalikes(p);
    const views = playerViews(g, trackingGrid(g));
    assert.equal(views.length, p === 12 ? 2 : 1);
    for (const { ids } of views) {
      for (let t = 0; t < 6; t++) assert.deepEqual([...ids[t]], range(p));
      assert.ok(ids[6].every(i => i === -1));
      assert.deepEqual([...ids[7].slice(0, 2)], [1, 0]);
      assert.equal(new Set(ids[7]).size, p);
      assert.ok(recoverTracks(g, ids).slice(6 * p * 5, 7 * p * 5).every(v => v === 0));
    }
  }
});

test("one sparse player disables the appearance adjustment for just that side", () => {
  const g = lookalikes(4, 5), tr = trackingGrid(g);
  const refs = tr.examples.filter(({ t, i }) => t !== 4 || i !== 3);
  const marks = Float32Array.from(g.detections.flatMap(row => row.flatMap(d => [...d.marks])));
  const adjusted = rosterAdjustment(g, tr, refs, () => marks);
  assert.ok(adjusted[7 * 16 + 1] < adjusted[7 * 16]);
  assert.ok(adjusted.every((v, j) => j % 4 < 2 || v === 0));
  assert.ok(adjusted.slice(6 * 16, 7 * 16).every(v => v === 0));
  assert.equal(rosterAdjustment(g, tr, refs.filter(r => r.t < 4), () => assert.fail()), undefined);
});

test("shirt evidence rejects a confident histogram mismatch without relabeling a teammate", () => {
  const samples = observations(2, 120);
  for (const [t, frame] of samples.detections.entries())
    frame.forEach((d, i) => {
      d.pose = new Float32Array(51).fill(1);
      d.marks = new Float32Array(91);
      // The original seed is at tick zero. After the cut the same box
      // histogram recurs on a shirt that matches the other teammate.
      d.marks[16] = d.marks[29] = t >= 60 && i === 0 ? 1 : i;
    });
  const roster = automaticRoster(samples, { count: 360, fps: 30, teamSize: 2, switches: [180] });
  assert.ok(roster.anchors.some(([f, id]) => f >= 180 && id === "B"));
  assert.ok(roster.anchors.some(([f, id]) => f < 180 && id === "A"));
  assert.ok(!roster.anchors.some(([f, id]) => f >= 180 && id === "A"));
});

test("brief glimpses of scenery count only when separated in time", () => {
  const g = grid(801);
  const weak = { box: Float32Array.of(100, 200, 140, 300, .05), background: new Uint8Array(384).fill(91) };
  g.detections = range(g.n).map(() => []);
  for (const t of [0, 310, 320, 330, 340]) g.detections[t] = [weak];
  const run = () => filterBackground(g, 1, new Uint8Array(g.n).fill(1), new Float32Array(g.n), []);
  assert.equal(run()[0], 0);
  for (const t of [420, 530, 640]) g.detections[t] = [weak];
  assert.equal(run()[0], 1);
});

test("recurring weak scenery is removed before pooling, with protected anchors and bounded jitter", () => {
  const g = grid(1201);
  const crop = v => sampleBackground(new Uint8Array(1536).fill(v));
  assert.equal(crop(0), undefined);
  const weak = v => ({ box: Float32Array.of(100, 200, 140, 300, .18), background: crop(v) });
  g.detections = range(g.n).map(() => []);
  for (let t = 0; t <= 1200; t += 300) g.detections[t] = [weak(125), weak(t === 600 ? 225 : 125)];
  for (let t = 601; t <= 603; t++) g.detections[t] = [weak(145)];
  const valid = new Uint8Array(g.n * 2).fill(1);
  const run = () => filterBackground(g, 2, valid, new Float32Array(valid.length), [{ k: 0 }]);
  const filtered = run();
  assert.equal(valid[0], 1);
  assert.deepEqual([...valid.slice(1200, 1202)], [0, 1]);
  assert.deepEqual([...filtered.slice(600, 604)], [1, 1, 1, 0]);
  valid.fill(1);
  g.segments = [[0, 600], [600, 1201]];
  assert.ok(run().every(v => v === 0));
});

test("standing still penalizes weak and clipped boxes but keeps clear players available", () => {
  const g = grid(61);
  g.detections = range(g.n).map(() => [10, 200, 920].map((x, i) =>
    ({ box: Float32Array.of(x, 200, x + 40, 300, i === 0 ? .38 : .95) })));
  const valid = new Uint8Array(g.n * 3).fill(1), common = new Float32Array(valid.length);
  filterBackground(g, 3, valid, common, []);
  assert.deepEqual(common.slice(90, 93), Float32Array.of(.18, 0, .18));
  assert.ok(valid.every(v => v === 1));
});

test("a brief round trip to a distant teammate is dropped without moving anchors or crossing cuts", () => {
  const g = grid(8);
  const tr = { width: 1, x: [0, 3, 210, 218, 20, 22, 400, 401], y: range(8),
    h: range(8).fill(100), examples: [] };
  const run = () => dropExcursions(g, tr, range(8).map(() => Int32Array.of(0, -1, -1, -1))).map(r => r[0]);
  assert.deepEqual(run(), [0, 0, -1, -1, 0, 0, 0, 0]);
  tr.examples.push({ i: 0, t: 2 });
  assert.deepEqual(run(), range(8).fill(0));
  tr.examples.length = 0;
  g.segments = [[0, 3], [3, 8]];
  assert.deepEqual(run(), range(8).fill(0));
});

test("a missing setter loses a close call only to a measured teammate winning the local vote", () => {
  const g = grid(3);
  const d = { p: [[ [.3, .7, 0, 0] ], [ [.54, .46, 0, 0] ], [ [.4, .6, 0, 0] ]] };
  const ids = range(3).map(() => Int32Array.of(-1, 0, 1, 2));
  const events = [{ t: 1, a: "set", i: 0 }];
  const pick = () => visibleSetter(g, d, events, 0, ids).i;
  assert.equal(pick(), 1);
  events.push({ t: 2, a: "attack", i: 1 });
  assert.equal(pick(), 0);
  events.pop();
  ids[0][0] = 3;
  assert.equal(pick(), 0);
  ids[0][0] = -1;
  d.p[1][0] = [.7, .3, 0, 0];
  assert.equal(pick(), 0);
  d.p[1][0] = [.54, .46, 0, 0];
  g.segments = [[0, 1], [1, 3]];
  assert.equal(pick(), 0);
});

function motionFixture(g, x) {
  const count = 2 * g.n;
  g.detections = range(g.n).map(t => range(2).map(j => {
    const left = x(t, j);
    return { box: Float32Array.of(left, 200, left + 40, 300, .95) };
  }));
  return { width: 2, x: Float32Array.from(g.detections.flat(), d => d.box[0] + 20),
    y: new Float32Array(count).fill(250), h: new Float32Array(count).fill(100),
    valid: new Uint8Array(count).fill(1) };
}

test("motion decays through five seconds in both directions and stops at a cut", () => {
  for (const reverse of [false, true]) {
    const g = grid(54, 2);
    const tick = t => reverse ? 53 - t : t;
    const tr = motionFixture(g, (t, j) => tick(t) < 3 ? 100 + 12 * tick(t) : j ? 205 : 124);
    const ids = range(g.n).map(t => Int32Array.of(tick(t) < 3 ? 0 : -1, -1));
    const cost = new Float32Array(g.n * 4);
    cost[tick(4) * 4] = -2;
    const scores = motionCost(g, tr, cost, ids);
    assert.equal(scores[tick(4) * 4], -2);
    assert.ok(scores[tick(15) * 4 + 2] < scores[tick(15) * 4]);
    assert.ok(scores[tick(52) * 4 + 2] < 0);
    assert.equal(scores[tick(53) * 4 + 2], 0);
    g.segments = [[0, 27], [27, 54]];
    assert.equal(motionCost(g, tr, cost, ids)[tick(30) * 4 + 2], 0);
  }
});

test("overlapping bodies cannot replace the last clear approach velocities", () => {
  const g = grid(12, 2);
  const tr = motionFixture(g, (t, j) => {
    if (t < 3) return j ? 220 - t * 15 : 100 + t * 15;
    return t === 11 ? [215, 106][j] : 157 + j;
  });
  const ids = range(12).map(t => t === 11 ? Int32Array.of(-1, -1) : Int32Array.of(0, 1));
  const scores = motionCost(g, tr, new Float32Array(48), ids).slice(-4);
  assert.ok(scores[0] < scores[2]);
  assert.ok(scores[3] < scores[1]);
});

test("path selection accepts repairs and rejects new swaps as complete assignments", () => {
  const g = grid(12, 2);
  const tr = motionFixture(g, (_, j) => j ? 400 : 100);
  const cost = new Float32Array(48).fill(.3);
  const sane = range(12).map(() => Int32Array.of(0, 1));
  const swap = (a, b) => sane.map((row, t) => t >= a && t < b ? Int32Array.of(1, 0) : row);
  assert.deepEqual(selectPaths(g, tr, cost, swap(3, 6), swap(8, 10)), sane);
});

test("zero-support turns retain projected geometry at both boundaries", () => {
  const g = grid(20, 1);
  const peaks = range(g.n).map(t => range(12).map(j => j ? [0,0,0] : [20 + 10*t,100,.8]));
  const cam = range(g.n).map(() => [0,0]);
  for (let t = 0; t < g.n; t++) g.detections[t] = [{ box: Float32Array.of(60,40,170,250,.9) }];
  const paths = trajectories(g, { peaks, cam });
  // Channel 25 of analysis.contact_trajectory._attributes on these inputs.
  for (const [t, value] of [[0,.1700751],[7,.3597613],[8,.8091292],[12,.46527523],[19,.6153441]])
    assert.ok(Math.abs(paths[t][0][25] - value) < 1e-5, "turn_near at " + t);
});

test("identity comparison fixes one letter mapping and counts only sustained changes within rallies", () => {
  const a = [0,0,10,10], b = [20,0,30,10];
  const reference = { players: ["A","B"], step: 3, samples: range(30).map(() => [a,b]) };
  const boxes = range(30).flatMap(t => t < 20 ? [...b,1,...a,1] : [...a,1,...b,1]);
  const score = rallies => compareIdentities(reference, rallies, ["X","Y"], boxes);
  const result = score([[0,90]]);
  assert.deepEqual(result.mapping, { X:"B", Y:"A" });
  assert.equal(result.matched, 60);
  assert.equal(result.consistent, 40);
  assert.equal(result.switches, 2);
  assert.equal(result.affectedRallies, 1);
  assert.equal(score([[0,60],[60,90]]).switches, 0);
  assert.equal(score([[0,60],[60,90]]).consistent, 40);
  assert.equal(score([[0,72]]).switches, 0);
});

test("contact spectra, delayed flux and reflected median match Replay's 36 audio channels", () => {
  const pcm = Float32Array.from({ length: 3200 }, (_, i) => (((i * 73) % 509) - 254) / 256);
  // Reference from analysis.contact_audio.contact_features on this synthetic signal.
  const expected = [
    -23.637981, -28.573448, -31.980831, -34.179695, -30.413809, -6.699952, -9.662236, -22.651787, -26.327354,
    -29.800541, -31.98835, -28.221968, -6.692649, -9.652029, 0.986195, 2.246094, 2.18029, 2.191345, 2.191841,
    0.007304, 0.010207, 0.592732, 2.019726, 1.93362, 2.021149, 2.036236, 0.002997, 0.00421, -4.821088,
    -4.784858, 0.036229, 0.246597, 0.0706, 0, 3.318031, -0.045,
  ];
  const features = contactAudio(pcm, 3);
  expected.forEach((v, i) => assert.ok(Math.abs(features[36 + i] - v) < 0.0001, "audio channel " + i));
  assert.ok(contactAudio(new Float32Array(0), 1).every(Number.isFinite));
});

test("one-to-one matching agrees with exhaustive search, including ties and abstentions", () => {
  for (let n = 1; n <= 4; n++)
    for (let seed = 0; seed < 64; seed++) {
      const matrix = range(n).map((i) =>
        range(n + 2).map((j) =>
          j >= n ? 0.65 : (((seed * 37 + i * 3 + j * 17 + i * j * seed) % 11) - 3) / 7,
        ),
      );
      const result = assign(matrix);
      assert.equal(new Set(result).size, n);
      function optimum(i, cols) {
        if (i === n) return 0;
        return Math.min(
          ...cols.map(
            (j) =>
              matrix[i][j] +
              optimum(
                i + 1,
                cols.filter((c) => c !== j),
              ),
          ),
        );
      }
      const cost = result.reduce((s, j, i) => s + matrix[i][j], 0);
      assert.ok(Math.abs(cost - optimum(0, range(n + 2))) < 1e-6);
    }
  assert.deepEqual(assign([[1], [0]]), [-1, 0]);
});

test("grid honors source clocks and tracking interpolation never bridges a side switch", () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, -1.5].map(round), [0, 2, 2, 0, -2]);
  const g = grid(7, 4, [11], [[16, 19]]);
  assert.deepEqual(g.segments, [
    [0, 4],
    [4, 6],
  ]);
  const ids = range(g.n).map((t) => Int32Array.of(t % 2 ? -1 : 0, -1, -1, -1));
  g.detections = range(g.n).map(() => [{ box: Float32Array.of(100, 100, 160, 240, 0.8) }]);
  const tracked = recoverTracks(g, ids);
  assert.equal(tracked[24], Math.fround(0.4));
  assert.equal(tracked[64], 0);
});

test("temporal inference overlaps chunks and retains each tick exactly once", async () => {
  const g = grid(2100);
  const scene = new Float32Array(g.n * 88),
    x = new Float32Array(g.n * 199 * g.p);
  for (let t = 0; t < g.n; t++) scene[88 * t] = t;
  const lengths = [];
  const d = await team(g, { scene, x }, async (name, { scene: [data, [, n]], side: [side] }) => {
    assert.equal(name, "team.onnx");
    lengths.push(n);
    assert.deepEqual([...side.slice(0, 4)], [1, 1, 0, 0]);
    return [
      Float32Array.from({ length: n * 2 }, (_, i) => data[(i >> 1) * 88]),
      new Float32Array(n * 5),
      new Float32Array(n * 8),
    ];
  });
  assert.deepEqual(lengths, [1120, 1172, 148]);
  assert.deepEqual(
    d.u.map((row) => row[0]),
    range(2100),
  );
});

test("sequence keeps simultaneous blocks and respects omitted ticks when refining time", () => {
  const g = grid(40, 4, [], [[36, 42]]),
    d = stream(g);
  d.u[11] = [0.999, 0.999];
  d.u[10] = [0.9, 0];
  d.u[12] = [1, 0];
  const rows = sequence(
    g,
    d,
    d.u.map((v) => v[0]),
  );
  assert.deepEqual(
    rows.map((r) => r.a),
    ["serve", "block"],
  );
  assert.deepEqual(
    retime(g, d, rows, []).map((r) => r.frame),
    [33, 33],
  );
});

test("paired sixes decoding keeps separated rotations and produces a finite actor distribution", () => {
  const g = grid(280, 12),
    d = stream(g);
  g.detections = range(g.n).map(() => []);
  const views = [0, 1].map(() => ({
    ids: range(g.n).map(() => new Int32Array(12).fill(-1)),
    projection: range(g.n).map(() => range(12).map((i) => range(12).map((j) => +(i === j)))),
  }));
  for (let t = 10; t < 260; t += 40) d.u[t][0] = 0.999;
  const r = sixes(g, views, [d, d]);
  assert.equal(r.events.length, 7);
  assert.ok(r.revised.p.flat(2).every(Number.isFinite));
});
