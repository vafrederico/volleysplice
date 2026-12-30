import assert from "node:assert/strict";
import test from "node:test";
import { createTestServer } from "./ui-test-server.mjs";
import { compareIdentities } from "./replay-parity.mjs";

const server = await createTestServer();
const load = (name) => server.ssrLoadModule("/src/lib/on-device/replay-core/" + name + ".ts");
const { assign, recoverTracks } = await load("identity");
const { automaticRoster } = await load("roster");
const { trajectories } = await load("trajectory");
const { Samples, Grid, range, round } = await load("grid");
const { contactAudio } = await load("audio");
const { sequence } = await load("sequence");
const { retime } = await load("finish");
const { team } = await load("features");
const { sixes } = await load("rotation");
await server.close();

function observations(size, n = 70) {
  const samples = new Samples({ count: n * 3, fps: 30 });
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
