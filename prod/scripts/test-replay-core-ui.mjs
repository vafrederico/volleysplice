import assert from "node:assert/strict";
import test from "node:test";
import { createTestServer } from "./ui-test-server.mjs";

const server = await createTestServer();
const load = (name) => server.ssrLoadModule("/src/lib/on-device/replay-core/" + name + ".ts");
const { assign, recoverTracks } = await load("identity");
const { Grid, range, round } = await load("grid");
const { contactAudio } = await load("audio");
const { sequence } = await load("sequence");
const { retime } = await load("finish");
const { team } = await load("features");
const { sixes } = await load("rotation");
await server.close();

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
