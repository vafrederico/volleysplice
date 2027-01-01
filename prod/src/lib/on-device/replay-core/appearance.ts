import { clip, dot, range, type Grid } from "./grid";
import type { Tracking } from "./identity";

const parts = 7 * 13, channels = parts + 128;

function kernel(a: Float32Array, b: Float32Array) {
  const s = dot(a, b) / channels;
  return s + 0.5 * s * s;
}

// Solve (K + 0.35 I) W = oneHot(player) for all players with one Cholesky
// factorization. The ridge makes the matrix positive definite even for clones.
function fit(train: Float32Array[], labels: number[], players: number) {
  const n = train.length;
  const l = range(n).map((i) => new Float64Array(i + 1));
  const w = range(n).map(() => new Float64Array(players));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let value = kernel(train[i], train[j]);
      for (let k = 0; k < j; k++) value -= l[i][k] * l[j][k];
      l[i][j] = j === i ? Math.sqrt(value + 0.35) : value / l[j][j];
    }
    w[i][labels[i]] = 1;
    for (let p = 0; p < players; p++) {
      for (let j = 0; j < i; j++) w[i][p] -= l[i][j] * w[j][p];
      w[i][p] /= l[i][i];
    }
  }
  for (let i = n - 1; i >= 0; i--)
    for (let p = 0; p < players; p++) {
      for (let j = i + 1; j < n; j++) w[i][p] -= l[j][i] * w[j][p];
      w[i][p] /= l[i][i];
    }
  return w.map((row) => Float32Array.from(row));
}

export function rosterAdjustment(
  g: Grid, tr: Tracking, exact: Tracking["examples"], pooledMarks: () => Float32Array,
) {
  const { appearance, valid, width } = tr;
  const refs = exact.filter(({ t, k }) => g.valid[t] && valid[k]);
  const byPlayer = range(g.p).map((i) => refs.filter((r) => r.i === i));
  // A poorly represented teammate must not lose every close call. Reevaluate
  // side membership across court switches, using only matched roster anchors.
  const sparse = range(g.p).filter((i) => byPlayer[i].length < 5);
  const supported = g.segments.map(([lo]) =>
    g.near[lo].map((side) => !sparse.some((i) => g.near[lo][i] === side)),
  );
  if (!supported.some((row) => row.includes(true))) return;

  const keep = new Set(byPlayer.flatMap((rows) => rows.length <= 32 ? rows :
    range(32).map((i) => rows[Math.floor(i * (rows.length - 1) / 31)])));
  const samples = refs.filter((r) => keep.has(r));
  const marks = pooledMarks();
  function read(k: number, out: Float32Array) {
    for (let c = 0; c < parts; c++) out[c] = marks[k * parts + c];
    for (let c = 0; c < 128; c++) out[parts + c] = appearance[k * 128 + c];
    return out;
  }
  const train = samples.map(({ k }) => read(k, new Float32Array(channels)));
  const center = new Float64Array(channels), scale = new Float64Array(channels);
  for (let c = 0; c < channels; c++) {
    for (const row of train) center[c] += row[c];
    center[c] /= train.length;
    for (const row of train) scale[c] += (row[c] - center[c]) ** 2;
    scale[c] = Math.max(c < parts ? 0.18 : 0.028, Math.sqrt(scale[c] / train.length));
  }
  function normalize(row: Float32Array) {
    for (let c = 0; c < channels; c++) row[c] = clip((row[c] - center[c]) / scale[c], -3, 3);
  }
  train.forEach(normalize);
  const weights = fit(train, samples.map((r) => r.i), g.p);
  const adjustment = new Float32Array(valid.length * g.p);
  // Stream queries instead of allocating a detections x references matrix.
  const query = new Float32Array(channels), scores = new Float64Array(g.p);
  g.segments.forEach(([lo, hi], s) => {
    const enabled = supported[s];
    if (!enabled.includes(true)) return;
    for (let k = lo * width; k < hi * width; k++) {
      if (!valid[k]) continue;
      normalize(read(k, query));
      scores.fill(0);
      for (let r = 0; r < train.length; r++) {
        const value = kernel(query, train[r]);
        for (let i = 0; i < g.p; i++) scores[i] += value * weights[r][i];
      }
      let best = -0.2;
      for (let i = 0; i < g.p; i++) {
        scores[i] = clip(scores[i], -0.2, 1);
        best = Math.max(best, scores[i]);
      }
      for (let i = 0; i < g.p; i++)
        if (enabled[i]) adjustment[k * g.p + i] = 0.4 * (0.65 * best - scores[i]);
    }
  });
  return adjustment;
}
