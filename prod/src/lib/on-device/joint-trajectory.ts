import { roundEven } from "./neural-contract.ts";

// The joint model uses 100 ms ticks and locations in a 960 x 540 reference frame.
export const TRAJECTORY_COLUMNS = 91;
const FIRST = -5;
const LAST = 15;
const STATES = 5; // Missing and four strongest peaks.
const PAIRS = STATES * STATES;
const ORIGIN = 11;
const EDGES = [-11, -4, 1, 6, 11, 16, 22];
const DEPTHS = [-.09, -.05, 0, .05, .09];
const CENTERS = [5, 2, 9];
const { abs, min, max, sqrt, exp } = Math;
const sq = (x: number) => x * x;
const norm = (x: number, y: number) => sqrt(x * x + y * y);

type Peak = { x: number; y: number; confidence: number };
const MISSING: Peak = { x: 0, y: 0, confidence: 0 };

export function jointBallTicks(starts: readonly number[] | Float64Array, start: number, end: number) {
  const ticks = new Set<number>();
  for (const anchor of starts) {
    const origin = roundEven(anchor * 10);
    if (!Number.isSafeInteger(origin)) throw new Error("Invalid serving anchor");
    // Both windows plus one frame of triplet context at either end.
    for (let offset = FIRST - 1; offset <= LAST + 5 + 1; offset++) {
      const k = origin + offset;
      if (k / 10 >= start && k / 10 < end) ticks.add(k);
    }
  }
  return [...ticks].sort((a, b) => a - b);
}

/** Viterbi over pairs of peaks, with penalties for large steps and changes in velocity. */
function track(observations: Peak[][], offset = ORIGIN + FIRST, size = ORIGIN + EDGES[EDGES.length - 1]) {
  const length = observations.length - 2;
  const trace = new Uint8Array(length * PAIRS);
  let score = new Float64Array(PAIRS).fill(-Infinity);
  let next = new Float64Array(PAIRS);
  score[0] = 0;
  for (let i = 0; i < length; i++) {
    next.fill(-Infinity);
    for (let j = 0; j < STATES; j++) {
      const b = observations[i + 1][j];
      for (let k = 0; k < STATES; k++) {
        const c = observations[i + 2][k];
        if (k && c.confidence < .09) continue;
        const dx = c.x - b.x, dy = c.y - b.y;
        let cost = 0;
        if (k && j) {
          const speed = norm(dx, dy);
          if (speed >= 162) continue;
          cost = .0009 * speed;
        } else if (k) cost = .25;
        const gain = (k ? c.confidence - .22 : 0) - cost;
        const slot = j * STATES + k;
        for (let h = 0; h < STATES; h++) {
          const previous = score[h * STATES + j];
          if (!Number.isFinite(previous)) continue;
          let bend = 0;
          if (h && j && k) {
            const a = observations[i][h];
            bend = min(.65, .013 * max(0, norm(dx - (b.x - a.x), dy - (b.y - a.y)) - 12));
          }
          const value = previous + (gain - bend);
          if (value > next[slot]) {
            next[slot] = value;
            trace[i * PAIRS + slot] = h;
          }
        }
      }
    }
    [score, next] = [next, score];
  }
  let state = score.indexOf(max(...score));
  const path: Peak[] = Array(size).fill(MISSING);
  for (let i = length - 1; i >= 0; i--) {
    path[offset + i] = observations[i + 2][state % STATES];
    state = STATES * trace[i * PAIRS + state] + Math.floor(state / STATES);
  }
  for (let i = offset; i < offset + length; i++) {
    if (path[i - 1] === MISSING && path[i + 1] === MISSING) path[i] = MISSING;
  }
  return path;
}

/** Use the serving tracker over a complete contiguous rally, with sentinels at both ends. */
export function rallyTrajectory(rows: (Float32Array | undefined)[]) {
  const observations: Peak[][] = Array.from({ length: rows.length + 2 }, () => Array(STATES).fill(MISSING));
  rows.forEach((points, i) => {
    if (!points) return;
    for (let j = 0; j < STATES - 1; j++) {
      observations[i + 2][j + 1] = { x: points[j * 3], y: points[j * 3 + 1], confidence: points[j * 3 + 2] };
    }
  });
  return track(observations, 1, rows.length + 2).slice(1, -1).map(p => p === MISSING ? null : p);
}

/** Coverage, confidence, height, lateral distance, four velocities and weighted height. */
function phase(path: Peak[], from: number, to: number) {
  const row = new Float64Array(9);
  let total = 0, pairs = 0;
  for (let i = ORIGIN + from; i < ORIGIN + to; i++) {
    const p = path[i];
    if (p === MISSING) continue;
    const weight = sq(p.confidence);
    const lateral = abs(p.x - 480) / 240;
    total += weight;
    row[0]++;
    row[1] += p.confidence;
    row[2] += weight * ((270 - p.y) / 180);
    row[3] += weight * lateral;
    if (i === ORIGIN + from) continue;
    const a = path[i - 1];
    const pair = a.confidence * p.confidence;
    pairs += pair;
    row[4] -= pair * (p.y - a.y);
    row[5] -= pair * (lateral - abs(a.x - 480) / 240);
  }
  if (!total) return row;
  const length = to - from;
  row[1] /= row[0];
  row[0] /= length;
  row[8] = row[2] / length;
  row[2] /= total;
  row[3] /= total;
  pairs = max(1e-8, pairs);
  row[4] = row[4] / pairs / 40;
  row[5] = row[5] / pairs * 6;
  for (let i = ORIGIN + from + 1; i < ORIGIN + to; i++) {
    const p = path[i], a = path[i - 1];
    const pair = a.confidence * p.confidence / pairs;
    row[6] += pair * norm(p.x - a.x, p.y - a.y);
    row[7] += pair * abs(p.x - a.x);
  }
  row[6] /= 40;
  row[7] /= 40;
  return row;
}

/** Ridge fit with u = t / (1 + depth*t). Eliminate the columns shared by x and y. */
function solve(path: Peak[], center: number, depth: number, weights: Float64Array, x: Float64Array, y: Float64Array) {
  let a = 1e-5, b = 0, c = 0, d = 1e-5, e = 0, f = 1e-5;
  let sx = 0, sux = 0, sy = 0, suy = 0, svy = 0;
  for (let j = 0; j < weights.length; j++) {
    const t = j - 5, p = path[center + t];
    const u = t / (1 + depth * t), v = u * t;
    const w = weights[j];
    a += w;
    b += w * u;
    c += w * v;
    d += w * u * u;
    e += w * u * v;
    f += w * v * v;
    sx += w * (p.x - 480);
    sux += w * u * (p.x - 480);
    sy += w * (p.y - 270);
    suy += w * u * (p.y - 270);
    svy += w * v * (p.y - 270);
  }
  const aa = d - b * b / a, bb = e - b * c / a, cc = f - c * c / a;
  const first = suy - b * sy / a, second = svy - c * sy / a;
  x[1] = (sux - b * sx / a) / aa;
  x[0] = (sx - b * x[1]) / a;
  y[2] = (second - bb * first / aa) / (cc - bb * bb / aa);
  y[1] = (first - bb * y[2]) / aa;
  y[0] = (sy - b * y[1] - c * y[2]) / a;
}

function horizontal(path: Peak[], first: number) {
  let value = 0, sum = 0;
  for (let i = first; i < first + 5; i++) {
    const pair = path[i].confidence * path[i + 1].confidence;
    sum += pair;
    value += pair * abs(path[i + 1].x - path[i].x);
  }
  return value / max(1e-6, sum);
}

// These time weights are independent of which observations are present.
const IMPORTANCE = Array.from({ length: 11 }, (_, i) =>
  CENTERS.map((center, j) => exp(-.5 * sq((i + 1 - center) / (j === 0 ? 4.5 : 2.4)))));
const NORMALIZATION = CENTERS.map((_, j) => IMPORTANCE.reduce((sum, row) => sum + row[j], 0));

/** Robust one-second fits at five depths, pooled around three possible flight times. */
function arcs(path: Peak[], lo: number, hi: number) {
  const result = CENTERS.map(() => new Float64Array(9));
  const weights = new Float64Array(11), losses = new Float64Array(DEPTHS.length);
  const x = new Float64Array(2), y = new Float64Array(3);
  for (let center = 1; center <= 11; center++) {
    if (center - 5 < lo || center + 5 > hi) continue;
    const mid = center + ORIGIN;
    let count = 0, confidence = 0, denominator = 0;
    for (let i = mid - 5; i <= mid + 5; i++) {
      if (path[i] !== MISSING) count++;
      confidence += path[i].confidence;
      denominator += sq(path[i].confidence);
    }
    if (count < 6) continue;
    confidence /= 11;
    denominator = max(1e-6, denominator);
    const values = new Float64Array(8);
    for (let m = 0; m < DEPTHS.length; m++) {
      const depth = DEPTHS[m];
      for (let j = 0; j < 11; j++) weights[j] = sq(path[mid + j - 5].confidence);
      let loss = 0;
      // Reweight residuals once to suppress spurious detections.
      for (let pass = 0; pass < 2; pass++) {
        solve(path, mid, depth, weights, x, y);
        for (let j = 0; j < 11; j++) {
          const t = j - 5, p = path[mid + t];
          const u = t / (1 + depth * t);
          const error = sq(x[0] + x[1] * u - (p.x - 480)) +
            sq(y[0] + y[1] * u + y[2] * (u * t) - (p.y - 270));
          if (pass === 0) weights[j] = sq(p.confidence) / (1 + error / 110);
          else loss += sq(p.confidence) * min(error, 400);
        }
      }
      const acceleration = 2 * (y[2] - depth * y[1]);
      losses[m] = loss / denominator + 5 * sq(max(0, 1 - acceleration)) + sq(max(0, acceleration - 13));
      if (depth === 0) {
        values[3] = -y[1] / 35;
        values[4] = abs(x[1]) / 35;
        values[5] = min(3, max(-2, acceleration / 6));
        values[6] = -Math.sign(x[0]) * x[1] / 35;
      }
    }
    const best = min(...losses);
    let sum = 0;
    for (let m = 0; m < DEPTHS.length; m++) {
      const likelihood = exp((best - losses[m]) / 13);
      values[0] += likelihood * (DEPTHS[m] / .09);
      sum += likelihood;
    }
    values[0] /= sum;
    values[1] = Math.tanh((losses[0] - losses[losses.length - 1]) / 45);
    values[2] = (horizontal(path, mid - 5) - horizontal(path, mid)) / 25;
    values[7] = exp(-best / 75);
    for (let j = 0; j < result.length; j++) {
      const weight = values[7] * confidence * IMPORTANCE[center - 1][j];
      result[j][0] += weight;
      for (let v = 0; v < values.length; v++) result[j][v + 1] += weight * values[v];
    }
  }
  for (let j = 0; j < result.length; j++) {
    const denominator = max(.05, result[j][0]);
    for (let v = 1; v <= 8; v++) result[j][v] /= denominator;
    result[j][0] /= NORMALIZATION[j];
  }
  return result;
}

export function trajectoryFeatures(
  anchor: number,
  shift: 0 | 5,
  peaks: ReadonlyMap<number, Float32Array>,
  start: number,
  end: number,
) {
  const origin = roundEven(anchor * 10) + shift;
  const out = new Float64Array(TRAJECTORY_COLUMNS);
  out[0] = 1;
  // Keep only the contiguous run containing the nearest legal anchor.
  let lo = FIRST, hi = LAST;
  while (lo <= hi && (origin + lo - 1) / 10 < start) lo++;
  while (lo <= hi && (origin + hi + 1) / 10 >= end) hi--;
  if (lo > hi) return out;
  const center = min(hi, max(lo, 0));
  if (!peaks.has(origin + center)) return out;
  for (let i = center - 1; i >= lo; i--) {
    if (!peaks.has(origin + i)) { lo = i + 1; break; }
  }
  for (let i = center + 1; i <= hi; i++) {
    if (!peaks.has(origin + i)) { hi = i - 1; break; }
  }

  // A pair of missing observations starts the second-order tracker.
  const observations: Peak[][] = Array.from({ length: LAST - FIRST + 3 }, () => Array(STATES).fill(MISSING));
  for (let i = lo; i <= hi; i++) {
    const points = peaks.get(origin + i);
    if (points?.length !== 36) throw new Error("Expected 12 ball peaks");
    for (let j = 0; j < STATES - 1; j++) {
      const x = points[3 * j], y = points[3 * j + 1], confidence = points[3 * j + 2];
      if (!(x >= 0 && x <= 960 && y >= 0 && y <= 540 && confidence >= 0 && confidence <= 1)) {
        throw new Error("Ball peak out of bounds");
      }
      observations[i - FIRST + 2][j + 1] = { x, y, confidence };
    }
  }
  const path = track(observations);
  let count = 0;
  for (let i = ORIGIN - 4; i < ORIGIN + 16; i++) if (path[i] !== MISSING) count++;
  if (count < 3) return out;
  const phases = EDGES.slice(1).map((limit, i) => phase(path, EDGES[i], limit));
  const early = phase(path, -2, 5), late = phase(path, 6, 13), flight = phase(path, 0, 12);
  const fits = arcs(path, lo, hi);
  out.set([
    0, fits[0][1], fits[0][2], flight[4], flight[5], early[6] - late[6],
    early[7] - late[7], late[1] - early[1], late[2] - early[2], early[3] - late[3],
    early[4] + late[4], phases[2][2] - phases[4][2],
  ]);
  for (let i = 0; i < phases.length; i++) out.set(phases[i], 12 + 9 * i);
  // The central fit's depth and trend already appear in the prefix.
  out[66] = fits[0][0];
  out.set(fits[0].subarray(3), 67);
  out.set(fits[1], 73);
  out.set(fits[2], 82);
  for (let i = 0; i < out.length; i++) out[i] = Math.fround(out[i]);
  return out;
}
