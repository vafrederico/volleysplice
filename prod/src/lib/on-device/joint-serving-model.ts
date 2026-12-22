import { TRAJECTORY_COLUMNS, trajectoryFeatures } from "./joint-trajectory.ts";
import type { PlayerObservation } from "./player-switch-model.ts";

export { jointBallTicks } from "./joint-trajectory.ts";

const FRAME = 36;
const FORMATION_COLUMNS = 8 * FRAME;
const PHASE_EDGES = [-6, -2, 1, 4, 7];
const HEAD_COLUMNS = 2 * (FORMATION_COLUMNS + TRAJECTORY_COLUMNS);
export const JOINT_SERVING_COLUMNS = FORMATION_COLUMNS + 2 * TRAJECTORY_COLUMNS;
export const PRIMARY_CUTOFF = 0.8525897879388634;
export const FALLBACK_CUTOFF = 0.8713402639200895;

const { abs, min, max, exp, ceil, fround } = Math;
type HeadBytes = Uint8Array | ArrayBuffer;
type FormationInput = {
  people: readonly PlayerObservation[];
  sampleCount: number;
  gridStart: number;
  starts: readonly number[] | Float64Array;
  start: number;
  end: number;
  checkCancelled?: () => void;
};

type JointServingInput = FormationInput & {
  peaks: ReadonlyMap<number, Float32Array>;
  primary: HeadBytes;
  fallback: HeadBytes;
};

function formation(people: readonly PlayerObservation[], first: number, end: number) {
  const out = new Float64Array(FRAME);
  const n = end - first;
  if (!n) return out;
  // Map 960 x 540 observations back to the 224 x 96 detector crop.
  const scale = 224 / 960;
  const x = new Float64Array(n), y = new Float64Array(n), h = new Float64Array(n);
  const near = new Float64Array(n), center = new Float64Array(n);
  const span = new Float64Array(n), weight = new Float64Array(n);
  let ySum = 0, minX = Infinity, maxX = -Infinity;
  out[0] = n;
  out[3] = out[5] = out[7] = Infinity;
  for (let j = 0; j < n; j++) {
    const p = people[first + j];
    x[j] = ((p.left + p.right) * .5 * scale - 112) / 96;
    y[j] = (p.bottom * scale - 30) / 96;
    h[j] = (p.bottom - p.top) * scale / 96;
    span[j] = min(2, max(0, (p.right - p.left) / (p.bottom - p.top)));
    const depth = .64 * y[j] + .36 * h[j];
    near[j] = 1 / (1 + exp(-(depth - .49) * 20));
    center[j] = exp(-4 * x[j] * x[j]);
    ySum += y[j];
    minX = min(minX, x[j]);
    maxX = max(maxX, x[j]);
    out[1] += p.confidence;
    out[2] = max(out[2], y[j]);
    out[3] = min(out[3], y[j]);
    out[4] = max(out[4], h[j]);
    out[5] = min(out[5], h[j]);
    out[6] = max(out[6], depth);
    out[7] = min(out[7], depth);
    out[9] += abs(x[j]);
    out[11] += span[j];
  }
  out[8] = maxX - minX;
  out[9] /= n;
  out[11] /= n;
  for (let j = 0; j < n; j++) {
    const d = y[j] - ySum / n;
    out[10] += d * d;
  }
  out[10] = Math.sqrt(out[10] / n);

  // Two blocks of spatial moments, weighted by near/far membership.
  for (const b of [12, 24]) {
    for (let j = 0; j < n; j++) {
      const w = (b === 12 ? near[j] : 1 - near[j]) * people[first + j].confidence;
      weight[j] = w;
      out[b] += w;
      out[b + 1] += w * center[j];
      out[b + 10] = max(out[b + 10], w * y[j]);
      out[b + 11] = max(out[b + 11], w * h[j]);
    }
    const divisor = max(.5, out[b]);
    let meanX = 0;
    for (let j = 0; j < n; j++) {
      const m = weight[j] / divisor;
      meanX += m * x[j];
      out[b + 2] += m * y[j];
      out[b + 3] += m * h[j];
      out[b + 4] += m * abs(x[j]);
      out[b + 5] += m * span[j];
      out[b + 6] += m * y[j] * center[j];
      out[b + 7] += m * y[j] * abs(x[j]);
    }
    for (let j = 0; j < n; j++) {
      const m = weight[j] / divisor;
      out[b + 8] += m * abs(y[j] - out[b + 2]);
      out[b + 9] += m * abs(x[j] - meanX);
    }
  }
  return out;
}

/** Pool on the 2 Hz clock. Empty ticks count toward the phase mean. */
export function playerFormationRows({
  people, sampleCount, gridStart, starts, start, end, checkCancelled,
}: FormationInput) {
  if (!Number.isSafeInteger(sampleCount) || sampleCount < 0 || !Number.isFinite(gridStart) ||
      !Number.isFinite(start) || !Number.isFinite(end) || !(end > start)) {
    throw new Error("Invalid player time grid");
  }
  // Exclude the first in-window tick because its motion predecessor lies outside the trim.
  const first = max(0, ceil((start - gridStart) * 2)) + 1;
  const limit = min(sampleCount, ceil((end - gridStart) * 2));
  const offsets = new Int32Array(sampleCount + 1);
  let previous = -1;
  for (const p of people) {
    const tick = Math.round((p.time - gridStart) * 2);
    if (!(p.right > p.left && p.bottom > p.top && p.confidence >= 0 && p.confidence <= 1 &&
        tick >= 0 && tick < sampleCount && tick >= previous)) throw new Error("Invalid player observation");
    previous = tick;
    offsets[tick + 1]++;
  }
  for (let i = 1; i <= sampleCount; i++) offsets[i] += offsets[i - 1];
  const frames: (Float64Array | undefined)[] = Array(sampleCount);
  return Array.from(starts, anchor => {
    checkCancelled?.();
    const row = new Float64Array(FORMATION_COLUMNS);
    const origin = ceil((anchor - gridStart) * 2 - .5);
    for (let phase = 0; phase < 4; phase++) {
      const base = phase * FRAME;
      const lo = max(first, origin + PHASE_EDGES[phase]);
      const hi = min(limit, origin + PHASE_EDGES[phase + 1]);
      if (lo >= hi) continue;
      for (let tick = lo; tick < hi; tick++) {
        const f = frames[tick] ??= formation(people, offsets[tick], offsets[tick + 1]);
        for (let k = 0; k < FRAME; k++) row[base + k] += f[k];
      }
      for (let k = 0; k < FRAME; k++) row[base + k] /= hi - lo;
    }
    for (let k = 0; k < FRAME; k++) {
      row[4 * FRAME + k] = row[FRAME + k] - row[k];
      row[5 * FRAME + k] = row[2 * FRAME + k] - row[FRAME + k];
      row[6 * FRAME + k] = row[3 * FRAME + k] - row[2 * FRAME + k];
      row[7 * FRAME + k] = row[2 * FRAME + k] - row[k];
    }
    // Training rounded the means and their differences independently to float32.
    for (let k = 0; k < row.length; k++) row[k] = fround(row[k]);
    return row;
  });
}

function readHead(bytes: HeadBytes) {
  if (bytes.byteLength !== (1 + 3 * HEAD_COLUMNS) * 8) throw new Error("Invalid serving head size");
  const view = bytes instanceof Uint8Array
    ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    : new DataView(bytes);
  const parameters = Float64Array.from({ length: bytes.byteLength / 8 }, (_, i) => view.getFloat64(i * 8));
  const mean = parameters.subarray(1, 1 + HEAD_COLUMNS);
  const scale = parameters.subarray(1 + HEAD_COLUMNS, 1 + 2 * HEAD_COLUMNS);
  const weights = parameters.subarray(1 + 2 * HEAD_COLUMNS);
  if (!parameters.every(Number.isFinite) || !scale.every(value => value > 0)) {
    throw new Error("Invalid serving head parameters");
  }
  return { intercept: parameters[0], mean, scale, weights };
}

/** Centered one-based midrank, with 0 for a singleton. */
export function jointMidrank(sorted: Float64Array, value: number) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  const first = lo;
  hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] <= value) lo = mid + 1;
    else hi = mid;
  }
  return (first + lo) * .5 / sorted.length - .5;
}

export function jointHeadScores(raw: Float64Array, weights: HeadBytes, shift: 0 | 5, checkCancelled?: () => void) {
  const head = readHead(weights);
  const scores = new Float64Array(raw.length / JOINT_SERVING_COLUMNS).fill(head.intercept);
  const sorted = new Float64Array(scores.length);
  function term(column: number, value: number) {
    const z = (value - head.mean[column]) / head.scale[column];
    return max(-4, min(4, z)) * head.weights[column];
  }
  function addBlock(offset: number, modelOffset: number, width: number) {
    for (let k = 0; k < width; k++) {
      checkCancelled?.();
      const column = modelOffset + k;
      for (let i = 0; i < sorted.length; i++) sorted[i] = raw[i * JOINT_SERVING_COLUMNS + offset + k];
      sorted.sort();
      for (let i = 0; i < scores.length; i++) {
        const value = raw[i * JOINT_SERVING_COLUMNS + offset + k];
        scores[i] += term(column, value) + term(column + width, jointMidrank(sorted, value));
      }
    }
  }
  addBlock(0, 0, FORMATION_COLUMNS);
  addBlock(FORMATION_COLUMNS + (shift ? TRAJECTORY_COLUMNS : 0), 2 * FORMATION_COLUMNS, TRAJECTORY_COLUMNS);
  for (let i = 0; i < scores.length; i++) scores[i] = 1 / (1 + exp(-scores[i]));
  return scores;
}

export function combineJointScores(primary: Float64Array, fallback: Float64Array) {
  const accepted: boolean[] = [];
  const near = primary.map((a, i) => {
    const b = fallback[i];
    const usePrimary = max(a, 1 - a) >= PRIMARY_CUTOFF;
    const useFallback = !usePrimary && max(b, 1 - b) >= FALLBACK_CUTOFF;
    accepted.push(usePrimary || useFallback);
    return useFallback ? b : a;
  });
  return { near, accepted };
}

/** Both classifiers rank all starts, even when the primary classifier is confident. */
export function predictJointServing(input: JointServingInput) {
  const { starts, peaks, start, end, primary, fallback, checkCancelled } = input;
  checkCancelled?.();
  const rawFeatures = new Float64Array(starts.length * JOINT_SERVING_COLUMNS);
  const rows = playerFormationRows(input);
  for (let i = 0; i < starts.length; i++) {
    checkCancelled?.();
    const base = i * JOINT_SERVING_COLUMNS;
    const ball = base + FORMATION_COLUMNS;
    rawFeatures.set(rows[i], base);
    rawFeatures.set(trajectoryFeatures(starts[i], 0, peaks, start, end), ball);
    rawFeatures.set(trajectoryFeatures(starts[i], 5, peaks, start, end), ball + TRAJECTORY_COLUMNS);
  }
  if (!rawFeatures.every(Number.isFinite)) throw new Error("Non-finite joint serving features");
  const first = jointHeadScores(rawFeatures, primary, 0, checkCancelled);
  const later = jointHeadScores(rawFeatures, fallback, 5, checkCancelled);
  return { rawFeatures, ...combineJointScores(first, later) };
}
