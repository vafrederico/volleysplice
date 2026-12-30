import { roundEven } from "./neural-contract.ts";

export const PLAYER_SWITCH_COLUMNS = 8;
export const PLAYER_SWITCH_THRESHOLD = 0.35;

export type PlayerObservation = {
  time: number;
  top: number;
  bottom: number;
  left: number;
  right: number;
  confidence: number;
  descriptor: Float32Array;
};

export type PlayerGap = {
  leftIndex: number;
  features: Float64Array;
  probability: number;
  selected: boolean;
};

type Rally = { start: number; end: number };
type Profile = {
  team: Float64Array;
  members: Float32Array;
  count: number;
  matches: Map<Profile, Float32Array>;
};
type Box = Omit<PlayerObservation, "time" | "descriptor">;
type CvRuntime = typeof import("@techstark/opencv-js");

const { fround, sqrt, exp, abs, min, max, floor } = Math;
const WIDTH = 224;
const HEIGHT = 96;
const SKY = 30;
const SCALE = 960 / WIDTH;
const GRID = WIDTH * HEIGHT / 16;
const LOGIT_CUTOFF = fround(Math.log(.38 / (1 - .38)));
const EMPTY = new Float32Array(0);

function overlaps(a: Box, b: Box) {
  const w = min(a.right, b.right) - max(a.left, b.left);
  const h = min(a.bottom, b.bottom) - max(a.top, b.top);
  if (w <= 0 || h <= 0) return false;
  const area = (a.right - a.left) * (a.bottom - a.top) + (b.right - b.left) * (b.bottom - b.top);
  return w * h > .4 * (area - w * h);
}

// The graph emits five 56 x 24 planes in channel-first order.
function playerBoxes(output: Float32Array) {
  if (output.length !== GRID * 5) throw new Error("Unexpected player output shape");
  const proposals: Box[] = [];
  for (let i = 0; i < GRID; i++) {
    const logit = output[i];
    if (!Number.isFinite(logit) || logit <= LOGIT_CUTOFF) continue;
    const x = (i % 56 + .5 + output[GRID + i]) * 4;
    const y = (floor(i / 56) + .5 + output[2 * GRID + i]) * 4;
    const dx = output[3 * GRID + i] * 6;
    const dy = output[4 * GRID + i] * 15;
    const left = max(0, x - dx), right = min(WIDTH, x + dx);
    const top = max(0, y - dy), bottom = min(HEIGHT, y + dy);
    if (![left, right, top, bottom].every(Number.isFinite)) continue;
    if ((right - left) * SCALE <= 10 || (bottom - top) * SCALE <= 45 ||
        abs((left + right) * .5 * SCALE - 480) >= 415) continue;
    proposals.push({ top, bottom, left, right, confidence: sqrt(1 / (1 + exp(-logit))) });
  }
  proposals.sort((a, b) => b.confidence - a.confidence);
  const boxes: Box[] = [];
  for (const proposal of proposals) {
    if (!boxes.some(other => overlaps(proposal, other))) boxes.push(proposal);
    if (boxes.length === 20) break;
  }
  return boxes;
}

/** Decode one frame in 960 x 540 coordinates. Only switches need the BGR crop. */
export function decodePlayers(output: Float32Array, time: number, bgr?: Uint8Array, cv?: CvRuntime): PlayerObservation[] {
  const boxes = playerBoxes(output);
  const people: PlayerObservation[] = boxes.map(({ top, bottom, left, right, confidence }) => ({
    time, top: (top + SKY) * SCALE, bottom: (bottom + SKY) * SCALE,
    left: left * SCALE, right: right * SCALE, confidence, descriptor: EMPTY,
  }));
  if (!bgr || !people.length) return people;
  if (!cv || bgr.length !== WIDTH * HEIGHT * 3) throw new Error("Invalid player appearance input");
  addAppearance(people, bgr, cv, boxes);
  return people;
}

export function addAppearance(people: PlayerObservation[], bgr: Uint8Array, cv: CvRuntime, original?: Box[]) {
  const image = cv.matFromArray(HEIGHT, WIDTH, cv.CV_8UC3, bgr);
  const patch = new cv.Mat(), tiny = new cv.Mat();
  try {
    for (let i = 0; i < people.length; i++) {
      const box = people[i];
      const { top, bottom, left, right } = original?.[i] ?? {
        top: max(0, box.top / SCALE - SKY), bottom: min(HEIGHT, box.bottom / SCALE - SKY),
        left: max(0, box.left / SCALE), right: min(WIDTH, box.right / SCALE),
      };
      const x = floor(left), y = floor(top);
      const roi = image.roi(new cv.Rect(x, y, floor(right) - x, floor(bottom) - y));
      try {
        cv.resize(roi, patch, new cv.Size(40, 80), 0, 0, cv.INTER_LINEAR);
      } finally { roi.delete(); }
      cv.resize(patch, tiny, new cv.Size(16, 32), 0, 0, cv.INTER_AREA);
      people[i].descriptor = describePlayer(tiny.data);
    }
  } finally {
    tiny.delete();
    patch.delete();
    image.delete();
  }
}

const REGIONS = [5, 11, 16, 23];
const REGION_WEIGHT = Float32Array.from([.34, .26, .26, .14], value => sqrt(fround(value)));
const ROOT_COUNTS = Float32Array.from({ length: 211 }, (_, i) => sqrt(i / 210));
// OpenCV byte HSV uses a fixed-point reciprocal and hue in [0,180).
const SAT_SCALE = Int32Array.from({ length: 256 }, (_, i) => i && roundEven(255 * 4096 / i));
const HUE_SCALE = Int32Array.from({ length: 256 }, (_, i) => i && roundEven(180 * 4096 / (6 * i)));

/** Hellinger histograms of color, brightness and edge strength in four clothing regions. */
export function describePlayer(bgr: Uint8Array) {
  if (bgr.length !== 16 * 32 * 3) throw new Error("Expected a 16 x 32 BGR patch");
  const hist = new Float32Array(128);
  const above = new Uint8Array(10);
  for (let region = 0; region < REGIONS.length; region++) {
    const offset = region * 32;
    for (let row = 0; row < 7; row++) {
      let p = ((REGIONS[region] + row) * 16 + 3) * 3;
      let left = 0;
      for (let x = 0; x < 10; x++) {
        const b = bgr[p++], g = bgr[p++], r = bgr[p++];
        const v = max(r, g, b), d = v - min(r, g, b);
        const saturation = (d * SAT_SCALE[v] + 2048) >> 12;
        let color = floor(v / 43);
        if (saturation >= 57 && v >= 54) {
          const raw = v === r ? g - b : v === g ? b - r + 2 * d : r - g + 4 * d;
          const h = (raw * HUE_SCALE[d] + 2048) >> 12;
          color = 6 + floor(((h + 187) % 180) / 15);
        }
        const gray = (3735 * b + 19235 * g + 9798 * r + 16384) >> 15;
        const dx = x === 0 ? 0 : abs(gray - left);
        const dy = row === 0 ? 0 : abs(gray - above[x]);
        above[x] = left = gray;
        const w = min(x + 1, 10 - x);
        hist[offset + color] += w;
        hist[offset + 18 + floor(v / 32)] += w;
        hist[offset + 26 + min(floor((dx + dy) / 18), 5)] += w;
      }
    }
    for (let i = 0; i < 32; i++) {
      const scale = fround(i < 18 ? .78 : i < 26 ? .55 : .30);
      hist[offset + i] = fround(scale * ROOT_COUNTS[hist[offset + i]]) * REGION_WEIGHT[region];
    }
  }
  return hist;
}

// Match the float32 accumulation and normalization of the Android classifier.
function dot(a: Float32Array, b: Float32Array) {
  let sum = 0;
  for (let i = 0; i < 128; i++) sum = fround(sum + fround(a[i] * b[i]));
  return sum;
}

// Store each histogram bin contiguously over the gallery. One query bin
// updates all target scores, preserving Android's float32 operation order.
function transpose(rows: Float32Array[]) {
  const bins = new Float32Array(128 * rows.length);
  for (let i = 0; i < rows.length; i++) {
    for (let k = 0; k < 128; k++) bins[k * rows.length + i] = rows[i][k];
  }
  return bins;
}

function similarities(
  query: Float32Array, bins: Float32Array, scores: Float32Array, offset = 0, stride = 1,
) {
  scores.fill(0);
  const n = scores.length;
  for (let k = 0; k < 128; k++) {
    const value = query[offset + k * stride];
    if (!value) continue;
    const first = k * n;
    for (let j = 0; j < n; j++) scores[j] += fround(value * bins[first + j]);
  }
}

function normalize({ descriptor }: PlayerObservation) {
  if (descriptor.length !== 128) throw new Error("Missing player appearance");
  const norm = max(fround(1e-6), fround(sqrt(dot(descriptor, descriptor))));
  const result = new Float32Array(128);
  for (let i = 0; i < 128; i++) result[i] = descriptor[i] / norm;
  return result;
}

function percentile(sorted: Float64Array, q: number) {
  const pos = q * (sorted.length - 1);
  const i = floor(pos);
  return sorted[i] + (pos - i) * (sorted[min(i + 1, sorted.length - 1)] - sorted[i]);
}

function profiles(people: readonly PlayerObservation[], rallies: readonly Rally[], checkCancelled?: () => void) {
  const depths = Float64Array.from(people, (p, i) => {
    if (!Number.isFinite(p.time) || (i > 0 && people[i - 1].time > p.time)) {
      throw new Error("Player observations must be in timestamp order");
    }
    return fround(fround(p.bottom) - fround(fround(.36) * fround(p.top)));
  });
  const sorted = depths.slice().sort();
  const low = percentile(sorted, .30), high = percentile(sorted, .70);
  const spread = max(38, high - low);
  const weights = depths.map((depth, i) => {
    const near = min(1, max(0, .5 + (depth - (low + high) / 2) / spread));
    const confidence = fround(people[i].confidence);
    return near * fround(confidence * confidence);
  });

  // Fixed-size appearance gallery over the entire recording, no persistent IDs.
  const count = min(256, people.length);
  const step = (people.length - 1) / max(1, count - 1);
  const gallery = transpose(Array.from({ length: count }, (_, i) =>
    normalize(people[i === count - 1 ? people.length - 1 : floor(i * step)])));
  const scores = new Float32Array(count);
  let first = 0, last = 0;
  return rallies.map(({ start, end }, index): Profile | null => {
    checkCancelled?.();
    if (!Number.isFinite(start) || !Number.isFinite(end) || start >= end ||
        (index > 0 && (rallies[index - 1].start > start || rallies[index - 1].end > end))) {
      throw new Error("Invalid player matching windows");
    }
    while (first < people.length && people[first].time < start - 3) first++;
    while (last < people.length && people[last].time <= end + 3) last++;
    let total = 0;
    for (let i = first; i < last; i++) total += weights[i];
    if (total < .25) return null;
    const team = new Float64Array(count);
    const members: Float32Array[] = [];
    for (let i = first; i < last; i++) {
      const w = weights[i];
      if (w <= 0) continue;
      checkCancelled?.();
      const person = normalize(people[i]);
      if (w > .12) members.push(person);
      similarities(person, gallery, scores);
      for (let j = 0; j < count; j++) {
        const similarity = fround(exp(8 * fround(scores[j] - 1)));
        team[j] += w * similarity;
      }
    }
    let norm2 = 0;
    for (let j = 0; j < count; j++) {
      team[j] /= total;
      norm2 += team[j] * team[j];
    }
    const norm = max(1e-6, sqrt(norm2));
    for (let j = 0; j < count; j++) team[j] /= norm;
    return { team, count: members.length, members: transpose(members), matches: new Map() };
  });
}

// Neighboring gaps reuse these same pairs, often in both directions. Retain
// only the best match per member rather than a matrix of pairwise similarities.
function matches(a: Profile, b: Profile, checkCancelled?: () => void) {
  const saved = a.matches.get(b);
  if (saved) return saved;
  const fromA = new Float32Array(a.count);
  const fromB = new Float32Array(b.count);
  const scores = new Float32Array(b.count);
  for (let i = 0; i < a.count; i++) {
    checkCancelled?.();
    similarities(a.members, b.members, scores, i, a.count);
    let best = 0;
    for (let j = 0; j < b.count; j++) {
      const similarity = scores[j];
      best = max(best, similarity);
      fromB[j] = max(fromB[j], similarity);
    }
    fromA[i] = best;
  }
  a.matches.set(b, fromA);
  b.matches.set(a, fromB);
  return fromA;
}

function bestMatches(endpoint: Profile, group: Profile[], checkCancelled?: () => void) {
  const best = new Float32Array(endpoint.count);
  for (let i = 1; i < group.length; i++) {
    const values = matches(endpoint, group[i], checkCancelled);
    for (let j = 0; j < best.length; j++) best[j] = max(best[j], values[j]);
  }
  return best;
}

function support(own: Profile[], other: Profile[], checkCancelled?: () => void) {
  let margin = 0, wins = 0;
  const same = bestMatches(own[0], own, checkCancelled);
  const opposite = bestMatches(own[0], other, checkCancelled);
  for (let i = 0; i < same.length; i++) {
    const diff = fround(same[i] - opposite[i]);
    margin += diff;
    if (diff > fround(.02)) wins++;
  }
  return { margin: margin / same.length, wins: wins / same.length };
}

function meanWithoutEndpoint(rows: Profile[]) {
  const mean = new Float64Array(rows[0].team.length);
  for (let i = 1; i < rows.length; i++) {
    for (let j = 0; j < mean.length; j++) mean[j] += rows[i].team[j];
  }
  for (let j = 0; j < mean.length; j++) mean[j] /= rows.length - 1;
  return mean;
}

function contrast(before: Profile[], after: Profile[], checkCancelled?: () => void) {
  // Estimate the direction of change without the adjacent pair. Test that pair independently.
  const a = meanWithoutEndpoint(before), b = meanWithoutEndpoint(after);
  let distance = 0, agreement = 0, adjacent2 = 0;
  for (let j = 0; j < a.length; j++) {
    const direction = a[j] - b[j];
    const adjacent = before[0].team[j] - after[0].team[j];
    distance += direction * direction;
    agreement += direction * adjacent;
    adjacent2 += adjacent * adjacent;
  }
  let noise = 0, endpoint = Infinity, weakest = Infinity;
  for (const rows of [before, after]) {
    const own = rows === before ? a : b;
    const other = rows === before ? b : a;
    let sq = 0;
    for (let i = 0; i < rows.length; i++) {
      const team = rows[i].team;
      let projection = 0;
      for (let j = 0; j < team.length; j++) {
        const diff = team[j] - own[j];
        sq += diff * diff;
        projection += (team[j] - (a[j] + b[j]) / 2) * (own[j] - other[j]);
      }
      if (!i) endpoint = min(endpoint, projection);
      weakest = min(weakest, projection);
    }
    noise += sq / rows.length / 2;
  }
  const scale = distance + noise + 1e-4;
  const values = new Float64Array([
    distance / scale, agreement / scale, 2 * endpoint / scale, 2 * weakest / scale,
    agreement / sqrt((distance + 1e-5) * (adjacent2 + 1e-5)), sqrt(distance), 0, 0,
  ]);
  const supported = (rows: Profile[]) => rows[0].count && rows.some((row, i) => i > 0 && row.count);
  if (supported(before) && supported(after)) {
    const x = support(before, after, checkCancelled);
    const y = support(after, before, checkCancelled);
    values[6] = (x.margin + y.margin) / 2;
    values[7] = min(x.wins, y.wins);
  }
  return values;
}

// Frozen side-switch-player-appearance-v1/tiny-fp32 in contrast() feature order.
const BIAS = -4.166990219062486;
const IMPUTE = [
  0.6542751549191079, 0.040876145852492496, -0.3707526284038594, -0.44314767095335617,
  0.1616837739193842, 0.23609982536433616, 0.0019693011417984962, 0.04395604395604396,
];
const MEAN = [
  0.6238129329862603, 0.11166872579966318, -0.3150869032212021, -0.4185324561215343,
  0.1464312276046237, 0.2851889350883032, 0.0072176817547097835, 0.10872152855076925,
];
const STD = [
  0.20944482339961595, 0.35797529330110334, 0.49262421018633323, 0.4143613802469383,
  0.4823655764506155, 0.20113510542385052, 0.01746354210712138, 0.18898768883119793,
];
const WEIGHTS = [
  0.22033433972342292, 0.19608316497159115, 0.26553067251651286, 0.32332683212161695,
  0.19094182148510452, 0.28818229524670563, 0.6855636365909694, 0.7079833330388434,
];

/** Empty means insufficient evidence. A nonempty result with no selected gaps means no switches. */
export function scorePlayerSwitches(
  people: readonly PlayerObservation[],
  ranges: readonly Rally[],
  checkCancelled?: () => void,
): PlayerGap[] {
  checkCancelled?.();
  if (!people.length || ranges.length < 4) return [];
  const teams = profiles(people, ranges, checkCancelled);
  const result: PlayerGap[] = [];
  for (let i = 2; i < ranges.length - 1; i++) {
    checkCancelled?.();
    if (ranges[i - 1].end >= ranges[i].start || !teams[i - 1] || !teams[i]) continue;
    const before = teams.slice(max(0, i - 4), i).reverse().filter(row => row !== null);
    const after = teams.slice(i, i + 4).filter(row => row !== null);
    if (before.length < 2 || after.length < 2) continue;
    const features = contrast(before, after, checkCancelled);
    let logit = BIAS;
    for (let j = 0; j < features.length; j++) {
      if (!Number.isFinite(features[j])) features[j] = IMPUTE[j];
      logit += ((features[j] - MEAN[j]) / STD[j]) * WEIGHTS[j];
    }
    const probability = 1 / (1 + exp(-min(30, max(-30, logit))));
    result.push({ leftIndex: i - 1, features, probability, selected: probability >= PLAYER_SWITCH_THRESHOLD });
  }
  return result;
}
