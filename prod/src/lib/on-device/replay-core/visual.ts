import type { Mat } from "@techstark/opencv-js";
import { sampleBackground } from "./background";
import { clip, Grid, quantile, range, rank, type Cv, type Detection, type Samples } from "./grid";
import type { FarView } from "./roster";
import { half, overlap, decodeBatch, poseCandidates } from "../replay-pose";
import { farGamma, normalizedHalf } from "../replay-gpu";

function appearance(hsv: Uint8Array, gray: Uint8Array) {
  const result = new Float32Array(128);
  for (const [band, y] of [5, 11, 16, 23].entries()) {
    const offset = band * 32;
    for (let row = y; row < y + 7; row++)
      for (let x = 3; x < 13; x++) {
        const i = row * 16 + x,
          h = hsv[i * 3],
          s = hsv[i * 3 + 1],
          v = hsv[i * 3 + 2],
          w = Math.min(x - 2, 13 - x);
        const gradient =
          (x === 3 ? 0 : Math.abs(gray[i] - gray[i - 1])) +
          (row === y ? 0 : Math.abs(gray[i] - gray[i - 16]));
        result[offset + (s < 57 || v < 54 ? Math.floor(v / 43) : 6 + Math.floor(((h + 7) % 180) / 15))] += w;
        result[offset + 18 + (v >> 5)] += w;
        result[offset + 26 + Math.min(5, Math.floor(gradient / 18))] += w;
      }
    for (let j = 0; j < 32; j++)
      result[offset + j] =
        Math.sqrt((result[offset + j] / 210) * [0.34, 0.26, 0.26, 0.14][band]) *
        (j < 18 ? 0.78 : j < 26 ? 0.55 : 0.3);
  }
  return result;
}
function landmarks(cv: Cv, image: Mat, box: Float32Array, q: Float32Array) {
  const h = Math.max(18, box[3] - box[1]),
    points = new Float32Array(10 * 64 * 2);
  const extent = [
    [0.105, 0.085],
    [0.17, 0.13],
    [0.15, 0.1],
    [0.15, 0.09],
    [0.074, 0.096],
    [0.074, 0.096],
    [0.05, 0.095],
    [0.05, 0.095],
    [0.07, 0.053],
    [0.07, 0.053],
  ];
  for (const axis of [0, 1]) {
    const v = (i: number) => q[i * 3 + axis],
      s = (v(5) + v(6)) / 2,
      b = (v(11) + v(12)) / 2;
    const centers = [
      0.25 * (v(3) + v(4)) + 0.5 * v(0) - axis * 0.04 * h,
      0.7 * s + 0.3 * b,
      0.25 * s + 0.75 * b,
      b,
      0.65 * v(11) + 0.35 * v(13),
      0.65 * v(12) + 0.35 * v(14),
      v(13),
      v(14),
      v(15) + axis * 0.017 * h,
      v(16) + axis * 0.017 * h,
    ];
    centers.forEach((c, i) => {
      for (let j = 0; j < 64; j++)
        points[(i * 64 + j) * 2 + axis] = c + (extent[i][axis] * h * ((axis ? j >> 3 : j % 8) - 3.5)) / 8;
    });
  }
  const map = cv.matFromArray(80, 8, cv.CV_32FC2, points),
    empty = new cv.Mat(),
    patch = new cv.Mat(),
    out = new Float32Array(91);
  try {
    cv.remap(image, patch, map, empty, cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    const pixels = patch.data;
    const values = range(3).map(() => new Float32Array(64));
    const features = new Float64Array(13);
    for (let j = 0; j < 10; j++) {
      features.fill(0);
      for (let i = 0; i < 64; i++) {
        const k = (j * 64 + i) * 3,
          b = pixels[k],
          g = pixels[k + 1],
          r = pixels[k + 2],
          v = (b + g + r) / 3;
        values[0][i] = v / 46;
        values[1][i] = ((r - g) / (v + 60)) * 16;
        values[2][i] = ((b - g) / (v + 60)) * 15;
        if (i >= 8) features[9] += Math.abs(v - values[0][i - 8] * 46) / (56 * 34);
        if (i % 8) features[10] += Math.abs(v - values[0][i - 1] * 46) / (56 * 34);
        features[11] += +(v < 46) / 64;
        features[12] += +(v > 136) / 64;
      }
      for (let c = 0; c < 3; c++) {
        const v = values[c];
        let mean = 0,
          sq = 0,
          inner = 0;
        for (let i = 0; i < 64; i++) {
          mean += v[i] / 64;
          sq += v[i] ** 2 / 64;
          if (i % 8 >= 2 && i % 8 < 6 && i >= 16 && i < 48) inner += v[i] / 16;
        }
        features[c * 3] = mean;
        features[c * 3 + 1] = Math.sqrt(Math.max(0, sq - mean ** 2)) * 0.75;
        features[c * 3 + 2] = inner * 0.65;
      }
      const offset = (j < 4 ? j : 2 + (j >> 1)) * 13;
      for (let k = 0; k < 13; k++) out[offset + k] += clip(features[k], -5, 7) * (j < 4 ? 1 : 0.5);
    }
    return out;
  } finally {
    patch.delete();
    map.delete();
    empty.delete();
  }
}

export function observe(cv: Cv, g: Samples, t: number, frame: Uint8Array, rows: Float32Array, teamSize?: number, far = false) {
  const previous = far ? g.detections[t] : undefined;
  // A zoom often adds nothing. Skip OpenCV and the full-frame copy if
  // every row is already complete and the score order stayed the same.
  if (previous && (previous.length === 20 || !rows[previous.length * 56 + 4]) &&
    previous.every((d, j) => d.crop.length && d.box.every((v, k) => rows[j * 56 + k] === v))) return;
  const sixes = teamSize === 6 || far || (g instanceof Grid && g.p === 12);
  const size = g instanceof Grid ? g.p / 2 : teamSize;
  // The automatic roster also needs torso landmarks on the first sixes pass.
  const detailed = size === undefined || size === 2 || size === 4 || size === 6;
  const image = new cv.Mat(540, 960, cv.CV_8UC3),
    small = new cv.Mat(),
    gray = new cv.Mat(),
    patch = new cv.Mat(),
    crop = new cv.Mat(),
    hsv = new cv.Mat();
  try {
    image.data.set(frame);
    if (!previous) {
      cv.resize(image, small, new cv.Size(256, 144), 0, 0, cv.INTER_AREA);
      cv.cvtColor(small, gray, cv.COLOR_BGR2GRAY);
      g.gray[t] = gray.data.slice();
    }
    const detections: Detection[] = (g.detections[t] = []);
    for (let j = 0; j < 20; j++) {
      const k = j * 56,
        box = rows.slice(k, k + 5);
      if (!(box[4] > 0)) break;
      // Existing detections may move in score order when the zoom adds a player.
      const cached = previous?.find(d => d.box.every((value, i) => value === box[i]));
      if (cached?.crop.length) { detections.push(cached); continue; }
      const pose = rows.slice(k + 5, k + 56);
      const [x, y, r, b] = box.map(Math.trunc);
      const roi = image.roi(new cv.Rect(x, y, r - x, b - y));
      try {
        cv.resize(roi, patch, new cv.Size(40, 80), 0, 0, cv.INTER_LINEAR);
      } finally {
        roi.delete();
      }
      cv.resize(patch, crop, new cv.Size(16, 32), 0, 0, cv.INTER_AREA);
      // Auto-count games only retain the full color crops once sixes is confirmed.
      if (cached) { detections.push({ ...cached, crop: crop.data.slice() }); continue; }
      cv.cvtColor(crop, hsv, cv.COLOR_BGR2HSV);
      cv.cvtColor(crop, gray, cv.COLOR_BGR2GRAY);
      detections.push({
        box,
        pose,
        crop: sixes ? crop.data.slice() : new Uint8Array(0),
        background: detailed && box[4] < 0.35 ? sampleBackground(crop.data) : undefined,
        appearance: appearance(hsv.data, gray.data),
        marks: detailed ? landmarks(cv, image, box, pose) : undefined,
      });
    }
  } finally {
    for (const mat of [image, small, gray, patch, crop, hsv]) mat.delete();
  }
}

function compact(raw: Uint16Array, limit = 180) {
  const n = raw.length / 56,
    scores = raw.subarray(4 * n, 5 * n),
    order = rank(Float32Array.from(scores, (x) => half[x])).slice(0, limit);
  const data = new Uint32Array(1 + n / 2 + 29 * order.length);
  new Uint16Array(data.buffer, 4, n).set(scores);
  for (const id of order) {
    const i = 1 + n / 2 + data[0]++ * 29;
    data[i] = id;
    const row = new Uint16Array(data.buffer, 4 * (i + 1), 56);
    for (let j = 0; j < 56; j++) row[j] = raw[j * n + id];
  }
  return data;
}
type Infer = (name: string, values: Uint16Array, dims: number[]) => Promise<Uint16Array>;
export async function serialPose(cv: Cv, frame: Uint8Array, g: Samples, infer: Infer, far?: FarView) {
  const image = new cv.Mat(540, 960, cv.CV_8UC3);
  image.data.set(frame);
  async function view(x: number, y: number, w: number, h: number, center = false, extra = false) {
    const cols = center ? 960 : 1280,
      rows = center ? 448 : 480,
      size = cols * rows;
    const roi = image.roi(new cv.Rect(x, y, w, h)),
      resized = new cv.Mat();
    try {
      if (extra) {
        const lut = cv.matFromArray(
          1,
          256,
          cv.CV_8UC1,
          farGamma,
        );
        try {
          cv.LUT(roi, lut, roi);
        } finally {
          lut.delete();
        }
      }
      cv.resize(roi, resized, new cv.Size(cols, extra ? 640 : center ? 420 : 480), 0, 0, cv.INTER_LINEAR);
      const input = new Uint16Array(size * 3).fill(normalizedHalf[114]),
        data = resized.data;
      for (let j = 0; j < cols * (center ? 420 : 480); j++)
        for (let c = 0; c < 3; c++)
          input[c * size + j + (center ? 14 * cols : 0)] =
            normalizedHalf[data[(j + (extra ? 128 * cols : 0)) * 3 + 2 - c]];
      return infer(center ? "center.onnx" : "wide.onnx", input, [1, 3, rows, cols]);
    } finally {
      roi.delete();
      resized.delete();
    }
  }
  try {
    const wide = await view(0, 180, 960, 360),
      center = await view(192, 170, 576, 252, true);
    const out = decodeBatch(compact(wide), compact(center), 1, rank);
    const crop = far ?? rosterView(g);
    if (!crop) return out;
    const { x, y, w } = crop;
    const raw = await view(x, y, w, w / 2, false, true);
    return mergeFar(out, compact(raw, 220), crop);
  } finally {
    image.delete();
  }
}

export function rosterView(g: Samples): FarView | undefined {
  if (!(g instanceof Grid) || g.p !== 12) return;
  const anchors = g.anchors.filter(([t, i]) => !g.near[t][i]).map((a) => a[2]);
  if (!anchors.length) throw Error("Sixes requires a far-side player reference.");
  const span = Math.max(...anchors.map(a => a[2])) - Math.min(...anchors.map(a => a[0]));
  const w = Math.min(960, Math.ceil((span + 48) / 32) * 32);
  const x = Math.trunc(clip(quantile(anchors.flatMap(a => [a[0], a[2]])) - w / 2, 0, 960 - w));
  const y = Math.trunc(clip(Math.max(...anchors.map(a => a[3])) + 26 - w / 2, 0, 540 - w / 2));
  return { x, y, w };
}

// The reference merge ranks all 20 slots (including empty ones) before
// taking the best 20. Keep the padding for identical tied-score ordering.
export function originalPoses(detections: Detection[]) {
  const rows = new Float32Array(20 * 56);
  detections.forEach(({ box, pose }, i) => {
    rows.set(box, i * 56);
    rows.set(pose, i * 56 + 5);
  });
  return rows;
}

export function mergeFar(out: Float32Array, data: Uint32Array, { x, y, w }: FarView) {
  const h = w / 2;
  const base: Float32Array[] = range(20).map((i) => out.slice(56 * i, 56 * i + 56)),
    extra: Float32Array[] = [];
  // Lower scores cannot suppress a higher-scoring candidate, and
  // the final merge discards everything below .02.
  for (const raw of poseCandidates(data, 12600, .02, 220, rank)) {
    const r = Float32Array.from(raw, value => half[value]);
    const [cx, cy, rw, rh] = r;
    if (cx - rw / 2 <= 1 || cx + rw / 2 >= 1279) continue;
    r.set([cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2]);
    for (let j = 0; j < 56; j += j < 4 ? 2 : j === 4 ? 1 : 3)
      if (j !== 4) {
        r[j] = x + (r[j] * w) / 1280;
        r[j + 1] = y + h * 0.2 + (r[j + 1] * h) / 640;
      }
    if (
      r[0] <= x + 1 ||
      r[2] >= x + w - 1 ||
      r[1] <= y + h * 0.2 + 1 ||
      r[3] >= y + 0.95 * h - 1 ||
      r[2] - r[0] < 5 ||
      r[3] - r[1] <= 25
    )
      continue;
    if (!extra.some((b) => overlap(b, r) > 0.58)) extra.push(r);
    if (extra.length === 60) break;
  }
  const merged = base.concat(extra.filter((r) => !base.some((b) => overlap(b, r) >= 0.42)));
  rank(merged.map((b) => b[4]))
    .slice(0, 20)
    .forEach((j, i) => out.set(merged[j], i * 56));
  return out;
}
