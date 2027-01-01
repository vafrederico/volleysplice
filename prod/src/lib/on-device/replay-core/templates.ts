import { Grid, clip, dot, norm, quantile, range, softmax, sum, type Ids } from "./grid";
import { trackingGrid, identify, smooth, type Tracking } from "./identity";
import { refine } from "./occlusion";
import { rosterAdjustment } from "./appearance";
import { overlap } from "../replay-pose";
import type { View } from "./finish";

function stripes(crop: Uint8Array) {
  const out: number[] = [];
  for (let k = 0; k < 6; k++) {
    const v: number[] = [],
      rg: number[] = [],
      bg: number[] = [];
    let dx = 0,
      dy = 0;
    for (let j = 0; j < 30; j++) {
      const i = ((k * 5 + 2 + Math.floor(j / 6)) * 16 + 5 + (j % 6)) * 3;
      const b = crop[i],
        g = crop[i + 1],
        r = crop[i + 2];
      v.push((r + g + b) / 3);
      rg.push((r - g) / 7);
      bg.push((b - g) / 7);
      if (j >= 6) dy += Math.abs(v[j] - v[j - 6]);
      if (j % 6) dx += Math.abs(v[j] - v[j - 1]);
    }
    const bands = [v.map((x) => x / 38), rg, bg],
      mean = bands.map((a) => sum(a) / 30);
    out.push(
      ...mean,
      ...bands.map((a, i) => 0.7 * Math.sqrt(sum(a.map((x) => (x - mean[i]) ** 2)) / 30)),
      quantile(v, 0.2) / 40,
      quantile(v, 0.8) / 40,
      dy / 480,
      dx / 500,
    );
  }
  return out;
}
function pooledMarks(g: Grid, tr: Tracking) {
  const { links, valid, width } = tr,
    n = valid.length;
  const raw = new Float32Array(n * 91),
    weights = new Float32Array(n * 7);
  g.detections.forEach((frame, t) =>
    frame.forEach(({ pose, marks }, j) => {
      const k = t * width + j;
      if (!valid[k]) return;
      const q = (i: number) => pose[i * 3 + 2],
        pair = (i: number) => (q(i) + q(i + 1)) / 2;
      const confidence = [
        Math.max(...range(5).map(q)),
        pair(5),
        pair(5),
        pair(11),
        pair(11),
        pair(13),
        pair(15),
      ];
      confidence.forEach((v, i) => (weights[k * 7 + i] = 0.15 + v));
      for (let a = 0; a < 91; a++) raw[k * 91 + a] = marks![a] * weights[k * 7 + Math.floor(a / 13)];
    }),
  );
  const mass = smooth(weights, 7, links),
    features = smooth(raw, 91, links);
  for (let k = 0; k < features.length; k++) features[k] /= Math.max(0.01, mass[Math.floor(k / 13)]);
  return features;
}
function descriptors(g: Grid, tr: Tracking) {
  const n = tr.valid.length;
  const color = new Float32Array(n * 60);
  g.detections.forEach((frame, t) =>
    frame.forEach(({ crop }, j) => color.set(stripes(crop), (t * tr.width + j) * 60)),
  );
  const coarse = trackingGrid(g, "coarse"),
    scale = smooth(new Float32Array(n).fill(1), 1, coarse.links),
    pooled = smooth(color, 60, coarse.links);
  const factor = [0.55, 1.6, 1.6, 0.9, 0.6, 0.4].flatMap((w) =>
    [1, 1, 1, 0.65, 0.65, 0.65, 0.5, 0.5, 0.45, 0.45].map((x) => x * w),
  );
  for (let k = 0; k < pooled.length; k++)
    pooled[k] = clip((pooled[k] * factor[k % 60]) / scale[Math.floor(k / 60)], -5, 8);
  return { pooled, coarse: coarse.appearance };
}
function borrow(g: Grid, views: Ids[]) {
  return views.map((ids, v) => {
    const out = ids.map((row) => row.slice()),
      alternate = views[1 - v];
    for (const [lo, hi] of g.segments)
      for (let t = lo; t < hi; t++)
        for (let i = 0; i < g.p; i++) {
          if (ids[t][i] >= 0 || alternate[t][i] < 0 || g.near[t][i]) continue;
          let l = t - 1,
            r = t + 1;
          while (l >= lo && ids[l][i] < 0 && t - l <= 18) l--;
          while (r < hi && ids[r][i] < 0 && r - t <= 18) r++;
          if (l < lo) l = lo - 30;
          if (r >= hi) r = hi + 30;
          if (Math.min(t - l, r - t) > 10) continue;
          const a = g.detections[l]?.[ids[l]?.[i]]?.box,
            b = g.detections[r]?.[ids[r]?.[i]]?.box;
          const f = r - l <= 18 ? (t - l) / (r - l) : +(t - l >= r - t);
          const loc = range(4).map((k) => (a?.[k] ?? 0) * (1 - f) + (b?.[k] ?? 0) * f),
            candidate = g.detections[t][alternate[t][i]].box;
          const delta =
            sum(loc.map((x, j) => Math.abs(candidate[j] - x))) / 4 / Math.max(24, loc[3] - loc[1]);
          if (
            Math.exp(-5 * delta) >= 0.4 &&
            ids[t].every((j) => j < 0 || overlap(candidate, g.detections[t][j].box) < 0.32)
          )
            out[t][i] = alternate[t][i];
        }
    return out;
  });
}
function projections(g: Grid, tr: Tracking, features: Float32Array, ids: Ids[]) {
  const { valid, width, base, links } = tr,
    n = valid.length,
    p = g.p;
  const tick = (k: number) => Math.floor(k / width),
    keys = range(n).filter((k) => valid[k] && g.valid[tick(k)]);
  if (!keys.length || Math.floor(tick(keys[0]) / 120) === Math.floor(tick(keys.at(-1)!) / 120)) return;
  const short = {
    ...links,
    past: links.past.map((v, k) => (g.valid[tick(k)] === g.valid[tick(k) - 1] ? (v * 0.91) / 0.959 : 0)),
    future: links.future.map((v, k) => (g.valid[tick(k)] === g.valid[tick(k) + 1] ? (v * 0.91) / 0.959 : 0)),
  };
  const mass = smooth(new Float32Array(n).fill(1), 1, short);
  const votes = ids.map((view) => {
    const one = new Float32Array(n * p);
    view.forEach((row, t) =>
      row.forEach((slot, i) => {
        if (slot >= 0) one[(t * width + slot) * p + i] = 1;
      }),
    );
    return smooth(one, p, short).map((v, k) => v / mass[Math.floor(k / p)]);
  });
  const avg = new Float64Array(91),
    std = avg.slice();
  for (const k of keys)
    for (let a = 0; a < 91; a++) {
      const x = features[k * 91 + a];
      avg[a] += x;
      std[a] += x * x;
    }
  for (let a = 0; a < 91; a++) {
    avg[a] /= keys.length;
    std[a] = Math.max(0.18, Math.sqrt(Math.max(0, std[a] / keys.length - avg[a] ** 2)));
  }
  for (const k of keys)
    for (let j = 0; j < 91; j++) features[k * 91 + j] = clip((features[k * 91 + j] - avg[j]) / std[j], -3, 3);
  const post = new Map<number, number[]>(),
    fold = (k: number) => Math.floor(tick(k) / 120) % 3;
  for (let f = 0; f < 3; f++) {
    const means = range(p).map(() => new Float64Array(91)),
      inv = means.map((a) => a.slice()),
      count = new Float64Array(p);
    for (const k of keys)
      if (fold(k) !== f)
        for (let i = 0; i < p; i++) {
          const w = (votes[0][k * p + i] * votes[1][k * p + i]) ** 1.5;
          if (w < 0.4) continue;
          count[i] += w;
          for (let j = 0; j < 91; j++) {
            const x = features[k * 91 + j];
            means[i][j] += w * x;
            inv[i][j] += w * x * x;
          }
        }
    if (count.some((v) => v < 1)) continue;
    for (let i = 0; i < p; i++)
      for (let j = 0; j < 91; j++) {
        const m = (means[i][j] /= count[i]);
        inv[i][j] = 1 / (0.58 + 0.42 * Math.max(0.03, inv[i][j] / count[i] - m * m));
      }
    const constant = inv.map((row) => sum(row.map(Math.log)));
    for (const k of keys)
      if (fold(k) === f) {
        const probs = softmax(
          means.map((mean, i) => {
            let dist = -constant[i];
            for (let j = 0; j < 91; j++) dist += (features[k * 91 + j] - mean[j]) ** 2 * inv[i][j];
            return -dist / 15 - base[k * p + i] * 13;
          }),
        );
        post.set(
          k,
          norm(probs.map((v, i) => v * (0.12 + 0.5 * (votes[0][k * p + i] + votes[1][k * p + i])))),
        );
      }
  }
  return ids.map((view) =>
    view.map((row, t) =>
      Array.from(row, (slot, i) => {
        const v = slot >= 0 ? post.get(t * width + slot) : undefined;
        return range(p).map((j) => (v?.[j] !== undefined ? 0.8 * v[j] + 0.2 * +(i === j) : +(i === j)));
      }),
    ),
  );
}
function exactExamples(g: Grid, tr: Tracking) {
  return tr.examples.filter(({ k, t, i }) => {
    const anchor = g.anchors.find(([a, b]) => a === t && b === i);
    return anchor && overlap(Float32Array.from(anchor[2]), g.detections[t][k % tr.width].box) > 0.39;
  });
}

export function playerViews(g: Grid, tr: Tracking): View[] {
  if (g.p === 12) return sixViews(g, tr);
  if (g.p !== 4 && g.p !== 8) return [{ ids: identify(g, tr, tr.cost) }];
  const adjustment = rosterAdjustment(g, tr, exactExamples(g, tr), () => pooledMarks(g, tr));
  const cost = adjustment ? tr.cost.map((v, j) => v === -2 ? v : v + adjustment[j]) : tr.cost;
  return [{ ids: refine(g, tr, cost) }];
}

function sixViews(g: Grid, tr: Tracking): View[] {
  const { examples, galleryCost, layout, base, valid } = tr, p = g.p;
  const exact = exactExamples(g, tr);
  const costs = [galleryCost.slice(), galleryCost.slice(), galleryCost.slice()];
  let marks: Float32Array | undefined, adjustment: Float32Array | undefined;
  if (exact.length) {
    const { pooled, coarse } = descriptors(g, tr);
    const features = pooledMarks(g, tr);
    marks = features;
    adjustment = rosterAdjustment(g, tr, exact, () => features);
    const weights = [
      [1.3, 1, 1, 0.8, 1, 1.4, 1.3],
      [0.5, 2.6, 2.6, 0.7, 0.8, 0.4, 0.3],
    ].map(norm);
    const players = new Set(exact.map((e) => e.i));
    const rgb = new Float32Array(base.length).fill(Infinity),
      hue = rgb.slice();
    const distance = (a: Float32Array, x: number, y: number, n: number) => {
      let d = 0;
      for (let j = 0; j < n; j++) d += (a[x + j] - a[y + j]) ** 2;
      return Math.sqrt(d);
    };
    costs.forEach((c) => c.fill(Infinity));
    for (let k = 0; k < valid.length; k++)
      if (valid[k]) {
        for (const { k: r, i } of exact) {
          const key = k * p + i;
          rgb[key] = Math.min(rgb[key], distance(pooled, k * 60, r * 60, 60));
          hue[key] = Math.min(
            hue[key],
            Math.sqrt(
              Math.max(
                0,
                1 - dot(coarse.subarray(k * 128, k * 128 + 128), coarse.subarray(r * 128, r * 128 + 128)),
              ),
            ),
          );
          // This runs for every detection/reference pair. Accumulate both
          // views together without allocating temporary arrays per pair.
          let legs = 0, torso = 0;
          for (let j = 0; j < 7; j++) {
            const d = Math.min(6, distance(features, k * 91 + j * 13, r * 91 + j * 13, 13));
            legs += weights[0][j] * d;
            torso += weights[1][j] * d;
          }
          costs[0][key] = Math.min(costs[0][key], legs);
          costs[1][key] = Math.min(costs[1][key], torso);
          costs[2][key] = Math.min(0.8, 0.055 * rgb[key] + 0.264 * hue[key]);
        }
      }
    for (const cost of costs.slice(0, 2)) {
      const mins: number[] = [];
      for (let k = 0; k < valid.length; k++)
        if (valid[k])
          mins.push(Math.min(players.size === p ? Infinity : 1, ...cost.subarray(k * p, k * p + p)));
      const factor = 0.28 / Math.max(1e-5, quantile(mins));
      for (let j = 0; j < cost.length; j++) cost[j] = Math.min(1, cost[j] * factor);
    }
    for (const c of costs) for (let j = 0; j < c.length; j++) if (!players.has(j % p)) c[j] = galleryCost[j];
  }
  const raw = [0, 1].map((view) => {
    const cost = base.map((v, j) =>
      !valid[Math.floor(j / p)]
        ? 3
        : v +
          (view ? 0.35 : 0.55) * galleryCost[j] +
          (view ? 0.08 : 0.16) * layout[j] +
          (view ? 0.35 : 0.45) * costs[view][j] +
          (view ? 0.3 : 0) * costs[2][j] +
          (adjustment?.[j] ?? 0),
    );
    for (const { k, i } of examples) cost[k * p + i] = -2;
    return refine(g, tr, cost);
  });
  const projection = marks && projections(g, tr, marks, raw);
  return borrow(g, raw).map((ids, i) => ({ ids, projection: projection?.[i] }));
}
