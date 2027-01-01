import { clip, dot, F, Grid, quantile, range, type Ids } from "./grid";
import { filterBackground } from "./background";

// Shortest augmenting paths for rectangular player/detection costs. Traverse
// unused columns in reverse and prefer free columns on ties, as in SciPy.
export function assign(cost: number[][]) {
  const n = cost.length,
    m = cost[0]?.length ?? 0;
  if (n > m) {
    const out = Array(n).fill(-1);
    assign(range(m).map((j) => cost.map((row) => row[j]))).forEach((i, j) => (out[i] = j));
    return out as number[];
  }
  const u = new Float64Array(n),
    v = new Float64Array(m),
    col = new Int32Array(n).fill(-1),
    row = new Int32Array(m).fill(-1);
  const remaining = new Int32Array(m),
    path = new Int32Array(m),
    dist = new Float64Array(m),
    seen = new Uint8Array(n);
  for (let k = 0; k < n; k++) {
    for (let j = 0; j < m; j++) remaining[j] = m - j - 1;
    dist.fill(Infinity);
    seen.fill(0);
    let i = k,
      low = 0,
      left = m,
      j = -1;
    do {
      seen[i] = 1;
      let min = Infinity,
        index = -1;
      for (let a = 0; a < left; a++) {
        const b = remaining[a],
          x = low + cost[i][b] - u[i] - v[b];
        if (x < dist[b]) {
          dist[b] = x;
          path[b] = i;
        }
        if (dist[b] < min || (dist[b] === min && row[b] < 0)) {
          min = dist[b];
          index = a;
        }
      }
      if (index < 0 || !Number.isFinite(min)) throw Error("Invalid assignment cost");
      j = remaining[index];
      low = min;
      remaining[index] = remaining[--left];
      remaining[left] = j;
      i = row[j];
    } while (i !== -1);
    u[k] += low;
    for (i = 0; i < k; i++) if (seen[i]) u[i] += low - dist[col[i]];
    for (let a = left; a < m; a++) v[remaining[a]] -= low - dist[remaining[a]];
    do {
      i = path[j];
      row[j] = i;
      const prev = col[i];
      col[i] = j;
      j = prev;
    } while (i !== k);
  }
  return Array.from(col);
}
export function matchAnchors(g: Grid) {
  const groups = new Map<number, [number, number[]][]>();
  for (const [t, i, rect] of g.anchors) {
    if (!groups.has(t)) groups.set(t, []);
    groups.get(t)!.push([i, rect]);
  }
  const used = new Set<number>(),
    refs: { t: number; j: number; p: number }[] = [];
  for (const d of [0, -1, 1, -2, 2])
    for (const [tick, group] of groups) {
      const t = tick + d,
        frame = g.detections[t];
      if (!frame?.length || !group.length) continue;
      const cost = group.map(([, a]) =>
        frame.map(({ box: b }, j) => {
          if (used.has(t * 20 + j)) return 0;
          const area =
            Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
            Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
          return -area / Math.max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area);
        }),
      );
      const ids = assign(cost);
      groups.set(
        tick,
        group.filter(([p], i) => {
          const j = ids[i];
          if (j < 0 || -cost[i][j] < 0.2 + 0.04 * Math.abs(d)) return true;
          refs.push({ t, j, p });
          used.add(t * 20 + j);
          return false;
        }),
      );
    }
  return refs;
}
export type Links = { prev: Int32Array; next: Int32Array; past: Float32Array; future: Float32Array };
export function smooth(values: Float32Array, dim: number, links: Links) {
  const { prev, next, past, future } = links,
    out = values.slice(),
    right = values.slice();
  for (let k = 0; k < prev.length; k++)
    if (past[k]) for (let j = 0; j < dim; j++) out[k * dim + j] += F(past[k] * out[prev[k] * dim + j]);
  for (let k = prev.length - 1; k >= 0; k--)
    if (future[k])
      for (let j = 0; j < dim; j++) {
        const extra = F(future[k] * right[next[k] * dim + j]);
        right[k * dim + j] += extra;
        out[k * dim + j] += extra;
      }
  return out;
}
export function trackingGrid(g: Grid, mode: "final" | "coarse" | "seed" = "final") {
  const unfiltered = mode === "coarse";
  const { p, n, near, detections } = g;
  const refs = matchAnchors(g),
    width = Math.max(...detections.map((d) => d.length)),
    count = n * width;
  if (!refs.length) throw Error("No usable player tracks. Check the player count and video alignment.");
  const x = new Float32Array(count),
    y = x.slice(),
    h = x.slice(),
    bottom = x.slice(),
    depth = x.slice(),
    valid = new Uint8Array(count);
  const level = quantile(refs.map(({ t, j }) => detections[t][j].box[1]));
  for (let t = 0; t < n; t++)
    detections[t].forEach(({ box: b }, j) => {
      const k = t * width + j;
      x[k] = (b[0] + b[2]) * 0.5;
      y[k] = (b[1] + b[3]) * 0.5;
      bottom[k] = b[3];
      h[k] = Math.max(1, b[3] - b[1]);
      depth[k] = 0.64 * (b[3] - level) + 0.36 * h[k];
    });
  const examples = refs.map(({ t, j, p }) => ({ t, k: t * width + j, i: p, side: near[t][p] }));
  const heights = examples.map(({ k }) => h[k]),
    mid = quantile(heights),
    small = 0.42 * quantile(heights, 0.1),
    large = 3.1 * Math.max(...heights);
  const medianDepth = (s: boolean) => quantile(examples.filter((r) => r.side === s).map(({ k }) => depth[k]));
  const front = medianDepth(true) || mid * 1.8,
    back = medianDepth(false) || mid / 1.8;
  const split = 0.5 * (front + back),
    spread = Math.max(front - back, 0.33 * mid);
  const center = 0.5 * (480 + quantile(examples.map(({ k }) => x[k]))),
    lateral = (k: number) => Math.abs(x[k] - center) / Math.max(1, (h[k] + depth[k]) * 0.5);
  const limit = Math.max(
    4,
    quantile(
      examples.map(({ k }) => lateral(k)),
      0.95,
    ),
  );
  const common = new Float32Array(count),
    geometry = new Float32Array(count * p),
    pins = geometry.slice();
  const raw = new Float32Array(count * 128);
  for (let t = 0; t < n; t++)
    detections[t].forEach(({ box, appearance }, j) => {
      const k = t * width + j;
      valid[k] = +(unfiltered || (h[k] > small && h[k] < large && depth[k] > 0.25 * back));
      common[k] =
        0.14 * (1 - clip(box[4])) +
        0.35 * clip(1.5 - (h[k] / Math.max(1, back)) * 1.6) +
        0.24 * clip(lateral(k) - limit, 0, 2);
      const relative = (depth[k] - split) / spread;
      for (let i = 0; i < p; i++)
        geometry[k * p + i] = clip((0.15 + (near[t][i] ? -relative : relative)) * 0.56, 0, 0.59);
      raw.set(appearance, k * 128);
    });
  const filtered = mode === "final" && [4, 8, 12].includes(p)
    ? filterBackground(g, width, valid, common, examples) : undefined;
  for (const { k, i } of examples) {
    valid[k] = 1;
    pins[k * p + i] = 1;
  }
  const prev = new Int32Array(count),
    next = prev.slice(),
    past = new Float32Array(count),
    future = past.slice();
  const links = { prev, next, past, future };
  const matrix = range(width).map(() => range(width));
  for (let t = 1; t < n; t++) {
    if (!unfiltered && (g.valid[t] !== g.valid[t - 1] || near[t].some((v, i) => v !== near[t - 1][i]))) continue;
    for (let i = 0; i < width; i++)
      for (let j = 0; j < width; j++) {
        const a = (t - 1) * width + i,
          b = t * width + j;
        matrix[i][j] =
          !valid[a] || !valid[b]
            ? 0.55
            : F(
                Math.min(
                  0.55,
                  (Math.sqrt((x[a] - x[b]) ** 2 + 0.65 * (y[a] - y[b]) ** 2) * 2) / (h[a] + h[b]) +
                    0.25 * Math.abs(Math.log(h[a] / h[b])) +
                    0.55 * (1 - dot(detections[t - 1][i].appearance, detections[t][j].appearance)),
                ),
              );
      }
    assign(matrix).forEach((j, i) => {
      const a = (t - 1) * width + i,
        b = t * width + j;
      prev[b] = a;
      next[a] = b;
      past[b] = future[a] = (unfiltered ? 0.91 : 0.959) * clip((F(0.55) - matrix[i][j]) / 0.4);
    });
  }
  const appearance = smooth(raw, 128, links);
  for (let k = 0; k < count; k++)
    if (valid[k]) {
      const v = appearance.subarray(k * 128, k * 128 + 128),
        scale = Math.max(1e-6, Math.sqrt(dot(v, v)));
      for (let j = 0; j < 128; j++) v[j] /= scale;
    }
  if (unfiltered)
    return {
      width,
      links,
      x,
      y,
      h,
      cost: new Float32Array(),
      examples,
      valid,
      appearance,
      galleryCost: new Float32Array(),
      layout: new Float32Array(),
      base: new Float32Array(),
    };
  const mass = smooth(new Float32Array(count).fill(1), 1, links),
    side = smooth(geometry, p, links),
    bonus = smooth(pins, p, links);
  const cost = new Float32Array(count * p).fill(3);
  const galleryCost = new Float32Array(p === 12 ? count * p : 0),
    layout = galleryCost.slice(),
    base = galleryCost.slice();
  for (let i = 0; i < p; i++) {
    const gallery = examples
      .filter((r) => r.i === i)
      .map((r) => ({ ...r, v: appearance.subarray(r.k * 128, r.k * 128 + 128) }));
    const both = gallery.some((r) => r.side) && gallery.some((r) => !r.side);
    for (const s of [false, true]) {
      const positions = gallery.filter((r) => r.side === s).map((r) => r.k);
      function distance(feature: Float32Array, weight: number) {
        const m = quantile(positions.map((k) => feature[k])),
          mad = quantile(positions.map((k) => Math.abs(feature[k] - m)));
        const scale = Math.max(weight * quantile(positions.map((k) => h[k])), 2 * mad, 1);
        return (k: number) => 1 - Math.exp(-0.5 * ((feature[k] - m) / scale) ** 2);
      }
      const dh = distance(h, 0.2),
        dy = distance(bottom, 0.18),
        dx = distance(x, 0.9);
      for (let t = 0; t < n; t++)
        if (near[t][i] === s)
          for (let k = t * width; k < (t + 1) * width; k++)
            if (valid[k]) {
              const a = appearance.subarray(k * 128, k * 128 + 128);
              let d = 3, second = 3;
              for (const r of gallery) {
                const value = Math.sqrt(Math.max(0, 1 - F(dot(a, r.v)))) + (both && s !== r.side ? 0.075 : 0);
                second = Math.min(second, Math.max(d, value));
                d = Math.min(d, value);
              }
              if (filtered?.[t] && gallery.length > 1) d += 0.1 * (second - d);
              const j = k * p + i,
                formation = positions.length < 2 ? 0 : 0.67 * (0.68 * dy(k) + 0.32 * dh(k)) + 0.33 * dx(k);
              const prior =
                0.26 * geometry[j] + (0.74 * side[j]) / mass[k] + common[k] - 0.38 * Math.min(bonus[j], 1);
              if (p === 12) {
                galleryCost[j] = d;
                layout[j] = formation;
                base[j] = prior;
              }
              cost[j] = d + prior + 0.2 * formation;
            }
    }
  }
  for (const { k, i } of examples) cost[k * p + i] = -2;
  return { width, links, x, y, h, cost, examples, valid, galleryCost, layout, base, appearance };
}
export type Tracking = ReturnType<typeof trackingGrid>;
export function identify(
  g: Grid,
  { width, links: { prev, next, past, future }, x, y, h }: Tracking,
  cost: Float32Array,
) {
  const { n, p, near } = g;
  const out = range(n).map(() => new Int32Array(p).fill(-1)),
    reverse = new Float32Array(cost.length);
  const matrix = range(p).map(() => Array<number>(width + p).fill(F(0.65)));
  for (const step of [-1, 1]) {
    const age = new Int32Array(p).fill(10),
      lastX = new Float32Array(p),
      lastY = lastX.slice(),
      vx = lastX.slice(),
      vy = lastX.slice(),
      scale = lastX.slice().fill(1);
    const vote = new Int32Array(p).fill(-1);
    for (let t = step < 0 ? n - 1 : 0; t >= 0 && t < n; t += step) {
      if (!g.valid[t]) {
        age.fill(10);
        vote.fill(-1);
        continue;
      }
      for (let i = 0; i < p; i++) {
        age[i]++;
        if (near[t - step] && near[t][i] !== near[t - step][i]) age[i] = 10;
        const dt = Math.min(3, age[i]),
          a = lastX[i] + vx[i] * dt,
          b = lastY[i] + vy[i] * dt;
        for (let j = 0; j < width; j++) {
          const k = t * width + j,
            key = k * p + i;
          const dist = (x[k] - a) ** 2 + 0.7 * (y[k] - b) ** 2,
            radius = (0.17 + 0.11 * age[i]) * (scale[i] + h[k]) * 0.5;
          const spatial = (0.14 / (1 + dist / (radius * radius))) * Math.max(0, 1.15 - age[i] * 0.15);
          const continuity =
            spatial + ((step > 0 ? prev : next)[k] === vote[i] ? 0.09 * (step > 0 ? past : future)[k] : 0);
          matrix[i][j] = F(F(cost[key] - reverse[key]) - continuity);
          if (step < 0) reverse[key] = continuity;
        }
      }
      assign(matrix).forEach((j, i) => {
        vote[i] = -1;
        if (j >= width) return;
        const k = t * width + j;
        vote[i] = k;
        if (step > 0) out[t][i] = j;
        const dx = x[k] - lastX[i],
          dy = y[k] - lastY[i],
          ok = age[i] === 1 && dx * dx + dy * dy < (0.45 * scale[i]) ** 2;
        vx[i] = ok ? 0.55 * dx + 0.45 * vx[i] : 0;
        vy[i] = ok ? 0.55 * dy + 0.45 * vy[i] : 0;
        lastX[i] = x[k];
        lastY[i] = y[k];
        scale[i] = h[k];
        age[i] = 0;
      });
    }
  }
  return out;
}

export function recoverTracks(g: Grid, ids: Ids) {
  const { n, p, near } = g,
    out = new Float32Array(n * p * 5);
  for (let i = 0; i < p; i++) {
    let last = -10;
    for (let t = 0; t < n; t++) {
      if (!g.valid[t]) {
        last = -10;
        continue;
      }
      if (t && near[t][i] !== near[t - 1][i]) last = -10;
      const b = g.detections[t][ids[t][i]]?.box;
      if (!b) continue;
      out.set(b, (t * p + i) * 5);
      const gap = t - last;
      if (gap > 1 && gap <= 6) {
        const a = g.detections[last][ids[last][i]].box,
          h = a[3] - a[1],
          k = b[3] - b[1];
        const shift = 0.5 * Math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]);
        if (Math.max(h, k) < 2.1 * Math.min(h, k) && shift < (0.4 + 0.19 * gap) * 0.5 * (h + k))
          for (let j = 1; j < gap; j++) {
            const w = j / gap;
            for (let c = 0; c < 5; c++)
              out[((last + j) * p + i) * 5 + c] = (a[c] * (1 - w) + b[c] * w) * (c === 4 ? 0.5 : 1);
          }
      }
      last = t;
    }
  }
  for (let k = 0; k < out.length; k += 5)
    for (let j = k; j < k + 2; j++) {
      const pad = F(F(out[j + 2] - out[j]) * F(0.05));
      out[j] = Math.max(0, out[j] - pad);
      out[j + 2] = Math.min(j === k ? 960 : 540, out[j + 2] + pad);
    }
  return out;
}
