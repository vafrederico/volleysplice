import {
  best,
  clip,
  Grid,
  quantile,
  range,
  rank,
  round,
  sum,
  type Event,
  type Ids,
  type Scores,
} from "./grid";
import { ordered } from "./sequence";
export type View = { ids: Ids; projection?: number[][][] };
type Flight = { x: number; y: number; u: number; v: number; g: number; q: number };
function support(row: Float32Array, x: number, y: number, n: number, scale: number) {
  let q = 0;
  for (let i = 0; i < 3 * n; i += 3)
    q = Math.max(q, row[i + 2] / (1 + ((x - row[i]) ** 2 + (y - row[i + 1]) ** 2) / scale));
  return q;
}
function at(f: Flight, t: number) {
  return [f.x + t * f.u, f.y + t * (f.v + 0.5 * t * f.g)];
}
function flights(z: Float32Array[]) {
  const options: Flight[] = [];
  for (let l = 0; l < Math.min(3, z.length - 1); l++)
    for (let r = l + Math.min(2, z.length - 1); r < z.length; r++) {
      for (let a = 0; a < 12; a += 3)
        for (let b = 0; b < 12; b += 3)
          if (z[l][a + 2] > 0.06 && z[r][b + 2] > 0.06)
            for (const g of [2, 4, 7]) {
              const u = (z[r][b] - z[l][a]) / (r - l),
                v = (z[r][b + 1] - z[l][a + 1]) / (r - l) - 0.5 * (l + r + 2) * g;
              if (v >= -1 || Math.max(Math.abs(u), Math.abs(v)) >= 130) continue;
              const f = {
                x: z[l][a] - (l + 1) * u,
                y: z[l][a + 1] - (l + 1) * (v + 0.5 * g * (l + 1)),
                u,
                v,
                g,
                q: 0,
              };
              f.q =
                sum(
                  z.map((row, j) => {
                    const [x, y] = at(f, j + 1);
                    return support(row, x, y, 4, 100);
                  }),
                ) / Math.max(4, z.length);
              options.push(f);
            }
    }
  const out: Flight[] = [];
  for (const j of rank(options.map((f) => f.q)).slice(0, 64)) {
    const f = options[j];
    if (out.every((o) => (f.x - o.x) ** 2 + (f.y - o.y) ** 2 > 32)) out.push(f);
    if (out.length === 6) break;
  }
  return out;
}
function reception(
  g: Grid,
  ids: Ids,
  peaks: Float32Array,
  e: Event,
  prev: Event,
  next: Event,
  lo: number,
  hi: number,
) {
  const { t, i } = e,
    near = g.near[t];
  const row = (t: number) => peaks.subarray(t * 36, t * 36 + 36);
  const left = flights(range(Math.min(7, t - prev.t - 1)).map((j) => row(t - j - 1)));
  const right = flights(range(Math.min(7, next.t - t - 1)).map((j) => row(t + j + 1)));
  let x = 0,
    y = 0,
    dt = 0,
    q = 0;
  for (const a of left)
    for (const b of right)
      for (let k = -4; k <= 4; k++) {
        const s = k / 5,
          [u, v] = at(a, -s),
          [r, h] = at(b, s);
        const value =
          (Math.sqrt(a.q * b.q) * (1 + 0.4 * support(row(t), s < 0 ? r : u, s < 0 ? h : v, 5, 144))) /
          Math.sqrt(1 + ((u - r) ** 2 + (v - h) ** 2) / 256 + s * s * 0.5);
        if (value > q) {
          q = value;
          dt = s;
          x = (u + r) / 2;
          y = (v + h) / 2;
        }
      }
  if (q < 0.32 || x <= 0 || x >= 960 || y <= 0 || y >= 540) return i;
  const team = range(g.p).filter((j) => near[j] === near[i]),
    times = range(33)
      .map((k) => t + k - 16)
      .filter((k) => lo <= k && k < hi);
  const seen = (k: number, j: number) => g.detections[k][ids[k][j]];
  const heights = times.flatMap((k) =>
    team.flatMap((j) => {
      const b = seen(k, j)?.box;
      return b?.[4] > 0.07 ? [b[3] - b[1]] : [];
    }),
  );
  if (!heights.length) return i;
  const h = clip(quantile(heights, 0.75), 35, 245);
  const candidates = team.map((j) => {
    let arm = 5,
      body = 5;
    const delays = [50, 50],
      slack = [0, 0];
    for (const k of times) {
      const det = seen(k, j);
      if (!det || det.box[4] <= 0.07) continue;
      const { box: b, pose: p } = det,
        scale = clip(b[3] - b[1], 0.78 * h, 1.3 * h),
        tau = Math.abs(k - t - dt);
      const seat = Math.hypot(
        ((b[0] + b[2]) / 2 - x) / scale,
        Math.max(0, Math.abs(((b[1] + b[3]) / 2 - y) / scale - 0.1) - 0.33),
      );
      let limb = seat + 0.17;
      for (let r = 21; r < 33; r += 3)
        limb = Math.min(limb, Math.hypot(p[r] - x, p[r + 1] - y) / scale + 0.22 * clip(1 - p[r + 2]));
      arm = Math.min(arm, limb + 0.09 * tau);
      body = Math.min(body, seat + 0.07 * tau);
      for (const a of [0, 1])
        if ((k - t) * (2 * a - 1) >= 0 && tau < delays[a]) {
          delays[a] = tau;
          slack[a] = tau > 14 ? 0 : Math.max(0, seat - 0.12 * tau);
        }
    }
    const gap = Math.max(...slack),
      dist = 0.5 * (arm + body);
    return { j, gap, dist, score: dist + 0.25 * gap };
  });
  const old = candidates.find((o) => o.j === i)!,
    pick = candidates.filter((o) => o.j !== next.i).sort((a, b) => a.score - b.score)[0];
  return pick && old.score - pick.score >= 0.5 && pick.dist <= 0.7 && (ids[t][pick.j] < 0 || pick.gap <= 0.3)
    ? pick.j
    : i;
}
// The models use a uniform 10 Hz grid. Refine contacts on the original
// file's frame clock before applying frame-sensitive sequence rules.
export function contactFrame(g: Pick<Grid, "step" | "sources">, frame: number, offset: number) {
  const rate = g.step * 10;
  const time = frame / rate;
  const source = g.sources?.find(s => s.start <= time && time < s.end);
  if (!source) return frame + round(offset);
  const first = Math.ceil((source.start - source.first) * source.fps - 1e-7);
  const last = Math.ceil((source.end - source.first) * source.fps - 1e-7) - 1;
  if (last < first) return frame;
  const index = round(((frame + offset) / rate - source.first) * source.fps);
  return (source.first + clip(index, first, last) / source.fps) * rate;
}

export function retime(g: Grid, d: Scores, events: Event[], views: View[]) {
  const edges = [...g.roster.sides.map((v) => v[0]), ...(g.roster.ignored ?? []).flat()];
  let last = 0;
  const rows = events
    .map((e) => {
      const { t } = e,
        j = +(e.a === "block");
      let offset = 0;
      if (
        t > 0 &&
        t + 1 < g.n &&
        [t - 1, t + 1].every((k) => g.valid[k] && g.near[k].every((v, i) => v === g.near[t][i]))
      ) {
        const a = d.u[t - 1][j],
          b = d.u[t][j],
          c = d.u[t + 1][j];
        if (b > Math.max(a, c)) offset = (0.5 * g.step * (c - a)) / (2 * b - a - c);
      }
      let frame = contactFrame(g, e.frame, offset);
      last = Math.max(last, frame);
      frame = last;
      if (edges.some((f) => Math.min(e.frame, frame) < f && f <= Math.max(e.frame, frame))) frame = e.frame;
      return { ...e, t: clip(round(frame / g.step), 0, g.n - 1), frame };
    })
    .sort(ordered);
  const removed = new Set<Event>();
  for (const [lo, hi] of g.segments) {
    const segment = rows.filter((e) => e.t >= lo && e.t < hi),
      side = g.near[lo],
      main = segment.filter((e) => e.a !== "block");
    for (let j = 2; j < main.length; j++) {
      const a = main[j - 2],
        b = main[j - 1],
        c = main[j],
        left = (b.frame - a.frame) / g.step,
        right = (c.frame - b.frame) / g.step;
      if (
        c.a !== "serve" ||
        b.a !== "pass" ||
        side[b.i] !== side[c.i] ||
        side[a.i] === side[b.i] ||
        !["serve", "attack", "freeball"].includes(a.a) ||
        left <= 2.5 ||
        left > 29 ||
        right < 34 ||
        right > 360 ||
        d.a[c.t][0] < 0.6 ||
        d.u[c.t][0] <= 0.35
      )
        continue;
      if (segment.some((e) => e.a === "block" && e.frame >= a.frame - g.step && e.frame <= c.frame + g.step))
        continue;
      const window = [b.t - 1, b.t, b.t + 1].filter((t) => t >= lo && t < hi),
        heat = window.map((t) => clip(d.u[t][0], 0.001));
      if (
        Math.max(...heat) * (0.5 + (0.5 * sum(window.map((t, k) => heat[k] * d.p[t][0][b.i]))) / sum(heat)) <
        0.75
      )
        removed.add(b);
    }
    const kept = segment.filter((r) => !removed.has(r));
    kept.forEach((e, j) => {
      const { t, i } = e;
      if ((e.a !== "attack" && e.a !== "freeball") || t - 6 < lo || t + 6 >= hi) return;
      let before = -Infinity,
        after = -Infinity,
        center = Infinity,
        spread = 0,
        height = 45;
      for (let k = t - 6; k <= t + 6; k++) {
        const weight = range(20).fill(0);
        for (const { ids, projection } of views) {
          if (projection)
            ids[k].forEach((slot, p) => {
              if (slot >= 0) weight[slot] += projection[k][p][i];
            });
          else if (ids[k][i] >= 0) weight[ids[k][i]]++;
        }
        const slot = best(weight),
          det = g.detections[k][slot];
        if (weight[slot] <= 0.16 || !det || det.box[4] <= 0.1) continue;
        const { box, pose: p } = det,
          s = (p[16] + p[19]) * 0.5,
          h = (p[34] + p[37]) * 0.5,
          body = 0.45 * s + 0.55 * h;
        height = Math.max(height, 0.85 * (box[3] - box[1]), 2.6 * (h - s));
        if (k <= t - 3) before = Math.max(before, body);
        if (k >= t + 3) after = Math.max(after, body);
        if (Math.abs(k - t) <= 1) {
          center = Math.min(center, body);
          spread = Math.max(spread, Math.abs(p[28] - p[31]));
        }
      }
      const rise = (Math.min(before, after) - center) / height;
      if (!Number.isFinite(rise)) return;
      const odds =
        sum(d.a.slice(t - 1, t + 2).map((v) => clip(Math.log((v[3] + 1e-5) / (v[4] + 1e-5)), -5, 5))) / 3;
      const prev = kept[j - 1];
      if (e.a === "freeball" && rise >= 0.2 && odds > 0) e.a = "attack";
      else if (
        e.a === "attack" &&
        prev?.a === "set" &&
        side[prev.i] === side[i] &&
        t - prev.t <= 26 &&
        odds < 0.4 &&
        rise < 0.1 &&
        spread / height < 0.1
      )
        e.a = "freeball";
    });
  }
  return rows.filter((r) => !removed.has(r));
}

// Resolve only close calls where the predicted setter is missing throughout
// the contact. Require a measured teammate who wins the surrounding vote.
export function visibleSetter(g: Grid, d: Scores, events: Event[], j: number, ids: Ids) {
  const e = events[j], { t, i } = e;
  if (!g.segments.some(([lo, hi]) => lo < t && t + 1 < hi)) return e;
  const ticks = [t - 1, t, t + 1];
  if (ticks.some(u => ids[u][i] >= 0)) return e;
  const scores = d.p[t][0];
  if (best(scores) !== i) return e;
  const k = best(scores.map((v, a) => a === i ? -1 : v));
  if (scores[k] < .4 || g.near[t][i] !== g.near[t][k] || ticks.some(u => ids[u][k] < 0)) return e;
  if ([events[j - 1], events[j + 1]].some(r => r?.i === k && Math.abs(r.t - t) <= 26)) return e;
  return sum(ticks.map(u => d.p[u][0][k] - d.p[u][0][i])) > 0 ? { ...e, i: k } : e;
}

export function passes(
  g: Grid,
  d: Scores,
  events: Event[],
  ids: Ids,
  tracks: Float32Array,
  peaks: Float32Array,
  roles: number[],
) {
  return events.map((e, j) => {
    if (e.a === "set" && [4, 8, 12].includes(g.p)) return visibleSetter(g, d, events, j, ids);
    if (e.a !== "pass") return e;
    const { t, i } = e,
      side = g.near[t],
      prev = events[j - 1],
      next = events[j + 1],
      bounds = g.segments.find(([a, b]) => a <= t && t < b);
    if (!bounds) return e;
    const [lo, hi] = bounds;
    let flight = i,
      role = roles[j];
    if (
      prev &&
      next &&
      prev.t >= lo &&
      next.t < hi &&
      ["serve", "attack", "freeball"].includes(prev.a) &&
      next.a === "set" &&
      t - prev.t >= 3 &&
      t - prev.t <= 25 &&
      next.t - t >= 3 &&
      next.t - t <= 25 &&
      side[i] !== side[prev.i] &&
      side[i] === side[next.i]
    )
      flight = reception(g, ids, peaks, e, prev, next, lo, hi);
    if (
      prev?.a === "attack" &&
      prev.t >= lo &&
      e.frame > prev.frame &&
      e.frame - prev.frame <= 20 * g.step &&
      side[i] === side[prev.i]
    ) {
      const end = Math.min(hi - 1, t + 3, next ? next.t - 1 : Infinity);
      const other = (k: number) => d.p[k][0].map((v, id) => (side[id] === side[i] ? 0 : v));
      if (end >= t && sum(other(t)) >= 0.55) {
        const pooled = range(g.p).map(
            (id) => sum(range(end - t + 1).map((k) => other(t + k)[id])) / (end - t + 1),
          ),
          k = best(pooled);
        if (
          sum(pooled) >= 0.55 &&
          ids[t][k] >= 0 &&
          !(
            next &&
            next.i === k &&
            next.a !== "serve" &&
            next.a !== "block" &&
            next.frame - e.frame <= 30 * g.step
          )
        )
          role = k;
      }
    }
    const quality = (k: number) => +(ids[t][k] >= 0) + +(tracks[(t * g.p + k) * 5 + 4] > 0);
    if (flight !== i && role !== i && flight !== role) return e;
    const pick = flight === i ? role : flight;
    return quality(pick) < quality(i) ? e : { ...e, i: pick };
  });
}
