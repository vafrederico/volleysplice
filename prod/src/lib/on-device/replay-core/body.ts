import {
  best,
  Grid,
  clip,
  norm,
  quantile,
  range,
  sum,
  type Scores,
  type Event,
  type Ids,
  type Detection,
} from "./grid";
import type { View } from "./finish";
const six = range(6);
function measurements(det: Detection, origin: Float32Array) {
  const { pose: p, box: b } = det;
  const mean = (a: number, n: number, c: number) => sum(range(n).map((i) => p[(a + i) * 3 + c])) / n;
  const limb = (a: number, b: number) => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
  const pair = (a: number) => 0.5 * (limb(a, a + 2) + limb(a + 1, a + 3));
  const cx = mean(5, 2, 0),
    cy = mean(5, 2, 1),
    hx = mean(11, 2, 0),
    hy = mean(11, 2, 1),
    fy = mean(15, 2, 1);
  const long = Math.hypot(hx - cx, hy - cy),
    neck = Math.hypot(mean(0, 5, 0) - cx, mean(0, 5, 1) - cy),
    femur = pair(11),
    calf = pair(13);
  const size = Math.max(22, long + femur + calf + neck),
    h = Math.max(25, b[3] - b[1]);
  const shape = [
    fy,
    size,
    h,
    Math.max(8, b[2] - b[0]) / h,
    ...[
      long,
      neck,
      femur,
      calf,
      pair(5) + pair(7),
      limb(5, 6),
      limb(11, 12),
      limb(3, 4),
      limb(1, 2),
      mean(0, 5, 1) - b[1],
    ].map((v) => v / size),
  ];
  const lr = p[28] - p[31];
  const motion = [
    cy - Math.min(p[28], p[31]),
    lr,
    Math.abs(lr),
    limb(9, 10),
    cx - hx,
    limb(15, 16),
    hx - 0.5 * (origin[33] + origin[36]),
    hy - 0.5 * (origin[34] + origin[37]),
    p[27] - cx,
    p[30] - cx,
    p[28] - cy,
    p[31] - cy,
    fy - cy,
    limb(7, 8),
  ].map((v) => clip(v / size, -1.5, 1.5));
  return { shape, motion, q: b[4] * mean(5, 12, 2) };
}
function signature(g: Grid, t: number, slot: number, lo: number, hi: number) {
  const initial = g.detections[t][slot],
    mid = measurements(initial, initial.pose),
    samples = new Array<typeof mid>(9);
  for (const step of [-1, 1]) {
    let previous = initial;
    for (let k = 1; k <= 4; k++) {
      const tick = clip(t + k * step, lo, hi - 1),
        frame = g.detections[tick],
        b = previous.box;
      if (!frame.length || !g.valid[tick]) break;
      const dist = frame.map(
        (v) => sum([0, 1, 2, 3].map((j) => Math.abs(v.box[j] - b[j]))) / 4 / Math.max(30, b[3] - b[1]),
      );
      const j = best(dist.map((v, i) => -v - 0.04 * (1 - frame[i].box[4])));
      if (dist[j] >= 0.135 || frame[j].box[4] <= 0.12) break;
      previous = frame[j];
      samples[4 + step * k] = measurements(previous, initial.pose);
    }
  }
  samples[4] = mid;
  const pool = (a: number, b: number, shape = false) => {
    const group = samples.slice(a, b).filter(Boolean);
    if (!group.length) return mid.motion;
    const weights = norm(group.map((s) => s.q));
    return range(14).map((j) => sum(group.map((s, i) => weights[i] * (shape ? s.shape : s.motion)[j])));
  };
  const first = pool(0, 3),
    last = pool(6, 9);
  return {
    shape: pool(0, 9, true),
    kin: [...first, ...pool(3, 6), ...last, ...last.map((v, i) => v - first[i])],
    q: sum(samples.filter(Boolean).map((s) => s.q)) / 9,
  };
}
function standardize(rows: number[][]) {
  for (let i = 0; i < rows[0].length; i++) {
    const x = rows.map((row) => row[i]),
      m = quantile(x),
      s = Math.max(0.002, quantile(x, 0.8) - quantile(x, 0.2));
    rows.forEach((row) => (row[i] = clip((row[i] - m) / s, -2, 2)));
  }
}
function distance(a: number[], b: number[]) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d += (a[i] - b[i]) ** 2;
  return d / a.length;
}
export function bodyMotion(g: Grid, views: View[], raw: Scores[], d: Scores, events: Event[]) {
  if (!views[0].projection || !events.length) return;
  for (let lo = 0, hi = 1; lo < g.n; lo = hi++) {
    while (hi < g.n && g.near[lo].every((v, j) => g.near[hi][j] === v)) hi++;
    for (const near of [false, true]) {
      const team = range(12).filter((i) => g.near[lo][i] === near),
        rows = events.filter((e) => e.t >= lo && e.t < hi && team.includes(e.i));
      if (!rows.length) continue;
      const blocked = new Set(rows.flatMap((e) => range(15).map((j) => e.t + j - 7)));
      let stride = 0;
      const train: { t: number; slot: number; vote: number[] }[] = [];
      for (let t = lo; t < hi; t++)
        if (g.valid[t] && !blocked.has(t) && stride++ % 7 === 0)
          for (const i of team) {
            const slot = views[0].ids[t][i];
            if (slot < 0 || views[1].ids[t][i] !== slot || g.detections[t][slot].box[4] <= 0.45) continue;
            const [a, b] = views.map((v) => team.map((j) => v.projection![t][i][j]));
            if (Math.min(Math.max(...a), Math.max(...b)) > 0.9 && best(a) === best(b))
              train.push({ t, slot, vote: a.map((v, j) => (v + b[j]) / 2) });
          }
      if (train.length < 30) continue;
      const samples = rows.flatMap((e, j) => {
        const t = e.t,
          channel = +(e.a === "block"),
          mass = range(20).fill(0),
          names = mass.map(() => six.map(() => 0));
        views.forEach((v, k) =>
          team.forEach((i) => {
            const slot = v.ids[t][i];
            if (slot < 0) return;
            const w = raw[k].p[t][channel][i];
            mass[slot] += w;
            team.forEach((p, a) => (names[slot][a] += w * v.projection![t][i][p]));
          }),
        );
        return mass.flatMap((value, slot) => {
          if (value <= 0.003) return [];
          const { q, shape, kin } = signature(g, t, slot, lo, hi);
          return [
            {
              e,
              j,
              shape,
              kin,
              vote: norm(names[slot]),
              prob: value / Math.max(0.0001, sum(mass)),
              reliable: clip(q / 0.45),
            },
          ];
        });
      });
      if (!samples.length) continue;
      standardize(samples.map((s) => s.kin));
      const appearance = rows.map(() => six.map(() => 0)),
        gesture = rows.map(() => six.map(() => 0));
      if (near) {
        const training = train.map((r) => signature(g, r.t, r.slot, lo, hi).shape),
          all = training.concat(samples.map((s) => s.shape));
        const center = sum(training.map((a) => a[0])) / training.length,
          variance = sum(training.map((a) => (a[0] - center) ** 2));
        if (variance < 1e-6) continue;
        for (const j of [1, 2]) {
          const avg = sum(training.map((a) => a[j])) / training.length,
            slope = sum(training.map((a) => (a[0] - center) * (a[j] - avg))) / variance;
          all.forEach((a) => (a[j] -= avg + slope * (a[0] - center)));
        }
        all.forEach((a) => a.shift());
        standardize(all);
        all.forEach((a) => {
          a[0] *= 1.6;
          a[1] *= 1.6;
        });
        const total = six.map((i) => sum(train.map((a) => a.vote[i])) + 3);
        for (const s of samples) {
          const prior = six.map(() => 0.003);
          train.forEach((r, k) => {
            if (Math.abs(s.e.t - r.t) <= 90) return;
            const weight = Math.exp(-6 * distance(s.shape, training[k]));
            for (let i = 0; i < 6; i++) prior[i] += weight * r.vote[i];
          });
          norm(prior.map((v, i) => v / total[i])).forEach(
            (v, i) => (appearance[s.j][i] += v * s.prob * s.reliable),
          );
        }
      }
      for (const s of samples) {
        let pos = 0.025,
          neg = 0.15;
        const pattern = six.map(() => 0.015);
        for (const r of samples)
          if (s.e.a === r.e.a && Math.abs(s.e.t - r.e.t) > 90) {
            const w = Math.exp(-3.5 * distance(s.kin, r.kin)) * r.reliable;
            const v = w * r.prob ** 1.5;
            pos += v;
            neg += w * (1 - r.prob);
            for (let j = 0; j < 6; j++) pattern[j] += v * r.vote[j];
          }
        const mass = s.prob * s.reliable;
        if (near) norm(pattern).forEach((v, i) => (gesture[s.j][i] += mass * v));
        else
          s.vote.forEach((v, i) => {
            appearance[s.j][i] += mass * v;
            gesture[s.j][i] += (mass * v * pos) / neg;
          });
      }
      rows.forEach((e, j) => {
        const a = norm(appearance[j]),
          b = norm(gesture[j]);
        if (near && best(a) !== best(b)) return;
        const prior = norm(
          a.map((v, i) => (near ? (v + 0.02) * (b[i] + 0.02) : (b[i] + 0.035) / (v + 0.035))),
        );
        const ref = norm(team.map((i) => d.p[e.t][+(e.a === "block")][i]));
        ref[team.indexOf(e.i)] = Math.max(...ref) + 0.035;
        e.i = team[best(ref.map((v, i) => v * Math.sqrt(prior[i] + 0.04)))];
      });
    }
  }
}

export function receiveRoles(g: Grid, d: Scores, rows: Event[], ids: Ids, tracks: Float32Array) {
  const roles = rows.map((e) => e.i);
  if (g.p !== 12) return roles;
  for (const [lo, hi] of g.segments) {
    const serves = rows.filter((e) => e.a === "serve" && e.t >= lo && e.t < hi);
    if (serves.length < 4) continue;
    for (const side of [false, true]) {
      const team = range(12).filter((i) => g.near[lo][i] === side);
      let rally = -1;
      const touches = rows.flatMap((e, j) => {
        if (e.t < lo || e.t >= hi) return [];
        if (e.a === "serve") rally++;
        if (rally < 0 || !team.includes(e.i)) return [];
        const q = norm(team.map((i) => d.p[e.t][+(e.a === "block")][i]));
        return [{ e, j, rally, q, weight: q.map((v, k) => 0.3 * v + 0.7 * +(team[k] === e.i)) }];
      });
      for (const { e, j, rally, q } of touches) {
        const { t } = e,
          old = team.indexOf(e.i);
        if (
          e.a !== "pass" ||
          rows[j - 1]?.a !== "serve" ||
          t - rows[j - 1].t > 25 ||
          tracks[(t * 12 + e.i) * 5 + 4] > 0
        )
          continue;
        const other = touches.filter((s) => s.rally !== rally && s.e.a !== "serve");
        const total = six.map((i) => sum(other.map((s) => s.weight[i])));
        const passed = six.map((i) => sum(other.filter((s) => s.e.a === "pass").map((s) => s.weight[i])));
        const setter = norm(
          six.map((i) => 1 + sum(other.filter((s) => s.e.a === "set").map((s) => s.weight[i]))),
        );
        const spec = passed.map((v, i) => (v + 1.5) / (total[i] + 4) / 0.35);
        const window = range(25)
          .map((a) => clip(t + a - 12, 0, g.n - 1))
          .filter((k) => k >= lo && k < hi);
        const pool = norm(
          team.map((i) =>
            sum(
              range(9)
                .map((a) => clip(t + a - 4, 0, g.n - 1))
                .filter((k) => k >= lo && k < hi)
                .map((k) => d.p[k][0][i]),
            ),
          ),
        );
        const allowed = team.map(
          (i) =>
            i === e.i ||
            ![rows[j - 1], rows[j + 1]].some(
              (r) =>
                r &&
                r.i === i &&
                r.a !== "block" &&
                r.a !== "serve" &&
                r.t >= lo &&
                r.t < hi &&
                Math.abs(r.t - t) <= 30,
            ),
        );
        const signal = q.map((v, i) => 0.5 * (v + pool[i]));
        const score = signal.map((v, i) => (allowed[i] ? (0.01 + v) * spec[i] * (1 - setter[i]) ** 2 : 0));
        const k = best(score);
        if (
          k !== old &&
          score[k] >= 1.3 * score[old] &&
          signal[k] >= 0.04 &&
          spec[k] > 1.5 &&
          (setter[old] > 0.5 || (q[old] + q[k] >= 0.85 && pool[k] > pool[old]))
        )
          roles[j] = team[k];
        else if (!window.some((tick) => Math.abs(tick - t) <= 10 && ids[tick][e.i] >= 0)) {
          const next = rows[j + 1];
          if (next?.a !== "set" || next.t >= hi || next.t - t > 30) continue;
          const z = team.indexOf(next.i);
          if (z < 0 || q[z] + q[old] < 0.8 || setter[z] < 0.5) continue;
          const candidates = pool.map((v, i) =>
            i !== old && allowed[i] && spec[i] >= 1 && window.some((k) => ids[k][team[i]] >= 0) ? v : 0,
          );
          const pick = best(candidates);
          if (candidates[pick] >= 0.1) roles[j] = team[pick];
        }
      }
    }
  }
  return roles;
}
