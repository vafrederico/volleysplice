import {
  Grid,
  range,
  sum,
  best,
  norm,
  clip,
  softmax,
  type Event,
  type Features,
  type Scores,
  type Model,
} from "./grid";
import { sequence, calibrate, ordered } from "./sequence";
import { exchange } from "./exchange";

function reassign(g: Grid, d: Scores, rows: Event[], motion: number[][], lo: number, hi: number) {
  const votes = new Map<number, number[]>(),
    get = (t: number) => votes.get(t) ?? d.p[t][0];
  rows.forEach((e, j) => {
    if (e.a === "block" || e.a === "serve") return;
    for (const t of [e.t, Math.max(lo, e.t - 1)])
      votes.set(t, norm(get(t).map((v, i) => (v + 0.001) * (motion[j][i] + 0.001))));
  });
  const main = rows.filter((e) => e.a !== "block");
  if (main.length < 5) return;
  const team = g.near[lo],
    side = main.map((e) => team[e.i]);
  let turn = 0;
  const linked = main.map((e, j) => j > 0 && e.a !== "serve" && e.t - main[j - 1].t <= 26);
  const rally = linked.map((v) => (v ? turn : ++turn));
  const before = main.map((_, j) => (linked[j] ? main[j - 1].a : null));
  const prev = main.map((_, j) => (linked[j] && side[j] === side[j - 1] ? main[j - 1].i : -1));
  const next = main.map((_, j) => (linked[j + 1] && side[j] === side[j + 1] ? main[j + 1].i : -1));
  const raw = main.map(({ t }) => get(t).map((v, i) => 0.75 * v + 0.25 * get(Math.max(lo, t - 1))[i]));
  main.forEach((e, j) => {
    if (e.a === "serve" || prev[j] === e.i || next[j] === e.i) return;
    const window = [Math.max(lo, e.t - 1), e.t, Math.min(hi - 1, e.t + 1)],
      heat = window.map((t) => d.u[t][0]);
    const prior = range(g.p).fill(2);
    main.forEach((v, k) => {
      if (rally[k] === rally[j] || v.a !== e.a) return;
      const relevant =
        (before[k] === before[j] && prev[k] === prev[j]) || (next[k] === next[j] && next[k] >= 0);
      for (let i = 0; i < g.p; i++) prior[i] += raw[k][i] * (relevant ? 3 : 1);
    });
    e.i = best(
      prior.map((v, i) => {
        if (team[i] !== side[j] || i === prev[j] || i === next[j]) return -Infinity;
        const avg = sum(window.map((t, k) => heat[k] * get(t)[i])) / Math.max(0.001, sum(heat));
        return Math.log(Math.max(1e-6, 0.65 * avg + 0.35 * raw[j][i])) + 0.7 * Math.log(v);
      }),
    );
  });
}
function verify(
  g: Grid,
  d: Scores,
  f: Features,
  rows: Event[],
  z: Map<number, number[][]>,
  lo: number,
  hi: number,
  heat: number[],
  boosted: boolean,
) {
  const side = g.near[lo],
    u = (t: number) => d.u[t][0],
    out: Event[] = [];
  rows.forEach((e, j) => {
    let { t, i, a } = e;
    const next = rows[j + 1],
      end = !next || next.t - t > 26 || next.a === "serve",
      post = z.get(t)![i],
      q = 1 - post[6],
      p = d.p[t][0][i];
    if (a === "block") {
      if ((end || side[next.i] === side[i]) && (q < 0.5 || (d.u[t][1] < 0.9 && q < 0.96))) return;
    } else if (end) {
      if (a === "pass" && q < 0.2 && (p < 0.8 || !boosted)) return;
      if (a === "serve" && u(t) < 0.55 && post[0] < 0.2 && d.a[t][0] < 0.95) return;
      if (a !== "serve" && a !== "pass" && q < 0.2 && p < 0.65) return;
    }
    if (a === "attack" || a === "freeball") {
      const value = (k: number) => Math.sqrt(post[k] + 0.005) * (d.a[t][k] + 0.005),
        k = value(3) >= value(4) ? 3 : 4;
      if (post[k] > 0.6) a = k === 3 ? "attack" : "freeball";
    }
    out.push({ ...e, a });
  });
  for (const [j, e] of rows.entries()) {
    if (!["serve", "attack", "freeball"].includes(e.a)) continue;
    const start = e.t,
      stop = rows[j + 1]?.t ?? hi;
    let score = 0.2,
      pick: Event | undefined;
    for (let t = start + (e.a === "serve" ? 8 : 3); t < Math.min(stop - 4, hi - 1, start + 17); t++) {
      if (u(t) < Math.max(0.008, u(t - 1), u(t + 1)) || best(d.a[t]) !== 1) continue;
      const i = best(d.p[t][0]),
        trusted = d.p[t][0][i] * d.a[t][1];
      if (side[i] === side[e.i] || trusted < 0.35) continue;
      if (
        u(t) <= 0.9 &&
        [151, 163, 175].some((c) => [-1, 0, 1].every((k) => f.x[((t + k) * g.p + i) * 199 + c] < 1))
      )
        continue;
      const q = z.get(t)![i],
        v = trusted * ((1 - q[6]) * 0.6 + q[1] * 0.4) * heat[t] ** 0.35;
      if (v > 0.2 && v >= score) {
        score = v;
        pick = { t, frame: t * g.step, i, a: "pass" };
      }
    }
    if (pick) out.push(pick);
  }
  for (let t = lo; t < hi; t++) {
    if (
      u(t) < 0.25 ||
      d.a[t][0] <= 0.85 ||
      d.u.slice(Math.max(lo, t - 3), Math.min(hi, t + 4)).some((v) => v[0] > u(t))
    )
      continue;
    const i = best(d.p[t][0]);
    if (
      d.p[t][0][i] < 0.5 ||
      z.get(t)![i][0] < 0.7 ||
      rows.some((e) => Math.abs(t - e.t) < 13) ||
      out.some((e) => Math.abs(t - e.t) < 13)
    )
      continue;
    out.push({ a: "serve", t, i, frame: t * g.step });
  }
  return out.sort(ordered);
}
function possession(g: Grid, d: Scores, rows: Event[], z: Map<number, number[][]>, hi: number) {
  const out: Event[] = [];
  rows.forEach((e, j) => {
    if (e.a === "block") {
      out.push(e);
      return;
    }
    let { t, i, a } = e;
    const own = g.near[t][i],
      prev = rows[j - 1],
      next = rows[j + 1],
      left = prev ? t - prev.t : 1000,
      right = next ? next.t - t : 1000;
    const before = left <= 26 ? prev.a : null,
      after = right <= 26 && next.a !== "serve" ? next.a : null;
    const incoming = before && g.near[t][prev.i] !== own,
      cross = after && g.near[t][next.i] !== own;
    const [serve, pass, , swing, free] = d.a[t],
      q = z.get(t)![i],
      h = d.u[t][0];
    if (a === "set" && incoming && before === "pass" && left >= 16 && after && !cross && pass > 0.15)
      a = "pass";
    if (a === "freeball") {
      if (before === "pass" && !incoming && !after && q[2] > 0.25 && pass > 0.5) a = "set";
      else if (incoming && (before === "set" || before === "pass") && cross && pass > 0.1) a = "pass";
    }
    if (a === "set" && cross && after !== "pass" && after !== "block" && right >= 8)
      a = right >= 12 ? "freeball" : "attack";
    if (
      a === "freeball" &&
      before === "pass" &&
      !incoming &&
      (!after || cross) &&
      swing > 0.25 &&
      swing > 0.67 * free
    )
      a = "attack";
    if (!after && a === "serve" && (serve < 0.25 || (h < 0.3 && q[0] < 0.5))) return;
    const returned = before && ["attack", "serve", "freeball"].includes(before);
    if (!after && a === "pass" && returned && left < 10 && h < 0.15 && q[1] < 0.05) return;
    if (a === "serve" && left <= 40 && before !== "serve" && cross && swing > 0.25 && swing > 0.6 * serve) {
      const who = best(d.p[t][0]);
      if (g.near[t][who] === own) {
        a = "attack";
        i = who;
      }
    }
    out.push({ ...e, a, i });
    if (a === "pass" && incoming && returned && left >= 5 && (!after || right >= 21))
      for (let k = t + 7; k < Math.min(t + 25, t + right - 4, hi - 1); k++) {
        if (d.u[k][0] < Math.max(0.25, d.u[k - 1][0], d.u[k + 1][0])) continue;
        const who = best(d.p[k][0]);
        if (g.near[k][who] === own && who !== i && d.p[k][0][who] >= 0.7 && d.a[k][2] >= 0.7) {
          out.push({ t: k, frame: k * g.step, i: who, a: "set" });
          break;
        }
      }
  });
  return out.sort(ordered);
}
export async function verifyEvents(g: Grid, d: Scores, f: Features, infer: Model) {
  const { heat, boosted } = calibrate(g, d),
    initial = sequence(g, d, heat),
    events: Event[] = [];
  const { p } = g;
  for (const [lo, hi] of g.segments) {
    const rows = exchange(
      g,
      d,
      f,
      initial.filter((e) => e.t >= lo && e.t < hi),
      lo,
      hi,
      boosted,
    );
    if (!rows.length) continue;
    const post = new Map<number, number[][]>(),
      motion: number[][] = [];
    for (const check of [false, true]) {
      const ticks = rows.map((e) => e.t),
        batch = check ? 32 : 64;
      if (check) {
        const mask = new Set(ticks);
        ticks.length = 0;
        for (let t = lo; t < hi; t++)
          if (
            mask.has(t) ||
            d.u[t][0] >= Math.max(0.008, t === lo ? 0 : d.u[t - 1][0], t + 1 === hi ? 0 : d.u[t + 1][0])
          )
            ticks.push(t);
      }
      for (let k = 0; k < ticks.length; k += batch) {
        const group = ticks.slice(k, k + batch),
          n = group.length;
        const data = new Float32Array(n * 13 * p * 200),
          scene = new Float32Array(n * 13 * 88);
        group.forEach((tick, j) => {
          for (let a = 0; a < 13; a++) {
            const t = clip(tick + a - 6, lo, hi - 1),
              id = j * 13 + a;
            if (check) scene.set(f.scene.subarray(t * 88, t * 88 + 88), id * 88);
            for (let i = 0; i < p; i++) {
              const offset = (id * p + i) * 200,
                b = (t * p + i) * 199;
              data.set(f.x.subarray(b, b + 199), offset);
              data[offset + 199] = g.near[t][i] ? 1 : -1;
            }
          }
        });
        const dims = [n, 13, p, 200];
        if (check) {
          const [logits] = await infer("check.onnx", { actor: [data, dims], scene: [scene, [n, 13, 88]] });
          group.forEach((t, j) =>
            post.set(
              t,
              range(p).map((i) => softmax(Array.from(logits.subarray((j * p + i) * 7, (j * p + i + 1) * 7)))),
            ),
          );
        } else {
          const [actor] = await infer("motion.onnx", { local: [data, dims] });
          group.forEach((_, j) => motion.push(Array.from(actor.subarray(j * p, j * p + p))));
        }
      }
    }
    reassign(g, d, rows, motion, lo, hi);
    events.push(...possession(g, d, verify(g, d, f, rows, post, lo, hi, heat, boosted), post, hi));
  }
  return events;
}
