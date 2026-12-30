import head from "../../../../../models/replay-v1/return-head.json";
import { best, clip, Grid, quantile, range, sum, type Event, type Features, type Scores } from "./grid";
import { ordered } from "./sequence";

function trim(rows: Event[], d: Scores) {
  const groups: Event[][] = [];
  for (const r of rows)
    if (r.a !== "block") {
      if (!groups.length || r.a === "serve" || r.t - groups.at(-1)!.at(-1)!.t > 24) groups.push([]);
      groups.at(-1)!.push(r);
    }
  const remove = new Set(groups.filter((group) => group.every((r) => d.u[r.t][0] < 0.1)).flat());
  return rows.filter((r) => !remove.has(r));
}
function possession(g: Grid, rows: Event[], d: Scores) {
  const main = rows.filter((e) => e.a !== "block"),
    actions = main.map((e) => e.a),
    side = main.map((e) => g.near[e.t][e.i]);
  main.forEach((e, i) => {
    const prev = i > 0 && e.t - main[i - 1].t <= 26 && e.a !== "serve",
      flight = main[i + 1]?.t - e.t,
      next = flight <= 26 && actions[i + 1] !== "serve";
    const same = prev && side[i - 1] === side[i],
      cross = next && side[i] !== side[i + 1];
    const [, pass, set, attack, free] = d.a[e.t];
    if (e.a === "attack" && same && actions[i - 1] === "set" && cross) {
      if (flight >= 8 && free > attack) e.a = "freeball";
    } else if (e.a === "freeball" && same && actions[i - 1] === "pass") {
      if (cross && (attack > 0.55 || (set > 0.6 && flight <= 12))) e.a = "attack";
      else if (!next && set > 0.8) e.a = "set";
    } else if (e.a === "set" && cross && actions[i + 1] === "pass")
      e.a = flight >= 13 ? "freeball" : "attack";
    else if (
      e.a === "pass" &&
      prev &&
      !same &&
      actions[i - 1] === "pass" &&
      next &&
      !cross &&
      actions[i + 1] === "attack" &&
      set > pass
    )
      e.a = "set";
  });
}
export function exchange(
  g: Grid,
  d: Scores,
  f: Features,
  events: Event[],
  lo: number,
  hi: number,
  boosted: boolean,
) {
  const rows = boosted ? trim(events, d) : events;
  possession(g, rows, d);
  const audio = (t: number, n: number, start: number, width = 1) =>
    sum(range(width).map((i) => Math.max(...range(n).map((j) => f.scene[(t + j) * 88 + 52 + start + i])))) /
    width;
  const impact = (t: number, n: number) => [audio(t, n, 31), audio(t, n, 21, 4), audio(t, n, 14, 7)];
  const local = (t: number, p: number, k: number, r = 1) =>
    range(2 * r + 1).map((j) => f.x[(clip(t + j - r, lo, hi - 1) * g.p + p) * 199 + k]);
  const keep = rows.map(({ a, t, i }, j) => {
    if (
      !j ||
      a === "serve" ||
      a === "block" ||
      (rows[j + 1]?.a !== "serve" && rows[j + 1]?.t - t <= 26) ||
      t <= lo ||
      t >= hi - 1 ||
      d.u[t][0] >= 0.95
    )
      return true;
    const [flux, rise] = impact(t - 1, 3);
    if (Math.max(flux, rise) >= 1) return true;
    return (
      d.p[t][0][i] >= 0.5 &&
      (Math.max(...local(t, i, 163)) >= 2 ||
        (!["attack", "freeball", "pass"].includes(rows[j - 1].a) && local(t, i, 0).some(Boolean)))
    );
  });
  const extra: Event[] = [];
  rows.forEach(({ t, i, a }, j) => {
    if (!keep[j] || !(a === "serve" || a === "attack")) return;
    const next = rows[j + 1],
      serve = a === "serve",
      stop = next?.t ?? hi;
    if (next?.a === "block" || (serve && (!next || next.a !== "pass" || stop - t > 26))) return;
    let quality = 0,
      tick = 0,
      p = 0;
    for (let k = t + (serve ? 6 : 3); k < Math.min(t + (serve ? 17 : 9), stop - 3, hi - 1); k++) {
      const actor = best(d.p[k][0]),
        h = d.u[k][0],
        v = d.a[k][1],
        c = d.p[k][0][actor];
      if (g.near[t][i] !== g.near[t][actor] && h >= 0.15 && v >= 0.9 && c >= 0.9 && h * v * c >= quality) {
        quality = h * v * c;
        tick = k;
        p = actor;
      }
    }
    if (!quality || quantile(impact(tick, 2)) < 1) return;
    if (serve) {
      if (
        next.i !== p ||
        !keep[j + 1] ||
        stop - tick > 7 ||
        [163, 175].some((k) => Math.max(...local(tick, p, k)) < 1)
      )
        return;
      keep[j + 1] = false;
    }
    extra.push({ a: "pass", i: p, t: tick, frame: tick * g.step });
  });
  const out = rows
    .filter((_, i) => keep[i])
    .concat(extra)
    .sort(ordered);
  out.forEach((e, j) => {
    if (e.a !== "attack" && e.a !== "freeball") return;
    const { t, i } = e,
      next = out[j + 1],
      gap = next?.t - t;
    if (next?.a === "block" && gap <= 3) return;
    const z = [
      sum(local(t, i, 0, 3)) / 7,
      ...[9, 10, -112, 113, -105, -145, -148, 39, 37, 44, 49, 171, 170, -170, 159, 195, 198].map((k) =>
        (k < 0 ? Math.min : Math.max)(...local(t, i, Math.abs(k), 3)),
      ),
    ];
    const start = Math.max(lo, t - 1),
      n = Math.min(hi, t + 2) - start;
    z.push(audio(start, n, 31), audio(start, n, 21, 7), audio(start, n, 14, 7), audio(start, n, 32));
    let score =
      head.bias +
      sum(z.map((v, k) => clip((v - head.center[k]) / head.scale[k], -4, 4) * head.weights[k])) +
      0.5 * Math.log((d.a[t][3] + 0.04) / (d.a[t][4] + 0.04)) +
      0.7;
    if (next?.a === "pass" && gap < 20 && g.near[t][i] !== g.near[t][next.i])
      score += clip((10 - gap) * 0.22, -1.1, 1.1);
    if (score < -0.5) e.a = "freeball";
    if (score > 0.5) e.a = "attack";
  });
  return out;
}
