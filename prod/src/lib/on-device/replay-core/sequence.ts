import { best, clip, F, Grid, norm, range, sum, type Scores, type Event } from "./grid";
import type { Action } from "../replay";
export const actions: Action[] = ["serve", "pass", "set", "attack", "freeball", "block"];
export const ordered = (a: Event, b: Event) => a.frame - b.frame || +(a.a === "block") - +(b.a === "block");
export function peaks(v: number[], lo: number, hi: number, gap = 3) {
  const ids: number[] = [];
  for (let t = lo; t < hi; t++)
    if (v[t] >= 0.025 && (t === lo || v[t] > v[t - 1]) && (t === hi - 1 || v[t] >= v[t + 1])) ids.push(t);
  const blocked = new Set<number>();
  return ids
    .sort((i, j) => v[j] - v[i])
    .filter((t) => {
      if (blocked.has(t)) return false;
      for (let i = t - gap + 1; i < t + gap; i++) blocked.add(i);
      return true;
    })
    .sort((i, j) => i - j);
}
export function calibrate(g: Grid, d: Scores) {
  const heat = d.u.map((v) => v[0]),
    valid = heat.map((v, i) => (g.valid[i] ? v : -1)),
    strong = peaks(valid, 0, g.n).filter((t) => valid[t] > 0.8);
  const strength =
    strong.length < 25
      ? 0
      : 3.5 * clip((strong.filter((t) => heat[t] < 0.96).length / strong.length - 0.25) / 0.15);
  if (strength)
    for (const [a, b] of g.segments)
      if (b - a > 4)
        for (let t = a; t < b; t++) {
          let support = false;
          for (let j = Math.max(a, t - 25); j < Math.min(b, t + 26); j++)
            if (Math.abs(j - t) >= 3 && d.u[j][0] >= 0.08) {
              support = true;
              break;
            }
          const v = clip(heat[t], 1e-7, 1 - 1e-7);
          heat[t] = F(1 / (1 + ((1 - v) / v) * Math.exp(support ? -strength : 0)));
        }
  return { heat, boosted: !!strength };
}
const transitions = [
  [0, 1, 0, 12, 2.4, 0],
  [1, 2, 1, 16, 3.2, 0],
  [1, 3, 1, 14, 3.6, -1.3],
  [1, 4, 1, 14, 3.6, -1.7],
  [1, 1, 0, 15, 3.9, -1.8],
  [2, 3, 1, 15, 2.8, 0],
  [2, 4, 1, 15, 3.4, -1.15],
  [3, 1, 0, 6.5, 2.45, 0],
  [3, 1, 1, 6.5, 2.45, 0],
  [4, 1, 0, 12.7, 2.4, 0],
];
const log = (x: number) => Math.log(Math.max(1e-6, x));
function primary(g: Grid, d: Scores, heat: number[], lo: number, hi: number) {
  const ts = peaks(heat, lo, hi).filter((t) => heat[t] >= 0.045),
    n = g.p,
    states = n * 5,
    side = g.near[lo];
  const edges = range(27).map((dt) => {
    const m = new Float32Array(states * states).fill((dt < 3 ? -20 : -5) * 1.3 + 2.35);
    if (dt >= 3)
      for (const [a, b, same, mu, sigma, support] of transitions) {
        const v = Math.max(-5, support - 0.5 * ((dt - mu) / (sigma * 1.17)) ** 2) * 1.3 + 2.35;
        for (let i = 0; i < n; i++)
          for (let j = 0; j < n; j++)
            if (i !== j && +(side[i] === side[j]) === same) m[(a * n + i) * states + b * n + j] = v;
      }
    return m;
  });
  const actors = ts.map((t) => d.p[t][0].map((q, i) => 0.75 * q + 0.25 * d.p[Math.max(lo, t - 1)][0][i]));
  const score = new Float32Array(states * ts.length),
    prev = new Int32Array(score.length).fill(-1);
  const final: number[] = [],
    at: number[] = [];
  let left = 0;
  ts.forEach((t, i) => {
    const window = [Math.max(lo, t - 1), t, Math.min(hi - 1, t + 1)],
      weights = norm(window.map((t) => heat[t]));
    const act = range(5).map((j) => sum(window.map((t, k) => weights[k] * d.a[t][j])));
    const unary = act.flatMap((v, j) =>
      actors[i].map((p) => 0.72 * log(v + 0.002) + 0.6 * log(p + 0.001) + (j === 4 ? 0.1 : 0)),
    );
    const odds = clip(log(heat[t]) - log(1 - heat[t]), -5, 4.3),
      offset = (odds < 0 ? odds * 0.55 : odds) - 1.4 - 0.4 * Math.max(...unary);
    while (left < i && t - ts[left] > 26) left++;
    final[i] = final[i - 1] ?? 0;
    at[i] = at[i - 1] ?? -1;
    for (let s = 0; s < states; s++) {
      const a = Math.floor(s / n),
        k = i * states + s;
      let v = [1.25, -1, -2.3, -1.3, -1.8][a] * 1.3 + (final[left - 1] ?? 0);
      prev[k] = at[left - 1] ?? -1;
      for (let j = left; j < i; j++) {
        const edge = edges[t - ts[j]];
        for (let r = 0; r < states; r++) {
          const candidate = F(edge[r * states + s] + score[j * states + r]);
          if (candidate > v) {
            v = candidate;
            prev[k] = j * states + r;
          }
        }
      }
      score[k] = v + unary[s] + offset;
      const value = score[k] + [-0.6, -0.55, -3.9, 0, -0.4][a] * 1.3;
      if (value > final[i]) {
        final[i] = value;
        at[i] = k;
      }
    }
  });
  const events: (Event & { prob: number[] })[] = [];
  for (let k = at[ts.length - 1]; k >= 0; k = prev[k]) {
    const i = Math.floor(k / states),
      t = ts[i];
    events.push({
      t,
      i: k % n,
      a: actions[Math.floor((k % states) / n)],
      frame: t * g.step,
      prob: actors[i],
    });
  }
  return events.reverse();
}
export function permutations(ids: number[]): number[][] {
  return ids.length
    ? ids.flatMap((i) => permutations(ids.filter((j) => j !== i)).map((p) => [i, ...p]))
    : [[]];
}
function rotation(scores: number[][], n: number) {
  let high = -Infinity,
    chosen = scores.map(() => -1);
  if (n < 2 || n > 5 || scores.length < n) return chosen;
  for (const order of permutations(range(n).slice(1))) {
    order.unshift(0);
    const back: number[][] = [];
    let last = order.map((i) => scores[0][i]);
    for (const row of scores.slice(1)) {
      const link: number[] = [];
      last = order.map((i, j) => {
        const candidates = last.map((s, k) => s + ((k + 1) % n === j ? 1.75 : 0)),
          idx = best(candidates);
        link.push(idx);
        return F(row[i] + candidates[idx]);
      });
      back.push(link);
    }
    let k = best(last);
    if (last[k] > high) {
      high = last[k];
      chosen = [order[k]];
      for (const link of back.reverse()) {
        k = link[k];
        chosen.unshift(order[k]);
      }
    }
  }
  return chosen;
}
function servers(events: ReturnType<typeof primary>, team: boolean[]) {
  const serves = events.filter((e) => e.a === "serve"),
    runs: (typeof serves)[] = [];
  for (const e of serves) {
    if (!runs.length || team[runs.at(-1)![0].i] !== team[e.i]) runs.push([]);
    runs.at(-1)!.push(e);
  }
  for (const side of [false, true]) {
    const members = range(team.length).filter((i) => team[i] === side),
      group = runs.filter((r) => team[r[0].i] === side);
    const scores = group.map((run) => {
      const q = members.map((i) => sum(run.map((e) => log(e.prob[i] + 0.02))));
      return q.map((s) => s - Math.max(...q));
    });
    const votes = rotation(scores, members.length);
    group.forEach((run, j) =>
      run.forEach((e) => {
        e.i =
          members[best(members.map((i, k) => log(e.prob[i] + 0.02) + scores[j][k] + 3 * +(votes[j] === k)))];
      }),
    );
  }
  const chosen = serves.map((e) => e.i);
  for (let j = 1; j < serves.length - 1; j++) {
    const i = chosen[j - 1],
      e = serves[j];
    if (
      i === chosen[j + 1] &&
      serves[j + 1].t - serves[j - 1].t <= 800 &&
      e.prob[i] >= 0.25 * Math.max(...e.prob)
    )
      e.i = i;
  }
}
export function sequence(g: Grid, d: Scores, heat: number[]) {
  const blocks = d.u.map((v) => v[1]);
  return g.segments.flatMap(([lo, hi]) => {
    const plays = primary(g, d, heat, lo, hi),
      team = g.near[lo];
    servers(plays, team);
    const events: Event[] = [...plays];
    for (const t of peaks(blocks, lo, hi, 4)) {
      if (blocks[t] < 0.4) continue;
      const ids = range(g.p),
        i = best(
          ids.map((j) =>
            sum(
              [-1, 0, 1].map((dt) => (t + dt < lo || t + dt >= hi ? 0 : blocks[t + dt] * d.p[t + dt][1][j])),
            ),
          ),
        );
      let threshold = 0.97;
      for (const [k, e] of plays.entries()) {
        if (e.t > t) break;
        if (e.a !== "attack" || e.t < t - 3 || team[e.i] === team[i]) continue;
        const next = plays[k + 1];
        threshold = !next || next.t > e.t + 16 ? 0.7 : team[e.i] === team[next.i] ? 0.4 : 0.9;
        break;
      }
      if (blocks[t] >= threshold) events.push({ t, i, a: "block", frame: t * g.step });
    }
    return events.sort(ordered);
  });
}
