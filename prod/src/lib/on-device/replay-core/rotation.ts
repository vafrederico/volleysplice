import { Grid, best, clip, norm, quantile, range, softmax, sum, type Event, type Scores } from "./grid";
import { permutations, sequence } from "./sequence";
import type { View } from "./finish";
const six = range(6);
const orders = permutations(six.slice(1)).flatMap((row) => {
  const a = [0, ...row];
  return six.map((i) => a.slice(i).concat(a.slice(0, i)));
});
function similarity(a: number[], b: number[]) {
  return sum(a.map((x, j) => x * b[j]));
}
function copy(d: Scores) {
  return { ...d, p: d.p.map((row) => row.map((p) => p.slice())) };
}
function update(
  d: Scores,
  t: number,
  channel: number,
  team: number[],
  lo: number,
  hi: number,
  weight: number[],
) {
  for (let k = Math.max(lo, t - 1); k < Math.min(t + 2, hi); k++) {
    const row = d.p[k][channel],
      old = team.map((i) => row[i]),
      mass = sum(old);
    norm(old.map((v, i) => v * weight[i])).forEach((v, i) => (row[team[i]] = v * mass));
  }
}
function setters(g: Grid, d: Scores) {
  const heat = d.u.map((v) => v[0]),
    initial = sequence(g, d, heat),
    out = copy(d);
  for (const [lo, hi] of g.segments) {
    const team = range(g.p).filter((i) => !g.near[lo][i]);
    let serving: boolean | undefined,
      changes = 0;
    const sets: { t: number; turn: number }[] = [];
    for (const { t, i, a } of initial)
      if (t >= lo && t < hi) {
        const far = team.includes(i);
        if (a === "serve" && serving !== far) {
          serving = far;
          changes++;
        }
        if (a === "set" && far) sets.push({ t, turn: changes });
      }
    if (sets.length < 2) continue;
    const vote = sets.map(({ t }) =>
      norm(team.map((i) => d.p[t][0][i] + 0.5 * d.p[Math.max(lo, t - 1)][0][i])).map(
        (v) => 0.75 * v + 0.25 / 6,
      ),
    );
    const prior = sets.map(() => six.map(() => 1));
    for (const step of [1, -1]) {
      let j = step > 0 ? 0 : sets.length - 1,
        q = vote[j];
      for (j += step; j >= 0 && j < sets.length; j += step) {
        const keep = 0.92 * 0.9 ** Math.abs(sets[j].turn - sets[j - step].turn);
        q = norm(
          q.map((v, i) => {
            const next = v * keep + (1 - keep) / 6;
            prior[j][i] *= next;
            return next * vote[j][i];
          }),
        );
      }
    }
    sets.forEach(({ t }, j) =>
      update(
        out,
        t,
        0,
        team,
        lo,
        hi,
        norm(prior[j]).map((v) => (0.25 + v * 4.5) ** 2),
      ),
    );
  }
  return sequence(g, out, heat);
}
// Pairwise depth and lateral ordering using both projected identity views.
function geometry(g: Grid, views: View[], team: number[], lo: number, hi: number, near: boolean) {
  const rel = six.map(() => six.map(() => [0, 0]));
  for (let t = lo; t < hi; t++) {
    const pos = six.map(() => [0, 0, 0, 0]);
    for (const { ids, projection } of views)
      for (const i of team) {
        const det = g.detections[t][ids[t][i]];
        if (!det) continue;
        const [l, y, r, b, c] = det.box,
          h = clip(b - y, 20, 150),
          x = 480 - 0.5 * (l + r),
          z = 0.8 * b + 0.2 * (h + 300);
        team.forEach((p, j) => {
          const w = 0.5 * (0.3 + 0.7 * clip(c)) * (projection?.[t][i][p] ?? +(i === p));
          pos[j][0] += w * (near ? -x : x);
          pos[j][1] += w * (near ? 700 - z : z);
          pos[j][2] += w * h;
          pos[j][3] += w;
        });
      }
    for (const a of pos) for (let k = 0; k < 3; k++) a[k] /= Math.max(0.01, a[3]);
    pos.forEach((a, i) =>
      pos.forEach((b, j) => {
        const h = Math.max(30, 0.5 * (a[2] + b[2]));
        for (let k = 0; k < 2; k++)
          rel[i][j][k] += (a[3] * b[3] * Math.tanh((a[k] - b[k]) / (h * (k ? 0.17 : 0.9)))) / (hi - lo);
      }),
    );
  }
  return rel;
}
// Each cyclic order has six possible starting servers. Marginalize over
// missed changes of service in both time directions.
function lineup(times: number[], own: boolean[], beliefs: number[][]) {
  const moves = times.slice(1).map((t, j) => {
    const delta = +(own[j + 1] && !own[j]),
      miss = Math.min(0.4, 0.16 * (1 + Math.max(0, t - times[j] - 300) / 100));
    const prob = six.map(() => 0.001);
    prob[delta] = 1 - miss;
    prob[delta + 1] = miss;
    if (delta) prob[0] += 0.008;
    return prob.map(Math.log);
  });
  function pass(step: number) {
    const scores = times.map(() => new Float64Array(720));
    for (let j = step === 1 ? 1 : times.length - 2; j >= 0 && j < times.length; j += step) {
      const move = moves[Math.min(j, j - step)];
      for (let i = 0; i < 720; i++) {
        const values = six.map((k) => {
          const index = i - (i % 6) + k;
          return scores[j - step][index] + beliefs[j - step][index] + move[(6 + step * ((i % 6) - k)) % 6];
        });
        const max = Math.max(...values);
        scores[j][i] = max + Math.log(sum(values.map((v) => Math.exp(v - max))));
      }
    }
    return scores;
  }
  const forward = pass(1),
    back = pass(-1);
  return beliefs.map((row, j) => {
    const post = softmax(row.map((v, i) => v + forward[j][i] + back[j][i])),
      slots = six.map(() => six.map(() => 0));
    orders.forEach((order, i) => order.forEach((player, k) => (slots[k][player] += post[i])));
    return slots;
  });
}
function field(
  g: Grid,
  views: View[],
  raw: Scores[],
  out: Scores,
  team: number[],
  rows: Event[],
  lo: number,
  hi: number,
  times: number[],
  own: boolean[],
  phase: number[][],
) {
  const ends = times.slice();
  let j = -1;
  for (const e of rows) {
    if (e.a === "serve") j++;
    if (j >= 0) ends[j] = e.t + 8;
  }
  const turn = new Int32Array(g.n);
  j = -1;
  const source: { t: number; x: number; y: number; h: number; vote: number[]; q: number }[] = [];
  let stride = 0;
  for (let t = lo; t < hi; t++) {
    while (times[j + 1] <= t + 12) j++;
    turn[t] = j;
    if (j < 0 || t > ends[j] || stride++ % 2) continue;
    const votes = new Map<number, number[][]>();
    for (const { ids, projection } of views)
      ids[t].forEach((slot, i) => {
        if (slot < 0) return;
        if (!votes.has(slot)) votes.set(slot, []);
        votes.get(slot)!.push(team.map((p) => projection![t][i][p]));
      });
    for (const [slot, items] of votes) {
      const vote = six.map((i) => sum(items.map((v) => v[i])) / items.length);
      if (sum(vote) <= 0.5) continue;
      const [l, u, r, b, c] = g.detections[t][slot].box;
      source.push({
        t,
        x: (l + r) / 2,
        y: b,
        h: clip(b - u, 25, 180),
        vote,
        q: (0.35 + 0.65 * c) * Math.max(...vote),
      });
    }
  }
  if (!source.length) return;
  const h = quantile(source.map((v) => v.h)),
    match = phase.map((v) => phase.map((w) => similarity(v, w)));
  for (const e of rows) {
    if (e.t < times[0] || e.a === "serve" || e.a === "set" || !team.includes(e.i)) continue;
    const channel = +(e.a === "block"),
      post = [six.map(() => 0), six.map(() => 0)];
    for (let t = Math.max(lo, e.t - 1); t < Math.min(hi, e.t + 2); t++)
      views.forEach(({ ids }, v) => {
        const a = turn[t];
        ids[t].forEach((slot, i) => {
          const weight = raw[v].p[t][channel][i];
          if (slot < 0 || weight <= 0.01) return;
          const [l, u, r, b] = g.detections[t][slot].box,
            x = (l + r) / 2,
            height = clip(b - u, 25, 180);
          const votes = [six.map(() => 0.25), six.map(() => 0.25)];
          for (const s of source) {
            const dist =
              ((x - s.x) / (0.75 * h)) ** 2 +
              ((b - s.y) / (0.16 * h)) ** 2 +
              ((height - s.h) / (0.3 * h)) ** 2;
            if (dist > 6.25) continue;
            const c = turn[s.t],
              dt = Math.abs(s.t - t),
              ds = Math.abs(Math.min(55, t - times[a]) - Math.min(55, s.t - times[c]));
            const affinity =
              Math.exp(-0.5 * dist) *
              s.q *
              (a === c
                ? +(dt >= 4) * Math.exp(-dt / 16)
                : match[a][c] * (0.12 + 0.88 * Math.exp(-ds / 15)) * (own[a] === own[c] ? 1 : 0.3));
            for (let k = 0; k < 6; k++) votes[+(c === a)][k] += affinity * s.vote[k];
          }
          votes.forEach((q, k) =>
            norm(q).forEach((v, i) => (post[k][i] += v * weight * (t === e.t ? 0.25 : 0.125))),
          );
        });
      });
    const mass = sum(post[0]);
    if (mass <= 0.01) continue;
    const local = norm(post[1]),
      prior = norm(norm(post[0]).map((v, i) => v * (local[i] + 0.08)));
    update(
      out,
      e.t,
      channel,
      team,
      lo,
      hi,
      prior.map((v) => (v + 0.065) ** (2 * Math.min(1, 1.5 * mass))),
    );
  }
}
function adjust(g: Grid, d: Scores, events: Event[], views: View[], raw: Scores[], formation: boolean) {
  const out = copy(d);
  for (const [lo, hi] of g.segments) {
    const rows = events.filter((e) => e.t >= lo && e.t < hi),
      serves = rows.filter((e) => e.a === "serve"),
      times = serves.map((e) => e.t);
    if (times.length < (formation ? 6 : 3)) continue;
    let turn = -1;
    const turns = rows.map((e) => {
      while (e.t >= times[turn + 1]) turn++;
      return turn;
    });
    for (const near of formation ? [false] : [false, true]) {
      const team = range(12).filter((i) => g.near[lo][i] === near),
        own = serves.map((e) => team.includes(e.i));
      const q = rows.map((e) =>
        norm(
          team.map((i) =>
            e.a === "block"
              ? d.p[e.t][1][i]
              : 0.75 * d.p[e.t][0][i] + 0.25 * d.p[Math.max(lo, e.t - 1)][0][i],
          ),
        ),
      );
      const beliefs = times.map((t, j) => {
        const v = geometry(
          g,
          views,
          team,
          Math.max(lo, t - (formation ? 12 : 13)),
          Math.min(hi, t + 2),
          near,
        );
        const net = six.map(() => 0);
        rows.forEach((e, k) => {
          if (turns[k] === j && team.includes(e.i) && (e.a === "block" || e.a === "attack"))
            q[k].forEach((w, i) => (net[i] += w * (e.a === "block" ? 1.5 : 1)));
        });
        const serve = q[rows.indexOf(serves[j])];
        return orders.map(([a, b, c, r, f, h]) => {
          const depth = v[c][h][1] + v[r][f][1] + (own[j] ? 0 : v[b][a][1]);
          const lateral = v[b][c][0] + v[c][r][0] + v[h][f][0] + (own[j] ? 0 : v[a][h][0]);
          if (formation)
            return 0.3 * (depth + 0.6 * lateral) + (own[j] ? 2 * Math.log(0.025 + d.p[t][0][team[a]]) : 0);
          return (
            depth +
            0.6 * lateral +
            (own[j] ? Math.log(0.045 + serve[a]) : 0) +
            sum([b, c, r].map((i) => 0.65 * net[i] + sum(v[i].map((z) => z[1])) / 12))
          );
        });
      });
      const slots = lineup(times, own, beliefs),
        phase = slots.map((v) => v[0]);
      if (formation) {
        field(g, views, raw, out, team, rows, lo, hi, times, own, phase);
        continue;
      }
      rows.forEach((e, k) => {
        const j = turns[k];
        if (j < 0 || !team.includes(e.i)) return;
        let w: number[] | undefined;
        if (e.a === "pass" && rows[k - 1]?.a === "serve")
          w = six.map((i) => (1.5 - slots[j][1][i] - slots[j][2][i] - slots[j][3][i]) ** 0.65);
        if (!near && e.a === "serve" && Math.max(...q[k]) < 0.65 && q[k][best(phase[j])] >= 0.1)
          w = phase[j].map((v) => (0.25 + 4.5 * v) ** 1.5);
        if (!near && e.a === "set") {
          const count = six.map(() => 0.75);
          rows.forEach((r, i) => {
            if (r.a === "set" && team.includes(r.i) && turns[i] >= 0 && turns[i] !== j) {
              const weight = similarity(phase[j], phase[turns[i]]) + 0.08;
              norm(q[i].map((v) => v ** 0.75)).forEach((v, p) => (count[p] += weight * v));
            }
          });
          w = count;
        }
        if (w) update(out, e.t, 0, team, lo, hi, w);
      });
    }
  }
  return out;
}
export function sixes(g: Grid, views: View[], raw: Scores[]) {
  const [a, b] = raw;
  const mix = (x: number[][], y: number[][]) => x.map((v, t) => v.map((w, i) => (w + y[t][i]) / 2));
  const d: Scores = {
    u: mix(a.u, b.u),
    a: mix(a.a, b.a),
    p: a.p.map((row, t) =>
      row.map((_, ch) =>
        norm(
          range(12).map((i) =>
            sum(
              views.map(({ projection }, v) =>
                projection
                  ? sum(raw[v].p[t][ch].map((val, j) => val * projection[t][j][i]))
                  : raw[v].p[t][ch][i],
              ),
            ),
          ),
        ),
      ),
    ),
  };
  let events = setters(g, d);
  const corrected = views[0].projection ? adjust(g, d, events, views, raw, true) : d;
  if (corrected !== d) events = setters(g, corrected);
  const revised = adjust(g, corrected, events, views, raw, false);
  return { stream: corrected, revised, events: setters(g, revised) };
}
