import { clip, type Grid, type Ids } from "./grid";
import { identify, type Tracking } from "./identity";

// Five seconds in each direction on the 10 Hz grid.
const horizon = 50;
const travel = Float64Array.from({ length: horizon + 1 }, (_, age) => (1 - 0.88 ** age) / 0.12);

function clearBodies(g: Grid, ids: Ids) {
  const clear = new Uint8Array(g.n * g.p);
  for (let t = 0; t < g.n; t++) {
    const row = ids[t], frame = g.detections[t];
    for (let i = 0; i < g.p; i++) {
      if (row[i] < 0) continue;
      const a = frame[row[i]].box;
      if (a[4] < 0.25) continue;
      const area = (a[2] - a[0]) * (a[3] - a[1]);
      clear[t * g.p + i] = 1;
      for (let j = 0; j < g.p; j++) {
        if (j === i || row[j] < 0) continue;
        const b = frame[row[j]].box;
        const overlap = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
          Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        if (overlap > 0.3 * Math.min(area, (b[2] - b[0]) * (b[3] - b[1]))) {
          clear[t * g.p + i] = 0;
          break;
        }
      }
    }
  }
  return clear;
}

function velocity(axis: Float32Array, a: number, b: number, c: number, limit: number) {
  const first = axis[b] - axis[a];
  return first + 0.6 * clip(axis[c] - axis[b] - first, -limit, limit);
}

export function motionCost(g: Grid, tr: Tracking, cost: Float32Array, ids: Ids) {
  const { x, y, h, width, valid } = tr;
  const clear = clearBodies(g, ids), adjusted = cost.slice();
  for (const [lo, hi] of g.segments)
    for (const step of [1, -1])
      for (let i = 0; i < g.p; i++) {
        let origin = -1, vx = 0, vy = 0, age = 0, streak = 0, prev = -1, before = -1;
        for (let t = step > 0 ? lo : hi - 1; t >= lo && t < hi; t += step) {
          // Score this tick before using it as evidence. Never insert a predicted box.
          if (origin >= 0 && ++age <= horizon) {
            const px = x[origin] + vx * travel[age], py = y[origin] + vy * travel[age];
            for (let k = t * width; k < t * width + g.detections[t].length; k++) {
              const key = k * g.p + i;
              if (!valid[k] || cost[key] === -2) continue;
              const radius = (0.15 + 0.075 * age) * Math.max(1, 0.5 * (h[origin] + h[k]));
              const d2 = ((x[k] - px) ** 2 + 0.7 * (y[k] - py) ** 2) / (radius * radius);
              adjusted[key] += (1 - age / (horizon + 1)) * (0.16 * d2 / (4 + d2) - 0.08 / (1 + d2));
            }
          }
          if (!clear[t * g.p + i]) {
            streak = 0;
            continue;
          }
          const k = t * width + ids[t][i];
          if (streak && (x[k] - x[prev]) ** 2 + (y[k] - y[prev]) ** 2 >= (0.38 * h[prev]) ** 2) streak = 0;
          if (++streak >= 3) {
            origin = k;
            age = 0;
            vx = velocity(x, before, prev, k, 0.05 * h[prev]);
            vy = velocity(y, before, prev, k, 0.05 * h[prev]);
          }
          before = prev;
          prev = k;
        }
      }
  return adjusted;
}

// Compare complete one-to-one assignments over each disputed interval. Use
// the original costs so that a motion prediction cannot confirm itself.
export function selectPaths(g: Grid, tr: Tracking, cost: Float32Array, initial: Ids, proposed: Ids) {
  const { x, y, h, width } = tr;
  const difference = new Float64Array(g.n);
  const changed = (t: number, i: number) => initial[t][i] !== proposed[t][i];
  const result = initial.slice();
  for (const [lo, hi] of g.segments) {
    for (const ids of [initial, proposed]) {
      const sign = ids === proposed ? 1 : -1;
      for (let i = 0; i < g.p; i++) {
        let last = -1;
        for (let t = lo; t < hi; t++) {
          const slot = ids[t][i], k = t * width + slot;
          const here = changed(t, i);
          if (here) difference[t] += sign * (slot < 0 ? 0.85 : cost[k * g.p + i]);
          if (slot < 0) continue;
          if (last >= 0 && t - last <= horizon && (here || changed(last, i))) {
            const a = last * width + ids[last][i];
            const radius = (0.1 + 0.14 * (t - last)) * 0.5 * (h[a] + h[k]);
            const dist = (x[k] - x[a]) ** 2 + (y[k] - y[a]) ** 2;
            const penalty = sign * 0.2 * Math.log1p(dist / (radius * radius));
            // Charge boundary transitions in full and internal edges once.
            const share = here && changed(last, i) ? 0.5 * penalty : penalty;
            if (here) difference[t] += share;
            if (changed(last, i)) difference[last] += share;
          }
          last = t;
        }
      }
    }
    let start = lo, delta = 0;
    for (let t = lo; t <= hi; t++) {
      if (t < hi && initial[t].some((slot, i) => slot !== proposed[t][i])) {
        delta += difference[t];
        continue;
      }
      if (delta < 0) for (let u = start; u < t; u++) result[u] = proposed[u];
      start = t + 1;
      delta = 0;
    }
  }
  return result;
}

// A diver can briefly lose a detection to a distant teammate. Neither
// directional assignment necessarily offers an abstention. Drop the
// excursion only when the original track returns close to its starting
// point. Leave any interpolation to recoverTracks.
export function dropExcursions(g: Grid, tr: Tracking, ids: Ids) {
  const { x, y, h, width } = tr;
  const distance = (a: number, b: number) => 2 * Math.hypot(x[a] - x[b], y[a] - y[b]) / (h[a] + h[b]);
  for (const [lo, hi] of g.segments)
    for (let i = 0; i < g.p; i++) {
      let prev = -1;
      for (let t = lo; t < hi; t++) {
        if (ids[t][i] < 0) continue;
        const start = t * width + ids[t][i], before = prev;
        prev = start;
        if (before < 0 || t - Math.floor(before / width) > 2 || distance(before, start) < 1) continue;
        // Two jumps of at least one body height within a second.
        for (let u = t + 1; u < hi && u <= t + 10; u++) {
          if (ids[u][i] < 0) break;
          const last = (u - 1) * width + ids[u - 1][i], after = u * width + ids[u][i];
          if (distance(after, last) < 1) continue;
          if (distance(before, after) <= .7 && !tr.examples.some(r => r.i === i && r.t >= t && r.t < u)) {
            for (let v = t; v < u; v++) ids[v][i] = -1;
            prev = after;
            t = u;
          }
          break;
        }
      }
    }
  return ids;
}

export function refine(g: Grid, tr: Tracking, cost: Float32Array) {
  const initial = identify(g, tr, cost);
  const proposed = identify(g, tr, motionCost(g, tr, cost, initial));
  return dropExcursions(g, tr, selectPaths(g, tr, cost, initial, proposed));
}
