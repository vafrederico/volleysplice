import { clip, F, Grid, range, rank, sum } from "./grid";
import type { Maps } from "./maps";

// Project the four best parabolic fits one and two ticks beyond their last
// observation. Process the reverse sequence with the same gravity prior.
function project({ peaks, cam }: Maps, step: number, progress?: (fraction: number) => void) {
  const n = peaks.length,
    // Replay projects even the zero-weight rows at the boundaries. Their
    // geometry still enters turn_near when every candidate has zero support.
    paths = range(n).map(t => range(8).map(i => {
      const d = i < 4 ? 1 : 2;
      return [cam[t][0], F(cam[t][1] + 2.25 * d * d), 0, step * 4.5 * d, 0, 0, 0];
    }));
  const vx = new Float32Array(24),
    vy = vx.slice(),
    q = vx.slice();
  for (let t = step > 0 ? 7 : n - 8; t >= 0 && t < n; t += step) {
    progress?.((step > 0 ? t : n - 1 - t) / n);
    const fits = peaks[t].map(([x, y, score]) => {
      let top = [x, y, 0, 0, 0, 0, 0];
      if (!score) return top;
      for (let i = 0; i < 24; i++) {
        const d = i < 12 ? 1 : 2,
          a = peaks[t - step * d][i % 12];
        vx[i] = (x - a[0]) / d;
        vy[i] = (y - a[1]) / d + 2.25 * d;
        const speed = Math.sqrt(vx[i] ** 2 + vy[i] ** 2);
        q[i] =
          Math.sqrt(score * a[2]) *
          clip((speed - 1.5) / 10) *
          clip((168 - speed) / 50) *
          (d === 1 ? 1 : 0.84);
      }
      let found = false;
      for (const i of rank(q).subarray(0, 8)) {
        if (!q[i] && found) break;
        let u = vx[i],
          v = vy[i],
          hits = 0,
          support = 0;
        const d = i < 12 ? 1 : 2;
        let mass = d * d;
        for (let j = 1; j <= 7; j++) {
          if (j === d) continue;
          const a = peaks[t - step * j],
            px = F(x - F(j * u)),
            py = F(F(y - F(j * v)) + 2.25 * j * j);
          const sigma = (4 + 0.095 * Math.sqrt(u * u + v * v) + 1.4 * j) ** 2;
          let weight = 0,
            idx = 0;
          for (let k = 0; k < 12; k++) {
            const r = a[k],
              dist = ((px - r[0]) ** 2 + (py - r[1]) ** 2) / sigma;
            const evidence = r[2] / (1 + dist + 0.2 * dist * dist);
            if (evidence > weight) {
              weight = evidence;
              idx = k;
            }
          }
          support += weight * 0.9 ** (j - 1);
          hits += +(weight > 0.16);
          const gain = weight * j * 0.82 ** j;
          mass += gain * j;
          u = F(u + (gain / mass) * (px - a[idx][0]));
          v = F(v + (gain / mass) * (py - a[idx][1]));
        }
        const quality = F(q[i] * Math.min(1.25, (0.12 + support) / 2.35) * Math.min(1, 0.42 + 0.48 * hits));
        if (!found || quality > top[4]) top = [x, y, u, v, quality, hits / 6, 0];
        found = true;
      }
      return top;
    });
    rank(fits.map((a) => a[4]))
      .slice(0, 4)
      .forEach((i, j) => {
        const [x, y, u, v, q, h] = fits[i];
        for (const d of [1, 2]) {
          const k = t + step * d;
          if (k < 0 || k >= n) continue;
          paths[k][j + 4 * (d - 1)] = [
            F(x + cam[k][0] + u * d),
            F(y + cam[k][1] + v * d + 2.25 * d * d),
            step * u,
            step * (v + 4.5 * d),
            F(q * (d === 1 ? 1 : 0.66)),
            h,
            0,
          ];
        }
      });
  }
  return paths;
}
function turn(a: number[][], b: number[][]) {
  const points = a.flatMap((p) =>
    b.map((q) => {
      const dx = q[0] - p[0],
        dy = q[1] - p[1],
        u = p[2] - q[2],
        v = p[3] - q[3],
        speed = u * u + v * v;
      const off = clip((dx * u + dy * v) / (speed + 144), -0.75, 0.75);
      const err = (dx - off * u) ** 2 + (dy - off * v) ** 2;
      const weight = Math.sqrt(p[4] * q[4]) * Math.exp((-0.5 * err) / 324) * clip(Math.sqrt(speed) / 30, 0.1);
      return [
        (p[0] + q[0] + (p[2] + q[2]) * off) / 2,
        (p[1] + q[1] + (p[3] + q[3]) * off) / 2,
        -u,
        -v,
        F(weight),
        0.5 * (p[5] + q[5]),
        off,
      ];
    }),
  );
  return Array.from(rank(points.map((p) => p[4])).slice(0, 8), (i) => points[i]);
}
function allocate(paths: number[][], boxes: Float32Array[], turn: boolean) {
  const mass = new Float32Array(8);
  let max = 0;
  const rows = boxes.map(([l, t, r, b]) => {
    const h = Math.max(44, b - t),
      sx = clip(0.38 * (r - l) + 0.075 * h, 0.19 * h, 0.39 * h) + 5,
      sy = 0.29 * h + 4;
    let best = -1,
      row: number[] = [],
      idx = 0;
    for (let j = 0; j < 8; j++) {
      const [x, y, vx, vy, q, span, time] = paths[j];
      let dx = x - 0.5 * (l + r),
        dy = y - t - 0.14 * h,
        off = time;
      if (!turn) {
        off = clip(
          -((dx * vx) / sx ** 2 + (dy * vy) / sy ** 2) / (0.4 + (vx / sx) ** 2 + (vy / sy) ** 2),
          -0.65,
          0.65,
        );
        dx += vx * off;
        dy += vy * off;
      }
      const near = F(Math.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2 + 0.55 * (off / 0.6) ** 2))),
        score = F(near * q);
      mass[j] += score;
      if (score > best) {
        best = score;
        idx = j;
        row = [score, near, 0, 0, dx / h, dy / h, vx / 70, vy / 70, Math.hypot(vx, vy) / 70, q, span, off];
      }
    }
    max = Math.max(max, best);
    return { idx, row };
  });
  return rows.map(({ idx, row }) => {
    row[2] = row[0] - max;
    row[3] = row[0] / (0.018 + mass[idx]);
    if (row[0] < 0.001) row.fill(0, 4);
    return row;
  });
}
export function trajectories(g: Grid, m: Maps, progress?: (fraction: number) => void) {
  const incoming = project(m, 1, f => progress?.(f / 3)),
    outgoing = project(m, -1, f => progress?.((1 + f) / 3));
  return g.detections.map((frame, t) => {
    progress?.((2 + t / g.n) / 3);
    const boxes = frame.map((d) => d.box),
      first = allocate(incoming[t], boxes, false),
      second = allocate(outgoing[t], boxes, false),
      third = allocate(turn(incoming[t], outgoing[t]), boxes, true);
    const blends = first.map((a, i) => a[0] + second[i][0] + third[i][0]),
      total = sum(blends),
      max = Math.max(...blends);
    return first.map((a, id) => {
      const b = second[id],
        c = third[id],
        i = a[0],
        j = b[0],
        k = c[0],
        pair = Math.sqrt(i * j),
        strong = Math.max(i, j),
        blend = blends[id];
      return Float32Array.from([
        ...a,
        ...b,
        ...c,
        blend,
        pair,
        strong + 0.6 * pair + 1.2 * k,
        i + j,
        Math.min(i, j),
        strong,
        blend / (0.02 + total),
        pair * Math.exp(-4 * ((a[4] - b[4]) ** 2 + (a[5] - b[5]) ** 2)),
        pair * Math.hypot(a[6] - b[6], a[7] - b[7]),
        blend / (0.01 + max),
        i * a[10] + j * b[10],
        i * +(a[7] > 0) + j * +(b[7] < 0),
      ]);
    });
  });
}
