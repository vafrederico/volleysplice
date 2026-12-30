import { best, clip, F, Grid, range, type Features, type Ids, type Model, type Scores } from "./grid";
import type { Maps } from "./maps";
import { trajectories } from "./trajectory";

function paths(m: Maps, progress?: (fraction: number) => void) {
  const frames = m.motion.map((frame) => [
    frame.map(([x, y, s]) => [x, y, 0, 0, s]),
    ...range(2).map(() => range(10).map(() => [0, 0, 0, 0, 0])),
  ]);
  for (let t = 1; t < frames.length - 1; t++) {
    progress?.(t / frames.length);
    const a = m.motion[t - 1],
      b = m.motion[t],
      c = m.motion[t + 1];
    const left = new Float32Array(10),
      right = left.slice(),
      mid = left.slice(),
      li = new Int32Array(10),
      ri = li.slice();
    for (let j = 0; j < 10; j++)
      for (let i = 0; i < 10; i++)
        for (let k = 0; k < 10; k++) {
          const vx = (c[k][0] - a[i][0]) * 0.5,
            vy = (c[k][1] - a[i][1]) * 0.5;
          const speed = Math.sqrt(vx * vx + vy * vy);
          const err = (a[i][0] + c[k][0] - 2 * b[j][0]) ** 2 + (a[i][1] + c[k][1] - 2 * b[j][1]) ** 2;
          const q = F(
            clip((speed - 1) / 4) *
              clip((75 - speed) / 25) *
              Math.cbrt(a[i][2] * b[j][2] * c[k][2]) *
              Math.exp((-0.5 * err) / (3 + 0.18 * speed) ** 2),
          );
          if (q > mid[j]) {
            mid[j] = q;
            frames[t][0][j][2] = vx * Math.min(1, q * 6);
            frames[t][0][j][3] = vy * Math.min(1, q * 6);
          }
          if (q > left[i]) {
            left[i] = q;
            li[i] = j;
          }
          if (q > right[k]) {
            right[k] = q;
            ri[k] = j;
          }
        }
    for (let i = 0; i < 10; i++)
      for (const d of [1, -1]) {
        const frame = frames[t + d * 2];
        if (!frame) continue;
        const [x, y] = (d === 1 ? c : a)[i],
          other = b[(d === 1 ? ri : li)[i]],
          dx = x - other[0],
          dy = y - other[1];
        frame[d === 1 ? 1 : 2][i] = [x + dx, y + dy, d * dx, d * dy, (d === 1 ? right : left)[i]];
      }
  }
  return frames;
}
function skeleton(box: Float32Array, q: Float32Array) {
  const h = Math.max(40, box[3] - box[1]),
    x = range(17).map((i) => F((q[i * 3] - (box[0] + box[2]) * 0.5) / h)),
    y = x.map((_, i) => F((q[i * 3 + 1] - box[1]) / h)),
    c = x.map((_, i) => q[i * 3 + 2]);
  const out: number[] = [];
  for (const a of [0, 5, 7, 9, 11, 13, 15]) {
    const b = a ? a + 1 : a;
    for (const v of [x, y, c]) out.push((v[a] + v[b]) * 0.5, Math.abs(v[a] - v[b]));
    out.push(Math.max(Math.abs(x[a]), Math.abs(x[b])));
  }
  for (const [a, b] of [
    [9, 10],
    [9, 5],
    [10, 6],
    [5, 11],
    [6, 12],
    [7, 9],
    [8, 10],
  ])
    out.push(Math.hypot(x[a] - x[b], y[a] - y[b]));
  for (const w of [9, 10]) out.push(y[w] - y[0], Math.abs(x[w] - x[0]), c[w] * c[0]);
  return out;
}
function normalize(data: Float32Array, width: number, valid: boolean[]) {
  const mean = new Float32Array(width),
    scale = mean.slice();
  let count = 0;
  for (let i = 0; i < valid.length; i++)
    if (valid[i]) {
      count++;
      for (let j = 0; j < width; j++) mean[j] += data[i * width + j];
    }
  if (!count) throw Error("No usable observations. Check court visibility.");
  for (let j = 0; j < width; j++) mean[j] /= count;
  for (let i = 0; i < valid.length; i++)
    if (valid[i]) for (let j = 0; j < width; j++) scale[j] += F(F(data[i * width + j] - mean[j]) ** 2);
  for (let j = 0; j < width; j++) scale[j] = Math.max(1e-5, Math.sqrt(F(scale[j] / count)));
  for (let i = 0; i < valid.length; i++)
    for (let j = 0; j < width; j++) {
      const k = i * width + j;
      data[k] = valid[i] ? clip(F(data[k] - mean[j]) / scale[j], -6, 6) : 0;
    }
}
export function prepareMotion(g: Grid, m: Maps, progress?: (fraction: number) => void) {
  // One path pass, two directional projections and a final allocation pass.
  return {
    m,
    paths: paths(m, f => progress?.(f / 4)),
    trajectory: trajectories(g, m, f => progress?.((1 + f * 3) / 4)),
  };
}
export function features(
  g: Grid,
  ids: Ids,
  audio: Float32Array,
  shared: ReturnType<typeof prepareMotion>,
): Features {
  const { n, p, detections } = g,
    { m, paths, trajectory } = shared;
  const x = new Float32Array(n * p * 199),
    scene = new Float32Array(n * 88),
    visible: boolean[] = [];
  const positions = ids.map((row, t) =>
    Array.from(row, (id) => {
      const box = detections[t][id]?.box;
      if (!box) return null;
      const [l, u, r, b] = box.map((v) => v * F(256 / 960));
      return [F((l + r) * 0.5), F((u + b) * 0.5), b, F(r - l), F(b - u), u];
    }),
  );
  for (let t = 0; t < n; t++) {
    const s = t * 88;
    scene.set(m.scene.subarray(t * 24, t * 24 + 24), s);
    scene.set(audio.subarray(t * 36, t * 36 + 36), s + 52);
    paths[t].forEach((path, i) => {
      const [x, y, vx, vy, q] = path[best(path.map((a) => a[4]))];
      if (q >= 0.01)
        scene.set([q, x / 256, y / 144, vx / 32, vy / 32, Math.hypot(vx, vy) / 32], s + 24 + i * 6);
    });
    for (let i = 0; i < p; i++) {
      const id = ids[t][i],
        pos = positions[t][i],
        k = (t * p + i) * 199;
      visible.push(!!pos && g.valid[t]);
      if (!pos) continue;
      const { box, pose } = detections[t][id],
        [cx, , bottom, w, h, top] = pos,
        scale = Math.max(8, h);
      let mh = 0,
        mt = 0,
        mb = 0,
        count = 0;
      for (let a = Math.max(0, t - 10); a < Math.min(n, t + 11); a++) {
        const b = positions[a][i];
        if (!b) continue;
        count++;
        mh += b[4];
        mt += b[5];
        mb += b[2];
      }
      x.set(
        [
          1,
          box[4],
          cx / 256,
          top / 144,
          bottom / 144,
          w / 256,
          h / 144,
          w / scale,
          h / Math.max(8, F(mh / count)),
          (F(mt / count) - top) / scale,
          (F(mb / count) - bottom) / scale,
        ],
        k,
      );
      let j = k + 11;
      for (const lag of [-4, -1, 1, 4]) {
        const a = positions[t + lag]?.[i];
        if (a && Math.abs((a[0] - cx) / scale) <= 0.8 * Math.abs(lag)) {
          x[j] = 1;
          for (let c = 0; c < 5; c++) x[j + 1 + c] = F(a[c] - pos[c]) / scale;
        }
        j += 6;
      }
      if (x[k + 17] && x[k + 23]) {
        x[k + 35] = x[k + 18] + x[k + 24];
        x[k + 36] = x[k + 19] + x[k + 25];
      }
      x.set(m.local[t][id], k + 37);
      paths[t].forEach((path, index) => {
        let weight = 0;
        for (const [u, v, vx, vy, q] of path) {
          const dx = (u - cx) / scale,
            dy = (v - top) / scale - 0.2,
            near = q * Math.exp(-0.5 * ((dx / 0.48) ** 2 + (dy / 0.43) ** 2));
          if (near > weight && near >= 0.01) {
            weight = near;
            x.set(
              [weight, q, dx, dy, vx / 32, vy / 32, Math.hypot(vx, vy) / 32, Math.hypot(dx, dy)],
              k + 61 + 8 * index,
            );
          }
        }
      });
      const a = k + 69,
        b = k + 77,
        pair = Math.sqrt(x[a] * x[b]),
        cos = clip((x[a + 4] * x[b + 4] + x[a + 5] * x[b + 5]) / Math.max(1e-5, x[a + 6] * x[b + 6]), -1);
      x.set(
        [
          pair,
          pair * (1 - cos),
          pair * (x[b + 6] - x[a + 6]),
          pair * Math.exp(-4 * ((x[a + 2] - x[b + 2]) ** 2 + (x[a + 3] - x[b + 3]) ** 2)),
        ],
        k + 85,
      );
      scene[s + 42]++;
      [9, 10, 36, 37, 44, 50, 61, 85, 86].forEach(
        (v, j) => (scene[s + 43 + j] = Math.max(scene[s + 43 + j], Math.abs(x[k + v]))),
      );
      x.set(skeleton(box, pose), k + 89);
      x.set(trajectory[t][id], k + 151);
    }
  }
  normalize(scene, 88, g.valid);
  normalize(x, 199, visible);
  visible.forEach((v, i) => (x[i * 199] = +v));
  return { x, scene };
}
export async function team(g: Grid, { x, scene }: Features, infer: Model, progress?: (fraction: number) => void): Promise<Scores> {
  const { p, n } = g,
    u: number[][] = [],
    a: number[][] = [],
    actor: number[][][] = [];
  const side = Float32Array.from(g.near.flat(), Number);
  for (let start = 0; start < n; start += 1024) {
    progress?.(start / n);
    const lo = Math.max(0, start - 96),
      hi = Math.min(n, start + 1120),
      len = hi - lo;
    const [heat, actions, players] = await infer("team.onnx", {
      scene: [scene.subarray(lo * 88, hi * 88), [1, len, 88]],
      local: [x.subarray(lo * p * 199, hi * p * 199), [1, len, p, 199]],
      side: [side.subarray(lo * p, hi * p), [1, len, p]],
    });
    for (let t = start - lo; t < Math.min(start + 1024, hi) - lo; t++) {
      u.push(Array.from(heat.subarray(t * 2, t * 2 + 2)));
      a.push(Array.from(actions.subarray(t * 5, t * 5 + 5)));
      actor.push([0, 1].map((i) => Array.from(players.subarray((t * 2 + i) * p, (t * 2 + i + 1) * p))));
    }
  }
  progress?.(1);
  return { u, a, p: actor };
}
