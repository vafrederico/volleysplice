import type { Mat } from "@techstark/opencv-js";
import { phaseCorrelate } from "../visual-features";
import { clip, F, Grid, range, rank, round, type Cv } from "./grid";
const zones = [
  [-0.46, -0.52, 0.46, 0.04],
  [-0.27, 0.04, 0.27, 0.43],
  [-0.26, 0.43, 0.26, 0.72],
  [-0.24, 0.72, 0.24, 1.05],
  [-0.6, -0.07, -0.18, 0.62],
  [0.18, -0.07, 0.6, 0.62],
];
export function maps(cv: Cv, g: Grid, progress?: (fraction: number) => void) {
  const { n, detections } = g;
  const cam = range(n).map(() => [0, 0]),
    scene = new Float32Array(n * 24);
  const motion = range(n).map(() => range(10).map(() => [0, 0, 0])),
    peaks = range(n).map(() => range(12).map(() => [0, 0, 0]));
  const local = detections.map((frame) => frame.map(() => new Float32Array(24)));
  const temp = range(21).map(() => new cv.Mat());
  const [
    a,
    b,
    c,
    before,
    after,
    diff,
    fine,
    bg,
    contrast,
    compact,
    buf,
    max,
    grid,
    integral,
    score,
    broad,
    dense,
    other,
    affine,
    shifted,
    corrected,
  ] = temp;
  const kernel = cv.Mat.ones(7, 7, cv.CV_8UC1),
    sz = (n: number) => new cv.Size(n, n);
  function load(mat: Mat, i: number) {
    mat.create(144, 256, cv.CV_8UC1);
    mat.data.set(g.gray[i]);
  }
  function shift(src: Mat, dx: number, dy: number) {
    affine.create(2, 3, cv.CV_32FC1);
    affine.data32F.set([1, 0, dx, 0, 1, dy]);
    cv.warpAffine(src, shifted, affine, src.size(), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
  }
  function delta(t: number) {
    const left = a.roi(new cv.Rect(0, 0, 256, 48)),
      right = b.roi(new cv.Rect(0, 0, 256, 48));
    try {
      cv.absdiff(left, right, buf);
      const err = cv.mean(buf)[0];
      cam[t] = cam[t - 1];
      if (err < 5) return;
      const [dx, dy, q] = phaseCorrelate(cv, left, right),
        distance = Math.max(Math.abs(dx), Math.abs(dy));
      if (q < 0.15 || distance < 0.35 || distance > 20.48) return;
      shift(left, dx, dy);
      cv.absdiff(shifted, right, buf);
      if (cv.mean(buf)[0] < 0.85 * err) cam[t] = [F(cam[t - 1][0] + F(dx)), F(cam[t - 1][1] + F(dy))];
    } finally {
      left.delete();
      right.delete();
    }
  }
  try {
    for (let t = 1; t < n; t++) {
      load(a, t - 1);
      load(b, t);
      delta(t);
    }
    for (let t = 0; t < n; t++) {
      progress?.(t / n);
      load(a, Math.max(0, t - 1));
      load(b, t);
      load(c, Math.min(n - 1, t + 1));
      cv.absdiff(a, b, before);
      cv.absdiff(b, c, after);
      cv.min(before, after, diff);
      cv.blur(diff, fine, sz(3));
      cv.blur(diff, bg, sz(11));
      cv.subtract(fine, bg, compact);
      cv.blur(b, buf, sz(9));
      cv.absdiff(b, buf, contrast);
      cv.min(compact, contrast, buf);
      cv.addWeighted(compact, 0.7, buf, 0.6, 0, compact);
      cv.dilate(compact, max, kernel);
      const ids: number[] = [],
        values = compact.data,
        top = max.data;
      for (let j = 0; j < values.length; j++) if (values[j] >= 12 && values[j] === top[j]) ids.push(j);
      ids
        .sort((i, j) => values[j] - values[i])
        .slice(0, 10)
        .forEach((id, i) => (motion[t][i] = [id % 256, id >> 8, values[id] / 128]));
      const bounds = detections[t].map(({ box }) => {
        const [l, u, r, d] = box.map((v) => v * F(256 / 960)),
          x = F((l + r) * 0.5),
          h = Math.max(8, F(d - u));
        return zones.map((zone) =>
          zone.map((z, i) => clip(round(F((i % 2 ? u : x) + F(h * F(z)))), 0, i % 2 ? 144 : 256)),
        );
      });
      [before, after, compact, contrast].forEach((image, k) => {
        cv.integral(image, integral, cv.CV_32S);
        const s = integral.data32S;
        bounds.forEach((boxes, i) =>
          boxes.forEach(([l, u, r, d], j) => {
            local[t][i][k * 6 + j] =
              (s[d * 257 + r] - s[d * 257 + l] - s[u * 257 + r] + s[u * 257 + l]) /
              (64 * Math.max(1, (r - l) * (d - u)));
          }),
        );
        if (k % 2 === 0) {
          cv.resize(image, grid, new cv.Size(4, 3), 0, 0, cv.INTER_AREA);
          const v = grid.data;
          for (let j = 0; j < 12; j++) scene[t * 24 + k * 6 + j] = v[j] / 32;
        }
      });
      if (t === 0 || t === n - 1) continue;
      if (cam[t] !== cam[t - 1] || cam[t] !== cam[t + 1]) {
        const register = (mat: Mat, i: number, dst: Mat) => {
          shift(mat, cam[t][0] - cam[i][0], cam[t][1] - cam[i][1]);
          cv.absdiff(shifted, b, dst);
        };
        register(a, t - 1, corrected);
        register(c, t + 1, other);
        cv.min(corrected, other, diff);
        cv.blur(diff, fine, sz(3));
      }
      cv.blur(diff, broad, sz(5));
      cv.blur(diff, bg, sz(15));
      cv.blur(diff, dense, sz(25));
      cv.addWeighted(fine, 1, bg, -1.1, 0, buf);
      cv.addWeighted(broad, 1.4, dense, -1.6, 0, other);
      cv.max(buf, other, buf);
      cv.addWeighted(buf, 1, fine, 0.08, 0, score, cv.CV_32F);
      cv.dilate(score, max, kernel);
      const response: number[] = [],
        s = score.data32F,
        m = max.data32F,
        v = dense.data;
      ids.length = 0;
      for (let i = 0; i < s.length; i++)
        if (s[i] > 8 && s[i] === m[i]) {
          ids.push(i);
          response.push(F(s[i] / F(1 + F(v[i] * F(0.045)))));
        }
      const all = range(60).map(() => [0, 0, 0]);
      rank(response)
        .slice(0, 60)
        .forEach((j, i) => {
          const id = ids[j],
            x = ((id % 256) + 0.5) * 3.75,
            y = ((id >> 8) + 0.5) * 3.75;
          let inside = false,
            low = false;
          for (const {
            box: [l, u, r, d],
          } of detections[t]) {
            if (x > l && x < r && y > u && y < d) inside = true;
            if (x > l - 4 && x < r + 4 && y > u + 0.6 * (d - u) && y < d + 6) low = true;
          }
          all[i] = [
            F(x - cam[t][0] * 3.75),
            F(y - cam[t][1] * 3.75),
            F(Math.min(1, F(Math.sqrt(response[j] / 46))) * (inside ? 0.42 : 1) * (low ? 0.55 : 1)),
          ];
        });
      peaks[t] = Array.from(rank(all.map((p) => p[2])).slice(0, 12), (j) => all[j]);
    }
  } finally {
    kernel.delete();
    temp.forEach((m) => m.delete());
  }
  return { local, scene, motion, peaks, cam: cam.map((p) => p.map((v) => v * 3.75)) };
}
export type Maps = ReturnType<typeof maps>;
