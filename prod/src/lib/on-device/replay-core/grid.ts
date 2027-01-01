import type { Roster, Action, SourceClock } from "../replay";
export type Cv = typeof import("@techstark/opencv-js");
export type Config = { count: number; fps: number; roster: Roster; sources?: SourceClock[] };
export type Event = { t: number; i: number; a: Action; frame: number };
export const F = Math.fround;
export const clip = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
export const sum = (v: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s;
};
export function quantile(x: number[], p = 0.5) {
  const a = x.slice().sort((a, b) => a - b),
    i = p * (x.length - 1),
    j = Math.floor(i);
  return a[j] + (a[Math.ceil(i)] - a[j]) * (i - j);
}
export const round = (x: number) =>
  x - Math.floor(x) === 0.5 ? 2 * Math.round((x - 0.5) / 2) || 0 : Math.round(x) || 0;
export function best(a: ArrayLike<number>) {
  let j = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[j]) j = i;
  return j;
}
export const norm = (x: number[]) => {
  const s = Math.max(1e-7, sum(x));
  return x.map((v) => v / s);
};
export const softmax = (x: number[]) => {
  const m = Math.max(...x);
  return norm(x.map((v) => Math.exp(v - m)));
};
export function dot(a: Float32Array, b: Float32Array) {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += a[j] * b[j];
  return s;
}
// NumPy's indirect quicksort uses median-of-three partitioning with insertion
// sort on small runs. The ordering of tied half-precision scores affects NMS.
export function rank(x: ArrayLike<number>) {
  const ids = Uint32Array.from({ length: x.length }, (_, i) => i);
  function swap(i: number, j: number) {
    const t = ids[i];
    ids[i] = ids[j];
    ids[j] = t;
  }
  function sort(l: number, r: number) {
    if (r - l > 15) {
      const m = (l + r) >> 1;
      if (x[ids[m]] > x[ids[l]]) swap(m, l);
      if (x[ids[r]] > x[ids[m]]) swap(r, m);
      if (x[ids[m]] > x[ids[l]]) swap(m, l);
      const pivot = x[ids[m]];
      swap(m, r - 1);
      let i = l,
        j = r - 1;
      while (true) {
        while (x[ids[++i]] > pivot) {}
        while (x[ids[--j]] < pivot) {}
        if (i >= j) break;
        swap(i, j);
      }
      swap(i, r - 1);
      sort(l, i - 1);
      sort(i + 1, r);
    } else
      for (let i = l + 1; i <= r; i++) {
        let j = i;
        const k = ids[j];
        while (j > l && x[k] > x[ids[j - 1]]) {
          ids[j] = ids[j - 1];
          j--;
        }
        ids[j] = k;
      }
  }
  sort(0, x.length - 1);
  return ids;
}
export type Detection = {
  box: Float32Array;
  pose: Float32Array;
  crop: Uint8Array;
  background?: Uint8Array;
  appearance: Float32Array;
  marks?: Float32Array;
};
// The two standard pose views are independent of player count and identity.
// Keep the exact same samples when assigning a roster after the video pass.
export class Samples {
  readonly n: number;
  readonly step: number;
  readonly detections: Detection[][];
  readonly gray: Uint8Array[];
  constructor({ count, fps }: Pick<Config, "count" | "fps">, samples?: Samples) {
    this.step = fps / 10;
    this.n = Math.ceil(count / this.step);
    this.detections = samples?.detections ?? new Array(this.n);
    this.gray = samples?.gray ?? new Array(this.n);
  }
}
export class Grid extends Samples {
  readonly sources?: SourceClock[];
  readonly p: number;
  readonly roster: Roster;
  readonly near: boolean[][];
  readonly valid: boolean[];
  readonly segments: [number, number][] = [];
  readonly anchors: [number, number, number[]][];
  constructor({ roster, count, fps, sources }: Config, samples?: Samples) {
    super({ count, fps }, samples);
    this.sources = sources;
    this.roster = roster;
    this.p = roster.players.length;
    this.anchors = roster.anchors.map(([f, id, rect]) => [
      Math.min(this.n - 1, round(f / this.step)),
      roster.players.indexOf(id),
      rect,
    ]);
    if (!this.anchors.length) throw Error("No player references available.");
    let side = 0;
    this.near = range(this.n).map((t) => {
      while (roster.sides[side + 1]?.[0] <= t * this.step) side++;
      return roster.players.map((id) => roster.sides[side][1].includes(id));
    });
    this.valid = range(this.n).map(
      (t) => !roster.ignored?.some(([a, b]) => a <= t * this.step && t * this.step < b),
    );
    for (let a = 0, b = 1; a < this.n; a = b++) {
      while (
        b < this.n &&
        this.valid[b] === this.valid[a] &&
        this.near[a].every((v, i) => this.near[b][i] === v)
      )
        b++;
      if (this.valid[a]) this.segments.push([a, b]);
    }
  }
}
export type Ids = Int32Array[];
export type Features = { x: Float32Array; scene: Float32Array };
export type Scores = { u: number[][]; a: number[][]; p: number[][][] };
export type Model = (
  name: string,
  inputs: Record<string, [Float32Array, number[]]>,
) => Promise<Float32Array[]>;
