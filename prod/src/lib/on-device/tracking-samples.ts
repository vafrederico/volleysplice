import type { DetectorProfile } from "./replay-profile";
import { runtimeAssetUrl } from "../runtime-assets";
import { awaitWithAbort } from "./abortable";
import type { AnalysisWindow } from "./analysis-window";
import { createHdrFramePool } from "./hdr-frame-pool";
import type { OpenedMedia } from "./media";
import { neuralEmbeddingTimes } from "./neural-contract";
import { copyPlayerCrop } from "./neural-image";
import { NeuralWorkerClient } from "./neural-worker-client";
import { addAppearance, decodePlayers, type PlayerObservation } from "./player-switch-model";
import { nearestSamplesAtTimestampsFromSequentialPass } from "./sequential-samples";
import { recordingSource } from "./recording-samples";
import type { NormalizedRoi } from "./types";
import { loadOpenCv } from "./visual-features";

export function supportsPlayers(media: OpenedMedia, roi: NormalizedRoi) {
  const { width, height } = media.info;
  return roi.x === 0 && roi.y === 0 && roi.width === 1 && roi.height === 1 &&
    width >= 224 && height >= 126 && width * 9 === height * 16;
}

export function trackingRoot() {
  return new URL("./", runtimeAssetUrl("opencv-worker.js")).href;
}

type PlayerEvidence = {
  people: PlayerObservation[];
  sampleCount: number;
  gridStart: number;
  appearance: boolean;
};

// The switch request can be a shallow copy of the analysis. Both stages
// retain the exact interval array produced by this rally pass.
const players = new WeakMap<object, PlayerEvidence | null>();

/** One compact crop per half second, normally borrowed from the rally image encoder. */
export class PlayerScan {
  private readonly worker: NeuralWorkerClient;
  private readonly root = trackingRoot();
  private readonly cv: ReturnType<typeof loadOpenCv> | undefined;
  private readonly pending: Promise<void>[] = [];
  private readonly people: PlayerObservation[] = [];
  private count = 0;
  private failed = false;
  readonly times: Float64Array;

  constructor(media: OpenedMedia, window: AnalysisWindow, private readonly appearance: boolean,
    private readonly signal?: AbortSignal, private readonly profile?: DetectorProfile) {
    this.times = neuralEmbeddingTimes(media.info.duration, window.start, window.end);
    this.worker = new NeuralWorkerClient(signal);
    this.cv = appearance ? awaitWithAbort(loadOpenCv(), signal) : undefined;
    void this.cv?.catch(() => {});
  }

  wants(time: number) {
    return !this.failed && this.times.length > 0 && time >= this.times[0] && time <= this.times[this.times.length - 1];
  }

  async add(time: number, bgr: Uint8Array) {
    if (this.failed) return;
    if (this.times[this.count++] !== time) {
      this.failed = true;
      return;
    }
    const result = this.worker.request({ type: "detect", root: this.root, kind: "player", bgr },
      "detection", this.appearance ? [] : [bgr.buffer]);
    const job = result.then(async ({ values, setupMs, inferenceMs }) => {
      const cv = await this.cv;
      const start = performance.now();
      this.people.push(...decodePlayers(values, time, this.appearance ? bgr : undefined, cv));
      if (this.profile) {
        this.profile.jobs++;
        this.profile.workerSetupMs += setupMs;
        this.profile.workerInferenceMs += inferenceMs;
        this.profile.appearanceMs += performance.now() - start;
      }
    }).catch(() => { this.failed = true; });
    this.pending.push(job);
    if (this.pending.length >= 4) await this.pending.shift();
    this.signal?.throwIfAborted();
  }

  async finish(): Promise<PlayerEvidence | undefined> {
    await Promise.all(this.pending);
    this.signal?.throwIfAborted();
    if (this.failed || this.count !== this.times.length || !this.people.length) return;
    return { people: this.people, gridStart: this.times[0], sampleCount: this.count, appearance: this.appearance };
  }

  async remember(intervals: object) {
    const evidence = await this.finish();
    players.set(intervals, evidence ?? null);
    return evidence;
  }

  dispose() { this.worker.dispose(); }
}

type Progress = (done: number, total: number) => void;

function toBgr(data: Uint8ClampedArray) {
  const bgr = new Uint8Array(data.length / 4 * 3);
  for (let p = 0, q = 0; p < data.length; p += 4) {
    bgr[q++] = data[p + 2]; bgr[q++] = data[p + 1]; bgr[q++] = data[p];
  }
  return bgr;
}

/** Decode bounded runs of adjacent targets. Avoid reading through long inactive gaps in HEVC. */
export async function sampleBgr(media: OpenedMedia, times: number[], window: AnalysisWindow, ball: boolean | 'pose',
  consume: (bgr: Uint8Array, i: number, small?: Uint8Array) => Promise<void>, progress: Progress,
  signal?: AbortSignal, profile?: DetectorProfile, needBall?: ReadonlySet<number>) {
  const width = ball === "pose" ? 960 : ball ? 512 : media.info.width;
  const height = ball === "pose" ? 540 : ball ? 288 : media.info.height;
  const cv = ball ? undefined : await awaitWithAbort(loadOpenCv(), signal);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  if (!ctx) throw new Error("No frame conversion available.");
  // Draw the same decoded frame to both sizes. Resizing the 960-wide pose input
  // instead would change the ball model's input for higher-resolution sources.
  const small = needBall?.size ? document.createElement("canvas") : undefined;
  if (small) { small.width = 512; small.height = 288; }
  const ballCtx = small?.getContext("2d", { alpha: false, willReadFrequently: true });
  if (small && !ballCtx) throw new Error("No ball frame conversion available.");
  const hdr = await createHdrFramePool(media, signal);
  try {
    for (let first = 0; first < times.length;) {
      let end = first + 1;
      while (end < times.length && times[end] - times[end - 1] <= 5) end++;
      const targets = times.slice(first, end);
      const sink = recordingSource(media, targets, media.decoderAcceleration, signal);
      const limit = Math.min(window.end, targets[targets.length - 1] + (ball ? .1 : .5));
      const samples = nearestSamplesAtTimestampsFromSequentialPass(sink, targets, () => signal?.throwIfAborted(), limit, hdr);
      let i = first;
      let waiting = performance.now();
      for await (const sample of samples) {
        const received = performance.now();
        if (profile) {
          profile.frames++;
          profile.decodeWaitMs += received - waiting;
        }
        if (!sample) throw new Error("A player or ball frame was unavailable.");
        try {
          signal?.throwIfAborted();
          if (Math.abs(sample.timestamp - times[i]) > (ball ? .06 : .25) ||
              (ball && (sample.timestamp < window.start || sample.timestamp >= window.end))) {
            throw new Error("The source cannot supply the requested tracking frames.");
          }
          sample.draw(ctx, 0, 0, width, height);
          const image = ctx.getImageData(0, 0, width, height);
          let bgr: Uint8Array;
          if (cv) {
            // Match the fresh rally encoder's interpolation even after a cache hit.
            const src = cv.matFromImageData(image), dest = new cv.Mat();
            try {
              cv.resize(src, dest, new cv.Size(224, 126), 0, 0, cv.INTER_LINEAR);
              bgr = copyPlayerCrop(dest.data);
            } finally { src.delete(); dest.delete(); }
          } else {
            bgr = toBgr(image.data);
          }
          let ballFrame;
          if (ballCtx && needBall?.has(i)) {
            sample.draw(ballCtx, 0, 0, 512, 288);
            ballFrame = toBgr(ballCtx.getImageData(0, 0, 512, 288).data);
          }
          if (profile) profile.preprocessMs += performance.now() - received;
          await consume(bgr, i++, ballFrame);
          if (i % 12 === 0 || i === times.length) progress(i, times.length);
        } finally { sample.close(); }
        waiting = performance.now();
      }
      if (i !== end) throw new Error("Incomplete tracking sample plan.");
      first = end;
    }
  } finally { hdr?.dispose(); }
}

export async function playerEvidence(media: OpenedMedia, intervals: object, window: AnalysisWindow,
  appearance: boolean, progress: Progress, signal?: AbortSignal, profile?: DetectorProfile) {
  const shared = players.get(intervals);
  players.delete(intervals);
  // A failed detector or a recording with no player evidence should fall
  // back immediately, without repeating a complete video decode.
  if (shared === null) return;
  if (shared && (!appearance || shared.appearance) && shared.gridStart === Math.floor(window.start * 2) / 2 &&
      shared.sampleCount === Math.ceil(window.end * 2 - 1e-9) - Math.floor(window.start * 2)) return shared;
  const scan = new PlayerScan(media, window, appearance, signal, profile);
  try {
    await sampleBgr(media, Array.from(scan.times), window, false, (bgr, i) => scan.add(scan.times[i], bgr), progress, signal, profile);
    return await scan.finish();
  } finally { scan.dispose(); }
}

/** A serving-only scan has boxes but no appearance vectors. Reuse those boxes exactly. */
export async function completeAppearance(media: OpenedMedia, people: PlayerObservation[], window: AnalysisWindow,
  progress: Progress, signal: AbortSignal, profile?: DetectorProfile) {
  const frames = new Map<number, PlayerObservation[]>();
  for (const p of people) {
    if (p.descriptor.length) continue;
    if (!frames.has(p.time)) frames.set(p.time, []);
    frames.get(p.time)!.push(p);
  }
  if (!frames.size) return;
  const times = [...frames.keys()];
  const cv = await awaitWithAbort(loadOpenCv(), signal);
  await sampleBgr(media, times, window, false, async (bgr, i) => {
    const before = performance.now();
    addAppearance(frames.get(times[i])!, bgr, cv);
    if (profile) profile.appearanceMs += performance.now() - before;
  }, progress, signal, profile);
}

export async function ballEvidence(media: OpenedMedia, ticks: number[], window: AnalysisWindow, progress: Progress,
  signal?: AbortSignal, cached?: ReadonlyMap<number, Float32Array>, profile?: DetectorProfile) {
  const root = trackingRoot();
  const peaks = new Map<number, Float32Array>();
  const pending: Promise<void>[] = [];
  // Use independent single-threaded WASM sessions. Limit concurrent triplets and keep
  // only two source frames for context, regardless of recording length.
  const cores = navigator.hardwareConcurrency || 1;
  const count = cores >= 12 ? 3 : cores >= 6 ? 2 : 1;
  const workers: NeuralWorkerClient[] = [];
  const frames: Uint8Array[] = [];
  let submitted = 0;
  try {
    while (workers.length < count) workers.push(new NeuralWorkerClient(signal));
    await sampleBgr(media, ticks.map(t => t / 10), window, true, async (bgr, i) => {
      if (ticks[i] !== ticks[i - 1] + 1) frames.length = 0;
      frames.push(bgr);
      if (frames.length < 3) return;
      if (cached?.has(ticks[i - 1])) { frames.shift(); return; }
      const images = new Uint8Array(3 * bgr.length);
      for (let j = 0; j < 3; j++) images.set(frames[j], j * bgr.length);
      frames.shift();
      const worker = workers[submitted++ % workers.length];
      const job = worker.request({ type: "detect", root, kind: "ball", bgr: images }, "detection", [images.buffer])
        .then(({ values, setupMs, inferenceMs }) => {
          peaks.set(ticks[i - 1], values);
          if (profile) {
            profile.jobs++;
            profile.workerSetupMs += setupMs;
            profile.workerInferenceMs += inferenceMs;
          }
        });
      void job.catch(() => {});
      pending.push(job);
      if (pending.length >= 3 * count) await pending.shift();
    }, progress, signal, profile);
    await Promise.all(pending);
    if (!peaks.size) throw new Error("No valid ball triplets.");
    return peaks;
  } finally { for (const worker of workers) worker.dispose(); }
}
