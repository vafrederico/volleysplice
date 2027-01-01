import { unavailable } from "./replay-support";
import { BatchWindow } from "./replay-window";
import { AudioAccumulator } from "./audio-features";
import { LibswresampleWasmResampler } from "./libswresample-wasm";
import type { OpenedMedia } from "./media";
import { audioSamples } from "./recording-samples";
import { sampleBgr, trackingRoot } from "./tracking-samples";
import { detectorProfile, type ReplayProfile } from "./replay-profile";
import { reportFraction, type ReplayReporter } from "./replay-progress";
import { missingBallTicks, type Action, type Roster, type ReplayPlan, type SourceClock } from "./replay";
import type { FarView, prepareSixes } from "./replay-core/roster";

type Result = { hashes?: string[]; tracks: Float32Array; events: [number, string, Action][]; timings: Record<string, number>; roster: Roster };
type SixesSetup = { sixesSetup: ReturnType<typeof prepareSixes>; timings: Record<string, number>; audio: Float32Array };

async function audio(media: OpenedMedia, start: number, end: number, signal: AbortSignal, report: ReplayReporter) {
  const pcm = new Float32Array(Math.ceil((end - start) * 16000));
  if (!media.audioTrack || !media.info.canDecodeAudio) {
    report("decode", "skipped");
    return pcm;
  }
  report("decode");
  const progress = reportFraction(fraction => report("decode", fraction));
  const accumulator = new AudioAccumulator(media.info.channels! <= 2 ? await LibswresampleWasmResampler.create() : null, pcm);
  try {
    for await (const sample of audioSamples(media, start, end)) {
      try {
        signal.throwIfAborted();
        accumulator.push(sample, -start);
        progress((sample.timestamp + sample.duration - start) / (end - start));
      } finally { sample.close(); }
    }
    accumulator.finish();
    return pcm;
  } catch (error) {
    accumulator.dispose();
    throw error;
  }
}

class GpuError extends Error {
  constructor(message: string, readonly fp32: boolean) { super(message); }
}
export type ReplayConfig = { roster?: Roster; count: number; fps: number; switches: number[]; teamSize?: number;
  /** Kept rallies in match-local frames, with an exclusive end. */
  rallies?: [number, number][];
  farView?: FarView;
  sources?: SourceClock[];
  // Also used for a retry if an adapter advertises FP16 but fails to run it.
  forceFp32?: boolean;
  sampleStart?: number;
  concurrency?: number; verifyFeatures?: boolean; cpu?: boolean; serial?: boolean; ballCpu?: boolean };

export async function predict(media: OpenedMedia, plan: ReplayPlan, config: ReplayConfig,
  peaks: Map<number, Float32Array>, signal: AbortSignal, report: ReplayReporter, profile: ReplayProfile) {
  const start = performance.now();
  // Keep partial GPU results out of the cache across retries or a device failure.
  const working = new Map(peaks);
  try {
    const result = await predictOnce(media, plan, config, working, signal, report, profile);
    for (const [tick, values] of working) peaks.set(tick, values);
    return result;
  } catch (error) {
    signal.throwIfAborted();
    if (!(error instanceof GpuError) || config.cpu) throw error;
    if ((config.forceFp32 || error.fp32) && (config.concurrency === 1 || profile.poseBatch <= 1)) {
      console.warn("Match Insights GPU unavailable", error);
      throw new Error(unavailable, { cause: error });
    }
    console.warn("Retrying with FP32 and one tracking batch", error);
    profile.fallbackMs += performance.now() - start;
    profile.pose = detectorProfile();
    profile.ball = detectorProfile();
    profile.peakBatches = profile.queueWaitMs = 0;
    profile.trackingMs = 0;
    return predict(media, plan, { ...config, forceFp32: true, concurrency: 1 }, peaks, signal, report, profile);
  }
}

async function predictOnce(media: OpenedMedia, plan: ReplayPlan, config: ReplayConfig,
  peaks: Map<number, Float32Array>, signal: AbortSignal, report: ReplayReporter, profile: ReplayProfile,
  setup?: SixesSetup): Promise<Result> {
  const worker = new Worker(new URL("./replay-worker.ts", import.meta.url), { type: "module" });
  // Control requests are sequential. Tracking replies use the first tick
  // as an ID so that out-of-order readbacks cannot cross-wire ball rows.
  const waiting = new Map<number, { resolve: (value: unknown) => void; reject: (error: unknown) => void }>();
  function fail(error: unknown) {
    for (const request of waiting.values()) request.reject(error);
    waiting.clear();
  }
  const abort = () => fail(signal.reason);
  signal.addEventListener("abort", abort, { once: true });
  worker.onerror = e => fail(new Error(e.message || "Replay worker failed"));
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      if (!signal.aborted && !(setup && data.stage === "models")) report(data.stage, data.fraction);
      return;
    }
    if (data.error) {
      fail(data.gpuOperation ? new GpuError(data.error, data.fp32) : new Error(data.error));
      return;
    }
    const id = data.i ?? -1;
    const request = waiting.get(id);
    waiting.delete(id);
    request?.resolve(data);
  };
  function request<T>(message: object, transfer: Transferable[] = [], id = -1) {
    return new Promise<T>((resolve, reject) => {
      signal.throwIfAborted();
      waiting.set(id, { resolve: value => resolve(value as T), reject });
      worker.postMessage(message, transfer);
    });
  }
  try {
    if (setup) report("far");
    else report("models");
    const start = performance.now();
    const first = Math.round(plan.start * 10);
    const needBall = new Set(missingBallTicks(plan, peaks).map(t => t-first));
    const { provider, batch, fp32 } = await request<{ provider: string; batch: number; fp32: boolean }>({ type: "init", root: trackingRoot(), config, ball: !!needBall.size });
    profile.posePrecision = fp32 ? "fp32" : "fp16";
    profile.provider = provider;
    profile.poseBatch = batch;
    profile.pose.workerSetupMs += performance.now() - start;
    if (setup) {
      await request<void>({ type: "audio", features: setup.audio }, [setup.audio.buffer]);
    } else {
      profile.ballProvider = config.serial || config.ballCpu ? "wasm" : needBall.size ? provider : "cached";
      const sound = performance.now();
      const pcm = await audio(media, plan.start, plan.end, signal, report);
      profile.audioDecodeMs = performance.now() - sound;
      report("audio");
      await request<void>({ type: "audio", pcm }, [pcm.buffer]);
    }
    const n = Math.ceil(config.count / (config.fps / 10));
    const rows = new Float32Array(n * 36);
    const times = Array.from({ length: n }, (_, i) => {
      const peak = peaks.get(first + i);
      if (peak) rows.set(peak, i * 36);
      return (first + i) / 10;
    });
    const before = performance.now();
    if (!setup) report("video", 0, needBall.size ? undefined : "Tracking players");
    const progress = reportFraction(fraction => report(setup ? "far" : "video", fraction));
    const batchWindow = new BatchWindow(batch === 1 ? 1 : config.concurrency,
      (navigator as Navigator & { deviceMemory?: number }).deviceMemory);
    if (!setup) profile.batches = batchWindow.history;
    const pending = new Set<Promise<void>>();
    let completed = 0;
    let failed: { error: unknown } | undefined;
    let frames: Uint8Array[] = [];
    let balls: (Uint8Array | undefined)[] = [];
    let targets: number[] = [];
    type Batch = { detections?: Float32Array; elapsed?: number };
    async function submit(i: number, images: Uint8Array[], small: (Uint8Array | undefined)[], indices: number[]) {
      const transfer = [...images.map(f => f.buffer), ...small.flatMap(f => f ? [f.buffer] : [])];
      const result = await request<Batch>({ type: "batch", i, frames: images, small, indices }, transfer, i);
      completed += images.length;
      batchWindow.completed(performance.now());
      progress(completed / n);
      if (result.detections) {
        profile.ball.workerInferenceMs += result.elapsed!;
        profile.ball.jobs++;
        for (const [row, index] of indices.entries()) {
          const values = result.detections.slice(row*36, row*36+36);
          rows.set(values, index*36);
          peaks.set(first + index, values);
        }
      }
    }
    const bounds = { start: config.sampleStart ?? plan.start, end: plan.end };
    await sampleBgr(media, times, bounds, "pose", async (bgr, i, small) => {
      frames.push(bgr);
      balls.push(small);
      if (small && i >= 2 && !peaks.has(first+i-1)) targets.push(i-1);
      if (frames.length < batch && i + 1 < n) return;
      if (pending.size >= batchWindow.limit) {
        const blocked = performance.now();
        do { await Promise.race(pending); } while (pending.size >= batchWindow.limit);
        profile.queueWaitMs += performance.now() - blocked;
      }
      if (failed) throw failed.error;
      const task = submit(i+1-frames.length, frames, balls, targets)
        .catch(error => { failed ??= { error }; })
        .finally(() => pending.delete(task));
      pending.add(task);
      profile.peakBatches = Math.max(profile.peakBatches, pending.size);
      frames = [];
      balls = [];
      targets = [];
    }, () => {}, signal, profile.pose, needBall);
    profile.ball.frames += needBall.size;
    await Promise.all(pending);
    if (failed) throw failed.error;
    profile.pose.jobs += Math.ceil(n/batch) * (config.farView || config.roster?.players.length === 12 ? 3 : 2);
    profile.pose.wallMs += performance.now() - before;
    if (!setup) report("teams", config.roster ? "skipped" : 0);
    const contacts = performance.now();
    const result = await request<Result | SixesSetup>({ type: "finish", peaks: rows }, [rows.buffer]);
    profile.trackingMs += result.timings.rosterMs;
    if ("sixesSetup" in result) {
      worker.terminate();
      return predictOnce(media, plan, { ...config, teamSize: 6, ...result.sixesSetup }, peaks, signal, report, profile, result);
    }
    profile.contactsMs = performance.now() - contacts - result.timings.rosterMs;
    if (setup) for (const [name, ms] of Object.entries(setup.timings))
      result.timings[name] = (result.timings[name] ?? 0) + ms;
    profile.stages = result.timings;
    profile.pose.workerInferenceMs = result.timings["wide.onnx"] + result.timings["center.onnx"];
    return result;
  } finally {
    signal.removeEventListener("abort", abort);
    fail(new Error("Replay worker stopped."));
    worker.terminate();
  }
}
