import { AudioAccumulator } from "./audio-features";
import { LibswresampleWasmResampler } from "./libswresample-wasm";
import type { OpenedMedia } from "./media";
import { audioSamples } from "./recording-samples";
import { sampleBgr, trackingRoot } from "./tracking-samples";
import { detectorProfile, type ReplayProfile } from "./replay-profile";
import { reportFraction, type ReplayReporter } from "./replay-progress";
import { missingBallTicks, type Action, type Roster, type ReplayPlan } from "./replay";

type Result = { tracks: Float32Array; events: [number, string, Action][]; timings: Record<string, number>; roster: Roster };
type SixesSetup = { sixesRoster: Roster; timings: Record<string, number>; audio: Float32Array };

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

class GpuError extends Error {}
export type ReplayConfig = { roster?: Roster; count: number; fps: number; switches: number[]; teamSize?: number;
  cpu?: boolean; serial?: boolean; ballCpu?: boolean };

export async function predict(media: OpenedMedia, plan: ReplayPlan, config: ReplayConfig,
  peaks: Map<number, Float32Array>, signal: AbortSignal, report: ReplayReporter, profile: ReplayProfile) {
  const start = performance.now();
  // Keep partial GPU results out of the cache if this device needs the CPU path.
  const working = new Map(peaks);
  try {
    const result = await predictOnce(media, plan, config, working, signal, report, profile);
    for (const [tick, values] of working) peaks.set(tick, values);
    return result;
  } catch (error) {
    signal.throwIfAborted();
    if (!(error instanceof GpuError) || config.cpu || config.serial) throw error;
    console.warn("Replay GPU unavailable, retrying on CPU", error);
    profile.fallbackMs = performance.now() - start;
    profile.pose = detectorProfile();
    profile.ball = detectorProfile();
    return predictOnce(media, plan, { ...config, cpu: true }, peaks, signal, report, profile);
  }
}

async function predictOnce(media: OpenedMedia, plan: ReplayPlan, config: ReplayConfig,
  peaks: Map<number, Float32Array>, signal: AbortSignal, report: ReplayReporter, profile: ReplayProfile,
  setup?: SixesSetup): Promise<Result> {
  const worker = new Worker(new URL("./replay-worker.ts", import.meta.url), { type: "module" });
  // Only one request is active. A second batch can decode while the first runs.
  function request<T>(message: object, transfer: Transferable[] = []) {
    return new Promise<T>((resolve, reject) => {
      signal.throwIfAborted();
      const abort = () => reject(signal.reason);
      signal.addEventListener("abort", abort, { once: true });
      worker.onerror = e => { signal.removeEventListener("abort", abort); reject(new Error(e.message || "Replay worker failed")); };
      worker.onmessage = ({ data }) => {
        if (data.type === "progress") {
          if (!signal.aborted && !(setup && data.stage === "models")) report(data.stage, data.fraction);
          return;
        }
        signal.removeEventListener("abort", abort);
        if (data.error) reject(data.gpuOperation ? new GpuError(data.error) : new Error(data.error));
        else resolve(data);
      };
      worker.postMessage(message, transfer);
    });
  }
  try {
    if (setup) report("teams", 0, "Tracking far court");
    else report("models");
    const start = performance.now();
    const first = Math.round(plan.start * 10);
    const needBall = new Set(missingBallTicks(plan, peaks).map(t => t-first));
    const { provider, batch } = await request<{ provider: string; batch: number }>({ type: "init", root: trackingRoot(), config, ball: !!needBall.size });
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
    const progress = reportFraction(fraction => report(setup ? "teams" : "video", fraction));
    let pending: Promise<void> | undefined;
    let frames: Uint8Array[] = [];
    let balls: (Uint8Array | undefined)[] = [];
    let targets: number[] = [];
    type Batch = { detections?: Float32Array; elapsed?: number };
    async function submit(i: number, images: Uint8Array[], small: (Uint8Array | undefined)[], indices: number[]) {
      const transfer = [...images.map(f => f.buffer), ...small.flatMap(f => f ? [f.buffer] : [])];
      const result = await request<Batch>({ type: "batch", i, frames: images, small, indices }, transfer);
      progress((i + images.length) / n);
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
    await sampleBgr(media, times, plan, "pose", async (bgr, i, small) => {
      frames.push(bgr);
      balls.push(small);
      if (small && i >= 2 && !peaks.has(first+i-1)) targets.push(i-1);
      if (frames.length < batch && i + 1 < n) return;
      await pending;
      pending = submit(i+1-frames.length, frames, balls, targets);
      void pending.catch(() => {});
      frames = [];
      balls = [];
      targets = [];
    }, () => {}, signal, profile.pose, needBall);
    profile.ball.frames += needBall.size;
    await pending;
    profile.pose.jobs += Math.ceil(n/batch) * (config.roster?.players.length === 12 ? 3 : 2);
    profile.pose.wallMs += performance.now() - before;
    if (!setup) report("teams", config.roster ? "skipped" : 0);
    const contacts = performance.now();
    const result = await request<Result | SixesSetup>({ type: "finish", peaks: rows }, [rows.buffer]);
    profile.trackingMs += result.timings.rosterMs;
    if ("sixesRoster" in result) {
      worker.terminate();
      return predictOnce(media, plan, { ...config, roster: result.sixesRoster }, peaks, signal, report, profile, result);
    }
    profile.contactsMs = performance.now() - contacts - result.timings.rosterMs;
    if (setup) for (const [name, ms] of Object.entries(setup.timings))
      result.timings[name] = (result.timings[name] ?? 0) + ms;
    profile.stages = result.timings;
    profile.pose.workerInferenceMs = result.timings["wide.onnx"] + result.timings["center.onnx"];
    return result;
  } finally { worker.terminate(); }
}
