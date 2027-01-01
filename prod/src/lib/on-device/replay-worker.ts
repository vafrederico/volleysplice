import type * as Ort from "onnxruntime-web";
import { loadCv } from "./worker-cv";
import { Grid, Samples, rank, type Cv, type Model } from "./replay-core/grid";
import { automaticRoster, prepareSixes, rosterSize, type FarView } from "./replay-core/roster";
import type { ReplayConfig } from "./replay-inference";
import { contactAudio } from "./replay-core/audio";
import { mergeFar, observe, originalPoses, rosterView, serialPose } from "./replay-core/visual";
import { recoverTracks, trackingGrid } from "./replay-core/identity";
import { maps } from "./replay-core/maps";
import { prepareMotion, features, team } from "./replay-core/features";
import { verifyEvents } from "./replay-core/verify";
import { bodyMotion, receiveRoles } from "./replay-core/body";
import { sixes } from "./replay-core/rotation";
import { playerViews } from "./replay-core/templates";
import { passes, retime } from "./replay-core/finish";
import { ballPeaks } from "./replay-ball";
import { decodeBatch, half } from "./replay-pose";
import { replayAdapter } from "./replay-support";
import { packPose, widenPose } from "./replay-fp32";
import { batchSize, posePipeline, specializePose } from "./replay-gpu";
import serving from "../../../../models/serving-side/joint-v1/manifest.json";
import assets from "../../../../models/replay-v1/sha256.json";

import { verifiedAsset } from "./rally-model";
import { reportFraction, type ReplayStage } from "./replay-progress";

function progress(stage: ReplayStage, fraction = 0) {
  postMessage({ type: "progress", stage, fraction });
}

let gpuBall = false;
let fp32 = false;
let batch = 1;
let gpuOperation = false;
let ball: Ort.InferenceSession | undefined;
let context: (Uint8Array | undefined)[] = [];
let pipeline: ReturnType<typeof posePipeline> | undefined;
let cv: Cv;
let samples: Samples;
let settings: ReplayConfig;
let farView: FarView | undefined;
let farOnly = false;
// Only FP32 adapters with different native half rounding need a second
// representation of a tick after roster selection.
const roundedPoses = new Map<number, Float32Array>();
let audio: Float32Array;
let ort: typeof Ort;
const sessions = new Map<string, Ort.InferenceSession>();
const timings: Record<string, number> = {};
const pose = (name: string) => name === "wide.onnx" || name === "center.onnx";

const infer: Model = async (name, inputs) => {
  const net = sessions.get(name)!;
  const feeds: Record<string, Ort.Tensor> = {};
  for (const [key, [values, dims]] of Object.entries(inputs))
    feeds[key] = new ort.Tensor("float32", values, dims);
  const start = performance.now();
  const results = await net.run(feeds);
  timings[name] = (timings[name] ?? 0) + performance.now() - start;
  try {
    return net.outputNames.map((key) => (results[key].data as Float32Array).slice());
  } finally {
    for (const tensor of [...Object.values(feeds), ...Object.values(results)]) tensor.dispose();
  }
};
async function single(name: string, values: Uint16Array, dims: number[]) {
  const start = performance.now();
  gpuOperation = webgpu;
  const input = fp32 ? new ort.Tensor("float32", Float32Array.from(values, v => half[v]), dims)
    : new ort.Tensor("float16", values, dims);
  const { output0 } = await sessions.get(name)!.run({ images: input });
  gpuOperation = false;
  timings[name] = (timings[name] ?? 0) + performance.now() - start;
  try {
    // ORT exposes Float16Array on recent browsers and Uint16Array on
    // others. Pose decoding consumes the packed IEEE-754 bits in both cases.
    if (fp32) return packPose(output0.data as Float32Array);
    const raw = output0.data as Uint16Array;
    return new Uint16Array(raw.buffer, raw.byteOffset, raw.length).slice();
  } finally {
    input.dispose();
    output0.dispose();
  }
}
let webgpu = false;
async function init(
  root: string,
  config: ReplayConfig,
  needBall: boolean,
) {
  const base = new URL("replay-v1/", root).href,
    runtime = new URL("ort/", root).href;
  settings = config;
  samples = config.roster ? new Grid({ ...config, roster: config.roster }) : new Samples(config);
  farView = rosterView(samples);
  ort = await import(/* @vite-ignore */ runtime + "ort.all.min.mjs");
  ort.env.wasm.wasmPaths = runtime;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const adapter = config.cpu ? undefined : await replayAdapter();
  const provider = adapter ? "webgpu" : "wasm";
  fp32 = !!adapter && (config.forceFp32 || !adapter.features.has("shader-f16"));
  if (provider === "webgpu") ort.env.webgpu.adapter = adapter as unknown as typeof ort.env.webgpu.adapter;
  webgpu = provider === "webgpu";
  const batched = provider === "webgpu" && !config.serial;
  batch = batched ? (fp32 ? 2 : batchSize) : 1;
  const [files, vision] = await Promise.all([
    Promise.all(Object.values(assets).map((asset) => verifiedAsset(base + asset.name, asset))),
    loadCv(new URL("opencv-worker.js", root).href),
  ]);
  cv = vision;
  const setupSteps = files.length + Number(needBall) + 1;
  progress("models", 1 / setupSteps);
  for (const [i, name] of Object.keys(assets).entries()) {
    if (i) progress("models", (i + 1) / setupSteps);
    gpuOperation = provider === "webgpu" && pose(name);
    if (batched && pose(name)) specializePose(name, files[i], batch);
    const graph = fp32 && pose(name) ? widenPose(files[i]) : new Uint8Array(files[i]);
    if (batched && pose(name)) {
      sessions.set(
        name,
        await ort.InferenceSession.create(graph, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
          preferredOutputLocation: "gpu-buffer",
        }),
      );
    } else
      sessions.set(
        name,
        await ort.InferenceSession.create(graph, {
          executionProviders: [pose(name) ? provider : "wasm"],
          graphOptimizationLevel: "all",
        }),
      );
  }
  gpuOperation = batched;
  const overlap = batched && config.concurrency !== 1;
  if (batched) {
    const packing = !fp32 ? "native" : farView ? "nearest" :
      !config.roster && (config.teamSize === 6 || !config.teamSize) ? "both" : "native";
    pipeline = posePipeline(ort, await ort.env.webgpu.device, sessions, timings, overlap, batch, fp32, packing);
  }
  gpuOperation = false;
  if (needBall) {
    progress("models", (files.length + 1) / setupSteps);
    const asset = serving.files.ball;
    const bytes = await verifiedAsset(new URL("joint-v1/" + asset.name, root).href, asset);
    gpuBall = provider === "webgpu" && !config.ballCpu;
    gpuOperation = gpuBall;
    ball = await ort.InferenceSession.create(bytes, {
      executionProviders: [config.ballCpu ? "wasm" : provider],
      ...(overlap && gpuBall ? { preferredOutputLocation: { logits: "gpu-buffer" as const } } : {}),
      graphOptimizationLevel: "all",
    });
  }
  gpuOperation = false;
  return provider;
}

async function submitBall(first: number, small: (Uint8Array | undefined)[], indices: number[]) {
  if (!ball || farOnly) return { ready: Promise.resolve({}) };
  const start = performance.now();
  const samples = context.concat(small);
  const origin = first - context.length;
  context = samples.slice(-2);
  if (!indices.length) return { ready: Promise.resolve({}) };
  const bytes = 512 * 288 * 3;
  const input = new Uint8Array(indices.length * bytes * 3);
  for (const [i, tick] of indices.entries()) {
    for (let k = 0; k < 3; k++) {
      const image = samples[tick - origin - 1 + k];
      if (image?.length !== bytes) throw new Error("Incomplete ball triplet.");
      input.set(image, (3 * i + k) * bytes);
    }
  }
  const images = new ort.Tensor("uint8", input, [indices.length, 3, 288, 512, 3]);
  const name = gpuBall ? "logits" : "peaks";
  const peaks = await ball.run({ images }, [name]).then(outputs => outputs[name]).finally(() => images.dispose());
  const ready = peaks.getData().then(values => {
    if (!(values instanceof Float32Array)) throw new Error("Invalid ball peak batch.");
    const detections = gpuBall ? ballPeaks(values, indices.length) : values.slice();
    if (detections.length !== 36 * indices.length || !detections.every(Number.isFinite))
      throw new Error("Invalid ball peak batch.");
    return { detections, elapsed: performance.now() - start };
  }).finally(() => peaks.dispose());
  return { ready };
}

type Batch = { i: number; frames: Uint8Array[]; small: (Uint8Array | undefined)[]; indices: number[] };

// ORT runs and the two frames of ball context stay ordered. After the GPU
// copies are submitted, CPU processing can overlap the next submission.
// Observations are written by source tick, independent of completion order.
let submissions = Promise.resolve();
async function submitBatch({ i, frames, small, indices }: Batch) {
  function observeBatch(rows: Float32Array | undefined, extra: Uint32Array | undefined, start: number) {
    const stride = extra ? extra.length / frames.length : 0;
    frames.forEach((frame, j) => {
      const base = rows?.subarray(j * 1120, (j + 1) * 1120) ??
        roundedPoses.get(i + j) ?? originalPoses(samples.detections[i + j]);
      if (extra) mergeFar(base, extra.subarray(j * stride, (j + 1) * stride), farView!);
      observe(cv, samples, i + j, frame, base, settings.teamSize, farOnly);
    });
    timings.postprocessMs = (timings.postprocessMs ?? 0) + performance.now() - start;
  }
  if (!pipeline) {
    const rows = await serialPose(cv, frames[0], samples, single, farView);
    observeBatch(rows, undefined, performance.now());
    gpuOperation = gpuBall;
    postMessage({ i, ...await (await submitBall(i, small, indices)).ready });
    gpuOperation = false;
    return;
  }
  const pose = await pipeline(frames, farView, farOnly);
  const observed = pose.ready.then(([wide, center, extra]) => {
    const start = performance.now();
    const rows = wide && center ? decodeBatch(wide.rows, center.rows, frames.length, rank) : undefined;
    if (rows && wide?.nearest && center?.nearest) {
      const rounded = decodeBatch(wide.nearest, center.nearest, frames.length, rank);
      for (let j = 0; j < frames.length; ++j) {
        const offset = j * 1120;
        const frame = rounded.subarray(offset, offset + 1120);
        if (frame.some((v, k) => v !== rows[offset + k])) roundedPoses.set(i + j, frame);
      }
    }
    observeBatch(rows, extra?.rows, start);
  });
  if (settings.concurrency === 1) await observed;
  else void observed.catch(() => {});
  const ballBatch = await submitBall(i, small, indices);
  void Promise.all([observed, ballBatch.ready]).then(([, result]) => postMessage({ i, ...result }), batchFailed);
}

function batchFailed(error: unknown) {
  postMessage({ error: String(error), fp32, gpuOperation: !!pipeline || gpuOperation });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      const provider = await init(data.root, data.config, data.ball);
      postMessage({ provider, batch, fp32 });
    } else if (data.type === "audio") {
      const start = performance.now();
      audio = contactAudio(data.pcm, samples.n, reportFraction(f => progress("audio", f)));
      timings.audioFeaturesMs = performance.now() - start;
      postMessage({});
    } else if (data.type === "batch") {
      submissions = submissions.then(() => submitBatch(data)).catch(batchFailed);
    } else if (data.type === "teams") {
      const start = performance.now();
      const teamSize = settings.teamSize ?? rosterSize(samples, settings.rallies);
      settings = { ...settings, teamSize };
      if (teamSize === 6) {
        // Keep the same worker, model sessions and first-pass detections.
        // With a partial lineup we can only seed identities after the zoom.
        const setup = prepareSixes(samples, settings);
        if ("roster" in setup) {
          settings.roster = setup.roster;
          samples = new Grid({ ...settings, roster: setup.roster }, samples);
          farView = rosterView(samples);
        } else farView = setup.farView;
        // A changed box or joint invalidates its crop and appearance data.
        for (const tick of roundedPoses.keys()) samples.detections[tick] = [];
        farOnly = true;
      } else roundedPoses.clear();
      timings.rosterMs = performance.now() - start;
      postMessage({ far: farOnly });
    } else {
      roundedPoses.clear();
      const beforeRoster = performance.now();
      const roster = settings.roster ?? automaticRoster(samples, settings);
      timings.rosterMs = (timings.rosterMs ?? 0) + performance.now() - beforeRoster;
      const grid = samples instanceof Grid ? samples : new Grid({ ...settings, roster }, samples);
      progress("identity");
      const start = performance.now(),
        tracking = trackingGrid(grid);
      progress("identity", 1 / 3);
      const views = playerViews(grid, tracking);
      progress("identity", 2 / 3);
      const ids = views[0].ids,
        tracks = recoverTracks(grid, ids);
      timings.identityMs = performance.now() - start;
      progress("motion");
      const before = performance.now(),
        images = maps(cv, grid, reportFraction(f => progress("motion", f)));
      grid.gray.length = 0;
      timings.motionMapsMs = performance.now() - before;
      progress("paths");
      const shared = prepareMotion(grid, images, reportFraction(f => progress("paths", f)));
      progress("actions");
      // Each view has a feature pass and a scoring pass, followed by
      // verification and final contact timing for the combined stream.
      const parts = 2 * views.length + 1;
      const scoring = (view: number) => (fraction: number) =>
        progress("actions", (2 * view + 1 + fraction) / parts);
      const f = features(grid, ids, audio, shared);
      const verify = settings.verifyFeatures ? [f.scene, f.x] : undefined;
      timings.track_features = performance.now() - start;
      let d = await team(grid, f, infer, scoring(0));
      let decoded;
      if (views.length === 2) {
        const second = performance.now();
        const other = features(grid, views[1].ids, audio, shared);
        verify?.push(other.scene, other.x);
        timings.track_features += performance.now() - second;
        const raw = [d, await team(grid, other, infer, scoring(1))];
        const { stream, revised, events } = sixes(grid, views, raw);
        bodyMotion(grid, views, raw, revised, events);
        d = stream;
        decoded = events;
      } else decoded = await verifyEvents(grid, d, f, infer);
      const timed = retime(grid, d, decoded, views);
      const roles = receiveRoles(grid, d, timed, ids, tracks);
      const final = passes(grid, d, timed, ids, tracks, data.peaks, roles);
      const events = final.map((e) => [e.frame, grid.roster.players[e.i], e.a]);
      // Benchmark-only parity check on the exact float32 model inputs.
      const hashes = verify && await Promise.all(verify.map(async values =>
        Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", values.buffer as ArrayBuffer)),
          byte => byte.toString(16).padStart(2, "0")).join("")));
      postMessage({ events, timings, tracks, roster, hashes }, { transfer: [tracks.buffer] });
    }
  } catch (error) {
    postMessage({ error: String(error), fp32, gpuOperation });
  }
};
