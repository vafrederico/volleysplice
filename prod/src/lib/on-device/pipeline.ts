import { partsOf, samplesAt, canvasesAt, audioSamples } from "./recording-samples.ts";
import { EncodedPacketSink, VideoSample } from "mediabunny";

import {
  MIN_ANALYSIS_WINDOW_SECONDS,
  normalizeAnalysisWindow,
  type AnalysisWindow,
} from "./analysis-window";
import { extractAudioFeatures } from "./audio-features";
import { awaitWithAbort } from "./abortable";
import { createHdrFramePool } from "./hdr-frame-pool";
import {
  audioFeatureCacheKey,
  FEATURE_CACHE_CHUNK_ROWS,
  markVisualFeatureCacheComplete,
  readAudioFeatureCache,
  readVisualFeatureCache,
  type LocalFeatureSource,
  visualFeatureCacheKey,
  writeAudioFeatureCache,
  writeVisualFeatureChunk,
} from "./feature-cache";
import {
  ANALYSIS_FPS,
  ANALYSIS_HEIGHT,
  ANALYSIS_WIDTH,
  AUDIO_FEATURE_NAMES,
  BASE_FEATURE_NAMES,
  FRAME_FEATURE_NAMES,
  TEMPORAL_FEATURE_NAMES,
} from "./feature-schema";
import { rollingMean } from "./feature-math";
import { analysisTimestamps, type OpenedMedia } from "./media";
import { runProductionInferenceFromFeatures } from "./production-inference";
import { DEFAULT_RALLY_MODEL, type RallyModelSelection } from "./rally-model";
import {
  DEFAULT_ON_DEVICE_RUNTIME_VARIANT,
  type OnDeviceRuntimeVariant,
} from "./runtime-variants";
import {
  type ImageSamplingPlan,
  nearestSamplesAtTimestampsFromSequentialPass,
  sampleMotionAndImages,
  samplesAtTimestampsFromSequentialPass,
} from "./sequential-samples";
import { nearestFrameTimestamps } from "./nearest-frame-timestamps";
import { recordingSource } from "./recording-samples";
import { visualCrop } from "./visual-crop";
import type {
  AnalysisProgress,
  BaseFeatureSequence,
  FeatureReductionKernel,
  FeatureExtractionPerformance,
  NormalizedRoi,
  OnDeviceAnalysis,
  VideoDecoderAcceleration,
  VideoDecodeStrategy,
} from "./types";
import { extractVisualFeatures, loadOpenCv } from "./visual-features";
import {
  VisualFeatureWorkerClient,
  type WorkerFeatureResult,
} from "./visual-feature-worker-client";

export const DEFAULT_VIDEO_DECODE_STRATEGY: VideoDecodeStrategy = "sequential";
export const VIDEO_DECODER_HARDWARE_ACCELERATION: VideoDecoderAcceleration =
  "prefer-hardware";
export const DEFAULT_FEATURE_REDUCTION_KERNEL: FeatureReductionKernel = "wasm";

const LEGACY_FEATURE_CACHE_DECODE_STRATEGY: VideoDecodeStrategy = "sparse";
const LEGACY_FEATURE_CACHE_REDUCTION_KERNEL: FeatureReductionKernel = "javascript";

type FeatureCacheState = NonNullable<AnalysisProgress["featureCache"]>;

type ExtractedBrowserFeatures = BaseFeatureSequence & {
  featureCache: FeatureCacheState;
  performance: FeatureExtractionPerformance;
};

export type FeatureExtractionOptions = {
  /** Collect compact player observations during an active scoring job. */
  scoreTracking?: { switches: boolean };
  rallyModel?: RallyModelSelection;
  signal?: AbortSignal;
  /** Corrected contract is opt-in until broader model/runtime qualification. */
  visualPreprocessing?: "canvas-preceding-v1" | "opencv-area-nearest-grid-v1";
  detailedProfiling?: boolean;
  decodeStrategy?: VideoDecodeStrategy;
  decoderAcceleration?: VideoDecoderAcceleration;
  reductionKernel?: FeatureReductionKernel;
  analysisWindow?: AnalysisWindow;
};

function column(values: Float32Array, rows: number, columns: number, index: number): Float32Array {
  const output = new Float32Array(rows);
  for (let row = 0; row < rows; row += 1) output[row] = values[row * columns + index];
  return output;
}

function temporalVisualFeatures(visual: Float32Array, rows: number): Float32Array {
  const columns = FRAME_FEATURE_NAMES.length;
  const byName = new Map(FRAME_FEATURE_NAMES.map((name, index) => [name, index]));
  const playerMotion = column(visual, rows, columns, byName.get("player_motion_mean")!);
  const activeZones = column(
    visual,
    rows,
    columns,
    byName.get("player_motion_active_zone_fraction")!,
  );
  const window = Math.max(1, Math.round(ANALYSIS_FPS));
  const shortWindow = Math.max(1, Math.round(0.5 * ANALYSIS_FPS));
  const pastMotion = rollingMean(playerMotion, window, false);
  const futureMotion = rollingMean(playerMotion, shortWindow, true);
  const pastZones = rollingMean(activeZones, window, false);
  const futureZones = rollingMean(activeZones, shortWindow, true);
  const output = new Float32Array(rows * TEMPORAL_FEATURE_NAMES.length);
  const geometryNames = [
    "player_motion_centroid_x",
    "player_motion_centroid_y",
    "player_motion_spread_x",
    "player_motion_spread_y",
  ] as const;
  const geometryChanges = geometryNames.map((name) => {
    const values = column(visual, rows, columns, byName.get(name)!);
    const past = rollingMean(values, window, false);
    const future = rollingMean(values, window, true);
    const change = new Float32Array(rows);
    for (let row = 0; row < rows; row += 1) change[row] = future[row] - past[row];
    return change;
  });
  for (let row = 0; row < rows; row += 1) {
    const onset = Math.max(futureMotion[row] - pastMotion[row], 0);
    const collapse = Math.max(pastMotion[row] - futureMotion[row], 0);
    const synchronized = collapse * Math.max(pastZones[row] - futureZones[row], 0);
    let geometrySquares = 0;
    for (const change of geometryChanges) geometrySquares += change[row] * change[row];
    const activityGate = Math.min(1, (pastMotion[row] + futureMotion[row]) / 0.015);
    const offset = row * TEMPORAL_FEATURE_NAMES.length;
    output[offset] = onset;
    output[offset + 1] = collapse;
    output[offset + 2] = synchronized;
    output[offset + 3] = Math.sqrt(geometrySquares) * activityGate;
  }
  return output;
}

function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

type InstrumentedVideoSample = VideoSample & {
  _drawWithFitAndMipmapping?: (...args: unknown[]) => void;
};

function instrumentCanvasDraw(onDraw: (milliseconds: number) => void): () => void {
  // CanvasSink intentionally combines sample retrieval and rendering in one
  // await. Mediabunny's pinned runtime has no public timing hook, so wrap its
  // synchronous draw boundary while profiling and restore it after the run.
  const prototype = VideoSample.prototype as InstrumentedVideoSample;
  const original = prototype._drawWithFitAndMipmapping;
  if (typeof original !== "function") return () => undefined;
  const instrumented = function (this: VideoSample, ...args: unknown[]) {
    const startedAt = performance.now();
    try {
      Reflect.apply(original, this, args);
    } finally {
      onDraw(performance.now() - startedAt);
    }
  };
  prototype._drawWithFitAndMipmapping = instrumented;
  return () => {
    if (prototype._drawWithFitAndMipmapping === instrumented) {
      prototype._drawWithFitAndMipmapping = original;
    }
  };
}

function* analysisTimestampsBetween(
  duration: number,
  fps: number,
  start: number,
  end: number,
) {
  for (const timestamp of analysisTimestamps(duration, fps)) {
    if (timestamp + 1e-9 >= start && timestamp < end - 1e-9) yield timestamp;
  }
}

function rowsFromValues(values: Float32Array, rows: number): Float32Array[] {
  return Array.from({ length: rows }, (_, row) =>
    values.slice(
      row * FRAME_FEATURE_NAMES.length,
      (row + 1) * FRAME_FEATURE_NAMES.length,
    ),
  );
}

export async function extractBrowserFeatures(
  media: OpenedMedia,
  roi: NormalizedRoi,
  runtimeVariant: OnDeviceRuntimeVariant = DEFAULT_ON_DEVICE_RUNTIME_VARIANT,
  onProgress?: (progress: AnalysisProgress) => void,
  cacheSource?: LocalFeatureSource,
  options: FeatureExtractionOptions = {},
  images?: ImageSamplingPlan<VideoSample>,
): Promise<ExtractedBrowserFeatures> {
  const detailedProfiling = options.detailedProfiling ?? true;
  const areaNearest = options.visualPreprocessing === "opencv-area-nearest-grid-v1";
  const decodeStrategy = options.decodeStrategy ?? DEFAULT_VIDEO_DECODE_STRATEGY;
  const decoderAcceleration =
    options.decoderAcceleration ?? media.decoderAcceleration;
  const reductionKernel = options.reductionKernel ?? DEFAULT_FEATURE_REDUCTION_KERNEL;
  const analysisWindow = normalizeAnalysisWindow(
    options.analysisWindow,
    media.info.duration,
  );
  const analysisDuration = analysisWindow.end - analysisWindow.start;
  if (analysisDuration < MIN_ANALYSIS_WINDOW_SECONDS) {
    throw new Error(
      `The marked game must be at least ${MIN_ANALYSIS_WINDOW_SECONDS} second long.`,
    );
  }
  const videoStartedAt = performance.now();
  const timingTotals: FeatureExtractionPerformance = {
    profilingEnabled: detailedProfiling,
    decodeStrategy,
    decoderAcceleration,
    reductionKernel,
    decodedSourceFrames: decodeStrategy === "sequential" ? 0 : null,
    sampledFrames: 0,
    generatedFrames: 0,
    generatedVideoSeconds: 0,
    videoElapsedMs: 0,
    openCvLoadMs: 0,
    reductionKernelLoadMs: 0,
    decoderCanvasMs: 0,
    decoderWaitMs: 0,
    imageQueueWaitMs: 0,
    hdrFrames: 0,
    hdrWaitMs: 0,
    decoderOverlapMs: 0,
    canvasDrawMs: 0,
    canvasDrawFrames: 0,
    workerActive: false,
    workerBlockingMs: 0,
    workerOverlapMs: 0,
    extractionMs: 0,
    canvasReadbackMs: 0,
    imageOperationsMs: 0,
    phaseCorrelationMs: 0,
    opticalFlowMs: 0,
    javascriptMs: 0,
    wasmReductionMs: 0,
    cacheIoMs: 0,
  };
  const performanceSnapshot = (): FeatureExtractionPerformance => ({
    ...timingTotals,
    videoElapsedMs: performance.now() - videoStartedAt,
  });
  const measureCacheIo = async <Value,>(operation: () => Promise<Value>): Promise<Value> => {
    const startedAt = detailedProfiling ? performance.now() : 0;
    try {
      return await operation();
    } finally {
      if (detailedProfiling) timingTotals.cacheIoMs += performance.now() - startedAt;
    }
  };
  let cacheKey: string | null = null;
  let cacheEnabled = false;
  let cachedRows = 0;
  let savedRows = 0;
  let cacheChunkCount = 0;
  let cachedComplete = false;
  let cachedTimes: Float64Array<ArrayBufferLike> = new Float64Array(0);
  let cachedValues: Float32Array<ArrayBufferLike> = new Float32Array(0);
  if (cacheSource) {
    const experiment =
      decodeStrategy === LEGACY_FEATURE_CACHE_DECODE_STRATEGY &&
      decoderAcceleration === VIDEO_DECODER_HARDWARE_ACCELERATION &&
      reductionKernel === LEGACY_FEATURE_CACHE_REDUCTION_KERNEL &&
      !areaNearest
        ? undefined
        : {
            decodeStrategy,
            decoderAcceleration,
            ...(reductionKernel === "wasm" ? { reductionKernel } : {}),
            ...(areaNearest ? { areaNearest: true } : {}),
          };
    const resolvedCacheKey = visualFeatureCacheKey(
      cacheSource,
      media.info,
      roi,
      experiment,
      analysisWindow,
    );
    cacheKey = resolvedCacheKey;
    try {
      const cached = await measureCacheIo(() => readVisualFeatureCache(resolvedCacheKey));
      cacheEnabled = true;
      if (cached) {
        cachedRows = cached.rows;
        savedRows = cached.rows;
        cacheChunkCount = cached.chunkCount;
        cachedComplete = cached.complete;
        cachedTimes = cached.times;
        cachedValues = cached.values;
      }
    } catch {
      cacheEnabled = false;
    }
  }
  const featureCache = (): FeatureCacheState => ({
    enabled: cacheEnabled,
    complete: cachedComplete,
    resumedRows: cachedRows,
    savedRows,
  });
  onProgress?.({
    stage: "video",
    completed: cachedComplete
      ? analysisDuration
      : cachedRows > 0
        ? Math.max(
            0,
            (cachedTimes[cachedRows - 1] ?? analysisWindow.start) -
              analysisWindow.start,
          )
        : 0,
    total: analysisDuration,
    detail: cachedRows > 0
      ? `Restored ${cachedRows.toLocaleString()} locally saved frames`
      : "Loading OpenCV WASM",
    featureCache: featureCache(),
    performance: performanceSnapshot(),
  });
  const times: number[] = Array.from(cachedTimes);
  const rows: Float32Array[] = rowsFromValues(cachedValues, cachedRows);
  let decoded = cachedRows;
  let imagesSampled = false;
  const countDecodedFrame = () => {
    options.signal?.throwIfAborted();
    timingTotals.decodedSourceFrames = (timingTotals.decodedSourceFrames ?? 0) + 1;
  };
  const sequentialSource = (targets: readonly number[]) =>
    recordingSource(media, targets, decoderAcceleration, options.signal, countDecodedFrame);
  const imagePlan = images && detailedProfiling ? {
    ...images,
    async encode(sample: VideoSample, index: number) {
      const start = performance.now();
      await images.encode(sample, index);
      timingTotals.imageQueueWaitMs += performance.now() - start;
    },
  } : images;
  async function* nearestFrames(targets: readonly number[]) {
    const hdr = await createHdrFramePool(media, options.signal,
      () => timingTotals.hdrFrames++,
      detailedProfiling ? ms => { timingTotals.hdrWaitMs += ms; } : undefined);
    try {
      if (imagePlan) {
        yield* sampleMotionAndImages(sequentialSource, targets, analysisWindow.end, imagePlan, () => {}, hdr);
      } else {
        yield* nearestSamplesAtTimestampsFromSequentialPass(
          sequentialSource(targets), targets, () => {}, analysisWindow.end, hdr);
      }
    } finally {
      hdr?.dispose();
    }
  }
  // Audio can run early only when every output timestamp is already known.
  // Hold its latest progress until the video stage has finished so the UI
  // never marks video complete while the workers are still sampling.
  let reportAudio: ((update: AnalysisProgress) => void) | undefined;
  let latestAudio: AnalysisProgress | undefined;
  const audioAbort = new AbortController();
  const loadAudio = async (grid: Float64Array) => {
    const key = cacheSource ? audioFeatureCacheKey(cacheSource, media.info, runtimeVariant, grid) : null;
    const cached = key ? await readAudioFeatureCache(key).catch(() => null) : null;
    const report = (update: AnalysisProgress) => {
      options.signal?.throwIfAborted();
      audioAbort.signal.throwIfAborted();
      if (reportAudio) reportAudio(update);
      else latestAudio = update;
    };
    if (cached && cached.length === grid.length * AUDIO_FEATURE_NAMES.length) {
      report({ stage: "audio", completed: analysisDuration, total: analysisDuration,
        detail: "Restored cached audio features" });
      return { values: cached, saveKey: null };
    }
    options.signal?.throwIfAborted();
    audioAbort.signal.throwIfAborted();
    const values = await extractAudioFeatures(media.audioTrack, grid, analysisWindow, runtimeVariant, report,
      media.parts ? audioSamples(media, analysisWindow.start, analysisWindow.end) : undefined);
    return { values, saveKey: key };
  };
  let earlyAudio: ReturnType<typeof loadAudio> | undefined;
  if (!cachedComplete) {
    const resumeAfter = cachedRows > 0 ? cachedTimes[cachedRows - 1] : -Infinity;
    const warmupStart = Math.max(
      analysisWindow.start,
      resumeAfter - 1 / ANALYSIS_FPS,
    );
    const crop = visualCrop(roi, media.info.width, media.info.height, areaNearest);
    let pendingTimes: number[] = [];
    let pendingRows: Float32Array[] = [];
    const writePendingRows = async (complete: boolean) => {
      if (!cacheKey || !cacheEnabled) return;
      if (pendingRows.length === 0) {
        if (!complete) return;
        await measureCacheIo(() =>
          markVisualFeatureCacheComplete(cacheKey, cacheChunkCount, decoded),
        );
        savedRows = decoded;
        cachedComplete = true;
        return;
      }
      const chunkValues = new Float32Array(
        pendingRows.length * FRAME_FEATURE_NAMES.length,
      );
      pendingRows.forEach((row, index) =>
        chunkValues.set(row, index * FRAME_FEATURE_NAMES.length),
      );
      await measureCacheIo(() =>
        writeVisualFeatureChunk(
          cacheKey,
          cacheChunkCount,
          Float64Array.from(pendingTimes),
          chunkValues,
          decoded,
          complete,
        ),
      );
      cacheChunkCount += 1;
      savedRows = decoded;
      cachedComplete = complete;
      pendingTimes = [];
      pendingRows = [];
    };
    const appendGeneratedFrame = async (timestamp: number, values: Float32Array) => {
      options.signal?.throwIfAborted();
      if (timestamp <= resumeAfter + 1e-9) return;
      if (times.length && timestamp <= times[times.length - 1] + 1e-9) return;
      times.push(timestamp);
      rows.push(values);
      pendingTimes.push(timestamp);
      pendingRows.push(values);
      decoded += 1;
      timingTotals.generatedFrames += 1;
      timingTotals.generatedVideoSeconds = timingTotals.generatedFrames / ANALYSIS_FPS;
      if (pendingRows.length >= FEATURE_CACHE_CHUNK_ROWS) {
        try {
          await writePendingRows(false);
        } catch {
          cacheEnabled = false;
        }
      }
      if (timingTotals.generatedFrames % 8 !== 0) return;
      onProgress?.({
        stage: "video",
        completed: Math.max(0, timestamp - analysisWindow.start),
        total: analysisDuration,
        detail: cachedRows > 0
          ? `Measuring motion · ${timingTotals.generatedFrames.toLocaleString()} new · ${decoded.toLocaleString()} total frames`
          : `Measuring motion · ${timingTotals.generatedFrames.toLocaleString()} frames`,
        featureCache: featureCache(),
        performance: performanceSnapshot(),
      });
      await yieldToBrowser();
    };
    const collectTiming = (result: WorkerFeatureResult) => {
      timingTotals.sampledFrames += 1;
      if (!detailedProfiling) return;
      timingTotals.extractionMs += result.workerElapsedMs;
      timingTotals.canvasDrawMs += result.canvasDrawMs;
      timingTotals.canvasDrawFrames += 1;
      timingTotals.canvasReadbackMs += result.timing.canvasReadbackMs;
      timingTotals.imageOperationsMs += result.timing.imageOperationsMs;
      timingTotals.phaseCorrelationMs += result.timing.phaseCorrelationMs;
      timingTotals.opticalFlowMs += result.timing.opticalFlowMs;
      timingTotals.javascriptMs += result.timing.javascriptMs;
      timingTotals.wasmReductionMs += result.timing.wasmReductionMs;
    };
    try {
      const workerClient = await VisualFeatureWorkerClient.create(
        detailedProfiling,
        reductionKernel,
        areaNearest,
      ).catch((error: unknown) => {
        if (reductionKernel === "wasm") {
          throw new Error(
            `The WASM feature reduction experiment could not start: ${
              error instanceof Error ? error.message : String(error)
            }`,
          );
        }
        return null;
      });
      if (workerClient) {
        timingTotals.workerActive = true;
        timingTotals.openCvLoadMs += workerClient.openCvLoadMs;
        timingTotals.reductionKernelLoadMs += workerClient.reductionKernelLoadMs;
        const requestedTimestamps = Array.from(
          analysisTimestampsBetween(
            media.info.duration,
            ANALYSIS_FPS,
            warmupStart,
            analysisWindow.end,
          ),
        );
        // A resumed visual cache or a preceding-frame run can have a
        // different timeline. Keep those on the actual completed timestamps.
        if (areaNearest && decodeStrategy === "sequential" && !cachedRows && cacheSource && media.audioTrack) {
          earlyAudio = loadAudio(Float64Array.from(requestedTimestamps));
          void earlyAudio.catch(() => {}); // Re-throw at the audio stage.
        }
        const sparseTimestamps = decodeStrategy === "sparse" && areaNearest
          ? await nearestSparseTimestamps(media, requestedTimestamps, analysisWindow.end)
          : requestedTimestamps;
        let targetIndex = 0;
        const sampleIterator = decodeStrategy !== "sequential"
          ? samplesAt(media, sparseTimestamps, decoderAcceleration)
          : areaNearest
            ? nearestFrames(requestedTimestamps)
            : samplesAtTimestampsFromSequentialPass(sequentialSource(requestedTimestamps), requestedTimestamps, () => {});
        const pendingFeatures: Promise<WorkerFeatureResult>[] = [];
        const consumeOldest = async () => {
          const pending = pendingFeatures.shift();
          if (!pending) return;
          const waitStartedAt = detailedProfiling ? performance.now() : 0;
          const result = await awaitWithAbort(pending, options.signal);
          if (detailedProfiling) {
            timingTotals.workerBlockingMs += performance.now() - waitStartedAt;
          }
          collectTiming(result);
          timingTotals.workerOverlapMs = Math.max(
            0,
            timingTotals.extractionMs - timingTotals.workerBlockingMs,
          );
          await appendGeneratedFrame(result.timestamp, new Float32Array(result.values));
        };
        try {
          while (true) {
            options.signal?.throwIfAborted();
            const decoderStartedAt = detailedProfiling ? performance.now() : 0;
            const imageWaitBefore = timingTotals.imageQueueWaitMs;
            const hdrWaitBefore = timingTotals.hdrWaitMs;
            const next = await sampleIterator.next();
            if (detailedProfiling) {
              const imageWait = timingTotals.imageQueueWaitMs - imageWaitBefore;
              const hdrWait = timingTotals.hdrWaitMs - hdrWaitBefore;
              const decoderMs = Math.max(0, performance.now() - decoderStartedAt - imageWait - hdrWait);
              timingTotals.decoderCanvasMs += decoderMs;
              timingTotals.decoderWaitMs += decoderMs;
            }
            if (next.done) break;
            const sample = next.value;
            const timestamp = requestedTimestamps[targetIndex++]!;
            if (!sample) {
              if (areaNearest) throw new Error("The video decoder omitted a selected analysis frame.");
              continue;
            }
            const metadata = {
              timestamp: areaNearest ? timestamp : sample.timestamp,
              duration: sample.duration,
              rotation: sample.rotation,
              crop,
            };
            let frame: VideoFrame;
            try {
              frame = sample.toVideoFrame();
            } finally {
              sample.close();
            }
            const pending = workerClient.extract(frame, metadata);
            // Observe early rejection while the decoder or image worker is
            // still busy. consumeOldest propagates the error in row order.
            void pending.catch(() => {});
            pendingFeatures.push(pending);
            if (pendingFeatures.length >= workerClient.maxInFlight) await consumeOldest();
          }
          while (pendingFeatures.length > 0) await consumeOldest();
          imagesSampled = areaNearest && decodeStrategy === "sequential";
        } finally {
          const settling = Promise.allSettled(pendingFeatures);
          workerClient.dispose();
          await settling;
          await sampleIterator.return(undefined);
        }
      } else {
        timingTotals.reductionKernel = "javascript";
        timingTotals.decodeStrategy = "sparse";
        timingTotals.decodedSourceFrames = null;
        const openCvStartedAt = detailedProfiling ? performance.now() : 0;
        const cv = await loadOpenCv();
        if (detailedProfiling) {
          timingTotals.openCvLoadMs += performance.now() - openCvStartedAt;
        }
        const canvasOptions = {
          crop,
          width: areaNearest ? crop.width : ANALYSIS_WIDTH,
          height: areaNearest ? crop.height : ANALYSIS_HEIGHT,
          fit: "fill" as const,
          poolSize: 1,
          decoderOptions: { hardwareAcceleration: decoderAcceleration },
        };
        const requestedTimestamps = Array.from(analysisTimestampsBetween(
          media.info.duration, ANALYSIS_FPS, warmupStart, analysisWindow.end,
        ));
        const selectedTimestamps = areaNearest ? await nearestSparseTimestamps(media, requestedTimestamps, analysisWindow.end) : requestedTimestamps;
        const canvasIterator = canvasesAt(media, selectedTimestamps, canvasOptions);
        let targetIndex = 0;
        const stopCanvasDrawTiming = detailedProfiling
          ? instrumentCanvasDraw((milliseconds) => {
              timingTotals.canvasDrawMs += milliseconds;
              timingTotals.canvasDrawFrames += 1;
            })
          : () => undefined;
        let previousGray: import("@techstark/opencv-js").Mat | null = null;
        let pendingNext: ReturnType<typeof canvasIterator.next> | null = null;
        try {
          let nextRequestedAt = detailedProfiling ? performance.now() : 0;
          pendingNext = canvasIterator.next();
          while (true) {
            const canvasDrawBeforeWait = timingTotals.canvasDrawMs;
            const waitStartedAt = detailedProfiling ? performance.now() : 0;
            const next = await pendingNext;
            if (detailedProfiling) {
              const resolvedAt = performance.now();
              const blockingMs = resolvedAt - waitStartedAt;
              const requestSpanMs = resolvedAt - nextRequestedAt;
              const canvasDrawDuringWaitMs = timingTotals.canvasDrawMs - canvasDrawBeforeWait;
              timingTotals.decoderCanvasMs += blockingMs;
              timingTotals.decoderWaitMs += Math.max(0, blockingMs - canvasDrawDuringWaitMs);
              timingTotals.decoderOverlapMs += Math.max(0, requestSpanMs - blockingMs);
            }
            if (next.done) break;
            const wrapped = next.value;
            const timestamp = requestedTimestamps[targetIndex++]!;
            nextRequestedAt = detailedProfiling ? performance.now() : 0;
            pendingNext = canvasIterator.next();
            if (!wrapped) {
              if (areaNearest) throw new Error("The video decoder omitted a selected analysis frame.");
              continue;
            }
            const extractionStartedAt = detailedProfiling ? performance.now() : 0;
            const result = extractVisualFeatures(
              cv,
              wrapped.canvas,
              previousGray,
              detailedProfiling,
            );
            if (detailedProfiling) {
              timingTotals.extractionMs += performance.now() - extractionStartedAt;
            }
            timingTotals.sampledFrames += 1;
            if (detailedProfiling) {
              timingTotals.canvasReadbackMs += result.timing.canvasReadbackMs;
              timingTotals.imageOperationsMs += result.timing.imageOperationsMs;
              timingTotals.phaseCorrelationMs += result.timing.phaseCorrelationMs;
              timingTotals.opticalFlowMs += result.timing.opticalFlowMs;
              timingTotals.javascriptMs += result.timing.javascriptMs;
            }
            previousGray?.delete();
            previousGray = result.gray;
            await appendGeneratedFrame(areaNearest ? timestamp : wrapped.timestamp, result.values);
          }
        } finally {
          stopCanvasDrawTiming();
          const pendingResult = pendingNext;
          const iteratorReturn = canvasIterator.return(undefined);
          await pendingResult?.catch(() => undefined);
          await iteratorReturn;
          previousGray?.delete();
        }
      }
      try {
        await writePendingRows(true);
      } catch {
        cacheEnabled = false;
      }
    } catch (error) {
      audioAbort.abort();
      await writePendingRows(false).catch(() => undefined);
      throw error;
    }
  }
  if (rows.length === 0) throw new Error("The video decoder returned no analysis frames.");
  if (imagePlan && !imagesSampled) {
    // A complete visual checkpoint (e.g. switching neural models) or the
    // canvas fallback has no worker pass to share with the image encoder.
    const iterator = nearestFrames([]);
    await iterator.next();
  }

  const timeValues = Float64Array.from(times);
  const visual = new Float32Array(rows.length * FRAME_FEATURE_NAMES.length);
  rows.forEach((row, index) => visual.set(row, index * FRAME_FEATURE_NAMES.length));
  const temporal = temporalVisualFeatures(visual, rows.length);
  const finalPerformance = performanceSnapshot();
  reportAudio = update => onProgress?.({
    ...update, featureCache: featureCache(), performance: finalPerformance,
  });
  if (latestAudio) reportAudio(latestAudio);
  const { values: audio, saveKey } = await (earlyAudio ?? loadAudio(timeValues));
  if (audio.length !== rows.length * AUDIO_FEATURE_NAMES.length) {
    throw new Error("The audio and video feature grids do not match.");
  }
  options.signal?.throwIfAborted();
  if (saveKey) await writeAudioFeatureCache(saveKey, audio, rows.length).catch(() => undefined);
  const base = new Float32Array(rows.length * BASE_FEATURE_NAMES.length);
  for (let row = 0; row < rows.length; row += 1) {
    const outputOffset = row * BASE_FEATURE_NAMES.length;
    base.set(
      visual.subarray(row * FRAME_FEATURE_NAMES.length, (row + 1) * FRAME_FEATURE_NAMES.length),
      outputOffset,
    );
    base.set(
      temporal.subarray(
        row * TEMPORAL_FEATURE_NAMES.length,
        (row + 1) * TEMPORAL_FEATURE_NAMES.length,
      ),
      outputOffset + FRAME_FEATURE_NAMES.length,
    );
    base.set(
      audio.subarray(row * AUDIO_FEATURE_NAMES.length, (row + 1) * AUDIO_FEATURE_NAMES.length),
      outputOffset + FRAME_FEATURE_NAMES.length + TEMPORAL_FEATURE_NAMES.length,
    );
  }
  return {
    times: timeValues,
    values: base,
    rows: rows.length,
    columns: BASE_FEATURE_NAMES.length,
    names: BASE_FEATURE_NAMES,
    featureCache: featureCache(),
    performance: finalPerformance,
  };
}

export async function analyzeOpenedMedia(
  media: OpenedMedia,
  roi: NormalizedRoi,
  featurePath: OnDeviceAnalysis["featurePath"],
  runtimeVariant: OnDeviceRuntimeVariant = DEFAULT_ON_DEVICE_RUNTIME_VARIANT,
  onProgress?: (progress: AnalysisProgress) => void,
  cacheSource?: LocalFeatureSource,
  options: FeatureExtractionOptions = {},
): Promise<OnDeviceAnalysis> {
  const rallyModel = options.rallyModel ?? DEFAULT_RALLY_MODEL;
  if (rallyModel !== "ensemble") {
    const { analyzeNeuralMedia } = await import("./neural-pipeline");
    return analyzeNeuralMedia(media, roi, rallyModel, runtimeVariant, onProgress, cacheSource, options);
  }
  const analysisWindow = normalizeAnalysisWindow(
    options.analysisWindow,
    media.info.duration,
  );
  const analysisDuration = analysisWindow.end - analysisWindow.start;
  const sequence = await extractBrowserFeatures(
    media,
    roi,
    runtimeVariant,
    onProgress,
    cacheSource,
    options,
  );
  onProgress?.({
    stage: "normalizing",
    completed: 0,
    total: sequence.rows,
    detail: "Ranking game-window features and adding temporal context",
    featureCache: sequence.featureCache,
    performance: sequence.performance,
  });
  await yieldToBrowser();
  onProgress?.({
    stage: "inference",
    completed: 0,
    total: sequence.rows,
    detail: "Running both production stacks and suppression specialist on CPU",
    featureCache: sequence.featureCache,
    performance: sequence.performance,
  });
  const result = await runProductionInferenceFromFeatures(sequence, analysisWindow);
  onProgress?.({
    stage: "complete",
    completed: analysisDuration,
    total: analysisDuration,
    detail: `${result.intervals.length} merged candidates and ${result.suppression?.suggestions.length ?? 0} suppression suggestions ready`,
    featureCache: sequence.featureCache,
    performance: sequence.performance,
  });
  return { ...result, featurePath };
}

async function nearestSparseTimestamps(media: OpenedMedia, targets: readonly number[], end: number): Promise<number[]> {
  const presentationTimes: number[] = [];
  for (const part of partsOf(media)) {
    const packets = new EncodedPacketSink(part.videoTrack);
    for await (const packet of packets.packets(undefined, undefined, { metadataOnly: true })) {
      if (part.start + packet.timestamp < end) presentationTimes.push(part.start + packet.timestamp);
    }
  }
  presentationTimes.sort((a, b) => a - b);
  if (!presentationTimes.length) throw new Error("The video has no presentation timestamps.");
  return nearestFrameTimestamps(presentationTimes, targets);
}
