import type { VideoSample } from "mediabunny";
import { runtimeAssetUrl } from "../runtime-assets";
import { ALL_LABELS_V2_MODEL_ID } from "./ensemble";
import { neuralEmbeddingTimes } from "./neural-contract";
import { createNeuralVideoProgress } from "./neural-progress";
import { contextualizeFeatures } from "./feature-math";
import { extractBrowserFeatures, type FeatureExtractionOptions } from "./pipeline";
import { type OpenedMedia } from "./media";
import { normalizeAnalysisWindow } from "./analysis-window";
import { scoreEvidenceFromFeatures } from "./production-inference";
import type { ImageSamplingPlan } from "./sequential-samples";
import { parseNeuralManifest, parseNeuralConfig, verifiedAsset, type NeuralRallySelection } from "./rally-model";
import { neuralEmbeddingCacheKey, readNeuralEmbeddings, writeNeuralEmbeddings, type EmbeddingSequence } from "./neural-cache";
import { NeuralWorkerClient } from "./neural-worker-client";
import { rememberServingEmbeddings } from "./neural-serving-context";
import { saveTracking } from "./tracking-cache";
import { PlayerScan, supportsPlayers } from "./tracking-samples";
import type { LocalFeatureSource } from "./feature-cache";
import type { OnDeviceRuntimeVariant } from "./runtime-variants";
import type { AnalysisProgress, NormalizedRoi, OnDeviceAnalysis } from "./types";

export async function analyzeNeuralMedia(media: OpenedMedia, roi: NormalizedRoi, selection: NeuralRallySelection,
  runtimeVariant: OnDeviceRuntimeVariant, onProgress?: (progress: AnalysisProgress) => void,
  source?: LocalFeatureSource, options: FeatureExtractionOptions = {}): Promise<OnDeviceAnalysis> {
  const window = normalizeAnalysisWindow(options.analysisWindow, media.info.duration);
  const duration = window.end - window.start;
  const progress = (value: AnalysisProgress) => { options.signal?.throwIfAborted(); onProgress?.(value); };
  progress({ stage: "video", completed: 0, total: duration, detail: "Loading the selected rally model" });
  const manifestUrl = runtimeAssetUrl("rally-models/manifest.json");
  const response = await fetch(manifestUrl, { signal: options.signal });
  if (!response.ok) throw new Error("The selected rally model is unavailable. Reload and try again.");
  const bundle = parseNeuralManifest(await response.json()).variants[selection];
  const baseUrl = new URL(`${bundle.directory}/`, manifestUrl).href;
  const config = parseNeuralConfig(JSON.parse(new TextDecoder().decode(await verifiedAsset(
    new URL(bundle.files.pipeline.name, baseUrl).href, bundle.files.pipeline, options.signal))), selection);
  // Both AV and embeddings use the global source grid, clipped to the same game window.
  // The serving head needs three seconds of context around every detected start.
  const imageStart = Math.max(0, window.start - 3), imageEnd = Math.min(media.info.duration, window.end + 3);
  const times = neuralEmbeddingTimes(media.info.duration, imageStart, imageEnd);
  if (!times.length) throw new Error("The game window contains no image samples.");
  const key = source ? neuralEmbeddingCacheKey(source, media.info, roi, window, bundle) : null;
  const restored = key ? await readNeuralEmbeddings(key, times).catch(() => null) : null;
  const embeddings: EmbeddingSequence = restored ?? {
    times, tokens: new Float32Array(times.length * 3840), quality: new Float32Array(times.length * 6),
  };
  const worker = new NeuralWorkerClient(options.signal, (completed, total) => progress({
    stage: "inference", completed, total, detail: `Finding rallies - ${Math.round(completed / total * 100)}%`,
  }));
  let players: PlayerScan | undefined;
  try {
    const scoring = options.scoreTracking;
    if (scoring && !restored && supportsPlayers(media, roi) && (media.info.rotation === 0 || scoring.switches)) {
      try { players = new PlayerScan(media, window, scoring.switches, options.signal); }
      catch { options.signal?.throwIfAborted(); }
    }
    progress({ stage: "video", completed: restored ? duration * .5 : 0, total: duration,
      detail: restored ? "Reusing saved image features for the selected model" : "Loading the selected image model before reading video frames" });
    const ready = worker.request({ type: "initialize", baseUrl, bundle, config, selection,
      needEncoder: !restored, ortBaseUrl: new URL("ort/", runtimeAssetUrl("opencv-worker.js")).href,
      openCvUrl: runtimeAssetUrl("opencv-worker.js") }, "ready");
    // Let OpenCV and the encoder initialize in parallel. Always observe
    // failures, even if the other worker or the decoder exits first.
    void ready.catch(() => {});
    const video = createNeuralVideoProgress(duration, times.length, !!restored, progress);
    const pending: Promise<void>[] = [];
    const images: ImageSamplingPlan<VideoSample> | undefined = restored ? undefined : {
      times, end: imageEnd,
      async encode(sample, row) {
        const { provider } = await ready;
        if (Math.abs(sample.timestamp - times[row]) > .25 + 1e-9) throw new Error("The video frame timing is too sparse for this rally model.");
        // Bound retained decoder surfaces while letting the worker run during
        // the next decode. The worker processes requests in submission order.
        if (pending.length >= 2) await pending.shift();
        const frame = sample.toVideoFrame();
        try {
          const encoding = worker.request({ type: "frame", frame, timestamp: sample.timestamp, duration: sample.duration,
            rotation: sample.rotation, width: media.info.width, height: media.info.height, roi, offset: sample.timestamp - times[row],
            players: players?.wants(times[row]) }, "frame", [frame])
            .then(async output => {
              embeddings.tokens.set(output.tokens, row * 3840);
              embeddings.quality.set(output.quality, row * 6);
              if (output.crop) await players?.add(times[row], output.crop);
              video.image(row + 1, provider);
            });
          void encoding.catch(() => {});
          pending.push(encoding);
        } finally { frame.close(); }
        if (row + 1 === times.length) {
          await Promise.all(pending);
          options.signal?.throwIfAborted();
          if (key) await writeNeuralEmbeddings(key, embeddings).catch(() => {});
        }
      },
    };
    const sequence = await extractBrowserFeatures(media, roi, runtimeVariant, video.features, source,
      { ...options, decodeStrategy: "sequential", visualPreprocessing: "opencv-area-nearest-grid-v1" }, images);
    await ready;
    options.signal?.throwIfAborted();
    progress({ stage: "normalizing", completed: 0, total: sequence.rows, detail: "Combining motion, sound and image features" });
    if (sequence.columns !== 104) throw new Error("The neural audio/video feature signature changed.");
    const contextual = contextualizeFeatures(sequence.times, sequence.values, sequence.names);
    const rankedAv = new Float32Array(sequence.rows * 104);
    for (let row = 0; row < sequence.rows; row++) rankedAv.set(contextual.values.subarray(row * 520 + 208, row * 520 + 312), row * 104);
    const modelTimes = new Float64Array(sequence.times);
    progress({ stage: "inference", completed: 0, total: sequence.rows, detail: "Loading the rally classifier" });
    // The CPU evidence heads can reuse the same ranked context while the
    // neural worker runs its temporal head on a separate central-block copy.
    const [result, evidence] = await Promise.all([
      worker.request({ type: "temporal", times: modelTimes, rankedAv, embedding: embeddings, duration: window.end }, "temporal",
        [modelTimes.buffer, rankedAv.buffer, embeddings.times.buffer, embeddings.tokens.buffer, embeddings.quality.buffer]),
      scoreEvidenceFromFeatures(sequence, window, contextual),
    ]);
    options.signal?.throwIfAborted();
    const intervals = result.rallies.map((rally, index) => ({ ...rally, start: Math.max(window.start, rally.start),
      end: Math.min(window.end, rally.end), id: `N${String(index + 1).padStart(3, "0")}`, included: true, agreement: "neural" as const })).filter(rally => rally.end > rally.start);
    const rallyProbabilities = Float32Array.from(sequence.times, (_, i) => result.probabilities[i * 4]);
    const output: OnDeviceAnalysis = { ...evidence, modelId: bundle.id, intervals, rallyProbabilities,
      probabilityModelIds: { rally: bundle.id, serve: ALL_LABELS_V2_MODEL_ID, deadState: ALL_LABELS_V2_MODEL_ID },
      neuralScores: { modelId: bundle.id, heads: ["live", "serve", "end", "keep"],
        timestamps: new Float64Array(sequence.times), probabilities: result.probabilities } };
    rememberServingEmbeddings(output, result.embedding);
    const scan = await players?.remember(output.intervals);
    // With no rally candidates, the score stages will never consume the scan.
    // Keep it for manually added rallies too.
    if (!intervals.length && scan && scoring?.projectInstance) {
      await saveTracking(scoring.projectInstance, window, scan.people, new Map())
        .catch(error => console.warn("Could not retain player detections.", error));
    }
    progress({ stage: "complete", completed: duration, total: duration, detail: `${intervals.length} rallies ready - ${bundle.label}` });
    return output;
  } finally { players?.dispose(); worker.dispose(); }
}
