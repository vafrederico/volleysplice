import { openLocalMedia } from "../src/lib/on-device/media.ts";
import { analyzeOpenedMedia } from "../src/lib/on-device/pipeline.ts";
import { DEFAULT_RALLY_MODEL, isRallyModelSelection } from "../src/lib/on-device/rally-model.ts";
import { inferScoreSpecialists } from "../src/lib/on-device/score-specialists.ts";

async function hash(value) {
  const bytes = ArrayBuffer.isView(value) ? value : new TextEncoder().encode(JSON.stringify(value));
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

window.runAnalysis = async ({ model = DEFAULT_RALLY_MODEL, start, end, sideSwitch }) => {
  if (!isRallyModelSelection(model)) throw new Error("Unknown WEB_BENCH_MODEL.");
  const file = document.querySelector("input").files[0];
  const media = await openLocalMedia(file);
  try {
    const duration = media.info.duration;
    if (!Number.isFinite(start) || start < 0 || start >= duration ||
        (end !== undefined && (!Number.isFinite(end) || end <= start))) {
      throw new Error("Invalid benchmark window. Check WEB_BENCH_START and WEB_BENCH_END.");
    }
    const analysisWindow = { start, end: Math.min(duration, end ?? duration) };
    const source = { name: "local-file", size: file.size, lastModified: file.lastModified };
    const roi = { x: 0, y: 0, width: 1, height: 1 };
    const { signal } = new AbortController();
    const stages = [];
    let profile, audio, featureCache, provider;
    const started = performance.now();
    const elapsed = () => Math.round(performance.now() - started);
    const progress = (update) => {
      // Motion and image callbacks interleave on the shared video pass.
      const stage = update.stage === "video" && update.detail.startsWith("Reading game") ? "images" : update.stage;
      const previous = stages.at(-1)?.[0];
      if (stage !== previous && !(stage === "video" && previous === "images")) stages.push([stage, elapsed()]);
      if (/GPU|CPU/.test(update.detail)) provider = update.detail.includes("GPU") ? "gpu" : "cpu";
      profile = update.performance ?? profile;
      audio = update.audioPerformance ?? audio;
      featureCache = update.featureCache ?? featureCache;
    };
    const analysis = await analyzeOpenedMedia(media, roi, "local-source", undefined, progress, source,
      { rallyModel: model, analysisWindow, scoreTracking: { switches: sideSwitch }, detailedProfiling: true, signal });
    const rallyMs = elapsed();
    const request = { analysis, onProgress: progress };
    const scores = await inferScoreSpecialists(media, roi,
      { servingSide: request, sideSwitch: sideSwitch ? request : undefined }, { signal, analysisWindow });
    const totalMs = elapsed();
    // Keep hashing and output serialization outside both timed regions.
    const hashes = {};
    for (const [key, value] of Object.entries({ ...analysis, ...scores })) hashes[key] = await hash(value);
    return {
      analysisWindow, model, provider, rows: analysis.times.length, rallies: analysis.intervals.length,
      scores: scores.servingSide.candidates.length, sideSwitches: scores.sideSwitch?.candidates.length,
      servingModel: scores.servingSide.modelId, switchModel: scores.sideSwitch?.modelId,
      servingDecisions: scores.servingSide.candidates.map(({ anchor, side, verdict, nearProbability }) =>
        ({ anchor, side, verdict, nearProbability })),
      rallyMs, specialistsMs: totalMs - rallyMs, totalMs, stages, profile, audio, featureCache, hashes,
    };
  } finally {
    media.input.dispose();
  }
};
