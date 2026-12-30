// Benchmark in an isolated browser profile. Supply absolute source seconds,
// with reviewed ranges (not padding) so every scenario observes identical footage.
import { openLocalMedia } from "../src/lib/on-device/media.ts";
import { analyzeOpenedMedia } from "../src/lib/on-device/pipeline.ts";
import { inferTracking } from "../src/lib/on-device/tracking-inference.ts";
import { applyReview } from "../src/lib/on-device/replay.ts";
import { processReplay } from "../src/lib/on-device/replay-processing.ts";
import { replayProfile } from "../src/lib/on-device/replay-profile.ts";
import { readTracking } from "../src/lib/on-device/tracking-cache.ts";
import { deleteProject, projectSource, putProject, readReplay, updateReplay } from "../src/lib/project-store.ts";

const now = () => performance.now();
const hash = async ({ tracks, ...game }) => {
  const trackHash = await crypto.subtle.digest("SHA-256", tracks);
  const input = JSON.stringify({ ...game, trackHash: Array.from(new Uint8Array(trackHash)) });
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(input)))).join(".");
};

export async function benchmarkReplay(file, ranges, { switches = false, scenario = "shared" } = {}) {
  const { signal } = new AbortController();
  const opened = await openLocalMedia(file);
  const window = { start: 0, end: opened.info.duration };
  if (!Array.isArray(ranges) || !ranges.length || ranges.some(([a,b],i) =>
    !Number.isFinite(a) || !Number.isFinite(b) || a < (ranges[i-1]?.[1] ?? 0) || b <= a || b > window.end)) {
    opened.input.dispose();
    throw new Error("Specify non-overlapping [start,end] pairs in source seconds.");
  }
  const roi = { x: 0, y: 0, width: 1, height: 1 };
  const plan = { ...window, switches: [], rallies: ranges.map(([start, end], i) => ({
    id: String(i), start, end, serves: [{ time: start, side: i % 2 ? "far" : "near", countsPrevious: i > 0 }],
  })) };
  const timestamp = new Date().toISOString();
  const project = await putProject({ id: crypto.randomUUID(), schemaVersion: 1, source: projectSource(file),
    info: opened.info, roi, analysisWindow: window, status: "queued", analysis: null, error: null,
    createdAt: timestamp, updatedAt: timestamp });
  const instance = project.instanceId;
  const result = { scenario, switches, duration: window.end, resolution: [opened.info.width, opened.info.height],
    decoder: opened.decoderAcceleration, detector: "wasm", rallies: ranges.length,
    kept: ranges.reduce((s, [a,b]) => s + b - a, 0) };
  try {
    if (scenario !== "cold") {
      const start = now();
      const analysis = await analyzeOpenedMedia(opened, roi, "local-source", undefined, update => {
        if (update.detail.includes(" - GPU")) result.provider = "webgpu";
        if (update.detail.includes(" - CPU")) result.provider = "wasm";
      }, undefined, { rallyModel: "high-recall", analysisWindow: window, scoreTracking: { switches: switches || scenario === "appearance" }, signal });
      result.mainMs = now() - start;
      // Hold the candidate set fixed, preserving the shared PlayerScan key.
      analysis.intervals.splice(0, analysis.intervals.length, ...plan.rallies.map(({ id, start, end }) =>
        ({ id, start, end, included: true, confidence: 1 })));
      const scoring = now();
      const scores = await inferTracking(opened, roi, { servingSide: { analysis },
        sideSwitch: switches ? { analysis } : undefined }, window, signal, instance);
      result.specialistMs = now() - scoring;
      if (!scores.servingSide) throw new Error("Tracking specialists did not run");
      const shared = await readTracking(instance, window);
      if (!shared?.peaks.size) throw new Error("Missing shared observations");
      if (scenario === "full") {
        const before = now();
        const precompute = replayProfile();
        await processReplay(file, instance, plan, signal, () => {}, precompute);
        result.precomputeMs = now() - before;
        result.precompute = precompute;
      }
    }
    const run = async () => {
      const profile = replayProfile();
      const data = await processReplay(file, instance, plan, signal, () => {}, profile);
      const grouping = now();
      const game = applyReview(plan, data);
      profile.trajectoryMs = now() - grouping;
      const saving = now();
      await updateReplay(instance, "result", () => data);
      profile.saveResultMs = now() - saving;
      profile.totalMs += profile.saveResultMs + profile.trajectoryMs;
      return { profile, hash: await hash(game) };
    };
    const first = await run();
    const repeat = await run();
    const restoring = now();
    const game = applyReview(plan, await readReplay(instance, "result"));
    result.restoreMs = now() - restoring;
    if (first.hash !== repeat.hash || first.hash !== await hash(game)) throw new Error("Cache replay mismatch");
    return { ...result, first: first.profile, repeat: repeat.profile, hash: first.hash };
  } finally {
    opened.input.dispose();
    await deleteProject(project.id, instance);
  }
}
