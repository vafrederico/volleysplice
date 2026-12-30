import { replayProfile } from "./replay-profile";
import type { ReplayReporter } from "./replay-progress";
import { openLocalMedia } from "./media";
import { predict } from "./replay-inference";
import { modelData, type ReplayPlan } from "./replay";
import { readTracking, saveTracking } from "./tracking-cache";
import { holdScreenWakeLock } from "./wake-lock";

export async function processReplay(file: File, instance: string | undefined, plan: ReplayPlan,
  signal: AbortSignal, report: ReplayReporter, profile = replayProfile(), teamSize?: number) {
  const start = performance.now();
  const release = await holdScreenWakeLock(() => {});
  const window = { start: plan.start, end: plan.end };
  try {
    const reading = performance.now();
    const cached = instance ? await readTracking(instance, window).catch(() => undefined) : undefined;
    profile.cacheReadMs = performance.now() - reading;
    const peaks = cached?.peaks ?? new Map<number, Float32Array>();
    report("prepare", 1 / 3);
    const opening = performance.now();
    const media = await openLocalMedia(file, { analyzeAudio: false, signal });
    profile.openMs = performance.now() - opening;
    try {
      report("prepare", 2 / 3);
      const stats = await media.videoTrack.computePacketStats(120);
      const fps = stats.averagePacketRate >= 45 ? 60 : 30;
      // Keep the model on the absolute 10 Hz grid used by serving-side analysis.
      const origin = Math.ceil(plan.start * 10) / 10;
      const count = Math.round((plan.end - origin) * fps);
      const grid = { ...plan, start: origin, end: origin + count / fps };
      if (count <= fps / 10) throw new Error("The selected game is too short for Replay.");
      profile.reusedPeaks = peaks.size;
      signal.throwIfAborted();
      // Only reviewed switch times enter the roster. Never pass player IDs
      // or appearance vectors from the serving-side detector into Replay.
      const switches = plan.switches.map(time => Math.max(0, Math.round((time - origin) * fps)));
      const result = await predict(media, grid, { count, fps, switches, teamSize }, peaks, signal, report, profile);
      const { roster } = result;
      signal.throwIfAborted();
      report("save");
      const writing = performance.now();
      if (instance) await saveTracking(instance, window, [], peaks)
        .catch(error => console.warn("Tracking cache unavailable.", error));
      profile.cacheWriteMs = performance.now() - writing;
      const data = modelData(roster, fps, origin, peaks, result);
      data.inference = { fps, count, roster, rosterSource: "replay-poses", profile };
      return data;
    } finally { media.input.dispose(); }
  } finally { await release(); profile.totalMs = performance.now() - start; }
}
