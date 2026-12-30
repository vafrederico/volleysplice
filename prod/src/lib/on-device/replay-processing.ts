import { replayProfile } from "./replay-profile";
import { reportFraction, type ReplayReporter } from "./replay-progress";
import { openLocalMedia } from "./media";
import { predict } from "./replay-inference";
import { automaticRoster, modelData, type ReplayPlan } from "./replay";
import { readTracking, saveTracking } from "./tracking-cache";
import { completeAppearance, playerEvidence } from "./tracking-samples";
import { holdScreenWakeLock } from "./wake-lock";

export async function processReplay(file: File, instance: string | undefined, plan: ReplayPlan,
  signal: AbortSignal, report: ReplayReporter, profile = replayProfile(), teamSize?: number) {
  const start = performance.now();
  const release = await holdScreenWakeLock(() => {});
  const window = { start: plan.start, end: plan.end };
  const locating = reportFraction(fraction => report("players", fraction));
  const progress = (done: number, total: number) => locating(done / total);
  try {
    const reading = performance.now();
    const cached = instance ? await readTracking(instance, window).catch(() => undefined) : undefined;
    profile.cacheReadMs = performance.now() - reading;
    profile.reusedBoxes = cached?.people.length ?? 0;
    let people = cached?.people;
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
      if (!people?.length || people.some(p => !p.descriptor.length)) {
        const finding = performance.now();
        if (!people?.length) {
          report("players");
          people = (await playerEvidence(media, plan.rallies, window, true, progress, signal, profile.player))?.people;
        } else {
          report("players", 0, "Comparing players");
          await completeAppearance(media, people, window, progress, signal, profile.player);
        }
        profile.player.wallMs = performance.now() - finding;
        if (!people?.length) throw new Error("No players detected. Check that the full court is visible.");
      } else report("players", "cached");
      signal.throwIfAborted();
      report("teams");
      const tracking = performance.now();
      const roster = automaticRoster(people, grid, fps, teamSize);
      profile.trackingMs = performance.now() - tracking;
      const result = await predict(media, grid, { roster, count, fps }, peaks, signal, report, profile);
      signal.throwIfAborted();
      report("save");
      const writing = performance.now();
      if (instance) await saveTracking(instance, window, people, peaks)
        .catch(error => console.warn("Tracking cache unavailable.", error));
      profile.cacheWriteMs = performance.now() - writing;
      const data = modelData(roster, fps, origin, peaks, result);
      data.inference = { fps, count, roster, profile };
      return data;
    } finally { media.input.dispose(); }
  } finally { await release(); profile.totalMs = performance.now() - start; }
}
