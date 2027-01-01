import { replayProfile } from "./replay-profile";
import type { ReplayReporter } from "./replay-progress";
import { openLocalMedia, type OpenedMedia } from "./media";
import type { AnalysisWindow } from "./analysis-window";
import { predict } from "./replay-inference";
import { modelData, type MatchTracks, type ReplayData, type ReplayPlan, type SourceClock } from "./replay";
import { readTracking, saveTracking } from "./tracking-cache";
import { holdScreenWakeLock } from "./wake-lock";

type TeamSize = number | Record<number, number>;

export async function replayFrameRange(media: OpenedMedia, window: AnalysisWindow) {
  const videoEnd = media.parts ? media.info.duration : await media.videoTrack.computeDuration();
  const end = Math.min(window.end, videoEnd);
  // Keep the model on the absolute 10 Hz grid used by serving-side analysis.
  const origin = Math.ceil(window.start * 10) / 10;
  const sources: SourceClock[] = [];
  for (const part of media.parts ?? []) {
    const from = Math.max(origin, part.start), to = Math.min(end, part.start + part.info.duration);
    if (from >= to) continue;
    const { averagePacketRate } = await part.videoTrack.computePacketStats(120);
    if (!(averagePacketRate > 0 && Number.isFinite(averagePacketRate))) throw Error("Missing video frame rate.");
    sources.push({ start: from - origin, end: to - origin, fps: averagePacketRate,
      first: part.start + await part.videoTrack.getFirstTimestamp() - origin });
  }
  // A shared model clock keeps tracking continuous across files. The worker
  // uses each source's own rate and phase to refine the time of every touch.
  const rate = media.parts ? Math.max(...sources.map(s => s.fps))
    : (await media.videoTrack.computePacketStats(120)).averagePacketRate;
  const fps = rate >= 45 ? 60 : 30;
  const count = Math.round((end - origin) * fps);
  if (!Number.isFinite(count) || count <= fps / 10) throw new Error("The selected game is too short for Replay.");
  return { origin, count, fps, ...(media.parts && { sources }) };
}

export async function trackMatches(media: OpenedMedia, plan: ReplayPlan, peaks: Map<number, Float32Array>,
  signal: AbortSignal, report: ReplayReporter, profile: ReturnType<typeof replayProfile>, sizes?: TeamSize) {
  const starts = plan.matches?.map(m => ({ ...m,
    start: m.sourceIndex === undefined ? m.start : media.parts?.[m.sourceIndex]?.start ?? m.start,
  })) ?? [{ start: plan.start, number: 1, switches: plan.switches }];
  const matches: MatchTracks[] = [];
  const combined: ReplayData = { first: Math.ceil(plan.start * 10), players: [], sides: [],
    tracks: new Float32Array(), peaks: new Map(), events: [], matches };
  for (const [i, match] of starts.entries()) {
    signal.throwIfAborted();
    const start = match.start, end = starts[i + 1]?.start ?? plan.end;
    const { origin, count, fps, sources } = await replayFrameRange(media, { start, end });
    const grid = { ...plan, start: origin, end: Math.min(end, origin + count / fps) };
    const switches = match.switches.map(time => Math.max(0, Math.round((time - origin) * fps)));
    const first = Math.round(origin * 10), n = Math.ceil(count / (fps / 10));
    // A cached ball peak uses three frames. Both neighbors must be inside
    // this match, even when the serving model already read across the cut.
    const local = new Map<number, Float32Array>();
    for (let k = first + 1; k < first + n - 1; k++) {
      const row = peaks.get(k);
      if (row) local.set(k, row);
    }
    const stats = plan.matches ? replayProfile() : profile;
    stats.reusedPeaks = local.size;
    const before = performance.now();
    const progress: ReplayReporter = plan.matches
      ? (stage, fraction, label) => report(stage, fraction, label, { index: i + 1, total: starts.length, duration: end - start })
      : report;
    const teamSize = typeof sizes === "number" ? sizes : sizes?.[match.number] || undefined;
    signal.throwIfAborted();
    const rallies = rosterRanges(plan.rallies, grid, fps);
    const result = await predict(media, grid, { count, fps, sources, switches, rallies, teamSize, sampleStart: start },
      local, signal, progress, stats);
    signal.throwIfAborted();
    const data = modelData(result.roster, fps, origin, local, result, plan.matches ? match.number : undefined);
    data.inference = { fps, count, sources, roster: result.roster, rosterSource: "replay-poses", profile: stats };
    if (!plan.matches) return data;
    // The first 10 Hz tick may fall just after a non-aligned file cut.
    data.sides[0][0] = start;
    stats.totalMs = performance.now() - before;
    profile.reusedPeaks += stats.reusedPeaks;
    matches.push({ start, end, number: match.number, players: data.players, sides: data.sides,
      first, tracks: data.tracks, inference: data.inference });
    combined.players.push(...data.players);
    combined.sides.push(...data.sides);
    combined.events.push(...data.events);
    for (const [k, row] of local) combined.peaks.set(k, row);
  }
  return combined;
}

export function rosterRanges(rallies: AnalysisWindow[], grid: AnalysisWindow, fps: number): [number, number][] {
  // A reviewed rally may straddle a match boundary. Use the same aligned
  // origin as the pose samples, including for a trimmed first recording.
  return rallies.filter(r => r.end > grid.start && r.start < grid.end)
    .map((r): [number, number] => [
      Math.round((Math.max(r.start, grid.start) - grid.start) * fps),
      Math.round((Math.min(r.end, grid.end) - grid.start) * fps),
    ]).sort((a, b) => a[0] - b[0]);
}

export async function processReplay(file: File, instance: string | undefined, plan: ReplayPlan,
  signal: AbortSignal, report: ReplayReporter, profile = replayProfile(), teamSize?: TeamSize) {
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
    // Match Insights reads the audio track before tracking, just like rally
    // analysis. Let the shared reader reuse file streams on macOS Chrome.
    const media = await openLocalMedia(file, { analyzeAudio: true, signal });
    profile.openMs = performance.now() - opening;
    try {
      report("prepare", 2 / 3);
      const data = await trackMatches(media, plan, peaks, signal, report, profile, teamSize);
      signal.throwIfAborted();
      report("save");
      const writing = performance.now();
      if (instance) await saveTracking(instance, window, [], data.peaks)
        .catch(error => console.warn("Tracking cache unavailable.", error));
      profile.cacheWriteMs = performance.now() - writing;
      return data;
    } finally { media.input.dispose(); }
  } finally { await release(); profile.totalMs = performance.now() - start; }
}
