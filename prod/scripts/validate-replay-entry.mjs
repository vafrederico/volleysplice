import { jointBallTicks, rallyTrajectory } from "../src/lib/on-device/joint-trajectory.ts";
import { openLocalMedia } from "../src/lib/on-device/media.ts";
import { predict } from "../src/lib/on-device/replay-inference.ts";
import { replayFrameRange } from "../src/lib/on-device/replay-processing.ts";
import { replayProfile } from "../src/lib/on-device/replay-profile.ts";
import { ballEvidence } from "../src/lib/on-device/tracking-samples.ts";

export async function benchmarkReplay(file, config, report = () => {}) {
  const profile = replayProfile();
  const signal = new AbortController().signal;
  const start = performance.now();
  const media = await openLocalMedia(file, { analyzeAudio: false, signal });
  try {
    if (config.verifyFeatures && !config.fps) {
      const end = Math.min(media.info.duration, config.end ?? Infinity);
      const { fps, count, origin } = await replayFrameRange(media, { start: config.start ?? 0, end });
      config = { ...config, fps, count, start: origin, switches: [] };
    }
    const from = config.start ?? 0;
    const plan = { start: from, end: from + config.count / config.fps };
    const first = Math.round(from * 10);
    const ticks = Array.from({length: Math.ceil(config.count * 10 / config.fps)}, (_, i) => first + i);
    const prefill = performance.now();
    const peaks = config.serial
      ? await ballEvidence(media, ticks, plan, (i, n) => report("ball", i / n), signal, undefined, profile.ball)
      : config.serveStarts ? await ballEvidence(media, jointBallTicks(config.serveStarts, from, plan.end), plan,
          (i, n) => report("prefill", i / n), signal) : new Map();
    const prefillMs = config.serveStarts && !config.serial ? performance.now() - prefill : 0;
    if (prefillMs) profile.reusedPeaks = peaks.size;
    if (config.serial) profile.ball.wallMs = performance.now() - start;
    const { events, tracks, roster, hashes } = await predict(media, plan, config, peaks, signal, report, profile);
    profile.totalMs = performance.now() - start - prefillMs;
    const hash = async data => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
      byte => byte.toString(16).padStart(2, "0")).join("");
    const ball = new Float32Array(ticks.length * 36);
    for (const [index, row] of peaks) ball.set(row, (index - first) * 36);
    let comparison;
    if (config.compareBall) {
      const old = await ballEvidence(media, ticks, plan, (i,n) => report("verify ball", i/n), signal);
      const path = map => rallyTrajectory(ticks.map(t => map.get(t)));
      const a = path(old), b = path(peaks);
      let changed = 0, maxError = 0;
      for (const [i,row] of old) {
        const now = peaks.get(i);
        for (let j = 0; j < 36; j += 3) {
          if (row[j] !== now[j] || row[j+1] !== now[j+1]) changed++;
          else maxError = Math.max(maxError, Math.abs(row[j+2]-now[j+2]));
        }
      }
      comparison = { changed, maxError, changedPath: a.filter((p,i) => p?.x !== b[i]?.x || p?.y !== b[i]?.y).length };
    }
    if (config.verifyFeatures) {
      const jsonHash = data => hash(new TextEncoder().encode(JSON.stringify(data)));
      const outputs = { features: hashes, tracks: await hash(tracks), peaks: await hash(ball),
        roster: await jsonHash(roster), actions: await jsonHash(events) };
      return { profile, duration: plan.end - from, actions: events.length, players: roster.players.length, outputs };
    }
    const identity = config.roster ? undefined : { players: roster.players, boxes: Array.from(tracks) };
    return { events, profile, comparison, identity, tracks: await hash(tracks), peaks: await hash(ball) };
  } finally { media.input.dispose(); }
}
