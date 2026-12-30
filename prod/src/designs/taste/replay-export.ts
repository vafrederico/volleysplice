import { passStats, percentage, serveStats } from "../../../../analysis/contact_viewer/court.mjs";
import type { ReplayData, ReplayPlan } from "@/lib/on-device/replay";
import type { PlayerObservation } from "@/lib/on-device/player-switch-model";
import { trackingVersion } from "@/lib/on-device/tracking-cache";
import type { Names, Summary } from "./replay-model";

type Comparison = {
  data: ReplayData;
  game: Summary;
  plan: ReplayPlan;
  names: Names;
  requestedTeamSize: number;
  people?: PlayerObservation[];
};

function statistics(game: Summary, player: string | null) {
  const events = game.statEvents.filter(e => player === null || e.p === player);
  const attacks = events.filter(e => e.a === "attack");
  const kills = attacks.filter(e => game.kills.get(e) === "point").length;
  const errors = attacks.filter(e => game.kills.get(e) === "error").length;
  const serves = events.filter(e => e.a === "serve");
  const serving = serveStats(serves, game.serving);
  const passes = events.filter(e => e.a === "pass");
  const passing = passStats(passes, game.passing);
  const sets = game.statSets.filter(({ event }) => player === null || event.p === player);
  return {
    sets: sets.length,
    setsTo: Object.fromEntries(game.players.map(p => [p, sets.filter(pair => pair.attack?.p === p).length])),
    attacking: { attempts: attacks.length, kills, errors, killRate: percentage(kills, attacks.length),
      errorRate: percentage(errors, attacks.length) },
    serving: { attempts: serves.length, noTouch: serving.noTouch.length, touched: serving.touched.length,
      errors: serving.error.length, freeBall: serving.freeBall.length, effectiveness: serving.effectiveness },
    passing: { attempts: passes.length, dig: passing.dig.length, digError: passing.digError.length,
      receive: passing.receive.length, receiveError: passing.receiveError.length, digRate: passing.digRate,
      digErrorRate: passing.digErrorRate, receiveRate: passing.receiveRate, receiveErrorRate: passing.receiveErrorRate },
  };
}

// Keep the full-precision tracks and appearance vectors in bounded batches.
// A long recording can exceed the browser's maximum string length as one JSON string.
function* rows(length: number, at: (i: number) => unknown) {
  yield "[";
  for (let start = 0; start < length; start += 128) {
    const block = Array.from({ length: Math.min(128, length - start) }, (_, i) => JSON.stringify(at(start + i)));
    yield (start ? "," : "") + block.join(",");
  }
  yield "]";
}

function* comparisonJson({ data, game, plan, names, requestedTeamSize, people }: Comparison) {
  const { players, first, tracks, peaks, inference } = data;
  const origin = first / 10;
  const ids = [...new Set([...players, ...game.statEvents.map(e => e.p)])];
  // Allowlist fields so the project key, filenames and review IDs never leave the editor.
  const header = {
    format: "volleysplice-deep-analysis", version: 1, model: "replay-v1", trackingVersion,
    window: { start: plan.start, end: plan.end, switches: plan.switches },
    grid: { width: 960, height: 540, ticksPerSecond: 10, firstTick: first, originSeconds: origin,
      boxColumns: ["left", "top", "right", "bottom", "confidence"], peakColumns: ["x", "y", "confidence"] },
    players, names: Object.fromEntries(players.map(p => [p, names[p] ?? ""])),
    requestedTeamSize: requestedTeamSize || null, nearSideByTime: data.sides,
    inference: inference ?? null,
    matches: data.matches?.map(({ number, start, end, players, inference }) => ({ number, start, end, players, inference })),
    rawActions: data.events.map(({ f, p, a, side }) => ({
      time: f, frame: inference ? Math.round((f - origin) * inference.fps) : null, actor: p, action: a, side,
    })),
    statistics: { total: statistics(game, null), byPlayer: Object.fromEntries(ids.map(p => [p, statistics(game, p)])) },
  };
  yield JSON.stringify(header).slice(0, -1);
  yield ',"rallies":';
  yield* rows(game.groups.length, i => {
    const g = game.groups[i];
    return {
      start: g.start, end: g.end, replayed: !!g.replayed,
      serves: g.serves.map(({ time, side, countsPrevious }) => ({ time, side, countsPrevious })),
      firstTick: g.first, ball: g.ball,
      actions: g.events.map((e, j) => ({
        time: e.f, actor: e.p, originalActor: e.originalPlayer ?? e.p, action: e.a, side: e.side,
        rawActionIndex: e.predictionIndex, includedInStats: !g.replayed,
        outcome: game.kills.get(e) ?? game.serving.get(e) ?? game.passing.get(e) ?? null,
        attackIndex: e.a === "set" && g.events[j + 1]?.a === "attack" ? j + 1 : null,
      })),
    };
  });
  yield ',"tracks":';
  const blocks = data.matches ?? [{ first, players, tracks }];
  const last = blocks[blocks.length - 1];
  yield* rows(last.first + last.tracks.length / (last.players.length * 5) - first, i => {
    const tick = first + i;
    const block = blocks.find(b => b.first <= tick && tick < b.first + b.tracks.length / (b.players.length * 5));
    return { tick, boxes: players.map(p => {
      const j = block?.players.indexOf(p) ?? -1;
      if (!block || j < 0) return [0, 0, 0, 0, 0];
      const start = ((tick - block.first) * block.players.length + j) * 5;
      return Array.from(block.tracks.subarray(start, start + 5));
    }) };
  });
  yield ',"ballPeaks":';
  const ticks = [...peaks.keys()].sort((a, b) => a - b);
  yield* rows(ticks.length, i => ({ tick: ticks[i], values: Array.from(peaks.get(ticks[i])!) }));
  yield ',"playerObservations2Hz":';
  if (people) yield* rows(people.length, i => {
    const { time, left, top, right, bottom, confidence, descriptor } = people[i];
    return { time, left, top, right, bottom, confidence, descriptor: Array.from(descriptor) };
  });
  else yield "null";
  yield "}";
}

export async function comparisonFile(input: Comparison) {
  const parts = comparisonJson(input);
  const bytes = new ReadableStream<string>({
    pull(controller) {
      const part = parts.next();
      if (part.done) controller.close();
      else controller.enqueue(part.value);
    },
  }).pipeThrough(new TextEncoderStream());
  const gzip = typeof CompressionStream !== "undefined";
  const file = await new Response(gzip ? bytes.pipeThrough(new CompressionStream("gzip")) : bytes).blob();
  return new File([file], "match-insights.json" + (gzip ? ".gz" : ""),
    { type: gzip ? "application/gzip" : "application/json" });
}
