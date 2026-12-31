import { deriveScoreAt, orderedServeMarkers } from "@/lib/score-tracking";
import { scoreContext } from "@/lib/score-changes";
import type { Prototype } from "./index";
import type { MatchStart, ReplayPlan, Replay, Contact } from "@/lib/on-device/replay";
import { attackOutcomes, passOutcomes, percentage, serveOutcomes } from "../../../../analysis/contact_viewer/court.mjs";

type Review = Pick<Prototype, "reviewQueue" | "provenance" | "gameStart" | "gameEnd" | "activeScoreTracking" | "recordings">;

export function hasPendingReview(state: Review) {
  return state.reviewQueue.items.length > 0 || state.activeScoreTracking.serveMarkers.some(m => m.side === "review");
}

export function reviewedPlan(state: Review): ReplayPlan | null {
  if (hasPendingReview(state)) return null;
  const score = state.activeScoreTracking;
  const markers = orderedServeMarkers(score);

  // Project set/match boundaries can reset the initial near team. Collapse
  // those and explicit switches into the same timeline used for player IDs.
  const boundaries = new Set([...score.sideSwitchMarkers, ...(score.scoreChanges ?? [])].map(c => c.timestamp));
  const switches: number[] = [];
  let near = 1;
  for (const time of [...boundaries].sort((a,b) => a-b)) {
    const next = scoreContext(score, time).nearTeam;
    if (near !== next) switches.push(time);
    near = next;
  }
  const rallies = state.provenance.flatMap(segment => {
    if (segment.kind !== "inferred-core" && segment.kind !== "manual") return [];
    const id = segment.cutIds[0];
    const clip = state.reviewQueue.ordered.find(c => c.id === id);
    if (!clip) return [];
    const start = Math.max(segment.start, clip.start);
    const end = Math.min(segment.end, clip.end);
    if (end <= start) return [];
    return [{ id, start, end }];
  }).sort((a,b) => a.start - b.start);
  if (!rallies.length) return null;
  const owner = (m: typeof markers[number]) => rallies.findIndex(r =>
    (!m.rallyId || r.id === m.rallyId) && r.start <= m.timestamp && m.timestamp < r.end);
  const kept = markers.filter(m => owner(m) >= 0);
  const tracking = { ...score, serveMarkers: kept };
  const reviewed: ReplayPlan["rallies"] = rallies.map(r => ({ ...r, serves: [] }));
  for (const marker of kept) {
    if (marker.side === "review") continue;
    const i = owner(marker);
    const point = deriveScoreAt(tracking, marker.timestamp).points.find(p => p.serveMarkerId === marker.id);
    const previous = reviewed[i - 1];
    const countsPrevious = !!previous && previous.serves.length === 1 && point?.status === "counted";
    if (previous && marker.ignorePreviousPoint && !reviewed[i].serves.length) previous.replayed = true;
    reviewed[i].serves.push({ id: marker.id, time: marker.timestamp, side: marker.side, countsPrevious });
  }
  const start = state.gameStart, end = state.gameEnd;
  // Recording markers are attached to the first rally for scoring. Start
  // the new identity gallery at the actual cut, including pre-serve footage.
  const sections = new Map<string, { start: number; sourceIndex: number }>();
  let elapsedMs = 0;
  for (const [i, file] of (state.recordings ?? []).entries()) {
    if (file.startMode) sections.set("recording-" + elapsedMs, { start: elapsedMs / 1000, sourceIndex: i });
    elapsedMs += file.durationMs;
  }
  const matches: MatchStart[] = [{ start, number: scoreContext(score, start).matchNumber, switches: [] }];
  for (const change of [...(score.scoreChanges ?? [])].sort((a,b) => a.timestamp - b.timestamp)) {
    if (change.kind !== "match" || change.timestamp <= start || change.timestamp >= end) continue;
    const section = sections.get(change.id);
    const time = section?.start ?? change.timestamp;
    if (time <= matches.at(-1)!.start) continue;
    const { matchNumber, nearTeam } = scoreContext(score, change.timestamp);
    matches.push({ start: time, number: matchNumber, sourceIndex: section?.sourceIndex,
      switches: nearTeam === 2 ? [time] : [] });
  }
  if (matches.length > 1) {
    for (const time of switches) {
      if (time >= end || (time > start && score.scoreChanges?.some(c => c.kind === "match" && c.timestamp === time))) continue;
      const match = matches.filter(m => m.start <= time).at(-1) ?? matches[0];
      match.switches.push(time);
    }
  }
  return { start, end, rallies: reviewed, switches, matches: matches.length > 1 ? matches : undefined };
}

export function summarize(game: Replay) {
  const events = game.groups.flatMap(g => g.events);
  const sets = game.groups.flatMap(group => group.events.flatMap((event, i) => {
    if (event.a !== "set") return [];
    const next = group.events[i + 1];
    return [{ group, event, attack: next?.a === "attack" ? next : undefined }];
  }));
  // Only a counted project point links two rallies for Replay's outcome rules.
  // Keep replayed actions available for video navigation, outside stat totals.
  const statEvents = game.groups.flatMap(g => g.replayed ? [] : g.events);
  const statSets = sets.filter(pair => !pair.group.replayed);
  const groups = game.groups.flatMap((g, i) => g.serves.length === 1 && g.serves[0].countsPrevious
    && !game.matches?.some(m => m.start > game.groups[i - 1]?.start && m.start <= g.start)
    ? [g] : [{ core: true, events: [] as Contact[] }, g]);
  const { sides } = game;
  return { ...game, events, sets, statEvents, statSets, kills: attackOutcomes(groups, sides),
    serving: serveOutcomes(groups, sides), passing: passOutcomes(groups, sides) };
}

export type Summary = ReturnType<typeof summarize>;

export function attackStats(events: Contact[], outcomes: Summary["kills"]) {
  const attacks = events.filter(e => e.a === "attack");
  const kills = attacks.filter(e => outcomes.get(e) === "point");
  const errors = attacks.filter(e => outcomes.get(e) === "error");
  return {
    attacks, kills, errors,
    killRate: percentage(kills.length, attacks.length),
    errorRate: percentage(errors.length, attacks.length),
    hitRate: percentage(kills.length - errors.length, attacks.length),
  };
}

export type StatsScope = {
  id: string; label: string; start: number; end: number;
  matchNumber?: number; matchId?: string; setNumber?: number;
};

// Use the same numbering as the scoreboard, including matches that start
// with sets already won. Corrections and court switches don't start a set.
export function statisticsScopes(score: Review["activeScoreTracking"], start: number, end: number) {
  const boundaries = (score.scoreChanges ?? [])
    .filter(c => c.kind !== "correction" && c.timestamp > start && c.timestamp < end)
    .map(c => c.timestamp).sort((a,b) => a - b);
  if (!boundaries.length) return [];
  const matches = new Map<number, StatsScope[]>();
  for (const [i, time] of [start, ...boundaries].entries()) {
    const { matchNumber, match, set, sides } = scoreContext(score, time);
    const sets = matches.get(matchNumber) ?? [];
    sets.push({ id: "set:" + (sides?.id ?? ""), label: "Set " + set, start: time, end: boundaries[i] ?? end,
      matchNumber, matchId: match.id, setNumber: set });
    matches.set(matchNumber, sets);
  }
  const scopes: StatsScope[] = [{ id: "all", label: matches.size > 1 ? "All matches" : "All sets", start, end }];
  for (const [number, sets] of matches) {
    if (matches.size === 1) scopes.push(...sets);
    else {
      const match = "Match " + number;
      scopes.push({ id: "match:" + sets[0].id, label: sets.length > 1 ? match + " · All sets" : match,
        start: sets[0].start, end: sets[sets.length - 1].end, matchNumber: number, matchId: sets[0].matchId });
      if (sets.length > 1) scopes.push(...sets.map(s => ({ ...s, label: match + " · " + s.label })));
    }
  }
  return scopes;
}

export function scopedStatistics(game: Summary, scope?: StatsScope) {
  if (!scope || scope.id === "all") return game;
  // Keep each rally intact and never use the next set's serve as evidence.
  const groups = game.groups.filter(g => g.start >= scope.start && g.start < scope.end);
  const players = game.matches?.filter(m => m.number === scope.matchNumber).flatMap(m => m.players)
    ?? game.players;
  return summarize({ ...game, players, groups });
}

export const actionLabel = { serve: "Serve", pass: "Pass", set: "Set", attack: "Attack", block: "Block", freeball: "Free ball" };
export function clock(time: number) {
  const ticks = Math.round(time * 10);
  return Math.floor(ticks / 600) + ":" + ((ticks % 600) / 10).toFixed(1).padStart(4, "0");
}
export type Names = Record<string, string>;
export function playerName(names: Names, id: string) {
  return id.startsWith("?") ? "Unknown" : names[id]?.trim() || id;
}
