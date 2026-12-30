import { deriveScoreAt, orderedServeMarkers } from "@/lib/score-tracking";
import { scoreContext } from "@/lib/score-changes";
import type { Prototype } from "./index";
import type { ReplayPlan, Replay, Contact } from "@/lib/on-device/replay";
import { attackOutcomes, passOutcomes, serveOutcomes } from "../../../../analysis/contact_viewer/court.mjs";

type Review = Pick<Prototype, "reviewQueue" | "provenance" | "gameStart" | "gameEnd" | "activeScoreTracking">;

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
  return { start: state.gameStart, end: state.gameEnd, rallies: reviewed, switches };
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
  const groups = game.groups.flatMap(g => g.serves.length === 1 && g.serves[0].countsPrevious
    ? [g] : [{ core: true, events: [] as Contact[] }, g]);
  const { sides } = game;
  return { ...game, events, sets, statEvents, statSets, kills: attackOutcomes(groups, sides),
    serving: serveOutcomes(groups, sides), passing: passOutcomes(groups, sides) };
}

export type Summary = ReturnType<typeof summarize>;
export const actionLabel = { serve: "Serve", pass: "Pass", set: "Set", attack: "Attack", block: "Block", freeball: "Free ball" };
export function clock(time: number) {
  const ticks = Math.round(time * 10);
  return Math.floor(ticks / 600) + ":" + ((ticks % 600) / 10).toFixed(1).padStart(4, "0");
}
export type Names = Record<string, string>;
export function playerName(names: Names, id: string) {
  return id.startsWith("?") ? "Unknown" : names[id]?.trim() || id;
}
