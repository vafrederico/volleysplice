import { rallyTrajectory } from "./joint-trajectory.ts";
import type { PlayerObservation } from "./player-switch-model.ts";
import type { AnalysisWindow } from "./analysis-window.ts";
import type { ReplayProfile } from "./replay-profile.ts";

export type Side = "near" | "far";
export type ReviewedRally = AnalysisWindow & {
  id: string;
  serves: { id?: string; time: number; side: Side; countsPrevious: boolean }[];
  replayed?: boolean;
};
export type MatchStart = { start: number; number: number; switches: number[]; sourceIndex?: number };
export type ReplayPlan = AnalysisWindow & { rallies: ReviewedRally[]; switches: number[]; matches?: MatchStart[] };
export type SourceClock = AnalysisWindow & { fps: number; first: number };
export type Action = "serve" | "pass" | "set" | "attack" | "block" | "freeball";
export const editableActions = ["set", "pass", "attack", "freeball", "none"] as const;
export type ActionEdit = typeof editableActions[number];
// The viewer's f and side boundaries share one clock. Here both use source seconds.
type Prediction = { f: number; p: string; a: Action; side: Side };
export type Contact = Prediction & { id: string; rally: string; predictionIndex: number | null; originalPlayer?: string };
export type ActionRow = { original: Contact; event: Contact; dismissed: boolean };
export type Box = Pick<PlayerObservation, "top" | "bottom" | "left" | "right"> & { p: string; side: Side };
export type Point = { x: number; y: number; filled?: boolean };
export type Group = ReviewedRally & {
  core: true;
  events: Contact[];
  first: number;
  ball: (Point | null)[];
};
export type Sides = [number, string[]][];
export type Roster = { players: string[]; sides: Sides; anchors: [number, string, number[]][]; ignored?: number[][] };
type Tracking = { players: string[]; sides: Sides; first: number; tracks: Float32Array };
export type MatchTracks = Tracking & AnalysisWindow & { number: number; inference?: Inference };
export type Replay = Tracking & { matches?: MatchTracks[]; groups: Group[] };
export type BoxVisibility = "always" | "play" | "contact";

// Pass attribution can request samples anywhere in the inference window,
// including outside the reviewed cores. Only decode missing triplets.
export function missingBallTicks(plan: AnalysisWindow, peaks: Map<number, Float32Array>) {
  const needed = new Set<number>();
  for (let k = Math.ceil(plan.start * 10) + 1; (k + 1) / 10 < plan.end; k++) {
    if (!peaks.has(k)) needed.add(k - 1).add(k).add(k + 1);
  }
  return [...needed].sort((a, b) => a - b);
}

function nearAt(sides: Sides, time: number) {
  for (let i = sides.length - 1; i > 0; i--) if (sides[i][0] <= time) return sides[i][1];
  return sides[0][1];
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;

// Read only the visible samples from the saved 10 Hz tracks. Between-rally
// boxes don't require expanding the whole recording into per-frame objects.
export function playersAt(game: Replay, time: number) {
  return game.matches?.find(m => m.start <= time && time < m.end)?.players ?? (game.matches ? [] : game.players);
}

export function boxesAt(game: Replay, time: number, visibility: BoxVisibility) {
  const match = game.matches?.find(m => m.start <= time && time < m.end);
  if (game.matches && !match) return [];
  const { players, sides, first, tracks } = match ?? game;
  const group = visibility !== "always" ? game.groups.find(g => time >= g.start && time < g.end) : undefined;
  if (visibility !== "always" && !group) return [];
  const tick = Math.round(time * 10), delta = time * 10 - tick;
  const next = tick + Math.sign(delta);
  const near = nearAt(sides, tick / 10);
  const nextNear = nearAt(sides, next / 10);
  const boxes: Box[] = [];
  players.forEach((p, index) => {
    const offset = ((tick - first) * players.length + index) * 5;
    if (!(tracks[offset + 4] > 0)) return;
    if (visibility === "contact" && !group?.events.some(e => e.p === p && Math.abs(e.f - time) <= .35)) return;
    const other = ((next - first) * players.length + index) * 5;
    const isNear = near.includes(p);
    const interpolate = delta !== 0 && tracks[other + 4] > 0 && nextNear.includes(p) === isNear;
    const coordinate = (i: number) => interpolate
      ? mix(tracks[offset + i], tracks[other + i], Math.abs(delta)) : tracks[offset + i];
    boxes.push({ p, side: isNear ? "near" : "far", left: coordinate(0), top: coordinate(1),
      right: coordinate(2), bottom: coordinate(3) });
  });
  return boxes;
}

function smoothBall(rows: (Float32Array | undefined)[]) {
  const ball: (Point | null)[] = rallyTrajectory(rows).map(p => p && { x: p.x, y: p.y });
  let last = -1;
  ball.forEach((b, i) => {
    if (!b) return;
    const a = ball[last];
    if (a && i - last <= 4 && Math.hypot(a.x - b.x, a.y - b.y) < 135 * (i - last)) {
      for (let j = last + 1; j < i; j++) {
        const t = (j - last) / (i - last);
        ball[j] = { x: mix(a.x, b.x, t), y: mix(a.y, b.y, t), filled: true };
      }
    }
    last = i;
  });
  return ball;
}

type Inference = { fps: number; count: number; roster: Roster; rosterSource?: "replay-poses"; profile: ReplayProfile; sources?: SourceClock[] };
export type ReplayData = Tracking & {
  inference?: Inference;
  matches?: MatchTracks[];
  events: Prediction[];
  peaks: Map<number, Float32Array>;
};

export function playerSide(sides: Sides, player: string, time: number): Side {
  return nearAt(sides, time).includes(player) ? "near" : "far";
}

export function modelData(roster: Roster, fps: number, start: number, peaks: Map<number, Float32Array>,
  result: { events: [number, string, Action][]; tracks: Float32Array }, match?: number): ReplayData {
  const id = (p: string) => match === undefined ? p : "M" + match + "-" + p;
  const players = roster.players.map(id);
  const sides: Sides = roster.sides.map(([frame, names]) => [start + frame / fps,
    [...names.map(id), names.includes(roster.players[0]) ? "?1" : "?2"]]);
  const events = result.events.map(([frame, p, a]) => {
    const f = start + frame / fps;
    return { f, p: id(p), a, side: playerSide(sides, id(p), f) };
  });
  return { players, sides, first: Math.round(start * 10), tracks: result.tracks, events, peaks };
}

/** Apply human review after inference. The same model stream can serve many edits. */
export function applyReview(plan: ReplayPlan, data: ReplayData): Replay {
  const { players, sides, first: origin, tracks, peaks } = data;
  const servers = new Set(data.events.filter(e => e.a === "serve"));
  const rallies = data.matches ? plan.rallies.flatMap(rally => data.matches!.flatMap(match => {
    const start = Math.max(rally.start, match.start), end = Math.min(rally.end, match.end);
    if (start >= end) return [];
    return [{ ...rally, start, end, serves: rally.serves.filter(s => s.time >= start && s.time < end) }];
  })) : plan.rallies;
  const groups = rallies.map((rally, i) => {
    const match = data.matches?.find(m => m.start <= rally.start && rally.start < m.end);
    const first = Math.ceil(rally.start * 10);
    const rows = Array.from({ length: Math.ceil(rally.end * 10) - first }, (_, i) => peaks.get(first + i));
    // Key corrections to the saved prediction stream or reviewed serve marker.
    // Trimming or removing a rally can change the displayed action indices.
    const events: Contact[] = [];
    data.events.forEach((e, index) => {
      if (e.a !== "serve" && e.f >= rally.start && e.f < rally.end)
        events.push({ ...e, id: "event:" + index, predictionIndex: index, rally: rally.id });
    });
    // Replay refines timestamps at source-frame precision. A serve can land
    // a few frames before the core. Use it only for actor attribution.
    const earliest = Math.max(match?.start ?? 0, rallies[i - 1]?.end ?? 0, rally.start - .3);
    for (const { id, time: f, side } of rally.serves) {
      const near = nearAt(sides, f);
      const team = near.includes((match ?? data).players[0]) === (side === "near") ? 1 : 2;
      const server = [...servers].filter(e => e.f >= earliest && e.f < rally.end && e.side === side
        && near.includes(e.p) === (side === "near") && Math.abs(e.f - f) <= 1.5)
        .sort((a,b) => Math.abs(a.f - f) - Math.abs(b.f - f))[0];
      if (server) servers.delete(server);
      events.push({ id: "serve:" + (id ?? f), predictionIndex: server ? data.events.indexOf(server) : null,
        f, side, p: server?.p ?? "?" + team, a: "serve", rally: rally.id });
    }
    events.sort((a, b) => a.f - b.f);
    const group: Group = { ...rally, core: true, first, ball: smoothBall(rows), events };
    return group;
  });
  return { groups, players, sides, first: origin, tracks, matches: data.matches };
}

export function withPlayerOverrides(game: Replay, players: Record<string, string>): Replay {
  function corrected(event: Contact): Contact {
    const p = players[event.id];
    if (!p || p === event.p || !playersAt(game, event.f).includes(p)) return event;
    const side = playerSide(game.sides, p, event.f);
    if (event.a === "serve" && event.side !== side) return event;
    return { ...event, originalPlayer: event.p, p, side };
  }
  return { ...game, groups: game.groups.map(group => ({ ...group, events: group.events.map(corrected) })) };
}

// Keep dismissed rows available for undo, outside the contact stream used
// by the timeline, overlays, set pairs and outcome calculations.
export function reviewActions(game: Replay, actions: Record<string, ActionEdit> = {}) {
  const rows = game.groups.map(group => group.events.map((original): ActionRow => {
    const edit = actions[original.id];
    const event = edit && edit !== "none" && editableActions.includes(edit) && edit !== original.a
      ? { ...original, a: edit } : original;
    return { original, event, dismissed: edit === "none" };
  }));
  const groups = game.groups.map((group, i) => ({ ...group,
    events: rows[i].filter(row => !row.dismissed).map(row => row.event) }));
  return { rows, game: { ...game, groups } };
}
