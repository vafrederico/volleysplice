import { rallyTrajectory } from "./joint-trajectory.ts";
import type { PlayerObservation } from "./player-switch-model.ts";
import type { AnalysisWindow } from "./analysis-window.ts";

export type Side = "near" | "far";
export type ReviewedRally = AnalysisWindow & {
  id: string;
  serves: { time: number; side: Side; countsPrevious: boolean }[];
  replayed?: boolean;
};
export type ReplayPlan = AnalysisWindow & { rallies: ReviewedRally[]; switches: number[] };
export type Action = "serve" | "pass" | "set" | "attack" | "block" | "freeball";
// The viewer's f and side boundaries share one clock. Here both use source seconds.
export type Contact = { f: number; p: string; a: Action; side: Side; rally: string };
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
export type Replay = { groups: Group[]; players: string[]; sides: Sides; frames: Map<number, Box[]> };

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

const center = (b: PlayerObservation) => (b.left + b.right) / 2;
const depth = (b: PlayerObservation) => b.bottom - .36 * b.top;
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

function appearanceDistance(a: Float32Array, b: Float32Array) {
  let distance = 0;
  for (let i = 0; i < a.length; i++) distance += (a[i] - b[i]) ** 2;
  return distance;
}

// Choose a sparse set of clear reference frames. The decoder treats an
// anchor as a hard identity constraint, so avoid pinning crossed players.
function quality(frame: PlayerObservation[], size: number) {
  let score = frame.length * 2;
  for (const [i, a] of frame.entries()) {
    score += a.confidence / (2 * size);
    for (const b of frame.slice(0, i)) {
      const w = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
      const h = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
      const area = (b: PlayerObservation) => (b.right - b.left) * (b.bottom - b.top);
      score -= w * h / Math.min(area(a), area(b));
    }
  }
  return score;
}

export function automaticRoster(people: PlayerObservation[], plan: ReplayPlan, fps: number, requested?: number): Roster {
  const { switches, start, end } = plan;
  const count = Math.round((end - start) * fps);
  const samples = new Map<number, PlayerObservation[]>();
  for (const person of people) {
    if (person.time < start || person.time >= end) continue;
    const tick = Math.round(person.time * 2);
    if (!samples.has(tick)) samples.set(tick, []);
    samples.get(tick)!.push(person);
  }
  if (!samples.size) throw new Error("No players detected in this window.");
  function typicalCount(confidence: number) {
    const counts = [...samples.values()].map(frame => frame.filter(p => p.confidence >= confidence).length);
    counts.sort((a,b) => a-b);
    return counts[Math.floor(counts.length * .8)];
  }
  // The detector deliberately admits low-confidence, partially occluded people.
  // Require stronger evidence before adding a third pose view for sixes.
  const typical = typicalCount(0);
  const sixes = typical >= 12 || (typical >= 10 && typicalCount(.75) >= 9);
  const size = requested ?? (sixes ? 6 : Math.min(4, Math.max(2, Math.round(typical / 2))));
  const roster = (offset: number) => Array.from({ length: size }, (_, i) => String.fromCharCode(65 + offset + i));
  const teams = [roster(0), roster(size)];
  const sides: Sides = [[0, teams[0]]];
  switches.forEach((time, i) => sides.push([time, teams[(i + 1) % 2]]));
  const players = teams.flat();
  const anchors: Roster["anchors"] = [];
  const gallery = new Map<string, PlayerObservation[]>();
  const bins = new Map<string, { frame: PlayerObservation[]; score: number }>();
  for (const [tick, detections] of samples) {
    const frame = detections.slice(0, size * 2);
    const score = quality(frame, size);
    const bin = sides.filter(([time]) => time <= tick / 2).length + "/" + Math.floor((tick / 2 - start) / 60);
    if (score > (bins.get(bin)?.score ?? -Infinity)) bins.set(bin, { frame, score });
  }
  const depths = people.map(depth).sort((a,b) => a-b);
  const split = (depths[Math.floor(depths.length * .3)] + depths[Math.floor(depths.length * .7)]) / 2;
  for (const { frame } of [...bins.values()].sort((a,b) => b.score - a.score)) {
    const time = frame[0].time;
    const sorted = frame.sort((a,b) => depth(b) - depth(a));
    const n = Math.max(sorted.length - size, Math.min(size, sorted.filter(p => depth(p) >= split).length));
    for (const [side, detections] of [sorted.slice(0, n), sorted.slice(n)].entries()) {
      const near = nearAt(sides, time);
      const team = teams[Number((side === 0) !== near.includes("A"))];
      const costs = detections.sort((a,b) => center(a) - center(b)).flatMap((box, index) => team.map((p, slot) => {
        const refs = gallery.get(p);
        const cost = refs ? Math.min(...refs.map(ref => appearanceDistance(ref.descriptor, box.descriptor)))
          : 2 + Math.abs(index - slot) * .02;
        return { box, p, cost };
      })).sort((a,b) => a.cost - b.cost);
      const used = new Set<PlayerObservation>(), assigned = new Set<string>();
      for (const { box, p } of costs) {
        if (used.has(box) || assigned.has(p)) continue;
        used.add(box);
        assigned.add(p);
        if (!gallery.has(p)) gallery.set(p, []);
        gallery.get(p)!.push(box);
        anchors.push([Math.min(count - 1, Math.round((time - start) * fps)), p,
          [box.left, box.top, box.right, box.bottom]]);
      }
    }
  }
  const changes = new Map<number, string[]>();
  for (const [time, names] of sides) {
    const frame = Math.max(0, Math.round((time - start) * fps));
    if (frame < count) changes.set(frame, names.filter(name => players.includes(name)));
  }
  return { players, anchors, sides: [...changes] };
}

export function boxesAt(frames: Map<number, Box[]>, time: number) {
  const tick = Math.round(time * 10), offset = time * 10 - tick;
  const next = frames.get(tick + Math.sign(offset));
  return (frames.get(tick) ?? []).map(box => {
    const other = next?.find(b => b.p === box.p && b.side === box.side);
    if (!other) return box;
    const t = Math.abs(offset);
    return { ...box, left: mix(box.left, other.left, t), right: mix(box.right, other.right, t),
      top: mix(box.top, other.top, t), bottom: mix(box.bottom, other.bottom, t) };
  });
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

export type ReplayData = {
  players: string[];
  sides: Sides;
  first: number;
  tracks: Float32Array;
  events: Omit<Contact, "rally">[];
  peaks: Map<number, Float32Array>;
};

export function modelData(roster: Roster, fps: number, start: number, peaks: Map<number, Float32Array>,
  result: { events: [number, string, Action][]; tracks: Float32Array }): ReplayData {
  const { players } = roster;
  const sides: Sides = roster.sides.map(([frame, names]) => [start + frame / fps,
    [...names, names.includes(players[0]) ? "?1" : "?2"]]);
  const events = result.events.map(([frame, p, a]) => {
    const f = start + frame / fps;
    const side: Side = nearAt(sides, f).includes(p) ? "near" : "far";
    return { f, p, a, side };
  });
  return { players, sides, first: Math.round(start * 10), tracks: result.tracks, events, peaks };
}

/** Apply human review after inference. The same model stream can serve many edits. */
export function applyReview(plan: ReplayPlan, data: ReplayData): Replay {
  const { players, sides, first: origin, tracks, peaks } = data;
  const frames = new Map<number, Box[]>();
  const servers = new Set(data.events.filter(e => e.a === "serve"));
  const groups = plan.rallies.map((rally, i) => {
    const first = Math.ceil(rally.start * 10);
    const rows = Array.from({ length: Math.ceil(rally.end * 10) - first }, (_, i) => peaks.get(first + i));
    for (let tick = first; tick < first + rows.length; tick++) {
      const near = nearAt(sides, tick / 10);
      const boxes: Box[] = [];
      players.forEach((p, index) => {
        const offset = ((tick - origin) * players.length + index) * 5;
        if (!(tracks[offset + 4] > 0)) return;
        boxes.push({ p, side: near.includes(p) ? "near" : "far", left: tracks[offset], top: tracks[offset + 1],
          right: tracks[offset + 2], bottom: tracks[offset + 3] });
      });
      frames.set(tick, boxes);
    }
    const inside = data.events.filter(e => e.f >= rally.start && e.f < rally.end);
    const events: Contact[] = inside.filter(e => e.a !== "serve").map(e => ({ ...e, rally: rally.id }));
    // Replay refines timestamps at source-frame precision. A serve can land
    // a few frames before the core. Use it only for actor attribution.
    const earliest = Math.max(plan.rallies[i - 1]?.end ?? 0, rally.start - .3);
    for (const { time: f, side } of rally.serves) {
      const near = nearAt(sides, f);
      const team = near.includes(players[0]) === (side === "near") ? 1 : 2;
      const server = [...servers].filter(e => e.f >= earliest && e.f < rally.end && e.side === side
        && near.includes(e.p) === (side === "near") && Math.abs(e.f - f) <= 1.5)
        .sort((a,b) => Math.abs(a.f - f) - Math.abs(b.f - f))[0];
      if (server) servers.delete(server);
      events.push({ f, side, p: server?.p ?? "?" + team, a: "serve", rally: rally.id });
    }
    events.sort((a, b) => a.f - b.f);
    const group: Group = { ...rally, core: true, first, ball: smoothBall(rows), events };
    return group;
  });
  return { groups, players, sides, frames };
}
