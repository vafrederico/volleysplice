import type { Roster } from "../replay";
import { clip, dot, Grid, quantile, range, type Detection, type Samples } from "./grid";
import { assign, identify, trackingGrid, smooth, type Tracking } from "./identity";

type Options = { count: number; fps: number; switches: number[]; teamSize?: number; rallies?: [number, number][] };
export type FarView = { x: number; y: number; w: number };
const depth = ({ box }: Detection) => box[3] - .36 * box[1];
const horizontal = ({ box }: Detection) => box[0] + box[2];
const byDepth = (a: Detection, b: Detection) => depth(b) - depth(a);
const clipped = (box: Float32Array) => box[0] < 5 || box[2] > 955 || box[3] > 535;
const lateral = (box: Float32Array) => Math.abs((box[0] + box[2]) / 2 - 480) / (box[3] - box[1]);

function overlap(a: Float32Array, b: Float32Array) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = (box: Float32Array) => (box[2] - box[0]) * (box[3] - box[1]);
  return w * h / Math.max(1, Math.min(area(a), area(b)));
}

// Estimate a lineup from detections that persist on both sides of a sample.
// Weak background boxes and brief losses should not determine roster size.
function candidates(samples: Samples, relaxed = false) {
  const { detections, n } = samples;
  return detections.map((frame, t) => frame.filter(({ box }) => {
    const supported = (i: number) => detections[i].some(d => d.box[4] >= (relaxed ? .15 : .25) && overlap(box, d.box) > .5);
    if (relaxed) return box[4] >= .2 && ((t > 0 && supported(t - 1)) || (t + 1 < n && supported(t + 1)));
    return box[4] >= .35 && (t === 0 || supported(t - 1)) && (t + 1 === n || supported(t + 1));
  }).sort((a, b) => b.box[4] - a.box[4]));
}

function estimateTeamSize(frames: Detection[][]) {
  const counts = frames.map(row => row.length);
  const typical = Math.round(quantile(counts, .8));
  const size = typical >= 11 ? 6 : Math.min(4, Math.max(2, Math.round(typical / 2)));
  if (size === 6) return size;

  // Overlaps and weak far-side poses can hide several players at once.
  // Consider the next format only if all but one player are regularly
  // visible, then require distinct full lineups well apart in time.
  const next = size === 4 ? 6 : size + 1;
  if (quantile(counts, .9) < next * 2 - 1) return size;
  let last = -Infinity, sightings = 0;
  for (const [t, frame] of frames.entries()) {
    if (t - last < 100 || frame.length < next * 2) continue;
    const row = frame.slice(0, next * 2).sort(byDepth);
    const far = row[next].box;
    if (depth(row[next - 1]) - depth(row[next]) < .1 * (far[3] - far[1])) continue;
    if (row.some(({ box }, i) => clipped(box) || lateral(box) > 4 ||
      row.some((other, j) => j < i && overlap(box, other.box) > .5))) continue;
    last = t;
    if (++sightings === 3) return next;
  }
  return size;
}

function liveTicks(samples: Samples, rallies: [number, number][]) {
  const live = new Uint8Array(samples.n);
  for (const [start, end] of rallies)
    live.fill(1, Math.max(0, Math.ceil(start / samples.step)), Math.max(0, Math.ceil(end / samples.step)));
  return live;
}

export function rosterSize(samples: Samples, rallies: [number, number][] = []) {
  const strict = candidates(samples);
  if (rallies.length < 3) return estimateTeamSize(strict);
  const live = liveTicks(samples, rallies);
  const frames = strict.filter((_, t) => live[t]);
  if (frames.length < 100) return estimateTeamSize(strict);
  // Before the zoom pass the distant team can be almost entirely hidden.
  // Weak poses can justify looking closer, but never become anchors here.
  const visible = samples.detections.map((row, t) => live[t]
    ? row.filter(({ box }) => box[4] >= .05 && lateral(box) < 5).length : 0);
  if (quantile(visible.filter((_, t) => live[t]), .98) >= 11) {
    // One unusually crowded point should not trigger a sixes pass.
    let sightings = 0;
    for (const [start, end] of rallies) {
      const counts = visible.slice(Math.ceil(start / samples.step), Math.ceil(end / samples.step));
      if (counts.some(n => n >= 11) && ++sightings === 3) return 6;
    }
  }
  const size = estimateTeamSize(frames);
  if (size >= 4) return size;
  const counts = candidates(samples, true).filter((_, t) => live[t]).map(row => row.length);
  const typical = quantile(counts, .9);
  if (typical >= 7 && counts.some(n => n >= 8)) return 4;
  return size === 3 && typical < 6 ? 2 : size;
}

// The far view exists precisely because the first two views can miss several
// players. Locate it from partial lineups before assigning any identities.
export function farView(samples: Samples, rallies: [number, number][] = []): FarView {
  const boxes: Float32Array[] = [];
  const live = liveTicks(samples, rallies);
  for (const [t, frame] of samples.detections.entries()) {
    if (rallies.length && !live[t]) continue;
    const row = frame.filter(d => d.box[4] >= .1).slice(0, 12).sort(byDepth);
    if (row.length >= 9) for (const d of row.slice(6)) boxes.push(d.box);
  }
  if (!boxes.length) throw Error("Couldn’t find the far court. Check the number of players per team.");
  // Trim occasional sideline detections. Keep the same padding, aspect
  // ratio and 32-pixel alignment as the supplied-roster crop.
  const left = quantile(boxes.map(b => b[0]), .025);
  const right = quantile(boxes.map(b => b[2]), .975);
  const w = Math.min(960, Math.ceil((right - left + 48) / 32) * 32);
  const x = Math.trunc(clip(quantile(boxes.flatMap(b => [b[0], b[2]])) - w / 2, 0, 960 - w));
  const y = Math.trunc(clip(quantile(boxes.map(b => b[3]), .975) + 26 - w / 2, 0, 540 - w / 2));
  return { x, y, w };
}

type Lineup = { tick: number; row: Detection[]; score: number; switched: boolean };

// One vote per rally. Match by appearance alone so an incorrect team split
// can't reinforce itself through the tracker's near/far assignment costs.
function consistentLineup(lineups: Lineup[], size: number, between?: Lineup) {
  const choices = lineups.sort((a, b) => b.score - a.score).slice(0, 24);
  if (choices.length < 2) return choices[0];
  let best = -Infinity, winner = choices[0];
  for (const candidate of between ? [...choices, between] : choices) {
    if (candidate.score <= best) continue;
    const votes = new Int32Array(size * 2);
    for (const other of choices) {
      if (other === candidate) continue;
      const costs = candidate.row.map(a => other.row.map(b => 1 - dot(a.appearance, b.appearance)));
      const flipped = other.switched !== candidate.switched;
      assign(costs).forEach((j, i) => {
        // A forced match between similar uniforms is weak evidence.
        const alternative = Math.min(...costs[i].filter((_, slot) => slot !== j));
        const oppositeSide = (i < size) !== (j < size);
        if (alternative - costs[i][j] > .04) votes[i] += oppositeSide === flipped ? 1 : -1;
      });
    }
    // A clearer view between points is usable only if a majority of the
    // players are confirmed and no one is consistently on the wrong team.
    if (candidate === between && (votes.filter(v => v > 0).length <= size ||
      votes.some(v => v < -choices.length * .1))) continue;
    const conflicts = votes.reduce((sum, v) => sum + Math.max(0, -v), 0);
    const score = candidate.score - (choices.length < 4 ? 0 : conflicts / (choices.length - 1));
    if (score > best) { best = score; winner = candidate; }
  }
  return winner;
}

function seed(samples: Samples, options: Options, requireLive = false): Roster | undefined {
  const frames = candidates(samples);
  const size = options.teamSize ?? rosterSize(samples, options.rallies);
  const players = range(size * 2).map(i => String.fromCharCode(65 + i));
  const sides: Roster["sides"] = [[0, players.slice(0, size)]];
  for (const [i, frame] of options.switches.entries()) {
    if (frame >= options.count) continue;
    if (sides.at(-1)?.[0] === frame) sides.pop();
    sides.push([frame, i % 2 ? players.slice(0, size) : players.slice(size)]);
  }
  const active = new Map<number, Lineup>();
  let fallback: Lineup | undefined;
  const rallies = options.rallies ?? [];
  function consider(frames: Detection[][], relaxed: boolean) {
    let rally = 0;
    for (const [t, frame] of frames.entries()) {
      if (frame.length < players.length) continue;
      const row = frame.slice(0, players.length).sort(byDepth);
      const gap = depth(row[size - 1]) - depth(row[size]);
      let score = Math.min(1, gap / (row[size].box[3] - row[size].box[1]));
      row.forEach(({ box }, i) => {
        // Prefer full bodies and penalize distant spectators at the edges.
        // Distance from the optical center is relative to apparent height.
        score += box[4] - (relaxed ? 2 : 1) * Number(clipped(box)) - .16 * lateral(box);
        for (let j = 0; j < i; j++) score -= 2 * overlap(box, row[j].box);
      });
      const f = t * samples.step;
      while (rally < rallies.length && rallies[rally][1] <= f) rally++;
      const live = rally < rallies.length && f >= rallies[rally][0];
      if (relaxed && !live) continue;
      if (score <= ((live ? active.get(rally) : fallback)?.score ?? -Infinity)) continue;
      const switched = sides.filter(([start]) => start <= f).at(-1)![1][0] !== players[0];
      const lineup = { tick: t, score, row, switched };
      if (live) active.set(rally, lineup);
      else fallback = lineup;
    }
  }
  consider(frames, false);
  if (requireLive && rallies.length && !active.size) return;
  // Occluded lineups (especially sixes) may never have twelve strong
  // detections at once. Still require support from a neighboring sample.
  if (!active.size && rallies.length) consider(candidates(samples, true), true);
  // Some short clips never show everyone during play. Preserve the best
  // full lineup in that case, and when no review ranges are available.
  const between = fallback && rallies.length && fallback.tick * samples.step >= rallies[0][0] &&
    fallback.tick * samples.step < rallies.at(-1)![1] ? fallback : undefined;
  const chosen = active.size ? consistentLineup([...active.values()], size, between) : fallback;
  if (!chosen) return;
  const { tick, row: selected } = chosen;
  const frame = tick * samples.step;
  const near = sides.filter(([f]) => f <= frame).at(-1)![1];
  const order = [...near, ...players.filter(p => !near.includes(p))];
  const sorted = [selected.slice(0, size), selected.slice(size)].flatMap(team => team.sort((a,b) => horizontal(a) - horizontal(b)));
  const anchors: Roster["anchors"] = sorted.map(({ box }, i) => [frame, order[i], Array.from(box.subarray(0, 4))]);
  return { players, sides, anchors };
}

// The seed matcher uses whole-box histograms. Before promoting a match
// to a hard identity constraint, ask for independent evidence from shirt
// colors at the two torso landmarks. Pool along pose links, never by ID.
function shirtAgreement(g: Grid, tr: Tracking) {
  const seeds = tr.examples.slice().sort((a, b) => a.i - b.i);
  if (seeds.length !== g.p || seeds.some(({ t, k }) => !g.detections[t][k % tr.width].marks)) return;
  const raw = new Float32Array(tr.valid.length * 7);
  for (const [t, frame] of g.detections.entries())
    frame.forEach(({ marks, pose }, j) => {
      if (!marks) return;
      const at = (t * tr.width + j) * 7;
      // As in pooledMarks, weight by confidence in both shoulders.
      const weight = .15 + (pose[5 * 3 + 2] + pose[6 * 3 + 2]) / 2;
      raw[at] = weight;
      // Upper and lower torso. Downweight brightness relative to chroma
      // to allow for shadows and changes in orientation.
      for (const part of [1, 2]) {
        const offset = at + 1 + (part - 1) * 3;
        raw[offset] = marks[part * 13] * weight * .6;
        raw[offset + 1] = marks[part * 13 + 3] * weight;
        raw[offset + 2] = marks[part * 13 + 6] * weight;
      }
    });
  const pooled = smooth(raw, 7, tr.links);
  function distance(a: number, b: number) {
    let d = 0;
    for (let c = 1; c <= 6; c++) d += (pooled[a + c] / pooled[a] - pooled[b + c] / pooled[b]) ** 2;
    return d;
  }
  return (k: number, i: number) => {
    const seed = seeds[i];
    const own = distance(k * 7, seed.k * 7);
    let alternative = Infinity;
    for (const other of seeds)
      if (other.i !== i && seed.side === other.side)
        alternative = Math.min(alternative, distance(k * 7, other.k * 7));
    return alternative - own;
  };
}

// Replay takes a recording-local roster as input. Bootstrap it with a clear
// lineup, then use Replay's own appearance gallery, links and bidirectional
// assignments to select additional views. Never feed a substitute descriptor
// or a fabricated detection into the contact features.
function expandRoster(samples: Samples, options: Options, roster: Roster): Roster {
  const g = new Grid({ ...options, roster }, samples);
  const tracking = trackingGrid(g, "seed");
  const ids = identify(g, tracking, tracking.cost);
  const { width, cost, links } = tracking;
  const shirtMargin = shirtAgreement(g, tracking);
  const picks = new Map<string, { score: number; anchor: Roster["anchors"][number] }>();
  for (let t = 2; t < g.n - 2; t++) {
    if (Math.abs(t - g.anchors[0][0]) < 10) continue;
    for (let i = 0; i < g.p; i++) {
      const j = ids[t][i];
      if (j < 0) continue;
      const { box } = g.detections[t][j];
      if (box[4] < .55) continue;
      const k = t * width + j;
      let trust = 1;
      for (let u = t - 1; u <= t + 2; u++) {
        const key = u * width + ids[u][i];
        if (ids[u][i] < 0 || links.prev[key] !== (u - 1) * width + ids[u - 1][i]) { trust = 0; break; }
        trust = Math.min(trust, links.past[key]);
      }
      if (trust < .5) continue;
      const own = cost[k * g.p + i];
      let alternate = .65;
      // Require a margin both over other players for this box and over
      // other boxes for this player. A forced assignment is a poor anchor.
      for (let q = 0; q < g.p; q++) if (q !== i) alternate = Math.min(alternate, cost[k * g.p + q]);
      for (let slot = 0; slot < g.detections[t].length; slot++)
        if (slot !== j) alternate = Math.min(alternate, cost[(t * width + slot) * g.p + i]);
      // A second, independent vote can resolve a small histogram margin.
      // Ties (including identical uniforms) still need the original margin.
      if (alternate < own) continue;
      if (g.detections[t].some((d, slot) => slot !== j && overlap(d.box, box) > .25)) continue;
      const margin = shirtMargin?.(k, i) ?? 0;
      if (margin < 0 || (margin === 0 && alternate - own < .06)) continue;
      const score = alternate - own + .2 * trust + .3 * box[4];
      const bin = [i, g.near[t][i], Math.floor(t / 450)].join("/");
      if (score > (picks.get(bin)?.score ?? -Infinity))
        picks.set(bin, { score, anchor: [t * g.step, roster.players[i], Array.from(box.subarray(0, 4))] });
    }
  }
  for (const { anchor } of picks.values()) roster.anchors.push(anchor);
  return roster;
}

// Keep an established sixes lineup through the extra pass. When no rally
// shows all twelve players, defer identity selection until after the zoom.
export function prepareSixes(samples: Samples, options: Options): { roster: Roster } | { farView: FarView } {
  const sixes = { ...options, teamSize: 6 };
  const roster = seed(samples, sixes, true);
  return roster ? { roster: expandRoster(samples, sixes, roster) } : { farView: farView(samples, options.rallies) };
}

export function automaticRoster(samples: Samples, options: Options): Roster {
  const roster = seed(samples, options);
  if (!roster) throw Error("Couldn’t find a clear lineup. Check the number of players per team.");
  return expandRoster(samples, options, roster);
}
