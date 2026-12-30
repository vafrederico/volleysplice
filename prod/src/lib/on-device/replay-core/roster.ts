import type { Roster } from "../replay";
import { Grid, quantile, range, type Detection, type Samples } from "./grid";
import { identify, trackingGrid } from "./identity";

type Options = { count: number; fps: number; switches: number[]; teamSize?: number };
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
function candidates(samples: Samples) {
  const { detections, n } = samples;
  return detections.map((frame, t) => frame.filter(({ box }) => {
    const supported = (i: number) => detections[i].some(d => d.box[4] >= .25 && overlap(box, d.box) > .5);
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

function seed(samples: Samples, options: Options): Roster {
  const frames = candidates(samples);
  const size = options.teamSize ?? estimateTeamSize(frames);
  const players = range(size * 2).map(i => String.fromCharCode(65 + i));
  const sides: Roster["sides"] = [[0, players.slice(0, size)]];
  for (const [i, frame] of options.switches.entries()) {
    if (frame >= options.count) continue;
    if (sides.at(-1)?.[0] === frame) sides.pop();
    sides.push([frame, i % 2 ? players.slice(0, size) : players.slice(size)]);
  }
  let best = -Infinity, tick = -1;
  let selected: Detection[] = [];
  for (const [t, frame] of frames.entries()) {
    if (frame.length < players.length) continue;
    const row = frame.slice(0, players.length).sort(byDepth);
    const gap = depth(row[size - 1]) - depth(row[size]);
    let score = Math.min(1, gap / (row[size].box[3] - row[size].box[1]));
    row.forEach(({ box }, i) => {
      // Prefer full bodies and penalize distant spectators at the edges.
      // Distance from the optical center is relative to apparent height.
      score += box[4] - Number(clipped(box)) - .16 * lateral(box);
      for (let j = 0; j < i; j++) score -= 2 * overlap(box, row[j].box);
    });
    if (score > best) { best = score; tick = t; selected = row; }
  }
  if (tick < 0) throw Error("Couldn’t find a clear lineup. Check the number of players per team.");
  const frame = tick * samples.step;
  const near = sides.filter(([f]) => f <= frame).at(-1)![1];
  const order = [...near, ...players.filter(p => !near.includes(p))];
  const sorted = [selected.slice(0, size), selected.slice(size)].flatMap(team => team.sort((a,b) => horizontal(a) - horizontal(b)));
  const anchors: Roster["anchors"] = sorted.map(({ box }, i) => [frame, order[i], Array.from(box.subarray(0, 4))]);
  return { players, sides, anchors };
}

// Replay takes a recording-local roster as input. Bootstrap it with a clear
// lineup, then use Replay's own appearance gallery, links and bidirectional
// assignments to select additional views. Never feed a substitute descriptor
// or a fabricated detection into the contact features.
export function automaticRoster(samples: Samples, options: Options): Roster {
  const roster = seed(samples, options);
  const g = new Grid({ ...options, roster }, samples);
  const tracking = trackingGrid(g);
  const ids = identify(g, tracking, tracking.cost);
  const { width, cost, links } = tracking;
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
      if (alternate - own < .06) continue;
      if (g.detections[t].some((d, slot) => slot !== j && overlap(d.box, box) > .25)) continue;
      const score = alternate - own + .2 * trust + .3 * box[4];
      const bin = [i, g.near[t][i], Math.floor(t / 450)].join("/");
      if (score > (picks.get(bin)?.score ?? -Infinity))
        picks.set(bin, { score, anchor: [t * g.step, roster.players[i], Array.from(box.subarray(0, 4))] });
    }
  }
  for (const { anchor } of picks.values()) roster.anchors.push(anchor);
  return roster;
}
