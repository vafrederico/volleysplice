// Node only. Never include the ledger or the reference action stream in a web build.
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { attackOutcomes, serveOutcomes, passOutcomes } from "../../analysis/contact_viewer/court.mjs";

export async function referenceVideo(key, ledger, automatic = false) {
  if (!ledger) throw new Error("Set VOLLEYCUT_REPLAY_LEDGER to compare against Rally Replay.");
  const { replay, privateValues } = JSON.parse(await readFile(ledger, "utf8"));
  if (!replay.videos.includes(key)) throw new Error("Unknown Replay video index.");
  const path = suffix => {
    const value = privateValues[key + suffix];
    if (!value) throw new Error("Missing Replay ledger entry for video" + suffix);
    return resolve(dirname(ledger), value);
  };
  let archive;
  if (automatic || !privateValues[key + "-meta"]) {
    const inventory = privateValues[replay.inference];
    if (!inventory) throw new Error("Missing verified Replay catalog.");
    const bytes = await readFile(resolve(dirname(ledger), inventory));
    if (createHash("sha256").update(bytes).digest("hex") !== replay.sha256) throw new Error("Wrong Replay catalog.");
    archive = JSON.parse(bytes).find(entry => entry.id === key);
    if (!archive?.tracks) throw new Error("Missing reference tracks.");
  }
  const meta = archive ?? JSON.parse(await readFile(path("-meta"), "utf8"));
  if (meta.modelSha256 && meta.modelSha256 !== replay.modelSha256) throw new Error("Wrong reference release.");
  const roster = JSON.parse(await readFile(path("-roster"), "utf8"));
  const rows = (await readFile(path("-actions"), "utf8")).split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line));
  // The worker receives only the switch times a reviewer would supply. Keep
  // the reference IDs, team size, anchor boxes and predictions in Node.
  const config = { count: meta.frames, fps: meta.fps, switches: roster.sides.slice(1).map(([frame]) => frame) };
  if (!automatic) config.roster = roster;
  return { file: path(""), config, rallies: meta.rallies, sides: roster.sides, tracks: archive?.tracks,
    reference: rows.map(({frame, actor, action}) => [frame, actor, action]) };
}

// Player letters have no meaning across independent rosters. Choose one
// fixed one-to-one permutation for the whole recording, never one per rally.
export function compareIdentities(reference, rallies, players, boxes) {
  const n = reference.players.length;
  const hits = players.map(() => Array(n).fill(0));
  let switches = 0, affectedRallies = 0, matched = 0, visible = 0, measured = 0;
  for (const [start, end] of rallies) {
    const before = switches;
    const runs = players.map(() => ({ actor: -1, length: 0, previous: -1 }));
    for (let t = Math.ceil(start / reference.step); t * reference.step < end; t++) {
      const row = reference.samples[t] ?? [];
      measured += row.filter(b => b?.length === 4).length;
      const candidates = players.map((_, i) => {
        const offset = (t * players.length + i) * 5;
        if (!(boxes[offset + 4] > 0)) return [];
        visible++;
        const [x,y,r,b] = boxes.slice(offset, offset + 4);
        return row.flatMap((other, j) => {
          if (other?.length !== 4) return [];
          const [l,u,v,w] = other;
          const a = Math.max(0, Math.min(v,r) - Math.max(l,x)) * Math.max(0, Math.min(w,b) - Math.max(u,y));
          const iou = a / ((v-l)*(w-u) + (r-x)*(b-y) - a);
          return iou > .5 ? [{ j, iou }] : [];
        });
      });
      candidates.forEach((options, i) => {
        const first = options[0];
        const actor = options.length === 1 && first.iou >= .75 &&
          !candidates.some((list,k) => i !== k && list.some(v => v.j === first.j)) ? first.j : -1;
        if (actor >= 0) { hits[i][actor]++; matched++; }
        const run = runs[i];
        if (actor !== run.actor) {
          run.previous = run.length >= 5 ? run.actor : -1;
          run.length = 0;
          run.actor = actor;
        }
        if (++run.length === 5 && actor >= 0 && run.previous >= 0) switches++;
      });
    }
    if (switches > before) affectedRallies++;
  }
  const memo = new Map();
  function best(i, used) {
    if (i === players.length) return { score: 0, ids: [] };
    const key = i + "/" + used;
    if (memo.has(key)) return memo.get(key);
    let winner = { score: -1 };
    for (let j = 0; j < Math.max(n, players.length); j++) {
      if (used & (1 << j)) continue;
      const tail = best(i + 1, used | (1 << j));
      const score = (hits[i][j] ?? 0) + tail.score;
      if (score > winner.score) winner = { score, ids: [reference.players[j] ?? null, ...tail.ids] };
    }
    memo.set(key, winner);
    return winner;
  }
  const { score, ids } = best(0, 0);
  return { players: players.length, referencePlayers: n, mapping: Object.fromEntries(players.map((p,i) => [p,ids[i]])),
    switches, affectedRallies, visible, measured, matched, consistent: score };
}

// Pair sorted occurrences one-to-one within a rally and class. The earliest
// feasible match maximizes cardinality for a fixed symmetric time tolerance.
export function compareReplay(reference, predicted, rallies, fps, sides) {
  function score(ranges) {
    const group = ([frame]) => ranges.findIndex(([a,b]) => frame >= a && frame < b);
    const expected = reference.filter(e => group(e) >= 0);
    const actual = predicted.filter(e => group(e) >= 0);
    const count = (tolerance, actor) => {
      const remaining = actual.slice();
      let matches = 0;
      for (const event of expected) {
        const i = remaining.findIndex(other => group(event) === group(other) && event[2] === other[2]
          && (!actor || event[1] === other[1]) && Math.abs(event[0] - other[0]) <= tolerance);
        if (i >= 0) { matches++; remaining.splice(i, 1); }
      }
      return matches;
    };
    return { reference: expected.length, browser: actual.length, exactAction: count(0, false),
      exactActionAndPlayer: count(0, true), actionWithin200ms: count(.2 * fps, false),
      actionAndPlayerWithin200ms: count(.2 * fps, true) };
  }
  // A label ledger need not contain reviewed serve or redo decisions.
  // Compare the Replay viewer under identical boundaries and roster sides.
  function statistics(rows) {
    const groups = rallies.map(([start, end]) => ({ core: true,
      events: rows.filter(([f]) => f >= start && f < end).map(([f,p,a]) => ({ f, p, a })) }));
    const counts = {};
    const players = new Map();
    const add = (p, key) => {
      counts[key] = (counts[key] ?? 0) + 1;
      const name = p + "/" + key;
      players.set(name, (players.get(name) ?? 0) + 1);
    };
    for (const {events} of groups) {
      for (const [i, e] of events.entries()) {
        add(e.p, e.a);
        if (e.a === "set" && events[i+1]?.a === "attack") add(e.p, "setToAttack");
      }
    }
    for (const fn of [attackOutcomes, serveOutcomes, passOutcomes]) {
      for (const [event, outcome] of fn(groups, sides)) add(event.p, event.a + "." + outcome);
    }
    return { counts, players };
  }
  const native = statistics(reference), web = statistics(predicted);
  const cells = new Set([...native.players.keys(), ...web.players.keys()]);
  return { all: score([[0, Infinity]]), labeled: score(rallies),
    viewer: { reference: native.counts, browser: web.counts,
      changedPlayerCounts: [...cells].filter(k => native.players.get(k) !== web.players.get(k)).length },
    rallies: rallies.length, identicalRallies: rallies.filter(range => {
      const result = score([range]);
      return result.reference === result.browser && result.exactActionAndPlayer === result.reference;
    }).length };
}
