// Node only. Never include the ledger or the reference action stream in a web build.
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { attackOutcomes, serveOutcomes, passOutcomes } from "../../analysis/contact_viewer/court.mjs";

export async function referenceVideo(key, ledger) {
  if (!ledger) throw new Error("Set VOLLEYCUT_REPLAY_LEDGER to compare against Rally Replay.");
  const { replay, privateValues } = JSON.parse(await readFile(ledger, "utf8"));
  if (!replay.videos.includes(key)) throw new Error("Unknown Replay video index.");
  const path = suffix => {
    const value = privateValues[key + suffix];
    if (!value) throw new Error("Missing Replay ledger entry for video" + suffix);
    return resolve(dirname(ledger), value);
  };
  const meta = JSON.parse(await readFile(path("-meta"), "utf8"));
  if (meta.modelSha256 && meta.modelSha256 !== replay.modelSha256) throw new Error("Wrong reference release.");
  const roster = JSON.parse(await readFile(path("-roster"), "utf8"));
  const rows = (await readFile(path("-actions"), "utf8")).split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line));
  return { file: path(""), config: { count: meta.frames, fps: meta.fps, roster }, rallies: meta.rallies,
    reference: rows.map(({frame, actor, action}) => [frame, actor, action]) };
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
