// Group IDs identify the tracking version. A comparison key alone would
// give both versions the same roster, and pane positions can be swapped.
export function rosterKey(game) {
  const identity = game.id ? [game.groupId, game.model, game.id] : [game.name, game.frames];
  return "volleycut.replay.names.v1:" + JSON.stringify(identity);
}

export function readRoster(raw, players) {
  const names = new Map();
  let saved;
  try { saved = JSON.parse(raw); } catch { return names; }
  for (const player of players) {
    const name = saved?.[player];
    if (typeof name === "string" && name.trim()) names.set(player, name.trim().slice(0, 32));
  }
  return names;
}

// Pair once per contact. Prefer matching actions, then the nearest frame,
// resolving simultaneous touches (e.g. blocks) by player. Only after matching
// can a detection be identified as unique to one version.
export function eventDisagreements(left, right, fps) {
  const tolerance = Math.floor(fps / 10);
  const candidates = [];
  let start = 0;
  for (const a of left) {
    while (start < right.length && right[start].f < a.f - tolerance) start++;
    for (let i = start; i < right.length && right[i].f <= a.f + tolerance; i++) {
      const b = right[i];
      if (a.group.number !== b.group.number) continue;
      candidates.push({a, b, distance: Math.abs(a.f - b.f)});
    }
  }
  candidates.sort((x, y) => Number(x.a.a !== x.b.a) - Number(y.a.a !== y.b.a) ||
    x.distance - y.distance || Number(x.a.p !== x.b.p) - Number(y.a.p !== y.b.p));
  const usedA = new Set(), usedB = new Set(), results = [];
  for (const {a, b} of candidates) {
    if (usedA.has(a) || usedB.has(b)) continue;
    usedA.add(a);
    usedB.add(b);
    // At the later contact both sides have already displayed their call.
    if (a.a !== b.a || a.p !== b.p) results.push({frame: Math.max(a.f, b.f), a, b});
  }
  for (const a of left) if (!usedA.has(a)) results.push({frame: a.f, a, b: null});
  for (const b of right) if (!usedB.has(b)) results.push({frame: b.f, a: null, b});
  return results.sort((x, y) => x.frame - y.frame);
}

// Same half-mean-height threshold as replay_tracking_eval.continuity, here
// applied to the displayed (rounded) tracks. These are review cues, not labels.
function separated(a, b) {
  return Math.hypot(a[0]+a[2]-b[0]-b[2], a[1]+a[3]-b[1]-b[3]) >
    .5 * (a[3]-a[1] + b[3]-b[1]);
}

export function trackingDifferences(left, right) {
  const a = left.tracks, b = right.tracks;
  if (!a || !b || a.step !== b.step || !(a.step > 0) ||
      left.fps !== right.fps || left.frames !== right.frames ||
      JSON.stringify(left.rallies) !== JSON.stringify(right.rallies) ||
      a.players.length !== b.players.length || a.players.some(p => !b.players.includes(p))) {
    throw new Error("Incompatible replay tracks");
  }
  const results = [];
  for (const [start, end] of left.rallies) {
    a.players.forEach((player, i) => {
      const j = b.players.indexOf(player);
      let previousA, previousB, last;
      for (let t = Math.ceil(start/a.step); t*a.step <= end; t++) {
        const boxA = a.samples[t]?.[i], boxB = b.samples[t]?.[j];
        let kind;
        if (!!boxA !== !!boxB) kind = boxA ? "missingB" : "missingA";
        if (boxA && boxB) {
          if (previousA && previousB) {
            const jumpA = separated(previousA, boxA), jumpB = separated(previousB, boxB);
            if (jumpA !== jumpB) kind = jumpA ? "jumpA" : "jumpB";
          }
          if (!kind && separated(boxA, boxB)) kind = "position";
        }
        // Keep one cue per continuous run, resetting across cuts and gaps.
        if (kind && kind !== last) results.push({frame: t*a.step, player, kind});
        previousA = boxA;
        previousB = boxB;
        last = kind;
      }
    });
  }
  return results.sort((x, y) => x.frame - y.frame);
}

// A roster change lists the players on the camera side from that frame onward.
export function courtSide(sides, player, frame) {
  const stint = sides?.findLast(([start]) => start <= frame);
  if (!stint) return null;
  return stint[1].includes(player) ? "near" : "far";
}

export function attackOutcomes(groups, sides) {
  const outcomes = new Map();
  const rallies = groups.filter(group => group.core);
  for (let i = 0; i + 1 < rallies.length; i++) {
    const { events } = rallies[i];
    const attack = events.findLast(event => event.a === "attack");
    const serve = rallies[i + 1].events.find(event => event.a === "serve");
    if (!attack || !serve) continue;
    // Look up both players at the same instant, even if teams switched ends.
    const side = courtSide(sides, attack.p, attack.f);
    if (!side) continue;
    if (side === courtSide(sides, serve.p, attack.f)) outcomes.set(attack, "point");
    else if (attack === events.at(-1)) outcomes.set(attack, "error");
  }
  return outcomes;
}

export function serveOutcomes(groups, sides) {
  const outcomes = new Map();
  const rallies = groups.filter(group => group.core);
  for (const [i, { events }] of rallies.entries()) {
    const [serve, ...contacts] = events;
    // Ambiguous rallies still contribute attempts, never inferred points.
    if (serve?.a !== "serve" || contacts.some(e => e.a === "serve")) continue;
    const side = courtSide(sides, serve.p, serve.f);
    if (!side) continue;
    const teammate = e => courtSide(sides, e.p, serve.f) === side;
    const returned = contacts.findIndex(teammate);
    const reception = returned < 0 ? contacts : contacts.slice(0, returned);
    if (reception.some(e => e.a === "attack")) continue;

    // Only the first return can be credited to the serve. Its outcome is
    // observable even when there is no next rally to infer the point from.
    if (returned >= 0) {
      if (reception.at(-1)?.a === "freeball") outcomes.set(serve, "freeBall");
      continue;
    }
    const next = rallies[i + 1]?.events.find(e => e.a === "serve");
    if (!next) continue;
    if (!reception.length) outcomes.set(serve, teammate(next) ? "noTouch" : "error");
    else if (reception.length <= 2 && teammate(next)) outcomes.set(serve, "touched");
  }
  return outcomes;
}

export function percentage(numerator, attempts) {
  return attempts ? (100 * numerator / attempts).toFixed(1) + "%" : "—";
}

export function serveStats(serves, outcomes) {
  const stats = { noTouch: [], touched: [], error: [], freeBall: [] };
  for (const serve of serves) {
    const outcome = outcomes.get(serve);
    if (outcome) stats[outcome].push(serve);
  }
  const aces = stats.noTouch.length + stats.touched.length;
  stats.effectiveness = percentage(aces + stats.freeBall.length, serves.length);
  return stats;
}

export function passOutcomes(groups, sides) {
  const outcomes = new Map();
  const rallies = groups.filter(group => group.core);
  for (const [i, { events }] of rallies.entries()) {
    const nextServe = rallies[i + 1]?.events.find(e => e.a === "serve");
    const lastServe = events.findLastIndex(e => e.a === "serve");
    for (const [j, pass] of events.entries()) {
      if (pass.a !== "pass") continue;
      const side = courtSide(sides, pass.p, pass.f);
      if (!side) continue;
      // Compare everyone at the pass frame, including the next server.
      const teammate = e => courtSide(sides, e.p, pass.f) === side;
      let source = j - 1;
      // A defensive block can deflect an attack to the passer.
      while (events[source]?.a === "block" && teammate(events[source])) source--;
      const incoming = events[source];
      if (!incoming || teammate(incoming)) continue;
      const dig = incoming.a === "attack";
      const receive = incoming.a === "serve" && source === j - 1;
      if (!dig && !receive) continue;

      let follow = j + 1;
      while (events[follow]?.a === "pass" && teammate(events[follow])) follow++;
      const action = events[follow];
      if (action && teammate(action) && (action.a === "set" || action.a === "attack")) {
        outcomes.set(pass, dig ? "dig" : "receive");
        continue;
      }
      // An overpass or free ball played by the opponents also proves the dig
      // kept the rally alive. Stop at a new serve even in a merged rally.
      if (dig) {
        while (events[follow] && events[follow].a !== "serve" && teammate(events[follow])) follow++;
        if (events[follow] && events[follow].a !== "serve") {
          outcomes.set(pass, "dig");
          continue;
        }
      }
      if (j > lastServe && nextServe && !teammate(nextServe)) {
        outcomes.set(pass, dig ? "digError" : "receiveError");
      }
    }
  }
  return outcomes;
}

export function passStats(passes, outcomes) {
  const stats = { dig: [], digError: [], receive: [], receiveError: [] };
  for (const pass of passes) {
    const outcome = outcomes.get(pass);
    if (outcome) stats[outcome].push(pass);
  }
  const digs = stats.dig.length + stats.digError.length;
  const receives = stats.receive.length + stats.receiveError.length;
  stats.digRate = percentage(stats.dig.length, digs);
  stats.digErrorRate = percentage(stats.digError.length, digs);
  stats.receiveRate = percentage(stats.receive.length, receives);
  stats.receiveErrorRate = percentage(stats.receiveError.length, receives);
  return stats;
}
