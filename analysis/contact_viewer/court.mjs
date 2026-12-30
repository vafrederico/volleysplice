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
