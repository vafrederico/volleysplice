import type { Contact, Replay } from "@/lib/on-device/replay";
import type { Names, StatsScope } from "./replay-model";

// Keep the existing flat project names document. A set override belongs to
// the score marker, so trimming its rally doesn't move the name to another set.
export function playerDirectory(game: Replay | undefined, scopes: StatsScope[], saved: Names) {
  const matches = new Map<number, StatsScope[]>();
  for (const scope of scopes) {
    if (scope.matchNumber === undefined) continue;
    const list = matches.get(scope.matchNumber) ?? [];
    list.push(scope);
    matches.set(scope.matchNumber, list);
  }
  const single = { id: "all", label: "All sets", start: 0, end: Infinity };
  if (!matches.size) matches.set(1, [single]);

  const choices = [];
  const periods: (StatsScope & { names: Names; players: string[]; number: number })[] = [];
  for (const [number, list] of matches) {
    const match = game?.matches?.find(m => m.number === number);
    const players = match?.players ?? game?.players ?? [];
    const first = list[0];
    const sets = list.filter(s => s.setNumber !== undefined);
    // Preserve the first roster's existing names when another match is added.
    const letter = (p: string) => p.replace(/^M\d+-/, "");
    const base = (p: string) => number === 1 ? letter(p) :
      JSON.stringify(["match", first.matchId, letter(p)]);
    const label = matches.size === 1 ? "All sets" : first.label;
    choices.push({ id: "default:" + number, label, players, key: base, parent: undefined });
    for (const set of sets.length ? sets : [first]) {
      const override = (p: string) => JSON.stringify(["set", set.id, letter(p)]);
      if (sets.length) choices.push({ id: set.id, label: set.label, players, key: override, parent: base });
      const names: Names = {};
      for (const p of players) {
        names[p] = (sets.length && saved[override(p)]?.trim()) || saved[base(p)]?.trim() || "";
      }
      periods.push({ ...set, names, players, number,
        start: set === (sets[0] ?? first) && match ? match.start : set.start });
    }
  }
  function at(time: number) {
    for (let i = periods.length - 1; i > 0; i--) if (time >= periods[i].start) return periods[i];
    return periods[0];
  }

  function identities(scope?: StatsScope) {
    const selected = periods.filter(s => !scope || scope.id === "all" || s.id === scope.id ||
      (scope.setNumber === undefined && scope.matchNumber === s.number));
    const labels = new Map<string, string>();
    const keys = new Map<string, Map<string, string>>();
    for (const period of selected) {
      const { players, names, number, setNumber } = period;
      const normalized = players.map(p => names[p].normalize().replace(/\s+/g, " ").toLowerCase());
      const ids = new Map<string, string>();
      keys.set(period.id, ids);
      players.forEach((p, index) => {
        const name = normalized[index];
        // Two players on court at the same time cannot be the same person.
        const ambiguous = !!name && normalized.indexOf(name) !== normalized.lastIndexOf(name);
        const merge = name && !ambiguous;
        const id = selected.length === 1 ? p : merge ? "name:" + name : JSON.stringify([period.id, p]);
        const prefix = selected.length === 1 ? "" :
          (matches.size > 1 ? "M" + number + " " : "") + (setNumber ? "S" + setNumber + " " : "");
        const fallback = prefix ? prefix + p.replace(/^M\d+-/, "") : p;
        if (!labels.has(id)) labels.set(id, ambiguous ? names[p] + " (" + fallback + ")" : names[p] || fallback);
        ids.set(p, id);
      });
    }
    // Use separate display keys. Outcome maps and corrections retain the
    // actual contact objects, source times and original tracking identifiers.
    const key = (event: Contact) => {
      const period = at(event.f);
      if (event.p.startsWith("?")) return selected.length === 1 ? "Unknown" : period.label + " · Unknown";
      return keys.get(period.id)?.get(event.p) ?? event.p;
    };
    return { labels, key, combined: selected.length > 1 };
  }
  return { at, choices, identities };
}

export type PlayerDirectory = ReturnType<typeof playerDirectory>;
