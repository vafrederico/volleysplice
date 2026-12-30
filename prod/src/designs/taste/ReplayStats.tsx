import { useRef, useState } from "react";
import type { Contact } from "@/lib/on-device/replay";
import { passStats, percentage, serveStats } from "../../../../analysis/contact_viewer/court.mjs";
import { playerName, type Names, type Summary } from "./replay-model";

const definitions = {
  "Set pairs": {
    Sets: "All sets by this player. Each player column counts sets followed immediately by that attacker in the same rally.",
    Attacks: "All attacks by the player in this column, including attacks without a set.",
  },
  "Kill rate": {
    Attacks: "All attacks, including attempts with an unknown result.",
    Kills: "The last attack earns a point when the same team serves next, accounting for side switches.",
    Errors: "The last touch is an attack and the opponents serve next. A later block rules out an error.",
    "Kill %": "Estimated kills divided by all attacks.",
    "Error %": "Attack errors divided by all attacks.",
  },
  Serving: {
    Serves: "All serves. Outcomes require one serve at the start of the rally.",
    Aces: "The serving team wins without any receiving touch.",
    Touched: "The serving team wins after one or two opposing touches, without an attack or return.",
    Errors: "The opponents serve next without touching this serve.",
    "Free balls": "The first receiving possession ends with a free ball played by the serving team.",
    "Eff.": "No-touch aces, touched aces and returned free balls divided by all serves.",
  },
  Passing: {
    Passes: "All passes, including unclassified attempts. Rates use made plus error counts for each category.",
    Digs: "A pass after an opposing attack, possibly off a block, followed by a set, attack or opponent touch.",
    "Dig errors": "A failed dig when the opponents serve next. Unknown outcomes do not count toward the rate.",
    Receives: "A serve reception followed by a set or attack on the first possession.",
    "Receive errors": "An unsuccessful receive when the opponents serve next. Unknown outcomes do not count toward the rate.",
  },
};
type View = keyof typeof definitions;
type Props = { game: Summary; names: Names; seek: (time: number) => void };

function Count({ items, rate, label, seek }: { items: Contact[]; rate?: string; label: string; seek: Props["seek"] }) {
  const cursor = useRef(0);
  const content = <>{items.length}{rate && <small>{rate}</small>}</>;
  return <td>{items.length ? <button type="button" title={label + " · Jump to play, click again for next"}
    aria-label={label + " · " + items.length + (rate ? " · " + rate : "")}
    onClick={() => seek(items[cursor.current++ % items.length].f - 2)}>{content}</button> : content}</td>;
}

export function ReplayStats({ game, names, seek }: Props) {
  const [view, change] = useState<View>("Set pairs");
  const [tip, explain] = useState("");
  const matrix = view === "Set pairs";
  const name = (p: string) => playerName(names, p);
  const columns: [string,string][] = matrix ? [
    ...game.players.map(p => [name(p), "Sets immediately followed by an attack by " + name(p) + " in the same rally."] as [string,string]),
    ["Sets", definitions["Set pairs"].Sets],
  ] : Object.entries(definitions[view]);
  const rows = [...game.players, ...(view === "Serving" && game.statEvents.some(e => e.p.startsWith("?")) ? ["?"] : []), ""];
  function row(p: string) {
    const title = p ? name(p) : matrix ? "Attacks" : "All";
    const events = game.statEvents.filter(e => !p || (p === "?" ? e.p.startsWith("?") : e.p === p));
    function count(items: Contact[], col: number, rate?: string) {
      return <Count key={col} items={items} label={title + " · " + columns[col][0]} rate={rate} seek={seek} />;
    }
    function cells() {
      if (matrix) {
        const pairs = game.statSets.filter(s => s.event.p === p);
        const attacks = events.filter(e => e.a === "attack");
        return <>{game.players.map((to, i) => count(p ? pairs.filter(s => s.attack?.p === to).map(s => s.event)
          : attacks.filter(e => e.p === to), i))}
          {p ? count(pairs.map(s => s.event), game.players.length) : <td title={definitions["Set pairs"].Attacks}>{attacks.length}</td>}</>;
      }
      if (view === "Kill rate") {
        const attacks = events.filter(e => e.a === "attack");
        const kills = attacks.filter(e => game.kills.get(e) === "point");
        const errors = attacks.filter(e => game.kills.get(e) === "error");
        return <>{count(attacks, 0)}{count(kills, 1)}{count(errors, 2)}
          <td>{percentage(kills.length, attacks.length)}</td><td>{percentage(errors.length, attacks.length)}</td></>;
      }
      if (view === "Serving") {
        const serves = events.filter(e => e.a === "serve");
        const s = serveStats(serves, game.serving);
        return <>{count(serves, 0)}{count(s.noTouch, 1)}{count(s.touched, 2)}{count(s.error, 3)}
          {count(s.freeBall, 4)}<td>{s.effectiveness}</td></>;
      }
      const passes = events.filter(e => e.a === "pass");
      const s = passStats(passes, game.passing);
      return <>{count(passes, 0)}{count(s.dig, 1, s.digRate)}{count(s.digError, 2, s.digErrorRate)}
        {count(s.receive, 3, s.receiveRate)}{count(s.receiveError, 4, s.receiveErrorRate)}</>;
    }
    return <tr key={p}><th scope="row" title={p ? title : matrix ? definitions["Set pairs"].Attacks : "All players"}>{title}</th>{cells()}</tr>;
  }
  return <section className="da-stats" aria-label="Statistics">
    <label>Statistics<select value={view} onChange={e => { change(e.target.value as View); explain(""); }}>
      {Object.keys(definitions).map(v => <option key={v}>{v}</option>)}</select></label>
    {game.groups.some(g => g.replayed) && <p>Replayed rallies are excluded from statistics.</p>}
    <div className="da-scroll"><table key={view} aria-label={view}>
      <thead><tr><th scope="col">{matrix ? "From" : "Player"}</th>
        {columns.map(([title, text], i) => <th key={i} scope="col"><button type="button" title={text}
          onFocus={() => explain(text)} onBlur={() => explain("")} onMouseEnter={() => explain(text)}
          onMouseLeave={() => explain("")} onClick={() => explain(text)}>{title}</button></th>)}</tr></thead>
      <tbody>{rows.slice(0,-1).map(row)}</tbody><tfoot>{row("")}</tfoot>
    </table></div>
    <p role="tooltip">{tip || (matrix ? "Rows show setters. Columns show attackers. Select a count to replay each play." : "Select a heading for its definition or a count to replay each play.")}</p>
  </section>;
}
