import { memo, useId, useMemo, useRef, useState } from "react";
import type { Contact } from "@/lib/on-device/replay";
import { passStats, percentage, serveStats } from "../../../../analysis/contact_viewer/court.mjs";
import { scopedStatistics, type StatsScope, type Summary } from "./replay-model";
import type { PlayerDirectory } from "./replay-names";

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
    "No-touch aces": "The serving team wins without any receiving touch.",
    "Touched aces": "The serving team wins after one or two opposing touches, without an attack or return.",
    Errors: "The opponents serve next without touching this serve.",
    "Free balls": "The first receiving possession ends with a free ball played by the serving team.",
    "Eff. %": "No-touch aces, touched aces and returned free balls divided by all serves.",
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
type Props = {
  game: Summary; directory: PlayerDirectory; seek: (event: Contact, lead?: number) => void;
  scopes: StatsScope[]; scope: string; setScope: (value: string) => void;
};

const views = Object.keys(definitions) as View[];

function Count({ items, rate, label, seek, peak }: {
  items: Contact[]; rate?: string; label: string; seek: Props["seek"]; peak?: number;
}) {
  const cursor = useRef(0);
  const content = <>{items.length}{rate && <small>{rate}</small>}</>;
  const weight = peak && items.length ? 24 + 76 * items.length / peak : 0;
  const description = label + " · " + items.length + (rate ? " · " + rate : "");
  return <td data-pairs={peak ? items.length : undefined}
    style={weight ? { background: `color-mix(in srgb, var(--td-accent) ${weight}%, var(--td-panel))`,
      color: weight >= 50 ? "var(--td-accent-ink)" : undefined } : undefined}>
    {items.length ? <button type="button" title={description + " · Select again for the next play"}
      aria-label={description} onClick={() => seek(items[cursor.current++ % items.length], 2)}>
      {content}
    </button> : content}
  </td>;
}

export const ReplayStats = memo(function ReplayStats({ game: full, directory, seek, scopes, scope, setScope }: Props) {
  const selected = scopes.find(s => s.id === scope) ?? scopes[0];
  const game = useMemo(() => scopedStatistics(full, selected), [full, selected]);
  const [view, change] = useState<View>("Set pairs");
  const [tip, explain] = useState("");
  const id = useId();
  const matrix = view === "Set pairs";
  const passing = view === "Passing";
  const { labels, key: actor, combined } = useMemo(() => directory.identities(selected), [directory, selected]);
  const players = [...labels.keys()];
  const name = (p: string) => labels.get(p) ?? p;
  const pairs = useMemo(() => {
    const cells = new Map<string, Contact[]>();
    let peak = 1, total = 0;
    for (const { event, attack } of game.statSets) {
      if (!attack) continue;
      const key = JSON.stringify([actor(event), actor(attack)]);
      const items = cells.get(key) ?? [];
      items.push(event);
      cells.set(key, items);
      peak = Math.max(peak, items.length);
      total++;
    }
    return { cells, peak, total };
  }, [game.statSets, actor]);
  const columns: [string,string][] = matrix ? [
    ...players.map(p => [name(p), "Sets followed immediately by an attack by " + name(p) + " in the same rally."] as [string,string]),
    ["Sets", definitions["Set pairs"].Sets],
  ] : Object.entries(definitions[view]);
  const unknown = view === "Serving" ? new Set(game.statEvents.filter(e => e.p.startsWith("?")).map(actor)) : [];
  const rows = [...players, ...unknown];
  function row(p: string) {
    const title = p ? name(p) : matrix ? "Attacks" : "All";
    const events = game.statEvents.filter(e => !p || actor(e) === p);
    function count(items: Contact[], col: number, rate?: string) {
      return <Count key={col} items={items} label={title + " · " + columns[col][0]} rate={rate} seek={seek} />;
    }
    function cells() {
      if (matrix) {
        if (!p) return <>{players.map((to, i) => count(events.filter(e => e.a === "attack" && actor(e) === to), i))}<td /></>;
        return <>{players.map(to => <Count key={to} peak={pairs.peak}
          label={`Setter ${title} → Attacker ${name(to)}`} items={pairs.cells.get(JSON.stringify([p, to])) ?? []} seek={seek} />)}
          {count(events.filter(e => e.a === "set"), players.length)}</>;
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
    return <tr key={p}>
      <th scope="row" title={p ? title : matrix ? definitions["Set pairs"].Attacks : "All players"}>
        <span>{title}</span>
      </th>{cells()}
    </tr>;
  }

  function heading([title, text]: [string, string], i: number) {
    const label = passing && i ? (i % 2 ? "Made" : "Errors") : title;
    return <th key={i} scope="col" rowSpan={passing && !i ? 2 : 1}>
      <button type="button" title={text} aria-label={title}
        onFocus={() => explain(text)} onBlur={() => explain("")} onMouseEnter={() => explain(text)}
        onMouseLeave={() => explain("")} onClick={() => explain(text)}>{label}</button>
    </th>;
  }
  function select(next: View) {
    change(next);
    explain("");
  }
  return <details className="da-stats" open>
    <summary>Statistics</summary>
    {selected && <label className="da-scope">Show
      <select aria-label="Statistics scope" value={selected.id} onChange={event => {
        setScope(event.target.value);
        explain("");
      }}>
        {scopes.map(s => <option value={s.id} key={s.id}>{s.label}</option>)}
      </select>
    </label>}
    {combined && <p>Only matching player names are combined. Unnamed players stay separate by set.</p>}
    <div className="da-tabs" role="tablist" aria-label="Statistics">
      {views.map((tab, i) => <button type="button" role="tab" key={tab} id={id + i}
        aria-selected={view === tab} tabIndex={view === tab ? 0 : -1} aria-controls={id + "panel"}
        onClick={() => select(tab)} onKeyDown={event => {
          const next = event.key === "ArrowLeft" ? (i + views.length - 1) % views.length
            : event.key === "ArrowRight" ? (i + 1) % views.length
            : event.key === "Home" ? 0 : event.key === "End" ? views.length - 1 : -1;
          if (next < 0) return;
          event.preventDefault();
          select(views[next]);
          document.getElementById(id + next)?.focus();
        }}>{tab}</button>)}
    </div>
    <div role="tabpanel" id={id + "panel"} aria-labelledby={id + views.indexOf(view)}>
      {matrix && <>
        <div className="da-pair-key"><b>Setter ↓</b><b>Attacker →</b><span>{pairs.total} {pairs.total === 1 ? "pair" : "pairs"}</span></div>
        <p id={id + "pairs"}>A pair counts when the next touch after a set is an attack in the same rally. Stronger color means more pairs.</p>
      </>}
      {!game.groups.length && <p>No kept rallies in this selection.</p>}
      <div key={view + selected?.id} className="da-scroll" data-matrix={matrix || undefined} data-passing={passing || undefined}>
        <table aria-label={view} aria-describedby={matrix ? id + "pairs" : undefined}>
          <thead><tr><th scope="col" rowSpan={passing ? 2 : 1}>{matrix ? "From" : "By"}</th>
            {passing ? <>{heading(columns[0], 0)}<th colSpan={2} scope="colgroup">Digs</th>
              <th colSpan={2} scope="colgroup">Receives</th></> : columns.map(heading)}
          </tr>{passing && <tr>{columns.slice(1).map((column, i) => heading(column, i + 1))}</tr>}</thead>
          <tbody>{rows.map(row)}</tbody><tfoot>{row("")}</tfoot>
        </table>
      </div>
      <p role="tooltip">{tip || (matrix ? "Totals include unpaired sets and attacks. Select a count to replay each set or attack."
        : "Select a heading for its definition or a count to jump to the play.")}</p>
      {game.groups.some(g => g.replayed) && <p>Replayed rallies are excluded from statistics.</p>}
    </div>
  </details>;
});
