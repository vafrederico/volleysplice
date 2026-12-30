import { createContext, memo, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { ReadyDesignReview } from "../useDesignReview";
import type { Prototype } from "./index";
import { applyReview, playersAt, playerSide, withPlayerOverrides, type BoxVisibility, type Contact, type ReplayData } from "@/lib/on-device/replay";
import { readReplay, updateReplay } from "@/lib/project-store";
import { trackingVersion } from "@/lib/on-device/tracking-cache";
import { actionLabel, clock, hasPendingReview, playerName, reviewedPlan, statisticsScopes, summarize, type Names } from "./replay-model";
import { replayAdapter } from "@/lib/on-device/replay-support";
import { prepareAnalysisDownload } from "@/lib/offline-app";
import { replayRange, replayTimer, replayWork, type ReplayJob } from "@/lib/on-device/replay-estimate";
import { readTimings, replayTimingKey, saveTimings, timingsFor } from "@/lib/on-device/replay-history";
import { ReplayProgress } from "./ReplayProgress";
import { placeMarkers } from "./replay-markers";
import { ReplayStats } from "./ReplayStats";
import { playerDirectory } from "./replay-names";
import "./deep-analysis.css";

type Saved = { key: string; data: ReplayData; size: number; sizes?: Record<number, number>; runId?: string };
type Overrides = { runId: string; players: Record<string, string> };
const defaults = { boxes: true, ball: true, traces: false, boxVisibility: "play" as BoxVisibility,
  wholeGameTraces: false, side: "", setter: "", attacker: "" };
const precision = (adapter: GPUAdapter) => adapter.features.has("shader-f16") ? "fp16" : "fp32";

function useAnalysis(state: Prototype, review: ReadyDesignReview) {
  const plan = useMemo(() => reviewedPlan(state), [state.provenance, state.reviewQueue, state.gameStart, state.gameEnd,
    state.activeScoreTracking, state.recordings]);
  const instance = review.projectInstanceId;
  const [size, setSize] = useState(0);
  const [sizes, setSizes] = useState<Record<number, number>>({});
  // Keep single-video results compatible. Joined projects previously used
  // the first file's clock, even if the next file had a different rate.
  const key = plan ? JSON.stringify([instance, trackingVersion, state.recordings?.length ? "replay-joined-v2" : "replay-v1",
    size, plan.start, plan.end, plan.switches, ...(plan.matches?.map(m => [m, sizes[m.number] || 0]) ?? [])]) : "";
  const [saved, setSaved] = useState<Saved>();
  const [loading, setLoading] = useState(true);
  const [names, setNames] = useState<Names>({});
  const [overrides, setOverrides] = useState<Overrides>();
  const [options, setOptions] = useState(defaults);
  const [scope, setScope] = useState("all");
  const scopes = useMemo(() => statisticsScopes(state.activeScoreTracking, state.gameStart, state.gameEnd),
    [state.activeScoreTracking, state.gameStart, state.gameEnd]);
  const [error, setError] = useState("");
  const [job, setJob] = useState<ReplayJob>();
  const timingKey = replayTimingKey(review);
  const [notice, setNotice] = useState("");
  const current = useRef<AbortController | null>(null);
  const file = review.sourceFile;
  useEffect(() => {
    let live = true;
    setLoading(true);
    setScope("all");
    setOptions(defaults);
    setNames({});
    setOverrides(undefined);
    setSaved(undefined);
    setSize(0);
    setSizes({});
    if (!instance) { setLoading(false); return; }
    void Promise.all([readReplay<Saved>(instance, "result"), readReplay<Names>(instance, "names"),
      readReplay<Overrides>(instance, "actionPlayers")])
      .then(([result, labels, corrections]) => {
        if (!live) return;
        setSaved(result);
        setSize(result?.size ?? 0);
        setSizes(result?.sizes ?? {});
        setNames(labels ?? {});
        setOverrides(corrections);
      }).catch(() => { if (live) setError("Local storage is unavailable. Results may only last until you close this page."); })
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [instance]);
  useEffect(() => {
    setJob(undefined);
    setNotice("");
    setError("");
    return () => { current.current?.abort(); current.current = null; };
  }, [key, file]);
  // Boundary, keep/remove and scoring edits only regroup saved predictions.
  const reviewed = useMemo(() => plan && saved?.key === key
    ? applyReview(plan, saved.data) : undefined, [saved, key, plan]);
  // Previously saved results have no run ID. New runs can reuse the same
  // settings while producing different contact indices.
  const runId = saved?.runId ?? saved?.key;
  const game = useMemo(() => reviewed && summarize(overrides && overrides.runId === runId
    ? withPlayerOverrides(reviewed, overrides.players) : reviewed), [reviewed, overrides, runId]);
  const directory = useMemo(() => playerDirectory(game, scopes, names), [game, scopes, names]);
  const identities = useMemo(() => directory.identities(), [directory]);
  // A rename can split or combine previously selected trace filters.
  useEffect(() => {
    setOptions(previous => {
      const setter = identities.labels.has(previous.setter) ? previous.setter : "";
      const attacker = previous.attacker === "-" || identities.labels.has(previous.attacker) ? previous.attacker : "";
      return setter === previous.setter && attacker === previous.attacker ? previous : { ...previous, setter, attacker };
    });
  }, [identities]);

  const correctPlayer = useCallback((event: Contact, player: string) => {
    if (!runId) return;
    const original = event.originalPlayer ?? event.p;
    const edit = (previous?: Overrides): Overrides => {
      const players = previous?.runId === runId ? { ...previous.players } : {};
      if (player === original) delete players[event.id];
      else players[event.id] = player;
      return { runId, players };
    };
    setOverrides(edit);
    if (instance) void updateReplay<Overrides>(instance, "actionPlayers", edit)
      .catch(() => setError("Player corrections could not be saved on this device."));
  }, [instance, runId]);

  async function run() {
    if (!plan || !file || current.current || loading) return;
    const controller = new AbortController();
    current.current = controller;
    const { signal } = controller;
    setError("");
    try {
      setNotice("Checking device support...");
      const adapter = await replayAdapter();
      signal.throwIfAborted();
      setNotice("");
      if (import.meta.env.PROD && !await prepareAnalysisDownload(signal, message => {
        if (!signal.aborted) setNotice(message);
      })) return;
      signal.throwIfAborted();
      setNotice("");
      const timer = replayTimer(replayWork(plan, size, sizes), timingsFor(timingKey + precision(adapter)), performance.now());
      setJob(timer.initial);
      const { processReplay } = await import("@/lib/on-device/replay-processing");
      signal.throwIfAborted();
      const result = await processReplay(file, instance, plan, signal, (...args) => {
        if (!signal.aborted) setJob(timer.update(performance.now(), ...args));
      }, undefined, plan.matches ? sizes : size || undefined);
      signal.throwIfAborted();
      const next = { key, size, sizes, data: result, runId: crypto.randomUUID() };
      setJob(timer.update(performance.now(), "save", 0.5));
      if (instance) await updateReplay(instance, "result", () => next).catch(() => {
        if (!signal.aborted) setError("Results are visible but could not be saved. Check your browser storage.");
      });
      signal.throwIfAborted();
      const timings = timer.finish(performance.now());
      saveTimings((result.matches ?? [result]).flatMap((item, i) => {
        const actual = item.inference?.profile.posePrecision;
        return actual && timings[i] ? [{ key: timingKey + actual, timing: timings[i] }] : [];
      }));
      setSaved(next);
      setOptions(defaults);
    } catch (cause) {
      if (!signal.aborted) setError(cause instanceof Error ? cause.message : "Processing failed. Try again.");
    } finally {
      if (current.current === controller) { current.current = null; setNotice(""); setJob(undefined); }
    }
  }
  function rename(id: string, value: string) {
    setNames(previous => ({ ...previous, [id]: value }));
    if (instance) void updateReplay<Names>(instance, "names", previous => ({ ...previous, [id]: value }))
      .catch(() => setError("Player names could not be saved on this device."));
  }
  return { plan, game, size, setSize, sizes, setSizes, timingKey, names, rename, correctPlayer, options, setOptions, error, job, run, loading, notice,
    directory, identities, scopes, scope, setScope, pendingReview: !plan && hasPendingReview(state),
    legacyRoster: !!game && !game.matches && !saved?.data.inference?.rosterSource,
    connected: !!file, stale: !!saved && !game, cancel: () => current.current?.abort(),
    seek: (event: Contact, lead = 0) => {
      state.setFinalPreview(false);
      state.selectClip(event.rally, event.f - lead);
    }, time: state.playhead };
}

type Analysis = ReturnType<typeof useAnalysis>;
const Context = createContext<Analysis | null>(null);
export const useReplay = () => useContext(Context);

export function AnalysisProvider({ state, review, children }: { state: Prototype; review: ReadyDesignReview; children: ReactNode }) {
  const value = useAnalysis(state, review);
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

const ActionPlayer = memo(function ActionPlayer({ event, players, sides, names, correctPlayer }: {
  event: Contact;
} & Pick<ReplayData, "players" | "sides"> & Pick<Analysis, "names" | "correctPlayer">) {
  const original = event.originalPlayer ?? event.p;
  const action = actionLabel[event.a] + " at " + clock(event.f);
  const restore = "Undo player change for " + action + " — restore " + playerName(names, original);
  return <>
    <label className="da-action-player">
      <b aria-hidden="true">{playerName(names, event.p)}</b>
      <svg aria-hidden="true" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="m3 6 5 5 5-5" />
      </svg>
      <select aria-label={"Player for " + action} value={event.p} onChange={e => correctPlayer(event, e.target.value)}>
        {original.startsWith("?") && <option value={original}>Unknown</option>}
        {players.map(p => <option key={p} value={p}
          disabled={event.a === "serve" && playerSide(sides, p, event.f) !== event.side}>
          {playerName(names, p)}{playerName(names, p) !== p && " (" + p + ")"}
        </option>)}
      </select>
    </label>
    {event.originalPlayer && <button type="button" className="da-action-undo" title={restore} aria-label={restore}
      onClick={() => correctPlayer(event, original)}>
      <svg aria-hidden="true" width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor"
        strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M6 2 2 6l4 4M2 6h8a4 4 0 0 1 0 8H8" />
      </svg>
    </button>}
  </>;
});

function Actions({ analysis, seek }: { analysis: Analysis; seek: Analysis["seek"] }) {
  const { game, time, directory } = analysis;
  const list = useRef<HTMLDivElement>(null);
  const events = game!.events;
  const index = events.findIndex(e => e.f > time);
  const active = (index < 0 ? events.length : index) - 1;
  useEffect(() => {
    const root = list.current;
    const row = root?.querySelector<HTMLElement>("[aria-current]");
    if (!root || !row) return;
    if (row.offsetTop < root.scrollTop || row.offsetTop + row.offsetHeight > root.scrollTop + root.clientHeight)
      root.scrollTop = row.offsetTop - root.clientHeight / 3;
  }, [active]);
  return <section aria-label="Actions">
    <strong>Actions · {events.length}</strong>
    <div ref={list} className="da-actions">
      {!events.length && <p>No contacts detected in the kept rallies.</p>}
      {game!.groups.map((group, i) => <div key={i}>
        <small>Rally {i + 1} · {clock(group.start)}{group.replayed && " · Replay"}</small>
        {group.events.map(e => <div className="da-action-row" key={e.id} aria-current={events[active] === e || undefined}
          data-side={e.side}>
          <button type="button" className="da-action-seek" onClick={() => seek(e)}>
            <time>{clock(e.f)}</time><span>{actionLabel[e.a]}</span>
          </button>
          <ActionPlayer event={e} names={directory.at(e.f).names} players={playersAt(game!, e.f)} sides={game!.sides} correctPlayer={analysis.correctPlayer} />
          <span>{e.side}</span>
        </div>)}
      </div>)}
    </div>
  </section>;
}

function OverlaySettings({ label, enabled, onChange, children }: {
  label: string; enabled: boolean; onChange: (enabled: boolean) => void; children?: ReactNode;
}) {
  const [expanded, setExpanded] = useState(true);
  return <div role="group" aria-label={label}>
    <label><input type="checkbox" checked={enabled} onChange={e => onChange(e.target.checked)} />{label}</label>
    {enabled && children && <>
      <button type="button" className="da-disclosure" aria-label={label + " settings"}
        aria-expanded={expanded} onClick={() => setExpanded(!expanded)} />
      {expanded && <div className="da-suboptions da-filters">{children}</div>}
    </>}
  </div>;
}

function Controls({ analysis }: { analysis: Analysis }) {
  const { options, names, rename, setOptions, directory, identities } = analysis;
  const [editing, setEditing] = useState("");
  const choice = directory.choices.find(c => c.id === editing) ?? directory.choices[0];
  const toggle = (key: "boxes" | "ball" | "traces") => ({
    enabled: options[key], onChange: (enabled: boolean) => setOptions({ ...options, [key]: enabled }),
  });
  const filter = (key: "setter" | "attacker", label: string) =>
    <label>{label}<select value={options[key]} onChange={e => setOptions({ ...options, [key]: e.target.value })}>
      <option value="">All</option>
      {key === "attacker" && <option value="-">No attack</option>}
      {[...identities.labels].map(([id, name]) => <option key={id} value={id}>{name}</option>)}
    </select></label>;
  return <>
    <div className="da-toggles">
      <OverlaySettings label="Player boxes" {...toggle("boxes")}>
        <label>Show<select value={options.boxVisibility}
          onChange={e => setOptions({ ...options, boxVisibility: e.target.value as BoxVisibility })}>
          <option value="always">Always</option>
          <option value="play">Only during play</option>
          <option value="contact">Only during contact</option>
        </select></label>
      </OverlaySettings>
      <OverlaySettings label="Ball trail" {...toggle("ball")} />
      <OverlaySettings label="Set traces" {...toggle("traces")}>
        <label>Range<select value={options.wholeGameTraces ? "game" : "current"}
          onChange={e => setOptions({ ...options, wholeGameTraces: e.target.value === "game" })}>
          <option value="current">Up to current time</option>
          <option value="game">Whole game</option>
        </select></label>
        <label>Side<select value={options.side} onChange={e => setOptions({ ...options, side: e.target.value })}>
          <option value="">Both</option><option value="near">Near</option><option value="far">Far</option>
        </select></label>
        {filter("setter", "Setter")}{filter("attacker", "Attacker")}
      </OverlaySettings>
    </div>
    <details className="da-names"><summary>Player names</summary>
      {directory.choices.length > 1 && <>
        <label className="da-scope">Edit names for
          <select value={choice.id} onChange={e => setEditing(e.target.value)}>
            {directory.choices.map(c => <option key={c.id} value={c.id}>{c.label}</option>)}
          </select>
        </label>
        <p>{choice.parent ? "Leave a field blank to use that player’s name for the match." :
          "Use the same name for the same player across sets and matches. Give different players distinct names."}</p>
      </>}
      {choice.players.map(p => <label key={choice.key(p)}>{p}
        <input aria-label={"Name for player " + p} placeholder={(choice.parent && names[choice.parent(p)]?.trim()) || "Player " + p}
          maxLength={32} value={names[choice.key(p)] ?? ""} onChange={e => rename(choice.key(p), e.target.value)} /></label>)}
    </details>
  </>;
}

const processingTime = "Processing can take several minutes, depending on your device’s speed.";

function ProcessingEstimate({ analysis }: { analysis: Analysis }) {
  const { timingKey, plan, size, sizes } = analysis;
  const [history, setHistory] = useState<ReturnType<typeof timingsFor>>([]);
  useEffect(() => {
    const samples = readTimings().filter(sample => sample.key.startsWith(timingKey));
    if (!samples.length) return;
    let live = true;
    void replayAdapter().then(adapter => {
      const key = timingKey + precision(adapter);
      if (live) setHistory(samples.filter(s => s.key === key).map(s => s.timing));
    }).catch(() => { /* Generate handles the support check. */ });
    return () => { live = false; };
  }, [timingKey]);
  const work = useMemo(() => replayWork(plan!, size, sizes), [plan, size, sizes]);
  const range = useMemo(() => replayRange(work, history), [work, history]);
  return range ? <p className="da-estimate"><strong>Estimated processing time</strong> {range}
    {work.some(m => !m.size) && <span>Six-player teams take an extra tracking pass.</span>}</p>
    : <p>{processingTime} We’ll estimate the time remaining once tracking gets underway.</p>;
}
const description = "Track players and the ball, identify actions, and explore statistics from your kept rallies.";
const betaNote = "This is an early version. Results depend on how well it tracks individual players. Larger teams, poor lighting and players blocking one another can reduce accuracy.";

export function MatchInsights({ onSeek }: { onSeek?: () => void }) {
  const analysis = useReplay()!;
  const [open, setOpen] = useState(false);
  const { plan, job, game, run, cancel, loading, stale, connected, error } = analysis;
  // Keep the statistics matrix stable during playback, while seeking with
  // the latest workspace selection and review mode.
  const seekRef = useRef(analysis.seek);
  useLayoutEffect(() => {
    seekRef.current = (event, lead) => {
      onSeek?.();
      analysis.seek(event, lead);
    };
  }, [onSeek, analysis.seek]);
  const seek = useCallback((event: Contact, lead = 0) => seekRef.current(event, lead), []);
  const estimate = open && connected ? <ProcessingEstimate key={analysis.timingKey} analysis={analysis} /> : <p>{processingTime}</p>;
  return <details className="da-panel" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Match Insights <span className="da-beta" title={betaNote}>BETA</span></summary>
    {!plan ? <div className="da-content">
      <p>{description}</p>
      <p>{betaNote}</p>
      <p role="status">{analysis.pendingReview
        ? "Resolve all rallies before generating insights. Choose Keep or Remove for flagged rallies and Near or Far for flagged serves."
        : "Keep at least one rally to generate match insights."}</p>
      <p>{processingTime}</p>
    </div> : <div className="da-content">
      {error && <p role="alert">{error}</p>}
      {!loading && !job && connected && <div className="da-filters">
        {(plan.matches ?? [undefined]).map(m => <label key={m?.number ?? 0}>
          {m ? "Match " + m.number + " players per team" : "Players per team"}
          <select disabled={!!analysis.notice} value={m ? analysis.sizes[m.number] ?? 0 : analysis.size}
            onChange={e => m ? analysis.setSizes({ ...analysis.sizes, [m.number]: Number(e.target.value) })
              : analysis.setSize(Number(e.target.value))}>
            <option value={0}>Detect automatically</option>
            {[2, 3, 4, 6].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>)}
      </div>}
      {loading ? <p role="status">Checking for saved insights…</p> : game && !job ? <>
        {analysis.legacyRoster && <>
          <p role="status">{analysis.notice || (connected
            ? "Saved with older tracking. Updating resets action corrections and may change player letters. Check your saved names afterward."
            : "Reconnect the source video to update player tracking.")}</p>
          {connected && !analysis.notice && estimate}
          <button type="button" disabled={!connected || !!analysis.notice} onClick={run}>Update player tracking</button>
        </>}
        {game.matches ? <p>{game.matches.map(m => "Match " + m.number + " · " + m.players.length / 2 + " per team").join(" / ")}</p> :
        <p>{analysis.size ? "Selected" : "Detected"} {game.players.length / 2} players per team ({game.players.length} total).
          {connected && " Change Players per team above to correct the count."}</p>}
        <Controls analysis={analysis} />
        <ReplayStats game={game} directory={analysis.directory} seek={seek}
          scopes={analysis.scopes} scope={analysis.scope} setScope={analysis.setScope} />
        <Actions analysis={analysis} seek={seek} />
      </> : job ? <>
        {job.match && <strong>Match {job.match.index} of {job.match.total}</strong>}
        <ReplayProgress {...job} duration={job.match?.duration ?? plan.end - plan.start} />
        <button type="button" disabled={job.steps.at(-1)?.status === "running"} onClick={cancel}>Cancel</button>
      </> : <>
        <p role="status">{analysis.notice || (!connected ? "Reconnect the source video to generate match insights." : stale
          ? "Update match insights to reflect changes to the game window, lineup or court assignments."
          : description)}</p>
        {!analysis.notice && <p>{betaNote}</p>}
        {!analysis.notice && estimate}
        <button type="button" className="td-primary-button" disabled={!connected || !!analysis.notice} onClick={run}>
          {stale ? "Update match insights" : "Generate match insights"}
        </button>
      </>}
    </div>}
  </details>;
}

export function ActionMarkers({ start, end, rallyId, vertical, onSeek }: {
  start: number; end: number; rallyId?: string; vertical?: boolean; onSeek?: () => void;
}) {
  const analysis = useReplay();
  const rail = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const game = analysis?.game;
  const directory = analysis?.directory;
  const markers = useMemo(() => game && directory && end > start
    ? game.events.filter(e => e.f >= start && e.f < end && (!rallyId || e.rally === rallyId)).map(e => ({
      event: e, ratio: (e.f - start) / (end - start), player: playerName(directory.at(e.f).names, e.p), action: actionLabel[e.a],
    })) : [], [game, directory, start, end, rallyId]);
  const labeled = !!rallyId && markers.length > 0;
  useLayoutEffect(() => {
    if (!labeled || !rail.current) return;
    setWidth(rail.current.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(rail.current);
    return () => observer.disconnect();
  }, [labeled]);
  const layout = useMemo(() => labeled && game ? placeMarkers(markers, width || 300,
    game.matches?.flatMap(m => m.sides[0][1]) ?? game.sides[0][1]) : null,
    [markers, width, labeled, game]);
  if (!analysis || !markers.length) return null;
  const { seek, time } = analysis;
  return <div ref={rail} className="da-markers" role="group" aria-label="Action markers"
    style={layout ? { height: 40 + layout.depth * 42 } : undefined}>
    {markers.map(({ event: e, ratio, player, action }, i) => {
      const label = layout?.placements[i];
      const title = action + " · " + player + " · " + e.side + " · " + clock(e.f);
      const active = time >= e.f && time < Math.min(e.f + 1, markers[i + 1]?.event.f ?? end);
      return <button key={i} type="button" title={label ? title : undefined} aria-label={title} data-action={e.a}
        style={vertical ? { top: ratio * 100 + "%" }
          : { left: ratio * 100 + "%", height: label ? 13 + label.lane * 21 : undefined }}
        data-above={label?.above} aria-current={active || undefined}
        onPointerDown={event => event.stopPropagation()}
        onClick={event => { event.stopPropagation(); onSeek?.(); seek(e); }}>
        {label && <span style={{ left: 4 + label.offset, width: label.size }}><b>{player}</b>{action}</span>}
      </button>;
    })}
  </div>;
}
