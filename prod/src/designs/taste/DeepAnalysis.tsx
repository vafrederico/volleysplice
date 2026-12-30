import { createContext, memo, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { ReadyDesignReview } from "../useDesignReview";
import type { Prototype } from "./index";
import { applyReview, playersAt, playerSide, withPlayerOverrides, type BoxVisibility, type Contact, type ReplayData } from "@/lib/on-device/replay";
import { readReplay, resetDeepAnalysis, updateReplay } from "@/lib/project-store";
import { readTracking, trackingVersion } from "@/lib/on-device/tracking-cache";
import { downloadBlob } from "@/lib/on-device/export-delivery";
import { comparisonFile } from "./replay-export";
import { actionLabel, clock, hasPendingReview, playerName, reviewedPlan, summarize, type Names } from "./replay-model";
import { prepareAnalysisDownload } from "@/lib/offline-app";
import { advanceReplayProgress, startReplayProgress, type ReplayMatch, type ReplayStep } from "@/lib/on-device/replay-progress";
import { ReplayProgress } from "./ReplayProgress";
import { placeMarkers } from "./replay-markers";
import { ReplayStats } from "./ReplayStats";
import "./deep-analysis.css";

type Saved = { key: string; data: ReplayData; size: number; sizes?: Record<number, number>; runId?: string };
type Overrides = { runId: string; players: Record<string, string> };
const defaults = { boxes: true, ball: true, traces: false, boxVisibility: "play" as BoxVisibility,
  wholeGameTraces: false, side: "", setter: "", attacker: "" };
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
  const [resetting, setResetting] = useState(false);
  const pendingReset = useRef<Promise<void> | null>(null);
  const [names, setNames] = useState<Names>({});
  const [overrides, setOverrides] = useState<Overrides>();
  const [options, setOptions] = useState(defaults);
  const [error, setError] = useState("");
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");
  const [job, setJob] = useState<ReplayStep[]>();
  const [match, setMatch] = useState<ReplayMatch>();
  const [notice, setNotice] = useState("");
  const current = useRef<AbortController | null>(null);
  const file = review.sourceFile;
  useEffect(() => {
    let live = true;
    setLoading(true);
    pendingReset.current = null;
    setResetting(false);
    setOptions(defaults);
    setNames({});
    setOverrides(undefined);
    setSaved(undefined);
    setExportError("");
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
    return () => { live = false; pendingReset.current = null; };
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

  async function reset() {
    if (pendingReset.current || current.current || loading || exporting) return;
    if (!window.confirm("Reset Match Insights for this video? This deletes the saved results, player names and action corrections. Your rally edits, scores and downloaded models will stay.")) return;
    const request = instance ? resetDeepAnalysis(instance) : Promise.resolve();
    pendingReset.current = request;
    setResetting(true);
    try {
      await request;
      if (pendingReset.current !== request) return;
      setSaved(undefined);
      setSize(0);
      setNames({});
      setOverrides(undefined);
      setOptions(defaults);
      setExportError("");
      setError("");
    } catch {
      if (pendingReset.current === request) setError("Couldn’t reset Match Insights. Check browser storage and try again.");
    } finally {
      if (pendingReset.current === request) {
        pendingReset.current = null;
        setResetting(false);
      }
    }
  }

  async function run() {
    if (!plan || !file || current.current || pendingReset.current || loading) return;
    const controller = new AbortController();
    current.current = controller;
    const { signal } = controller;
    setError("");
    try {
      if (import.meta.env.PROD && !await prepareAnalysisDownload(signal, message => {
        if (!signal.aborted) setNotice(message);
      })) return;
      signal.throwIfAborted();
      setNotice("");
      setMatch(undefined);
      setJob(startReplayProgress(performance.now()));
      const { processReplay } = await import("@/lib/on-device/replay-processing");
      signal.throwIfAborted();
      const result = await processReplay(file, instance, plan, signal, (stage, progress, label, section) => {
        const now = performance.now();
        if (section && stage === "models" && !signal.aborted) setMatch(section);
        if (!signal.aborted) setJob(previous => previous && advanceReplayProgress(previous, now, stage, progress, label));
      }, undefined, plan.matches ? sizes : size || undefined);
      signal.throwIfAborted();
      const next = { key, size, sizes, data: result, runId: crypto.randomUUID() };
      const now = performance.now();
      setJob(previous => previous && advanceReplayProgress(previous, now, "save", 0.5));
      if (instance) await updateReplay(instance, "result", () => next).catch(() => {
        if (!signal.aborted) setError("Results are visible but could not be saved. Check your browser storage.");
      });
      signal.throwIfAborted();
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
  async function exportAnalysis() {
    if (!plan || !game || !saved || exporting) return;
    setExporting(true);
    setExportError("");
    try {
      const cache = instance ? await readTracking(instance, plan).catch(() => undefined) : undefined;
      const file = await comparisonFile({ data: saved.data, game, plan, names, requestedTeamSize: saved.size,
        people: cache?.people });
      downloadBlob(file, file.name);
    } catch {
      setExportError("Couldn’t prepare the Match Insights export. Try again or free up browser memory.");
    } finally {
      setExporting(false);
    }
  }
  return { plan, game, size, setSize, sizes, setSizes, match, names, rename, correctPlayer, options, setOptions, error, job, run, loading, notice,
    exportAnalysis, exporting, exportError, reset, resetting, pendingReview: !plan && hasPendingReview(state),
    legacyRoster: !!game && !game.matches && !saved?.data.inference?.rosterSource,
    connected: !!file, stale: !!saved && !game, cancel: () => current.current?.abort(),
    seek: (time: number) => { state.setFinalPreview(false); state.setPlayhead(time); }, time: state.playhead };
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

function Actions({ analysis }: { analysis: Analysis }) {
  const { game, time, seek, names } = analysis;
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
          <button type="button" className="da-action-seek" onClick={() => seek(e.f)}>
            <time>{clock(e.f)}</time><span>{actionLabel[e.a]}</span>
          </button>
          <ActionPlayer event={e} names={names} players={playersAt(game!, e.f)} sides={game!.sides} correctPlayer={analysis.correctPlayer} />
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
  const { game, options, names, rename, setOptions } = analysis;
  const toggle = (key: "boxes" | "ball" | "traces") => ({
    enabled: options[key], onChange: (enabled: boolean) => setOptions({ ...options, [key]: enabled }),
  });
  const filter = (key: "setter" | "attacker", label: string) =>
    <label>{label}<select value={options[key]} onChange={e => setOptions({ ...options, [key]: e.target.value })}>
      <option value="">All</option>
      {key === "attacker" && <option value="-">No attack</option>}
      {game!.players.map(p => <option key={p} value={p}>{playerName(names, p)}</option>)}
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
      {game!.players.map(p => <label key={p}>{p}
        <input aria-label={"Name for player " + p} placeholder={"Player " + p} maxLength={32}
          value={names[p] ?? ""} onChange={e => rename(p, e.target.value)} /></label>)}
    </details>
  </>;
}

const processingTime = "Processing can take several minutes, depending on your device’s speed.";

export function MatchInsights() {
  const analysis = useReplay()!;
  const { plan, job, game, run, cancel, loading, stale, connected, error, names, seek } = analysis;
  return <details className="da-panel">
    <summary>Match Insights</summary>
    {!plan ? <div className="da-content">
      <p role="status">{analysis.pendingReview
        ? "Resolve all rallies before generating insights. In the Rallies tab, choose Keep or Remove for flagged rallies and Near or Far for flagged serves."
        : "Keep at least one rally to generate match insights."}</p>
      <p>{processingTime}</p>
    </div> : <div className="da-content">
      {error && <p role="alert">{error}</p>}
      {!loading && !analysis.resetting && !job && connected && <div className="da-filters">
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
      {analysis.resetting ? <p role="status">Resetting Match Insights…</p> :
        loading ? <p role="status">Checking for saved insights…</p> : game && !job ? <>
        {analysis.legacyRoster && <>
          <p role="status">{analysis.notice || (connected
            ? "Saved with older tracking. Updating resets action corrections and may change player letters. Check your saved names afterward."
            : "Reconnect the source video to update player tracking.")}</p>
          {connected && !analysis.notice && <p>{processingTime}</p>}
          <button type="button" disabled={!connected || !!analysis.notice} onClick={run}>Update player tracking</button>
        </>}
        {game.matches ? <p>{game.matches.map(m => "Match " + m.number + " · " + m.players.length / 2 + " per team").join(" / ")}</p> :
        <p>{analysis.size ? "Selected" : "Detected"} {game.players.length / 2} players per team ({game.players.length} total).
          {connected && " Change Players per team above to correct the count."}</p>}
        <Controls analysis={analysis} />
        <ReplayStats game={game} names={names} seek={seek} />
        <Actions analysis={analysis} />
        <button type="button" disabled={analysis.exporting} onClick={analysis.exportAnalysis}>
          {analysis.exporting ? "Preparing export…" : "Export match insights"}
        </button>
        {analysis.exportError ? <p role="alert">{analysis.exportError}</p> :
          <p>For Rally Replay comparison. Includes player names and tracking data. Video and audio stay out of the file.</p>}
      </> : job ? <>
        {analysis.match && <strong>Match {analysis.match.index} of {analysis.match.total}</strong>}
        <ReplayProgress steps={job} duration={analysis.match?.duration ?? plan.end - plan.start} />
        <button type="button" disabled={job.at(-1)?.status === "running"} onClick={cancel}>Cancel</button>
      </> : <>
        <p role="status">{analysis.notice || (!connected ? "Reconnect the source video to generate match insights." : stale
          ? "Update match insights to reflect changes to the game window, lineup or court assignments."
          : "Track players and the ball, review actions, and see statistics for kept rallies.")}</p>
        {!analysis.notice && <p>{processingTime}</p>}
        <button type="button" className="td-primary-button" disabled={!connected || !!analysis.notice} onClick={run}>
          {stale ? "Update match insights" : "Generate match insights"}
        </button>
      </>}
      {!loading && !analysis.resetting && !job && (game || stale) &&
        <button type="button" disabled={!!analysis.notice || analysis.exporting} onClick={analysis.reset}>
          Reset match insights for this video
        </button>}
    </div>}
  </details>;
}

export function ActionMarkers({ start, end, rallyId }: { start: number; end: number; rallyId?: string }) {
  const analysis = useReplay();
  const rail = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const game = analysis?.game;
  const names = analysis?.names;
  const markers = useMemo(() => game && names && end > start
    ? game.events.filter(e => e.f >= start && e.f < end && (!rallyId || e.rally === rallyId)).map(e => ({
      event: e, ratio: (e.f - start) / (end - start), player: playerName(names, e.p), action: actionLabel[e.a],
    })) : [], [game, names, start, end, rallyId]);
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
        style={{ left: ratio * 100 + "%", height: label ? 13 + label.lane * 21 : undefined }}
        data-above={label?.above} aria-current={active || undefined}
        onPointerDown={event => event.stopPropagation()}
        onClick={event => { event.stopPropagation(); seek(e.f); }}>
        {label && <span style={{ left: 4 + label.offset, width: label.size }}><b>{player}</b>{action}</span>}
      </button>;
    })}
  </div>;
}
