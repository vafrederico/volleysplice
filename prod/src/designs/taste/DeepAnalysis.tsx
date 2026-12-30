import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { ReadyDesignReview } from "../useDesignReview";
import type { Prototype } from "./index";
import { applyReview, type ReplayData } from "@/lib/on-device/replay";
import { readReplay, updateReplay } from "@/lib/project-store";
import { trackingVersion } from "@/lib/on-device/tracking-cache";
import { actionLabel, clock, playerName, reviewedPlan, summarize, type Names } from "./replay-model";
import { prepareAnalysisDownload } from "@/lib/offline-app";
import { advanceReplayProgress, startReplayProgress, type ReplayStep } from "@/lib/on-device/replay-progress";
import { ReplayProgress } from "./ReplayProgress";
import { ReplayStats } from "./ReplayStats";
import "./deep-analysis.css";

type Saved = { key: string; data: ReplayData; size: number };
const defaults = { boxes: true, ball: true, traces: false, contactOnly: false, side: "", setter: "", attacker: "" };
function useAnalysis(state: Prototype, review: ReadyDesignReview) {
  const plan = useMemo(() => reviewedPlan(state), [state.provenance, state.reviewQueue, state.gameStart, state.gameEnd,
    state.activeScoreTracking]);
  const instance = review.projectInstanceId;
  const [size, setSize] = useState(0);
  const key = plan ? JSON.stringify([instance, trackingVersion, "replay-v1", size, plan.start, plan.end, plan.switches]) : "";
  const [saved, setSaved] = useState<Saved>();
  const [loading, setLoading] = useState(true);
  const [names, setNames] = useState<Names>({});
  const [options, setOptions] = useState(defaults);
  const [error, setError] = useState("");
  const [job, setJob] = useState<ReplayStep[]>();
  const [notice, setNotice] = useState("");
  const current = useRef<AbortController | null>(null);
  const file = review.sourceFile;
  useEffect(() => {
    let live = true;
    setLoading(true);
    setOptions(defaults);
    setNames({});
    setSaved(undefined);
    setSize(0);
    if (!instance) { setLoading(false); return; }
    void Promise.all([readReplay<Saved>(instance, "result"), readReplay<Names>(instance, "names")])
      .then(([result, labels]) => {
        if (live) { setSaved(result); setSize(result?.size ?? 0); setNames(labels ?? {}); }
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
  const game = useMemo(() => plan && saved?.key === key
    ? summarize(applyReview(plan, saved.data)) : undefined, [saved, key, plan]);

  async function run() {
    if (!plan || !file || current.current || loading) return;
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
      setJob(startReplayProgress(performance.now()));
      const { processReplay } = await import("@/lib/on-device/replay-processing");
      signal.throwIfAborted();
      const result = await processReplay(file, instance, plan, signal, (stage, progress, label) => {
        const now = performance.now();
        if (!signal.aborted) setJob(previous => previous && advanceReplayProgress(previous, now, stage, progress, label));
      }, undefined, size || undefined);
      signal.throwIfAborted();
      const next = { key, size, data: result };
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
  return { plan, game, size, setSize, names, rename, options, setOptions, error, job, run, loading, notice,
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
        {group.events.map((e, j) => <button type="button" key={j} aria-current={events[active] === e || undefined}
          onClick={() => seek(e.f)} data-side={e.side}>
          <time>{clock(e.f)}</time><span>{actionLabel[e.a]}</span><b>{playerName(names, e.p)}</b><span>{e.side}</span>
        </button>)}
      </div>)}
    </div>
  </section>;
}

function Controls({ analysis }: { analysis: Analysis }) {
  const { game, options, names, rename, setOptions } = analysis;
  const toggle = (key: "boxes" | "ball" | "traces" | "contactOnly", label: string) =>
    <label><input type="checkbox" checked={options[key]}
      onChange={e => setOptions({ ...options, [key]: e.target.checked })} />{label}</label>;
  const filter = (key: "setter" | "attacker", label: string) =>
    <label>{label}<select value={options[key]} onChange={e => setOptions({ ...options, [key]: e.target.value })}>
      <option value="">All</option>
      {key === "attacker" && <option value="-">No attack</option>}
      {game!.players.map(p => <option key={p} value={p}>{playerName(names, p)}</option>)}
    </select></label>;
  return <>
    <div className="da-toggles">
      {toggle("boxes", "Player boxes")}{toggle("ball", "Ball trail")}{toggle("traces", "Set traces")}
      {options.boxes && toggle("contactOnly", "Contact only")}
    </div>
    {options.traces && <div className="da-filters">
      <label>Side<select value={options.side} onChange={e => setOptions({ ...options, side: e.target.value })}>
        <option value="">Both</option><option value="near">Near</option><option value="far">Far</option>
      </select></label>
      {filter("setter", "Setter")}{filter("attacker", "Attacker")}
    </div>}
    <details className="da-names"><summary>Player names</summary>
      {game!.players.map(p => <label key={p}>{p}
        <input aria-label={"Name for player " + p} placeholder={"Player " + p} maxLength={32}
          value={names[p] ?? ""} onChange={e => rename(p, e.target.value)} /></label>)}
    </details>
  </>;
}

export function DeepAnalysis() {
  const analysis = useReplay()!;
  const { plan, job, game, run, cancel, loading, stale, connected, error, names, seek } = analysis;
  if (!plan) return null;
  return <details className="da-panel" open>
    <summary>Deep analysis</summary>
    <div className="da-content">
      {error && <p role="alert">{error}</p>}
      {!loading && !job && connected && <div className="da-filters">
        <label>Players per team <select disabled={!!analysis.notice} value={analysis.size} onChange={e => analysis.setSize(Number(e.target.value))}>
          <option value={0}>Detect automatically</option>
          {[2, 3, 4, 6].map(n => <option key={n} value={n}>{n}</option>)}
        </select></label>
      </div>}
      {loading ? <p role="status">Checking saved analysis…</p> : game ? <>
        <p>{game.players.length} estimated player identities. Check close calls on video.</p>
        <Controls analysis={analysis} />
        <ReplayStats game={game} names={names} seek={seek} />
        <Actions analysis={analysis} />
      </> : job ? <>
        <ReplayProgress steps={job} duration={plan.end - plan.start} />
        <button type="button" disabled={job.at(-1)?.status === "running"} onClick={cancel}>Cancel</button>
      </> : <>
        <p role="status">{analysis.notice || (!connected ? "Reconnect the source video to analyze these rallies." : stale
          ? "The analysis window, lineup or court assignments changed. Update the estimates to match."
          : "Analyze the full game on this device and show results for kept rallies.")}</p>
        <button type="button" className="td-primary-button" disabled={!connected || !!analysis.notice} onClick={run}>
          {stale ? "Update analysis" : "Process video"}
        </button>
      </>}
    </div>
  </details>;
}

export function ActionMarkers({ start, end }: { start: number; end: number }) {
  const analysis = useReplay();
  const rail = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const game = analysis?.game;
  useEffect(() => {
    if (!rail.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(rail.current);
    return () => observer.disconnect();
  }, [game]);
  const events = useMemo(() => game?.events.filter(e => e.f >= start && e.f < end) ?? [], [game, start, end]);
  if (!analysis || !game) return null;
  const { names, seek, time } = analysis;
  let lastEdge = -Infinity;
  return <div ref={rail} className="da-markers" role="group" aria-label="Action markers">
    {events.map((e,i) => {
      const label = actionLabel[e.a], name = playerName(names, e.p);
      const title = label + " · " + name + " · " + e.side + " · " + clock(e.f);
      const ratio = (e.f - start) / (end - start);
      const size = Math.min(64, Math.max(label.length, name.length) * 6 + 6);
      const x = width * ratio;
      const left = Math.max(0, Math.min(width - size, x - size / 2));
      const dense = left < lastEdge;
      if (!dense) lastEdge = left + size;
      const active = time >= e.f && time < Math.min(e.f + 1, events[i + 1]?.f ?? end);
      return <button key={i} type="button" title={title} aria-label={title} data-side={e.side}
        style={{ left: ratio * 100 + "%" }} aria-current={active || undefined}
        data-dense={dense || undefined} onClick={() => seek(e.f)}>
        <span style={{ left: 4 + left - x, width: size }}>{label}<small>{name}</small></span>
      </button>;
    })}
  </div>;
}
