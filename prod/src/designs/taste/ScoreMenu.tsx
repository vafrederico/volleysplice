import {
  useRef,
  useState,
  useLayoutEffect,
  useMemo,
  useEffect,
  useEffectEvent,
} from "react";
import { ScoreOverlay } from "@/components/ScoreOverlay";
import { preferredBoardStyle, rememberBoardStyle } from "@/lib/board-preferences";
import { browserDraftStorage } from "@/lib/review-draft-persistence";
import {
  scoreContext,
  defaultBoardStyle,
  initialMatch,
  isMissingAnchor,
  lowContrast,
  type ScoreChange,
} from "@/lib/score-changes";
import { deriveScoreAt } from "@/lib/score-tracking";
import type { Prototype } from "./index";
import "./score-menu.css";

type Page = ScoreChange["kind"] | "menu" | "history" | "appearance" | "replace";
export type ScoreRequest = { page: Page; change?: ScoreChange };
const titles = {
  match: "Start new match",
  set: "Start new set",
  correction: "Correct score",
  menu: "Scoreboard",
  history: "Score changes",
  appearance: "Team names & appearance",
  replace: "Replace with correction",
};
const time = (t: number) =>
  Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const points = (c: Pick<ScoreChange, "team1Score" | "team2Score">) =>
  c.team1Score + "–" + c.team2Score;
export const describe = (c: ScoreChange) =>
  c.kind === "match"
    ? c.team1Name + " vs " + c.team2Name + " · " + points(c)
    : c.kind === "set"
      ? "New set · " + points(c)
      : "Correction · " + points(c);

export function ScoreMenu({
  state,
  rally,
}: {
  state: Prototype;
  rally: boolean;
}) {
  const trigger = useRef<HTMLButtonElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [width, setWidth] = useState(0);
  const frame = useRef<HTMLDivElement>(null);
  const [invalid, setInvalid] = useState<Record<string, string>>({});
  const [heightRatio, setHeightRatio] = useState(0);
  const resetStyle = useRef(false);
  useLayoutEffect(() => {
    const el = frame.current;
    if (!el?.parentElement) return;
    const container = el.parentElement;
    const resize = () => {
      const { clientWidth: w, clientHeight: h } = container;
      if (!w || !h) return;
      const scale = Math.min(w / state.width, h / state.height);
      el.style.width = state.playbackAvailable
        ? scale * state.width + "px"
        : "100%";
      el.style.height = state.playbackAvailable
        ? scale * state.height + "px"
        : "100%";
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    return () => observer.disconnect();
  }, [state.width, state.height, state.playbackAvailable]);
  const [page, setPage] = useState<Page>("menu");
  const [at, setAt] = useState(0);
  const [draft, setDraft] = useState<ScoreChange>();
  const [assignment, setAssignment] = useState("");
  const [saved, setSaved] = useState(false);
  useEffect(() => {
    if (!saved) return;
    const timer = window.setTimeout(() => setSaved(false), 5000);
    return () => window.clearTimeout(timer);
  }, [saved]);
  // A later edit must never turn the score toast into an undo for a different action.
  const lastSave = useRef<typeof state.workingDraft>(null);
  useLayoutEffect(() => {
    if (!saved) lastSave.current = null;
    else if (lastSave.current && lastSave.current !== state.workingDraft)
      setSaved(false);
    else lastSave.current = state.workingDraft;
  }, [saved, state.workingDraft]);
  const source = state.activeScoreTracking;
  const changes = source.scoreChanges ?? [];
  const ordered = state.reviewQueue.ordered;
  const all = [
    ...(changes.some((c) => c.timestamp === 0) ? [] : [initialMatch(source)]),
    ...changes,
  ].sort((a, b) => a.timestamp - b.timestamp);
  const target = ordered.find((c) => at === 0 || c.start === at);
  const old = all.find((c) => c.timestamp === at);
  const index = target ? ordered.indexOf(target) : -1;
  const ctx = useMemo(() => scoreContext(source, at), [source, at]);
  const before = useMemo(
    () => scoreContext(source, at - 0.000001),
    [source, at],
  );
  const current = useMemo(() => deriveScoreAt(source, at), [source, at]);
  const next = all.find((c) => c.timestamp > at);
  const editing = !!draft && page !== "appearance";
  const style = draft?.style ?? defaultBoardStyle;
  const replace = (change: ScoreChange) =>
    [
      ...changes.filter(
        (c) => c.id !== change.id && c.timestamp !== change.timestamp,
      ),
      change,
    ].sort((a, b) => a.timestamp - b.timestamp);
  const preview = draft ? { ...source, scoreChanges: replace(draft) } : source;
  const view = draft ? scoreContext(preview, at) : ctx;
  const shown = state.scoreEnabled && state.previewScoreOverlay;
  const request = state.scoreRequest;
  function close() {
    setDraft(undefined);
    state.setScoreRequest(null);
    dialog.current?.close();
  }
  // Only a new request should initialize a form. Score or playback updates
  // while it is open must leave the user's draft and target intact.
  const open = useEffectEvent((action: Page, event?: ScoreChange) => {
    state.setPlaying(false);
    setSaved(false);
    setAssignment("");
    resetStyle.current = false;
    setInvalid({});
    const focus = rally
      ? state.selected
      : ordered.find((c) => c.end > state.playhead);
    const t =
      event?.timestamp ??
      (focus === ordered[0] && focus ? 0 : (focus?.start ?? state.playhead));
    if (!event && !focus && action === "correction") action = "menu";
    const existing = all.find((c) => c.timestamp === t);
    const context = scoreContext(source, t);
    const prev = scoreContext(source, t - 0.000001);
    const score = deriveScoreAt(source, t);
    setAt(t);
    if (event) {
      const clipId =
        event.rallyId ??
        ordered.find((c) => !event.timestamp || c.start === event.timestamp)
          ?.id;
      if (clipId) state.selectClip(clipId);
      state.setPlayhead(event.timestamp || ordered[0]?.start || 0);
    }
    if (action === "correction" && existing) action = existing.kind;
    else if (action === "replace") action = "correction";
    if (
      action === "correction" &&
      !existing &&
      focus &&
      ordered.filter((c) => Math.round(c.start * 1000) === Math.round(t * 1000))
        .length > 1
    )
      action = "menu";
    setPage(action);
    const base = {
      id: existing?.id ?? crypto.randomUUID(),
      timestamp: t,
      rallyId: focus?.id,
      team1Score: 0,
      team2Score: 0,
    };
    if (action === "appearance") setDraft(context.match);
    else if (existing?.kind === action) setDraft(existing);
    else if (action === "match")
      setDraft({
        ...base,
        kind: action,
        team1Name: "",
        team2Name: "",
        style: preferredBoardStyle(browserDraftStorage()),
        nearTeam: 1,
        team1Sets: 0,
        team2Sets: 0,
        trackSets: false,
      });
    else if (action === "set")
      setDraft({
        ...base,
        kind: action,
        nearTeam: prev.nearTeam === 1 ? 2 : 1,
        trackSets: true,
      });
    else if (action === "correction")
      setDraft({
        ...base,
        kind: action,
        team1Score: score.team1Score,
        team2Score: score.team2Score,
      });
    else setDraft(undefined);
    if (!dialog.current?.open) dialog.current?.showModal();
    dialog.current?.scrollTo?.(0, 0);
    dialog.current?.querySelector<HTMLElement>("header strong")?.focus();
  });
  useLayoutEffect(() => {
    if (request) open(request.page, request.change);
  }, [request]);
  useLayoutEffect(() => {
    const d = dialog.current;
    if (!request || !d?.open) return;
    function position() {
      const el = dialog.current,
        box = trigger.current?.getBoundingClientRect();
      if (!el || !box) return;
      el.style.left =
        Math.max(
          6,
          Math.min(box.left, window.innerWidth - el.offsetWidth - 8),
        ) + "px";
      const y = Math.min(
        Math.max(5, box.bottom + 5),
        Math.max(5, window.innerHeight - 230),
      );
      el.style.top = y + "px";
      el.style.maxHeight = Math.max(120, window.innerHeight - y - 8) + "px";
    }
    position();
    const observer = new ResizeObserver(position);
    observer.observe(trigger.current!);
    window.addEventListener("resize", position);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", position);
    };
  }, [request]);
  function patch(fields: Partial<ScoreChange>) {
    setDraft((d) => d && { ...d, ...fields });
  }
  function commit(remove = false) {
    if (!draft) return;
    const first = draft.team1Name?.trim(),
      second = draft.team2Name?.trim();
    const newAnchor = ordered.find((c) => c.id === assignment);
    if (newAnchor && !remove) {
      state.saveScores(
        replace({
          ...draft,
          rallyId: newAnchor.id,
          timestamp: newAnchor.start,
        }),
      );
      state.selectClip(newAnchor.id);
      close();
      setSaved(true);
      return;
    }
    if (editing && old && (remove || old.kind !== draft.kind)) {
      const effect =
        old.kind === "match"
          ? "The following rallies join the previous match. This removes the match names, colors and starting score."
          : old.kind === "set"
            ? "The following rallies join the previous set and its recorded win is removed."
            : "The score continues from the preceding rally.";
      if (
        !window.confirm(
          (remove ? "Remove" : "Replace") + " this " + old.kind + "? " + effect,
        )
      )
        return;
    }
    const value =
      draft.kind === "match"
        ? { ...draft, team1Name: first, team2Name: second }
        : draft;
    state.saveScores(
      remove ? changes.filter((c) => c.timestamp !== at) : replace(value),
    );
    if (page === "appearance" && !remove) {
      rememberBoardStyle(browserDraftStorage(), ctx.style, style, resetStyle.current);
    }
    close();
    setSaved(true);
  }
  const names = [view.match.team1Name ?? "", view.match.team2Name ?? ""];
  const nameInput = (i: number) => (
    <input
      maxLength={18}
      aria-label={"Team " + (i + 1) + " name"}
      placeholder={"Team " + (i + 1)}
      value={names[i]}
      onChange={(e) =>
        patch(i ? { team2Name: e.target.value } : { team1Name: e.target.value })
      }
    />
  );
  const numberField = (i: number, sets = false) => {
    const key = sets
      ? i
        ? "team2Sets"
        : "team1Sets"
      : i
        ? "team2Score"
        : "team1Score";
    const value = draft?.[key] ?? 0;
    const set = (text: string) => {
      if (!/^\d{1,4}$/.test(text)) {
        setInvalid((v) => ({ ...v, [key]: text }));
        return;
      }
      setInvalid((v) => {
        const result = { ...v };
        delete result[key];
        return result;
      });
      patch({ [key]: Number(text) });
    };
    return (
      <div className="sm-number" key={key}>
        <span>
          {names[i] || "Team " + (i + 1)}
          <small>
            {sets
              ? "Sets won"
              : (i + 1 === view.nearTeam ? "Near" : "Far") +
                (page === "correction"
                  ? " · Counted " +
                    (i ? current.team2Score : current.team1Score)
                  : "")}
          </small>
        </span>
        <button
          disabled={!value}
          aria-label={"Subtract for " + names[i]}
          onClick={() => set(String(value - 1))}
        >
          −
        </button>
        <input
          type="text"
          inputMode="numeric"
          aria-invalid={key in invalid}
          aria-label={names[i] + (sets ? " sets" : " points")}
          value={invalid[key] ?? value}
          onFocus={(e) => e.target.select()}
          onChange={(e) => set(e.target.value)}
        />
        <button
          disabled={value >= 9999}
          aria-label={"Add for " + names[i]}
          onClick={() => set(String(value + 1))}
        >
          +
        </button>
      </div>
    );
  };
  const editingMatch = draft?.kind === "match";
  const menu = page === "menu";
  const editTitle =
    old && old.kind === page
      ? at === 0
        ? "Edit starting score"
        : "Edit " + page + (page === "correction" ? "" : " start")
      : titles[page];
  const click = (action: Page, change?: ScoreChange) =>
    state.setScoreRequest({ page: action, change });
  const location =
    index >= 0
      ? "Before rally " + (index + 1) + " · " + time(target!.start)
      : "Source " + time(at);
  const orphan = old && isMissingAnchor(old, ordered);
  const invalidName =
    editingMatch &&
    (!names[0].trim() ||
      !names[1].trim() ||
      names[0].trim().toLowerCase() === names[1].trim().toLowerCase());
  const invalidNumber = Object.keys(invalid).some(
    (k) => view.trackSets || !k.endsWith("Sets"),
  );
  const canInsert =
    target &&
    (!at ||
      ordered.filter(
        (c) => Math.round(c.start * 1000) === Math.round(at * 1000),
      ).length === 1) &&
    !orphan;
  const boardVisible = state.playbackAvailable && (shown || !!draft);
  return (
    <>
      <div className="sm-frame" ref={frame}>
        {boardVisible && (
          <ScoreOverlay
            prepared={{
              ...state.preparedScoreOverlay,
              scoreTracking: preview,
              fadeScoreOverlay: !request && state.fadeScoreOverlay,
            }}
            timestamp={draft ? (target?.start ?? at) : state.playhead}
            videoWidth={state.width}
            videoHeight={state.height}
            className="td-production-score-overlay"
            onWidth={setWidth}
            onHeightRatio={setHeightRatio}
          />
        )}
        <button
          ref={trigger}
          type="button"
          className="sm-trigger"
          aria-label="Scoreboard menu"
          aria-haspopup="dialog"
          aria-expanded={!!request}
          onClick={() => click("menu")}
        >
          {boardVisible && (
            <span aria-hidden="true" className="sm-score-area"
              style={{ width: `${width * 100}cqw`, height: `${heightRatio * 100}cqh` }} />
          )}
          <span className={state.scoreEnabled ? "sm-chevron" : "sm-label"}>
            {!state.scoreEnabled && "Scoreboard"}
            <svg width="10" height="6" viewBox="0 0 10 6" aria-hidden="true">
              <path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
        </button>
        {saved && (
          <button
            className="sm-undo"
            type="button"
            onClick={() => {
              state.restoreHistory("undo");
              setSaved(false);
            }}
          >
            Score saved · Undo
          </button>
        )}
      </div>
      <dialog
        ref={dialog}
        className="sm-panel"
        aria-label={editTitle}
        onCancel={close}
        onClick={(e) => {
          if (!e.detail) return;
          const rect = e.currentTarget.getBoundingClientRect();
          if (
            e.clientX < rect.left ||
            e.clientX > rect.right ||
            e.clientY < rect.top ||
            e.clientY > rect.bottom
          )
            close();
        }}
      >
        <header>
          {!menu && (
            <button aria-label="Back" onClick={() => click("menu")}>
              ‹
            </button>
          )}
          <strong tabIndex={-1}>{menu ? location : editTitle}</strong>
          <button aria-label="Close" onClick={close}>
            ×
          </button>
        </header>
        {menu && (
          <>
            <button
              className="sm-switch"
              role="switch"
              aria-checked={state.scoreEnabled}
              onClick={() => {
                const on = !state.scoreEnabled;
                state.setScoreEnabled(on);
                if (on) {
                  state.setPreviewScoreOverlay(true);
                  state.setRenderScoreOnFinalVideo(true);
                }
              }}
            >
              <b>Scoreboard</b>
              <i />
              <small>
                {!state.scoreEnabled
                  ? "Next review skips rallies missing only Near/Far. Turn on for preview and export."
                  : shown
                    ? state.renderScoreOnFinalVideo
                      ? "Shown on video and in export."
                      : "Preview only"
                    : state.renderScoreOnFinalVideo
                      ? "Export only"
                      : "Review only"}
              </small>
            </button>
            {canInsert ? (
              <>
                <button onClick={() => click("correction")}>
                  {old
                    ? at === 0
                      ? "Edit starting score"
                      : "Edit " +
                        old.kind +
                        (old.kind === "correction" ? "" : " start")
                    : "Correct score"}
                </button>
                {at > 0 && (
                  <>
                    {(old?.kind === "set" || old?.kind === "match") && (
                      <button onClick={() => click("replace")}>
                        Replace with correction
                      </button>
                    )}
                    {old?.kind !== "set" && (
                      <button onClick={() => click("set")}>
                        Start new set<small>Same teams, reset points</small>
                      </button>
                    )}
                    {old?.kind !== "match" && (
                      <button onClick={() => click("match")}>
                        Start new match<small>Reset points and sets</small>
                      </button>
                    )}
                  </>
                )}
              </>
            ) : (
              <p>
                {target
                  ? "Check the missing or overlapping rally in Score changes."
                  : "Select a rally to edit its starting score."}
              </p>
            )}
            <button onClick={() => click("history")}>Score changes</button>
            <button className="sm-style" onClick={() => click("appearance")}>
              Team names &amp; appearance
            </button>
          </>
        )}
        {page === "history" &&
          all.map((c) => {
            const n = isMissingAnchor(c, ordered)
              ? -1
              : ordered.findIndex(
                  (o) => c.timestamp === 0 || o.start === c.timestamp,
                );
            return (
              <button key={c.id} onClick={() => click(c.kind, c)}>
                {describe(c)}
                <small>
                  {n < 0 ? "Missing rally" : "Rally " + (n + 1)} ·{" "}
                  {time(n < 0 ? c.timestamp : ordered[n].start)}
                </small>
              </button>
            );
          })}
        {draft && (
          <section>
            {page === "appearance" ? (
              <>
                {!shown && <small>Preview only. The scoreboard is off.</small>}
                {!state.playbackAvailable && (
                  <div className="sm-sample">
                    <ScoreOverlay
                      prepared={{
                        ...state.preparedScoreOverlay,
                        scoreTracking: preview,
                        fadeScoreOverlay: false,
                        renderPointTimeline: false,
                      }}
                      timestamp={target?.start ?? at}
                      videoWidth={640}
                      videoHeight={360}
                    />
                  </div>
                )}
                <div className="sm-choice">
                  {([1, 2] as const).map((rows) => (
                    <button
                      key={rows}
                      aria-pressed={style.rows === rows}
                      onClick={() => patch({ style: { ...style, rows } })}
                    >
                      {rows === 1 ? "One row" : "Two rows"}
                    </button>
                  ))}
                </div>
                <label>
                  Scoreboard size
                  <input
                    type="range"
                    min="75"
                    max="160"
                    step="5"
                    value={style.size}
                    onChange={(e) =>
                      patch({ style: { ...style, size: +e.target.value } })
                    }
                  />
                  {style.size}%
                </label>
                <div className="sm-colors">
                  <strong>Team name</strong>
                  <small>Background</small>
                  <small>Text</small>
                </div>
                {[...names, "Sets won", "Points"].map((name, i) => (
                  <div
                    key={["home", "away", "sets", "points"][i]}
                    className="sm-colors"
                  >
                    {i < 2 ? nameInput(i) : name}
                    {[0, 1].map((j) => (
                      <div key={j} className="sm-swatch">
                        <input
                          type="color"
                          aria-label={name + (j ? " text" : " background")}
                          value={style.colors[2 * i + j]}
                          onChange={(e) =>
                            patch({
                              style: {
                                ...style,
                                colors: style.colors.map((v, k) =>
                                  k === 2 * i + j ? e.target.value : v,
                                ),
                              },
                            })
                          }
                        />
                        <small>{style.colors[2 * i + j].toUpperCase()}</small>
                      </div>
                    ))}
                    {lowContrast(
                      style.colors[2 * i],
                      style.colors[2 * i + 1],
                    ) && (
                      <small className="sm-warning">
                        Low contrast for {name}
                      </small>
                    )}
                  </div>
                ))}
                {width > 0.93 && (
                  <small>
                    Long names may be shortened. Try two rows or a smaller size.
                  </small>
                )}
                {ctx.trackSets && (
                  <label>
                    <input
                      type="checkbox"
                      checked={style.showSets}
                      onChange={(e) =>
                        patch({
                          style: { ...style, showSets: e.target.checked },
                        })
                      }
                    />
                    Show sets won on video
                  </label>
                )}
                <button onClick={() => {
                  resetStyle.current = true;
                  patch({ style: defaultBoardStyle });
                }}>
                  Reset style
                </button>
                <small>All sets in match {ctx.matchNumber}</small>
                <small>Colors, size and layout become defaults for new projects and matches.</small>
              </>
            ) : (
              <>
                <small>
                  {orphan
                    ? "Missing or ambiguous rally · " + time(at)
                    : location}
                </small>
                {orphan && (
                  <label>
                    Reassign to
                    <select
                      value={assignment}
                      onChange={(e) => setAssignment(e.target.value)}
                    >
                      <option value="">Select a rally</option>
                      {ordered.map(
                        (c, i) =>
                          i > 0 &&
                          !changes.some(
                            (change) =>
                              Math.round(change.timestamp * 1000) ===
                              Math.round(c.start * 1000),
                          ) &&
                          ordered.filter(
                            (clip) =>
                              Math.round(c.start * 1000) ===
                              Math.round(clip.start * 1000),
                          ).length === 1 && (
                            <option key={c.id} value={c.id}>
                              Rally {i + 1} · {time(c.start)}
                            </option>
                          ),
                      )}
                    </select>
                  </label>
                )}
                {editingMatch && (
                  <>
                    {at > 0 && (
                      <button
                        onClick={() =>
                          patch({
                            team1Name: before.match.team1Name,
                            team2Name: before.match.team2Name,
                            nearTeam: before.nearTeam,
                          })
                        }
                      >
                        Use same teams
                      </button>
                    )}
                    <div className="sm-choice">
                      {nameInput(0)}
                      {nameInput(1)}
                    </div>
                    <button
                      onClick={() =>
                        patch({ nearTeam: draft.nearTeam === 1 ? 2 : 1 })
                      }
                    >
                      Swap near and far
                    </button>
                  </>
                )}
                {page === "set" && (
                  <>
                    <b>Who won set {before.set}?</b>
                    <div className="sm-choice">
                      {([1, 2, 0] as const).map((winner) => (
                        <button
                          key={winner}
                          aria-pressed={draft.winner === winner}
                          onClick={() => patch(view.trackedByLaterSet ? { winner } : { winner, trackSets: !!winner })}
                        >
                          {winner ? names[winner - 1] : "Unsure"}
                        </button>
                      ))}
                    </div>
                    <div className="sm-choice">
                      {([before.nearTeam, 3 - before.nearTeam] as const).map(
                        (team, i) => (
                          <button
                            key={team}
                            aria-pressed={draft.nearTeam === team}
                            onClick={() => patch({ nearTeam: team as 1 | 2 })}
                          >
                            {i ? "Swap sides" : "Keep sides"}
                          </button>
                        ),
                      )}
                    </div>
                  </>
                )}
                {page !== "correction" && (
                  <label>
                    <input
                      type="checkbox"
                      checked={view.trackSets}
                      disabled={view.trackedByLaterSet}
                      onChange={(e) => patch({ trackSets: e.target.checked })}
                    />
                    Track sets won
                  </label>
                )}
                {page !== "correction" && view.trackedByLaterSet && (
                  <small>A later set tracks wins for this match.</small>
                )}
                {editingMatch &&
                  view.trackSets && [
                    numberField(0, true),
                    numberField(1, true),
                  ]}
                <b>Score before the serve</b>
                {[numberField(0), numberField(1)]}
                <small>
                  Match {view.matchNumber} · Set {view.set}
                  {view.trackSets ? " · Sets won " + view.sets.join("–") : ""}
                </small>
                {page === "correction" && !orphan && (
                  <div className="sm-preview">
                    {ordered.slice(index, index + 2).map((c, i) => (
                      <p key={c.id}>
                        Rally {index + i + 1} ·{" "}
                        {points(deriveScoreAt(source, c.start))} →{" "}
                        {points(deriveScoreAt(preview, c.start))}
                      </p>
                    ))}
                    <small>
                      {next
                        ? "Until " +
                          describe(next) +
                          " at " +
                          time(next.timestamp)
                        : "Through the end of the video"}
                    </small>
                  </div>
                )}
                {old && old.kind !== page && (
                  <small>Replaces the existing {old.kind}.</small>
                )}
              </>
            )}
            {invalidName && (
              <small role="alert">Enter two different team names.</small>
            )}
            {invalidNumber && (
              <small role="alert">Use a whole number from 0 to 9999.</small>
            )}

            <div className="sm-choice">
              <button onClick={close}>Cancel</button>
              <button
                className="sm-primary"
                disabled={
                  !!invalidName ||
                  invalidNumber ||
                  !!(editing && orphan && !assignment) ||
                  (page === "set" && draft.winner === undefined) ||
                  (page === "correction" &&
                    !assignment &&
                    (!old || old.kind === page) &&
                    points(draft) === points(current))
                }
                onClick={() => commit()}
              >
                {assignment
                  ? "Reassign"
                  : page === "appearance"
                    ? "Apply to match"
                    : old
                      ? "Save changes"
                      : page === "correction"
                        ? "Apply from rally " + (index + 1)
                        : titles[page]}
              </button>
            </div>
            {editing && old && at !== 0 && (
              <button className="sm-remove" onClick={() => commit(true)}>
                Remove {old.kind}
              </button>
            )}
          </section>
        )}
      </dialog>
    </>
  );
}
