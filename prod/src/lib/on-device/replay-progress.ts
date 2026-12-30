// Ordered as executed. Only passes over the game have a video-time rate.
const steps = [
  ["prepare", "Preparing video", false],
  ["models", "Loading models", false],
  ["decode", "Reading audio", true],
  ["audio", "Analyzing sound", true],
  ["video", "Tracking players & ball", true],
  ["teams", "Setting teams", true],
  ["identity", "Matching players", true],
  ["motion", "Analyzing motion", true],
  ["paths", "Tracing ball paths", true],
  ["actions", "Identifying actions", true],
  ["save", "Saving results", false],
] as const;

export type ReplayStage = (typeof steps)[number][0];
type Progress = number | "cached" | "skipped";
export type ReplayMatch = { index: number; total: number; duration: number };
export type ReplayReporter = (stage: ReplayStage, progress?: Progress, label?: string, match?: ReplayMatch) => void;

export type ReplayStep = {
  id: ReplayStage;
  label: string;
  timed: boolean;
  status: "pending" | "running" | "complete" | "cached" | "skipped";
  fraction: number;
  startedAtMs: number | null;
  finishedAtMs: number | null;
};

export function startReplayProgress(now: number): ReplayStep[] {
  return steps.map(([id, label, timed], i) => ({
    id, label, timed, fraction: 0, status: i ? "pending" : "running",
    startedAtMs: i ? null : now, finishedAtMs: null,
  }));
}

export function advanceReplayProgress(
  previous: ReplayStep[], now: number, stage: ReplayStage, value: Progress = 0, label?: string,
): ReplayStep[] {
  const index = steps.findIndex(([id]) => id === stage);
  // A failed accelerator attempt restarts at model loading. Discard its
  // partial timings, keeping the completed preparation step.
  const retry = stage === "models" && value === 0 && previous[index].status !== "pending";
  const fresh = retry ? startReplayProgress(now) : null;
  return previous.map((step, i) => {
    if (i < index) return step.status === "running"
      ? { ...step, fraction: 1, status: "complete", finishedAtMs: now } : step;
    if (i > index) return fresh?.[i] ?? step;
    const current = fresh?.[i] ?? step;
    if (typeof value !== "number") return { ...current, status: value, fraction: 1 };
    return {
      ...current, label: label ?? current.label, status: "running",
      fraction: Math.max(current.fraction, Math.min(1, value)),
      startedAtMs: current.startedAtMs ?? now,
    };
  });
}

// Keep render and worker messaging costs independent of the sampling rate.
export function reportFraction(report: (fraction: number) => void) {
  let next = 0;
  return (fraction: number) => {
    const now = performance.now();
    if (now < next || fraction <= 0 || fraction >= 1) return;
    next = now + 200;
    report(fraction);
  };
}
