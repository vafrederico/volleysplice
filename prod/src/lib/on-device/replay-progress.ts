// Ordered as executed. Only passes over the game have a video-time rate.
const steps = [
  ["prepare", "Preparing video", false],
  ["models", "Loading models", false],
  ["decode", "Reading audio", true],
  ["audio", "Analyzing sound", true],
  ["video", "Tracking players & ball", true],
  ["teams", "Setting teams", true],
  ["far", "Tracking far court", true],
  ["identity", "Matching players", true],
  ["motion", "Analyzing motion", true],
  ["paths", "Tracing ball paths", true],
  ["actions", "Identifying actions", true],
  ["save", "Saving results", false],
] as const;

export type ReplayStage = (typeof steps)[number][0];
export const replayStages = steps.map(([id]) => id);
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
  warmup?: { time: number; fraction: number };
  pace?: { time: number; fullSeconds: number };
};

export function startReplayProgress(now: number, far = false): ReplayStep[] {
  return steps.filter(([id]) => far || id !== "far").map(([id, label, timed], i) => ({
    id, label, timed, fraction: 0, status: i ? "pending" : "running",
    startedAtMs: i ? null : now, finishedAtMs: null,
  }));
}

export function advanceReplayProgress(
  previous: ReplayStep[], now: number, stage: ReplayStage, value: Progress = 0, label?: string,
): ReplayStep[] {
  if (stage === "far" && !previous.some(s => s.id === "far")) {
    const expanded = startReplayProgress(now, true);
    previous = expanded.map(step => previous.find(s => s.id === step.id) ?? step);
  }
  // A failed accelerator attempt restarts at model loading. Discard its
  // partial timings, keeping the completed preparation step.
  const retry = stage === "models" && value === 0 && previous[1].status !== "pending";
  if (retry) previous = [previous[0], ...startReplayProgress(now).slice(1)];
  const index = previous.findIndex(s => s.id === stage);
  return previous.map((step, i) => {
    if (i < index) {
      if (step.status === "running") return { ...step, fraction: 1, status: "complete", finishedAtMs: now };
      if (step.status === "pending") return { ...step, fraction: 1, status: "skipped" };
      return step;
    }
    if (i > index) return step;
    if (typeof value !== "number") return { ...step, status: value, fraction: 1 };
    const tracking = stage === "video" || stage === "far";
    // Exclude worker initialization and first-batch warmup. Measure only on
    // completed batches so UI ticks don't distort the throughput.
    const warmup = step.warmup ?? (tracking && value > 0 ? { time: now, fraction: value } : undefined);
    const pace = warmup && now - warmup.time >= 5000 && value > step.fraction
      ? { time: now, fullSeconds: (now - warmup.time) / 1000 / (value - warmup.fraction) }
      : step.pace;
    return {
      ...step, label: label ?? step.label, status: "running",
      fraction: Math.max(step.fraction, Math.min(1, value)),
      startedAtMs: step.startedAtMs ?? now,
      warmup, pace,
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
