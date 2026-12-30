import type { ReplayPlan } from "./replay";
import { advanceReplayProgress, replayStages as stages, startReplayProgress, type ReplayMatch, type ReplayReporter, type ReplayStep } from "./replay-progress.ts";

export function replayWork(plan: ReplayPlan, size: number, sizes: Record<number, number>) {
  const matches = plan.matches;
  if (!matches) return [{ duration: plan.end - plan.start, size }];
  return matches.map((m, i) => ({
    duration: (matches[i + 1]?.start ?? plan.end) - m.start, size: sizes[m.number] || 0,
  }));
}

type Work = ReturnType<typeof replayWork>;
// Seconds per video second, except for the fixed costs of opening, loading and saving.
export type Timing = Record<typeof stages[number], number>;

function elapsed(step: ReplayStep, now: number) {
  return ((step.finishedAtMs ?? now) - (step.startedAtMs ?? now)) / 1000;
}

function measured(steps: ReplayStep[], duration: number, now: number): Timing {
  const costs = { far: 0 } as Timing;
  for (const step of steps) {
    costs[step.id] = elapsed(step, now) / (step.timed ? duration : 1);
  }
  return costs;
}

function trackingRate(step: ReplayStep, duration: number, now: number) {
  if (step.status === "complete") return elapsed(step, now) / duration;
  if (step.pace) return step.pace.fullSeconds / duration;
}

function median(values: number[]) {
  values.sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  return (values[mid] + values[(values.length - 1) >> 1]) / 2;
}

function typical(history: Timing[], sixes: boolean) {
  const similar = history.filter(t => (t.far > 0) === sixes);
  const recent = (similar.length ? similar : history).slice(-5);
  if (!recent.length) return;
  const costs = {} as Timing;
  for (const id of stages) costs[id] = median(recent.map(t => t[id]));
  return costs;
}

// On a new device, reserve roughly 12% of tracking time for roster, identity,
// motion and action processing. Replace these priors with measured stage times.
function initialCosts(video: number): Timing {
  return { prepare: 1, models: 2, decode: video * .04, audio: video * .01, video,
    teams: video * .01, far: 0, identity: video * .03, motion: video * .03,
    paths: video * .01, actions: video * .04, save: 1 };
}

function remaining(work: Work, history: Timing[], now: number, steps?: ReplayStep[]) {
  const video = steps?.find(s => s.id === "video");
  const far = steps?.find(s => s.id === "far");
  const speed = video && trackingRate(video, work[0].duration, now);
  const farSpeed = far && trackingRate(far, work[0].duration, now);
  let seconds = 0;
  for (const [index, match] of work.entries()) {
    const sixes = match.size === 6 || (index === 0 && !!far);
    const costs = typical(history, sixes) ?? (speed && initialCosts(speed));
    if (!costs) return;
    const tracking = speed || costs.video;
    costs.video = tracking;
    // Auto detection reveals a second pass only after the first finishes.
    // Until measured, budget another pass and its worker startup.
    costs.far = sixes ? farSpeed || costs.far || tracking + costs.models / match.duration : 0;
    for (const id of stages) {
      if ((id === "prepare" && index > 0) || (id === "save" && index < work.length - 1)) continue;
      const step = index === 0 ? steps?.find(s => s.id === id) : undefined;
      if (step && step.status !== "pending" && step.status !== "running") continue;
      const expected = costs[id] * (id === "prepare" || id === "models" || id === "save" ? 1 : match.duration);
      if (step?.status !== "running") {
        seconds += expected;
      } else if (id === "video" || id === "far") {
        seconds += expected * (1 - step.fraction);
      } else {
        const spent = elapsed(step, now);
        const measuredTotal = step.timed && step.fraction >= .03 && spent >= .5 ? spent / step.fraction : expected;
        seconds += Math.max(0, measuredTotal - spent);
      }
    }
  }
  return seconds;
}

export function replayRange(work: Work, history: Timing[]) {
  const seconds = remaining(work, history, 0);
  if (!seconds || !Number.isFinite(seconds)) return;
  // Rounded planning range, not a statistical confidence interval.
  const margin = work.some(m => m.size === 6) && !history.some(t => t.far) ? .4 : .15;
  const unit = seconds < 90 ? 5 : 60;
  const low = Math.max(1, Math.floor(seconds * (1 - margin) / unit));
  const high = Math.max(low + 1, Math.ceil(seconds * (1 + margin) / unit));
  return unit === 5 ? `${low * 5}–${high * 5} seconds` : `${low}–${high} minutes`;
}

export type ReplayJob = { steps: ReplayStep[]; match?: ReplayMatch; finishAt?: number };

export function replayTimer(matches: Work, history: Timing[], start: number) {
  const work = matches.map(match => ({ ...match }));
  let steps = startReplayProgress(start);
  let match: ReplayMatch | undefined;
  let index = 0;
  const completed: Timing[] = [];
  const snapshot = (now: number): ReplayJob => {
    const seconds = remaining(work.slice(index), [...history, ...completed], now, steps);
    return { steps, match, finishAt: seconds === undefined ? undefined : now + seconds * 1000 };
  };
  return {
    initial: snapshot(start),
    update(now: number, ...[stage, progress, label, section]: Parameters<ReplayReporter>) {
      if (section && section.index !== index + 1) {
        completed.push(measured(steps, work[index].duration, now));
        index = section.index - 1;
      }
      if (section) {
        match = section;
        work[index].duration = section.duration;
      }
      steps = advanceReplayProgress(steps, now, stage, progress, label);
      return snapshot(now);
    },
    finish(now: number) {
      const last = measured(steps, work[index].duration, now);
      return [...completed, last].map(t => ({ ...t, save: last.save }));
    },
  };
}
