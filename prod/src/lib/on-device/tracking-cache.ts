import { readReplay, updateReplay } from "../project-store.ts";
import type { AnalysisWindow } from "./analysis-window.ts";
import type { PlayerObservation } from "./player-switch-model.ts";
import { JOINT_SERVING_MODEL_FINGERPRINT } from "./serving-side-cache.ts";

export const trackingVersion = "2hz-10hz-v1:" + JOINT_SERVING_MODEL_FINGERPRINT;
type Tracking = {
  version: string;
  start: number;
  end: number;
  people: PlayerObservation[];
  peaks: Map<number, Float32Array>;
};

function compatible(value: Tracking | undefined, window: AnalysisWindow) {
  return value?.version === trackingVersion && value.start === window.start && value.end === window.end
    && Array.isArray(value.people) && value.peaks instanceof Map;
}

export async function readTracking(instance: string, window: AnalysisWindow) {
  const cached = await readReplay<Tracking>(instance, "tracking");
  return compatible(cached, window) ? cached : undefined;
}

export function saveTracking(instance: string, window: AnalysisWindow, people: PlayerObservation[],
  peaks: Map<number, Float32Array>) {
  return updateReplay<Tracking>(instance, "tracking", previous => {
    const cached = compatible(previous, window) ? previous : undefined;
    const merged = cached?.peaks ?? new Map();
    for (const [tick, values] of peaks) merged.set(tick, values);
    return { version: trackingVersion, start: window.start, end: window.end, peaks: merged,
      people: cached && (!people.length || (cached.people[0]?.descriptor.length && !people[0]?.descriptor.length)) ? cached.people : people };
  });
}
