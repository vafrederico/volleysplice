import models from "../../../../models/replay-v1/sha256.json";
import { trackingVersion } from "./tracking-cache";
import { replayStages } from "./replay-progress";
import type { Timing } from "./replay-estimate";

const modelVersion = Object.values(models).map(m => m.sha256.slice(0, 8)).join("");
export function replayTimingKey(media: { width: number; height: number; videoCodec: string }) {
  return [modelVersion, trackingVersion, media.width, media.height, media.videoCodec].join("/") + "/";
}

export function timingsFor(key: string) {
  return readTimings().filter(s => s.key === key).map(s => s.timing);
}

type Sample = { key: string; timing: Timing };
const storageKey = "volleysplice.insights.timings.v1";

function valid(t: Timing) {
  return t && t.video > 0 && replayStages.every(id => Number.isFinite(t[id]) && t[id] >= 0 && t[id] < 3600);
}

// Keep only performance measurements. Storage restrictions must never block inference.
export function readTimings(): Sample[] {
  try {
    const data = JSON.parse(localStorage.getItem(storageKey) ?? "[]");
    return data.slice(-32).filter((item: Sample) => typeof item?.key === "string" && valid(item.timing));
  } catch { return []; }
}

export function saveTimings(samples: Sample[]) {
  try {
    const data = [...readTimings(), ...samples.filter(s => valid(s.timing))];
    localStorage.setItem(storageKey, JSON.stringify(data.slice(-32)));
  } catch { /* The next run can calibrate from scratch. */ }
}
