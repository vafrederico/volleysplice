export type RecordingIdentity = { name: string; sampledFingerprint: string; durationMs: number };
export type Recording = { file: File; start: number; duration: number; sampledFingerprint: string };

export function validRecordings(value: unknown, duration: number): value is RecordingIdentity[] {
  if (!Array.isArray(value) || value.length < 2) return false;
  let total = 0;
  for (const item of value) {
    if (!item || typeof item.name !== "string" || !item.name.trim() || /[\\/\0]/.test(item.name) ||
        typeof item.sampledFingerprint !== "string" || !/^sampled-sha256-v1:[0-9a-f]{64}$/.test(item.sampledFingerprint) ||
        !Number.isSafeInteger(item.durationMs) || item.durationMs <= 0) return false;
    total += item.durationMs;
  }
  return Math.abs(total - duration * 1000) <= value.length;
}

export function matchesRecordings(expected: RecordingIdentity[], files: Recording[] | undefined) {
  return files?.length === expected.length && expected.every((item, index) =>
    item.sampledFingerprint === files[index].sampledFingerprint &&
    Math.abs(item.durationMs - files[index].duration * 1000) <= 50);
}

export const originals = new WeakMap<File, Recording[]>();
export const recordingsFor = (file: File) => originals.get(file);
export const recordingFingerprints = new WeakMap<File, string>();
