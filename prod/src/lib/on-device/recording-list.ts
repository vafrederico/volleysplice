export type RecordingStart = "set" | "match";
export type RecordingChoice = { file: File; startMode?: RecordingStart };
export type RecordingFingerprints = { sampledFingerprint: string; redactedFingerprint?: string };
export type RecordingIdentity = RecordingFingerprints & { startMode?: RecordingStart; name: string; durationMs: number };
export type Recording = RecordingChoice & RecordingFingerprints & { start: number; duration: number };

// Only these fields travel with a project. A local file handle or URL must stay on device.
export function portableRecording({ name, sampledFingerprint, redactedFingerprint, durationMs, startMode }: RecordingIdentity): RecordingIdentity {
  return { name, sampledFingerprint, durationMs, ...(redactedFingerprint && { redactedFingerprint }), ...(startMode && { startMode }) };
}

export function validRecordings(value: unknown, duration: number): value is RecordingIdentity[] {
  if (!Array.isArray(value) || value.length < 2) return false;
  let total = 0;
  for (const item of value) {
    if (!item || (item.startMode !== undefined && (total === 0 || !["set", "match"].includes(item.startMode))) ||
        typeof item.name !== "string" || !item.name.trim() || /[\\/\0]/.test(item.name) ||
        typeof item.sampledFingerprint !== "string" || !/^sampled-sha256-v1:[0-9a-f]{64}$/.test(item.sampledFingerprint) ||
        (item.redactedFingerprint !== undefined && (typeof item.redactedFingerprint !== "string" ||
          !/^sampled-sha256-v1:[0-9a-f]{64}$/.test(item.redactedFingerprint))) ||
        !Number.isSafeInteger(item.durationMs) || item.durationMs <= 0) return false;
    total += item.durationMs;
  }
  return Math.abs(total - duration * 1000) <= value.length;
}

export function sameRecording(expected: RecordingFingerprints, actual: RecordingFingerprints) {
  return expected.sampledFingerprint === actual.sampledFingerprint ||
    expected.redactedFingerprint === actual.sampledFingerprint ||
    expected.sampledFingerprint === actual.redactedFingerprint;
}

export function matchesRecordings(expected: RecordingIdentity[], files: Recording[] | undefined) {
  return files?.length === expected.length && expected.every((item, index) =>
    sameRecording(item, files[index]) &&
    Math.abs(item.durationMs - files[index].duration * 1000) <= 50);
}

export const originals = new WeakMap<File, Recording[]>();
export const recordingsFor = (file: File) => originals.get(file);
export const recordingFingerprints = new WeakMap<File, string>();

// Omitted startMode means that recording continues the previous one.
export function recordingSections(recordings: readonly RecordingIdentity[] = []) {
  const sections: { startMs: number; kind: RecordingStart }[] = [];
  let startMs = 0;
  for (const item of recordings) {
    if (startMs && item.startMode) sections.push({ startMs, kind: item.startMode });
    startMs += item.durationMs;
  }
  return sections;
}

// Establish hard score boundaries before the serving-side specialist assigns rally IDs.
export function splitRecordingRallies<T extends { id: string; start: number; end: number }>(
  rallies: T[], recordings?: RecordingIdentity[],
): T[] {
  const sections = recordingSections(recordings);
  if (!sections.length) return rallies;
  return rallies.flatMap(rally => {
    const pieces: T[] = [];
    let part = rally;
    for (const { startMs } of sections) {
      if (startMs <= Math.round(part.start * 1000) || startMs >= Math.round(part.end * 1000)) continue;
      pieces.push({ ...part, end: startMs / 1000 });
      part = { ...rally, start: startMs / 1000, id: rally.id + "-section-" + startMs };
    }
    return [...pieces, part];
  });
}
