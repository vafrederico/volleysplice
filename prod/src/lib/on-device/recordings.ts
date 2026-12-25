import { recordingFingerprintsForFile, sourceFileFingerprint } from "../project-store";
import { openLocalMedia } from "./media";
import { originals, recordingFingerprints, sameRecording, type Recording, type RecordingIdentity, type RecordingFingerprints, type RecordingStart } from "./recording-list";

type RecordingSource = RecordingFingerprints & { file: File };

// A small ordered identity document fits the existing project store. The actual
// File objects live only in this tab and must be selected again after a reload.
export async function recordingList(files: File[], signal?: AbortSignal, progress?: (fraction: number) => void, expected?: RecordingIdentity[], starts?: (RecordingStart | undefined)[]) {
  if (expected && files.length !== expected.length) throw new Error("Choose all " + expected.length + " original videos together.");
  if (files.length === 1) return files[0];
  if (!files.length) throw new Error("Choose your original recordings.");
  const sources: RecordingSource[] = [];
  for (const file of files) {
    signal?.throwIfAborted();
    sources.push({ file, ...await recordingFingerprintsForFile(file) });
  }
  // File pickers can return directory order. Consume each match only once.
  const ordered = expected ? expected.map(item => {
    let index = sources.findIndex(source => source.sampledFingerprint === item.sampledFingerprint);
    if (index < 0) index = sources.findIndex(source => sameRecording(item, source));
    if (index < 0) throw new Error("Missing original video: " + item.name);
    return sources.splice(index, 1)[0];
  }) : sources;
  return prepareRecordings(ordered, expected?.map(item => item.startMode) ?? starts, signal, progress);
}

async function prepareRecordings(ordered: RecordingSource[], starts?: (RecordingStart | undefined)[],
  signal?: AbortSignal, progress?: (fraction: number) => void) {
  const items: Recording[] = [];
  const identities = [];
  let start = 0;
  for (const { file, sampledFingerprint, redactedFingerprint } of ordered) {
    signal?.throwIfAborted();
    const media = await openLocalMedia(file, { analyzeAudio: false, signal });
    try {
      // AAC padding may extend past the last video frame. Never let it move the next recording.
      const duration = await media.videoTrack.computeDuration();
      if (!Number.isFinite(duration) || duration <= 0) throw new Error(`No playable video in ${file.name}.`);
      const index = items.length;
      const startMode = index ? starts?.[index] : undefined;
      items.push({ file, start, duration, sampledFingerprint, redactedFingerprint, startMode });
      identities.push([file.name, file.size, sampledFingerprint, ...(startMode ? [startMode] : [])]);
      start += duration;
      progress?.(items.length / ordered.length);
    } finally { media.input.dispose(); }
  }
  const list = new File([JSON.stringify(identities)], `${ordered[0].file.name.replace(/\.[^.]+$/, "")} + ${ordered.length - 1} more.mp4`,
    { type: "application/vnd.volleysplice.recordings", lastModified: Math.max(...ordered.map(({ file }) => file.lastModified)) });
  recordingFingerprints.set(list, await sourceFileFingerprint(list));
  originals.set(list, items);
  return list;
}

// A mobile document provider can return just one file per visit. Keep verified
// handles only in this editor instance, never in the saved project.
export class RecordingPicker {
  private readonly matched = new Map<number, RecordingSource>();
  private checking = false;

  async choose(files: File[], expected: RecordingIdentity[]) {
    if (this.checking) return;
    this.checking = true;
    try {
      let rejected = false;
      for (const file of files) {
        const actual = await recordingFingerprintsForFile(file);
        let index = expected.findIndex((item, i) => !this.matched.has(i) && item.sampledFingerprint === actual.sampledFingerprint);
        if (index < 0) index = expected.findIndex((item, i) => !this.matched.has(i) && sameRecording(item, actual));
        if (index >= 0) this.matched.set(index, { file, ...actual });
        else rejected = true;
      }
      const missing = expected.filter((_, i) => !this.matched.has(i));
      if (missing.length) {
        const message = (rejected ? "Skipped a duplicate or unrelated file. " : "") +
          this.matched.size + " of " + expected.length + " matched. Choose " + missing.map(item => item.name).join(", ");
        return { message, missing };
      }
      const ordered = expected.map((_, i) => this.matched.get(i)!);
      this.matched.clear();
      return { file: await prepareRecordings(ordered, expected.map(item => item.startMode)) };
    } finally {
      this.checking = false;
    }
  }
}
