import { sourceFileFingerprint } from "../project-store";
import { openLocalMedia } from "./media";
import { originals, recordingFingerprints, type Recording, type RecordingIdentity, type RecordingStart } from "./recording-list";

// A small ordered identity document fits the existing project store. The actual
// File objects live only in this tab and must be selected again after a reload.
export async function recordingList(files: File[], signal?: AbortSignal, progress?: (fraction: number) => void, expected?: RecordingIdentity[], starts?: (RecordingStart | undefined)[]) {
  if (expected && files.length !== expected.length) throw new Error("Choose all " + expected.length + " original videos together.");
  if (files.length === 1) return files[0];
  if (!files.length) throw new Error("Choose your original recordings.");
  const items: Recording[] = [];
  const identities = [];
  let start = 0;
  const sources: { file: File; sampledFingerprint: string }[] = [];
  for (const file of files) {
    signal?.throwIfAborted();
    sources.push({ file, sampledFingerprint: await sourceFileFingerprint(file) });
  }
  // File pickers can return directory order. Consume each match only once.
  const ordered = expected ? expected.map(item => {
    const index = sources.findIndex(source => source.sampledFingerprint === item.sampledFingerprint);
    if (index < 0) throw new Error("Missing original video: " + item.name);
    return sources.splice(index, 1)[0];
  }) : sources;
  for (const { file, sampledFingerprint } of ordered) {
    signal?.throwIfAborted();
    const media = await openLocalMedia(file, { analyzeAudio: false, signal });
    try {
      // AAC padding may extend past the last video frame. Never let it move the next recording.
      const duration = await media.videoTrack.computeDuration();
      if (!Number.isFinite(duration) || duration <= 0) throw new Error(`No playable video in ${file.name}.`);
      const index = items.length;
      const startMode = index ? expected?.[index].startMode ?? starts?.[index] : undefined;
      items.push({ file, start, duration, sampledFingerprint, startMode });
      identities.push([file.name, file.size, sampledFingerprint, ...(startMode ? [startMode] : [])]);
      start += duration;
      progress?.(items.length / files.length);
    } finally { media.input.dispose(); }
  }
  const list = new File([JSON.stringify(identities)], `${ordered[0].file.name.replace(/\.[^.]+$/, "")} + ${files.length - 1} more.mp4`,
    { type: "application/vnd.volleysplice.recordings", lastModified: Math.max(...files.map(f => f.lastModified)) });
  recordingFingerprints.set(list, await sourceFileFingerprint(list));
  originals.set(list, items);
  return list;
}
