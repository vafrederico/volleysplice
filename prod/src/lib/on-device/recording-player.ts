import { recordingsFor } from "./recording-list";

type Clip = { url: string; start: number; duration: number };
const byUrl = new Map<string, { clips: Clip[]; index: number }>();

export function previewUrl(file: File) {
  const list = recordingsFor(file);
  if (!list) return URL.createObjectURL(file);
  const clips = list.map(({ file, start, duration }) => ({ url: URL.createObjectURL(file), start, duration }));
  clips.forEach(({ url }, index) => byUrl.set(url, { clips, index }));
  return clips[0].url;
}

export function releasePreview(url: string) {
  const list = byUrl.get(url);
  if (!list) return URL.revokeObjectURL(url);
  for (const part of list.clips) {
    URL.revokeObjectURL(part.url);
    byUrl.delete(part.url);
  }
}

export function position(video: HTMLVideoElement) {
  const list = byUrl.get(video.src);
  return video.currentTime + (list ? list.clips[list.index].start : 0);
}

export function seek(video: HTMLVideoElement, time: number) {
  const list = byUrl.get(video.src);
  if (!list) {
    video.currentTime = Number.isFinite(video.duration) ? Math.min(time, video.duration) : time;
    return;
  }
  const clip = list.clips.find(c => time < c.start + c.duration) ?? list.clips[list.clips.length - 1];
  if (video.src !== clip.url) {
    const playing = !video.paused;
    const rate = video.playbackRate;
    video.src = clip.url;
    video.playbackRate = rate;
    if (playing) void video.play().catch(() => {});
  }
  video.currentTime = Math.max(0, Math.min(clip.duration, time - clip.start));
}

export function hasNext(video: HTMLVideoElement) {
  const list = byUrl.get(video.src);
  return !!list && list.index + 1 < list.clips.length;
}

export function advance(video: HTMLVideoElement) {
  const list = byUrl.get(video.src);
  if (!list || !hasNext(video)) return false;
  seek(video, list.clips[list.index + 1].start);
  void video.play().catch(() => {});
  return true;
}
