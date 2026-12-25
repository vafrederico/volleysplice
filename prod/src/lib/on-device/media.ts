import { recordingsFor } from "./recording-list.ts";
import {
  ALL_FORMATS,
  BlobSource,
  CustomSource,
  Input,
  UrlSource,
  type InputAudioTrack,
  type InputVideoTrack,
} from "mediabunny";

import { isIosBrowser } from "./browser-support.ts";
import { createFileStreamReader } from "./file-stream.ts";
import type { OnDeviceMediaInfo, VideoDecoderAcceleration } from "./types";
import { selectVideoDecoder } from "./video-codecs.ts";

type MediaPart = OpenedMedia & { start: number };
export type OpenedMedia = {
  parts?: MediaPart[];
  input: Pick<Input, "dispose">;
  videoTrack: InputVideoTrack;
  decoderAcceleration: VideoDecoderAcceleration;
  audioTrack: InputAudioTrack | null;
  info: OnDeviceMediaInfo;
};

const MAX_SOURCE_CACHE_SIZE = 8 * 1024 * 1024;

type ProbeMessages = { unreadable: string; noVideo: string };

async function probeMedia(input: Input, messages: ProbeMessages): Promise<OpenedMedia> {
  try {
    if (!(await input.canRead())) {
      throw new Error(messages.unreadable);
    }

    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) {
      throw new Error(messages.noVideo);
    }
    const [audioTrack, videoCodec] = await Promise.all([
      input.getPrimaryAudioTrack(),
      videoTrack.getCodec(),
    ]);
    const [duration, decoderAcceleration, canDecodeAudio] = await Promise.all([
      input.computeDuration(),
      selectVideoDecoder(videoTrack, videoCodec ?? "unknown"),
      audioTrack ? audioTrack.canDecode() : Promise.resolve(true),
    ]);
    const [width, height, rotation, videoCodecString] = await Promise.all([
      videoTrack.getDisplayWidth(),
      videoTrack.getDisplayHeight(),
      videoTrack.getRotation(),
      videoTrack.getCodecParameterString(),
    ]);
    const [audioCodec, sampleRate, channels] = audioTrack
      ? await Promise.all([
          audioTrack.getCodec(),
          audioTrack.getSampleRate(),
          audioTrack.getNumberOfChannels(),
        ])
      : [null, null, null];

    const info: OnDeviceMediaInfo = {
      duration,
      mimeType: await input.getMimeType(),
      width,
      height,
      rotation,
      videoCodec: videoCodec ?? "unknown",
      videoCodecString,
      canDecodeVideo: true,
      hasAudio: audioTrack !== null,
      audioCodec: audioCodec ?? null,
      sampleRate,
      channels,
      canDecodeAudio,
    };
    return { input, videoTrack, audioTrack, info, decoderAcceleration };
  } catch (error) {
    input.dispose();
    throw error;
  }
}

function isDesktopMacChrome() {
  if (typeof navigator === "undefined" || isIosBrowser()) return false;
  const { userAgent } = navigator;
  return /Macintosh/.test(userAgent) && /\bChrome\/\d/.test(userAgent)
    && !/\b(?:Edg|OPR|Vivaldi|Chromium)\//.test(userAgent);
}

export async function openLocalMedia(
  file: File,
  options?: { analyzeAudio: boolean; signal?: AbortSignal },
): Promise<OpenedMedia> {
  const signal = options?.signal;
  signal?.throwIfAborted();
  const recordings = recordingsFor(file);
  if (recordings) {
    const parts: MediaPart[] = [];
    try {
      for (const item of recordings) {
        const opened = await openLocalMedia(item.file, options);
        parts.push({ ...opened, start: item.start, info: { ...opened.info, duration: item.duration } });
      }
      const first = parts[0];
      const sound = parts.find(part => part.audioTrack);
      return {
        ...first, parts, input: { dispose() { for (const part of parts) part.input.dispose(); } },
        audioTrack: sound?.audioTrack ?? null,
        info: {
          ...first.info, duration: parts.reduce((sum, part) => sum + part.info.duration, 0),
          hasAudio: !!sound, audioCodec: sound?.info.audioCodec ?? null,
          sampleRate: sound?.info.sampleRate ?? null, channels: sound?.info.channels ?? null,
          canDecodeAudio: parts.every(part => part.info.canDecodeAudio),
        },
      };
    } catch (error) {
      for (const part of parts) part.input.dispose();
      throw error;
    }
  }
  // Reopening sparse AAC ranges stalled for over a second each in macOS
  // Chrome. Other browsers and non-analysis callers keep the default cache.
  const streaming = options?.analyzeAudio && isDesktopMacChrome() && typeof file.stream === "function";
  // Use high-latency prefetch to group nearby requests. Both tracks share
  // the same local File and cache. No network requests are made.
  const source = streaming ? new CustomSource({
    getSize: () => file.size,
    ...createFileStreamReader(file),
    prefetchProfile: "network",
    // Allow room for two 8 MiB read-ahead windows per track.
    maxCacheSize: 32 * 1024 * 1024,
  }) : new BlobSource(file, { maxCacheSize: MAX_SOURCE_CACHE_SIZE });
  const input = new Input({ source, formats: ALL_FORMATS });
  // The caller can only dispose the input itself once probing has completed.
  const close = () => input.dispose();
  signal?.addEventListener("abort", close, { once: true });
  try {
    return await probeMedia(input, {
      unreadable: "This browser cannot read the selected media container.",
      noVideo: "The selected file has no video track.",
    });
  } finally {
    signal?.removeEventListener("abort", close);
  }
}

// Timeline export only needs container metadata, even if the browser can't decode the codec.
export async function timelineSources(file: File) {
  const recordings = recordingsFor(file);
  if (!recordings) return [await timelineSource(file)];
  const sources = [];
  for (const recording of recordings) {
    // Use the same video-only boundaries as the review timeline, excluding AAC padding.
    sources.push({ ...await timelineSource(recording.file), duration: recording.duration });
  }
  return sources;
}

async function timelineSource(file: File) {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  try {
    const video = await input.getPrimaryVideoTrack();
    if (!video) throw new Error("The recording has no video track.");
    const audio = await input.getPrimaryAudioTrack();
    const [stats, duration, width, height, channels, sampleRate] = await Promise.all([
      video.computePacketStats(600), input.computeDuration(), video.getDisplayWidth(),
      video.getDisplayHeight(), audio?.getNumberOfChannels(), audio?.getSampleRate(),
    ]);
    return { name: file.name, duration, width, height, fps: stats.averagePacketRate,
      channels: channels ?? 0, sampleRate: sampleRate ?? 0 };
  } finally {
    input.dispose();
  }
}

export function openUrlMedia(
  url: string | URL | Request,
  requestInit?: Omit<RequestInit, "signal">,
): Promise<OpenedMedia> {
  return probeMedia(new Input({
    source: new UrlSource(url, {
      maxCacheSize: MAX_SOURCE_CACHE_SIZE,
      requestInit,
    }),
    formats: ALL_FORMATS,
  }), {
    unreadable: "This browser cannot read the requested media container.",
    noVideo: "The requested media has no video track.",
  });
}

export function* analysisTimestamps(duration: number, fps: number) {
  const count = Math.max(1, Math.ceil(duration * fps));
  for (let index = 0; index < count; index += 1) {
    const timestamp = index / fps;
    if (timestamp >= duration) break;
    yield timestamp;
  }
}
