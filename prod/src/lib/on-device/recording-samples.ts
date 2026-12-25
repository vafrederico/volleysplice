import { AudioSampleSink, CanvasSink, VideoSampleSink, type VideoSample } from "mediabunny";
import type { OpenedMedia } from "./media";
import { createSparseVideoSource } from "./sparse-video-source.ts";

export function partsOf(media: OpenedMedia) {
  return media.parts ?? [{ ...media, start: 0 }];
}

function* ranges(media: OpenedMedia, start: number, end: number) {
  const parts = partsOf(media);
  for (const [index, part] of parts.entries()) {
    const from = Math.max(0, start - part.start);
    const to = Math.min(part.info.duration, end - part.start);
    if (from < to) yield { part, next: parts[index + 1], from, to };
  }
}

export function recordingSource(media: OpenedMedia, targets: readonly number[], acceleration: HardwareAcceleration,
  signal?: AbortSignal, count?: () => void) {
  if (!media.parts) return createSparseVideoSource(media.videoTrack, targets, acceleration, signal, count);
  return {
    async *samples(start = targets[0], end = Infinity) {
      for (const { part, from, to } of ranges(media, start, end)) {
        const times = localTimes(part.start, part.info.duration, targets);
        if (!times.length) continue;
        const source = createSparseVideoSource(part.videoTrack, times, part.decoderAcceleration, signal, count);
        for await (const sample of source.samples(from, to)) {
          sample.setTimestamp(sample.timestamp + part.start);
          yield sample;
        }
      }
    },
  };
}

function localTimes(start: number, duration: number, targets: readonly number[]) {
  return targets.filter(t => t >= start && t < start + duration).map(t => t - start);
}

export async function* samplesAt(media: OpenedMedia, targets: readonly number[], acceleration: HardwareAcceleration) {
  for (const part of partsOf(media)) {
    const times = media.parts ? localTimes(part.start, part.info.duration, targets) : targets;
    const sink = new VideoSampleSink(part.videoTrack, { hardwareAcceleration: media.parts ? part.decoderAcceleration : acceleration });
    for await (const sample of sink.samplesAtTimestamps(times)) {
      if (part.start && sample) sample.setTimestamp(sample.timestamp + part.start);
      yield sample;
    }
  }
}

export async function* canvasesAt(media: OpenedMedia, targets: readonly number[], options: ConstructorParameters<typeof CanvasSink>[1]) {
  for (const part of partsOf(media)) {
    const times = media.parts ? localTimes(part.start, part.info.duration, targets) : targets;
    const sink = new CanvasSink(part.videoTrack, options);
    for await (const frame of sink.canvasesAtTimestamps(times)) {
      yield frame && { ...frame, timestamp: frame.timestamp + part.start };
    }
  }
}

export async function* videoSamples(media: OpenedMedia, start: number, end: number): AsyncGenerator<VideoSample> {
  for (const { part, from, to } of ranges(media, start, end)) {
    const sink = new VideoSampleSink(part.videoTrack, { hardwareAcceleration: part.decoderAcceleration });
    for await (const sample of sink.samples(from, to)) {
      if (part.start) sample.setTimestamp(part.start + sample.timestamp);
      yield sample;
    }
  }
}

export async function* audioSamples(media: OpenedMedia, start: number, end: number) {
  for (const { part, next, from, to } of ranges(media, start, end)) {
    if (!part.audioTrack) continue;
    // Keep the last AAC packet up to the next audio start, without writing overlap.
    const limit = next ? part.info.duration + Math.max(0, await next.audioTrack?.getFirstTimestamp() ?? 0) : Infinity;
    for await (let sample of new AudioSampleSink(part.audioTrack).samples(from, to)) {
      if (sample.timestamp + sample.duration > limit) {
        const frames = Math.round((limit - sample.timestamp) * sample.sampleRate);
        if (frames <= 0) { sample.close(); continue; }
        if (frames < sample.numberOfFrames) {
          const trimmed = sample.trim(0, frames);
          sample.close();
          sample = trimmed;
        }
      }
      if (part.start) sample.setTimestamp(part.start + sample.timestamp);
      yield sample;
    }
  }
}
