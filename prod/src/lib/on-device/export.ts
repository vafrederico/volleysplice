import {
  AppendOnlyStreamTarget,
  AudioSampleSource,
  Mp4OutputFormat,
  Output,
  StreamTarget,
  VideoSample,
  VideoSampleSource,
  type StreamTargetChunk,
} from "mediabunny";

import { audioSamples, videoSamples } from "./recording-samples";
import { openLocalMedia } from "./media";
import { selectExportEncoders } from "./export-encoders";
import { videoProcessingWarning } from "./video-codecs";
import {
  clipSampleToInterval,
  normalizeExportIntervals,
  timelinesHaveMatchingDuration,
  type ExportInterval,
} from "./export-math";
import { holdScreenWakeLock, type WakeLockState } from "./wake-lock";
import {
  exportFilename,
  requestVideoExportTarget,
  supportsOpfsExport,
  type PreparedVideoExport,
  type VideoExportTarget,
} from "./export-delivery";
import { startServiceWorkerStreamDownload } from "./stream-download";
import {
  drawScoreOverlay,
  prepareScoreOverlay,
  scorePointTimelineSnapshot,
  scoreOverlaySnapshot,
  type PreparedScoreOverlay,
  type ScoreOverlayOptions,
} from "../score-overlay";

export type { ExportInterval } from "./export-math";
export type { PreparedVideoExport } from "./export-delivery";
export type { ScoreOverlayOptions } from "../score-overlay";

export type ExportProgress = {
  videoWarning?: string;
  completedSeconds: number;
  totalSeconds: number;
  elapsedSeconds: number;
  detail: string;
};

type ExportDestination = {
  kind: "direct" | "opfs" | "stream";
  createWritable(): Promise<WritableStream<unknown>>;
  finish(): Promise<PreparedVideoExport | null>;
  discard(): Promise<void>;
};

const OPFS_EXPORT_NAME = "volleycut-latest-export.mp4";
export type VideoExportMode = "compatible" | "opfs" | "stream-download";

export type VideoExportOptions = {
  scoreOverlay?: ScoreOverlayOptions;
  target?: VideoExportTarget;
};

type ExportCanvas = HTMLCanvasElement | OffscreenCanvas;
type ExportCanvasContext =
  | CanvasRenderingContext2D
  | OffscreenCanvasRenderingContext2D;

function createExportCanvas(width: number, height: number): {
  canvas: ExportCanvas;
  context: ExportCanvasContext;
} {
  const canvas: ExportCanvas = typeof OffscreenCanvas === "function"
    ? new OffscreenCanvas(width, height)
    : Object.assign(document.createElement("canvas"), { width, height });
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("This browser cannot draw the score overlay.");
  return { canvas, context };
}

async function chooseExportDestination(
  fileName: string,
  mode: VideoExportMode,
  target: VideoExportTarget | null,
): Promise<ExportDestination> {
  if (target) {
    return {
      kind: "direct",
      createWritable: () => target.createWritable(),
      finish: async () => null,
      discard: async () => undefined,
    };
  }
  if (mode === "stream-download") {
    const download = await startServiceWorkerStreamDownload(fileName);
    if (download) {
      return {
        kind: "stream",
        createWritable: async () => download.writable,
        finish: async () => null,
        discard: () => download.cancel("The video export stopped before completion."),
      };
    }
    // No download was started. Fall through to private storage without
    // requesting a picker after the initiating click's activation has expired.
  }

  if (!supportsOpfsExport()) {
    throw new Error(
      "Video export needs either direct file access or origin-private file storage in this browser.",
    );
  }

  const root = await navigator.storage.getDirectory();
  const fileHandle = await root.getFileHandle(OPFS_EXPORT_NAME, { create: true });
  if (typeof fileHandle.createWritable !== "function") {
    await root.removeEntry(OPFS_EXPORT_NAME).catch(() => undefined);
    throw new Error("This browser can open origin-private storage but cannot write the exported video.");
  }

  return {
    kind: "opfs",
    createWritable: () => fileHandle.createWritable({ keepExistingData: false }),
    finish: async () => {
      const storedFile = await fileHandle.getFile();
      return {
        file: new File([storedFile], fileName, {
          type: "video/mp4",
          lastModified: storedFile.lastModified,
        }),
        fileName,
      };
    },
    discard: () => root.removeEntry(OPFS_EXPORT_NAME).catch(() => undefined),
  };
}

export async function exportRawQualityReel(
  file: File,
  requestedIntervals: readonly ExportInterval[],
  onProgress?: (progress: ExportProgress) => void,
  expectedTimelineDuration?: number,
  onWakeLockState?: (state: WakeLockState) => void,
  mode: VideoExportMode = "compatible",
  options: VideoExportOptions = {},
): Promise<PreparedVideoExport | null> {
  // Invoke the native picker during the click. Stream and storage setup can wait.
  const target = options.target ?? (mode === "compatible" ? await requestVideoExportTarget(file.name) : null);
  const media = await openLocalMedia(file);
  let destination: ExportDestination;
  let encoders: Awaited<ReturnType<typeof selectExportEncoders>>;
  let intervals: ExportInterval[];
  let preparedScoreOverlay: PreparedScoreOverlay | null;
  try {
    if (
      expectedTimelineDuration !== undefined &&
      !timelinesHaveMatchingDuration(media.info.duration, expectedTimelineDuration)
    ) {
      throw new Error(
        `The source is ${media.info.duration.toFixed(2)} s long, but the analyzed timeline is ${expectedTimelineDuration.toFixed(2)} s.`,
      );
    }
    intervals = normalizeExportIntervals(requestedIntervals, media.info.duration);
    if (!intervals.length) throw new Error("Select at least one non-empty interval before exporting.");
    preparedScoreOverlay = options.scoreOverlay ? prepareScoreOverlay(options.scoreOverlay) : null;
    encoders = await selectExportEncoders(media.info);
    destination = await chooseExportDestination(exportFilename(file.name), mode, target);
  } catch (error) {
    media.input.dispose();
    throw error;
  }
  const totalSeconds = intervals.reduce((total, interval) => total + interval.end - interval.start, 0);

  let writable: WritableStream<unknown>;
  try {
    writable = await destination.createWritable();
  } catch (error) {
    media.input.dispose();
    await destination.discard();
    throw error;
  }
  const output = new Output({
    format: new Mp4OutputFormat({
      fastStart: destination.kind === "stream" ? "fragmented" : false,
    }),
    target:
      destination.kind === "stream"
        ? new AppendOnlyStreamTarget(writable as WritableStream<Uint8Array>)
        : new StreamTarget(writable as WritableStream<StreamTargetChunk>, {
            chunked: true,
            chunkSize: 1024 * 1024,
          }),
  });
  const videoSource = new VideoSampleSource({
    codec: "avc",
    ...encoders.video,
    keyFrameInterval: 2,
    ...(media.parts && { sizeChangeBehavior: "passThrough" as const,
      transform: { width: media.info.width, height: media.info.height, fit: "contain" as const } }),
  });
  // Overlay frames are rendered in display orientation, so rotation is baked in.
  output.addVideoTrack(videoSource, {
    rotation: preparedScoreOverlay || media.parts ? 0 : media.info.rotation,
  });
  const audioSource = media.audioTrack
    ? new AudioSampleSource({ codec: "aac", quality: encoders.audioQuality })
    : null;
  if (audioSource) output.addAudioTrack(audioSource);

  const releaseWakeLock = await holdScreenWakeLock(onWakeLockState ?? (() => undefined));
  let outputStarted = false;
  let encodingStartedAt = 0;
  let lastProgressAt = -Infinity;
  let progressTimer: number | null = null;
  let currentCompletedSeconds = 0;
  let currentDetail = "Preparing original local video";
  const videoWarning = videoProcessingWarning(
    media.info.videoCodec, media.decoderAcceleration, encoders.video.hardwareAcceleration,
  );
  const emitProgress = () => {
    const now = performance.now();
    onProgress?.({
      videoWarning,
      completedSeconds: currentCompletedSeconds,
      totalSeconds,
      elapsedSeconds: encodingStartedAt > 0 ? (now - encodingStartedAt) / 1000 : 0,
      detail: currentDetail,
    });
  };
  const reportProgress = (completedSeconds: number, detail: string, force = false) => {
    const now = performance.now();
    currentCompletedSeconds = completedSeconds;
    currentDetail = detail;
    if (!force && now - lastProgressAt < 250) return;
    lastProgressAt = now;
    emitProgress();
  };

  try {
    await output.start();
    outputStarted = true;
    encodingStartedAt = performance.now();
    reportProgress(0, `Encoding original ${media.info.width}×${media.info.height} frames`, true);
    progressTimer = window.setInterval(emitProgress, 500);

    const videoPump = async () => {
      const overlaySurface = preparedScoreOverlay
        ? createExportCanvas(media.info.width, media.info.height)
        : null;
      let outputOffset = 0;
      try {
        for (const interval of intervals) {
          let first = true;
          const clipDuration = interval.end - interval.start;
          for await (const sample of videoSamples(media, interval.start, interval.end)) {
            try {
              const timing = clipSampleToInterval(sample.timestamp, sample.duration, interval);
              if (!timing) continue;
              const outputTimestamp = outputOffset + timing.timestamp;
              const sourceTimestamp = interval.start + timing.timestamp;
              if (overlaySurface && preparedScoreOverlay) {
                overlaySurface.context.clearRect(
                  0,
                  0,
                  media.info.width,
                  media.info.height,
                );
                sample.draw(
                  overlaySurface.context,
                  0,
                  0,
                  media.info.width,
                  media.info.height,
                );
                drawScoreOverlay(
                  overlaySurface.context,
                  media.info.width,
                  media.info.height,
                  scoreOverlaySnapshot(preparedScoreOverlay, sourceTimestamp),
                  scorePointTimelineSnapshot(
                    preparedScoreOverlay,
                    sourceTimestamp,
                  ),
                  preparedScoreOverlay.renderPointTimeline,
                  preparedScoreOverlay.fadeScoreOverlay,
                );
                const overlaidSample = new VideoSample(overlaySurface.canvas, {
                  timestamp: outputTimestamp,
                  duration: timing.duration,
                });
                try {
                  await videoSource.add(
                    overlaidSample,
                    first ? { keyFrame: true } : undefined,
                  );
                } finally {
                  overlaidSample.close();
                }
              } else {
                sample.setTimestamp(outputTimestamp);
                sample.setDuration(timing.duration);
                await videoSource.add(sample, first ? { keyFrame: true } : undefined);
              }
              first = false;
              reportProgress(
                Math.min(totalSeconds, outputOffset + timing.timestamp + timing.duration),
                `Encoding original ${media.info.width}×${media.info.height} frames`,
              );
            } finally {
              sample.close();
            }
          }
          outputOffset += clipDuration;
        }
      } finally {
        videoSource.close();
      }
    };

    const audioPump = async () => {
      if (!audioSource || !media.audioTrack) return;
      let outputOffset = 0;
      try {
        for (const interval of intervals) {
          for await (const sample of audioSamples(media, interval.start, interval.end)) {
            let outgoing = sample;
            try {
              const firstFrame = Math.max(
                0,
                Math.round((interval.start - sample.timestamp) * sample.sampleRate),
              );
              const endFrame = Math.min(
                sample.numberOfFrames,
                Math.round((interval.end - sample.timestamp) * sample.sampleRate),
              );
              if (endFrame <= firstFrame) continue;
              if (firstFrame > 0 || endFrame < sample.numberOfFrames) {
                outgoing = sample.trim(firstFrame, endFrame);
                sample.close();
              }
              outgoing.setTimestamp(outputOffset + Math.max(0, outgoing.timestamp - interval.start));
              await audioSource.add(outgoing);
            } finally {
              outgoing.close();
            }
          }
          outputOffset += interval.end - interval.start;
        }
      } finally {
        audioSource.close();
      }
    };

    await Promise.all([videoPump(), audioPump()]);
    reportProgress(
      totalSeconds,
      destination.kind === "opfs"
        ? "Finalizing MP4 in private device storage"
        : destination.kind === "stream"
          ? "Sending final MP4 bytes to browser download"
        : "Finalizing MP4 on disk",
      true,
    );
    await output.finalize();
    const prepared = await destination.finish();
    reportProgress(
      totalSeconds,
      prepared
        ? "MP4 ready to share or save"
        : destination.kind === "stream"
          ? "MP4 stream handed to browser download"
          : "MP4 saved from the original local video",
      true,
    );
    return prepared;
  } catch (error) {
    if (outputStarted && output.state !== "finalized" && output.state !== "canceled") {
      await output.cancel().catch(() => undefined);
    }
    await destination.discard();
    throw error;
  } finally {
    if (progressTimer !== null) window.clearInterval(progressTimer);
    media.input.dispose();
    await releaseWakeLock();
  }
}
