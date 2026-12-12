import { VideoSample } from "mediabunny";
import type { OpenedMedia } from "./media";

type Slot = { worker: Worker; finish?: (frame: VideoFrame | null) => void };

/** Each lane owns a full-size canvas. Keep their combined area bounded. */
export function hdrWorkerCount(width: number, height: number, cores: number, memory: number) {
  if (![width, height, cores, memory].every(Number.isFinite) ||
      memory < 8 || cores < 8 || width <= 0 || height <= 0) return 0;
  const count = Math.min(10, Math.floor(cores / 2), Math.floor(24_000_000 / (width * height)));
  return count >= 4 ? count : 0;
}

export async function createHdrFramePool(media: OpenedMedia, signal?: AbortSignal, onFrame?: () => void,
  onWait?: (milliseconds: number) => void) {
  const { videoCodec } = media.info;
  if (videoCodec !== "hevc" && videoCodec !== "av1") return;
  if (typeof Worker === "undefined" ||
      typeof OffscreenCanvas === "undefined" || typeof VideoFrame === "undefined") return;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 0;
  const depth = hdrWorkerCount(media.info.width, media.info.height, navigator.hardwareConcurrency, memory);
  if (!depth) return;
  const transfer = (await media.videoTrack.getColorSpace().catch(() => null))?.transfer as string | undefined;
  if (transfer !== "hlg" && transfer !== "pq") return;
  if (await media.videoTrack.canBeTransparent().catch(() => true)) return;
  signal?.throwIfAborted();
  const slots: Slot[] = [];
  const fallback = new AbortController();
  const dispose = () => {
    if (fallback.signal.aborted) return;
    fallback.abort();
    signal?.removeEventListener("abort", dispose);
    for (const slot of slots) {
      slot.worker.terminate();
      slot.finish?.(null);
    }
  };
  signal?.addEventListener("abort", dispose, { once: true });
  function start() {
    const worker = new Worker(new URL("./hdr-frame-worker.ts", import.meta.url), { type: "module" });
    const slot: Slot = { worker };
    slots.push(slot);
    worker.onmessage = (event: MessageEvent<VideoFrame | null>) => {
      if (!event.data) dispose();
      else if (slot.finish) slot.finish(event.data);
      else event.data.close();
    };
    worker.onerror = worker.onmessageerror = dispose;
    return slot;
  }

  return {
    depth,
    fallback: fallback.signal,
    dispose, onWait,
    async prepare(sample: VideoSample): Promise<VideoSample> {
      if (fallback.signal.aborted) return sample;
      if (sample.displayWidth !== media.info.width || sample.displayHeight !== media.info.height ||
          sample.visibleRect.width !== sample.squarePixelWidth || sample.visibleRect.height !== sample.squarePixelHeight) {
        dispose();
        return sample;
      }
      // Hold the original only until conversion finishes. If a worker is
      // unavailable, fall back to the regular per-consumer draws for this run.
      let frame: VideoFrame | undefined;
      let output: VideoFrame | null = null;
      let converted: VideoSample;
      try {
        const slot = slots.find(candidate => !candidate.finish) ?? start();
        frame = sample.toVideoFrame();
        const input = frame;
        output = await new Promise<VideoFrame | null>(resolve => {
          const timeout = setTimeout(dispose, 15_000);
          slot.finish = result => {
            clearTimeout(timeout);
            slot.finish = undefined;
            resolve(result);
          };
          slot.worker.postMessage(input, [input]);
        });
        if (!output) return sample;
        converted = new VideoSample(output, {
          timestamp: sample.timestamp, duration: sample.duration, rotation: sample.rotation,
        });
      } catch {
        output?.close();
        dispose();
        return sample;
      } finally {
        frame?.close();
      }
      sample.close();
      onFrame?.();
      return converted;
    },
  };
}
