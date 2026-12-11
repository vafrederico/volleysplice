import {
  EncodedPacketSink,
  MP4,
  QTFF,
  VideoSample,
  VideoSampleSink,
  type EncodedPacket,
  type InputVideoTrack,
} from "mediabunny";
import { awaitWithAbort } from "./abortable.ts";
import type { SequentialSampleSource } from "./sequential-samples.ts";
import { bracketTimestamps, classifyAvcPacket, progressiveAvcLengthSize } from "./sparse-avc.ts";

// Bound compressed lookahead independently of file length and GOP length.
async function* packetBatches(
  sink: EncodedPacketSink,
  key: EncodedPacket,
  targets: readonly number[],
  lengthSize: number,
  decodedTime: () => number,
  signal?: AbortSignal,
) {
  let next: EncodedPacket | null = key;
  let target = 0;
  let latest = -Infinity;
  while (next) {
    const batch: EncodedPacket[] = [];
    let bytes = 0;
    do {
      signal?.throwIfAborted();
      if (next.sideData.alpha) throw new Error("Alpha requires the full decoder");
      batch.push(next);
      bytes += next.byteLength;
      latest = Math.max(latest, next.timestamp);
      if (batch.length >= 64 || bytes >= 4 * 1024 * 1024) break;
      next = await awaitWithAbort(sink.getNextPacket(next), signal);
    } while (next);
    yield batch;
    if (!next) break;
    // Score specialists often have many seconds between windows. Only jump
    // once the decoder has *output* a frame beyond the prior target, so its
    // preceding and following pictures are both settled even with B-frames.
    const decoded = decodedTime();
    while (target < targets.length && targets[target] + 1e-10 < decoded) target++;
    if (target < targets.length && targets[target] - latest > 1) {
      const seek = await awaitWithAbort(sink.getKeyPacket(targets[target]), signal);
      if (seek && seek.timestamp > latest && seek.timestamp <= targets[target]
        && seek.sequenceNumber > next.sequenceNumber && classifyAvcPacket(seek.data, lengthSize, "idr")) {
        next = seek;
        continue;
      }
    }
    next = await awaitWithAbort(sink.getNextPacket(next), signal);
  }
}

async function* decodeAvc(
  track: InputVideoTrack,
  config: VideoDecoderConfig,
  lengthSize: number,
  targets: readonly number[],
  start: number,
  end: number,
  signal?: AbortSignal,
  onDecodedFrame?: () => void,
): AsyncGenerator<VideoSample, void, unknown> {
  const packets = new EncodedPacketSink(track);
  const key = await awaitWithAbort(packets.getKeyPacket(start, { verifyKeyPackets: true }), signal)
    ?? await awaitWithAbort(packets.getFirstKeyPacket({ verifyKeyPackets: true }), signal);
  if (!key) throw new Error("Missing AVC key packet");
  const [rotation, resolution] = await Promise.all([track.getRotation(), track.getTimeResolution()]);
  const round = (t: number) => Math.round(t * resolution) / resolution;
  const ready: VideoSample[] = [];
  const pending: { micros: number; timestamp: number; retain: boolean }[] = [];
  let lastMicros = -Infinity;
  let latestSubmitted = -Infinity;
  let failure: unknown;
  let ended = false;
  let resume: (() => void) | undefined;
  const wake = () => resume?.();
  const check = () => {
    signal?.throwIfAborted();
    if (failure) throw failure;
  };
  const decoder = new VideoDecoder({
    output(frame) {
      try {
        const expected = pending.shift();
        // Files with missing composition offsets or non-unique PTS may need
        // Mediabunny's special timestamp repair. Never emit a guessed frame.
        if (!expected || expected.micros !== frame.timestamp || frame.timestamp <= lastMicros) {
          throw new Error("Ambiguous decoded frame order");
        }
        lastMicros = frame.timestamp;
        onDecodedFrame?.();
        if (expected.timestamp >= end) ended = true;
        if (!ended && !failure && expected.retain) {
          ready.push(new VideoSample(frame, {
            timestamp: expected.timestamp, rotation, duration: round((frame.duration ?? 0) / 1e6),
          }));
          return;
        }
      } catch (error) {
        failure = error;
      } finally {
        wake();
      }
      frame.close();
    },
    error(error) { failure = error; wake(); },
  });
  decoder.ondequeue = wake;
  signal?.addEventListener("abort", wake);
  try {
    decoder.configure(config);
    for await (const batch of packetBatches(packets, key, targets, lengthSize, () => lastMicros / 1e6, signal)) {
      const retained = bracketTimestamps(batch.map(packet => round(packet.timestamp)), targets, end);
      for (const packet of batch) {
        check();
        while (!ended && (decoder.decodeQueueSize >= 16 || ready.length >= 3)) {
          if (ready.length) yield ready.shift()!;
          else await new Promise<void>(resolve => { resume = resolve; });
          check();
        }
        if (ended) break;
        const timestamp = round(packet.timestamp);
        const retain = retained.has(timestamp);
        const micros = packet.microsecondTimestamp;
        if (pending.length > 96 || micros <= lastMicros) throw new Error("Unexpected AVC decode delay");
        // Only omit pictures whose PTS precedes an already-submitted frame.
        // If composition offsets are missing, decode every picture so the
        // output check can detect the mismatch before a skip hides it.
        if (micros < latestSubmitted && !retain && packet.type === "delta"
          && classifyAvcPacket(packet.data, lengthSize, "disposable")) continue;
        latestSubmitted = Math.max(latestSubmitted, micros);
        let i = pending.length;
        while (i > 0 && pending[i - 1].micros > micros) i--;
        pending.splice(i, 0, { micros, timestamp, retain });
        decoder.decode(packet.toEncodedVideoChunk());
      }
      if (ended) break;
    }
    // Drain while flushing. Waiting for flush first can deadlock hardware
    // decoders that need the consumer to return a frame surface.
    if (!ended) {
      void decoder.flush().then(
        () => {
          if (pending.length) failure = new Error("AVC decoder omitted a frame");
          ended = true;
          wake();
        },
        error => { failure = error; wake(); },
      );
    }
    while (true) {
      check();
      if (ready.length) yield ready.shift()!;
      else if (ended) return;
      else await new Promise<void>(resolve => { resume = resolve; });
    }
  } finally {
    signal?.removeEventListener("abort", wake);
    if (decoder.state !== "closed") decoder.close();
    for (const sample of ready) sample.close();
  }
}

/** A sequential source specifically for the nearest/preceding selectors.
 * Pass every requested time in ascending order. Unrequested frames may be
 * absent. On unsupported input or decode failure, resume the full sink at
 * the last emitted PTS. Replaying that candidate is idempotent for both
 * selectors and preserves the last picture at a duplicate PTS. */
export function createSparseVideoSource(
  track: InputVideoTrack,
  timestamps: readonly number[],
  hardwareAcceleration: HardwareAcceleration = "prefer-hardware",
  signal?: AbortSignal,
  onDecodedFrame?: () => void,
): SequentialSampleSource<VideoSample> {
  return {
    async *samples(start = timestamps[0], end = Infinity) {
      signal?.throwIfAborted();
      if (!timestamps.length) return;
      let last = -Infinity;
      try {
        const format = await track.input.getFormat();
        if ((format === MP4 || format === QTFF) && typeof VideoDecoder !== "undefined"
          && await track.getInternalCodecId() === "avc1") {
          const config = await track.getDecoderConfig();
          const width = config && progressiveAvcLengthSize(config);
          if (width && config) {
            for await (const sample of decodeAvc(
              track, { ...config, hardwareAcceleration }, width, timestamps, start, end, signal, onDecodedFrame,
            )) {
              last = sample.timestamp;
              yield sample;
            }
            return;
          }
        }
      } catch {
        signal?.throwIfAborted();
      }
      const sink = new VideoSampleSink(track, { hardwareAcceleration });
      signal?.throwIfAborted();
      const samples = sink.samples(Math.max(start, last), end);
      const abort = () => { void samples.return(undefined); };
      signal?.addEventListener("abort", abort);
      try {
        for await (const sample of samples) {
          try {
            signal?.throwIfAborted();
            onDecodedFrame?.();
          } catch (error) {
            sample.close();
            throw error;
          }
          if (sample.timestamp < last) sample.close();
          else yield sample;
        }
        signal?.throwIfAborted();
      } finally {
        signal?.removeEventListener("abort", abort);
      }
    },
  };
}
