import { awaitWithAbort } from "./abortable.ts";

export type TimestampedClosableSample<Sample> = {
  timestamp: number;
  clone(): Sample;
  close(): void;
};

export type SequentialSampleSource<Sample> = {
  samples(startTimestamp?: number, endTimestamp?: number): AsyncGenerator<Sample, void, unknown>;
};

export type SelectedFrameProcessor<Sample> = {
  depth: number;
  /** Release queued originals if preparation stops during a decoder wait. */
  fallback?: AbortSignal;
  onWait?: (milliseconds: number) => void;
  /** Own the supplied clone and return an independently closable result. */
  prepare(sample: Sample): Promise<Sample>;
};

// The selector lends samples until its next iteration. Adjacent targets can
// select the very same picture, even across the image and motion schedules.
// Use object identity here: two distinct source pictures can share a PTS.
async function* prepareSelectedFrames<Sample extends TimestampedClosableSample<Sample>>(
  selected: AsyncGenerator<Sample | null, void, unknown>,
  processor: SelectedFrameProcessor<Sample>,
): AsyncGenerator<Sample | null, void, unknown> {
  const pending: { source: Sample | null; copies: number; result: Promise<Sample | null> }[] = [];
  async function* oldest() {
    const entry = pending.shift()!;
    const start = processor.onWait ? performance.now() : 0;
    const frame = await entry.result;
    try {
      processor.onWait?.(performance.now() - start);
      for (let i = 0; i < entry.copies; i++) yield frame?.clone() ?? null;
    } finally {
      frame?.close();
    }
  }
  try {
    while (true) {
      const next = selected.next();
      // A decoder can be blocked by the very surfaces the pool returned
      // on failure. Drain them before waiting for the next picture again.
      if (pending.length && processor.fallback) {
        try {
          await awaitWithAbort(next, processor.fallback);
        } catch (error) {
          if (error !== processor.fallback.reason) throw error;
          while (pending.length) yield* oldest();
        }
      }
      const row = await next;
      if (row.done) break;
      const source = row.value;
      const last = pending.at(-1);
      if (last && last.source === source) {
        last.copies++;
        continue;
      }
      while (pending.length && (pending.length >= processor.depth || processor.fallback?.aborted)) yield* oldest();
      if (processor.fallback?.aborted) {
        yield source?.clone() ?? null;
        continue;
      }
      const result = source ? processor.prepare(source.clone()) : Promise.resolve(null);
      void result.catch(() => {}); // Observed in presentation order.
      pending.push({ source, copies: 1, result });
    }
    while (pending.length) yield* oldest();
  } finally {
    for (const entry of pending) void entry.result.then(frame => frame?.close(), () => {});
    await selected.return(undefined);
  }
}

async function* selectFromSequentialPass<
  Sample extends TimestampedClosableSample<Sample>,
>(
  source: SequentialSampleSource<Sample>,
  timestamps: readonly number[],
  onSourceFrame: () => void,
  exclusiveEnd: number | undefined,
  nearest: boolean,
  targetEnd?: (index: number) => number,
  borrow = false,
): AsyncGenerator<Sample | null, void, unknown> {
  if (timestamps.length === 0) return;
  const sampleIterator = source.samples(timestamps[0], exclusiveEnd);
  let candidate: Sample | null = null;
  let lookahead: Sample | null = null;
  let targetIndex = 0;
  try {
    while (targetIndex < timestamps.length) {
      const next = await sampleIterator.next();
      if (next.done) break;
      const sample = next.value;
      lookahead = sample;
      onSourceFrame();
      while (
        targetIndex < timestamps.length &&
        (nearest ? sample.timestamp >= timestamps[targetIndex]! - 1e-10
          : sample.timestamp - timestamps[targetIndex]! > 1e-10)
      ) {
        const target = timestamps[targetIndex]!;
        // Training/native use nearest presentation time; ties choose earlier.
        // Preserve one row per target even when several targets share a frame.
        // The image head may read beyond the game window. A visual row
        // approaching that boundary can only use the last in-window frame.
        const selected = !nearest || (targetEnd && sample.timestamp >= targetEnd(targetIndex)) ? candidate
          : candidate && target - candidate.timestamp <= sample.timestamp - target + 1e-10
            ? candidate : sample;
        yield borrow ? selected : selected?.clone() ?? null;
        targetIndex += 1;
      }
      candidate?.close();
      candidate = sample;
      lookahead = null;
    }
    while (targetIndex < timestamps.length) {
      yield borrow ? candidate : candidate?.clone() ?? null;
      targetIndex += 1;
    }
  } finally {
    candidate?.close();
    lookahead?.close();
    await sampleIterator.return(undefined);
  }
}

/** Preserve the frozen score-specialist preceding-frame contract. */
export function samplesAtTimestampsFromSequentialPass<Sample extends TimestampedClosableSample<Sample>>(
  source: SequentialSampleSource<Sample>, timestamps: readonly number[], onSourceFrame: () => void,
  _exclusiveEnd?: number,
) {
  return selectFromSequentialPass(source, timestamps, onSourceFrame, undefined, false);
}

/** AV rows use nearest actual PTS without decoding beyond the analysis window. */
export function nearestSamplesAtTimestampsFromSequentialPass<Sample extends TimestampedClosableSample<Sample>>(
  source: SequentialSampleSource<Sample>, timestamps: readonly number[], onSourceFrame: () => void,
  exclusiveEnd?: number,
  processor?: SelectedFrameProcessor<Sample>,
) {
  const selected = selectFromSequentialPass(source, timestamps, onSourceFrame, exclusiveEnd, true, undefined, !!processor);
  return processor ? prepareSelectedFrames(selected, processor) : selected;
}

export type ImageSamplingPlan<Sample> = {
  times: Float64Array;
  end: number;
  /** Borrow the sample until this callback returns. */
  encode: (sample: Sample, index: number) => Promise<void>;
};

/**
 * Share one presentation-order pass. Each consumer gets its own clone even
 * when the two grids coincide, so it can transfer the frame independently.
 * Image context extends on both sides of the visual grid and may be needed
 * even when all motion rows came from a checkpoint.
 */
export async function* sampleMotionAndImages<Sample extends TimestampedClosableSample<Sample>>(
  createSource: (targets: readonly number[]) => SequentialSampleSource<Sample>,
  motionTimes: readonly number[],
  motionEnd: number,
  images: ImageSamplingPlan<Sample>,
  onSourceFrame: () => void,
  processor?: SelectedFrameProcessor<Sample>,
): AsyncGenerator<Sample | null, void, unknown> {
  const targets: number[] = [];
  const imageRows = new Map<number, number>();
  let motion = 0;
  for (let image = 0; image < images.times.length; image++) {
    const time = images.times[image];
    while (motion < motionTimes.length && motionTimes[motion] < time) targets.push(motionTimes[motion++]);
    imageRows.set(targets.length, image);
    targets.push(time);
  }
  while (motion < motionTimes.length) targets.push(motionTimes[motion++]);
  const selected = selectFromSequentialPass(
    createSource(targets), targets, onSourceFrame, images.end, true,
    index => imageRows.has(index) ? images.end : motionEnd, !!processor,
  );
  const samples = processor ? prepareSelectedFrames(selected, processor) : selected;
  let row = 0;
  for await (const sample of samples) {
    const image = imageRows.get(row++);
    if (image === undefined) {
      yield sample;
    } else {
      if (!sample) throw new Error("The video decoder omitted an image sample.");
      try {
        await images.encode(sample, image);
      } finally {
        sample.close();
      }
    }
  }
}
