export type TimestampedClosableSample<Sample> = {
  timestamp: number;
  clone(): Sample;
  close(): void;
};

export type SequentialSampleSource<Sample> = {
  samples(startTimestamp?: number, endTimestamp?: number): AsyncGenerator<Sample, void, unknown>;
};

async function* selectFromSequentialPass<
  Sample extends TimestampedClosableSample<Sample>,
>(
  source: SequentialSampleSource<Sample>,
  timestamps: readonly number[],
  onSourceFrame: () => void,
  exclusiveEnd: number | undefined,
  nearest: boolean,
  targetEnd?: (index: number) => number,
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
        yield selected?.clone() ?? null;
        targetIndex += 1;
      }
      candidate?.close();
      candidate = sample;
      lookahead = null;
    }
    while (targetIndex < timestamps.length) {
      yield candidate?.clone() ?? null;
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
) {
  return selectFromSequentialPass(source, timestamps, onSourceFrame, exclusiveEnd, true);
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
  const samples = selectFromSequentialPass(
    createSource(targets), targets, onSourceFrame, images.end, true,
    index => imageRows.has(index) ? images.end : motionEnd,
  );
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
