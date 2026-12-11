import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate } from "node:timers/promises";

import { nearestSamplesAtTimestampsFromSequentialPass as samplesAtTimestampsFromSequentialPass } from "../../lib/on-device/sequential-samples.ts";
import { nearestSamplesAtTimestampsFromSequentialPass as productionSelect, samplesAtTimestampsFromSequentialPass as specialistSelect, sampleMotionAndImages } from "../../prod/src/lib/on-device/sequential-samples.ts";
import { nearestFrameTimestamps } from "../../prod/src/lib/on-device/nearest-frame-timestamps.ts";

class FakeSample {
  closed = false;
  readonly timestamp: number;
  readonly sourceIndex: number;
  prepared = false;

  constructor(timestamp: number, sourceIndex: number) {
    this.timestamp = timestamp;
    this.sourceIndex = sourceIndex;
  }

  clone(): FakeSample {
    assert.equal(this.closed, false);
    const copy = new FakeSample(this.timestamp, this.sourceIndex);
    copy.prepared = this.prepared;
    return copy;
  }

  close(): void {
    this.closed = true;
  }
}

class FakeSource {
  startTimestamp: number | undefined;
  yielded: FakeSample[] = [];
  private readonly timestamps: readonly number[];

  constructor(timestamps: readonly number[]) {
    this.timestamps = timestamps;
  }

  async *samples(startTimestamp?: number): AsyncGenerator<FakeSample, void, unknown> {
    this.startTimestamp = startTimestamp;
    for (const timestamp of this.timestamps) {
      const sample = new FakeSample(timestamp, this.yielded.length);
      this.yielded.push(sample);
      yield sample;
    }
  }
}

test("sequential selection stops at an exact final target without decoding another frame", async () => {
  const source = new FakeSource([0, 0.1, 0.25, 0.4, 0.5, 0.6]);
  let traversed = 0;
  const selected: number[] = [];
  for await (const sample of samplesAtTimestampsFromSequentialPass(
    source,
    [0, 0.25, 0.5],
    () => {
      traversed += 1;
    },
  )) {
    assert.ok(sample);
    selected.push(sample.timestamp);
    sample.close();
  }
  assert.deepEqual(selected, [0, 0.25, 0.5]);
  assert.equal(source.startTimestamp, 0);
  assert.equal(traversed, 5);
  assert.equal(source.yielded.every((sample) => sample.closed), true);
});

test("sequential selection clamps to the first/last frame without dropping grid rows", async () => {
  const source = new FakeSource([0.1, 0.4]);
  const selected: Array<number | null> = [];
  for await (const sample of samplesAtTimestampsFromSequentialPass(
    source,
    [0, 0.2, 0.5],
    () => undefined,
  )) {
    selected.push(sample?.timestamp ?? null);
    sample?.close();
  }
  assert.deepEqual(selected, [0.1, 0.1, 0.4]);
  assert.equal(source.yielded.every((sample) => sample.closed), true);
});

for (const [name, select] of [["lab", samplesAtTimestampsFromSequentialPass], ["production", productionSelect]] as const) {
  test(`${name}: irregular PTS choose nearest with earlier ties and repeated frames`, async () => {
    const pts = [0, 0.12, 0.41, 0.9];
    const targets = [0.05, 0.06, 0.1, 0.25, 0.3, 0.3, 0.5, 0.8, 1];
    const source = new FakeSource(pts);
    const result: number[] = [];
    for await (const sample of select(source, targets, () => undefined)) {
      assert.ok(sample);
      result.push(sample.timestamp);
      sample.close();
    }
    const expected = [0, 0, 0.12, 0.12, 0.41, 0.41, 0.41, 0.9, 0.9];
    assert.deepEqual(result, expected);
    assert.deepEqual(nearestFrameTimestamps(pts, targets), expected);
    assert.ok(source.yielded.every(sample => sample.closed));
  });
  test(`${name}: early cancellation closes both the preceding and lookahead frames`, async () => {
    const source = new FakeSource([0, 0.3, 0.6]);
    for await (const sample of select(source, [0.25, 0.5], () => undefined)) {
      assert.equal(sample?.timestamp, 0.3);
      sample?.close();
      break;
    }
    assert.equal(source.yielded.length, 2);
    assert.ok(source.yielded.every(sample => sample.closed));
  });
  test(`${name}: empty input is represented explicitly`, async () => {
    const output = [];
    for await (const sample of select(new FakeSource([]), [0, 0.25], () => undefined)) output.push(sample);
    assert.deepEqual(output, [null, null]);
  });
}

test("score specialists retain their frozen preceding-frame choices", async () => {
  const source = new FakeSource([0.1, 0.4, 0.7]);
  const result: Array<number | null> = [];
  for await (const sample of specialistSelect(source, [0, 0.35, 0.6, 1], () => undefined)) {
    result.push(sample?.timestamp ?? null);
    sample?.close();
  }
  assert.deepEqual(result, [null, 0.1, 0.4, 0.7]);
  assert.ok(source.yielded.every(sample => sample.closed));
});

test("one pass preserves independent neural context and exclusive motion bounds", async () => {
  // The nearest frame at 1.0 is outside the game window but valid for the
  // image head. The 0.5 tie should resolve to the earlier frame for both.
  const source = new FakeSource([0.1, 0.4, 0.6, 0.88, 1.02, 1.4]);
  const images: FakeSample[] = [];
  const motion: number[] = [];
  let opened = 0;
  const iterator = sampleMotionAndImages(targets => {
    opened++;
    assert.deepEqual(targets, [0, 0.5, 0.5, 0.75, 1, 1, 1.5]);
    return source;
  }, [0.5, 0.75, 1], 1.01, {
    times: Float64Array.of(0, 0.5, 1, 1.5),
    end: 1.75,
    async encode(sample, index) {
      assert.equal(sample.closed, false);
      assert.equal(images.length, index);
      images.push(sample);
    },
  }, () => {});
  for await (const sample of iterator) {
    assert.ok(sample && !sample.closed);
    motion.push(sample.timestamp);
    sample.close();
  }
  assert.equal(opened, 1);
  assert.deepEqual(images.map(sample => sample.timestamp), [0.1, 0.4, 1.02, 1.4]);
  assert.deepEqual(motion, [0.4, 0.88, 0.88]);
  assert.ok([...images, ...source.yielded].every(sample => sample.closed));
});

test("complete or partial motion caches still let the entire image grid run", async () => {
  for (const resumed of [[], [1, 1.25, 1.5]]) {
    const source = new FakeSource([0, 0.5, 1, 1.25, 1.5]);
    const images: number[] = [];
    const motion: number[] = [];
    const iterator = sampleMotionAndImages(() => source, resumed, 2, {
      times: Float64Array.of(0, 0.5, 1, 1.5), end: 2,
      async encode(sample) { images.push(sample.timestamp); },
    }, () => {});
    for await (const sample of iterator) {
      assert.ok(sample);
      motion.push(sample.timestamp);
      sample.close();
    }
    assert.deepEqual(motion, resumed);
    assert.deepEqual(images, [0, 0.5, 1, 1.5]);
    assert.ok(source.yielded.every(sample => sample.closed));
  }
});

test("encoder failure closes its clone and both bracketing frames", async () => {
  const source = new FakeSource([0.4, 0.6, 0.8]);
  const clones: FakeSample[] = [];
  const iterator = sampleMotionAndImages(() => source, [0.5], 1, {
    times: Float64Array.of(0.5), end: 1,
    async encode(sample) { clones.push(sample); throw new Error("Encoder failed"); },
  }, () => {});
  await assert.rejects(iterator.next(), /Encoder failed/);
  assert.equal(clones.length, 1);
  assert.equal(source.yielded.length, 2);
  assert.ok([...clones, ...source.yielded].every(sample => sample.closed));
});

function frameProcessor(source: FakeSource, delay?: (index: number) => Promise<void>) {
  const inputs: FakeSample[] = [];
  const outputs: FakeSample[] = [];
  return {
    depth: 3,
    inputs,
    outputs,
    async prepare(input: FakeSample) {
      assert.notEqual(input, source.yielded[input.sourceIndex], "processor owns a clone");
      inputs.push(input);
      try {
        await delay?.(input.sourceIndex);
        const output = input.clone();
        output.prepared = true;
        outputs.push(output);
        return output;
      } finally {
        input.close();
      }
    },
  };
}

test("motion and image rows share one preparation per selected frame, including repeated tail rows", async () => {
  const source = new FakeSource([0, 0.2, 0.25, 0.5, 1]);
  const processor = frameProcessor(source);
  const images: FakeSample[] = [];
  const motion: FakeSample[] = [];
  const iterator = sampleMotionAndImages(() => source, [0, 0.01, 0.25, 0.5, 0.51, 1, 1.25], 1.5, {
    times: Float64Array.of(0, 0.5, 1), end: 1.5,
    async encode(sample, index) {
      assert.ok(sample.prepared && !sample.closed);
      assert.equal(index, images.length);
      images.push(sample);
    },
  }, () => {}, processor);
  for await (const sample of iterator) {
    assert.ok(sample?.prepared && !sample.closed);
    motion.push(sample);
    sample.close();
  }
  assert.deepEqual(processor.inputs.map(frame => frame.sourceIndex), [0, 2, 3, 4]);
  assert.deepEqual(images.map(frame => frame.sourceIndex), [0, 3, 4]);
  assert.deepEqual(motion.map(frame => frame.sourceIndex), [0, 0, 2, 3, 3, 4, 4]);
  assert.ok([...images, ...source.yielded, ...processor.inputs, ...processor.outputs].every(frame => frame.closed));
});

test("distinct selected frames with the same PTS get separate preparations", async () => {
  const source = new FakeSource([0, 0, 0.5]);
  const processor = frameProcessor(source);
  const rows: number[] = [];
  // The exact target uses the first frame. The next target uses the last preceding frame.
  for await (const sample of productionSelect(source, [0, 0.1, 0.5], () => {}, undefined, processor)) {
    assert.ok(sample?.prepared && !sample.closed);
    rows.push(sample.sourceIndex);
    sample.close();
  }
  assert.deepEqual(rows, [0, 1, 2]);
  assert.deepEqual(processor.inputs.map(frame => frame.sourceIndex), rows);
  assert.ok([...source.yielded, ...processor.inputs, ...processor.outputs].every(frame => frame.closed));
});

test("preparation stays bounded and delivers rows in order when the first result is late", async () => {
  const pts = [0, 1, 2, 3, 4];
  const source = new FakeSource(pts);
  const first = Promise.withResolvers<void>();
  const processor = frameProcessor(source, index => index === 0 ? first.promise : Promise.resolve());
  const iterator = productionSelect(source, pts, () => {}, undefined, processor);
  const rows: number[] = [];
  const drain = (async () => {
    for await (const sample of iterator) {
      assert.ok(sample?.prepared && !sample.closed);
      rows.push(sample.timestamp);
      sample.close();
    }
  })();
  await setImmediate();
  assert.equal(processor.inputs.length, processor.depth);
  assert.deepEqual(processor.outputs.map(frame => frame.sourceIndex), [1, 2]);
  assert.deepEqual(rows, []);
  first.resolve();
  await drain;
  assert.deepEqual(rows, pts);
  assert.ok([...source.yielded, ...processor.inputs, ...processor.outputs].every(frame => frame.closed));
});

test("early stop closes queued results, including frames prepared after the consumer stops", async () => {
  const pts = [0, 1, 2, 3, 4];
  const source = new FakeSource(pts);
  const second = Promise.withResolvers<void>();
  const processor = frameProcessor(source, index => index === 1 ? second.promise : Promise.resolve());
  const iterator = productionSelect(source, pts, () => {}, undefined, processor);
  const first = await iterator.next();
  assert.ok(!first.done && first.value?.prepared);
  first.value.close();
  const stopped = iterator.return(undefined);
  await setImmediate();
  assert.ok(processor.inputs.length >= 2);
  second.resolve();
  await stopped;
  await setImmediate();
  assert.equal(processor.outputs.length, processor.inputs.length);
  assert.ok([...source.yielded, ...processor.inputs, ...processor.outputs].every(frame => frame.closed));
});

test("worker fallback drains retained surfaces even while the decoder is blocked", { timeout: 2000 }, async () => {
  const fallback = new AbortController();
  const released = Promise.withResolvers<void>();
  const source = {
    async *samples() {
      yield new FakeSample(0, 0);
      yield new FakeSample(1, 1);
      // No third decoder surface until the first held original is released.
      fallback.abort();
      await released.promise;
      yield new FakeSample(2, 2);
    },
  };
  const prepared: FakeSample[] = [];
  const rows: number[] = [];
  const processor = {
    depth: 4, fallback: fallback.signal,
    async prepare(frame: FakeSample) {
      prepared.push(frame);
      if (!frame.sourceIndex) frame.close = () => { frame.closed = true; released.resolve(); };
      return frame;
    },
  };
  for await (const sample of productionSelect(source, [0, 1, 2], () => {}, undefined, processor)) {
    assert.ok(sample && !sample.closed);
    rows.push(sample.timestamp);
    sample.close();
  }
  assert.deepEqual(rows, [0, 1, 2]);
  assert.equal(prepared.length, 2);
  assert.ok(prepared.every(frame => frame.closed));
});
