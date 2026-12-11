import assert from "node:assert/strict";
import test from "node:test";
import {
  BufferTarget, EncodedPacket, EncodedVideoPacketSource, Mp4OutputFormat, Output,
} from "mediabunny";
import { openLocalMedia } from "../src/lib/on-device/media.ts";
import { createSparseVideoSource } from "../src/lib/on-device/sparse-video-source.ts";
import { progressiveAvcLengthSize } from "../src/lib/on-device/sparse-avc.ts";
import {
  nearestSamplesAtTimestampsFromSequentialPass as nearest,
  samplesAtTimestampsFromSequentialPass as preceding,
} from "../src/lib/on-device/sequential-samples.ts";

// Real MP4 mux, demux, key lookup and sample objects. Use synthetic slice
// headers and a deterministic reordering decoder in place of browser hardware.
async function fixture(reordered) {
  const out = new Output({ target: new BufferTarget(), format: new Mp4OutputFormat() });
  const source = new EncodedVideoPacketSource("avc");
  out.addVideoTrack(source);
  await out.start();
  const config = {
    codec: "avc1.4d400a", codedWidth: 32, codedHeight: 32,
    // AVC configuration from a 32x32 synthetic FFmpeg color source.
    description: Buffer.from("014d400affe10017674d400aeca4b6022000000300200000030281e244b2c001000568ebe3cb20", "hex"),
  };
  for (let i = 0; i < 1024; i++) {
    const index = reordered ? i - i % 4 + [0, 3, 1, 2][i % 4] : i;
    const key = index % 64 === 0;
    const bytes = Uint8Array.of(0, 0, 0, 2, key ? 0x65 : i % 4 >= 2 ? 1 : 0x41, 0x88);
    await source.add(new EncodedPacket(bytes, key ? "key" : "delta", index / 32, 1 / 32),
      i ? undefined : { decoderConfig: config });
  }
  await out.finalize();
  return openLocalMedia(new File([out.target.buffer], "synthetic.mp4", { type: "video/mp4" }));
}

async function setup(t, { failAt = Infinity, reordered = true, stall = false } = {}) {
  const stats = { opened: 0, closed: 0, submitted: [], live: 0 };
  const stalled = Promise.withResolvers();
  const saved = new Map();
  const install = (key, value) => {
    saved.set(key, globalThis[key]);
    globalThis[key] = value;
  };
  t.after(() => {
    for (const [key, value] of saved) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
    assert.equal(stats.live, 0);
    assert.equal(stats.opened, stats.closed);
  });
  install("EncodedVideoChunk", class {
    constructor(init) { Object.assign(this, init); }
  });
  install("VideoFrame", class {
    codedWidth = 32;
    codedHeight = 32;
    displayWidth = 32;
    displayHeight = 32;
    constructor(chunk) {
      this.timestamp = chunk.timestamp;
      this.duration = chunk.duration;
      stats.live++;
    }
    clone() { return new VideoFrame(this); }
    close() { stats.live--; }
  });
  install("VideoDecoder", class {
    static isConfigSupported() { return { supported: true }; }
    decodeQueueSize = 0;
    pending = [];
    constructor({ output, error }) {
      this.output = output;
      this.error = error;
      stats.opened++;
    }
    configure() {}
    decode(chunk) {
      stats.submitted.push(chunk.timestamp / 1e6);
      if (stats.submitted.length === failAt) return this.error(new Error("Decoder failure"));
      if (stall) {
        if (++this.decodeQueueSize === 16) stalled.resolve();
        return;
      }
      this.pending.push(chunk);
      this.pending.sort((a, b) => a.timestamp - b.timestamp);
      if (this.pending.length >= 5) this.output(new VideoFrame(this.pending.shift()));
    }
    async flush() {
      while (this.pending.length) this.output(new VideoFrame(this.pending.shift()));
    }
    close() { stats.closed++; }
  });
  const media = await fixture(reordered);
  t.after(() => media.input.dispose());
  return { track: media.videoTrack, stats, stalled: stalled.promise };
}

async function select(track, targets, selector, end) {
  const source = createSparseVideoSource(track, targets);
  const selected = [];
  for await (const sample of selector(source, targets, () => {}, end)) {
    selected.push(sample?.timestamp);
    sample?.close();
  }
  return selected;
}

test("sparse AVC keeps exact, repeated and bracketing PTS and skips intervening IDRs", async t => {
  const { track, stats } = await setup(t);
  const targets = [0, 0.25, 0.25, 0.515625, 1.55, 2, 24, 24.36, 24.76, 25, 26];
  for (const selector of [nearest, preceding]) {
    const actual = await select(track, targets, selector, 26.01);
    const expected = targets.map(time => (selector === nearest
      ? Math.max(0, Math.ceil(time * 32 - 0.5)) : Math.floor(time * 32)) / 32);
    assert.deepEqual(actual, expected);
  }
  assert.equal(stats.opened, 2);
  assert.ok(!stats.submitted.some(t => t > 8 && t < 22));
  assert.ok(stats.submitted.length < 380);
});

test("decoder error resumes the full sink without losing or repeating grid rows", async t => {
  const { track, stats } = await setup(t, { failAt: 38 });
  const targets = Array.from({ length: 30 }, (_, i) => 0.125 + i / 4);
  assert.deepEqual(await select(track, targets, nearest, 8), targets);
  assert.equal(stats.opened, 2);
});

test("monotone packet timestamps cannot prove a disposable B-picture can be skipped", async t => {
  const { track, stats } = await setup(t, { reordered: false });
  assert.deepEqual(await select(track, [0, 0.25, 0.5, 0.74], nearest, 0.745), [0, 0.25, 0.5, 0.71875]);
  assert.deepEqual(stats.submitted.slice(0, 24), Array.from({ length: 24 }, (_, i) => i / 32));
});

test("only progressive AVC is eligible for the WebCodecs fast path", async t => {
  const { track } = await setup(t);
  const config = await track.getDecoderConfig();
  assert.equal(progressiveAvcLengthSize(config), 4);
  const description = new Uint8Array(config.description);
  description[14] &= 0xdf; // clear frame_mbs_only_flag in the synthetic SPS
  assert.equal(progressiveAvcLengthSize({ ...config, description }), null);
});

test("aborting a stalled decoder releases its queue without starting a fallback", async t => {
  const { track, stats, stalled } = await setup(t, { stall: true });
  const controller = new AbortController();
  const source = createSparseVideoSource(track, [0, 1], undefined, controller.signal);
  const next = source.samples().next();
  await stalled;
  controller.abort();
  await assert.rejects(next, { name: "AbortError" });
  assert.equal(stats.opened, 1);
});
