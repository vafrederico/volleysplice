import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import test, { type TestContext } from "node:test";
import { createHdrFramePool, hdrWorkerCount } from "../../prod/src/lib/on-device/hdr-frame-pool.ts";

type Media = Parameters<typeof createHdrFramePool>[0];
type Pool = NonNullable<Awaited<ReturnType<typeof createHdrFramePool>>>;
type Sample = Parameters<Pool["prepare"]>[0];
const size = { width: 1920, height: 1080 };

function media(videoCodec = "hevc", transfer = "hlg", alpha = false) {
  return {
    info: { ...size, videoCodec, rotation: 0 },
    videoTrack: { getColorSpace: async () => ({ transfer }), canBeTransparent: async () => alpha },
  } as unknown as Media;
}

class Frame {
  codedWidth = size.width;
  codedHeight = size.height;
  displayWidth = size.width;
  displayHeight = size.height;
  closed = false;
  close() { this.closed = true; }
}

function sample() {
  const input = new Frame();
  const source = Object.assign(new Frame(), {
    timestamp: 2.25, duration: 1 / 30, rotation: 0, visibleRect: { ...size },
    squarePixelWidth: size.width, squarePixelHeight: size.height, toVideoFrame: () => input,
  });
  return { input, source, original: source as unknown as Sample };
}

function browser(t: TestContext) {
  const workers: Lane[] = [];
  class Lane {
    terminated = false;
    constructor() { workers.push(this); }
    onmessage!: (event: { data: Frame | null }) => void;
    onerror!: () => void;
    postMessage() {}
    terminate() { this.terminated = true; }
  }
  const navigator = { hardwareConcurrency: 16, deviceMemory: 8 };
  const globals = { navigator, Worker: Lane, VideoFrame: Frame, OffscreenCanvas: class {} };
  for (const [key, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, key, previous);
      else Reflect.deleteProperty(globalThis, key);
    });
  }
  return { workers, navigator, Lane };
}

test("HDR lanes respect hardware capacity and skip unsupported tracks", async t => {
  const { navigator, workers } = browser(t);
  const depth = hdrWorkerCount(1920, 1080, 16, 8);
  assert.ok(depth > 1 && depth <= 16);
  assert.ok(hdrWorkerCount(3840, 2160, 16, 8) < depth);
  for (const [width, cores, memory] of [[1920, 2, 8], [1920, 16, 2], [0, 16, 8], [NaN, 16, 8]]) {
    assert.equal(hdrWorkerCount(width, 1080, cores, memory), 0);
  }
  for (const track of [
    media("avc"), media("hevc", "bt709"), media("hevc", "hlg", true),
    media("av1", "bt709"), media("av1", "unknown"), media("av1", "hlg", true),
  ]) {
    assert.equal(await createHdrFramePool(track), undefined);
  }
  navigator.deviceMemory = 0;
  assert.equal(await createHdrFramePool(media()), undefined);
  assert.equal(workers.length, 0);
});

test("opaque AV1 with HLG or PQ uses the shared HDR pool", async t => {
  browser(t);
  for (const transfer of ["hlg", "pq"]) {
    const pool = await createHdrFramePool(media("av1", transfer));
    assert.ok(pool, transfer);
    t.after(pool.dispose);
  }
});

test("changed resolution and non-square pixels bypass conversion without borrowing a frame", async t => {
  const { workers } = browser(t);
  for (const change of [{ displayWidth: 3840 }, { squarePixelWidth: 1440 }]) {
    const pool = await createHdrFramePool(media());
    assert.ok(pool);
    t.after(pool.dispose);
    const { source, original } = sample();
    Object.assign(source, change);
    assert.equal(await pool.prepare(original), original);
    assert.ok(!source.closed);
    assert.equal(workers.length, 0);
    original.close();
  }
});

test("successful HDR conversion preserves sample timing and hands off frame ownership", async t => {
  const { workers } = browser(t);
  let converted = 0;
  const pool = await createHdrFramePool(media(), undefined, () => converted++);
  assert.ok(pool);
  t.after(pool.dispose);
  const { input, source, original } = sample();
  const pending = pool.prepare(original);
  const output = new Frame();
  workers[0].onmessage({ data: output });
  const result = await pending;
  assert.notEqual(result, original);
  assert.equal(result.timestamp, source.timestamp);
  assert.equal(result.duration, source.duration);
  assert.equal(converted, 1);
  assert.ok(input.closed && source.closed && !output.closed);
  result.close();
  assert.ok(output.closed);
});

for (const reason of ["error", "postMessage", "abort", "timeout", "invalid output"]) {
  test(`HDR fallback releases every in-flight request on ${reason}`, { timeout: 2000 }, async t => {
    const { workers, Lane } = browser(t);
    const controller = new AbortController();
    const pool = await createHdrFramePool(media(), controller.signal);
    assert.ok(pool);
    t.after(pool.dispose);
    if (reason === "timeout") t.mock.timers.enable({ apis: ["setTimeout"] });
    const a = sample(), b = sample();
    const first = pool.prepare(a.original);
    if (reason === "postMessage") t.mock.method(Lane.prototype, "postMessage", () => { throw new Error("transfer"); });
    const second = pool.prepare(b.original);
    const malformed = Object.assign(new Frame(), { colorSpace: { transfer: "invalid" } });
    if (reason === "error") workers[0].onerror();
    if (reason === "abort") controller.abort();
    if (reason === "timeout") t.mock.timers.runAll();
    if (reason === "invalid output") workers[0].onmessage({ data: malformed });
    assert.equal(await first, a.original);
    assert.equal(await second, b.original);
    if (reason === "invalid output") assert.ok(malformed.closed);
    assert.ok(a.input.closed && b.input.closed && !a.source.closed && !b.source.closed);
    assert.ok(workers.every(w => w.terminated));
    assert.equal(getEventListeners(controller.signal, "abort").length, 0);
    assert.ok(pool.fallback.aborted);
    const late = new Frame();
    workers[0].onmessage({ data: late });
    assert.ok(late.closed);
    a.original.close();
    b.original.close();
  });
}
