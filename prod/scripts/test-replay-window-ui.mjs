import assert from "node:assert/strict";
import test from "node:test";
import { BatchWindow } from "../src/lib/on-device/replay-window.ts";
import { replayProfile } from "../src/lib/on-device/replay-profile.ts";
import { createTestServer } from "./ui-test-server.mjs";

function simulate(window, count, cost) {
  let now = 0;
  const limits = [];
  for (let i = 0; i < count; i++) {
    limits.push(window.limit);
    now += cost(window.limit, i);
    window.completed(now);
  }
  return limits;
}

test("fixed tracking depths never adapt, including the one-batch fallback", () => {
  for (const depth of [1, 2, 3, 4, 6, 8]) {
    const window = new BatchWindow(depth);
    simulate(window, 800, (_, i) => i % 3 + 1);
    assert.deepEqual(window.history, [depth]);
  }
  assert.throws(() => new BatchWindow(9), /concurrency/);
});

test("adaptive tracking explores faster depths within the device budget", () => {
  for (const [memory, cap] of [[2, 1], [4, 2], [undefined, 4], [8, 8]]) {
    const window = new BatchWindow(undefined, memory);
    const limits = simulate(window, 600, depth => 100 / depth);
    assert.equal(Math.max(...limits), cap);
    assert.ok(limits.every(n => n >= 1 && n <= cap));
  }
});

test("a noisy start or a throughput plateau cannot justify a deeper queue", () => {
  const window = new BatchWindow(undefined, 8);
  const limits = simulate(window, 200, (depth, i) => i < 8 ? 1000 : depth === 2 ? 100 : 99);
  assert.deepEqual(window.history, [2, 3, 2]);
  assert.equal(limits.at(-1), 2);
});

test("the scheduler can reduce and recover concurrency during a long game", () => {
  const window = new BatchWindow(undefined, 8);
  const limits = simulate(window, 2000, (depth, i) => i < 750 ? 100 : 100 / Math.min(depth, 4));
  assert.ok(limits.slice(0, 750).includes(1));
  assert.ok(limits.slice(750).includes(4));
  assert.ok(limits.slice(-500).filter(n => n === 4).length > 300);
});

const server = await createTestServer({
  plugins: [{
    name: "synthetic-frames",
    enforce: "pre",
    load(id) {
      if (id.endsWith("/tracking-samples.ts")) return `
        export const trackingRoot = () => "";
        export async function sampleBgr(media, times, plan, mode, consume, report, signal, profile, need) {
          for (let i = 0; i < times.length; i++) {
            signal.throwIfAborted();
            await consume(Uint8Array.of(i), i, need.has(i) ? Uint8Array.of(i) : undefined);
          }
        }`;
    },
  }],
});
const { predict } = await server.ssrLoadModule("/src/lib/on-device/replay-inference.ts");
await server.close();

async function exercise(t, scenario) {
  const before = globalThis.Worker;
  t.after(() => { globalThis.Worker = before; });
  const controller = new AbortController();
  const attempts = [], done = [], progress = [];
  const profile = replayProfile();
  let active = 0, highest = 0;
  globalThis.Worker = class {
    stopped = false;
    terminate() { this.stopped = true; }
    postMessage(message) {
      const reply = data => { if (!this.stopped) this.onmessage({ data }); };
      switch (message.type) {
        case "init":
          attempts.push([message.config.concurrency, !!message.config.cpu]);
          reply(message.config.cpu ? { batch: 1, provider: "wasm" } : { batch: 8, provider: "webgpu" });
          break;
        case "audio":
          reply({});
          break;
        case "batch": {
          const { i, indices } = message;
          highest = Math.max(highest, ++active);
          if (scenario === "abort" && active === 3) controller.abort();
          setTimeout(() => {
            if (this.stopped) return;
            active--;
            if (((scenario === "fail" && attempts.length === 1) ||
              (scenario === "cpu" && attempts.length <= 2)) && i === 16) {
              active = 0;
              reply({ error: "buffer allocation failed", gpuOperation: true });
              return;
            }
            done.push(i);
            const detections = Float32Array.from(indices.flatMap(tick =>
              Array(36).fill((scenario === "fail" || scenario === "cpu") && attempts.length === 1 ? -1 : tick)));
            reply({ i, detections, elapsed: 1 });
          }, i === 0 ? 15 : 0);
          break;
        }
        case "finish":
          assert.equal(active, 0);
          reply({ rows: message.peaks, timings: { rosterMs: 0, "wide.onnx": 1, "center.onnx": 1 } });
      }
    }
  };
  const cached = new Float32Array(36).fill(99);
  const peaks = new Map([[27, cached]]);
  const job = predict({ info: {} }, { start: 2, end: 5.5 }, { count: 105, fps: 30, switches: [], concurrency: 3 },
    peaks, controller.signal, (stage, value) => { if (stage === "video") progress.push(value); }, profile);
  if (scenario === "abort") {
    await assert.rejects(job, { name: "AbortError" });
    assert.equal(peaks.size, 1);
    return;
  }
  const { rows } = await job;
  assert.equal(highest, 3);
  assert.equal(peaks.get(27), cached);
  assert.equal(peaks.size, 33);
  for (let i = 1; i <= 33; i++) {
    assert.equal(rows[36*i], i === 7 ? 99 : i);
    assert.equal(peaks.get(i + 20)[0], rows[36*i]);
  }
  if (scenario === "cpu") {
    assert.deepEqual(attempts, [[3, false], [1, false], [1, true]]);
    assert.equal(profile.provider, "wasm");
    assert.equal(profile.peakBatches, 1);
  } else if (scenario === "fail") {
    assert.deepEqual(attempts, [[3, false], [1, false]]);
    assert.equal(profile.peakBatches, 1);
  } else {
    assert.notEqual(done[0], 0);
    assert.equal(profile.peakBatches, 3);
    assert.deepEqual(progress, progress.slice().sort((a,b) => a-b));
  }
}
test("out-of-order batches preserve cached ticks, source offsets and the last partial batch", t => exercise(t, "normal"));
test("failed batches retry at depth one without reusing partial predictions", t => exercise(t, "fail"));
test("a second GPU failure retries once on WASM", t => exercise(t, "cpu"));
test("cancellation rejects the whole queue without writing any partial peaks", t => exercise(t, "abort"));
