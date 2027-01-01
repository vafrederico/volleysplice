import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import schema from "../node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js";
import { BatchWindow } from "../src/lib/on-device/replay-window.ts";
import { replayProfile } from "../src/lib/on-device/replay-profile.ts";
import { createTestServer } from "./ui-test-server.mjs";

const { onnx } = schema;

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
            await consume(Uint8Array.of(i), i, need?.has(i) ? Uint8Array.of(i) : undefined);
          }
        }`;
    },
  }],
});
const { predict } = await server.ssrLoadModule("/src/lib/on-device/replay-inference.ts");
const { replayAdapter } = await server.ssrLoadModule("/src/lib/on-device/replay-support.ts");
const { widenPose, packPose } = await import("../src/lib/on-device/replay-fp32.ts");
const { specializePose } = await server.ssrLoadModule("/src/lib/on-device/replay-gpu.ts");
const { half } = await server.ssrLoadModule("/src/lib/on-device/replay-pose.ts");
await server.close();

test("Match Insights accepts any available WebGPU adapter without requiring shader-f16", async () => {
  for (const adapter of [{ features: new Set() }, { info: { isFallbackAdapter: true }, features: new Set() }])
    assert.equal(await replayAdapter({ requestAdapter: async () => adapter }), adapter);
  await assert.rejects(replayAdapter({ requestAdapter: async () => null }), /is not supported/);
  await assert.rejects(replayAdapter({ requestAdapter: async () => { throw Error("denied"); } }), /is not supported/);
});

test("both released pose graphs widen every half coefficient and preserve integer shapes", async () => {
  for (const view of ["wide.onnx", "center.onnx"]) {
    const file = await readFile(new URL("../../models/replay-v1/" + view, import.meta.url));
    const bytes = specializePose(view, Uint8Array.from(file).buffer, 2);
    const before = onnx.ModelProto.decode(new Uint8Array(bytes)).graph;
    const after = onnx.ModelProto.decode(widenPose(bytes)).graph;
    for (const entry of [...after.input, ...after.output]) {
      assert.equal(entry.type.tensorType.elemType, onnx.TensorProto.DataType.FLOAT);
      assert.equal(Number(entry.type.tensorType.shape.dim[0].dimValue), 2);
    }
    const tensors = graph => [...graph.initializer, ...graph.node.flatMap(node => node.attribute.map(a => a.t).filter(Boolean))];
    const source = tensors(before);
    assert.ok(source.length > 190);
    assert.equal(tensors(after).length, source.length);
    for (const [i, tensor] of tensors(after).entries()) {
      const original = source[i];
      if (original.dataType === onnx.TensorProto.DataType.FLOAT16) {
        assert.equal(tensor.dataType, onnx.TensorProto.DataType.FLOAT);
        const values = new Float32Array(Uint8Array.from(tensor.rawData).buffer);
        assert.deepEqual(packPose(values), new Uint16Array(Uint8Array.from(original.rawData).buffer));
      } else {
        assert.equal(tensor.dataType, original.dataType);
        assert.deepEqual(Uint8Array.from(tensor.rawData), Uint8Array.from(original.rawData));
      }
    }
  }
  const packed = packPose(half);
  for (let i = 0; i < half.length; i++) if (!Number.isNaN(half[i])) assert.equal(packed[i], i);
});

async function exercise(t, scenario) {
  const slow = scenario === "slow";
  const ticks = slow ? 300 : 35;
  if (slow) {
    let now = 0;
    t.mock.method(performance, "now", () => now += 1000);
  }
  const before = globalThis.Worker;
  t.after(() => { globalThis.Worker = before; });
  const controller = new AbortController();
  const attempts = [], done = [], progress = [];
  const zoom = [], audio = [];
  const profile = replayProfile();
  let active = 0, highest = 0;
  globalThis.Worker = class {
    stopped = false;
    fp32 = false;
    terminate() { this.stopped = true; }
    postMessage(message) {
      const reply = data => { if (!this.stopped) this.onmessage({ data }); };
      switch (message.type) {
        case "init":
          assert.ok(!message.config.cpu);
          this.fp32 = slow || !!message.config.forceFp32;
          attempts.push([message.config.concurrency, this.fp32]);
          if (scenario === "init" && !this.fp32) {
            reply({ error: "shader failed", gpuOperation: true, fp32: false });
            return;
          }
          reply({ batch: slow ? 2 : 8, provider: "webgpu", fp32: this.fp32 });
          break;
        case "audio":
          audio.push(message.pcm.length);
          reply({});
          break;
        case "teams":
          assert.equal(active, 0);
          this.far = scenario === "sixes" || scenario === "zoom-fail" || scenario === "zoom-abort";
          reply({ far: this.far });
          break;
        case "batch": {
          const { i, indices } = message;
          if (this.far) {
            assert.deepEqual(indices, []);
            assert.ok(message.small.every(frame => !frame));
            zoom.push([i, message.frames.length]);
          }
          highest = Math.max(highest, ++active);
          if ((scenario === "abort" || (scenario === "zoom-abort" && this.far)) && active === 3) controller.abort();
          setTimeout(() => {
            if (this.stopped) return;
            active--;
            const failFirst = scenario === "fail" || (scenario === "zoom-fail" && this.far);
            if (i === 16 && ((failFirst && attempts.length === 1) || scenario === "cpu")) {
              active = 0;
              reply({ error: "buffer allocation failed", gpuOperation: true, fp32: this.fp32 });
              return;
            }
            done.push(i);
            const detections = Float32Array.from(indices.flatMap(tick =>
              Array(36).fill(["fail", "cpu", "zoom-fail"].includes(scenario) && attempts.length === 1 ? -1 : tick)));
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
  const job = predict({ info: {} }, { start: 2, end: 2 + ticks / 10 }, { count: ticks * 3, fps: 30, switches: [], concurrency: 3 },
    peaks, controller.signal, (stage, value) => { if (stage === "video") progress.push(value); }, profile);
  if (scenario === "abort" || scenario === "zoom-abort") {
    await assert.rejects(job, { name: "AbortError" });
    assert.equal(peaks.size, 1);
    return;
  }
  if (scenario === "cpu") {
    await assert.rejects(job, /Match Insights is not supported/);
    assert.deepEqual(attempts, [[3, false], [1, true]]);
    assert.equal(peaks.size, 1);
    assert.equal(peaks.get(27), cached);
    return;
  }
  const { rows } = await job;
  if (scenario === "sixes") {
    assert.deepEqual(attempts, [[3, false]]);
    assert.equal(audio.length, 1);
    assert.deepEqual(zoom, [[0,8],[8,8],[16,8],[24,8],[32,3]]);
    assert.equal(profile.pose.jobs, 15);
    assert.ok(profile.farMs > 0);
  } else if (scenario === "zoom-fail") {
    assert.equal(audio.length, 2);
    assert.equal(profile.pose.jobs, 15);
    assert.ok(profile.farMs > 0);
  } else {
    assert.equal(profile.farMs, 0);
  }
  assert.equal(highest, scenario === "init" ? 1 : 3);
  assert.equal(peaks.get(27), cached);
  if (slow) {
    assert.deepEqual(attempts, [[3, true]]);
    assert.equal(profile.posePrecision, "fp32");
    assert.ok(profile.pose.wallMs > ticks * 100);
  }
  assert.equal(peaks.size, ticks - 2);
  for (let i = 1; i <= ticks - 2; i++) {
    assert.equal(rows[36*i], i === 7 ? 99 : i);
    assert.equal(peaks.get(i + 20)[0], rows[36*i]);
  }
  if (scenario === "fail" || scenario === "init" || scenario === "zoom-fail") {
    assert.equal(profile.posePrecision, "fp32");
    assert.deepEqual(attempts, [[3, false], [1, true]]);
    assert.equal(profile.peakBatches, 1);
  } else {
    assert.notEqual(done[0], 0);
    assert.equal(profile.peakBatches, 3);
    assert.deepEqual(progress, progress.slice().sort((a,b) => a-b));
  }
}
test("out-of-order batches preserve cached ticks, source offsets and the last partial batch", t => exercise(t, "normal"));
test("sixes reuses the worker and audio and runs only one extra view per batch", t => exercise(t, "sixes"));
test("cancelling the far view discards ball peaks from the first pass", t => exercise(t, "zoom-abort"));
test("a far-view GPU failure retries the whole match without stale peaks", t => exercise(t, "zoom-fail"));
test("FP32 tracking finishes even below real-time speed", t => exercise(t, "slow"));
test("a failed FP16 session can still run on FP32", t => exercise(t, "init"));
test("failed batches retry at depth one without reusing partial predictions", t => exercise(t, "fail"));
test("a second GPU failure stops without CPU inference or partial results", t => exercise(t, "cpu"));
test("cancellation rejects the whole queue without writing any partial peaks", t => exercise(t, "abort"));
