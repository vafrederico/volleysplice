import assert from "node:assert/strict";
import test from "node:test";
import { JSDOM } from "jsdom";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createTestServer } from "./ui-test-server.mjs";
import { advanceReplayProgress, startReplayProgress } from "../src/lib/on-device/replay-progress.ts";
import { replayRange, replayTimer, replayWork } from "../src/lib/on-device/replay-estimate.ts";

const server = await createTestServer();
const { ReplayProgress } = await server.ssrLoadModule("/src/designs/taste/ReplayProgress.tsx");
const { saveTimings, readTimings } = await server.ssrLoadModule("/src/lib/on-device/replay-history.ts");
await server.close();

function render(steps, finishAt) {
  const html = renderToStaticMarkup(React.createElement(ReplayProgress, { steps, duration: 400, finishAt }));
  return new JSDOM(html).window.document;
}

test("lists every step, measures the active step in video time, and freezes completed rates", t => {
  t.mock.method(performance, "now", () => 27000);
  let steps = startReplayProgress(0);
  steps = advanceReplayProgress(steps, 2000, "video");
  steps = advanceReplayProgress(steps, 27000, "video", .25);
  const doc = render(steps);
  const row = doc.querySelector('[aria-current="step"]');
  assert.equal(doc.querySelectorAll("tbody tr").length, steps.length);
  assert.deepEqual(Array.from(row.cells, cell => cell.textContent), ["Tracking players & ball", "25%", "4.00×", "1:15"]);
  assert.equal(row.querySelector("progress").value, .25);
  assert.match(doc.body.textContent, /Saving results/);
  assert.doesNotMatch(doc.body.textContent, /webgpu|wasm|NaN|Infinity/i);
  steps = advanceReplayProgress(steps, 102000, "teams");
  const finished = render(steps).querySelectorAll("tbody tr")[4];
  assert.deepEqual(Array.from(finished.cells, cell => cell.textContent), ["Tracking players & ball", "100%", "4.00×", "Done"]);
});

const single = [{ duration: 400, size: 0 }];

test("first run measures real batches after warmup and includes the remaining stages", t => {
  const timer = replayTimer(single, [], 0);
  assert.equal(replayRange(single, []), undefined);
  assert.equal(timer.initial.finishAt, undefined);
  timer.update(1000, "models");
  timer.update(3000, "video");
  timer.update(9000, "video", .01); // Expensive first batch.
  const early = timer.update(13000, "video", .05);
  assert.equal(early.finishAt, undefined);
  assert.match(render(early.steps).body.textContent, /Estimating total time/);
  const job = timer.update(14000, "video", .06);
  // 94s of tracking at 4x, 12s of follow-up work and 1s to save.
  assert.equal(Math.round(job.finishAt), 121000);
  t.mock.method(performance, "now", () => 16000);
  const text = render(job.steps, job.finishAt).body.textContent;
  assert.match(text, /About 1:45 left overall/);
  assert.match(text, /0:16 elapsed/);
  assert.ok(timer.update(34000, "video", .16).finishAt > job.finishAt);
  assert.equal(timer.update(35000, "models").finishAt, undefined);
});

test("estimates include subsequent matches, one save, and a separately calibrated sixes pass", () => {
  const work = replayWork({ start: 10, end: 610, matches: [{ start: 10, number: 2 }, { start: 410, number: 3 }] },
    0, { 3: 6 });
  assert.deepEqual(work, [...single, { duration: 200, size: 6 }]);
  const timer = replayTimer(work, [], 0);
  const first = { index: 1, total: 2, duration: 400 };
  const second = { index: 2, total: 2, duration: 200 };
  timer.update(1000, "models", 0, undefined, first);
  timer.update(3000, "video");
  timer.update(4000, "video", .01);
  const running = timer.update(9000, "video", .06);
  assert.ok(running.finishAt > 215000);
  timer.update(103000, "teams");
  timer.update(105000, "identity");
  timer.update(115000, "actions");
  const next = timer.update(120000, "models", 0, undefined, second);
  assert.equal(next.match.index, 2);
  assert.ok(next.finishAt > 220000);
  timer.update(122000, "video");
  timer.update(172000, "teams");
  timer.update(173000, "far");
  timer.update(175000, "far", .01);
  const far = timer.update(185000, "far", .06);
  assert.ok(far.finishAt > 373000);
  assert.equal(far.steps.find(s => s.id === "teams").status, "complete");
  assert.equal(far.steps.find(s => s.id === "far").fraction, .06);
  timer.update(373000, "identity");
  timer.update(398000, "save");
  const history = timer.finish(401000);
  assert.deepEqual(history.map(t => [t.prepare, t.models, t.video, t.far, t.identity, t.actions, t.save]),
    [[1, 2, .25, 0, .025, .0125, 3], [1, 2, .25, 1, .125, 0, 3]]);
  assert.equal(replayTimer(work, history, 0).initial.finishAt, 401000);
  assert.equal(replayRange(work, history), "5–8 minutes");
  assert.equal(replayRange(single, history), "1–3 minutes");
  assert.equal(replayTimer(single, history, 0).initial.finishAt, 123000);
});

test("automatic sixes adds a pass once detected and a retry drops its measurements", () => {
  const timer = replayTimer(single, [], 0);
  timer.update(1000, "models");
  timer.update(3000, "video");
  const before = timer.update(103000, "teams");
  const detected = timer.update(104000, "far");
  assert.ok(detected.finishAt > before.finishAt + 95000);
  const retry = timer.update(106000, "models");
  assert.ok(!retry.steps.some(step => step.id === "far"));
  assert.equal(retry.finishAt, undefined);
});

test("local timing history is bounded and tolerates invalid or unavailable storage", () => {
  const timer = replayTimer(single, [], 0);
  timer.update(1000, "video");
  timer.update(101000, "save");
  const [timing] = timer.finish(103000);
  const original = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const storage = new JSDOM("", { url: "https://example.org" }).window.localStorage;
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: storage });
  try {
    saveTimings(Array.from({ length: 33 }, (_, i) => ({ key: String(i), timing })));
    saveTimings([{ key: "bad", timing: { ...timing, video: Infinity } }]);
    assert.equal(readTimings().length, 32);
    assert.deepEqual(readTimings()[0], { key: "1", timing });
    storage.setItem(storage.key(0), "{");
    assert.deepEqual(readTimings(), []);
    Object.defineProperty(globalThis, "localStorage", { get() { throw Error("blocked"); } });
    saveTimings([{ key: "ok", timing }]);
    assert.deepEqual(readTimings(), []);
  } finally {
    if (original) Object.defineProperty(globalThis, "localStorage", original);
    else delete globalThis.localStorage;
  }
});

test("cached and skipped stages have no speed, retry clears only the repeated work", () => {
  let steps = startReplayProgress(0);
  for (const [i, args] of [
    ["prepare", "cached"], ["models"], ["decode", "skipped"], ["audio"],
    ["video", 0, "Tracking players"], ["video", .41], ["video", .38],
  ].entries()) steps = advanceReplayProgress(steps, 10 * (i + 1), ...args);
  const doc = render(steps);
  assert.match(doc.querySelector('[data-status="cached"]').textContent, /Cached$/);
  assert.match(doc.querySelector('[data-status="skipped"]').textContent, /Skipped$/);
  assert.equal(doc.querySelector("progress").value, .41);
  assert.equal(doc.querySelector("progress").getAttribute("aria-label"), "Tracking players");
  const restarted = advanceReplayProgress(steps, 500, "models");
  assert.equal(restarted.find(s => s.id === "models").startedAtMs, 500);
  assert.equal(restarted.find(s => s.id === "prepare").status, "cached");
  assert.equal(restarted.find(s => s.id === "decode").status, "pending");
  assert.equal(restarted.find(s => s.id === "video").fraction, 0);
  assert.equal(restarted.filter(s => s.status === "running").length, 1);
});
