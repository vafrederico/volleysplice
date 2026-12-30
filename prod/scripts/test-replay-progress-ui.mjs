import assert from "node:assert/strict";
import test from "node:test";
import { JSDOM } from "jsdom";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createTestServer } from "./ui-test-server.mjs";
import { advanceReplayProgress, startReplayProgress } from "../src/lib/on-device/replay-progress.ts";

const server = await createTestServer();
const { ReplayProgress } = await server.ssrLoadModule("/src/designs/taste/ReplayProgress.tsx");
await server.close();

function render(steps) {
  const html = renderToStaticMarkup(React.createElement(ReplayProgress, { steps, duration: 400 }));
  return new JSDOM(html).window.document;
}

test("lists every step, measures the active step in video time, and freezes completed rates", t => {
  t.mock.method(performance, "now", () => 27000);
  let steps = startReplayProgress(0);
  steps = advanceReplayProgress(steps, 2000, "players");
  steps = advanceReplayProgress(steps, 27000, "players", .25);
  const doc = render(steps);
  const row = doc.querySelector('[aria-current="step"]');
  assert.equal(doc.querySelectorAll("tbody tr").length, steps.length);
  assert.deepEqual(Array.from(row.cells, cell => cell.textContent), ["Locating players", "25%", "4.00×", "1:15"]);
  assert.equal(row.querySelector("progress").value, .25);
  assert.match(doc.body.textContent, /Saving results/);
  assert.doesNotMatch(doc.body.textContent, /webgpu|wasm|NaN|Infinity/i);
  steps = advanceReplayProgress(steps, 102000, "teams");
  const finished = render(steps).querySelectorAll("tbody tr")[1];
  assert.deepEqual(Array.from(finished.cells, cell => cell.textContent), ["Locating players", "100%", "4.00×", "Done"]);
});

test("cached and skipped stages have no speed, retry clears only the repeated work", () => {
  let steps = startReplayProgress(0);
  for (const [i, args] of [
    ["players", "cached"], ["teams"], ["models"], ["decode", "skipped"], ["audio"],
    ["video", 0, "Tracking players"], ["video", .41], ["video", .38],
  ].entries()) steps = advanceReplayProgress(steps, 10 * (i + 1), ...args);
  const doc = render(steps);
  assert.match(doc.querySelector('[data-status="cached"]').textContent, /Cached$/);
  assert.match(doc.querySelector('[data-status="skipped"]').textContent, /Skipped$/);
  assert.equal(doc.querySelector("progress").value, .41);
  assert.equal(doc.querySelector("progress").getAttribute("aria-label"), "Tracking players");
  const restarted = advanceReplayProgress(steps, 500, "models");
  assert.equal(restarted.find(s => s.id === "models").startedAtMs, 500);
  assert.equal(restarted.find(s => s.id === "players").status, "cached");
  assert.equal(restarted.find(s => s.id === "decode").status, "pending");
  assert.equal(restarted.find(s => s.id === "video").fraction, 0);
  assert.equal(restarted.filter(s => s.status === "running").length, 1);
});
