import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createTestServer } from "./ui-test-server.mjs";

// Exercise the real keyboard handler without serving the production app.
const server = await createTestServer();
const dom = new JSDOM('<div id="root"></div>', {
  url: "https://example.test", pretendToBeVisual: true,
});
Object.assign(globalThis, {
  window: dom.window, document: dom.window.document,
  Element: dom.window.Element, HTMLElement: dom.window.HTMLElement,
  IS_REACT_ACT_ENVIRONMENT: true,
  ResizeObserver: class { observe() {} disconnect() {} },
  requestAnimationFrame: (callback) => setTimeout(callback, 0),
  cancelAnimationFrame: clearTimeout,
});
Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
window.localStorage.setItem("volleysplice:review-workspace", "editor");
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
dom.window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
dom.window.HTMLDialogElement.prototype.close = function () { this.open = false; };
window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
const root = createRoot(document.getElementById("root"));
const key = async (key) => act(async () => {
  document.body.dispatchEvent(new window.KeyboardEvent("keydown", { key, bubbles: true }));
});
const time = () => document.querySelector(".rd-live-score i")?.textContent;
const reviewNextAt = async (expected) => {
  await key("r");
  assert.equal(time(), expected);
};

try {
  const { RallyDesk } = await server.ssrLoadModule("/src/designs/taste/index.tsx");
  const { createCutDraft } = await server.ssrLoadModule("/src/lib/cut-draft.ts");
  const seed = {
    analysisId: "synthetic-timeline-review", recordingId: "synthetic-timeline-review",
    duration: 60, ignoredIntervals: [],
    rallies: [
      { id: "R001", start: 10, end: 18, confidence: 0.5, included: true, agreement: "neural" },
      { id: "R002", start: 30, end: 38, confidence: 0.5, included: true, agreement: "neural" },
      { id: "R003", start: 45, end: 48, confidence: 0.5, included: false, agreement: "neural" },
      { id: "R004", start: 50, end: 55, confidence: 0.5, included: true, agreement: "neural" },
    ],
  };
  const draft = createCutDraft(seed);
  draft.reviewedCutIds = ["R004"];
  draft.ignoredIntervals = [{ id: "ignored", start: 24, end: 26, reason: "other" }];
  draft.scoreTracking.serveMarkers = [
    { id: "serve-1", timestamp: 10, rallyId: "R001" },
    { id: "serve-between", timestamp: 20 },
    { id: "serve-ignored", timestamp: 25 },
    { id: "serve-2", timestamp: 30, rallyId: "R002" },
    { id: "serve-known", timestamp: 35, side: "near" },
    { id: "serve-excluded", timestamp: 45, rallyId: "R003" },
  ].map((marker) => ({ side: "review", origin: "manual", ignorePreviousPoint: false, ...marker }));
  let savedDraft = draft;
  const review = {
    state: "ready", projectId: seed.recordingId, projectName: "Timeline review",
    sourceName: "synthetic.mp4", sourceSize: 0, sourceNeedsReconnect: true,
    sourceFile: null, videoUrl: null, productAnalysis: null,
    duration: 60, width: 320, height: 240, gameStart: 0, gameEnd: 60,
    cropCourt: false, sideSwitchEnabled: false, projectStatus: "ready",
    draft, modelDraft: draft, draftSeed: seed, suppression: undefined,
    cleanupSuggestions: [], projects: [], workActivity: [], exportJob: null,
    selectProject() {}, attachSource() {}, queueVideoExport() {},
    saveDraft(value) { savedDraft = value; },
  };
  await act(async () => root.render(React.createElement(RallyDesk, { review })));
  await key("ArrowLeft");
  await key("ArrowLeft");
  assert.equal(time(), "0:00.0");

  // One entry for each unresolved rally, plus the standalone serve.
  const next = () => document.querySelector('.sm-next-review');
  assert.equal(next().textContent,"Next review");
  assert.equal(next().title,"3 pending");
  await reviewNextAt("0:08.0");
  assert.ok(next().disabled);
  await reviewNextAt("0:08.0");
  await key("k");
  assert.ok(savedDraft.reviewedCutIds.includes("R001"));
  assert.doesNotMatch(document.querySelector(".td-clip-inspector").textContent, /Automatic cleanup suggestion/);
  await reviewNextAt("0:08.0"); // still needs a serving side
  await key("n");
  assert.equal(savedDraft.scoreTracking.serveMarkers.find((marker) => marker.id === "serve-1").side, "near");
  await reviewNextAt("0:20.0");
  await key("ArrowLeft");
  await reviewNextAt("0:20.0");
  await key("ArrowRight");
  await reviewNextAt("0:28.0");

  // The dropdown suppresses only serve work. The selected clip still needs review.
  const toggle = async () => {
    await act(async()=>document.querySelector(".sm-trigger").click());
    await act(async()=>document.querySelector(".sm-switch").click());
    await act(async()=>document.querySelector(".sm-panel [aria-label=Close]").click());
  };
  await toggle();
  assert.equal(time(),"0:28.0");
  assert.equal(next().textContent,"Next review");
  assert.equal(next().title,"1 pending");
  await reviewNextAt("0:28.0");
  await key("k");
  assert.match(next().textContent,/All checked/);
  await toggle();
  assert.equal(next().textContent,"Next review");
  assert.equal(next().title,"2 pending");
  await key("f");
  assert.equal(savedDraft.scoreTracking.serveMarkers.find(m=>m.id==="serve-2").side,"far");
  await reviewNextAt("0:20.0"); // wraps past ignored and excluded markers
  await key("n");
  assert.equal(savedDraft.scoreTracking.serveMarkers.find(m=>m.id==="serve-between").side,"near");
  assert.match(next().textContent,/All checked/);
  // Dragging from a button must seek, even when the browser follows the
  // pointer sequence with a click that would normally select that item.
  const rail = document.querySelector(".rd-timeline-rail");
  rail.getBoundingClientRect = () => ({ left: 0, width: 300 });
  rail.hasPointerCapture = () => false;
  for (const [selector, endX, expected] of [
    ['[data-timeline-cut-id="R001"]', 150, "0:15.0"],
    ['[data-timeline-event-id="serve-between"]', 170, "0:17.0"],
  ]) {
    const target = rail.querySelector(selector);
    assert.ok(target, selector);
    await act(async () => {
      target.dispatchEvent(new window.PointerEvent("pointerdown", { bubbles: true, pointerId: 1, clientX: endX - 4 }));
      rail.dispatchEvent(new window.PointerEvent("pointermove", { bubbles: true, pointerId: 1, clientX: endX }));
      rail.dispatchEvent(new window.PointerEvent("pointerup", { bubbles: true, pointerId: 1, clientX: endX }));
      target.click();
    });
    assert.equal(time(), expected, selector);
  }
  console.log("Review navigation passed for combined rally decisions, scoring off/on, standalone serves, padding, wrap and ignored or excluded items.");
} finally {
  await act(async () => root.unmount());
  dom.window.close();
  await server.close();
}
