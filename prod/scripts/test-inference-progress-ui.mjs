import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createServer } from "vite";

// Load the real component without listening on a port or serving the app.
const server = await createServer({
  root: fileURLToPath(new URL("..", import.meta.url)),
  server: { middlewareMode: true, hmr: false }, appType: "custom",
});
const dom = new JSDOM('<div id="root"></div>');
Object.assign(globalThis, { window: dom.window, document: dom.window.document, IS_REACT_ACT_ENVIRONMENT: true });
const root = createRoot(document.getElementById("root"));
try {
  const { InferenceProgressPanel } = await server.ssrLoadModule("/src/components/InferenceProgressPanel.tsx");
  const { createInferenceProgressSteps, updatePipelineInferenceSteps, CORE_INFERENCE_STEP_IDS } =
    await server.ssrLoadModule("/src/lib/inference-progress.ts");
  const { createNeuralVideoProgress } = await server.ssrLoadModule("/src/lib/on-device/neural-progress.ts");
  let steps = createInferenceProgressSteps(CORE_INFERENCE_STEP_IDS);
  const render = async (progress) => {
    steps = updatePipelineInferenceSteps(steps, progress, performance.now());
    await act(async () => root.render(React.createElement(InferenceProgressPanel, { steps })));
  };
  const update = (stage, completed, total, detail) => render({ stage, completed, total, detail });
  await update("video", 0, 100, "Loading the selected image model before reading video frames");
  assert.match(document.body.textContent, /Loading the selected image model/);
  const events = [];
  const video = createNeuralVideoProgress(100, 100, false, value => events.push(value));
  const motion = (frames) => ({
    stage: "video", completed: frames / 4, total: 100,
    detail: frames ? `Measuring motion · ${frames} frames` : "Loading OpenCV WASM",
    performance: { generatedFrames: frames, generatedVideoSeconds: frames / 4, videoElapsedMs: 500 },
  });
  video.features(motion(0));
  video.image(1, "webgpu");
  video.features(motion(8));
  video.image(5, "webgpu");
  video.features(motion(16));
  await render(events.shift());
  assert.match(document.body.textContent, /Loading OpenCV WASM/);
  const videoBar = () => document.querySelector('[aria-label="Checking the video progress"]');
  for (const [images, frames, percent] of [[1, 0, 1], [1, 8, 2], [5, 8, 4], [5, 16, 5]]) {
    await render(events.shift());
    assert.equal(videoBar().closest("article").querySelector("small").textContent,
      `Reading game images - ${images}/100 - GPU\nMeasuring motion · ${frames} frames`);
    assert.equal(Number(videoBar().getAttribute("aria-valuenow")), percent);
    if (frames) assert.equal(steps[0].rate, frames / 2);
  }
  video.features({ stage: "audio", completed: 1, total: 100, detail: "Checking sound" });
  await render(events.shift());
  assert.doesNotMatch(document.body.textContent, /Reading game images|Measuring motion/);
  steps = createInferenceProgressSteps(CORE_INFERENCE_STEP_IDS);
  const cached = createNeuralVideoProgress(100, 100, true, value => events.push(value));
  cached.features(motion(8));
  await render(events.shift());
  assert.match(document.body.textContent, /Reused image features\nMeasuring motion · 8 frames/);
  assert.doesNotMatch(document.body.textContent, /Reading game images/);
  const motionFirst = createNeuralVideoProgress(100, 100, false, value => events.push(value));
  motionFirst.features(motion(8));
  motionFirst.image(1, "wasm");
  assert.equal(events.shift().detail, "Reading game images - 0/100\nMeasuring motion · 8 frames");
  assert.equal(events.shift().detail, "Reading game images - 1/100 - CPU\nMeasuring motion · 8 frames");
  const restored = createNeuralVideoProgress(100, 100, false, value => events.push(value));
  restored.features({ ...motion(0), completed: 100, detail: "Restored 400 locally saved frames",
    featureCache: { resumedRows: 400, savedRows: 400, complete: true, enabled: true } });
  restored.image(1, "webgpu");
  assert.equal(events.pop().detail, "Reading game images - 1/100 - GPU\nRestored 400 locally saved frames");
  steps = createInferenceProgressSteps(CORE_INFERENCE_STEP_IDS);
  await update("video", 50, 100, "Reusing saved image features for the selected model");
  assert.match(document.body.textContent, /Reusing saved image features/);
  await update("inference", 128, 512, "Finding rallies - 25%");
  const bar = () => document.querySelector('[aria-label="Finding rallies progress"]');
  const first = Number(bar().getAttribute("aria-valuenow"));
  await update("inference", 384, 512, "Finding rallies - 75%");
  assert.ok(Number(bar().getAttribute("aria-valuenow")) > first);
  assert.match(document.body.textContent, /Finding rallies - 75%/);
  await update("inference", 512, 512, "Preparing serve and court-state evidence for score tracking");
  assert.equal(bar().getAttribute("aria-valuenow"), "95");
  assert.match(document.body.textContent, /Preparing serve and court-state evidence/);
  await update("complete", 100, 100, "Ready");
  assert.equal(bar().getAttribute("aria-valuenow"), "100");
  assert.match(document.body.textContent, /Your video is ready/);
  console.log("Inference progress UI passed for concurrent video counts, cache reuse, temporal chunks and completion.");
} finally {
  await act(async () => root.unmount());
  await server.close();
  dom.window.close();
}
