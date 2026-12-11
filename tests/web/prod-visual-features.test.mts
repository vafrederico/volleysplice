import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import cv from "@techstark/opencv-js";

import { ANALYSIS_HEIGHT as H, ANALYSIS_WIDTH as W } from "../../prod/src/lib/on-device/feature-schema.ts";
import { integerAreaRgba } from "../../prod/src/lib/on-device/visual-area.ts";
import { WasmVisualFeatureReducer } from "../../prod/src/lib/on-device/visual-feature-reductions-wasm.ts";
import { receiveGray, sendGray } from "../../prod/src/lib/on-device/visual-feature-worker-protocol.ts";
import { extractVisualFeaturesFromImageData, phaseCorrelate } from "../../prod/src/lib/on-device/visual-features.ts";

await new Promise<void>((resolve) => cv.then(() => resolve()));

function pixels(width: number, height: number, seed = 1): ImageData {
  const data = new Uint8ClampedArray(width * height * 4);
  let state = seed;
  for (let i = 0; i < data.length; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) | 0;
    data[i] = state >>> 24;
  }
  return { data, width, height } as ImageData;
}

test("packed RGBA sums match OpenCV INTER_AREA byte for byte", () => {
  for (const [x, y] of [[10, 10], [3, 2], [7, 7], [16, 16], [1, 6]]) {
    const image = pixels(W * x, H * y);
    // Exercise sums above signed 16-bit range and half-byte rounding boundaries.
    for (let row = 0; row < y; row++) {
      const start = row * image.width * 4;
      image.data.fill(255, start, start + 4 * x);
      image.data.fill(126 + (row % 2), start + 4 * x, start + 8 * x);
      image.data.fill(127 + (row % 2), start + 8 * x, start + 12 * x);
    }
    const source = cv.matFromImageData(image);
    const resized = new cv.Mat();
    try {
      cv.resize(source, resized, new cv.Size(W, H), 0, 0, cv.INTER_AREA);
      assert.deepEqual(integerAreaRgba(image), new Uint8ClampedArray(resized.data));
    } finally {
      resized.delete();
      source.delete();
    }
  }
});

test("fractional scales, OpenCV's 2×2 special case and overflowing sums fall back", () => {
  for (const [width, height] of [[1920, 1079], [2 * W, 2 * H], [20 * W, 20 * H]]) {
    assert.equal(integerAreaRgba({ width, height, data: new Uint8ClampedArray() }), null);
  }
});

test("in-place phase correlation preserves peak ordering and shift direction", () => {
  const previous = cv.Mat.zeros(H, W, cv.CV_8UC1);
  const current = cv.Mat.zeros(H, W, cv.CV_8UC1);
  try {
    assert.deepEqual(phaseCorrelate(cv, previous, current), [W / 2, H / 2, 0]);
    previous.data[54 * W + 96] = 255;
    current.data[48 * W + 106] = 255;
    const [x, y, response] = phaseCorrelate(cv, previous, current);
    assert.ok(Math.abs(x - 10) < 1e-6 && Math.abs(y + 6) < 1e-6 && response > 0.99999);
  } finally {
    previous.delete();
    current.delete();
  }
});

test("transferred previous gray preserves every feature, including across warm-up rows", async () => {
  const reducer = await WasmVisualFeatureReducer.instantiate(
    await readFile(new URL("../../prod/public/runtime/feature-reductions.wasm", import.meta.url)),
  );
  let previous = null;
  let incoming: MessagePort | undefined;
  try {
    for (let i = 0; i < 5; i++) {
      const frame = pixels(i % 2 ? 1920 : 647, i % 2 ? 1080 : 351, i);
      const serial = extractVisualFeaturesFromImageData(cv, frame, previous, 0, false, reducer);
      previous?.delete();
      previous = serial.gray;
      const received = incoming
        ? cv.matFromArray(H, W, cv.CV_8UC1, await receiveGray(incoming))
        : null;
      const { port1, port2 } = new MessageChannel();
      incoming = port2;
      try {
        const parallel = extractVisualFeaturesFromImageData(
          cv, frame, received, 0, false, reducer, (gray) => sendGray(port1, gray),
        );
        parallel.gray.delete();
        assert.deepEqual(parallel.values, serial.values);
      } finally {
        received?.delete();
        port1.close();
      }
    }
  } finally {
    incoming?.close();
    previous?.delete();
  }
});
