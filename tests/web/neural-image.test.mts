import assert from "node:assert/strict";
import test from "node:test";
import cv from "@techstark/opencv-js";
import * as reference from "../../scripts/browser-distilled-large-contract.mjs";
import { geometry, INPUT_SIZE, roundTokensToFloat16 } from "../../prod/src/lib/on-device/neural-contract.ts";
import { prepareImage } from "../../prod/src/lib/on-device/neural-image.ts";

test("cropped RGBA resize and reused encoder buffer match the RGB-first reference", async () => {
  // OpenCV publishes a self-resolving thenable. Resolve only the readiness signal.
  await new Promise<void>(resolve => cv.then(() => resolve()));
  const image = new Float32Array(3 * INPUT_SIZE ** 2).fill(NaN);
  for (const [width, height, roi] of [
    [1920, 1080, [0, 0, 1, 1]],
    [319, 641, [.17, .03, .78, .92]],
    [448, 448, [0, 0, 1, 1]],
    [61, 21, [.1, .3, .75, .5]],
    [1, 1, [0, 0, 1, 1]],
  ] as const) {
    const shape = geometry(width, height, roi);
    const data = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < data.length; i++) data[i] = (i * 71 + Math.floor(i / 293) * 127) & 255;
    const source = cv.matFromImageData({ data, width, height } as ImageData);
    const crop = source.roi(new cv.Rect(shape.x, shape.y, shape.cropWidth, shape.cropHeight));
    const rgb = new cv.Mat(), resized = new cv.Mat(), gray = new cv.Mat(), laplacian = new cv.Mat();
    try {
      cv.cvtColor(crop, rgb, cv.COLOR_RGBA2RGB);
      cv.resize(rgb, resized, new cv.Size(shape.resizedWidth, shape.resizedHeight), 0, 0, cv.INTER_LINEAR);
      const pixels = new Uint8ClampedArray(shape.cropWidth * shape.cropHeight * 4);
      for (let row = 0; row < shape.cropHeight; row++) {
        const start = ((shape.y + row) * width + shape.x) * 4;
        pixels.set(data.subarray(start, start + shape.cropWidth * 4), row * shape.cropWidth * 4);
      }
      const quality = prepareImage(cv, { width: shape.cropWidth, height: shape.cropHeight, data: pixels } as ImageData,
        shape, -.017, image);
      assert.deepEqual(image, reference.normalizedLetterbox(resized.data, shape));

      cv.cvtColor(resized, gray, cv.COLOR_RGB2GRAY);
      const values = Float32Array.from(gray.data, value => value / 255);
      const floatGray = cv.matFromArray(gray.rows, gray.cols, cv.CV_32FC1, values);
      try {
        cv.Laplacian(floatGray, laplacian, cv.CV_32F, 1, 1, 0, cv.BORDER_DEFAULT);
        const mean = (array: Float32Array) => array.reduce((sum, value) => sum + value, 0) / array.length;
        const variance = (array: Float32Array, avg = mean(array)) =>
          array.reduce((sum, value) => sum + (value - avg) ** 2, 0) / array.length;
        assert.deepEqual(quality, new Float32Array([values.length / INPUT_SIZE ** 2, mean(values),
          Math.sqrt(variance(values)), variance(laplacian.data32F),
          gray.data.filter(value => value <= 2 || value >= 253).length / values.length, -.017]));
      } finally { floatGray.delete(); }
    } finally {
      laplacian.delete(); gray.delete(); resized.delete(); rgb.delete(); crop.delete(); source.delete();
    }
  }
});

test("token rounding preserves signed zeros, ties and subnormals and rejects overflow", () => {
  const values = [0, -0, 1, 1 + 2 ** -11, 1 + 3 * 2 ** -11, 2 ** -25, 3 * 2 ** -25, 2 ** -14 - 2 ** -25, 65504];
  const signed = [...values, ...values.map(value => -value)];
  assert.deepEqual(roundTokensToFloat16(signed), reference.roundTokensToFloat16(signed));
  for (const invalid of [65520, -65520, NaN, Infinity, -Infinity]) {
    assert.throws(() => roundTokensToFloat16([invalid]), /finite float16/);
  }
});
