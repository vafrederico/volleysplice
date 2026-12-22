import { type geometry, normalizedLetterbox, INPUT_SIZE } from "./neural-contract.ts";

/** Convert the lower 96 rows of a 224 × 126 RGBA resize to the detector's packed BGR. */
export function copyPlayerCrop(rgba: Uint8Array, crop: Uint8Array = new Uint8Array(224 * 96 * 3)) {
  if (rgba.length !== 224 * 126 * 4) throw new Error("Invalid player sampling grid.");
  for (let i = 0, p = 30 * 224 * 4; i < crop.length; i += 3, p += 4) {
    crop[i] = rgba[p + 2];
    crop[i + 1] = rgba[p + 1];
    crop[i + 2] = rgba[p];
  }
  return crop;
}

/** Fill the encoder's reusable CHW input from a source-resolution ROI and return this frame's quality row. */
export function prepareImage(cv: typeof import("@techstark/opencv-js"), imageData: ImageData,
  shape: ReturnType<typeof geometry>, ptsOffset: number, image: Float32Array, playerCrop?: Uint8Array) {
  if (imageData.width !== shape.cropWidth || imageData.height !== shape.cropHeight) throw new Error("Image crop dimensions changed.");
  const source = cv.matFromImageData(imageData);
  const rgb = new cv.Mat(), resized = new cv.Mat(), gray = new cv.Mat();
  const floatGray = new cv.Mat(), laplacian = new cv.Mat();
  try {
    // INTER_LINEAR works channel by channel. Drop alpha after resizing to avoid
    // converting and storing a second source-resolution image in the WASM heap.
    cv.resize(source, resized, new cv.Size(shape.resizedWidth, shape.resizedHeight), 0, 0, cv.INTER_LINEAR);
    cv.cvtColor(resized, rgb, cv.COLOR_RGBA2RGB);
    if (playerCrop) copyPlayerCrop(resized.data, playerCrop);
    normalizedLetterbox(rgb.data, shape, image);
    cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);
    // Convert with the same float32 division as NumPy, not convertTo's double scale.
    floatGray.create(gray.rows, gray.cols, cv.CV_32FC1);
    const grayBytes = gray.data, grayFloats = floatGray.data32F;
    let sum = 0, clipped = 0;
    for (let i = 0; i < grayBytes.length; i++) {
      grayFloats[i] = grayBytes[i] / 255;
      sum += grayFloats[i];
      if (grayBytes[i] <= 2 || grayBytes[i] >= 253) clipped++;
    }
    const average = sum / grayBytes.length;
    let variance = 0;
    for (let i = 0; i < grayFloats.length; i++) variance += (grayFloats[i] - average) ** 2;
    cv.Laplacian(floatGray, laplacian, cv.CV_32F, 1, 1, 0, cv.BORDER_DEFAULT);
    const lap = laplacian.data32F;
    let lapSum = 0;
    for (let i = 0; i < lap.length; i++) lapSum += lap[i];
    const lapMean = lapSum / lap.length;
    let lapVariance = 0;
    for (let i = 0; i < lap.length; i++) lapVariance += (lap[i] - lapMean) ** 2;
    return new Float32Array([shape.resizedWidth * shape.resizedHeight / INPUT_SIZE ** 2,
      average, Math.sqrt(variance / grayBytes.length), lapVariance / lap.length,
      clipped / grayBytes.length, ptsOffset]);
  } finally {
    laplacian.delete(); floatGray.delete(); gray.delete(); resized.delete(); rgb.delete(); source.delete();
  }
}
