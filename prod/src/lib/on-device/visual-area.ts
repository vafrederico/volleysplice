import { ANALYSIS_HEIGHT, ANALYSIS_WIDTH } from "./feature-schema.ts";

const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

/**
 * OpenCV's integer INTER_AREA path, applied directly to the canvas bytes.
 * Pack R+B and G+A into independent 16-bit sums, so each pixel takes one
 * load. The sum limit and rounding match the pinned OpenCV.js implementation.
 * Fractional crops, large boxes and OpenCV's special 2×2 kernel stay in OpenCV.
 */
export function integerAreaRgba({ width, height, data }: Pick<ImageData, "width" | "height" | "data">) {
  const boxWidth = width / ANALYSIS_WIDTH;
  const boxHeight = height / ANALYSIS_HEIGHT;
  const area = boxWidth * boxHeight;
  if (!littleEndian || data.byteOffset % 4 !== 0 ||
      !Number.isInteger(boxWidth) || !Number.isInteger(boxHeight) ||
      area <= 4 || area * 255 > 0xffff) return null;

  const pixels = new Uint32Array(data.buffer, data.byteOffset, width * height);
  const result = new Uint8ClampedArray(ANALYSIS_WIDTH * ANALYSIS_HEIGHT * 4);
  const scale = Math.fround(1 / area);
  let dest = 0;
  for (let y = 0; y < height; y += boxHeight) {
    for (let x = 0; x < width; x += boxWidth) {
      let rb = 0;
      let ga = 0;
      for (let row = y * width + x, end = row + boxHeight * width; row < end; row += width) {
        for (let i = row; i < row + boxWidth; i += 1) {
          const pixel = pixels[i];
          rb = (rb + (pixel & 0xff00ff)) | 0;
          ga = (ga + ((pixel >>> 8) & 0xff00ff)) | 0;
        }
      }
      // float32 multiplication followed by ties-to-even byte conversion.
      result[dest++] = Math.fround((rb & 0xffff) * scale);
      result[dest++] = Math.fround((ga & 0xffff) * scale);
      result[dest++] = Math.fround((rb >>> 16) * scale);
      result[dest++] = Math.fround((ga >>> 16) * scale);
    }
  }
  return result;
}
