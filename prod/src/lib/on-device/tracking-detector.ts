import type * as Ort from "onnxruntime-web";
import manifest from "../../../../models/serving-side/joint-v1/manifest.json" with { type: "json" };
import { verifiedAsset } from "./rally-model.ts";

export type DetectorRequest = {
  type: "detect";
  id: number;
  root: string;
  kind: "ball" | "player";
  bgr: Uint8Array;
};

const area = 224 * 96;
const ballBytes = 512 * 288 * 3;

/** Owned by a dedicated, sequential worker. No previous frame survives a new recording. */
export async function createDetector({ kind, root }: DetectorRequest) {
  const asset = kind === "ball" ? manifest.files.ball : manifest.playerDetector;
  const [ort, graph] = await Promise.all([
    import(/* @vite-ignore */ new URL("ort/ort.all.min.mjs", root).href) as Promise<typeof Ort>,
    verifiedAsset(new URL(`joint-v1/${asset.name}`, root).href, asset),
  ]);
  if (ort.env.versions.web !== "1.22.0") throw new Error("Unexpected detection runtime.");
  ort.env.wasm.wasmPaths = new URL("ort/", root).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const net = await ort.InferenceSession.create(graph, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  const input = kind === "player"
    ? new ort.Tensor("float32", new Float32Array(area * 6), [1, 6, 96, 224])
    : new ort.Tensor("uint8", new Uint8Array(ballBytes * 3), [1, 3, 288, 512, 3]);
  let previous: Uint8Array | undefined;
  const fetches = [kind === "ball" ? "peaks" : net.outputNames[0]];
  const feeds = { [net.inputNames[0]]: input };
  return async (request: DetectorRequest) => {
    if (kind !== request.kind) throw new Error("Detector changed during inference.");
    const { bgr } = request;
    if (kind === "player") {
      if (bgr.length !== area * 3) throw new Error("Invalid player sample.");
      const prev = previous ?? bgr;
      const dst = input.data;
      for (let i = 0; i < area; i++) {
        for (let c = 0; c < 3; c++) {
          const j = i * 3 + c;
          dst[c * area + i] = (bgr[j] - 128) / 128;
          dst[(3 + c) * area + i] = Math.abs(bgr[j] - prev[j]) / 128;
        }
      }
      previous = bgr;
    } else {
      if (bgr.length !== 3 * ballBytes) throw new Error("Invalid ball triplet.");
      input.data.set(bgr);
    }
    const outputs = await net.run(feeds, fetches);
    try {
      const result = outputs[fetches[0]];
      if (!(result.data instanceof Float32Array) || result.data.length !== (kind === "ball" ? 36 : 5 * 24 * 56)
          || !result.data.every(Number.isFinite)) throw new Error("Unexpected detector output.");
      return Float32Array.from(result.data);
    } finally {
      for (const value of Object.values(outputs)) value.dispose();
    }
  };
}
