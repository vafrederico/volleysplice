import { VideoSample } from "mediabunny";

import { ANALYSIS_HEIGHT, ANALYSIS_WIDTH } from "./feature-schema";
import { WasmVisualFeatureReducer } from "./visual-feature-reductions-wasm";
import {
  receiveGray,
  sendGray,
  type VisualFeatureWorkerRequest,
  type VisualFeatureWorkerResponse,
  type WorkerCrop,
} from "./visual-feature-worker-protocol";
import { extractVisualFeaturesFromImageData } from "./visual-features";

type CvRuntime = typeof import("@techstark/opencv-js");
type CvThenable = {
  then?: (ready: (runtime: CvRuntime) => void) => unknown;
} & Record<string, unknown>;
type WorkerGlobalWithCv = typeof globalThis & { cv?: CvThenable };
type FeatureWorkerScope = {
  location: Location;
  postMessage(message: VisualFeatureWorkerResponse, transfer?: Transferable[]): void;
  close(): void;
  addEventListener(
    type: "message",
    listener: (event: MessageEvent<VisualFeatureWorkerRequest>) => void,
  ): void;
};
type MipmappedVideoSample = VideoSample & {
  _drawWithFitAndMipmapping: (
    canvas: OffscreenCanvas,
    context: OffscreenCanvasRenderingContext2D,
    options: {
      fit: "fill";
      rotation: 0 | 90 | 180 | 270;
      crop: WorkerCrop;
      targetIsFresh: boolean;
      fillBlack: boolean;
    },
  ) => void;
};

const workerScope = self as unknown as FeatureWorkerScope;
let runtimePromise: Promise<CvRuntime> | null = null;
let openCvUrl = "";
let reductionWasmUrl = "";
let previousGray: import("@techstark/opencv-js").Mat | null = null;
let canvasIsFresh = true;
let detailedProfiling = true;
let wasmReducer: WasmVisualFeatureReducer | null = null;
const canvas = new OffscreenCanvas(ANALYSIS_WIDTH, ANALYSIS_HEIGHT);
const firefox = navigator.userAgent.includes("Firefox");
let areaResize = false;
let context: OffscreenCanvasRenderingContext2D;

function withoutThen(candidate: CvThenable): CvRuntime {
  return new Proxy(candidate, {
    get(target, property, receiver) {
      return property === "then" ? undefined : Reflect.get(target, property, receiver);
    },
  }) as unknown as CvRuntime;
}

async function loadWorkerOpenCv(): Promise<CvRuntime> {
  runtimePromise ??= (async () => {
    if (!openCvUrl) throw new Error("The OpenCV worker asset URL was not configured.");
    await import(/* @vite-ignore */ openCvUrl);
    const candidate = (globalThis as WorkerGlobalWithCv).cv;
    if (!candidate) throw new Error("OpenCV did not publish its worker runtime.");
    if (typeof candidate.then !== "function") return candidate as unknown as CvRuntime;
    return new Promise<CvRuntime>((resolve) => {
      candidate.then?.(() => resolve(withoutThen(candidate)));
    });
  })();
  return runtimePromise;
}

function post(response: VisualFeatureWorkerResponse, transfer: Transferable[] = []) {
  workerScope.postMessage(response, transfer);
}

async function processFrame(
  request: Extract<VisualFeatureWorkerRequest, { type: "frame" }>,
): Promise<void> {
  const startedAt = detailedProfiling ? performance.now() : 0;
  let sample: VideoSample | null = null;
  try {
    const cv = await loadWorkerOpenCv();
    sample = new VideoSample(request.frame, {
      timestamp: request.timestamp,
      duration: request.duration,
      rotation: request.rotation,
    });
    const canvasDrawStartedAt = detailedProfiling ? performance.now() : 0;
    // Read cropped RGB at source resolution. Canvas minification/mipmapping is
    // not INTER_AREA; resizing here would bypass the canonical OpenCV reducer.
    if (areaResize && (canvas.width !== request.crop.width || canvas.height !== request.crop.height)) {
      canvas.width = request.crop.width;
      canvas.height = request.crop.height;
      canvasIsFresh = true;
    }
    (sample as MipmappedVideoSample)._drawWithFitAndMipmapping(canvas, context, {
      fit: "fill",
      rotation: request.rotation,
      crop: request.crop,
      targetIsFresh: canvasIsFresh,
      fillBlack: firefox,
    });
    canvasIsFresh = false;
    const canvasDrawMs = detailedProfiling ? performance.now() - canvasDrawStartedAt : 0;
    const readbackStartedAt = detailedProfiling ? performance.now() : 0;
    const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
    const readbackMs = detailedProfiling ? performance.now() - readbackStartedAt : 0;
    // Both workers can draw and read back concurrently. Only the motion
    // calculations depend on the preceding frame, so release the video surface
    // before waiting for it and publish our own gray image as soon as it exists.
    sample.close();
    if (request.previousGray) {
      const bytes = await receiveGray(request.previousGray);
      previousGray = cv.matFromArray(ANALYSIS_HEIGHT, ANALYSIS_WIDTH, cv.CV_8UC1, bytes);
    }
    const next = request.nextGray;
    const result = extractVisualFeaturesFromImageData(
      cv,
      imageData,
      previousGray,
      readbackMs,
      detailedProfiling,
      wasmReducer,
      next ? (gray) => sendGray(next, gray) : undefined,
    );
    previousGray?.delete();
    if (next) {
      result.gray.delete();
      previousGray = null;
    } else previousGray = result.gray;
    const values = new Float32Array(result.values);
    post(
      {
        type: "result",
        id: request.id,
        timestamp: request.timestamp,
        values: values.buffer,
        timing: result.timing,
        canvasDrawMs,
        workerElapsedMs: detailedProfiling ? performance.now() - startedAt : 0,
      },
      [values.buffer],
    );
  } finally {
    request.nextGray?.close();
    if (sample) sample.close();
    else request.frame.close();
  }
}

let queue = Promise.resolve();
workerScope.addEventListener("message", (event: MessageEvent<VisualFeatureWorkerRequest>) => {
  const request = event.data;
  if (request.type === "dispose") {
    queue = queue.finally(() => {
      previousGray?.delete();
      previousGray = null;
      workerScope.close();
    });
    return;
  }
  queue = queue.then(async () => {
    try {
      if (request.type === "initialize") {
        detailedProfiling = request.detailedProfiling;
        areaResize = request.areaResize;
        const candidate = canvas.getContext("2d", {
          alpha: firefox,
          ...(areaResize ? { willReadFrequently: true } : {}),
        });
        if (!candidate) throw new Error("The extraction worker could not create a 2D canvas context.");
        context = candidate;
        openCvUrl = request.openCvUrl;
        reductionWasmUrl = request.reductionWasmUrl;
        const startedAt = detailedProfiling ? performance.now() : 0;
        await loadWorkerOpenCv();
        const openCvLoadMs = detailedProfiling ? performance.now() - startedAt : 0;
        const reductionStartedAt = detailedProfiling ? performance.now() : 0;
        wasmReducer = request.reductionKernel === "wasm"
          ? await WasmVisualFeatureReducer.load(reductionWasmUrl)
          : null;
        post({
          type: "ready",
          openCvLoadMs,
          reductionKernelLoadMs:
            detailedProfiling ? performance.now() - reductionStartedAt : 0,
        });
      } else {
        await processFrame(request);
      }
    } catch (error) {
      post({
        type: "error",
        id: request.type === "frame" ? request.id : null,
        message: error instanceof Error ? error.message : String(error),
      });
    }
  });
});
