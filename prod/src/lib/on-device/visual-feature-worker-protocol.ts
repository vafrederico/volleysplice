import type { VisualFeatureResult } from "./visual-features";
import type { FeatureReductionKernel } from "./types";

/** OpenCV owns the backing WASM heap. Transfer a copy of only this plane. */
export function sendGray(port: MessagePort, gray: Uint8Array): void {
  const bytes = gray.slice();
  port.postMessage(bytes, [bytes.buffer]);
}

export function receiveGray(port: MessagePort): Promise<Uint8Array> {
  return new Promise<Uint8Array>((resolve, reject) => {
    port.onmessage = (event: MessageEvent<Uint8Array>) => resolve(event.data);
    port.onmessageerror = () => reject(new Error("Could not transfer the previous visual frame."));
  }).finally(() => port.close());
}

export type WorkerCrop = {
  left: number;
  top: number;
  width: number;
  height: number;
};

export type VisualFeatureWorkerRequest =
  | {
      type: "initialize";
      detailedProfiling: boolean;
      areaResize: boolean;
      reductionKernel: FeatureReductionKernel;
      openCvUrl: string;
      reductionWasmUrl: string;
    }
  | {
      type: "frame";
      id: number;
      frame: VideoFrame;
      previousGray?: MessagePort;
      nextGray?: MessagePort;
      timestamp: number;
      duration: number;
      rotation: 0 | 90 | 180 | 270;
      crop: WorkerCrop;
    }
  | { type: "dispose" };

export type VisualFeatureWorkerResponse =
  | {
      type: "ready";
      openCvLoadMs: number;
      reductionKernelLoadMs: number;
    }
  | {
      type: "result";
      id: number;
      timestamp: number;
      values: ArrayBuffer;
      timing: VisualFeatureResult["timing"];
      canvasDrawMs: number;
      workerElapsedMs: number;
    }
  | {
      type: "error";
      id: number | null;
      message: string;
    };
