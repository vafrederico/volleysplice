import type {
  VisualFeatureWorkerRequest,
  VisualFeatureWorkerResponse,
  WorkerCrop,
} from "./visual-feature-worker-protocol";
import { runtimeAssetUrl } from "../runtime-assets";
import type { FeatureReductionKernel } from "./types";

export type WorkerFeatureResult = Extract<
  VisualFeatureWorkerResponse,
  { type: "result" }
>;

type PendingFrame = {
  resolve: (result: WorkerFeatureResult) => void;
  reject: (error: Error) => void;
};

export class VisualFeatureWorkerClient {
  readonly openCvLoadMs: number;
  readonly reductionKernelLoadMs: number;
  readonly maxInFlight: number;
  private readonly workers: Worker[];
  private previousGray?: MessagePort;
  private readonly pending = new Map<number, PendingFrame>();
  private nextId = 0;
  private stopped = false;

  private constructor(ready: { worker: Worker; openCvLoadMs: number; reductionKernelLoadMs: number }[]) {
    this.workers = ready.map(({ worker }) => worker);
    this.maxInFlight = 2 * this.workers.length;
    this.openCvLoadMs = Math.max(...ready.map((item) => item.openCvLoadMs));
    this.reductionKernelLoadMs = Math.max(...ready.map((item) => item.reductionKernelLoadMs));
    for (const worker of this.workers) {
      worker.addEventListener("message", this.handleMessage);
      worker.addEventListener("error", this.handleWorkerError);
      worker.addEventListener("messageerror", this.handleWorkerError);
    }
  }

  static async create(
    detailedProfiling: boolean,
    reductionKernel: FeatureReductionKernel,
    areaResize = false,
  ): Promise<VisualFeatureWorkerClient> {
    if (!("Worker" in globalThis) || !("OffscreenCanvas" in globalThis)) {
      throw new Error("Dedicated extraction workers are unavailable.");
    }
    // A second source-resolution canvas and OpenCV heap are expensive. Keep
    // the original path for low-memory or unreported devices and legacy draws.
    const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 0;
    const parallel = areaResize && memory >= 8 && navigator.hardwareConcurrency >= 8 &&
      typeof MessageChannel !== "undefined";
    const start = () => this.startWorker(detailedProfiling, reductionKernel, areaResize);
    const results = await Promise.allSettled(parallel ? [start(), start()] : [start()]);
    const ready = results.flatMap((result) => result.status === "fulfilled" ? [result.value] : []);
    if (!ready.length && results[0].status === "rejected") throw results[0].reason;
    return new VisualFeatureWorkerClient(ready);
  }

  private static async startWorker(
    detailedProfiling: boolean,
    reductionKernel: FeatureReductionKernel,
    areaResize: boolean,
  ) {
    const worker = new Worker(new URL("./visual-feature-worker.ts", import.meta.url), {
      type: "module",
      name: "volleycut-visual-features",
    });
    try {
      const ready = await new Promise<
        Extract<VisualFeatureWorkerResponse, { type: "ready" }>
      >((resolve, reject) => {
        const timeout = window.setTimeout(
          () => reject(new Error("The extraction worker did not initialize in time.")),
          30_000,
        );
        const handleMessage = (event: MessageEvent<VisualFeatureWorkerResponse>) => {
          if (event.data.type !== "ready" && event.data.type !== "error") return;
          window.clearTimeout(timeout);
          worker.removeEventListener("message", handleMessage);
          worker.removeEventListener("error", handleError);
          if (event.data.type === "ready") resolve(event.data);
          else reject(new Error(event.data.message));
        };
        const handleError = () => {
          window.clearTimeout(timeout);
          worker.removeEventListener("message", handleMessage);
          reject(new Error("The extraction worker failed during initialization."));
        };
        worker.addEventListener("message", handleMessage);
        worker.addEventListener("error", handleError, { once: true });
        const request: VisualFeatureWorkerRequest = {
          type: "initialize",
          detailedProfiling,
          reductionKernel,
          areaResize,
          openCvUrl: runtimeAssetUrl("opencv-worker.js"),
          reductionWasmUrl: runtimeAssetUrl("feature-reductions.wasm"),
        };
        worker.postMessage(request);
      });
      return { worker, ...ready };
    } catch (error) {
      worker.terminate();
      throw error;
    }
  }

  extract(
    frame: VideoFrame,
    metadata: {
      timestamp: number;
      duration: number;
      rotation: 0 | 90 | 180 | 270;
      crop: WorkerCrop;
    },
  ): Promise<WorkerFeatureResult> {
    if (this.stopped) {
      frame.close();
      return Promise.reject(new Error("The extraction worker has stopped."));
    }
    const id = this.nextId;
    this.nextId += 1;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      // One channel per adjacent pair, including checkpoint warm-up frames.
      // Only 192×108 gray bytes cross workers. The main thread owns the input
      // end until it submits the next frame, so a slow consumer can't miss it.
      const channel = this.workers.length > 1 ? new MessageChannel() : null;
      const request: VisualFeatureWorkerRequest = {
        type: "frame", id, frame, ...metadata,
        previousGray: this.previousGray,
        nextGray: channel?.port1,
      };
      const transfer: Transferable[] = [frame];
      if (this.previousGray) transfer.push(this.previousGray);
      if (channel) transfer.push(channel.port1);
      try {
        this.workers[id % this.workers.length].postMessage(request, transfer);
        this.previousGray = channel?.port2;
      } catch (error) {
        channel?.port1.close();
        channel?.port2.close();
        frame.close();
        this.stop(error instanceof Error ? error : new Error(String(error)));
      }
    });
  }

  dispose(): void {
    this.stop(new Error("The extraction worker was disposed."));
  }

  private stop(error: Error): void {
    if (this.stopped) return;
    this.stopped = true;
    this.previousGray?.close();
    for (const request of this.pending.values()) request.reject(error);
    this.pending.clear();
    for (const worker of this.workers) {
      worker.removeEventListener("message", this.handleMessage);
      worker.removeEventListener("error", this.handleWorkerError);
      worker.removeEventListener("messageerror", this.handleWorkerError);
      worker.terminate();
    }
  }

  private handleMessage = (event: MessageEvent<VisualFeatureWorkerResponse>) => {
    const response = event.data;
    if (response.type === "ready") return;
    if (response.type === "error") {
      // Later requests may be waiting for this frame's grayscale image.
      this.stop(new Error(response.message));
      return;
    }
    const request = this.pending.get(response.id);
    this.pending.delete(response.id);
    request?.resolve(response);
  };

  private handleWorkerError = () => {
    this.stop(new Error("The extraction worker stopped unexpectedly."));
  };
}
