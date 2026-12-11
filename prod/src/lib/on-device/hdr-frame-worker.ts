// Match the source-resolution, CPU-readable 2D canvas used by both feature
// workers. An accelerated 2D canvas can round HLG conversions differently.
const scope = self as unknown as DedicatedWorkerGlobalScope;
let context: OffscreenCanvasRenderingContext2D | null;

scope.onmessageerror = () => scope.postMessage(null);
scope.onmessage = ({ data: frame }: MessageEvent<VideoFrame>) => {
  let converted: VideoFrame | undefined;
  try {
    const { displayWidth: width, displayHeight: height, timestamp } = frame;
    if (!context || context.canvas.width !== width || context.canvas.height !== height) {
      context = new OffscreenCanvas(width, height).getContext("2d", { alpha: false, willReadFrequently: true });
    }
    if (!context) throw new Error("No HDR conversion canvas");
    context.drawImage(frame, 0, 0, width, height);
    if (context.isContextLost?.()) throw new Error("Lost HDR conversion canvas");
    converted = new VideoFrame(context.canvas, { timestamp });
    scope.postMessage(converted, [converted]);
  } catch {
    scope.postMessage(null);
  } finally {
    converted?.close();
    frame.close();
  }
};

export {};
