import type { AnalysisProgress } from "./types";

/** Each worker advances independently. Publish the latest state of both on every update. */
export function createNeuralVideoProgress(
  duration: number,
  imageCount: number,
  reusedImages: boolean,
  report: (progress: AnalysisProgress) => void,
) {
  let motion: AnalysisProgress | undefined;
  let images = 0;
  let device = "";

  function publish() {
    const imageSeconds = reusedImages ? duration : images / imageCount * duration;
    let detail = motion?.detail ?? "Measuring motion · 0 frames";
    if (reusedImages) {
      detail = `Reused image features\n${detail}`;
    } else if (images || motion?.performance?.generatedFrames) {
      // The first image can arrive before the first motion count. Keep a
      // restored checkpoint visible, but retire the OpenCV loading message.
      if (!motion?.performance?.generatedFrames && !motion?.featureCache?.resumedRows) {
        detail = "Measuring motion · 0 frames";
      }
      detail = `Reading game images - ${images}/${imageCount}${device}\n${detail}`;
    }
    report({
      ...motion,
      stage: "video",
      completed: ((motion?.completed ?? 0) + imageSeconds) / 2,
      total: duration,
      detail,
    });
  }

  return {
    image(completed: number, provider: "webgpu" | "wasm") {
      images = completed;
      device = provider === "webgpu" ? " - GPU" : " - CPU";
      if ((images - 1) % 4 === 0 || images === imageCount) publish();
    },
    features(update: AnalysisProgress) {
      if (update.stage !== "video") return report(update);
      motion = update;
      publish();
    },
  };
}
