import {
  evaluateServingSideFrames,
  servingSideFramePlan,
  type ServingSideAnalysisInput,
  type ServingSideProgress,
} from "./serving-side.ts";
import {
  evaluateSideSwitchFrames,
  sideSwitchFramePlan,
  type SideSwitchProgress,
} from "./side-switch.ts";
import type { SideSwitchAnalysisInput } from "./side-switch-model.ts";
import { sampleSpecialistFramesSequentially } from "./specialist-frame-sampling.ts";
import { neuralServingSelection } from "./neural-serving-model.ts";
import { awaitWithAbort } from "./abortable.ts";
import type { OpenedMedia } from "./media.ts";
import type { AnalysisWindow } from "./analysis-window.ts";
import type {
  NormalizedRoi,
  OnDeviceServingSideOutput,
  OnDeviceSideSwitchOutput,
} from "./types.ts";

export type ScoreSpecialistInferenceRequest = {
  servingSide?: {
    analysis: ServingSideAnalysisInput;
    onProgress?: (progress: ServingSideProgress) => void;
  };
  sideSwitch?: {
    analysis: SideSwitchAnalysisInput;
    onProgress?: (progress: SideSwitchProgress) => void;
  };
};

export type ScoreSpecialistInferenceOutput = {
  servingSide?: OnDeviceServingSideOutput;
  sideSwitch?: OnDeviceSideSwitchOutput;
};

/**
 * Prefer shared player observations. Only missing stages request legacy frames.
 */
export async function inferScoreSpecialists(
  media: OpenedMedia,
  roi: NormalizedRoi,
  request: ScoreSpecialistInferenceRequest,
  options: {
    signal?: AbortSignal;
    analysisWindow?: AnalysisWindow;
    projectInstance?: string;
    /** Save each completed stage before another stage can fail. */
    onOutput?: (output: ScoreSpecialistInferenceOutput) => void | Promise<void>;
  } = {},
): Promise<ScoreSpecialistInferenceOutput> {
  const check = () => options.signal?.throwIfAborted();
  check();
  if (!request.servingSide && !request.sideSwitch) return {};
  const loadingOwner = request.servingSide ?? request.sideSwitch;
  loadingOwner?.onProgress?.({
    stage: "loading",
    completed: 0,
    total: 1,
    detail:
      request.servingSide && request.sideSwitch
        ? "Getting serve and side-switch markers ready"
        : request.servingSide
          ? "Getting serve markers ready"
          : "Getting side-switch markers ready",
  });
  let output: ScoreSpecialistInferenceOutput = {};
  try {
    const { inferTracking } = await awaitWithAbort(import("./tracking-inference.ts"), options.signal);
    output = await inferTracking(media, roi, request, options.analysisWindow, options.signal, options.projectInstance);
  } catch (error) {
    check();
    console.warn("Player sampling unavailable, using the previous score models.", error);
  }
  check();
  for (const stage of ["servingSide", "sideSwitch"] as const) {
    const result = output[stage];
    if (!result) continue;
    await options.onOutput?.({ [stage]: result });
    check();
    request[stage]?.onProgress?.({
      stage: "complete", completed: result.candidates.length, total: result.candidates.length,
      detail: stage === "servingSide" ? "Serve markers ready" : "Side switches ready",
    });
  }
  if ((!request.servingSide || output.servingSide) && (!request.sideSwitch || output.sideSwitch)) return output;
  // Planning can itself load a model or reject invalid candidate identity.
  // Capture synchronous and asynchronous failures per stage before building
  // the shared decode schedule, so one failed plan cannot discard the other.
  const [servingResult, switchResult] = await awaitWithAbort(Promise.allSettled([
    Promise.resolve().then(() =>
      request.servingSide && !output.servingSide
        ? servingSideFramePlan(
            request.servingSide.analysis,
            media.info.duration,
            null,
          )
        : null,
    ),
    Promise.resolve().then(() =>
      request.sideSwitch && !output.sideSwitch
        ? sideSwitchFramePlan(request.sideSwitch.analysis, media.info.duration)
        : null,
    ),
  ]), options.signal);
  check();
  const errors: string[] = [];
  const planned = <T>(result: PromiseSettledResult<T>): T | null => {
    if (result.status === "fulfilled") return result.value;
    errors.push(result.reason instanceof Error ? result.reason.message : String(result.reason));
    return null;
  };
  const servingPlan = planned(servingResult);
  const switchPlan = planned(switchResult);
  if (!servingPlan && !switchPlan) throw new Error(errors.join(" "));
  const frames = await sampleSpecialistFramesSequentially(
    media,
    roi,
    {
      servingSideTimes: servingPlan?.requestedTimes,
      sideSwitchTimes: switchPlan?.requestedTimes,
    },
    (completed, total) => {
      check();
      if (servingPlan && request.servingSide) {
        request.servingSide.onProgress?.({
          stage: "frames",
          completed,
          total,
          detail: switchPlan
            ? `Checking serves and side switches · ${completed}/${total}`
            : `Checking serve court sides · ${completed}/${total}`,
        });
      } else if (switchPlan) {
        request.sideSwitch?.onProgress?.({
          stage: "frames",
          completed,
          total,
          detail: `Looking for team side switches · ${completed}/${total}`,
        });
      }
    },
    options.signal,
  );
  if (servingPlan && request.servingSide) {
    try {
      check();
      const artifacts = await evaluateServingSideFrames(
        media.info.duration,
        request.servingSide.analysis,
        null,
        frames.servingSide,
        (completed, total) =>
          request.servingSide?.onProgress?.({
            stage: "features",
            completed,
            total,
            detail: `Checking serve court sides · ${completed}/${total} rallies`,
          }),
        options.signal,
      );
      if (neuralServingSelection(request.servingSide.analysis.modelId)) {
        const { inferNeuralServingSideOutput } = await awaitWithAbort(import("./neural-serving"), options.signal);
        check();
        output.servingSide = await awaitWithAbort(inferNeuralServingSideOutput(
          media, roi, request.servingSide.analysis, artifacts.output, request.servingSide.onProgress, options.signal,
        ), options.signal);
      } else output.servingSide = artifacts.output;
    } catch (cause) {
      check();
      errors.push(cause instanceof Error ? cause.message : String(cause));
    }
    if (output.servingSide) {
      check();
      // Persistence failures retain their original type (including source/instance
      // conflicts) and stop this job rather than becoming a model-stage error.
      await options.onOutput?.({ servingSide: output.servingSide });
      request.servingSide.onProgress?.({
        stage: "complete",
        completed: output.servingSide.candidates.length,
        total: output.servingSide.candidates.length,
        detail: `Serve markers ready · ${output.servingSide.candidates.length} rallies checked`,
      });
    }
  }
  if (switchPlan && request.sideSwitch) {
    try {
      check();
      const artifacts = await evaluateSideSwitchFrames(
        media.info.duration,
        request.sideSwitch.analysis,
        null,
        frames.sideSwitch,
        (completed, total) =>
          request.sideSwitch?.onProgress?.({
            stage: "features",
            completed,
            total,
            detail: `Checking possible side switches · ${completed}/${total}`,
          }),
        options.signal,
      );
      output.sideSwitch = artifacts.output;
    } catch (cause) {
      check();
      errors.push(cause instanceof Error ? cause.message : String(cause));
    }
    if (output.sideSwitch) {
      check();
      await options.onOutput?.({ sideSwitch: output.sideSwitch });
      request.sideSwitch.onProgress?.({
        stage: "complete",
        completed: output.sideSwitch.candidates.length,
        total: output.sideSwitch.candidates.length,
        detail: `Side switches ready · ${output.sideSwitch.candidates.length} found`,
      });
    }
  }
  check();
  if (errors.length) throw new Error(errors.join(" "));
  return output;
}
