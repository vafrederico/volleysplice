import { runtimeAssetUrl } from "../runtime-assets.ts";
import type { AnalysisWindow } from "./analysis-window.ts";
import {
  ALL_LABELS_V2_MODEL_ID,
  PREVIOUS_PRODUCTION_MODEL_ID,
} from "./ensemble.ts";
import { contextualizeFeatures } from "./feature-math.ts";
import type { OnDeviceModelBundle } from "./model.ts";
import { loadOnDeviceModelBundle, runOnDeviceModel } from "./model.ts";
import type {
  BaseFeatureSequence,
  OnDeviceAnalysis,
  OnDeviceInterval,
} from "./types.ts";

// Serve and side-switch specialists still use both sets of component signals.
// Only the selected neural detector supplies the project's rally ranges.
type ScoreEvidence = Pick<OnDeviceAnalysis,
  "featurePath" | "times" | "featureNames" | "featureValues" | "serveProbabilities" |
  "deadStateProbabilities" | "productionComponents" | "productionServeOutputs" | "productionStateOutputs">;

export type ProductionRuntimeModels = {
  allLabels: OnDeviceModelBundle;
  previousProduction: OnDeviceModelBundle;
};

let runtimeModelsPromise: Promise<ProductionRuntimeModels> | null = null;

async function fetchJson(
  asset: Parameters<typeof runtimeAssetUrl>[0],
): Promise<unknown> {
  const response = await fetch(runtimeAssetUrl(asset));
  if (!response.ok) {
    throw new Error(`Could not load ${asset} (${response.status}).`);
  }
  return response.json();
}

export async function loadProductionRuntimeModels(): Promise<ProductionRuntimeModels> {
  runtimeModelsPromise ??= Promise.all([
    fetchJson("model-1ca43e38eefc.json"),
    fetchJson("model-9c92b8e9333f.json"),
  ])
    .then(([allLabels, previousProduction]) => ({
      allLabels: loadOnDeviceModelBundle(allLabels),
      previousProduction: loadOnDeviceModelBundle(previousProduction),
    }))
    .catch((cause) => {
      runtimeModelsPromise = null;
      throw cause;
    });
  return runtimeModelsPromise;
}

function validateFeatureSignature(
  names: readonly string[],
  models: ProductionRuntimeModels,
): void {
  for (const [modelId, featureNames] of [
    [ALL_LABELS_V2_MODEL_ID, models.allLabels.featureNames],
    [PREVIOUS_PRODUCTION_MODEL_ID, models.previousProduction.featureNames],
  ] as const) {
    if (
      names.length !== featureNames.length ||
      names.some((name, index) => name !== featureNames[index])
    ) {
      throw new Error(`Extracted feature signature does not match ${modelId}.`);
    }
  }
}

function taggedIntervals(
  prefix: string,
  source: readonly OnDeviceInterval[],
  analysisWindow: AnalysisWindow,
): OnDeviceInterval[] {
  return source
    .map((interval, index) => ({
      ...interval,
      id: `${prefix}${String(index + 1).padStart(3, "0")}`,
      start: Math.max(analysisWindow.start, interval.start),
      end: Math.min(analysisWindow.end, interval.end),
    }))
    .filter((interval) => interval.end > interval.start);
}

export async function scoreEvidenceFromFeatures(
  sequence: BaseFeatureSequence,
  analysisWindow: AnalysisWindow,
  contextual?: ReturnType<typeof contextualizeFeatures>,
): Promise<ScoreEvidence> {
  const models = await loadProductionRuntimeModels();
  return scoreEvidenceWithLoadedModels(
    sequence,
    analysisWindow,
    models,
    contextual,
  );
}

export function scoreEvidenceWithLoadedModels(
  sequence: BaseFeatureSequence,
  analysisWindow: AnalysisWindow,
  models: ProductionRuntimeModels,
  contextual = contextualizeFeatures(sequence.times, sequence.values, sequence.names),
): ScoreEvidence {
  validateFeatureSignature(contextual.names, models);
  const allLabelsInference = runOnDeviceModel(
    models.allLabels,
    sequence.times,
    contextual.values,
    analysisWindow.end,
  );
  const previousProductionInference = runOnDeviceModel(
    models.previousProduction,
    sequence.times,
    contextual.values,
    analysisWindow.end,
  );
  const allLabelsV2 = taggedIntervals(
    "AV2-",
    allLabelsInference.rallies,
    analysisWindow,
  );
  const previousProduction = taggedIntervals(
    "PP-",
    previousProductionInference.rallies,
    analysisWindow,
  );
  return {
    featurePath: "local-source",
    times: new Float64Array(sequence.times),
    featureNames: [...sequence.names],
    featureValues: new Float32Array(sequence.values),
    serveProbabilities: allLabelsInference.probabilities.serve,
    deadStateProbabilities: allLabelsInference.probabilities.deadState,
    productionComponents: { allLabelsV2, previousProduction },
    productionServeOutputs: {
      allLabelsV2: {
        probabilities: allLabelsInference.probabilities.serve,
        detections: allLabelsInference.serves.map((detection) => ({
          ...detection,
        })),
      },
      previousProduction: {
        probabilities: previousProductionInference.probabilities.serve,
        detections: previousProductionInference.serves.map((detection) => ({
          ...detection,
        })),
      },
    },
    productionStateOutputs: {
      allLabelsV2: {
        rallyProbabilities: allLabelsInference.probabilities.rally,
        deadStateProbabilities: allLabelsInference.probabilities.deadState,
      },
      previousProduction: {
        rallyProbabilities: previousProductionInference.probabilities.rally,
        deadStateProbabilities:
          previousProductionInference.probabilities.deadState,
      },
    },
  };
}
