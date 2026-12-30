import { saveTracking } from "./tracking-cache";
import manifest from "../../../../models/serving-side/joint-v1/manifest.json" with { type: "json" };
import { normalizeAnalysisWindow, type AnalysisWindow } from "./analysis-window";
import { JOINT_SERVING_COLUMNS, jointBallTicks, predictJointServing } from "./joint-serving-model";
import type { OpenedMedia } from "./media";
import { takeServingEmbeddings } from "./neural-serving-context";
import { PLAYER_SWITCH_COLUMNS, scorePlayerSwitches, type PlayerObservation } from "./player-switch-model";
import { verifiedAsset } from "./rally-model";
import type { ScoreSpecialistInferenceOutput, ScoreSpecialistInferenceRequest } from "./score-specialists";
import { candidateIntervals } from "./serving-side";
import { JOINT_SERVING_FEATURE_VERSION, JOINT_SERVING_MODEL_FINGERPRINT, JOINT_SERVING_MODEL_ID,
  SERVING_SIDE_ANCHOR_CONTRACT } from "./serving-side-cache";
import { gatedServingDecision } from "./serving-side-model";
import { PLAYER_SWITCH_MODEL_ID, PLAYER_SWITCH_MODEL_FINGERPRINT, PLAYER_SWITCH_FEATURE_VERSION,
  PLAYER_SWITCH_CANDIDATE_CONTRACT } from "./side-switch-model";
import { ballEvidence, playerEvidence, supportsPlayers, trackingRoot } from "./tracking-samples";
import type { NormalizedRoi, OnDeviceInterval, OnDeviceSideSwitchOutput } from "./types";

export function playerSwitchOutput(people: PlayerObservation[], ranges: OnDeviceInterval[],
  checkCancelled: () => void): OnDeviceSideSwitchOutput | undefined {
  const gaps = scorePlayerSwitches(people, ranges, checkCancelled);
  if (!gaps.length) return;
  const values = new Float64Array(gaps.length * PLAYER_SWITCH_COLUMNS);
  gaps.forEach((gap, i) => values.set(gap.features, i * PLAYER_SWITCH_COLUMNS));
  return {
    modelId: PLAYER_SWITCH_MODEL_ID,
    modelFingerprint: PLAYER_SWITCH_MODEL_FINGERPRINT,
    featureVersion: PLAYER_SWITCH_FEATURE_VERSION,
    candidateContract: PLAYER_SWITCH_CANDIDATE_CONTRACT,
    features: { rows: gaps.length, columns: PLAYER_SWITCH_COLUMNS, values },
    candidates: gaps.filter(gap => gap.selected).map(({ leftIndex, probability }) => {
      const left = ranges[leftIndex], right = ranges[leftIndex + 1];
      return { id: `switch:boundary:${left.id}:${right.id}`, timestamp: (left.end + right.start) / 2,
        probability, kind: "adjacent-rally-boundary", sourceRangeIds: [left.id, right.id] };
    }),
  };
}

/** A missing stage retries through its earlier model. Reviews and empty switch lists are complete outputs. */
export async function inferTracking(media: OpenedMedia, roi: NormalizedRoi,
  request: ScoreSpecialistInferenceRequest, bounds?: AnalysisWindow, signal?: AbortSignal, projectInstance?: string) {
  const output: ScoreSpecialistInferenceOutput = {};
  if (!supportsPlayers(media, roi)) return output;
  const window = normalizeAnalysisWindow(bounds, media.info.duration);
  const serving = media.info.rotation === 0 ? request.servingSide : undefined;
  const switches = request.sideSwitch;
  const intervals = serving ? candidateIntervals(serving.analysis) : [];
  const ranges = switches ? candidateIntervals(switches.analysis) : [];
  const appearance = ranges.length >= 4;
  if (!intervals.length && !appearance) return output;
  const analysis = serving?.analysis ?? switches!.analysis;
  const check = () => signal?.throwIfAborted();
  const evidence = await playerEvidence(media, analysis.intervals ?? analysis, window, appearance, (completed, total) =>
    (serving ?? switches)?.onProgress?.({ stage: "frames", completed, total, detail: "Locating players" }), signal);
  if (!evidence) return output;
  if (appearance) {
    try { output.sideSwitch = playerSwitchOutput(evidence.people, ranges, check); }
    catch (error) {
      check();
      console.warn("Player comparison unavailable, using the earlier switch model.", error);
    }
  }
  const remember = async (peaks = new Map<number, Float32Array>()) => {
    if (projectInstance && !signal?.aborted) {
      await saveTracking(projectInstance, window, evidence.people, peaks)
        .catch(error => console.warn("Could not retain tracking observations.", error));
    }
  };
  if (!serving || !intervals.length) { await remember(); return output; }
  const times = serving.analysis.times ?? serving.analysis.inferenceTimes;
  const heads = serving.analysis.productionServeOutputs;
  if (!times || !heads) { await remember(); return output; }
  let observations: Map<number, Float32Array> | undefined;
  try {
    const starts = intervals.map(r => r.start);
    const ticks = jointBallTicks(starts, window.start, window.end);
    const load = (asset: typeof manifest.files.primary) =>
      verifiedAsset(new URL(`joint-v1/${asset.name}`, trackingRoot()).href, asset, signal);
    const [primary, fallback] = await Promise.all([load(manifest.files.primary), load(manifest.files.fallback)]);
    const peaks = await ballEvidence(media, ticks, window, (completed, total) =>
      serving.onProgress?.({ stage: "frames", completed, total, detail: "Tracking the ball near serves" }), signal);
    observations = peaks;
    check();
    const prediction = predictJointServing({ ...evidence, ...window, starts, peaks, primary, fallback, checkCancelled: check });
    const candidates = intervals.map((interval, i) => gatedServingDecision(interval, times,
      heads.allLabelsV2, heads.previousProduction, prediction.near[i], prediction.accepted[i]));
    output.servingSide = {
      modelId: JOINT_SERVING_MODEL_ID, modelFingerprint: JOINT_SERVING_MODEL_FINGERPRINT,
      featureVersion: JOINT_SERVING_FEATURE_VERSION, anchorContract: SERVING_SIDE_ANCHOR_CONTRACT,
      features: { rows: starts.length, columns: JOINT_SERVING_COLUMNS, values: prediction.rawFeatures },
      candidates,
    };
    // Only the legacy fallback needs the rally image embeddings.
    takeServingEmbeddings(serving.analysis);
  } catch (error) {
    check();
    console.warn("Ball tracking unavailable, using the previous serving model.", error);
  }
  await remember(observations);
  return output;
}
