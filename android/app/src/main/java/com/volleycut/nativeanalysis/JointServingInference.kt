package com.volleycut.nativeanalysis

import android.content.Context
import android.net.Uri

/** A valid review is final. Only lack of support or an unavailable model invokes the old path. */
internal object JointServingInference {
    fun supports(media: AnalysisTypes.MediaInfo, roi: AnalysisTypes.Roi): Boolean =
        media.rotation() == 0 && PlayerSwitchInference.supports(media, roi)

    fun evaluate(
        context: Context,
        uri: Uri,
        window: AnalysisTypes.AnalysisWindow,
        presentationUs: LongArray?,
        players: PlayerVideo,
        plan: ServingSideInference.FramePlan,
        heads: AnalysisTypes.ProductionServeOutputs,
        progress: AnalysisTypes.ProgressListener,
        cancelled: () -> Boolean,
    ): Pair<ServingSideOutput, Int> {
        val people = checkNotNull(players.people)
        check(people.isNotEmpty() && players.sampleCount > 0)
        val starts = plan.candidates.map { it.start }.toDoubleArray()
        val ticks = ServingBallVideo.ticks(starts, window)
        val peaks = ServingBallVideo.detect(
            context, uri, ticks, window, presentationUs?.takeIf { it.isNotEmpty() }, cancelled, progress,
        )
        val prediction = JointServingModel.predict(
            context, people, players.sampleCount, players.gridStart, starts, peaks, window.start(), window.end(), cancelled,
        )
        val output = verdicts(plan, heads, prediction)
        progress.onProgress("serving-side", 1.0, "Serving-side verdicts ready · ${output.rows} rallies")
        return output to ticks.size
    }

    fun verdicts(
        plan: ServingSideInference.FramePlan,
        heads: AnalysisTypes.ProductionServeOutputs,
        prediction: JointServingModel.Prediction,
    ): ServingSideOutput {
        val candidates = plan.candidates.mapIndexed { i, candidate ->
            val probability = prediction.near[i]
            val gated = ServingSideModelRunner.gated(
                candidate, heads.allLabelsV2(), heads.previousProduction(), probability,
            )
            val side = if (probability >= 0.5) ServingSide.NEAR else ServingSide.FAR
            NeuralServingContract.apply(gated, NeuralServingContract.Decision(probability, side, prediction.accepted[i]))
        }
        return ServingSideOutput(
            modelId = JOINT_SERVING_MODEL_ID,
            modelFingerprint = JOINT_SERVING_MODEL_FINGERPRINT,
            featureVersion = JOINT_SERVING_FEATURE_VERSION,
            columns = JOINT_SERVING_FEATURE_COLUMNS,
            rows = candidates.size,
            rawFeatures = prediction.rawFeatures,
            candidates = candidates,
        ).also { check(it.hasValidContract()) }
    }
}
