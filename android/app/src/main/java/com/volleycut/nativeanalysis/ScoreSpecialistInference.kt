package com.volleycut.nativeanalysis

import android.content.Context
import android.net.Uri
import android.util.Log

/** Shares player detection between scoring tasks. Decode only the missing specialist inputs. */
internal object ScoreSpecialistInference {
    internal data class Profile(
        val servingRequestedFrames: Int,
        val sideSwitchRequestedFrames: Int,
        val sharedDecode: SpecialistFrameDecoder.Stats,
        val planningMilliseconds: Double,
        val servingEvaluationMilliseconds: Double,
        val sideSwitchEvaluationMilliseconds: Double,
        val totalMilliseconds: Double,
        val playerSamples: Int = 0,
        val switchPlayerSamples: Int = 0,
    ) {
        fun measurementProfile(): Map<String, Double> = linkedMapOf(
            "score/planning" to planningMilliseconds,
            "score/decode_setup" to sharedDecode.setupMilliseconds(),
            "score/requested_frame_conversion" to sharedDecode.conversionMilliseconds(),
            "score/shared_decode_wall" to sharedDecode.wallMilliseconds(),
            "score/serving_side_evaluation" to servingEvaluationMilliseconds,
            "score/side_switch_evaluation" to sideSwitchEvaluationMilliseconds,
        ).filterValues { it > 0.0 }

        fun measurementCounters(): Map<String, Long> = linkedMapOf(
            "serving_requested_frames" to servingRequestedFrames.toLong(),
            "side_switch_requested_frames" to sideSwitchRequestedFrames.toLong(),
            "score_player_samples" to playerSamples.toLong(),
            "side_switch_player_samples" to switchPlayerSamples.toLong(),
            "shared_requested_frames" to sharedDecode.requestedFrames().toLong(),
            "score_decoder_segments" to sharedDecode.segments().toLong(),
            "score_decoder_output_frames" to sharedDecode.decoderOutputFrames(),
            "score_converted_frames" to sharedDecode.convertedOutputFrames(),
        )
    }

    internal data class Result(
        val servingSide: ServingSideOutput,
        val sideSwitch: SideSwitchOutput?,
        val profile: Profile,
    )

    @JvmOverloads fun run(
        context: Context,
        uri: Uri,
        media: AnalysisTypes.MediaInfo,
        roi: AnalysisTypes.Roi,
        ranges: List<AnalysisTypes.Interval>,
        serveOutputs: AnalysisTypes.ProductionServeOutputs,
        stateOutputs: AnalysisTypes.ProductionStateOutputs,
        productionComponents: AnalysisTypes.ProductionComponents,
        progress: AnalysisTypes.ProgressListener,
        cancelled: () -> Boolean,
        includeSideSwitch: Boolean = true,
        modelId: String = FeatureSchema.MODEL_ID,
        pipeline: NeuralRallyPipeline? = null,
        rangeIds: List<String>? = null,
        sortedVideoPresentationUs: LongArray? = null,
        analysisWindow: AnalysisTypes.AnalysisWindow = AnalysisTypes.AnalysisWindow.full(media.durationSeconds()),
        sharedPlayers: PlayerVideo? = null,
        fallbackStates: Lazy<AnalysisTypes.ProductionStateOutputs>? = null,
    ): Result {
        val started = System.nanoTime()
        val duration = media.durationSeconds()
        val servingPlan = ServingSideInference.framePlan(ranges, duration, rangeIds)
        val switchInput = if (includeSideSwitch) {
            SideSwitchAnalysisInput(ranges, productionComponents, stateOutputs, rangeIds)
        } else null
        val jointEligible = servingPlan.candidates.isNotEmpty() && JointServingInference.supports(media, roi)
        val playerSwitch = switchInput != null && ranges.size >= 4 && PlayerSwitchInference.supports(media, roi)
        val usePlayers = jointEligible || playerSwitch
        var detected: PlayerVideo? = null
        var playerOutput: SideSwitchOutput? = null
        var playerEvaluationMs = 0.0
        var playerSamples = 0
        fun evaluatePlayers(video: PlayerVideo) {
            val people = video.people ?: return
            playerSamples = video.sampleCount
            detected = video
            if (!playerSwitch) return
            val start = System.nanoTime()
            playerOutput = PlayerSwitchInference.evaluate(people, checkNotNull(switchInput), cancelled)
            playerEvaluationMs = elapsedMilliseconds(start)
        }
        if (usePlayers && sharedPlayers != null) evaluatePlayers(sharedPlayers)
        progress.onProgress(
            "score-specialists",
            0.0,
            if (includeSideSwitch) "Loading serving-side and team-switch models"
            else "Loading serving-side model; automatic team switches are off",
        )
        fun decode(
            players: PlayerVideo?,
            serveTimes: DoubleArray,
            switchTimes: DoubleArray,
            listener: AnalysisTypes.ProgressListener = progress,
        ): SpecialistFrameDecoder.Samples {
            val decoder = SpecialistFrameDecoder(context, SpecialistFrameDecoder.MAX_SEQUENTIAL_GAP_SECONDS, players)
            return if (RallyModels.isNeural(modelId)) decoder.decodePrecedingServing(
                uri, media, roi, serveTimes, switchTimes, listener, cancelled, sortedVideoPresentationUs,
            ) else decoder.decode(uri, media, roi, serveTimes, switchTimes, listener, cancelled)
        }

        // Deferred score preparation or a legacy cache hit lacks the original decoded images.
        // Reuse the specialist decode and request the same timestamps as the fresh pass.
        val deferred = if (usePlayers && sharedPlayers == null) {
            try {
                PlayerVideo(context, media.rotation(), analysisWindow, cancelled, appearance = playerSwitch).use { players ->
                    val times = if (jointEligible) doubleArrayOf() else servingPlan.requestedTimes
                    val frames = decode(players, times, doubleArrayOf())
                    players.finish()
                    evaluatePlayers(players)
                    frames
                }
            } catch (failure: Exception) {
                if (cancelled()) throw failure
                Log.w(TAG, "Player sampling unavailable, retrying with legacy features", failure)
                null
            }
        } else null
        val legacyInput = switchInput?.takeIf { playerOutput == null }?.let {
            if (fallbackStates == null) it else it.copy(productionStateOutputs = fallbackStates.value)
        }
        val switchPlan = legacyInput?.let { SideSwitchInference.framePlan(context, it, duration) }
        val planningMilliseconds = (elapsedMilliseconds(started) - playerEvaluationMs -
            (deferred?.stats()?.wallMilliseconds() ?: 0.0)).coerceAtLeast(0.0)
        val jointStarted = System.nanoTime()
        val joint = detected?.takeIf { jointEligible && !it.people.isNullOrEmpty() }?.let { video ->
            try {
                JointServingInference.evaluate(
                    context, uri, analysisWindow, sortedVideoPresentationUs,
                    video, servingPlan, serveOutputs, progress, cancelled,
                )
            } catch (failure: Exception) {
                if (cancelled()) throw failure
                Log.w(TAG, "Joint serving unavailable, retrying with legacy features", failure)
                null
            } catch (failure: LinkageError) {
                Log.w(TAG, "Joint serving runtime unavailable", failure)
                null
            }
        }
        val jointMs = elapsedMilliseconds(jointStarted)
        // If only the switch specialist needs a fallback, its frame reads happen after serving.
        val switchProgress = if (joint != null && switchPlan != null) {
            AnalysisTypes.ProgressListener { phase, fraction, detail ->
                when (phase) {
                    "specialist-frames" -> progress.onProgress("side-switch-features", fraction * .5, detail)
                    "side-switch-features" -> progress.onProgress(phase, .5 + fraction * .5, detail)
                    else -> progress.onProgress(phase, fraction, detail)
                }
            }
        } else progress
        val sampled = if (deferred != null && legacyInput == null && (!jointEligible || joint != null)) {
            deferred
        } else {
            val times = if (joint == null) servingPlan.requestedTimes else doubleArrayOf()
            decode(null, times, switchPlan?.requestedTimes ?: doubleArrayOf(), switchProgress)
        }
        val servingStarted = System.nanoTime()
        val serving = joint?.first ?: run {
            val neuralProgress = if (RallyModels.isNeural(modelId)) NeuralServingProgress(progress) else null
            val specialist = ServingSideInference.evaluate(
                context, duration, servingPlan.candidates, serveOutputs, sampled.servingGray(),
                neuralProgress?.specialist ?: progress, cancelled,
            )
            if (neuralProgress != null) NeuralServingRuntime.run(
                context, uri, media, roi, modelId, specialist, pipeline, neuralProgress.neural, cancelled,
            ) else specialist
        }
        val servingEvaluationMilliseconds = jointMs + elapsedMilliseconds(servingStarted)
        val sideSwitchStarted = System.nanoTime()
        val switches = playerOutput?.also {
            progress.onProgress("side-switch", 1.0, "Player comparison complete · ${it.candidates.size} switches")
        } ?: if (legacyInput != null && switchPlan != null) {
            SideSwitchInference.evaluate(
                duration,
                legacyInput,
                switchPlan,
                sampled.sideSwitchBgr(),
                switchProgress,
                cancelled,
            )
        } else {
            progress.onProgress("side-switch", 1.0, "Automatic team-switch markers disabled")
            null
        }
        val sideSwitchEvaluationMilliseconds = playerEvaluationMs + elapsedMilliseconds(sideSwitchStarted)
        val result = Result(
            serving,
            switches,
            Profile(
                servingRequestedFrames = joint?.second ?: servingPlan.requestedTimes.size,
                sideSwitchRequestedFrames = switchPlan?.requestedTimes?.size
                    ?: if (playerSwitch && deferred != null) playerSamples else 0,
                playerSamples = playerSamples,
                switchPlayerSamples = if (playerSwitch) playerSamples else 0,
                sharedDecode = sampled.stats(),
                planningMilliseconds = planningMilliseconds,
                servingEvaluationMilliseconds = servingEvaluationMilliseconds,
                sideSwitchEvaluationMilliseconds = sideSwitchEvaluationMilliseconds,
                totalMilliseconds = elapsedMilliseconds(started),
            ),
        )
        Log.i(TAG, result.profile.toString())
        return result
    }

    private fun elapsedMilliseconds(started: Long): Double =
        (System.nanoTime() - started) / 1_000_000.0

    private const val TAG = "VolleySpliceScoreProfile"
}
