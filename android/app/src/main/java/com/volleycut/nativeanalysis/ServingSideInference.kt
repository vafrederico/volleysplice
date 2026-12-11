package com.volleycut.nativeanalysis

import android.content.Context

internal object ServingSideInference {
    internal data class FramePlan(
        val candidates: List<ServingSideModelRunner.CandidateInterval>,
        val requestedTimes: DoubleArray,
    )

    internal interface FeatureSession : AutoCloseable {
        fun extract(courtFrames: Array<ByteArray>, flightFrames: Array<ByteArray>): DoubleArray
    }

    private class NativeFeatureSession : FeatureSession {
        private val delegate = ServingSideFeatureExtractor.Session()

        override fun extract(
            courtFrames: Array<ByteArray>,
            flightFrames: Array<ByteArray>,
        ): DoubleArray = delegate.extract(courtFrames, flightFrames)

        override fun close() = delegate.close()
    }

    internal fun clampedTimestamp(anchor: Double, offset: Double, duration: Double): Double =
        (anchor + offset).coerceIn(0.0, (duration - 0.01).coerceAtLeast(0.0))

    internal fun requestedTimestamps(
        candidates: List<ServingSideModelRunner.CandidateInterval>,
        duration: Double,
    ): DoubleArray = candidates.flatMap { candidate ->
        (COURT_FLOW_OFFSETS_SECONDS.asList() + FLIGHT_OFFSETS_SECONDS.asList()).map { offset ->
            clampedTimestamp(candidate.start, offset, duration)
        }
    }.distinct().sorted().toDoubleArray()

    internal fun framePlan(
        ranges: List<AnalysisTypes.Interval>,
        duration: Double,
        rangeIds: List<String>? = null,
    ): FramePlan {
        require(rangeIds == null || rangeIds.size == ranges.size)
        val seeds = ranges.mapIndexed { index, range ->
            SeedRange(secondsToMs(range.start()), secondsToMs(range.end()), range.confidence(), range.agreement(), rangeIds?.get(index))
        }
        val candidates = ServingSideModelRunner.candidates(seeds)
        return FramePlan(candidates, requestedTimestamps(candidates, duration))
    }

    internal fun evaluate(
        context: Context,
        duration: Double,
        candidates: List<ServingSideModelRunner.CandidateInterval>,
        serveOutputs: AnalysisTypes.ProductionServeOutputs,
        sampled: Map<Double, ByteArray>,
        progress: AnalysisTypes.ProgressListener,
        cancelled: () -> Boolean,
    ): ServingSideOutput {
        if (candidates.isEmpty()) return emptyOutput()
        validateServeOutputs(serveOutputs)
        val runtime = context.assets.open(SERVING_SIDE_RUNTIME_ASSET).use(ServingSideRuntimeParser::read)
        return evaluateWithRuntime(
            runtime = runtime,
            duration = duration,
            candidates = candidates,
            serveOutputs = serveOutputs,
            sampled = sampled,
            progress = progress,
            cancelled = cancelled,
            sessionFactory = ::NativeFeatureSession,
        )
    }

    internal fun evaluateWithRuntime(
        runtime: ServingSideRuntime,
        duration: Double,
        candidates: List<ServingSideModelRunner.CandidateInterval>,
        serveOutputs: AnalysisTypes.ProductionServeOutputs,
        sampled: Map<Double, ByteArray>,
        progress: AnalysisTypes.ProgressListener,
        cancelled: () -> Boolean,
        sessionFactory: () -> FeatureSession,
        maxWorkers: Int = Runtime.getRuntime().availableProcessors(),
    ): ServingSideOutput {
        if (candidates.isEmpty()) return emptyOutput()
        validateServeOutputs(serveOutputs)
        if (cancelled()) error("Analysis cancelled")
        val raw = DoubleArray(candidates.size * SERVING_SIDE_FEATURE_COLUMNS)
        val workerCount = minOf(candidates.size, maxOf(1, maxWorkers))
        val executor = if (workerCount >= 2) {
            SpecialistParallel.newFixedPool(workerCount, "VolleySplice-ServingSide")
        } else null
        try {
            SpecialistParallel.forEachIndexed(
                count = candidates.size,
                workerCount = workerCount,
                executor = executor,
                cancelled = cancelled,
                sessionFactory = sessionFactory,
                onItemComplete = { done ->
                    progress.onProgress(
                        "serving-side-features",
                        done.toDouble() / candidates.size,
                        "Measuring serving side · $done/${candidates.size} rallies",
                    )
                },
            ) { session, row ->
                val values = extractCandidate(session, candidates[row], duration, sampled)
                values.copyInto(raw, row * SERVING_SIDE_FEATURE_COLUMNS)
            }
        } finally {
            executor?.shutdownNow()
        }
        val ranked = ServingSideModelRunner.tiedPercentileRanks(
            raw, candidates.size, SERVING_SIDE_FEATURE_COLUMNS,
        )
        val verdicts = candidates.mapIndexed { row, candidate ->
            ServingSideModelRunner.verdict(
                candidate,
                ranked.copyOfRange(
                    row * SERVING_SIDE_FEATURE_COLUMNS,
                    (row + 1) * SERVING_SIDE_FEATURE_COLUMNS,
                ),
                serveOutputs.allLabelsV2(),
                serveOutputs.previousProduction(),
                runtime,
            )
        }
        progress.onProgress("serving-side", 1.0, "Serving-side verdicts ready · ${verdicts.size} rallies")
        return ServingSideOutput(
            rows = candidates.size,
            rawFeatures = raw,
            candidates = verdicts,
        )
    }

    private fun extractCandidate(
        session: FeatureSession,
        candidate: ServingSideModelRunner.CandidateInterval,
        duration: Double,
        sampled: Map<Double, ByteArray>,
    ): DoubleArray {
        val courtFrames = Array(COURT_FLOW_OFFSETS_SECONDS.size) { i ->
            val time = clampedTimestamp(candidate.start, COURT_FLOW_OFFSETS_SECONDS[i], duration)
            sampled[time] ?: error("Missing serving-side frame at $time seconds")
        }
        val flightFrames = Array(FLIGHT_OFFSETS_SECONDS.size) { i ->
            val time = clampedTimestamp(candidate.start, FLIGHT_OFFSETS_SECONDS[i], duration)
            sampled[time] ?: error("Missing serving-side frame at $time seconds")
        }
        return session.extract(courtFrames, flightFrames)
    }

    private fun emptyOutput() = ServingSideOutput(
        rows = 0,
        rawFeatures = doubleArrayOf(),
        candidates = emptyList(),
    )

    private fun validateServeOutputs(outputs: AnalysisTypes.ProductionServeOutputs) {
        listOf(outputs.allLabelsV2(), outputs.previousProduction()).forEach { output ->
            require(output.times().isNotEmpty() && output.times().size == output.probabilities().size) {
                "Serving-side inference requires both production serve-head outputs"
            }
        }
    }
}
