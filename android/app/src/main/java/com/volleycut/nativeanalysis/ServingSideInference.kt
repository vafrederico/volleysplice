package com.volleycut.nativeanalysis

import android.content.Context
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.ThreadFactory
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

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
        if (workerCount <= 1) {
            sessionFactory().use { session ->
                candidates.forEachIndexed { row, candidate ->
                    if (cancelled()) error("Analysis cancelled")
                    val values = extractCandidate(session, candidate, duration, sampled)
                    values.copyInto(raw, row * SERVING_SIDE_FEATURE_COLUMNS)
                    progress.onProgress(
                        "serving-side-features",
                        (row + 1).toDouble() / candidates.size,
                        "Measuring serving side · ${row + 1}/${candidates.size} rallies",
                    )
                }
            }
        } else {
            val nextRow = AtomicInteger(0)
            val completed = AtomicInteger(0)
            val progressLock = Any()
            val failure = AtomicReference<Throwable?>(null)
            val executor = Executors.newFixedThreadPool(
                workerCount,
                namedThreadFactory("VolleySplice-ServingSide"),
            )
            val futures = ArrayList<Future<*>>(workerCount)
            try {
                repeat(workerCount) {
                    futures += executor.submit {
                        try {
                            sessionFactory().use { session ->
                                while (failure.get() == null) {
                                    val row = nextRow.getAndIncrement()
                                    if (row >= candidates.size) break
                                    if (cancelled()) {
                                        failure.compareAndSet(
                                            null,
                                            IllegalStateException("Analysis cancelled"),
                                        )
                                        break
                                    }
                                    val values = extractCandidate(
                                        session, candidates[row], duration, sampled,
                                    )
                                    values.copyInto(raw, row * SERVING_SIDE_FEATURE_COLUMNS)
                                    synchronized(progressLock) {
                                        if (failure.get() == null) {
                                            val done = completed.incrementAndGet()
                                            progress.onProgress(
                                                "serving-side-features",
                                                done.toDouble() / candidates.size,
                                                "Measuring serving side · $done/${candidates.size} rallies",
                                            )
                                        }
                                    }
                                }
                            }
                        } catch (t: Throwable) {
                            failure.compareAndSet(null, t)
                        }
                    }
                }
                for (future in futures) {
                    try {
                        future.get()
                    } catch (e: ExecutionException) {
                        failure.compareAndSet(null, e.cause ?: e)
                    } catch (e: InterruptedException) {
                        Thread.currentThread().interrupt()
                        failure.compareAndSet(null, e)
                    }
                }
            } finally {
                executor.shutdownNow()
            }
            failure.get()?.let { throw it }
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

    private fun namedThreadFactory(prefix: String): ThreadFactory {
        val counter = AtomicInteger(1)
        return ThreadFactory { runnable ->
            Thread(runnable, "$prefix-${counter.getAndIncrement()}").apply { isDaemon = true }
        }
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
