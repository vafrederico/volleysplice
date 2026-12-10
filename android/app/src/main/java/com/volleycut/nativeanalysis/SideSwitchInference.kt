package com.volleycut.nativeanalysis

import android.content.Context
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.ThreadFactory
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

internal object SideSwitchInference {
    internal data class FramePlan(
        val runtime: SideSwitchRuntime,
        val candidates: List<SideSwitchCandidateProposal>,
        val requestedTimes: DoubleArray,
    )

    internal interface FeatureSession : AutoCloseable {
        fun horizontalLineCandidate(frame: ByteArray): DoubleArray?
        fun extract(
            beforeFrames: Array<ByteArray>,
            afterFrames: Array<ByteArray>,
            geometry: SideSwitchFeatureExtractor.CourtGeometry,
        ): DoubleArray
    }

    private class NativeFeatureSession : FeatureSession {
        private val delegate = SideSwitchFeatureExtractor.Session()

        override fun horizontalLineCandidate(frame: ByteArray): DoubleArray? =
            delegate.horizontalLineCandidate(frame)

        override fun extract(
            beforeFrames: Array<ByteArray>,
            afterFrames: Array<ByteArray>,
            geometry: SideSwitchFeatureExtractor.CourtGeometry,
        ): DoubleArray = delegate.extract(beforeFrames, afterFrames, geometry)

        override fun close() = delegate.close()
    }

    fun framePlan(
        context: Context,
        input: SideSwitchAnalysisInput,
        duration: Double,
    ): FramePlan {
        val runtime = SideSwitchRuntimeParser.load(context)
        val candidates = SideSwitchModelRunner.generateCandidates(input, runtime)
        return FramePlan(
            runtime,
            candidates,
            if (candidates.isEmpty()) doubleArrayOf()
            else SideSwitchModelRunner.requestedTimestamps(input, candidates, duration),
        )
    }

    fun evaluate(
        duration: Double,
        input: SideSwitchAnalysisInput,
        plan: FramePlan,
        sampled: Map<Double, ByteArray>,
        progress: AnalysisTypes.ProgressListener,
        cancelled: () -> Boolean,
    ): SideSwitchOutput = evaluateWithSessions(
        duration = duration,
        input = input,
        plan = plan,
        sampled = sampled,
        progress = progress,
        cancelled = cancelled,
        sessionFactory = ::NativeFeatureSession,
    )

    internal fun evaluateWithSessions(
        duration: Double,
        input: SideSwitchAnalysisInput,
        plan: FramePlan,
        sampled: Map<Double, ByteArray>,
        progress: AnalysisTypes.ProgressListener,
        cancelled: () -> Boolean,
        sessionFactory: () -> FeatureSession,
        maxWorkers: Int = Runtime.getRuntime().availableProcessors(),
    ): SideSwitchOutput {
        if (plan.candidates.isEmpty()) return SideSwitchModelRunner.emptyOutput()
        if (cancelled()) error("Analysis cancelled")
        fun frame(time: Double): ByteArray {
            val clamped = time.coerceIn(0.0, (duration - 0.01).coerceAtLeast(0.0))
            return sampled[clamped] ?: error("Missing team-switch frame at $clamped seconds")
        }
        val calibration = SideSwitchModelRunner.calibrationTimes(input.intervals)
            .map(::frame).toTypedArray()

        val workerLimit = maxOf(1, maxWorkers)
        val parallelCalibration = calibration.size >= 4 && workerLimit >= 2
        val parallelCandidates = plan.candidates.size >= 2 && workerLimit >= 2
        val poolSize = if (parallelCalibration || parallelCandidates) {
            minOf(
                workerLimit,
                maxOf(
                    if (parallelCalibration) calibration.size else 1,
                    if (parallelCandidates) plan.candidates.size else 1,
                ),
            )
        } else 1

        val executor: ExecutorService? = if (poolSize >= 2) {
            Executors.newFixedThreadPool(poolSize, namedThreadFactory("VolleySplice-SideSwitch"))
        } else null

        val features = DoubleArray(plan.candidates.size * SIDE_SWITCH_FEATURE_COLUMNS)
        try {
            val geometry = estimateCourtGeometry(
                calibration = calibration,
                executor = if (parallelCalibration) executor else null,
                workerCount = minOf(poolSize, calibration.size),
                cancelled = cancelled,
                sessionFactory = sessionFactory,
            )

            if (!parallelCandidates || executor == null) {
                sessionFactory().use { session ->
                    plan.candidates.forEachIndexed { row, candidate ->
                        if (cancelled()) error("Analysis cancelled")
                        extractCandidateRow(
                            session = session,
                            candidate = candidate,
                            input = input,
                            geometry = geometry,
                            frameLookup = ::frame,
                            features = features,
                            row = row,
                        )
                        progress.onProgress(
                            "side-switch-features",
                            (row + 1).toDouble() / plan.candidates.size,
                            "Comparing team sides · ${row + 1}/${plan.candidates.size} candidates",
                        )
                    }
                }
            } else {
                val workerCount = minOf(poolSize, plan.candidates.size)
                val nextRow = AtomicInteger(0)
                val completed = AtomicInteger(0)
                val progressLock = Any()
                val failure = AtomicReference<Throwable?>(null)
                val futures = ArrayList<Future<*>>(workerCount)
                repeat(workerCount) {
                    futures += executor.submit {
                        try {
                            sessionFactory().use { session ->
                                while (failure.get() == null) {
                                    val row = nextRow.getAndIncrement()
                                    if (row >= plan.candidates.size) break
                                    if (cancelled()) {
                                        failure.compareAndSet(
                                            null,
                                            IllegalStateException("Analysis cancelled"),
                                        )
                                        break
                                    }
                                    extractCandidateRow(
                                        session = session,
                                        candidate = plan.candidates[row],
                                        input = input,
                                        geometry = geometry,
                                        frameLookup = ::frame,
                                        features = features,
                                        row = row,
                                    )
                                    synchronized(progressLock) {
                                        if (failure.get() == null) {
                                            val done = completed.incrementAndGet()
                                            progress.onProgress(
                                                "side-switch-features",
                                                done.toDouble() / plan.candidates.size,
                                                "Comparing team sides · $done/${plan.candidates.size} candidates",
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
                awaitAll(futures, failure)
                failure.get()?.let { throw it }
            }
        } finally {
            executor?.shutdownNow()
        }

        val probabilities = SideSwitchModelRunner.predict(plan.runtime, features)
        val selected = SideSwitchModelRunner.decode(plan.runtime, plan.candidates, probabilities)
        val predictions = selected.map { index ->
            val candidate = plan.candidates[index]
            SideSwitchPrediction(
                id = candidate.id,
                timestamp = candidate.transitionTime,
                probability = probabilities[index],
                kind = candidate.kind,
                sourceRangeIds = candidate.sourceRangeIds,
            )
        }
        progress.onProgress(
            "side-switch",
            1.0,
            "Team-side switch markers ready · ${predictions.size} predicted",
        )
        return SideSwitchOutput(
            rows = plan.candidates.size,
            features = features,
            candidates = predictions,
        )
    }

    private fun estimateCourtGeometry(
        calibration: Array<ByteArray>,
        executor: ExecutorService?,
        workerCount: Int,
        cancelled: () -> Boolean,
        sessionFactory: () -> FeatureSession,
    ): SideSwitchFeatureExtractor.CourtGeometry {
        if (calibration.isEmpty()) {
            return SideSwitchFeatureExtractor.CourtGeometry(0.5, 0.0)
        }
        val perFrame = arrayOfNulls<DoubleArray>(calibration.size)
        if (executor == null || workerCount <= 1) {
            sessionFactory().use { session ->
                for (i in calibration.indices) {
                    if (cancelled()) error("Analysis cancelled")
                    perFrame[i] = session.horizontalLineCandidate(calibration[i])
                }
            }
        } else {
            val nextFrame = AtomicInteger(0)
            val failure = AtomicReference<Throwable?>(null)
            val futures = ArrayList<Future<*>>(workerCount)
            repeat(workerCount) {
                futures += executor.submit {
                    try {
                        sessionFactory().use { session ->
                            while (failure.get() == null) {
                                val index = nextFrame.getAndIncrement()
                                if (index >= calibration.size) break
                                if (cancelled()) {
                                    failure.compareAndSet(
                                        null,
                                        IllegalStateException("Analysis cancelled"),
                                    )
                                    break
                                }
                                perFrame[index] = session.horizontalLineCandidate(calibration[index])
                            }
                        }
                    } catch (t: Throwable) {
                        failure.compareAndSet(null, t)
                    }
                }
            }
            awaitAll(futures, failure)
            failure.get()?.let { throw it }
        }
        return SideSwitchFeatureExtractor.aggregateCourtGeometry(perFrame, calibration.size)
    }

    private fun extractCandidateRow(
        session: FeatureSession,
        candidate: SideSwitchCandidateProposal,
        input: SideSwitchAnalysisInput,
        geometry: SideSwitchFeatureExtractor.CourtGeometry,
        frameLookup: (Double) -> ByteArray,
        features: DoubleArray,
        row: Int,
    ) {
        val times = SideSwitchModelRunner.candidateSampleTimes(candidate)
        val before = Array(7) { frameLookup(times[it]) }
        val after = Array(7) { frameLookup(times[it + 7]) }
        val visual = session.extract(before, after, geometry)
        val state = SideSwitchModelRunner.stateFeatures(candidate, input)
        val offset = row * SIDE_SWITCH_FEATURE_COLUMNS
        visual.copyInto(features, offset)
        state.copyInto(features, offset + visual.size)
        features[offset + visual.size + state.size] =
            if (candidate.kind == SideSwitchCandidateKind.INTERNAL_DEAD_STATE_PEAK) 1.0 else 0.0
        features[offset + visual.size + state.size + 1] = candidate.generatorScore
    }

    private fun awaitAll(futures: List<Future<*>>, failure: AtomicReference<Throwable?>) {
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
    }

    private fun namedThreadFactory(prefix: String): ThreadFactory {
        val counter = AtomicInteger(1)
        return ThreadFactory { runnable ->
            Thread(runnable, "$prefix-${counter.getAndIncrement()}").apply { isDaemon = true }
        }
    }
}
