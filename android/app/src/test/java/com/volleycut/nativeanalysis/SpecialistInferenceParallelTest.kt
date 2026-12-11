package com.volleycut.nativeanalysis

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.nio.file.Path
import java.util.Random
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Pure-JVM tests for ServingSideModels.tiedPercentileRanks parity and parallel orchestration,
 * strictly monotonic progress reporting, session cleanup, cancellation, and error propagation
 * in ServingSideInference and SideSwitchInference.
 */
class SpecialistInferenceParallelTest {
    @Test
    fun tiedPercentileRanksMatchesBoxedReferenceSortExactly() {
        val rng = Random(20261210L)
        for ((rows, cols) in listOf(0 to 5, 1 to 5, 2 to 10, 5 to 0, 17 to 12, 65 to 237)) {
            val values = DoubleArray(rows * cols) { index ->
                val col = index % maxOf(1, cols)
                when (col % 5) {
                    0 -> 0.0
                    1 -> (rng.nextInt(4) - 2).toDouble()
                    2 -> if (rng.nextBoolean()) -0.0 else 0.0
                    3 -> (rng.nextDouble() - 0.5) * 100.0
                    else -> (index / maxOf(1, cols)).toDouble() * -0.25
                }
            }
            val expected = referenceTiedPercentileRanks(values, rows, cols)
            val actual = ServingSideModelRunner.tiedPercentileRanks(values, rows, cols)
            assertArrayEquals("Mismatch for rows=$rows cols=$cols", expected, actual, 0.0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ServingSideModelRunner.tiedPercentileRanks(doubleArrayOf(1.0, Double.NaN), 2, 1)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ServingSideModelRunner.tiedPercentileRanks(doubleArrayOf(1.0, Double.POSITIVE_INFINITY), 2, 1)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ServingSideModelRunner.tiedPercentileRanks(doubleArrayOf(Double.NEGATIVE_INFINITY, 1.0), 2, 1)
        }
    }

    @Test
    fun servingSideParallelEvaluationMatchesSerialAndEnforcesStrictMonotonicProgress() {
        val runtime = servingSideRuntime()
        val duration = 120.0
        val count = 24
        val candidates = (0 until count).map { i ->
            val start = 3.0 + i * 4.0
            ServingSideModelRunner.CandidateInterval("R${i + 1}", start, start + 2.5, ProductionEnsemble.BOTH_MODELS)
        }
        val requested = ServingSideInference.requestedTimestamps(candidates, duration)
        val sampled = requested.associateWith { time ->
            ByteArray(8) { byteIndex -> ((time * 100).toInt() + byteIndex).toByte() }
        }
        val serveOutputs = dummyServeOutputs(duration)

        fun deterministicSession(
            opened: AtomicInteger,
            closed: AtomicInteger,
            invertedDelay: Boolean,
        ): ServingSideInference.FeatureSession {
            opened.incrementAndGet()
            return object : ServingSideInference.FeatureSession {
                override fun extract(
                    courtFrames: Array<ByteArray>,
                    flightFrames: Array<ByteArray>,
                ): DoubleArray {
                    val key = (courtFrames[0][0].toInt() and 0xff)
                    if (invertedDelay) {
                        // Invert completion order across worker threads to stress progress monotonicity.
                        Thread.sleep(((255 - key) % 8).toLong())
                    }
                    return DoubleArray(SERVING_SIDE_FEATURE_COLUMNS) { col ->
                        val c = courtFrames[col % courtFrames.size][col % 8].toInt() and 0xff
                        val f = flightFrames[col % flightFrames.size][col % 8].toInt() and 0xff
                        (c * 31 + f + col) / 1000.0
                    }
                }

                override fun close() {
                    closed.incrementAndGet()
                }
            }
        }

        val serialOpened = AtomicInteger(0)
        val serialClosed = AtomicInteger(0)
        val serialOutput = ServingSideInference.evaluateWithRuntime(
            runtime = runtime,
            duration = duration,
            candidates = candidates,
            serveOutputs = serveOutputs,
            sampled = sampled,
            progress = AnalysisTypes.ProgressListener { _, _, _ -> },
            cancelled = { false },
            sessionFactory = { deterministicSession(serialOpened, serialClosed, false) },
            maxWorkers = 1,
        )
        assertEquals(1, serialOpened.get())
        assertEquals(1, serialClosed.get())

        val parallelOpened = AtomicInteger(0)
        val parallelClosed = AtomicInteger(0)
        val inCallback = AtomicBoolean(false)
        val events = mutableListOf<Pair<String, Double>>()
        val parallelOutput = ServingSideInference.evaluateWithRuntime(
            runtime = runtime,
            duration = duration,
            candidates = candidates,
            serveOutputs = serveOutputs,
            sampled = sampled,
            progress = AnalysisTypes.ProgressListener { stage, fraction, _ ->
                assertFalse("ProgressListener invoked concurrently!", inCallback.getAndSet(true))
                try {
                    events += stage to fraction
                } finally {
                    inCallback.set(false)
                }
            },
            cancelled = { false },
            sessionFactory = { deterministicSession(parallelOpened, parallelClosed, true) },
            maxWorkers = 4,
        )

        assertTrue("Expected <= 4 sessions, got ${parallelOpened.get()}", parallelOpened.get() in 1..4)
        assertEquals("All opened sessions must be closed", parallelOpened.get(), parallelClosed.get())
        assertArrayEquals(serialOutput.rawFeatures, parallelOutput.rawFeatures, 0.0)
        assertEquals(serialOutput.candidates, parallelOutput.candidates)

        val featureEvents = events.filter { it.first == "serving-side-features" }
        assertEquals(count, featureEvents.size)
        for (i in featureEvents.indices) {
            assertEquals((i + 1).toDouble() / count, featureEvents[i].second, 1e-12)
        }
        assertEquals(1.0, featureEvents.last().second, 0.0)
        assertEquals("serving-side" to 1.0, events.last())
    }

    @Test
    fun servingSideParallelEvaluationPropagatesCancellationAndErrorsAndClosesSessions() {
        val runtime = servingSideRuntime()
        val duration = 80.0
        val candidates = (0 until 16).map { i ->
            val start = 3.0 + i * 4.0
            ServingSideModelRunner.CandidateInterval("R${i + 1}", start, start + 2.0, ProductionEnsemble.BOTH_MODELS)
        }
        val requested = ServingSideInference.requestedTimestamps(candidates, duration)
        val sampled = requested.associateWith { byteArrayOf(1, 2, 3, 4) }
        val serveOutputs = dummyServeOutputs(duration)

        // Cancellation mid-flight
        val cancelOpened = AtomicInteger(0)
        val cancelClosed = AtomicInteger(0)
        val cancelFlag = AtomicBoolean(false)
        val seenFractions = mutableListOf<Double>()
        val cancelError = assertThrows(IllegalStateException::class.java) {
            ServingSideInference.evaluateWithRuntime(
                runtime = runtime,
                duration = duration,
                candidates = candidates,
                serveOutputs = serveOutputs,
                sampled = sampled,
                progress = AnalysisTypes.ProgressListener { stage, fraction, _ ->
                    if (stage == "serving-side-features") {
                        seenFractions += fraction
                        if (seenFractions.size >= 3) cancelFlag.set(true)
                    }
                },
                cancelled = { cancelFlag.get() },
                sessionFactory = {
                    cancelOpened.incrementAndGet()
                    object : ServingSideInference.FeatureSession {
                        override fun extract(
                            courtFrames: Array<ByteArray>,
                            flightFrames: Array<ByteArray>,
                        ): DoubleArray {
                            Thread.sleep(5)
                            return DoubleArray(SERVING_SIDE_FEATURE_COLUMNS) { 0.5 }
                        }

                        override fun close() {
                            cancelClosed.incrementAndGet()
                        }
                    }
                },
                maxWorkers = 4,
            )
        }
        assertEquals("Analysis cancelled", cancelError.message)
        assertEquals(cancelOpened.get(), cancelClosed.get())
        assertTrue(seenFractions.zipWithNext().all { (a, b) -> b >= a })

        // Worker exception propagation
        val errOpened = AtomicInteger(0)
        val errClosed = AtomicInteger(0)
        val callCounter = AtomicInteger(0)
        val workerError = assertThrows(IllegalStateException::class.java) {
            ServingSideInference.evaluateWithRuntime(
                runtime = runtime,
                duration = duration,
                candidates = candidates,
                serveOutputs = serveOutputs,
                sampled = sampled,
                progress = AnalysisTypes.ProgressListener { _, _, _ -> },
                cancelled = { false },
                sessionFactory = {
                    errOpened.incrementAndGet()
                    object : ServingSideInference.FeatureSession {
                        override fun extract(
                            courtFrames: Array<ByteArray>,
                            flightFrames: Array<ByteArray>,
                        ): DoubleArray {
                            if (callCounter.incrementAndGet() == 4) {
                                error("Synthetic extractor failure")
                            }
                            return DoubleArray(SERVING_SIDE_FEATURE_COLUMNS) { 0.5 }
                        }

                        override fun close() {
                            errClosed.incrementAndGet()
                        }
                    }
                },
                maxWorkers = 4,
            )
        }
        assertEquals("Synthetic extractor failure", workerError.message)
        assertEquals(errOpened.get(), errClosed.get())
    }

    @Test
    fun sideSwitchParallelEvaluationMatchesSerialAndEnforcesStrictMonotonicProgress() {
        val runtime = sideSwitchRuntime()
        val duration = 180.0
        val ranges = (0 until 12).map { i ->
            val start = 2.0 + i * 14.0
            AnalysisTypes.Interval(start, start + 8.0, .9f, ProductionEnsemble.BOTH_MODELS)
        }
        val times = DoubleArray(181) { it.toDouble() }
        val state = AnalysisTypes.ProductionStateOutput(
            FeatureSchema.ALL_LABELS_V2_MODEL_ID, times, FloatArray(times.size) { .7f }, FloatArray(times.size) { .2f },
        )
        val prevState = AnalysisTypes.ProductionStateOutput(
            FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID, times, FloatArray(times.size) { .65f }, FloatArray(times.size) { .25f },
        )
        val input = SideSwitchAnalysisInput(
            ranges,
            AnalysisTypes.ProductionComponents(ranges, ranges),
            AnalysisTypes.ProductionStateOutputs(state, prevState),
        )
        val candidates = SideSwitchModelRunner.generateCandidates(input, runtime)
        assertTrue("Need >= 10 candidates for parallel test", candidates.size >= 10)
        val requested = SideSwitchModelRunner.requestedTimestamps(input, candidates, duration)
        val plan = SideSwitchInference.FramePlan(runtime, candidates, requested)
        val sampled = requested.associateWith { time ->
            val tag = (time * 100).toInt()
            byteArrayOf((tag and 0xff).toByte(), ((tag shr 8) and 0xff).toByte(), 17, 42)
        }

        fun deterministicSession(
            opened: AtomicInteger,
            closed: AtomicInteger,
            invertedDelay: Boolean,
        ): SideSwitchInference.FeatureSession {
            opened.incrementAndGet()
            return object : SideSwitchInference.FeatureSession {
                override fun horizontalLineCandidate(frame: ByteArray): DoubleArray? {
                    val tag = (frame[0].toInt() and 0xff) or ((frame[1].toInt() and 0xff) shl 8)
                    if (invertedDelay) Thread.sleep(((tag * 7) % 5).toLong())
                    if (tag % 5 == 0) return null
                    val pos = 0.44 + (tag % 11) * 0.008
                    val score = 0.6 + (tag % 7) * 0.05
                    return doubleArrayOf(pos, score)
                }

                override fun extract(
                    beforeFrames: Array<ByteArray>,
                    afterFrames: Array<ByteArray>,
                    geometry: SideSwitchFeatureExtractor.CourtGeometry,
                ): DoubleArray {
                    val bTag = beforeFrames[0][0].toInt() and 0xff
                    val aTag = afterFrames[0][0].toInt() and 0xff
                    if (invertedDelay) Thread.sleep(((255 - bTag) % 7).toLong())
                    return DoubleArray(22) { col ->
                        (bTag * 13 + aTag * 7 + col) / 1000.0 + geometry.netYRatio() * 0.1
                    }
                }

                override fun close() {
                    closed.incrementAndGet()
                }
            }
        }

        val serialOpened = AtomicInteger(0)
        val serialClosed = AtomicInteger(0)
        val serialOutput = SideSwitchInference.evaluateWithSessions(
            duration = duration,
            input = input,
            plan = plan,
            sampled = sampled,
            progress = AnalysisTypes.ProgressListener { _, _, _ -> },
            cancelled = { false },
            sessionFactory = { deterministicSession(serialOpened, serialClosed, false) },
            maxWorkers = 1,
        )
        assertEquals(serialOpened.get(), serialClosed.get())

        val parallelOpened = AtomicInteger(0)
        val parallelClosed = AtomicInteger(0)
        val inCallback = AtomicBoolean(false)
        val events = mutableListOf<Pair<String, Double>>()
        val parallelOutput = SideSwitchInference.evaluateWithSessions(
            duration = duration,
            input = input,
            plan = plan,
            sampled = sampled,
            progress = AnalysisTypes.ProgressListener { stage, fraction, _ ->
                assertFalse("ProgressListener invoked concurrently!", inCallback.getAndSet(true))
                try {
                    events += stage to fraction
                } finally {
                    inCallback.set(false)
                }
            },
            cancelled = { false },
            sessionFactory = { deterministicSession(parallelOpened, parallelClosed, true) },
            maxWorkers = 4,
        )

        assertEquals("All opened sessions must be closed", parallelOpened.get(), parallelClosed.get())
        assertArrayEquals(serialOutput.features, parallelOutput.features, 0.0)
        assertEquals(serialOutput.candidates, parallelOutput.candidates)

        val featureEvents = events.filter { it.first == "side-switch-features" }
        assertEquals(candidates.size, featureEvents.size)
        for (i in featureEvents.indices) {
            assertEquals((i + 1).toDouble() / candidates.size, featureEvents[i].second, 1e-12)
        }
        assertEquals(1.0, featureEvents.last().second, 0.0)
        assertEquals("side-switch" to 1.0, events.last())
    }

    @Test
    fun sideSwitchParallelEvaluationPropagatesCancellationAndErrorsAndClosesSessions() {
        val runtime = sideSwitchRuntime()
        val duration = 120.0
        val ranges = (0 until 8).map { i ->
            val start = 2.0 + i * 14.0
            AnalysisTypes.Interval(start, start + 8.0, .9f, ProductionEnsemble.BOTH_MODELS)
        }
        val times = DoubleArray(121) { it.toDouble() }
        val state = AnalysisTypes.ProductionStateOutput(
            FeatureSchema.ALL_LABELS_V2_MODEL_ID, times, FloatArray(times.size) { .7f }, FloatArray(times.size) { .2f },
        )
        val prevState = AnalysisTypes.ProductionStateOutput(
            FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID, times, FloatArray(times.size) { .7f }, FloatArray(times.size) { .2f },
        )
        val input = SideSwitchAnalysisInput(
            ranges,
            AnalysisTypes.ProductionComponents(ranges, ranges),
            AnalysisTypes.ProductionStateOutputs(state, prevState),
        )
        val candidates = SideSwitchModelRunner.generateCandidates(input, runtime)
        val requested = SideSwitchModelRunner.requestedTimestamps(input, candidates, duration)
        val plan = SideSwitchInference.FramePlan(runtime, candidates, requested)
        val sampled = requested.associateWith { byteArrayOf(1, 2, 3, 4) }

        // Cancel during calibration
        val calCancel = AtomicBoolean(false)
        val calCount = AtomicInteger(0)
        val calOpened = AtomicInteger(0)
        val calClosed = AtomicInteger(0)
        val calErr = assertThrows(IllegalStateException::class.java) {
            SideSwitchInference.evaluateWithSessions(
                duration = duration,
                input = input,
                plan = plan,
                sampled = sampled,
                progress = AnalysisTypes.ProgressListener { _, _, _ -> },
                cancelled = { calCancel.get() },
                sessionFactory = {
                    calOpened.incrementAndGet()
                    object : SideSwitchInference.FeatureSession {
                        override fun horizontalLineCandidate(frame: ByteArray): DoubleArray? {
                            if (calCount.incrementAndGet() >= 5) calCancel.set(true)
                            Thread.sleep(3)
                            return doubleArrayOf(0.5, 0.8)
                        }

                        override fun extract(
                            beforeFrames: Array<ByteArray>,
                            afterFrames: Array<ByteArray>,
                            geometry: SideSwitchFeatureExtractor.CourtGeometry,
                        ): DoubleArray = DoubleArray(22)

                        override fun close() {
                            calClosed.incrementAndGet()
                        }
                    }
                },
                maxWorkers = 4,
            )
        }
        assertEquals("Analysis cancelled", calErr.message)
        assertEquals(calOpened.get(), calClosed.get())

        // Exception during candidate extraction
        val exOpened = AtomicInteger(0)
        val exClosed = AtomicInteger(0)
        val exCalls = AtomicInteger(0)
        val workerErr = assertThrows(IllegalStateException::class.java) {
            SideSwitchInference.evaluateWithSessions(
                duration = duration,
                input = input,
                plan = plan,
                sampled = sampled,
                progress = AnalysisTypes.ProgressListener { _, _, _ -> },
                cancelled = { false },
                sessionFactory = {
                    exOpened.incrementAndGet()
                    object : SideSwitchInference.FeatureSession {
                        override fun horizontalLineCandidate(frame: ByteArray): DoubleArray =
                            doubleArrayOf(0.5, 0.8)

                        override fun extract(
                            beforeFrames: Array<ByteArray>,
                            afterFrames: Array<ByteArray>,
                            geometry: SideSwitchFeatureExtractor.CourtGeometry,
                        ): DoubleArray {
                            if (exCalls.incrementAndGet() == 3) error("Synthetic switch failure")
                            return DoubleArray(22)
                        }

                        override fun close() {
                            exClosed.incrementAndGet()
                        }
                    }
                },
                maxWorkers = 4,
            )
        }
        assertEquals("Synthetic switch failure", workerErr.message)
        assertEquals(exOpened.get(), exClosed.get())
    }

    private fun referenceTiedPercentileRanks(
        values: DoubleArray,
        rows: Int,
        columns: Int,
    ): DoubleArray {
        if (rows == 0) return DoubleArray(0)
        if (rows == 1) return DoubleArray(columns) { 0.5 }
        val result = DoubleArray(values.size)
        repeat(columns) { column ->
            val order = (0 until rows).sortedWith(compareBy<Int> { values[it * columns + column] }.thenBy { it })
            var start = 0
            while (start < rows) {
                val value = values[order[start] * columns + column]
                require(value.isFinite())
                var end = start + 1
                while (end < rows && values[order[end] * columns + column] == value) end++
                val rank = ((start + end - 1) / 2.0) / (rows - 1)
                for (position in start until end) result[order[position] * columns + column] = rank
                start = end
            }
        }
        return result
    }

    private fun dummyServeOutputs(duration: Double): AnalysisTypes.ProductionServeOutputs {
        val times = DoubleArray(duration.toInt() + 1) { it.toDouble() }
        val probs = FloatArray(times.size) { if (it % 4 == 3) .92f else .15f }
        return AnalysisTypes.ProductionServeOutputs(
            AnalysisTypes.ProductionServeOutput(FeatureSchema.ALL_LABELS_V2_MODEL_ID, times, probs, emptyList()),
            AnalysisTypes.ProductionServeOutput(FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID, times, probs, emptyList()),
        )
    }

    private fun servingSideRuntime(): ServingSideRuntime =
        ServingSideRuntimeParser.parse(JSONObject(Files.readString(assetPath(SERVING_SIDE_RUNTIME_ASSET))))

    private fun sideSwitchRuntime(): SideSwitchRuntime =
        SideSwitchRuntimeParser.parse(JSONObject(Files.readString(assetPath(SIDE_SWITCH_RUNTIME_ASSET))))

    private fun assetPath(name: String): Path {
        var current: Path? = Path.of(System.getProperty("user.dir")).toAbsolutePath()
        while (current != null) {
            val candidate = current.resolve("android/app/src/main/assets/$name")
            if (Files.exists(candidate)) return candidate
            current = current.parent
        }
        error("Could not locate asset $name")
    }
}
