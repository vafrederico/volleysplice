package com.volleycut.nativeanalysis

import android.content.Context
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max

/** Two calibrated player-and-ball heads. Ranks always use every start in the recording. */
internal object JointServingModel {
    const val ASSET_DIR = "serving-models/joint-v1"
    const val PRIMARY_CUTOFF = 0.8525897879388634
    const val FALLBACK_CUTOFF = 0.8713402639200895
    const val RAW_COLUMNS = JointFormation.WIDTH + 2 * JointTrajectory.WIDTH
    private const val MODEL_COLUMNS = 2 * (JointFormation.WIDTH + JointTrajectory.WIDTH)

    /** One raw row contains formation, primary trajectory and shifted trajectory, in that order. */
    class Prediction(val rawFeatures: DoubleArray, val near: DoubleArray, val accepted: BooleanArray)

    fun predict(
        context: Context,
        people: List<PlayerSwitch.Person>,
        sampleCount: Int,
        gridStart: Double,
        starts: DoubleArray,
        peaks: Map<Int, FloatArray>,
        start: Double,
        end: Double,
        cancelled: () -> Boolean,
    ): Prediction {
        if (cancelled()) error("Analysis cancelled")
        if (starts.isEmpty()) return Prediction(doubleArrayOf(), doubleArrayOf(), booleanArrayOf())
        val raw = DoubleArray(RAW_COLUMNS * starts.size)
        val formation = JointFormation.rows(people, starts, sampleCount, gridStart, start, end, cancelled)
        for (i in starts.indices) {
            if (cancelled()) error("Analysis cancelled")
            val base = i * RAW_COLUMNS
            val ball = base + JointFormation.WIDTH
            formation[i].copyInto(raw, base)
            JointTrajectory.PRIMARY.row(starts[i], peaks, start, end).copyInto(raw, ball)
            JointTrajectory.FALLBACK.row(starts[i], peaks, start, end).copyInto(raw, ball + JointTrajectory.WIDTH)
        }
        fun read(name: String) = context.assets.open("$ASSET_DIR/$name").use { it.readBytes() }
        return score(raw, read("primary.bin"), read("shift-primary-late.bin"), cancelled)
    }

    private class Head(bytes: ByteArray) {
        private val intercept: Double
        private val mean = DoubleArray(MODEL_COLUMNS)
        private val scale = DoubleArray(MODEL_COLUMNS)
        private val weights = DoubleArray(MODEL_COLUMNS)

        init {
            require(bytes.size == (1 + 3 * MODEL_COLUMNS) * Double.SIZE_BYTES)
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN).asDoubleBuffer()
            intercept = buffer.get()
            buffer.get(mean)
            buffer.get(scale)
            buffer.get(weights)
            require(intercept.isFinite() && mean.all { it.isFinite() } && weights.all { it.isFinite() })
            require(scale.all { it.isFinite() && it > 0 })
        }

        private fun term(column: Int, value: Double): Double =
            ((value - mean[column]) / scale[column]).coerceIn(-4.0, 4.0) * weights[column]

        fun predict(raw: DoubleArray, ballOffset: Int, cancelled: () -> Boolean): DoubleArray {
            val sums = DoubleArray(raw.size / RAW_COLUMNS) { intercept }
            val sorted = DoubleArray(sums.size)
            fun addBlock(rawOffset: Int, modelOffset: Int, width: Int) {
                for (k in 0 until width) {
                    if (cancelled()) error("Analysis cancelled")
                    val column = modelOffset + k
                    val first = rawOffset + k
                    for (i in sorted.indices) sorted[i] = raw[i * RAW_COLUMNS + first]
                    sorted.sort()
                    for (i in sums.indices) {
                        val value = raw[i * RAW_COLUMNS + first]
                        sums[i] += term(column, value) + term(column + width, midrank(sorted, value))
                    }
                }
            }
            addBlock(0, 0, JointFormation.WIDTH)
            addBlock(ballOffset, 2 * JointFormation.WIDTH, JointTrajectory.WIDTH)
            for (i in sums.indices) sums[i] = 1.0 / (1.0 + exp(-sums[i]))
            return sums
        }
    }

    /** Unlike the legacy specialist this uses (one-based midrank - 0.5) / N - 0.5. */
    internal fun midrank(sorted: DoubleArray, value: Double): Double {
        var low = 0
        var high = sorted.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (sorted[mid] < value) low = mid + 1 else high = mid
        }
        val first = low
        high = sorted.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (sorted[mid] <= value) low = mid + 1 else high = mid
        }
        return (first + low) * .5 / sorted.size - .5
    }

    internal fun score(
        raw: DoubleArray,
        primaryBytes: ByteArray,
        fallbackBytes: ByteArray,
        cancelled: () -> Boolean = { false },
    ): Prediction {
        require(raw.size % RAW_COLUMNS == 0 && raw.all { it.isFinite() })
        val primary = Head(primaryBytes).predict(raw, JointFormation.WIDTH, cancelled)
        val fallback = Head(fallbackBytes).predict(raw, JointFormation.WIDTH + JointTrajectory.WIDTH, cancelled)
        return combine(raw, primary, fallback)
    }

    internal fun combine(raw: DoubleArray, primary: DoubleArray, fallback: DoubleArray): Prediction {
        val accepted = BooleanArray(primary.size)
        val near = DoubleArray(primary.size) { i ->
            val a = primary[i]
            val b = fallback[i]
            val usePrimary = max(a, 1 - a) >= PRIMARY_CUTOFF
            val useFallback = !usePrimary && max(b, 1 - b) >= FALLBACK_CUTOFF
            accepted[i] = usePrimary || useFallback
            if (useFallback) b else a
        }
        return Prediction(raw, near, accepted)
    }
}
