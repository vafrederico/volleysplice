package com.volleycut.nativeanalysis

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Player formation around a serve, matching analysis.serving_side_formation. */
internal object JointFormation {
    private const val FRAME = 36
    const val WIDTH = 8 * FRAME
    private val edges = intArrayOf(-6, -2, 1, 4, 7)

    /** Pool detections on the 2 Hz clock. Empty ticks still count in each phase mean. */
    fun rows(
        players: List<PlayerSwitch.Person>,
        starts: DoubleArray,
        sampleCount: Int,
        gridStart: Double,
        start: Double = gridStart,
        end: Double = gridStart + sampleCount * .5,
        cancelled: () -> Boolean = { false },
    ): Array<DoubleArray> {
        // The shared decode grid can begin before the requested interval.
        // Motion needs both the current tick and its predecessor inside [start, end).
        val first = ceil((start - gridStart) * 2).toInt().coerceAtLeast(0) + 1
        val limit = ceil((end - gridStart) * 2).toInt().coerceAtMost(sampleCount)
        val offsets = IntArray(sampleCount + 1)
        var previous = -1
        for (p in players) {
            require(p.right > p.left && p.bottom > p.top && p.confidence in 0.0..1.0)
            val j = ((p.time - gridStart) * 2).roundToInt()
            require(j in 0 until sampleCount && j >= previous)
            previous = j
            offsets[j + 1]++
        }
        for (i in 1..sampleCount) offsets[i] += offsets[i - 1]
        val frames = arrayOfNulls<DoubleArray>(sampleCount)
        return Array(starts.size) { i ->
            if (cancelled()) error("Analysis cancelled")
            val row = DoubleArray(WIDTH)
            val origin = ceil((starts[i] - gridStart) * 2 - .5).toInt()
            for (phase in 0..3) {
                val base = phase * FRAME
                val lo = maxOf(first, origin + edges[phase])
                val hi = minOf(limit, origin + edges[phase + 1])
                if (lo >= hi) continue
                for (tick in lo until hi) {
                    val f = frames[tick] ?: formation(players, offsets[tick], offsets[tick + 1]).also {
                        frames[tick] = it
                    }
                    for (k in 0 until FRAME) row[base + k] += f[k]
                }
                for (k in 0 until FRAME) row[base + k] /= (hi - lo).toDouble()
            }
            for (k in 0 until FRAME) {
                row[4 * FRAME + k] = row[FRAME + k] - row[k]
                row[5 * FRAME + k] = row[2 * FRAME + k] - row[FRAME + k]
                row[6 * FRAME + k] = row[3 * FRAME + k] - row[2 * FRAME + k]
                row[7 * FRAME + k] = row[2 * FRAME + k] - row[k]
            }
            // The training cache rounds phase means and contrasts separately to float32.
            for (k in row.indices) row[k] = row[k].toFloat().toDouble()
            row
        }
    }

    private fun sigmoid(x: Double) = 1.0 / (1.0 + exp(-x))

    private fun formation(players: List<PlayerSwitch.Person>, first: Int, end: Int): DoubleArray {
        val out = DoubleArray(FRAME)
        if (first == end) return out
        val n = end - first
        val x = DoubleArray(n)
        val y = DoubleArray(n)
        val h = DoubleArray(n)
        val center = DoubleArray(n)
        val near = DoubleArray(n)
        val span = DoubleArray(n)
        val weight = DoubleArray(n)
        // Undo the player detector's crop and scale from 960 x 540 to its 224 x 96 input.
        val scale = 224.0 / 960.0
        var ySum = 0.0
        var minX = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY
        out[0] = n.toDouble()
        out[3] = Double.POSITIVE_INFINITY
        out[5] = Double.POSITIVE_INFINITY
        out[7] = Double.POSITIVE_INFINITY
        for (j in 0 until n) {
            val p = players[first + j]
            x[j] = ((p.left + p.right) * .5 * scale - 112.0) / 96.0
            y[j] = (p.bottom * scale - 30.0) / 96.0
            h[j] = (p.bottom - p.top) * scale / 96.0
            span[j] = ((p.right - p.left) / (p.bottom - p.top)).coerceIn(0.0, 2.0)
            val depth = .64 * y[j] + .36 * h[j]
            near[j] = sigmoid((depth - .49) * 20)
            center[j] = exp(-4 * x[j] * x[j])
            ySum += y[j]
            minX = minOf(minX, x[j])
            maxX = maxOf(maxX, x[j])
            out[1] += p.confidence
            out[2] = maxOf(out[2], y[j])
            out[3] = minOf(out[3], y[j])
            out[4] = maxOf(out[4], h[j])
            out[5] = minOf(out[5], h[j])
            out[6] = maxOf(out[6], depth)
            out[7] = minOf(out[7], depth)
            out[9] += abs(x[j])
            out[11] += span[j]
        }
        out[8] = maxX - minX
        out[9] /= n.toDouble()
        out[11] /= n.toDouble()
        for (j in 0 until n) {
            val d = y[j] - ySum / n
            out[10] += d * d
        }
        out[10] = sqrt(out[10] / n)
        // Two blocks of spatial moments, softly weighted by near/far membership.
        for (b in 12..24 step 12) {
            for (j in 0 until n) {
                val w = (if (b == 12) near[j] else 1.0 - near[j]) * players[first + j].confidence
                weight[j] = w
                out[b] += w
                out[b + 1] += w * center[j]
                out[b + 10] = maxOf(out[b + 10], w * y[j])
                out[b + 11] = maxOf(out[b + 11], w * h[j])
            }
            val divisor = maxOf(.5, out[b])
            var meanX = 0.0
            for (j in 0 until n) {
                val m = weight[j] / divisor
                meanX += m * x[j]
                out[b + 2] += m * y[j]
                out[b + 3] += m * h[j]
                out[b + 4] += m * abs(x[j])
                out[b + 5] += m * span[j]
                out[b + 6] += m * y[j] * center[j]
                out[b + 7] += m * y[j] * abs(x[j])
            }
            for (j in 0 until n) {
                val m = weight[j] / divisor
                out[b + 8] += m * abs(y[j] - out[b + 2])
                out[b + 9] += m * abs(x[j] - meanX)
            }
        }
        return out
    }
}
