package com.volleycut.nativeanalysis

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sign
import kotlin.math.sqrt
import kotlin.math.tanh

/** Port of analysis.serving_side_ball_peaks. Times below are 100 ms ticks. */
internal enum class JointTrajectory(private val shift: Int) {
    PRIMARY(0),
    FALLBACK(5);

    private class Peak(val x: Double, val y: Double, val confidence: Double)

    companion object {
        const val WIDTH = 91
        private const val FIRST = -5
        private const val LAST = 15
        private const val STATES = 5 // Missing plus the strongest four peaks.
        private const val ORIGIN = 11 // Leave space for the earliest phase at -11.
        private val missing = Peak(0.0, 0.0, 0.0)
        private val phaseEdges = intArrayOf(-11, -4, 1, 6, 11, 16, 22)
        private val depths = doubleArrayOf(-.09, -.05, 0.0, .05, .09)
        private val centers = intArrayOf(5, 2, 9)
        private fun sq(x: Double) = x * x
        private fun norm(x: Double, y: Double) = sqrt(x * x + y * y)
    }

    fun row(anchor: Double, peaks: Map<Int, FloatArray>, start: Double, end: Double): DoubleArray {
        val origin = round(anchor * 10).toInt() + shift
        val out = DoubleArray(WIDTH)
        out[0] = 1.0
        // Each detector output needs a preceding and following frame. Only use
        // the contiguous sampled interval containing the closest legal anchor.
        var lo = FIRST
        var hi = LAST
        while (lo <= hi && (origin + lo - 1) / 10.0 < start) lo++
        while (lo <= hi && (origin + hi + 1) / 10.0 >= end) hi--
        if (lo > hi) return out
        val center = 0.coerceIn(lo, hi)
        if (origin + center !in peaks) return out
        for (i in center - 1 downTo lo) {
            if (origin + i !in peaks) {
                lo = i + 1
                break
            }
        }
        for (i in center + 1..hi) {
            if (origin + i !in peaks) {
                hi = i - 1
                break
            }
        }
        // The second-order tracker starts with two missing observations.
        val observations = Array(LAST - FIRST + 3) { Array(STATES) { missing } }
        for (i in lo..hi) {
            val points = peaks.getValue(origin + i)
            require(points.size == 12 * 3)
            for (j in 0 until STATES - 1) {
                val x = points[3 * j].toDouble()
                val y = points[3 * j + 1].toDouble()
                val confidence = points[3 * j + 2].toDouble()
                require(x in 0.0..960.0 && y in 0.0..540.0 && confidence in 0.0..1.0)
                observations[i - FIRST + 2][j + 1] = Peak(x, y, confidence)
            }
        }
        val path = track(observations)
        if ((ORIGIN - 4 until ORIGIN + 16).count { path[it] !== missing } < 3) return out
        val phases = Array(phaseEdges.size - 1) { phase(path, phaseEdges[it], phaseEdges[it + 1]) }
        val early = phase(path, -2, 5)
        val late = phase(path, 6, 13)
        val flight = phase(path, 0, 12)
        val arcs = arcs(path, lo, hi)
        doubleArrayOf(
            0.0, arcs[0][1], arcs[0][2], flight[4], flight[5], early[6] - late[6],
            early[7] - late[7], late[1] - early[1], late[2] - early[2], early[3] - late[3],
            early[4] + late[4], phases[2][2] - phases[4][2],
        ).copyInto(out)
        for (i in phases.indices) phases[i].copyInto(out, 12 + 9 * i)
        // The compact prefix already contains the central arc's depth and trend.
        var index = 66
        for (i in arcs.indices) {
            for (j in arcs[i].indices) {
                if (i != 0 || j !in 1..2) out[index++] = arcs[i][j]
            }
        }
        check(index == WIDTH)
        for (i in out.indices) out[i] = out[i].toFloat().toDouble()
        return out
    }

    /** Viterbi path over peak pairs. Penalize large steps and abrupt changes in velocity. */
    private fun track(observations: Array<Array<Peak>>): Array<Peak> {
        val trace = Array(observations.size - 2) { IntArray(STATES * STATES) }
        var score = DoubleArray(STATES * STATES) { Double.NEGATIVE_INFINITY }
        var next = DoubleArray(score.size)
        score[0] = 0.0
        for (i in trace.indices) {
            next.fill(Double.NEGATIVE_INFINITY)
            for (j in 0 until STATES) {
                val b = observations[i + 1][j]
                for (k in 0 until STATES) {
                    val c = observations[i + 2][k]
                    if (k != 0 && c.confidence < .09) continue
                    val dx = c.x - b.x
                    val dy = c.y - b.y
                    val cost = when {
                        k == 0 -> 0.0
                        j == 0 -> .25
                        else -> {
                            val speed = norm(dx, dy)
                            if (speed >= 162.0) continue
                            .0009 * speed
                        }
                    }
                    val gain = (if (k == 0) 0.0 else c.confidence - .22) - cost
                    val slot = j * STATES + k
                    for (h in 0 until STATES) {
                        val previous = score[h * STATES + j]
                        if (!previous.isFinite()) continue
                        val bend = if (h == 0 || j == 0 || k == 0) 0.0 else {
                            val a = observations[i][h]
                            min(.65, .013 * max(0.0, norm(dx - (b.x - a.x), dy - (b.y - a.y)) - 12))
                        }
                        val value = previous + (gain - bend)
                        if (value > next[slot]) {
                            next[slot] = value
                            trace[i][slot] = h
                        }
                    }
                }
            }
            val old = score
            score = next
            next = old
        }
        var state = score.indices.maxBy { score[it] }
        val path = Array(ORIGIN + phaseEdges.last()) { missing }
        for (i in trace.indices.reversed()) {
            path[ORIGIN + FIRST + i] = observations[i + 2][state % STATES]
            state = STATES * trace[i][state] + state / STATES
        }
        // Drop isolated peaks. Never bridge a missing observation.
        for (i in ORIGIN + FIRST..ORIGIN + LAST) {
            if (path[i - 1] === missing && path[i + 1] === missing) path[i] = missing
        }
        return path
    }

    /** Coverage, confidence, height, lateral distance, four velocities and weighted height. */
    private fun phase(path: Array<Peak>, from: Int, to: Int): DoubleArray {
        val row = DoubleArray(9)
        var total = 0.0
        var pairs = 0.0
        for (i in ORIGIN + from until ORIGIN + to) {
            val p = path[i]
            if (p === missing) continue
            val weight = sq(p.confidence)
            val height = (270 - p.y) / 180
            val lateral = abs(p.x - 480) / 240
            total += weight
            row[0]++
            row[1] += p.confidence
            row[2] += weight * height
            row[3] += weight * lateral
            if (i == ORIGIN + from) continue
            val a = path[i - 1]
            val pair = a.confidence * p.confidence
            pairs += pair
            row[4] -= pair * (p.y - a.y)
            row[5] -= pair * (lateral - abs(a.x - 480) / 240)
        }
        if (total == 0.0) return row
        val length = (to - from).toDouble()
        row[1] /= row[0]
        row[0] /= length
        row[8] = row[2] / length
        row[2] /= total
        row[3] /= total
        pairs = max(1e-8, pairs)
        row[4] = row[4] / pairs / 40
        row[5] = row[5] / pairs * 6
        // Normalize before the dot product. Near-equal speeds can change rank
        // when subtracting the two phase speeds in the compact features.
        for (i in ORIGIN + from + 1 until ORIGIN + to) {
            val p = path[i]
            val a = path[i - 1]
            val pair = a.confidence * p.confidence / pairs
            row[6] = Math.fma(pair, norm(p.x - a.x, p.y - a.y), row[6])
            row[7] = Math.fma(pair, abs(p.x - a.x), row[7])
        }
        row[6] /= 40.0
        row[7] /= 40.0
        return row
    }

    /**
     * Ridge normal equations with u = t / (1 + depth * t). Horizontal position
     * uses [1, u], vertical position [1, u, u*t]. Eliminate their common columns.
     */
    private fun solve(
        path: Array<Peak>,
        center: Int,
        depth: Double,
        weights: DoubleArray,
        x: DoubleArray,
        y: DoubleArray,
    ) {
        var a = 1e-5
        var b = 0.0
        var c = 0.0
        var d = 1e-5
        var e = 0.0
        var f = 1e-5
        var sx = 0.0
        var sux = 0.0
        var sy = 0.0
        var suy = 0.0
        var svy = 0.0
        for (j in weights.indices) {
            val p = path[center + j - 5]
            val t = (j - 5).toDouble()
            val u = t / (1 + depth * t)
            val v = u * t
            val w = weights[j]
            a += w
            b += w * u
            c += w * v
            d += w * u * u
            e += w * u * v
            f += w * v * v
            sx += w * (p.x - 480)
            sux += w * u * (p.x - 480)
            sy += w * (p.y - 270)
            suy += w * u * (p.y - 270)
            svy += w * v * (p.y - 270)
        }
        val aa = d - b * b / a
        val bb = e - b * c / a
        val cc = f - c * c / a
        val first = suy - b * sy / a
        val second = svy - c * sy / a
        x[1] = (sux - b * sx / a) / aa
        x[0] = (sx - b * x[1]) / a
        y[2] = (second - bb * first / aa) / (cc - bb * bb / aa)
        y[1] = (first - bb * y[2]) / aa
        y[0] = (sy - b * y[1] - c * y[2]) / a
    }

    private fun horizontal(path: Array<Peak>, first: Int): Double {
        var value = 0.0
        var sum = 0.0
        for (i in first until first + 5) {
            val pair = path[i].confidence * path[i + 1].confidence
            sum += pair
            value += pair * abs(path[i + 1].x - path[i].x)
        }
        return value / max(1e-6, sum)
    }

    /** Robust one-second fits at five depths, pooled around three possible flight times. */
    private fun arcs(path: Array<Peak>, lo: Int, hi: Int): Array<DoubleArray> {
        val result = Array(centers.size) { DoubleArray(9) }
        val normalization = DoubleArray(centers.size)
        val weights = DoubleArray(11)
        val losses = DoubleArray(depths.size)
        val x = DoubleArray(2)
        val y = DoubleArray(3)
        for (center in 1..11) {
            val importance = DoubleArray(centers.size) { j ->
                val sigma = if (j == 0) 4.5 else 2.4
                exp(-.5 * sq((center - centers[j]) / sigma)).also { normalization[j] += it }
            }
            if (center - 5 < lo || center + 5 > hi) continue
            val mid = center + ORIGIN
            val span = mid - 5..mid + 5
            if (span.count { path[it] !== missing } < 6) continue
            val confidence = span.sumOf { path[it].confidence } / 11
            val denominator = max(1e-6, span.sumOf { sq(path[it].confidence) })
            val values = DoubleArray(8)
            for (m in depths.indices) {
                val depth = depths[m]
                for (j in weights.indices) weights[j] = sq(path[mid + j - 5].confidence)
                // Reweight residuals once to suppress false detections.
                var loss = 0.0
                repeat(2) { pass ->
                    solve(path, mid, depth, weights, x, y)
                    for (j in weights.indices) {
                        val p = path[mid + j - 5]
                        val t = (j - 5).toDouble()
                        val u = t / (1 + depth * t)
                        val error = sq(x[0] + x[1] * u - (p.x - 480)) +
                            sq(y[0] + y[1] * u + y[2] * (u * t) - (p.y - 270))
                        if (pass == 0) weights[j] = sq(p.confidence) / (1 + error / 110)
                        else loss += sq(p.confidence) * min(error, 400.0)
                    }
                }
                val acceleration = 2 * (y[2] - depth * y[1])
                losses[m] = loss / denominator + 5 * sq(max(0.0, 1 - acceleration)) + sq(max(0.0, acceleration - 13))
                if (depth == 0.0) {
                    values[3] = -y[1] / 35
                    values[4] = abs(x[1]) / 35
                    values[5] = (acceleration / 6).coerceIn(-2.0, 3.0)
                    values[6] = -sign(x[0]) * x[1] / 35
                }
            }
            val best = losses.min()
            var sum = 0.0
            for (m in depths.indices) {
                val likelihood = exp((best - losses[m]) / 13)
                values[0] += likelihood * (depths[m] / .09)
                sum += likelihood
            }
            values[0] /= sum
            values[1] = tanh((losses.first() - losses.last()) / 45)
            values[2] = (horizontal(path, mid - 5) - horizontal(path, mid)) / 25
            values[7] = exp(-best / 75)
            for (j in result.indices) {
                val weight = values[7] * confidence * importance[j]
                result[j][0] += weight
                for (v in values.indices) result[j][v + 1] += weight * values[v]
            }
        }
        for (j in result.indices) {
            val denominator = max(.05, result[j][0])
            for (v in 1..8) result[j][v] /= denominator
            result[j][0] /= normalization[j]
        }
        return result
    }
}
