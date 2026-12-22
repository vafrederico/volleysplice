package com.volleycut.nativeanalysis

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.round
import kotlin.math.sqrt

/** Estimates a change of ends by comparing anonymous player appearances across one game. */
internal object PlayerSwitch {
    const val COLUMNS = 8
    const val THRESHOLD = 0.35

    /** The two adjacent rally indices are [leftIndex] and [leftIndex] + 1. */
    class Gap(val leftIndex: Int, val probability: Double, val features: DoubleArray) {
        val selected: Boolean get() = probability >= THRESHOLD
    }

    data class Person(
        val time: Double,
        val top: Double,
        val bottom: Double,
        val confidence: Double,
        val descriptor: FloatArray,
        val left: Double = 0.0,
        val right: Double = 0.0,
    )

    private val regions = intArrayOf(5, 11, 16, 23)
    private val regionWeight = floatArrayOf(.34f, .26f, .26f, .14f).also {
        for (i in it.indices) it[i] = sqrt(it[i])
    }
    // OpenCV's byte BGR -> HSV uses 12-bit fixed-point reciprocals and H in [0,180).
    private val satScale = IntArray(256) { if (it == 0) 0 else round(255.0 * 4096 / it).toInt() }
    private val hueScale = IntArray(256) { if (it == 0) 0 else round(180.0 * 4096 / (6 * it)).toInt() }
    private val rootCounts = FloatArray(211) { sqrt(it / 210.0).toFloat() }

    /** Packed 16 x 32 BGR. Returns the four raw Hellinger blocks, normalized when matching. */
    fun describe(bgr: ByteArray): FloatArray {
        require(bgr.size == 16 * 32 * 3)
        val hist = FloatArray(128)
        val above = IntArray(10)
        for (region in regions.indices) {
            val offset = region * 32
            for (row in 0 until 7) {
                var p = ((regions[region] + row) * 16 + 3) * 3
                var left = 0
                for (x in 0 until 10) {
                    val b = bgr[p++].toInt() and 255
                    val g = bgr[p++].toInt() and 255
                    val r = bgr[p++].toInt() and 255
                    val v = maxOf(r, g, b)
                    val d = v - minOf(r, g, b)
                    val s = (d * satScale[v] + 2048) shr 12
                    val color = if (s < 57 || v < 54) v / 43 else {
                        val raw = when (v) {
                            r -> g - b
                            g -> b - r + 2 * d
                            else -> r - g + 4 * d
                        }
                        val h = (raw * hueScale[d] + 2048) shr 12
                        6 + (h + 187) % 180 / 15
                    }
                    val gray = (3735 * b + 19235 * g + 9798 * r + 16384) shr 15
                    val dx = if (x == 0) 0 else abs(gray - left)
                    val dy = if (row == 0) 0 else abs(gray - above[x])
                    above[x] = gray
                    left = gray
                    val w = minOf(x + 1, 10 - x).toFloat()
                    hist[offset + color] += w
                    hist[offset + 18 + v / 32] += w
                    hist[offset + 26 + minOf((dx + dy) / 18, 5)] += w
                }
            }
            for (i in 0 until 32) {
                val scale = if (i < 18) .78f else if (i < 26) .55f else .30f
                hist[offset + i] = scale * rootCounts[hist[offset + i].toInt()] * regionWeight[region]
            }
        }
        return hist
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        for (i in a.indices) s += a[i] * b[i]
        return s
    }

    private fun percentile(sorted: DoubleArray, q: Double): Double {
        val pos = q * sorted.lastIndex
        val i = pos.toInt()
        return sorted[i] + (pos - i) * (sorted[minOf(i + 1, sorted.lastIndex)] - sorted[i])
    }

    private class Profile(val team: DoubleArray, val members: Array<FloatArray>)

    private fun normalized(person: Person): FloatArray {
        val d = person.descriptor
        require(d.size == 128)
        val norm = maxOf(1e-6f, sqrt(dot(d, d)))
        return FloatArray(d.size) { d[it] / norm }
    }

    private fun profiles(
        people: List<Person>,
        rallies: List<Pair<Double, Double>>,
        cancelled: () -> Boolean,
    ): Array<Profile?> {
        // Weight observations by near-court likelihood from apparent depth and detection confidence.
        val depth = DoubleArray(people.size) { i ->
            val person = people[i]
            require(person.time.isFinite() && (i == 0 || people[i - 1].time <= person.time)) {
                "Player observations must be in timestamp order"
            }
            (person.bottom.toFloat() - .36f * person.top.toFloat()).toDouble()
        }
        val sorted = depth.sortedArray()
        val low = percentile(sorted, .30)
        val high = percentile(sorted, .70)
        val spread = maxOf(38.0, high - low)
        val weights = DoubleArray(people.size) {
            val near = (.5 + (depth[it] - (low + high) / 2) / spread).coerceIn(0.0, 1.0)
            val c = people[it].confidence.toFloat()
            near * (c * c)
        }
        // A fixed-size gallery makes each rally comparable without requiring persistent IDs.
        // Only normalize observations used by the gallery or a rally to avoid a second full copy.
        val count = minOf(256, people.size)
        val step = people.lastIndex.toDouble() / maxOf(1, count - 1)
        val gallery = Array(count) {
            val i = if (it == count - 1) people.lastIndex else (it * step).toInt()
            normalized(people[i])
        }
        var first = 0
        var last = 0
        return Array(rallies.size) { index ->
            if (cancelled()) error("Analysis cancelled")
            val (start, end) = rallies[index]
            require(start.isFinite() && end.isFinite() && start < end)
            require(index == 0 || (rallies[index - 1].first <= start && rallies[index - 1].second <= end)) {
                "Player matching requires ordered rally windows"
            }
            // Include three seconds on each side, allowing overlap with adjacent rally evidence.
            while (first < people.size && people[first].time < start - 3) first++
            while (last < people.size && people[last].time <= end + 3) last++
            var total = 0.0
            for (i in first until last) total += weights[i]
            if (total < .25) return@Array null
            val team = DoubleArray(count)
            val members = ArrayList<FloatArray>()
            for (i in first until last) {
                val w = weights[i]
                if (w <= 0.0) continue
                if (cancelled()) error("Analysis cancelled")
                val person = normalized(people[i])
                if (w > .12) members.add(person)
                for (j in gallery.indices) {
                    val similarity = exp(8f * (dot(person, gallery[j]) - 1f))
                    team[j] += w * similarity
                }
            }
            var norm2 = 0.0
            for (j in team.indices) {
                team[j] /= total
                norm2 += team[j] * team[j]
            }
            val norm = maxOf(1e-6, sqrt(norm2))
            for (j in team.indices) team[j] /= norm
            Profile(team, members.toTypedArray())
        }
    }

    private fun best(person: FloatArray, group: List<Profile>): Float {
        var best = 0f
        for (i in 1 until group.size) {
            for (other in group[i].members) best = maxOf(best, dot(person, other))
        }
        return best
    }

    private fun support(
        own: List<Profile>,
        other: List<Profile>,
        cancelled: () -> Boolean,
    ): Pair<Double, Double> {
        val members = own[0].members
        var margin = 0.0
        var wins = 0
        for (x in members) {
            if (cancelled()) error("Analysis cancelled")
            val diff = best(x, own) - best(x, other)
            margin += diff
            if (diff > .02f) wins++
        }
        return margin / members.size to wins.toDouble() / members.size
    }

    private fun meanWithoutEndpoint(rows: List<Profile>): DoubleArray {
        val mean = DoubleArray(rows[0].team.size)
        for (i in 1 until rows.size) {
            val row = rows[i].team
            for (j in mean.indices) mean[j] += row[j]
        }
        for (j in mean.indices) mean[j] = mean[j] / (rows.size - 1)
        return mean
    }

    private fun contrast(
        before: List<Profile>,
        after: List<Profile>,
        cancelled: () -> Boolean,
    ): DoubleArray {
        // Estimate the change from the surrounding rallies, then test the two immediate
        // neighbors separately so a single bad observation cannot define both teams.
        val a = meanWithoutEndpoint(before)
        val b = meanWithoutEndpoint(after)
        var distance = 0.0
        var agreement = 0.0
        var adjacent2 = 0.0
        for (j in a.indices) {
            val direction = a[j] - b[j]
            val adjacent = before[0].team[j] - after[0].team[j]
            distance += direction * direction
            agreement += direction * adjacent
            adjacent2 += adjacent * adjacent
        }
        var noise = 0.0
        var endpoint = Double.POSITIVE_INFINITY
        var weakest = Double.POSITIVE_INFINITY
        for (side in 0..1) {
            val rows = if (side == 0) before else after
            val own = if (side == 0) a else b
            val other = if (side == 0) b else a
            var sq = 0.0
            for (i in rows.indices) {
                val team = rows[i].team
                var projection = 0.0
                for (j in team.indices) {
                    val diff = team[j] - own[j]
                    sq += diff * diff
                    projection += (team[j] - (a[j] + b[j]) / 2) * (own[j] - other[j])
                }
                if (i == 0) endpoint = minOf(endpoint, projection)
                weakest = minOf(weakest, projection)
            }
            noise += sq / rows.size / 2
        }
        val scale = distance + noise + 1e-4
        val values = doubleArrayOf(
            distance / scale, agreement / scale, 2 * endpoint / scale, 2 * weakest / scale,
            agreement / sqrt((distance + 1e-5) * (adjacent2 + 1e-5)), sqrt(distance), 0.0, 0.0,
        )
        if (before[0].members.isNotEmpty() && after[0].members.isNotEmpty() &&
            before.drop(1).any { it.members.isNotEmpty() } && after.drop(1).any { it.members.isNotEmpty() }
        ) {
            val x = support(before, after, cancelled)
            val y = support(after, before, cancelled)
            values[6] = (x.first + y.first) / 2
            values[7] = minOf(x.second, y.second)
        }
        return values
    }

    // Frozen logistic classifier in contrast() order. The six team comparisons are
    // separation, adjacent contrast, weaker endpoint, weakest rally, direction agreement
    // and team distance, followed by player match margin and weaker player support.
    private const val BIAS = -4.166990219062486
    private val impute = doubleArrayOf(
        0.6542751549191079, 0.040876145852492496, -0.3707526284038594, -0.44314767095335617,
        0.1616837739193842, 0.23609982536433616, 0.0019693011417984962, 0.04395604395604396,
    )
    private val mean = doubleArrayOf(
        0.6238129329862603, 0.11166872579966318, -0.3150869032212021, -0.4185324561215343,
        0.1464312276046237, 0.2851889350883032, 0.0072176817547097835, 0.10872152855076925,
    )
    private val scale = doubleArrayOf(
        0.20944482339961595, 0.35797529330110334, 0.49262421018633323, 0.4143613802469383,
        0.4823655764506155, 0.20113510542385052, 0.01746354210712138, 0.18898768883119793,
    )
    private val weights = doubleArrayOf(
        0.22033433972342292, 0.19608316497159115, 0.26553067251651286, 0.32332683212161695,
        0.19094182148510452, 0.28818229524670563, 0.6855636365909694, 0.7079833330388434,
    )

    /**
     * Score each positive gap with at least two supported rallies on either side.
     * [people] must be time-ordered, with top and bottom in 960 x 540 reference coordinates.
     * [rallies] and observations share the same clock in seconds.
     */
    fun score(
        people: List<Person>,
        rallies: List<Pair<Double, Double>>,
        cancelled: () -> Boolean = { false },
    ): List<Gap> {
        if (cancelled()) error("Analysis cancelled")
        if (people.isEmpty() || rallies.size < 4) return emptyList()
        val teams = profiles(people, rallies, cancelled)
        val result = ArrayList<Gap>()
        for (i in 2 until rallies.lastIndex) {
            if (cancelled()) error("Analysis cancelled")
            if (rallies[i - 1].second >= rallies[i].first || teams[i - 1] == null || teams[i] == null) continue
            val before = (i - 1 downTo maxOf(0, i - 4)).mapNotNull { teams[it] }
            val after = (i until minOf(teams.size, i + 4)).mapNotNull { teams[it] }
            if (before.size < 2 || after.size < 2) continue
            val values = contrast(before, after, cancelled)
            var logit = BIAS
            for (j in values.indices) {
                if (!values[j].isFinite()) values[j] = impute[j]
                logit += ((values[j] - mean[j]) / scale[j]) * weights[j]
            }
            val probability = 1.0 / (1.0 + exp(-logit.coerceIn(-30.0, 30.0)))
            result += Gap(i - 1, probability, values)
        }
        return result
    }
}
