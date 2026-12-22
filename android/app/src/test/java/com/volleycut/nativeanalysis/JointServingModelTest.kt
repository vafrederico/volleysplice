package com.volleycut.nativeanalysis

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Test

class JointServingModelTest {
    private val bundle = generateSequence(File("").absoluteFile) { it.parentFile }
        .map { File(it, "models/serving-side/joint-v1") }.first { it.isDirectory }
    private val primary = bundle.resolve("primary.bin").readBytes()
    private val fallback = bundle.resolve("shift-primary-late.bin").readBytes()

    /** Flight used in the Python feature tests, projected toward or away from the camera. */
    private fun arc(anchor: Int, depth: Double): Map<Int, FloatArray> =
        (anchor - 5..anchor + 20).associateWith { tick ->
            val t = tick - anchor - 6
            FloatArray(36).apply {
                if (t in -7..7) {
                    this[0] = (580 - 14 * t / (1 + depth * t)).toFloat()
                    this[1] = (170 + 2 * t * t / (1 + depth * t)).toFloat()
                    this[2] = .68f
                }
            }
        }

    @Test
    fun syntheticFlightsMatchPythonAndMissingEvidenceHasItsOwnColumn() {
        val peaks = arc(50, .06) + arc(150, -.06)
        val raw = DoubleArray(3 * JointServingModel.RAW_COLUMNS)
        for ((i, time) in doubleArrayOf(5.0, 15.0, 25.0).withIndex()) {
            val ball = 470 * i + 288
            JointTrajectory.PRIMARY.row(time, peaks, 0.0, 30.0).copyInto(raw, ball)
            JointTrajectory.FALLBACK.row(time, peaks, 0.0, 30.0).copyInto(raw, ball + 91)
        }
        assertEquals(.6718339920043945, raw[289], 1e-7)
        assertEquals(.4757324755191803, raw[380], 1e-7)
        assertEquals(1.0, raw[2 * 470 + 288], 0.0)
        assertEquals(1.0, raw[2 * 470 + 379], 0.0)
        val result = JointServingModel.score(raw, primary, fallback)
        assertSame(raw, result.rawFeatures)
        assertArrayEquals(doubleArrayOf(.9388401106692107, .2876885605888901, .22872407515141557), result.near, 1e-8)
        assertArrayEquals(booleanArrayOf(true, false, false), result.accepted)
    }

    @Test
    fun tripletsCannotCrossClipBoundsOrDecoderGaps() {
        val peaks = arc(50, .06)
        val missing = DoubleArray(91).apply { this[0] = 1.0 }
        val head = JointTrajectory.PRIMARY
        assertArrayEquals(missing, head.row(5.0, peaks, 5.0, 5.2), 0.0)
        assertArrayEquals(missing, head.row(5.0, peaks - 50, 0.0, 10.0), 0.0)
        assertArrayEquals(
            head.row(5.0, peaks.filterKeys { it < 56 }, 0.0, 10.0),
            head.row(5.0, peaks - 56, 0.0, 10.0),
            0.0,
        )
        assertArrayEquals(head.row(5.0, peaks, 0.0, 10.0), head.row(5.05, peaks, 0.0, 10.0), 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            head.row(5.0, peaks + (50 to floatArrayOf()), 0.0, 10.0)
        }
    }

    @Test
    fun formationUsesEarlierTickForTiesAndCountsEmptyFrames() {
        fun player(time: Double) = PlayerSwitch.Person(time, 200.0, 400.0, .75, floatArrayOf(), 420.0, 540.0)
        val players = listOf(player(10.0), player(10.5), player(12.0), player(12.5))
        val row = JointFormation.rows(players, doubleArrayOf(12.25), 11, 10.0).single()
        assertEquals(288, row.size)
        assertEquals(1.0, row[0], 0.0) // Tick 0 has no predecessor.
        assertEquals(1.0 / 3, row[36], 1e-7)
        assertEquals(1.0 / 3, row[72], 1e-7)
        assertEquals(0.0, row[108], 0.0)
        assertEquals(-2.0 / 3, row[144], 1e-7)
        assertEquals(.75, row[1], 0.0)
        assertEquals(0.0, row[9], 0.0) // Centered horizontally.
        val clipped = JointFormation.rows(players, doubleArrayOf(12.25), 11, 10.0, 10.1, 12.5).single()
        assertEquals(0.0, clipped[0], 0.0) // Tick 1's predecessor is outside the trim.
        assertEquals(1.0 / 3, clipped[36], 1e-7)
        assertEquals(0.0, clipped[72], 0.0) // The upper bound is exclusive.
        assertThrows(IllegalArgumentException::class.java) {
            JointFormation.rows(players.reversed(), doubleArrayOf(12.0), 11, 10.0)
        }
    }

    @Test
    fun primaryWinsDisagreementAndOnlyConfidentFallbackChangesAReview() {
        val a = JointServingModel.PRIMARY_CUTOFF
        val b = JointServingModel.FALLBACK_CUTOFF
        val result = JointServingModel.combine(
            DoubleArray(4 * JointServingModel.RAW_COLUMNS),
            doubleArrayOf(a, .45, .55, .20),
            doubleArrayOf(.01, b, .02, b - .001),
        )
        assertArrayEquals(doubleArrayOf(a, b, .02, .20), result.near, 0.0)
        assertArrayEquals(booleanArrayOf(true, true, true, false), result.accepted)
    }

    @Test
    fun tiedRanksAreCenteredAndSingletonsHaveZeroRank() {
        val sorted = doubleArrayOf(-0.0, 0.0, 1.0, 3.0)
        assertEquals(-.25, JointServingModel.midrank(sorted, 0.0), 0.0)
        assertEquals(.375, JointServingModel.midrank(sorted, 3.0), 0.0)
        assertEquals(0.0, JointServingModel.midrank(doubleArrayOf(1.0), 1.0), 0.0)
    }

    @Test
    fun invalidHeadsAndCancelledAnalysisFailBeforeScoring() {
        val row = DoubleArray(470)
        assertThrows(IllegalArgumentException::class.java) { JointServingModel.score(row, byteArrayOf(), fallback) }
        assertThrows(IllegalArgumentException::class.java) {
            JointServingModel.score(row, ByteArray(primary.size), fallback)
        }
        assertThrows(IllegalStateException::class.java) { JointServingModel.score(row, primary, fallback) { true } }
    }
}
