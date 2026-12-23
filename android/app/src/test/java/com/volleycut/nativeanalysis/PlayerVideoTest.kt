package com.volleycut.nativeanalysis

import org.junit.Assert.*
import org.junit.Test

class PlayerVideoTest {
    @Test
    fun chunkBoundariesUseThePreviousSampleEvenWhenChunksArriveOutOfOrder() {
        for (order in listOf(listOf(0), (0..7).toList(), listOf(7, 6, 2, 4, 0, 5, 1, 3))) {
            val pairs = PlayerPairs(order.size)
            val seen = mutableListOf<Int>()
            for (index in order) {
                pairs.add(index, byteArrayOf(index.toByte())) { i, now, prev ->
                    assertEquals(i, now.single().toInt())
                    assertEquals(maxOf(0, i - 1), prev.single().toInt())
                    seen.add(i)
                }
            }
            assertTrue(pairs.complete())
            assertEquals(order.indices.toList(), seen.sorted())
        }
    }

    @Test
    fun repeatedSourceFrameStillProducesSeparateTargetsAndMissingSamplesAreDetected() {
        val crop = byteArrayOf(42)
        val samples = PlayerPairs(3)
        val seen = mutableListOf<Int>()
        for (index in listOf(2, 0)) samples.add(index, crop) { i, _, _ -> seen.add(i) }
        assertFalse(samples.complete())
        assertEquals(listOf(0), seen)
        assertThrows(IllegalArgumentException::class.java) { samples.add(0, crop) { _, _, _ -> } }
        samples.add(1, crop) { i, now, prev ->
            assertSame(now, prev)
            seen.add(i)
        }
        assertTrue(samples.complete())
        assertEquals(listOf(0, 1, 2), seen)
    }

    @Test
    fun chooseFullFrameLandscapeAndHonorRotationAndCrops() {
        fun supports(w: Int, h: Int, angle: Int = 0, roi: AnalysisTypes.Roi = AnalysisTypes.Roi.fullFrame()) =
            PlayerSwitchInference.supports(AnalysisTypes.MediaInfo(100.0, w, h, angle, "video/avc", null), roi)
        assertTrue(supports(1920, 1080))
        assertTrue(supports(1080, 1920, 90))
        assertFalse(supports(1920, 1080, 90))
        assertFalse(supports(640, 480))
        assertFalse(supports(1920, 1080, roi = AnalysisTypes.Roi(.1, .1, .8, .8, "Court")))
    }

    @Test
    fun keepUnselectedEvidenceAndMapSelectedGapsToOriginalRangeIds() {
        val ranges = List(6) { AnalysisTypes.Interval(it * 12.0, it * 12.0 + 4, 1f) }
        val input = SideSwitchAnalysisInput(
            ranges.reversed(), AnalysisTypes.ProductionComponents.empty(),
            AnalysisTypes.ProductionStateOutputs.empty(), List(6) { "point-${5 - it}" },
        )
        val people = listOf(0, 1, 0, 3, 4, 3).mapIndexed { index, width ->
            val patch = ByteArray(16 * 32 * 3) { i ->
                val channel = if ((i / 3) % 16 < 3 + width) 0 else 2
                if (i % 3 == channel) (-1).toByte() else 0
            }
            PlayerSwitch.Person(index * 12.0 + 2, 180.0, 425.0, 1.0, PlayerSwitch.describe(patch))
        }
        val output = checkNotNull(PlayerSwitchInference.evaluate(people, input) { false })
        assertEquals(3, output.rows)
        assertEquals(24, output.features.size)
        val predicted = output.candidates.single()
        assertEquals(32.0, predicted.timestamp, 0.0)
        assertEquals(listOf("point-2", "point-3"), predicted.sourceRangeIds)
        assertEquals("switch:boundary:point-2:point-3", predicted.id)
        assertTrue(SideSwitchJson.isCurrentOutput(output))
        val stable = people.map { it.copy(descriptor = people.first().descriptor) }
        assertTrue(checkNotNull(PlayerSwitchInference.evaluate(stable, input) { false }).candidates.isEmpty())
        assertNull(PlayerSwitchInference.evaluate(emptyList(), input) { false })
        assertNull(PlayerSwitchInference.evaluate(people, input.copy(intervals = ranges.take(3), rangeIds = null)) { false })
    }
}
