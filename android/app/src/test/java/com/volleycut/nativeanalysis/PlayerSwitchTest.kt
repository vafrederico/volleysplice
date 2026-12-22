package com.volleycut.nativeanalysis

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class PlayerSwitchTest {
    private val rallies = List(6) { it * 12.0 to it * 12.0 + 4.0 }

    // A blue stripe on a red 16 x 32 BGR patch. Only the central ten columns are used.
    private fun patch(width: Int): ByteArray = ByteArray(16 * 32 * 3) { i ->
        val x = (i / 3) % 16
        val channel = if (x < 3 + width) 0 else 2
        if (i % 3 == channel) 255.toByte() else 0
    }

    private fun people(vararg widths: Int) = widths.mapIndexed { i, width ->
        PlayerSwitch.Person(i * 12.0 + 2, 180.0, 425.0, 1.0, PlayerSwitch.describe(patch(width)))
    }

    @Test
    fun descriptorUsesColorBrightnessAndEdgeHistogramsInFourRegions() {
        val red = PlayerSwitch.describe(patch(0))
        assertEquals(128, red.size)
        repeat(4) { region ->
            val nonzero = (0 until 32).filter { red[region * 32 + it] != 0f }
            assertEquals(listOf(6, 25, 26), nonzero)
        }
        assertThrows(IllegalArgumentException::class.java) { PlayerSwitch.describe(ByteArray(16 * 32)) }
    }

    @Test
    fun scoreMatchesFrozenCpuClassifierAcrossAllEligibleGaps() {
        val result = PlayerSwitch.score(people(0, 1, 0, 3, 4, 3), rallies)
        assertEquals(listOf(1, 2, 3), result.map { it.leftIndex })
        assertEquals(listOf(2), result.filter { it.selected }.map { it.leftIndex })
        assertEquals(8, PlayerSwitch.COLUMNS)
        assertEquals(0.35, PlayerSwitch.THRESHOLD, 0.0)
        assertArrayEquals(
            doubleArrayOf(0.0012298661222812075, 0.9712223592187633, 0.015811288454378913),
            result.map { it.probability }.toDoubleArray(),
            1e-8,
        )
        assertArrayEquals(
            doubleArrayOf(
                0.9642557024111095, 1.0352238907071791, 0.6914946595377232, 0.5495582829455837,
                0.9941254466307761, 0.47739059889172664, 0.047315746545791626, 1.0,
            ),
            result[1].features,
            1e-8,
        )
    }

    @Test
    fun stableTeamAndInsufficientEvidenceAreDifferentResults() {
        val stable = people(0, 0, 0, 0)
        val windows = rallies.take(4)
        val gap = PlayerSwitch.score(stable, windows).single()
        assertFalse(gap.selected)
        assertArrayEquals(DoubleArray(8), gap.features, 1e-12)
        assertTrue(PlayerSwitch.score(emptyList(), windows).isEmpty())
        assertTrue(PlayerSwitch.score(stable, windows.take(3)).isEmpty())
        assertTrue(PlayerSwitch.score(stable.drop(1), windows).isEmpty())
        assertTrue(PlayerSwitch.score(stable.filterIndexed { i, _ -> i != 2 }, windows).isEmpty())
        val touching = windows.toMutableList().apply { this[1] = this[1].first to this[2].first }
        assertTrue(PlayerSwitch.score(stable, touching).isEmpty())
    }

    @Test
    fun rejectsReversedObservationsBeforeMatching() {
        assertThrows(IllegalArgumentException::class.java) {
            PlayerSwitch.score(people(0, 1, 0, 3, 4, 3).reversed(), rallies)
        }
    }

    @Test
    fun cancellationDuringMatchingReturnsNoPartialResults() {
        var polls = 0
        val failure = assertThrows(IllegalStateException::class.java) {
            PlayerSwitch.score(people(0, 1, 0, 3, 4, 3), rallies) { ++polls >= 5 }
        }
        assertEquals("Analysis cancelled", failure.message)
    }
}
