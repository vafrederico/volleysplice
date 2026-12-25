package com.volleycut.nativeanalysis

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class RecordingStartPickerTest {
    @get:Rule val compose = createComposeRule()

    @Test fun compactPhoneHasEqualSingleLineChoicesAndSupportsSelection() {
        val mode = mutableStateOf<RecordingStart?>(null)
        compose.setContent {
            Box(Modifier.width(268.dp)) {
                RecordingStartPicker(2, mode.value, enabled = true) { mode.value = it }
            }
        }
        val labels = listOf("Append", "New set", "New match")
        val choices = labels.map { compose.onNodeWithContentDescription("Video 2, $it") }
        val width = choices.first().fetchSemanticsNode().boundsInRoot.width
        choices.forEach {
            it.assertHeightIsAtLeast(48.dp)
            assertEquals(width, it.fetchSemanticsNode().boundsInRoot.width, 1f)
        }
        choices.first().assertIsSelected()
        choices.last().performClick().assertIsSelected()
        compose.runOnIdle { assertEquals(RecordingStart.MATCH, mode.value) }
    }

    @Test fun largeTextUsesMenuAndKeepsChoiceWhenSpaceReturns() {
        val scale = mutableStateOf(2f)
        val mode = mutableStateOf<RecordingStart?>(RecordingStart.SET)
        compose.setContent {
            CompositionLocalProvider(LocalDensity provides Density(LocalDensity.current.density, scale.value)) {
                Box(Modifier.width(268.dp)) {
                    RecordingStartPicker(3, mode.value, enabled = true) { mode.value = it }
                }
            }
        }
        compose.onNodeWithText("New match").assertDoesNotExist()
        compose.onNodeWithContentDescription("Video 3, New set").assertHeightIsAtLeast(48.dp).performClick()
        compose.onNodeWithText("New match").performClick()
        compose.runOnIdle {
            assertEquals(RecordingStart.MATCH, mode.value)
            scale.value = 1f
        }
        compose.onNodeWithContentDescription("Video 3, New match").assertIsSelected()
    }
}
