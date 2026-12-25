package com.volleycut.nativeanalysis

import androidx.compose.material3.MaterialTheme
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class YouTubeChaptersUiInstrumentedTest {
    @get:Rule
    val compose = createAndroidComposeRule<androidx.activity.ComponentActivity>()

    @Test
    fun creditToggleControlsPreviewCopyAndSavedTextAndSkipsUnmarkedRallies() {
        var copied = ""
        var saved = ""
        var filename = ""
        compose.setContent {
            MaterialTheme {
                YouTubeChaptersDialog(
                    sourceFilename = "Match.mp4",
                    intervals = listOf(FinalCutInterval(10_000, 20_000, listOf("R1")), FinalCutInterval(40_000, 50_000, listOf("R2"))),
                    cuts = listOf(
                        EditableCut("R1", 10_000, 20_000, 10_000, 20_000, 1f, true, CutOrigin.INFERRED),
                        EditableCut("R2", 40_000, 50_000, 40_000, 50_000, 1f, true, CutOrigin.INFERRED),
                    ),
                    scoreTracking = ScoreTracking(serveMarkers = listOf(
                        ServeMarker("S2", 42_000, ServingSide.NEAR, ServeMarkerOrigin.MANUAL, rallyId = "R2"),
                    ), scoreChanges = listOf(
                        ScoreChange("start", 0, "match", team1Name = "Team 1", team2Name = "Team 2",
                            style = BoardStyle(rows = 2)),
                        ScoreChange("fix", 40_000, "correction"),
                    )),
                    hasSideSwitches = false,
                    status = null, onClearStatus = {}, onDismiss = {},
                    onCopy = { copied = it }, onSaveTextFile = { text, name -> saved = text; filename = name },
                )
            }
        }
        for (field in listOf("Match starts", "Set starts", "Match/set on each point")) {
            compose.onNodeWithTag("chapter-option-$field").assertDoesNotExist()
        }
        val plain = "0:10 0\u20130 - Team 1 serving"
        val credited = "Edited with https://volleysplice.com\n\n$plain"
        val credit = compose.onNodeWithTag("chapter-option-Include VolleySplice credit")
        credit.performScrollTo().assertIsOn()
        compose.onNodeWithTag("youtube-chapters-preview").performScrollTo().assertTextEquals(credited)
        compose.onNodeWithTag("youtube-chapters-copy").performClick()
        compose.runOnIdle { assertEquals(credited, copied) }
        compose.onNodeWithTag("youtube-chapters-save-file").performClick()
        compose.runOnIdle { assertEquals(credited, saved); assertEquals("Match-youtube-chapters.txt", filename) }
        credit.performScrollTo().performClick().assertIsOff()
        compose.onNodeWithTag("youtube-chapters-preview").performScrollTo().assertTextEquals(plain)
        compose.onNodeWithTag("youtube-chapters-copy").performClick()
        compose.onNodeWithTag("youtube-chapters-save-file").performClick()
        compose.runOnIdle { assertEquals(plain, copied); assertEquals(plain, saved) }
    }

    @Test
    fun optionalStartsAndPointContextAreIndependentOfScore() {
        val cuts = listOf(
            EditableCut("R1", 10_000, 18_000, 8_000, 18_000, 1f, true, CutOrigin.INFERRED),
            EditableCut("R2", 40_000, 48_000, 38_000, 48_000, 1f, true, CutOrigin.INFERRED),
        )
        val tracking = ScoreTracking(
            team1Name = "Cedar", team2Name = "Harbor",
            serveMarkers = listOf(ServeMarker("S2", 40_000, ServingSide.NEAR, ServeMarkerOrigin.MANUAL, rallyId = "R2")),
            scoreChanges = listOf(ScoreChange("match", 40_000, "match", team1Name = "Pine", team2Name = "Tide", trackSets = true)),
        )
        var copied = ""
        compose.setContent {
            MaterialTheme {
                YouTubeChaptersDialog(
                    sourceFilename = "Match.mp4",
                    intervals = cuts.map { FinalCutInterval(it.keepStartMs, it.keepEndMs, listOf(it.id)) },
                    cuts = cuts, scoreTracking = tracking, hasSideSwitches = false,
                    status = null, onClearStatus = {}, onDismiss = {},
                    onCopy = { copied = it }, onSaveTextFile = { _, _ -> },
                )
            }
        }
        fun option(name: String) = compose.onNodeWithTag("chapter-option-$name").performScrollTo()
        fun preview(text: String) = compose.onNodeWithTag("youtube-chapters-preview").performScrollTo().assertTextEquals(text)
        option("Include VolleySplice credit").performClick()
        option("Match/set on each point").assertIsOff().performClick()
        preview("0:10 Match 2 · Set 1 - 0–0 - Pine serving")
        option("Score at the serve").assertIsOn().performClick()
        preview("0:10 Match 2 · Set 1 - Pine serving")
        option("Match starts").assertIsOff().performClick()
        option("Set starts").assertIsOff().performClick()
        val starts = "0:00 Match 1 · Cedar vs Harbor\n0:10 Match 2 · Pine vs Tide / Set 1"
        preview("$starts / Pine serving")
        option("Serving team").performClick()
        preview(starts)
        compose.onNodeWithTag("youtube-chapters-copy").performClick()
        compose.runOnIdle { assertEquals(starts, copied) }
    }
}
