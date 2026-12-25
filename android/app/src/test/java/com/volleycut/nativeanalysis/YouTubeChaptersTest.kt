package com.volleycut.nativeanalysis

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class YouTubeChaptersTest {
    @Test
    fun mapsSourceRalliesOntoConcatenatedOutputTimeline() {
        val chapters = YouTubeChapters.build(
            listOf(
                FinalCutInterval(8_000, 17_000, listOf("R001")),
                FinalCutInterval(38_000, 48_000, listOf("R002")),
            ),
            listOf(cut("R001", 10_000, 15_000), cut("R002", 40_000, 46_000)),
            null,
            YouTubeChapters.defaultOptions(false, false),
        )
        assertEquals("0:02 Rally 1\n0:11 Rally 2", YouTubeChapters.text(chapters, false))
    }

    @Test
    fun defaultsToScoreAndServingTeamWhenServeMarkersExist() {
        val tracking = ScoreTracking(
            team1Name = "Falcons",
            team2Name = "Owls",
            serveMarkers = listOf(
                serve("S001", 1_100, ServingSide.NEAR, "R001"),
                serve("S002", 4_100, ServingSide.NEAR, "R002"),
            ),
        )
        val chapters = YouTubeChapters.build(
            listOf(FinalCutInterval(1_000, 5_000, listOf("R001", "R002"))),
            listOf(cut("R001", 1_000, 2_000), cut("R002", 4_000, 5_000)),
            tracking,
            YouTubeChapters.defaultOptions(true, false),
        )
        assertEquals(listOf("0–0 - Falcons serving", "1–0 - Falcons serving"), chapters.map { it.title })
    }

    @Test
    fun joinedCutsWithoutASeparatingServeProduceOneRallyChapter() {
        val intervals = listOf(FinalCutInterval(
            8_000,
            24_000,
            listOf("R001", "R002"),
            listOf(JoinedGap(15_000, 17_000)),
        ))
        val cuts = listOf(cut("R001", 8_000, 15_000), cut("R002", 17_000, 24_000))

        assertEquals(
            "0:00 Rally 1",
            YouTubeChapters.text(YouTubeChapters.build(
                intervals,
                cuts,
                null,
                YouTubeChapters.defaultOptions(false, false),
            ), false),
        )
        assertEquals(
            "0:09 Rally 2",
            YouTubeChapters.text(YouTubeChapters.build(
                intervals,
                cuts,
                ScoreTracking(serveMarkers = listOf(
                    serve("S002", 17_000, ServingSide.FAR, "R002"),
                )),
                YouTubeChapterOptions(true, false, false, false, false),
            ), false),
        )
    }

    @Test
    fun attachesRemovedSideSwitchToNextVisibleClipAndMergesSameSecond() {
        val chapters = YouTubeChapters.build(
            listOf(FinalCutInterval(10_000, 15_000, listOf("R001"))),
            listOf(cut("R001", 10_000, 12_000)),
            ScoreTracking(sideSwitchMarkers = listOf(SideSwitchMarker("X001", 8_000))),
            YouTubeChapters.defaultOptions(false, true),
        )
        assertEquals(1, chapters.size)
        assertEquals("Side switch 1", chapters.single().title)
    }

    @Test
    fun labelsRedoAndSanitizesFilename() {
        val tracking = ScoreTracking(serveMarkers = listOf(
            serve("S001", 1_000, ServingSide.NEAR, "R001"),
            serve("S002", 4_000, ServingSide.FAR, "R002").copy(ignorePreviousPoint = true),
        ))
        val chapters = YouTubeChapters.build(
            listOf(FinalCutInterval(0, 6_000, listOf("R001", "R002"))),
            listOf(cut("R001", 1_000, 2_000), cut("R002", 4_000, 5_000)),
            tracking,
            YouTubeChapterOptions(true, false, false, false, false),
        )
        assertTrue("Re-do" in chapters.first().title)
        assertEquals("Friday-Night-youtube-chapters.txt", YouTubeChapters.filename("Friday Night!.mp4"))
    }

    @Test
    fun tracksRedoScoreAndSideSwitchOnFinalVideoTimeline() {
        val tracking = ScoreTracking(
            serveMarkers = listOf(
                ServeMarker("S001", 3_623, ServingSide.NEAR, ServeMarkerOrigin.MANUAL),
                ServeMarker("S002", 28_000, ServingSide.FAR, ServeMarkerOrigin.MANUAL)
                    .copy(ignorePreviousPoint = true),
            ),
            sideSwitchMarkers = listOf(SideSwitchMarker("X001", 28_000)),
        )
        val chapters = YouTubeChapters.build(
            listOf(
                FinalCutInterval(3_000, 17_000, listOf("R001")),
                FinalCutInterval(28_000, 44_000, listOf("R002")),
                FinalCutInterval(58_000, 74_000, listOf("R003")),
                FinalCutInterval(88_000, 107_000, listOf("R004")),
            ),
            listOf(
                EditableCut("R001", 5_000, 15_000, 3_000, 17_000, 1f, true, CutOrigin.INFERRED),
                EditableCut("R002", 30_000, 42_000, 28_000, 44_000, 1f, true, CutOrigin.INFERRED),
                EditableCut("R003", 60_000, 72_000, 58_000, 74_000, 1f, true, CutOrigin.INFERRED),
                EditableCut("R004", 90_000, 105_000, 88_000, 107_000, 1f, true, CutOrigin.INFERRED),
            ),
            tracking,
            YouTubeChapters.defaultOptions(true, true),
        )

        assertEquals(
            "0:00 0–0 - Team 1 serving - Re-do\n" +
                "0:14 0–0 - Team 1 serving / Side switch 1",
            YouTubeChapters.text(chapters, false),
        )
    }

    @Test
    fun formatsLongTimestampsLikeYouTube() {
        assertEquals("0:00", YouTubeChapters.formatTimestamp(999))
        assertEquals("1:05", YouTubeChapters.formatTimestamp(65_999))
        assertEquals("1:01:01", YouTubeChapters.formatTimestamp(3_661_999))
    }

    @Test
    fun creditDefaultsOnAndCanBeOmittedWithoutCreatingAnEmptyExport() {
        assertTrue(YouTubeChapters.defaultOptions(false, false).includeCredit)
        assertTrue(YouTubeChapters.defaultOptions(true, true).includeCredit)
        val chapters = listOf(YouTubeChapter(YouTubeChapter.Kind.RALLY, 0, 0, "Rally 1"))
        assertEquals("Edited with https://volleysplice.com\n\n0:00 Rally 1", YouTubeChapters.text(chapters))
        assertEquals("0:00 Rally 1", YouTubeChapters.text(chapters, false))
        assertEquals("", YouTubeChapters.text(emptyList()))
    }

    @Test
    fun enabledTrackingOmitsUnmarkedRalliesAndPreservesOutputTimeAndNumber() {
        val cuts = listOf(cut("R1", 10_000, 20_000), cut("R2", 40_000, 50_000))
        val intervals = cuts.map { FinalCutInterval(it.keepStartMs, it.keepEndMs, listOf(it.id)) }
        val options = YouTubeChapters.defaultOptions(false, false)
        val tracking = ScoreTracking(serveMarkers = listOf(serve("S2", 42_000, ServingSide.FAR, "R2")))
        fun build(score: ScoreTracking?) = YouTubeChapters.build(intervals, cuts, score, options)
        assertEquals("0:10 Rally 2", YouTubeChapters.text(build(tracking), false))
        assertTrue(build(ScoreTracking()).isEmpty())
        assertEquals(2, build(tracking.copy(enabled = false)).size)
        assertEquals(2, build(null).size)
    }

    private val padded = (1..5).map { index ->
        val start = index * 10_000L
        cut("R$index", start, start + 4_000).copy(keepStartMs = start - 2_000)
    }
    private val retained = padded.map { FinalCutInterval(it.keepStartMs, it.keepEndMs, listOf(it.id)) }
    private val multi = ScoreTracking(
        team1Name = "Cedar", team2Name = "Harbor",
        serveMarkers = listOf(1, 3, 4, 5).map { serve("S$it", it * 10_000L, ServingSide.NEAR, "R$it") },
        sideSwitchMarkers = listOf(SideSwitchMarker("swap", 28_000)),
        scoreChanges = listOf(
            ScoreChange("second", 20_000, "set"),
            ScoreChange("next", 30_000, "match", team1Name = "Pine", team2Name = "Tide",
                team1Score = 4, team2Score = 3, trackSets = true),
            ScoreChange("last", 50_000, "match", team1Name = "Oak", team2Name = "Bay"),
        ),
    )
    private val withSections = YouTubeChapters.defaultOptions(true, true).copy(
        includeMatchStarts = true, includeSetStarts = true, includeMatchSet = true,
    )
    private fun render(options: YouTubeChapterOptions, tracking: ScoreTracking = multi,
        intervals: List<FinalCutInterval> = retained) =
        YouTubeChapters.text(YouTubeChapters.build(intervals, padded, tracking, options), false)

    @Test
    fun startsMergeWithPointsAndSwitchesAtThePaddedOutputStart() {
        assertEquals(
            "0:00 Match 1 · Cedar vs Harbor / Set 1 / 0–0 - Cedar serving\n" +
                "0:06 Set 2\n" +
                "0:12 Match 2 · Pine vs Tide / Set 1 / 4–3 - Pine serving / Side switch 1\n" +
                "0:18 Match 2 · Set 1 - 5–3 - Pine serving\n" +
                "0:24 Match 3 · Oak vs Bay / 0–0 - Oak serving",
            render(withSections),
        )
        assertEquals(
            "0:00 Match 1 · Set 1 - Cedar serving\n" +
                "0:12 Match 2 · Set 1 - Pine serving\n" +
                "0:18 Match 2 · Set 1 - Pine serving\n" +
                "0:24 Match 3 - Oak serving",
            render(withSections.copy(includeMatchStarts = false, includeSetStarts = false,
                includeSideSwitches = false, includeScore = false)),
        )
        assertEquals("0:00 0–0 - Cedar serving\n0:12 4–3 - Pine serving\n0:18 5–3 - Pine serving\n0:24 0–0 - Oak serving",
            render(YouTubeChapters.defaultOptions(true, false)))
    }

    @Test
    fun startsOnlyOmitFallbackRalliesAndSurviveMissingServesAndJoinedCuts() {
        val onlyStarts = withSections.copy(includeScore = false, includeServingTeam = false,
            includeSideSwitches = false, includeMatchSet = false)
        val starts = "0:00 Match 1 · Cedar vs Harbor / Set 1\n0:06 Set 2\n" +
            "0:12 Match 2 · Pine vs Tide / Set 1\n0:24 Match 3 · Oak vs Bay"
        assertEquals(starts, render(onlyStarts))
        assertEquals(starts.replace("0:24", "0:18 Match 2 · Set 1\n0:24"), render(onlyStarts.copy(includeMatchSet = true)))
        assertEquals(
            "0:00 Match 1 · Cedar vs Harbor / Set 1\n0:10 Set 2\n0:16 Match 3 · Oak vs Bay",
            render(onlyStarts, multi.copy(serveMarkers = emptyList()), listOf(
                FinalCutInterval(8_000, 24_000, listOf("R1", "R2")), retained.last(),
            )),
        )
        assertEquals("0:00 Match 1 · Cedar vs Harbor / Set 2\n0:06 Match 2 · Pine vs Tide / Set 1",
            render(onlyStarts, intervals = listOf(retained[1], retained[3])))
    }

    @Test
    fun setOnlyContextUsesServeTimeAndCorrectionsDoNotCreateSections() {
        val fields = YouTubeChapterOptions(false, false, false, false, false, includeMatchSet = true)
        val single = ScoreTracking(
            serveMarkers = listOf(serve("S2", 22_000, ServingSide.NEAR, "R2")),
            scoreChanges = listOf(ScoreChange("set", 21_000, "set")),
        )
        assertEquals("0:06 Set 2", render(fields, single))
        val named = single.copy(scoreChanges = listOf(
            ScoreChange("start", 0, "match", team1Name = "Pine", team2Name = "Tide", style = BoardStyle(rows = 2)),
            ScoreChange("fix", 20_000, "correction", team1Score = 4),
        ))
        assertEquals("0:06 Rally 2", render(fields.copy(includeMatchStarts = true, includeSetStarts = true), named))
        assertEquals("0:00 Rally 1\n0:06 Rally 2\n0:12 Rally 3\n0:18 Rally 4\n0:24 Rally 5",
            render(fields, multi.copy(enabled = false)))
    }

    private fun cut(id: String, startMs: Long, endMs: Long) = EditableCut(
        id, startMs, endMs, startMs, endMs, 1f, true, CutOrigin.INFERRED,
    )

    private fun serve(id: String, timestampMs: Long, side: ServingSide, rallyId: String) = ServeMarker(
        id, timestampMs, side, ServeMarkerOrigin.MANUAL, rallyId = rallyId,
    )
}
