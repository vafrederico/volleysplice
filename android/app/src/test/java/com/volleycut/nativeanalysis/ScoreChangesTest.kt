package com.volleycut.nativeanalysis

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class ScoreChangesTest {
    private val correction = ScoreChange("fix", 20_000, "correction", "r2", 12, 11)
    private val set = ScoreChange("second", 40_000, "set", "r4", nearTeam = 2, winner = 1, trackSets = true)
    private val match = ScoreChange("fresh", 60_000, "match", "r6", 8, 5, team1Name = "Pine", team2Name = "Oak",
        team1Sets = 1, trackSets = true, style = BoardStyle(rows = 2, size = 125))
    private val tracking = ScoreTracking(
        enabled = true, team1Name = "Cedar", team2Name = "Harbor",
        serveMarkers = (0..7).map { n ->
            ServeMarker("s$n", n * 10_000L, if (n == 1 || n == 5) ServingSide.FAR else ServingSide.NEAR,
                ServeMarkerOrigin.MANUAL, rallyId = "r$n")
        },
        sideSwitchMarkers = listOf(SideSwitchMarker("switch", 40_000)),
        scoreChanges = listOf(correction, set, match),
    )

    @Test fun onlyReusableAppearanceChangesUpdateDeviceDefaults() {
        val factory = BoardStyle()
        val style = BoardStyle(2, 145, showSets = false, colors = factory.colors.reversed())
        assertNull(BoardStylePreferences.encodeChange(style, style))
        assertNull(BoardStylePreferences.encodeChange(style, style.copy(showSets = true)))
        val encoded = requireNotNull(BoardStylePreferences.encodeChange(factory, style))
        assertEquals(setOf("rows", "size", "colors"), JSONObject(encoded).keys().asSequence().toSet())
        assertEquals(style.copy(showSets = true), BoardStylePreferences.decode(encoded))
        val reset = requireNotNull(BoardStylePreferences.encodeChange(style, factory))
        assertEquals(factory, BoardStylePreferences.decode(reset))
        assertEquals(reset, BoardStylePreferences.encodeChange(factory, factory, reset = true))
        assertEquals(factory, BoardStylePreferences.decode("broken"))
        assertEquals(factory, BoardStylePreferences.decode(JSONObject(encoded).put("size", 1000).toString()))
    }

    @Test fun freshProjectUsesDeviceStylingWithItsOwnNamesAndSetSettings() {
        val seed = EditorSeed("file:///practice.mp4", "Practice", 3_000, 1280, 720, 0,
            listOf(SeedRange(0, 3_000, 1f, id = "r1")))
        val style = BoardStyle(2, 145, showSets = false, colors = BoardStyle().colors.reversed())
        val fresh = EditorMath.newDraft(seed, style).scoreTracking
        val start = fresh.contextAt(0).match
        assertEquals(style.copy(showSets = true), start.style)
        assertFalse(fresh.enabled)
        assertFalse(start.trackSets)
        assertEquals("Team 1", start.team1Name)
        assertEquals("Team 2", start.team2Name)
        assertEquals(fresh, ScoreTrackingJson.decodeWire(ScoreTrackingJson.encodeWire(fresh), seed.durationMs))
        assertTrue(EditorMath.newDraft(seed).scoreTracking.scoreChanges.isEmpty())
    }

    @Test fun trackingReachesEarlierSetsInTheSameMatchWithoutAwardingFutureWins() {
        val second = set.copy(trackSets = false)
        val third = set.copy(id = "third", timestampMs = 50_000, rallyId = "r5", winner = 2)
        val next = match.copy(trackSets = false, team1Sets = 0)
        val scores = tracking.copy(scoreChanges = listOf(third, next, second, correction))
        val prepared = ScoreOverlay.prepare(scores, emptyList(), emptySet(), emptyList())
        assertEquals(listOf(0, 0), ScoreOverlay.snapshot(prepared, 0).sets)
        assertEquals(listOf(0, 0), ScoreOverlay.snapshot(prepared, 30_000).sets)
        assertEquals(13, ScoreOverlay.snapshot(prepared, 30_000).team1Score)
        assertEquals(listOf(1, 0), ScoreOverlay.snapshot(prepared, 40_000).sets)
        assertEquals(listOf(1, 1), ScoreOverlay.snapshot(prepared, 50_000).sets)
        assertNull(ScoreOverlay.snapshot(prepared, 60_000).sets)
        assertTrue(scores.contextAt(40_000).trackedByLaterSet)
        assertFalse(scores.contextAt(50_000).trackedByLaterSet)
        val removed = scores.copy(scoreChanges = listOf(second, next, correction))
        assertFalse(removed.contextAt(0).trackSets)
        val later = removed.replacing(third.copy(timestampMs = 70_000, rallyId = "r7"))
        assertFalse(later.contextAt(40_000).trackSets)
        assertTrue(later.contextAt(60_000).trackSets)
        val hidden = later.replacing(next.copy(style = BoardStyle(showSets = false)))
        assertNull(ScoreOverlay.snapshot(prepared.copy(tracking = hidden), 60_000).sets)
    }

    @Test fun correctionsAreAbsoluteAndPreservePointHistoryWithinSet() {
        val before = ScoreReducer.deriveAt(tracking, 19_999)
        assertEquals(1, before.team2Score)
        val fixed = ScoreReducer.deriveAt(tracking, 20_000)
        assertEquals(12, fixed.team1Score)
        assertEquals(11, fixed.team2Score)
        assertEquals(before.points, fixed.points)
        val counted = ScoreReducer.deriveAt(tracking, 30_000)
        assertEquals(13, counted.team1Score)
        assertEquals(listOf("s1", "s3"), counted.points.map { it.serveMarkerId })
        val excluded = tracking.copy(serveMarkers = tracking.serveMarkers.filterNot { it.id == "s2" })
        assertEquals(12, ScoreReducer.deriveAt(excluded, 20_000).team1Score)
        assertEquals(13, ScoreReducer.deriveAt(excluded, 30_000).team1Score)
        val earlierEdit = tracking.copy(serveMarkers = tracking.serveMarkers.filterNot { it.id == "s1" })
        assertEquals(11, ScoreReducer.deriveAt(earlierEdit, 30_000).team2Score)
    }

    @Test fun winnerEditsAreIdempotentAndSidesDoNotTransferWins() {
        val opening = ScoreReducer.deriveAt(tracking, 40_000)
        assertEquals(ScoreTeamId.TEAM_2, opening.servingTeamId)
        assertEquals(0, opening.team1Score)
        assertTrue(opening.points.isEmpty())
        assertEquals(listOf(1, 0), tracking.contextAt(40_000).wins)
        assertEquals(1, ScoreReducer.deriveAt(tracking, 50_000).team1Score)
        val unsure = tracking.replacing(set.copy(winner = 0, trackSets = false))
        assertEquals(listOf(0, 0), unsure.contextAt(40_000).wins)
        assertEquals(2, unsure.contextAt(40_000).set)
        val edited = unsure.replacing(set.copy(winner = 2)).replacing(set.copy(winner = 2))
        assertEquals(listOf(0, 1), edited.contextAt(40_000).wins)
        assertEquals(listOf(1, 0), edited.contextAt(60_000).wins)
        assertEquals(2, edited.contextAt(60_000).set)
        assertEquals(8, ScoreReducer.deriveAt(edited, 60_000).team1Score)
        assertEquals(9, ScoreReducer.deriveAt(edited, 70_000).team1Score)
    }

    @Test fun exportAndProjectRoundTripUseUpcomingMatchOnlyInItsPadding() {
        assertEquals(tracking, ScoreTrackingJson.decodeWire(ScoreTrackingJson.encodeWire(tracking), 90_000))
        val export = ScoreExportSnapshot(
            render = true, scoreTracking = tracking, ignoredIntervals = emptyList(), excludedRallyIds = emptySet(),
            rallyRanges = listOf(ScoreRallyRange(50_000, 57_000, 48_000, 58_000), ScoreRallyRange(60_000, 65_000, 56_000, 66_000)),
            mergedRanges = listOf(ScoreMergedRange(48_000, 66_000)),
        )
        val reopened = requireNotNull(ScoreExportSnapshotJson.decode(ScoreExportSnapshotJson.encode(export), 90_000))
        assertEquals(export, reopened)
        val first = ScoreOverlay.snapshot(reopened.prepared, 56_999)
        assertEquals("Cedar", first.team1Name)
        assertEquals(listOf(1, 0), first.sets)
        val fresh = ScoreOverlay.snapshot(reopened.prepared, 58_000)
        assertEquals("Pine", fresh.team1Name)
        assertEquals(match.style, fresh.style)
        assertEquals(8, fresh.team1Score)
        assertEquals(first, ScoreOverlay.snapshot(reopened.prepared, 56_999))
        val duplicate = tracking.copy(scoreChanges = tracking.scoreChanges + correction.copy(id = "extra"))
        assertNull(ScoreTrackingJson.decodeWire(ScoreTrackingJson.encodeWire(duplicate), 90_000))
    }

    @Test fun savedAppearanceIsFrozenIntoExportWithNoServeMarkers() {
        val seed = EditorSeed("file:///practice.mp4", "Practice", 3_000, 1280, 720, 0,
            listOf(SeedRange(0, 3_000, 1f, id = "r1")), scoreTrackingInitiallyEnabled = true)
        val style = BoardStyle(2, 150, true, listOf(
            "#16324F", "#FFE36B", "#FFD059", "#24163E", "#673AB7", "#FFFFFF", "#0F766E", "#FFF4C2",
        ))
        val start = ScoreChange("start", 0, "match", team1Score = 12, team2Score = 11,
            team1Sets = 1, trackSets = true, team1Name = "Pine", team2Name = "Tide", style = style)
        val original = EditorMath.newDraft(seed)
        val dir = java.nio.file.Files.createTempDirectory("score-export").toFile()
        try {
            val store = EditorDraftStore(dir, seed)
            store.save(original.copy(scoreTracking = original.scoreTracking.replacing(start),
                renderScoreTimeline = false, fadeScoreOverlay = false))
            val saved = (store.load() as EditorDraftLoadResult.Restored).draft
            fun state(draft: EditorDraft) = EditorDerivedState(draft, null, 0, seed.durationMs)
            val editor = state(saved)
            val queued = ScoreExportSnapshotJson.encode(ScoreExportSnapshot(
                render = saved.renderScoreOverlay && saved.scoreTracking.enabled,
                renderPointTimeline = saved.renderScoreTimeline,
                fadeScoreOverlay = saved.fadeScoreOverlay,
                scoreTracking = saved.scoreTracking,
                ignoredIntervals = saved.ignoredIntervals,
                excludedRallyIds = editor.excludedScoreRallyIds,
                rallyRanges = editor.scoreRallyRanges,
                mergedRanges = editor.scoreMergedRanges,
            ))
            val hidden = saved.copy(scoreTracking = saved.scoreTracking.replacing(start.copy(style = style.copy(showSets = false))))
            assertNull(ScoreOverlay.snapshot(state(hidden).preparedScoreOverlay, 0).sets)
            val frozen = requireNotNull(ScoreExportSnapshotJson.decode(queued, seed.durationMs))
            assertTrue(frozen.render)
            val disabled = frozen.copy(scoreTracking = PortableReviewPreferences.toggleScoreboard(saved, false).scoreTracking)
            assertFalse(requireNotNull(ScoreExportSnapshotJson.decode(
                ScoreExportSnapshotJson.encode(disabled), seed.durationMs,
            )).render)
            assertFalse(frozen.renderPointTimeline)
            assertFalse(frozen.fadeScoreOverlay)
            val score = ScoreOverlay.snapshot(frozen.prepared, 1_500)
            assertEquals(ScoreOverlay.snapshot(editor.preparedScoreOverlay, 1_500), score)
            assertEquals("Pine", score.team1Name)
            assertEquals("Tide", score.team2Name)
            assertEquals(12, score.team1Score)
            assertEquals(11, score.team2Score)
            assertEquals(listOf(1, 0), score.sets)
            assertEquals(style, score.style)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun pointTimelineUsesTheActiveMatchColors() {
        val colors = listOf("#112244", "#ffcc77", "#ffcc33", "#331100") + BoardStyle().colors.drop(4)
        val edited = tracking.replacing(match.copy(style = BoardStyle(colors = colors)))
        val prepared = ScoreOverlay.prepare(edited, emptyList(), emptySet(), emptyList())
        assertEquals(ScoreOverlay.TEAM_1_COLOR, ScoreOverlay.snapshot(prepared, 50_000).style.teamColor(ScoreTeamId.TEAM_1))
        val style = ScoreOverlay.snapshot(prepared, 70_000).style
        val winner = ScoreOverlay.pointTimelineSnapshot(prepared, 70_000).points.single().winnerTeamId
        assertEquals(0xff112244L, style.teamColor(winner))
        assertEquals(0xffffcc77L, style.teamText(winner))
        assertEquals(0xffffcc33L, style.teamColor(ScoreTeamId.TEAM_2))
        assertEquals(0xff331100L, style.teamText(ScoreTeamId.TEAM_2))
    }

    @Test fun sizeChangesTextAndBoxesTogetherAndTwoRowsAlign() {
        val sample = ScoreOverlay.snapshot(ScoreOverlay.prepare(tracking, emptyList(), emptySet(), emptyList()), 60_000)
        fun layout(rows: Int, size: Int, width: Int = 1920) =
            ScoreOverlay.layout(width, 1080, sample.copy(style = sample.style.copy(rows = rows, size = size))) { s, px ->
                s.length * px * .5f
            }
        for (rows in 1..2) {
            val small = layout(rows, 75)
            val normal = layout(rows, 100)
            val large = layout(rows, 160)
            for (measure in listOf(ScoreOverlayLayout::fontSize, ScoreOverlayLayout::height, ScoreOverlayLayout::team1Width,
                ScoreOverlayLayout::scoreWidth, ScoreOverlayLayout::setWidth, ScoreOverlayLayout::horizontalPadding)) {
                assertTrue(measure(small) < measure(normal))
                assertTrue(measure(normal) < measure(large))
            }
            assertTrue(layout(rows, 160, 240).width <= 240)
            if (rows == 2) assertEquals(large.team1Width, large.team2Width)
        }
    }

    @Test fun switchSkipsOnlyServeWorkAndPreservesRallyIdentity() {
        val cuts = (0..2).map {
            val start = 10_000L * it
            EditableCut("r$it", start, start + 4_000, start, start + 5_000,
                if (it == 1) .9f else .2f, true, CutOrigin.INFERRED)
        }
        val unresolved = tracking.copy(
            serveMarkers = tracking.serveMarkers.take(3).map { it.copy(side = ServingSide.REVIEW) },
            scoreChanges = listOf(correction),
        )
        val draft = EditorDraft(sourceRevision = "synthetic", updatedAtMs = 0, cuts = cuts,
            reviewedCutIds = setOf("r0", "r1"), scoreTracking = unresolved)
        fun state(d: EditorDraft) = EditorDerivedState(d, null, 0, 90_000)
        val enabled = state(draft)
        assertEquals(3, enabled.reviewAttentionCount)
        val off = PortableReviewPreferences.toggleScoreboard(draft, false)
        assertEquals(listOf("r2"), state(off).rallyQueue.map { it.rallyId })
        assertEquals(enabled.editableRallies, state(off).editableRallies)
        val finished = off.copy(reviewedCutIds = setOf("r0", "r1", "r2"))
        assertEquals(0, state(finished).reviewAttentionCount)
        val restored = PortableReviewPreferences.toggleScoreboard(finished, true)
        assertEquals(3, state(restored).reviewAttentionCount)
        assertTrue(state(restored).rallyQueue.none { it.clipReview })
        val trimmed = EditorMath.alignRallyServeMarkers(restored.copy(cuts = cuts.dropLast(1) + cuts.last().copy(coreStartMs = 21_000L)))
        assertEquals(21_000L, trimmed.scoreTracking.scoreChanges.single().timestampMs)
        assertEquals(21_000L, trimmed.scoreTracking.serveMarkers.last().timestampMs)
    }

    @Test fun portablePreviewPreferenceIsIndependentUntilEnabled() {
        val prefs = JSONObject().put("renderScoreOnPreviewVideo", false).put("unrelated", "keep")
        val ui = JSONObject().put("schemaVersion", 1).put("preferences", prefs)
        val draft = EditorDraft(sourceRevision = "synthetic", updatedAtMs = 0, cuts = emptyList(), scoreTracking = tracking,
            portableUi = ui.toString(), renderScoreOverlay = true)
        assertFalse(PortableReviewPreferences.previewEnabled(draft))
        val enabled = PortableReviewPreferences.toggleScoreboard(PortableReviewPreferences.toggleScoreboard(draft, false), true)
        assertTrue(PortableReviewPreferences.previewEnabled(enabled))
        val exported = PortableReviewPreferences.export(enabled).getJSONObject("preferences")
        assertTrue(exported.getBoolean("renderScoreOnPreviewVideo"))
        assertEquals("keep", exported.getString("unrelated"))
    }
}
