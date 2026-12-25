package com.volleycut.nativeanalysis

import org.junit.Assert.*
import org.junit.Test

class RallyReviewModelsTest {
    private fun rally(id: String, start: Long, end: Long) = EditableRallyGroup(listOf(
        EditableCut(id, start, end, (start - 2_000).coerceAtLeast(0), end + 2_000, .5f, true, CutOrigin.INFERRED),
    ))

    @Test
    fun nextReviewAfterRemovalFindsOverlappingClipAndServeOnlyReviews() {
        for ((duration, gap) in listOf(1_750L to 3_750L, 1_000L to 750L)) {
            val a = rally("a", 10_000, 10_000 + duration)
            val b = rally("b", a.coreEndMs + gap, 20_000)
            val c = rally("c", 26_000, 30_000)
            val draft = EditorDraft(sourceRevision = "synthetic", updatedAtMs = 0,
                cuts = listOf(a.cuts.single().copy(included = false)) + b.cuts + c.cuts,
                reviewedCutIds = setOf(a.id),
                scoreTracking = ScoreTracking(enabled = true, serveMarkers = listOf(
                    ServeMarker("serve", b.coreStartMs, ServingSide.REVIEW, ServeMarkerOrigin.MODEL, rallyId = b.id),
                )))
            val state = EditorDerivedState(draft, null, 0, 40_000)
            val removed = state.editableRallies.first()
            val next = requireNotNull(nextRallyReview(state.editableRallies, state.rallyQueue, removed, null))
            assertEquals(b.id, next.rallyId)
            assertTrue(next.startMs < removed.keepEndMs)
            assertTrue(next.clipReview)
            assertEquals(setOf("serve"), next.serveIds)
            assertEquals(removed, rallyTimelineContext(state.editableRallies, b, 0, 40_000).previous)

            val kept = EditorDerivedState(draft.copy(reviewedCutIds = setOf(a.id, b.id)), null, 0, 40_000)
            val serveOnly = requireNotNull(nextRallyReview(kept.editableRallies, kept.rallyQueue, removed, null))
            assertEquals(b.id, serveOnly.rallyId)
            assertFalse(serveOnly.clipReview)
            assertEquals(setOf("serve"), serveOnly.serveIds)
        }
    }

    @Test
    fun nextReviewPreservesListOrderAtSharedStartsAndWrapsAcrossOrphanReviews() {
        val rallies = listOf(rally("z", 5_000, 6_000), rally("a", 5_000, 7_000), rally("last", 18_000, 20_000))
        val queue = rallyReviewQueue(rallies, setOf("z", "a", "last"),
            listOf(RallyReviewCleanup("gap", 10_000, 11_000)), emptyList(), emptyList())
        assertEquals(listOf("rally-z", "rally-a", "cleanup-gap", "rally-last"), queue.map { it.key })
        for ((index, stop) in queue.withIndex()) {
            val selected = rallies.firstOrNull { it.id == stop.rallyId }
            assertEquals(queue[(index + 1) % queue.size], nextRallyReview(rallies, queue - stop, selected, stop))
        }
        assertNull(nextRallyReview(rallies, emptyList(), rallies.last(), queue.last()))
    }

    @Test
    fun combinesClipCleanupAndServeDecisionsForTheSameRally() {
        val rally = rally("R1", 5_000, 10_000)
        val queue = rallyReviewQueue(listOf(rally), setOf("R1"),
            listOf(RallyReviewCleanup("cleanup", 6_000, 8_000)),
            listOf(ServeMarker("serve", 5_000, ServingSide.REVIEW, ServeMarkerOrigin.MODEL, rallyId = "R1")), emptyList())
        assertEquals(1, queue.size)
        assertTrue(queue.single().clipReview)
        assertEquals(setOf("cleanup"), queue.single().cleanupIds)
        assertEquals(setOf("serve"), queue.single().serveIds)
        assertEquals("R1", queue.single().rallyId)
    }

    @Test
    fun keepsOrphanEvidenceAndOrdersItChronologically() {
        val queue = rallyReviewQueue(listOf(rally("R1", 10_000, 15_000)), setOf("R1"),
            listOf(RallyReviewCleanup("cleanup", 1_000, 2_000)),
            listOf(ServeMarker("serve", 20_000, ServingSide.REVIEW, ServeMarkerOrigin.MANUAL)), emptyList())
        assertEquals(listOf("cleanup-cleanup", "rally-R1", "serve-serve"), queue.map { it.key })
        assertNull(queue.first().rallyId)
        assertNull(queue.last().rallyId)
    }

    @Test
    fun ignoredEvidenceAndResolvedServesDoNotCreateReviewStops() {
        val queue = rallyReviewQueue(listOf(rally("R1", 5_000, 7_000)), setOf("R1"),
            listOf(RallyReviewCleanup("cleanup", 4_000, 6_000)), listOf(
                ServeMarker("review", 5_000, ServingSide.REVIEW, ServeMarkerOrigin.MANUAL),
                ServeMarker("resolved", 15_000, ServingSide.NEAR, ServeMarkerOrigin.MANUAL),
            ), listOf(IgnoredSourceInterval("ignored", 3_000, 9_000, "non-game")))
        assertTrue(queue.isEmpty())
    }

    @Test
    fun serveIdentityWinsOverOverlappingPadding() {
        val rallies = listOf(rally("R1", 5_000, 8_000), rally("R2", 9_000, 12_000))
        val marker = ServeMarker("serve", 8_000, ServingSide.REVIEW, ServeMarkerOrigin.MODEL, rallyId = "R2")
        assertEquals("R2", rallyReviewQueue(rallies, emptySet(), emptyList(), listOf(marker), emptyList()).single().rallyId)
        assertEquals(listOf(marker), rallyServeMarkers(rallies[1], listOf(marker)))
        assertTrue(rallyServeMarkers(rallies[0], listOf(marker)).isEmpty())
    }

    @Test
    fun gapNavigationNeverSelectsAPrecedingRally() {
        val rallies = listOf(rally("R1", 5_000, 8_000), rally("R2", 15_000, 18_000))
        assertEquals("R1", rallyAtTime(rallies, 7_000)?.id)
        assertNull(rallyAtTime(rallies, 12_000))
        assertNull(rallyAtTime(rallies, 20_000))
    }

    @Test
    fun retainsMultipleServingDecisionsAtOneStop() {
        val rally = rally("R1", 5_000, 12_000)
        val markers = listOf(5_000L, 10_000L).mapIndexed { index, time ->
            ServeMarker("serve-$index", time, ServingSide.REVIEW, ServeMarkerOrigin.MANUAL)
        }
        assertEquals(setOf("serve-0", "serve-1"),
            rallyReviewQueue(listOf(rally), emptySet(), emptyList(), markers, emptyList()).single().serveIds)
    }

    @Test
    fun directBoundsKeepHalfASecondAndRespectTheSourceWindow() {
        assertEquals(1_000L, rallyBoundaryValue("start", -1_000, 2_000, 4_000, 1_000, 8_000))
        assertEquals(3_500L, rallyBoundaryValue("start", 6_000, 2_000, 4_000, 1_000, 8_000))
        assertEquals(2_500L, rallyBoundaryValue("end", 1_000, 2_000, 4_000, 1_000, 8_000))
        assertEquals(8_000L, rallyBoundaryValue("end", 9_000, 2_000, 4_000, 1_000, 8_000))
    }

    @Test
    fun missingRallyUsesExactMarksAndRejectsCrossingRalliesOrIgnoredFootage() {
        val occupied = listOf(2_000L to 5_000L, 12_000L to 15_000L, 18_000L to 20_000L)
        assertEquals(MissingRallyRange(6_000, 9_000), missingRallyRange(6_000, 9_000, 0, 20_000, occupied))
        assertEquals(MissingRallyRange(5_000, 12_000), missingRallyRange(5_000, 12_000, 0, 20_000, occupied))
        assertEquals(MissingRallyRange(0, 2_000), missingRallyRange(0, 2_000, 0, 20_000, occupied))
        assertNull(missingRallyRange(3_000, 9_000, 0, 20_000, occupied))
        assertNull(missingRallyRange(9_000, 16_000, 0, 20_000, occupied))
        assertNull(missingRallyRange(5_200, 9_000, 0, 20_000, occupied + (7_000L to 8_000L)))
        assertNull(missingRallyRange(9_000, 6_000, 0, 20_000, occupied))
        assertNull(missingRallyRange(6_000, 6_499, 0, 20_000, occupied))
        assertEquals(MissingRallyRange(6_000, 6_500), missingRallyRange(6_000, 6_500, 0, 20_000, occupied))
        assertNull(missingRallyRange(-1, 1_000, 0, 20_000, occupied))
        assertNull(missingRallyRange(15_000, 20_001, 0, 20_000, occupied))
    }

    @Test
    fun sourceTimelineContinuesChronologicallyInTwoEqualColumns() {
        listOf(20_000L, 20_001L, 834_000L).forEach { duration ->
            val columns = rallySourceTimelineColumns(5_000, 5_000 + duration)
            assertEquals(2, columns.size)
            assertEquals(5_000L, columns.first().startMs)
            assertEquals(5_000 + duration, columns.last().endMs)
            assertEquals(columns.first().endMs, columns.last().startMs)
            assertEquals(columns.first().endMs, RallyTimelineScale(columns.first()).time(1f))
            assertEquals(columns.last().startMs, RallyTimelineScale(columns.last()).time(0f))
            assertTrue(kotlin.math.abs((columns[0].endMs - columns[0].startMs) -
                (columns[1].endMs - columns[1].startMs)) <= 1)
        }
        assertTrue(rallySourceTimelineColumns(5_000, 5_000).isEmpty())
    }

    @Test
    fun missingTimelineRowsCoverTheGameWithAConsistentScaleAndNoGaps() {
        listOf(20_000L, 180_000L, 834_000L).forEach { duration ->
            val rows = missingRallyTimelineRows(5_000, 5_000 + duration)
            assertEquals(3, rows.size)
            assertEquals(5_000L, rows.first().startMs)
            assertEquals(5_000 + duration, rows.last().endMs)
            rows.zipWithNext().forEach { (a, b) -> assertEquals(a.endMs, b.startMs) }
            val lengths = rows.map { it.endMs - it.startMs }
            assertTrue(lengths.max() - lengths.min() <= 1)
        }
        assertTrue(missingRallyTimelineRows(5_000, 5_000).isEmpty())
    }

    @Test
    fun gapBrowsingUsesDistanceToIntervalsWithoutSelectingOne() {
        val rallies = listOf(rally("R1", 5_000, 8_000), rally("R2", 15_000, 18_000))
        assertEquals(1, nearestRallyIndex(rallies, 12_000))
        assertNull(rallyAtTime(rallies, 12_000))
        assertEquals(-1, nearestRallyIndex(emptyList(), 13_000))
    }

    @Test
    fun focusedContextIncludesAdjacentRalliesRegardlessOfExportState() {
        val previous = rally("R1", 5_000, 8_000)
        val removed = rally("R2", 15_000, 18_000).let { r -> r.copy(cuts = r.cuts.map { it.copy(included = false) }) }
        val selected = rally("R3", 25_000, 30_000)
        val suppressed = rally("R4", 35_000, 40_000)
        val next = rally("R5", 50_000, 56_000)
        val context = rallyTimelineContext(listOf(previous, removed, selected, suppressed, next), selected, 0, 90_000)
        assertEquals(removed, context.previous)
        assertEquals(suppressed, context.next)
        assertEquals(DetailWindow(11_000, 44_000), context.window)
    }

    @Test
    fun focusedContextClipsToTheGameAndIgnoresRalliesOutsideIt() {
        val selected = rally("R2", 25_000, 30_000)
        val context = rallyTimelineContext(listOf(rally("R1", 5_000, 8_000), selected, rally("R3", 50_000, 56_000)),
            selected, 11_000, 55_000)
        assertNull(context.previous)
        assertEquals("R3", context.next?.id)
        assertEquals(DetailWindow(11_000, 55_000), context.window)
    }

    @Test
    fun longBreaksKeepTheirActualDurationBesideRemovedRallies() {
        val previous = rally("R1", 5_000, 8_000)
        val removed = rally("R2", 1_790_000, 1_795_000).let { r ->
            r.copy(cuts = r.cuts.map { it.copy(included = false) })
        }
        val selected = rally("R3", 1_800_000, 1_805_000)
        val next = rally("R4", 3_600_000, 3_605_000)
        val context = rallyTimelineContext(listOf(previous, removed, selected, next), selected, 0, 3_700_000)
        assertEquals(removed, context.previous)
        assertEquals(next, context.next)
        assertEquals(DetailWindow(0, 3_609_000), context.window)
        val scale = RallyTimelineScale(context.window)
        val duration = context.window.endMs - context.window.startMs
        assertEquals(5_000f / duration, scale.fraction(selected.coreEndMs) - scale.fraction(selected.coreStartMs), .000001f)
        assertEquals(1_795_000f / duration, scale.fraction(next.coreStartMs) - scale.fraction(selected.coreEndMs), .000001f)
    }

    @Test
    fun shortRalliesKeepTheirSurroundingSourceContext() {
        val selected = rally("R2", 25_000, 25_500)
        val context = rallyTimelineContext(listOf(rally("R1", 1_000, 4_000), selected,
            rally("R3", 60_000, 65_000)), selected, 0, 70_000)
        assertEquals(DetailWindow(0, 69_000), context.window)
    }

    @Test
    fun shortCorePaddingIsShownInFullWithoutZoomingAwayItsContext() {
        listOf(500L to 10_000L, 100L to 2_000L).forEach { (duration, padding) ->
            val selected = rally("R1", 25_000, 25_000 + duration).let { r ->
                r.copy(cuts = r.cuts.map { it.copy(keepStartMs = 25_000 - padding, keepEndMs = 25_000 + duration + padding) })
            }
            val context = rallyTimelineContext(listOf(selected), selected, 0, 60_000)
            assertTrue(context.window.startMs <= selected.keepStartMs)
            assertTrue(context.window.endMs >= selected.keepEndMs)
            assertTrue(context.window.startMs <= selected.coreStartMs - 8_000)
            assertTrue(context.window.endMs >= selected.coreEndMs + 8_000)
        }
    }

    @Test
    fun equalDistancesAlwaysMeanEqualTimeInRalliesAndGaps() {
        listOf(100L, 500L, 5_000L).forEach { duration ->
            val selected = rally("R2", 25_000, 25_000 + duration)
            val rallies = listOf(rally("R1", 1_000, 4_000), selected, rally("R3", 60_000, 65_000))
            val scale = RallyTimelineScale(rallyTimelineContext(rallies, selected, 0, 70_000).window)
            (0..100).forEach { step ->
                val fraction = step / 100f
                val expectedTime = scale.startMs + step * (scale.endMs - scale.startMs) / 100
                assertTrue("Uniform spacing at $fraction", kotlin.math.abs(expectedTime - scale.time(fraction)) <= 1)
                val time = scale.time(fraction)
                assertTrue("Source-time round trip at $time", kotlin.math.abs(scale.time(scale.fraction(time)) - time) <= 2)
            }
            val second = 1_000f / (scale.endMs - scale.startMs)
            listOf(2_000L, 12_000L, 25_000L, 60_000L).forEach { time ->
                assertEquals("One second has the same width in every part of the timeline", second,
                    scale.fraction(time + 1_000) - scale.fraction(time), .000001f)
            }
            assertEquals(scale.startMs, scale.time(-1f))
            assertEquals(scale.endMs, scale.time(2f))
        }
    }

    @Test
    fun selectedCoreIsCenteredWithUnequalNeighbourGapsAndPadding() {
        val previous = rally("R1", 20_000, 25_000)
        val selected = rally("R2", 50_000, 55_000).let { r ->
            r.copy(cuts = r.cuts.map { it.copy(keepStartMs = 43_000, keepEndMs = 56_000) })
        }
        val next = rally("R3", 62_000, 67_000)
        val context = rallyTimelineContext(listOf(previous, selected, next), selected, 0, 120_000)
        assertEquals(DetailWindow(16_000, 89_000), context.window)
        val scale = RallyTimelineScale(context.window)
        assertEquals(.5f, scale.fraction((selected.coreStartMs + selected.coreEndMs) / 2), .000001f)
        assertTrue(context.window.startMs <= previous.keepStartMs)
        assertTrue(context.window.endMs >= next.keepEndMs)
        assertEquals(scale.fraction(51_000) - scale.fraction(50_000),
            scale.fraction(31_000) - scale.fraction(30_000), .000001f)
    }

    @Test
    fun centeringWorksWithOnlyOneNeighbourOnEitherSide() {
        val previous = rally("R1", 20_000, 25_000)
        val selected = rally("R2", 50_000, 55_000)
        val next = rally("R3", 80_000, 85_000)
        listOf(listOf(previous, selected), listOf(selected, next)).forEach { rallies ->
            val window = rallyTimelineContext(rallies, selected, 0, 120_000).window
            assertEquals(.5f, RallyTimelineScale(window).fraction(52_500), .000001f)
        }
    }

    private fun mergeFixture(): EditorDraft = EditorDraft(sourceRevision = "synthetic", updatedAtMs = 0,
        cuts = rally("A", 10_000, 15_000).cuts + rally("B", 22_000, 25_000).cuts,
        reviewedCutIds = setOf("A", "B"), joinGapMs = 3_000)

    @Test
    fun notAServePreservesReviewedRallyNumbersWhenPaddingOverlaps() {
        val tracking = ScoreTracking(enabled = true, serveMarkers = listOf(
            ServeMarker("serve-B", 22_000, ServingSide.REVIEW, ServeMarkerOrigin.MODEL, rallyId = "B")))
        val draft = EditorMath.setCoreEnd(mergeFixture(), "A", 16_000, 60_000).copy(scoreTracking = tracking)
        val before = rallyGroupsForDraft(draft)
        val removed = ScoreReducer.removeServe(tracking, "serve-B")
        assertEquals(listOf("A", "B"), before.map { it.id })
        assertEquals(before, rallyGroupsForDraft(draft.copy(scoreTracking = removed)))
        assertEquals(false, noServeSelected(before.last(), ScoreTracking(), null))
        assertEquals(true, noServeSelected(before.last(), removed, null))
        assertEquals(false, noServeSelected(before.first(), removed, null))
    }

    @Test
    fun endingTrimResolvesTheNewMergedGroupBeforeClamping() {
        val initial = mergeFixture()
        assertEquals(2, rallyGroupsForDraft(initial).size)
        val updated = EditorMath.setCoreEnd(initial, "A", 16_000, 60_000)
        val selected = rallyGroupsForDraft(updated).single { "A" in it.cutIds }
        assertEquals(setOf("A", "B"), selected.cutIds)
        assertEquals(23_000L, 23_000L.coerceIn(selected.keepStartMs, selected.keepEndMs))
    }

    @Test
    fun startingTrimResolvesTheNewMergedGroupBeforeClamping() {
        val updated = EditorMath.setCoreStart(mergeFixture(), "B", 21_000, 0)
        val selected = rallyGroupsForDraft(updated).single { "B" in it.cutIds }
        assertEquals(setOf("A", "B"), selected.cutIds)
        assertEquals(12_000L, 12_000L.coerceIn(selected.keepStartMs, selected.keepEndMs))
    }

    @Test
    fun serveAndPendingReviewBoundariesStillSeparateTrimGroups() {
        val joined = EditorMath.setCoreEnd(mergeFixture(), "A", 16_000, 60_000)
        assertEquals(2, rallyGroupsForDraft(joined.copy(reviewedCutIds = emptySet())).size)
        val separated = joined.copy(scoreTracking = ScoreTracking(enabled = true, serveMarkers = listOf(
            ServeMarker("serve", 22_000, ServingSide.NEAR, ServeMarkerOrigin.MANUAL, rallyId = "B"))))
        val selected = rallyGroupsForDraft(separated).single { "A" in it.cutIds }
        assertEquals(setOf("A"), selected.cutIds)
        assertEquals(18_000L, 23_000L.coerceIn(selected.keepStartMs, selected.keepEndMs))
    }

    @Test
    fun aRemovedSelectionRemainsEditableWithoutNeighbours() {
        val selected = rally("R1", 25_000, 30_000).let { r -> r.copy(cuts = r.cuts.map { it.copy(included = false) }) }
        val context = rallyTimelineContext(listOf(selected), selected, 20_000, 35_000)
        assertNull(context.previous)
        assertNull(context.next)
        assertEquals(DetailWindow(20_000, 35_000), context.window)
    }
}
