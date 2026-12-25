package com.volleycut.nativeanalysis

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ProjectAnalysisServiceTest {
    @Test fun recordingProgressTracksEachFileAndWeightsOnlyTheSelectedTime() {
        for (core in listOf(true, false)) {
            var now = 0L
            val tracker = InferenceProgressTracker(core, true, false) { now }
            tracker.trackRecordings(listOf(13.0, 104.0))
            tracker.update("opening", 0.0, "Starting")
            now += 1_000_000_000
            val finished = tracker.update("complete", 1.0, "First done")
            assertEquals(InferenceStepStatus.COMPLETE, finished.first().status)
            assertEquals(InferenceStepStatus.PENDING, finished.last().status)
            assertEquals(13.0 / 117.0, tracker.recordingProgress!!, 1e-9)
            tracker.update("opening", 0.0, "Opening recording")
            val halfway = tracker.update("video", 0.5, "Scanning")
            assertEquals(InferenceStepStatus.RUNNING, halfway.last().status)
            assertEquals("Video 2 of 2", halfway.last().label)
            assertTrue(halfway.last().fraction > 0.0 && halfway.last().fraction < 1.0)
            val overall = tracker.recordingProgress!!
            assertTrue(overall > 13.0 / 117.0 && overall < 1.0)
            tracker.update("video", 0.1, "Late callback")
            assertEquals(overall, tracker.recordingProgress!!, 0.0)
            now += 2_000_000_000
            val done = tracker.update("complete", 1.0, "Second done")
            assertTrue(done.all { it.status == InferenceStepStatus.COMPLETE })
            assertEquals(listOf(1000.0, 2000.0), done.map { it.elapsedMilliseconds })
            assertEquals(1.0, tracker.recordingProgress!!, 0.0)
        }
    }

    @Test
    fun preparationIsIndeterminateUntilFrameScanningStarts() {
        val tracker = InferenceProgressTracker(true, false, false)
        val opening = tracker.update("opening", 1.0, "Checking cached features").first()
        assertEquals("Preparing video", opening.label)
        assertEquals(InferenceStepStatus.RUNNING, opening.status)
        assertTrue(opening.indeterminate)
        assertEquals(0.0, opening.fraction, 0.0)
        val setup = tracker.update("video-preparing", 0.0, "Reading video timestamps")
        assertEquals(setup, InferenceStepMeasurementsJson.decode(InferenceStepMeasurementsJson.encode(setup)))
        assertTrue(projectCreationNotificationStage("video-preparing", 0.0, false).indeterminate)
        assertEquals(0.02, projectCreationOverallProgress("video-preparing", 0.0, false), 0.0)
        val indexing = tracker.update("video-indexing", .6, "Reading timestamps")
        assertEquals("Preparing video", indexing.first().label)
        assertEquals(.6, requireNotNull(indexing.first().preparationFraction), 0.0)
        assertEquals(0.0, indexing.first().fraction, 0.0)
        assertFalse(indexing.first().indeterminate)
        assertEquals(indexing, InferenceStepMeasurementsJson.decode(InferenceStepMeasurementsJson.encode(indexing)))
        assertEquals(60, projectCreationNotificationStage("video-indexing", .6, false).progressPercent)
        assertEquals(0.02, projectCreationOverallProgress("video-indexing", .6, false), 0.0)
        assertEquals(InferenceStepStatus.RUNNING, tracker.update("video-indexing", 1.0, "Timestamps ready").first().status)
        assertTrue(tracker.update("video-preparing", 0.0, "Starting decoder").first().indeterminate)
        val scanning = tracker.update("video", .1, "Scanning frames").first()
        assertEquals("Scanning video", scanning.label)
        assertFalse(scanning.indeterminate)
        assertEquals(null, scanning.preparationFraction)
        assertEquals(.1, scanning.fraction, 0.0)
        assertFalse(projectCreationNotificationStage("video", .1, false).indeterminate)
        assertFalse(tracker.update("complete", 1.0, "Ready").first().indeterminate)
    }

    @Test
    fun projectNotificationShowsOnlyFilenameAndSpeedMeasurements() {
        val stats = AnalysisTypes.PerformanceStats(
            100,
            200,
            300,
            25.0,
            10.0,
            12.5,
            1.25,
            65.0,
            1L,
            2L,
        )

        assertEquals(
            "match.mp4 · 12.5 fps · 1.25x realtime · ETA 1m 5s",
            projectInferenceNotificationDetail("match.mp4", stats),
        )
        assertEquals(
            "match.mp4 · 50% · 12.5 fps · 1.25x realtime · ETA 1m 5s",
            projectInferenceNotificationDetail("match.mp4", stats, 50),
        )
        assertEquals("match.mp4", projectInferenceNotificationDetail("match.mp4", null))
    }

    @Test
    fun projectCreationProgressAdvancesAcrossPipelineStages() {
        assertEquals(0.22, projectCreationOverallProgress("video", 0.5, true), 0.0001)
        assertEquals(0.42, projectCreationOverallProgress("audio", 0.0, true), 0.0001)
        assertEquals(0.70, projectCreationOverallProgress("serving-side-frames", 0.0, true), 0.01)
        assertEquals(0.898, projectCreationOverallProgress("serving-side-frames", 0.8, true), 0.0001)
        assertEquals(1.0, projectCreationOverallProgress("complete", 1.0, true), 0.0001)
    }

    @Test
    fun projectCreationWithoutServingSideUsesTheFullProgressRange() {
        assertEquals(0.65, projectCreationOverallProgress("audio", 0.0, false), 0.0001)
        assertEquals(0.99, projectCreationOverallProgress("inference", 1.0, false), 0.0001)
        assertEquals(0.99, projectCreationOverallProgress("serving-side", 1.0, false), 0.0001)
    }

    @Test
    fun servingSideProgressDoesNotResetBetweenFrameSamplingAndFeatureExtraction() {
        assertEquals(0.42, servingSideOverallProgress("serving-side-frames", 0.5), 0.0001)
        assertEquals(0.82, servingSideOverallProgress("serving-side-frames", 1.0), 0.0001)
        assertEquals(0.65, servingSideOverallProgress("serving-side-features", 0.0), 0.0001)
        assertEquals(0.71, servingSideOverallProgress("serving-side-features", 0.5), 0.0001)
        assertEquals(0.77, servingSideOverallProgress("serving-side", 1.0), 0.0001)
        assertEquals(0.88, servingSideOverallProgress("side-switch-features", 0.5), 0.0001)
        assertEquals(1.0, servingSideOverallProgress("side-switch", 1.0), 0.0001)
    }

    @Test
    fun notificationProgressTracksEachEnabledStepIndependently() {
        val video = projectCreationNotificationStage("video", 0.5, true)
        assertEquals("Video analysis (1/3)", video.title)
        assertEquals(50, video.progressPercent)

        val audio = projectCreationNotificationStage("audio", 0.5, true)
        assertEquals("Audio analysis (2/3)", audio.title)
        assertEquals(40, audio.progressPercent)
        assertEquals(85, projectCreationNotificationStage("normalizing", 0.5, true).progressPercent)
        assertEquals(95, projectCreationNotificationStage("inference", 0.5, true).progressPercent)

        val serving = projectCreationNotificationStage("serving-side-features", 0.5, true)
        assertEquals("Score tracking analysis (3/3)", serving.title)
        assertEquals(71, serving.progressPercent)

        val withoutServing = projectCreationNotificationStage("audio", 1.0, false)
        assertEquals("Audio analysis (2/2)", withoutServing.title)
        assertEquals(80, withoutServing.progressPercent)
    }

    @Test
    fun laterStagesReportTheirOwnProgressSpeedAndEta() {
        var now = 0L
        val tracker = NotificationStageSpeedTracker { now }

        assertEquals(
            "match.mp4 · 0% · measuring speed",
            tracker.detail("match.mp4", "2/3", 0.0),
        )
        now = 2_000_000_000L
        assertEquals(
            "match.mp4 · 40% · 20.0%/s · ETA 3s",
            tracker.detail("match.mp4", "2/3", 0.4),
        )
        assertEquals(
            "match.mp4 · 1% · measuring speed",
            tracker.detail("match.mp4", "3/3", 0.01),
        )
        now = 4_000_000_000L
        assertEquals(
            "match.mp4 · 42% · 20.5%/s · ETA 3s",
            tracker.detail("match.mp4", "3/3", 0.42),
        )
    }

    @Test
    fun callbackUpdatesAreRateLimitedButStagesAndCompletionRemainImmediate() {
        var now = 0L
        val throttle = CallbackEmissionThrottle(500_000_000L) { now }

        assertTrue(throttle.shouldEmit("specialist-frames", 0.0))
        now = 100_000_000L
        assertFalse(throttle.shouldEmit("specialist-frames", 0.1))
        now = 200_000_000L
        assertTrue(throttle.shouldEmit("serving-side-features", 0.0))
        now = 300_000_000L
        assertTrue(throttle.shouldEmit("serving-side-features", 1.0))
        now = 350_000_000L
        assertFalse(throttle.shouldEmit("serving-side-features", 1.0))
        now = 900_000_000L
        assertTrue(throttle.shouldEmit("serving-side-features", 1.0))
    }

    @Test
    fun liveInferenceMeasurementsFollowTheProductionStepOrder() {
        var now = 0L
        val tracker = InferenceProgressTracker(
            includeCore = true,
            includeServingSide = true,
            includeSideSwitch = true,
            nanoTime = { now },
        )

        tracker.update("video", 0.25, "Generating visual features")
        now = 2_000_000_000L
        val audio = tracker.update("audio", 0.5, "Generating audio features")
        assertEquals(listOf("video", "audio", "rally", "serving-side", "side-switch"), audio.map { it.id })
        assertEquals(
            listOf(
                "Scanning video",
                "Listening for play",
                "Finding rallies",
                "Finding serve markers",
                "Finding team switches",
            ),
            audio.map { it.label },
        )
        assertEquals(InferenceStepStatus.COMPLETE, audio[0].status)
        assertEquals(2_000.0, audio[0].elapsedMilliseconds, 0.001)
        assertEquals(InferenceStepStatus.RUNNING, audio[1].status)
        assertEquals(0.5, audio[1].fraction, 0.001)

        now = 3_000_000_000L
        val scoreFrames = tracker.update("specialist-frames", 0.5, "Shared score frames")
        assertEquals(InferenceStepStatus.COMPLETE, scoreFrames[1].status)
        assertEquals(InferenceStepStatus.COMPLETE, scoreFrames[2].status)
        assertEquals(InferenceStepStatus.RUNNING, scoreFrames[3].status)
        assertEquals(0.365, scoreFrames[3].fraction, 0.001)

        val decoded = InferenceStepMeasurementsJson.decode(
            InferenceStepMeasurementsJson.encode(scoreFrames),
        )
        assertEquals(scoreFrames, decoded)
    }

    @Test
    fun scoreOnlyMeasurementsOmitDisabledTeamSwitchStep() {
        val tracker = InferenceProgressTracker(
            includeCore = false,
            includeServingSide = true,
            includeSideSwitch = false,
        )

        val steps = tracker.update("score-specialists", 0.0, "Loading serving-side model")
        assertEquals(listOf("serving-side"), steps.map { it.id })
        assertEquals(InferenceStepStatus.RUNNING, steps.single().status)
    }
}
