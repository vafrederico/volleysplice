package com.volleycut.nativeanalysis

import android.net.Uri
import android.util.Base64
import androidx.test.platform.app.InstrumentationRegistry
import com.volleycut.nativeanalysis.AnalysisTypes.AnalysisWindow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.opencv.android.OpenCVLoader
import java.util.concurrent.atomic.AtomicBoolean
import java.io.File

class RecordingJoinInstrumentedTest {
    /** Optional local fixtures cut during one rally. Supply document URIs through instrumentation arguments. */
    @Test fun midRallyRestartKeepsOneRallyAndOneServe() {
        val args = InstrumentationRegistry.getArguments()
        val keys = listOf("rallyFirst", "rallyContinuation", "rallyAfterSkip")
        assumeTrue("Supply all three rally clips", keys.all { args.containsKey(it) })
        val (first, continuation, afterSkip) = keys.map { Uri.parse(requireNotNull(args.getString(it))) }
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        check(OpenCVLoader.initLocal())
        for (second in listOf(continuation, afterSkip)) {
            val uri = RecordingTimeline.create(context, listOf(first, second))
            val source = ProjectSource(uri.toString(), "game", -1, -1, "application/vnd.volleysplice.recordings")
            val project = NativeProjectStore.newQueued(source, AnalysisEngine(context).probe(uri))
            val pieces = project.analyzeRecordings(context, AtomicBoolean(),
                AnalysisTypes.ProgressListener { _, _, _ -> }, serving = true)
            val timeline = project.onTimeline(project, pieces)
            val cut = pieces[1].clip.startMs
            val rally = timeline.ranges.single()
            assertTrue(rally.startMs < cut && rally.endMs > cut)
            val serves = requireNotNull(timeline.servingSide)
            assertTrue(serves.hasValidContract())
            assertEquals("R001", serves.candidates.single().id)
        }
    }

    @Test fun audioAfterSilentVideoIsKept() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val files = listOf("overlay-fixture", "draft-recovery-fixture").map { fixture ->
            File.createTempFile("join-mixed", ".mp4", context.cacheDir).apply {
                instrumentation.context.assets.open("$fixture.mp4.b64").use {
                    writeBytes(Base64.decode(it.readBytes(), Base64.DEFAULT))
                }
            }
        }
        try {
            val uris = files.map { Uri.fromFile(it) }
            val timeline = Uri.parse(RecordingTimeline.create(context, uris).toString())
            val marked = RecordingTimeline.create(context, uris, listOf(null, RecordingStart.MATCH))
            assertTrue(marked != timeline)
            assertEquals(RecordingStart.MATCH, RecordingTimeline.parts(marked)[1].startMode)
            val expected = RecordingTimeline.identities(context, marked)
            assertEquals(marked, RecordingTimeline.relink(context, uris.reversed(), expected))
            val joined = AnalysisEngine(context).probe(timeline)
            assertEquals(2.0, joined.durationSeconds(), 0.15)
            assertEquals("audio/mp4a-latm", joined.audioMime())
            val parts = RecordingTimeline.parts(timeline)
            assertEquals(uris, parts.map { it.uri })
            assertEquals(parts[0].endMs, parts[1].startMs)
            val source = NativeProjectStore.source(context, timeline, "game")
            val project = NativeProjectStore.newQueued(source, joined).copy(status = ProjectStatus.READY)
            val editor = readTimelineSource(context, requireNotNull(project.editorSeed()))
            val cut = listOf(FinalCutInterval(parts[1].startMs - 500, parts[1].startMs + 500, listOf("rally")))
            val fcp = editor.render(TimelineFormat.FCPXML, cut)
            assertTrue(fcp.contains("""ref="r2" name="${files[0].name}""""))
            assertTrue(fcp.contains("""ref="r4" name="${files[1].name}""""))
            val xml = editor.render(TimelineFormat.XML, cut)
            assertTrue(xml.contains("""<file id="file-2"><name>${files[1].name}</name>"""))
            assertTrue(xml.contains("""<clipitem id="clip-2-1">"""))
            assertTrue(!xml.contains("""<clipitem id="clip-1-1">"""))
            val boundary = parts[1].startMs / 1000.0
            assertEquals(null, parts[0].window(AnalysisWindow(boundary, boundary + 0.5)))
            val overlap = parts[1].window(AnalysisWindow(boundary - 0.25, boundary + 0.5))!!
            assertEquals(0.0, overlap.start(), 0.001)
            assertEquals(0.5, overlap.end(), 0.001)
        } finally { files.forEach { it.delete() } }
    }

    @Test fun joinedSourcesKeepDurationAndTracks() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val engine = AnalysisEngine(context)
        for (fixture in listOf("overlay-fixture", "draft-recovery-fixture")) {
            val file = File.createTempFile("join-test", ".mp4", context.cacheDir)
            try {
                instrumentation.context.assets.open("$fixture.mp4.b64").use {
                    file.writeBytes(Base64.decode(it.readBytes(), Base64.DEFAULT))
                }
                val source = Uri.fromFile(file)
                val before = engine.probe(source)
                val output = RecordingTimeline.create(context, listOf(source, source))
                val joined = engine.probe(output)
                assertEquals(before.durationSeconds() * 2, joined.durationSeconds(), 0.15)
                assertEquals(before.audioMime(), joined.audioMime())
                assertTrue(file.isFile)
                assertEquals(2, RecordingTimeline.parts(output).size)
            } finally { file.delete() }
        }
    }

    /** A portable project exported after rejecting the opening serve, with the source files detached. */
    @Test fun importedProjectRelinksReversedOriginalsAndKeepsEdits() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(listOf("rallyFeedback", "rallyFirst", "rallyRestartWithLaterPoints").all(args::containsKey))
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val clips = listOf("rallyFirst", "rallyRestartWithLaterPoints").map { Uri.parse(args.getString(it)!!) }
        val data = context.contentResolver.openInputStream(Uri.parse(args.getString("rallyFeedback")!!))!!
            .bufferedReader().use { it.readText() }
        val previous = NativeProjectStore.selectedId(context)
        val previousSeed = EditorProjectStore.load(context)
        val project = ModelFeedbackImporter.import(context, data)
        try {
            fun draft(value: NativeProject) = (EditorDraftStore(context, requireNotNull(value.editorSeed())).load()
                as EditorDraftLoadResult.Restored).draft
            // The picker reloads the saved project list before offering to re-link.
            val reopened = NativeProjectStore.list(context).single { it.id == project.id }
            val before = draft(reopened)
            assertTrue(before.scoreTracking.removedModelMarkerIds.isNotEmpty())
            assertTrue(before.scoreTracking.serveMarkers.isNotEmpty())
            assertEquals(false, NativeProjectStore.sourceAvailable(context, reopened))
            val uri = RecordingTimeline.relink(context, clips.reversed(), reopened.source.recordings)
            NativeProjectStore.relink(context, reopened, NativeProjectStore.source(context, uri, "game"),
                AnalysisEngine(context).probe(uri))
            val restored = requireNotNull(NativeProjectStore.get(context, project.id))
            assertTrue(NativeProjectStore.sourceAvailable(context, restored))
            assertEquals(clips, RecordingTimeline.parts(Uri.parse(restored.source.uri)).map { it.uri })
            val after = draft(restored)
            assertEquals(before.scoreTracking, after.scoreTracking)
            assertEquals(before.reviewedCutIds, after.reviewedCutIds)
            assertEquals(before.cuts, after.cuts)
        } finally {
            NativeProjectStore.delete(context, NativeProjectStore.get(context, project.id) ?: project)
            NativeProjectStore.setSelectedId(context, previous)
            if (previousSeed != null) EditorProjectStore.save(context, previousSeed)
        }
    }

    @Test fun restartKeepsLaterServeDecisionsAfterSaving() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.containsKey("rallyFirst") && args.containsKey("rallyRestartWithLaterPoints"))
        val clips = listOf("rallyFirst", "rallyRestartWithLaterPoints").map { Uri.parse(args.getString(it)!!) }
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        check(OpenCVLoader.initLocal())
        val uri = RecordingTimeline.create(context, clips)
        val source = NativeProjectStore.source(context, uri, "game")
        assertEquals(clips.size, source.recordings.size)
        val relinked = RecordingTimeline.relink(context, clips.reversed(), source.recordings)
        assertEquals(clips, RecordingTimeline.parts(relinked).map { it.uri })
        assertTrue(runCatching { RecordingTimeline.relink(context, listOf(clips.first(), clips.first()), source.recordings) }.isFailure)
        val project = NativeProjectStore.newQueued(source, AnalysisEngine(context).probe(uri))
        val progress = InferenceProgressTracker(true, true, false)
        progress.trackRecordings(project.recordingDurations())
        var previous = 0.0
        var advanced = false
        val pieces = project.analyzeRecordings(context, AtomicBoolean(),
            AnalysisTypes.ProgressListener { stage, fraction, detail ->
                val steps = progress.update(stage, fraction, detail)
                val overall = requireNotNull(progress.recordingProgress)
                assertTrue(overall >= previous)
                if (steps[1].status == InferenceStepStatus.RUNNING &&
                    steps[1].fraction > 0.05 && overall > previous && overall < 1.0) advanced = true
                previous = overall
            }, serving = true)
        val summary = AnalysisRunMeasurements.fromRecordings(pieces)
        assertEquals(pieces.sumOf { it.result.sampleRows().toLong() }, summary.counters["sample_rows"])
        assertTrue(advanced)
        assertEquals(1.0, previous, 0.00001)
        val result = project.copy(status = ProjectStatus.READY).onTimeline(project, pieces)
        val saved = result.copy(servingSideCacheIdentity = ServingSideCache.identity(result))
        val ready = NativeProjectStore.normalizeStored(requireNotNull(NativeProjectStore.decode(
            org.json.JSONObject(NativeProjectStore.encode(saved).toString()))))
        val seed = requireNotNull(ready.editorSeed())
        val draft = EditorMath.newDraft(seed)
        val groups = rallyGroupsForDraft(draft)
        val markers = draft.scoreTracking.serveMarkers
        assertEquals(ServingSideAnalysisStatus.READY, ready.servingSideStatus)
        assertEquals(result.servingSide?.candidates, ready.servingSide?.candidates)
        assertTrue(groups.size >= 3)
        val cut = pieces[1].clip.startMs
        val first = groups.first()
        assertTrue(first.coreStartMs < cut && first.coreEndMs > cut)
        val serve = rallyServeMarkers(first, markers).single()
        val expectedLater = markers.filterNot { it.id == serve.id }
        assertEquals(groups.size - 1, expectedLater.size)
        val edited = draft.copy(reviewedCutIds = first.cutIds,
            scoreTracking = ScoreReducer.removeServe(draft.scoreTracking, serve.id))
        val directory = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "restart").toFile()
        try {
            val store = EditorDraftStore(directory, seed)
            store.save(edited)
            val restored = (store.load() as EditorDraftLoadResult.Restored).draft
            for (review in listOf(edited, restored)) {
                assertEquals(expectedLater, review.scoreTracking.serveMarkers)
                assertTrue(noServeSelected(first, review.scoreTracking, seed.servingSide))
                assertEquals(groups.map { it.cutIds }, rallyGroupsForDraft(review).map { it.cutIds })
                for (group in groups.drop(1)) {
                    val marker = rallyServeMarkers(group, review.scoreTracking.serveMarkers).single()
                    assertEquals(false, noServeSelected(group, review.scoreTracking, seed.servingSide))
                    assertEquals(group.id, marker.rallyId)
                    assertEquals(group.coreStartMs, marker.timestampMs)
                }
            }
        } finally { directory.deleteRecursively() }
    }

}
