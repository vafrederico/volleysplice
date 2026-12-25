package com.volleycut.nativeanalysis

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.nio.file.Path
import java.time.Instant
import java.util.concurrent.TimeUnit

class ServingSidePersistenceTest {
    private fun jointProject(model: String): NativeProject {
        val base = projectFixture()
        val agreement = if (RallyModels.isNeural(model)) "neural" else ProductionEnsemble.BOTH_MODELS
        val old = requireNotNull(base.servingSide)
        val output = old.copy(
            modelId = JOINT_SERVING_MODEL_ID,
            modelFingerprint = JOINT_SERVING_MODEL_FINGERPRINT,
            featureVersion = JOINT_SERVING_FEATURE_VERSION,
            columns = JOINT_SERVING_FEATURE_COLUMNS,
            rawFeatures = DoubleArray(470) { (it - 288) / 91.0 },
            candidates = old.candidates.map { it.copy(agreement = agreement) },
        )
        val project = base.copy(
            roi = AnalysisTypes.Roi(0.0, 0.0, 1.0, 1.0, "Full frame"),
            modelId = model, servingSide = output,
            ranges = base.ranges.map { it.copy(agreement = agreement) },
        )
        return project.copy(servingSideCacheIdentity = ServingSideCache.identity(project))
    }

    @Test
    fun recordingOffsetsSurviveCacheValidationWithoutAcceptingChangedBoundaries() {
        val base = jointProject(RallyModels.RECALL)
        val input = requireNotNull(base.servingSide)
        val cut = base.ranges.single().copy(endMs = 18_123)
        val playlist = base.copy(
            source = base.source.copy(uri = "volleysplice-recordings://local/12998/a/104034/b"),
            media = AnalysisTypes.MediaInfo(117.032, 1920, 1080, 0, "video/avc", "audio/mp4a-latm"),
            analysisWindow = AnalysisTypes.AnalysisWindow(0.0, 117.032),
            ranges = listOf(cut),
        )
        fun restore(end: Double): NativeProject {
            val output = input.copy(candidates = listOf(input.candidates.single().copy(intervalEnd = end)))
            val project = playlist.copy(servingSide = output, servingSideCacheIdentity = ServingSideCache.identity(playlist))
            return NativeProjectStore.normalizeStored(requireNotNull(NativeProjectStore.decode(NativeProjectStore.encode(project))))
        }
        val restored = restore(12.998 + 5.125)
        assertEquals(ServingSideAnalysisStatus.READY, restored.servingSideStatus)
        assertEquals(18.123, requireNotNull(restored.servingSide).candidates.single().intervalEnd, 0.0)
        assertEquals(ServingSideAnalysisStatus.NOT_RUN, restore(18.124).servingSideStatus)
    }

    @Test
    fun fractionalWebBoundsAreCheckedBeforeConversionToNativeMilliseconds() {
        val project = jointProject(RallyModels.RECALL)
        val draft = EditorMath.newDraft(requireNotNull(project.editorSeed()))
        val bundle = ModelFeedbackExporter.createBundle(project, draft, EditorMath.finalIntervals(draft), null, null)
        val inference = bundle.getJSONObject("initialInference")
        val range = inference.getJSONArray("ranges").getJSONObject(0)
        val interval = inference.getJSONObject("servingSide").getJSONArray("candidates").getJSONObject(0)
            .getJSONObject("interval")
        val end = range.getDouble("end") - 0.0004
        range.put("end", end)
        interval.put("end", end)
        val imported = ModelFeedbackImporter.parse(bundle.toString()).project
        assertEquals(project.ranges, imported.ranges)
        assertEquals(project.servingSide!!.candidates, imported.servingSide!!.candidates)
        interval.put("end", end - 0.00001)
        assertTrue(runCatching { ModelFeedbackImporter.parse(bundle.toString()) }.isFailure)
    }

    @Test
    fun jointFeaturesAndEditedMarkersSurviveProjectAndFeedbackForEveryRallyModel() {
        val manifest = Files.readString(repositoryRoot().resolve("models/serving-side/joint-v1/manifest.json"))
        val digest = java.security.MessageDigest.getInstance("SHA-256")
            .digest(manifest.replace("\r\n", "\n").toByteArray())
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        assertEquals(digest, JOINT_SERVING_MODEL_FINGERPRINT)
        for (model in listOf(FeatureSchema.MODEL_ID, RallyModels.F1, RallyModels.RECALL)) {
            val project = jointProject(model)
            val expected = requireNotNull(project.servingSide)
            val original = EditorMath.newDraft(requireNotNull(project.editorSeed()))
            val draft = original.copy(scoreTracking = original.scoreTracking.copy(
                serveMarkers = original.scoreTracking.serveMarkers.map { it.copy(side = ServingSide.FAR) },
            ))
            val bundle = ModelFeedbackExporter.createBundle(project, draft,
                EditorMath.finalIntervals(draft), null, null)
            assertBrowserAccepts(bundle.toString())
            val imported = ModelFeedbackImporter.parse(bundle.toString(), 300)
            assertEquals(ServingSide.FAR, imported.draft.scoreTracking.serveMarkers.single().side)
            for (source in listOf(project, imported.project)) {
                val restored = NativeProjectStore.normalizeStored(requireNotNull(
                    NativeProjectStore.decode(NativeProjectStore.encode(source))))
                val actual = requireNotNull(restored.servingSide)
                assertEquals(expected.modelId, actual.modelId)
                assertEquals(expected.modelFingerprint, actual.modelFingerprint)
                assertEquals(expected.featureVersion, actual.featureVersion)
                assertEquals(470, actual.columns)
                assertEquals(expected.candidates, actual.candidates)
                assertArrayEquals(expected.rawFeatures, actual.rawFeatures, 0.0)
            }
        }
    }

    @Test
    fun jointAndFlightContractsCannotBeInterchangedOrReusedAfterChanges() {
        val project = jointProject(RallyModels.RECALL)
        val joint = requireNotNull(project.servingSide)
        val identity = requireNotNull(project.servingSideCacheIdentity)
        val flight = requireNotNull(projectFixture().servingSide).copy(candidates = joint.candidates)
        val prior = project.copy(servingSide = flight)
        val legacyIdentity = ServingSideCache.identity(prior)
        assertTrue(ServingSideCache.isReusable(legacyIdentity, prior, flight))
        assertFalse(ServingSideCache.isReusable(legacyIdentity, project, joint))
        assertFalse(ServingSideCache.isReusable(identity, prior, flight))
        assertFalse(ServingSideCache.isReusable(identity, project.copy(modelId = RallyModels.F1), joint))
        val oldProject = prior.copy(servingSideCacheIdentity = legacyIdentity)
        val restored = NativeProjectStore.normalizeStored(requireNotNull(
            NativeProjectStore.decode(NativeProjectStore.encode(oldProject))))
        assertEquals(SERVING_SIDE_MODEL_ID, restored.servingSide?.modelId)
        assertEquals(flight.candidates, restored.servingSide?.candidates)
        for (invalid in listOf(
            joint.copy(modelFingerprint = "stale"),
            joint.copy(featureVersion = SERVING_SIDE_FEATURE_VERSION),
            joint.copy(anchorContract = "different"),
            joint.copy(columns = flight.columns, rawFeatures = flight.rawFeatures),
            flight.copy(columns = joint.columns, rawFeatures = joint.rawFeatures),
            joint.copy(rawFeatures = DoubleArray(470) { Double.NaN }),
        )) {
            assertFalse(invalid.isReusableFor(project.ranges, project.modelId))
            assertEquals(null, ServingSideJson.decodeOutput(ServingSideJson.encodeOutput(invalid)))
        }
        val draft = EditorMath.newDraft(requireNotNull(project.editorSeed()))
        val bundle = ModelFeedbackExporter.createBundle(project, draft, EditorMath.finalIntervals(draft), null, null)
        val serving = bundle.getJSONObject("initialInference").getJSONObject("servingSide")
        serving.put("modelFingerprint", "stale")
        assertThrows(IllegalArgumentException::class.java) { ModelFeedbackImporter.decodeServingSide(serving) }
        serving.put("modelFingerprint", JOINT_SERVING_MODEL_FINGERPRINT)
        val shape = serving.getJSONObject("features").getJSONObject("values").getJSONArray("shape")
        shape.put(0, 470).put(1, 1)
        assertThrows(IllegalArgumentException::class.java) { ModelFeedbackImporter.decodeServingSide(serving) }
    }

    @Test
    fun importedNeuralRangeIdsSurviveCachesExportsAndRescoringWithoutLosingCorrections() {
        for (model in listOf(RallyModels.F1, RallyModels.RECALL)) {
            val base = projectFixture()
            val identity = NeuralServingContract.identity(model)
            val id = "neural-alpha"
            val serving = requireNotNull(base.servingSide).let { output -> output.copy(
                modelId = identity.first, modelFingerprint = identity.second,
                candidates = output.candidates.map { it.copy(id = id, agreement = "neural") },
            ) }
            val project = base.copy(modelId = model,
                ranges = base.ranges.map { it.copy(agreement = "neural", id = id) }, servingSide = serving)
            val seed = requireNotNull(project.editorSeed())
            val original = EditorMath.newDraft(seed)
            assertEquals(id, original.cuts.single().id)
            val corrected = original.copy(scoreTracking = original.scoreTracking.copy(
                serveMarkers = original.scoreTracking.serveMarkers.map { it.copy(side = ServingSide.FAR) },
            ))
            val bundle = ModelFeedbackExporter.createBundle(project, corrected,
                EditorMath.finalIntervals(corrected), null, null)
            val imported = ModelFeedbackImporter.parse(bundle.toString(), 300)
            assertEquals(id, imported.project.ranges.single().id)
            assertEquals(id, imported.project.servingSide?.candidates?.single()?.id)
            assertEquals(ServingSide.FAR, imported.draft.scoreTracking.serveMarkers.single().side)
            assertBrowserAccepts(bundle.toString())
            val restored = requireNotNull(NativeProjectStore.decode(NativeProjectStore.encode(imported.project)))
            assertEquals(id, restored.ranges.single().id)
            val restoredSeed = requireNotNull(EditorProjectStore.decode(EditorProjectStore.encode(requireNotNull(restored.editorSeed()))))
            assertEquals(seed.ranges, restoredSeed.ranges)
            // Cache invalidation retains IDs independently of the discarded output.
            val stale = NativeProjectStore.normalizeStored(restored.copy(servingSideCacheIdentity = null))
            assertEquals(null, stale.servingSide)
            assertEquals(id, stale.ranges.single().id)
            val ranges = stale.ranges.map { AnalysisTypes.Interval(it.startMs / 1000.0, it.endMs / 1000.0, it.confidence, it.agreement) }
            val plan = ServingSideInference.framePlan(ranges, 10.0, stale.ranges.map { requireNotNull(it.id) })
            assertEquals(id, plan.candidates.single().id)
            val rescored = serving.copy(candidates = serving.candidates.map { it.copy(side = ServingSide.NEAR) })
            assertEquals(ServingSide.FAR,
                ScoreReducer.seedModelMarkers(imported.draft.scoreTracking, rescored).serveMarkers.single().side)
            val removed = imported.draft.scoreTracking.copy(serveMarkers = emptyList(), removedModelMarkerIds = setOf("serve-$id"))
            assertTrue(ScoreReducer.seedModelMarkers(removed, rescored).serveMarkers.isEmpty())
        }
    }

    @Test
    fun retainedRangeIdsKeepSwitchCandidateIdentityAndRejectDuplicates() {
        val times = DoubleArray(11) { it.toDouble() }
        fun state(model: String) = AnalysisTypes.ProductionStateOutput(model, times, FloatArray(11) { .9f }, FloatArray(11))
        val input = SideSwitchAnalysisInput(
            listOf(AnalysisTypes.Interval(1.0, 3.0, .9f), AnalysisTypes.Interval(6.0, 9.0, .9f)),
            AnalysisTypes.ProductionComponents.empty(), AnalysisTypes.ProductionStateOutputs(
                state(FeatureSchema.ALL_LABELS_V2_MODEL_ID), state(FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID)),
            listOf("neural-alpha", "neural-beta"),
        )
        val runtime = Files.newInputStream(repositoryRoot().resolve("android/app/src/main/assets/$SIDE_SWITCH_RUNTIME_ASSET"))
            .use(SideSwitchRuntimeParser::read)
        val candidate = SideSwitchModelRunner.generateCandidates(input, runtime).single()
        assertEquals("switch:boundary:neural-alpha:neural-beta", candidate.id)
        assertEquals(input.rangeIds, candidate.sourceRangeIds)
        assertEquals(10, SideSwitchModelRunner.stateFeatures(candidate, input).size)
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            ServingSideModelRunner.candidates(listOf(SeedRange(1000, 2000, .9f, id = "duplicate"), SeedRange(3000, 4000, .9f, id = "duplicate")))
        }
    }

    @Test
    fun savedNeuralNotServeIsRecoveredWithoutChangingFeaturesAndFeedbackKeepsItsProvenance() {
        val original = requireNotNull(projectFixture().servingSide)
        val old = original.copy(candidates = original.candidates.map { it.copy(
            agreement = "neural", verdict = ServingSideVerdict.NOT_SERVE,
            serveDecisionSource = ServingSideDecisionSource.NONE,
        ) })
        val restored = requireNotNull(ServingSideJson.decodeOutput(ServingSideJson.encodeOutput(old)))
        assertArrayEquals(old.rawFeatures, restored.rawFeatures, 0.0)
        assertEquals(ServingSideVerdict.REVIEW, restored.candidates.single().verdict)
        assertEquals(ServingSideDecisionSource.NEURAL_RALLY_RECOVERY, restored.candidates.single().serveDecisionSource)
        assertEquals(old.candidates.single().nearProbability, restored.candidates.single().nearProbability, 0.0)
        assertEquals(restored.candidates,
            requireNotNull(ServingSideJson.decodeOutput(ServingSideJson.encodeOutput(restored))).candidates)
    }

    @Test
    fun cacheIdentityInvalidatesEveryInferenceInputExceptEditorIgnoredRanges() {
        val project = projectFixture()
        val identity = ServingSideCache.identity(project)
        val output = requireNotNull(project.servingSide)
        assertTrue(ServingSideCache.isReusable(identity, project, output))
        assertFalse(ServingSideCache.isReusable(identity, project.copy(
            source = project.source.copy(uri = "content://replacement"),
        ), output))
        assertFalse(ServingSideCache.isReusable(identity, project.copy(
            roi = project.roi.let { AnalysisTypes.Roi(it.x() + .01, it.y(), it.width(), it.height(), it.label()) },
        ), output))
        assertFalse(ServingSideCache.isReusable(identity, project.copy(
            analysisWindow = AnalysisTypes.AnalysisWindow(0.5, project.analysisWindow.end()),
        ), output))
        assertFalse(ServingSideCache.isReusable(identity, project.copy(
            ranges = listOf(project.ranges.single().copy(startMs = 1_100)),
        ), output))
        assertFalse(ServingSideCache.isReusable(identity, project, output.copy(modelId = "changed")))
        assertFalse(ServingSideCache.isReusable(identity, project, output.copy(featureVersion = "changed")))
        // Old shared YUV conversion assumed limited-range BT.601 for every input.
        assertFalse(ServingSideCache.isReusable(identity.copy(
            decodeVariant = "shared-gap5-mediacodec-yuv-gray-bgr-v2",
        ), project, output))
        assertEquals(identity, requireNotNull(project.servingSideCacheIdentity))
        val decoded = requireNotNull(NativeProjectStore.decode(NativeProjectStore.encode(project)))
        assertEquals(identity, decoded.servingSideCacheIdentity)
        assertArrayEquals(output.rawFeatures, requireNotNull(decoded.servingSide).rawFeatures, 0.0)
        assertNotNull(NativeProjectStore.normalizeStored(project).servingSide)
        val missingIdentity = NativeProjectStore.normalizeStored(project.copy(
            servingSideCacheIdentity = null,
        ))
        assertEquals(ProjectStatus.READY, missingIdentity.status)
        assertEquals(project.ranges, missingIdentity.ranges)
        assertEquals(null, missingIdentity.servingSide)
        assertEquals(null, NativeProjectStore.normalizeStored(project.copy(
            source = project.source.copy(uri = "content://replacement"),
        )).servingSide)

        // Ignored ranges live only in the editor draft and are deliberately not
        // represented by the serving-side cache identity.
        val ignored = EditorMath.newDraft(requireNotNull(project.editorSeed())).copy(
            ignoredIntervals = listOf(IgnoredSourceInterval("I1", 3_000, 4_000, "camera-gap")),
        )
        assertEquals(identity, ServingSideCache.identity(project))
        assertEquals(1, ignored.ignoredIntervals.size)
    }

    @Test
    fun editListAndFeedbackV3RoundTripServingAndScoreStateWithoutInference() {
        val project = projectFixture()
        val seed = requireNotNull(project.editorSeed())
        val seeded = EditorMath.newDraft(seed)
        val corrected = seeded.scoreTracking.copy(
            team1Name = "Falcons",
            team2Name = "Waves",
            serveMarkers = seeded.scoreTracking.serveMarkers.map {
                it.copy(side = ServingSide.FAR, ignorePreviousPoint = true)
            } + ServeMarker("S001", 8_000, ServingSide.NEAR, ServeMarkerOrigin.MANUAL),
            removedModelMarkerIds = setOf("serve-R999"),
        )
        val draft = seeded.copy(
            updatedAtMs = 1_728_000_000_000,
            scoreTracking = corrected,
            renderScoreOverlay = true,
            renderScoreTimeline = true,
            selectedSuppressionPolicy = SuppressionPolicyEngine.Policy.BALANCED,
            suppressionDecisionOverrides = mapOf("suppression-fixture" to SuppressionDecision.KEEP),
            suppressionScopeOverrides = mapOf("suppression-fixture" to SuppressionScope.VETO_REGION),
        )
        val intervals = EditorMath.finalIntervals(draft, project.suppression)
        val editList = editListJson(seed, draft, intervals)
        assertTrue(editList.getBoolean("renderScoreOverlay"))
        assertTrue(editList.getBoolean("renderScoreTimeline"))
        assertEquals(3, editList.getJSONObject("scoreTracking").getInt("version"))
        assertEquals("Falcons", editList.getJSONObject("scoreTracking").getString("team1Name"))

        val times = project.productionServeOutputs.allLabelsV2().times()
        val analysis = ModelFeedbackAnalysis(
            timestamps = times,
            baseFeatures = FloatArray(times.size * FeatureSchema.BASE.size),
            rallyProbabilities = floatArrayOf(.8f, .7f),
            serveProbabilities = floatArrayOf(.9f, .1f),
            deadStateProbabilities = floatArrayOf(.1f, .2f),
        )
        val bundle = ModelFeedbackExporter.createBundle(
            project, draft, intervals, analysis,
            "sampled-sha256-v1:" + "a".repeat(64),
            Instant.parse("2026-08-22T00:00:00Z"),
        )
        assertEquals(3, bundle.getInt("schemaVersion"))
        assertEquals(
            "float64",
            bundle.getJSONObject("initialInference").getJSONObject("servingSide")
                .getJSONObject("features").getJSONObject("values").getString("dataType"),
        )
        assertEquals(
            SIDE_SWITCH_MODEL_ID,
            bundle.getJSONObject("initialInference").getJSONObject("sideSwitch")
                .getString("modelId"),
        )
        assertEquals(
            3,
            bundle.getJSONObject("corrections").getJSONObject("scoreTracking")
                .getJSONObject("state").getInt("version"),
        )
        assertNotNull(bundle.getJSONObject("corrections").getJSONObject("suppression"))
        assertFalse(bundle.has("renderScoreOverlay"))
        assertBrowserAccepts(bundle.toString())

        val imported = ModelFeedbackImporter.parse(bundle.toString(), 1234)
        assertEquals(ProjectStatus.READY, imported.project.status)
        assertEquals(project.sideSwitchEnabled, imported.project.sideSwitchEnabled)
        assertEquals(project.sideSwitch, imported.project.sideSwitch)
        assertEquals(
            "sampled-sha256-v1:" + "a".repeat(64),
            imported.project.source.sampledFingerprint,
        )
        assertEquals("Falcons", imported.draft.scoreTracking.team1Name)
        assertEquals("Waves", imported.draft.scoreTracking.team2Name)
        assertEquals(SuppressionPolicyEngine.Policy.BALANCED, imported.draft.selectedSuppressionPolicy)
        assertEquals(
            SuppressionDecision.KEEP,
            imported.draft.suppressionDecisionOverrides["suppression-fixture"],
        )
        assertNotNull(imported.project.suppression)
        assertEquals(setOf("serve-R999"), imported.draft.scoreTracking.removedModelMarkerIds)
        assertEquals(draft.renderScoreOverlay, imported.draft.renderScoreOverlay)
        assertEquals(draft.renderScoreTimeline, imported.draft.renderScoreTimeline)
        assertEquals(ServingSide.FAR, imported.draft.scoreTracking.serveMarkers.first().side)
        assertTrue(imported.draft.scoreTracking.serveMarkers.first().ignorePreviousPoint)
        assertArrayEquals(
            requireNotNull(project.servingSide).rawFeatures,
            requireNotNull(imported.project.servingSide).rawFeatures,
            0.0,
        )
        assertArrayEquals(
            project.productionServeOutputs.previousProduction().probabilities(),
            imported.project.productionServeOutputs.previousProduction().probabilities(),
            0f,
        )
        val importedFeatures = requireNotNull(imported.featureCache)
        assertArrayEquals(analysis.timestamps, importedFeatures.timestamps, 0.0)
        assertArrayEquals(analysis.baseFeatures, importedFeatures.baseFeatures, 0f)
        assertEquals(analysis.timestamps.size * FeatureSchema.FRAME.size, importedFeatures.visualFeatures.size)
        assertEquals(analysis.timestamps.size * FeatureSchema.AUDIO.size, importedFeatures.audioFeatures.size)
        assertEquals(
            analysis.timestamps.size * FeatureSchema.BASE.size * FeatureSchema.CONTEXT_OFFSETS_SECONDS.size,
            importedFeatures.contextualFeatures.size,
        )

        val reexported = ModelFeedbackExporter.createBundle(
            imported.project,
            imported.draft,
            EditorMath.finalIntervals(imported.draft, imported.project.suppression),
            importedFeatures.feedbackAnalysis(),
            imported.project.source.sampledFingerprint,
            Instant.parse("2026-08-22T00:01:00Z"),
        )
        assertFalse(reexported.isNull("features"))
        assertFalse(reexported.getJSONObject("initialInference").isNull("suppression"))
        assertNotNull(reexported.getJSONObject("initialInference").getJSONObject("componentServeOutputs"))
        assertEquals(
            bundle.getJSONObject("features").getJSONObject("values").getString("data"),
            reexported.getJSONObject("features").getJSONObject("values").getString("data"),
        )
    }

    private fun assertBrowserAccepts(json: String) {
        val root = repositoryRoot()
        val temporary = Files.createTempFile("volleycut-android-feedback-", ".json")
        try {
            Files.writeString(temporary, json)
            val validator = root.resolve("prod/src/lib/model-feedback-validation.ts").toUri().toString()
            val script = """
                import { readFile } from 'node:fs/promises';
                import { parseModelFeedback } from '$validator';
                parseModelFeedback(JSON.parse(await readFile(process.argv[1], 'utf8')));
            """.trimIndent()
            val process = ProcessBuilder(
                "node", "--experimental-strip-types", "--input-type=module", "--eval", script,
                temporary.toAbsolutePath().toString(),
            ).redirectErrorStream(true).start()
            assertTrue("Browser validator timed out", process.waitFor(20, TimeUnit.SECONDS))
            val output = process.inputStream.bufferedReader().use { it.readText() }
            assertEquals("Browser rejected Android feedback:\n$output", 0, process.exitValue())
        } finally {
            Files.deleteIfExists(temporary)
        }
    }

    private fun repositoryRoot(): Path {
        var current: Path? = Path.of(System.getProperty("user.dir")).toAbsolutePath()
        while (current != null) {
            if (Files.exists(current.resolve("prod/src/lib/model-feedback-validation.ts"))) {
                return current
            }
            current = current.parent
        }
        error("Could not locate repository root")
    }

    private fun projectFixture(): NativeProject {
        val range = SeedRange(1_000, 5_000, .9f, ProductionEnsemble.BOTH_MODELS)
        val times = doubleArrayOf(0.0, 0.25)
        val all = AnalysisTypes.ProductionServeOutput(
            FeatureSchema.ALL_LABELS_V2_MODEL_ID,
            times,
            floatArrayOf(.9f, .1f),
            listOf(AnalysisTypes.Serve(1.0, .9f)),
        )
        val previous = AnalysisTypes.ProductionServeOutput(
            FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID,
            times,
            floatArrayOf(.86f, .2f),
            listOf(AnalysisTypes.Serve(1.0, .86f)),
        )
        val evidenceAll = ServingSideHeadEvidence(
            all.modelId(), .85, .9, 1.0, true, all.detections().single(),
        )
        val evidencePrevious = ServingSideHeadEvidence(
            previous.modelId(), .85, .86, 1.0, true, previous.detections().single(),
        )
        val serving = ServingSideOutput(
            rows = 1,
            rawFeatures = DoubleArray(237) { it / 237.0 },
            candidates = listOf(ServingSideCandidate(
                "R001", 1.0, 1.0, 5.0, ProductionEnsemble.BOTH_MODELS,
                .7, ServingSide.NEAR, ServingSideVerdict.NEAR,
                ServingSideDecisionSource.SERVE_HEAD, emptyList(), evidenceAll, evidencePrevious,
            )),
        )
        val project = NativeProject(
            id = "fixture",
            source = ProjectSource("content://fixture", "fixture.mp4", 10_000, 99, "video/mp4"),
            media = AnalysisTypes.MediaInfo(10.0, 1920, 1080, 0, "video/avc", "audio/mp4a-latm"),
            analysisWindow = AnalysisTypes.AnalysisWindow(0.0, 10.0),
            roi = AnalysisTypes.Roi(0.1, 0.2, 0.8, 0.7, "fixture"),
            status = ProjectStatus.READY,
            ranges = listOf(range),
            productionComponents = AnalysisTypes.ProductionComponents(
                listOf(AnalysisTypes.Interval(1.0, 5.0, .9f, ProductionEnsemble.BOTH_MODELS)),
                listOf(AnalysisTypes.Interval(1.0, 5.0, .8f, ProductionEnsemble.BOTH_MODELS)),
            ),
            productionServeOutputs = AnalysisTypes.ProductionServeOutputs(all, previous),
            productionStateOutputs = AnalysisTypes.ProductionStateOutputs(
                AnalysisTypes.ProductionStateOutput(
                    FeatureSchema.ALL_LABELS_V2_MODEL_ID,
                    times.clone(), floatArrayOf(.8f, .7f), floatArrayOf(.1f, .2f),
                ),
                AnalysisTypes.ProductionStateOutput(
                    FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID,
                    times.clone(), floatArrayOf(.75f, .65f), floatArrayOf(.15f, .25f),
                ),
            ),
            servingSide = serving,
            sideSwitch = SideSwitchModelRunner.emptyOutput(),
            suppression = AnalysisTypes.SuppressionAnalysis(
                FeatureSchema.SUPPRESSION_MODEL_ID,
                FeatureSchema.SUPPRESSION_ARTIFACT_SHA256,
                FeatureSchema.SUPPRESSION_WEIGHTS_SHA256,
                FeatureSchema.SUPPRESSION_DECODER_VERSION,
                floatArrayOf(.2f, .3f),
                listOf(AnalysisTypes.Interval(1.2, 1.5, .7f)),
                listOf(AnalysisTypes.SuppressionSuggestion(
                    "suppression-fixture", "suppression-fixture-1200-1500",
                    1_200, 1_500, .7f,
                    listOf("all-labels-v2:0001:1000:5000"),
                    listOf("conservative", "balanced", "aggressive"),
                )),
            ),
            createdAtMs = 100,
            updatedAtMs = 200,
        )
        return project.copy(servingSideCacheIdentity = ServingSideCache.identity(project))
    }
}
