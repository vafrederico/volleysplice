package com.volleycut.nativeanalysis

import android.content.Context
import android.database.Cursor
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

internal enum class ProjectStatus(val wireName: String) {
    QUEUED("queued"),
    ANALYZING("analyzing"),
    READY("ready"),
    ERROR("error");

    companion object {
        fun fromWireName(value: String) = entries.firstOrNull { it.wireName == value }
    }
}

internal enum class ServingSideAnalysisStatus(val wireName: String) {
    DISABLED("disabled"),
    NOT_RUN("not-run"),
    QUEUED("queued"),
    ANALYZING("analyzing"),
    READY("ready"),
    ERROR("error");

    companion object {
        fun fromWireName(value: String) = entries.firstOrNull { it.wireName == value }
    }
}

internal data class ProjectSource(
    val uri: String,
    val name: String,
    val size: Long,
    val lastModified: Long,
    val mimeType: String,
    val sampledFingerprint: String? = null,
    val recordings: List<RecordingIdentity> = emptyList(),
)

internal data class NativeProject(
    val id: String,
    val source: ProjectSource,
    /** Original source identity retained only while a re-linked project still uses its old cache. */
    val featureCacheSource: ProjectSource? = null,
    val media: AnalysisTypes.MediaInfo,
    val analysisWindow: AnalysisTypes.AnalysisWindow = AnalysisTypes.AnalysisWindow.full(media.durationSeconds()),
    val roi: AnalysisTypes.Roi,
    /** False only when recovering saved output without its original input geometry. */
    val analysisRoiKnown: Boolean = true,
    val audioExtractorVersion: String = NativeFeatureCache.AUDIO_EXTRACTOR_VERSION,
    val visualExtractorVersion: String = NativeFeatureCache.VISUAL_EXTRACTOR_VERSION,
    val status: ProjectStatus,
    val ranges: List<SeedRange> = emptyList(),
    val productionComponents: AnalysisTypes.ProductionComponents =
        AnalysisTypes.ProductionComponents.empty(),
    val productionServeOutputs: AnalysisTypes.ProductionServeOutputs =
        AnalysisTypes.ProductionServeOutputs.empty(),
    val productionStateOutputs: AnalysisTypes.ProductionStateOutputs =
        AnalysisTypes.ProductionStateOutputs.empty(),
    val servingSide: ServingSideOutput? = null,
    val sideSwitch: SideSwitchOutput? = null,
    val servingSideStatus: ServingSideAnalysisStatus = ServingSideAnalysisStatus.NOT_RUN,
    val servingSideCacheIdentity: ServingSideCacheIdentity? = null,
    val servingSideError: String? = null,
    val sideSwitchError: String? = null,
    val sideSwitchEnabled: Boolean = false,
    val suppression: AnalysisTypes.SuppressionAnalysis? = null,
    val modelId: String = FeatureSchema.MODEL_ID,
    val neuralScores: NeuralRallyScores? = null,
    /** Warnings retained from a portable backup, independently of local cache availability. */
    val feedbackWarnings: List<String> = emptyList(),
    val cacheMode: String = NativeFeatureCache.Mode.USE.wireName(),
    val analysisMeasurements: List<AnalysisRunMeasurements> = emptyList(),
    val error: String? = null,
    val lastExportedVideoName: String? = null,
    val lastExportedAtMs: Long? = null,
    val createdAtMs: Long,
    val updatedAtMs: Long,
    val draftNamespace: String? = null,
) {
    fun editorSeed(): EditorSeed? = if (status == ProjectStatus.READY) {
        EditorSeed(
            sourceUri = source.uri,
            recordings = source.recordings,
            displayName = source.name,
            durationMs = secondsToMs(media.durationSeconds()),
            sourceDurationSeconds = media.durationSeconds(),
            width = media.width(),
            height = media.height(),
            rotation = media.rotation(),
            ranges = ranges,
            gameStartMs = secondsToMs(analysisWindow.start()),
            gameEndMs = secondsToMs(analysisWindow.end()),
            productionComponents = productionComponents,
            productionServeOutputs = productionServeOutputs,
            productionStateOutputs = productionStateOutputs,
            servingSide = servingSide,
            servingSideError = servingSideError,
            sideSwitch = sideSwitch,
            sideSwitchError = sideSwitchError,
            sideSwitchEnabled = sideSwitchEnabled,
            feedbackWarnings = feedbackWarnings,
            scoreTrackingInitiallyEnabled = servingSideStatus != ServingSideAnalysisStatus.DISABLED,
            suppression = suppression,
            analysisRoi = roi.takeIf { analysisRoiKnown },
            audioExtractorVersion = audioExtractorVersion,
            visualExtractorVersion = visualExtractorVersion,
            rallyModelId = modelId,
            draftNamespace = draftNamespace,
        )
    } else null
}

/** Atomic, process-safe-enough project records. Analysis itself is serialized by the service. */
internal object NativeProjectStore {
    // Keep reading projects saved by the retired paired-inference experiment.
    private const val VERSION = 13
    private const val TAG = "VolleySpliceProjects"
    private const val DIRECTORY = "native-projects"
    private const val PREFERENCES = "native-project-selection"
    private const val SELECTED_ID = "selectedProjectId"

    @Synchronized
    fun list(context: Context): List<NativeProject> {
        val directory = directory(context)
        return directory.listFiles { file -> file.extension == "json" }
            .orEmpty()
            .mapNotNull { file ->
                runCatching { decode(JSONObject(file.readText()))?.let(::normalizeStored) }
                    .onFailure { Log.w(TAG, "Could not read ${file.name}", it) }
                    .getOrNull()
            }
            .filterNot { EditorDraftSessions.isDeleting(context, it.id) }
            .sortedByDescending { it.updatedAtMs }
    }

    // These two accessors deliberately do not take the project-store monitor:
    // draft opening checks availability under the session registry's lock.
    fun identity(context: Context, id: String): String = projectFile(context, id).absoluteFile.normalize().path
    fun exists(context: Context, id: String): Boolean = projectFile(context, id).isFile

    @Synchronized
    fun get(context: Context, id: String): NativeProject? = runCatching {
        val target = projectFile(context, id)
        if (!target.isFile) null else decode(JSONObject(target.readText()))?.let(::normalizeStored)
    }.onFailure { Log.w(TAG, "Could not read project $id", it) }.getOrNull()

    @Synchronized
    fun save(context: Context, project: NativeProject) {
        val directory = directory(context)
        directory.mkdirs()
        val target = projectFile(context, project.id)
        val temporary = File(directory, "${target.name}.tmp")
        temporary.writeText(encode(project).toString())
        try {
            Files.move(
                temporary.toPath(), target.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE,
            )
        } catch (_: Exception) {
            Files.move(temporary.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
    }

    @Synchronized
    fun updateStatus(
        context: Context,
        id: String,
        status: ProjectStatus,
        error: String? = null,
    ): NativeProject? {
        val current = get(context, id) ?: return null
        return current.copy(
            status = status,
            error = error,
            updatedAtMs = System.currentTimeMillis(),
        ).also { save(context, it) }
    }

    @Synchronized
    fun recordSuccessfulExport(
        context: Context,
        id: String,
        displayName: String,
        exportedAtMs: Long = System.currentTimeMillis(),
    ): NativeProject? {
        val current = get(context, id) ?: return null
        return current.copy(
            lastExportedVideoName = displayName.takeIf(String::isNotBlank) ?: "video",
            lastExportedAtMs = exportedAtMs,
            updatedAtMs = exportedAtMs,
        ).also { save(context, it) }
    }

    @Synchronized
    fun updateServingSideStatus(
        context: Context,
        id: String,
        status: ServingSideAnalysisStatus,
        error: String? = null,
    ): NativeProject? {
        val current = get(context, id) ?: return null
        return current.copy(
            servingSideStatus = status,
            servingSideError = error,
            sideSwitchError = if (current.sideSwitchEnabled) error else null,
            updatedAtMs = System.currentTimeMillis(),
        ).also { save(context, it) }
    }

    @Synchronized
    fun recordAnalysisMeasurement(
        context: Context,
        id: String,
        measurement: AnalysisRunMeasurements,
    ): NativeProject? {
        val current = get(context, id) ?: return null
        return current.copy(
            analysisMeasurements = replaceAnalysisMeasurement(
                current.analysisMeasurements,
                measurement,
            ),
            updatedAtMs = System.currentTimeMillis(),
        ).also { save(context, it) }
    }

    @Synchronized
    fun updateSideSwitchEnabled(
        context: Context,
        id: String,
        enabled: Boolean,
    ): NativeProject? {
        val current = get(context, id) ?: return null
        return current.copy(
            sideSwitchEnabled = enabled,
            sideSwitchError = if (enabled) current.sideSwitchError else null,
            servingSideStatus = when {
                current.servingSideStatus == ServingSideAnalysisStatus.DISABLED ->
                    ServingSideAnalysisStatus.DISABLED
                current.servingSide == null -> current.servingSideStatus
                enabled && current.sideSwitch == null -> ServingSideAnalysisStatus.NOT_RUN
                else -> ServingSideAnalysisStatus.READY
            },
            updatedAtMs = System.currentTimeMillis(),
        ).also { save(context, it) }
    }

    @Synchronized
    fun complete(context: Context, id: String, result: AnalysisTypes.AnalysisResult,
                 neuralScores: NeuralRallyScores? = null, parts: List<RecordingAnalysis> = emptyList()): NativeProject? {
        val current = get(context, id) ?: return null
        require(neuralScores == null || neuralScores.modelId == current.modelId)
        val completed = current.copy(
            neuralScores = neuralScores,
            source = current.source.copy(name = result.displayName()),
            featureCacheSource = null,
            media = result.media(),
            roi = result.roi(),
            analysisRoiKnown = true,
            audioExtractorVersion = NativeFeatureCache.AUDIO_EXTRACTOR_VERSION,
            visualExtractorVersion = NativeFeatureCache.VISUAL_EXTRACTOR_VERSION,
            status = ProjectStatus.READY,
            ranges = result.ranges().map {
                SeedRange(
                    startMs = (it.start() * 1_000.0).toLong(),
                    endMs = (it.end() * 1_000.0).toLong(),
                    confidence = it.confidence(),
                    agreement = it.agreement(),
                )
            },
            productionComponents = result.productionComponents(),
            productionServeOutputs = result.productionServeOutputs(),
            productionStateOutputs = result.productionStateOutputs(),
            servingSide = result.servingSide(),
            sideSwitch = result.sideSwitch(),
            servingSideStatus = when {
                current.servingSideStatus == ServingSideAnalysisStatus.DISABLED ->
                    ServingSideAnalysisStatus.DISABLED
                result.servingSide() != null &&
                    (!current.sideSwitchEnabled || result.sideSwitch() != null) ->
                    ServingSideAnalysisStatus.READY
                result.servingSideError() != null || result.sideSwitchError() != null ->
                    ServingSideAnalysisStatus.ERROR
                else -> ServingSideAnalysisStatus.NOT_RUN
            },
            servingSideCacheIdentity = null,
            servingSideError = result.servingSideError(),
            sideSwitchError = result.sideSwitchError(),
            suppression = null,
            modelId = current.modelId,
            cacheMode = NativeFeatureCache.Mode.USE.wireName(),
            analysisMeasurements = replaceAnalysisMeasurement(
                current.analysisMeasurements,
                if (parts.size > 1) AnalysisRunMeasurements.fromRecordings(parts)
                else AnalysisRunMeasurements.fromResult(result),
            ),
            error = null,
            updatedAtMs = System.currentTimeMillis(),
        ).let { if (parts.isNotEmpty() && RecordingTimeline.isPlaylist(Uri.parse(current.source.uri))) it.onTimeline(current, parts) else it }
            .withServingSideCacheIdentity()
        return completed.also {
            save(context, it)
            EditorProjectStore.save(context, checkNotNull(it.editorSeed()))
        }
    }

    @Synchronized
    fun completeServingSide(
        context: Context,
        id: String,
        output: ServingSideOutput,
        sideSwitch: SideSwitchOutput?,
        productionStateOutputs: AnalysisTypes.ProductionStateOutputs? = null,
        profile: ScoreSpecialistInference.Profile? = null,
    ): NativeProject? {
        val current = get(context, id) ?: return null
        val completed = current.copy(
            servingSide = output,
            sideSwitch = sideSwitch,
            productionStateOutputs = productionStateOutputs ?: current.productionStateOutputs,
            servingSideStatus = if (!current.sideSwitchEnabled || sideSwitch != null) {
                ServingSideAnalysisStatus.READY
            } else ServingSideAnalysisStatus.NOT_RUN,
            servingSideCacheIdentity = null,
            servingSideError = null,
            sideSwitchError = null,
            analysisMeasurements = profile?.let {
                replaceAnalysisMeasurement(
                    current.analysisMeasurements,
                    AnalysisRunMeasurements.fromScoreProfile(it),
                )
            } ?: current.analysisMeasurements,
            updatedAtMs = System.currentTimeMillis(),
        ).withServingSideCacheIdentity()
        return completed.also {
            save(context, it)
            it.editorSeed()?.let { seed -> EditorProjectStore.save(context, seed) }
        }
    }

    @Synchronized
    fun delete(context: Context, project: NativeProject) {
        // Delete authoritative and recovery metadata before optional artifact cleanup. A missing
        // source or a cache cleanup failure must never leave (or recreate) a visible project.
        val target = projectFile(context, project.id)
        Files.deleteIfExists(target.toPath())
        if (selectedId(context) == project.id) setSelectedId(context, null)
        project.editorSeed()?.let { seed ->
            EditorProjectStore.clearIfMatches(context, seed)
            runCatching { EditorDraftStore(context, seed).clear() }
                .onFailure { Log.w(TAG, "Could not delete editor draft for ${project.id}", it) }
        }
        val cacheSource = project.featureCacheSource ?: project.source
        runCatching {
            NativeFeatureCache.clearEntryWithSourceMetadata(
                context,
                Uri.parse(cacheSource.uri),
                cacheSource.name,
                cacheSource.size,
                cacheSource.lastModified,
                project.media,
                project.roi,
                FeatureSchema.FULL_SOURCE_FRAME_LIMIT,
                project.analysisWindow,
            )
        }.onFailure { Log.w(TAG, "Could not delete feature cache for ${project.id}", it) }
    }

    fun sourceAvailable(context: Context, project: NativeProject): Boolean = runCatching {
        RecordingTimeline.parts(Uri.parse(project.source.uri)).all { part ->
            context.contentResolver.openFileDescriptor(part.uri, "r")?.use { it.fileDescriptor.valid() } == true
        }
    }.getOrDefault(false)

    internal fun replacementMismatch(
        project: NativeProject,
        replacement: ProjectSource,
        replacementMedia: AnalysisTypes.MediaInfo,
    ): String? = when {
        project.source.recordings.isNotEmpty() -> {
            val expected = project.source.recordings
            if (expected.size != replacement.recordings.size || expected.zip(replacement.recordings).any { (a, b) ->
                !a.matches(b.sampledFingerprint) || kotlin.math.abs(a.durationMs - b.durationMs) > 50
            }) "Choose the original recordings for this project." else null
        }
        project.source.size >= 0 && replacement.size >= 0 &&
            project.source.size != replacement.size ->
            "That file has a different byte size from the original recording."
        kotlin.math.abs(project.media.durationSeconds() - replacementMedia.durationSeconds()) > .05 ->
            "That file has a different duration from the original recording."
        project.media.width() != replacementMedia.width() ||
            project.media.height() != replacementMedia.height() ||
            project.media.rotation() != replacementMedia.rotation() ->
            "That file has different video dimensions or rotation from the original recording."
        project.media.videoMime() != replacementMedia.videoMime() ->
            "That file uses a different video codec from the original recording."
        // Probing a video-only file returns null; older saved projects use an
        // empty string for the same absence. Keep real codec checks exact.
        project.media.audioMime().orEmpty() != replacementMedia.audioMime().orEmpty() ->
            "That file has a different audio track from the original recording."
        else -> null
    }

    @Synchronized
    fun relink(
        context: Context,
        project: NativeProject,
        replacement: ProjectSource,
        replacementMedia: AnalysisTypes.MediaInfo,
    ): NativeProject {
        replacementMismatch(project, replacement, replacementMedia)?.let {
            throw IllegalArgumentException(it)
        }
        project.source.sampledFingerprint?.takeIf { project.source.recordings.isEmpty() }?.let { expected ->
            val actual = ModelFeedbackExporter.sourceFingerprint(
                context,
                project.copy(source = replacement),
            )
            if (actual != expected) {
                throw IllegalArgumentException("That file does not match the imported recording fingerprint.")
            }
        }
        val oldSeed = project.editorSeed()
        val updated = project.copy(
            // Pre-namespace imports keep their old draft readable until this
            // explicit relink, then move into their own review identity too.
            draftNamespace = project.draftNamespace ?: project.id.takeIf { it.startsWith("import-") },
            source = replacement.copy(
                sampledFingerprint = if (replacement.recordings.isEmpty()) project.source.sampledFingerprint
                    ?: replacement.sampledFingerprint else null,
                recordings = project.source.recordings.ifEmpty { replacement.recordings },
            ),
            featureCacheSource = project.featureCacheSource ?: project.source,
            updatedAtMs = System.currentTimeMillis(),
        ).withServingSideCacheIdentity()
        val newSeed = updated.editorSeed()
        if (oldSeed != null && newSeed != null) {
            EditorDraftStore.relink(context, oldSeed, newSeed)
            EditorProjectStore.save(context, newSeed)
        }
        save(context, updated)
        return updated
    }

    fun selectedId(context: Context): String? =
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
            .getString(SELECTED_ID, null)

    fun setSelectedId(context: Context, id: String?) {
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
            .edit()
            .apply { if (id == null) remove(SELECTED_ID) else putString(SELECTED_ID, id) }
            .apply()
    }

    fun source(context: Context, uri: Uri, fallbackName: String): ProjectSource {
        if (RecordingTimeline.isPlaylist(uri)) {
            val parts = RecordingTimeline.parts(uri)
            val first = source(context, parts.first().uri, fallbackName)
            return ProjectSource(uri.toString(), "${first.name.substringBeforeLast('.')} + ${parts.size - 1} more",
                -1, -1, "application/vnd.volleysplice.recordings", recordings = RecordingTimeline.identities(context, uri))
        }
        var name = fallbackName
        var size = -1L
        var modified = -1L
        runCatching {
            context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    name = cursor.string(OpenableColumns.DISPLAY_NAME) ?: fallbackName
                    size = cursor.long(OpenableColumns.SIZE) ?: -1L
                    modified = cursor.long("last_modified")
                        ?: cursor.long("date_modified")
                        ?: -1L
                }
            }
        }
        return ProjectSource(
            uri = uri.toString(),
            name = name,
            size = size,
            lastModified = modified,
            mimeType = context.contentResolver.getType(uri).orEmpty(),
        )
    }

    fun newQueued(
        source: ProjectSource,
        media: AnalysisTypes.MediaInfo,
        roi: AnalysisTypes.Roi = AnalysisTypes.Roi.fullFrame(),
        requestedWindow: AnalysisTypes.AnalysisWindow = AnalysisTypes.AnalysisWindow.full(media.durationSeconds()),
        analyzeServingSide: Boolean = true,
        sideSwitchEnabled: Boolean = false,
        rallyModelId: String = RallyModels.DEFAULT,
    ): NativeProject {
        require(RallyModels.isNeural(rallyModelId)) { "Unknown rally model" }
        val now = System.currentTimeMillis()
        val analysisWindow = AnalysisTypes.AnalysisWindow.normalize(requestedWindow, media.durationSeconds())
        return NativeProject(
            id = projectId(source, media.durationSeconds(), analysisWindow, roi, rallyModelId = rallyModelId),
            source = source,
            media = media,
            analysisWindow = analysisWindow,
            roi = roi,
            status = ProjectStatus.QUEUED,
            modelId = rallyModelId,
            servingSideStatus = if (analyzeServingSide) {
                ServingSideAnalysisStatus.QUEUED
            } else ServingSideAnalysisStatus.DISABLED,
            sideSwitchEnabled = sideSwitchEnabled,
            createdAtMs = now,
            updatedAtMs = now,
        ).withServingSideCacheIdentity()
    }

    fun findMatching(context: Context, candidate: NativeProject): NativeProject? =
        get(context, candidate.id)?.takeIf { matchesAnalysis(it, candidate) }
            ?: list(context).firstOrNull { matchesAnalysis(it, candidate) }

    internal fun matchesAnalysis(existing: NativeProject, candidate: NativeProject): Boolean =
        existing.modelId == candidate.modelId &&
            // Preserve completed projects, including valid fallback results. Select the
            // preferred detector when actually computing new or missing switch evidence.
            (!candidate.sideSwitchEnabled || existing.sideSwitch == null ||
                SideSwitchJson.isCurrentOutput(existing.sideSwitch)) &&
            existing.analysisRoiKnown && candidate.analysisRoiKnown &&
            existing.audioExtractorVersion == candidate.audioExtractorVersion &&
            existing.visualExtractorVersion == candidate.visualExtractorVersion &&
            sameRoi(existing.roi, candidate.roi) &&
            sameWindow(existing.analysisWindow, candidate.analysisWindow) && (
                existing.source.uri == candidate.source.uri || (
                existing.source.name == candidate.source.name &&
                    existing.source.size >= 0 && existing.source.size == candidate.source.size &&
                    sameModifiedSecond(existing.source.lastModified, candidate.source.lastModified) &&
                    kotlin.math.abs(
                        existing.media.durationSeconds() - candidate.media.durationSeconds()
                    ) < .001
                ))

    fun fromResult(context: Context, result: AnalysisTypes.AnalysisResult): NativeProject {
        val source = source(context, result.source(), result.displayName())
        val now = System.currentTimeMillis()
        val modelId = requireNotNull(result.neuralScores()).modelId
        val sideSwitchEnabled = result.sideSwitch() != null || result.sideSwitchError() != null
        return NativeProject(
            id = projectId(source, result.media().durationSeconds(), roi = result.roi(), rallyModelId = modelId),
            source = source,
            media = result.media(),
            roi = result.roi(),
            status = ProjectStatus.READY,
            ranges = result.ranges().map {
                SeedRange(
                    (it.start() * 1_000).toLong(),
                    (it.end() * 1_000).toLong(),
                    it.confidence(),
                    it.agreement(),
                )
            },
            productionComponents = result.productionComponents(),
            productionServeOutputs = result.productionServeOutputs(),
            productionStateOutputs = result.productionStateOutputs(),
            servingSide = result.servingSide(),
            sideSwitch = result.sideSwitch(),
            sideSwitchEnabled = sideSwitchEnabled,
            servingSideStatus = when {
                result.servingSide() != null &&
                    (!sideSwitchEnabled || result.sideSwitch() != null) ->
                    ServingSideAnalysisStatus.READY
                result.servingSideError() != null || result.sideSwitchError() != null ->
                    ServingSideAnalysisStatus.ERROR
                else -> ServingSideAnalysisStatus.NOT_RUN
            },
            servingSideError = result.servingSideError(),
            sideSwitchError = result.sideSwitchError(),
            neuralScores = result.neuralScores(),
            modelId = modelId,
            createdAtMs = now,
            updatedAtMs = now,
        ).withServingSideCacheIdentity()
    }

    fun fromSeed(context: Context, seed: EditorSeed): NativeProject {
        val uri = Uri.parse(seed.sourceUri)
        // The recovery record can be the only copy of the original recording
        // identities, including while an imported project is still detached.
        val source = if (seed.recordings.isNotEmpty()) {
            ProjectSource(seed.sourceUri, seed.displayName, -1, -1, "application/vnd.volleysplice.recordings",
                recordings = seed.recordings)
        } else source(context, uri, seed.displayName)
        val probed = runCatching { AnalysisEngine(context).probe(uri) }.getOrNull()
        // Re-probing a linked playlist can give slightly different timing and
        // rotation on this device. Keep the geometry that owns the saved draft.
        val media = if (probed != null && seed.recordings.isEmpty()) probed else {
            AnalysisTypes.MediaInfo(
                seed.sourceDurationSeconds ?: (seed.durationMs / 1_000.0),
                seed.width,
                seed.height,
                seed.rotation,
                probed?.videoMime() ?: "video/unknown",
                if (probed == null) "audio/unknown" else probed.audioMime(),
            )
        }
        return fromSeed(seed, source, media)
    }

    internal fun fromSeed(
        seed: EditorSeed,
        source: ProjectSource,
        media: AnalysisTypes.MediaInfo,
    ): NativeProject {
        val now = System.currentTimeMillis()
        val analysisWindow = AnalysisTypes.AnalysisWindow.normalize(
            AnalysisTypes.AnalysisWindow(seed.gameStartMs / 1_000.0, seed.gameEndMs / 1_000.0),
            media.durationSeconds(),
        )
        return NativeProject(
            id = projectId(source, media.durationSeconds(), analysisWindow, seed.analysisRoi,
                seed.audioExtractorVersion, seed.visualExtractorVersion, seed.rallyModelId),
            source = source,
            media = media,
            analysisWindow = analysisWindow,
            // A missing legacy ROI is unknown, not evidence that inference used today's default.
            // Full-frame geometry remains the fallback for explicitly requested future work.
            roi = seed.analysisRoi ?: AnalysisTypes.Roi.fullFrame(),
            analysisRoiKnown = seed.analysisRoi != null,
            audioExtractorVersion = seed.audioExtractorVersion,
            visualExtractorVersion = seed.visualExtractorVersion,
            status = ProjectStatus.READY,
            ranges = seed.ranges,
            productionComponents = seed.productionComponents,
            productionServeOutputs = seed.productionServeOutputs,
            productionStateOutputs = seed.productionStateOutputs,
            servingSide = seed.servingSide,
            sideSwitch = seed.sideSwitch,
            sideSwitchEnabled = seed.sideSwitchEnabled,
            feedbackWarnings = seed.feedbackWarnings,
            servingSideStatus = when {
                !seed.scoreTrackingInitiallyEnabled -> ServingSideAnalysisStatus.DISABLED
                seed.servingSide != null &&
                    (!seed.sideSwitchEnabled || seed.sideSwitch != null) ->
                    ServingSideAnalysisStatus.READY
                seed.servingSideError != null || seed.sideSwitchError != null ->
                    ServingSideAnalysisStatus.ERROR
                else -> ServingSideAnalysisStatus.NOT_RUN
            },
            servingSideError = seed.servingSideError,
            sideSwitchError = seed.sideSwitchError,
            suppression = seed.suppression,
            modelId = seed.rallyModelId,
            draftNamespace = seed.draftNamespace,
            createdAtMs = now,
            updatedAtMs = now,
        ).withServingSideCacheIdentity()
    }

    fun repairLegacyMetadata(context: Context, project: NativeProject): NativeProject {
        if (project.media.videoMime() != "video/unknown") return project
        return runCatching {
            project.copy(
                media = AnalysisEngine(context).probe(Uri.parse(project.source.uri)),
                updatedAtMs = System.currentTimeMillis(),
            ).withServingSideCacheIdentity().also { save(context, it) }
        }.getOrDefault(project)
    }

    internal fun projectId(
        source: ProjectSource,
        durationSeconds: Double,
        requestedWindow: AnalysisTypes.AnalysisWindow = AnalysisTypes.AnalysisWindow.full(durationSeconds),
        roi: AnalysisTypes.Roi? = null,
        audioExtractorVersion: String = NativeFeatureCache.AUDIO_EXTRACTOR_VERSION,
        visualExtractorVersion: String = NativeFeatureCache.VISUAL_EXTRACTOR_VERSION,
        rallyModelId: String = FeatureSchema.MODEL_ID,
    ): String {
        val analysisWindow = AnalysisTypes.AnalysisWindow.normalize(requestedWindow, durationSeconds)
        val sourceIdentity = listOf(
            if (source.uri.startsWith("volleysplice-recordings:")) source.uri else source.name,
            source.size.toString(),
            normalizedModified(source.lastModified).toString(),
            durationSeconds.toString(),
        ).joinToString("\u0000") + if (analysisWindow.isFull(durationSeconds)) "" else {
            "\u0000${analysisWindow.start()}\u0000${analysisWindow.end()}"
        }
        // Keep recovered legacy identities stable, but never overwrite reviewed projects
        // when the same source is analyzed with different geometry or feature extraction.
        val identity = sourceIdentity + if (roi == null) "" else {
            "\u0000roi=${roi.x()},${roi.y()},${roi.width()},${roi.height()}" +
                "\u0000audio=$audioExtractorVersion" +
                if (visualExtractorVersion == "legacy") "" else "\u0000visual=$visualExtractorVersion"
        }
        val modelIdentity = identity + if (rallyModelId == FeatureSchema.MODEL_ID) "" else "\u0000rally=$rallyModelId"
        var hash = 0x811c9dc5u
        modelIdentity.forEach { character ->
            hash = (hash xor character.code.toUInt()) * 0x01000193u
        }
        return "project-${hash.toString(36)}"
    }

    internal fun encode(project: NativeProject) = JSONObject().apply {
        put("version", VERSION)
        put("id", project.id)
        put("draftNamespace", project.draftNamespace ?: JSONObject.NULL)
        put("source", encodeSource(project.source))
        put("featureCacheSource", project.featureCacheSource?.let(::encodeSource) ?: JSONObject.NULL)
        put("media", JSONObject().apply {
            put("durationSeconds", project.media.durationSeconds())
            put("width", project.media.width())
            put("height", project.media.height())
            put("rotation", project.media.rotation())
            put("videoMime", project.media.videoMime())
            put("audioMime", project.media.audioMime())
        })
        put("analysisWindow", JSONObject().apply {
            put("start", project.analysisWindow.start())
            put("end", project.analysisWindow.end())
        })
        put("roi", JSONObject().apply {
            put("x", project.roi.x())
            put("y", project.roi.y())
            put("width", project.roi.width())
            put("height", project.roi.height())
            put("label", project.roi.label())
        })
        put("analysisRoiKnown", project.analysisRoiKnown)
        put("audioExtractorVersion", project.audioExtractorVersion)
        put("visualExtractorVersion", project.visualExtractorVersion)
        put("status", project.status.wireName)
        put("modelId", project.modelId)
        put("neuralScores", project.neuralScores?.encode() ?: JSONObject.NULL)
        put("cacheMode", project.cacheMode)
        put("analysisMeasurements", AnalysisMeasurementsJson.encode(project.analysisMeasurements))
        put("error", project.error ?: JSONObject.NULL)
        put("lastExportedVideoName", project.lastExportedVideoName ?: JSONObject.NULL)
        put("lastExportedAtMs", project.lastExportedAtMs ?: JSONObject.NULL)
        put("createdAtMs", project.createdAtMs)
        put("updatedAtMs", project.updatedAtMs)
        put("ranges", JSONArray().apply {
            project.ranges.forEach { range -> put(JSONObject().apply {
                put("startMs", range.startMs)
                put("endMs", range.endMs)
                put("confidence", range.confidence.toDouble())
                put("agreement", range.agreement ?: JSONObject.NULL)
                range.id?.let { put("id", it) }
            }) }
        })
        put("productionComponents", encodeProductionComponents(project.productionComponents))
        put("productionServeOutputs", ServingSideJson.encodeServeOutputs(project.productionServeOutputs))
        put("productionStateOutputs", SideSwitchJson.encodeStateOutputs(project.productionStateOutputs))
        put("servingSide", project.servingSide?.let(ServingSideJson::encodeOutput) ?: JSONObject.NULL)
        put("sideSwitch", project.sideSwitch?.let(SideSwitchJson::encodeOutput) ?: JSONObject.NULL)
        put("servingSideStatus", project.servingSideStatus.wireName)
        put("servingSideCacheIdentity", project.servingSideCacheIdentity?.let(::encodeServingSideCacheIdentity)
            ?: JSONObject.NULL)
        put("servingSideError", project.servingSideError ?: JSONObject.NULL)
        put("sideSwitchError", project.sideSwitchError ?: JSONObject.NULL)
        put("sideSwitchEnabled", project.sideSwitchEnabled)
        put("warnings", JSONArray(project.feedbackWarnings))
        put("suppression", project.suppression?.let(::encodeSuppression) ?: JSONObject.NULL)
    }

    internal fun decode(json: JSONObject): NativeProject? {
        if (json.optInt("version") !in 1..VERSION) return null
        val sourceJson = json.getJSONObject("source")
        val featureCacheSource = json.optJSONObject("featureCacheSource")?.let(::decodeSource)
        val mediaJson = json.getJSONObject("media")
        val roiJson = json.getJSONObject("roi")
        val rangesJson = json.optJSONArray("ranges") ?: JSONArray()
        val requestedWindow = json.optJSONObject("analysisWindow")?.let {
            AnalysisTypes.AnalysisWindow(it.optDouble("start"), it.optDouble("end"))
        }
        val analysisWindow = AnalysisTypes.AnalysisWindow.normalize(
            requestedWindow,
            mediaJson.getDouble("durationSeconds"),
        )
        val project = NativeProject(
            id = json.getString("id"),
            draftNamespace = if (json.isNull("draftNamespace")) null else json.getString("draftNamespace"),
            source = decodeSource(sourceJson),
            featureCacheSource = featureCacheSource,
            media = AnalysisTypes.MediaInfo(
                mediaJson.getDouble("durationSeconds"),
                mediaJson.optInt("width"),
                mediaJson.optInt("height"),
                mediaJson.optInt("rotation"),
                mediaJson.optString("videoMime"),
                mediaJson.optString("audioMime"),
            ),
            analysisWindow = analysisWindow,
            roi = AnalysisTypes.Roi(
                roiJson.getDouble("x"),
                roiJson.getDouble("y"),
                roiJson.getDouble("width"),
                roiJson.getDouble("height"),
                roiJson.optString("label"),
            ),
            analysisRoiKnown = json.optBoolean("analysisRoiKnown", true),
            audioExtractorVersion = json.optString("audioExtractorVersion", "legacy"),
            visualExtractorVersion = json.optString("visualExtractorVersion", "legacy"),
            status = ProjectStatus.fromWireName(json.getString("status")) ?: return null,
            ranges = buildList {
                for (index in 0 until rangesJson.length()) {
                    val range = rangesJson.getJSONObject(index)
                    add(SeedRange(
                        range.getLong("startMs"),
                        range.getLong("endMs"),
                        range.getDouble("confidence").toFloat(),
                        if (range.isNull("agreement")) null else range.optString("agreement"),
                        if (range.isNull("id")) null else range.getString("id"),
                    ))
                }
            },
            productionComponents = json.optJSONObject("productionComponents")?.let {
                decodeProductionComponents(it)
            } ?: AnalysisTypes.ProductionComponents.empty(),
            productionServeOutputs = json.optJSONObject("productionServeOutputs")?.let {
                ServingSideJson.decodeServeOutputs(it)
            } ?: AnalysisTypes.ProductionServeOutputs.empty(),
            productionStateOutputs = json.optJSONObject("productionStateOutputs")?.let {
                SideSwitchJson.decodeStateOutputs(it)
            } ?: AnalysisTypes.ProductionStateOutputs.empty(),
            servingSide = json.optJSONObject("servingSide")?.let(ServingSideJson::decodeOutput),
            sideSwitch = json.optJSONObject("sideSwitch")?.let(SideSwitchJson::decodeOutput),
            servingSideStatus = if (json.has("servingSideStatus")) {
                ServingSideAnalysisStatus.fromWireName(json.optString("servingSideStatus"))
                    ?: return null
            } else when {
                json.optJSONObject("servingSide") != null -> ServingSideAnalysisStatus.READY
                !json.isNull("servingSideError") -> ServingSideAnalysisStatus.ERROR
                else -> ServingSideAnalysisStatus.NOT_RUN
            },
            servingSideCacheIdentity = json.optJSONObject("servingSideCacheIdentity")
                ?.let(::decodeServingSideCacheIdentity),
            servingSideError = if (json.isNull("servingSideError")) null
                else json.optString("servingSideError").takeIf(String::isNotBlank),
            sideSwitchError = if (json.isNull("sideSwitchError")) null
                else json.optString("sideSwitchError").takeIf(String::isNotBlank),
            sideSwitchEnabled = if (json.has("sideSwitchEnabled")) {
                json.getBoolean("sideSwitchEnabled")
            } else json.optJSONObject("sideSwitch") != null,
            feedbackWarnings = SideSwitchJson.decodeWarnings(json),
            suppression = json.optJSONObject("suppression")?.let(::decodeSuppression),
            modelId = json.optString("modelId"),
            neuralScores = json.optJSONObject("neuralScores")?.let {
                NeuralRallyScores.decode(it, json.getString("modelId"), analysisWindow.start(), analysisWindow.end())
            },
            cacheMode = json.optString("cacheMode", NativeFeatureCache.Mode.USE.wireName()),
            analysisMeasurements = AnalysisMeasurementsJson.decode(
                json.optJSONArray("analysisMeasurements"),
            ),
            error = if (json.isNull("error")) null else json.optString("error"),
            lastExportedVideoName = if (json.isNull("lastExportedVideoName")) null
                else json.optString("lastExportedVideoName").takeIf(String::isNotBlank),
            lastExportedAtMs = if (json.isNull("lastExportedAtMs")) null
                else json.optLong("lastExportedAtMs"),
            createdAtMs = json.getLong("createdAtMs"),
            updatedAtMs = json.getLong("updatedAtMs"),
        )
        return project.takeIf {
            it.id.isNotBlank() && it.source.uri.isNotBlank() &&
                (it.featureCacheSource == null || it.featureCacheSource.uri.isNotBlank()) &&
                it.media.durationSeconds() > 0 &&
                it.analysisWindow.end() - it.analysisWindow.start() >=
                    AnalysisTypes.MIN_ANALYSIS_WINDOW_SECONDS &&
                runCatching { ServingSideModelRunner.candidates(it.ranges) }.isSuccess && it.ranges.all { range ->
                    range.startMs >= 0 && range.endMs > range.startMs &&
                        range.endMs <= secondsToMs(it.media.durationSeconds()) &&
                        range.confidence in 0f..1f &&
                        (range.agreement == null || RallyModels.isValidAgreement(range.agreement))
                }
        }
    }

    internal fun normalizeStored(project: NativeProject): NativeProject {
        val analysisWindow = AnalysisTypes.AnalysisWindow.normalize(
            project.analysisWindow,
            project.media.durationSeconds(),
        )
        val normalized = if (project.servingSide != null && RecordingTimeline.isPlaylist(project.source.uri)) {
            // Early playlists added offsets in seconds. Restore only floating-point
            // roundoff before the usual strict identity, ID and boundary checks.
            fun canonical(t: Double): Double {
                val ms = secondsToMs(t) / 1000.0
                return if (kotlin.math.abs(t - ms) <= 2 * Math.ulp(t)) ms else t
            }
            val candidates = project.servingSide.candidates.map { candidate ->
                candidate.copy(anchor = canonical(candidate.anchor), intervalStart = canonical(candidate.intervalStart),
                    intervalEnd = canonical(candidate.intervalEnd))
            }
            project.copy(analysisWindow = analysisWindow, servingSide = project.servingSide.copy(candidates = candidates))
        } else if (analysisWindow == project.analysisWindow) project else project.copy(analysisWindow = analysisWindow)
        if (!RallyModels.isSavedModel(normalized.modelId)) return normalized.copy(
            status = ProjectStatus.ERROR,
            error = "This saved rally model is unavailable. Start a new analysis and choose a supported model.",
        )
        // Keep completed archives and their draft identity. Unfinished jobs have no cuts to preserve.
        if (normalized.modelId == FeatureSchema.MODEL_ID && normalized.status != ProjectStatus.READY) {
            return normalized.copy(modelId = RallyModels.DEFAULT, suppression = null, servingSideCacheIdentity = null)
        }
        // Recovery-only output must remain editable even if its old model provenance is absent.
        // It cannot satisfy a new analysis request; matchesAnalysis enforces that distinction.
        if (!normalized.analysisRoiKnown && normalized.status == ProjectStatus.READY) return normalized
        val staleInference = normalized.status == ProjectStatus.READY && normalized.ranges.any {
                if (RallyModels.isNeural(normalized.modelId)) it.agreement != "neural"
                else !ProductionEnsemble.isValidAgreement(it.agreement)
            }
        if (!staleInference) {
            if (normalized.servingSide == null) {
                return normalized.copy(
                    servingSideStatus = when (normalized.servingSideStatus) {
                        ServingSideAnalysisStatus.READY -> ServingSideAnalysisStatus.NOT_RUN
                        else -> normalized.servingSideStatus
                    },
                    servingSideCacheIdentity = null,
                )
            }
            return if (normalized.servingSideCacheIdentity != null && ServingSideCache.isReusable(
                    normalized.servingSideCacheIdentity, normalized, normalized.servingSide,
                )
            ) {
                normalized.copy(servingSideStatus = if (
                    !normalized.sideSwitchEnabled || normalized.sideSwitch != null
                ) ServingSideAnalysisStatus.READY else ServingSideAnalysisStatus.NOT_RUN)
            } else normalized.copy(
                servingSide = null,
                sideSwitch = null,
                servingSideStatus = ServingSideAnalysisStatus.NOT_RUN,
                servingSideCacheIdentity = null,
                servingSideError = "Serving-side cache identity changed; rerun analysis to restore it.",
                sideSwitchError = if (normalized.sideSwitchEnabled) {
                    "Team-switch cache identity changed; rerun analysis to restore it."
                } else null,
            )
        }
        return normalized.copy(
            status = ProjectStatus.QUEUED,
            ranges = emptyList(),
            servingSide = null,
            sideSwitch = null,
            servingSideStatus = if (normalized.servingSideStatus == ServingSideAnalysisStatus.DISABLED) {
                ServingSideAnalysisStatus.DISABLED
            } else ServingSideAnalysisStatus.QUEUED,
            servingSideCacheIdentity = null,
            modelId = normalized.modelId.takeIf(RallyModels::isNeural) ?: RallyModels.DEFAULT,
            suppression = null,
            error = "Rally provenance is incomplete; the selected model will reuse compatible cached features.",
            updatedAtMs = System.currentTimeMillis(),
        )
    }

    private fun directory(context: Context) = File(context.filesDir, DIRECTORY)

    private fun normalizedModified(value: Long): Long =
        if (value > 10_000_000_000L) value / 1_000 else value

    private fun sameModifiedSecond(left: Long, right: Long): Boolean =
        left < 0 || right < 0 || normalizedModified(left) == normalizedModified(right)

    private fun sameWindow(
        left: AnalysisTypes.AnalysisWindow,
        right: AnalysisTypes.AnalysisWindow,
    ): Boolean = kotlin.math.abs(left.start() - right.start()) < 1e-9 &&
        kotlin.math.abs(left.end() - right.end()) < 1e-9

    private fun sameRoi(left: AnalysisTypes.Roi, right: AnalysisTypes.Roi): Boolean =
        kotlin.math.abs(left.x() - right.x()) < 1e-9 &&
            kotlin.math.abs(left.y() - right.y()) < 1e-9 &&
            kotlin.math.abs(left.width() - right.width()) < 1e-9 &&
            kotlin.math.abs(left.height() - right.height()) < 1e-9

    private fun projectFile(context: Context, id: String) =
        File(directory(context), "${id.replace(Regex("[^A-Za-z0-9._-]"), "_")}.json")

    private fun encodeSource(source: ProjectSource) = JSONObject().apply {
        put("uri", source.uri)
        put("name", source.name)
        put("size", source.size)
        put("lastModified", source.lastModified)
        put("mimeType", source.mimeType)
        put("sampledFingerprint", source.sampledFingerprint ?: JSONObject.NULL)
        putRecordings(source.recordings)
    }

    private fun NativeProject.withServingSideCacheIdentity(): NativeProject = copy(
        servingSideCacheIdentity = servingSide?.let { ServingSideCache.identity(this) },
    )

    private fun encodeServingSideCacheIdentity(value: ServingSideCacheIdentity) = JSONObject().apply {
        put("sourceUri", value.sourceUri)
        put("sourceName", value.sourceName)
        put("sourceSize", value.sourceSize)
        put("sourceLastModified", value.sourceLastModified)
        put("sourceSampledFingerprint", value.sourceSampledFingerprint ?: JSONObject.NULL)
        put("durationSeconds", value.durationSeconds)
        put("width", value.width)
        put("height", value.height)
        put("rotation", value.rotation)
        put("roiX", value.roiX)
        put("roiY", value.roiY)
        put("roiWidth", value.roiWidth)
        put("roiHeight", value.roiHeight)
        put("analysisStart", value.analysisStart)
        put("analysisEnd", value.analysisEnd)
        put("decodeVariant", value.decodeVariant)
        put("featureSignature", value.featureSignature)
        put("candidateSignature", value.candidateSignature)
    }

    private fun decodeServingSideCacheIdentity(json: JSONObject) = ServingSideCacheIdentity(
        sourceUri = json.getString("sourceUri"),
        sourceName = json.getString("sourceName"),
        sourceSize = json.getLong("sourceSize"),
        sourceLastModified = json.getLong("sourceLastModified"),
        sourceSampledFingerprint = if (json.isNull("sourceSampledFingerprint")) null
            else json.getString("sourceSampledFingerprint"),
        durationSeconds = json.getDouble("durationSeconds"),
        width = json.getInt("width"),
        height = json.getInt("height"),
        rotation = json.getInt("rotation"),
        roiX = json.getDouble("roiX"),
        roiY = json.getDouble("roiY"),
        roiWidth = json.getDouble("roiWidth"),
        roiHeight = json.getDouble("roiHeight"),
        analysisStart = json.getDouble("analysisStart"),
        analysisEnd = json.getDouble("analysisEnd"),
        decodeVariant = json.getString("decodeVariant"),
        featureSignature = json.getString("featureSignature"),
        candidateSignature = json.getString("candidateSignature"),
    )

    private fun decodeSource(json: JSONObject) = ProjectSource(
        uri = json.getString("uri"),
        recordings = RecordingIdentity.read(json),
        name = json.getString("name"),
        size = json.optLong("size", -1),
        lastModified = json.optLong("lastModified", -1),
        mimeType = json.optString("mimeType"),
        sampledFingerprint = if (json.isNull("sampledFingerprint")) null
            else json.optString("sampledFingerprint").takeIf(String::isNotBlank),
    )

    private fun encodeProductionComponents(value: AnalysisTypes.ProductionComponents) =
        JSONObject().apply {
            put("allLabelsV2", encodeAnalysisIntervals(value.allLabelsV2()))
            put("previousProduction", encodeAnalysisIntervals(value.previousProduction()))
        }

    private fun decodeProductionComponents(json: JSONObject) = AnalysisTypes.ProductionComponents(
        decodeAnalysisIntervals(json.optJSONArray("allLabelsV2") ?: JSONArray()),
        decodeAnalysisIntervals(json.optJSONArray("previousProduction") ?: JSONArray()),
    )

    private fun encodeSuppression(value: AnalysisTypes.SuppressionAnalysis) = JSONObject().apply {
        put("modelId", value.modelId())
        put("artifactSha256", value.artifactSha256())
        put("weightsSha256", value.weightsSha256())
        put("decoderVersion", value.decoderVersion())
        put("probabilities", JSONArray(value.probabilities().map(Float::toDouble)))
        put("decodedIntervals", encodeAnalysisIntervals(value.decodedIntervals()))
        put("suggestions", JSONArray().apply {
            value.suggestions().forEach { suggestion -> put(JSONObject().apply {
                put("logicalId", suggestion.logicalId())
                put("fragmentId", suggestion.fragmentId())
                put("startMs", suggestion.startMs())
                put("endMs", suggestion.endMs())
                put("score", suggestion.score().toDouble())
                put("sourceProductionIds", JSONArray(suggestion.sourceProductionIds()))
                put("eligiblePolicyIds", JSONArray(suggestion.eligiblePolicyIds()))
            }) }
        })
    }

    private fun decodeSuppression(json: JSONObject): AnalysisTypes.SuppressionAnalysis? {
        if (json.optString("modelId") != FeatureSchema.SUPPRESSION_MODEL_ID ||
            json.optString("artifactSha256") != FeatureSchema.SUPPRESSION_ARTIFACT_SHA256 ||
            json.optString("weightsSha256") != FeatureSchema.SUPPRESSION_WEIGHTS_SHA256 ||
            json.optString("decoderVersion") != FeatureSchema.SUPPRESSION_DECODER_VERSION
        ) return null
        val probabilitiesJson = json.optJSONArray("probabilities") ?: JSONArray()
        val suggestionsJson = json.optJSONArray("suggestions") ?: JSONArray()
        return AnalysisTypes.SuppressionAnalysis(
            FeatureSchema.SUPPRESSION_MODEL_ID,
            FeatureSchema.SUPPRESSION_ARTIFACT_SHA256,
            FeatureSchema.SUPPRESSION_WEIGHTS_SHA256,
            FeatureSchema.SUPPRESSION_DECODER_VERSION,
            FloatArray(probabilitiesJson.length()) { probabilitiesJson.getDouble(it).toFloat() },
            decodeAnalysisIntervals(json.optJSONArray("decodedIntervals") ?: JSONArray()),
            buildList {
                for (index in 0 until suggestionsJson.length()) {
                    val item = suggestionsJson.getJSONObject(index)
                    add(AnalysisTypes.SuppressionSuggestion(
                        item.getString("logicalId"),
                        item.getString("fragmentId"),
                        item.getLong("startMs"),
                        item.getLong("endMs"),
                        item.getDouble("score").toFloat(),
                        item.getJSONArray("sourceProductionIds").strings(),
                        item.getJSONArray("eligiblePolicyIds").strings(),
                    ))
                }
            },
        )
    }

    private fun encodeAnalysisIntervals(values: List<AnalysisTypes.Interval>) = JSONArray().apply {
        values.forEach { value -> put(JSONObject().apply {
            put("start", value.start())
            put("end", value.end())
            put("confidence", value.confidence().toDouble())
            put("agreement", value.agreement() ?: JSONObject.NULL)
        }) }
    }

    private fun decodeAnalysisIntervals(values: JSONArray) = buildList {
        for (index in 0 until values.length()) {
            val item = values.getJSONObject(index)
            add(AnalysisTypes.Interval(
                item.getDouble("start"), item.getDouble("end"),
                item.getDouble("confidence").toFloat(),
                if (item.isNull("agreement")) null else item.optString("agreement"),
            ))
        }
    }

    private fun JSONArray.strings() = buildList {
        for (index in 0 until length()) add(getString(index))
    }

    private fun Cursor.string(column: String): String? {
        val index = getColumnIndex(column)
        return if (index >= 0 && !isNull(index)) getString(index) else null
    }

    private fun Cursor.long(column: String): Long? {
        val index = getColumnIndex(column)
        return if (index >= 0 && !isNull(index)) getLong(index) else null
    }
}
