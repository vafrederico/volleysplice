package com.volleycut.nativeanalysis

import androidx.compose.ui.draw.alpha

import android.Manifest
import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.BoxWithConstraintsScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.waterfall
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.zIndex
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.SeekParameters
import androidx.media3.ui.compose.ContentFrame
import androidx.media3.ui.compose.SURFACE_TYPE_TEXTURE_VIEW
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.ViewModelProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.NonCancellable
import java.util.Locale
import java.util.UUID
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.roundToLong

class EditorActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val seed = seedFromIntent(intent) ?: EditorProjectStore.load(this)
        setContent {
            var uiScale by remember { mutableFloatStateOf(uiScalePreference(this)) }
            val systemDensity = LocalDensity.current
            val scaledDensity = remember(systemDensity.density, systemDensity.fontScale, uiScale) {
                Density(
                    density = systemDensity.density * uiScale,
                    fontScale = systemDensity.fontScale,
                )
            }
            CompositionLocalProvider(
                LocalDensity provides scaledDensity,
                LocalUiScaleSetting provides UiScaleSetting(uiScale) { requestedScale ->
                    val normalizedScale = normalizeUiScale(requestedScale)
                    uiScale = normalizedScale
                    setUiScalePreference(this, normalizedScale)
                },
            ) {
                VolleySpliceTheme {
                    BoxWithConstraints(Modifier.fillMaxSize()) {
                        val desktop = editorLayoutMode(
                            maxWidth.value.roundToInt(),
                            maxHeight.value.roundToInt(),
                        ) == EditorLayoutMode.DESKTOP
                        DesktopStatusBar(activity = this@EditorActivity, hidden = desktop)
                        EditorApp(activity = this@EditorActivity, initialSeed = seed)
                    }
                }
            }
        }
    }

    private fun seedFromIntent(intent: Intent): EditorSeed? {
        val sourceUri = intent.getStringExtra(EXTRA_SOURCE_URI) ?: return null
        val durationMs = intent.getLongExtra(EXTRA_DURATION_MS, 0)
        val starts = intent.getLongArrayExtra(EXTRA_RANGE_STARTS) ?: longArrayOf()
        val ends = intent.getLongArrayExtra(EXTRA_RANGE_ENDS) ?: longArrayOf()
        val confidence = intent.getFloatArrayExtra(EXTRA_RANGE_CONFIDENCE) ?: floatArrayOf()
        val agreements = intent.getStringArrayExtra(EXTRA_RANGE_AGREEMENTS)
        if (durationMs <= 0 || starts.size != ends.size || starts.size != confidence.size) return null
        return EditorSeed(
            sourceUri = sourceUri,
            draftNamespace = intent.getStringExtra(EXTRA_DRAFT_NAMESPACE),
            displayName = intent.getStringExtra(EXTRA_DISPLAY_NAME) ?: "recording.mp4",
            durationMs = durationMs,
            width = intent.getIntExtra(EXTRA_WIDTH, 0),
            height = intent.getIntExtra(EXTRA_HEIGHT, 0),
            rotation = intent.getIntExtra(EXTRA_ROTATION, 0),
            ranges = starts.indices.map {
                SeedRange(
                    starts[it], ends[it], confidence[it],
                    agreements?.getOrNull(it)?.takeIf(String::isNotBlank),
                )
            },
            gameStartMs = intent.getLongExtra(EXTRA_GAME_START_MS, 0),
            gameEndMs = intent.getLongExtra(EXTRA_GAME_END_MS, durationMs),
        )
    }

    companion object {
        private const val EXTRA_SOURCE_URI = "editor_source_uri"
        private const val EXTRA_DRAFT_NAMESPACE = "editor_draft_namespace"
        private const val EXTRA_DISPLAY_NAME = "editor_display_name"
        private const val EXTRA_DURATION_MS = "editor_duration_ms"
        private const val EXTRA_WIDTH = "editor_width"
        private const val EXTRA_HEIGHT = "editor_height"
        private const val EXTRA_ROTATION = "editor_rotation"
        private const val EXTRA_RANGE_STARTS = "editor_range_starts"
        private const val EXTRA_RANGE_ENDS = "editor_range_ends"
        private const val EXTRA_RANGE_CONFIDENCE = "editor_range_confidence"
        private const val EXTRA_RANGE_AGREEMENTS = "editor_range_agreements"
        private const val EXTRA_GAME_START_MS = "editor_game_start_ms"
        private const val EXTRA_GAME_END_MS = "editor_game_end_ms"

        @JvmStatic
        fun createIntent(context: Context, result: AnalysisTypes.AnalysisResult): Intent {
            val seed = editorSeedFromResult(result)
            EditorProjectStore.save(context, seed)
            val project = NativeProjectStore.fromResult(context, result)
            NativeProjectStore.save(context, project)
            NativeProjectStore.setSelectedId(context, project.id)
            return intentFromSeed(context, seed)
        }

        @JvmStatic
        fun createResumeIntent(context: Context): Intent? {
            val projects = NativeProjectStore.list(context)
            val selected = NativeProjectStore.selectedId(context)
                ?.let { id -> projects.firstOrNull { it.id == id } }
            val seed = selected?.editorSeed() ?: projects.firstNotNullOfOrNull { it.editorSeed() }
            if (seed != null) return intentFromSeed(context, seed)
            // Let onCreate read the complete recovery record. The compact intent
            // omits imported range IDs, model identity and the original video list.
            return EditorProjectStore.load(context)?.takeUnless { EditorDraftSessions.isDeleting(context, it) }
                ?.let { Intent(context, EditorActivity::class.java) }
        }

        private fun intentFromSeed(context: Context, seed: EditorSeed) =
            Intent(context, EditorActivity::class.java).apply {
                putExtra(EXTRA_SOURCE_URI, seed.sourceUri)
                putExtra(EXTRA_DRAFT_NAMESPACE, seed.draftNamespace)
                putExtra(EXTRA_DISPLAY_NAME, seed.displayName)
                putExtra(EXTRA_DURATION_MS, seed.durationMs)
                putExtra(EXTRA_WIDTH, seed.width)
                putExtra(EXTRA_HEIGHT, seed.height)
                putExtra(EXTRA_ROTATION, seed.rotation)
                putExtra(EXTRA_RANGE_STARTS, seed.ranges.map { it.startMs }.toLongArray())
                putExtra(EXTRA_RANGE_ENDS, seed.ranges.map { it.endMs }.toLongArray())
                putExtra(EXTRA_RANGE_CONFIDENCE, seed.ranges.map { it.confidence }.toFloatArray())
                putExtra(EXTRA_RANGE_AGREEMENTS, seed.ranges.map { it.agreement.orEmpty() }.toTypedArray())
                putExtra(EXTRA_GAME_START_MS, seed.gameStartMs)
                putExtra(EXTRA_GAME_END_MS, seed.gameEndMs)
            }
    }
}

@Composable
private fun DesktopStatusBar(activity: ComponentActivity, hidden: Boolean) {
    DisposableEffect(activity, hidden) {
        val controller = WindowCompat.getInsetsController(activity.window, activity.window.decorView)
        if (hidden) {
            controller.systemBarsBehavior =
                WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            controller.hide(WindowInsetsCompat.Type.statusBars())
        } else {
            controller.show(WindowInsetsCompat.Type.statusBars())
        }
        onDispose {
            if (hidden) controller.show(WindowInsetsCompat.Type.statusBars())
        }
    }
}

private fun editorSeedFromResult(result: AnalysisTypes.AnalysisResult) = EditorSeed(
    sourceUri = result.source().toString(),
    displayName = result.displayName(),
    durationMs = secondsToMs(result.media().durationSeconds()),
    width = result.media().width(),
    height = result.media().height(),
    rotation = result.media().rotation(),
    ranges = result.ranges().map {
        SeedRange(secondsToMs(it.start()), secondsToMs(it.end()), it.confidence(), it.agreement())
    },
    productionComponents = result.productionComponents(),
    productionServeOutputs = result.productionServeOutputs(),
    productionStateOutputs = result.productionStateOutputs(),
    servingSide = result.servingSide(),
    servingSideError = result.servingSideError(),
    sideSwitch = result.sideSwitch(),
    sideSwitchError = result.sideSwitchError(),
    suppression = result.suppression(),
    analysisRoi = result.roi(),
    audioExtractorVersion = NativeFeatureCache.AUDIO_EXTRACTOR_VERSION,
    visualExtractorVersion = NativeFeatureCache.VISUAL_EXTRACTOR_VERSION,
)

internal val Paper = Color(0xFFF8F7EE)
internal val Ink = Color(0xFF17382E)
internal val Orange = Color(0xFFDE7959)
internal val Green = Color(0xFF2F6855)
private val Acid = Color(0xFFD9EE9E)
internal val PaleGreen = Color(0xFFC8D6CA)
internal val Muted = Color(0xFF65766F)
internal val Rail = Color(0xFFC8D6CA)
internal val TimelineTrackColor = Color(0xFFE7EBE4)
internal val TimelineKeptPaddingColor = Color(0xFFC8D6CA)
internal val TimelineJoinedGapColor = Color(0xFFAAA9A2)
private val SoftPanel = Color(0xFFF5F8E9)
internal val Danger = Color(0xFFB3261E)
private val SuppressionRed = Color(0xFFD1242F)
internal val Warning = Color(0xFFE8A317)

internal enum class EditorLayoutMode { COMPACT, DESKTOP }
private enum class DesktopEditorTab { REVIEW, EXPORT }

private const val DESKTOP_PLAYER_DEFAULT_HEIGHT_DP = 320f
internal const val DESKTOP_PLAYER_MIN_HEIGHT_DP = 180f
internal const val DESKTOP_PLAYER_MAX_HEIGHT_DP = 1200f
private const val COMPACT_PLAYER_DEFAULT_HEIGHT_DP = 176f
internal const val COMPACT_PLAYER_MIN_HEIGHT_DP = 140f
internal const val COMPACT_PLAYER_MAX_HEIGHT_DP = 720f
private const val SETUP_PLAYER_COMPACT_DEFAULT_HEIGHT_DP = 176f
private const val SETUP_PLAYER_DESKTOP_DEFAULT_HEIGHT_DP = 320f
internal const val SETUP_PLAYER_MIN_HEIGHT_DP = 140f
internal const val SETUP_PLAYER_COMPACT_MAX_HEIGHT_DP = 720f
internal const val SETUP_PLAYER_DESKTOP_MAX_HEIGHT_DP = 1200f
private const val EDITOR_LAYOUT_PREFERENCES = "desktop_editor_layout"
private const val DESKTOP_LEFT_PANE_DEFAULT_WIDTH_DP = 292f
private const val DESKTOP_RIGHT_PANE_DEFAULT_WIDTH_DP = 292f
internal const val DESKTOP_LEFT_PANE_MIN_WIDTH_DP = 180f
internal const val DESKTOP_LEFT_PANE_MAX_WIDTH_DP = 520f
internal const val DESKTOP_RIGHT_PANE_MIN_WIDTH_DP = 220f
internal const val DESKTOP_RIGHT_PANE_MAX_WIDTH_DP = 560f
private const val DESKTOP_CENTER_PANE_MIN_WIDTH_DP = 220f
private const val DESKTOP_PANE_HORIZONTAL_CHROME_DP = 64f

internal fun resizedDesktopPlayerHeight(
    currentHeightDp: Float,
    dragDeltaPx: Float,
    density: Float,
): Float = resizedPlayerHeight(
    currentHeightDp = currentHeightDp,
    dragDeltaPx = dragDeltaPx,
    density = density,
    minHeightDp = DESKTOP_PLAYER_MIN_HEIGHT_DP,
    maxHeightDp = DESKTOP_PLAYER_MAX_HEIGHT_DP,
)

internal fun resizedPlayerHeight(
    currentHeightDp: Float,
    dragDeltaPx: Float,
    density: Float,
    minHeightDp: Float,
    maxHeightDp: Float,
): Float = (currentHeightDp + dragDeltaPx / density.coerceAtLeast(0.1f))
    .coerceIn(minHeightDp, maxHeightDp.coerceAtLeast(minHeightDp))

internal fun resizedDesktopSidebarWidth(
    currentWidthDp: Float,
    dragDeltaPx: Float,
    density: Float,
    minWidthDp: Float,
    maxWidthDp: Float,
): Float = resizedPlayerHeight(currentWidthDp, dragDeltaPx, density, minWidthDp, maxWidthDp)

internal fun editorLayoutMode(widthDp: Int, heightDp: Int): EditorLayoutMode =
    if (widthDp >= 840 && heightDp >= 360) EditorLayoutMode.DESKTOP else EditorLayoutMode.COMPACT

internal fun timelineNeedsReview(
    lowConfidence: Boolean,
    cutId: String,
    reviewedCutIds: Set<String>,
): Boolean = lowConfidence && cutId !in reviewedCutIds

private fun EditableCut.isModelDisagreement(): Boolean =
    ProductionEnsemble.isDisagreement(agreement)

@Composable
private fun VolleySpliceTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = lightColorScheme(
            primary = Green,
            onPrimary = Color.White,
            secondary = Orange,
            background = Paper,
            onBackground = Ink,
            surface = Paper,
            onSurface = Ink,
            error = Danger,
        ),
        content = content,
    )
}

private data class ExportUiState(
    val jobId: String? = null,
    val status: String = "idle",
    val progress: Int = 0,
    val detail: String = "",
)

private fun ExportJobStatus.toUiState() = ExportUiState(
    jobId = jobId,
    status = status,
    progress = progress,
    detail = detail,
)

private fun NativeProject.persistedExportUiState() = if (lastExportedAtMs != null) {
    ExportUiState(
        status = "complete",
        progress = 100,
        detail = lastExportedVideoName?.let { "Saved $it" } ?: "Video saved",
    )
} else ExportUiState()

private fun projectStatusLabel(
    project: NativeProject,
    export: ExportJobStatus?,
): String {
    val encoding = when (export?.status) {
        "queued" -> "video waiting to save"
        "running" -> "saving ${export.progress.coerceIn(0, 100)}%"
        "complete" -> "video saved"
        "failed" -> "save failed"
        "cancelled" -> "save cancelled"
        else -> "video saved".takeIf { project.lastExportedAtMs != null }
    }
    val projectState = when (project.status) {
        ProjectStatus.QUEUED -> "waiting"
        ProjectStatus.ANALYZING -> "finding rallies"
        ProjectStatus.ERROR -> "needs attention"
        ProjectStatus.READY -> "ready to review"
    }
    return listOfNotNull(projectState, encoding).joinToString(" · ")
}

private data class SourceSelection(
    val uri: Uri,
    val displayName: String,
    val source: ProjectSource? = null,
    val media: AnalysisTypes.MediaInfo? = null,
    val roi: AnalysisTypes.Roi? = null,
    val startMode: RecordingStart? = null,
)

private data class InferenceUiState(
    val projectId: String? = null,
    val running: Boolean = false,
    val servingSideJob: Boolean = false,
    val progress: Float = 0f,
    val stage: String = "",
    val detail: String = "",
    val performance: AnalysisTypes.PerformanceStats? = null,
    val stepMeasurements: List<InferenceStepMeasurement> = emptyList(),
    val error: String? = null,
)

private data class EditorProjectSummary(
    val outputDurationMs: Long,
    val kept: Int,
    val needsReview: Int,
    val cleanupReviewCount: Int,
    val clipReviewCount: Int,
    val serveReviewCount: Int,
    val onReviewCleanup: () -> Unit,
    val onReviewClips: () -> Unit,
    val onReviewServes: () -> Unit,
    val desktopTab: DesktopEditorTab,
    val onDesktopTab: (DesktopEditorTab) -> Unit,
)

private fun setScoreTrackingPreference(
    context: Context,
    project: NativeProject,
    enabled: Boolean,
) {
    val seed = project.editorSeed() ?: return
    val store = EditorDraftStore(context, seed)
    val draft = when (val restored = store.load()) {
        EditorDraftLoadResult.Missing -> EditorMath.newDraft(seed, BoardStylePreferences.load(context))
        is EditorDraftLoadResult.Restored -> restored.draft
        EditorDraftLoadResult.Unreadable -> return
    }
    store.save(draft.copy(
        scoreTracking = draft.scoreTracking.copy(enabled = enabled),
        updatedAtMs = System.currentTimeMillis(),
    ))
}

internal const val DISPLAY_SETTINGS_PREFERENCES = "volleycut-display-settings"
private const val SHOW_ANALYSIS_MEASUREMENTS = "show-analysis-measurements"
private const val UI_SCALE = "ui-scale"
internal const val UI_SCALE_MIN = 0.75f
internal const val UI_SCALE_MAX = 1.25f
internal const val UI_SCALE_DEFAULT = 1f
private const val UI_SCALE_STEP = 0.05f

private data class UiScaleSetting(
    val scale: Float,
    val onScaleChange: (Float) -> Unit,
)

private val LocalUiScaleSetting = staticCompositionLocalOf {
    UiScaleSetting(UI_SCALE_DEFAULT) {}
}

internal fun normalizeUiScale(scale: Float): Float =
    ((scale.coerceIn(UI_SCALE_MIN, UI_SCALE_MAX) / UI_SCALE_STEP).roundToInt() * UI_SCALE_STEP)
        .coerceIn(UI_SCALE_MIN, UI_SCALE_MAX)

private fun uiScalePreference(context: Context): Float = normalizeUiScale(
    context.getSharedPreferences(DISPLAY_SETTINGS_PREFERENCES, Context.MODE_PRIVATE)
        .getFloat(UI_SCALE, UI_SCALE_DEFAULT),
)

private fun setUiScalePreference(context: Context, scale: Float) {
    context.getSharedPreferences(DISPLAY_SETTINGS_PREFERENCES, Context.MODE_PRIVATE)
        .edit()
        .putFloat(UI_SCALE, normalizeUiScale(scale))
        .apply()
}

private fun showAnalysisMeasurements(context: Context): Boolean =
    context.getSharedPreferences(DISPLAY_SETTINGS_PREFERENCES, Context.MODE_PRIVATE)
        .getBoolean(SHOW_ANALYSIS_MEASUREMENTS, false)

private fun setShowAnalysisMeasurements(context: Context, enabled: Boolean) {
    context.getSharedPreferences(DISPLAY_SETTINGS_PREFERENCES, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(SHOW_ANALYSIS_MEASUREMENTS, enabled)
        .apply()
}

@Composable
private fun EditorApp(activity: ComponentActivity, initialSeed: EditorSeed?) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val draftSessions = remember(activity) { ViewModelProvider(activity)[EditorDraftSessions::class.java] }
    val initialProjects = remember {
        NativeProjectStore.list(context)
            .map { NativeProjectStore.repairLegacyMetadata(context, it) }
    }
    var projects by remember { mutableStateOf(initialProjects) }
    var selectedProjectId by remember {
        mutableStateOf(
            NativeProjectStore.selectedId(context)
                ?.takeIf { id -> initialProjects.any { it.id == id } }
                ?: initialProjects.firstOrNull()?.id,
        )
    }
    var creatingNew by remember { mutableStateOf(selectedProjectId == null) }
    var selectedSource by remember { mutableStateOf<SourceSelection?>(null) }
    var preparingSource by remember { mutableStateOf(false) }
    var inference by remember { mutableStateOf(InferenceUiState()) }
    var feedbackImportStatus by remember { mutableStateOf(InferenceUiState()) }
    var feedbackImportJob by remember { mutableStateOf<Job?>(null) }
    val useCache = true
    // Match the web app: prepare serve markers with every project so the
    // optional scoreboard is ready when the user turns it on in the editor.
    var analyzeServingSide by remember { mutableStateOf(true) }
    var generateSideSwitchMarkers by remember { mutableStateOf(false) }
    var rallyModelId by remember {
        mutableStateOf(context.getSharedPreferences("analysis-preferences", Context.MODE_PRIVATE)
            .getString("rally-model", RallyModels.DEFAULT)?.takeIf(RallyModels::isSupported) ?: RallyModels.DEFAULT)
    }
    var confirmDelete by remember { mutableStateOf<NativeProject?>(null) }
    var deleteFailure by remember { mutableStateOf<String?>(null) }
    var gameStartMs by remember { mutableLongStateOf(0L) }
    var gameEndMs by remember { mutableLongStateOf(0L) }
    val selectedProject = projects.firstOrNull { it.id == selectedProjectId }
    var sourceAvailable by remember(selectedProject?.id, selectedProject?.source?.uri) {
        mutableStateOf<Boolean?>(null)
    }
    var relinkTargetId by remember { mutableStateOf<String?>(null) }
    var relinkingSource by remember { mutableStateOf(false) }
    var relinkMessage by remember { mutableStateOf<String?>(null) }
    var relinkFailed by remember { mutableStateOf(false) }
    var sourceCheckNonce by remember { mutableLongStateOf(0L) }
    var showSettings by remember { mutableStateOf(false) }
    var displayAnalysisMeasurements by remember {
        mutableStateOf(showAnalysisMeasurements(context))
    }
    var exportQueueCount by remember { mutableIntStateOf(ExportService.pendingCount()) }
    var exportStatuses by remember {
        mutableStateOf(
            initialProjects.mapNotNull { project ->
                ExportService.statusForProject(project.id)?.let { project.id to it }
            }.toMap(),
        )
    }
    var timeoutSnapshot by remember {
        mutableStateOf(ProcessingTimeoutTracker.snapshot(context))
    }

    fun reloadProjects(
        preferredId: String? = selectedProjectId,
        preserveNewProject: Boolean = creatingNew,
    ) {
        projects = NativeProjectStore.list(context)
        if (preserveNewProject) {
            selectedProjectId = null
            NativeProjectStore.setSelectedId(context, null)
            return
        }
        selectedProjectId = preferredId?.takeIf { id -> projects.any { it.id == id } }
            ?: projects.firstOrNull()?.id
        NativeProjectStore.setSelectedId(context, selectedProjectId)
        if (selectedProjectId != null) creatingNew = false
    }

    LaunchedEffect(initialSeed) {
        if (initialSeed != null && initialProjects.none { it.source.uri == initialSeed.sourceUri }) {
            val recovered = withContext(Dispatchers.IO) {
                // Intent extras alone cannot recreate a deleted project. Only
                // the matching, still-authoritative legacy record may bootstrap.
                val savedSeed = EditorProjectStore.load(context)
                if (EditorDraftSessions.isDeleting(context, initialSeed) ||
                    savedSeed == null || savedSeed.sourceRevision != initialSeed.sourceRevision
                ) null else {
                    if (NativeProjectStore.list(context).none { it.source.uri == initialSeed.sourceUri }) {
                        NativeProjectStore.save(context, NativeProjectStore.fromSeed(context, savedSeed))
                    }
                    NativeProjectStore.list(context)
                }
            }
            if (recovered != null) {
                projects = recovered
                selectedProjectId = recovered.firstOrNull { it.source.uri == initialSeed.sourceUri }?.id
                NativeProjectStore.setSelectedId(context, selectedProjectId)
                creatingNew = selectedProjectId == null
            }
        }
    }

    var clips by remember { mutableStateOf<List<SourceSelection>>(emptyList()) }
    var appending by rememberSaveable { mutableStateOf(false) }
    var sourceJob by remember { mutableStateOf<Job?>(null) }
    if (preparingSource && clips.isNotEmpty()) {
        DisposableEffect(activity) {
            activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            onDispose { activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
        }
    }

    fun prepareRecording(selection: List<SourceSelection>) {
        val joining = selection.size > 1
        preparingSource = true
        inference = InferenceUiState(stage = "opening", detail = if (joining) "Opening videos…" else "Getting your video ready")
        sourceJob = scope.launch {
            try {
                val prepared = withContext(Dispatchers.IO) {
                    val uri = if (joining) RecordingTimeline.create(context, selection.map { it.uri }, selection.map { it.startMode }) else selection.single().uri
                    val engine = AnalysisEngine(context)
                    val media = engine.probe(uri)
                    val source = NativeProjectStore.source(
                        context,
                        uri,
                        if (joining) selection.first().displayName else sourceDisplayName(context, uri),
                    )
                    SourceSelection(
                        uri = uri,
                        displayName = source.name,
                        source = source,
                        media = media,
                        roi = AnalysisTypes.Roi.fullFrame(),
                    )
                }
                clips = emptyList()
                selectedSource = prepared
                gameStartMs = 0
                gameEndMs = secondsToMs(checkNotNull(prepared.media).durationSeconds())
                inference = InferenceUiState(detail = "Choose the part with the game, then find the rallies")
            } catch (error: CancellationException) {
                if (creatingNew) inference = InferenceUiState()
                throw error
            } catch (error: Exception) {
                inference = InferenceUiState(stage = "failed", error = error.message ?: error.javaClass.simpleName)
            } finally {
                preparingSource = false
            }
        }
    }

    fun updateRecordings(selection: List<SourceSelection>) {
        inference = InferenceUiState()
        if (selection.size == 1) {
            prepareRecording(selection)
        } else {
            clips = selection
            selectedSource = null
            gameStartMs = 0
            gameEndMs = 0
        }
    }

    val sourcePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            val current = if (appending) clips.ifEmpty {
                selectedSource?.let { selected ->
                    RecordingTimeline.parts(selected.uri).map {
                        SourceSelection(it.uri, sourceDisplayName(context, it.uri), startMode = it.startMode)
                    }
                }.orEmpty()
            } else emptyList()
            updateRecordings(current + uris.map { uri ->
                runCatching {
                    context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                SourceSelection(uri, sourceDisplayName(context, uri))
            })
        }
    }
    fun pickRecordings(append: Boolean) {
        appending = append
        sourcePicker.launch(arrayOf("video/*"))
    }
    val feedbackImportPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            preparingSource = true
            inference = InferenceUiState(
                running = true,
                stage = "importing",
                detail = "Opening ${if (uris.size == 1) "your saved project" else "${uris.size} saved projects"}",
            )
            feedbackImportStatus = inference
            feedbackImportJob = scope.launch {
                val results = uris.mapIndexed { index, uri ->
                    inference = InferenceUiState(
                        running = true,
                        stage = "importing",
                        detail = "Importing ${index + 1} of ${uris.size} · ${sourceDisplayName(context, uri)}",
                    )
                    feedbackImportStatus = inference
                    uri to withContext(Dispatchers.IO) {
                        runCatching {
                            val text = context.contentResolver.openInputStream(uri)
                                ?.bufferedReader()?.use { it.readText() }
                                ?: error("Could not open that saved project")
                            currentCoroutineContext().ensureActive()
                            ModelFeedbackImporter.import(context, text)
                        }.onFailure { if (it is CancellationException) throw it }
                    }
                }
                preparingSource = false
                val importedProjects = results.mapNotNull { it.second.getOrNull() }
                val failures = results.mapNotNull { (uri, result) ->
                    result.exceptionOrNull()?.let { error ->
                        "${sourceDisplayName(context, uri)}: ${error.message ?: "could not import"}"
                    }
                }
                if (importedProjects.isNotEmpty()) {
                    val selectedImport = importedProjects.last()
                    reloadProjects(selectedImport.id, preserveNewProject = false)
                    creatingNew = false
                    val importedLabel = if (importedProjects.size == 1) {
                        "1 project imported"
                    } else {
                        "${importedProjects.size} projects imported"
                    }
                    relinkMessage = buildString {
                        append(importedLabel)
                        if (failures.isNotEmpty()) {
                            append(" · ${failures.size} failed: ")
                            append(failures.take(2).joinToString("; "))
                            if (failures.size > 2) append("; +${failures.size - 2} more")
                        }
                        val count = selectedImport.source.recordings.size
                        if (count > 1) append(" · select all $count original videos together for playback")
                        else append(" · re-link the original video for playback")
                    }
                    relinkFailed = failures.isNotEmpty()
                    inference = InferenceUiState(
                        projectId = selectedImport.id,
                        detail = relinkMessage.orEmpty(),
                    )
                } else {
                    inference = InferenceUiState(
                        stage = "failed",
                        error = failures.joinToString(separator = "\n").ifBlank {
                            "Could not open the selected saved projects"
                        },
                    )
                }
                feedbackImportStatus = inference
            }
        } else {
            feedbackImportStatus = InferenceUiState(detail = "Project backup import cancelled. Your saved edits are unchanged.")
        }
    }
    val relinkPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        val target = relinkTargetId?.let { id -> projects.firstOrNull { it.id == id } }
        relinkTargetId = null
        if (uris.isNotEmpty() && target != null) {
            for (uri in uris) runCatching {
                context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            relinkingSource = true
            relinkMessage = "Validating replacement recording…"
            relinkFailed = false
            scope.launch {
                val result = runCatching {
                    withContext(Dispatchers.IO) {
                        val expected = target.source.recordings
                        val uri = when {
                            expected.isNotEmpty() -> RecordingTimeline.relink(context, uris, expected)
                            RecordingTimeline.isPlaylist(target.source.uri) -> {
                                val parts = RecordingTimeline.parts(Uri.parse(target.source.uri))
                                require(uris.size == parts.size) { "Choose all original videos in timeline order." }
                                RecordingTimeline.create(context, uris).also { selected ->
                                    require(RecordingTimeline.parts(selected).map { it.durationMs } == parts.map { it.durationMs }) {
                                        "Recording lengths differ. Choose the originals in timeline order."
                                    }
                                }
                            }
                            else -> uris.singleOrNull() ?: error("Choose one original video.")
                        }
                        val engine = AnalysisEngine(context)
                        val media = engine.probe(uri)
                        val source = NativeProjectStore.source(
                            context,
                            uri,
                            sourceDisplayName(context, uri),
                        )
                        NativeProjectStore.relink(context, target, source, media)
                    }
                }
                relinkingSource = false
                result.onSuccess { updated ->
                    projects = NativeProjectStore.list(context)
                    selectedProjectId = updated.id
                    sourceAvailable = true
                    relinkMessage = "${updated.source.name} is connected again. Your saved edits were preserved."
                    relinkFailed = false
                }.onFailure { error ->
                    sourceAvailable = false
                    relinkMessage = error.message ?: "Could not re-link that recording."
                    relinkFailed = true
                }
            }
        }
    }
    val notificationPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { }

    DisposableEffect(activity) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) sourceCheckNonce++
        }
        activity.lifecycle.addObserver(observer)
        onDispose { activity.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(selectedProject?.id, selectedProject?.source?.uri, sourceCheckNonce) {
        val project = selectedProject
        sourceAvailable = if (project == null) null else withContext(Dispatchers.IO) {
            NativeProjectStore.sourceAvailable(context, project)
        }
    }

    fun queueSelectedSource() {
        val selected = selectedSource ?: return
        if (preparingSource || selected.media == null || selected.source == null || selected.roi == null) return
        if (gameEndMs - gameStartMs < 1_000) {
            inference = InferenceUiState(error = "Mark at least one second of game footage")
            return
        }
        preparingSource = true
        inference = InferenceUiState(
            stage = "opening",
            detail = "Reading recording metadata",
        )
        scope.launch {
            try {
                val analysisWindow = AnalysisTypes.AnalysisWindow(
                    gameStartMs / 1_000.0,
                    gameEndMs / 1_000.0,
                )
                val candidate = NativeProjectStore.newQueued(
                    selected.source,
                    selected.media,
                    selected.roi,
                    analysisWindow,
                    analyzeServingSide,
                    generateSideSwitchMarkers,
                    rallyModelId,
                )
                val existing = NativeProjectStore.findMatching(context, candidate)
                val reusable = useCache && existing?.status == ProjectStatus.READY &&
                    existing.modelId == candidate.modelId
                if (reusable) {
                    var opened = NativeProjectStore.updateSideSwitchEnabled(
                        context,
                        checkNotNull(existing).id,
                        generateSideSwitchMarkers,
                    ) ?: existing
                    val missingRequestedScoreOutput = opened.servingSide == null ||
                        (opened.sideSwitchEnabled && opened.sideSwitch == null)
                    if (missingRequestedScoreOutput) {
                        opened = NativeProjectStore.updateServingSideStatus(
                            context,
                            opened.id,
                            if (analyzeServingSide) ServingSideAnalysisStatus.QUEUED
                            else ServingSideAnalysisStatus.DISABLED,
                        ) ?: opened
                    }
                    val savedReview = opened.editorSeed()?.let { draftSessions.save(EditorDraftStore(context, it)) }
                    withContext(Dispatchers.IO) {
                        savedReview?.get()?.let { throw it }
                        setScoreTrackingPreference(context, opened, analyzeServingSide)
                    }
                    selectedProjectId = opened.id
                    creatingNew = false
                    selectedSource = null
                    inference = InferenceUiState(
                        projectId = opened.id,
                        servingSideJob = opened.servingSideStatus == ServingSideAnalysisStatus.QUEUED,
                        progress = if (opened.servingSideStatus == ServingSideAnalysisStatus.QUEUED) 0f else 1f,
                        stage = if (opened.servingSideStatus == ServingSideAnalysisStatus.QUEUED) {
                            "serving-side-queued"
                        } else "complete",
                        detail = if (opened.servingSideStatus == ServingSideAnalysisStatus.QUEUED) {
                            "Rallies are ready; preparing the optional scoreboard"
                        } else "Your suggested clips are ready",
                    )
                    reloadProjects(opened.id)
                    if (opened.servingSideStatus == ServingSideAnalysisStatus.QUEUED) {
                        ProjectAnalysisService.enqueueServingSide(context, opened.id)
                    }
                } else if (existing?.status == ProjectStatus.QUEUED ||
                    existing?.status == ProjectStatus.ANALYZING
                ) {
                    selectedProjectId = existing.id
                    creatingNew = false
                    selectedSource = null
                    inference = InferenceUiState(
                        projectId = existing.id,
                        running = true,
                        stage = existing.status.wireName,
                        detail = "This video is already waiting to be prepared",
                    )
                    reloadProjects(existing.id)
                } else {
                    val queued = candidate.copy(
                        id = existing?.id ?: candidate.id,
                        createdAtMs = existing?.createdAtMs ?: candidate.createdAtMs,
                        cacheMode = if (useCache) NativeFeatureCache.Mode.USE.wireName()
                            else NativeFeatureCache.Mode.REFRESH.wireName(),
                    )
                    withContext(Dispatchers.IO) { NativeProjectStore.save(context, queued) }
                    selectedProjectId = queued.id
                    creatingNew = false
                    selectedSource = null
                    inference = InferenceUiState(
                        projectId = queued.id,
                        running = true,
                        stage = "queued",
                        detail = "Waiting to find the rallies",
                    )
                    reloadProjects(queued.id)
                    if (context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                    ) notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
                    ProjectAnalysisService.enqueue(context, queued.id)
                }
                GuidedTourStore.moveToEditor(context)
            } catch (error: Exception) {
                inference = inference.copy(
                    running = false,
                    stage = "failed",
                    detail = "",
                    error = error.message ?: error.javaClass.simpleName,
                )
            } finally {
                preparingSource = false
            }
        }
    }

    val appContext = context
    DisposableEffect(Unit) {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context?, intent: Intent?) {
                if (intent?.action == ProcessingTimeoutTracker.ACTION_UPDATED) {
                    timeoutSnapshot = ProcessingTimeoutTracker.snapshot(appContext)
                    return
                }
                if (intent?.action == ExportService.ACTION_PROGRESS) {
                    exportQueueCount = intent.getIntExtra(
                        ExportService.EXTRA_QUEUE_COUNT,
                        ExportService.pendingCount(),
                    )
                    val projectId = intent.getStringExtra(ExportService.EXTRA_PROJECT_ID)
                    val jobId = intent.getStringExtra(ExportService.EXTRA_JOB_ID)
                    if (projectId != null && jobId != null) {
                        exportStatuses = exportStatuses + (projectId to ExportJobStatus(
                            jobId = jobId,
                            projectId = projectId,
                            status = intent.getStringExtra(ExportService.EXTRA_STATUS) ?: "running",
                            progress = intent.getIntExtra(ExportService.EXTRA_PROGRESS, 0),
                            detail = intent.getStringExtra(ExportService.EXTRA_DETAIL).orEmpty(),
                            metrics = intent.getStringExtra(ExportService.EXTRA_METRICS),
                        ))
                    }
                    return
                }
                if (intent?.action != ProjectAnalysisService.ACTION_UPDATE) return
                val projectId = intent.getStringExtra(ProjectAnalysisService.EXTRA_PROJECT_ID) ?: return
                if (intent.getStringExtra(ProjectAnalysisService.EXTRA_STAGE) == "delete-failed") {
                    deleteFailure = intent.getStringExtra(ProjectAnalysisService.EXTRA_DETAIL) ?: "Please retry deleting the project."
                }
                if (intent.getBooleanExtra(ProjectAnalysisService.EXTRA_PERFORMANCE, false)) {
                    if (projectId == selectedProjectId) {
                        inference = inference.copy(
                            projectId = projectId,
                            running = true,
                            performance = AnalysisTypes.PerformanceStats(
                                intent.getIntExtra(ProjectAnalysisService.EXTRA_GENERATED_FRAMES, 0),
                                intent.getIntExtra(ProjectAnalysisService.EXTRA_TOTAL_FRAMES, 0),
                                intent.getIntExtra(ProjectAnalysisService.EXTRA_DECODED_FRAMES, 0),
                                0.0,
                                intent.getDoubleExtra(ProjectAnalysisService.EXTRA_ELAPSED_SECONDS, 0.0),
                                intent.getDoubleExtra(ProjectAnalysisService.EXTRA_FPS, 0.0),
                                intent.getDoubleExtra(ProjectAnalysisService.EXTRA_REALTIME, 0.0),
                                intent.getDoubleExtra(ProjectAnalysisService.EXTRA_ETA_SECONDS, 0.0),
                                0,
                                0,
                            ),
                        )
                    }
                    return
                }
                if (projectId == selectedProjectId) {
                    val status = intent.getStringExtra(ProjectAnalysisService.EXTRA_STATUS)
                        ?.let(ProjectStatus::fromWireName)
                    val stage = intent.getStringExtra(ProjectAnalysisService.EXTRA_STAGE).orEmpty()
                    val servingSideJob = intent.getBooleanExtra(
                        ProjectAnalysisService.EXTRA_SERVING_SIDE_JOB,
                        false,
                    )
                    val stepMeasurements = InferenceStepMeasurementsJson.decode(
                        intent.getStringExtra(ProjectAnalysisService.EXTRA_STAGE_MEASUREMENTS),
                    )
                    inference = inference.copy(
                        projectId = projectId,
                        servingSideJob = servingSideJob,
                        running = if (servingSideJob) {
                            stage != "serving-side-complete" && stage != "serving-side-failed"
                        } else status == ProjectStatus.QUEUED || status == ProjectStatus.ANALYZING,
                        progress = intent.getDoubleExtra(ProjectAnalysisService.EXTRA_PROGRESS, 0.0)
                            .coerceIn(0.0, 1.0).toFloat(),
                        stage = stage,
                        detail = intent.getStringExtra(ProjectAnalysisService.EXTRA_DETAIL).orEmpty(),
                        stepMeasurements = stepMeasurements.ifEmpty {
                            inference.stepMeasurements
                        },
                        error = if (status == ProjectStatus.ERROR || stage == "serving-side-failed") {
                            intent.getStringExtra(ProjectAnalysisService.EXTRA_DETAIL)
                        } else null,
                    )
                }
                reloadProjects(selectedProjectId)
            }
        }
        ContextCompat.registerReceiver(
            context,
            receiver,
            IntentFilter().apply {
                addAction(ProcessingTimeoutTracker.ACTION_UPDATED)
                addAction(ProjectAnalysisService.ACTION_UPDATE)
                addAction(ExportService.ACTION_PROGRESS)
            },
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        ProjectAnalysisService.resumePending(context)
        onDispose { runCatching { context.unregisterReceiver(receiver) } }
    }

    if (confirmDelete != null) {
        val deleting = checkNotNull(confirmDelete)
        AlertDialog(
            onDismissRequest = { confirmDelete = null },
            title = { Text("Delete ${deleting.source.name}?") },
            text = {
                Text("This removes the video’s suggested clips and all saved edits from this device.")
            },
            confirmButton = {
                TextButton(onClick = {
                    val nextId = projects.firstOrNull { it.id != deleting.id }?.id
                    // Marks the project before any lifecycle reload and owns the
                    // fence until the service acknowledges actual deletion.
                    val deletion = draftSessions.deleteProject(context, deleting)
                    scope.launch {
                        val error = withContext(Dispatchers.IO) { deletion.get() }
                        if (error != null) {
                            deleteFailure = error.message ?: "Please retry deleting the project."
                            reloadProjects(deleting.id, preserveNewProject = false)
                        }
                    }
                    projects = projects.filterNot { it.id == deleting.id }
                    selectedProjectId = nextId
                    NativeProjectStore.setSelectedId(context, nextId)
                    creatingNew = nextId == null
                    inference = InferenceUiState(detail = "Project deleted")
                    confirmDelete = null
                }) { Text("Delete", color = Danger) }
            },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } },
        )
    }

    deleteFailure?.let { detail ->
        AlertDialog(
            onDismissRequest = { deleteFailure = null },
            title = { Text("Project could not be deleted") },
            text = { Text(detail) },
            confirmButton = { TextButton(onClick = { deleteFailure = null }) { Text("Close") } },
        )
    }

    timeoutSnapshot.unacknowledged.maxByOrNull { it.sequence }?.let { event ->
        val source = event.sourceName?.let { " for $it" }.orEmpty()
        AlertDialog(
            onDismissRequest = {
                ProcessingTimeoutTracker.acknowledgeThrough(context, event.sequence)
                timeoutSnapshot = ProcessingTimeoutTracker.snapshot(context)
            },
            title = { Text("Processing stopped by Android") },
            text = {
                Text(
                    "Android stopped ${event.operation.label}$source after its background time limit " +
                        "at ${event.displayTime()}.\n\n${event.detail}\n\n" +
                        "Recorded interruptions: ${timeoutSnapshot.totalCount}.",
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    ProcessingTimeoutTracker.acknowledgeThrough(context, event.sequence)
                    timeoutSnapshot = ProcessingTimeoutTracker.snapshot(context)
                }) { Text("Acknowledge") }
            },
        )
    }

    if (showSettings) {
        AppSettingsDialog(
            displayAnalysisMeasurements = displayAnalysisMeasurements,
            onDisplayAnalysisMeasurements = { enabled ->
                displayAnalysisMeasurements = enabled
                setShowAnalysisMeasurements(context, enabled)
            },
            onDismiss = { showSettings = false },
        )
    }

    val queueCount = projects.count {
        it.status == ProjectStatus.QUEUED || it.status == ProjectStatus.ANALYZING ||
            it.servingSideStatus == ServingSideAnalysisStatus.QUEUED ||
            it.servingSideStatus == ServingSideAnalysisStatus.ANALYZING
    }
    val guidedTourTargets = remember { GuidedTourTargets() }
    var guidedTourRestartSignal by remember { mutableIntStateOf(0) }
    val projectHeader: @Composable (EditorProjectSummary?, (() -> Unit)?, Boolean, () -> Unit) -> Unit =
        { editorSummary, onOpenEditorSettings, selectorOnly, beforeChange ->
        ProjectHeaderBar(
            projects = projects,
            selected = selectedProject,
            creatingNew = creatingNew,
            queueCount = queueCount,
            exportQueueCount = exportQueueCount,
            exportStatuses = exportStatuses,
            editorSummary = editorSummary,
            onSelect = { project ->
                beforeChange()
                selectedProjectId = project.id
                NativeProjectStore.setSelectedId(context, project.id)
                creatingNew = false
                sourceJob?.cancel()
                clips = emptyList()
                inference = InferenceUiState(projectId = project.id)
                relinkMessage = null
                relinkFailed = false
            },
            onNew = {
                beforeChange()
                sourceJob?.cancel()
                clips = emptyList()
                creatingNew = true
                selectedProjectId = null
                NativeProjectStore.setSelectedId(context, null)
                selectedSource = null
                gameStartMs = 0
                gameEndMs = 0
                inference = InferenceUiState(detail = "Choose a game video")
                analyzeServingSide = true
                generateSideSwitchMarkers = false
                relinkMessage = null
                relinkFailed = false
            },
            onDelete = { beforeChange(); selectedProject?.let { confirmDelete = it } },
            onRestartTour = {
                GuidedTourStore.restart(
                    context,
                    if (creatingNew) GuidedTourStage.SETUP else GuidedTourStage.EDITOR,
                )
                guidedTourRestartSignal++
            },
            guidedTourTargets = guidedTourTargets,
            onOpenSettings = onOpenEditorSettings ?: { showSettings = true },
            selectorOnly = selectorOnly,
        )
    }
    val projectControls: @Composable (EditorProjectSummary?, (() -> Unit)?) -> Unit = { summary, settings ->
        projectHeader(summary, settings, false, {})
    }

    if (creatingNew || selectedProject == null) {
        ProjectShell(
            projectControls = { projectControls(null, null) },
            guidedTourStage = GuidedTourStage.SETUP,
            guidedTourTargets = guidedTourTargets,
            sourceReady = selectedSource?.media != null,
            guidedTourRestartSignal = guidedTourRestartSignal,
        ) {
            if (clips.isNotEmpty()) {
                RecordingOrder(clips, preparingSource, inference, ::updateRecordings,
                    onAdd = { pickRecordings(true) }, onJoin = { prepareRecording(clips) },
                    onCancel = { sourceJob?.cancel() }, guidedTourTargets = guidedTourTargets)
            } else {
                NewProjectIntro()
                NewProjectCard(
                    selected = selectedSource,
                    preparing = preparingSource,
                    state = inference,
                    generateSideSwitchMarkers = generateSideSwitchMarkers,
                    rallyModelId = rallyModelId,
                    onRallyModel = {
                        rallyModelId = it
                        context.getSharedPreferences("analysis-preferences", Context.MODE_PRIVATE)
                            .edit().putString("rally-model", it).apply()
                    },
                    queueCount = queueCount,
                    gameStartMs = gameStartMs,
                    gameEndMs = gameEndMs,
                    onSelect = { pickRecordings(false) },
                    onAdd = { pickRecordings(true) },
                    onImportFeedback = {
                        feedbackImportPicker.launch(arrayOf("application/json", "text/json"))
                    },
                    onQueue = ::queueSelectedSource,
                    onGameStart = { requested ->
                        gameStartMs = requested.coerceIn(0, (gameEndMs - 1_000).coerceAtLeast(0))
                    },
                    onGameEnd = { requested ->
                        val duration = selectedSource?.media?.durationSeconds()?.let(::secondsToMs) ?: 0
                        gameEndMs = if (duration >= gameStartMs + 1_000) {
                            requested.coerceIn(gameStartMs + 1_000, duration)
                        } else duration
                    },
                    onFullVideo = {
                        gameStartMs = 0
                        gameEndMs = selectedSource?.media?.durationSeconds()?.let(::secondsToMs) ?: 0
                    },
                    onGenerateSideSwitchMarkers = { generateSideSwitchMarkers = it },
                    guidedTourTargets = guidedTourTargets,
                )
            }
        }
    } else if (selectedProject.status != ProjectStatus.READY) {
        ProjectShell(projectControls = { projectControls(null, null) }) {
            ProjectInferenceCard(
                project = selectedProject,
                state = inference.takeIf { it.projectId == selectedProject.id } ?: InferenceUiState(),
                sourceAvailable = sourceAvailable,
                relinkingSource = relinkingSource,
                relinkMessage = relinkMessage,
                onRelink = {
                    relinkTargetId = selectedProject.id
                    relinkPicker.launch(arrayOf("video/*"))
                },
                onRetry = {
                    val queued = selectedProject.copy(
                        status = ProjectStatus.QUEUED,
                        error = null,
                        updatedAtMs = System.currentTimeMillis(),
                    )
                    NativeProjectStore.save(context, queued)
                    inference = InferenceUiState(
                        projectId = queued.id,
                        running = true,
                        stage = "queued",
                        detail = "Waiting to find the rallies",
                    )
                    reloadProjects(queued.id)
                    ProjectAnalysisService.enqueue(context, queued.id)
                },
            )
            if (displayAnalysisMeasurements && selectedProject.analysisMeasurements.isNotEmpty()) {
                AnalysisMeasurementsCard(selectedProject.analysisMeasurements)
            }
        }
    } else {
        val currentSeed = checkNotNull(selectedProject.editorSeed())
        key(selectedProject.id, currentSeed.sourceRevision) {
            val store = remember(selectedProject.id, currentSeed.sourceRevision) {
                EditorDraftStore(context, currentSeed)
            }
            var restored by remember(selectedProject.id, currentSeed.sourceRevision) {
                mutableStateOf<EditorDraftLoadResult?>(null)
            }
            var persistence by remember { mutableStateOf<EditorDraftSession?>(null) }
            var resetFailed by remember { mutableStateOf(false) }
            suspend fun openReview(retry: Boolean = false) {
                val session = withContext(Dispatchers.IO) {
                    if (retry) persistence?.retry()?.get()
                    val initial = EditorMath.newDraft(currentSeed, BoardStylePreferences.load(context))
                    draftSessions.openProject(context, selectedProject, store, initial) { draft ->
                        PortableReviewPreferences.onOpen(draft,
                            context.getSharedPreferences("video-export-settings", Context.MODE_PRIVATE)
                                .getBoolean("fadeScoreOverlay", draft.fadeScoreOverlay))
                    }
                }
                if (session == null && withContext(Dispatchers.IO) {
                    EditorDraftSessions.isDeleting(context, selectedProject.id) || !NativeProjectStore.exists(context, selectedProject.id)
                }) {
                    reloadProjects(preserveNewProject = false)
                    return
                }
                persistence = session
                restored = if (session == null || session.failure.value is UnreadableEditorDraftException) {
                    EditorDraftLoadResult.Unreadable
                } else EditorDraftLoadResult.Restored(session.draft.value)
            }
            LaunchedEffect(store) { openReview() }
            if (restored == null) {
                ProjectShell(projectControls = { projectControls(null, null) }) {
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                }
            } else if (restored == EditorDraftLoadResult.Unreadable) {
                ProjectShell(projectControls = { projectControls(null, null) }) {
                    DraftRecoveryPanel(
                        onRetry = { scope.launch { openReview(retry = true) } },
                        onImport = {
                            feedbackImportStatus = InferenceUiState()
                            feedbackImportPicker.launch(arrayOf("application/json", "text/json"))
                        },
                        onReset = {
                            scope.launch {
                                val result = withContext(NonCancellable + Dispatchers.IO) {
                                    draftSessions.resetUnreadable(store)
                                }
                                resetFailed = result == EditorDraftLoadResult.Unreadable
                                if (!resetFailed) {
                                    persistence = null
                                    openReview()
                                }
                            }
                        },
                        resetFailed = resetFailed,
                        importing = feedbackImportStatus.running,
                        importMessage = feedbackImportStatus.detail.takeIf(String::isNotBlank),
                        importError = feedbackImportStatus.error,
                        onCancelImport = {
                            feedbackImportJob?.cancel()
                            preparingSource = false
                            feedbackImportStatus = InferenceUiState(
                                detail = "Project backup import cancelled. Your saved edits are unchanged. Backups already imported remain in the project list.",
                            )
                            inference = feedbackImportStatus
                            reloadProjects(selectedProject.id, preserveNewProject = false)
                        },
                    )
                }
            } else EditorScreen(
                activity = activity,
                project = selectedProject,
                seed = currentSeed,
                persistence = checkNotNull(persistence),
                onDraftUnreadable = { restored = EditorDraftLoadResult.Unreadable },
                analysisRunning = queueCount > 0,
                displayAnalysisMeasurements = displayAnalysisMeasurements,
                onDisplayAnalysisMeasurements = { enabled ->
                    displayAnalysisMeasurements = enabled
                    setShowAnalysisMeasurements(context, enabled)
                },
                servingSideProgress = inference.takeIf {
                    it.projectId == selectedProject.id && it.servingSideJob
                }?.progress,
                servingSideProgressDetail = inference.takeIf {
                    it.projectId == selectedProject.id && it.servingSideJob
                }?.detail,
                servingSideStepMeasurements = inference.takeIf {
                    it.projectId == selectedProject.id && it.servingSideJob
                }?.stepMeasurements.orEmpty(),
                sourceAvailable = sourceAvailable,
                relinkingSource = relinkingSource,
                relinkMessage = relinkMessage,
                relinkFailed = relinkFailed,
                onProjectUpdated = { updated ->
                    projects = projects.map { if (it.id == updated.id) updated else it }
                },
                onRelink = {
                    relinkTargetId = selectedProject.id
                    relinkPicker.launch(arrayOf("video/*"))
                },
                projectSelector = { beforeChange -> projectHeader(null, null, true, beforeChange) },
                onRestartTour = {
                    GuidedTourStore.restart(context, GuidedTourStage.EDITOR)
                    guidedTourRestartSignal++
                },
                guidedTourTargets = guidedTourTargets,
                guidedTourRestartSignal = guidedTourRestartSignal,
            )
        }
    }
}

@Composable
internal fun DraftRecoveryPanel(
    onRetry: () -> Unit,
    onImport: () -> Unit,
    onReset: () -> Unit,
    resetFailed: Boolean,
    importing: Boolean,
    importMessage: String?,
    importError: String?,
    onCancelImport: () -> Unit,
) {
    var confirmReset by remember { mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Saved edits could not be opened", style = MaterialTheme.typography.titleLarge)
        Text("Your saved edits are unchanged. Try again, or import an exported project backup to recover your review as a separate project.")
        if (resetFailed) Text("The saved review could not be removed. It is still protected. Try again when device storage is available.", color = Danger)
        if (importMessage != null) Text(
            importMessage,
            modifier = Modifier.testTag("draft-recovery-import-status").semantics { liveRegion = LiveRegionMode.Polite },
        )
        if (importError != null) Text(
            "Project backup could not be imported: $importError",
            color = Danger,
            modifier = Modifier.testTag("draft-recovery-import-error").semantics { liveRegion = LiveRegionMode.Polite },
        )
        if (importing) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth().testTag("draft-recovery-import-progress"))
            OutlinedButton(onClick = onCancelImport, modifier = Modifier.testTag("draft-recovery-cancel-import")) {
                Text("Cancel import")
            }
        }
        OutlinedButton(onClick = onRetry, enabled = !importing, modifier = Modifier.testTag("draft-recovery-retry")) {
            Text("Try again")
        }
        OutlinedButton(onClick = onImport, enabled = !importing, modifier = Modifier.testTag("draft-recovery-import")) {
            Text("Import project backup")
        }
        OutlinedButton(
            onClick = { confirmReset = true },
            enabled = !importing,
            colors = ButtonDefaults.outlinedButtonColors(contentColor = Danger),
            modifier = Modifier.testTag("draft-recovery-reset"),
        ) { Text("Reset saved review") }
    }
    if (confirmReset) {
        AlertDialog(
            onDismissRequest = { confirmReset = false },
            title = { Text("Discard saved edits?") },
            text = { Text("This permanently removes the unreadable review and starts from the original analysis. Keep it if you want to recover it with a compatible app version or a backup.") },
            confirmButton = {
                TextButton(
                    onClick = { confirmReset = false; onReset() },
                    colors = ButtonDefaults.textButtonColors(contentColor = Danger),
                    modifier = Modifier.testTag("draft-recovery-confirm-reset"),
                ) { Text("Discard edits and reset") }
            },
            dismissButton = {
                TextButton(onClick = { confirmReset = false }) { Text("Keep saved edits") }
            },
        )
    }
}

@Composable
private fun ProjectHeaderBar(
    projects: List<NativeProject>,
    selected: NativeProject?,
    creatingNew: Boolean,
    queueCount: Int,
    exportQueueCount: Int,
    exportStatuses: Map<String, ExportJobStatus>,
    editorSummary: EditorProjectSummary?,
    onSelect: (NativeProject) -> Unit,
    onNew: () -> Unit,
    onDelete: () -> Unit,
    onRestartTour: () -> Unit,
    guidedTourTargets: GuidedTourTargets? = null,
    onOpenSettings: () -> Unit,
    selectorOnly: Boolean = false,
) {
    var expanded by remember { mutableStateOf(false) }
    var projectMenuExpanded by remember { mutableStateOf(false) }
    if (selectorOnly) {
        BoxWithConstraints {
        val deleteWidth = if (selected != null && !creatingNew) 44.dp else 0.dp
        val selectorMaximumWidth = (maxWidth - deleteWidth).coerceAtLeast(0.dp)
        Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.widthIn(max = selectorMaximumWidth)) {
            OutlinedButton(onClick = { expanded = true },
                modifier = Modifier.heightIn(min = 44.dp).testTag("editor-project-selector")
                    .semantics { contentDescription = "Select project" },
                shape = RoundedCornerShape(6.dp),
                contentPadding = PaddingValues(horizontal = 8.dp)) {
                Column(Modifier.weight(1f, fill = false).testTag("editor-project-label"), horizontalAlignment = Alignment.Start) {
                    Text(selected?.source?.name ?: "Projects", maxLines = 1,
                        overflow = TextOverflow.Ellipsis, fontSize = 12.sp, lineHeight = 16.sp, textAlign = TextAlign.Start)
                }
                Text("▾", Modifier.padding(start = 6.dp).width(14.dp).testTag("editor-project-chevron"),
                    fontSize = 14.sp, color = Ink)
            }
            DropdownMenu(expanded, onDismissRequest = { expanded = false }) {
                DropdownMenuItem(text = { Text("Start a new video…") }, onClick = { expanded = false; onNew() })
                projects.forEach { project ->
                    DropdownMenuItem(text = { Column {
                        Text(project.source.name, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        Text("${RallyModels.shortLabel(project.modelId)} - ${projectStatusLabel(project, exportStatuses[project.id])}",
                            color = Muted, fontSize = 12.sp)
                    } },
                        modifier = Modifier.semantics { this.selected = project.id == selected?.id },
                        onClick = { expanded = false; onSelect(project) })
                }
            }
        }
        if (selected != null && !creatingNew) {
            IconButton(onClick = onDelete, modifier = Modifier.size(44.dp).testTag("editor-delete-project")) {
                Icon(painterResource(R.drawable.ic_delete), contentDescription = "Delete current project",
                    tint = Muted, modifier = Modifier.size(20.dp))
            }
        }
        }
        }
        return
    }
    val context = LocalContext.current
    val versionName = remember(context) {
        context.packageManager.getPackageInfo(
            context.packageName,
            PackageManager.PackageInfoFlags.of(0),
        ).versionName ?: "unknown"
    }
    Surface(
        color = Paper,
        shape = RoundedCornerShape(10.dp),
        modifier = Modifier.border(1.dp, Rail, RoundedCornerShape(10.dp)),
    ) {
        BoxWithConstraints {
            if (maxWidth >= 840.dp && editorSummary != null) {
                val condensed = maxWidth < 1100.dp
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(if (condensed) 5.dp else 8.dp),
                ) {
                    VolleySpliceBrand(compact = condensed)
                    Box(Modifier.width(if (condensed) 160.dp else 250.dp)) {
                        Column(verticalArrangement = Arrangement.spacedBy(0.dp)) {
                            Text(
                                "CURRENT REVIEW",
                                color = Green,
                                fontSize = 7.sp,
                                fontWeight = FontWeight.Black,
                                letterSpacing = .7.sp,
                            )
                            OutlinedButton(
                                onClick = { expanded = true },
                                modifier = Modifier.fillMaxWidth().height(32.dp).testTag("project-selector"),
                                shape = RoundedCornerShape(5.dp),
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                            ) {
                                Text(
                                    if (creatingNew || selected == null) "＋ Start a new video…" else selected.source.name,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    fontSize = 10.sp,
                                )
                            }
                        }
                        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                            DropdownMenuItem(
                                modifier = Modifier.testTag("new-project"),
                                text = { Text("＋ Start a new video…") },
                                onClick = { expanded = false; onNew() },
                            )
                            projects.forEach { project ->
                                DropdownMenuItem(
                                    text = {
                                        Column {
                                            Text(project.source.name, maxLines = 1)
                                            Text(
                                                "${RallyModels.shortLabel(project.modelId)} - ${projectStatusLabel(project, exportStatuses[project.id])}",
                                                color = Muted,
                                                fontSize = 10.sp,
                                            )
                                        }
                                    },
                                    onClick = { expanded = false; onSelect(project) },
                                )
                            }
                        }
                    }
                    Row(
                        Modifier.width(if (condensed) 112.dp else 200.dp),
                    ) {
                        HeaderWorkflowTab(
                            label = "Review",
                            selected = editorSummary.desktopTab == DesktopEditorTab.REVIEW,
                            onClick = { editorSummary.onDesktopTab(DesktopEditorTab.REVIEW) },
                            modifier = Modifier.weight(1f),
                        )
                        HeaderWorkflowTab(
                            label = "Export",
                            selected = editorSummary.desktopTab == DesktopEditorTab.EXPORT,
                            onClick = { editorSummary.onDesktopTab(DesktopEditorTab.EXPORT) },
                            modifier = Modifier
                                .weight(1f)
                                .guidedTourTarget("editor-export", guidedTourTargets),
                        )
                    }
                    Spacer(Modifier.weight(1f))
                    HeaderReviewQueue(
                        label = "Review cleanup",
                        count = editorSummary.cleanupReviewCount,
                        onClick = editorSummary.onReviewCleanup,
                        condensed = condensed,
                        modifier = Modifier.guidedTourTarget("editor-review-queues", guidedTourTargets),
                    )
                    HeaderReviewQueue(
                        label = "Review clips",
                        count = editorSummary.clipReviewCount,
                        onClick = editorSummary.onReviewClips,
                        condensed = condensed,
                    )
                    HeaderReviewQueue(
                        label = "Review serves",
                        count = editorSummary.serveReviewCount,
                        onClick = editorSummary.onReviewServes,
                        condensed = condensed,
                    )
                    if (!condensed) HeaderStat(editorSummary.kept.toString(), "clips included")
                    HeaderStat(compactTime(editorSummary.outputDurationMs), "planned video")
                    IconButton(
                        onClick = onOpenSettings,
                        modifier = Modifier
                            .size(40.dp)
                            .testTag("open-settings")
                            .guidedTourTarget("editor-settings", guidedTourTargets),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_settings),
                            contentDescription = "Settings",
                            tint = Ink,
                        )
                    }
                    Box {
                        TextButton(
                            onClick = { projectMenuExpanded = true },
                            modifier = Modifier.height(40.dp),
                            contentPadding = PaddingValues(horizontal = 5.dp, vertical = 0.dp),
                        ) { Text("More", fontSize = 11.sp) }
                        DropdownMenu(
                            expanded = projectMenuExpanded,
                            onDismissRequest = { projectMenuExpanded = false },
                        ) {
                            DropdownMenuItem(
                                text = { Text("Restart guided tour") },
                                onClick = { projectMenuExpanded = false; onRestartTour() },
                            )
                            if (selected != null && !creatingNew) {
                                DropdownMenuItem(
                                    text = { Text("Delete current project", color = Danger) },
                                    onClick = { projectMenuExpanded = false; onDelete() },
                                )
                            }
                        }
                    }
                }
            } else {
        Column(
            Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                VolleySpliceBrand()
                Spacer(Modifier.width(8.dp))
                Box(Modifier.weight(1f)) {
                    Surface(color = SoftPanel, shape = RoundedCornerShape(4.dp)) {
                        Text(
                            "VIDEO EDITOR · v$versionName",
                            Modifier.padding(horizontal = 6.dp, vertical = 4.dp),
                            color = Muted,
                            fontSize = 8.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = .7.sp,
                        )
                    }
                }
                IconButton(
                    onClick = onOpenSettings,
                    modifier = Modifier
                        .testTag("open-settings")
                        .guidedTourTarget("editor-settings", guidedTourTargets),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_settings),
                        contentDescription = "Settings",
                        tint = Ink,
                    )
                }
            }
            Row(verticalAlignment = Alignment.Bottom) {
                Box(Modifier.weight(1f)) {
                    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                        Text(
                            "CURRENT PROJECT",
                            color = Green,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Black,
                            letterSpacing = .9.sp,
                        )
                        OutlinedButton(
                            onClick = { expanded = true },
                            modifier = Modifier.fillMaxWidth().testTag("project-selector"),
                            shape = RoundedCornerShape(6.dp),
                        ) {
                            Text(
                                if (creatingNew || selected == null) "＋ Start a new video…"
                                else "${selected.source.name} - ${projectStatusLabel(selected, exportStatuses[selected.id])}",
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                    DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                        DropdownMenuItem(
                            modifier = Modifier.testTag("new-project"),
                            text = { Text("＋ Start a new video…") },
                            onClick = { expanded = false; onNew() },
                        )
                        projects.forEach { project ->
                            DropdownMenuItem(
                                text = {
                                    Column {
                                        Text(project.source.name, maxLines = 1)
                                        Text(
                                            "${RallyModels.shortLabel(project.modelId)} - ${projectStatusLabel(project, exportStatuses[project.id])}",
                                            color = Muted,
                                            fontSize = 11.sp,
                                        )
                                    }
                                },
                                onClick = { expanded = false; onSelect(project) },
                            )
                        }
                    }
                }
                Box {
                    TextButton(onClick = { projectMenuExpanded = true }) { Text("More") }
                    DropdownMenu(
                        expanded = projectMenuExpanded,
                        onDismissRequest = { projectMenuExpanded = false },
                    ) {
                        DropdownMenuItem(
                            text = { Text("Restart guided tour") },
                            onClick = { projectMenuExpanded = false; onRestartTour() },
                        )
                        if (selected != null && !creatingNew) {
                            DropdownMenuItem(
                                text = { Text("Delete current project", color = Danger) },
                                onClick = { projectMenuExpanded = false; onDelete() },
                            )
                        }
                    }
                }
            }
            if (queueCount > 0 || exportQueueCount > 0) {
                Text(
                    when {
                        queueCount == 0 -> "$exportQueueCount saving"
                        exportQueueCount == 0 -> "$queueCount preparing"
                        else -> "$queueCount preparing · $exportQueueCount saving"
                    },
                    color = Green,
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
            }
        }
    }
}

@Composable
private fun HeaderStat(value: String, label: String) {
    Column(
        modifier = Modifier
            .width(70.dp)
            .height(40.dp)
            .border(1.dp, Rail, RoundedCornerShape(5.dp))
            .padding(horizontal = 4.dp, vertical = 2.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Text(value, color = Ink, fontFamily = FontFamily.Monospace, fontSize = 12.sp, fontWeight = FontWeight.Bold)
        Text(label, color = Muted, fontSize = 8.sp, lineHeight = 9.sp, maxLines = 1)
    }
}

@Composable
private fun EditorHeaderReview(label: String, count: Int, onClick: () -> Unit, modifier: Modifier) {
    Button(onClick = onClick, enabled = count > 0,
        modifier = modifier.heightIn(min = 48.dp).widthIn(min = 44.dp),
        shape = RoundedCornerShape(5.dp), contentPadding = PaddingValues(horizontal = 5.dp, vertical = 3.dp),
        colors = ButtonDefaults.buttonColors(containerColor = Acid, contentColor = Ink,
            disabledContainerColor = SoftPanel, disabledContentColor = Muted)) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(count.toString(), fontSize = 11.sp, lineHeight = 13.sp, fontWeight = FontWeight.SemiBold)
            Text(label.replace(" ", "\n"), fontSize = 9.sp, lineHeight = 10.sp,
                textAlign = TextAlign.Center, maxLines = 2)
        }
    }
}

@Composable
private fun EditorHeaderValue(value: String, label: String, modifier: Modifier) {
    Column(modifier.width(52.dp).heightIn(min = 48.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center) {
        Text(value, fontSize = 12.sp, lineHeight = 14.sp, fontWeight = FontWeight.SemiBold)
        Text(label, fontSize = 11.sp, lineHeight = 12.sp, textAlign = TextAlign.Center, maxLines = 2)
    }
}

@Composable
private fun HeaderWorkflowTab(
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .height(32.dp)
            .clip(RoundedCornerShape(4.dp))
            .clickable(onClick = onClick)
            .padding(top = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(
            label,
            color = if (selected) Ink else Muted,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
        Box(
            Modifier
                .fillMaxWidth()
                .height(2.dp)
                .background(if (selected) Green else Rail),
        )
    }
}

@Composable
private fun HeaderReviewQueue(
    label: String,
    count: Int,
    onClick: () -> Unit,
    condensed: Boolean,
    modifier: Modifier = Modifier,
) {
    Button(
        onClick = onClick,
        enabled = count > 0,
        modifier = modifier
            .width(if (condensed) 68.dp else 92.dp)
            .height(40.dp),
        shape = RoundedCornerShape(5.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Acid,
            contentColor = Ink,
            disabledContainerColor = SoftPanel,
            disabledContentColor = Muted,
        ),
        contentPadding = PaddingValues(horizontal = 3.dp, vertical = 1.dp),
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(count.toString(), fontFamily = FontFamily.Monospace, fontSize = 10.sp, fontWeight = FontWeight.Bold)
            Text(
                label.replace(" ", "\n"),
                fontSize = if (condensed) 7.sp else 8.sp,
                lineHeight = if (condensed) 8.sp else 9.sp,
                maxLines = 2,
                textAlign = TextAlign.Center,
            )
        }
    }
}

@Composable
internal fun AppSettingsDialog(
    displayAnalysisMeasurements: Boolean,
    onDisplayAnalysisMeasurements: (Boolean) -> Unit,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    var storeError by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Settings") },
        text = {
            Column(
                Modifier.fillMaxWidth().heightIn(max = 560.dp).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text("DISPLAY", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                UiScaleControl()
                HorizontalDivider(color = Rail)
                Text("Enjoying VolleySplice? A Google Play rating helps other volleyball players find it.")
                OutlinedButton(
                    onClick = {
                        storeError = !AppRating.openPlayStore(context)
                        if (!storeError) onDismiss()
                    },
                    modifier = Modifier.fillMaxWidth().testTag("settings-rate-app"),
                ) { Text("Rate VolleySplice on Google Play") }
                if (storeError) {
                    Text("Google Play could not be opened on this device.", color = Danger, fontSize = 12.sp)
                }
                AnalysisMeasurementsSetting(
                    checked = displayAnalysisMeasurements,
                    onCheckedChange = onDisplayAnalysisMeasurements,
                )
                Text(
                    "Rating opens Google Play. VolleySplice does not send your videos or rating activity anywhere.",
                    color = Muted,
                    fontSize = 12.sp,
                )
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } },
    )
}

private val cleanupPolicies = listOf(
    SuppressionPolicyEngine.Policy.NONE,
    SuppressionPolicyEngine.Policy.CONSERVATIVE,
    SuppressionPolicyEngine.Policy.BALANCED,
    SuppressionPolicyEngine.Policy.AGGRESSIVE,
)

private fun cleanupLabel(policy: SuppressionPolicyEngine.Policy): String = when (policy) {
    SuppressionPolicyEngine.Policy.NONE -> "Off"
    SuppressionPolicyEngine.Policy.CONSERVATIVE -> "Light"
    SuppressionPolicyEngine.Policy.BALANCED -> "Recommended"
    SuppressionPolicyEngine.Policy.AGGRESSIVE -> "Strong"
}

@Composable
private fun EditorSettingsDialog(
    savingProject: Boolean,
    onSaveProject: () -> Unit,
    onResetProject: () -> Unit,
    cleanupSupported: Boolean,
    cleanupAvailable: Boolean,
    cleanupPreparing: Boolean,
    cleanupPolicy: SuppressionPolicyEngine.Policy,
    beforePaddingMs: Long,
    afterPaddingMs: Long,
    joinGapMs: Long,
    reviewThreshold: Float,
    displayAnalysisMeasurements: Boolean,
    onCleanupPolicy: (SuppressionPolicyEngine.Policy) -> Unit,
    onPrepareCleanup: () -> Unit,
    onBeforePadding: (Long) -> Unit,
    onAfterPadding: (Long) -> Unit,
    onJoinGap: (Long) -> Unit,
    onReviewThreshold: (Float) -> Unit,
    onDisplayAnalysisMeasurements: (Boolean) -> Unit,
    onRestartTour: () -> Unit,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    var storeError by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Settings") },
        text = {
            Column(
                Modifier.heightIn(max = 560.dp).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Text("PROJECT SETTINGS", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                OutlinedButton(onClick = onSaveProject, enabled = !savingProject,
                    modifier = Modifier.fillMaxWidth().testTag("settings-save-project")) {
                    Text(if (savingProject) "Saving project…" else "Save project")
                }
                OutlinedButton(onClick = onResetProject,
                    modifier = Modifier.fillMaxWidth().testTag("settings-reset-project")) { Text("Start this review over", color = Danger) }
                HorizontalDivider(color = Rail)
                Text("DISPLAY", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                UiScaleControl()
                HorizontalDivider(color = Rail)
                Text("FINE-TUNE THE FINAL VIDEO", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                if (cleanupSupported) Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Automatic cleanup", Modifier.weight(1f), fontWeight = FontWeight.SemiBold)
                        Text(
                            if (cleanupAvailable) cleanupLabel(cleanupPolicy) else "Not added",
                            color = if (cleanupAvailable) Green else Muted,
                            fontSize = 12.sp,
                        )
                    }
                    Text(
                        "Leaves out likely non-play moments. You can restore anything while reviewing.",
                        color = Muted,
                        fontSize = 12.sp,
                    )
                    if (cleanupAvailable) {
                        Slider(
                            value = cleanupPolicies.indexOf(cleanupPolicy).coerceAtLeast(0).toFloat(),
                            onValueChange = { value ->
                                onCleanupPolicy(cleanupPolicies[value.roundToInt().coerceIn(cleanupPolicies.indices)])
                            },
                            valueRange = 0f..cleanupPolicies.lastIndex.toFloat(),
                            steps = cleanupPolicies.size - 2,
                        )
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("Off", color = Muted, fontSize = 10.sp)
                            Text("Strong", color = Muted, fontSize = 10.sp)
                        }
                    } else {
                        OutlinedButton(
                            enabled = !cleanupPreparing,
                            onClick = onPrepareCleanup,
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text(if (cleanupPreparing) "Adding cleanup…" else "Add automatic cleanup") }
                    }
                }
                PaddingControl("Extra time before each clip", beforePaddingMs, onBeforePadding)
                PaddingControl("Extra time after each clip", afterPaddingMs, onAfterPadding)
                PaddingControl("Keep short breaks under", joinGapMs, onJoinGap)
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text("Clips to check", fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                    Text("Move toward More to have VolleySplice flag more suggested clips for review.", color = Muted, fontSize = 12.sp)
                    Slider(
                        value = reviewThreshold,
                        onValueChange = onReviewThreshold,
                        valueRange = 0f..1f,
                        steps = 19,
                    )
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Text("Fewer", color = Muted, fontSize = 10.sp)
                        Text("More", color = Muted, fontSize = 10.sp)
                    }
                }
                HorizontalDivider(color = Rail)
                AnalysisMeasurementsSetting(
                    checked = displayAnalysisMeasurements,
                    onCheckedChange = onDisplayAnalysisMeasurements,
                )
                HorizontalDivider(color = Rail)
                Text("Version ${BuildConfig.VERSION_NAME}", color = Muted, fontSize = 12.sp,
                    modifier = Modifier.testTag("settings-app-version"))
                OutlinedButton(onClick = onRestartTour,
                    modifier = Modifier.fillMaxWidth().testTag("settings-reset-tutorial")) { Text("Reset tutorial") }
                Text("Enjoying VolleySplice? A Google Play rating helps other volleyball players find it.")
                OutlinedButton(
                    onClick = {
                        storeError = !AppRating.openPlayStore(context)
                        if (!storeError) onDismiss()
                    },
                    modifier = Modifier.fillMaxWidth().testTag("settings-rate-app"),
                ) { Text("Rate VolleySplice on Google Play") }
                if (storeError) {
                    Text("Google Play could not be opened on this device.", color = Danger, fontSize = 12.sp)
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Done") } },
    )
}

@Composable
private fun UiScaleControl() {
    val setting = LocalUiScaleSetting.current
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("UI size", Modifier.weight(1f), fontWeight = FontWeight.SemiBold)
            Text(
                "${(setting.scale * 100).roundToInt()}%",
                color = Green,
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold,
            )
        }
        Text(
            "Scales the interface on top of Android's screen sizing. Use a smaller size to fit more in landscape.",
            color = Muted,
            fontSize = 10.sp,
        )
        Slider(
            value = setting.scale,
            onValueChange = setting.onScaleChange,
            valueRange = UI_SCALE_MIN..UI_SCALE_MAX,
            steps = 9,
            modifier = Modifier.testTag("settings-ui-scale"),
        )
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("Smaller", color = Muted, fontSize = 10.sp)
            Spacer(Modifier.weight(1f))
            TextButton(
                onClick = { setting.onScaleChange(UI_SCALE_DEFAULT) },
                enabled = setting.scale != UI_SCALE_DEFAULT,
                modifier = Modifier.testTag("settings-ui-scale-default"),
            ) { Text("Default") }
            Spacer(Modifier.weight(1f))
            Text("Larger", color = Muted, fontSize = 10.sp)
        }
    }
}

@Composable
private fun AnalysisMeasurementsSetting(
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        Modifier.fillMaxWidth().clickable { onCheckedChange(!checked) },
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Checkbox(checked = checked, onCheckedChange = onCheckedChange,
            modifier = Modifier.semantics { contentDescription = "Show analysis measurements" })
        Column(Modifier.weight(1f)) {
            Text("Show analysis measurements", fontWeight = FontWeight.SemiBold)
            Text("Show developer timing details in the editor.", color = Muted, fontSize = 11.sp)
        }
    }
}

@Composable
private fun ProjectInferenceCard(
    project: NativeProject,
    state: InferenceUiState,
    sourceAvailable: Boolean?,
    relinkingSource: Boolean,
    relinkMessage: String?,
    onRelink: () -> Unit,
    onRetry: () -> Unit,
) {
    SectionCard("GETTING YOUR CLIPS READY", project.source.name) {
        Text(
            when (project.status) {
                ProjectStatus.QUEUED -> "Waiting to start"
                ProjectStatus.ANALYZING -> "VolleySplice is finding the rallies on this device"
                ProjectStatus.ERROR -> "VolleySplice could not finish preparing this video"
                ProjectStatus.READY -> "Your suggested clips are ready"
            },
            color = Muted,
        )
        if (project.status == ProjectStatus.ANALYZING || state.progress > 0f) {
            if (state.stepMeasurements.firstOrNull()?.id?.startsWith("recording-") == true) {
                Text("${(state.progress * 100).toInt()}% overall", color = Muted, fontSize = 12.sp)
                LinearProgressIndicator(progress = { state.progress }, modifier = Modifier.fillMaxWidth())
            } else if (state.stepMeasurements.isEmpty()) {
                if (state.stage == "opening" || state.stage == "video-preparing" || state.stage.isBlank()) {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    Text(state.detail.ifBlank { "Preparing video before frame scanning begins" }, color = Muted, fontSize = 12.sp)
                } else LinearProgressIndicator(progress = { state.progress }, modifier = Modifier.fillMaxWidth())
            }
        }
        val detail = state.detail.ifBlank { project.error.orEmpty() }
        if (project.status == ProjectStatus.ERROR && detail.isNotBlank()) {
            Text(detail, fontSize = 12.sp, color = Danger)
        } else if (project.status == ProjectStatus.ANALYZING) {
            Text("Keep VolleySplice open while it prepares the review.", fontSize = 12.sp, color = Muted)
        }
        state.performance?.takeIf {
            state.stepMeasurements.isEmpty() && state.stage == "video"
        }?.let { stats ->
            Text(
                String.format(
                    Locale.US,
                    "%,d / %,d source frames · %.1f feature frames/s · %.2fx realtime",
                    stats.decodedSourceFrames(), stats.totalFrames(),
                    stats.framesPerSecond(), stats.realtimeRatio(),
                ),
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
            )
            Text(
                "${secondsLabel(stats.elapsedSeconds())} elapsed · ${secondsLabel(stats.etaSeconds())} video ETA",
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                color = Muted,
            )
        }
        if (state.stepMeasurements.isNotEmpty()) {
            InferenceProgressMeasurementsPanel(
                steps = state.stepMeasurements,
                performance = state.performance,
            )
        }
        Text("Your video stays on this device.", color = Muted, fontSize = 11.sp)
        if (sourceAvailable == false) {
            Text(
                relinkMessage
                    ?: "Choose the original video again so VolleySplice can continue.",
                color = Danger,
                fontSize = 12.sp,
            )
            if (project.source.recordings.isNotEmpty()) {
                SourceFileNames(project.source.recordings, project.source.name, Muted)
            }
            Button(enabled = !relinkingSource, onClick = onRelink) {
                Text(if (relinkingSource) "Checking…" else if (project.source.recordings.isNotEmpty()) "Choose all original videos" else "Choose original video")
            }
        }
        if (project.status == ProjectStatus.ERROR) {
            Button(enabled = sourceAvailable != false, onClick = onRetry) { Text("Retry") }
        }
    }
}

@Composable
internal fun InferenceProgressMeasurementsPanel(
    steps: List<InferenceStepMeasurement>,
    performance: AnalysisTypes.PerformanceStats? = null,
    compact: Boolean = false,
) {
    if (steps.isEmpty()) return
    var sinceSnapshotMs by remember(steps) { mutableLongStateOf(0L) }
    LaunchedEffect(steps) {
        if (steps.none { it.status == InferenceStepStatus.RUNNING }) return@LaunchedEffect
        val started = withFrameNanos { it }
        while (true) {
            delay(250)
            withFrameNanos { sinceSnapshotMs = (it - started).coerceAtLeast(0L) / 1_000_000L }
        }
    }
    val displayedSteps = steps.map { step ->
        if (step.status == InferenceStepStatus.RUNNING)
            step.copy(elapsedMilliseconds = step.elapsedMilliseconds + sinceSnapshotMs)
        else step
    }
    Surface(
        modifier = Modifier.fillMaxWidth().border(1.dp, Rail, RoundedCornerShape(8.dp)),
        color = Paper,
        shape = RoundedCornerShape(8.dp),
    ) {
        Column(
            Modifier.fillMaxWidth().padding(if (compact) 8.dp else 12.dp),
            verticalArrangement = Arrangement.spacedBy(if (compact) 7.dp else 10.dp),
        ) {
            displayedSteps.forEachIndexed { index, step ->
                val displayedFraction = step.preparationFraction ?: step.fraction
                val percent = (displayedFraction * 100).roundToInt()
                val elapsedSeconds = step.elapsedMilliseconds / 1_000.0
                val videoPerformance = performance?.takeIf {
                    step.id == "video" && !step.indeterminate && step.preparationFraction == null && it.framesPerSecond() > 0.0
                }
                val etaSeconds = if (
                    step.status == InferenceStepStatus.RUNNING &&
                    step.fraction >= .03 && elapsedSeconds >= .5
                ) {
                    videoPerformance?.etaSeconds()?.takeIf { it.isFinite() && it >= 0.0 }
                        ?: (elapsedSeconds * (1.0 - step.fraction) / step.fraction)
                } else null
                val measuredRate = when {
                    videoPerformance != null && videoPerformance.realtimeRatio() > 0.0 ->
                        String.format(
                            Locale.US,
                            "%.1f frames/s · %.2fx realtime",
                            videoPerformance.framesPerSecond(),
                            videoPerformance.realtimeRatio(),
                        )
                    videoPerformance != null ->
                        String.format(Locale.US, "%.1f frames/s", videoPerformance.framesPerSecond())
                    step.status == InferenceStepStatus.RUNNING && elapsedSeconds >= .5 && step.fraction > 0.0 ->
                        String.format(Locale.US, "%.1f%%/s", step.fraction * 100.0 / elapsedSeconds)
                    step.status == InferenceStepStatus.COMPLETE -> "Completed"
                    step.status == InferenceStepStatus.ERROR -> "Stopped"
                    step.status == InferenceStepStatus.PENDING -> "Waiting"
                    else -> "Measuring…"
                }
                val metrics = when (step.status) {
                    InferenceStepStatus.RUNNING -> if (step.preparationFraction != null) {
                        "Timestamp scan: $percent% · ${measurementDuration(step.elapsedMilliseconds)} elapsed"
                    } else if (step.indeterminate) {
                        "Preparing · ${measurementDuration(step.elapsedMilliseconds)} elapsed"
                    } else
                        "$percent% · $measuredRate · ${measurementDuration(step.elapsedMilliseconds)} elapsed · " +
                            if (etaSeconds != null) "ETA ${secondsLabel(etaSeconds)}" else "estimating ETA"
                    InferenceStepStatus.COMPLETE -> buildList {
                        add("${measurementDuration(step.elapsedMilliseconds)} elapsed")
                        if (measuredRate != "Completed") add(measuredRate)
                    }.joinToString(" · ")
                    InferenceStepStatus.ERROR ->
                        "Stopped after ${measurementDuration(step.elapsedMilliseconds)}"
                    InferenceStepStatus.PENDING -> null
                }
                Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            (index + 1).toString().padStart(2, '0'),
                            color = Muted,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                        )
                        Text(
                            step.label,
                            Modifier.weight(1f).padding(horizontal = 8.dp),
                            fontSize = if (compact) 11.sp else 13.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            when (step.status) {
                                InferenceStepStatus.PENDING -> "QUEUED"
                                InferenceStepStatus.RUNNING -> "RUNNING"
                                InferenceStepStatus.COMPLETE -> "DONE"
                                InferenceStepStatus.ERROR -> "ERROR"
                            },
                            color = when (step.status) {
                                InferenceStepStatus.RUNNING -> Orange
                                InferenceStepStatus.COMPLETE -> Green
                                InferenceStepStatus.ERROR -> Danger
                                InferenceStepStatus.PENDING -> Muted
                            },
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                    if (step.indeterminate && step.status == InferenceStepStatus.RUNNING) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    } else LinearProgressIndicator(
                        progress = { displayedFraction.toFloat() },
                        modifier = Modifier.fillMaxWidth(),
                    )
                    metrics?.let {
                        Text(
                            it,
                            color = Muted,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                        )
                    }
                    if (step.status == InferenceStepStatus.RUNNING ||
                        step.status == InferenceStepStatus.ERROR
                    ) {
                        Text(step.detail, color = Muted, fontSize = 9.sp, maxLines = 2)
                    }
                }
                if (index < steps.lastIndex) HorizontalDivider(color = Rail)
            }
            Text(
                "Total elapsed · ${measurementDuration(displayedSteps.sumOf { it.elapsedMilliseconds })}",
                color = Muted,
                fontFamily = FontFamily.Monospace,
                fontSize = 10.sp,
            )
        }
    }
}

@Composable
private fun AnalysisMeasurementsCard(runs: List<AnalysisRunMeasurements>) {
    var expandedRun by remember(runs) { mutableStateOf<String?>(null) }
    SectionCard(
        "ANALYSIS MEASUREMENTS",
        if (runs.isEmpty()) "Stored with this project after inference"
        else "${runs.size} saved ${if (runs.size == 1) "run" else "runs"} · persisted in project information",
    ) {
        if (runs.isEmpty()) {
            Text(
                "This project predates saved measurements. The next full or score-tracking inference run will populate this card.",
                color = Muted,
                fontSize = 12.sp,
            )
            return@SectionCard
        }
        runs.forEachIndexed { runIndex, run ->
            val runKey = "${run.kind.wireName}-${run.completedAtMs}"
            val stages = run.stageMilliseconds.filter { (key, value) ->
                value > 0.0 && !(key == "inference" && "rally_inference" in run.stageMilliseconds)
            }
            Surface(
                modifier = Modifier.fillMaxWidth().border(1.dp, Rail, RoundedCornerShape(6.dp)),
                color = Paper,
                shape = RoundedCornerShape(6.dp),
            ) {
                Column(
                    Modifier.fillMaxWidth().padding(10.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(run.kind.label, fontWeight = FontWeight.SemiBold)
                            Text(
                                if (run.succeeded) "COMPLETED" else "STOPPED · ${run.error.orEmpty()}",
                                color = if (run.succeeded) Green else Danger,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.sp,
                                maxLines = 2,
                            )
                        }
                        Text(
                            measurementDuration(run.totalMilliseconds),
                            color = Ink,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                    stages.forEach { (key, milliseconds) ->
                        MeasurementRow(measurementLabel(key), milliseconds)
                    }
                    measurementCounterSummary(run.counters)?.let { summary ->
                        Text(summary, color = Muted, fontFamily = FontFamily.Monospace, fontSize = 10.sp)
                    }
                    if (run.profileMilliseconds.isNotEmpty()) {
                        TextButton(onClick = {
                            expandedRun = if (expandedRun == runKey) null else runKey
                        }) {
                            Text(
                                if (expandedRun == runKey) "Hide detailed feature timings"
                                else "Show ${run.profileMilliseconds.size} detailed feature timings",
                            )
                        }
                        if (expandedRun == runKey) {
                            Text(
                                "Profiler measurements can overlap because parent and child operations are both retained.",
                                color = Muted,
                                fontSize = 10.sp,
                            )
                            run.profileMilliseconds.forEach { (key, milliseconds) ->
                                MeasurementRow(measurementLabel(key), milliseconds, compact = true)
                            }
                        }
                    }
                }
            }
            if (runIndex < runs.lastIndex) Spacer(Modifier.height(2.dp))
        }
    }
}

@Composable
private fun MeasurementRow(label: String, milliseconds: Double, compact: Boolean = false) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(
            label,
            Modifier.weight(1f),
            color = if (compact) Muted else Ink,
            fontSize = if (compact) 10.sp else 12.sp,
        )
        Text(
            measurementDuration(milliseconds),
            color = Muted,
            fontFamily = FontFamily.Monospace,
            fontSize = if (compact) 10.sp else 12.sp,
        )
    }
}

private fun measurementDuration(milliseconds: Double): String = when {
    !milliseconds.isFinite() || milliseconds < 0.0 -> "—"
    milliseconds < 1.0 -> String.format(Locale.US, "%.2f ms", milliseconds)
    milliseconds < 1_000.0 -> String.format(Locale.US, "%.0f ms", milliseconds)
    else -> compactTime(milliseconds.roundToLong())
}

private fun measurementLabel(key: String): String = when (key) {
    "open" -> "Open recording and cache"
    "video", "video_decode_and_features" -> "Video feature generation"
    "audio", "audio_decode_and_features" -> "Audio feature generation"
    "contextualize" -> "Context and percentile features"
    "rally", "rally_inference" -> "Rally model inference"
    "score_specialists" -> "Score-tracking specialists"
    "score_planning" -> "Score request planning"
    "score_frame_decode" -> "Shared score-frame decoding"
    "serving-side", "serving_side" -> "Serving-side features and model"
    "side-switch", "side_switch" -> "Team-switch features and model"
    else -> key.split('/').joinToString(" · ") { segment ->
        segment.replace('_', ' ').replaceFirstChar { character ->
            character.titlecase(Locale.US)
        }
    }
}

private fun measurementCounterSummary(counters: Map<String, Long>): String? {
    val parts = buildList {
        counters["sample_rows"]?.let { add(String.format(Locale.US, "%,d feature rows", it)) }
        counters["decoded_video_frames"]?.let {
            add(String.format(Locale.US, "%,d decoded video frames", it))
        }
        counters["shared_requested_frames"]?.let {
            add(String.format(Locale.US, "%,d requested score frames", it))
        }
        counters["score_decoder_output_frames"]?.let {
            add(String.format(Locale.US, "%,d score decoder outputs", it))
        }
    }
    return parts.takeIf { it.isNotEmpty() }?.joinToString(" · ")
}

@Composable
private fun NewProjectIntro() {
    Surface(
        color = Paper,
        shape = RoundedCornerShape(10.dp),
        modifier = Modifier.fillMaxWidth().border(1.dp, Rail, RoundedCornerShape(10.dp)),
    ) {
        Column(
            Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 22.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                "Bump. Set. Splice.",
                color = Green,
                fontFamily = FontFamily.Monospace,
                fontSize = 10.sp,
                fontWeight = FontWeight.Black,
                letterSpacing = 1.sp,
            )
            Text(
                "Choose the game.\nVolleySplice finds the rallies.",
                color = Ink,
                fontSize = 30.sp,
                fontWeight = FontWeight.Black,
                lineHeight = 32.sp,
                letterSpacing = (-.8).sp,
            )
            Text(
                "Choose a game video, confirm the part to analyze, then let VolleySplice prepare the review timeline.",
                color = Muted,
                fontSize = 13.sp,
                lineHeight = 20.sp,
            )
            Column(
                Modifier.fillMaxWidth().border(1.dp, Rail, RoundedCornerShape(6.dp)),
            ) {
                Row(Modifier.fillMaxWidth()) {
                    PipelineStep(1, "Choose video", Modifier.weight(1f))
                    PipelineStep(2, "Set game window", Modifier.weight(1f))
                }
                HorizontalDivider(color = Rail)
                Row(Modifier.fillMaxWidth()) {
                    PipelineStep(3, "Analyze locally", Modifier.weight(1f))
                    PipelineStep(4, "Review rallies", Modifier.weight(1f))
                }
            }
            Text("Your video stays on this device.", color = Muted, fontSize = 11.sp)
        }
    }
}

@Composable
private fun PipelineStep(number: Int, label: String, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.padding(horizontal = 10.dp, vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Surface(color = Acid, shape = RoundedCornerShape(6.dp)) {
            Text(
                number.toString(),
                Modifier.size(28.dp).padding(top = 6.dp),
                color = Ink,
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                fontWeight = FontWeight.Black,
                textAlign = TextAlign.Center,
            )
        }
        Text(label, color = Ink, fontSize = 11.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun EditorWorkflow() {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        WorkflowStep(1, "Video", done = true)
        HorizontalDivider(Modifier.weight(1f).padding(horizontal = 8.dp), color = Rail)
        WorkflowStep(2, "Review", current = true)
        HorizontalDivider(Modifier.weight(1f).padding(horizontal = 8.dp), color = Rail)
        WorkflowStep(3, "Export")
    }
}

@Composable
private fun WorkflowStep(
    number: Int,
    label: String,
    done: Boolean = false,
    current: Boolean = false,
) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        Surface(
            color = if (done || current) Acid else Paper,
            shape = RoundedCornerShape(50),
            modifier = Modifier.border(
                1.dp,
                if (current) Green else Rail,
                RoundedCornerShape(50),
            ),
        ) {
            Text(
                number.toString(),
                Modifier.size(27.dp).padding(top = 5.dp),
                color = Ink,
                fontSize = 11.sp,
                fontWeight = FontWeight.Black,
                textAlign = TextAlign.Center,
            )
        }
        Text(label, color = if (done || current) Ink else Muted, fontSize = 10.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun CurrentSourceCard(filename: String, rallyCount: Int) {
    Surface(
        color = Paper,
        shape = RoundedCornerShape(10.dp),
        modifier = Modifier.fillMaxWidth().border(1.dp, Rail, RoundedCornerShape(10.dp)),
    ) {
        Column(
            Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 11.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                Column(Modifier.weight(1.2f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text("NOW REVIEWING", color = Orange, fontSize = 9.sp, fontWeight = FontWeight.Black, letterSpacing = .8.sp)
                    Text(filename, maxLines = 1, overflow = TextOverflow.Ellipsis, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                }
                Column(Modifier.weight(.8f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text("RALLIES FOUND", color = Orange, fontSize = 9.sp, fontWeight = FontWeight.Black, letterSpacing = .8.sp)
                    Text("$rallyCount suggested clips", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                }
            }
            Text("● Saved on this device", color = Green, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
        }
    }
}

private val recordingStartOptions = listOf(
    null to "Append", RecordingStart.SET to "New set", RecordingStart.MATCH to "New match",
)

@Composable
internal fun RecordingStartPicker(videoNumber: Int, mode: RecordingStart?, enabled: Boolean,
                                  onChange: (RecordingStart?) -> Unit) {
    val style = MaterialTheme.typography.labelLarge.copy(fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
    val measurer = rememberTextMeasurer()
    val inset = 3.dp
    val padding = 4.dp
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        // Measure in the actual font and density, including Android's accessibility scaling.
        val fits = with(LocalDensity.current) {
            val segmentWidth = (constraints.maxWidth - 2 * inset.roundToPx()) / recordingStartOptions.size
            segmentWidth >= 48.dp.roundToPx() && recordingStartOptions.all { (_, label) ->
                measurer.measure(label, style, softWrap = false).size.width + 2 * padding.roundToPx() <= segmentWidth
            }
        }
        if (fits) {
            Row(Modifier.fillMaxWidth().selectableGroup().background(TimelineTrackColor, RoundedCornerShape(12.dp))
                .padding(inset)) {
                for ((value, label) in recordingStartOptions) {
                    val chosen = value == mode
                    Box(
                        Modifier.weight(1f).heightIn(min = 48.dp).clip(RoundedCornerShape(9.dp))
                            .background(if (chosen) Green else Color.Transparent)
                            .selectable(selected = chosen, enabled = enabled, role = Role.RadioButton,
                                onClick = { onChange(value) })
                            .semantics { contentDescription = "Video $videoNumber, $label" }
                            .padding(horizontal = padding),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(label, style = style, maxLines = 1, color = if (chosen) Color.White else Ink)
                    }
                }
            }
        } else {
            var expanded by remember { mutableStateOf(false) }
            val current = recordingStartOptions.first { it.first == mode }.second
            Button(
                onClick = { expanded = true }, enabled = enabled,
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)
                    .semantics { contentDescription = "Video $videoNumber, $current" },
                colors = ButtonDefaults.buttonColors(containerColor = Green, contentColor = Color.White),
                shape = RoundedCornerShape(10.dp), contentPadding = PaddingValues(10.dp),
            ) {
                Text(current, style = style, modifier = Modifier.weight(1f))
                Text("▾")
            }
            DropdownMenu(expanded = expanded && enabled, onDismissRequest = { expanded = false }) {
                for ((value, label) in recordingStartOptions) {
                    DropdownMenuItem(
                        text = { Text(label, color = if (mode == value) Green else Ink) },
                        modifier = Modifier.semantics { selected = mode == value },
                        trailingIcon = { if (mode == value) Text("✓", color = Green) },
                        onClick = { expanded = false; onChange(value) },
                    )
                }
            }
        }
    }
}

@Composable
private fun RecordingOrder(
    clips: List<SourceSelection>,
    preparing: Boolean,
    state: InferenceUiState,
    onChange: (List<SourceSelection>) -> Unit,
    onAdd: () -> Unit,
    onJoin: () -> Unit,
    onCancel: () -> Unit,
    guidedTourTargets: GuidedTourTargets,
) {
    SectionCard("STEP 1 OF 3", "Playback order") {
        clips.forEachIndexed { index, clip ->
            HorizontalDivider(color = Rail)
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("${index + 1}", modifier = Modifier.width(24.dp), color = Muted, fontSize = 13.sp)
                Text(clip.displayName, modifier = Modifier.weight(1f), maxLines = 2,
                    overflow = TextOverflow.Ellipsis, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                fun move(to: Int) = onChange(clips.toMutableList().apply { add(to, removeAt(index)) })
                IconButton(onClick = { move(index - 1) }, enabled = !preparing && index > 0,
                    modifier = Modifier.semantics { contentDescription = "Move video ${index + 1} up" }) {
                    Text("↑", fontSize = 21.sp)
                }
                IconButton(onClick = { move(index + 1) }, enabled = !preparing && index < clips.lastIndex,
                    modifier = Modifier.semantics { contentDescription = "Move video ${index + 1} down" }) {
                    Text("↓", fontSize = 21.sp)
                }
                IconButton(onClick = { onChange(clips.toMutableList().apply { removeAt(index) }) }, enabled = !preparing,
                    modifier = Modifier.semantics { contentDescription = "Remove video ${index + 1}" }) {
                    Text("×", fontSize = 21.sp)
                }
            }
            if (index > 0) {
                RecordingStartPicker(index + 1, clip.startMode, enabled = !preparing) { mode ->
                    onChange(clips.toMutableList().apply { set(index, clip.copy(startMode = mode)) })
                }
            }
        }
        HorizontalDivider(color = Rail)
        TextButton(onClick = onAdd, enabled = !preparing,
            modifier = Modifier.fillMaxWidth().guidedTourTarget("setup-source", guidedTourTargets)) {
            Text("+  Add videos")
        }
        Text("Keep these originals available. Only export creates a combined video.",
            fontSize = 13.sp, color = Muted)
        state.error?.let { Text(it, color = Danger, fontSize = 13.sp) }
        if (preparing) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            Text(state.detail, color = Muted, fontSize = 13.sp)
            TextButton(onClick = onCancel, modifier = Modifier.fillMaxWidth()) { Text("Cancel") }
        } else {
            Button(onClick = onJoin, modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Acid, contentColor = Ink)) {
                Text("Use ${clips.size} videos", fontWeight = FontWeight.Bold)
            }
            TextButton(onClick = { onChange(emptyList()) }, modifier = Modifier.fillMaxWidth()) { Text("Start over") }
        }
    }
}

@Composable
private fun NewProjectCard(
    selected: SourceSelection?,
    preparing: Boolean,
    state: InferenceUiState,
    generateSideSwitchMarkers: Boolean,
    rallyModelId: String,
    onRallyModel: (String) -> Unit,
    queueCount: Int,
    gameStartMs: Long,
    gameEndMs: Long,
    onSelect: () -> Unit,
    onAdd: () -> Unit,
    onImportFeedback: () -> Unit,
    onQueue: () -> Unit,
    onGameStart: (Long) -> Unit,
    onGameEnd: (Long) -> Unit,
    onFullVideo: () -> Unit,
    onGenerateSideSwitchMarkers: (Boolean) -> Unit,
    guidedTourTargets: GuidedTourTargets? = null,
) {
    SectionCard(
        "STEP 1 OF 3",
        selected?.displayName ?: "Choose your game video",
    ) {
        Text(
            if (queueCount == 0) {
                if (selected == null) "Choose one video or select several in playback order."
                else "Ready to set up · your video stays on this device."
            }
            else "This video will start after the ${if (queueCount == 1) "current video" else "$queueCount videos"} finishes.",
            color = Muted,
            fontSize = 12.sp,
        )
        if (selected?.media == null) {
            Button(
                enabled = !preparing,
                onClick = onSelect,
                colors = ButtonDefaults.buttonColors(
                    containerColor = Acid,
                    contentColor = Ink,
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 48.dp)
                    .guidedTourTarget("setup-source", guidedTourTargets),
            ) { Text("Choose video") }
            TextButton(
                enabled = !preparing,
                onClick = onImportFeedback,
                modifier = Modifier.align(Alignment.CenterHorizontally),
            ) {
                Text("Open saved projects", color = Muted)
            }
        } else {
            OutlinedButton(
                enabled = !preparing,
                onClick = onSelect,
                modifier = Modifier
                    .fillMaxWidth()
                    .guidedTourTarget("setup-source", guidedTourTargets),
            ) { Text("Choose a different video") }
            TextButton(onClick = onAdd, enabled = !preparing, modifier = Modifier.fillMaxWidth()) {
                Text("+  Add videos")
            }
            Column(
                Modifier.guidedTourTarget("setup-window", guidedTourTargets),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                GameWindowPicker(
                    selected = selected,
                    gameStartMs = gameStartMs,
                    gameEndMs = gameEndMs,
                    enabled = !preparing,
                    onGameStart = onGameStart,
                    onGameEnd = onGameEnd,
                    onFullVideo = onFullVideo,
                )
            }
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Rally detection", fontWeight = FontWeight.SemiBold)
                var modelMenuExpanded by remember { mutableStateOf(false) }
                Box(Modifier.fillMaxWidth()) {
                    OutlinedButton(
                        onClick = { modelMenuExpanded = true },
                        enabled = !preparing,
                        modifier = Modifier.fillMaxWidth().semantics {
                            contentDescription = "Rally detection model: ${RallyModels.label(rallyModelId)}"
                        },
                    ) {
                        Text(RallyModels.label(rallyModelId), modifier = Modifier.weight(1f), textAlign = TextAlign.Start)
                        Text("▾")
                    }
                    DropdownMenu(expanded = modelMenuExpanded && !preparing,
                        onDismissRequest = { modelMenuExpanded = false }) {
                        RallyModels.OPTIONS.forEach { id ->
                            DropdownMenuItem(
                                text = { Text(RallyModels.label(id)) },
                                onClick = { modelMenuExpanded = false; onRallyModel(id) },
                            )
                        }
                    }
                }
                Text(RallyModels.description(rallyModelId),
                    fontSize = 12.sp, color = Muted)
            }
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .border(1.dp, Rail, RoundedCornerShape(6.dp))
                    .clickable(enabled = !preparing) {
                        onGenerateSideSwitchMarkers(!generateSideSwitchMarkers)
                    },
                color = if (generateSideSwitchMarkers) SoftPanel else Paper,
                shape = RoundedCornerShape(6.dp),
            ) {
                Row(
                    Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.Top,
                ) {
                    Checkbox(
                        enabled = !preparing,
                        checked = generateSideSwitchMarkers,
                        onCheckedChange = onGenerateSideSwitchMarkers,
                    )
                    Column(Modifier.padding(top = 4.dp)) {
                        Text("Teams change court sides", fontWeight = FontWeight.SemiBold)
                        Text(
                            "VolleySplice will find side switches for the optional scoreboard.",
                            fontSize = 12.sp,
                            color = Muted,
                        )
                    }
                }
            }
            Button(
                enabled = !preparing && gameEndMs - gameStartMs >= 1_000,
                onClick = onQueue,
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 48.dp)
                    .guidedTourTarget("setup-create", guidedTourTargets),
            ) {
                Text(if (preparing) "Opening…" else "Find the rallies", fontWeight = FontWeight.Bold)
            }
            Text(
                "This may take a while for a long video. You can review another project while it runs.",
                color = Muted,
                fontSize = 11.sp,
            )
        }
        if (preparing || state.stage.isNotBlank()) {
            Text(state.detail, fontSize = 12.sp, color = Muted)
        }
        state.error?.let { Text(it, color = Danger, fontSize = 13.sp) }
    }
}

@OptIn(markerClass = [UnstableApi::class])
@Composable
private fun GameWindowPicker(
    selected: SourceSelection,
    gameStartMs: Long,
    gameEndMs: Long,
    enabled: Boolean,
    onGameStart: (Long) -> Unit,
    onGameEnd: (Long) -> Unit,
    onFullVideo: () -> Unit,
) {
    val context = LocalContext.current
    val layoutPreferences = remember(context) {
        context.getSharedPreferences(EDITOR_LAYOUT_PREFERENCES, Context.MODE_PRIVATE)
    }
    val durationMs = secondsToMs(checkNotNull(selected.media).durationSeconds())
    var playheadMs by remember(selected.uri) { mutableLongStateOf(0L) }
    var playing by remember(selected.uri) { mutableStateOf(false) }
    var compactPlayerHeightDp by remember {
        mutableFloatStateOf(
            layoutPreferences.getFloat(
                "setup_player_compact_height_dp",
                SETUP_PLAYER_COMPACT_DEFAULT_HEIGHT_DP,
            ).coerceIn(SETUP_PLAYER_MIN_HEIGHT_DP, SETUP_PLAYER_COMPACT_MAX_HEIGHT_DP),
        )
    }
    var desktopPlayerHeightDp by remember {
        mutableFloatStateOf(
            layoutPreferences.getFloat(
                "setup_player_desktop_height_dp",
                SETUP_PLAYER_DESKTOP_DEFAULT_HEIGHT_DP,
            ).coerceIn(SETUP_PLAYER_MIN_HEIGHT_DP, SETUP_PLAYER_DESKTOP_MAX_HEIGHT_DP),
        )
    }
    val displayDensity = LocalDensity.current.density
    val recordings = remember(selected.uri) { RecordingTimeline.parts(selected.uri, durationMs) }
    val player = remember(selected.uri) {
        ExoPlayer.Builder(context).build().apply {
            setSeekParameters(SeekParameters.EXACT)
            recordings.load(this)
            prepare()
        }
    }
    DisposableEffect(player) {
        val listener = object : Player.Listener {
            override fun onIsPlayingChanged(isPlaying: Boolean) { playing = isPlaying }
        }
        player.addListener(listener)
        onDispose {
            player.removeListener(listener)
            player.release()
        }
    }
    LaunchedEffect(player) {
        while (true) {
            playheadMs = recordings.position(player).coerceIn(0, durationMs)
            delay(50)
        }
    }
    LaunchedEffect(compactPlayerHeightDp, desktopPlayerHeightDp) {
        delay(250)
        layoutPreferences.edit()
            .putFloat("setup_player_compact_height_dp", compactPlayerHeightDp)
            .putFloat("setup_player_desktop_height_dp", desktopPlayerHeightDp)
            .apply()
    }
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val desktop = maxWidth >= 840.dp
        val playerHeightDp = if (desktop) desktopPlayerHeightDp else compactPlayerHeightDp
        val maxPlayerHeightDp = if (desktop) {
            SETUP_PLAYER_DESKTOP_MAX_HEIGHT_DP
        } else {
            SETUP_PLAYER_COMPACT_MAX_HEIGHT_DP
        }
        Column {
            Card(colors = CardDefaults.cardColors(containerColor = Color.Black)) {
                Box(Modifier.fillMaxWidth().height(playerHeightDp.dp)) {
                    if (!BuildConfig.BLACK_VIDEO_PREVIEW) {
                        ContentFrame(
                            player = player,
                            modifier = Modifier.fillMaxSize(),
                            surfaceType = SURFACE_TYPE_TEXTURE_VIEW,
                        )
                    }
                    Box(
                        Modifier
                            .fillMaxSize()
                            .clickable(enabled = enabled) {
                                if (player.isPlaying) player.pause() else player.play()
                            }
                            .semantics {
                                contentDescription = if (playing) "Pause video" else "Play video"
                            },
                    )
                }
            }
            VideoResizeHandle(description = "Resize setup video player height") { dragDeltaPx ->
                val resized = resizedPlayerHeight(
                    currentHeightDp = playerHeightDp,
                    dragDeltaPx = dragDeltaPx,
                    density = displayDensity,
                    minHeightDp = SETUP_PLAYER_MIN_HEIGHT_DP,
                    maxHeightDp = maxPlayerHeightDp,
                )
                if (desktop) {
                    desktopPlayerHeightDp = resized
                } else {
                    compactPlayerHeightDp = resized
                }
            }
        }
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        SmallButton(if (playing) "Pause" else "Play", enabled = enabled) {
            if (player.isPlaying) player.pause() else player.play()
        }
        SmallButton("−10s", enabled = enabled) {
            recordings.seek(player, (recordings.position(player) - 10_000).coerceAtLeast(0))
        }
        SmallButton("+10s", enabled = enabled) {
            recordings.seek(player, (recordings.position(player) + 10_000).coerceAtMost(durationMs))
        }
        Text(
            "${preciseTime(playheadMs)} / ${preciseTime(durationMs)}",
            modifier = Modifier.padding(start = 8.dp),
            fontFamily = FontFamily.Monospace,
            fontSize = 12.sp,
        )
    }
    Slider(
        value = if (durationMs > 0) playheadMs.toFloat() else 0f,
        onValueChange = {
            playheadMs = it.toLong()
            recordings.seek(player, playheadMs)
        },
        valueRange = 0f..durationMs.coerceAtLeast(1).toFloat(),
        enabled = enabled,
    )
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text("STEP 2 OF 3", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
            Text("Choose the part with the game", fontWeight = FontWeight.Bold)
            Text(
                "Leave the full video selected, or mark where the game starts and ends.",
                color = Muted,
                fontSize = 12.sp,
            )
        }
        TextButton(enabled = enabled, onClick = onFullVideo) { Text("Use full video") }
    }
    Row(
        Modifier.horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        OutlinedButton(enabled = enabled, onClick = { onGameStart(playheadMs) }) {
            Text("Game starts · ${preciseTime(gameStartMs)}")
        }
        OutlinedButton(enabled = enabled, onClick = { onGameEnd(playheadMs) }) {
            Text("Game ends · ${preciseTime(gameEndMs)}")
        }
    }
    val analyzedMs = (gameEndMs - gameStartMs).coerceAtLeast(0)
    Text(
        "${compactTime(analyzedMs)} selected · ${compactTime(durationMs - analyzedMs)} left out",
        color = Green,
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
    )
}

@Composable
private fun ProjectShell(
    projectControls: @Composable () -> Unit,
    guidedTourStage: GuidedTourStage? = null,
    guidedTourTargets: GuidedTourTargets? = null,
    sourceReady: Boolean = false,
    guidedTourRestartSignal: Int = 0,
    content: @Composable ColumnScope.() -> Unit,
) {
    Box(Modifier.fillMaxSize()) {
        Scaffold(containerColor = Paper) { scaffoldPadding ->
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(scaffoldPadding)
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                projectControls()
                content()
                LegalFooter()
            }
        }
        if (guidedTourStage != null && guidedTourTargets != null) {
            GuidedTour(
                stage = guidedTourStage,
                targets = guidedTourTargets,
                sourceReady = sourceReady,
                restartSignal = guidedTourRestartSignal,
            )
        }
    }
}

private const val PRIVACY_POLICY_URL = "https://www.volleysplice.com/privacy.html"
private const val PROJECT_LICENSE_URL =
    "https://github.com/vafrederico/volleysplice/blob/main/LICENSE"
private const val THIRD_PARTY_NOTICES_URL =
    "https://github.com/vafrederico/volleysplice/blob/main/THIRD_PARTY_NOTICES.md"
private const val APACHE_LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"

@Composable
private fun LegalFooter() {
    val context = LocalContext.current
    var showNotices by remember { mutableStateOf(false) }
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        TextButton(onClick = {
            runCatching {
                context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(PRIVACY_POLICY_URL)))
            }
        }) { Text("Privacy") }
        Text("·", color = Muted)
        TextButton(onClick = { showNotices = true }) { Text("Open source") }
    }
    if (showNotices) {
        AlertDialog(
            onDismissRequest = { showNotices = false },
            title = { Text("Open-source notices") },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "VolleySplice includes the following open-source components. " +
                            "Their licenses remain available to you under their original terms.",
                    )
                    Text("VolleySplice project code and project-owned assets — MIT License")
                    Text("AndroidX and Jetpack Compose — Apache License 2.0")
                    Text("AndroidX Media3 1.10.1 — Apache License 2.0")
                    Text("OpenCV 4.12.0 — Apache License 2.0")
                    Text("ONNX Runtime 1.30.0 - MIT License")
                    Text("MobileNetV3 implementation: TorchVision - BSD-3-Clause. Pretrained weights and datasets retain their upstream terms.")
                    Text("DINOv2 training teacher - Apache License 2.0; the teacher model is not included in the app.")
                    Text("Kotlin runtime — Apache License 2.0")
                    Text(
                        "The Android system, device codecs, and other platform components are " +
                            "provided under their respective system licenses.",
                        color = Muted,
                        fontSize = 12.sp,
                    )
                    TextButton(onClick = {
                        runCatching {
                            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(PROJECT_LICENSE_URL)))
                        }
                    }) { Text("View VolleySplice MIT License") }
                    TextButton(onClick = {
                        runCatching {
                            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(THIRD_PARTY_NOTICES_URL)))
                        }
                    }) { Text("View all third-party notices") }
                    TextButton(onClick = {
                        runCatching {
                            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(APACHE_LICENSE_URL)))
                        }
                    }) { Text("View Apache License 2.0") }
                }
            },
            confirmButton = {
                TextButton(onClick = { showNotices = false }) { Text("Close") }
            },
        )
    }
}

@OptIn(markerClass = [UnstableApi::class])
@Composable
private fun EditorScreen(
    activity: ComponentActivity,
    project: NativeProject,
    seed: EditorSeed,
    persistence: EditorDraftSession,
    onDraftUnreadable: () -> Unit,
    analysisRunning: Boolean,
    displayAnalysisMeasurements: Boolean,
    onDisplayAnalysisMeasurements: (Boolean) -> Unit,
    servingSideProgress: Float?,
    servingSideProgressDetail: String?,
    servingSideStepMeasurements: List<InferenceStepMeasurement>,
    sourceAvailable: Boolean?,
    relinkingSource: Boolean,
    relinkMessage: String?,
    relinkFailed: Boolean,
    onProjectUpdated: (NativeProject) -> Unit,
    onRelink: () -> Unit,
    projectSelector: @Composable (() -> Unit) -> Unit,
    onRestartTour: () -> Unit,
    guidedTourTargets: GuidedTourTargets,
    guidedTourRestartSignal: Int,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val exportPreferences = remember(context) {
        context.getSharedPreferences("video-export-settings", Context.MODE_PRIVATE)
    }
    val exportRequests = remember(activity) { ViewModelProvider(activity)[PendingEditorExports::class.java] }
    val exportRequestStore = remember(context) { PendingEditorExportStore(context.filesDir) }
    val exportContext = context.applicationContext
    val draft by persistence.draft
    var selectedId by rememberSaveable(project.id) { mutableStateOf(draft.cuts.firstOrNull()?.id.orEmpty()) }
    var playbackPositionMs by rememberSaveable(project.id) { mutableLongStateOf(seed.gameStartMs) }
    var isPlaying by remember { mutableStateOf(false) }
    var previewEndMs by remember { mutableStateOf<Long?>(null) }
    var message by remember { mutableStateOf(PortableReviewPreferences.notice(draft)) }
    val draftSaveError = persistence.failure.value?.message
    var savingBeforeRelink by remember { mutableStateOf(false) }

    suspend fun saveReview(candidate: EditorDraft): Boolean {
        val result = persistence.request(candidate)
        val failure = withContext(Dispatchers.IO) { result.get() }
        if (failure is UnreadableEditorDraftException) onDraftUnreadable()
        return failure == null
    }

    fun saveAndRelink() {
        if (savingBeforeRelink) return
        savingBeforeRelink = true
        scope.launch {
            try {
                // Edits can continue while the disk write is running. Relink
                // only after the most recent review has actually been saved.
                while (true) {
                    val candidate = draft
                    if (!saveReview(candidate)) return@launch
                    if (candidate == draft) break
                }
                onRelink()
            } finally { savingBeforeRelink = false }
        }
    }
    var exportState by remember(project.id) {
        mutableStateOf(
            ExportService.statusForProject(project.id)?.toUiState()
                ?: project.persistedExportUiState(),
        )
    }
    val feedbackExporting = exportRequests.busy
    var feedbackSaveError by remember { mutableStateOf<String?>(null) }
    var confirmReset by remember { mutableStateOf(false) }
    var showRatingPrompt by remember { mutableStateOf(AppRating.hasPendingPrompt(context)) }
    var selectedSuggestionId by remember { mutableStateOf<String?>(null) }
    var suppressionPreparing by remember { mutableStateOf(false) }
    var showEditorSettings by remember { mutableStateOf(false) }
    var selectedScoreMarkerId by remember { mutableStateOf<String?>(null) }
    var showYouTubeChapters by remember { mutableStateOf(false) }
    var youtubeChaptersStatus by remember { mutableStateOf<String?>(null) }
    var desktopTab by remember(project.id) { mutableStateOf(DesktopEditorTab.REVIEW) }
    val desktopLayoutPreferences = remember(context) {
        context.getSharedPreferences(EDITOR_LAYOUT_PREFERENCES, Context.MODE_PRIVATE)
    }
    var rallyLayout by rememberSaveable(project.id) { mutableStateOf(true) }
    val rallyWorkspace = rememberSaveable(project.id, saver = RallyWorkspaceState.Saver) { RallyWorkspaceState() }
    val compactEditorScroll = rememberScrollState()
    var showRallyExport by rememberSaveable(project.id) { mutableStateOf(false) }
    var compactPlayerHeightDp by remember {
        mutableFloatStateOf(
            desktopLayoutPreferences.getFloat(
                "editor_player_compact_height_dp",
                desktopLayoutPreferences.getFloat(
                    "compact_player_height_dp",
                    COMPACT_PLAYER_DEFAULT_HEIGHT_DP,
                ),
            ).coerceIn(COMPACT_PLAYER_MIN_HEIGHT_DP, COMPACT_PLAYER_MAX_HEIGHT_DP),
        )
    }
    var desktopPlayerHeightDp by remember {
        mutableFloatStateOf(
            desktopLayoutPreferences.getFloat(
                "editor_player_desktop_height_dp",
                desktopLayoutPreferences.getFloat(
                    "player_height_dp",
                    DESKTOP_PLAYER_DEFAULT_HEIGHT_DP,
                ),
            ).coerceIn(DESKTOP_PLAYER_MIN_HEIGHT_DP, DESKTOP_PLAYER_MAX_HEIGHT_DP),
        )
    }
    var desktopLeftPaneWidthDp by remember {
        mutableFloatStateOf(
            desktopLayoutPreferences.getFloat(
                "left_pane_width_dp",
                DESKTOP_LEFT_PANE_DEFAULT_WIDTH_DP,
            ).coerceIn(DESKTOP_LEFT_PANE_MIN_WIDTH_DP, DESKTOP_LEFT_PANE_MAX_WIDTH_DP),
        )
    }
    var desktopRightPaneWidthDp by remember {
        mutableFloatStateOf(
            desktopLayoutPreferences.getFloat(
                "right_pane_width_dp",
                DESKTOP_RIGHT_PANE_DEFAULT_WIDTH_DP,
            ).coerceIn(DESKTOP_RIGHT_PANE_MIN_WIDTH_DP, DESKTOP_RIGHT_PANE_MAX_WIDTH_DP),
        )
    }
    val displayDensity = LocalDensity.current.density

    LaunchedEffect(
        compactPlayerHeightDp,
        desktopPlayerHeightDp,
        desktopLeftPaneWidthDp,
        desktopRightPaneWidthDp,
    ) {
        delay(250)
        desktopLayoutPreferences.edit()
            .putFloat("editor_player_compact_height_dp", compactPlayerHeightDp)
            .putFloat("editor_player_desktop_height_dp", desktopPlayerHeightDp)
            .putFloat("left_pane_width_dp", desktopLeftPaneWidthDp)
            .putFloat("right_pane_width_dp", desktopRightPaneWidthDp)
            .apply()
    }

    val recordings = remember(seed.sourceUri) { RecordingTimeline.parts(Uri.parse(seed.sourceUri), seed.durationMs) }
    val derived = remember(draft, seed.suppression, seed.gameStartMs, seed.gameEndMs) {
        EditorDerivedState(draft, seed.suppression, seed.gameStartMs, seed.gameEndMs)
    }
    val sortedCuts = derived.sortedCuts
    val finalIntervals = derived.finalIntervals
    val editableRallies = derived.editableRallies
    val effectiveIds = derived.effectiveIds
    val effectiveRallies = derived.effectiveRallies
    val excludedScoreRallyIds = derived.excludedScoreRallyIds
    val scoreRallyRanges = derived.scoreRallyRanges
    val preparedScoreOverlay = derived.preparedScoreOverlay
    val visibleIgnoredIntervals = derived.visibleIgnoredIntervals
    val activeSuggestions = derived.activeSuggestions
    val appliedSuggestionIds = derived.appliedSuggestionIds
    val userRemovedSuggestionIds = derived.userRemovedSuggestionIds
    val userRemovedCleanupCutIds = derived.userRemovedCleanupCutIds
    val pendingCleanupReview = derived.pendingCleanupReview
    val lowConfidence = derived.lowConfidence
    val pendingReview = derived.pendingReview
    val reviewableServeReviews = derived.reviewableServeReviews
    val reviewAttentionCount = derived.reviewAttentionCount
    val rallyQueue = derived.rallyQueue
    val player = remember(project.id, seed.sourceUri) {
        // The first review item may be in a later recording. Start there directly
        // so an immediate seek cannot flush the decoder during preparation.
        val first = rallyQueue.firstOrNull()?.takeIf { rallyLayout && !rallyWorkspace.initialized }
        val start = first?.let {
            EditorMath.firstReviewableTime(it.startMs, it.endMs, visibleIgnoredIntervals) ?: it.startMs
        } ?: playbackPositionMs
        ExoPlayer.Builder(context).build().apply {
            setSeekParameters(SeekParameters.EXACT)
            recordings.load(this, start)
            prepare()
        }
    }
    val reviewAttentionBreakdown = derived.reviewAttentionBreakdown
    val totalFinalMs = derived.totalFinalMs
    val leftOutRallyCount = derived.leftOutRallyCount
    val selectedRally = editableRallies.firstOrNull { selectedId in it.cutIds }
        ?: editableRallies.firstOrNull()
    val selected = selectedRally?.asEditableCut()
    val selectedIndex = selectedRally?.let { editableRallies.indexOf(it) } ?: -1
    val scoreEffectiveTimestampMs = remember(playbackPositionMs, preparedScoreOverlay) {
        ScoreReducer.scoreBoundaryTimestamp(
            playbackPositionMs,
            preparedScoreOverlay.rallyRanges,
            preparedScoreOverlay.tracking,
            preparedScoreOverlay.mergedRanges,
        )
    }
    val visibleScore = remember(preparedScoreOverlay.tracking, scoreEffectiveTimestampMs) {
        ScoreReducer.deriveAt(preparedScoreOverlay.tracking, scoreEffectiveTimestampMs)
    }
    val scoreEffectiveServeId = derived.orderedServeMarkers
        .lastOrNull { it.timestampMs <= scoreEffectiveTimestampMs }?.id
    LaunchedEffect(scoreEffectiveServeId) {
        if (scoreEffectiveServeId != null) selectedScoreMarkerId = scoreEffectiveServeId
    }
    val selectedSuggestion = activeSuggestions.firstOrNull { it.fragmentId() == selectedSuggestionId }
        .takeIf { selectedRally?.cuts?.none { it.editableGroupId != null } != false }
    val selectedClipSuggestion = selectedSuggestion ?: selectedRally?.takeIf { rally ->
        rally.cuts.none { it.editableGroupId != null }
    }?.let { rally ->
        activeSuggestions.firstOrNull { suggestion ->
            rally.cuts.any { cut ->
                cut.coreStartMs < suggestion.endMs() && suggestion.startMs() < cut.coreEndMs
            }
        }
    }
    val exportPending = exportState.status == "queued" || exportState.status == "running"
    val detailWindow = selectedSuggestion?.let { suggestion ->
        val span = max(24_000L, suggestion.endMs() - suggestion.startMs() + 10_000L)
        val center = (suggestion.startMs() + suggestion.endMs()) / 2
        var start = max(seed.gameStartMs, center - span / 2)
        val end = min(seed.gameEndMs, start + span)
        start = max(seed.gameStartMs, end - span)
        DetailWindow(start, end)
    } ?: EditorMath.detailWindow(
        selected, playbackPositionMs, seed.durationMs, seed.gameStartMs, seed.gameEndMs,
    )

    fun updateDraft(mutate: (EditorDraft) -> EditorDraft) {
        val changed = mutate(draft)
        val reviewableIds = changed.cuts.filter { it.origin == CutOrigin.INFERRED }.mapTo(hashSetOf()) { it.id }
        persistence.update(EditorMath.reconcileTouchedCuts(changed.copy(reviewedCutIds = changed.reviewedCutIds.intersect(reviewableIds)), seed)
            .copy(updatedAtMs = System.currentTimeMillis()))
    }

    LaunchedEffect(rallyLayout) {
        player.pause()
        previewEndMs = null
        if (rallyLayout && draft.finalPreviewEnabled) updateDraft { it.copy(finalPreviewEnabled = false) }
    }

    LaunchedEffect(
        project.servingSideCacheIdentity,
        project.sideSwitch?.modelFingerprint,
        project.sideSwitchEnabled,
    ) {
        val seeded = ScoreReducer.seedModelMarkers(
            draft.scoreTracking,
            project.servingSide,
            project.sideSwitch,
            project.sideSwitchEnabled,
        )
        if (seeded != draft.scoreTracking) updateDraft { it.copy(scoreTracking = seeded) }
    }

    fun updateRallyCuts(ids: Set<String>, mutate: (EditableCut) -> EditableCut) {
        updateDraft { current ->
            current.copy(cuts = current.cuts.map { if (it.id in ids) mutate(it) else it })
        }
    }

    fun seekTo(positionMs: Long) {
        val target = positionMs.coerceIn(seed.gameStartMs, seed.gameEndMs)
        playbackPositionMs = target
        if (recordings.position(player) != target) recordings.seek(player, target)
    }

    fun selectRally(id: String, positionMs: Long? = null) {
        selectedSuggestionId = null
        selectedId = id
        positionMs?.let(::seekTo)
    }

    fun togglePlayback() {
        previewEndMs = null
        if (player.isPlaying) {
            player.pause()
        } else {
            if (recordings.position(player) >= seed.gameEndMs) seekTo(seed.gameStartMs)
            if (draft.finalPreviewEnabled) {
                EditorMath.nextFinalTime(finalIntervals, recordings.position(player))
                    ?.let { if (it != recordings.position(player)) seekTo(it) }
            }
            player.play()
        }
    }

    fun selectSuggestion(suggestion: AnalysisTypes.SuppressionSuggestion) {
        player.pause()
        previewEndMs = null
        selectedSuggestionId = suggestion.fragmentId()
        val parent = sortedCuts.firstOrNull { cut ->
            cut.coreStartMs < suggestion.endMs() && suggestion.startMs() < cut.coreEndMs
        }
        parent?.let { selectedId = it.id }
        val reviewStart = max(seed.gameStartMs, suggestion.startMs() - 2_000)
        val reviewTime = EditorMath.firstReviewableTime(
            reviewStart,
            suggestion.endMs(),
            visibleIgnoredIntervals,
        ) ?: reviewStart
        seekTo(reviewTime)
    }

    fun setScoreTrackingEnabled(enabled: Boolean) {
        updateDraft { PortableReviewPreferences.toggleScoreboard(it, enabled) }
        val missingOutput = project.servingSide == null ||
            (project.sideSwitchEnabled && project.sideSwitch == null)
        if (enabled && missingOutput && draft.scoreTracking.serveMarkers.isEmpty() &&
            project.servingSideStatus != ServingSideAnalysisStatus.QUEUED &&
            project.servingSideStatus != ServingSideAnalysisStatus.ANALYZING
        ) {
            if (sourceAvailable == false) {
                message = "Re-link the source video to prepare score tracking"
            } else {
                message = "Preparing score markers"
                scope.launch {
                    val queued = withContext(Dispatchers.IO) {
                        NativeProjectStore.updateServingSideStatus(
                            context,
                            project.id,
                            ServingSideAnalysisStatus.QUEUED,
                        )
                    }
                    queued?.let(onProjectUpdated)
                    ProjectAnalysisService.enqueueServingSide(context, project.id)
                }
            }
        }
    }

    fun selectScoreMarker(markerId: String, timestampMs: Long) {
        selectedScoreMarkerId = markerId
        seekTo(timestampMs)
    }

    fun seekOverview(timeMs: Long, cutId: String?, suggestionId: String?) {
        if (suggestionId != null) {
            activeSuggestions.firstOrNull { it.fragmentId() == suggestionId }?.let(::selectSuggestion)
        } else {
            cutId?.let {
                selectedSuggestionId = null
                selectedId = editableRallies.firstOrNull { rally -> it in rally.cutIds }?.id ?: it
            }
            seekTo(timeMs)
        }
    }

    var boardPreview by remember(project.id) { mutableStateOf<ScoreOverlaySnapshot?>(null) }
    var boardRequest by remember(project.id) { mutableStateOf<ScoreRequest?>(null) }
    var previousChanges by remember(project.id) { mutableStateOf<ScoreTracking?>(null) }
    val scoreTarget = if (rallyLayout) selectedRally else editableRallies.firstOrNull { it.coreEndMs > playbackPositionMs }
    val previewEnabled = remember(draft.portableUi, draft.renderScoreOverlay) { PortableReviewPreferences.previewEnabled(draft) }
    fun seekChange(change: ScoreChange) {
        val rally = change.anchorIn(editableRallies)
        seekOverview(rally?.coreStartMs ?: change.timestampMs, rally?.id, null)
    }
    fun openBoard(request: ScoreRequest = ScoreRequest("menu")) {
        player.pause()
        request.change?.let(::seekChange)
        boardRequest = request
    }
    fun editChange(change: ScoreChange) = openBoard(ScoreRequest(change.kind, change))
    boardRequest?.let { request ->
        ScoreMenu(
            request = request, tracking = draft.scoreTracking, prepared = preparedScoreOverlay,
            rendered = draft.renderScoreOverlay, previewEnabled = previewEnabled, rallies = editableRallies,
            selected = scoreTarget, positionMs = playbackPositionMs,
            onToggle = ::setScoreTrackingEnabled,
            onChange = { tracking ->
                previousChanges = draft.scoreTracking
                updateDraft { it.copy(scoreTracking = tracking) }
            },
            onSeek = ::seekChange,
            onPreview = { boardPreview = it },
            onClose = { boardRequest = null },
            undo = previousChanges?.let { prior -> {
                updateDraft { it.copy(scoreTracking = it.scoreTracking.copy(
                    scoreChanges = prior.scoreChanges, team1Name = prior.team1Name, team2Name = prior.team2Name,
                )) }
                previousChanges = null
                boardRequest = null
            } },
        )
    }

    fun setKeepBoundary(side: String, valueMs: Long) {
        val rally = selectedRally ?: return
        val cut = if (side == "start") rally.cuts.minBy { it.keepStartMs }
            else rally.cuts.maxBy { it.keepEndMs }
        updateDraft { current ->
            EditorMath.setKeepBoundary(current, cut.id, valueMs, side == "start",
                seed.gameStartMs, seed.gameEndMs)
        }
    }

    fun setCoreBoundary(side: String, valueMs: Long): EditableRallyGroup? {
        val rally = selectedRally ?: return null
        val anchorId = selectedId?.takeIf { it in rally.cutIds } ?: rally.id
        val cut = if (side == "start") rally.cuts.minBy { it.coreStartMs }
            else rally.cuts.maxBy { it.coreEndMs }
        updateDraft { current ->
            if (side == "start") {
                EditorMath.setCoreStart(current, cut.id, valueMs, seed.gameStartMs)
            } else {
                EditorMath.setCoreEnd(current, cut.id, valueMs, seed.gameEndMs)
            }
        }
        return rallyGroupsForDraft(draft, seed.suppression).firstOrNull { anchorId in it.cutIds }
    }

    fun splitSelectedAtPlayhead() {
        val cut = selectedRally?.cuts?.firstOrNull {
            playbackPositionMs > it.coreStartMs && playbackPositionMs < it.coreEndMs
        } ?: return
        var split: CutSplitResult? = null
        updateDraft { current ->
            EditorMath.splitCut(
                current,
                cut.id,
                playbackPositionMs,
                seed.gameStartMs,
                seed.gameEndMs,
                groupCutIds = selectedRally?.cutIds.orEmpty(),
            )?.also { split = it }?.draft?.copy(
                reviewedCutIds = current.reviewedCutIds - cut.id,
            ) ?: current
        }
        val created = split?.newCut
        if (created == null) {
            message = "Move the playhead inside the rally before splitting"
        } else {
            selectedSuggestionId = null
            selectRally(created.id)
            message = "Split ${cut.id} at ${preciseTime(playbackPositionMs)}; both parts can now be trimmed independently"
        }
    }

    fun reviewNextClip() {
        val current = pendingReview.firstOrNull { selectedId in it.cutIds }
        if (current != null) {
            updateDraft { it.copy(reviewedCutIds = it.reviewedCutIds + current.cutIds) }
        }
        val remaining = pendingReview.filterNot { it.id == current?.id }
        val next = remaining.firstOrNull { it.keepStartMs >= playbackPositionMs }
            ?: remaining.firstOrNull()
        if (next == null) {
            message = "Clip review complete"
        } else {
            selectedSuggestionId = null
            selectedId = next.id
            val reviewTime = EditorMath.firstReviewableTime(
                next.keepStartMs,
                next.keepEndMs,
                visibleIgnoredIntervals,
            ) ?: return
            seekTo(reviewTime)
            message = "Check this suggested clip, then keep or remove it"
        }
    }

    fun reviewNextCleanup() {
        EditorMath.nextSuppressionSuggestion(
            pendingCleanupReview,
            playbackPositionMs,
            selectedSuggestionId,
        )?.let(::selectSuggestion)
    }

    fun reviewNextServe() {
        val reviewServes = reviewableServeReviews
        if (reviewServes.isEmpty()) return
        val selectedReviewIndex = reviewServes.indexOfFirst { it.id == selectedScoreMarkerId }
        val next = if (selectedReviewIndex >= 0) {
            reviewServes[(selectedReviewIndex + 1) % reviewServes.size]
        } else {
            reviewServes.firstOrNull { it.timestampMs >= playbackPositionMs }
                ?: reviewServes.first()
        }
        selectedScoreMarkerId = next.id
        seekTo(next.timestampMs)
    }

    val notificationPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { }
    val exportLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("video/mp4"),
    ) { uri ->
        exportRequests.consume(EditorExportKind.VIDEO, project.id, uri, exportRequestStore) { request, destination ->
            val video = request as PendingEditorExport.Video
            runCatching {
                exportContext.contentResolver.takePersistableUriPermission(
                    destination,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION,
                )
            }
            val exportIntent = Intent(exportContext, ExportService::class.java).apply {
                putExtra(ExportService.EXTRA_JOB_ID, video.jobId)
                putExtra(ExportService.EXTRA_PROJECT_ID, video.projectId)
                putExtra(ExportService.EXTRA_SOURCE_URI, video.sourceUri)
                putExtra(ExportService.EXTRA_SOURCE_NAME, video.sourceName)
                putExtra(ExportService.EXTRA_SOURCE_DURATION_MS, video.durationMs)
                putExtra(ExportService.EXTRA_DESTINATION_URI, destination.toString())
                putExtra(ExportService.EXTRA_INTERVAL_STARTS, video.startsMs.toLongArray())
                putExtra(ExportService.EXTRA_INTERVAL_ENDS, video.endsMs.toLongArray())
                putExtra(ExportService.EXTRA_SCORE_SNAPSHOT, video.scoreSnapshot)
            }
            exportContext.startForegroundService(exportIntent)
        }
    }
    val youtubeChaptersLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("text/plain"),
    ) { uri ->
        exportRequests.consume(EditorExportKind.CHAPTERS, project.id, uri, exportRequestStore) { request, destination ->
            exportContext.contentResolver.openOutputStream(destination, "w")!!.bufferedWriter().use {
                it.write((request as PendingEditorExport.Text).text)
            }
        }
    }
    // Keep the selected suffix, including .fcpxml, in the system save picker.
    val timelineLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("*/*"),
    ) { uri ->
        exportRequests.consume(EditorExportKind.TIMELINE, project.id, uri, exportRequestStore) { request, destination ->
            exportContext.contentResolver.openOutputStream(destination, "wt")!!.bufferedWriter().use {
                it.write((request as PendingEditorExport.Text).text)
            }
        }
    }
    var timelineStatus by remember(project.id) { mutableStateOf<String?>(null) }
    val feedbackSaveLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/json"),
    ) { uri ->
        exportRequests.consume(EditorExportKind.PROJECT, project.id, uri, exportRequestStore) { request, destination ->
            exportContext.contentResolver.openOutputStream(destination, "w")!!.bufferedWriter().use {
                it.write((request as PendingEditorExport.Text).text)
            }
        }
    }

    fun requestVideoExport() {
        val intervals = finalIntervals.toList()
        if (intervals.isEmpty()) return
        val snapshot = ScoreExportSnapshot(
            render = draft.renderScoreOverlay && draft.scoreTracking.enabled,
            renderPointTimeline = draft.renderScoreTimeline,
            fadeScoreOverlay = draft.fadeScoreOverlay,
            scoreTracking = draft.scoreTracking,
            ignoredIntervals = draft.ignoredIntervals,
            excludedRallyIds = excludedScoreRallyIds,
            rallyRanges = scoreRallyRanges,
            mergedRanges = intervals.map { ScoreMergedRange(it.startMs, it.endMs) },
        )
        exportRequests.prepare(EditorExportKind.VIDEO, project.id, exportRequestStore) {
            PendingEditorExport.Video(UUID.randomUUID().toString(), project.id, exportFilename(seed.displayName),
                seed.sourceUri, seed.displayName, seed.durationMs, intervals.map { it.startMs }, intervals.map { it.endMs },
                ScoreExportSnapshotJson.encode(snapshot))
        }
    }

    fun requestTimeline(format: TimelineFormat) {
        timelineStatus = null
        val intervals = finalIntervals.toList()
        exportRequests.prepare(EditorExportKind.TIMELINE, project.id, exportRequestStore) {
            val source = readTimelineSource(exportContext, seed)
            PendingEditorExport.Text(EditorExportKind.TIMELINE, project.id, source.filename(format),
                source.render(format, intervals))
        }
    }

    fun requestProjectBackup() {
        feedbackSaveError = null
        val requestedDraft = draft
        val intervals = finalIntervals.toList()
        exportRequests.prepare(EditorExportKind.PROJECT, project.id, exportRequestStore) {
            PendingEditorExport.Text(EditorExportKind.PROJECT, project.id, ModelFeedbackExporter.filename(seed.displayName),
                createModelFeedback(exportContext, project, requestedDraft, intervals))
        }
    }

    LaunchedEffect(exportRequests.ready.value?.id) {
        exportRequests.ready.value?.let { request ->
            try {
                when (request.kind) {
                    EditorExportKind.VIDEO -> exportLauncher.launch(request.filename)
                    EditorExportKind.TIMELINE -> timelineLauncher.launch(request.filename)
                    EditorExportKind.CHAPTERS -> youtubeChaptersLauncher.launch(request.filename)
                    EditorExportKind.PROJECT -> feedbackSaveLauncher.launch(request.filename)
                }
                exportRequests.launched(request)
            } catch (failure: Exception) { exportRequests.launchFailed(request, exportRequestStore, failure) }
        }
    }

    LaunchedEffect(exportRequests.outcome.value?.sequence) {
        exportRequests.outcome.value?.let { result ->
            if (result.projectId == project.id) when (result.kind) {
                EditorExportKind.TIMELINE -> timelineStatus = result.message
                EditorExportKind.CHAPTERS -> youtubeChaptersStatus = result.message
                EditorExportKind.PROJECT -> {
                    message = result.message
                    if (result.failed) feedbackSaveError = result.message
                }
                EditorExportKind.VIDEO -> if (result.jobId != null) {
                    exportState = ExportService.statusForProject(project.id)?.toUiState()
                        ?: ExportUiState(result.jobId, "queued", 0, result.message)
                    if (context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                    ) notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
                } else message = result.message
            }
            exportRequests.acknowledge(result)
        }
    }

    DisposableEffect(player) {
        val listener = object : Player.Listener {
            override fun onIsPlayingChanged(playing: Boolean) { isPlaying = playing }
            override fun onPlayerError(error: androidx.media3.common.PlaybackException) {
                message = error.message ?: "Video playback failed"
            }
        }
        player.addListener(listener)
        onDispose {
            player.removeListener(listener)
            player.release()
        }
    }

    DisposableEffect(activity, player) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                player.pause()
                player.setScrubbingModeEnabled(false)
            }
        }
        activity.lifecycle.addObserver(observer)
        onDispose { activity.lifecycle.removeObserver(observer) }
    }

    DisposableEffect(Unit) {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(receiverContext: Context?, intent: Intent?) {
                if (intent?.action != ExportService.ACTION_PROGRESS) return
                if (intent.getStringExtra(ExportService.EXTRA_PROJECT_ID) != project.id) return
                exportState = ExportUiState(
                    jobId = intent.getStringExtra(ExportService.EXTRA_JOB_ID),
                    status = intent.getStringExtra(ExportService.EXTRA_STATUS) ?: "running",
                    progress = intent.getIntExtra(ExportService.EXTRA_PROGRESS, 0),
                    detail = intent.getStringExtra(ExportService.EXTRA_DETAIL).orEmpty(),
                )
                if (exportState.status == "complete" && AppRating.hasPendingPrompt(context)) {
                    showRatingPrompt = true
                }
            }
        }
        ContextCompat.registerReceiver(
            context,
            receiver,
            IntentFilter(ExportService.ACTION_PROGRESS),
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        onDispose { runCatching { context.unregisterReceiver(receiver) } }
    }
    if (showRatingPrompt) {
        AlertDialog(
            onDismissRequest = {
                AppRating.deferPrompt(context)
                showRatingPrompt = false
            },
            title = { Text("Enjoying VolleySplice?") },
            text = {
                Text("Your highlight video is ready. If VolleySplice helped, would you rate it on Google Play?")
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        AppRating.openPlayStore(context)
                        showRatingPrompt = false
                    },
                    modifier = Modifier.testTag("export-rate-app"),
                ) { Text("Rate VolleySplice") }
            },
            dismissButton = {
                TextButton(onClick = {
                    AppRating.deferPrompt(context)
                    showRatingPrompt = false
                }) { Text("Not now") }
            },
        )
    }

    LaunchedEffect(persistence.failure.value) {
        if (persistence.failure.value is UnreadableEditorDraftException) onDraftUnreadable()
    }

    LaunchedEffect(draft.playbackRate) {
        player.playbackParameters = PlaybackParameters(draft.playbackRate.toFloat())
    }

    LaunchedEffect(player, draft.finalPreviewEnabled, finalIntervals, editableRallies, previewEndMs, rallyLayout) {
        while (true) {
            delay(33)
            val position = recordings.position(player).coerceAtLeast(0)
            if (position < seed.gameStartMs) {
                recordings.seek(player, seed.gameStartMs)
                playbackPositionMs = seed.gameStartMs
                continue
            }
            if (position >= seed.gameEndMs) {
                player.pause()
                if (position != seed.gameEndMs) recordings.seek(player, seed.gameEndMs)
                playbackPositionMs = seed.gameEndMs
                previewEndMs = null
                continue
            }
            playbackPositionMs = position
            if (!rallyLayout) EditorMath.rallySelectionAtPlayhead(editableRallies, selectedId, position, player.isPlaying)?.let { reached ->
                if (reached != selectedId) selectRally(reached)
            }
            previewEndMs?.let { end ->
                if (player.isPlaying && position >= end) {
                    player.pause()
                    previewEndMs = null
                }
            }
            if (draft.finalPreviewEnabled && player.isPlaying && previewEndMs == null) {
                val activeIndex = finalIntervals.indexOfLast { position >= it.startMs }
                when {
                    finalIntervals.isEmpty() -> player.pause()
                    activeIndex < 0 -> recordings.seek(player, finalIntervals.first().startMs)
                    position >= finalIntervals[activeIndex].endMs -> {
                        val next = finalIntervals.getOrNull(activeIndex + 1)
                        if (next == null) player.pause() else recordings.seek(player, next.startMs)
                    }
                }
            }
        }
    }

    DisposableEffect(isPlaying, exportState.status, analysisRunning) {
        if (isPlaying || exportState.status == "running" || analysisRunning) {
            activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        onDispose { }
    }

    feedbackSaveError?.let { error ->
        ProjectSaveErrorDialog(error, onDismiss = { feedbackSaveError = null })
    }

    if (confirmReset) {
        AlertDialog(
            onDismissRequest = { confirmReset = false },
            title = { Text("Reset this edit?") },
            text = { Text("All clip boundaries, splits, included or excluded choices, score markers, added clips, and omitted sections will be discarded.") },
            confirmButton = {
                TextButton(onClick = {
                    persistence.update(PortableReviewPreferences.reset(seed, draft))
                    selectedId = draft.cuts.firstOrNull()?.id.orEmpty()
                    selectedSuggestionId = null
                    confirmReset = false
                    message = "Started the edit over from the suggested clips"
                }) { Text("Reset") }
            },
            dismissButton = { TextButton(onClick = { confirmReset = false }) { Text("Cancel") } },
        )
    }

    if (showEditorSettings) {
        EditorSettingsDialog(
            savingProject = feedbackExporting,
            onSaveProject = {
                showEditorSettings = false
                requestProjectBackup()
            },
            onResetProject = { showEditorSettings = false; confirmReset = true },
            cleanupSupported = !RallyModels.isNeural(seed.rallyModelId),
            cleanupAvailable = seed.suppression != null,
            cleanupPreparing = suppressionPreparing,
            cleanupPolicy = draft.selectedSuppressionPolicy,
            beforePaddingMs = draft.beforePaddingMs,
            afterPaddingMs = draft.afterPaddingMs,
            joinGapMs = draft.joinGapMs,
            reviewThreshold = draft.confidenceReviewThreshold,
            displayAnalysisMeasurements = displayAnalysisMeasurements,
            onCleanupPolicy = { policy ->
                updateDraft {
                    it.copy(
                        selectedSuppressionPolicy = policy,
                        suppressionInitialBehavior = if (policy == SuppressionPolicyEngine.Policy.NONE) {
                            it.suppressionInitialBehavior
                        } else SuppressionInitialBehavior.DISABLE_INITIALLY,
                    )
                }
                if (policy == SuppressionPolicyEngine.Policy.NONE) selectedSuggestionId = null
            },
            onPrepareCleanup = {
                suppressionPreparing = true
                scope.launch {
                    val result = runCatching {
                        withContext(Dispatchers.IO) { SuppressionAugmenter.augment(context, project) }
                    }
                    suppressionPreparing = false
                    result.onSuccess {
                        onProjectUpdated(it)
                        message = "Automatic cleanup is ready"
                    }.onFailure {
                        message = it.message ?: "Could not add automatic cleanup"
                    }
                }
            },
            onBeforePadding = { before ->
                updateDraft { EditorMath.applyPadding(
                    it, before, it.afterPaddingMs, seed.durationMs, seed.gameStartMs, seed.gameEndMs,
                ) }
            },
            onAfterPadding = { after ->
                updateDraft { EditorMath.applyPadding(
                    it, it.beforePaddingMs, after, seed.durationMs, seed.gameStartMs, seed.gameEndMs,
                ) }
            },
            onJoinGap = { joinGap -> updateDraft { it.copy(joinGapMs = joinGap.coerceIn(0, MAX_JOIN_GAP_MS)) } },
            onReviewThreshold = { threshold -> updateDraft { it.copy(confidenceReviewThreshold = threshold) } },
            onDisplayAnalysisMeasurements = onDisplayAnalysisMeasurements,
            onRestartTour = {
                showEditorSettings = false
                showRallyExport = false
                desktopTab = DesktopEditorTab.REVIEW
                rallyLayout = true
                onRestartTour()
            },
            onDismiss = { showEditorSettings = false },
        )
    }

    val editorSummary = EditorProjectSummary(
        outputDurationMs = totalFinalMs,
        kept = effectiveRallies.size,
        needsReview = reviewAttentionCount,
        cleanupReviewCount = pendingCleanupReview.size,
        clipReviewCount = pendingReview.size,
        serveReviewCount = reviewableServeReviews.size,
        onReviewCleanup = ::reviewNextCleanup,
        onReviewClips = ::reviewNextClip,
        onReviewServes = ::reviewNextServe,
        desktopTab = desktopTab,
        onDesktopTab = {
            desktopTab = it
            showRallyExport = it == DesktopEditorTab.EXPORT
            if (showRallyExport) { player.pause(); player.setScrubbingModeEnabled(false) }
        },
    )

    androidx.activity.compose.BackHandler(showRallyExport) {
        showRallyExport = false
        desktopTab = DesktopEditorTab.REVIEW
    }
    val exportScoreOptions: @Composable () -> Unit = {
        if (draft.scoreTracking.enabled) {
            if (draft.renderScoreOverlay) {
                ScoreVisibilityOptions(
                    fade = draft.fadeScoreOverlay,
                    onChange = { fade ->
                        exportPreferences.edit().putBoolean("fadeScoreOverlay", fade).apply()
                        updateDraft { it.copy(fadeScoreOverlay = fade) }
                    },
                    modifier = Modifier.padding(start = 18.dp),
                )
                Row(
                    modifier = Modifier.padding(start = 18.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("Show the point history", fontWeight = FontWeight.SemiBold)
                        Text(
                            "Show the two team rails beside the score when a new point starts",
                            fontSize = 12.sp,
                            color = Muted,
                        )
                    }
                    Switch(
                        modifier = Modifier.testTag("export-render-point-history"),
                        checked = draft.renderScoreTimeline,
                        onCheckedChange = { enabled ->
                            updateDraft {
                                it.copy(renderScoreTimeline = enabled)
                            }
                        },
                    )
                }
            }
        }
    }
    val timelineOptions: @Composable () -> Unit = {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(if (sourceAvailable == false) "Reconnect the recording to read its frame rate."
                else "Cuts only. Relink the original files in your editor if prompted.", color = Muted, fontSize = 12.sp)
            for (format in TimelineFormat.entries) {
                val legacy = format == TimelineFormat.XML
                OutlinedButton(
                    enabled = finalIntervals.isNotEmpty() && sourceAvailable != false && !feedbackExporting,
                    onClick = { requestTimeline(format) },
                    modifier = Modifier.fillMaxWidth().testTag("export-${format.extension}"),
                ) { Text(if (legacy) "Save XML" else "Save FCPXML") }
                Text(if (legacy) "Premiere Pro, Resolve, Filmora and OpenShot" else "Final Cut Pro for Mac and Resolve",
                    color = Muted, fontSize = 12.sp)
            }
            timelineStatus?.let { Text(it, color = Ink, fontSize = 12.sp) }
        }
    }
    val compactExport: @Composable () -> Unit = {
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)
            .testTag("editor-export-workspace"), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Text("Save highlights", fontSize = 22.sp, fontWeight = FontWeight.SemiBold)
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("${effectiveRallies.size} rallies · ${compactTime(totalFinalMs)}", color = Ink)
                    if (reviewAttentionCount > 0) Text("$reviewAttentionCount decisions still need review", color = Ink, fontSize = 12.sp)
                    exportScoreOptions()
                    if (exportPending) LinearProgressIndicator(progress = { exportState.progress / 100f }, modifier = Modifier.fillMaxWidth())
                    if (exportState.detail.isNotBlank()) Text(exportState.detail, color = if (exportState.status == "failed") Danger else Green, fontSize = 12.sp)
                    Button(enabled = finalIntervals.isNotEmpty() && !exportPending && sourceAvailable != false,
                        onClick = { requestVideoExport() },
                        modifier = Modifier.fillMaxWidth()) { Text(if (exportPending) "Creating MP4…" else "Save MP4") }
                    OutlinedButton(enabled = finalIntervals.isNotEmpty(), onClick = {
                        youtubeChaptersStatus = null; showYouTubeChapters = true
                    }, modifier = Modifier.fillMaxWidth()) { Text("YouTube chapters") }
                    OutlinedButton(enabled = !feedbackExporting, onClick = {
                        requestProjectBackup()
                    }, modifier = Modifier.fillMaxWidth()) { Text(if (feedbackExporting) "Saving project…" else "Save project") }
                    Text("Editing timeline", fontWeight = FontWeight.SemiBold)
                    timelineOptions()
                    if (exportPending) TextButton(
                        onClick = {
                            context.startService(Intent(context, ExportService::class.java)
                                .setAction(ExportService.ACTION_CANCEL)
                                .putExtra(ExportService.EXTRA_JOB_ID, exportState.jobId))
                        }, modifier = Modifier.fillMaxWidth().testTag("cancel-export"),
                    ) { Text(if (exportState.status == "queued") "Remove from queue" else "Cancel export", color = Danger) }
                }
        }
    }

    Box(Modifier.fillMaxSize()) {
        Scaffold(containerColor = if (rallyLayout) CourtsideGround else Paper, bottomBar = {
            draftSaveError?.let { error ->
                Surface(
                    modifier = Modifier.fillMaxWidth().padding(12.dp).testTag("draft-save-error")
                        .semantics { liveRegion = LiveRegionMode.Polite },
                    color = Paper,
                    border = BorderStroke(1.dp, Danger),
                    shape = RoundedCornerShape(12.dp),
                    shadowElevation = 6.dp,
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Edits are not saved", fontWeight = FontWeight.Bold, color = Danger)
                        Text(error, fontSize = 13.sp)
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            OutlinedButton(
                                onClick = { persistence.retry() },
                                modifier = Modifier.testTag("draft-save-retry"),
                            ) { Text("Retry save") }
                            TextButton(
                                enabled = !feedbackExporting,
                                onClick = {
                                    requestProjectBackup()
                                },
                                modifier = Modifier.testTag("draft-save-backup"),
                            ) { Text("Export backup") }
                        }
                    }
                }
            }
        }, topBar = {
            val tabs: @Composable () -> Unit = {
                EditorVersionPill(rallyLayout, showRallyExport || (!rallyLayout && desktopTab == DesktopEditorTab.EXPORT), onChange = { enabled ->
                    showRallyExport = false
                    desktopTab = DesktopEditorTab.REVIEW
                    if (!enabled) {
                        // The pill always opens the existing Editor, never the add-rally flow.
                        rallyWorkspace.addingMissing = false
                        player.setScrubbingModeEnabled(false)
                    }
                    rallyLayout = enabled
                }, onExport = {
                    player.pause(); player.setScrubbingModeEnabled(false)
                    desktopTab = DesktopEditorTab.EXPORT
                    showRallyExport = true
                }, exportModifier = Modifier.guidedTourTarget("workspace-tour-export", guidedTourTargets))
            }
            val settings: @Composable () -> Unit = {
                IconButton(onClick = { showEditorSettings = true },
                    modifier = Modifier.size(44.dp).testTag("editor-settings-button")
                        .guidedTourTarget("workspace-tour-settings", guidedTourTargets)
                        .semantics { contentDescription = "Editor settings" }) {
                    Text("⚙", fontSize = 23.sp, color = Ink)
                }
            }
            val projectControls: @Composable () -> Unit = {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.testTag("editor-brand")) { VolleySpliceBrand(compact = true) }
                    Spacer(Modifier.width(6.dp))
                    Box(Modifier.weight(1f, fill = false)) {
                        projectSelector {
                            player.pause()
                            player.setScrubbingModeEnabled(false)
                        }
                    }
                }
            }
            BoxWithConstraints(Modifier.fillMaxWidth()
                .windowInsetsPadding(WindowInsets.safeDrawing.union(WindowInsets.waterfall)
                    .only(WindowInsetsSides.Horizontal + WindowInsetsSides.Top))
                .padding(horizontal = 12.dp, vertical = 4.dp)) {
                if (maxWidth >= 720.dp) {
                    val sideWidth = ((maxWidth - 200.dp) / 2).coerceAtLeast(0.dp)
                    Box(Modifier.fillMaxWidth().heightIn(min = 48.dp).testTag("editor-top-bar")) {
                        Box(Modifier.align(Alignment.CenterStart).widthIn(max = sideWidth)) { projectControls() }
                        Box(Modifier.align(Alignment.Center)) { tabs() }
                        Row(Modifier.align(Alignment.CenterEnd).width(sideWidth),
                            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.End) {
                            if (!rallyLayout || showRallyExport) {
                                Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
                                Row(Modifier.horizontalScroll(rememberScrollState(), reverseScrolling = true).testTag("header-review-summary"),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                                    fun review(action: () -> Unit) {
                                        showRallyExport = false
                                        rallyLayout = false
                                        desktopTab = DesktopEditorTab.REVIEW
                                        action()
                                    }
                                    EditorHeaderValue(editorSummary.kept.toString(), "clips\nincluded", Modifier.testTag("header-included"))
                                    EditorHeaderValue(compactTime(editorSummary.outputDurationMs), "total\ntime", Modifier.testTag("header-total-time"))
                                    EditorHeaderReview("Review cleanup", editorSummary.cleanupReviewCount,
                                        { review(editorSummary.onReviewCleanup) }, Modifier.testTag("header-review-cleanup"))
                                    EditorHeaderReview("Review clips", editorSummary.clipReviewCount,
                                        { review(editorSummary.onReviewClips) }, Modifier.testTag("header-review-clips"))
                                    EditorHeaderReview("Review serves", editorSummary.serveReviewCount,
                                        { review(editorSummary.onReviewServes) }, Modifier.testTag("header-review-serves"))
                                }
                                }
                            } else Spacer(Modifier.weight(1f))
                            settings()
                        }
                    }
                } else if (maxWidth < 400.dp) {
                    Column(Modifier.fillMaxWidth().testTag("editor-top-bar")) {
                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                            Box(Modifier.weight(1f).padding(end = 8.dp)) { projectControls() }
                            settings()
                        }
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) { tabs() }
                    }
                } else {
                    Row(Modifier.fillMaxWidth().testTag("editor-top-bar"), verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.weight(1f).padding(end = 8.dp)) { projectControls() }
                        tabs()
                        settings()
                    }
                }
            }
        }) { scaffoldPadding ->
            BoxWithConstraints(
                modifier = Modifier.fillMaxSize().padding(scaffoldPadding),
            ) {
                // Header relocation must not change the responsive window classification.
                val desktopLayout = editorLayoutMode(maxWidth.value.roundToInt(),
                    (maxHeight + scaffoldPadding.calculateTopPadding()).value.roundToInt()) == EditorLayoutMode.DESKTOP
                if (showRallyExport && !desktopLayout) {
                    compactExport()
                } else if (rallyLayout && !showRallyExport) {
                    MaterialTheme(colorScheme = MaterialTheme.colorScheme.copy(
                        secondaryContainer = PaleGreen,
                        onSecondaryContainer = Ink,
                        outline = Rail,
                        outlineVariant = Rail,
                        surfaceContainerHighest = TimelineTrackColor,
                    )) {
                    RallyReviewWorkspace(
                        state = rallyWorkspace,
                        seed = seed,
                        rallies = editableRallies,
                        queue = rallyQueue,
                        onEditChange = ::editChange,
                        selectedId = selectedRally?.id,
                        effectiveIds = effectiveIds,
                        scoreOverlay = preparedScoreOverlay,
                        tracking = draft.scoreTracking,
                        ignored = visibleIgnoredIntervals,
                        positionMs = playbackPositionMs,
                        playing = isPlaying,
                        playbackRate = draft.playbackRate,
                        sourceAvailable = sourceAvailable != false,
                        sourceStatus = relinkMessage,
                        onRelink = ::saveAndRelink,
                        onSelect = { item ->
                            // Preserve playback intent, including while a previous seek buffers.
                            previewEndMs = item.endMs.takeIf { player.playWhenReady }
                            player.setScrubbingModeEnabled(false)
                            selectedSuggestionId = null
                            item.rallyId?.let { selectedId = it }
                            seekTo(EditorMath.firstReviewableTime(item.startMs, item.endMs, visibleIgnoredIntervals) ?: item.startMs)
                        },
                        onSelectRally = { rally ->
                            previewEndMs = rally.keepEndMs.takeIf { player.playWhenReady }
                            player.setScrubbingModeEnabled(false)
                            selectedSuggestionId = null
                            selectedId = rally.id
                            seekTo(rally.keepStartMs)
                        },
                        onSeek = { time ->
                            player.pause(); previewEndMs = null
                            if (rallyWorkspace.browsing && !rallyWorkspace.addingMissing) {
                                rallyAtTime(editableRallies, time)?.let { selectedId = it.id }
                            }
                            seekTo(time)
                        },
                        onScrubbingChange = { scrubbing ->
                            player.pause(); previewEndMs = null
                            player.setScrubbingModeEnabled(scrubbing)
                            if (!scrubbing) {
                                // Finish on the exact requested frame after fast intermediate seeks.
                                recordings.seek(player, playbackPositionMs)
                            }
                        },
                        onPlay = { start, end ->
                            player.setScrubbingModeEnabled(false)
                            if (player.isPlaying) player.pause() else {
                                if (playbackPositionMs < start || playbackPositionMs >= end) seekTo(start)
                                previewEndMs = end
                                player.play()
                            }
                        },
                        onPlaybackRateChange = { rate -> updateDraft { it.copy(playbackRate = rate) } },
                        onDecision = { item, included ->
                            val rally = editableRallies.firstOrNull { item.rallyId in it.cutIds }
                            updateDraft { current ->
                                val cleanupIds = item.cleanupIds + activeSuggestions.filter { suggestion ->
                                    rally?.cuts?.any { it.coreStartMs < suggestion.endMs() && suggestion.startMs() < it.coreEndMs } == true
                                }.map { it.logicalId() }
                                current.copy(
                                    cuts = current.cuts.map { if (it.id in rally?.cutIds.orEmpty()) it.copy(included = included) else it },
                                    reviewedCutIds = current.reviewedCutIds + rally?.cutIds.orEmpty(),
                                    suppressionDecisionOverrides = current.suppressionDecisionOverrides + cleanupIds.associateWith {
                                        if (included) SuppressionDecision.KEEP else SuppressionDecision.SUPPRESS
                                    },
                                )
                            }
                        },
                        onServe = { marker, side ->
                            updateDraft { current -> current.copy(scoreTracking =
                                if (side == null) ScoreReducer.removeServe(current.scoreTracking, marker.id)
                                else current.scoreTracking.copy(serveMarkers = current.scoreTracking.serveMarkers.map {
                                    if (it.id == marker.id) it.copy(side = side) else it
                                })) }
                        },
                        onNewServe = { rally, side ->
                            updateDraft { current ->
                                val existing = rallyServeMarkers(rally, current.scoreTracking.serveMarkers)
                                if (side == null) {
                                    if (existing.isNotEmpty()) return@updateDraft current
                                    return@updateDraft current.copy(scoreTracking = current.scoreTracking.copy(
                                        removedModelMarkerIds = current.scoreTracking.removedModelMarkerIds + "serve-${rally.id}",
                                    ))
                                }
                                current.copy(scoreTracking = current.scoreTracking.copy(
                                    serveMarkers = if (existing.isEmpty()) current.scoreTracking.serveMarkers +
                                        ServeMarker("serve-" + java.util.UUID.randomUUID(), rally.coreStartMs,
                                            side, ServeMarkerOrigin.MANUAL, rallyId = rally.id)
                                    else current.scoreTracking.serveMarkers.map { marker ->
                                        if (marker.id == existing.first().id) marker.copy(side = side) else marker
                                    },
                                ))
                            }
                        },
                        onReplay = { id, replay ->
                            updateDraft { current ->
                                current.copy(scoreTracking = current.scoreTracking.copy(
                                    serveMarkers = current.scoreTracking.serveMarkers.map { marker ->
                                        if (marker.id == id) marker.copy(ignorePreviousPoint = replay) else marker
                                    },
                                ))
                            }
                        },
                        onAddSideSwitch = { time, rallyId ->
                            updateDraft { current ->
                                if (current.scoreTracking.sideSwitchMarkers.any { marker ->
                                    marker.timestampMs == time || (marker.origin == ServeMarkerOrigin.MANUAL && rallyId in marker.rallyIds)
                                }) current else current.copy(scoreTracking = ScoreReducer.addSideSwitch(current.scoreTracking, time, rallyId))
                            }
                        },
                        onRemoveSideSwitch = { id ->
                            updateDraft { current -> current.copy(scoreTracking = ScoreReducer.removeSideSwitch(current.scoreTracking, id)) }
                        },
                        onSplit = {
                            player.pause(); previewEndMs = null
                            splitSelectedAtPlayhead()
                        },
                        onTrim = { side, time ->
                            player.pause(); previewEndMs = null
                            setCoreBoundary(side, time)?.let { updated ->
                                val position = playbackPositionMs.coerceIn(updated.keepStartMs, updated.keepEndMs)
                                if (position != playbackPositionMs) seekTo(position)
                            }
                        },
                        onAdd = { start, end ->
                            val overlaps = draft.cuts.any { it.keepStartMs < end && it.keepEndMs > start } ||
                                visibleIgnoredIntervals.any { it.startMs < end && it.endMs > start }
                            if (start < seed.gameStartMs || end > seed.gameEndMs ||
                                end - start < RALLY_MIN_DURATION_MS || overlaps) {
                                null
                            } else {
                                val cut = EditorMath.newManualCut(draft, start, end,
                                    seed.gameStartMs, seed.gameEndMs)
                                player.pause(); previewEndMs = null; selectedSuggestionId = null
                                updateDraft { current -> current.copy(
                                    cuts = current.cuts + cut,
                                    reviewedCutIds = current.reviewedCutIds + cut.id,
                                    scoreTracking = if (!current.scoreTracking.enabled) current.scoreTracking else
                                        current.scoreTracking.copy(serveMarkers = current.scoreTracking.serveMarkers +
                                            ServeMarker("serve-" + java.util.UUID.randomUUID(), start,
                                                ServingSide.REVIEW, ServeMarkerOrigin.MANUAL, rallyId = cut.id)),
                                ) }
                                selectedId = cut.id
                                seekTo(start)
                                cut.id
                            }
                        },
                        onExport = { player.pause(); desktopTab = DesktopEditorTab.EXPORT; showRallyExport = true },
                        guidedTourTargets = guidedTourTargets,
                        player = {
                            BoxWithConstraints(Modifier.fillMaxSize().testTag("score-player")) {
                                if (!BuildConfig.BLACK_VIDEO_PREVIEW && sourceAvailable != false) {
                                    ContentFrame(player = player, modifier = Modifier.fillMaxSize(), surfaceType = SURFACE_TYPE_TEXTURE_VIEW)
                                }
                                VideoScoreControls(seed, draft, preparedScoreOverlay, previewEnabled, boardPreview,
                                    playbackPositionMs, Modifier.testTag("rally-score-overlay")) { openBoard() }
                            }
                        },
                    )
                    }
                } else if (desktopLayout) {
                    if (desktopTab == DesktopEditorTab.EXPORT || showRallyExport) {
                        LargeScreenExportLayout(
                            mp4Option = {
                                SectionCard(
                                    "MP4 VIDEO",
                                    "${compactTime(totalFinalMs)} · ${effectiveRallies.size} clips included",
                                    modifier = Modifier.guidedTourTarget("editor-export", guidedTourTargets),
                                ) {
                                    Text(
                                        "Create the finished cut at the original video size. The recording stays on this device.",
                                        color = Muted,
                                        fontSize = 12.sp,
                                    )
                                    exportScoreOptions()
                                    if (exportState.status == "running") {
                                        LinearProgressIndicator(
                                            progress = { exportState.progress / 100f },
                                            modifier = Modifier.fillMaxWidth(),
                                        )
                                    }
                                    if (exportState.detail.isNotBlank()) {
                                        Text(
                                            exportState.detail,
                                            color = if (exportState.status == "failed") Danger else Green,
                                            fontSize = 11.sp,
                                        )
                                    }
                                    Button(
                                        enabled = finalIntervals.isNotEmpty() && !exportPending && !feedbackExporting,
                                        onClick = {
                                            requestVideoExport()
                                        },
                                        modifier = Modifier.fillMaxWidth().heightIn(min = 52.dp),
                                    ) {
                                        Text(if (exportPending) "Creating MP4…" else "Save MP4", fontWeight = FontWeight.Bold)
                                    }
                                }
                            },
                            chaptersOption = {
                                SectionCard("YOUTUBE CHAPTERS", null) {
                                    Text(
                                        "Generate timestamped rally chapters to paste into the YouTube description, or save them as a text file.",
                                        color = Muted,
                                        fontSize = 12.sp,
                                    )
                                    Text(
                                        "${effectiveRallies.size} rally chapters ready",
                                        color = Green,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    Button(
                                        enabled = finalIntervals.isNotEmpty(),
                                        onClick = {
                                            youtubeChaptersStatus = null
                                            showYouTubeChapters = true
                                        },
                                        modifier = Modifier.fillMaxWidth().heightIn(min = 52.dp).testTag("youtube-chapters-button"),
                                    ) { Text("Get YouTube chapters", fontWeight = FontWeight.Bold) }
                                }
                            },
                            projectOption = {
                                SectionCard("EDITING TIMELINE", null) { timelineOptions() }
                                SectionCard("PROJECT FILE", null) {
                                    Text(
                                        "Save the edit, rally decisions, and score markers. The original video is not included.",
                                        color = Muted,
                                        fontSize = 12.sp,
                                    )
                                    Text(
                                        "Open this file later to continue editing.",
                                        color = Green,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    Button(
                                        enabled = !feedbackExporting,
                                        onClick = {
                                            requestProjectBackup()
                                        },
                                        modifier = Modifier.fillMaxWidth().heightIn(min = 52.dp),
                                    ) {
                                        Text(if (feedbackExporting) "Saving project…" else "Save project", fontWeight = FontWeight.Bold)
                                    }
                                }
                            },
                        )
                    } else {
                    LargeScreenEditorLayout(
                        leftPaneWidthDp = desktopLeftPaneWidthDp,
                        rightPaneWidthDp = desktopRightPaneWidthDp,
                        onLeftPaneWidthChange = { desktopLeftPaneWidthDp = it },
                        onRightPaneWidthChange = { desktopRightPaneWidthDp = it },
                        leftPane = {
                            ScoreTrackingPanel(
                                enabled = draft.scoreTracking.enabled,
                                tracking = draft.scoreTracking,
                                visibleTracking = preparedScoreOverlay.tracking,
                                visibleScore = visibleScore,
                                selectedMarkerId = selectedScoreMarkerId,
                                currentTimestampMs = playbackPositionMs,
                                scoreEffectiveTimestampMs = scoreEffectiveTimestampMs,
                                servingSideStatus = project.servingSideStatus,
                                servingSideError = project.servingSideError,
                                servingSideProgress = servingSideProgress,
                                servingSideProgressDetail = servingSideProgressDetail,
                                servingSideStepMeasurements = servingSideStepMeasurements,
                                sideSwitchEnabled = project.sideSwitchEnabled,
                                desktop = true,
                                modifier = Modifier.guidedTourTarget("editor-score-panel", guidedTourTargets),
                                onBoard = { openBoard(it) },
                                onTracking = { tracking -> updateDraft { it.copy(scoreTracking = tracking) } },
                                onSelect = { markerId, timestampMs ->
                                    selectedScoreMarkerId = markerId
                                    seekTo(timestampMs)
                                },
                            )
                            DesktopRallyLedger(
                                rallies = editableRallies,
                                selectedId = selectedRally?.id,
                                effectiveIds = effectiveIds,
                                reviewedIds = draft.reviewedCutIds,
                                lowConfidenceIds = lowConfidence.mapTo(mutableSetOf()) { it.id },
                                onSelect = { rally ->
                                    selectedSuggestionId = null
                                    selectedId = rally.id
                                    seekTo(rally.keepStartMs)
                                },
                                onToggleIncluded = { rally, included ->
                                    updateRallyCuts(rally.cutIds) { it.copy(included = included) }
                                },
                                modifier = Modifier.guidedTourTarget("editor-cuts", guidedTourTargets),
                            )
                        },
                        centerPane = {
                            if (sourceAvailable == false || relinkMessage != null) {
                                SectionCard(
                                    if (sourceAvailable == false) "SOURCE UNAVAILABLE" else "SOURCE RE-LINKED",
                                    if (sourceAvailable == false) seed.displayName else "Playback and exports restored",
                                    compact = true,
                                ) {
                                    Text(
                                        relinkMessage ?: "Choose the original recording again to restore playback and MP4 export.",
                                        color = if (relinkFailed) Danger else Muted,
                                        fontSize = 11.sp,
                                    )
                                    if (sourceAvailable == false) {
                                        if (seed.recordings.isNotEmpty()) SourceFileNames(seed.recordings, seed.displayName, Muted)
                                        Button(
                                            enabled = !relinkingSource && !savingBeforeRelink,
                                            onClick = { saveAndRelink() },
                                        ) { Text(if (savingBeforeRelink) "Saving edits…" else if (relinkingSource) "Validating…" else if (project.source.recordings.isNotEmpty()) "Re-link all ${project.source.recordings.size} videos" else "Re-link video") }
                                    }
                                }
                            }
                            Column {
                                Card(
                                    modifier = Modifier.guidedTourTarget("editor-video", guidedTourTargets),
                                    colors = CardDefaults.cardColors(containerColor = Color.Black),
                                ) {
                                    EditorVideoPreview(
                                        seed = seed,
                                        draft = draft,
                                        player = player,
                                        preparedScoreOverlay = preparedScoreOverlay, previewEnabled = previewEnabled, boardPreview = boardPreview, onBoard = { openBoard() },
                                        playbackPositionMs = playbackPositionMs,
                                        isPlaying = isPlaying,
                                        onTogglePlayback = ::togglePlayback,
                                        modifier = Modifier.fillMaxWidth().height(desktopPlayerHeightDp.dp),
                                    )
                                }
                                Box(Modifier.fillMaxWidth().height(36.dp)) {
                                    PlayerControls(
                                        playing = isPlaying,
                                        positionMs = playbackPositionMs,
                                        durationMs = seed.gameEndMs,
                                        playbackRate = draft.playbackRate,
                                        desktop = true,
                                        onToggle = ::togglePlayback,
                                        onRate = { rate -> updateDraft { it.copy(playbackRate = rate) } },
                                        modifier = Modifier.guidedTourTarget("editor-transport", guidedTourTargets),
                                    )
                                    VideoResizeHandle(
                                        modifier = Modifier.align(Alignment.Center).width(96.dp).fillMaxHeight(),
                                    ) { dragDeltaPx ->
                                        desktopPlayerHeightDp = resizedDesktopPlayerHeight(
                                            currentHeightDp = desktopPlayerHeightDp,
                                            dragDeltaPx = dragDeltaPx,
                                            density = displayDensity,
                                        )
                                    }
                                }
                            }
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .guidedTourTarget("editor-overview", guidedTourTargets),
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                Row(
                                    Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        "GAME TIMELINE",
                                        color = Orange,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Black,
                                        letterSpacing = .7.sp,
                                    )
                                    Spacer(Modifier.weight(1f))
                                    Text(
                                        "Source time, cuts, and match events",
                                        color = Muted,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        textAlign = TextAlign.End,
                                    )
                                }
                                EditorOverview(
                                    seed = seed,
                                    draft = draft,
                                    derived = derived,
                                    selectedCutIds = selectedRally?.cutIds.orEmpty(),
                                    selectedSuggestionId = selectedSuggestionId,
                                    playheadMs = playbackPositionMs,
                                    selectedScoreMarkerId = selectedScoreMarkerId,
                                    onMarkerSelect = ::selectScoreMarker,
                                    onEditChange = ::editChange,
                                    onSeek = ::seekOverview,
                                    heightScale = 0.8f,
                                )
                            }
                            if (message.isNotBlank()) {
                                Surface(color = Color(0xFFFFE2D8), shape = RoundedCornerShape(10.dp)) {
                                    Text(message, Modifier.padding(10.dp), fontSize = 12.sp)
                                }
                            }
                        },
                        rightPane = {
                            DesktopSidebarSection(
                                title = if (selectedIndex >= 0) {
                                    "R${(selectedIndex + 1).toString().padStart(3, '0')}"
                                } else "SELECTED RALLY",
                                modifier = Modifier.guidedTourTarget("editor-focus", guidedTourTargets),
                                headerActions = {
                                    selected?.let {
                                        Text(
                                            "${preciseTime(it.keepStartMs)}–${preciseTime(it.keepEndMs)}",
                                            color = Muted,
                                            fontSize = 9.sp,
                                        )
                                    }
                                    SmallButton("‹", enabled = selectedIndex > 0) {
                                        editableRallies.getOrNull(selectedIndex - 1)?.let {
                                            selectRally(it.id, it.keepStartMs)
                                        }
                                    }
                                    SmallButton("›", enabled = selectedIndex in 0..<editableRallies.lastIndex) {
                                        editableRallies.getOrNull(selectedIndex + 1)?.let {
                                            selectRally(it.id, it.keepStartMs)
                                        }
                                    }
                                },
                            ) {
                                if (selected == null) {
                                    Text("Add a missed rally at the current playhead to begin.", color = Muted, fontSize = 11.sp)
                                } else {
                                    val activeRally = requireNotNull(selectedRally)
                                    val needsReview = activeRally.cuts.any { cut ->
                                        cut.origin == CutOrigin.INFERRED &&
                                            (cut.isModelDisagreement() || cut.confidence < draft.confidenceReviewThreshold)
                                    }
                                    if (selectedClipSuggestion == null && needsReview) {
                                        ReviewNotice(
                                            title = "CHECK THIS RALLY",
                                            text = if (activeRally.cutIds.all { it in draft.reviewedCutIds }) {
                                                "Checked · your keep/remove choice is saved."
                                            } else {
                                                "VolleySplice is less certain about this rally."
                                            },
                                            warning = true,
                                        )
                                    }
                                    selectedClipSuggestion?.let { suggestion ->
                                        val decision = EditorMath.suggestionEffectiveDecision(draft, suggestion)
                                        KeepRemoveToggle(
                                            keepSelected = decision == SuppressionDecision.KEEP,
                                            removeSelected = decision == SuppressionDecision.SUPPRESS,
                                            automaticRemove = decision == SuppressionDecision.SUPPRESS &&
                                                draft.suppressionDecisionOverrides[suggestion.logicalId()] == null,
                                            onKeep = {
                                                updateDraft { current -> current.copy(
                                                    suppressionDecisionOverrides = current.suppressionDecisionOverrides +
                                                        (suggestion.logicalId() to SuppressionDecision.KEEP),
                                                    reviewedCutIds = current.reviewedCutIds + activeRally.cutIds,
                                                ) }
                                            },
                                            onRemove = {
                                                updateDraft { current -> current.copy(
                                                    suppressionDecisionOverrides = current.suppressionDecisionOverrides +
                                                        (suggestion.logicalId() to SuppressionDecision.SUPPRESS),
                                                    reviewedCutIds = current.reviewedCutIds + activeRally.cutIds,
                                                ) }
                                            },
                                        )
                                    } ?: KeepRemoveToggle(
                                        keepSelected = selected.included,
                                        removeSelected = !selected.included,
                                        automaticRemove = false,
                                        onKeep = {
                                            updateRallyCuts(activeRally.cutIds) { it.copy(included = true) }
                                            updateDraft { it.copy(reviewedCutIds = it.reviewedCutIds + activeRally.cutIds) }
                                        },
                                        onRemove = {
                                            updateRallyCuts(activeRally.cutIds) { it.copy(included = false) }
                                            updateDraft { it.copy(reviewedCutIds = it.reviewedCutIds + activeRally.cutIds) }
                                        },
                                    )
                                    TimelineLabels(
                                        detailWindow.startMs,
                                        (detailWindow.startMs + detailWindow.endMs) / 2,
                                        detailWindow.endMs,
                                    )
                                    Box(Modifier.guidedTourTarget("editor-trim", guidedTourTargets)) {
                                        FocusTimeline(
                                            cut = selected,
                                            window = detailWindow,
                                            playheadMs = playbackPositionMs,
                                            effective = activeRally.cutIds.any { it in effectiveIds },
                                            lowConfidence = needsReview &&
                                                activeRally.cutIds.any { it !in draft.reviewedCutIds },
                                            suggestions = activeSuggestions,
                                            appliedSuggestionIds = appliedSuggestionIds,
                                            userRemovedSuggestionIds = userRemovedSuggestionIds,
                                            userRemoved = activeRally.cutIds.any { it in userRemovedCleanupCutIds },
                                            handlesEnabled = selectedSuggestion == null,
                                            onSeek = ::seekTo,
                                            onSuggestionSelect = { id ->
                                                activeSuggestions.firstOrNull { it.fragmentId() == id }?.let(::selectSuggestion)
                                            },
                                            onStartChange = { setKeepBoundary("start", it) },
                                            onEndChange = { setKeepBoundary("end", it) },
                                            onCoreStartChange = { setCoreBoundary("start", it) },
                                            onCoreEndChange = { setCoreBoundary("end", it) },
                                        )
                                    }
                                    if (selectedSuggestion == null) {
                                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                            OutlinedButton(
                                                enabled = playbackPositionMs <= selected.coreEndMs - MIN_MARK_MS,
                                                onClick = { setCoreBoundary("start", playbackPositionMs) },
                                                modifier = Modifier.weight(1f),
                                            ) { Text("Set start", fontSize = 10.sp) }
                                            OutlinedButton(
                                                enabled = playbackPositionMs >= selected.coreStartMs + MIN_MARK_MS,
                                                onClick = { setCoreBoundary("end", playbackPositionMs) },
                                                modifier = Modifier.weight(1f),
                                            ) { Text("Set end", fontSize = 10.sp) }
                                        }
                                        Button(
                                            enabled = activeRally.cuts.any { cut ->
                                                playbackPositionMs >= cut.coreStartMs + MIN_MARK_MS &&
                                                    playbackPositionMs <= cut.coreEndMs - MIN_MARK_MS
                                            },
                                            onClick = ::splitSelectedAtPlayhead,
                                            modifier = Modifier.fillMaxWidth(),
                                        ) { Text("Split at playhead") }
                                    }
                                }
                            }
                            MarkingTools(
                                draft = draft,
                                playbackPositionMs = playbackPositionMs,
                                minimumMs = seed.gameStartMs,
                                maximumMs = seed.gameEndMs,
                                flat = true,
                                onDraft = ::updateDraft,
                                onManualCompleted = { cut ->
                                    selectRally(cut.id)
                                    message = "Added ${cut.id} from ${preciseTime(cut.keepStartMs)} to ${preciseTime(cut.keepEndMs)}"
                                },
                                onMessage = { message = it },
                                modifier = Modifier.guidedTourTarget("editor-marking", guidedTourTargets),
                            )
                            if (visibleIgnoredIntervals.isNotEmpty()) {
                                DesktopSidebarSection("LEFT-OUT FOOTAGE") {
                                    visibleIgnoredIntervals.sortedBy { it.startMs }.forEach { interval ->
                                        Row(verticalAlignment = Alignment.CenterVertically) {
                                            TextButton(onClick = { seekTo(interval.startMs) }) {
                                                Text("${preciseTime(interval.startMs)}–${preciseTime(interval.endMs)}", fontSize = 10.sp)
                                            }
                                            Spacer(Modifier.weight(1f))
                                            TextButton(onClick = {
                                                updateDraft {
                                                    it.copy(ignoredIntervals = it.ignoredIntervals.filterNot { item -> item.id == interval.id })
                                                }
                                            }) { Text("Remove", color = Danger, fontSize = 10.sp) }
                                        }
                                    }
                                }
                            }
                            if (displayAnalysisMeasurements) AnalysisMeasurementsCard(project.analysisMeasurements)
                            DesktopSidebarSection(title = "PLAYBACK") {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        "Play only final cut",
                                        modifier = Modifier.weight(1f),
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    Switch(
                                        checked = draft.finalPreviewEnabled,
                                        onCheckedChange = { enabled ->
                                            previewEndMs = null
                                            updateDraft { it.copy(finalPreviewEnabled = enabled) }
                                            if (enabled) {
                                                EditorMath.nextFinalTime(finalIntervals, recordings.position(player))
                                                    ?.let(::seekTo)
                                            }
                                        },
                                    )
                                }
                            }
                            DesktopSidebarSection(
                                title = "VIDEO OVERLAY",
                                modifier = Modifier.guidedTourTarget(
                                    "editor-score-overlay",
                                    guidedTourTargets,
                                ),
                            ) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        "Render point timeline",
                                        modifier = Modifier.weight(1f),
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    Switch(
                                        checked = draft.renderScoreTimeline,
                                        enabled = draft.scoreTracking.enabled && draft.renderScoreOverlay,
                                        onCheckedChange = { enabled ->
                                            updateDraft {
                                                it.copy(renderScoreTimeline = enabled)
                                            }
                                        },
                                    )
                                }
                                if (!draft.scoreTracking.enabled) {
                                    Text(
                                        "Open the scoreboard menu on the video to enable scores.",
                                        color = Muted,
                                        fontSize = 9.sp,
                                    )
                                }
                            }
                            LegalFooter()
                        },
                    )
                    }
                } else {
            Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(compactEditorScroll)
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
            EditorWorkflow()
            CurrentSourceCard(seed.displayName, seed.ranges.size)

            if (sourceAvailable == false || relinkMessage != null) {
                SectionCard(
                    if (sourceAvailable == false) "SOURCE UNAVAILABLE" else "SOURCE RE-LINKED",
                    if (sourceAvailable == false) seed.displayName else "Playback and exports restored",
                ) {
                    Text(
                        relinkMessage
                            ?: "VolleySplice cannot open the saved video location. Choose the original recording again to restore playback and MP4 export.",
                        color = if (relinkFailed) Danger else Muted,
                        fontSize = 12.sp,
                    )
                    if (sourceAvailable == false) {
                        if (seed.recordings.isNotEmpty()) SourceFileNames(seed.recordings, seed.displayName, Muted)
                        Button(
                            enabled = !relinkingSource && !savingBeforeRelink,
                            onClick = {
                                saveAndRelink()
                            },
                        ) {
                            Text(if (savingBeforeRelink) "Saving edits…" else if (relinkingSource) "Validating…" else if (project.source.recordings.isNotEmpty()) "Re-link all ${project.source.recordings.size} videos" else "Re-link video")
                        }
                    }
                }
            }

            Column {
                Card(
                    modifier = Modifier.guidedTourTarget("editor-video", guidedTourTargets),
                    colors = CardDefaults.cardColors(containerColor = Color.Black),
                ) {
                    EditorVideoPreview(
                        seed = seed,
                        draft = draft,
                        player = player,
                        preparedScoreOverlay = preparedScoreOverlay, previewEnabled = previewEnabled, boardPreview = boardPreview, onBoard = { openBoard() },
                        playbackPositionMs = playbackPositionMs,
                        isPlaying = isPlaying,
                        onTogglePlayback = ::togglePlayback,
                        modifier = Modifier.fillMaxWidth().height(compactPlayerHeightDp.dp),
                    )
                }
                VideoResizeHandle(description = "Resize phone video player height") { dragDeltaPx ->
                    compactPlayerHeightDp = resizedPlayerHeight(
                        currentHeightDp = compactPlayerHeightDp,
                        dragDeltaPx = dragDeltaPx,
                        density = displayDensity,
                        minHeightDp = COMPACT_PLAYER_MIN_HEIGHT_DP,
                        maxHeightDp = COMPACT_PLAYER_MAX_HEIGHT_DP,
                    )
                }
            }
            PlayerControls(
                playing = isPlaying,
                positionMs = playbackPositionMs,
                durationMs = seed.gameEndMs,
                playbackRate = draft.playbackRate,
                onToggle = ::togglePlayback,
                onRate = { rate -> updateDraft { it.copy(playbackRate = rate) } },
                modifier = Modifier.guidedTourTarget("editor-transport", guidedTourTargets),
            )

            ScoreTrackingPanel(
                    enabled = draft.scoreTracking.enabled,
                    tracking = draft.scoreTracking,
                    visibleTracking = preparedScoreOverlay.tracking,
                    visibleScore = visibleScore,
                    selectedMarkerId = selectedScoreMarkerId,
                    currentTimestampMs = playbackPositionMs,
                    scoreEffectiveTimestampMs = scoreEffectiveTimestampMs,
                    servingSideStatus = project.servingSideStatus,
                    servingSideError = project.servingSideError,
                    servingSideProgress = servingSideProgress,
                    servingSideProgressDetail = servingSideProgressDetail,
                    servingSideStepMeasurements = servingSideStepMeasurements,
                    sideSwitchEnabled = project.sideSwitchEnabled,
                    modifier = Modifier.guidedTourTarget("editor-score-panel", guidedTourTargets),
                    onBoard = { openBoard(it) },
                    onTracking = { tracking -> updateDraft { it.copy(scoreTracking = tracking) } },
                    onSelect = { markerId, timestampMs ->
                        selectedScoreMarkerId = markerId
                        seekTo(timestampMs)
                    },
                )

            SectionCard(
                "YOUR FINAL VIDEO",
                "${compactTime(totalFinalMs)} · ${effectiveRallies.size} clips included",
            ) {
                Text(
                    if (reviewAttentionCount == 0) "Everything that needs attention has been checked."
                    else "$reviewAttentionCount ${if (reviewAttentionCount == 1) "item needs" else "items need"} attention · $reviewAttentionBreakdown",
                    color = if (reviewAttentionCount == 0) Green else Ink,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    if (RallyModels.isNeural(seed.rallyModelId))
                        "Use the Settings gear to adjust extra time around clips, short breaks, and how many clips are flagged."
                    else "Use the Settings gear to fine-tune automatic cleanup, extra time around clips, short breaks, and how many clips are flagged.",
                    color = Muted,
                    fontSize = 12.sp,
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("Play only the final video", fontWeight = FontWeight.SemiBold)
                        Text("Skip every part that will not be saved", fontSize = 12.sp, color = Muted)
                    }
                    Switch(
                        checked = draft.finalPreviewEnabled,
                        onCheckedChange = { enabled ->
                            previewEndMs = null
                            updateDraft { it.copy(finalPreviewEnabled = enabled) }
                            if (enabled) {
                                EditorMath.nextFinalTime(finalIntervals, recordings.position(player))?.let(::seekTo)
                            }
                        },
                    )
                }
            }

            ReviewQueueControls(
                cleanupCount = pendingCleanupReview.size,
                clipCount = pendingReview.size,
                serveCount = reviewableServeReviews.size,
                scoreTrackingEnabled = draft.scoreTracking.enabled,
                onReviewCleanup = ::reviewNextCleanup,
                onReviewClips = ::reviewNextClip,
                onReviewServes = ::reviewNextServe,
                modifier = Modifier.guidedTourTarget("editor-review-queues", guidedTourTargets),
            )

            SectionCard(
                "GAME TIMELINE",
                "Select a clip to check or adjust it",
                compact = true,
                modifier = Modifier.guidedTourTarget("editor-overview", guidedTourTargets),
            ) {
                EditorOverview(
                    seed = seed,
                    draft = draft,
                    derived = derived,
                    selectedCutIds = selectedRally?.cutIds.orEmpty(),
                    selectedSuggestionId = selectedSuggestionId,
                    playheadMs = playbackPositionMs,
                    selectedScoreMarkerId = selectedScoreMarkerId,
                    onMarkerSelect = ::selectScoreMarker,
                    onEditChange = ::editChange,
                    onSeek = ::seekOverview,
                )
            }

            SectionCard(
                "SELECTED RALLY",
                null,
                compact = true,
                modifier = Modifier.guidedTourTarget("editor-focus", guidedTourTargets),
                headerActions = {
                    SmallButton("Previous", enabled = selectedIndex > 0) {
                        editableRallies.getOrNull(selectedIndex - 1)?.let {
                            selectRally(it.id, it.keepStartMs)
                        }
                    }
                    Text(
                        if (selected == null) "0 / ${editableRallies.size}"
                        else "${selectedIndex + 1} / ${editableRallies.size}",
                        Modifier.padding(horizontal = 4.dp),
                        color = Muted,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp,
                    )
                    SmallButton("Next", enabled = selectedIndex in 0..<editableRallies.lastIndex) {
                        editableRallies.getOrNull(selectedIndex + 1)?.let {
                            selectRally(it.id, it.keepStartMs)
                        }
                    }
                },
            ) {
                if (selected == null) {
                    Text("Add a missed rally at the current playhead to begin.", color = Muted)
                } else {
                    val selectedRally = requireNotNull(selectedRally)
                    val selectedNeedsConfidenceReview = selectedRally.cuts.any { cut ->
                        cut.origin == CutOrigin.INFERRED &&
                            (cut.isModelDisagreement() || cut.confidence < draft.confidenceReviewThreshold)
                    }
                    if (selectedClipSuggestion == null && selectedNeedsConfidenceReview) {
                        ReviewNotice(
                            title = "LOW-CONFIDENCE CLIP",
                            text = if (selectedRally.cutIds.all { it in draft.reviewedCutIds }) {
                                "Checked · your keep/remove choice is saved."
                            } else {
                                "VolleySplice is less certain about this rally. Check it, then choose Keep or Remove."
                            },
                            warning = true,
                        )
                    }
                    selectedClipSuggestion?.let { suggestion ->
                        val cleanupDecision = EditorMath.suggestionEffectiveDecision(draft, suggestion)
                        val explicitDecision = draft.suppressionDecisionOverrides[suggestion.logicalId()]
                        ReviewNotice(
                            title = "AUTOMATIC CLEANUP",
                            text = when {
                                cleanupDecision == SuppressionDecision.KEEP ->
                                    "Kept · ${preciseTime(suggestion.startMs())}–${preciseTime(suggestion.endMs())} stays in the video."
                                explicitDecision == SuppressionDecision.SUPPRESS ->
                                    "Removed by you · this cleanup section will be left out."
                                else ->
                                    "Suggested removal · VolleySplice will leave out this likely non-play section unless you keep it."
                            },
                            removal = cleanupDecision == SuppressionDecision.SUPPRESS,
                        )
                        KeepRemoveToggle(
                            keepSelected = cleanupDecision == SuppressionDecision.KEEP,
                            removeSelected = cleanupDecision == SuppressionDecision.SUPPRESS,
                            automaticRemove = cleanupDecision == SuppressionDecision.SUPPRESS && explicitDecision == null,
                            onKeep = {
                                updateDraft { current -> current.copy(
                                    suppressionDecisionOverrides = current.suppressionDecisionOverrides +
                                        (suggestion.logicalId() to SuppressionDecision.KEEP),
                                    reviewedCutIds = current.reviewedCutIds + selectedRally.cutIds,
                                ) }
                            },
                            onRemove = {
                                updateDraft { current -> current.copy(
                                    suppressionDecisionOverrides = current.suppressionDecisionOverrides +
                                        (suggestion.logicalId() to SuppressionDecision.SUPPRESS),
                                    reviewedCutIds = current.reviewedCutIds + selectedRally.cutIds,
                                ) }
                            },
                        )
                    } ?: KeepRemoveToggle(
                        keepSelected = selected.included,
                        removeSelected = !selected.included,
                        automaticRemove = false,
                        onKeep = {
                            updateDraft { current -> current.copy(
                                cuts = current.cuts.map { cut ->
                                    if (cut.id in selectedRally.cutIds) cut.copy(included = true) else cut
                                },
                                reviewedCutIds = current.reviewedCutIds + selectedRally.cutIds,
                            ) }
                        },
                        onRemove = {
                            updateDraft { current -> current.copy(
                                cuts = current.cuts.map { cut ->
                                    if (cut.id in selectedRally.cutIds) cut.copy(included = false) else cut
                                },
                                reviewedCutIds = current.reviewedCutIds + selectedRally.cutIds,
                            ) }
                        },
                    )
                    TimelineLabels(detailWindow.startMs, (detailWindow.startMs + detailWindow.endMs) / 2, detailWindow.endMs)
                    Box(Modifier.guidedTourTarget("editor-trim", guidedTourTargets)) {
                        FocusTimeline(
                            cut = selected,
                            window = detailWindow,
                            playheadMs = playbackPositionMs,
                            effective = selectedRally.cutIds.any { it in effectiveIds },
                            lowConfidence = selectedNeedsConfidenceReview &&
                                selectedRally.cutIds.any { it !in draft.reviewedCutIds },
                            suggestions = activeSuggestions,
                            appliedSuggestionIds = activeSuggestions.filter {
                                EditorMath.suggestionEffectiveDecision(draft, it) == SuppressionDecision.SUPPRESS
                            }.map { it.fragmentId() }.toSet(),
                            userRemovedSuggestionIds = userRemovedSuggestionIds,
                            userRemoved = selectedRally.cutIds.any { it in userRemovedCleanupCutIds },
                            handlesEnabled = selectedSuggestion == null,
                            halfHeightCoreHandles = true,
                            onSeek = ::seekTo,
                            onSuggestionSelect = { id ->
                                activeSuggestions.firstOrNull { it.fragmentId() == id }
                                    ?.let(::selectSuggestion)
                            },
                            onStartChange = { setKeepBoundary("start", it) },
                            onEndChange = { setKeepBoundary("end", it) },
                            onCoreStartChange = { setCoreBoundary("start", it) },
                            onCoreEndChange = { setCoreBoundary("end", it) },
                        )
                    }
                    if (selectedSuggestion == null) {
                    Text(
                        "Orange outer handles adjust padding · green inner handles adjust rally length.",
                        fontSize = 12.sp,
                        color = Muted,
                    )
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        OutlinedButton(
                            enabled = playbackPositionMs <= selected.coreEndMs - MIN_MARK_MS,
                            onClick = { setCoreBoundary("start", playbackPositionMs) },
                            modifier = Modifier.weight(1f),
                        ) { Text("Set rally start here") }
                        OutlinedButton(
                            enabled = playbackPositionMs >= selected.coreStartMs + MIN_MARK_MS,
                            onClick = { setCoreBoundary("end", playbackPositionMs) },
                            modifier = Modifier.weight(1f),
                        ) { Text("Set rally end here") }
                    }
                    Button(
                        enabled = selectedRally.cuts.any { cut ->
                            playbackPositionMs >= cut.coreStartMs + MIN_MARK_MS &&
                                playbackPositionMs <= cut.coreEndMs - MIN_MARK_MS
                        },
                        onClick = ::splitSelectedAtPlayhead,
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text("Split at playhead") }
                        if (selected.origin == CutOrigin.MANUAL) {
                            OutlinedButton(onClick = {
                                val remaining = editableRallies.filterNot { it.id == selectedRally.id }
                                updateDraft { it.copy(
                                    cuts = it.cuts.filterNot { cut -> cut.id in selectedRally.cutIds },
                                    reviewedCutIds = it.reviewedCutIds - selectedRally.cutIds,
                                ) }
                                selectRally(remaining.getOrNull((selectedIndex - 1).coerceAtLeast(0))?.id.orEmpty())
                            }) { Text("Delete", color = Danger) }
                        }
                    }
                }
            }

            MarkingTools(
                draft = draft,
                playbackPositionMs = playbackPositionMs,
                minimumMs = seed.gameStartMs,
                maximumMs = seed.gameEndMs,
                onDraft = ::updateDraft,
                onManualCompleted = { cut ->
                    selectRally(cut.id)
                    message = "Added ${cut.id} from ${preciseTime(cut.keepStartMs)} to ${preciseTime(cut.keepEndMs)}"
                },
                onMessage = { message = it },
                modifier = Modifier.guidedTourTarget("editor-marking", guidedTourTargets),
            )

            if (message.isNotBlank()) {
                Surface(color = Color(0xFFFFE2D8), shape = RoundedCornerShape(10.dp)) {
                    Text(message, Modifier.padding(12.dp), fontSize = 13.sp)
                }
            }

            if (visibleIgnoredIntervals.isNotEmpty()) {
                SectionCard("LEFT-OUT FOOTAGE", null) {
                    visibleIgnoredIntervals.sortedBy { it.startMs }.forEach { interval ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            TextButton(onClick = { seekTo(interval.startMs) }) {
                                Text("${preciseTime(interval.startMs)}–${preciseTime(interval.endMs)}")
                            }
                            Spacer(Modifier.weight(1f))
                            TextButton(onClick = {
                                updateDraft { it.copy(ignoredIntervals = it.ignoredIntervals.filterNot { item -> item.id == interval.id }) }
                            }) { Text("Remove", color = Danger) }
                        }
                    }
                }
            }

            val clipListState = rememberLazyListState()
            LaunchedEffect(selectedRally?.id, editableRallies.map { it.id }) {
                val activeIndex = editableRallies.indexOfFirst { it.id == selectedRally?.id }
                if (activeIndex >= 0) clipListState.animateScrollToItem(activeIndex)
            }
            SectionCard(
                "ALL RALLIES",
                "${effectiveRallies.size} included · $leftOutRallyCount left out",
                modifier = Modifier.guidedTourTarget("editor-cuts", guidedTourTargets),
            ) {
                LazyColumn(
                    Modifier
                        .fillMaxWidth()
                        .heightIn(max = 320.dp)
                        .border(1.dp, Rail, RoundedCornerShape(4.dp))
                        .background(Paper, RoundedCornerShape(4.dp))
                        .padding(4.dp)
                        .semantics { contentDescription = "All rallies list" },
                    state = clipListState,
                ) {
                    itemsIndexed(editableRallies, key = { _, rally -> rally.id }) { index, rally ->
                        val cut = rally.asEditableCut()
                        val state = when {
                            !cut.included -> "Left out"
                            rally.cutIds.none { it in effectiveIds } -> "Left out"
                            else -> "Included"
                        }
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (rally.id == selectedRally?.id) Color(0xFFFFEEE8) else Color.Transparent)
                                .clickable { selectRally(rally.id, rally.keepStartMs) }
                                .testTag("rally-row-${rally.id}")
                                .padding(vertical = 7.dp, horizontal = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text((index + 1).toString().padStart(2, '0'), color = Muted, fontFamily = FontFamily.Monospace)
                            Column(Modifier.weight(1f).padding(horizontal = 10.dp)) {
                                Text(
                                    if (rally.cuts.size == 1) cut.id
                                    else "${rally.cuts.first().id} + ${rally.cuts.size - 1} joined",
                                    fontWeight = FontWeight.SemiBold,
                                )
                                Text("${preciseTime(cut.keepStartMs)}–${preciseTime(cut.keepEndMs)}", fontSize = 12.sp, color = Muted)
                            }
                            Text(
                                if (cut.origin == CutOrigin.MANUAL) "ADDED"
                                else if (rally.cutIds.all { it in draft.reviewedCutIds }) "CHECKED"
                                else if (rally in lowConfidence) "CHECK"
                                else "READY",
                                fontSize = 12.sp,
                                color = if (rally.cuts.any { it.isModelDisagreement() ||
                                    it.confidence < draft.confidenceReviewThreshold }
                                ) Warning else if (rally.cutIds.all { it in draft.reviewedCutIds }) Green else Muted,
                            )
                            TextButton(onClick = {
                                updateRallyCuts(rally.cutIds) { it.copy(included = state != "Included") }
                            }) {
                                Text(state, color = if (state == "Included") Green else Danger)
                            }
                        }
                        if (index < editableRallies.lastIndex) HorizontalDivider(color = Rail)
                    }
                }
            }

            if (displayAnalysisMeasurements) AnalysisMeasurementsCard(project.analysisMeasurements)

            if (BuildConfig.DEBUG) {
                TextButton(onClick = { context.startActivity(Intent().setClassName(context, "com.volleycut.nativeanalysis.MainActivity")) }) {
                    Text("Benchmark tools")
                }
            }
            LegalFooter()
            Spacer(Modifier.height(20.dp))
            }
                }
            }
        }
        GuidedTour(
            GuidedTourStage.EDITOR,
            guidedTourTargets,
            scoreTrackingEnabled = draft.scoreTracking.enabled,
            hasRallies = editableRallies.isNotEmpty(),
            restartSignal = guidedTourRestartSignal,
            onStepChanged = { step ->
                if (step != null) {
                    player.pause()
                    player.setScrubbingModeEnabled(false)
                    previewEndMs = null
                    when (step.workspace) {
                        GuidedTourWorkspace.RALLY, GuidedTourWorkspace.RALLY_LIST, GuidedTourWorkspace.ADD_RALLY -> {
                            rallyLayout = true
                            showRallyExport = false
                            desktopTab = DesktopEditorTab.REVIEW
                            rallyWorkspace.initialized = true
                            rallyWorkspace.browsing = step.workspace != GuidedTourWorkspace.RALLY
                            rallyWorkspace.addingMissing = step.workspace == GuidedTourWorkspace.ADD_RALLY
                            rallyWorkspace.showTimeline = true
                            rallyWorkspace.editingRally = selectedRally != null && !rallyWorkspace.browsing
                            rallyWorkspace.focus = rallyQueue.firstOrNull { it.rallyId in selectedRally?.cutIds.orEmpty() }
                            rallyWorkspace.lastSelection = selectedRally?.id
                        }
                        GuidedTourWorkspace.EDITOR -> {
                            rallyLayout = false
                            showRallyExport = false
                            desktopTab = DesktopEditorTab.REVIEW
                        }
                        GuidedTourWorkspace.EXPORT -> {
                            showRallyExport = true
                            desktopTab = DesktopEditorTab.EXPORT
                        }
                    }
                }
            },
        )
        if (showYouTubeChapters) {
            YouTubeChaptersDialog(
                sourceFilename = seed.displayName,
                intervals = finalIntervals,
                cuts = draft.cuts.filter {
                    it.included && (it.origin == CutOrigin.MANUAL || it.id in effectiveIds)
                },
                scoreTracking = preparedScoreOverlay.tracking.takeIf { draft.scoreTracking.enabled },
                hasSideSwitches = draft.scoreTracking.enabled &&
                    (project.sideSwitchEnabled || preparedScoreOverlay.tracking.sideSwitchMarkers.isNotEmpty()),
                status = youtubeChaptersStatus,
                onClearStatus = { youtubeChaptersStatus = null },
                onCopy = { text ->
                    val clipboard = context.getSystemService(ClipboardManager::class.java)
                    clipboard.setPrimaryClip(ClipData.newPlainText("YouTube chapters", text))
                    youtubeChaptersStatus = "Copied. Paste these chapters into your YouTube description."
                },
                onSaveTextFile = { text, filename ->
                    youtubeChaptersStatus = null
                    exportRequests.prepare(EditorExportKind.CHAPTERS, project.id, exportRequestStore) {
                        PendingEditorExport.Text(EditorExportKind.CHAPTERS, project.id, filename, "$text\n")
                    }
                },
                onDismiss = {
                    showYouTubeChapters = false
                    youtubeChaptersStatus = null
                },
            )
        }
    }
}

@OptIn(markerClass = [UnstableApi::class])
@Composable
private fun EditorVideoPreview(
    seed: EditorSeed,
    draft: EditorDraft,
    player: ExoPlayer,
    preparedScoreOverlay: PreparedScoreOverlay,
    previewEnabled: Boolean,
    boardPreview: ScoreOverlaySnapshot?,
    onBoard: ()->Unit,
    playbackPositionMs: Long,
    isPlaying: Boolean,
    onTogglePlayback: () -> Unit,
    modifier: Modifier = Modifier,
) {
    BoxWithConstraints(modifier.testTag("score-player")) {
        if (!BuildConfig.BLACK_VIDEO_PREVIEW) {
            ContentFrame(
                player = player,
                modifier = Modifier.fillMaxSize(),
                surfaceType = SURFACE_TYPE_TEXTURE_VIEW,
            )
        }
        VideoScoreControls(seed, draft, preparedScoreOverlay, previewEnabled, boardPreview,
            playbackPositionMs, onBoard = onBoard)
        Box(
            Modifier
                .fillMaxSize()
                .clickable(onClick = onTogglePlayback)
                .semantics {
                    contentDescription = if (isPlaying) "Pause video" else "Play video"
                },
        )
    }
}

@Composable
private fun EditorOverview(
    seed: EditorSeed,
    draft: EditorDraft,
    derived: EditorDerivedState,
    selectedCutIds: Set<String>,
    selectedSuggestionId: String?,
    playheadMs: Long,
    selectedScoreMarkerId: String?,
    onMarkerSelect: (String, Long) -> Unit,
    onEditChange: (ScoreChange) -> Unit,
    onSeek: (Long, String?, String?) -> Unit,
    heightScale: Float = 1f,
) {
    val midpoint = (seed.gameStartMs + seed.gameEndMs) / 2
    repeat(2) { half ->
        val start = if (half == 0) seed.gameStartMs else midpoint
        val end = if (half == 0) midpoint else seed.gameEndMs
        WholeTimeline(
            windowStartMs = start,
            windowEndMs = end,
            cuts = derived.sortedCuts,
            joinedGaps = derived.joinedGaps,
            ignored = derived.visibleIgnoredIntervals,
            suggestions = derived.activeSuggestions,
            appliedSuggestionIds = derived.appliedSuggestionIds,
            userRemovedSuggestionIds = derived.userRemovedSuggestionIds,
            userRemovedCleanupCutIds = derived.userRemovedCleanupCutIds,
            selectedSuggestionId = selectedSuggestionId,
            selectedCutIds = selectedCutIds,
            effectiveIds = derived.effectiveIds,
            confidenceThreshold = draft.confidenceReviewThreshold,
            reviewedCutIds = draft.reviewedCutIds,
            playheadMs = playheadMs,
            serveMarkers = if (draft.scoreTracking.enabled) derived.preparedScoreOverlay.tracking.serveMarkers else emptyList(),
            sideSwitchMarkers = if (draft.scoreTracking.enabled) derived.preparedScoreOverlay.tracking.sideSwitchMarkers else emptyList(),
            selectedScoreMarkerId = selectedScoreMarkerId,
            onMarkerSelect = onMarkerSelect,
            scoreChanges = draft.scoreTracking.scoreChanges,
            onEditChange = onEditChange,
            onSeek = onSeek,
            heightScale = heightScale,
        )
        TimelineLabels(start, (start + end) / 2, end)
    }
    TimelineLegend()
}

@Composable
private fun LargeScreenEditorLayout(
    leftPaneWidthDp: Float,
    rightPaneWidthDp: Float,
    onLeftPaneWidthChange: (Float) -> Unit,
    onRightPaneWidthChange: (Float) -> Unit,
    leftPane: @Composable ColumnScope.() -> Unit,
    centerPane: @Composable ColumnScope.() -> Unit,
    rightPane: @Composable ColumnScope.() -> Unit,
) {
    val density = LocalDensity.current.density
    Column(
        modifier = Modifier.fillMaxSize().background(Paper),
    ) {
        BoxWithConstraints(Modifier.fillMaxWidth().weight(1f)) {
            val sidePaneBudgetDp = (
                maxWidth.value - DESKTOP_CENTER_PANE_MIN_WIDTH_DP - DESKTOP_PANE_HORIZONTAL_CHROME_DP
            ).coerceAtLeast(DESKTOP_LEFT_PANE_MIN_WIDTH_DP + DESKTOP_RIGHT_PANE_MIN_WIDTH_DP)
            val resolvedLeftWidthDp = leftPaneWidthDp.coerceIn(
                DESKTOP_LEFT_PANE_MIN_WIDTH_DP,
                minOf(
                    DESKTOP_LEFT_PANE_MAX_WIDTH_DP,
                    sidePaneBudgetDp - DESKTOP_RIGHT_PANE_MIN_WIDTH_DP,
                ),
            )
            val resolvedRightWidthDp = rightPaneWidthDp.coerceIn(
                DESKTOP_RIGHT_PANE_MIN_WIDTH_DP,
                minOf(
                    DESKTOP_RIGHT_PANE_MAX_WIDTH_DP,
                    sidePaneBudgetDp - resolvedLeftWidthDp,
                ),
            )
            val leftMaxWidthDp = minOf(
                DESKTOP_LEFT_PANE_MAX_WIDTH_DP,
                sidePaneBudgetDp - resolvedRightWidthDp,
            )
            val rightMaxWidthDp = minOf(
                DESKTOP_RIGHT_PANE_MAX_WIDTH_DP,
                sidePaneBudgetDp - resolvedLeftWidthDp,
            )

            Row(
                modifier = Modifier.fillMaxSize(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Column(
                    modifier = Modifier
                        .width(resolvedLeftWidthDp.dp)
                        .fillMaxHeight()
                        .verticalScroll(rememberScrollState())
                        .padding(start = 10.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    DesktopPaneHeading("MATCH EVENTS")
                    leftPane()
                }
                DesktopSidebarResizeHandle("Resize match events sidebar") { dragDeltaPx ->
                    onLeftPaneWidthChange(
                        resizedDesktopSidebarWidth(
                            currentWidthDp = resolvedLeftWidthDp,
                            dragDeltaPx = dragDeltaPx,
                            density = density,
                            minWidthDp = DESKTOP_LEFT_PANE_MIN_WIDTH_DP,
                            maxWidthDp = leftMaxWidthDp,
                        ),
                    )
                }
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .verticalScroll(rememberScrollState())
                        .padding(bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    centerPane()
                }
                DesktopSidebarResizeHandle("Resize current rally sidebar") { dragDeltaPx ->
                    onRightPaneWidthChange(
                        resizedDesktopSidebarWidth(
                            currentWidthDp = resolvedRightWidthDp,
                            dragDeltaPx = -dragDeltaPx,
                            density = density,
                            minWidthDp = DESKTOP_RIGHT_PANE_MIN_WIDTH_DP,
                            maxWidthDp = rightMaxWidthDp,
                        ),
                    )
                }
                Column(
                    modifier = Modifier
                        .width(resolvedRightWidthDp.dp)
                        .fillMaxHeight()
                        .verticalScroll(rememberScrollState())
                        .padding(end = 10.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    DesktopPaneHeading("CURRENT RALLY")
                    rightPane()
                }
            }
        }
    }
}

@Composable
private fun DesktopSidebarResizeHandle(
    description: String,
    onDrag: (Float) -> Unit,
) {
    val dragState = rememberDraggableState(onDelta = onDrag)
    Box(
        modifier = Modifier
            .width(16.dp)
            .fillMaxHeight()
            .draggable(
                state = dragState,
                orientation = Orientation.Horizontal,
            )
            .semantics { contentDescription = description },
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.width(1.dp).fillMaxHeight().background(Rail))
        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
            repeat(3) {
                Box(
                    Modifier
                        .width(6.dp)
                        .height(2.dp)
                        .clip(RoundedCornerShape(1.dp))
                        .background(Muted.copy(alpha = 0.7f)),
                )
            }
        }
    }
}

@Composable
private fun VideoResizeHandle(
    modifier: Modifier = Modifier.fillMaxWidth().height(18.dp),
    description: String = "Resize video player height",
    onDrag: (Float) -> Unit,
) {
    val dragState = rememberDraggableState(onDelta = onDrag)
    Box(
        modifier = modifier
            .draggable(
                state = dragState,
                orientation = Orientation.Vertical,
            )
            .semantics { contentDescription = description },
    ) {
        Box(
            modifier = Modifier
                .align(Alignment.Center)
                .width(54.dp)
                .height(4.dp)
                .clip(RoundedCornerShape(2.dp))
                .background(Muted.copy(alpha = 0.55f)),
        )
    }
}

@Composable
private fun ScoreVisibilityOptions(
    fade: Boolean,
    onChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(modifier) {
        Text("Score visibility", fontWeight = FontWeight.SemiBold)
        listOf(false to "Always visible", true to "Fade in and out").forEach { (value, label) ->
            FilterChip(
                selected = fade == value,
                onClick = { onChange(value) },
                label = { Text(label) },
            )
        }
        Text("Fading follows the point timeline. The timeline always fades in and out.", fontSize = 12.sp, color = Muted)
    }
}

@Composable
internal fun ProjectSaveErrorDialog(message: String, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Could not save project") },
        text = { Text(message) },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } },
    )
}

@Composable
private fun LargeScreenExportLayout(
    mp4Option: @Composable ColumnScope.() -> Unit,
    chaptersOption: @Composable ColumnScope.() -> Unit,
    projectOption: @Composable ColumnScope.() -> Unit,
) {
    Column(
        modifier = Modifier.fillMaxSize().background(Paper),
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 24.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            DesktopPaneHeading("EXPORT")
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(16.dp),
                verticalAlignment = Alignment.Top,
            ) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) { mp4Option() }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) { chaptersOption() }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) { projectOption() }
            }
        }
    }
}

@Composable
private fun DesktopPaneHeading(label: String) {
    Text(
        text = label,
        modifier = Modifier.fillMaxWidth().padding(horizontal = 2.dp, vertical = 2.dp),
        color = Green,
        fontSize = 10.sp,
        fontWeight = FontWeight.Black,
        letterSpacing = 1.sp,
    )
}

@Composable
private fun DesktopSidebarSection(
    title: String,
    modifier: Modifier = Modifier,
    headerActions: @Composable RowScope.() -> Unit = {},
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(modifier = modifier.fillMaxWidth()) {
        HorizontalDivider(color = Rail)
        Column(
            Modifier.fillMaxWidth().padding(horizontal = 2.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    title,
                    modifier = Modifier.weight(1f),
                    color = Orange,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Black,
                    letterSpacing = .7.sp,
                )
                headerActions()
            }
            content()
        }
    }
}

@Composable
private fun DesktopRallyLedger(
    rallies: List<EditableRallyGroup>,
    selectedId: String?,
    effectiveIds: Set<String>,
    reviewedIds: Set<String>,
    lowConfidenceIds: Set<String>,
    onSelect: (EditableRallyGroup) -> Unit,
    onToggleIncluded: (EditableRallyGroup, Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    DesktopSidebarSection(
        title = "CLIP REGISTER",
        modifier = modifier,
        headerActions = {
            Text(
                "${rallies.count { rally -> rally.cutIds.any { it in effectiveIds } }} / ${rallies.size} included",
                color = Muted,
                fontSize = 9.sp,
            )
        },
    ) {
        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 180.dp, max = 440.dp)
                .semantics { contentDescription = "Clip register" },
        ) {
            itemsIndexed(rallies, key = { _, rally -> rally.id }) { index, rally ->
                val included = rally.cutIds.any { it in effectiveIds }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (rally.id == selectedId) Acid.copy(alpha = .5f) else Color.Transparent)
                        .clickable { onSelect(rally) }
                        .testTag("rally-row-${rally.id}")
                        .padding(horizontal = 7.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        "R${(index + 1).toString().padStart(3, '0')}",
                        color = if (rally.id == selectedId) Ink else Muted,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                    )
                    Column(Modifier.weight(1f).padding(horizontal = 7.dp)) {
                        Text(
                            "${preciseTime(rally.keepStartMs)}–${preciseTime(rally.keepEndMs)}",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            maxLines = 1,
                        )
                        Text(
                            when {
                                !included -> "Left out"
                                rally.cutIds.all { it in reviewedIds } -> "Checked"
                                rally.id in lowConfidenceIds -> "Needs review"
                                else -> "Ready"
                            },
                            color = if (rally.id in lowConfidenceIds && rally.cutIds.any { it !in reviewedIds }) Warning else Muted,
                            fontSize = 9.sp,
                        )
                    }
                    TextButton(onClick = { onToggleIncluded(rally, !included) }) {
                        Text(if (included) "On" else "Off", color = if (included) Green else Danger, fontSize = 10.sp)
                    }
                }
                if (index < rallies.lastIndex) HorizontalDivider(color = Rail)
            }
        }
    }
}

@Composable
internal fun ScoreTrackingPanel(
    enabled: Boolean,
    tracking: ScoreTracking,
    visibleTracking: ScoreTracking,
    visibleScore: DerivedScore,
    selectedMarkerId: String?,
    currentTimestampMs: Long,
    scoreEffectiveTimestampMs: Long,
    servingSideStatus: ServingSideAnalysisStatus,
    servingSideError: String?,
    servingSideProgress: Float?,
    servingSideProgressDetail: String?,
    servingSideStepMeasurements: List<InferenceStepMeasurement> = emptyList(),
    sideSwitchEnabled: Boolean = true,
    desktop: Boolean = false,
    onBoard: (ScoreRequest) -> Unit = {},
    onTracking: (ScoreTracking) -> Unit,
    onSelect: (String, Long) -> Unit,
    modifier: Modifier = Modifier,
) {
    val sortedServes = visibleTracking.serveMarkers.sortedWith(
        compareBy<ServeMarker> { it.timestampMs }.thenBy { it.id },
    )
    val reviewMarkers = sortedServes.filter { it.side == ServingSide.REVIEW }
    val reviewMarkerIds = reviewMarkers.mapTo(mutableSetOf()) { it.id }
    val selected = sortedServes.lastOrNull { it.timestampMs <= scoreEffectiveTimestampMs }
        ?: sortedServes.firstOrNull()
    val selectedIndex = selected?.let {
        sortedServes.indexOfFirst { marker -> marker.id == it.id }
    } ?: -1
    val panelContent: @Composable ColumnScope.() -> Unit = {
            Text(
                "SERVES & SIDES",
                color = Orange,
                fontSize = 11.sp,
                fontWeight = FontWeight.Black,
                letterSpacing = .8.sp,
            )
            if (enabled) {
                val reviewCount = reviewMarkers.size
                val board = visibleTracking.contextAt(scoreEffectiveTimestampMs)

                ScoreMarkerList(
                    tracking = tracking,
                    visibleTracking = visibleTracking,
                    currentTimestampMs = scoreEffectiveTimestampMs,
                    reviewMarkerIds = reviewMarkerIds,
                    onBoard = onBoard,
                    onSelect = onSelect,
                    onTracking = onTracking,
                    flat = desktop,
                )
                ScorePointTimeline(
                    visibleScore = visibleScore,
                    tracking = board.match,
                    onPointClick = { point -> onSelect(point.serveMarkerId, point.timestampMs) },
                    flat = desktop,
                )

                Row(Modifier.fillMaxWidth(), horizontalArrangement=Arrangement.SpaceBetween) {
                    Text(board.match.team1Name+"  "+(if(board.trackSets)"[${board.wins[0]}] " else "")+visibleScore.team1Score,Modifier.weight(1f))
                    Text(board.match.team2Name+"  "+(if(board.trackSets)"[${board.wins[1]}] " else "")+visibleScore.team2Score,Modifier.weight(1f),textAlign=TextAlign.End)
                }
                val servingSideBusy = servingSideStatus == ServingSideAnalysisStatus.QUEUED ||
                    servingSideStatus == ServingSideAnalysisStatus.ANALYZING
                val servingSideFailed = servingSideStatus == ServingSideAnalysisStatus.ERROR
                val reviewPending = reviewCount > 0
                val reportedProgress = servingSideProgress?.coerceIn(0f, 1f) ?: 0f
                if (servingSideBusy || servingSideFailed) {
                Surface(
                    modifier = Modifier.fillMaxWidth().border(
                        1.dp,
                        when {
                            servingSideFailed -> Orange
                            reviewPending -> Warning
                            else -> PaleGreen
                        },
                        RoundedCornerShape(4.dp),
                    ),
                    color = when {
                        servingSideFailed -> Color(0xFFFFEEE8)
                        reviewPending -> Color(0xFFFFF7E6)
                        else -> Color(0xFFEEF6F0)
                    },
                    shape = RoundedCornerShape(4.dp),
                ) {
                    Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                        if (!servingSideBusy || servingSideStepMeasurements.isEmpty()) {
                            Text(
                                when (servingSideStatus) {
                                    ServingSideAnalysisStatus.QUEUED -> "SCORE TRACKING QUEUED"
                                    ServingSideAnalysisStatus.ANALYZING -> "FINDING SCORE MARKERS"
                                    ServingSideAnalysisStatus.READY -> if (sideSwitchEnabled) {
                                        "SERVE + SWITCH MARKERS READY"
                                    } else "SERVE MARKERS READY"
                                    ServingSideAnalysisStatus.ERROR -> "SCORE MARKERS NEED ATTENTION"
                                    ServingSideAnalysisStatus.DISABLED,
                                    ServingSideAnalysisStatus.NOT_RUN -> "SCORE MARKERS NOT PREPARED"
                                },
                                fontFamily = FontFamily.Monospace,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                            )
                            Text(
                                when {
                                    servingSideBusy && !servingSideProgressDetail.isNullOrBlank() ->
                                        servingSideProgressDetail
                                    servingSideBusy -> "This can take a while. You can keep editing while it runs."
                                    servingSideFailed -> servingSideError ?: "Score markers could not be prepared. Turn score tracking off and on to try again."
                                    reviewCount > 0 ->
                                        "$reviewCount serve ${if (reviewCount == 1) "marker needs" else "markers need"} a quick check."
                                    servingSideStatus == ServingSideAnalysisStatus.READY ->
                                        if (sideSwitchEnabled) {
                                            "Serve and team side-switch markers are ready to check."
                                        } else "Serve markers are ready to check. Team side switches are off."
                                    else -> if (sideSwitchEnabled) {
                                        "Turn on score tracking to find serves and team side switches."
                                    } else "Turn on score tracking to find serve markers."
                                },
                                color = Muted,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.sp,
                            )
                        }
                        if (servingSideBusy && servingSideStepMeasurements.isEmpty()) {
                            Row(
                                Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                LinearProgressIndicator(
                                    progress = { reportedProgress },
                                    modifier = Modifier.weight(1f),
                                )
                                Text(
                                    "${(reportedProgress * 100).roundToInt()}%",
                                    color = Muted,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 10.sp,
                                )
                            }
                        }
                        if (servingSideStepMeasurements.isNotEmpty()) {
                            InferenceProgressMeasurementsPanel(
                                steps = servingSideStepMeasurements,
                                compact = true,
                            )
                        }
                    }
                }
                }

                SidebarContentContainer(flat = desktop, containerColor = Paper) {
                    Column(
                        Modifier.padding(vertical = if (desktop) 2.dp else 10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text("SELECTED SERVE", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                        if (selected == null) {
                            Text("Select a ball marker on the timeline", color = Muted, fontSize = 12.sp)
                        } else {
                            Text(
                                "${preciseTime(selected.timestampMs)} · ${selected.side.wireName}",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 20.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                            if (selected.modelSide != null && selected.side != selected.modelSide) {
                                Text("Corrected by you", color = Muted, fontSize = 11.sp)
                            }
                            Row(
                                Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                listOf(ServingSide.NEAR to "Near", ServingSide.FAR to "Far").forEach { (side, label) ->
                                    FilterChip(
                                        selected = selected.side == side,
                                        onClick = {
                                            onTracking(tracking.copy(serveMarkers = tracking.serveMarkers.map {
                                                if (it.id == selected.id) it.copy(side = side) else it
                                            }))
                                        },
                                        label = { Text(label, fontSize = 10.sp) },
                                        modifier = Modifier.weight(1f),
                                    )
                                }
                                Row(
                                    Modifier
                                        .weight(1.5f)
                                        .clickable(enabled = selectedIndex > 0) {
                                            val ignored = !selected.ignorePreviousPoint
                                            onTracking(tracking.copy(serveMarkers = tracking.serveMarkers.map {
                                                if (it.id == selected.id) it.copy(ignorePreviousPoint = ignored) else it
                                            }))
                                        },
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Checkbox(
                                        checked = selected.ignorePreviousPoint,
                                        enabled = selectedIndex > 0,
                                        onCheckedChange = { ignored ->
                                            onTracking(tracking.copy(serveMarkers = tracking.serveMarkers.map {
                                                if (it.id == selected.id) it.copy(ignorePreviousPoint = ignored) else it
                                            }))
                                        },
                                    )
                                    Text("Ignore / replay previous point", fontSize = 9.sp, lineHeight = 11.sp)
                                }
                            }
                        }
                    }
                }

                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    OutlinedButton(
                        onClick = {
                            val updated = ScoreReducer.addServe(tracking, currentTimestampMs, ServingSide.REVIEW)
                            onTracking(updated)
                            updated.serveMarkers.firstOrNull { marker ->
                                tracking.serveMarkers.none { it.id == marker.id }
                            }?.let { onSelect(it.id, it.timestampMs) }
                        },
                        modifier = Modifier.weight(1f),
                    ) { Text("+ Add serve", fontSize = 11.sp) }
                    Button(
                        onClick = {
                            val updated = ScoreReducer.addSideSwitch(tracking, currentTimestampMs)
                            onTracking(updated)
                            updated.sideSwitchMarkers.firstOrNull { marker ->
                                tracking.sideSwitchMarkers.none { it.id == marker.id }
                            }?.let { onSelect(it.id, it.timestampMs) }
                        },
                        modifier = Modifier.weight(1f),
                    ) { Text("⇄ Add team switch", fontSize = 11.sp) }
                }
            }
    }
    if (desktop) {
        Column(
            modifier = modifier
                .fillMaxWidth()
                .testTag("score-tracking-panel")
                .semantics { contentDescription = "Score tracking controls" },
        ) {
            HorizontalDivider(color = Rail)
            Column(
                Modifier.fillMaxWidth().padding(horizontal = 2.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(9.dp),
            ) {
                panelContent()
            }
        }
    } else {
        Card(
            modifier = modifier
                .border(1.dp, Rail, RoundedCornerShape(10.dp))
                .testTag("score-tracking-panel")
                .semantics { contentDescription = "Score tracking controls" },
            shape = RoundedCornerShape(10.dp),
            colors = CardDefaults.cardColors(containerColor = Paper),
            elevation = CardDefaults.cardElevation(defaultElevation = 0.dp),
        ) {
            Column(
                Modifier.fillMaxWidth().padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(11.dp),
            ) {
                panelContent()
            }
        }
    }
}

@Composable
private fun ScoreMarkerList(
    tracking: ScoreTracking,
    visibleTracking: ScoreTracking,
    currentTimestampMs: Long,
    reviewMarkerIds: Set<String>,
    onBoard: (ScoreRequest) -> Unit,
    onSelect: (String, Long) -> Unit,
    onTracking: (ScoreTracking) -> Unit,
    flat: Boolean = false,
) {
    val sortedServes = visibleTracking.serveMarkers.sortedWith(
        compareBy<ServeMarker> { it.timestampMs }.thenBy { it.id },
    )
    val changes = tracking.scoreChanges.associateBy { "score-change-" + it.id }
    val markerRows = buildList<Triple<String, Long, String>> {
        sortedServes.forEachIndexed { index, marker ->
            val side = when {
                marker.side == ServingSide.REVIEW -> "Needs review"
                index == 0 -> "First serve"
                else -> marker.side.wireName
            }
            add(Triple(marker.id, marker.timestampMs, "$side · ${marker.origin.wireName}"))
        }
        changes.forEach { (key, change) -> add(Triple(key, change.timestampMs, change.label())) }
        visibleTracking.sideSwitchMarkers.forEach { marker ->
            add(Triple(marker.id, marker.timestampMs, "Team side switch"))
        }
    }.sortedWith(compareBy<Triple<String, Long, String>> { it.second }.thenBy { it.first })
    val timelineMarkerId = markerRows.lastOrNull { it.second <= currentTimestampMs }?.first
        ?: markerRows.firstOrNull()?.first
    val markerListState = rememberLazyListState()
    LaunchedEffect(timelineMarkerId, markerRows.map { it.first }) {
        val selectedRowIndex = markerRows.indexOfFirst { it.first == timelineMarkerId }
        if (selectedRowIndex >= 0) markerListState.animateScrollToItem(selectedRowIndex)
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("MARKERS", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
        Spacer(Modifier.weight(1f))
        Text("${markerRows.size} · tap to select", color = Muted, fontSize = 10.sp)
    }
    val listModifier = if (flat) {
        Modifier
            .fillMaxWidth()
            .heightIn(max = 220.dp)
            .semantics { contentDescription = "Score marker list" }
    } else {
        Modifier
            .fillMaxWidth()
            .heightIn(max = 220.dp)
            .border(1.dp, Rail, RoundedCornerShape(4.dp))
            .background(Paper, RoundedCornerShape(4.dp))
            .padding(4.dp)
            .semantics { contentDescription = "Score marker list" }
    }
    LazyColumn(
        listModifier,
        state = markerListState,
        verticalArrangement = Arrangement.spacedBy(if (flat) 0.dp else 4.dp),
    ) {
        if (markerRows.isEmpty()) {
            item {
                Text("No score markers have been added.", Modifier.padding(10.dp), color = Muted, fontSize = 11.sp)
            }
        }
        items(markerRows, key = { it.first }) { (id, timestamp, label) ->
            val change = changes[id]
            val selectedRow = id == timelineMarkerId
            val needsReview = id in reviewMarkerIds
            val rowModifier = if (flat) {
                Modifier
                    .fillMaxWidth()
                    .background(
                        when {
                            selectedRow -> Acid.copy(alpha = .35f)
                            needsReview -> Color(0xFFFFF7E6)
                            else -> Color.Transparent
                        },
                    )
                    .semantics {
                        contentDescription = if (needsReview) "Score marker needs review" else "Score marker"
                    }
            } else {
                Modifier
                    .fillMaxWidth()
                    .border(
                        if (selectedRow) 2.dp else 1.dp,
                        when {
                            selectedRow -> Orange
                            needsReview -> Warning
                            else -> Rail
                        },
                        RoundedCornerShape(3.dp),
                    )
                    .background(
                        if (needsReview) Color(0xFFFFF7E6) else Paper,
                        RoundedCornerShape(3.dp),
                    )
                    .semantics {
                        contentDescription = if (needsReview) "Score marker needs review" else "Score marker"
                    }
            }
            Column {
            Row(
                rowModifier,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                TextButton(
                    onClick = {
                        if (change != null) onBoard(ScoreRequest(change.kind, change)) else onSelect(id, timestamp)
                    },
                    modifier = Modifier.weight(1f),
                ) {
                    Column(Modifier.fillMaxWidth()) {
                        Text(
                            "${if (change != null) "◆" else if (tracking.serveMarkers.any { it.id == id }) "🏐" else "⇄"} ${preciseTime(timestamp)}",
                            color = Ink,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(label, color = Muted, fontSize = 10.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                }
                if (change == null) TextButton(
                    onClick = {
                        onTracking(
                            if (tracking.serveMarkers.any { it.id == id }) ScoreReducer.removeServe(tracking, id)
                            else ScoreReducer.removeSideSwitch(tracking, id),
                        )
                    },
                ) { Text("Remove", color = Danger, fontSize = 11.sp) }
            }
            if (flat) HorizontalDivider(color = Rail)
            }
        }
    }
}

@Composable
private fun SidebarContentContainer(
    flat: Boolean,
    containerColor: Color = Paper,
    content: @Composable () -> Unit,
) {
    if (flat) {
        Box(Modifier.fillMaxWidth()) { content() }
    } else {
        Surface(
            modifier = Modifier.fillMaxWidth().border(1.dp, Rail, RoundedCornerShape(4.dp)),
            color = containerColor,
            shape = RoundedCornerShape(4.dp),
        ) {
            Box(Modifier.fillMaxWidth().padding(horizontal = 10.dp)) {
                content()
            }
        }
    }
}

@Composable
private fun ScorePointTimeline(
    visibleScore: DerivedScore,
    tracking: ScoreChange,
    onPointClick: (DerivedScorePoint) -> Unit,
    flat: Boolean = false,
) {
    val awardedPoints = visibleScore.points.mapIndexedNotNull { index, point ->
        point.takeIf { it.status == ScorePointStatus.COUNTED && it.winnerTeamId != null }
            ?.let { index + 1 to it }
    }
    SidebarContentContainer(flat = flat) {
        Column(
            Modifier.padding(vertical = if (flat) 2.dp else 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("POINT TIMELINE", color = Orange, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.weight(1f))
                Text("${awardedPoints.size} awarded", color = Muted, fontSize = 10.sp)
            }
            if (awardedPoints.isEmpty()) {
                Text("No points awarded yet", color = Muted, fontSize = 11.sp)
            } else {
                Column(
                    Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(3.dp),
                ) {
                    ScoreTimelineLabelRow("RALLY", awardedPoints.map { it.first.toString() })
                    ScoreTimelinePointRow(
                        tracking.team1Name,
                        awardedPoints.map { it.second },
                        Color(tracking.style.teamColor(ScoreTeamId.TEAM_1)),
                        Color(tracking.style.teamText(ScoreTeamId.TEAM_1)),
                        scoreForPoint = { point ->
                            point.team1ScoreAfter.toString().takeIf { point.winnerTeamId == ScoreTeamId.TEAM_1 }
                        },
                        onPointClick = onPointClick,
                    )
                    ScoreTimelinePointRow(
                        tracking.team2Name,
                        awardedPoints.map { it.second },
                        Color(tracking.style.teamColor(ScoreTeamId.TEAM_2)),
                        Color(tracking.style.teamText(ScoreTeamId.TEAM_2)),
                        scoreForPoint = { point ->
                            point.team2ScoreAfter.toString().takeIf { point.winnerTeamId == ScoreTeamId.TEAM_2 }
                        },
                        onPointClick = onPointClick,
                    )
                }
            }
        }
    }
}

@Composable
private fun ScoreTimelineLabelRow(label: String, values: List<String>) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, Modifier.width(72.dp), color = Muted, fontSize = 9.sp, fontWeight = FontWeight.Bold)
        values.forEach { value ->
            Text(
                value,
                Modifier.width(32.dp),
                color = Muted,
                fontFamily = FontFamily.Monospace,
                fontSize = 9.sp,
                textAlign = TextAlign.Center,
            )
        }
    }
}

@Composable
private fun ScoreTimelinePointRow(
    label: String,
    points: List<DerivedScorePoint>,
    accent: Color,
    pointText: Color,
    scoreForPoint: (DerivedScorePoint) -> String?,
    onPointClick: (DerivedScorePoint) -> Unit,
) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(
            label,
            Modifier.width(72.dp),
            color = Ink,
            fontSize = 10.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        points.forEach { point ->
            val value = scoreForPoint(point)
            Box(Modifier.width(32.dp).height(28.dp), contentAlignment = Alignment.Center) {
                if (value == null) {
                    HorizontalDivider(Modifier.width(26.dp), color = Rail)
                } else {
                    Box(
                        Modifier
                            .size(24.dp)
                            .background(accent, RoundedCornerShape(50))
                            .semantics {
                                contentDescription = "Seek to point at ${preciseTime(point.timestampMs)}"
                            }
                            .clickable { onPointClick(point) },
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(value, color = pointText, fontFamily = FontFamily.Monospace, fontSize = 9.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun BoxWithConstraintsScope.VideoScoreControls(
    seed: EditorSeed,
    draft: EditorDraft,
    prepared: PreparedScoreOverlay,
    previewEnabled: Boolean,
    boardPreview: ScoreOverlaySnapshot?,
    playbackPositionMs: Long,
    overlayModifier: Modifier = Modifier,
    onBoard: () -> Unit,
) {
    // Use the fitted picture for both states so the menu never jumps into a letterbox bar.
    val (width, height) = scoreOverlayDisplaySize(seed.width, seed.height, seed.rotation)
    val aspect = width.toFloat() / height.coerceAtLeast(1)
    val frame = if (maxWidth > maxHeight * aspect) {
        Modifier.height(maxHeight).width(maxHeight * aspect)
    } else {
        Modifier.width(maxWidth).height(maxWidth / aspect)
    }.align(Alignment.Center).zIndex(1f)
    val enabled = draft.scoreTracking.enabled
    if (boardPreview != null || previewEnabled && enabled) {
        ScoreOverlayPreview(
            snapshot = boardPreview ?: ScoreOverlay.snapshot(prepared, playbackPositionMs),
            timeline = ScoreOverlay.pointTimelineSnapshot(prepared, playbackPositionMs),
            renderTimeline = boardPreview == null && draft.renderScoreTimeline,
            fadeScoreOverlay = boardPreview == null && draft.fadeScoreOverlay,
            modifier = frame.then(overlayModifier),
            onBoard = onBoard,
            showMenuLabel = !enabled,
        )
    } else {
        Box(frame) { BoardButton(onBoard, showLabel = !enabled) }
    }
}

@Composable
internal fun ScoreOverlayPreview(
    snapshot: ScoreOverlaySnapshot,
    timeline: ScorePointTimelineSnapshot,
    renderTimeline: Boolean,
    fadeScoreOverlay: Boolean,
    modifier: Modifier = Modifier,
    onBoard: (() -> Unit)? = null,
    showMenuLabel: Boolean = false,
    onTruncation: ((Boolean) -> Unit)? = null,
) {
    val density = LocalDensity.current
    val measurer = rememberTextMeasurer()
    BoxWithConstraints(modifier) {
        val videoWidthPx = with(density) { maxWidth.toPx().roundToInt() }
        val videoHeightPx = with(density) { maxHeight.toPx().roundToInt() }
        // Store screenshots intentionally hide the source footage. Give the
        // remaining score UI more visual weight so it survives Play resizing.
        val overlayLayoutHeightPx = if (BuildConfig.BLACK_VIDEO_PREVIEW) {
            videoHeightPx * 2
        } else videoHeightPx
        // Measure with the same typeface and tracking in both workspaces. Material
        // text defaults vary between themes, especially at small overlay sizes.
        fun cellStyle(sizePx: Float): TextStyle {
            val size = with(density) { sizePx.toSp() }
            return TextStyle(fontSize = size, lineHeight = size, letterSpacing = 0.sp, fontWeight = FontWeight.Bold)
        }
        val layout = ScoreOverlay.layout(videoWidthPx, overlayLayoutHeightPx, snapshot) { text, fontSize ->
            val style = cellStyle(fontSize.toFloat())
            val ball = " 🏐"
            fun width(value: String) = measurer.measure(value, style = style, maxLines = 1).size.width
            // Serving team and ball are separate Text nodes, each rounded to pixels.
            if (text.endsWith(ball)) (width(text.removeSuffix(ball)) + width(ball)).toFloat()
            else width(text).toFloat()
        }
        fun pxDp(value: Int) = with(density) { value.toDp() }
        val rowShape = RoundedCornerShape(bottomEnd = pxDp(layout.radius))
        Box(
            Modifier
                .semantics(mergeDescendants = true) {
                    contentDescription = listOf(snapshot.team1Name, snapshot.team2Name).mapIndexed { i, team ->
                        val points = if (i == 0) snapshot.team1Score else snapshot.team2Score
                        val wins = snapshot.sets?.let { ", ${it[i]} sets" }.orEmpty()
                        val serving = if (snapshot.servingTeamId == (if (i == 0) ScoreTeamId.TEAM_1 else ScoreTeamId.TEAM_2)) ", serving" else ""
                        "$team$wins, $points points$serving"
                    }.joinToString(". ")
                }
                .alpha(if (fadeScoreOverlay) timeline.opacity else 1f)
                .width(pxDp(layout.width))
                .height(pxDp(layout.height))
                .clip(rowShape)
                .border(pxDp(layout.borderWidth), Color(ScoreOverlay.BORDER_COLOR), rowShape),
        ) {
            Column {
                repeat(snapshot.style.rows) { row ->
                    Row(Modifier.height(pxDp(layout.height / snapshot.style.rows))) {
                        @Composable
                        fun Cell(text: String, width: Int, color: Int, serving: Boolean = false) {
                            val style = cellStyle(layout.fontSize * (if (color == 4) .82f else 1f))
                            Row(
                                Modifier.width(pxDp(width)).fillMaxHeight().background(Color(snapshot.style.color(color)))
                                    .padding(horizontal = if (color < 4) pxDp(layout.horizontalPadding) else 0.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.Center,
                            ) {
                                Text(text, Modifier.weight(1f, fill = false), color = Color(snapshot.style.color(color + 1)),
                                    style = style, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                if (serving) Text(" 🏐", style = style, maxLines = 1)
                            }
                        }
                        for (i in 0..1) {
                            if (snapshot.style.rows == 2 && row != i) continue
                            val team = if (i == 0) ScoreTeamId.TEAM_1 else ScoreTeamId.TEAM_2
                            Cell(if (i == 0) snapshot.team1Name else snapshot.team2Name,
                                if (i == 0) layout.team1Width else layout.team2Width, i * 2, snapshot.servingTeamId == team)
                            snapshot.sets?.let { Cell(it[i].toString(), layout.setWidth, 4) }
                            Cell(if (i == 0) snapshot.team1ScoreLabel else snapshot.team2ScoreLabel, layout.scoreWidth, 6)
                        }
                    }
                }
            }
        }
        if (onTruncation != null) {
            LaunchedEffect(layout.truncated) { onTruncation(layout.truncated) }
        }
        val visibleTimelinePoints = ScoreOverlay.visiblePointTimelineEntries(
            videoWidthPx,
            layout,
            timeline.points,
        )
        val showHistory = renderTimeline && visibleTimelinePoints.isNotEmpty() && timeline.opacity > 0f
        if (onBoard != null) {
            BoardButton(onBoard, showMenuLabel, Modifier.zIndex(1f), pxDp(layout.width), pxDp(layout.height),
                hasHistory = showHistory)
        }
        if (showHistory) {
            val pointLayout = ScoreOverlay.pointTimelineLayout(
                videoWidthPx,
                overlayLayoutHeightPx,
                layout,
                visibleTimelinePoints.size,
            )
            val pointTextStyle = androidx.compose.ui.text.TextStyle(
                fontSize = with(density) { pointLayout.fontSize.toSp() },
                fontWeight = FontWeight.Black,
            )
            val pointTexts = visibleTimelinePoints.map { point ->
                val ink = Color(snapshot.style.teamText(point.winnerTeamId)).copy(alpha = timeline.opacity)
                measurer.measure(point.teamPointNumber.toString(), style = pointTextStyle.copy(color = ink))
            }
            Canvas(Modifier.fillMaxSize()) {
                listOf(
                    Triple(ScoreTeamId.TEAM_1, pointLayout.team1CenterY, Color(snapshot.style.teamColor(ScoreTeamId.TEAM_1))),
                    Triple(ScoreTeamId.TEAM_2, pointLayout.team2CenterY, Color(snapshot.style.teamColor(ScoreTeamId.TEAM_2))),
                ).forEach { (teamId, y, color) ->
                    val lastPointIndex = visibleTimelinePoints.indexOfLast { it.winnerTeamId == teamId }
                    if (lastPointIndex < 0) return@forEach
                    val lastX = pointLayout.startX + pointLayout.columnSpacing * (lastPointIndex + .5f)
                    drawLine(
                        color.copy(alpha = timeline.opacity),
                        Offset(pointLayout.startX, y),
                        Offset(lastX, y),
                        pointLayout.lineWidth,
                    )
                }
                visibleTimelinePoints.forEachIndexed { index, point ->
                    val x = pointLayout.startX + pointLayout.columnSpacing * (index + .5f)
                    val y = if (point.winnerTeamId == ScoreTeamId.TEAM_1) {
                        pointLayout.team1CenterY
                    } else pointLayout.team2CenterY
                    val fill = Color(snapshot.style.teamColor(point.winnerTeamId))
                    drawCircle(
                        fill.copy(alpha = timeline.opacity),
                        pointLayout.circleRadius,
                        Offset(x, y),
                    )
                    drawCircle(
                        Color(ScoreOverlay.BORDER_COLOR).copy(alpha = timeline.opacity),
                        pointLayout.circleRadius,
                        Offset(x, y),
                        style = Stroke(pointLayout.lineWidth),
                    )
                    val text = pointTexts[index]
                    drawText(
                        text,
                        topLeft = Offset(
                            x - text.size.width / 2f,
                            y - text.size.height / 2f,
                        ),
                    )
                }
            }
        }
    }
}

@Composable
private fun SectionCard(
    label: String,
    subtitle: String?,
    modifier: Modifier = Modifier,
    compact: Boolean = false,
    headerActions: (@Composable RowScope.() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    Card(
        modifier = modifier.border(1.dp, Rail, RoundedCornerShape(10.dp)),
        shape = RoundedCornerShape(10.dp),
        colors = CardDefaults.cardColors(containerColor = Paper),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp),
    ) {
        Column(
            Modifier.fillMaxWidth().padding(if (compact) 10.dp else 14.dp),
            verticalArrangement = Arrangement.spacedBy(if (compact) 4.dp else 10.dp),
        ) {
            if (compact) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        label,
                        color = Orange,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Black,
                        letterSpacing = .7.sp,
                    )
                    Spacer(Modifier.weight(1f))
                    if (!subtitle.isNullOrBlank()) {
                        Text(
                            subtitle,
                            color = Muted,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            textAlign = TextAlign.End,
                        )
                        Spacer(Modifier.width(8.dp))
                    }
                    headerActions?.invoke(this)
                }
            } else {
                Text(label, color = Orange, fontSize = 12.sp, fontWeight = FontWeight.Black, letterSpacing = 1.sp)
                if (!subtitle.isNullOrBlank()) Text(subtitle, fontWeight = FontWeight.SemiBold)
                headerActions?.let { actions ->
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) { actions() }
                }
            }
            content()
        }
    }
}

@Composable
internal fun PlayerControls(
    playing: Boolean,
    positionMs: Long,
    durationMs: Long,
    playbackRate: Double,
    desktop: Boolean = false,
    onToggle: () -> Unit,
    onRate: (Double) -> Unit,
    modifier: Modifier = Modifier,
) {
    var rateExpanded by remember { mutableStateOf(false) }
    if (desktop) {
        Row(
            modifier = modifier.fillMaxWidth().heightIn(min = 36.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                preciseTime(positionMs),
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold,
            )
            Text(
                " / ${preciseTime(durationMs)}",
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                color = Muted,
            )
            Spacer(Modifier.weight(1f))
            Box(Modifier.width(104.dp)) {
                OutlinedButton(
                    onClick = { rateExpanded = true },
                    modifier = Modifier.fillMaxWidth().height(34.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                ) { Text("Speed · ${PortableReviewPreferences.playbackRateLabel(playbackRate)}", fontSize = 10.sp, maxLines = 1) }
                DropdownMenu(
                    expanded = rateExpanded,
                    onDismissRequest = { rateExpanded = false },
                ) {
                    PortableReviewPreferences.playbackRates(playbackRate).forEach { rate ->
                        DropdownMenuItem(
                            text = { Text("${PortableReviewPreferences.playbackRateLabel(rate)}") },
                            onClick = {
                                rateExpanded = false
                                onRate(rate)
                            },
                        )
                    }
                }
            }
            Button(
                onClick = onToggle,
                modifier = Modifier.width(84.dp).height(34.dp),
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
            ) {
                Text(if (playing) "Pause" else "Play", fontSize = 10.sp, fontWeight = FontWeight.Bold)
            }
        }
    } else {
        Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(preciseTime(positionMs), fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold)
                Text(" / ${preciseTime(durationMs)}", fontFamily = FontFamily.Monospace, color = Muted)
            }
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(Modifier.weight(1f)) {
                    OutlinedButton(
                        onClick = { rateExpanded = true },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
                    ) { Text("Speed · ${PortableReviewPreferences.playbackRateLabel(playbackRate)}") }
                    DropdownMenu(
                        expanded = rateExpanded,
                        onDismissRequest = { rateExpanded = false },
                    ) {
                        PortableReviewPreferences.playbackRates(playbackRate).forEach { rate ->
                            DropdownMenuItem(
                                text = { Text("${PortableReviewPreferences.playbackRateLabel(rate)}") },
                                onClick = {
                                    rateExpanded = false
                                    onRate(rate)
                                },
                            )
                        }
                    }
                }
                Button(
                    onClick = onToggle,
                    modifier = Modifier.weight(1f).heightIn(min = 48.dp),
                ) { Text(if (playing) "Pause" else "Play", fontWeight = FontWeight.Bold) }
            }
        }
    }
}

@Composable
private fun ReviewQueueControls(
    cleanupCount: Int,
    clipCount: Int,
    serveCount: Int,
    scoreTrackingEnabled: Boolean,
    onReviewCleanup: () -> Unit,
    onReviewClips: () -> Unit,
    onReviewServes: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        ReviewQueueButton("Review cleanup", cleanupCount, onReviewCleanup, Modifier.weight(1f))
        ReviewQueueButton("Review clips", clipCount, onReviewClips, Modifier.weight(1f))
        ReviewQueueButton(
            "Review serves",
            serveCount,
            onReviewServes,
            Modifier.weight(1f),
            enabled = scoreTrackingEnabled,
        )
    }
}

@Composable
private fun ReviewQueueButton(
    label: String,
    count: Int,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    Button(
        onClick = onClick,
        enabled = enabled && count > 0,
        modifier = modifier.heightIn(min = 44.dp),
        shape = RoundedCornerShape(8.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Acid,
            contentColor = Ink,
            disabledContainerColor = SoftPanel,
            disabledContentColor = Muted,
        ),
    ) {
        Text("$label · $count", fontSize = 10.sp, maxLines = 1)
    }
}

@Composable
private fun PaddingControl(label: String, valueMs: Long, onChange: (Long) -> Unit) {
    Column {
        Row {
            Text(label, Modifier.weight(1f), fontSize = 13.sp)
            Text(String.format(Locale.US, "%.1fs", valueMs / 1_000.0), fontFamily = FontFamily.Monospace)
        }
        Slider(
            value = valueMs / 1_000f,
            onValueChange = { value -> onChange((value * 2).roundToLong() * 500) },
            valueRange = 0f..10f,
            steps = 19,
        )
    }
}

@Composable
private fun TimelineLegend() {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState())
            .padding(top = 4.dp, bottom = 2.dp),
        horizontalArrangement = Arrangement.spacedBy(14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        TimelineLegendItem("Rally core") {
            TimelineLegendBlock(Green)
        }
        TimelineLegendItem("Padding") {
            TimelineLegendBlock(TimelineKeptPaddingColor)
        }
        TimelineLegendItem("Needs review") {
            TimelineLegendBlock(Orange)
        }
        TimelineLegendItem("Serve") {
            Text("🏐", fontSize = 13.sp, maxLines = 1)
        }
        TimelineLegendItem("Side switch") {
            Text("⇄", color = Ink, fontSize = 13.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold)
        }
        TimelineLegendItem("Excluded") {
            Canvas(Modifier.width(20.dp).height(10.dp)) {
                var x = -size.height
                while (x < size.width) {
                    drawLine(
                        color = SuppressionRed,
                        start = Offset(x, size.height),
                        end = Offset(x + size.height, 0f),
                        strokeWidth = 2.dp.toPx(),
                    )
                    x += 6.dp.toPx()
                }
            }
        }
        TimelineLegendItem("Joined gap") {
            Canvas(Modifier.width(20.dp).height(10.dp)) {
                val barWidth = 2.dp.toPx()
                val gap = 3.dp.toPx()
                var x = 1.dp.toPx()
                while (x < size.width) {
                    drawRoundRect(
                        color = TimelineJoinedGapColor,
                        topLeft = Offset(x, 0f),
                        size = Size(barWidth, size.height),
                        cornerRadius = CornerRadius(barWidth / 2f),
                    )
                    x += barWidth + gap
                }
            }
        }
    }
}

@Composable
private fun TimelineLegendItem(
    label: String,
    marker: @Composable () -> Unit,
) {
    Row(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        marker()
        Text(label, color = Muted, fontSize = 10.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
    }
}

@Composable
private fun TimelineLegendBlock(color: Color) {
    Box(
        Modifier
            .width(20.dp)
            .height(9.dp)
            .clip(RoundedCornerShape(3.dp))
            .background(color),
    )
}

internal fun TextMeasurer.measureServeIcon() =
    measure("🏐", style = TextStyle(fontSize = 9.sp), maxLines = 1)

internal fun DrawScope.drawServeIcon(text: TextLayoutResult, center: Offset, radius: Float, needsReview: Boolean) {
    drawCircle(if (needsReview) Color(0xFFFFD84D) else Color.White, radius, center)
    drawCircle(if (needsReview) Color(0xFF8A6500) else Ink, radius, center, style = Stroke(1.dp.toPx()))
    drawText(text, topLeft = Offset(center.x - text.size.width / 2f, center.y - text.size.height / 2f))
}

@Composable
internal fun WholeTimeline(
    windowStartMs: Long,
    windowEndMs: Long,
    cuts: List<EditableCut>,
    joinedGaps: List<JoinedGap>,
    ignored: List<IgnoredSourceInterval>,
    suggestions: List<AnalysisTypes.SuppressionSuggestion>,
    appliedSuggestionIds: Set<String>,
    userRemovedSuggestionIds: Set<String>,
    userRemovedCleanupCutIds: Set<String>,
    selectedSuggestionId: String?,
    selectedCutIds: Set<String>,
    effectiveIds: Set<String>,
    confidenceThreshold: Float,
    reviewedCutIds: Set<String>,
    playheadMs: Long,
    serveMarkers: List<ServeMarker>,
    sideSwitchMarkers: List<SideSwitchMarker>,
    selectedScoreMarkerId: String?,
    onMarkerSelect: (String, Long) -> Unit,
    scoreChanges: List<ScoreChange> = emptyList(),
    onEditChange: (ScoreChange) -> Unit = {},
    onSeek: (Long, String?, String?) -> Unit,
    heightScale: Float = 1f,
    onScrubbingChange: (Boolean) -> Unit = {},
) {
    val editScore by rememberUpdatedState(onEditChange)
    val scrub by rememberUpdatedState(onScrubbingChange)
    val resolvedHeightScale = heightScale.coerceIn(0.5f, 1f)
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val density = LocalDensity.current
        val markerTextMeasurer = rememberTextMeasurer()
        val serveMarkerText = markerTextMeasurer.measureServeIcon()
        val switchMarkerText = markerTextMeasurer.measure(
            "⇄",
            style = TextStyle(
                color = Ink,
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace,
            ),
            maxLines = 1,
        )
        val widthPx = with(density) { maxWidth.toPx() }.coerceAtLeast(1f)
        val windowSpanMs = (windowEndMs - windowStartMs).coerceAtLeast(1)
        fun timeAt(x: Float) = windowStartMs +
            ((x / widthPx).coerceIn(0f, 1f) * windowSpanMs).roundToLong()
        fun xAt(timeMs: Long) = (timeMs - windowStartMs).toFloat() / windowSpanMs * widthPx
        Canvas(
            Modifier
                .testTag("whole-timeline")
                .fillMaxWidth()
                .height(68.dp * resolvedHeightScale)
                .clip(RoundedCornerShape(9.dp))
                .background(TimelineTrackColor)
                .semantics {
                    progressBarRangeInfo = ProgressBarRangeInfo(
                        playheadMs.coerceIn(windowStartMs, windowEndMs).toFloat(),
                        windowStartMs.toFloat()..windowEndMs.toFloat())
                    setProgress { value ->
                        if (!value.isFinite()) false else {
                            val time = value.toLong().coerceIn(windowStartMs, windowEndMs)
                            onSeek(time, cuts.lastOrNull { time in it.keepStartMs..it.keepEndMs }?.id,
                                suggestions.lastOrNull { time >= it.startMs() && time <= it.endMs() }?.fragmentId())
                            true
                        }
                    }
                    contentDescription = if (suggestions.isEmpty()) "Game timeline"
                    else "Game timeline with ${suggestions.size} cleanup suggestions: " +
                        suggestions.joinToString { suggestion ->
                            "${preciseTime(suggestion.startMs())} to ${preciseTime(suggestion.endMs())}, " +
                                when (suggestion.fragmentId()) {
                                    in userRemovedSuggestionIds -> "removed by you"
                                    in appliedSuggestionIds -> "left out"
                                    else -> "included"
                                }
                        }
                }
                .pointerInput(windowStartMs, windowEndMs, cuts, suggestions, serveMarkers, sideSwitchMarkers, scoreChanges) {
                    detectTapGestures { offset ->
                        val time = timeAt(offset.x)
                        val markerHitRadius = with(density) { 14.dp.toPx() }
                        val markerIconHeight = with(density) { (20.dp * resolvedHeightScale).toPx() }
                        if (offset.y >= size.height - markerIconHeight) {
                            val change = scoreChanges.filter { it.timestampMs in windowStartMs..windowEndMs }
                                .minByOrNull { kotlin.math.abs(xAt(it.timestampMs) - offset.x) }
                            if (change != null && kotlin.math.abs(xAt(change.timestampMs) - offset.x) <= markerHitRadius) {
                                editScore(change)
                                return@detectTapGestures
                            }
                        }
                        val marker = if (offset.y <= markerIconHeight) {
                            buildList<Pair<String, Long>> {
                                serveMarkers.forEach { add(it.id to it.timestampMs) }
                                sideSwitchMarkers.forEach { add(it.id to it.timestampMs) }
                            }.filter { it.second in windowStartMs..windowEndMs }
                                .minByOrNull { kotlin.math.abs(xAt(it.second) - offset.x) }
                                ?.takeIf { kotlin.math.abs(xAt(it.second) - offset.x) <= markerHitRadius }
                        } else null
                        if (marker != null) {
                            onMarkerSelect(marker.first, marker.second)
                            return@detectTapGestures
                        }
                        val suggestion = suggestions.lastOrNull {
                            time >= it.startMs() && time <= it.endMs()
                        }
                        val cut = cuts.lastOrNull { time in it.keepStartMs..it.keepEndMs }
                        onSeek(time, cut?.id, suggestion?.fragmentId())
                    }
                }
                .pointerInput(windowStartMs, windowEndMs) {
                    detectHorizontalDragGestures(
                        onDragStart = { scrub(true); onSeek(timeAt(it.x), null, null) },
                        onDragEnd = { scrub(false) },
                        onDragCancel = { scrub(false) },
                        onHorizontalDrag = { change, _ -> change.consume(); onSeek(timeAt(change.position.x), null, null) },
                    )
                },
        ) {
            val cutTop = (16.dp * resolvedHeightScale).toPx()
            val cutHeight = (36.dp * resolvedHeightScale).toPx()
            val suppressionTop = (8.dp * resolvedHeightScale).toPx()
            val suppressionHeight = (52.dp * resolvedHeightScale).toPx()
            ignored.forEach { interval ->
                val clippedStart = max(interval.startMs, windowStartMs)
                val clippedEnd = min(interval.endMs, windowEndMs)
                if (clippedEnd <= clippedStart) return@forEach
                val x = xAt(clippedStart)
                val width = max(1f, xAt(clippedEnd) - x)
                drawRect(Color(0xFF4B4A47).copy(alpha = .28f), Offset(x, 0f), Size(width, size.height))
                clipRect(x, 0f, x + width, size.height) {
                    var hatch = x - size.height
                    while (hatch < x + width) {
                        drawLine(Color(0xFF4B4A47).copy(alpha = .5f), Offset(hatch, size.height), Offset(hatch + size.height, 0f), 2f)
                        hatch += 10f
                    }
                }
            }
            cuts.forEach { cut ->
                val clippedStart = max(cut.keepStartMs, windowStartMs)
                val clippedEnd = min(cut.keepEndMs, windowEndMs)
                if (clippedEnd <= clippedStart) return@forEach
                val x = xAt(clippedStart)
                val width = max(2f, xAt(clippedEnd) - x)
                val low = cut.origin == CutOrigin.INFERRED &&
                    (cut.isModelDisagreement() || cut.confidence < confidenceThreshold)
                val needsReview = timelineNeedsReview(low, cut.id, reviewedCutIds)
                val color = when {
                    !cut.included || cut.id in userRemovedCleanupCutIds -> Muted.copy(alpha = .55f)
                    cut.id !in effectiveIds -> Danger.copy(alpha = .65f)
                    needsReview -> Warning
                    else -> TimelineKeptPaddingColor
                }
                drawRoundRect(color, Offset(x, cutTop), Size(width, cutHeight), CornerRadius(6f))
                val clippedCoreStart = max(cut.coreStartMs, windowStartMs)
                val clippedCoreEnd = min(cut.coreEndMs, windowEndMs)
                if (clippedCoreEnd > clippedCoreStart) {
                    val coreX = xAt(clippedCoreStart)
                    val coreWidth = max(1f, xAt(clippedCoreEnd) - coreX)
                    drawRoundRect(
                        when {
                            !cut.included || cut.id in userRemovedCleanupCutIds -> Muted
                            needsReview -> Orange
                            else -> Green
                        },
                        Offset(coreX, cutTop),
                        Size(coreWidth, cutHeight),
                        CornerRadius(4f),
                    )
                }
            }
            // Joined gaps are retained output, so keep their connector above the
            // individual clip blocks just like the production web timeline.
            joinedGaps.forEach { gap ->
                val clippedStart = max(gap.startMs, windowStartMs)
                val clippedEnd = min(gap.endMs, windowEndMs)
                if (clippedEnd <= clippedStart) return@forEach
                val x = xAt(clippedStart)
                val width = max(1f, xAt(clippedEnd) - x)
                drawRoundRect(
                    TimelineJoinedGapColor,
                    Offset(x, cutTop),
                    Size(width, cutHeight),
                    CornerRadius(4f),
                )
            }
            val selectedCuts = cuts.filter { it.id in selectedCutIds }
            if (selectedCuts.isNotEmpty()) {
                val clippedStart = max(selectedCuts.minOf { it.keepStartMs }, windowStartMs)
                val clippedEnd = min(selectedCuts.maxOf { it.keepEndMs }, windowEndMs)
                if (clippedEnd > clippedStart) {
                    val x = xAt(clippedStart)
                    drawRoundRect(
                        Orange,
                        Offset(x, cutTop - (3.dp * resolvedHeightScale).toPx()),
                        Size(
                            max(2f, xAt(clippedEnd) - x),
                            cutHeight + (6.dp * resolvedHeightScale).toPx(),
                        ),
                        CornerRadius(7f),
                        style = Stroke(2.dp.toPx()),
                    )
                }
            }
            suggestions.forEach { suggestion ->
                val clippedStart = max(suggestion.startMs(), windowStartMs)
                val clippedEnd = min(suggestion.endMs(), windowEndMs)
                if (clippedEnd <= clippedStart) return@forEach
                val x = xAt(clippedStart)
                val width = max(2f, xAt(clippedEnd) - x)
                val applied = suggestion.fragmentId() in appliedSuggestionIds
                val removedByUser = suggestion.fragmentId() in userRemovedSuggestionIds
                val suggestionColor = if (removedByUser) Muted else SuppressionRed
                if (applied) {
                    drawRect(
                        suggestionColor.copy(alpha = .62f),
                        Offset(x, suppressionTop),
                        Size(width, suppressionHeight),
                    )
                } else {
                    drawRect(
                        suggestionColor.copy(alpha = .2f),
                        Offset(x, suppressionTop),
                        Size(width, suppressionHeight),
                    )
                    drawRect(
                        suggestionColor,
                        Offset(x, suppressionTop),
                        Size(width, suppressionHeight),
                        style = Stroke(2.dp.toPx()),
                    )
                }
                clipRect(x, suppressionTop, x + width, suppressionTop + suppressionHeight) {
                    var hatch = x - suppressionHeight
                    while (hatch < x + width) {
                        drawLine(
                            suggestionColor.copy(alpha = if (applied) .95f else .55f),
                            Offset(hatch, suppressionTop + suppressionHeight),
                            Offset(hatch + suppressionHeight, suppressionTop),
                            2f,
                        )
                        hatch += 10f
                    }
                }
                if (suggestion.fragmentId() == selectedSuggestionId) {
                    drawRect(
                        Color.White,
                        Offset(x, suppressionTop + (2.dp * resolvedHeightScale).toPx()),
                        Size(width, suppressionHeight - (4.dp * resolvedHeightScale).toPx()),
                        style = Stroke(1.5.dp.toPx()),
                    )
                }
            }
            scoreChanges.filter { it.timestampMs in windowStartMs..windowEndMs }.forEach { change ->
                val x = xAt(change.timestampMs)
                val radius = (7.dp * resolvedHeightScale).toPx()
                val y = size.height - radius - 1.dp.toPx()
                drawLine(Ink, Offset(x, y), Offset(x, y - 2 * radius), 2.dp.toPx())
                val diamond = androidx.compose.ui.graphics.Path().apply {
                    moveTo(x - radius, y)
                    lineTo(x, y - radius)
                    lineTo(x + radius, y)
                    lineTo(x, y + radius)
                    close()
                }
                drawPath(diamond, Orange)
                drawPath(diamond, Ink, style = Stroke(1.dp.toPx()))
            }
            if (playheadMs in windowStartMs..windowEndMs) {
                val playheadX = xAt(playheadMs)
                drawLine(Orange, Offset(playheadX, 0f), Offset(playheadX, size.height), 4f, StrokeCap.Round)
            }
            val markerCenterY = (10.dp * resolvedHeightScale).toPx()
            val markerRadius = (8.dp * resolvedHeightScale).toPx()
            val markerStemWidth = 1.dp.toPx()
            val markerBorderWidth = 1.dp.toPx()
            serveMarkers.filter { it.timestampMs in windowStartMs..windowEndMs }.forEach { marker ->
                val x = xAt(marker.timestampMs)
                drawLine(
                    Ink,
                    Offset(x, markerCenterY + markerRadius),
                    Offset(x, size.height),
                    markerStemWidth,
                )
                drawServeIcon(serveMarkerText, Offset(x, markerCenterY), markerRadius, marker.side == ServingSide.REVIEW)
                if (marker.id == selectedScoreMarkerId) {
                    drawCircle(
                        Orange,
                        markerRadius + 2.dp.toPx(),
                        Offset(x, markerCenterY),
                        style = Stroke(2.dp.toPx()),
                    )
                }
            }
            sideSwitchMarkers.filter { it.timestampMs in windowStartMs..windowEndMs }.forEach { marker ->
                val x = xAt(marker.timestampMs)
                drawLine(
                    Ink,
                    Offset(x, markerCenterY + markerRadius),
                    Offset(x, size.height),
                    markerStemWidth,
                )
                val boxLeft = x - markerRadius
                val boxTop = markerCenterY - markerRadius
                drawRect(
                    Color(0xFFDFFF35),
                    Offset(boxLeft, boxTop),
                    Size(markerRadius * 2f, markerRadius * 2f),
                )
                drawRect(
                    Ink,
                    Offset(boxLeft, boxTop),
                    Size(markerRadius * 2f, markerRadius * 2f),
                    style = Stroke(markerBorderWidth),
                )
                drawText(
                    switchMarkerText,
                    topLeft = Offset(
                        x - switchMarkerText.size.width / 2f,
                        markerCenterY - switchMarkerText.size.height / 2f,
                    ),
                )
            }
        }
    }
}

@Composable
private fun ReviewNotice(
    title: String,
    text: String,
    warning: Boolean = false,
    removal: Boolean = false,
) {
    val borderColor = when {
        removal -> Color(0xFFD69B8D)
        warning -> Warning
        else -> Rail
    }
    val backgroundColor = when {
        removal -> Color(0xFFFFF1F2)
        warning -> Color(0xFFFFF7E6)
        else -> SoftPanel
    }
    Surface(
        color = backgroundColor,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier.fillMaxWidth().border(1.dp, borderColor, RoundedCornerShape(8.dp)),
    ) {
        Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Text(
                title,
                color = if (removal) SuppressionRed else Orange,
                fontSize = 10.sp,
                fontWeight = FontWeight.Black,
                letterSpacing = .7.sp,
            )
            Text(text, color = if (removal) Color(0xFF651019) else Muted, fontSize = 11.sp)
        }
    }
}

@Composable
private fun KeepRemoveToggle(
    keepSelected: Boolean,
    removeSelected: Boolean,
    automaticRemove: Boolean,
    onKeep: () -> Unit,
    onRemove: () -> Unit,
) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedButton(
            onClick = onKeep,
            modifier = Modifier.weight(1f).heightIn(min = 44.dp).testTag("editor-rally-keep"),
            border = BorderStroke(1.dp, if (keepSelected) Green else Rail),
            colors = ButtonDefaults.outlinedButtonColors(
                containerColor = if (keepSelected) Color(0xFFE6F4DF) else Color.White,
                contentColor = if (keepSelected) Green else Ink,
            ),
        ) { Text(if (keepSelected) "✓ Keep" else "Keep", fontWeight = FontWeight.Bold) }
        OutlinedButton(
            onClick = onRemove,
            modifier = Modifier.weight(1f).heightIn(min = 44.dp).testTag("editor-rally-remove"),
            border = BorderStroke(1.dp, if (removeSelected) SuppressionRed else Rail),
            colors = ButtonDefaults.outlinedButtonColors(
                containerColor = when {
                    !removeSelected -> Color.White
                    automaticRemove -> Color(0xFFFFE5E7)
                    else -> Color(0xFFBD1826)
                },
                contentColor = if (removeSelected && !automaticRemove) Color.White else SuppressionRed,
            ),
        ) {
            Text(
                when {
                    removeSelected && automaticRemove -> "Remove · auto"
                    removeSelected -> "✓ Remove"
                    else -> "Remove"
                },
                fontWeight = FontWeight.Bold,
            )
        }
    }
}

@Composable
private fun FocusTimeline(
    cut: EditableCut,
    window: DetailWindow,
    playheadMs: Long,
    effective: Boolean,
    lowConfidence: Boolean,
    suggestions: List<AnalysisTypes.SuppressionSuggestion>,
    appliedSuggestionIds: Set<String>,
    userRemovedSuggestionIds: Set<String>,
    userRemoved: Boolean,
    handlesEnabled: Boolean,
    halfHeightCoreHandles: Boolean = false,
    onSeek: (Long) -> Unit,
    onSuggestionSelect: (String) -> Unit,
    onStartChange: (Long) -> Unit,
    onEndChange: (Long) -> Unit,
    onCoreStartChange: (Long) -> Unit,
    onCoreEndChange: (Long) -> Unit,
) {
    BoxWithConstraints(Modifier.fillMaxWidth().height(44.dp)) {
        val density = LocalDensity.current
        val widthPx = with(density) { maxWidth.toPx() }.coerceAtLeast(1f)
        val span = (window.endMs - window.startMs).coerceAtLeast(1)
        fun xAt(time: Long) = (time - window.startMs).toFloat() / span * widthPx
        fun timeAt(x: Float) = window.startMs + ((x / widthPx).coerceIn(0f, 1f) * span).roundToLong()
        Canvas(
            Modifier
                .fillMaxSize()
                .clip(RoundedCornerShape(10.dp))
                .background(TimelineTrackColor)
                .semantics {
                    contentDescription = "Focused timeline. " + suggestions.joinToString {
                        "Cleanup suggestion ${preciseTime(it.startMs())} to ${preciseTime(it.endMs())}, " +
                            when (it.fragmentId()) {
                                in userRemovedSuggestionIds -> "removed by you"
                                in appliedSuggestionIds -> "left out"
                                else -> "included"
                            }
                    }
                }
                .pointerInput(window, suggestions) {
                    detectTapGestures { offset ->
                        val time = timeAt(offset.x)
                        suggestions.lastOrNull {
                            time >= it.startMs() && time <= it.endMs()
                        }?.let { onSuggestionSelect(it.fragmentId()) } ?: onSeek(time)
                    }
                }
                .pointerInput(window) {
                    detectHorizontalDragGestures(
                        onDragStart = { onSeek(timeAt(it.x)) },
                        onHorizontalDrag = { change, _ -> change.consume(); onSeek(timeAt(change.position.x)) },
                    )
                },
        ) {
            val keptColor = when {
                !cut.included || userRemoved -> Muted.copy(alpha = .6f)
                !effective -> Danger.copy(alpha = .6f)
                lowConfidence -> Warning.copy(alpha = .8f)
                else -> TimelineKeptPaddingColor
            }
            drawRoundRect(
                keptColor,
                Offset(xAt(cut.keepStartMs), 18f),
                Size(max(2f, xAt(cut.keepEndMs) - xAt(cut.keepStartMs)), size.height - 36f),
                CornerRadius(8f),
            )
            drawRoundRect(
                when {
                    !cut.included || userRemoved -> Muted
                    lowConfidence -> Orange
                    else -> Green
                },
                Offset(xAt(cut.coreStartMs), 33f),
                Size(max(2f, xAt(cut.coreEndMs) - xAt(cut.coreStartMs)), size.height - 66f),
                CornerRadius(5f),
            )
            suggestions.forEach { suggestion ->
                val clippedStart = max(suggestion.startMs(), window.startMs)
                val clippedEnd = min(suggestion.endMs(), window.endMs)
                if (clippedEnd <= clippedStart) return@forEach
                val x = xAt(clippedStart)
                val width = max(2f, xAt(clippedEnd) - x)
                val applied = suggestion.fragmentId() in appliedSuggestionIds
                val removedByUser = suggestion.fragmentId() in userRemovedSuggestionIds
                val suggestionColor = if (removedByUser) Muted else SuppressionRed
                drawRect(
                    suggestionColor.copy(alpha = if (applied) .62f else .18f),
                    Offset(x, 0f), Size(width, size.height),
                )
                drawRect(
                    suggestionColor, Offset(x, 1f), Size(width, size.height - 2f),
                    style = Stroke(if (applied) 1f else 3f),
                )
                clipRect(x, 0f, x + width, size.height) {
                    var hatch = x - size.height
                    while (hatch < x + width) {
                        drawLine(suggestionColor.copy(alpha = .75f), Offset(hatch, size.height), Offset(hatch + size.height, 0f), 2f)
                        hatch += 10f
                    }
                }
            }
            val playheadX = xAt(playheadMs).coerceIn(0f, size.width)
            drawLine(Orange, Offset(playheadX, 0f), Offset(playheadX, size.height), 4f)
        }
        if (handlesEnabled) {
        val handleWidth = 20.dp
        val handlePx = with(density) { handleWidth.toPx() }
        val deltaToMs = { delta: Float -> (delta / widthPx * span).roundToLong() }
        Box(
            Modifier
                .offset { IntOffset((xAt(cut.keepStartMs) - handlePx / 2).roundToInt(), 0) }
                .width(handleWidth)
                .fillMaxHeight()
                .semantics { contentDescription = "Adjust kept start at ${preciseTime(cut.keepStartMs)}" }
                .draggable(
                    orientation = Orientation.Horizontal,
                    state = rememberDraggableState { delta -> onStartChange(cut.keepStartMs + deltaToMs(delta)) },
                )
                .border(3.dp, Orange, RoundedCornerShape(8.dp)),
        )
        Box(
            Modifier
                .offset { IntOffset((xAt(cut.keepEndMs) - handlePx / 2).roundToInt(), 0) }
                .width(handleWidth)
                .fillMaxHeight()
                .semantics { contentDescription = "Adjust kept end at ${preciseTime(cut.keepEndMs)}" }
                .draggable(
                    orientation = Orientation.Horizontal,
                    state = rememberDraggableState { delta -> onEndChange(cut.keepEndMs + deltaToMs(delta)) },
                )
                .border(3.dp, Orange, RoundedCornerShape(8.dp)),
        )
        val coreHandleWidth = if (halfHeightCoreHandles) 44.dp else 12.dp
        val coreHandlePx = with(density) { coreHandleWidth.toPx() }
        Box(
            Modifier
                .align(Alignment.BottomStart)
                .offset { IntOffset((xAt(cut.coreStartMs) - coreHandlePx / 2).roundToInt(), 0) }
                .width(coreHandleWidth)
                .height(if (halfHeightCoreHandles) 44.dp else 27.dp)
                .semantics { contentDescription = "Adjust rally start at ${preciseTime(cut.coreStartMs)}" }
                .draggable(
                    orientation = Orientation.Horizontal,
                    state = rememberDraggableState { delta ->
                        onCoreStartChange(cut.coreStartMs + deltaToMs(delta))
                    },
                )
                .then(if (halfHeightCoreHandles) Modifier else Modifier
                    .background(Color.White.copy(alpha = .75f), RoundedCornerShape(6.dp))
                    .border(3.dp, Green, RoundedCornerShape(6.dp))),
            contentAlignment = Alignment.BottomCenter,
        ) {
            if (halfHeightCoreHandles) Box(Modifier.padding(bottom = 2.dp).width(10.dp).height(20.dp)
                .background(Green, RoundedCornerShape(4.dp)).border(2.dp, Color.White, RoundedCornerShape(4.dp)))
        }
        Box(
            Modifier
                .align(Alignment.BottomStart)
                .offset { IntOffset((xAt(cut.coreEndMs) - coreHandlePx / 2).roundToInt(), 0) }
                .width(coreHandleWidth)
                .height(if (halfHeightCoreHandles) 44.dp else 27.dp)
                .semantics { contentDescription = "Adjust rally end at ${preciseTime(cut.coreEndMs)}" }
                .draggable(
                    orientation = Orientation.Horizontal,
                    state = rememberDraggableState { delta ->
                        onCoreEndChange(cut.coreEndMs + deltaToMs(delta))
                    },
                )
                .then(if (halfHeightCoreHandles) Modifier else Modifier
                    .background(Color.White.copy(alpha = .75f), RoundedCornerShape(6.dp))
                    .border(3.dp, Green, RoundedCornerShape(6.dp))),
            contentAlignment = Alignment.BottomCenter,
        ) {
            if (halfHeightCoreHandles) Box(Modifier.padding(bottom = 2.dp).width(10.dp).height(20.dp)
                .background(Green, RoundedCornerShape(4.dp)).border(2.dp, Color.White, RoundedCornerShape(4.dp)))
        }
        }
    }
}

@Composable
private fun TimelineLabels(start: Long, middle: Long, end: Long) {
    Row(Modifier.fillMaxWidth()) {
        Text(compactTime(start), fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = Muted)
        Spacer(Modifier.weight(1f))
        Text(compactTime(middle), fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = Muted)
        Spacer(Modifier.weight(1f))
        Text(compactTime(end), fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = Muted)
    }
}

@Composable
private fun MarkingTools(
    draft: EditorDraft,
    playbackPositionMs: Long,
    minimumMs: Long,
    maximumMs: Long,
    flat: Boolean = false,
    onDraft: ((EditorDraft) -> EditorDraft) -> Unit,
    onManualCompleted: (EditableCut) -> Unit,
    onMessage: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val toolsContent: @Composable ColumnScope.() -> Unit = {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(
                    onClick = {
                        val startMark = draft.pendingManualStartMs
                        if (startMark == null) {
                            onDraft { it.copy(pendingManualStartMs = playbackPositionMs, pendingIgnoreStartMs = null) }
                            onMessage("Missed rally starts at ${preciseTime(playbackPositionMs)}")
                        } else {
                            val start = min(startMark, playbackPositionMs)
                            val end = max(startMark, playbackPositionMs)
                            if (end - start < MIN_MARK_MS) onMessage("A rally must be at least 0.1 seconds")
                            else {
                                val cut = EditorMath.newManualCut(draft, start, end, minimumMs, maximumMs)
                                onDraft { it.copy(pendingManualStartMs = null, cuts = it.cuts + cut) }
                                onManualCompleted(cut)
                            }
                        }
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(if (draft.pendingManualStartMs == null) "Add rally start" else "Add rally end", fontSize = 11.sp)
                }
                if (draft.pendingManualStartMs != null) {
                    Text("Started ${preciseTime(draft.pendingManualStartMs)}", color = Muted, fontSize = 10.sp)
                    TextButton(onClick = { onDraft { it.copy(pendingManualStartMs = null) } }) { Text("Cancel") }
                }
            }
            Box(Modifier.width(1.dp).heightIn(min = 48.dp).background(Rail))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(
                    onClick = {
                        val startMark = draft.pendingIgnoreStartMs
                        if (startMark == null) {
                            onDraft { it.copy(pendingIgnoreStartMs = playbackPositionMs, pendingManualStartMs = null) }
                            onMessage("Left-out section starts at ${preciseTime(playbackPositionMs)}")
                        } else {
                            val start = min(startMark, playbackPositionMs)
                            val end = max(startMark, playbackPositionMs)
                            if (end - start < MIN_MARK_MS) onMessage("A section must be at least 0.1 seconds")
                            else {
                                val ignored = IgnoredSourceInterval(
                                    EditorMath.nextId("I", draft.ignoredIntervals.map { it.id }),
                                    start, end, "manually-excluded",
                                )
                                onDraft { it.copy(pendingIgnoreStartMs = null, ignoredIntervals = it.ignoredIntervals + ignored) }
                                onMessage("Left out ${preciseTime(start)} to ${preciseTime(end)}")
                            }
                        }
                    },
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(containerColor = Orange, contentColor = Color.White),
                ) {
                    Text(if (draft.pendingIgnoreStartMs == null) "Leave out start" else "Leave out end", fontSize = 11.sp)
                }
                if (draft.pendingIgnoreStartMs != null) {
                    Text("Started ${preciseTime(draft.pendingIgnoreStartMs)}", color = Muted, fontSize = 10.sp)
                    TextButton(onClick = { onDraft { it.copy(pendingIgnoreStartMs = null) } }) { Text("Cancel") }
                }
            }
        }
    }
    if (flat) {
        DesktopSidebarSection(
            title = "FIX MISSED OR EXTRA FOOTAGE",
            modifier = modifier,
            content = toolsContent,
        )
    } else {
        SectionCard(
            label = "FIX MISSED OR EXTRA FOOTAGE",
            subtitle = null,
            modifier = modifier,
            content = toolsContent,
        )
    }
}

@Composable
private fun SmallButton(label: String, enabled: Boolean = true, onClick: () -> Unit) {
    OutlinedButton(enabled = enabled, onClick = onClick, contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 10.dp, vertical = 5.dp)) {
        Text(label, fontSize = 12.sp)
    }
}

private fun exportFilename(sourceName: String): String {
    val base = sourceName.substringBeforeLast('.').replace(Regex("[^A-Za-z0-9._-]+"), "-").trim('-')
    return "${base.ifBlank { "volleysplice" }}-cut.mp4"
}

private fun createModelFeedback(
    context: Context,
    project: NativeProject,
    draft: EditorDraft,
    intervals: List<FinalCutInterval>,
): String {
    val analysis = ModelFeedbackExporter.loadAnalysis(context, project)
    val source = project.source
    val portable = if (source.recordings.isEmpty() && RecordingTimeline.isPlaylist(source.uri)) {
        source.copy(recordings = RecordingTimeline.identities(context, Uri.parse(source.uri)))
    } else source
    val fingerprint = if (portable.recordings.isNotEmpty()) null else
        ModelFeedbackExporter.sourceFingerprint(context, project) ?: source.sampledFingerprint
    return ModelFeedbackExporter.createBundle(
        project.copy(source = portable),
        draft,
        intervals,
        analysis,
        fingerprint,
    ).toString() + "\n"
}

private fun sourceDisplayName(context: Context, uri: Uri): String {
    runCatching {
        context.contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME),
            null,
            null,
            null,
        )?.use { cursor ->
            val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (index >= 0 && cursor.moveToFirst()) return cursor.getString(index)
        }
    }
    return uri.lastPathSegment ?: "selected-video"
}

private fun secondsLabel(seconds: Double): String =
    if (!seconds.isFinite() || seconds < 0) "calculating…"
    else compactTime((seconds * 1_000).roundToLong())
