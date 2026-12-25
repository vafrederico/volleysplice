package com.volleycut.nativeanalysis

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.interaction.DragInteraction
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.mapSaver
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.input.key.*
import androidx.compose.ui.input.pointer.*
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.*
import androidx.compose.ui.state.ToggleableState
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.unit.TextUnit
import kotlinx.coroutines.flow.collectLatest
import kotlin.math.abs

internal val CourtsideGround = Color(0xFFEEF3F4)
private val CourtsideInk = Color(0xFF131416)
private val CourtsideMuted = Color(0xFF5D5F60)
private val CourtsideAccent = Color(0xFF1B6C80)
private val CourtsideControl = Color(0xFFCDCED1)
private val CourtsideRaised = Color(0xFFF4F6F8)
private val CourtsideFont = FontFamily(
    Font(R.font.courtside_sans_400, FontWeight.Normal),
    Font(R.font.courtside_sans_500, FontWeight.Medium),
    Font(R.font.courtside_sans_600, FontWeight.SemiBold),
)

@Composable
internal fun CourtsideTheme(content: @Composable () -> Unit) {
    val t = MaterialTheme.typography
    MaterialTheme(
        colorScheme = MaterialTheme.colorScheme.copy(
            primary = CourtsideInk, onPrimary = Color.White,
            surface = CourtsideGround, onSurface = CourtsideInk,
            surfaceContainerHighest = CourtsideRaised,
            secondaryContainer = CourtsideRaised, onSecondaryContainer = CourtsideInk,
            outline = CourtsideControl, outlineVariant = Color(0xFFE8EAEC),
        ),
        typography = t.copy(
            bodyLarge = t.bodyLarge.copy(fontFamily = CourtsideFont),
            bodyMedium = t.bodyMedium.copy(fontFamily = CourtsideFont),
            bodySmall = t.bodySmall.copy(fontFamily = CourtsideFont),
            titleLarge = t.titleLarge.copy(fontFamily = CourtsideFont),
            titleMedium = t.titleMedium.copy(fontFamily = CourtsideFont),
            titleSmall = t.titleSmall.copy(fontFamily = CourtsideFont),
            labelLarge = t.labelLarge.copy(fontFamily = CourtsideFont),
            labelMedium = t.labelMedium.copy(fontFamily = CourtsideFont),
            labelSmall = t.labelSmall.copy(fontFamily = CourtsideFont),
        ),
        content = content,
    )
}

@Composable
internal fun EditorVersionPill(rallies: Boolean, exporting: Boolean, onChange: (Boolean) -> Unit,
    onExport: () -> Unit, exportModifier: Modifier = Modifier) {
    Row(Modifier.selectableGroup().clip(RoundedCornerShape(50))
        .background(if (rallies) Color(0xFFEBEDEE) else Rail.copy(alpha = .4f))
        .padding(3.dp).testTag("editor-version-pill")) {
        listOf("Rallies", "Editor", "Export").forEach { label ->
            val chosen = if (label == "Export") exporting else !exporting && rallies == (label == "Rallies")
            Box(
                Modifier.clip(RoundedCornerShape(50))
                    .background(if (chosen) Color.White else Color.Transparent)
                    .selectable(selected = chosen, role = Role.Tab,
                        onClick = { if (label == "Export") onExport() else onChange(label == "Rallies") })
                    .testTag("workspace-" + label.lowercase(java.util.Locale.ROOT) + "-tab")
                    .then(if (label == "Export") exportModifier else Modifier)
                    .heightIn(min = 44.dp).padding(horizontal = 8.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(label, color = if (rallies) CourtsideInk else Ink, fontSize = 12.sp,
                    fontFamily = if (rallies) CourtsideFont else FontFamily.Default)
            }
        }
    }
}

/** Only navigation lives here. Project edits always go through EditorScreen's single draft. */
@Stable
internal class RallyWorkspaceState(val list: LazyListState = LazyListState()) {
    var initialized by mutableStateOf(false)
    var focus by mutableStateOf<RallyReviewItem?>(null)
    var lastSelection by mutableStateOf<String?>(null)
    var browsing by mutableStateOf(false)
    var editingRally by mutableStateOf(false)
    var showTimeline by mutableStateOf(true)
    var addingMissing by mutableStateOf(false)
    var missingStartMs by mutableStateOf<Long?>(null)
    var following by mutableStateOf(true)
    companion object {
        val Saver = mapSaver(
            save = { state -> mapOf(
                "initialized" to state.initialized, "browsing" to state.browsing,
                "editing" to state.editingRally, "timeline" to state.showTimeline,
                "adding" to state.addingMissing, "following" to state.following,
                "last" to state.lastSelection.orEmpty(),
                "missingStart" to (state.missingStartMs ?: -1L),
                "focus" to state.focus?.key.orEmpty(), "rally" to state.focus?.rallyId.orEmpty(),
                "start" to (state.focus?.startMs ?: 0L), "end" to (state.focus?.endMs ?: 0L),
                "cleanup" to ArrayList(state.focus?.cleanupIds.orEmpty()),
                "serves" to ArrayList(state.focus?.serveIds.orEmpty()),
                "listIndex" to state.list.firstVisibleItemIndex,
                "listOffset" to state.list.firstVisibleItemScrollOffset,
            ) },
            restore = { values ->
                RallyWorkspaceState(LazyListState(values["listIndex"] as Int, values["listOffset"] as Int)).apply {
                    initialized = values["initialized"] as Boolean
                    browsing = values["browsing"] as Boolean
                    editingRally = values["editing"] as Boolean
                    showTimeline = values["timeline"] as Boolean
                    addingMissing = values["adding"] as Boolean
                    following = values["following"] as Boolean
                    lastSelection = (values["last"] as String).ifEmpty { null }
                    missingStartMs = (values["missingStart"] as? Long)?.takeIf { it >= 0 }
                    val key = values["focus"] as String
                    if (key.isNotEmpty()) focus = RallyReviewItem(
                        key, (values["rally"] as String).ifEmpty { null },
                        values["start"] as Long, values["end"] as Long,
                        cleanupIds = (values["cleanup"] as List<*>).filterIsInstance<String>().toSet(),
                        serveIds = (values["serves"] as List<*>).filterIsInstance<String>().toSet(),
                    )
                }
            },
        )
    }
}

@Composable
internal fun SourceFileNames(recordings: List<RecordingIdentity>, fallback: String, color: Color) {
    val names = recordings.map { it.name }.ifEmpty { listOf(fallback) }
    Column(Modifier.heightIn(max = 96.dp).verticalScroll(rememberScrollState()).testTag("source-file-names")) {
        names.forEachIndexed { index, name ->
            Text(if (names.size > 1) "${index + 1}. $name" else name,
                color = color, fontSize = 13.sp, lineHeight = 18.sp, fontWeight = FontWeight.Medium)
        }
    }
}

@Composable
internal fun RallyReviewWorkspace(
    state: RallyWorkspaceState,
    seed: EditorSeed,
    rallies: List<EditableRallyGroup>,
    queue: List<RallyReviewItem>,
    onEditChange: (ScoreChange) -> Unit = {},
    selectedId: String?,
    effectiveIds: Set<String>,
    scoreOverlay: PreparedScoreOverlay,
    tracking: ScoreTracking,
    ignored: List<IgnoredSourceInterval>,
    positionMs: Long,
    playing: Boolean,
    playbackRate: Double,
    sourceAvailable: Boolean,
    sourceStatus: String?,
    onRelink: () -> Unit,
    onSelect: (RallyReviewItem) -> Unit,
    onSelectRally: (EditableRallyGroup) -> Unit,
    onSeek: (Long) -> Unit,
    onScrubbingChange: (Boolean) -> Unit,
    onPlay: (Long, Long) -> Unit,
    onPlaybackRateChange: (Double) -> Unit,
    onDecision: (RallyReviewItem, Boolean) -> Unit,
    onServe: (ServeMarker, ServingSide?) -> Unit,
    onNewServe: (EditableRallyGroup, ServingSide?) -> Unit,
    onReplay: (String, Boolean) -> Unit,
    onAddSideSwitch: (Long, String) -> Unit,
    onRemoveSideSwitch: (String) -> Unit,
    onSplit: () -> Unit,
    onAdd: (Long, Long) -> String?,
    onExport: () -> Unit,
    onTrim: (String, Long) -> Unit,
    guidedTourTargets: GuidedTourTargets,
    player: @Composable () -> Unit,
) {
    val selected = rallies.firstOrNull { selectedId in it.cutIds }
    val focus = state.focus
    val rally = if (!state.browsing && !state.editingRally && focus?.rallyId == null) null else selected
    val currentFocus = focus?.takeIf { it.rallyId == null || it.rallyId in rally?.cutIds.orEmpty() }
    val pending = queue.firstOrNull { it.key == currentFocus?.key || it.rallyId in rally?.cutIds.orEmpty() }
    val clipReviewIds = remember(queue) {
        queue.mapNotNullTo(mutableSetOf()) { if (it.clipReview) it.rallyId else null }
    }
    val index = rallies.indexOfFirst { it.id == rally?.id }
    val sideSwitches = if (tracking.enabled) scoreOverlay.tracking.sideSwitchMarkers else emptyList()
    val firstServes = remember(rallies, tracking) { firstServeByRally(rallies, tracking) }
    val occupied = rallies.map { it.keepStartMs to it.keepEndMs } + ignored.map { it.startMs to it.endMs }
    val start = (rally?.keepStartMs ?: focus?.startMs ?: seed.gameStartMs).coerceAtLeast(seed.gameStartMs)
    val end = (rally?.keepEndMs ?: focus?.endMs ?: seed.gameEndMs).coerceAtMost(seed.gameEndMs)
    val activeServes = if (tracking.enabled) {
        (rally?.let { rallyServeMarkers(it, tracking.serveMarkers) }.orEmpty() +
            tracking.serveMarkers.filter { it.id in currentFocus?.serveIds.orEmpty() && !state.browsing && !state.editingRally })
            .distinctBy { it.id }
    } else emptyList()

    LaunchedEffect(selectedId, pending?.key) {
        if (!state.initialized) {
            state.initialized = true
            state.focus = queue.firstOrNull()
            state.focus?.let(onSelect)
        } else if (state.lastSelection != selectedId && !state.browsing &&
            state.focus?.rallyId !in selected?.cutIds.orEmpty()) {
            state.focus = queue.firstOrNull { it.rallyId in selected?.cutIds.orEmpty() }
            state.editingRally = state.focus == null && selected != null
        }
        if (pending != null && !state.browsing && !state.addingMissing &&
            (pending.key == state.focus?.key || pending.rallyId in selected?.cutIds.orEmpty())) {
            state.focus = pending
            state.editingRally = false
        }
        state.lastSelection = selectedId
    }
    BackHandler(state.addingMissing || state.browsing || state.editingRally) {
        when {
            state.addingMissing -> state.addingMissing = false
            state.editingRally -> { state.editingRally = false; state.browsing = true }
            else -> state.browsing = false
        }
    }
    fun browse() { state.browsing = true; state.editingRally = false }
    val next = remember(rallies, queue, rally, focus) { nextRallyReview(rallies, queue, rally, focus) }
    fun reviewNext() {
        state.focus = next
        state.editingRally = false
        state.browsing = false
        next?.let(onSelect)
    }
    fun resumeReview() {
        val next = queue.firstOrNull { it.key == state.focus?.key } ?: queue.firstOrNull()
        state.focus = next
        state.editingRally = false
        state.browsing = false
        state.addingMissing = false
        next?.let(onSelect)
    }
    fun seekSource(time: Long) {
        state.following = true
        onSeek(time)
    }
    fun openAdd() {
        state.missingStartMs = null
        state.addingMissing = true
    }
    fun editRally(rally: EditableRallyGroup) {
        state.focus = queue.firstOrNull { it.rallyId in rally.cutIds }
        state.editingRally = state.focus == null
        state.browsing = false
        onSelectRally(rally)
    }

    val keyboard = remember { FocusRequester() }
    LaunchedEffect(Unit) { keyboard.requestFocus() }
    CourtsideTheme {
        BoxWithConstraints(Modifier.fillMaxSize().background(CourtsideGround).testTag("rally-review-workspace")
            .onPreviewKeyEvent { event ->
                if (event.key == Key.R && event.type == KeyEventType.KeyDown && !state.browsing &&
                    !state.addingMissing && pending == null && next != null) {
                    reviewNext()
                    true
                } else false
            }
            .focusRequester(keyboard).focusable()) {
            val wide = maxWidth >= 720.dp || (maxWidth >= 560.dp && maxHeight < 480.dp)
            val stackedTransport = wide && maxWidth < 720.dp
            val compactLayout = wide && maxHeight < 480.dp
            val compactControls = (maxHeight * .49f).coerceIn(240.dp, 360.dp)
            val missingPlayerHeight = (maxHeight * .34f).coerceIn(150.dp, 280.dp)
            val header: @Composable () -> Unit = {
                val outsideReview = state.browsing || state.addingMissing || state.editingRally
                Row(Modifier.fillMaxWidth().guidedTourTarget("rally-tour-progress", guidedTourTargets)
                    .padding(horizontal = 16.dp, vertical = if (compactLayout) 0.dp else 4.dp),
                    verticalAlignment = Alignment.CenterVertically) {
                    Text(when {
                        state.addingMissing -> "Add missing rally"
                        state.browsing -> "All rallies"
                        state.editingRally && pending == null -> "Editing rally " + (index + 1)
                        else -> "Reviewing ${queue.size} " + if (queue.size == 1) "rally" else "rallies"
                    }, Modifier.weight(1f).testTag("rally-workspace-title"), fontSize = 16.sp,
                        fontWeight = FontWeight.SemiBold, color = CourtsideInk)
                    TextButton(onClick = { if (outsideReview) resumeReview() else browse() },
                        modifier = Modifier.heightIn(min = 44.dp)
                            .testTag(if (outsideReview) "rally-return-review" else "rally-browse-all")
                            .guidedTourTarget("rally-tour-all", guidedTourTargets)) {
                        Text(if (outsideReview) "← Review rallies" else "All rallies (${rallies.size}) →",
                            color = CourtsideInk, fontSize = 13.sp)
                    }
                }
            }
            val controls: @Composable () -> Unit = {
                Surface(Modifier.fillMaxWidth().padding(8.dp), shape = RoundedCornerShape(16.dp),
                    color = Color.White, border = BorderStroke(1.dp, Color(0xFFE8EAEC))) {
                    Column(Modifier.guidedTourTarget("rally-tour-controls", guidedTourTargets)
                        .heightIn(max = if (wide) maxHeight - 24.dp else compactControls)
                        .verticalScroll(rememberScrollState()).padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        when {
                            focus == null && !state.editingRally -> {
                                Text(if (queue.isEmpty()) "All checked." else "Continue reviewing", fontSize = 22.sp, fontWeight = FontWeight.SemiBold)
                                Text(if (queue.isEmpty()) "Browse the recording for anything missed." else "Review the remaining decisions.",
                                    fontSize = 14.sp, color = CourtsideMuted)
                                Button(onClick = { if (queue.isEmpty()) browse() else reviewNext() },
                                    modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(6.dp)) {
                                    Text(if (queue.isEmpty()) "Browse rallies" else "Continue review")
                                }
                                OutlinedButton(onClick = onExport, modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(6.dp)) { Text("Export") }
                            }
                            else -> {
                                if (rally != null) {
                                    val first = rally.cuts.minBy { it.coreStartMs }
                                    val last = rally.cuts.maxBy { it.coreEndMs }
                                    val replayServe = firstServes[rally.id]
                                    val previousRallyEnd = rallies.getOrNull(index - 1)?.coreEndMs
                                    val earlyServe = previousRallyEnd?.let { end ->
                                        scoreOverlay.tracking.serveMarkers.filter { it.rallyId == null && it.timestampMs > end }
                                            .minOfOrNull { it.timestampMs }
                                    }
                                    val switchDeadline = minOf(rally.coreStartMs, replayServe?.timestampMs ?: Long.MAX_VALUE, earlyServe ?: Long.MAX_VALUE)
                                    // A serve in the leading padding must see the switched sides too.
                                    val switchTime = ignored.sortedByDescending { it.startMs }.fold(
                                        (minOf(rally.keepStartMs, switchDeadline) - 1).coerceAtLeast(seed.gameStartMs),
                                    ) { time, span ->
                                        if (time >= span.startMs && time < span.endMs) (span.startMs - 1).coerceAtLeast(seed.gameStartMs)
                                        else time
                                    }
                                    val switchWindowStart = minOf(previousRallyEnd ?: switchTime, switchTime)
                                    val showReplay = tracking.enabled && index > 0
                                    val switchesBeforeRally = sideSwitches.filter { it.timestampMs in switchWindowStart..maxOf(switchTime, switchDeadline) }
                                    val removableSwitch = tracking.sideSwitchMarkers.firstOrNull { marker ->
                                        marker.origin == ServeMarkerOrigin.MANUAL && marker.rallyIds.any { it in rally.cutIds }
                                    } ?: switchesBeforeRally.singleOrNull { marker ->
                                        showReplay && marker.origin == ServeMarkerOrigin.MANUAL && marker.rallyIds.isEmpty()
                                    }
                                    RallyBoundsTimeline(rallies, rally, rally.coreStartMs, rally.coreEndMs,
                                        seed.gameStartMs, seed.gameEndMs, positionMs, effectiveIds,
                                        clipReviewIds, onSeek, onTrim, onScrubbingChange,
                                        startMax = first.coreEndMs, endMin = last.coreStartMs,
                                        serves = if (tracking.enabled) scoreOverlay.tracking.serveMarkers else emptyList(),
                                        sideSwitches = sideSwitches, switchTime = switchTime.takeIf { showReplay },
                                        title = {
                                            Text("Rally " + (index + 1), fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
                                            RallyEditingMenu(
                                                rally.id,
                                                canSetStart = positionMs <= first.coreEndMs - MIN_MARK_MS,
                                                canSetEnd = positionMs >= last.coreStartMs + MIN_MARK_MS,
                                                canSplit = rally.cuts.any {
                                                    positionMs in (it.coreStartMs + MIN_MARK_MS)..(it.coreEndMs - MIN_MARK_MS)
                                                },
                                                showReplay = showReplay,
                                                replayServe = replayServe,
                                                hasSwitch = switchesBeforeRally.isNotEmpty(),
                                                canAddSwitch = ignored.none { switchTime >= it.startMs && switchTime < it.endMs },
                                                onSetStart = { onTrim("start", positionMs) },
                                                onSetEnd = { onTrim("end", positionMs) },
                                                onSplit = onSplit,
                                                onReplay = onReplay,
                                                onAddSwitch = { onAddSideSwitch(switchTime, rally.id) },
                                                onRemoveSwitch = removableSwitch?.let { marker -> { onRemoveSideSwitch(marker.id) } },
                                            )
                                        })
                                } else Text("Review footage", fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                                val decision = if (state.editingRally && rally != null) {
                                    RallyReviewItem("rally-" + rally.id, rally.id, rally.keepStartMs, rally.keepEndMs)
                                } else currentFocus
                                if (decision != null && (rally != null || decision.cleanupIds.isNotEmpty())) {
                                    val kept = rally?.cutIds?.any { it in effectiveIds } == true
                                    val unresolved = pending?.clipReview == true || pending?.cleanupIds?.isNotEmpty() == true
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        RallyChoice("Keep", !unresolved && kept, { onDecision(decision, true) }, Modifier.weight(1f))
                                        RallyChoice("Remove", !unresolved && !kept, { onDecision(decision, false) }, Modifier.weight(1f))
                                    }
                                }
                                activeServes.forEach { marker ->
                                    if (activeServes.size > 1) Text("Serve " + preciseTime(marker.timestampMs), fontSize = 12.sp, color = CourtsideMuted)
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        RallyChoice("Near", marker.side == ServingSide.NEAR, { onServe(marker, ServingSide.NEAR) }, Modifier.weight(1f))
                                        RallyChoice("Far", marker.side == ServingSide.FAR, { onServe(marker, ServingSide.FAR) }, Modifier.weight(1f))
                                        RallyChoice("Not a serve", false, { onServe(marker, null) }, Modifier.weight(1f))
                                    }
                                }
                                if (activeServes.isEmpty() && tracking.enabled && rally != null) {
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        RallyChoice("Near", false, { onNewServe(rally, ServingSide.NEAR) }, Modifier.weight(1f))
                                        RallyChoice("Far", false, { onNewServe(rally, ServingSide.FAR) }, Modifier.weight(1f))
                                        RallyChoice("Not a serve", noServeSelected(rally, tracking, seed.servingSide),
                                            { onNewServe(rally, null) }, Modifier.weight(1f))
                                    }
                                }
                                val neighbours = rally?.let {
                                    rallyTimelineContext(rallies, it, seed.gameStartMs, seed.gameEndMs)
                                }
                                Row(Modifier.fillMaxWidth().guidedTourTarget("rally-tour-navigation", guidedTourTargets), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    OutlinedButton(onClick = { neighbours?.previous?.let(::editRally) },
                                        enabled = neighbours?.previous != null,
                                        modifier = Modifier.weight(1f).heightIn(min = 48.dp).testTag("previous-rally"),
                                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                                        shape = RoundedCornerShape(6.dp)) { Text("Previous rally", fontSize = 12.sp) }
                                    Button(onClick = ::reviewNext, enabled = pending == null,
                                        modifier = Modifier.weight(1f).heightIn(min = 48.dp).testTag("rally-next-review"),
                                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                                        shape = RoundedCornerShape(6.dp)) {
                                        Text(if (next == null) "All checked" else "Next review", fontSize = 12.sp)
                                    }
                                    OutlinedButton(onClick = { neighbours?.next?.let(::editRally) },
                                        enabled = neighbours?.next != null,
                                        modifier = Modifier.weight(1f).heightIn(min = 48.dp).testTag("next-rally"),
                                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                                        shape = RoundedCornerShape(6.dp)) { Text("Next rally", fontSize = 12.sp) }
                                }
                            }
                        }
                    }
                }
            }
            val sourcePlayback = state.browsing || state.addingMissing
            val video: @Composable (Modifier) -> Unit = { modifier ->
                Column(modifier) {
                    if (!sourceAvailable || sourceStatus != null) {
                        Row(Modifier.padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                            val count = seed.recordings.size
                            Text(sourceStatus ?: if (count > 1) "Select all $count original videos together." else "Re-link the original video.",
                                Modifier.weight(1f), color = if (sourceAvailable) Muted else Danger, fontSize = 12.sp)
                            if (!sourceAvailable) TextButton(onClick = onRelink) {
                                Text(if (count > 1) "Re-link all $count videos" else "Re-link video")
                            }
                        }
                    }
                    Box(Modifier.weight(1f).fillMaxWidth().background(Color(0xFF17191A))
                        .clickable(enabled = sourceAvailable, role = Role.Button,
                            onClickLabel = if (playing) "Pause" else "Play") {
                            onPlay(if (sourcePlayback) seed.gameStartMs else start, if (sourcePlayback) seed.gameEndMs else end)
                        }.testTag("rally-review-player")) {
                        if (sourceAvailable) player() else {
                            Box(Modifier.align(Alignment.Center).padding(horizontal = 16.dp, vertical = 4.dp)) {
                                SourceFileNames(seed.recordings, seed.displayName, Color.White)
                            }
                        }
                        if (stackedTransport && sourceAvailable) {
                            Text(preciseTime(positionMs), color = Color.White, fontSize = 14.sp,
                                modifier = Modifier.align(Alignment.BottomEnd).padding(4.dp)
                                    .background(Color.Black.copy(alpha = .7f), RoundedCornerShape(4.dp))
                                    .padding(horizontal = 6.dp, vertical = 2.dp))
                        }
                    }
                    val durationLabel = if (sourcePlayback) compactTime(seed.gameEndMs - seed.gameStartMs) + " source"
                        else ((end - start) / 1000f).let { "%.1f".format(java.util.Locale.US, it) } + " s"
                    Column(Modifier.fillMaxWidth().background(Color(0xFF17191A))
                        .padding(horizontal = if (stackedTransport) 8.dp else 16.dp, vertical = 4.dp)) {
                    Row(Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(if (stackedTransport) 8.dp else 12.dp)) {
                        IconButton(onClick = { onPlay(if (sourcePlayback) seed.gameStartMs else start, if (sourcePlayback) seed.gameEndMs else end) },
                            enabled = sourceAvailable, modifier = Modifier.size(48.dp).border(1.dp, Color(0xFF777777), RoundedCornerShape(50)),
                        ) {
                            Canvas(Modifier.size(22.dp).semantics { contentDescription = if (playing) "Pause" else "Play" }) {
                                if (playing) {
                                    val bar = 4.dp.toPx(); val height = 16.dp.toPx(); val gap = 4.dp.toPx()
                                    drawRect(Color.White, Offset(center.x - gap / 2 - bar, center.y - height / 2), Size(bar, height))
                                    drawRect(Color.White, Offset(center.x + gap / 2, center.y - height / 2), Size(bar, height))
                                } else {
                                    val halfWidth = 7.dp.toPx(); val halfHeight = 9.dp.toPx()
                                    val triangle = Path().apply {
                                        moveTo(center.x - halfWidth, center.y - halfHeight)
                                        lineTo(center.x + halfWidth, center.y)
                                        lineTo(center.x - halfWidth, center.y + halfHeight)
                                        close()
                                    }
                                    drawPath(triangle, Color.White)
                                }
                            }
                        }
                        if (!stackedTransport) {
                            Text(preciseTime(positionMs), color = Color.White, fontSize = 14.sp, modifier = Modifier.weight(1f))
                            Text(durationLabel, color = Color(0xFFC4C7C8), fontSize = 12.sp)
                        } else {
                            Text(durationLabel, Modifier.weight(1f), color = Color(0xFFC4C7C8), fontSize = 12.sp,
                                textAlign = androidx.compose.ui.text.style.TextAlign.End)
                        }
                        RallySpeedSelector(playbackRate, onPlaybackRateChange)
                    }
                    }
                }
            }
            Column(Modifier.fillMaxSize()) {
                header()
                if (wide) {
                    Row(Modifier.weight(1f)) {
                        video(Modifier.weight(1f).fillMaxHeight())
                        if (state.browsing && !state.addingMissing) {
                            RallyBrowser(state, seed, rallies, effectiveIds, queue, scoreOverlay, tracking.enabled, firstServes, sideSwitches, onRemoveSideSwitch,
                                selected, positionMs, ::seekSource, onScrubbingChange, {
                                    state.following = true; onSelectRally(it)
                                }, ::editRally,
                                ::openAdd, Modifier.width(340.dp).fillMaxHeight(), compact = compactLayout, onEditChange = onEditChange,
                                guidedTourTargets = guidedTourTargets)
                        } else Column(Modifier.width(350.dp).fillMaxHeight()) {
                            if (state.addingMissing) MissingRallyPicker(state, seed, rallies, queue, effectiveIds,
                                ignored, occupied, positionMs, onSeek, onScrubbingChange, onAdd, guidedTourTargets, Modifier.weight(1f))
                            else controls()
                        }
                    }
                } else {
                    video(if (state.addingMissing) Modifier.height(missingPlayerHeight).fillMaxWidth()
                        else Modifier.weight(if (state.browsing) .95f else 1f).fillMaxWidth())
                    if (state.browsing && !state.addingMissing) {
                        RallyBrowser(state, seed, rallies, effectiveIds, queue, scoreOverlay, tracking.enabled, firstServes, sideSwitches, onRemoveSideSwitch,
                            selected, positionMs, ::seekSource, onScrubbingChange, {
                                state.following = true; onSelectRally(it)
                            }, ::editRally,
                            ::openAdd, Modifier.weight(1f).fillMaxWidth(), onEditChange = onEditChange, guidedTourTargets = guidedTourTargets)
                    } else if (state.addingMissing) MissingRallyPicker(state, seed, rallies, queue, effectiveIds,
                        ignored, occupied, positionMs, onSeek, onScrubbingChange, onAdd, guidedTourTargets, Modifier.weight(1f))
                    else controls()
                }
            }
        }
    }
}

@Composable
private fun MissingRallyPicker(
    state: RallyWorkspaceState, seed: EditorSeed, rallies: List<EditableRallyGroup>, queue: List<RallyReviewItem>,
    effectiveIds: Set<String>, ignored: List<IgnoredSourceInterval>, occupied: List<Pair<Long, Long>>,
    positionMs: Long, onSeek: (Long) -> Unit, onScrubbingChange: (Boolean) -> Unit, onAdd: (Long, Long) -> String?,
    guidedTourTargets: GuidedTourTargets, modifier: Modifier,
) {
    val rows = remember(seed.gameStartMs, seed.gameEndMs) { missingRallyTimelineRows(seed.gameStartMs, seed.gameEndMs) }
    val initialRow = rows.indexOfFirst { positionMs >= it.startMs && positionMs < it.endMs }.coerceAtLeast(0)
    val list = rememberLazyListState(initialFirstVisibleItemIndex = initialRow)
    var error by remember { mutableStateOf<String?>(null) }
    val start = state.missingStartMs
    val candidate = start?.let { missingRallyRange(it, positionMs, seed.gameStartMs, seed.gameEndMs, occupied) }
    val canMarkStart = missingRallyRange(positionMs, positionMs + RALLY_MIN_DURATION_MS,
        seed.gameStartMs, seed.gameEndMs, occupied) != null
    val seek by rememberUpdatedState(onSeek)
    val scrub by rememberUpdatedState(onScrubbingChange)
    Surface(modifier.fillMaxWidth().padding(8.dp), shape = RoundedCornerShape(16.dp),
        color = Color.White, border = BorderStroke(1.dp, Color(0xFFE8EAEC))) {
        Column(Modifier.fillMaxSize().padding(12.dp).guidedTourTarget("rally-tour-controls", guidedTourTargets),
            verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(when {
                    start == null && !canMarkStart -> "Choose a start in the empty footage between rallies."
                    start == null -> "Seek to the rally start, then mark it below."
                    positionMs - start < RALLY_MIN_DURATION_MS -> "Seek at least 0.5 seconds after the start."
                    candidate == null -> "Choose an end before the next rally or ignored footage."
                    else -> "Seek to the rally end, then mark and add it below."
                }, Modifier.weight(1f).testTag("missing-rally-instruction").semantics { liveRegion = LiveRegionMode.Polite },
                    fontSize = 14.sp, color = CourtsideInk)
                TextButton(onClick = { state.addingMissing = false }) { Text("Cancel") }
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Start " + (start?.let(::preciseTime) ?: "—"), Modifier.weight(1f).testTag("missing-rally-start"),
                    fontSize = 14.sp, fontWeight = FontWeight.Medium, color = CourtsideAccent)
                Text("End " + (if (start != null) preciseTime(positionMs) else "—"), Modifier.weight(1f).testTag("missing-rally-end"),
                    fontSize = 14.sp, fontWeight = FontWeight.Medium, color = CourtsideAccent)
                TextButton(onClick = { state.missingStartMs = null; error = null },
                    enabled = start != null, modifier = Modifier.testTag("missing-rally-reset")) { Text("Reset") }
            }
            LazyColumn(state = list, modifier = Modifier.weight(1f).fillMaxWidth().testTag("missing-rally-timeline"),
                verticalArrangement = Arrangement.spacedBy(8.dp)) {
                itemsIndexed(rows) { index, window ->
                    val scale = RallyTimelineScale(window)
                    Column {
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text(preciseTime(window.startMs), fontSize = 11.sp, color = CourtsideMuted)
                            Text(preciseTime(window.endMs), fontSize = 11.sp, color = CourtsideMuted)
                        }
                        Canvas(Modifier.fillMaxWidth().height(48.dp).clip(RoundedCornerShape(6.dp))
                            .background(CourtsideRaised).testTag("missing-rally-row-$index").semantics {
                                contentDescription = "Source timeline from ${preciseTime(window.startMs)} to ${preciseTime(window.endMs)}"
                                stateDescription = "Playback ${preciseTime(positionMs)}"
                                progressBarRangeInfo = ProgressBarRangeInfo(positionMs.coerceIn(window.startMs, window.endMs).toFloat(),
                                    window.startMs.toFloat()..window.endMs.toFloat())
                                setProgress { value ->
                                    if (!value.isFinite()) false else {
                                        onSeek(value.toLong().coerceIn(window.startMs, window.endMs)); true
                                    }
                                }
                            }.pointerInput(window) {
                                awaitEachGesture {
                                    val down = awaitFirstDown(requireUnconsumed = false)
                                    var dragging = false
                                    var scrubbing = false
                                    fun seekAt(x: Float) {
                                        if (!scrubbing) { scrub(true); scrubbing = true }
                                        seek(scale.time(x / size.width.coerceAtLeast(1)))
                                    }
                                    try {
                                        while (true) {
                                            val pointer = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                                            if (pointer.isConsumed) break
                                            val delta = pointer.position - down.position
                                            // Vertical gestures scroll the rows; horizontal gestures scrub the video.
                                            if (!dragging && abs(delta.y) > viewConfiguration.touchSlop && abs(delta.y) > abs(delta.x)) break
                                            if (abs(delta.x) > viewConfiguration.touchSlop) dragging = true
                                            if (dragging || !pointer.pressed) {
                                                seekAt(pointer.position.x)
                                                pointer.consume()
                                            }
                                            if (!pointer.pressed) break
                                        }
                                    } finally { if (scrubbing) scrub(false) }
                                }
                            }) {
                            fun x(time: Long) = scale.fraction(time) * size.width
                            fun span(a: Long, b: Long, color: Color, top: Float = 10.dp.toPx(), height: Float = 28.dp.toPx()) {
                                if (a >= window.endMs || b <= window.startMs) return
                                drawRoundRect(color, Offset(x(a), top), Size((x(b) - x(a)).coerceAtLeast(1f), height), CornerRadius(3.dp.toPx()))
                            }
                            rallies.forEach { rally ->
                                val color = when {
                                    rally.cutIds.none { it in effectiveIds } -> CourtsideControl
                                    queue.any { it.rallyId == rally.id } -> Orange
                                    else -> Green
                                }
                                rally.cuts.forEach { cut -> span(cut.keepStartMs, cut.keepEndMs, color) }
                            }
                            ignored.forEach { span(it.startMs, it.endMs, CourtsideMuted.copy(alpha = .35f), 0f, size.height) }
                            if (start != null) {
                                if (candidate != null) span(start, candidate.endMs, CourtsideAccent.copy(alpha = .25f), 0f, size.height)
                                listOfNotNull(start, candidate?.endMs).filter { it in window.startMs..window.endMs }.forEach { time ->
                                    drawLine(CourtsideAccent, Offset(x(time), 0f), Offset(x(time), size.height), 3.dp.toPx())
                                    drawCircle(CourtsideAccent, 4.dp.toPx(), Offset(x(time), 5.dp.toPx()))
                                }
                            }
                            if (positionMs in window.startMs..window.endMs) {
                                drawLine(CourtsideInk, Offset(x(positionMs), 0f), Offset(x(positionMs), size.height), 1.dp.toPx())
                            }
                        }
                    }
                }
            }
            if (error != null) Text(error!!, Modifier.testTag("missing-rally-error").semantics { liveRegion = LiveRegionMode.Polite },
                color = Danger, fontSize = 12.sp)
            Button(onClick = {
                if (start == null) {
                    state.missingStartMs = positionMs
                    error = null
                } else candidate?.let { range ->
                    val id = onAdd(range.startMs, range.endMs)
                    if (id != null) {
                        state.focus = RallyReviewItem("rally-$id", id, range.startMs, range.endMs)
                        state.addingMissing = false
                        state.browsing = false
                        state.editingRally = true
                        state.following = true
                    } else error = "This range is no longer available. Reset and mark it again."
                }
            }, enabled = if (start == null) canMarkStart else candidate != null,
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).testTag("add-missing-rally-confirm"),
                shape = RoundedCornerShape(6.dp)) {
                Text(if (start == null) "Mark start at ${preciseTime(positionMs)}" else "Mark end & add rally")
            }
        }
    }
}

@Composable
private fun RallySpeedSelector(rate: Double, onChange: (Double) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        TextButton(onClick = { expanded = true },
            modifier = Modifier.heightIn(min = 48.dp).widthIn(min = 64.dp)
                .border(1.dp, Color(0xFF777777), RoundedCornerShape(6.dp))
                .testTag("rally-playback-speed").semantics {
                    contentDescription = "Playback speed"
                    stateDescription = PortableReviewPreferences.playbackRateLabel(rate)
                }, contentPadding = PaddingValues(horizontal = 8.dp)) {
            Text("${PortableReviewPreferences.playbackRateLabel(rate)}  ▾", color = Color.White, fontSize = 13.sp)
        }
        DropdownMenu(expanded, onDismissRequest = { expanded = false }) {
            PortableReviewPreferences.playbackRates(rate).forEach { option ->
                DropdownMenuItem(text = { Text(PortableReviewPreferences.playbackRateLabel(option)) },
                    modifier = Modifier.semantics { selected = rate == option },
                    onClick = { expanded = false; onChange(option) })
            }
        }
    }
}

@Composable
private fun RallyChoice(label: String, chosen: Boolean, onClick: () -> Unit, modifier: Modifier) {
    OutlinedButton(onClick = onClick, modifier = modifier.heightIn(min = 48.dp).semantics { selected = chosen },
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
        shape = RoundedCornerShape(6.dp), border = BorderStroke(1.dp, if (chosen) CourtsideInk else CourtsideControl),
        colors = ButtonDefaults.outlinedButtonColors(containerColor = if (chosen) CourtsideInk else Color.White,
            contentColor = if (chosen) Color.White else CourtsideInk)) { Text(label, fontSize = 14.sp) }
}

@Composable
private fun RallyBoundsTimeline(
    rallies: List<EditableRallyGroup>, rally: EditableRallyGroup,
    startMs: Long, endMs: Long, sourceStart: Long, sourceEnd: Long,
    positionMs: Long, effectiveIds: Set<String>, clipReviewIds: Set<String>,
    onSeek: (Long) -> Unit, onTrim: (String, Long) -> Unit,
    onScrubbingChange: (Boolean) -> Unit,
    startMax: Long, endMin: Long,
    serves: List<ServeMarker>, sideSwitches: List<SideSwitchMarker>, switchTime: Long?,
    title: @Composable RowScope.() -> Unit,
) {
    val identity = rally.id
    val context = rallyTimelineContext(rallies, rally, sourceStart, sourceEnd, includeTimeMs = switchTime)
    var scale by remember(identity) { mutableStateOf(RallyTimelineScale(context.window)) }
    val windowStart = scale.startMs
    val windowEnd = scale.endMs
    val visibleSwitches = sideSwitches.filter { it.timestampMs in windowStart..windowEnd }
    val reviewServes = serves.filter { it.side == ServingSide.REVIEW && it.timestampMs in windowStart..windowEnd }
    var dragging by remember(identity) { mutableStateOf(false) }
    val liveStart by rememberUpdatedState(startMs)
    val liveEnd by rememberUpdatedState(endMs)
    val liveStartMax by rememberUpdatedState(startMax)
    val liveEndMin by rememberUpdatedState(endMin)
    val trim by rememberUpdatedState(onTrim)
    val seek by rememberUpdatedState(onSeek)
    val scrub by rememberUpdatedState(onScrubbingChange)
    val paddingBeforeView = rally.keepStartMs < windowStart
    val paddingAfterView = rally.keepEndMs > windowEnd
    LaunchedEffect(context, dragging) {
        if (!dragging) {
            scale = RallyTimelineScale(context.window)
        }
    }
    fun change(side: String, value: Long) {
        val bounded = rallyBoundaryValue(side, value, if (side == "end") endMin else startMs,
            if (side == "start") startMax else endMs, sourceStart, sourceEnd)
        onTrim(side, bounded)
    }
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val inlineTitle = maxWidth >= 292.dp
        Column {
            if (!inlineTitle) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center,
                    verticalAlignment = Alignment.CenterVertically, content = title)
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column {
                    Text("Start", fontSize = 12.sp, color = CourtsideMuted)
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        RallyNudge("−1s", "Start earlier by 1 second") { change("start", startMs - 1_000) }
                        RallyNudge("+1s", "Start later by 1 second") { change("start", startMs + 1_000) }
                    }
                }
                if (inlineTitle) {
                    Row(Modifier.weight(1f), horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically, content = title)
                } else Spacer(Modifier.weight(1f))
                Column(horizontalAlignment = Alignment.End) {
                    Text("End", fontSize = 12.sp, color = CourtsideMuted)
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        RallyNudge("−1s", "End earlier by 1 second") { change("end", endMs - 1_000) }
                        RallyNudge("+1s", "End later by 1 second") { change("end", endMs + 1_000) }
                    }
                }
            }
        }
    }
    val labelMeasurer = rememberTextMeasurer()
    val neighbours = listOfNotNull(context.previous, context.next)
    val neighbourLabels = neighbours.associate { neighbour ->
        neighbour.id to labelMeasurer.measure("Rally " + (rallies.indexOfFirst { it.id == neighbour.id } + 1),
            style = TextStyle(fontFamily = CourtsideFont, fontSize = 11.sp, color = CourtsideMuted))
    }
    BoxWithConstraints(Modifier.fillMaxWidth().height(64.dp)) {
        Canvas(Modifier.fillMaxSize().testTag("rally-bounds-timeline").clip(RoundedCornerShape(9.dp)).background(TimelineTrackColor)
            .semantics {
                contentDescription = "Rally timeline. Start " + preciseTime(startMs) + "; end " + preciseTime(endMs)
                stateDescription = "Previous rally " + (context.previous?.let { rallies.indexOf(it) + 1 } ?: "none") +
                    "; next rally " + (context.next?.let { rallies.indexOf(it) + 1 } ?: "none") +
                    when {
                        positionMs < windowStart -> "; video at ${preciseTime(positionMs)} before this view"
                        positionMs > windowEnd -> "; video at ${preciseTime(positionMs)} after this view"
                        else -> ""
                    }
                progressBarRangeInfo = ProgressBarRangeInfo(positionMs.coerceIn(windowStart, windowEnd).toFloat(),
                    windowStart.toFloat()..windowEnd.toFloat())
                setProgress { value -> onSeek(value.toLong().coerceIn(windowStart, windowEnd)); true }
            }.pointerInput(identity, sourceStart, sourceEnd) {
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                val gestureScale = scale
                val inset = 22.dp.toPx()
                val width = (size.width - inset * 2).coerceAtLeast(1f)
                fun x(time: Long) = inset + gestureScale.fraction(time) * width
                fun time(at: Float) = gestureScale.time((at - inset) / width)
                val a = abs(down.position.x - x(liveStart)); val b = abs(down.position.x - x(liveEnd))
                // Labels and neighbour bars seek; only the selected handles trim.
                val side = if (down.position.y >= 18.dp.toPx() && minOf(a, b) <= 24.dp.toPx()) {
                    if (a <= b) "start" else "end"
                } else null
                val offset = if (side == "start") liveStart - time(down.position.x) else liveEnd - time(down.position.x)
                dragging = true
                scrub(true)
                down.consume()
                if (side == null) seek(time(down.position.x).coerceIn(sourceStart, sourceEnd))
                try {
                    while (true) {
                        val event = awaitPointerEvent()
                        val pointer = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (side != null) {
                            val value = rallyBoundaryValue(side, time(pointer.position.x) + offset,
                                if (side == "end") liveEndMin else liveStart,
                                if (side == "start") liveStartMax else liveEnd, sourceStart, sourceEnd)
                            trim(side, value)
                        } else seek(time(pointer.position.x).coerceIn(sourceStart, sourceEnd))
                        pointer.consume()
                        if (!pointer.pressed) break
                    }
                } finally { dragging = false; scrub(false) }
            }
        }) {
            val inset = 22.dp.toPx(); val width = (size.width - inset * 2).coerceAtLeast(1f)
            fun x(t: Long) = inset + scale.fraction(t) * width
            val a = x(startMs); val b = x(endMs)
            neighbours.forEach { neighbour ->
                val needsReview = neighbour.id in clipReviewIds
                neighbour.cuts.filter { it.keepEndMs > windowStart && it.keepStartMs < windowEnd }.forEach { cut ->
                    val kept = cut.included && cut.id in effectiveIds
                    val padding = when {
                        !kept -> Muted
                        needsReview -> Warning
                        else -> TimelineKeptPaddingColor
                    }
                    val core = when {
                        !kept -> Muted
                        needsReview -> Orange
                        else -> Green
                    }
                    drawRoundRect(padding.copy(alpha = if (kept) .6f else .25f), Offset(x(cut.keepStartMs), 22.dp.toPx()),
                        Size((x(cut.keepEndMs) - x(cut.keepStartMs)).coerceAtLeast(1f), 36.dp.toPx()), CornerRadius(4.dp.toPx()))
                    drawRoundRect(core.copy(alpha = .45f), Offset(x(cut.coreStartMs), 30.dp.toPx()),
                        Size((x(cut.coreEndMs) - x(cut.coreStartMs)).coerceAtLeast(1f), 20.dp.toPx()), CornerRadius(3.dp.toPx()))
                }
                neighbourLabels[neighbour.id]?.let { label ->
                    val labelX = x((neighbour.coreStartMs + neighbour.coreEndMs) / 2) - label.size.width / 2f
                    drawText(label, topLeft = Offset(labelX.coerceIn(0f, (size.width - label.size.width).coerceAtLeast(0f)), 4.dp.toPx()))
                }
            }
            val needsReview = rally.id in clipReviewIds
            rally.cuts.forEach { cut ->
                val removed = !cut.included
                val paddingColor = when {
                    removed -> Muted.copy(alpha = .6f)
                    cut.id !in effectiveIds -> Danger.copy(alpha = .6f)
                    needsReview -> Warning.copy(alpha = .8f)
                    else -> TimelineKeptPaddingColor
                }
                val coreColor = when {
                    removed -> Muted
                    needsReview -> Orange
                    else -> Green
                }
                drawRoundRect(paddingColor, Offset(x(cut.keepStartMs), 22.dp.toPx()),
                    Size((x(cut.keepEndMs) - x(cut.keepStartMs)).coerceAtLeast(1f), 36.dp.toPx()), CornerRadius(4.dp.toPx()))
                drawRoundRect(coreColor, Offset(x(cut.coreStartMs), 30.dp.toPx()),
                    Size((x(cut.coreEndMs) - x(cut.coreStartMs)).coerceAtLeast(1f), 20.dp.toPx()), CornerRadius(3.dp.toPx()))
            }
            listOf(a, b).forEach { at ->
                drawRoundRect(Color.White, Offset(at - 5.dp.toPx(), 34.dp.toPx()), Size(10.dp.toPx(), 28.dp.toPx()), CornerRadius(3.dp.toPx()))
                drawRoundRect(Green, Offset(at - 3.dp.toPx(), 36.dp.toPx()), Size(6.dp.toPx(), 24.dp.toPx()), CornerRadius(2.dp.toPx()))
            }
            val p = x(positionMs)
            drawLine(Orange, Offset(p, 0f), Offset(p, size.height), 2.dp.toPx())
            if (positionMs !in windowStart..windowEnd) {
                val direction = if (positionMs < windowStart) -1 else 1
                drawPath(Path().apply {
                    moveTo(p + direction * 8.dp.toPx(), 8.dp.toPx())
                    lineTo(p, 2.dp.toPx()); lineTo(p, 14.dp.toPx()); close()
                }, Orange)
            }
            visibleSwitches.forEach { marker ->
                val at = x(marker.timestampMs)
                drawLine(CourtsideInk, Offset(at, 18.dp.toPx()), Offset(at, 56.dp.toPx()), 1.dp.toPx())
            }
        }
        val trackWidth = (maxWidth - 44.dp).coerceAtLeast(0.dp)
        fun markerX(time: Long) = 22.dp + trackWidth * scale.fraction(time)
        visibleSwitches.forEach { marker ->
            val at = markerX(marker.timestampMs)
            // Keep the switch stem at its exact time and make room for the serve icon.
            val nearby = reviewServes.firstOrNull { abs((markerX(it.timestampMs) - at).value) < 20 }
            val badgeX = nearby?.let {
                val serveX = markerX(it.timestampMs)
                if (at <= serveX) serveX - 20.dp else serveX + 20.dp
            } ?: at
            SideSwitchBadge(selected = false, modifier = Modifier
                .offset(x = (badgeX - 10.dp).coerceIn(0.dp, maxWidth - 20.dp), y = 2.dp)
                .size(20.dp)
                .clearAndSetSemantics {
                    contentDescription = "Side switch at " + preciseTime(marker.timestampMs)
                    role = Role.Image
                })
        }
        if (reviewServes.isNotEmpty()) {
            val icon = labelMeasurer.measureServeIcon()
            reviewServes.forEach { marker ->
                Canvas(Modifier.offset(x = markerX(marker.timestampMs) - 10.dp)
                    .size(20.dp, 56.dp).semantics {
                        contentDescription = "Serve needs review at " + preciseTime(marker.timestampMs)
                        role = Role.Image
                    }) {
                    drawLine(Ink, Offset(center.x, 18.dp.toPx()), Offset(center.x, size.height), 1.dp.toPx())
                    drawServeIcon(icon, Offset(center.x, 10.dp.toPx()), 8.dp.toPx(), needsReview = true)
                }
            }
        }
    }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text("Start " + preciseTime(startMs), fontSize = 12.sp, color = CourtsideMuted, modifier = Modifier.testTag("rally-start-readout"))
        Text("End " + preciseTime(endMs), fontSize = 12.sp, color = CourtsideMuted, modifier = Modifier.testTag("rally-end-readout"))
    }
    if (paddingBeforeView || paddingAfterView) {
        Text(when {
            paddingBeforeView && paddingAfterView -> "Padding continues before and after this view."
            paddingBeforeView -> "Start padding continues before this view."
            else -> "End padding continues after this view."
        }, Modifier.testTag("rally-padding-outside-view"), fontSize = 11.sp, color = CourtsideMuted)
    }
}

@Composable
private fun RallyEditingMenu(
    rallyId: String,
    canSetStart: Boolean, canSetEnd: Boolean, canSplit: Boolean,
    showReplay: Boolean, replayServe: ServeMarker?,
    hasSwitch: Boolean, canAddSwitch: Boolean,
    onSetStart: () -> Unit, onSetEnd: () -> Unit, onSplit: () -> Unit,
    onReplay: (String, Boolean) -> Unit,
    onAddSwitch: () -> Unit,
    onRemoveSwitch: (() -> Unit)?,
) {
    var expanded by remember(rallyId) { mutableStateOf(false) }
    Box {
        IconButton(onClick = { expanded = true }, modifier = Modifier.semantics {
            contentDescription = "More editing tools"
        }) {
            Canvas(Modifier.size(20.dp)) {
                for (offset in -1..1) {
                    drawCircle(CourtsideInk, radius = 1.5.dp.toPx(),
                        center = center.copy(y = center.y + offset * 5.dp.toPx()))
                }
            }
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            DropdownMenuItem(text = { Text("Set start to playhead") }, enabled = canSetStart,
                onClick = { expanded = false; onSetStart() })
            DropdownMenuItem(text = { Text("Set end to playhead") }, enabled = canSetEnd,
                onClick = { expanded = false; onSetEnd() })
            DropdownMenuItem(text = { Text("Split at playhead") }, enabled = canSplit,
                onClick = { expanded = false; onSplit() })
            if (showReplay || onRemoveSwitch != null) HorizontalDivider()
            if (onRemoveSwitch != null) {
                DropdownMenuItem(text = { Text("Remove team switch before this rally") },
                    onClick = { expanded = false; onRemoveSwitch() })
            } else if (showReplay) {
                DropdownMenuItem(
                    text = { Text(if (hasSwitch) "Team switch before this rally added" else "Add team switch before this rally") },
                    enabled = canAddSwitch && !hasSwitch,
                    onClick = { expanded = false; onAddSwitch() },
                )
            }
            if (showReplay) {
                val checked = replayServe?.ignorePreviousPoint == true
                DropdownMenuItem(
                    text = {
                        Column {
                            Text("Replaying previous rally")
                            if (replayServe == null) Text("Choose Near or Far to add a serve first.", fontSize = 12.sp)
                        }
                    },
                    enabled = replayServe != null,
                    trailingIcon = if (checked) ({ Text("✓") }) else null,
                    modifier = Modifier.semantics { toggleableState = ToggleableState(checked) },
                    onClick = {
                        expanded = false
                        replayServe?.let { onReplay(it.id, !checked) }
                    },
                )
            }
        }
    }
}

@Composable
private fun RallyNudge(text: String, description: String, onClick: () -> Unit) {
    Box(Modifier.size(44.dp).clip(RoundedCornerShape(6.dp)).background(CourtsideRaised)
        .border(1.dp, CourtsideControl, RoundedCornerShape(6.dp)).clickable(role = Role.Button, onClick = onClick)
        .semantics { contentDescription = description }, contentAlignment = Alignment.Center) {
        Text(text, fontSize = 13.sp, color = CourtsideInk)
    }
}

@Composable
private fun RallyBrowser(
    state: RallyWorkspaceState, seed: EditorSeed, rallies: List<EditableRallyGroup>, effectiveIds: Set<String>,
    queue: List<RallyReviewItem>, scoreOverlay: PreparedScoreOverlay, scoresEnabled: Boolean,
    firstServes: Map<String, ServeMarker>,
    sideSwitches: List<SideSwitchMarker>, onRemoveSideSwitch: (String) -> Unit,
    selectedRally: EditableRallyGroup?, positionMs: Long,
    onSeek: (Long) -> Unit, onScrubbingChange: (Boolean) -> Unit, onSelect: (EditableRallyGroup) -> Unit,
    onEdit: (EditableRallyGroup) -> Unit, onAdd: () -> Unit, modifier: Modifier,
    onEditChange: (ScoreChange) -> Unit,
    compact: Boolean = false,
    guidedTourTargets: GuidedTourTargets? = null,
) {
    var selectedSwitchId by remember { mutableStateOf<String?>(null) }
    val selectedSwitch = sideSwitches.firstOrNull { it.id == selectedSwitchId }
    val list = state.list
    val hit = rallyAtTime(rallies, positionMs)
    val target = nearestRallyIndex(rallies, positionMs)
    val centerIndex by remember(list) { derivedStateOf {
        val layout = list.layoutInfo
        val center = (layout.viewportStartOffset + layout.viewportEndOffset) / 2
        layout.visibleItemsInfo.minByOrNull { abs(it.offset + it.size / 2 - center) }?.index
    } }
    val centered = rallies.getOrNull(centerIndex ?: -1)
    val centerTime = centered?.let { (it.coreStartMs + it.coreEndMs) / 2 }
    LaunchedEffect(list) {
        list.interactionSource.interactions.collectLatest { if (it is DragInteraction.Start) state.following = false }
    }
    // Restart for a new rally or when resuming follow, not for every pointer move:
    // repeated cancellation before the layout frame can starve scrolling during a seek.
    LaunchedEffect(state.following, target) {
        if (state.following && target >= 0) {
            withFrameNanos { }
            if (!state.following) return@LaunchedEffect
            val layout = list.layoutInfo
            val itemHeight = layout.visibleItemsInfo.firstOrNull()?.size ?: 78
            val height = layout.viewportEndOffset - layout.viewportStartOffset
            list.scrollToItem(target, -((height - itemHeight).coerceAtLeast(0) / 2))
        }
    }
    Column(modifier.background(Color.White).testTag("rally-browser")) {
        val sourceLabel = if (hit == null) "No rally at " + preciseTime(positionMs)
            else "Rally " + (rallies.indexOf(hit) + 1) + " · " + preciseTime(positionMs)
        Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(sourceLabel, color = if (hit == null) CourtsideAccent else CourtsideMuted,
                    fontSize = 12.sp, lineHeight = 16.sp, modifier = Modifier.testTag("rally-source-status"))
            }
            TextButton(onClick = { state.showTimeline = !state.showTimeline; selectedSwitchId = null }) {
                Text(if (state.showTimeline) "Hide timeline" else "Show timeline", fontSize = 12.sp)
            }
        }
        if (state.showTimeline && selectedSwitch != null) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("Side switch at " + preciseTime(selectedSwitch.timestampMs), Modifier.weight(1f), fontSize = 12.sp)
                TextButton(onClick = { onRemoveSideSwitch(selectedSwitch.id); selectedSwitchId = null }) {
                    Text("Remove side switch", color = Danger, fontSize = 12.sp)
                }
            }
        }
        Row(Modifier.weight(1f)) {
            if (state.showTimeline) {
                val columns = rallySourceTimelineColumns(seed.gameStartMs, seed.gameEndMs)
                Column(Modifier.width(96.dp).fillMaxHeight().padding(horizontal = 4.dp, vertical = 8.dp),
                    horizontalAlignment = Alignment.CenterHorizontally) {
                    Row(Modifier.fillMaxWidth()) {
                        columns.forEachIndexed { index, window ->
                            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                                Text(compactTime(window.startMs), color = CourtsideMuted, fontSize = 11.sp,
                                    lineHeight = if (compact) 14.sp else TextUnit.Unspecified,
                                    modifier = Modifier.testTag("rally-source-column-$index-start"))
                            }
                        }
                    }
                    RallySourceTimeline(seed, rallies, queue, effectiveIds, positionMs, centerTime, centerIndex, onSeek, onScrubbingChange,
                        sideSwitches, selectedSwitchId, { marker -> selectedSwitchId = marker.id; onSeek(marker.timestampMs) },
                        Modifier.weight(1f).fillMaxWidth().guidedTourTarget("rally-tour-source", guidedTourTargets))
                    Row(Modifier.fillMaxWidth()) {
                        columns.forEachIndexed { index, window ->
                            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                                Text(compactTime(window.endMs), color = CourtsideMuted, fontSize = 11.sp,
                                    lineHeight = if (compact) 14.sp else TextUnit.Unspecified,
                                    modifier = Modifier.testTag("rally-source-column-$index-end"))
                            }
                        }
                    }
                }
            }
            Column(Modifier.weight(1f)) {
                Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = if (compact) 2.dp else 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("● Play", fontSize = 11.sp, color = CourtsideAccent,
                        lineHeight = if (compact) 14.sp else TextUnit.Unspecified)
                    Text("◇ List · " + (centerIndex?.plus(1)?.toString() ?: "—"), fontSize = 11.sp, color = CourtsideMuted,
                        lineHeight = if (compact) 14.sp else TextUnit.Unspecified,
                        modifier = Modifier.testTag("rally-list-center"))
                }
                LazyColumn(
                    state = list, modifier = Modifier.weight(1f).testTag("rally-card-list")
                        .guidedTourTarget("rally-tour-list", guidedTourTargets)
                        .pointerInput(state) {
                            awaitPointerEventScope {
                                while (true) {
                                    val event = awaitPointerEvent(PointerEventPass.Initial)
                                    if (event.type == PointerEventType.Scroll || event.changes.any { it.pressed && !it.previousPressed }) {
                                        state.following = false
                                    }
                                }
                            }
                        },
                    contentPadding = PaddingValues(horizontal = 8.dp), verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    itemsIndexed(rallies, key = { _, rally -> rally.id }) { index, rally ->
                        val score = remember(rally.coreStartMs, scoreOverlay) {
                            ScoreReducer.deriveAt(scoreOverlay.tracking, ScoreReducer.scoreBoundaryTimestamp(
                                rally.coreStartMs, scoreOverlay.rallyRanges, scoreOverlay.tracking, scoreOverlay.mergedRanges))
                        }
                        val active = selectedRally?.id == rally.id
                        val kept = rally.cutIds.any { it in effectiveIds }
                        val needsReview = queue.any { it.rallyId == rally.id }
                        Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).clip(RoundedCornerShape(6.dp))
                            .background(if (active) Color(0xFFEBEDEE) else Color.White)
                            .selectable(active, role = Role.Button, onClick = {
                                if (active) onEdit(rally) else onSelect(rally)
                            })
                            .padding(horizontal = 6.dp, vertical = if (compact) 6.dp else 10.dp).testTag("rally-card-" + rally.id),
                            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    Text("Rally " + (index + 1), fontSize = 14.sp, fontWeight = FontWeight.Medium,
                                        lineHeight = if (compact) 18.sp else TextUnit.Unspecified)
                                    if (index == centerIndex) {
                                        Canvas(Modifier.size(14.dp).testTag("rally-list-marker-" + rally.id)
                                            .semantics { contentDescription = "Timeline list position" }) {
                                            drawRallyListMarker(center)
                                        }
                                    }
                                }
                                Text(compactTime(rally.coreStartMs), color = CourtsideMuted, fontSize = 12.sp,
                                    lineHeight = if (compact) 16.sp else TextUnit.Unspecified)
                                scoreOverlay.tracking.changeAt(rally, index == 0)?.let { change ->
                                    TextButton(onClick = { onEditChange(change) }, contentPadding = PaddingValues(0.dp)) {
                                        Text("◆ " + change.label(), fontSize = 12.sp)
                                    }
                                }
                                if (index > 0 && firstServes[rally.id]?.ignorePreviousPoint == true) {
                                    Text("Replay of rally $index", color = CourtsideMuted, fontSize = 12.sp,
                                        lineHeight = if (compact) 16.sp else TextUnit.Unspecified)
                                }
                            }
                            Column(horizontalAlignment = Alignment.End, verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Text(if (scoresEnabled) "" + score.team1Score + " : " + score.team2Score else "—", fontSize = 15.sp,
                                    lineHeight = if (compact) 18.sp else TextUnit.Unspecified)
                                Text(if (needsReview) "Review" else if (kept) "Keep" else "Remove",
                                    fontSize = 11.sp, color = if (!kept) Danger else CourtsideMuted,
                                    lineHeight = if (compact) 16.sp else TextUnit.Unspecified)
                            }
                        }
                        HorizontalDivider(color = Color(0xFFE8EAEC))
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = if (compact) 4.dp else 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { selectedRally?.let(onEdit) },
                enabled = selectedRally != null,
                modifier = Modifier.weight(1f).testTag("edit-selected-rally")
                    .semantics { contentDescription = "Edit selected rally" },
                shape = RoundedCornerShape(6.dp)) {
                val selectedIndex = rallies.indexOfFirst { it.id == selectedRally?.id }
                Text(if (selectedIndex >= 0) "Edit rally " + (selectedIndex + 1) else "Edit selected rally", fontSize = 12.sp)
            }
            Button(onClick = onAdd, modifier = Modifier.weight(1.5f).testTag("add-missing-rally")
                .guidedTourTarget("rally-tour-missing", guidedTourTargets),
                colors = ButtonDefaults.buttonColors(containerColor = if (hit == null) CourtsideAccent else CourtsideRaised,
                    contentColor = if (hit == null) Color.White else CourtsideInk),
                shape = RoundedCornerShape(6.dp)) { Text("+ Add missing rally", fontSize = 12.sp) }
        }
    }
}

/** Use the identical marker on the source timeline and beside the rally it identifies. */
private fun DrawScope.drawRallyListMarker(at: Offset) {
    val radius = 5.dp.toPx()
    val diamond = Path().apply {
        moveTo(at.x, at.y - radius); lineTo(at.x + radius, at.y)
        lineTo(at.x, at.y + radius); lineTo(at.x - radius, at.y); close()
    }
    drawPath(diamond, Color.White)
    drawPath(diamond, CourtsideInk, style = Stroke(2.dp.toPx()))
}

@Composable
private fun RallySourceTimeline(
    seed: EditorSeed, rallies: List<EditableRallyGroup>, queue: List<RallyReviewItem>, effectiveIds: Set<String>,
    positionMs: Long, listTime: Long?, listIndex: Int?, onSeek: (Long) -> Unit,
    onScrubbingChange: (Boolean) -> Unit, sideSwitches: List<SideSwitchMarker>, selectedSwitchId: String?,
    onSelectSideSwitch: (SideSwitchMarker) -> Unit, modifier: Modifier,
) {
    val seek by rememberUpdatedState(onSeek)
    val scrub by rememberUpdatedState(onScrubbingChange)
    val columns = remember(seed.gameStartMs, seed.gameEndMs) {
        rallySourceTimelineColumns(seed.gameStartMs, seed.gameEndMs)
    }
    BoxWithConstraints(modifier) {
        Canvas(Modifier.matchParentSize().testTag("rally-vertical-timeline").semantics {
            contentDescription = "Full recording timeline in ${columns.size} columns"
            stateDescription = "Playback " + preciseTime(positionMs) + "; list center rally " + (listIndex?.plus(1) ?: 0)
            progressBarRangeInfo = ProgressBarRangeInfo(positionMs.toFloat(), seed.gameStartMs.toFloat()..seed.gameEndMs.toFloat())
            setProgress { value ->
                if (!value.isFinite()) false else {
                    onSeek(value.toLong().coerceIn(seed.gameStartMs, seed.gameEndMs)); true
                }
            }
        }.pointerInput(seed.gameStartMs, seed.gameEndMs) {
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                if (columns.isEmpty()) return@awaitEachGesture
                fun at(point: Offset): Long {
                    val column = (point.x / size.width.coerceAtLeast(1) * columns.size).toInt().coerceIn(columns.indices)
                    return RallyTimelineScale(columns[column]).time(point.y / size.height.coerceAtLeast(1))
                }
                scrub(true)
                try {
                    down.consume(); seek(at(down.position))
                    while (true) {
                        val pointer = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                        seek(at(pointer.position)); pointer.consume()
                        if (!pointer.pressed) break
                    }
                } finally { scrub(false) }
            }
        }) {
            val columnWidth = size.width / columns.size.coerceAtLeast(1)
            columns.forEachIndexed { index, window ->
                val scale = RallyTimelineScale(window)
                fun y(time: Long) = scale.fraction(time) * size.height
                fun contains(time: Long) = time >= window.startMs &&
                    (time < window.endMs || index == columns.lastIndex && time <= window.endMs)
                val left = columnWidth * index
                val middle = left + columnWidth / 2
                drawRoundRect(CourtsideControl, Offset(middle - 2.dp.toPx(), 0f), Size(4.dp.toPx(), size.height), CornerRadius(2.dp.toPx()))
                rallies.filter { it.keepStartMs < window.endMs && it.keepEndMs > window.startMs }.forEach { rally ->
                    val color = when {
                        queue.any { it.rallyId == rally.id } -> CourtsideAccent
                        rally.cutIds.any { it in effectiveIds } -> Color(0xFF879296)
                        else -> Danger
                    }
                    drawRoundRect(color, Offset(middle - 9.dp.toPx(), y(rally.keepStartMs)),
                        Size(18.dp.toPx(), (y(rally.keepEndMs) - y(rally.keepStartMs)).coerceAtLeast(2.dp.toPx())), CornerRadius(1.dp.toPx()))
                }
                if (contains(positionMs)) {
                    val play = y(positionMs)
                    drawLine(CourtsideAccent, Offset(left + 5.dp.toPx(), play), Offset(middle, play), 2.dp.toPx())
                    drawCircle(CourtsideAccent, 4.dp.toPx(), Offset(left + 5.dp.toPx(), play))
                }
                listTime?.takeIf(::contains)?.let {
                    val cy = y(it); val cx = left + columnWidth - 6.dp.toPx()
                    drawLine(CourtsideInk, Offset(middle + 3.dp.toPx(), cy), Offset(cx, cy), 1.dp.toPx())
                    drawRallyListMarker(Offset(cx, cy))
                }
            }
        }
        val columnWidth = maxWidth / columns.size.coerceAtLeast(1)
        val markerSize = 24.dp
        columns.forEachIndexed { index, window ->
            val scale = RallyTimelineScale(window)
            sideSwitches.filter { it.timestampMs >= window.startMs &&
                (it.timestampMs < window.endMs || index == columns.lastIndex && it.timestampMs == window.endMs) }.forEach { marker ->
                val selected = marker.id == selectedSwitchId
                val y = (maxHeight * scale.fraction(marker.timestampMs) - markerSize / 2)
                    .coerceIn(0.dp, (maxHeight - markerSize).coerceAtLeast(0.dp))
                SideSwitchBadge(selected, Modifier.offset(x = columnWidth * (index + .5f) - markerSize / 2, y = y)
                    .size(markerSize)
                    .clickable(role = Role.Button) { onSelectSideSwitch(marker) }
                    .semantics {
                        contentDescription = "Side switch at " + preciseTime(marker.timestampMs)
                        this.selected = selected
                    }.testTag("rally-source-switch-${marker.id}"))
            }
        }
    }
}

@Composable
private fun SideSwitchBadge(selected: Boolean, modifier: Modifier = Modifier) {
    val shape = RoundedCornerShape(4.dp)
    Box(modifier.clip(shape).background(if (selected) CourtsideInk else Color.White)
        .border(1.dp, CourtsideInk, shape), contentAlignment = Alignment.Center) {
        Text("⇄", color = if (selected) Color.White else CourtsideInk, fontSize = 14.sp, lineHeight = 14.sp)
    }
}
