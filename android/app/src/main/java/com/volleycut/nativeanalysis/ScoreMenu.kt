package com.volleycut.nativeanalysis

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.input.key.*
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import java.util.UUID
import kotlin.math.roundToInt

internal data class ScoreRequest(val page: String, val change: ScoreChange? = null)

@Composable
internal fun BoardButton(
    onOpen: () -> Unit, showLabel: Boolean, modifier: Modifier = Modifier,
    scoreWidth: Dp = 0.dp, scoreHeight: Dp = 0.dp, hasHistory: Boolean = false,
) {
    Row(modifier.testTag("scoreboard-menu").semantics { contentDescription = "Scoreboard menu" }
        .clickable(role = Role.Button, onClick = onOpen)
        // Measure the label at the user's font scale, keeping the entire score tappable.
        .layout { measurable, constraints ->
            val label = measurable.measure(constraints.copy(minWidth = 0, minHeight = 0))
            val w = scoreWidth.roundToPx()
            val h = scoreHeight.roundToPx()
            val gap = if (w > 0) 3.dp.roundToPx() else 0
            val below = hasHistory || w + gap + label.width > constraints.maxWidth
            val x = if (below) 0 else w + gap
            val y = if (below) h + gap else 0
            val tap = 48.dp.roundToPx()
            layout(
                maxOf(tap, w, x + label.width).coerceIn(constraints.minWidth, constraints.maxWidth),
                maxOf(tap, h, y + label.height).coerceIn(constraints.minHeight, constraints.maxHeight),
            ) { label.placeRelative(x, y) }
        }
        .background(Color(0xdd141819), RoundedCornerShape(4.dp))
        .then(if (showLabel) Modifier.padding(start = 6.dp, end = 2.dp, top = 2.dp, bottom = 2.dp) else Modifier),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (showLabel) {
            Text("Scoreboard", color = Color.White, style = MaterialTheme.typography.labelMedium, maxLines = 1)
        }
        Canvas(Modifier.testTag("scoreboard-chevron").size(18.dp, 16.dp)) {
            val tip = center + Offset(0f, 2.dp.toPx())
            val stroke = 1.5.dp.toPx()
            val arm = 4.dp.toPx()
            drawLine(Color.White, tip - Offset(arm, arm), tip, stroke, StrokeCap.Round)
            drawLine(Color.White, tip, tip + Offset(arm, -arm), stroke, StrokeCap.Round)
        }
    }
}

private fun ScoreChange.action() = when {
    timestampMs == 0L -> "Edit starting score"
    kind == "correction" -> "Edit correction"
    else -> "Edit $kind start"
}

@Composable
internal fun ScoreMenu(
    request: ScoreRequest, tracking: ScoreTracking, prepared: PreparedScoreOverlay,
    rendered: Boolean, previewEnabled: Boolean, positionMs: Long,
    rallies: List<EditableRallyGroup>, selected: EditableRallyGroup?,
    onToggle: (Boolean) -> Unit, onChange: (ScoreTracking) -> Unit, onSeek: (ScoreChange) -> Unit,
    onClose: () -> Unit, undo: (() -> Unit)?, onPreview: (ScoreOverlaySnapshot?) -> Unit,
) {
    val appContext = LocalContext.current.applicationContext
    val anchor = remember(request) { selected }
    val initial = tracking.scoreChanges.firstOrNull { it.timestampMs == 0L } ?: tracking.contextAt(-1).match
    val all = (tracking.scoreChanges.filter { it.timestampMs != 0L } + initial).sortedBy { it.timestampMs }
    var at by remember(request) { mutableStateOf(request.change?.timestampMs ?: when {
        anchor == null -> -1L
        anchor == rallies.firstOrNull() -> 0L
        else -> anchor.coreStartMs
    }) }
    val old = all.find { it.timestampMs == at }
    val target = if (old != null) old.anchorIn(rallies) else rallies.firstOrNull { it.coreStartMs == at }
    val index = rallies.indexOf(target)
    val time = target?.coreStartMs ?: if (at < 0) positionMs else at
    val context = prepared.tracking.contextAt(if (at < 0) positionMs else at)
    val previous = prepared.tracking.contextAt(at - 1)
    val score = ScoreReducer.deriveAt(prepared.tracking, time)
    var page by remember(request) { mutableStateOf("menu") }
    var draft by remember(request) { mutableStateOf(initial) }
    var picked by remember(request) { mutableStateOf(false) }
    var resetStyle by remember(request) { mutableStateOf(false) }
    var confirmRemoval by remember(request) { mutableStateOf<Boolean?>(null) }
    fun open(action: String, existing: ScoreChange? = old) {
        page = if (action == "correction" && existing != null) existing.kind else action
        picked = existing?.kind == "set"
        resetStyle = false
        val base = ScoreChange(UUID.randomUUID().toString(), at, page, target?.id)
        draft = when {
            page == "appearance" -> context.match
            existing?.kind == page -> existing
            page == "match" -> base.copy(style = BoardStylePreferences.load(appContext))
            page == "set" -> base.copy(nearTeam = 3 - previous.nearTeam, trackSets = true)
            page == "correction" -> base.copy(team1Score = score.team1Score, team2Score = score.team2Score)
            else -> base
        }
    }
    LaunchedEffect(request) { open(request.page) }
    val editing = page !in listOf("menu", "history")
    val appearance = page == "appearance"
    val preview = prepared.copy(tracking = if (editing) prepared.tracking.replacing(draft) else prepared.tracking)
    val view = preview.tracking.contextAt(time)
    val snapshot = ScoreOverlay.snapshot(preview, time)
    var truncated by remember { mutableStateOf(false) }
    LaunchedEffect(appearance, snapshot) { onPreview(snapshot.takeIf { appearance }) }
    DisposableEffect(Unit) { onDispose { onPreview(null) } }
    val location = if (index < 0) {
        if (old != null) "Missing rally · ${compactTime(time)}" else "Select a rally to edit the score"
    } else "Before rally ${index + 1} · ${compactTime(time)}"
    fun save(remove: Boolean) {
        onChange(if (remove) tracking.copy(scoreChanges = tracking.scoreChanges.filterNot { it.id == old?.id })
            else tracking.replacing(draft.copy(team1Name = draft.team1Name.trim(), team2Name = draft.team2Name.trim())))
        if (appearance && !remove) BoardStylePreferences.saveChange(appContext, context.match.style, draft.style, resetStyle)
        onClose()
    }
    Dialog(onDismissRequest = onClose) {
        Surface(shape = MaterialTheme.shapes.large, modifier = Modifier.onPreviewKeyEvent {
            if (it.type == KeyEventType.KeyDown && it.key == Key.Escape) { onClose(); true } else false
        }) {
            Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    if (page != "menu") TextButton(onClick = { page = "menu" }) { Text("‹ Back") }
                    Text(when (page) {
                        "appearance" -> "Team names & appearance"
                        "history" -> "Score changes"
                        "menu" -> location
                        "set" -> if (old?.kind == "set") "Edit set start" else "New set"
                        "match" -> if (at == 0L) "Starting score" else if (old?.kind == "match") "Edit match start" else "New match"
                        else -> "Correct score"
                    }, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                    TextButton(onClick = onClose) { Text("Close") }
                }
                if (editing) {
                    ScoreOverlayPreview(snapshot, ScorePointTimelineSnapshot(emptyList(), 1f), false, false,
                        Modifier.fillMaxWidth().height(64.dp).background(Color(0xff343b3d)),
                        onTruncation = { truncated = it })
                }
                key(page, at) {
                    Column(Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (page == "menu") {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text("Scoreboard", Modifier.weight(1f))
                                Switch(tracking.enabled, onToggle, modifier = Modifier.testTag("scoreboard-toggle")
                                    .semantics { contentDescription = "Scoreboard" })
                            }
                            Text(when {
                                !tracking.enabled -> "Next review skips rallies missing only Near/Far. Enable for preview and export."
                                previewEnabled && rendered -> "Shown on video and in export."
                                previewEnabled -> "Preview only"
                                rendered -> "Export only"
                                else -> "Review only"
                            }, fontSize = 12.sp)
                            HorizontalDivider()
                            if (target != null) {
                                TextButton(onClick = { open("correction") }) { Text(old?.action() ?: "Correct score") }
                                if (at > 0) {
                                    if (old?.kind != "set") TextButton(onClick = { open("set") }) { Text("Start new set") }
                                    if (old?.kind != "match") TextButton(onClick = { open("match") }) { Text("Start new match") }
                                    if (old != null && old.kind != "correction") {
                                        TextButton(onClick = { open("correction", null) }) { Text("Replace with correction") }
                                    }
                                }
                            }
                            TextButton(onClick = { page = "history" }) { Text("Score changes") }
                            TextButton(onClick = { open("appearance") }, modifier = Modifier.testTag("scoreboard-appearance")) {
                                Text("Team names & appearance")
                            }
                            if (undo != null) TextButton(onClick = undo) { Text("Undo last score change") }
                        } else if (page == "history") {
                            for (change in all) {
                                val rally = change.anchorIn(rallies)
                                val number = if (rally == null) "Missing rally" else "Rally ${rallies.indexOf(rally) + 1}"
                                TextButton(onClick = { at = change.timestampMs; onSeek(change); open(change.kind, change) }) {
                                    Text("$number · ${change.label()} · ${compactTime(rally?.coreStartMs ?: change.timestampMs)}")
                                }
                            }
                        } else {
                            if (!appearance) Text(location, fontSize = 12.sp)
                            if (truncated) Text("Names may be shortened. Try two rows or a smaller scoreboard.", fontSize = 12.sp)
                            if (!tracking.enabled) Text("Preview only. The scoreboard is off.", fontSize = 12.sp)
                            val validNames = draft.kind != "match" || draft.team1Name.isNotBlank() && draft.team2Name.isNotBlank() &&
                                !draft.team1Name.trim().equals(draft.team2Name.trim(), ignoreCase = true)
                            if (draft.kind == "match") {
                                if (!appearance && at > 0) TextButton(onClick = {
                                    draft = draft.copy(team1Name = previous.match.team1Name, team2Name = previous.match.team2Name,
                                        nearTeam = previous.nearTeam)
                                }) { Text("Use same teams") }
                                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    for (i in 1..2) {
                                        val value = if (i == 1) draft.team1Name else draft.team2Name
                                        OutlinedTextField(value, {
                                            if (it.length <= 18 || it.length < value.length) draft =
                                                if (i == 1) draft.copy(team1Name = it) else draft.copy(team2Name = it)
                                        }, Modifier.weight(1f).testTag("scoreboard-team-$i"), singleLine = true, label = { Text("Team $i") })
                                    }
                                }
                                if (!validNames) Text("Enter two different team names.", color = MaterialTheme.colorScheme.error)
                            }
                            if (appearance) {
                                BoardAppearance(draft, context.trackSets, onReset = {
                                    draft = draft.copy(style = BoardStyle())
                                    resetStyle = true
                                }) { draft = draft.copy(style = it) }
                            } else {
                                if (page == "set") {
                                    Text("Who won set ${previous.set}?")
                                    for ((i, name) in listOf("Unsure", previous.match.team1Name, previous.match.team2Name).withIndex()) {
                                        FilterChip(picked && draft.winner == i, {
                                            picked = true
                                            draft = draft.copy(winner = i,
                                                trackSets = if (view.trackedByLaterSet) draft.trackSets else i != 0)
                                        }, label = { Text(name) })
                                    }
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        for (team in listOf(previous.nearTeam, 3 - previous.nearTeam)) {
                                            FilterChip(draft.nearTeam == team, { draft = draft.copy(nearTeam = team) },
                                                label = { Text(if (team == previous.nearTeam) "Keep sides" else "Swap sides") })
                                        }
                                    }
                                }
                                if (page == "match") TextButton(onClick = { draft = draft.copy(nearTeam = 3 - draft.nearTeam) }) {
                                    Text("Swap near and far")
                                }
                                if (page != "correction") Row(verticalAlignment = Alignment.CenterVertically) {
                                    Checkbox(view.trackSets, {
                                        draft = draft.copy(trackSets = it, team1Sets = draft.team1Sets.coerceAtLeast(0),
                                            team2Sets = draft.team2Sets.coerceAtLeast(0))
                                    }, enabled = !view.trackedByLaterSet,
                                        modifier = Modifier.semantics { contentDescription = "Track sets won" })
                                    Text("Track sets won")
                                }
                                if (page != "correction" && view.trackedByLaterSet) {
                                    Text("A later set tracks wins for this match.", style = MaterialTheme.typography.bodySmall)
                                }
                                if (page == "match" && view.trackSets) {
                                    ScoreNumber("Team 1 sets", draft.team1Sets) { draft = draft.copy(team1Sets = it) }
                                    ScoreNumber("Team 2 sets", draft.team2Sets) { draft = draft.copy(team2Sets = it) }
                                }
                                Text("Before serve · Set ${view.set}" + if (view.trackSets) " · Sets " + view.wins.joinToString("–") else "")
                                ScoreNumber(view.match.team1Name + if (view.nearTeam == 1) " · Near" else " · Far", draft.team1Score) {
                                    draft = draft.copy(team1Score = it)
                                }
                                ScoreNumber(view.match.team2Name + if (view.nearTeam == 2) " · Near" else " · Far", draft.team2Score) {
                                    draft = draft.copy(team2Score = it)
                                }
                                if (page == "correction") {
                                    for (rally in rallies.drop(index.coerceAtLeast(0)).take(2)) {
                                        val a = ScoreReducer.deriveAt(prepared.tracking, rally.coreStartMs)
                                        val b = ScoreReducer.deriveAt(preview.tracking, rally.coreStartMs)
                                        Text("Rally ${rallies.indexOf(rally) + 1}    ${a.team1Score}–${a.team2Score} → ${b.team1Score}–${b.team2Score}")
                                    }
                                    val end = all.firstOrNull { it.timestampMs > at }
                                    Text(end?.let { "Until ${compactTime(it.timestampMs)} · ${it.label()}" } ?: "Through end of video")
                                }
                                if (old != null && draft.kind != old.kind) Text("Replaces the existing ${old.kind}.")
                                if (old != null && at > 0) TextButton(onClick = { confirmRemoval = true }) { Text("Remove ${old.kind}") }
                            }
                            val changed = old?.kind != "correction" && old != null ||
                                draft.team1Score != score.team1Score || draft.team2Score != score.team2Score
                            Button(
                                onClick = {
                                    if (!appearance && old != null && old.kind != draft.kind) confirmRemoval = false else save(false)
                                },
                                modifier = Modifier.fillMaxWidth().testTag("scoreboard-apply"),
                                enabled = validNames && draft.valid(Long.MAX_VALUE) && (page != "set" || picked) &&
                                    (page != "correction" || changed) && (appearance || target != null),
                            ) {
                                Text(when (page) {
                                    "appearance" -> "Apply to match"
                                    "correction" -> "Apply from rally ${index + 1}"
                                    else -> "Save changes"
                                })
                            }
                        }
                    }
                }
            }
        }
    }
    confirmRemoval?.let { remove ->
        val next = all.firstOrNull { it.timestampMs > at && (old?.kind == "correction" || it.kind == "match") }
        val end = next?.let { "until ${compactTime(it.timestampMs)}" } ?: "through the end of the video"
        AlertDialog(onDismissRequest = { confirmRemoval = null },
            title = { Text(if (remove) "Remove ${old?.kind}?" else "Replace ${old?.kind}?") },
            text = { Text(when (old?.kind) {
                "set" -> "The set and its win will be removed. Later sets will be recalculated $end."
                "match" -> "This discards the match names, starting values and style. The previous teams continue $end."
                else -> "Normal counting resumes $end."
            }) },
            confirmButton = { TextButton(onClick = { save(remove) }) { Text(if (remove) "Remove" else "Replace") } },
            dismissButton = { TextButton(onClick = { confirmRemoval = null }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun ScoreNumber(name: String, value: Int, change: (Int) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(name, Modifier.weight(1f))
        IconButton(onClick = { change(value - 1) }, enabled = value > 0,
            modifier = Modifier.semantics { contentDescription = "Subtract one from $name" }) { Text("−") }
        OutlinedTextField(if (value < 0) "" else value.toString(), {
            if (it.isEmpty()) change(-1)
            else if (it.length <= 4 && it.all(Char::isDigit)) it.toIntOrNull()?.let(change)
        }, Modifier.width(88.dp).semantics { contentDescription = name }, singleLine = true,
            isError = value < 0, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number))
        IconButton(onClick = { change(value + 1) }, enabled = value < 9999,
            modifier = Modifier.semantics { contentDescription = "Add one to $name" }) { Text("+") }
    }
}

@Composable
private fun BoardAppearance(
    draft: ScoreChange, trackSets: Boolean, onReset: () -> Unit, change: (BoardStyle) -> Unit,
) {
    val style = draft.style
    Text("Changes to colors, size and layout become defaults for new projects and matches.",
        style = MaterialTheme.typography.bodySmall)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for (i in 1..2) FilterChip(selected = style.rows == i, onClick = { change(style.copy(rows = i)) },
            label = { Text(if (i == 1) "One row" else "Two rows") })
    }
    Text("Scoreboard size · ${style.size}%")
    Slider(style.size.toFloat(), { change(style.copy(size = (it / 5).roundToInt() * 5)) },
        modifier = Modifier.semantics { contentDescription = "Scoreboard size"; stateDescription = "${style.size} percent" },
        valueRange = 75f..160f, steps = 16)
    if (trackSets) Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(style.showSets, { change(style.copy(showSets = it)) },
            modifier = Modifier.semantics { contentDescription = "Show sets won on video" })
        Text("Show sets won on video")
    }
    var selected by remember { mutableStateOf<Int?>(null) }
    val names = listOf(draft.team1Name, draft.team2Name, "Sets won", "Points")
    for ((i, name) in names.withIndex()) {
        Text(name, style = MaterialTheme.typography.titleSmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (j in 0..1) {
                val k = i * 2 + j
                val label = if (j == 0) "Background" else "Text"
                Row(Modifier.weight(1f).heightIn(min = 48.dp)
                    .clickable(role = Role.Button, onClickLabel = "Choose $name $label") { selected = k },
                    verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Box(Modifier.size(28.dp).background(Color(style.color(k))).border(1.dp, MaterialTheme.colorScheme.outline))
                    Column {
                        Text(label, fontSize = 12.sp)
                        Text(style.colors[k].uppercase(), fontSize = 13.sp)
                    }
                }
            }
        }
        val a = Color(style.color(i * 2)).luminance()
        val b = Color(style.color(i * 2 + 1)).luminance()
        if ((maxOf(a, b) + .05f) / (minOf(a, b) + .05f) < 4.5f) {
            Text("Low contrast. Choose a darker or lighter color.", color = MaterialTheme.colorScheme.error, fontSize = 12.sp)
        }
    }
    TextButton(onClick = onReset) { Text("Reset style") }
    selected?.let { k ->
        var hex by remember(k) { mutableStateOf(style.colors[k]) }
        val rgb = hex.removePrefix("#").takeIf { it.matches(Regex("[0-9a-fA-F]{6}")) }?.toIntOrNull(16)
        AlertDialog(
            onDismissRequest = { selected = null },
            title = { Text(names[k / 2] + if (k % 2 == 0) " background" else " text") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    OutlinedTextField(hex, { hex = it.take(7) }, label = { Text("Hex color") },
                        isError = rgb == null, singleLine = true,
                        trailingIcon = { if (rgb != null) Box(Modifier.size(30.dp).background(Color(0xff000000L or rgb.toLong()))) })
                    for ((index, channel) in listOf("Red", "Green", "Blue").withIndex()) {
                        val shift = 16 - index * 8
                        val color = rgb ?: style.color(k).toInt()
                        val value = (color shr shift) and 255
                        Text("$channel · $value")
                        Slider(value.toFloat(), { n ->
                            val next = (color and (255 shl shift).inv()) or (n.roundToInt() shl shift)
                            hex = "#%06X".format(next and 0xffffff)
                        }, valueRange = 0f..255f, modifier = Modifier.semantics { contentDescription = channel })
                    }
                }
            },
            confirmButton = { TextButton(enabled = rgb != null, onClick = {
                change(style.copy(colors = style.colors.toMutableList().also { it[k] = "#%06X".format(rgb) }))
                selected = null
            }) { Text("Use color") } },
            dismissButton = { TextButton(onClick = { selected = null }) { Text("Cancel") } },
        )
    }
}
