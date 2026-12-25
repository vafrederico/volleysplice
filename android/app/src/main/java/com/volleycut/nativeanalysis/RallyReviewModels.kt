package com.volleycut.nativeanalysis

/** One review stop can contain a clip decision, cleanup decisions and several serves. */
internal data class RallyReviewItem(
    val key: String,
    val rallyId: String?,
    val startMs: Long,
    val endMs: Long,
    val clipReview: Boolean = false,
    val cleanupIds: Set<String> = emptySet(),
    val serveIds: Set<String> = emptySet(),
)

internal data class RallyReviewCleanup(val id: String, val startMs: Long, val endMs: Long)

/** Group related decisions without dropping cleanup/serve evidence outside detected rallies. */
internal fun rallyReviewQueue(
    rallies: List<EditableRallyGroup>,
    pendingClipIds: Set<String>,
    cleanup: List<RallyReviewCleanup>,
    serves: List<ServeMarker>,
    ignored: List<IgnoredSourceInterval>,
): List<RallyReviewItem> {
    val items = linkedMapOf<String, RallyReviewItem>()
    fun add(rally: EditableRallyGroup?, item: RallyReviewItem) {
        val key = rally?.let { "rally-${it.id}" } ?: item.key
        val existing = items[key]
        items[key] = item.copy(
            key = key,
            rallyId = rally?.id,
            startMs = minOf(existing?.startMs ?: Long.MAX_VALUE, rally?.keepStartMs ?: item.startMs, item.startMs),
            endMs = maxOf(existing?.endMs ?: 0, rally?.keepEndMs ?: item.endMs, item.endMs),
            clipReview = existing?.clipReview == true || item.clipReview,
            cleanupIds = existing?.cleanupIds.orEmpty() + item.cleanupIds,
            serveIds = existing?.serveIds.orEmpty() + item.serveIds,
        )
    }
    rallies.filter { it.id in pendingClipIds }.forEach { rally ->
        if (EditorMath.firstReviewableTime(rally.keepStartMs, rally.keepEndMs, ignored) != null) {
            add(rally, RallyReviewItem("", rally.id, rally.keepStartMs, rally.keepEndMs, clipReview = true))
        }
    }
    cleanup.forEach { suggestion ->
        if (EditorMath.firstReviewableTime(suggestion.startMs, suggestion.endMs, ignored) == null) return@forEach
        val rally = rallies.filter { it.coreStartMs < suggestion.endMs && suggestion.startMs < it.coreEndMs }
            .maxByOrNull { minOf(it.coreEndMs, suggestion.endMs) - maxOf(it.coreStartMs, suggestion.startMs) }
        add(rally, RallyReviewItem(
            "cleanup-${suggestion.id}", rally?.id, suggestion.startMs, suggestion.endMs,
            cleanupIds = setOf(suggestion.id),
        ))
    }
    serves.filter { it.side == ServingSide.REVIEW && !EditorMath.isTimestampIgnored(it.timestampMs, ignored) }
        .forEach { marker ->
            // Identity wins over overlapping padding from adjacent rallies.
            val rally = rallies.firstOrNull { marker.rallyId in it.cutIds }
                ?: rallies.firstOrNull { marker.timestampMs >= it.coreStartMs && marker.timestampMs < it.coreEndMs }
                ?: rallies.firstOrNull { marker.timestampMs >= it.keepStartMs && marker.timestampMs < it.keepEndMs }
            add(rally, RallyReviewItem(
                "serve-${marker.id}", rally?.id, marker.timestampMs, marker.timestampMs + 2_000,
                serveIds = setOf(marker.id),
            ))
        }
    return items.values.sortedWith(reviewOrder(rallies))
}

// A stop may start before its rally (padding, cleanup, or an early serve).
// Match the list's order, using source time for reviews outside rallies.
private fun reviewOrder(rallies: List<EditableRallyGroup>): Comparator<RallyReviewItem> {
    val byId = rallies.withIndex().associateBy { it.value.id }
    return compareBy<RallyReviewItem>(
        { byId[it.rallyId]?.value?.keepStartMs ?: it.startMs },
        { byId[it.rallyId]?.index ?: Int.MAX_VALUE },
        { it.key },
    )
}

internal fun nextRallyReview(
    rallies: List<EditableRallyGroup>, queue: List<RallyReviewItem>,
    selected: EditableRallyGroup?, focus: RallyReviewItem?,
): RallyReviewItem? {
    val current = selected?.let { RallyReviewItem("rally-" + it.id, it.id, it.keepStartMs, it.keepEndMs) }
        ?: focus ?: return queue.firstOrNull()
    val order = reviewOrder(rallies)
    return queue.firstOrNull { order.compare(it, current) > 0 } ?: queue.firstOrNull()
}

internal fun rallyAtTime(rallies: List<EditableRallyGroup>, timestampMs: Long): EditableRallyGroup? =
    rallies.filter { timestampMs >= it.keepStartMs && timestampMs < it.keepEndMs }
        .minByOrNull { kotlin.math.abs(timestampMs - it.coreStartMs) }

internal fun rallyServeMarkers(rally: EditableRallyGroup, markers: List<ServeMarker>): List<ServeMarker> =
    markers.filter { marker ->
        marker.rallyId in rally.cutIds ||
            (marker.rallyId == null && marker.timestampMs >= rally.coreStartMs && marker.timestampMs < rally.coreEndMs)
    }.sortedBy { it.timestampMs }

/** A missing prediction (for example while rescoring) is not a "Not a serve" decision. */
internal fun noServeSelected(rally: EditableRallyGroup, tracking: ScoreTracking, output: ServingSideOutput?): Boolean =
    rally.cutIds.any { "serve-$it" in tracking.removedModelMarkerIds } ||
        output?.candidates?.any { it.id in rally.cutIds && it.withNeuralRallyRecovery().verdict == ServingSideVerdict.NOT_SERVE } == true

/** Use the first serve even when a rally has been removed from the export. */
internal fun firstServeByRally(
    rallies: List<EditableRallyGroup>, tracking: ScoreTracking,
): Map<String, ServeMarker> {
    if (!tracking.enabled) return emptyMap()
    val rallyIdByCut = rallies.flatMap { rally -> rally.cutIds.map { it to rally.id } }.toMap()
    return buildMap {
        tracking.serveMarkers.sortedWith(compareBy<ServeMarker> { it.timestampMs }.thenBy { it.id }).forEach { serve ->
            val rallyId = if (serve.rallyId != null) rallyIdByCut[serve.rallyId] else {
                // A serve at a shared boundary starts the later rally.
                rallies.lastOrNull { serve.timestampMs in it.coreStartMs..it.coreEndMs }?.id
            }
            if (rallyId != null) putIfAbsent(rallyId, serve)
        }
    }
}

internal const val RALLY_MIN_DURATION_MS = 500L

/** The UI and trim callbacks must resolve membership from the same current draft. */
internal fun rallyGroupsForDraft(
    draft: EditorDraft,
    suppression: AnalysisTypes.SuppressionAnalysis? = null,
    intervals: List<FinalCutInterval> = EditorMath.finalIntervals(draft, suppression),
): List<EditableRallyGroup> {
    val pending = draft.cuts.filter { cut ->
        cut.origin == CutOrigin.INFERRED && cut.included && cut.id !in draft.reviewedCutIds &&
            (ProductionEnsemble.isDisagreement(cut.agreement) || cut.confidence < draft.confidenceReviewThreshold)
    }.mapTo(mutableSetOf()) { it.id }
    // Removing a serve must not collapse the reviewed rally into a neighbour
    // just because their export padding overlaps.
    for (cut in draft.cuts) {
        if ("serve-${cut.id}" in draft.scoreTracking.removedModelMarkerIds) pending.add(cut.id)
    }
    // Hiding the scoreboard must not merge neighbouring rallies or change their numbers.
    draft.scoreTracking.scoreChanges.mapNotNullTo(pending) { it.rallyId }
    return EditorMath.editableRallyGroups(draft.cuts, intervals, draft.scoreTracking.serveMarkers, pending)
}

internal data class RallyTimelineContext(
    val previous: EditableRallyGroup?,
    val next: EditableRallyGroup?,
    val window: DetailWindow,
)

/** Navigation and timeline context follow the numbered list, including removed rallies. */
internal fun rallyTimelineContext(
    rallies: List<EditableRallyGroup>, selected: EditableRallyGroup,
    sourceStartMs: Long, sourceEndMs: Long,
    includeTimeMs: Long? = null,
): RallyTimelineContext {
    val index = rallies.indexOfFirst { it.id == selected.id }
    fun inGame(rally: EditableRallyGroup) = rally.keepEndMs > sourceStartMs && rally.keepStartMs < sourceEndMs
    val previous = (index - 1 downTo 0).firstOrNull { inGame(rallies[it]) }?.let(rallies::get)
    val next = (index + 1 until rallies.size).firstOrNull { inGame(rallies[it]) }?.let(rallies::get)
    // Preserve real temporal context, including the gaps to adjacent neighbours.
    // Extremely short cores can use the explicit boundary nudge controls.
    val start = maxOf(sourceStartMs, minOf(selected.coreStartMs - 8_000, selected.keepStartMs, includeTimeMs ?: Long.MAX_VALUE,
        previous?.let { it.keepStartMs - 2_000 } ?: Long.MAX_VALUE))
    val end = minOf(sourceEndMs, maxOf(selected.coreEndMs + 8_000, selected.keepEndMs,
        next?.let { it.keepEndMs + 2_000 } ?: Long.MIN_VALUE))
    // Center the core by expanding the shorter side, preserving the same linear
    // time scale and both neighbors. Only the source boundaries limit context.
    val center = selected.coreStartMs + (selected.coreEndMs - selected.coreStartMs) / 2
    val radius = maxOf(center - start, end - center)
    return RallyTimelineContext(previous, next, DetailWindow(
        maxOf(sourceStartMs, center - radius), minOf(sourceEndMs, center + radius),
    ))
}

/** Every pixel represents the same source duration, for drawing, seeking and trimming. */
internal data class RallyTimelineScale(val window: DetailWindow) {
    val startMs get() = window.startMs
    val endMs get() = window.endMs
    fun fraction(timeMs: Long): Float =
        ((timeMs - startMs).toDouble() / (endMs - startMs).coerceAtLeast(1)).coerceIn(0.0, 1.0).toFloat()
    fun time(fraction: Float): Long = startMs + kotlin.math.round(
        fraction.coerceIn(0f, 1f).toDouble() * (endMs - startMs).coerceAtLeast(1)).toLong()
}

internal fun rallyBoundaryValue(
    side: String, valueMs: Long, startMs: Long, endMs: Long, sourceStartMs: Long, sourceEndMs: Long,
): Long = if (side == "start") {
    valueMs.coerceIn(sourceStartMs, (endMs - RALLY_MIN_DURATION_MS).coerceAtLeast(sourceStartMs))
} else {
    valueMs.coerceIn((startMs + RALLY_MIN_DURATION_MS).coerceAtMost(sourceEndMs), sourceEndMs)
}

/** Distance to an interval, so a gap browses its chronological neighbour without selecting it. */
internal fun nearestRallyIndex(rallies: List<EditableRallyGroup>, timestampMs: Long): Int =
    rallies.indices.minByOrNull { index ->
        val rally = rallies[index]
        maxOf(rally.keepStartMs - timestampMs, timestampMs - rally.keepEndMs, 0L)
    } ?: -1

internal data class MissingRallyRange(val startMs: Long, val endMs: Long)

/** Continue the full-source vertical timeline at the top of the second column. */
internal fun rallySourceTimelineColumns(sourceStartMs: Long, sourceEndMs: Long): List<DetailWindow> {
    val duration = sourceEndMs - sourceStartMs
    if (duration <= 0) return emptyList()
    val count = minOf(2L, duration).toInt()
    return (0 until count).map { index ->
        DetailWindow(sourceStartMs + duration * index / count, sourceStartMs + duration * (index + 1) / count)
    }
}

/** Show the whole recording in at most three equal-duration rows. */
internal fun missingRallyTimelineRows(sourceStartMs: Long, sourceEndMs: Long): List<DetailWindow> {
    val duration = sourceEndMs - sourceStartMs
    if (duration <= 0) return emptyList()
    val count = minOf(3L, duration).toInt()
    return (0 until count).map { index ->
        DetailWindow(sourceStartMs + duration * index / count, sourceStartMs + duration * (index + 1) / count)
    }
}

/** Validate the exact marked bounds; never silently replace them with a suggested range. */
internal fun missingRallyRange(
    startMs: Long,
    endMs: Long,
    sourceStartMs: Long,
    sourceEndMs: Long,
    occupied: List<Pair<Long, Long>>,
): MissingRallyRange? {
    if (startMs < sourceStartMs || endMs > sourceEndMs || endMs - startMs < RALLY_MIN_DURATION_MS) return null
    if (occupied.any { (start, end) -> start < endMs && end > startMs }) return null
    return MissingRallyRange(startMs, endMs)
}
