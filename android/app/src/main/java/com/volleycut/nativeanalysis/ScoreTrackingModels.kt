package com.volleycut.nativeanalysis

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.roundToInt

internal const val SCORE_TRACKING_SCHEMA_VERSION = 3

internal enum class ScoreTeamId(val wireName: String) {
    TEAM_1("team-1"), TEAM_2("team-2");

    companion object {
        fun fromWireName(value: String) = entries.firstOrNull { it.wireName == value }
    }
}

internal enum class ServeMarkerOrigin(val wireName: String) {
    MODEL("model"), MANUAL("manual");

    companion object {
        fun fromWireName(value: String) = entries.firstOrNull { it.wireName == value }
    }
}

internal data class ServeMarker(
    val id: String,
    val timestampMs: Long,
    val side: ServingSide,
    val origin: ServeMarkerOrigin,
    val modelSide: ServingSide? = null,
    val ignorePreviousPoint: Boolean = false,
    val rallyId: String? = null,
)

internal data class SideSwitchMarker(
    val id: String,
    val timestampMs: Long,
    val origin: ServeMarkerOrigin = ServeMarkerOrigin.MANUAL,
    val modelConfidence: Double? = null,
    val modelEventId: String? = null,
    val rallyIds: List<String> = emptyList(),
)

internal data class ScoreTracking(
    val version: Int = SCORE_TRACKING_SCHEMA_VERSION,
    val enabled: Boolean = true,
    val team1Name: String = "Team 1",
    val team2Name: String = "Team 2",
    val serveMarkers: List<ServeMarker> = emptyList(),
    val sideSwitchMarkers: List<SideSwitchMarker> = emptyList(),
    val removedModelMarkerIds: Set<String> = emptySet(),
    val scoreChanges: List<ScoreChange> = emptyList(),
)

internal enum class ScorePointStatus(val wireName: String) {
    COUNTED("counted"), IGNORED("ignored"), REVIEW("review")
}

internal data class DerivedScorePoint(
    val serveMarkerId: String,
    val timestampMs: Long,
    val servingSide: ServingSide,
    val winnerTeamId: ScoreTeamId?,
    val status: ScorePointStatus,
    val team1ScoreAfter: Int,
    val team2ScoreAfter: Int,
)

internal data class DerivedScore(
    val team1Score: Int,
    val team2Score: Int,
    val servingTeamId: ScoreTeamId?,
    val servingSide: ServingSide?,
    val points: List<DerivedScorePoint>,
    val ignoredPointCount: Int,
    val reviewPointCount: Int,
)

internal data class ScoreRallyRange(
    val coreStartMs: Long,
    val coreEndMs: Long,
    val keepStartMs: Long,
    val keepEndMs: Long,
)

internal data class ScoreMergedRange(val startMs: Long, val endMs: Long)

internal object ScoreReducer {
    private val serveOrder = compareBy<ServeMarker> { it.timestampMs }.thenBy { it.id }
    private val switchOrder = compareBy<SideSwitchMarker> { it.timestampMs }.thenBy { it.id }

    fun seedModelMarkers(
        current: ScoreTracking,
        output: ServingSideOutput?,
        sideSwitchOutput: SideSwitchOutput? = null,
        sideSwitchEnabled: Boolean = true,
    ): ScoreTracking {
        if (output == null && sideSwitchOutput == null && sideSwitchEnabled) return current
        val existingByRally = current.serveMarkers
            .filter { it.rallyId != null }
            .associateBy { it.rallyId }
        var tracking = if (output != null) current.copy(
            serveMarkers = current.serveMarkers.filter { it.origin == ServeMarkerOrigin.MANUAL },
        ) else current
        output?.candidates?.forEach { storedCandidate ->
            // Also repairs cached results from before neural rally recovery existed.
            val candidate = storedCandidate.withNeuralRallyRecovery()
            val id = "serve-${candidate.id}"
            val existing = existingByRally[candidate.id]
            // The user may have supplied a side while the model result was unavailable.
            if (existing?.origin == ServeMarkerOrigin.MANUAL) return@forEach
            val wasCorrected = existing?.modelSide != null && existing.side != existing.modelSide
            if (candidate.verdict == ServingSideVerdict.NOT_SERVE && !wasCorrected) {
                return@forEach
            }
            val modelSide = when (candidate.verdict) {
                ServingSideVerdict.NEAR, ServingSideVerdict.FAR -> candidate.side
                ServingSideVerdict.REVIEW -> ServingSide.REVIEW
                ServingSideVerdict.NOT_SERVE -> ServingSide.REVIEW
            }
            val used = tracking.serveMarkers.any { it.id == id } ||
                tracking.sideSwitchMarkers.any { it.id == id } ||
                id in tracking.removedModelMarkerIds
            if (used) return@forEach
            tracking = tracking.copy(serveMarkers = (tracking.serveMarkers + ServeMarker(
                id = id,
                timestampMs = existing?.timestampMs ?: secondsToMs(candidate.anchor),
                side = if (wasCorrected) checkNotNull(existing).side else modelSide,
                origin = ServeMarkerOrigin.MODEL,
                modelSide = modelSide,
                ignorePreviousPoint = existing?.ignorePreviousPoint == true,
                rallyId = candidate.id,
            )).sortedWith(serveOrder))
        }
        // Saved corrections remain authoritative until a new draft is created by reset.
        // Disabling generation must not erase a previously reviewed automatic marker.
        if (sideSwitchEnabled && sideSwitchOutput != null) {
            sideSwitchOutput.candidates.forEach { candidate ->
                val id = "switch-${candidate.id}"
                val used = tracking.serveMarkers.any { it.id == id } ||
                    tracking.sideSwitchMarkers.any { it.id == id } ||
                    id in tracking.removedModelMarkerIds
                if (!used) {
                    tracking = tracking.copy(
                        sideSwitchMarkers = (tracking.sideSwitchMarkers + SideSwitchMarker(
                            id = id,
                            timestampMs = secondsToMs(candidate.timestamp),
                            origin = ServeMarkerOrigin.MODEL,
                            modelConfidence = candidate.probability,
                            modelEventId = candidate.id,
                            rallyIds = candidate.sourceRangeIds.distinct(),
                        )).sortedWith(switchOrder),
                    )
                }
            }
        }
        return tracking
    }

    fun visibleTracking(
        tracking: ScoreTracking,
        ignoredIntervals: List<IgnoredSourceInterval>,
        excludedRallyIds: Set<String>,
    ): ScoreTracking = tracking.copy(
        serveMarkers = tracking.serveMarkers.filter { marker ->
            ignoredIntervals.none { marker.timestampMs >= it.startMs && marker.timestampMs < it.endMs } &&
                (marker.rallyId == null || marker.rallyId !in excludedRallyIds)
        },
        sideSwitchMarkers = tracking.sideSwitchMarkers.filter { marker ->
            ignoredIntervals.none { marker.timestampMs >= it.startMs && marker.timestampMs < it.endMs }
        },
    )

    fun teamForServingSide(side: ServingSide, sideSwitchCount: Int): ScoreTeamId? {
        if (side == ServingSide.REVIEW) return null
        val switched = abs(sideSwitchCount) % 2 == 1
        return when (side) {
            ServingSide.NEAR -> if (switched) ScoreTeamId.TEAM_2 else ScoreTeamId.TEAM_1
            ServingSide.FAR -> if (switched) ScoreTeamId.TEAM_1 else ScoreTeamId.TEAM_2
            ServingSide.REVIEW -> null
        }
    }

    fun deriveAt(tracking: ScoreTracking, sourceTimestampMs: Long = Long.MAX_VALUE): DerivedScore {
        val context = tracking.contextAt(sourceTimestampMs)
        val setStart = context.sides
        val from = setStart?.timestampMs ?: 0L
        val serves = tracking.serveMarkers.sortedWith(serveOrder)
            .filter { it.timestampMs in from..sourceTimestampMs.coerceAtLeast(0) }
        val switches = tracking.sideSwitchMarkers.filter { it.timestampMs > (setStart?.timestampMs ?: -1L) }
            .sortedWith(switchOrder)
        val corrections = tracking.scoreChanges.filter {
            it.kind == "correction" && it.timestampMs in from..sourceTimestampMs
        }.sortedBy { it.timestampMs }
        var switchIndex = 0
        var correctionIndex = 0
        var team1Score = setStart?.team1Score ?: 0
        var team2Score = setStart?.team2Score ?: 0
        var servingTeam: ScoreTeamId? = null
        var servingSide: ServingSide? = null
        var ignored = 0
        var review = 0
        val points = mutableListOf<DerivedScorePoint>()
        var baseline = setStart
        var firstServe = true
        // A correction replaces the running total without inventing or erasing point history.
        fun applyCorrections(through: Long) {
            while (correctionIndex < corrections.size && corrections[correctionIndex].timestampMs <= through) {
                val change = corrections[correctionIndex++]
                baseline = change
                firstServe = true
                team1Score = change.team1Score
                team2Score = change.team2Score
                servingTeam = null
                servingSide = null
            }
        }
        serves.forEach { serve ->
            applyCorrections(serve.timestampMs)
            while (switchIndex < switches.size && switches[switchIndex].timestampMs <= serve.timestampMs) {
                switchIndex++
            }
            servingSide = serve.side
            servingTeam = teamForServingSide(serve.side, switchIndex + (setStart?.nearTeam ?: 1) - 1)
            if (firstServe) {
                firstServe = false
                val change = baseline
                // An excluded boundary rally may have no remaining serve. Count the next rally normally.
                if (change == null || change.timestampMs == 0L || change.timestampMs == serve.timestampMs ||
                    change.rallyId == null || serve.rallyId == null || change.rallyId == serve.rallyId) return@forEach
            }
            val status = when {
                serve.ignorePreviousPoint -> ScorePointStatus.IGNORED.also { ignored++ }
                servingTeam == null -> ScorePointStatus.REVIEW.also { review++ }
                else -> ScorePointStatus.COUNTED.also {
                    if (servingTeam == ScoreTeamId.TEAM_1) team1Score++ else team2Score++
                }
            }
            points += DerivedScorePoint(
                serve.id, serve.timestampMs, serve.side, servingTeam, status,
                team1Score, team2Score,
            )
        }
        applyCorrections(sourceTimestampMs)
        return DerivedScore(
            team1Score, team2Score, servingTeam, servingSide, points, ignored, review,
        )
    }

    @Suppress("UNUSED_PARAMETER")
    fun scoreBoundaryTimestamp(
        playbackTimestampMs: Long,
        rallyRanges: List<ScoreRallyRange>,
        tracking: ScoreTracking,
        mergedRanges: List<ScoreMergedRange> = emptyList(),
    ): Long {
        val timestamp = playbackTimestampMs.coerceAtLeast(0)
        if (rallyRanges.any { timestamp >= it.coreStartMs && timestamp < it.coreEndMs }) return timestamp
        val serves = (tracking.serveMarkers.map { it.timestampMs } + tracking.scoreChanges.map { it.timestampMs }).sorted()
        val leadingPaddingRange = rallyRanges
            .filter {
            timestamp >= it.keepStartMs && timestamp < it.coreStartMs
            }
            .minByOrNull { it.coreStartMs }
            ?: return timestamp
        if (tracking.scoreChanges.any { it.timestampMs == leadingPaddingRange.coreStartMs }) {
            return leadingPaddingRange.coreStartMs
        }
        val servesInsidePadding = serves.filter {
            it >= leadingPaddingRange.keepStartMs &&
                it < leadingPaddingRange.coreStartMs
        }
        if (servesInsidePadding.any { it <= timestamp }) return timestamp
        return servesInsidePadding.firstOrNull()
            ?: serves.firstOrNull {
                it >= timestamp && it < leadingPaddingRange.coreEndMs
            }
            ?: timestamp
    }

    fun nextMarkerId(prefix: String, tracking: ScoreTracking): String {
        val used = buildSet {
            addAll(tracking.serveMarkers.map { it.id })
            addAll(tracking.sideSwitchMarkers.map { it.id })
            addAll(tracking.removedModelMarkerIds)
        }
        for (index in 1 until 10_000) {
            val candidate = prefix + index.toString().padStart(3, '0')
            if (candidate !in used) return candidate
        }
        return prefix + System.currentTimeMillis()
    }

    fun addServe(tracking: ScoreTracking, timestampMs: Long, side: ServingSide): ScoreTracking {
        if (timestampMs < 0) return tracking
        val marker = ServeMarker(
            nextMarkerId("S", tracking), timestampMs, side, ServeMarkerOrigin.MANUAL,
        )
        return tracking.copy(serveMarkers = (tracking.serveMarkers + marker).sortedWith(serveOrder))
    }

    fun addSideSwitch(tracking: ScoreTracking, timestampMs: Long, rallyId: String? = null): ScoreTracking {
        if (timestampMs < 0) return tracking
        val marker = SideSwitchMarker(nextMarkerId("X", tracking), timestampMs, rallyIds = listOfNotNull(rallyId))
        return tracking.copy(
            sideSwitchMarkers = (tracking.sideSwitchMarkers + marker).sortedWith(switchOrder),
        )
    }

    fun removeServe(tracking: ScoreTracking, markerId: String): ScoreTracking {
        val removed = tracking.serveMarkers.firstOrNull { it.id == markerId }
        return tracking.copy(
            serveMarkers = tracking.serveMarkers.filterNot { it.id == markerId },
            removedModelMarkerIds = when {
                removed?.origin == ServeMarkerOrigin.MODEL -> tracking.removedModelMarkerIds + markerId
                removed?.rallyId != null && tracking.serveMarkers.none { it.id == "serve-${removed.rallyId}" } ->
                    tracking.removedModelMarkerIds + "serve-${removed.rallyId}"
                else -> tracking.removedModelMarkerIds
            },
        )
    }

    fun removeSideSwitch(tracking: ScoreTracking, markerId: String): ScoreTracking {
        val removed = tracking.sideSwitchMarkers.firstOrNull { it.id == markerId }
        return tracking.copy(
            sideSwitchMarkers = tracking.sideSwitchMarkers.filterNot { it.id == markerId },
            removedModelMarkerIds = if (removed?.origin == ServeMarkerOrigin.MODEL) {
                tracking.removedModelMarkerIds + markerId
            } else tracking.removedModelMarkerIds,
        )
    }
}

internal data class PreparedScoreOverlay(
    val tracking: ScoreTracking,
    val rallyRanges: List<ScoreRallyRange>,
    val mergedRanges: List<ScoreMergedRange>,
)

internal data class ScoreOverlaySnapshot(
    val team1Name: String,
    val team1Score: Int,
    val team1ScoreLabel: String,
    val team2Name: String,
    val team2Score: Int,
    val team2ScoreLabel: String,
    val servingTeamId: ScoreTeamId? = null,
    val style: BoardStyle = BoardStyle(),
    val sets: List<Int>? = null,
)

internal data class ScoreOverlayLayout(
    val width: Int,
    val height: Int,
    val team1Width: Int,
    val team2Width: Int,
    val scoreWidth: Int,
    val borderWidth: Int,
    val radius: Int,
    val fontSize: Int,
    val horizontalPadding: Int,
    val setWidth: Int = 0,
    val truncated: Boolean = false,
)

internal data class ScorePointTimelineEntry(
    val serveMarkerId: String,
    val winnerTeamId: ScoreTeamId,
    val teamPointNumber: Int,
)

internal data class ScorePointTimelineSnapshot(
    val points: List<ScorePointTimelineEntry>,
    val opacity: Float,
)

internal data class ScorePointTimelineLayout(
    val startX: Float,
    val team1CenterY: Float,
    val team2CenterY: Float,
    val columnSpacing: Float,
    val circleRadius: Float,
    val lineWidth: Float,
    val fontSize: Float,
)

internal object ScoreOverlay {
    const val BORDER_COLOR = 0xff000000
    const val TEAM_1_COLOR = 0xffd9342b
    const val TEAM_2_COLOR = 0xff2367c9
    const val SCORE_BACKGROUND_COLOR = 0xffffffff
    const val POINT_TEXT_COLOR = 0xffffffff
    const val POINT_TIMELINE_FADE_IN_MS = 250L
    const val POINT_TIMELINE_HOLD_MS = 2_000L
    const val POINT_TIMELINE_FADE_OUT_MS = 350L

    fun prepare(
        scoreTracking: ScoreTracking,
        ignoredIntervals: List<IgnoredSourceInterval>,
        excludedRallyIds: Set<String>,
        rallyRanges: List<ScoreRallyRange>,
        mergedRanges: List<ScoreMergedRange> = emptyList(),
    ) = PreparedScoreOverlay(
        ScoreReducer.visibleTracking(scoreTracking, ignoredIntervals, excludedRallyIds),
        rallyRanges,
        mergedRanges,
    )

    fun snapshot(prepared: PreparedScoreOverlay, sourceTimestampMs: Long): ScoreOverlaySnapshot {
        val boundary = ScoreReducer.scoreBoundaryTimestamp(
            sourceTimestampMs, prepared.rallyRanges, prepared.tracking, prepared.mergedRanges,
        )
        val score = ScoreReducer.deriveAt(prepared.tracking, boundary)
        val context = prepared.tracking.contextAt(boundary)
        return ScoreOverlaySnapshot(
            context.match.team1Name, score.team1Score, formatScore(score.team1Score),
            context.match.team2Name, score.team2Score, formatScore(score.team2Score),
            score.servingTeamId, context.match.style, context.wins.takeIf { context.trackSets && context.match.style.showSets },
        )
    }

    private fun pointRevealTimestamp(
        prepared: PreparedScoreOverlay,
        pointTimestampMs: Long,
    ): Long {
        val containingRange = prepared.rallyRanges
            .filter { pointTimestampMs >= it.keepStartMs && pointTimestampMs < it.keepEndMs }
            .minWithOrNull(
                compareBy<ScoreRallyRange> {
                    if (pointTimestampMs >= it.coreStartMs && pointTimestampMs < it.coreEndMs) 0 else 1
                }.thenBy { abs(it.coreStartMs - pointTimestampMs) },
            ) ?: return pointTimestampMs
        val candidate = containingRange.keepStartMs
        val boundary = ScoreReducer.scoreBoundaryTimestamp(
            candidate,
            prepared.rallyRanges,
            prepared.tracking,
            prepared.mergedRanges,
        )
        return if (boundary >= pointTimestampMs) candidate else pointTimestampMs
    }

    fun pointTimelineSnapshot(
        prepared: PreparedScoreOverlay,
        sourceTimestampMs: Long,
    ): ScorePointTimelineSnapshot {
        val boundary = ScoreReducer.scoreBoundaryTimestamp(
            sourceTimestampMs,
            prepared.rallyRanges,
            prepared.tracking,
            prepared.mergedRanges,
        )
        val score = ScoreReducer.deriveAt(prepared.tracking, boundary)
        val points = score.points.mapNotNull { point ->
            val winner = point.winnerTeamId
            if (point.status != ScorePointStatus.COUNTED || winner == null) null else {
                ScorePointTimelineEntry(
                    point.serveMarkerId,
                    winner,
                    if (winner == ScoreTeamId.TEAM_1) point.team1ScoreAfter else point.team2ScoreAfter,
                )
            }
        }
        val latest = score.points.lastOrNull {
            it.status == ScorePointStatus.COUNTED && it.winnerTeamId != null
        } ?: return ScorePointTimelineSnapshot(points, 0f)
        val age = sourceTimestampMs - pointRevealTimestamp(prepared, latest.timestampMs)
        val holdEnd = POINT_TIMELINE_FADE_IN_MS + POINT_TIMELINE_HOLD_MS
        val fadeOutEnd = holdEnd + POINT_TIMELINE_FADE_OUT_MS
        val opacity = when {
            age < 0 || age >= fadeOutEnd -> 0f
            age < POINT_TIMELINE_FADE_IN_MS -> age.toFloat() / POINT_TIMELINE_FADE_IN_MS.toFloat()
            age < holdEnd -> 1f
            else -> 1f - (age - holdEnd).toFloat() / POINT_TIMELINE_FADE_OUT_MS.toFloat()
        }
        return ScorePointTimelineSnapshot(points, opacity.coerceIn(0f, 1f))
    }

    fun formatScore(score: Int) = max(0, score).toString().padStart(2, '0')

    fun formatTeamLabel(name: String, isServing: Boolean) = if (isServing) "$name 🏐" else name

    fun layout(
        videoWidth: Int,
        videoHeight: Int,
        snapshot: ScoreOverlaySnapshot,
        measureText: (String, Int) -> Float,
    ): ScoreOverlayLayout {
        val shortestEdge = max(1, minOf(videoWidth, videoHeight))
        val rows = snapshot.style.rows
        val limit = floor(videoWidth * .96).toInt()
        val height = minOf((shortestEdge * .064).coerceIn(36.0,76.0) * snapshot.style.size / 100,
            limit * rows / (if (snapshot.sets == null) 5.2 else 6.7)).roundToInt().coerceAtLeast(1)
        val setWidth = snapshot.sets?.let { wins ->
            max((height * .74).roundToInt(), wins.maxOf { measureText(it.toString(), (height * .32).roundToInt()).roundToInt() } + 2)
        } ?: 0
        val borderWidth = if (shortestEdge >= 720) 2 else 1
        val fontSize = (height * 0.39).roundToInt()
        val horizontalPadding = (height * 0.24).roundToInt()
        val scoreWidth = (height * 1.3).roundToInt()
        val minimumTeamWidth = (height * 2.25).roundToInt()
        fun measured(name: String, teamId: ScoreTeamId) = max(
            minimumTeamWidth,
            ceil(measureText(formatTeamLabel(name, snapshot.servingTeamId == teamId), fontSize)).toInt() +
                horizontalPadding * 2,
        )
        val desiredTeam1Width = measured(snapshot.team1Name, ScoreTeamId.TEAM_1)
        val desiredTeam2Width = measured(snapshot.team2Name, ScoreTeamId.TEAM_2)
        val fixed = setWidth + scoreWidth
        val available = (limit - fixed * (3-rows)).coerceAtLeast(2)
        val total = desiredTeam1Width + desiredTeam2Width
        val shared = minOf(available,max(desiredTeam1Width,desiredTeam2Width))
        val team1Width = if (rows == 2) shared else if (total <= available) desiredTeam1Width else
            (available * (desiredTeam1Width.toDouble()/total).coerceIn(.3,.7)).toInt()
        val team2Width = if (rows == 2) shared else if (total <= available) desiredTeam2Width else available-team1Width
        return ScoreOverlayLayout(
            team1Width + fixed + (if (rows == 2) 0 else team2Width + fixed),
            height * rows, team1Width, team2Width, scoreWidth, borderWidth,
            (height * 0.24).roundToInt(), fontSize, horizontalPadding, setWidth,
            team1Width < desiredTeam1Width || team2Width < desiredTeam2Width,
        )
    }

    fun pointTimelineLayout(
        videoWidth: Int,
        videoHeight: Int,
        scoreLayout: ScoreOverlayLayout,
        pointCount: Int,
    ): ScorePointTimelineLayout {
        val availableWidth = max(0, videoWidth - scoreLayout.width).toFloat()
        val normalColumnSpacing = scoreLayout.height * .58f
        val columnSpacing = if (pointCount > 0 && availableWidth > 0f) {
            minOf(normalColumnSpacing, availableWidth)
        } else 0f
        return ScorePointTimelineLayout(
            startX = scoreLayout.width.toFloat(),
            team1CenterY = scoreLayout.height * .28f,
            team2CenterY = scoreLayout.height * .72f,
            columnSpacing = columnSpacing,
            circleRadius = minOf(
                scoreLayout.height * .18f,
                columnSpacing * .36f,
                videoHeight * .04f,
            ),
            lineWidth = max(2f, scoreLayout.borderWidth * 1.5f),
            fontSize = max(1f, minOf(scoreLayout.height * .18f, columnSpacing * .52f)),
        )
    }

    fun visiblePointTimelineEntries(
        videoWidth: Int,
        scoreLayout: ScoreOverlayLayout,
        points: List<ScorePointTimelineEntry>,
    ): List<ScorePointTimelineEntry> {
        val availableWidth = max(0, videoWidth - scoreLayout.width).toFloat()
        if (availableWidth <= 0f || points.isEmpty()) return emptyList()
        val normalColumnSpacing = scoreLayout.height * .58f
        val maximumVisiblePoints = max(1, (availableWidth / normalColumnSpacing).toInt())
        return if (points.size <= maximumVisiblePoints) points else points.takeLast(maximumVisiblePoints)
    }
}

internal fun scoreOverlayDisplaySize(width: Int, height: Int, rotation: Int): Pair<Int, Int> =
    if (Math.floorMod(rotation, 180) == 90) height to width else width to height
