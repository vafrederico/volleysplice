package com.volleycut.nativeanalysis

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import androidx.annotation.OptIn
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.CanvasOverlay
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToInt

internal data class ScoreExportSnapshot(
    val render: Boolean,
    val renderPointTimeline: Boolean = true,
    val fadeScoreOverlay: Boolean = false,
    val scoreTracking: ScoreTracking,
    val ignoredIntervals: List<IgnoredSourceInterval>,
    val excludedRallyIds: Set<String>,
    val rallyRanges: List<ScoreRallyRange>,
    val mergedRanges: List<ScoreMergedRange> = emptyList(),
) {
    val prepared: PreparedScoreOverlay by lazy {
        ScoreOverlay.prepare(
            scoreTracking,
            ignoredIntervals,
            excludedRallyIds,
            rallyRanges,
            mergedRanges,
        )
    }
}

internal fun scoreOverlaySourceTimestampMs(
    sourceStartMs: Long,
    compositionStartUs: Long,
    presentationTimeUs: Long,
): Long = sourceStartMs + ((presentationTimeUs - compositionStartUs) / 1_000L).coerceAtLeast(0)

internal object ScoreExportSnapshotJson {
    fun encode(value: ScoreExportSnapshot) = JSONObject().apply {
        put("render", value.render)
        put("renderPointTimeline", value.renderPointTimeline)
        put("fadeScoreOverlay", value.fadeScoreOverlay)
        put("scoreTracking", ScoreTrackingJson.encode(value.scoreTracking))
        put("ignoredIntervals", JSONArray().apply {
            value.ignoredIntervals.forEach { put(JSONObject().apply {
                put("id", it.id)
                put("startMs", it.startMs)
                put("endMs", it.endMs)
                put("reason", it.reason)
            }) }
        })
        put("excludedRallyIds", JSONArray(value.excludedRallyIds.sorted()))
        put("rallyRanges", JSONArray().apply {
            value.rallyRanges.forEach { put(JSONObject().apply {
                put("coreStartMs", it.coreStartMs)
                put("coreEndMs", it.coreEndMs)
                put("keepStartMs", it.keepStartMs)
                put("keepEndMs", it.keepEndMs)
            }) }
        })
        put("mergedRanges", JSONArray().apply {
            value.mergedRanges.forEach { put(JSONObject().apply {
                put("startMs", it.startMs)
                put("endMs", it.endMs)
            }) }
        })
    }.toString()

    fun decode(value: String, durationMs: Long): ScoreExportSnapshot? = runCatching {
        val json = JSONObject(value)
        val tracking = ScoreTrackingJson.decode(json.getJSONObject("scoreTracking"), durationMs)
            ?: return null
        val ignored = json.getJSONArray("ignoredIntervals")
        val excluded = json.getJSONArray("excludedRallyIds")
        val ranges = json.getJSONArray("rallyRanges")
        val merged = json.optJSONArray("mergedRanges") ?: JSONArray()
        ScoreExportSnapshot(
            render = json.optBoolean("render") && tracking.enabled,
            renderPointTimeline = json.optBoolean("renderPointTimeline", true),
            fadeScoreOverlay = json.optBoolean("fadeScoreOverlay", false),
            scoreTracking = tracking,
            ignoredIntervals = List(ignored.length()) { index -> ignored.getJSONObject(index).let {
                IgnoredSourceInterval(
                    it.getString("id"), it.getLong("startMs"), it.getLong("endMs"),
                    it.getString("reason"),
                )
            } },
            excludedRallyIds = buildSet { repeat(excluded.length()) { add(excluded.getString(it)) } },
            rallyRanges = List(ranges.length()) { index -> ranges.getJSONObject(index).let {
                ScoreRallyRange(
                    it.getLong("coreStartMs"), it.getLong("coreEndMs"),
                    it.getLong("keepStartMs"), it.getLong("keepEndMs"),
                )
            } },
            mergedRanges = List(merged.length()) { index -> merged.getJSONObject(index).let {
                ScoreMergedRange(it.getLong("startMs"), it.getLong("endMs"))
            } },
        )
    }.getOrNull()
}

@OptIn(UnstableApi::class)
internal class ScoreCanvasOverlay(
    private val snapshot: ScoreExportSnapshot,
    private val sourceStartMs: Long,
    private val compositionStartUs: Long,
) : CanvasOverlay(true) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)

    internal fun sourceTimestampMs(presentationTimeUs: Long): Long =
        scoreOverlaySourceTimestampMs(sourceStartMs, compositionStartUs, presentationTimeUs)

    override fun onDraw(canvas: Canvas, presentationTimeUs: Long) {
        canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
        if (!snapshot.render) return
        val sourceTimeMs = sourceTimestampMs(presentationTimeUs)
        val score = ScoreOverlay.snapshot(snapshot.prepared, sourceTimeMs)
        val timeline = ScoreOverlay.pointTimelineSnapshot(snapshot.prepared, sourceTimeMs)
        paint.typeface = android.graphics.Typeface.create(android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD)
        val layout = ScoreOverlay.layout(canvas.width, canvas.height, score) { text, fontSize ->
            paint.textSize = fontSize.toFloat()
            paint.measureText(text)
        }
        val inset = layout.borderWidth / 2f
        val scoreLayer = canvas.saveLayerAlpha(
            0f, 0f, layout.width.toFloat(), layout.height.toFloat(),
            ((if (snapshot.fadeScoreOverlay) timeline.opacity else 1f) * 255).roundToInt(),
        )
        val path = bottomRightRoundedPath(
            layout.width.toFloat(), layout.height.toFloat(), layout.radius.toFloat(), inset,
        )
        canvas.save()
        canvas.clipPath(path)
        val row = layout.copy(height = layout.height / score.style.rows)
        var left = 0f
        fun cell(text: String, width: Int, color: Int, metrics: ScoreOverlayLayout) {
            drawCell(canvas, left, width, row.height, score.style.color(color))
            drawText(canvas, text, left, width, metrics, score.style.color(color + 1).toInt())
            left += width
        }
        for (i in 0..1) {
            if (i == 1 && score.style.rows == 2) {
                canvas.translate(0f,row.height.toFloat())
                left = 0f
            }
            val team = if (i == 0) ScoreTeamId.TEAM_1 else ScoreTeamId.TEAM_2
            cell(ScoreOverlay.formatTeamLabel(if (i == 0) score.team1Name else score.team2Name, score.servingTeamId == team),
                if (i == 0) row.team1Width else row.team2Width, i*2, row)
            score.sets?.let { cell(it[i].toString(), row.setWidth, 4, row.copy(horizontalPadding=0,fontSize=(row.fontSize*.82).roundToInt())) }
            cell(if (i == 0) score.team1ScoreLabel else score.team2ScoreLabel, row.scoreWidth, 6, row.copy(horizontalPadding=0))
        }
        canvas.restore()
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = layout.borderWidth.toFloat()
        paint.color = Color.BLACK
        canvas.drawPath(path, paint)
        paint.style = Paint.Style.FILL
        canvas.restoreToCount(scoreLayer)
        if (snapshot.renderPointTimeline) {
            drawPointTimeline(canvas, layout, timeline, score.style)
        }
    }

    private fun drawPointTimeline(
        canvas: Canvas,
        scoreLayout: ScoreOverlayLayout,
        timeline: ScorePointTimelineSnapshot,
        style: BoardStyle,
    ) {
        if (timeline.points.isEmpty() || timeline.opacity <= 0f) return
        val visiblePoints = ScoreOverlay.visiblePointTimelineEntries(
            canvas.width,
            scoreLayout,
            timeline.points,
        )
        if (visiblePoints.isEmpty()) return
        val layout = ScoreOverlay.pointTimelineLayout(
            canvas.width,
            canvas.height,
            scoreLayout,
            visiblePoints.size,
        )
        if (layout.columnSpacing <= 0f || layout.circleRadius <= 0f) return
        // Paint.color also writes alpha, so apply the fade to the composed rails and text.
        val layer = canvas.saveLayerAlpha(
            layout.startX, 0f, canvas.width.toFloat(), scoreLayout.height.toFloat(),
            (timeline.opacity * 255).roundToInt().coerceIn(0, 255),
        )
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = layout.lineWidth
        listOf(
            Triple(ScoreTeamId.TEAM_1, layout.team1CenterY, style.teamColor(ScoreTeamId.TEAM_1)),
            Triple(ScoreTeamId.TEAM_2, layout.team2CenterY, style.teamColor(ScoreTeamId.TEAM_2)),
        ).forEach { (teamId, y, color) ->
            val lastPointIndex = visiblePoints.indexOfLast { it.winnerTeamId == teamId }
            if (lastPointIndex < 0) return@forEach
            val lastX = layout.startX + layout.columnSpacing * (lastPointIndex + .5f)
            paint.color = color.toInt()
            canvas.drawLine(layout.startX, y, lastX, y, paint)
        }
        paint.textAlign = Paint.Align.CENTER
        paint.textSize = layout.fontSize
        visiblePoints.forEachIndexed { index, point ->
            val x = layout.startX + layout.columnSpacing * (index + .5f)
            val y = if (point.winnerTeamId == ScoreTeamId.TEAM_1) {
                layout.team1CenterY
            } else layout.team2CenterY
            paint.style = Paint.Style.FILL
            paint.color = style.teamColor(point.winnerTeamId).toInt()
            canvas.drawCircle(x, y, layout.circleRadius, paint)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = layout.lineWidth
            paint.color = ScoreOverlay.BORDER_COLOR.toInt()
            canvas.drawCircle(x, y, layout.circleRadius, paint)
            paint.style = Paint.Style.FILL
            paint.color = style.teamText(point.winnerTeamId).toInt()
            val baseline = y - (paint.ascent() + paint.descent()) / 2f
            canvas.drawText(point.teamPointNumber.toString(), x, baseline, paint)
        }
        canvas.restoreToCount(layer)
    }

    private fun drawCell(canvas: Canvas, left: Float, width: Int, height: Int, color: Long) {
        paint.style = Paint.Style.FILL
        paint.color = color.toInt()
        canvas.drawRect(left, 0f, left + width, height.toFloat(), paint)
    }

    private fun drawText(
        canvas: Canvas,
        raw: String,
        left: Float,
        width: Int,
        layout: ScoreOverlayLayout,
        color: Int,
    ) {
        paint.color = color
        paint.textSize = layout.fontSize.toFloat()
        paint.textAlign = Paint.Align.CENTER
        val maximum = (width - layout.horizontalPadding * 2).coerceAtLeast(1).toFloat()
        val ball = " 🏐"
        val text = if (raw.endsWith(ball)) {
            ellipsize(raw.removeSuffix(ball), maximum - paint.measureText(ball)) + ball
        } else ellipsize(raw, maximum)
        val baseline = layout.height / 2f - (paint.ascent() + paint.descent()) / 2f
        canvas.save()
        canvas.clipRect(left, 0f, left + width, layout.height.toFloat())
        canvas.drawText(text, left + width / 2f, baseline, paint)
        canvas.restore()
    }

    private fun ellipsize(value: String, maximum: Float): String {
        if (maximum <= 0f) return ""
        if (paint.measureText(value) <= maximum) return value
        val suffix = "\u2026"
        var end = value.length
        while (end > 0 && paint.measureText(value.substring(0, end) + suffix) > maximum) {
            end = Character.offsetByCodePoints(value, end, -1)
        }
        return value.substring(0, end) + suffix
    }

    private fun bottomRightRoundedPath(
        width: Float,
        height: Float,
        radius: Float,
        inset: Float,
    ) = Path().apply {
        val right = width - inset
        val bottom = height - inset
        moveTo(inset, inset)
        lineTo(right, inset)
        lineTo(right, bottom - radius)
        quadTo(right, bottom, right - radius, bottom)
        lineTo(inset, bottom)
        close()
    }
}
