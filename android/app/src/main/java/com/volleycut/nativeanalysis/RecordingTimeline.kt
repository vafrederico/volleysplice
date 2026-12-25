package com.volleycut.nativeanalysis

import android.content.Context
import android.net.Uri
import org.json.JSONArray
import org.json.JSONObject
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import com.volleycut.nativeanalysis.AnalysisTypes.*

internal enum class RecordingStart(val wire: String) {
    SET("set"), MATCH("match");
    companion object {
        fun parse(value: String?) = value?.let { raw -> entries.first { it.wire == raw } }
    }
}

/** A persisted list of document URIs and offsets. No media is written during import. */
internal data class Recording(val uri: Uri, val startMs: Long, val durationMs: Long, val startMode: RecordingStart? = null) {
    val endMs get() = startMs + durationMs

    fun window(window: AnalysisWindow): AnalysisWindow? {
        val start = maxOf(0.0, window.start() - startMs / 1000.0)
        val end = minOf(durationMs / 1000.0, window.end() - startMs / 1000.0)
        return if (end > start) AnalysisWindow(start, end) else null
    }
}

/** Portable source identity. Never put a device URI in an exported project. */
internal data class RecordingIdentity(
    val name: String, val sampledFingerprint: String, val durationMs: Long,
    val startMode: RecordingStart? = null, val redactedFingerprint: String? = null,
) {
    init {
        require(name.isNotBlank() && name.none { it == '/' || it == '\\' || it == '\u0000' })
        require(sampledFingerprint.matches(fingerprintPattern) && durationMs > 0)
        require(redactedFingerprint == null || redactedFingerprint.matches(fingerprintPattern))
    }

    // DocumentsUI can return the original MP4 with location boxes masked.
    fun matches(fingerprint: String?) = fingerprint != null &&
        (fingerprint == sampledFingerprint || fingerprint == redactedFingerprint)

    companion object {
        private val fingerprintPattern = Regex("sampled-sha256-v1:[0-9a-f]{64}")
        fun read(source: JSONObject, duration: Double? = null): List<RecordingIdentity> {
            if (!source.has("recordings")) return emptyList()
            val array = source.getJSONArray("recordings")
            require(array.length() >= 2) { "Invalid recording list" }
            val result = List(array.length()) { i ->
                val item = array.getJSONObject(i)
                val ms = item.get("durationMs") as Number
                require(ms.toDouble() == ms.toLong().toDouble())
                val mode = if (item.has("startMode")) RecordingStart.parse(item.get("startMode") as String) else null
                require(i != 0 || mode == null)
                RecordingIdentity(item.get("name") as String, item.get("sampledFingerprint") as String, ms.toLong(), mode,
                    if (item.has("redactedFingerprint")) item.get("redactedFingerprint") as String else null)
            }
            if (duration != null) require(kotlin.math.abs(result.sumOf { it.durationMs.toDouble() } - duration * 1000) <= result.size) {
                "Recording durations do not match the project."
            }
            return result
        }
    }
}

internal fun JSONObject.putRecordings(items: List<RecordingIdentity>) {
    if (items.isNotEmpty()) put("recordings", JSONArray().apply {
        items.forEach { item -> put(JSONObject().put("name", item.name)
            .put("sampledFingerprint", item.sampledFingerprint).put("redactedFingerprint", item.redactedFingerprint)
            .put("durationMs", item.durationMs).put("startMode", item.startMode?.wire)) }
    })
}

internal object RecordingTimeline {
    fun identities(context: Context, uri: Uri): List<RecordingIdentity> = parts(uri).map { clip ->
        val source = NativeProjectStore.source(context, clip.uri, clip.uri.lastPathSegment?.substringAfterLast('/') ?: "video")
        val fingerprint = requireNotNull(ModelFeedbackExporter.sourceFingerprint(context, source)) {
            "Cannot verify ${source.name}. Re-link the original recordings."
        }
        RecordingIdentity(source.name, fingerprint, clip.durationMs, clip.startMode)
    }

    fun relink(context: Context, uris: List<Uri>, expected: List<RecordingIdentity>): Uri {
        require(uris.size == expected.size) { "Choose all ${expected.size} original videos together." }
        val available = uris.map { uri ->
            val source = NativeProjectStore.source(context, uri, "video")
            uri to ModelFeedbackExporter.sourceFingerprint(context, source)
        }.toMutableList()
        return create(context, expected.map { entry ->
            val match = available.indexOfFirst { entry.matches(it.second) }
            require(match >= 0) { "Missing original recording: ${entry.name}" }
            available.removeAt(match).first
        }, expected.map { it.startMode })
    }

    private const val SCHEME = "volleysplice-recordings"
    fun isPlaylist(uri: Uri) = uri.scheme == SCHEME
    fun isPlaylist(uri: String) = uri.startsWith("$SCHEME://")
    fun create(context: Context, uris: List<Uri>, starts: List<RecordingStart?> = emptyList()): Uri {
        val engine = AnalysisEngine(context)
        val builder = Uri.Builder().scheme(SCHEME).authority("local")
        for ((index, uri) in uris.withIndex()) {
            if (index > 0) starts.getOrNull(index)?.let { builder.appendQueryParameter("start$index", it.wire) }
            val duration = secondsToMs(engine.probe(uri).durationSeconds())
            builder.appendPath(duration.toString()).appendPath(uri.toString())
        }
        return builder.build()
    }

    fun parts(uri: Uri, durationMs: Long = 0): List<Recording> {
        if (!isPlaylist(uri)) return listOf(Recording(uri, 0, durationMs))
        var cursor = 0L
        val paths = uri.pathSegments
        require(paths.size >= 4 && paths.size % 2 == 0)
        return paths.chunked(2).mapIndexed { index, (duration, source) ->
            val mode = if (index > 0) RecordingStart.parse(uri.getQueryParameter("start$index")) else null
            val item = Recording(Uri.parse(source), cursor, duration.toLong(), mode)
            require(item.durationMs > 0 && item.uri.scheme in listOf("content", "file"))
            cursor = Math.addExact(cursor, item.durationMs)
            item
        }
    }

    fun probe(context: Context, uri: Uri): MediaInfo {
        val parts = parts(uri)
        val engine = AnalysisEngine(context)
        val media = parts.map { engine.probe(it.uri) }
        val first = media.first()
        return MediaInfo(parts.last().endMs / 1000.0, first.width(), first.height(),
            first.rotation(), first.videoMime(), media.firstNotNullOfOrNull { it.audioMime() })
    }
}

internal fun List<Recording>.load(player: Player, position: Long = 0) {
    val index = indexOfLast { it.startMs <= position }.coerceAtLeast(0)
    player.setMediaItems(map { MediaItem.fromUri(it.uri) }, index, position - this[index].startMs)
}
internal fun List<Recording>.position(player: Player): Long =
    this[player.currentMediaItemIndex].startMs + player.currentPosition

internal fun List<Recording>.seek(player: Player, position: Long) {
    val index = indexOfLast { it.startMs <= position }.coerceAtLeast(0)
    player.seekTo(index, position - this[index].startMs)
}
