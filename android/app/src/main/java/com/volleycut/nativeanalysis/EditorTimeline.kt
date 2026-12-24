package com.volleycut.nativeanalysis

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import java.net.URLEncoder
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.roundToLong

internal enum class TimelineFormat(val extension: String) { XML("xml"), FCPXML("fcpxml") }

internal fun readTimelineSource(context: Context, seed: EditorSeed): EditorTimeline {
    val uri = Uri.parse(seed.sourceUri)
    val extractor = MediaExtractor()
    try {
        extractor.setDataSource(context, uri, null)
        val tracks = (0 until extractor.trackCount).map(extractor::getTrackFormat)
        fun track(type: String) = tracks.firstOrNull { it.getString(MediaFormat.KEY_MIME)?.startsWith(type) == true }
        val video = requireNotNull(track("video/")) { "The recording has no video track." }
        val audio = track("audio/")
        // KEY_FRAME_RATE is often rounded to an integer by the MP4 extractor.
        val count = MediaMetadataRetriever().use {
            it.setDataSource(context, uri)
            it.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toLongOrNull()
        }
        val durationUs = video.getLong(MediaFormat.KEY_DURATION, seed.durationMs * 1000)
        val fps = if (count != null && count > 0 && durationUs > 0) count * 1_000_000.0 / durationUs
            else video.getNumber(MediaFormat.KEY_FRAME_RATE, 0).toDouble()
        val (width, height) = scoreOverlayDisplaySize(seed.width, seed.height, seed.rotation)
        return EditorTimeline(seed.displayName, seed.durationMs, fps, width, height,
            audio?.getInteger(MediaFormat.KEY_CHANNEL_COUNT) ?: 0, audio?.getInteger(MediaFormat.KEY_SAMPLE_RATE) ?: 0)
    } finally {
        extractor.release()
    }
}

internal class EditorTimeline(
    name: String, private val durationMs: Long, private val fps: Double,
    private val width: Int, private val height: Int, private val channels: Int, private val sampleRate: Int,
) {
    private val file = name.substringAfterLast('/').substringAfterLast('\\')
    private val title = file.substringBeforeLast('.') + " - Highlights"
    fun filename(format: TimelineFormat) = "$title.${format.extension}"

    private fun escape(value: String) = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("\"", "&quot;").replace("'", "&apos;")

    private data class Clip(val first: Long, val limit: Long, val offset: Long, val stop: Long)

    fun render(format: TimelineFormat, intervals: List<FinalCutInterval>): String {
        require(file.isNotEmpty() && file.none { it < ' ' || it == '\uFFFE' || it == '\uFFFF' } &&
            fps in 1.0..240.0 && width > 0 && height > 0 && durationMs > 0 &&
            channels in 0..32 && (channels == 0 || sampleRate > 0)) { "Could not read the recording’s timeline metadata." }
        require(intervals.isNotEmpty()) { "Include at least one clip to export a timeline." }
        val base = fps.roundToInt()
        val ntsc = base in listOf(24, 30, 60, 120, 240) && abs(fps - base * 1000.0 / 1001) < abs(fps - base)
        val numerator = if (ntsc) base * 1000 else base
        val denominator = if (ntsc) 1001 else 1
        fun frame(ms: Long) = (ms.toDouble() * numerator / (1000 * denominator)).roundToLong()
        val length = frame(durationMs)
        var cursor = 0L
        var last = 0L
        val clips = intervals.map {
            val first = frame(it.startMs)
            val limit = minOf(length, frame(it.endMs))
            require(first >= last && limit > first) { "Check for overlapping clips or clips shorter than one frame." }
            val offset = cursor
            cursor += limit - first
            last = limit
            Clip(first, limit, offset, cursor)
        }
        val url = "file://localhost/" + URLEncoder.encode(file, "UTF-8").replace("+", "%20")
        val header = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        val escaped = escape(file)
        val project = escape(title)
        if (format == TimelineFormat.FCPXML) {
            fun time(frames: Long) = if (frames == 0L) "0s" else "${frames * denominator}/$numerator" + "s"
            val audio = if (channels == 0) "" else """ hasAudio="1" audioSources="1" audioChannels="$channels" audioRate="$sampleRate""""
            val spine = clips.joinToString("\n") {
                """<asset-clip ref="r2" name="$escaped" offset="${time(it.offset)}" start="${time(it.first)}" duration="${time(it.limit - it.first)}"/>"""
            }
            return header + """<!DOCTYPE fcpxml>
<fcpxml version="1.9">
<resources>
<format id="r1" frameDuration="${time(1)}" width="$width" height="$height"/>
<asset id="r2" name="$escaped" start="0s" duration="${time(length)}" hasVideo="1" format="r1"$audio>
<media-rep kind="original-media" src="$url"/>
</asset>
</resources>
<library><event name="VolleySplice"><project name="$project">
<sequence format="r1" duration="${time(cursor)}" tcStart="0s" tcFormat="NDF"><spine>
$spine
</spine></sequence>
</project></event></library>
</fcpxml>
"""
        }

        val flag = if (ntsc) "TRUE" else "FALSE"
        val rate = "<rate><timebase>$base</timebase><ntsc>$flag</ntsc></rate>"
        val video = "<samplecharacteristics>$rate<width>$width</width><height>$height</height><anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>"
        val audio = "<samplecharacteristics><samplerate>$sampleRate</samplerate></samplecharacteristics>"
        val sourceAudio = if (channels == 0) "" else "<audio>$audio<channelcount>$channels</channelcount></audio>"
        // OpenShot 4.3 drops later cuts when given ID-only file references.
        val media = """<file id="file-1"><name>$escaped</name><pathurl>$url</pathurl>$rate<duration>$length</duration>
<media><video>$video</video>$sourceAudio</media></file>"""
        fun kind(i: Int): String {
            val type = if (i == 0) "video" else "audio"
            return "<mediatype>$type</mediatype><trackindex>${maxOf(1, i)}</trackindex>"
        }
        fun track(i: Int): String {
            val items = clips.mapIndexed { index, (first, limit, offset, stop) ->
                val number = index + 1
                val links = if (channels == 0) "" else (0..channels).joinToString("") { t ->
                    "<link><linkclipref>clip-$number-$t</linkclipref>${kind(t)}<clipindex>$number</clipindex></link>"
                }
                """<clipitem id="clip-$number-$i"><name>$escaped</name><duration>$length</duration>$rate
<start>$offset</start><end>$stop</end><in>$first</in><out>$limit</out>
$media<sourcetrack>${kind(i)}</sourcetrack>$links</clipitem>"""
            }.joinToString("\n")
            return "<track>\n$items\n</track>"
        }
        val tracks = (1..channels).joinToString("\n") { track(it) }
        val audioTracks = if (channels == 0) "" else "<audio><format>$audio</format>$tracks</audio>"
        return header + """<!DOCTYPE xmeml>
<xmeml version="4"><sequence><name>$project</name><duration>$cursor</duration>$rate
<media><video><format>$video</format>${track(0)}</video>
$audioTracks
</media></sequence></xmeml>
"""
    }
}
