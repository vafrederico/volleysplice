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
    val parts = RecordingTimeline.parts(Uri.parse(seed.sourceUri), seed.durationMs)
    return EditorTimeline(parts.map { part ->
        val fallback = if (parts.size == 1) seed.displayName else part.uri.lastPathSegment?.substringAfterLast('/') ?: "video"
        val name = NativeProjectStore.source(context, part.uri, fallback).name
        readTrackMetadata(context, part.uri, name, part.durationMs)
    })
}

private fun readTrackMetadata(context: Context, uri: Uri, name: String, durationMs: Long): EditorTimeline.Source {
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
        val durationUs = video.getLong(MediaFormat.KEY_DURATION, durationMs * 1000)
        val fps = if (count != null && count > 0 && durationUs > 0) count * 1_000_000.0 / durationUs
            else video.getNumber(MediaFormat.KEY_FRAME_RATE, 0).toDouble()
        val (width, height) = scoreOverlayDisplaySize(video.getInteger(MediaFormat.KEY_WIDTH),
            video.getInteger(MediaFormat.KEY_HEIGHT), video.getInteger(MediaFormat.KEY_ROTATION, 0))
        return EditorTimeline.Source(name, durationMs, fps, width, height,
            audio?.getInteger(MediaFormat.KEY_CHANNEL_COUNT) ?: 0, audio?.getInteger(MediaFormat.KEY_SAMPLE_RATE) ?: 0)
    } finally {
        extractor.release()
    }
}

internal class EditorTimeline(private val sources: List<Source>) {
    data class Source(
        val name: String, val durationMs: Long, val fps: Double, val width: Int,
        val height: Int, val channels: Int, val sampleRate: Int,
    ) {
        val file = name.substringAfterLast('/').substringAfterLast('\\')
    }

    constructor(name: String, durationMs: Long, fps: Double, width: Int, height: Int, channels: Int, sampleRate: Int) :
        this(listOf(Source(name, durationMs, fps, width, height, channels, sampleRate)))

    private val title = sources.first().file.substringBeforeLast('.') + " - Highlights"
    fun filename(format: TimelineFormat) = "$title.${format.extension}"

    private fun escape(value: String) = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("\"", "&quot;").replace("'", "&apos;")

    private data class Media(
        val source: Source, val numerator: Int, val denominator: Int, val length: Long,
        val escaped: String, val assetId: String, val resource: String, val rate: String,
        val video: String, val audio: String, val media: String,
    ) {
        fun frame(seconds: Double) = (seconds * numerator / denominator).roundToLong()
        fun seconds(frames: Long) = frames.toDouble() * denominator / numerator
        fun time(frames: Long) = if (frames == 0L) "0s" else "${frames * denominator}/${numerator}s"
    }

    private fun prepare(index: Int, source: Source): Media = with(source) {
        require(file.isNotEmpty() && file.none { it < ' ' || it == '\uFFFE' || it == '\uFFFF' } &&
            fps in 1.0..240.0 && width > 0 && height > 0 && durationMs > 0 &&
            channels in 0..32 && (channels == 0 || sampleRate > 0)) { "Could not read the recording’s timeline metadata." }
        val base = fps.roundToInt()
        val ntsc = base in listOf(24, 30, 60, 120, 240) && abs(fps - base * 1000.0 / 1001) < abs(fps - base)
        val numerator = if (ntsc) base * 1000 else base
        val denominator = if (ntsc) 1001 else 1
        fun frame(ms: Long) = (ms.toDouble() * numerator / (1000 * denominator)).roundToLong()
        val length = frame(durationMs)
        val url = "file://localhost/" + URLEncoder.encode(file, "UTF-8").replace("+", "%20")
        val escaped = escape(file)
        val assetId = "r${index * 2 + 2}"
        val formatId = "r${index * 2 + 1}"
        val sound = if (channels == 0) "" else """ hasAudio="1" audioSources="1" audioChannels="$channels" audioRate="$sampleRate""""
        val resource = """<format id="$formatId" frameDuration="$denominator/${numerator}s" width="$width" height="$height"/>
<asset id="$assetId" name="$escaped" start="0s" duration="${length * denominator}/${numerator}s" hasVideo="1" format="$formatId"$sound>
<media-rep kind="original-media" src="$url"/>
</asset>"""
        val flag = if (ntsc) "TRUE" else "FALSE"
        val rate = "<rate><timebase>$base</timebase><ntsc>$flag</ntsc></rate>"
        val video = "<samplecharacteristics>$rate<width>$width</width><height>$height</height><anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>"
        val audio = "<samplecharacteristics><samplerate>$sampleRate</samplerate></samplecharacteristics>"
        val sourceAudio = if (channels == 0) "" else "<audio>$audio<channelcount>$channels</channelcount></audio>"
        // OpenShot 4.3 drops later cuts when given ID-only file references.
        val media = """<file id="file-${index + 1}"><name>$escaped</name><pathurl>$url</pathurl>$rate<duration>$length</duration>
<media><video>$video</video>$sourceAudio</media></file>"""
        Media(source, numerator, denominator, length, escaped, assetId, resource, rate, video, audio, media)
    }

    private data class Clip(val file: Media, val first: Long, val limit: Long, val offset: Long, val stop: Long, val indices: List<Int>)

    fun render(format: TimelineFormat, intervals: List<FinalCutInterval>): String {
        require(intervals.isNotEmpty()) { "Include at least one clip to export a timeline." }
        val files = sources.mapIndexed(::prepare)
        val sequence = files.first()
        require(sources.distinctBy { it.file.lowercase() }.size == sources.size) {
            "Give each recording a unique filename and reconnect the originals before exporting a timeline."
        }
        val clips = mutableListOf<Clip>()
        val positions = IntArray(33)
        var elapsed = 0.0
        var cursor = 0L
        var last = 0L
        // Keep trims local to each original. Round cumulative output time at the sequence rate.
        for (interval in intervals) {
            require(interval.startMs >= last && interval.endMs > interval.startMs) { "Check for overlapping or invalid clips." }
            last = interval.endMs
            var origin = 0L
            val before = cursor
            for (file in files) {
                val first = file.frame(maxOf(0L, interval.startMs - origin) / 1000.0)
                val limit = minOf(file.length, file.frame((interval.endMs - origin) / 1000.0))
                origin += file.source.durationMs
                if (limit <= first) continue
                elapsed += file.seconds(limit - first)
                val stop = sequence.frame(elapsed)
                require(stop > cursor) { "A clip is shorter than one timeline frame." }
                val indices = (0..file.source.channels).map { ++positions[it] }
                clips.add(Clip(file, first, limit, cursor, stop, indices))
                cursor = stop
            }
            require(cursor > before) { "A clip is outside the recordings or shorter than one frame." }
        }
        val header = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        val project = escape(title)
        if (format == TimelineFormat.FCPXML) {
            val spine = clips.joinToString("\n") {
                """<asset-clip ref="${it.file.assetId}" name="${it.file.escaped}" offset="${sequence.time(it.offset)}" start="${it.file.time(it.first)}" duration="${sequence.time(it.stop - it.offset)}"/>"""
            }
            return header + """<!DOCTYPE fcpxml>
<fcpxml version="1.9">
<resources>
${files.joinToString("\n") { it.resource }}
</resources>
<library><event name="VolleySplice"><project name="$project">
<sequence format="r1" duration="${sequence.time(cursor)}" tcStart="0s" tcFormat="NDF"><spine>
$spine
</spine></sequence>
</project></event></library>
</fcpxml>
"""
        }

        fun kind(i: Int): String {
            val type = if (i == 0) "video" else "audio"
            return "<mediatype>$type</mediatype><trackindex>${maxOf(1, i)}</trackindex>"
        }
        fun track(i: Int): String {
            val items = clips.mapIndexed { index, (file, first, limit, offset, stop, indices) ->
                val channels = file.source.channels
                if (i > channels) return@mapIndexed ""
                val number = index + 1
                val links = if (channels == 0) "" else (0..channels).joinToString("") { t ->
                    "<link><linkclipref>clip-$number-$t</linkclipref>${kind(t)}<clipindex>${indices[t]}</clipindex></link>"
                }
                """<clipitem id="clip-$number-$i"><name>${file.escaped}</name><duration>${file.length}</duration>${file.rate}
<start>$offset</start><end>$stop</end><in>$first</in><out>$limit</out>
${file.media}<sourcetrack>${kind(i)}</sourcetrack>$links</clipitem>"""
            }.joinToString("\n")
            return "<track>\n$items\n</track>"
        }
        val channels = clips.maxOf { it.file.source.channels }
        val audio = clips.firstOrNull { it.file.source.channels > 0 }?.file?.audio.orEmpty()
        val tracks = (1..channels).joinToString("\n") { track(it) }
        val audioTracks = if (channels == 0) "" else "<audio><format>$audio</format>$tracks</audio>"
        return header + """<!DOCTYPE xmeml>
<xmeml version="4"><sequence><name>$project</name><duration>$cursor</duration>${sequence.rate}
<media><video><format>${sequence.video}</format>${track(0)}</video>
$audioTracks
</media></sequence></xmeml>
"""
    }
}
