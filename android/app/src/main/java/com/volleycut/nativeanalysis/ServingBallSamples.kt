package com.volleycut.nativeanalysis

import android.content.Context
import android.media.MediaExtractor
import android.net.Uri
import com.volleycut.video.Mp4ContainerSource
import com.volleycut.video.Mp4SampleReader
import java.io.Closeable
import java.io.IOException
import java.nio.ByteBuffer

/** Seekable video input for ball windows. Use the rally scan's timestamps whenever possible. */
internal class ServingBallSamples private constructor(
    private val movie: Mp4ContainerSource?,
    private val extractor: MediaExtractor?,
) : Closeable {
    private val reader = movie?.let { Mp4SampleReader(it.channel(), it.track()) }

    companion object {
        fun open(context: Context, uri: Uri, mime: String?): ServingBallSamples {
            val movie = Mp4ContainerSource.tryOpenVideo(context, uri, mime)
            if (movie != null) return ServingBallSamples(movie, null)
            // MediaExtractor handles other containers such as VP9 in Matroska.
            val source = MediaExtractor()
            try {
                source.setDataSource(context, uri, null)
                source.selectTrack(NativeVideoDecoder.findTrack(source, "video/"))
                return ServingBallSamples(null, source)
            } catch (failure: Throwable) {
                source.release()
                throw failure
            }
        }
    }

    fun presentationTimes(cancelled: () -> Boolean): LongArray {
        movie?.let { return it.track().sortedPresentationUs() }
        val source = checkNotNull(extractor)
        var pts = LongArray(4096)
        var count = 0
        while (source.sampleTrackIndex >= 0) {
            if (cancelled()) throw IOException("Serving analysis cancelled")
            if (count == pts.size) pts = pts.copyOf(count * 2)
            pts[count++] = source.sampleTime
            if (!source.advance()) break
        }
        return pts.copyOf(count).also { it.sort() }
    }

    fun seek(timeUs: Long) {
        if (reader != null) {
            reader.seekToSample(checkNotNull(movie).track().findPreviousSyncIndex(timeUs))
        } else {
            checkNotNull(extractor).seekTo(maxOf(0L, timeUs), MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        }
    }

    fun sampleTimeUs(): Long = reader?.sampleTimeUs() ?: checkNotNull(extractor).sampleTime
    fun codecFlags(): Int = extractor?.let { CodecThreading.codecInputFlags(it.sampleFlags) } ?: 0
    fun readSampleData(data: ByteBuffer): Int =
        reader?.readSampleData(data, 0) ?: checkNotNull(extractor).readSampleData(data, 0)

    fun advance(): Boolean = reader?.advance() ?: checkNotNull(extractor).advance()

    override fun close() {
        try {
            reader?.close()
        } finally {
            movie?.close()
            extractor?.release()
        }
    }
}
