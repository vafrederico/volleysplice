package com.volleycut.nativeanalysis

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.ImageFormat
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import com.volleycut.video.AnalysisVideoDecoder
import com.volleycut.video.DecodedVideoColor
import com.volleycut.video.NativeYuvArea
import com.volleycut.video.NearestFrameSelection
import java.io.Closeable
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.abs
import kotlin.math.round
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/** One sparse 10 Hz decode feeds both trajectory windows, including their triplet context. */
internal object ServingBallVideo {
    private const val W = 512
    private const val H = 288
    private const val SIZE = W * H
    private const val RING = 12

    /** The input slots advance even on frames that cross a gap and cannot form a triplet. */
    internal class PendingTriplets {
        private val jobs = ArrayDeque<Pair<Int, Future<*>>>()

        fun add(endIndex: Int, job: Future<*>) {
            jobs.addLast(endIndex to job)
        }

        fun beforeWrite(index: Int) {
            val overwritten = index - RING
            while (jobs.isNotEmpty() && jobs.first().first - 2 <= overwritten) {
                jobs.removeFirst().second.get()
            }
        }

        fun finish() = jobs.forEach { it.second.get() }
    }

    fun ticks(starts: DoubleArray, window: AnalysisTypes.AnalysisWindow): IntArray {
        val wanted = sortedSetOf<Int>()
        for (anchor in starts) {
            val center = round(anchor * 10.0).toInt()
            for (tick in center - 6..center + 21) {
                if (tick / 10.0 >= window.start() && tick / 10.0 < window.end()) wanted.add(tick)
            }
        }
        return wanted.toIntArray()
    }

    private fun format(ctx: Context, uri: Uri): MediaFormat {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(ctx, uri, null)
            return extractor.getTrackFormat(NativeVideoDecoder.findTrack(extractor, "video/")).apply {
                check(getInteger(MediaFormat.KEY_ROTATION, 0) == 0)
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
                setInteger(MediaFormat.KEY_OPERATING_RATE, 240)
                setInteger(MediaFormat.KEY_PRIORITY, 1)
            }
        } finally { extractor.release() }
    }

    // Resize the three visible planes with bilinear filtering. Gather every
    // other byte for interleaved UV planes without assuming NV12 vs NV21.
    private class Pixels : Closeable {
        val planes = Array(3) { ByteBuffer.allocateDirect(SIZE) }
        val targets = Array(3) { Mat(H, W, CvType.CV_8UC1, planes[it]) }
        val offsets = IntArray(SIZE) { it }
        val size = Size(W.toDouble(), H.toDouble())
        val unpacked = Mat()
        val map = Mat()
        val empty = Mat()

        private fun resize(plane: Image.Plane, left: Int, top: Int, w: Int, h: Int, dest: Mat) {
            val step = plane.pixelStride
            val row = plane.rowStride
            val width = (w - 1) * step + 1
            val b = plane.buffer.duplicate()
            b.position(b.position() + top * row + left * step)
            check(b.isDirect && b.remaining() >= (h - 1) * row + width)
            val source = Mat(h, width, CvType.CV_8UC1, b.slice(), row.toLong())
            try {
                if (step == 1) {
                    Imgproc.resize(source, dest, size, 0.0, 0.0, Imgproc.INTER_LINEAR)
                } else {
                    check(step == 2)
                    if (map.cols() != w || map.rows() != h) {
                        map.create(h, w, CvType.CV_16SC2)
                        val xy = ShortArray(h * w * 2)
                        for (y in 0 until h) for (x in 0 until w) {
                            val p = (y * w + x) * 2
                            xy[p] = (x * step).toShort()
                            xy[p + 1] = y.toShort()
                        }
                        map.put(0, 0, xy)
                    }
                    Imgproc.remap(source, unpacked, map, empty, Imgproc.INTER_NEAREST)
                    Imgproc.resize(unpacked, dest, size, 0.0, 0.0, Imgproc.INTER_LINEAR)
                }
            } finally { source.release() }
        }

        fun convert(image: Image, tables: IntArray, dest: ByteArray) {
            val r = image.cropRect
            check(image.format == ImageFormat.YUV_420_888 && r.width() * 9 == r.height() * 16)
            val p = image.planes
            resize(p[0], r.left, r.top, r.width(), r.height(), targets[0])
            for (i in 1..2) resize(p[i], r.left / 2, r.top / 2, r.width() / 2, r.height() / 2, targets[i])
            NativeYuvArea.yuvPointToBgr(
                planes[0], W, 1, SIZE, planes[1], W, 1, SIZE, planes[2], W, 1, SIZE,
                offsets, offsets, offsets, tables, dest
            )
        }

        override fun close() {
            for (m in targets) m.release()
            map.release()
            empty.release()
            unpacked.release()
        }
    }

    internal fun selectFrames(
        sortedUs: LongArray,
        ticks: IntArray,
        window: AnalysisTypes.AnalysisWindow,
    ): LongArray {
        fun lowerBound(seconds: Double): Int {
            var lo = 0
            var hi = sortedUs.size
            while (lo < hi) {
                val mid = lo + (hi - lo) / 2
                if (sortedUs[mid] < seconds * 1e6) lo = mid + 1 else hi = mid
            }
            return lo
        }
        val from = lowerBound(window.start())
        val until = lowerBound(window.end())
        val allowed = if (from == 0 && until == sortedUs.size) sortedUs else sortedUs.copyOfRange(from, until)
        val pts = NearestFrameSelection.select(allowed, DoubleArray(ticks.size) { ticks[it] / 10.0 }, window.end())
        check(pts.size == ticks.size && pts.indices.all { abs(pts[it] - ticks[it] * 100000L) <= 60000L })
        return pts
    }

    fun detect(
        context: Context,
        uri: Uri,
        ticks: IntArray,
        window: AnalysisTypes.AnalysisWindow,
        presentationUs: LongArray?,
        cancelled: () -> Boolean,
        progress: AnalysisTypes.ProgressListener,
    ): Map<Int, FloatArray> {
        check(ticks.size >= 3)
        val fmt = format(context, uri)
        ServingBallSamples.open(context, uri, fmt.getString(MediaFormat.KEY_MIME)).use { reader ->
            val pts = selectFrames(presentationUs ?: reader.presentationTimes(cancelled), ticks, window)
            val env = OrtEnvironment.getEnvironment()
            val session = OrtSession.SessionOptions().use { options ->
                options.setIntraOpNumThreads(1)
                options.setInterOpNumThreads(1)
                options.addConfigEntry("session.intra_op.allow_spinning", "0")
                options.addConfigEntry("session.inter_op.allow_spinning", "0")
                val model = context.assets.open("${JointServingModel.ASSET_DIR}/ball.onnx").use { it.readBytes() }
                env.createSession(model, options)
            }
            session.use { net ->
                val data = ByteBuffer.allocateDirect(SIZE * 9).order(ByteOrder.nativeOrder())
                val shape = longArrayOf(1, 3, H.toLong(), W.toLong(), 3)
                OnnxTensor.createTensor(env, data, shape, OnnxJavaType.UINT8).use { tensor ->
                    val input = mapOf("images" to tensor)
                    val names = setOf("peaks")
                    val out = linkedMapOf<Int, FloatArray>()
                    stream(fmt, reader, pts, ticks, cancelled, progress) { tick, a, b, frame ->
                        data.clear()
                        data.put(a).put(b).put(frame).rewind()
                        val peaks = FloatArray(36)
                        net.run(input, names).use { result ->
                            (result[0] as OnnxTensor).floatBuffer.get(peaks)
                        }
                        check(peaks.all { it.isFinite() } && peaks[2] in 0f..1f)
                        out[tick] = peaks
                    }
                    check(out.isNotEmpty())
                    return out
                }
            }
        }
    }

    private fun stream(
        fmt: MediaFormat,
        reader: ServingBallSamples,
        pts: LongArray,
        ticks: IntArray,
        cancelled: () -> Boolean,
        progress: AnalysisTypes.ProgressListener,
        infer: (Int, ByteArray, ByteArray, ByteArray) -> Unit,
    ) {
        val ring = Array(RING) { ByteArray(SIZE * 3) }
        val pending = PendingTriplets()
        val codec = AnalysisVideoDecoder.create(fmt)
        var inferenceThread: Thread? = null
        val worker = Executors.newSingleThreadExecutor { task ->
            Thread(task, "VolleySplice-BallDetector").also { inferenceThread = it }
        }
        try {
            check(codec.codecInfo.isHardwareAccelerated)
            codec.configure(fmt, null, null, 0)
            AnalysisVideoDecoder.requireConfiguration(codec, fmt)
            codec.start()
            Pixels().use { pixels ->
                decodeFrames(codec, reader, pts, cancelled) { image, index, i ->
                    // A job owns three frames. Wait for the last possible reader before reuse,
                    // including when a gap between windows skipped one or more triplets.
                    pending.beforeWrite(i)
                    val frame = ring[i % RING]
                    val output = codec.getOutputFormat(index)
                    AnalysisVideoDecoder.requireOutput(output, fmt)
                    val color = DecodedVideoColor.resolve(output, fmt)
                    pixels.convert(image, color.conversion().nativeTables(), frame)
                    if (i >= 2 && ticks[i] - ticks[i - 2] == 2) {
                        val a = ring[(i - 2) % RING]
                        val b = ring[(i - 1) % RING]
                        val tick = ticks[i - 1]
                        pending.add(i, worker.submit(Runnable { infer(tick, a, b, frame) }))
                    }
                    if (i % 25 == 0) progress.onProgress(
                        "serving-side-features", i.toDouble() / ticks.size, "Tracking the ball near serves",
                    )
                }
            }
            pending.finish()
        } finally {
            worker.shutdownNow()
            try {
                // Cancellation may interrupt the decoder while ONNX still owns the input tensor.
                inferenceThread?.let { CodecThreading.joinThread(it) }
            } finally {
                codec.release()
            }
        }
    }

    private fun decodeFrames(codec: MediaCodec, reader: ServingBallSamples, pts: LongArray,
                             cancelled: () -> Boolean, consume: (Image, Int, Int) -> Unit) {
        val info = MediaCodec.BufferInfo()
        var target = 0
        while (target < pts.size) {
            if (target > 0) codec.flush()
            var end = target + 1
            while (end < pts.size && pts[end] - pts[end - 1] <= 5000000L) end++
            reader.seek(pts[target] - 300000L)
            var eos = false
            var progress = System.nanoTime()
            while (target < end) {
                if (cancelled()) throw IOException("Serving analysis cancelled")
                var fed = false
                if (!eos) {
                    val input = codec.dequeueInputBuffer(0L)
                    if (input >= 0) {
                        val stamp = reader.sampleTimeUs()
                        val data = checkNotNull(codec.getInputBuffer(input))
                        data.clear()
                        val n = reader.readSampleData(data)
                        if (n < 0) {
                            codec.queueInputBuffer(input, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            eos = true
                        } else {
                            codec.queueInputBuffer(input, 0, n, stamp, reader.codecFlags())
                            reader.advance()
                        }
                        fed = true
                    }
                }
                val index = codec.dequeueOutputBuffer(info, if (fed) 0L else 1000L)
                if (index >= 0) {
                    try {
                        if (info.size > 0 && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            val time = info.presentationTimeUs
                            check(time <= pts[target]) { "Missed ball frame ${pts[target]} at $time" }
                            if (time == pts[target]) {
                                checkNotNull(codec.getOutputImage(index)).use { image ->
                                    while (target < end && time == pts[target]) consume(image, index, target++)
                                }
                            }
                        }
                    } finally { codec.releaseOutputBuffer(index, false) }
                    check((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) == 0 || target == end)
                    progress = System.nanoTime()
                }
                check(System.nanoTime() - progress < 15_000_000_000L) { "Ball decode stalled at $target" }
            }
        }
    }
}
