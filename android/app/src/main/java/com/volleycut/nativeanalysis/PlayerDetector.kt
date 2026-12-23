package com.volleycut.nativeanalysis

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/** One CPU session and a reusable input tensor, confined to the detection worker. */
internal class PlayerDetector(context: Context) : AutoCloseable {
    private companion object {
        const val W = 224
        const val H = 96
        const val OFFSET = 30 // Skip the sky above the court in a 224 x 126 image.
        const val N = W * H
        const val GRID = N / 16
        const val SCALE = 960.0 / W
        const val THRESHOLD = .38
        private val NO_APPEARANCE = FloatArray(0)
    }

    private val env = OrtEnvironment.getEnvironment()
    private val session = OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(1)
        options.setInterOpNumThreads(1)
        options.addConfigEntry("session.intra_op.allow_spinning", "0")
        options.addConfigEntry("session.inter_op.allow_spinning", "0")
        val graph = context.assets.open("player-appearance-fp32.onnx").use { it.readBytes() }
        env.createSession(graph, options)
    }
    private val buffer = ByteBuffer.allocateDirect(6 * N * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val tensor = try {
        OnnxTensor.createTensor(env, buffer, longArrayOf(1, 6, H.toLong(), W.toLong()))
    } catch (failure: Exception) {
        session.close()
        throw failure
    }
    private val input = mapOf("image" to tensor)
    private val output = FloatArray(GRID * 5)
    private val cutoff = ln(THRESHOLD / (1 - THRESHOLD)).toFloat()
    private val current = Mat(H, W, CvType.CV_8UC3)
    private val patch = Mat()
    private val tiny = Mat()
    private val desc = ByteArray(16 * 32 * 3)

    private data class Box(val l: Double, val t: Double, val r: Double, val b: Double, val p: Double) {
        fun overlaps(u: Box): Boolean {
            val dx = minOf(r, u.r) - maxOf(l, u.l)
            val dy = minOf(b, u.b) - maxOf(t, u.t)
            if (dx <= 0 || dy <= 0) return false
            val intersection = dx * dy
            return intersection > .4 * ((r - l) * (b - t) + (u.r - u.l) * (u.b - u.t) - intersection)
        }
    }

    fun detect(time: Double, bgr: ByteArray, previous: ByteArray, appearance: Boolean = true): List<PlayerSwitch.Person> {
        require(bgr.size == N * 3 && previous.size == N * 3)
        if (appearance) current.put(0, 0, bgr)
        PlayerPixels.tinyInput(bgr, previous, buffer)
        session.run(input).use { (it[0] as OnnxTensor).floatBuffer.get(output) }

        // Decode the center, offset and extent planes at stride four.
        val proposals = ArrayList<Box>()
        for (i in 0 until GRID) {
            val logit = output[i]
            if (!logit.isFinite() || logit <= cutoff) continue
            val cx = (i % 56 + .5 + output[GRID + i]) * 4
            val cy = (i / 56 + .5 + output[2 * GRID + i]) * 4
            val dx = output[3 * GRID + i] * 6.0
            val dy = output[4 * GRID + i] * 15.0
            val l = maxOf(0.0, cx - dx)
            val r = minOf(W.toDouble(), cx + dx)
            val t = maxOf(0.0, cy - dy)
            val b = minOf(H.toDouble(), cy + dy)
            if (!l.isFinite() || !r.isFinite() || !t.isFinite() || !b.isFinite()) continue
            if ((r - l) * SCALE <= 10 || (b - t) * SCALE <= 45 || abs((l + r) * .5 * SCALE - 480) >= 415) continue
            val p = sqrt(1.0 / (1.0 + exp(-logit.toDouble())))
            proposals.add(Box(l, t, r, b, p))
        }
        proposals.sortByDescending { it.p }
        val accepted = ArrayList<Box>()
        for (b in proposals) {
            if (accepted.none { it.overlaps(b) }) accepted.add(b)
            if (accepted.size == 20) break
        }
        return accepted.map { b ->
            val descriptor = if (appearance) describe(b) else NO_APPEARANCE
            PlayerSwitch.Person(
                time, (b.t + OFFSET) * SCALE, (b.b + OFFSET) * SCALE, b.p, descriptor,
                b.l * SCALE, b.r * SCALE,
            )
        }
    }

    private fun describe(b: Box): FloatArray {
        val piece = current.submat(b.t.toInt(), b.b.toInt(), b.l.toInt(), b.r.toInt())
        try {
            Imgproc.resize(piece, patch, Size(40.0, 80.0), 0.0, 0.0, Imgproc.INTER_LINEAR)
        } finally {
            piece.release()
        }
        Imgproc.resize(patch, tiny, Size(16.0, 32.0), 0.0, 0.0, Imgproc.INTER_AREA)
        tiny.get(0, 0, desc)
        return PlayerSwitch.describe(desc)
    }

    override fun close() {
        try {
            tensor.close()
        } finally {
            current.release()
            patch.release()
            tiny.release()
            session.close()
        }
    }
}
