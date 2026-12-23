package com.volleycut.nativeanalysis

import android.content.Context
import android.media.Image
import android.util.Log
import com.volleycut.neural.NeuralVideoEncoder
import com.volleycut.video.EmbeddingFrameRequests
import com.volleycut.video.YuvColorConversion
import java.io.IOException
import java.util.BitSet
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.function.BooleanSupplier
import kotlin.math.floor

/** Adjacent samples may arrive from different decoder chunks, in either order. */
internal class PlayerPairs(private val count: Int) {
    private val pending = HashMap<Int, ByteArray>()
    private val submitted = BitSet(count)

    fun add(index: Int, crop: ByteArray, submit: (Int, ByteArray, ByteArray) -> Unit) {
        require(index in 0 until count && !submitted[index] && index !in pending)
        pending[index] = crop
        for (i in index..minOf(index + 1, count - 1)) {
            val current = pending[i] ?: continue
            val previous = pending[maxOf(0, i - 1)] ?: continue
            check(!submitted[i])
            submit(i, current, previous)
            submitted.set(i)
        }
        // Release a crop once both the incoming and outgoing pair are scheduled.
        for (i in maxOf(0, index - 1)..minOf(index + 1, count - 1)) {
            if (submitted[i] && (i == count - 1 || submitted[i + 1])) pending.remove(i)
        }
        // A stalled or malformed stream must not accumulate an entire video in memory.
        check(pending.size <= 32) { "Too many discontinuities in player samples" }
    }

    fun complete() = submitted.cardinality() == count && pending.isEmpty()
}

/**
 * Consumes the rally encoder's exact 2 Hz image plan. Only compact crops cross
 * the decoder callback boundary. Each video owns its worker and ONNX session.
 */
internal class PlayerVideo(
    private val context: Context,
    private val rotation: Int,
    private val window: AnalysisTypes.AnalysisWindow,
    private val cancelled: BooleanSupplier,
    private val rally: SharedVideoFrameConsumer? = null,
    private val appearance: Boolean = true,
) : SharedVideoFrameConsumer, NeuralVideoEncoder.SampleConsumer {
    private data class Job(val index: Int, val crop: ByteArray, val previous: ByteArray)
    private val end = Job(-1, byteArrayOf(), byteArrayOf())
    private val jobs = ArrayBlockingQueue<Job>(4)
    val gridStart = floor(window.start() * 2) / 2
    private var selected = longArrayOf()
    val sampleCount: Int get() = selected.size
    private var next = 0
    private lateinit var pairs: PlayerPairs
    private var rows = arrayOfNulls<List<PlayerSwitch.Person>>(0)
    private var worker: Thread? = null
    @Volatile private var failed = false
    var people: List<PlayerSwitch.Person>? = null
        private set

    override fun plan(pts: LongArray, decoderName: String, hardware: Boolean): Set<Long> {
        val requested = rally?.plan(pts, decoderName, hardware)
        val samples = rally?.plannedPresentationUs() ?: sampleTimes(pts)
        begin(samples)
        return requested ?: samples.toSet()
    }

    fun planStandalone(pts: LongArray): LongArray = sampleTimes(pts).also(::begin)

    private fun sampleTimes(pts: LongArray) =
        EmbeddingFrameRequests.create(pts, gridStart, window.end(), 2.0).selectedPresentationUs()

    override fun begin(samples: LongArray) {
        check(worker == null)
        selected = samples
        pairs = PlayerPairs(samples.size)
        rows = arrayOfNulls(samples.size)
        worker = Thread({
            optional {
                PlayerDetector(context).use { detector ->
                    while (!failed && !cancelled.asBoolean) {
                        val job = jobs.take()
                        if (job === end) break
                        rows[job.index] = detector.detect(gridStart + job.index * .5, job.crop, job.previous, appearance)
                    }
                }
            }
        }, "VolleySplice-PlayerDetector").also { it.start() }
    }

    // Only the optional player stage may fail over. Rally errors must propagate.
    private inline fun optional(operation: () -> Unit) {
        if (failed) return
        try {
            operation()
        } catch (error: Throwable) {
            if (error !is Exception && error !is LinkageError) throw error
            failed = true
            if (!cancelled.asBoolean) Log.w("VolleySplicePlayers", "Falling back to team-switch features", error)
        }
    }

    override fun supportsParallelIndexed() = rally?.supportsParallelIndexed() ?: true
    override fun plannedPresentationUs() = selected
    override fun wants(pts: Long) = rally?.wants(pts) ?: (next < selected.size && selected[next] == pts)

    override fun accept(image: Image, pts: Long, color: YuvColorConversion.Profile) {
        rally?.accept(image, pts, color)
        val first = next
        while (next < selected.size && selected[next] == pts) next++
        submit(first, next, image, color)
    }

    override fun acceptIndexed(first: Int, end: Int, image: Image, pts: Long, color: YuvColorConversion.Profile) {
        rally?.acceptIndexed(first, end, image, pts, color)
        submit(first, end, image, color)
    }

    // Specialist workers may also decode frames requested only for serving.
    fun acceptSpecialist(image: Image, pts: Long, color: YuvColorConversion.Profile) {
        var first = selected.binarySearch(pts)
        if (first < 0) return
        while (first > 0 && selected[first - 1] == pts) first--
        var limit = first + 1
        while (limit < selected.size && selected[limit] == pts) limit++
        submit(first, limit, image, color)
    }

    @Synchronized
    private fun submit(first: Int, limit: Int, image: Image, color: YuvColorConversion.Profile) = optional {
        check(first < limit)
        val crop = ByteArray(PlayerPixels.CROP_BYTES)
        PlayerPixels.tiny(image, color, rotation, crop)
        for (index in first until limit) {
            pairs.add(index, crop) { i, current, previous -> enqueue(Job(i, current, previous)) }
        }
    }

    private fun enqueue(job: Job) {
        while (!failed && !cancelled.asBoolean) {
            check(worker?.isAlive == true) { "Player detector worker stopped" }
            if (jobs.offer(job, 20, TimeUnit.MILLISECONDS)) return
        }
    }

    override fun finish() {
        rally?.finish()
        val thread = checkNotNull(worker)
        optional { enqueue(end) }
        if (failed || cancelled.asBoolean) thread.interrupt()
        CodecThreading.joinThread(thread)
        if (cancelled.asBoolean) throw IOException("Analysis cancelled")
        optional {
            check(pairs.complete()) { "Player samples missing from decoder" }
            people = rows.flatMap { checkNotNull(it) }
        }
        rows = arrayOfNulls(0)
    }

    override fun close() {
        worker?.let {
            if (it.isAlive) {
                failed = true
                it.interrupt()
                CodecThreading.joinThread(it)
            }
        }
        jobs.clear()
        rally?.close()
    }
}
