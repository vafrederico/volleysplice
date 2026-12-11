package com.volleycut.nativeanalysis

import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.ThreadFactory
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/** Shared bounded parallel-session runner for specialist feature extractors. */
internal object SpecialistParallel {
    fun newFixedPool(size: Int, namePrefix: String): ExecutorService {
        val counter = AtomicInteger(1)
        val factory = ThreadFactory { runnable ->
            Thread(runnable, "$namePrefix-${counter.getAndIncrement()}").apply { isDaemon = true }
        }
        return Executors.newFixedThreadPool(size, factory)
    }

    fun <S : AutoCloseable> forEachIndexed(
        count: Int,
        workerCount: Int,
        executor: ExecutorService?,
        cancelled: () -> Boolean,
        sessionFactory: () -> S,
        onItemComplete: ((completed: Int) -> Unit)? = null,
        action: (session: S, index: Int) -> Unit,
    ) {
        if (count <= 0) return
        val workers = minOf(count, maxOf(1, workerCount))
        if (workers <= 1 || executor == null) {
            sessionFactory().use { session ->
                for (index in 0 until count) {
                    if (cancelled()) error("Analysis cancelled")
                    action(session, index)
                    onItemComplete?.invoke(index + 1)
                }
            }
            return
        }
        val nextIndex = AtomicInteger(0)
        val completed = AtomicInteger(0)
        val progressLock = Any()
        val failure = AtomicReference<Throwable?>(null)
        val futures = ArrayList<Future<*>>(workers)
        repeat(workers) {
            futures += executor.submit {
                try {
                    sessionFactory().use { session ->
                        while (failure.get() == null) {
                            val index = nextIndex.getAndIncrement()
                            if (index >= count) break
                            if (cancelled()) {
                                failure.compareAndSet(null, IllegalStateException("Analysis cancelled"))
                                break
                            }
                            action(session, index)
                            if (onItemComplete != null) {
                                synchronized(progressLock) {
                                    if (failure.get() == null) {
                                        onItemComplete(completed.incrementAndGet())
                                    }
                                }
                            }
                        }
                    }
                } catch (t: Throwable) {
                    failure.compareAndSet(null, t)
                }
            }
        }
        for (future in futures) {
            try {
                future.get()
            } catch (e: ExecutionException) {
                failure.compareAndSet(null, e.cause ?: e)
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
                failure.compareAndSet(null, e)
            }
        }
        failure.get()?.let { throw it }
    }
}
