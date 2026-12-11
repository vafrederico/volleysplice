package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import org.junit.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

public final class ParallelAudioOrchestrationTest {
    private record Event(String stage, double fraction, String detail) {}

    @Test
    public void gatedAudioProgressNeverInterleavesWithVideoOrRegressesOverallProgress() {
        List<Event> events = new ArrayList<>();
        InferenceProgressTracker tracker = new InferenceProgressTracker(true, true, true, System::nanoTime);
        double[] previousOverall = {-1.0};
        AnalysisTypes.ProgressListener downstream = (stage, fraction, detail) -> {
            events.add(new Event(stage, fraction, detail));
            tracker.update(stage, fraction, detail);
            double overall = ProjectAnalysisServiceKt.projectCreationOverallProgress(stage, fraction, true);
            assertTrue(
                    "Overall progress regressed at " + stage + "=" + fraction + ": " + previousOverall[0] + " -> " + overall,
                    overall + 1e-9 >= previousOverall[0]
            );
            previousOverall[0] = overall;
        };

        AnalysisEngine.GatedAudioProgressListener gated = new AnalysisEngine.GatedAudioProgressListener(downstream);

        // Video progresses while audio concurrently emits updates behind the closed gate.
        downstream.onProgress("video-preparing", 0.0, "Preparing");
        gated.onProgress("audio", 0.0, "Decoding PCM");
        downstream.onProgress("video", 0.25, "Scanning");
        gated.onProgress("audio", 0.45, "Decoding PCM");
        downstream.onProgress("video", 0.75, "Scanning");
        gated.onProgress("audio", 0.80, "Decoding PCM");
        downstream.onProgress("video", 1.0, "Video done");

        // Zero audio events should have been emitted during video.
        assertTrue(events.stream().noneMatch(event -> "audio".equals(event.stage)));

        // Open gate after video finishes -> buffered audio progress replays, then live updates stay monotonic.
        gated.openGate();
        // Simulate a regression attempt (e.g., batch-to-single fallback or 1.0 from missing audio track).
        gated.onProgress("audio", 0.10, "Restarting audio");
        gated.onProgress("audio", 1.0, "No audio track");
        // Final post-join cache save & completion from AnalysisEngine.
        downstream.onProgress("audio", 0.995, "Saving audio features to local cache");
        downstream.onProgress("audio", 1.0, "Audio feature generation complete");

        List<Event> audioEvents = events.stream().filter(event -> "audio".equals(event.stage)).toList();
        assertEquals(5, audioEvents.size());
        assertEquals(0.80, audioEvents.get(0).fraction, 1e-9);
        assertEquals(0.80, audioEvents.get(1).fraction, 1e-9);
        assertEquals(0.99, audioEvents.get(2).fraction, 1e-9);
        assertEquals(0.995, audioEvents.get(3).fraction, 1e-9);
        assertEquals(1.0, audioEvents.get(4).fraction, 1e-9);
    }

    @Test
    public void speculativeAudioTaskRunsOnDedicatedThreadAndPropagatesResultOrErrors() throws Exception {
        List<Event> events = new ArrayList<>();
        AtomicReference<String> workerThreadName = new AtomicReference<>();
        CountDownLatch started = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        NativeAudioDecoder.Result expected = new NativeAudioDecoder.Result(
                new float[]{1f, 2f}, "test-audio", 10, 20, 3, 48000, 0, false,
                "single", 1, 1, 1, 1, "sha", 1.5, Map.of("audio_pipeline_wall", 5.0)
        );

        AnalysisEngine.SpeculativeAudioTask task = new AnalysisEngine.SpeculativeAudioTask(
                (progress, cancelled) -> {
                    workerThreadName.set(Thread.currentThread().getName());
                    progress.onProgress("audio", 0.5, "Halfway");
                    started.countDown();
                    try {
                        assertTrue(release.await(5, TimeUnit.SECONDS));
                    } catch (InterruptedException error) {
                        throw new IOException("Interrupted", error);
                    }
                    progress.onProgress("audio", 0.99, "Done");
                    return expected;
                },
                (stage, fraction, detail) -> events.add(new Event(stage, fraction, detail)),
                () -> false
        );

        assertTrue(started.await(5, TimeUnit.SECONDS));
        assertEquals("VolleySplice-Audio", workerThreadName.get());
        assertTrue(events.isEmpty());

        release.countDown();
        NativeAudioDecoder.Result actual = task.awaitResult();
        assertEquals(expected, actual);
        assertTrue(task.wallMilliseconds() >= 0.0);
        assertFalse(events.isEmpty());
        assertEquals("audio", events.get(events.size() - 1).stage);

        // Verify IOException propagation
        AnalysisEngine.SpeculativeAudioTask failing = new AnalysisEngine.SpeculativeAudioTask(
                (progress, cancelled) -> {
                    throw new IOException("Simulated audio failure");
                },
                (stage, fraction, detail) -> {},
                () -> false
        );
        try {
            failing.awaitResult();
            fail("Expected IOException from failing speculative audio task");
        } catch (IOException error) {
            assertEquals("Simulated audio failure", error.getMessage());
        }
    }

    @Test
    public void speculativeAudioTaskCancelsDiscardsProgressAndJoinsCleanly() throws Exception {
        List<Event> events = new ArrayList<>();
        CountDownLatch started = new CountDownLatch(1);
        AtomicBoolean sawCancelOrInterrupt = new AtomicBoolean(false);
        AtomicBoolean exited = new AtomicBoolean(false);

        AnalysisEngine.SpeculativeAudioTask task = new AnalysisEngine.SpeculativeAudioTask(
                (progress, cancelled) -> {
                    started.countDown();
                    try {
                        while (!cancelled.getAsBoolean() && !Thread.currentThread().isInterrupted()) {
                            progress.onProgress("audio", 0.3, "Working");
                            Thread.sleep(10);
                        }
                        sawCancelOrInterrupt.set(true);
                        throw new IOException("Cancelled");
                    } catch (InterruptedException error) {
                        sawCancelOrInterrupt.set(true);
                        throw new IOException("Interrupted", error);
                    } finally {
                        exited.set(true);
                    }
                },
                (stage, fraction, detail) -> events.add(new Event(stage, fraction, detail)),
                () -> false
        );

        assertTrue(started.await(5, TimeUnit.SECONDS));
        task.cancelAndJoin();
        assertTrue("Worker thread must have exited before cancelAndJoin returns", exited.get());
        assertTrue("Worker thread must observe cancellation or interruption", sawCancelOrInterrupt.get());
        assertTrue("Discarded speculative audio must emit zero downstream progress", events.isEmpty());
    }
}
