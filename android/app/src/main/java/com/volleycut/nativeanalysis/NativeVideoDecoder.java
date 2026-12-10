package com.volleycut.nativeanalysis;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.Debug;
import android.os.Handler;
import android.os.HandlerThread;

import org.opencv.core.CvType;
import org.opencv.core.Mat;

import com.volleycut.video.AnalysisVideoDecoder;
import com.volleycut.video.BitstreamFrameClassifier;
import com.volleycut.video.DecodedVideoColor;
import com.volleycut.video.Mp4SampleReader;
import com.volleycut.video.Mp4TrackIndex;
import com.volleycut.video.NearestFrameSelection;
import com.volleycut.video.YuvAreaResampler;
import com.volleycut.video.YuvColorConversion;

import java.io.Closeable;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.IntPredicate;

final class NativeVideoDecoder {
    private static final long CODEC_TIMEOUT_US = 10_000;
    private static final int SAMPLE_PLAN_REORDER_LOOKAHEAD = 64;
    static final int MIN_PARALLEL_TOTAL_PACKETS = 240;
    static final int MIN_PARALLEL_ANALYSIS_ROWS = 8;
    static final int MIN_CHUNK_PACKETS = 100;
    static final int MAX_PARALLEL_CHUNKS = 3;

    private final Context context;

    NativeVideoDecoder(Context context) {
        this.context = context.getApplicationContext();
    }

    AnalysisTypes.VideoFeatures decode(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] times,
            int sourceFrameLimit,
            AnalysisTypes.VideoDecoderOptions decoderOptions,
            NativeFeatureCache.LoadedVisual cached,
            NativeFeatureCache.VisualWriter cacheWriter,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        return decode(uri, media, roi, times, sourceFrameLimit, decoderOptions,
                cached, cacheWriter, progress, cancelled, null);
    }

    AnalysisTypes.VideoFeatures decode(
            Uri uri, AnalysisTypes.MediaInfo media, AnalysisTypes.Roi roi, double[] times,
            int sourceFrameLimit, AnalysisTypes.VideoDecoderOptions decoderOptions,
            NativeFeatureCache.LoadedVisual cached, NativeFeatureCache.VisualWriter cacheWriter,
            AnalysisTypes.ProgressListener progress, BooleanSupplier cancelled,
            SharedVideoFrameConsumer shared
    ) throws IOException {
        if (shared != null && cached.rows() != 0) {
            throw new IOException("Shared video requires a fresh visual stream");
        }
        long pipelineStartedNanos = System.nanoTime();
        long threadCpuStartedNanos = Debug.threadCpuTimeNanos();
        NanoProfiler profiler = new NanoProfiler();
        MediaExtractor extractor = new MediaExtractor();
        Mp4Source mp4Source = null;
        MediaCodec primaryCodec = null;
        try {
            long setupStarted = System.nanoTime();
            extractor.setDataSource(context, uri, null);
            int videoTrackIndex = findTrack(extractor, "video/");
            if (videoTrackIndex < 0) throw new IOException("The selected file has no video track");
            extractor.selectTrack(videoTrackIndex);
            MediaFormat format = configuredFormat(extractor, videoTrackIndex, decoderOptions);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (mime == null) throw new IOException("Video track has no MIME type");

            progress.onProgress("video-preparing", 0, "Reading video timestamps before scanning frames");
            long operationStarted = System.nanoTime();
            mp4Source = openMp4Source(context, uri, mime);
            SamplePlan samplePlan;
            if (mp4Source != null) {
                samplePlan = buildSamplePlanFromTrackIndex(
                        mp4Source.track(), times, sourceFrameLimit,
                        media.durationSeconds(), progress, cancelled);
            } else {
                samplePlan = buildSamplePlan(
                        extractor, times, sourceFrameLimit,
                        media.durationSeconds(), progress, cancelled);
            }
            profiler.add("sample_plan_scan", System.nanoTime() - operationStarted);
            progress.onProgress("video-preparing", 0, "Starting the video decoder. Frame scanning starts next.");
            if (samplePlan.sourceFrameCount() == 0 || samplePlan.sampleCount() == 0) {
                throw new IOException("Video has no decodable frames in the benchmark window");
            }
            if (cached.rows() > samplePlan.sampleCount()) {
                throw new IOException("Cached visual feature rows exceed the sample plan");
            }

            primaryCodec = AnalysisVideoDecoder.create(format);
            String decoderName = primaryCodec.getName();
            boolean hardware = primaryCodec.getCodecInfo().isHardwareAccelerated();
            float[] output = new float[times.length * FeatureSchema.FRAME.size()];
            if (cached.rows() > 0) {
                System.arraycopy(cached.values(), 0, output, 0, cached.values().length);
            }
            int resumeStartRow = cached.rows() == 0 ? 0 : cached.rows() - 1;
            Set<Long> materializedPresentationUs = new HashSet<>(NearestFrameSelection.materializedTimestamps(
                    samplePlan.selectedPresentationUs(), resumeStartRow));
            if (shared != null) {
                materializedPresentationUs.addAll(shared.plan(
                        samplePlan.sortedPresentationUs().clone(), decoderName, hardware));
            }

            PacketBounds bounds;
            List<ChunkPlan> chunks;
            if (mp4Source != null) {
                Mp4Source source = mp4Source;
                try (Mp4SampleReader probeReader = new Mp4SampleReader(source.channel(), source.track())) {
                    IntPredicate isIdrAt = index -> isSampleIdr(probeReader, index, mime);
                    bounds = computePacketBounds(
                            samplePlan.decodeOrderPresentationUs(),
                            samplePlan.sortedPresentationUs(),
                            samplePlan.inputFrameCount(),
                            source.track().cleanClosedGopCutIndices(),
                            materializedPresentationUs,
                            isIdrAt
                    );
                    boolean parallelEligible = cached.rows() == 0
                            && samplePlan.sampleCount() >= MIN_PARALLEL_ANALYSIS_ROWS
                            && (bounds.endPacketIdx() - bounds.startPacketIdx()) >= MIN_PARALLEL_TOTAL_PACKETS
                            && (shared == null || shared.supportsParallelIndexed());
                    int maxWorkers = parallelEligible
                            ? computeMaxParallelWorkers(primaryCodec, mime)
                            : 1;
                    long[] sharedPts = shared != null ? shared.plannedPresentationUs() : null;
                    chunks = maxWorkers >= 2
                            ? planChunks(
                                    bounds.startPacketIdx(),
                                    bounds.endPacketIdx(),
                                    samplePlan.decodeOrderPresentationUs(),
                                    source.track().cleanClosedGopCutIndices(),
                                    samplePlan.selectedPresentationUs(),
                                    sharedPts,
                                    materializedPresentationUs,
                                    maxWorkers,
                                    isIdrAt)
                            : singleChunkPlan(bounds, samplePlan.sampleCount(), sharedPts);
                }
            } else {
                bounds = computePacketBounds(
                        samplePlan.decodeOrderPresentationUs(),
                        samplePlan.sortedPresentationUs(),
                        samplePlan.inputFrameCount(),
                        null,
                        materializedPresentationUs,
                        index -> false
                );
                chunks = singleChunkPlan(bounds, samplePlan.sampleCount(), null);
            }

            DecodeOutcome outcome;
            if (mp4Source != null && chunks.size() > 1) {
                outcome = decodeParallelChunks(
                        mp4Source, extractor, videoTrackIndex, decoderOptions, mime,
                        primaryCodec, decoderName, chunks, samplePlan, media, roi, times,
                        output, cacheWriter, materializedPresentationUs, shared,
                        progress, cancelled, profiler, setupStarted
                );
                // primaryCodec ownership transferred to decodeParallelChunks
                primaryCodec = null;
            } else {
                outcome = decodeSingleCodec(
                        mp4Source, extractor, format, mime, primaryCodec, decoderName,
                        bounds, samplePlan, media, roi, times, output,
                        resumeStartRow, cached.rows(), cacheWriter, materializedPresentationUs,
                        shared, progress, cancelled, profiler, setupStarted
                );
                primaryCodec = null;
            }

            if (shared != null) {
                operationStarted = System.nanoTime();
                shared.finish();
                profiler.add("shared_consumer_finish_wait", System.nanoTime() - operationStarted);
            }

            if (outcome.targetCount() != samplePlan.sampleCount()) {
                throw new IOException("Video produced " + outcome.targetCount() + " of "
                        + samplePlan.sampleCount() + " planned analysis frames");
            }
            double analyzedDurationSeconds = samplePlan.sourceFrameLimitReached()
                    ? Math.min(media.durationSeconds(),
                            (samplePlan.lastPresentationUs() + samplePlan.frameDurationUs()) / 1_000_000.0)
                    : media.durationSeconds();
            profiler.add("video_pipeline_wall", System.nanoTime() - pipelineStartedNanos);
            double workerCpuMilliseconds = outcome.workerCpuMilliseconds();
            double callbackCpuMilliseconds = profiler.milliseconds()
                    .getOrDefault("codec_callback_thread_cpu", 0.0);
            return new AnalysisTypes.VideoFeatures(
                    Arrays.copyOf(output, outcome.targetCount() * FeatureSchema.FRAME.size()),
                    Arrays.copyOf(times, outcome.targetCount()),
                    analyzedDurationSeconds,
                    samplePlan.sourceFrameLimitReached(),
                    decoderName,
                    hardware,
                    samplePlan.sourceFrameCount(),
                    outcome.decodeOnlySourceFrames(),
                    outcome.decoderOutputFrames(),
                    (Debug.threadCpuTimeNanos() - threadCpuStartedNanos) / 1_000_000.0
                            + callbackCpuMilliseconds + workerCpuMilliseconds,
                    outcome.meanSampleTimestampErrorMilliseconds(),
                    outcome.maxSampleTimestampErrorMilliseconds(),
                    profiler.milliseconds(),
                    samplePlan.sortedPresentationUs().clone()
            );
        } finally {
            if (primaryCodec != null) {
                try { primaryCodec.stop(); } catch (RuntimeException ignored) {}
                primaryCodec.release();
            }
            if (mp4Source != null) {
                try { mp4Source.close(); } catch (IOException ignored) {}
            }
            extractor.release();
        }
    }

    private DecodeOutcome decodeSingleCodec(
            Mp4Source mp4Source,
            MediaExtractor extractor,
            MediaFormat format,
            String mime,
            MediaCodec codec,
            String decoderName,
            PacketBounds bounds,
            SamplePlan samplePlan,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] times,
            float[] output,
            int resumeStartRow,
            int resumedRows,
            NativeFeatureCache.VisualWriter cacheWriter,
            Set<Long> materializedPresentationUs,
            SharedVideoFrameConsumer shared,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled,
            NanoProfiler profiler,
            long setupStarted
    ) throws IOException {
        FeatureWorker featureWorker = null;
        HandlerThread codecThread = null;
        Mp4SampleReader mp4Reader = null;
        try {
            if (mp4Source != null) {
                mp4Reader = new Mp4SampleReader(mp4Source.channel(), mp4Source.track());
                mp4Reader.seekToSample(bounds.startPacketIdx());
            } else {
                extractor.seekTo(0, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
            }
            featureWorker = new FeatureWorker(output, times, cacheWriter);
            codecThread = new HandlerThread("VolleySplice-MediaCodec");
            codecThread.start();
            ProgressTracker tracker = new ProgressTracker(
                    progress, samplePlan, System.nanoTime(), resumedRows, false);
            long[] sharedPts = shared != null ? shared.plannedPresentationUs() : null;
            AsyncDecodeState state = new AsyncDecodeState(
                    extractor, mp4Reader, mime, format, samplePlan, media, roi, times,
                    tracker, cancelled, profiler, featureWorker, decoderName,
                    bounds.startPacketIdx(), bounds.endPacketIdx(),
                    resumeStartRow, samplePlan.sampleCount(), resumedRows,
                    materializedPresentationUs, shared, false,
                    sharedPts, 0, sharedPts == null ? 0 : sharedPts.length,
                    null
            );
            codec.setCallback(state, new Handler(codecThread.getLooper()));
            codec.configure(format, null, null, 0);
            AnalysisVideoDecoder.requireConfiguration(codec, format);
            codec.start();
            profiler.add("setup", System.nanoTime() - setupStarted);

            state.awaitCompletion();
            long operationStarted = System.nanoTime();
            featureWorker.finish(cancelled);
            profiler.add("feature_worker_finish_wait", System.nanoTime() - operationStarted);
            mergeProfilerMilliseconds(profiler, "", featureWorker.performanceMilliseconds());
            double workerCpuMs = featureWorker.performanceMilliseconds()
                    .getOrDefault("feature_worker_thread_cpu", 0.0);
            int targetCount = state.targetCount();
            double meanErr = targetCount > 0 ? state.sampleTimestampErrorTotalMs() / targetCount : 0.0;
            return new DecodeOutcome(
                    targetCount,
                    state.decodeOnlySourceFrames(),
                    state.decoderOutputFrames(),
                    workerCpuMs,
                    meanErr,
                    state.maxSampleTimestampErrorMilliseconds()
            );
        } finally {
            // Drain the callback looper before touching the codec, reader, extractor, or worker.
            if (codecThread != null) {
                codecThread.quitSafely();
                joinHandlerThread(codecThread);
            }
            if (codec != null) {
                try { codec.stop(); } catch (RuntimeException ignored) {}
                codec.release();
            }
            if (featureWorker != null) featureWorker.close();
            if (mp4Reader != null) {
                try { mp4Reader.close(); } catch (IOException ignored) {}
            }
        }
    }

    private DecodeOutcome decodeParallelChunks(
            Mp4Source mp4Source,
            MediaExtractor extractor,
            int videoTrackIndex,
            AnalysisTypes.VideoDecoderOptions decoderOptions,
            String mime,
            MediaCodec primaryCodec,
            String decoderName,
            List<ChunkPlan> chunks,
            SamplePlan samplePlan,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] times,
            float[] output,
            NativeFeatureCache.VisualWriter cacheWriter,
            Set<Long> materializedPresentationUs,
            SharedVideoFrameConsumer shared,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled,
            NanoProfiler profiler,
            long setupStarted
    ) throws IOException {
        int k = chunks.size();
        MediaCodec[] codecs = new MediaCodec[k];
        HandlerThread[] threads = new HandlerThread[k];
        Mp4SampleReader[] readers = new Mp4SampleReader[k];
        ChunkFeatureWorker[] workers = new ChunkFeatureWorker[k];
        AsyncDecodeState[] states = new AsyncDecodeState[k];
        NanoProfiler[] chunkProfilers = new NanoProfiler[k];
        AtomicBoolean anyChunkFailed = new AtomicBoolean(false);
        BooleanSupplier chunkCancelled = () -> cancelled.getAsBoolean() || anyChunkFailed.get();
        ProgressTracker tracker = new ProgressTracker(
                progress, samplePlan, System.nanoTime(), 0, true);
        long[] sharedPts = shared != null ? shared.plannedPresentationUs() : null;

        // First create and configure extra codecs [1..k-1] before touching primaryCodec.
        // If the device hits a codec instance cap, cleanly release extras and fall back to K=1.
        boolean fallbackToSingle = false;
        try {
            for (int i = 1; i < k; i++) {
                ChunkPlan chunk = chunks.get(i);
                MediaFormat chunkFormat = configuredFormat(extractor, videoTrackIndex, decoderOptions);
                chunkProfilers[i] = new NanoProfiler();
                readers[i] = new Mp4SampleReader(mp4Source.channel(), mp4Source.track());
                readers[i].seekToSample(chunk.startPacketIdx());
                workers[i] = new ChunkFeatureWorker(output, chunk.chunkIndex(), chunk.rowStart(), chunk.rowEnd());
                threads[i] = new HandlerThread("VolleySplice-MediaCodec-" + i);
                threads[i].start();
                states[i] = new AsyncDecodeState(
                        null, readers[i], mime, chunkFormat, samplePlan, media, roi, times,
                        tracker, chunkCancelled, chunkProfilers[i], workers[i], decoderName,
                        chunk.startPacketIdx(), chunk.endPacketIdx(),
                        chunk.rowStart(), chunk.rowEnd(), 0,
                        materializedPresentationUs, shared, shared != null,
                        sharedPts, chunk.sharedStart(), chunk.sharedEnd(),
                        anyChunkFailed
                );
                codecs[i] = AnalysisVideoDecoder.create(chunkFormat);
                codecs[i].setCallback(states[i], new Handler(threads[i].getLooper()));
                codecs[i].configure(chunkFormat, null, null, 0);
                AnalysisVideoDecoder.requireConfiguration(codecs[i], chunkFormat);
            }
        } catch (RuntimeException | IOException error) {
            fallbackToSingle = true;
            releaseChunkResources(codecs, threads, readers, workers, 1, k);
        }

        if (fallbackToSingle) {
            MediaFormat singleFormat = configuredFormat(extractor, videoTrackIndex, decoderOptions);
            PacketBounds singleBounds = new PacketBounds(
                    chunks.get(0).startPacketIdx(),
                    chunks.get(k - 1).endPacketIdx()
            );
            return decodeSingleCodec(
                    mp4Source, extractor, singleFormat, mime, primaryCodec, decoderName,
                    singleBounds, samplePlan, media, roi, times, output,
                    0, 0, cacheWriter, materializedPresentationUs,
                    shared, progress, cancelled, profiler, setupStarted
            );
        }

        codecs[0] = primaryCodec;
        try {
            ChunkPlan chunk0 = chunks.get(0);
            MediaFormat format0 = configuredFormat(extractor, videoTrackIndex, decoderOptions);
            chunkProfilers[0] = new NanoProfiler();
            readers[0] = new Mp4SampleReader(mp4Source.channel(), mp4Source.track());
            readers[0].seekToSample(chunk0.startPacketIdx());
            workers[0] = new ChunkFeatureWorker(output, 0, chunk0.rowStart(), chunk0.rowEnd());
            threads[0] = new HandlerThread("VolleySplice-MediaCodec-0");
            threads[0].start();
            states[0] = new AsyncDecodeState(
                    null, readers[0], mime, format0, samplePlan, media, roi, times,
                    tracker, chunkCancelled, chunkProfilers[0], workers[0], decoderName,
                    chunk0.startPacketIdx(), chunk0.endPacketIdx(),
                    chunk0.rowStart(), chunk0.rowEnd(), 0,
                    materializedPresentationUs, shared, shared != null,
                    sharedPts, chunk0.sharedStart(), chunk0.sharedEnd(),
                    anyChunkFailed
            );
            codecs[0].setCallback(states[0], new Handler(threads[0].getLooper()));
            codecs[0].configure(format0, null, null, 0);
            AnalysisVideoDecoder.requireConfiguration(codecs[0], format0);

            for (int i = 0; i < k; i++) {
                codecs[i].start();
            }
            profiler.add("setup", System.nanoTime() - setupStarted);

            // Wait for all chunks to complete; check failures across all chunks on every tick.
            awaitAllChunks(states, workers, cancelled);

            long operationStarted = System.nanoTime();
            for (int i = 0; i < k; i++) {
                workers[i].finish(cancelled);
            }
            profiler.add("feature_worker_finish_wait", System.nanoTime() - operationStarted);

            for (int i = 0; i < k; i++) {
                ChunkPlan chunk = chunks.get(i);
                if (states[i].targetCount() != chunk.rowEnd()) {
                    throw new IOException("Video chunk " + i + " produced "
                            + (states[i].targetCount() - chunk.rowStart()) + " of "
                            + (chunk.rowEnd() - chunk.rowStart()) + " planned analysis frames");
                }
            }

            // Recompute exact boundary rows using previous chunk's lastRgba + current chunk's firstRgba.
            operationStarted = System.nanoTime();
            try (VisualFeatureExtractor boundaryExtractor = new VisualFeatureExtractor(
                    FeatureSchema.ANALYSIS_WIDTH, FeatureSchema.ANALYSIS_HEIGHT)) {
                for (int c = 1; c < k; c++) {
                    Mat prevLast = workers[c - 1].lastRgba();
                    Mat curFirst = workers[c].firstRgba();
                    if (prevLast == null || curFirst == null) {
                        throw new IOException("Missing boundary frame between chunks " + (c - 1) + " and " + c);
                    }
                    float[] boundaryRow = boundaryExtractor.extractPair(prevLast, curFirst);
                    System.arraycopy(
                            boundaryRow, 0, output,
                            chunks.get(c).rowStart() * FeatureSchema.FRAME.size(),
                            boundaryRow.length
                    );
                }
                mergeProfilerMilliseconds(profiler, "opencv/", boundaryExtractor.performanceMilliseconds());
            }
            profiler.add("chunk_boundary_recompute", System.nanoTime() - operationStarted);

            if (cacheWriter != null) {
                int frameSize = FeatureSchema.FRAME.size();
                float[] rowBuf = new float[frameSize];
                for (int r = 0; r < samplePlan.sampleCount(); r++) {
                    System.arraycopy(output, r * frameSize, rowBuf, 0, frameSize);
                    cacheWriter.append(r, times[r], rowBuf);
                }
            }

            int totalDecodeOnly = 0;
            int totalDecoderOutput = 0;
            double totalTsErrorMs = 0.0;
            double maxTsErrorMs = 0.0;
            double totalWorkerCpuMs = 0.0;
            for (int i = 0; i < k; i++) {
                totalDecodeOnly += states[i].decodeOnlySourceFrames();
                totalDecoderOutput += states[i].decoderOutputFrames();
                totalTsErrorMs += states[i].sampleTimestampErrorTotalMs();
                maxTsErrorMs = Math.max(maxTsErrorMs, states[i].maxSampleTimestampErrorMilliseconds());
                mergeProfilerMilliseconds(profiler, "", chunkProfilers[i].milliseconds());
                Map<String, Double> workerPerf = workers[i].performanceMilliseconds();
                totalWorkerCpuMs += workerPerf.getOrDefault("feature_worker_thread_cpu", 0.0);
                mergeProfilerMilliseconds(profiler, "", workerPerf);
            }
            int totalTarget = samplePlan.sampleCount();
            double meanErr = totalTarget > 0 ? totalTsErrorMs / totalTarget : 0.0;
            return new DecodeOutcome(
                    totalTarget,
                    totalDecodeOnly,
                    totalDecoderOutput,
                    totalWorkerCpuMs,
                    meanErr,
                    maxTsErrorMs
            );
        } finally {
            releaseChunkResources(codecs, threads, readers, workers, 0, k);
        }
    }

    private static void awaitAllChunks(
            AsyncDecodeState[] states,
            ChunkFeatureWorker[] workers,
            BooleanSupplier cancelled
    ) throws IOException {
        try {
            while (true) {
                boolean allDone = true;
                for (int i = 0; i < states.length; i++) {
                    states[i].throwIfFailed();
                    workers[i].throwIfFailed();
                    if (!states[i].isComplete()) {
                        allDone = false;
                    }
                }
                if (allDone) break;
                if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                // Wait briefly on the first incomplete chunk to avoid busy-spinning.
                for (AsyncDecodeState state : states) {
                    if (!state.isComplete()) {
                        state.awaitStep(25);
                        break;
                    }
                }
            }
            for (int i = 0; i < states.length; i++) {
                states[i].throwIfFailed();
                workers[i].throwIfFailed();
            }
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while waiting for parallel video decoders", interrupted);
        }
    }

    private static void releaseChunkResources(
            MediaCodec[] codecs,
            HandlerThread[] threads,
            Mp4SampleReader[] readers,
            ChunkFeatureWorker[] workers,
            int from,
            int to
    ) {
        // 1. Drain all callback threads first so no callback touches codec/reader/worker.
        for (int i = from; i < to; i++) {
            if (threads[i] != null) {
                threads[i].quitSafely();
                joinHandlerThread(threads[i]);
                threads[i] = null;
            }
        }
        // 2. Stop and release all codecs.
        for (int i = from; i < to; i++) {
            if (codecs[i] != null) {
                try { codecs[i].stop(); } catch (RuntimeException ignored) {}
                codecs[i].release();
                codecs[i] = null;
            }
        }
        // 3. Close workers (joins threads and releases boundary Mats).
        for (int i = from; i < to; i++) {
            if (workers[i] != null) {
                workers[i].close();
                workers[i] = null;
            }
        }
        // 4. Close readers (shared FileChannel stays open until outer finally).
        for (int i = from; i < to; i++) {
            if (readers[i] != null) {
                try { readers[i].close(); } catch (IOException ignored) {}
                readers[i] = null;
            }
        }
    }

    private static MediaFormat configuredFormat(
            MediaExtractor extractor,
            int trackIndex,
            AnalysisTypes.VideoDecoderOptions decoderOptions
    ) {
        MediaFormat format = extractor.getTrackFormat(trackIndex);
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        if (decoderOptions.operatingRate() > 0) {
            format.setInteger(MediaFormat.KEY_OPERATING_RATE, decoderOptions.operatingRate());
        }
        if (decoderOptions.priority() >= 0) {
            format.setInteger(MediaFormat.KEY_PRIORITY, decoderOptions.priority());
        }
        return format;
    }

    private static int computeMaxParallelWorkers(MediaCodec codec, String mime) {
        int maxInstances = 1;
        try {
            MediaCodecInfo.CodecCapabilities caps = codec.getCodecInfo().getCapabilitiesForType(mime);
            if (caps != null) {
                maxInstances = caps.getMaxSupportedInstances();
            }
        } catch (RuntimeException ignored) {
            maxInstances = 1;
        }
        int cpuBudget = Math.max(1, Runtime.getRuntime().availableProcessors() - 1);
        return Math.min(MAX_PARALLEL_CHUNKS, Math.min(cpuBudget, Math.max(1, maxInstances)));
    }

    private static boolean isSampleIdr(Mp4SampleReader reader, int sampleIndex, String mime) {
        try {
            reader.seekToSample(sampleIndex);
            return reader.isCurrentSampleIdr(mime);
        } catch (IOException | RuntimeException error) {
            return false;
        }
    }

    private static Mp4Source openMp4Source(Context context, Uri uri, String expectedMime) {
        AssetFileDescriptor afd = null;
        FileInputStream stream = null;
        FileChannel channel = null;
        try {
            afd = context.getContentResolver().openAssetFileDescriptor(uri, "r");
            long baseOffset;
            long length;
            if (afd != null) {
                stream = new FileInputStream(afd.getFileDescriptor());
                channel = stream.getChannel();
                baseOffset = afd.getStartOffset();
                length = afd.getLength();
            } else if ("file".equals(uri.getScheme()) && uri.getPath() != null) {
                File file = new File(uri.getPath());
                if (!file.isFile()) return null;
                channel = FileChannel.open(file.toPath(), StandardOpenOption.READ);
                baseOffset = 0L;
                length = channel.size();
            } else {
                return null;
            }
            Mp4TrackIndex.ContainerIndex container = Mp4TrackIndex.parse(channel, baseOffset, length);
            if (container != null && isCompatibleVideoTrack(container.videoTrack(), expectedMime)) {
                return new Mp4Source(container.videoTrack(), channel, stream, afd);
            }
        } catch (IOException | RuntimeException ignored) {
            // Fall back seamlessly to MediaExtractor.
        }
        closeQuietly(stream);
        if (stream == null) closeQuietly(channel);
        closeQuietly(afd);
        return null;
    }

    static boolean isCompatibleVideoTrack(Mp4TrackIndex.TrackIndex track, String expectedMime) {
        if (track == null || track.sampleCount() <= 0 || track.naluLengthSize() <= 0) {
            return false;
        }
        String trackMime = track.mimeType();
        return trackMime == null || trackMime.equals(expectedMime);
    }

    private static void closeQuietly(Closeable closeable) {
        if (closeable != null) {
            try { closeable.close(); } catch (IOException | RuntimeException ignored) {}
        }
    }

    private static void mergeProfilerMilliseconds(
            NanoProfiler target,
            String prefix,
            Map<String, Double> source
    ) {
        for (Map.Entry<String, Double> entry : source.entrySet()) {
            target.add(prefix + entry.getKey(), Math.round(entry.getValue() * 1_000_000.0));
        }
    }

    private record DecodeOutcome(
            int targetCount,
            int decodeOnlySourceFrames,
            int decoderOutputFrames,
            double workerCpuMilliseconds,
            double meanSampleTimestampErrorMilliseconds,
            double maxSampleTimestampErrorMilliseconds
    ) {}

    private static final class Mp4Source implements Closeable {
        private final Mp4TrackIndex.TrackIndex track;
        private final FileChannel channel;
        private final FileInputStream stream;
        private final AssetFileDescriptor afd;

        Mp4Source(
                Mp4TrackIndex.TrackIndex track,
                FileChannel channel,
                FileInputStream stream,
                AssetFileDescriptor afd
        ) {
            this.track = track;
            this.channel = channel;
            this.stream = stream;
            this.afd = afd;
        }

        Mp4TrackIndex.TrackIndex track() { return track; }
        FileChannel channel() { return channel; }

        @Override
        public void close() throws IOException {
            IOException first = null;
            if (stream != null) {
                try { stream.close(); } catch (IOException e) { first = e; }
            } else if (channel != null) {
                try { channel.close(); } catch (IOException e) { first = e; }
            }
            if (afd != null) {
                try { afd.close(); } catch (IOException e) { if (first == null) first = e; }
            }
            if (first != null) throw first;
        }
    }

    // Retained as an in-tree control implementation for direct synchronous/async A/B work.
    AnalysisTypes.VideoFeatures decodeSynchronous(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] times,
            int sourceFrameLimit,
            AnalysisTypes.VideoDecoderOptions decoderOptions,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        long pipelineStartedNanos = System.nanoTime();
        long threadCpuStartedNanos = Debug.threadCpuTimeNanos();
        NanoProfiler profiler = new NanoProfiler();
        MediaExtractor extractor = new MediaExtractor();
        MediaCodec codec = null;
        FeatureWorker featureWorker = null;
        try {
            long setupStarted = System.nanoTime();
            extractor.setDataSource(context, uri, null);
            int trackIndex = findTrack(extractor, "video/");
            if (trackIndex < 0) throw new IOException("The selected file has no video track");
            extractor.selectTrack(trackIndex);
            MediaFormat format = extractor.getTrackFormat(trackIndex);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (mime == null) throw new IOException("Video track has no MIME type");
            progress.onProgress("video-preparing", 0, "Reading video timestamps before scanning frames");
            long planStarted = System.nanoTime();
            SamplePlan samplePlan = buildSamplePlan(extractor, times, sourceFrameLimit, media.durationSeconds(), progress, cancelled);
            profiler.add("sample_plan_scan", System.nanoTime() - planStarted);
            progress.onProgress("video-preparing", 0, "Starting the video decoder. Frame scanning starts next.");
            if (samplePlan.sourceFrameCount() == 0 || samplePlan.sampleCount() == 0) {
                throw new IOException("Video has no decodable frames in the analysis window");
            }
            extractor.seekTo(0, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
            if (decoderOptions.operatingRate() > 0) {
                format.setInteger(MediaFormat.KEY_OPERATING_RATE, decoderOptions.operatingRate());
            }
            if (decoderOptions.priority() >= 0) {
                format.setInteger(MediaFormat.KEY_PRIORITY, decoderOptions.priority());
            }
            codec = AnalysisVideoDecoder.create(format);
            String decoderName = codec.getName();
            boolean hardware = !codec.getCodecInfo().isSoftwareOnly();
            codec.configure(format, null, null, 0);
            AnalysisVideoDecoder.requireConfiguration(codec, format);
            codec.start();
            profiler.add("setup", System.nanoTime() - setupStarted);

            long videoStartedNanos = System.nanoTime();
            long lastProgressNanos = 0;
            float[] output = new float[times.length * FeatureSchema.FRAME.size()];
            featureWorker = new FeatureWorker(output);
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            boolean inputEnded = false;
            boolean outputEnded = false;
            int target = 0;
            int decodedSourceFrames = 0;
            int queuedSourceFrames = 0;
            double sampleTimestampErrorTotalMs = 0;
            double sampleTimestampErrorMaxMs = 0;
            while (!outputEnded
                    && target < samplePlan.sampleCount()) {
                if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                featureWorker.throwIfFailed();
                if (!inputEnded) {
                    long operationStarted = System.nanoTime();
                    int inputIndex = codec.dequeueInputBuffer(CODEC_TIMEOUT_US);
                    profiler.add("codec_input_dequeue", System.nanoTime() - operationStarted);
                    if (inputIndex >= 0) {
                        ByteBuffer input = codec.getInputBuffer(inputIndex);
                        if (input == null) throw new IOException("Video decoder returned no input buffer");
                        operationStarted = System.nanoTime();
                        int sampleSize = queuedSourceFrames >= samplePlan.inputFrameCount()
                                ? -1 : extractor.readSampleData(input, 0);
                        long sampleTime = sampleSize < 0 ? 0 : extractor.getSampleTime();
                        int sampleFlags = sampleSize < 0 ? 0 : extractor.getSampleFlags();
                        profiler.add("demux_read", System.nanoTime() - operationStarted);
                        operationStarted = System.nanoTime();
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputEnded = true;
                        } else {
                            codec.queueInputBuffer(
                                    inputIndex, 0, sampleSize, sampleTime,
                                    codecInputFlags(sampleFlags)
                            );
                            queuedSourceFrames++;
                            profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                            operationStarted = System.nanoTime();
                            extractor.advance();
                            profiler.add("demux_advance", System.nanoTime() - operationStarted);
                            operationStarted = 0;
                        }
                        if (operationStarted != 0) profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                    }
                }

                long operationStarted = System.nanoTime();
                int outputIndex = codec.dequeueOutputBuffer(info, CODEC_TIMEOUT_US);
                profiler.add("codec_output_dequeue_wait", System.nanoTime() - operationStarted);
                if (outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER) continue;
                if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) continue;
                if (outputIndex < 0) continue;
                boolean eos = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                long presentationUs = info.presentationTimeUs;
                if (info.size > 0) {
                    decodedSourceFrames++;
                }
                boolean sampleThisFrame = info.size > 0
                        && target < samplePlan.sampleCount()
                        && presentationUs == samplePlan.selectedPresentationUs()[target];
                if (sampleThisFrame) {
                    long sampleStarted = System.nanoTime();
                    operationStarted = System.nanoTime();
                    Image image = codec.getOutputImage(outputIndex);
                    profiler.add("output_image_acquire", System.nanoTime() - operationStarted);
                    if (image == null || image.getFormat() != ImageFormat.YUV_420_888) {
                        if (image != null) image.close();
                        throw new IOException(
                                "The device decoder did not expose YUV_420_888 output. "
                                        + "Decoder: " + decoderName
                        );
                    }
                    try {
                        AnalysisVideoDecoder.requireOutput(codec.getOutputFormat(outputIndex), format);
                        operationStarted = System.nanoTime();
                        Mat rgba = imageToAnalysisRgba(image, roi, media.rotation(),
                                DecodedVideoColor.resolve(codec.getOutputFormat(outputIndex), format).conversion());
                        profiler.add("yuv_crop_scale_color", System.nanoTime() - operationStarted);
                        try {
                            while (target < samplePlan.sampleCount()
                                    && samplePlan.selectedPresentationUs()[target] == presentationUs) {
                                Mat submitted = rgba.clone();
                                try {
                                    operationStarted = System.nanoTime();
                                    featureWorker.submit(target, submitted, cancelled);
                                    profiler.add("feature_queue_backpressure", System.nanoTime() - operationStarted);
                                    submitted = null;
                                } finally {
                                    if (submitted != null) submitted.release();
                                }
                                double timestampErrorMs = Math.abs(
                                        presentationUs / 1000.0 - times[target] * 1000.0);
                                sampleTimestampErrorTotalMs += timestampErrorMs;
                                sampleTimestampErrorMaxMs = Math.max(sampleTimestampErrorMaxMs, timestampErrorMs);
                                target++;
                            }
                        } finally {
                            rgba.release();
                        }
                    } finally {
                        image.close();
                    }
                    long now = System.nanoTime();
                    if (now - lastProgressNanos >= 250_000_000L || target == times.length) {
                        lastProgressNanos = now;
                        double elapsedSeconds = (now - videoStartedNanos) / 1_000_000_000.0;
                        double framesPerSecond = target / Math.max(elapsedSeconds, 1e-9);
                        double generatedVideoSeconds = target / (double) FeatureSchema.ANALYSIS_FPS;
                        double realtimeRatio = generatedVideoSeconds / Math.max(elapsedSeconds, 1e-9);
                        double sourceFramesPerSecond = decodedSourceFrames
                                / Math.max(elapsedSeconds, 1e-9);
                        double etaSeconds = sourceFramesPerSecond > 0
                                ? (sourceFrameLimit - decodedSourceFrames)
                                        / sourceFramesPerSecond
                                : Double.NaN;
                        Runtime runtime = Runtime.getRuntime();
                        progress.onPerformance(new AnalysisTypes.PerformanceStats(
                                target,
                                sourceFrameLimit,
                                decodedSourceFrames,
                                generatedVideoSeconds,
                                elapsedSeconds,
                                framesPerSecond,
                                realtimeRatio,
                                etaSeconds,
                                runtime.totalMemory() - runtime.freeMemory(),
                                runtime.maxMemory()
                        ));
                        progress.onProgress(
                                "video",
                                decodedSourceFrames
                                        / (double) sourceFrameLimit,
                                String.format(Locale.US,
                                        "Native decode + OpenCV · %.2f× real time · %.1f frames/s",
                                        realtimeRatio,
                                        framesPerSecond)
                        );
                    }
                    profiler.add("sampled_frame_total", System.nanoTime() - sampleStarted);
                }
                operationStarted = System.nanoTime();
                codec.releaseOutputBuffer(outputIndex, false);
                profiler.add("codec_output_release", System.nanoTime() - operationStarted);
                outputEnded = eos;
            }
            long operationStarted = System.nanoTime();
            featureWorker.finish(cancelled);
            profiler.add("feature_worker_finish_wait", System.nanoTime() - operationStarted);
            mergeProfilerMilliseconds(profiler, "", featureWorker.performanceMilliseconds());
            boolean sourceFrameLimitReached = samplePlan.sourceFrameLimitReached();
            if (target != samplePlan.sampleCount()) {
                throw new IOException("Video ended after " + target + " of "
                        + samplePlan.sampleCount() + " planned analysis frames");
            }
            double analyzedDurationSeconds;
            if (sourceFrameLimitReached) {
                analyzedDurationSeconds = Math.min(
                        media.durationSeconds(),
                        (samplePlan.lastPresentationUs() + samplePlan.frameDurationUs()) / 1_000_000.0
                );
            } else {
                analyzedDurationSeconds = media.durationSeconds();
            }
            profiler.add("video_pipeline_wall", System.nanoTime() - pipelineStartedNanos);
            double workerCpuMilliseconds = featureWorker.performanceMilliseconds()
                    .getOrDefault("feature_worker_thread_cpu", 0.0);
            return new AnalysisTypes.VideoFeatures(
                    Arrays.copyOf(output, target * FeatureSchema.FRAME.size()),
                    Arrays.copyOf(times, target),
                    analyzedDurationSeconds,
                    sourceFrameLimitReached,
                    decoderName,
                    hardware,
                    samplePlan.sourceFrameCount(),
                    0,
                    decodedSourceFrames,
                    (Debug.threadCpuTimeNanos() - threadCpuStartedNanos) / 1_000_000.0
                            + workerCpuMilliseconds,
                    target > 0 ? sampleTimestampErrorTotalMs / target : 0,
                    sampleTimestampErrorMaxMs,
                    profiler.milliseconds(),
                    samplePlan.sortedPresentationUs().clone()
            );
        } finally {
            if (featureWorker != null) featureWorker.close();
            if (codec != null) {
                try { codec.stop(); } catch (RuntimeException ignored) {}
                codec.release();
            }
            extractor.release();
        }
    }

    static SamplePlan buildSamplePlanFromTrackIndex(
            Mp4TrackIndex.TrackIndex track,
            double[] times,
            int sourceFrameLimit,
            double mediaDurationSeconds,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
        long[] allPts = track.presentationUs();
        int scanLimit = sourceFrameLimit > Integer.MAX_VALUE - SAMPLE_PLAN_REORDER_LOOKAHEAD
                ? Integer.MAX_VALUE : sourceFrameLimit + SAMPLE_PLAN_REORDER_LOOKAHEAD;
        int scanned = Math.min(allPts.length, scanLimit);
        long[] decodeOrderPts = scanned == allPts.length ? allPts : Arrays.copyOf(allPts, scanned);
        long[] sortedAll;
        if (scanned == allPts.length) {
            sortedAll = track.sortedPresentationUs();
        } else {
            sortedAll = Arrays.copyOf(decodeOrderPts, scanned);
            Arrays.sort(sortedAll);
        }
        int sourceFrameCount = Math.min(sourceFrameLimit, sortedAll.length);
        long[] sortedPresentationUs = sourceFrameCount == sortedAll.length
                ? sortedAll : Arrays.copyOf(sortedAll, sourceFrameCount);
        int inputFrameCount;
        if (sourceFrameCount == scanned) {
            inputFrameCount = scanned;
        } else {
            HashSet<Long> sourceWindowPresentationUs = new HashSet<>(Math.max(16, sourceFrameCount * 2));
            for (long pts : sortedPresentationUs) sourceWindowPresentationUs.add(pts);
            int lastIdx = 0;
            for (int index = 0; index < scanned; index++) {
                if (sourceWindowPresentationUs.contains(decodeOrderPts[index])) {
                    lastIdx = index + 1;
                }
            }
            inputFrameCount = lastIdx;
        }
        SamplePlan plan = finalizeSamplePlan(
                decodeOrderPts, sortedPresentationUs, inputFrameCount,
                scanned, sourceFrameLimit, mediaDurationSeconds, times
        );
        progress.onProgress("video-indexing", 1,
                String.format(Locale.US, "Video timestamps ready: %,d frame entries", scanned));
        return plan;
    }

    private static SamplePlan buildSamplePlan(
            MediaExtractor extractor,
            double[] times,
            int sourceFrameLimit,
            double mediaDurationSeconds,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        // Inventory actual PTS. A short CFR probe cannot establish timestamps for
        // the remainder of a file; synthetic PTS can discard selected frames when
        // decode-only flags are assigned. The scan is measured separately.
        extractor.seekTo(0, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
        int scanLimit = sourceFrameLimit > Integer.MAX_VALUE - SAMPLE_PLAN_REORDER_LOOKAHEAD
                ? Integer.MAX_VALUE : sourceFrameLimit + SAMPLE_PLAN_REORDER_LOOKAHEAD;
        ArrayList<Long> presentationTimes = new ArrayList<>(Math.min(scanLimit, 65_536));
        VideoPreparationProgress preparation = new VideoPreparationProgress(
                mediaDurationSeconds, scanLimit, progress, cancelled);
        while (presentationTimes.size() < scanLimit) {
            long presentationUs = extractor.getSampleTime();
            if (presentationUs < 0) break;
            presentationTimes.add(presentationUs);
            preparation.sample(presentationUs);
            if (!extractor.advance()) break;
        }
        int scanned = presentationTimes.size();
        long[] decodeOrderPts = new long[scanned];
        for (int i = 0; i < scanned; i++) decodeOrderPts[i] = presentationTimes.get(i);
        long[] sorted = Arrays.copyOf(decodeOrderPts, scanned);
        Arrays.sort(sorted);
        int sourceFrameCount = Math.min(sourceFrameLimit, sorted.length);
        long[] sortedPresentationUs = sourceFrameCount == sorted.length
                ? sorted : Arrays.copyOf(sorted, sourceFrameCount);
        HashSet<Long> sourceWindowPresentationUs = new HashSet<>(Math.max(16, sourceFrameCount * 2));
        for (long pts : sortedPresentationUs) sourceWindowPresentationUs.add(pts);
        int inputFrameCount = 0;
        for (int index = 0; index < scanned; index++) {
            if (sourceWindowPresentationUs.contains(decodeOrderPts[index])) {
                inputFrameCount = index + 1;
            }
        }
        preparation.complete();
        return finalizeSamplePlan(
                decodeOrderPts, sortedPresentationUs, inputFrameCount,
                scanned, sourceFrameLimit, mediaDurationSeconds, times
        );
    }

    private static SamplePlan finalizeSamplePlan(
            long[] decodeOrderPts,
            long[] sortedPresentationUs,
            int inputFrameCount,
            int scannedCount,
            int sourceFrameLimit,
            double mediaDurationSeconds,
            double[] times
    ) {
        int sourceFrameCount = sortedPresentationUs.length;
        long lastPresentationUs = sourceFrameCount == 0 ? -1 : sortedPresentationUs[sourceFrameCount - 1];
        long frameDurationUs = Math.round(1_000_000.0 / 30);
        for (int index = sourceFrameCount - 2; index >= 0; index--) {
            if (sortedPresentationUs[index] < lastPresentationUs) {
                frameDurationUs = lastPresentationUs - sortedPresentationUs[index];
                break;
            }
        }
        boolean sourceFrameLimitReached = scannedCount >= sourceFrameLimit;
        double windowEndSeconds = sourceFrameLimitReached
                ? Math.min(mediaDurationSeconds, (lastPresentationUs + frameDurationUs) / 1_000_000.0)
                : mediaDurationSeconds;
        long[] selectedPresentationUs = NearestFrameSelection.select(sortedPresentationUs, times, windowEndSeconds);
        return new SamplePlan(
                selectedPresentationUs,
                sortedPresentationUs,
                decodeOrderPts,
                inputFrameCount,
                sourceFrameCount,
                sourceFrameLimitReached,
                lastPresentationUs,
                frameDurationUs
        );
    }

    record PacketBounds(int startPacketIdx, int endPacketIdx) {}

    record ChunkPlan(
            int chunkIndex,
            int startPacketIdx,
            int endPacketIdx,
            int rowStart,
            int rowEnd,
            int sharedStart,
            int sharedEnd
    ) {}

    /**
     * Computes exact decode-order packet bounds {@code [startPacketIdx, endPacketIdx)} covering
     * {@code materializedPresentationUs}. Only advances {@code startPacketIdx > 0} onto a verified
     * closed-GOP IDR cut whose PTS is {@code <= min(materializedPresentationUs)}.
     */
    static PacketBounds computePacketBounds(
            long[] decodeOrderPts,
            long[] sortedPresentationUs,
            int inputFrameCount,
            int[] cleanClosedGopCutIndices,
            Set<Long> materializedPresentationUs,
            IntPredicate isIdrAt
    ) {
        int limit = Math.min(inputFrameCount, decodeOrderPts.length);
        int endPacketIdx = 0;
        for (int i = 0; i < limit; i++) {
            if (materializedPresentationUs.contains(decodeOrderPts[i])) {
                endPacketIdx = i + 1;
            }
        }
        if (endPacketIdx == 0) {
            endPacketIdx = limit;
        }
        int startPacketIdx = 0;
        if (cleanClosedGopCutIndices != null && cleanClosedGopCutIndices.length > 0
                && sortedPresentationUs.length > 0 && !materializedPresentationUs.isEmpty()) {
            long minMaterializedUs = Long.MAX_VALUE;
            for (long pts : materializedPresentationUs) {
                if (pts < minMaterializedUs) minMaterializedUs = pts;
            }
            if (minMaterializedUs > sortedPresentationUs[0]) {
                for (int k = cleanClosedGopCutIndices.length - 1; k >= 0; k--) {
                    int cut = cleanClosedGopCutIndices[k];
                    if (cut <= 0 || cut >= endPacketIdx) continue;
                    if (decodeOrderPts[cut] <= minMaterializedUs && isIdrAt.test(cut)) {
                        startPacketIdx = cut;
                        break;
                    }
                }
            }
        }
        return new PacketBounds(startPacketIdx, endPacketIdx);
    }

    static List<ChunkPlan> singleChunkPlan(
            PacketBounds bounds, int sampleCount, long[] sharedPresentationUs
    ) {
        int sharedCount = sharedPresentationUs == null ? 0 : sharedPresentationUs.length;
        return List.of(new ChunkPlan(
                0, bounds.startPacketIdx(), bounds.endPacketIdx(), 0, sampleCount, 0, sharedCount));
    }

    /**
     * Partitions {@code [startPacketIdx, endPacketIdx)} into up to {@code maxWorkers} balanced
     * chunks at verified closed-GOP IDR boundaries without splitting any repeated PTS.
     */
    static List<ChunkPlan> planChunks(
            int startPacketIdx,
            int endPacketIdx,
            long[] decodeOrderPts,
            int[] cleanClosedGopCutIndices,
            long[] selectedPresentationUs,
            long[] sharedPresentationUs,
            Set<Long> materializedPresentationUs,
            int maxWorkers,
            IntPredicate isIdrAt
    ) {
        int sharedTotal = sharedPresentationUs == null ? 0 : sharedPresentationUs.length;
        List<ChunkPlan> single = List.of(new ChunkPlan(
                0, startPacketIdx, endPacketIdx, 0, selectedPresentationUs.length, 0, sharedTotal));
        int totalPackets = endPacketIdx - startPacketIdx;
        if (maxWorkers < 2 || cleanClosedGopCutIndices == null || cleanClosedGopCutIndices.length == 0
                || totalPackets < MIN_PARALLEL_TOTAL_PACKETS
                || selectedPresentationUs.length < MIN_PARALLEL_ANALYSIS_ROWS) {
            return single;
        }
        List<Integer> candidates = new ArrayList<>();
        for (int cut : cleanClosedGopCutIndices) {
            if (cut >= startPacketIdx + MIN_CHUNK_PACKETS && cut <= endPacketIdx - MIN_CHUNK_PACKETS) {
                candidates.add(cut);
            }
        }
        if (candidates.isEmpty()) return single;

        Map<Integer, Boolean> idrCache = new HashMap<>();
        IntPredicate cachedIdr = idx -> {
            Boolean existing = idrCache.get(idx);
            if (existing != null) return existing;
            boolean result = isIdrAt.test(idx);
            idrCache.put(idx, result);
            return result;
        };

        for (int k = Math.min(maxWorkers, MAX_PARALLEL_CHUNKS); k >= 2; k--) {
            int[] chosenCuts = new int[k - 1];
            int prevCut = startPacketIdx;
            boolean cutsFound = true;
            for (int m = 1; m < k; m++) {
                int targetPkt = startPacketIdx + (int) (((long) totalPackets * m) / k);
                int minAllowed = prevCut + MIN_CHUNK_PACKETS;
                int maxAllowed = endPacketIdx - (k - m) * MIN_CHUNK_PACKETS;
                List<Integer> valid = new ArrayList<>();
                for (int c : candidates) {
                    if (c >= minAllowed && c <= maxAllowed) {
                        valid.add(c);
                    }
                }
                valid.sort((a, b) -> Integer.compare(Math.abs(a - targetPkt), Math.abs(b - targetPkt)));
                int picked = -1;
                for (int c : valid) {
                    if (cachedIdr.test(c)) {
                        picked = c;
                        break;
                    }
                }
                if (picked < 0) {
                    cutsFound = false;
                    break;
                }
                chosenCuts[m - 1] = picked;
                prevCut = picked;
            }
            if (!cutsFound) continue;

            long[] cutPts = new long[k - 1];
            boolean strictlyIncreasingPts = true;
            for (int m = 0; m < k - 1; m++) {
                cutPts[m] = decodeOrderPts[chosenCuts[m]];
                if (m > 0 && cutPts[m] <= cutPts[m - 1]) {
                    strictlyIncreasingPts = false;
                    break;
                }
            }
            if (!strictlyIncreasingPts) continue;

            List<ChunkPlan> plan = new ArrayList<>(k);
            int rowCursor = 0;
            int sharedCursor = 0;
            boolean validPartition = true;
            for (int c = 0; c < k; c++) {
                int pktStart = (c == 0) ? startPacketIdx : chosenCuts[c - 1];
                int rawPktEnd = (c == k - 1) ? endPacketIdx : chosenCuts[c];
                int rowStart = rowCursor;
                int rowEnd;
                if (c == k - 1) {
                    rowEnd = selectedPresentationUs.length;
                } else {
                    rowEnd = rowCursor;
                    while (rowEnd < selectedPresentationUs.length
                            && selectedPresentationUs[rowEnd] < cutPts[c]) {
                        rowEnd++;
                    }
                }
                if (rowEnd - rowStart < 1) {
                    validPartition = false;
                    break;
                }
                int sharedStart = sharedCursor;
                int sharedEnd = sharedCursor;
                if (sharedPresentationUs != null) {
                    if (c == k - 1) {
                        sharedEnd = sharedTotal;
                    } else {
                        while (sharedEnd < sharedTotal && sharedPresentationUs[sharedEnd] < cutPts[c]) {
                            sharedEnd++;
                        }
                    }
                }
                // Trim chunk's decode end to the last packet in [pktStart, rawPktEnd) that is materialized.
                int trimmedPktEnd = pktStart;
                for (int p = rawPktEnd - 1; p >= pktStart; p--) {
                    if (materializedPresentationUs.contains(decodeOrderPts[p])) {
                        trimmedPktEnd = p + 1;
                        break;
                    }
                }
                if (trimmedPktEnd <= pktStart) {
                    trimmedPktEnd = rawPktEnd;
                }
                plan.add(new ChunkPlan(c, pktStart, trimmedPktEnd, rowStart, rowEnd, sharedStart, sharedEnd));
                rowCursor = rowEnd;
                sharedCursor = sharedEnd;
            }
            if (validPartition && rowCursor == selectedPresentationUs.length && sharedCursor == sharedTotal) {
                return plan;
            }
        }
        return single;
    }

    enum PacketAction {
        QUEUE_MATERIALIZED,
        QUEUE_DECODE_ONLY,
        SKIP_DISPOSABLE_NON_REF
    }

    /** Pure decision function for input packet handling (also covered directly by JVM unit tests). */
    static PacketAction classifyPacketAction(
            boolean needed,
            boolean isSync,
            boolean isDisposableNonRef
    ) {
        if (needed) return PacketAction.QUEUE_MATERIALIZED;
        if (!isSync && isDisposableNonRef) return PacketAction.SKIP_DISPOSABLE_NON_REF;
        return PacketAction.QUEUE_DECODE_ONLY;
    }

    record SamplePlan(
            long[] selectedPresentationUs,
            long[] sortedPresentationUs,
            long[] decodeOrderPresentationUs,
            int inputFrameCount,
            int sourceFrameCount,
            boolean sourceFrameLimitReached,
            long lastPresentationUs,
            long frameDurationUs
    ) {
        int sampleCount() { return selectedPresentationUs.length; }

        int sourceFramesAtOrBefore(long presentationUs) {
            int index = Arrays.binarySearch(sortedPresentationUs, presentationUs);
            if (index < 0) return -index - 1;
            while (index + 1 < sortedPresentationUs.length
                    && sortedPresentationUs[index + 1] <= presentationUs) index++;
            return index + 1;
        }
    }

    private interface RowSink {
        void submit(int rowIndex, Mat rgba, boolean storeResult, BooleanSupplier cancelled) throws IOException;
        void throwIfFailed() throws IOException;
    }

    private static final class ProgressTracker {
        private final AnalysisTypes.ProgressListener progress;
        private final SamplePlan samplePlan;
        private final long videoStartedNanos;
        private final boolean parallelMode;
        private final AtomicInteger completedRows;
        private long lastProgressNanos;
        private double maxFraction;
        private int maxDecodedEquivalent;

        ProgressTracker(
                AnalysisTypes.ProgressListener progress,
                SamplePlan samplePlan,
                long videoStartedNanos,
                int initialRows,
                boolean parallelMode
        ) {
            this.progress = progress;
            this.samplePlan = samplePlan;
            this.videoStartedNanos = videoStartedNanos;
            this.parallelMode = parallelMode;
            this.completedRows = new AtomicInteger(initialRows);
        }

        synchronized void onRowsCompleted(int deltaRows, long presentationUs) {
            int done = completedRows.addAndGet(deltaRows);
            int totalRows = samplePlan.sampleCount();
            long now = System.nanoTime();
            if (now - lastProgressNanos < 250_000_000L && done < totalRows) return;
            lastProgressNanos = now;
            double elapsedSeconds = (now - videoStartedNanos) / 1_000_000_000.0;
            double framesPerSecond = done / Math.max(elapsedSeconds, 1e-9);
            double generatedVideoSeconds = done / (double) FeatureSchema.ANALYSIS_FPS;
            double realtimeRatio = generatedVideoSeconds / Math.max(elapsedSeconds, 1e-9);
            int totalSourceFrames = samplePlan.sourceFrameCount();
            int decodedEquivalent = parallelMode
                    ? (totalRows > 0 ? (int) Math.round((double) done * totalSourceFrames / totalRows) : totalSourceFrames)
                    : samplePlan.sourceFramesAtOrBefore(presentationUs);
            decodedEquivalent = Math.max(maxDecodedEquivalent, Math.min(totalSourceFrames, decodedEquivalent));
            maxDecodedEquivalent = decodedEquivalent;
            double rawFraction = totalSourceFrames > 0
                    ? decodedEquivalent / (double) totalSourceFrames
                    : 1.0;
            double fraction = Math.max(maxFraction, Math.min(1.0, rawFraction));
            maxFraction = fraction;
            double sourceFramesPerSecond = decodedEquivalent / Math.max(elapsedSeconds, 1e-9);
            double etaSeconds = sourceFramesPerSecond > 0
                    ? Math.max(0, totalSourceFrames - decodedEquivalent) / sourceFramesPerSecond
                    : Double.NaN;
            Runtime runtime = Runtime.getRuntime();
            progress.onPerformance(new AnalysisTypes.PerformanceStats(
                    done,
                    totalSourceFrames,
                    decodedEquivalent,
                    generatedVideoSeconds,
                    elapsedSeconds,
                    framesPerSecond,
                    realtimeRatio,
                    etaSeconds,
                    runtime.totalMemory() - runtime.freeMemory(),
                    runtime.maxMemory()
            ));
            progress.onProgress(
                    "video",
                    fraction,
                    String.format(Locale.US,
                            "Async decode + OpenCV | %.2fx real time | %.1f frames/s",
                            realtimeRatio,
                            framesPerSecond)
            );
        }
    }

    private static final class AsyncDecodeState extends MediaCodec.Callback {
        private final MediaExtractor extractor;
        private final Mp4SampleReader mp4Reader;
        private final String mime;
        private final MediaFormat trackFormat;
        private final SamplePlan samplePlan;
        private final AnalysisTypes.MediaInfo media;
        private final AnalysisTypes.Roi roi;
        private final double[] times;
        private final ProgressTracker progressTracker;
        private final BooleanSupplier cancelled;
        private final NanoProfiler profiler;
        private final RowSink rowSink;
        private final String decoderName;
        private final int endPacketIdx;
        private final int rowEnd;
        private final int resumedRows;
        private final Set<Long> materializedPresentationUs;
        private final SharedVideoFrameConsumer shared;
        private final boolean parallelSharedIndexed;
        private final long[] sharedPresentationUs;
        private final int sharedEnd;
        private final AtomicBoolean anyChunkFailed;
        private final CountDownLatch completion = new CountDownLatch(1);
        private final AtomicReference<Throwable> failure = new AtomicReference<>();

        private boolean inputEnded;
        private int currentPacketIdx;
        private int decodeOnlySourceFrames;
        private int skippedNonRefFrames;
        private int decoderOutputFrames;
        private int target;
        private int sharedTarget;
        private double sampleTimestampErrorTotalMs;
        private double sampleTimestampErrorMaxMs;
        private YuvCropSampler yuvCropSampler;

        AsyncDecodeState(
                MediaExtractor extractor,
                Mp4SampleReader mp4Reader,
                String mime,
                MediaFormat trackFormat,
                SamplePlan samplePlan,
                AnalysisTypes.MediaInfo media,
                AnalysisTypes.Roi roi,
                double[] times,
                ProgressTracker progressTracker,
                BooleanSupplier cancelled,
                NanoProfiler profiler,
                RowSink rowSink,
                String decoderName,
                int startPacketIdx,
                int endPacketIdx,
                int firstTarget,
                int rowEnd,
                int resumedRows,
                Set<Long> materializedPresentationUs,
                SharedVideoFrameConsumer shared,
                boolean parallelSharedIndexed,
                long[] sharedPresentationUs,
                int sharedStart,
                int sharedEnd,
                AtomicBoolean anyChunkFailed
        ) {
            this.extractor = extractor;
            this.mp4Reader = mp4Reader;
            this.mime = mime;
            this.trackFormat = trackFormat;
            this.samplePlan = samplePlan;
            this.media = media;
            this.roi = roi;
            this.times = times;
            this.progressTracker = progressTracker;
            this.cancelled = cancelled;
            this.profiler = profiler;
            this.rowSink = rowSink;
            this.decoderName = decoderName;
            this.currentPacketIdx = startPacketIdx;
            this.endPacketIdx = endPacketIdx;
            this.target = firstTarget;
            this.rowEnd = rowEnd;
            this.resumedRows = resumedRows;
            this.materializedPresentationUs = materializedPresentationUs;
            this.shared = shared;
            this.parallelSharedIndexed = parallelSharedIndexed;
            this.sharedPresentationUs = sharedPresentationUs;
            this.sharedTarget = sharedStart;
            this.sharedEnd = sharedEnd;
            this.anyChunkFailed = anyChunkFailed;
        }

        @Override
        public void onInputBufferAvailable(MediaCodec codec, int inputIndex) {
            long callbackStarted = System.nanoTime();
            long cpuStarted = Debug.threadCpuTimeNanos();
            try {
                if (completion.getCount() == 0 || inputEnded) return;
                if (mp4Reader != null) {
                    feedFromMp4Reader(codec, inputIndex);
                } else {
                    feedFromExtractor(codec, inputIndex);
                }
            } catch (Throwable error) {
                fail(error);
            } finally {
                profiler.add("codec_input_callback", System.nanoTime() - callbackStarted);
                profiler.add("codec_callback_thread_cpu", Debug.threadCpuTimeNanos() - cpuStarted);
            }
        }

        private void feedFromMp4Reader(MediaCodec codec, int inputIndex) throws IOException {
            while (true) {
                if (completion.getCount() == 0 || inputEnded) return;
                if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                if (currentPacketIdx >= endPacketIdx || mp4Reader.sampleIndex() < 0) {
                    long operationStarted = System.nanoTime();
                    codec.queueInputBuffer(
                            inputIndex, 0, 0,
                            Math.max(0, samplePlan.lastPresentationUs() + samplePlan.frameDurationUs()),
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                    );
                    profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                    inputEnded = true;
                    return;
                }
                long sampleTime = mp4Reader.sampleTimeUs();
                boolean needed = materializedPresentationUs.contains(sampleTime);
                if (!needed && !mp4Reader.isSyncSample()) {
                    long classifyStarted = System.nanoTime();
                    boolean disposable = mp4Reader.isCurrentSampleDisposableNonReference(mime);
                    profiler.add("non_ref_classify", System.nanoTime() - classifyStarted);
                    if (disposable) {
                        mp4Reader.advance();
                        currentPacketIdx++;
                        skippedNonRefFrames++;
                        decodeOnlySourceFrames++;
                        continue;
                    }
                }
                ByteBuffer input = codec.getInputBuffer(inputIndex);
                if (input == null) throw new IOException("Video decoder returned no input buffer");
                input.clear();
                long operationStarted = System.nanoTime();
                int sampleSize = mp4Reader.readSampleData(input, 0);
                profiler.add("demux_read", System.nanoTime() - operationStarted);
                if (sampleSize < 0) {
                    operationStarted = System.nanoTime();
                    codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                    inputEnded = true;
                    return;
                }
                int sampleFlags = 0;
                if (!needed) {
                    sampleFlags |= MediaCodec.BUFFER_FLAG_DECODE_ONLY;
                    decodeOnlySourceFrames++;
                }
                operationStarted = System.nanoTime();
                codec.queueInputBuffer(inputIndex, 0, sampleSize, sampleTime, sampleFlags);
                profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                mp4Reader.advance();
                currentPacketIdx++;
                return;
            }
        }

        private void feedFromExtractor(MediaCodec codec, int inputIndex) throws IOException {
            ByteBuffer input = codec.getInputBuffer(inputIndex);
            if (input == null) throw new IOException("Video decoder returned no input buffer");
            while (true) {
                if (completion.getCount() == 0 || inputEnded) return;
                if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                if (currentPacketIdx >= endPacketIdx) {
                    long operationStarted = System.nanoTime();
                    codec.queueInputBuffer(
                            inputIndex, 0, 0,
                            Math.max(0, samplePlan.lastPresentationUs() + samplePlan.frameDurationUs()),
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                    );
                    profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                    inputEnded = true;
                    return;
                }
                input.clear();
                long operationStarted = System.nanoTime();
                int sampleSize = extractor.readSampleData(input, 0);
                long sampleTime = sampleSize < 0 ? 0 : extractor.getSampleTime();
                int extractorFlags = sampleSize < 0 ? 0 : extractor.getSampleFlags();
                profiler.add("demux_read", System.nanoTime() - operationStarted);
                if (sampleSize < 0) {
                    operationStarted = System.nanoTime();
                    codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                    inputEnded = true;
                    return;
                }
                boolean needed = materializedPresentationUs.contains(sampleTime);
                if (!needed && (extractorFlags & MediaExtractor.SAMPLE_FLAG_SYNC) == 0) {
                    long classifyStarted = System.nanoTime();
                    boolean disposable = BitstreamFrameClassifier.isNonReferenceAnnexB(
                            mime, input, 0, sampleSize);
                    profiler.add("non_ref_classify", System.nanoTime() - classifyStarted);
                    if (disposable) {
                        operationStarted = System.nanoTime();
                        extractor.advance();
                        profiler.add("demux_advance", System.nanoTime() - operationStarted);
                        currentPacketIdx++;
                        skippedNonRefFrames++;
                        decodeOnlySourceFrames++;
                        continue;
                    }
                }
                int sampleFlags = codecInputFlags(extractorFlags);
                if (!needed) {
                    sampleFlags |= MediaCodec.BUFFER_FLAG_DECODE_ONLY;
                    decodeOnlySourceFrames++;
                }
                operationStarted = System.nanoTime();
                codec.queueInputBuffer(inputIndex, 0, sampleSize, sampleTime, sampleFlags);
                profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                currentPacketIdx++;
                operationStarted = System.nanoTime();
                extractor.advance();
                profiler.add("demux_advance", System.nanoTime() - operationStarted);
                return;
            }
        }

        private boolean wantsShared(long presentationUs) {
            if (shared == null) return false;
            if (parallelSharedIndexed) {
                return sharedPresentationUs != null
                        && sharedTarget < sharedEnd
                        && sharedPresentationUs[sharedTarget] == presentationUs;
            }
            return shared.wants(presentationUs);
        }

        @Override
        public void onOutputBufferAvailable(
                MediaCodec codec,
                int outputIndex,
                MediaCodec.BufferInfo info
        ) {
            long callbackStarted = System.nanoTime();
            long cpuStarted = Debug.threadCpuTimeNanos();
            boolean eos = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
            try {
                if (info.size > 0) decoderOutputFrames++;
                long presentationUs = info.presentationTimeUs;
                boolean sampleThisFrame = info.size > 0
                        && target < rowEnd
                        && samplePlan.selectedPresentationUs()[target] == presentationUs;
                boolean sharedThisFrame = info.size > 0 && wantsShared(presentationUs);
                if (sampleThisFrame || sharedThisFrame) {
                    processSample(codec, outputIndex, presentationUs);
                }
            } catch (Throwable error) {
                fail(error);
            } finally {
                try {
                    long operationStarted = System.nanoTime();
                    codec.releaseOutputBuffer(outputIndex, false);
                    profiler.add("codec_output_release", System.nanoTime() - operationStarted);
                } catch (Throwable error) {
                    fail(error);
                }
                if (eos) {
                    if (target != rowEnd) {
                        fail(new IOException("Decoder reached EOS after " + target + " of "
                                + rowEnd + " planned analysis frames"));
                    }
                    completion.countDown();
                }
                profiler.add("codec_output_callback", System.nanoTime() - callbackStarted);
                profiler.add("codec_callback_thread_cpu", Debug.threadCpuTimeNanos() - cpuStarted);
            }
        }

        private void processSample(MediaCodec codec, int outputIndex, long presentationUs)
                throws IOException {
            long sampleStarted = System.nanoTime();
            long operationStarted = System.nanoTime();
            Image image = codec.getOutputImage(outputIndex);
            profiler.add("output_image_acquire", System.nanoTime() - operationStarted);
            if (image == null || image.getFormat() != ImageFormat.YUV_420_888) {
                if (image != null) image.close();
                throw new IOException(
                        "The device decoder did not expose YUV_420_888 output. Decoder: "
                                + decoderName
                );
            }
            int addedRows = 0;
            try {
                AnalysisVideoDecoder.requireOutput(codec.getOutputFormat(outputIndex), trackFormat);
                YuvColorConversion.Profile color = DecodedVideoColor.resolve(
                        codec.getOutputFormat(outputIndex), trackFormat);
                if (wantsShared(presentationUs)) {
                    operationStarted = System.nanoTime();
                    if (parallelSharedIndexed) {
                        int first = sharedTarget;
                        int end = sharedTarget + 1;
                        while (end < sharedEnd && sharedPresentationUs[end] == presentationUs) end++;
                        shared.acceptIndexed(first, end, image, presentationUs, color);
                        sharedTarget = end;
                    } else {
                        shared.accept(image, presentationUs, color);
                    }
                    profiler.add("shared_consumer_prepare_submit", System.nanoTime() - operationStarted);
                }
                // A second consumer may request a frame that AV does not select.
                if (target >= rowEnd
                        || samplePlan.selectedPresentationUs()[target] != presentationUs) return;
                operationStarted = System.nanoTime();
                if (yuvCropSampler == null || !yuvCropSampler.matches(image)) {
                    yuvCropSampler = new YuvCropSampler(image, roi, media.rotation());
                    profiler.add("yuv_sampler_setup", System.nanoTime() - operationStarted);
                    operationStarted = System.nanoTime();
                }
                Mat rgba = yuvCropSampler.convert(image, color.conversion());
                profiler.add("yuv_crop_scale_color", System.nanoTime() - operationStarted);
                try {
                    // Repeated target rows must reuse this selected image, not consume
                    // successive decoder outputs with unrelated timestamps.
                    while (target < rowEnd
                            && samplePlan.selectedPresentationUs()[target] == presentationUs) {
                        Mat submitted = rgba.clone();
                        try {
                            operationStarted = System.nanoTime();
                            boolean store = target >= resumedRows;
                            rowSink.submit(target, submitted, store, cancelled);
                            profiler.add("feature_queue_backpressure", System.nanoTime() - operationStarted);
                            submitted = null;
                        } finally {
                            if (submitted != null) submitted.release();
                        }
                        double timestampErrorMs = Math.abs(presentationUs / 1000.0 - times[target] * 1000.0);
                        sampleTimestampErrorTotalMs += timestampErrorMs;
                        sampleTimestampErrorMaxMs = Math.max(sampleTimestampErrorMaxMs, timestampErrorMs);
                        if (target >= resumedRows) addedRows++;
                        target++;
                    }
                } finally {
                    rgba.release();
                }
            } finally {
                image.close();
            }
            if (addedRows > 0) {
                progressTracker.onRowsCompleted(addedRows, presentationUs);
            }
            profiler.add("sampled_frame_total", System.nanoTime() - sampleStarted);
        }

        @Override
        public void onOutputFormatChanged(MediaCodec codec, MediaFormat format) {}

        @Override
        public void onError(MediaCodec codec, MediaCodec.CodecException error) {
            fail(error);
        }

        boolean isComplete() {
            return completion.getCount() == 0;
        }

        void awaitStep(long millis) throws InterruptedException {
            completion.await(millis, TimeUnit.MILLISECONDS);
        }

        void awaitCompletion() throws IOException {
            try {
                while (!completion.await(25, TimeUnit.MILLISECONDS)) {
                    if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                    rowSink.throwIfFailed();
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while waiting for video decoder", interrupted);
            }
            throwIfFailed();
            rowSink.throwIfFailed();
        }

        private void fail(Throwable error) {
            failure.compareAndSet(null, error);
            if (anyChunkFailed != null) anyChunkFailed.set(true);
            completion.countDown();
        }

        void throwIfFailed() throws IOException {
            Throwable error = failure.get();
            if (error == null) return;
            if (error instanceof IOException io) throw io;
            throw new IOException("Asynchronous video decoder failed", error);
        }

        int targetCount() { return target; }
        int decodeOnlySourceFrames() { return decodeOnlySourceFrames; }
        int skippedNonRefFrames() { return skippedNonRefFrames; }
        int decoderOutputFrames() { return decoderOutputFrames; }
        double sampleTimestampErrorTotalMs() { return sampleTimestampErrorTotalMs; }
        double maxSampleTimestampErrorMilliseconds() { return sampleTimestampErrorMaxMs; }
    }

    static Mat imageToAnalysisRgba(Image image, AnalysisTypes.Roi roi, int rotation,
            YuvColorConversion color) {
        return new YuvCropSampler(image, roi, rotation).convert(image, color);
    }

    static final class YuvCropSampler {
        private final Rect crop;
        private final int yRowStride;
        private final int yPixelStride;
        private final int uRowStride;
        private final int uPixelStride;
        private final int vRowStride;
        private final int vPixelStride;
        private final int outputWidth;
        private final int outputHeight;
        private final int pixelCount;
        private final int[] yOffsets;
        private final int[] uOffsets;
        private final int[] vOffsets;
        private final byte[] rgba;
        private final YuvAreaResampler areaResampler;

        YuvCropSampler(Image image, AnalysisTypes.Roi roi, int rotation) {
            this(
                    image, roi, rotation,
                    FeatureSchema.ANALYSIS_WIDTH, FeatureSchema.ANALYSIS_HEIGHT, true
            );
        }

        YuvCropSampler(
                Image image,
                AnalysisTypes.Roi roi,
                int rotation,
                int outputWidth,
                int outputHeight
        ) {
            // Specialist serving-side/switch models retain their existing sampler.
            this(image, roi, rotation, outputWidth, outputHeight, false);
        }

        private YuvCropSampler(Image image, AnalysisTypes.Roi roi, int rotation,
                int outputWidth, int outputHeight, boolean area) {
            if (outputWidth <= 0 || outputHeight <= 0) {
                throw new IllegalArgumentException("Output dimensions must be positive");
            }
            Image.Plane[] planes = image.getPlanes();
            if (planes.length < 3) {
                throw new IllegalArgumentException("YUV image has fewer than three planes");
            }
            this.outputWidth = outputWidth;
            this.outputHeight = outputHeight;
            pixelCount = outputWidth * outputHeight;
            yOffsets = area ? null : new int[pixelCount];
            uOffsets = area ? null : new int[pixelCount];
            vOffsets = area ? null : new int[pixelCount];
            rgba = area ? null : new byte[pixelCount * 4];
            crop = new Rect(image.getCropRect());
            yRowStride = planes[0].getRowStride();
            yPixelStride = planes[0].getPixelStride();
            uRowStride = planes[1].getRowStride();
            uPixelStride = planes[1].getPixelStride();
            vRowStride = planes[2].getRowStride();
            vPixelStride = planes[2].getPixelStride();
            areaResampler = area ? new YuvAreaResampler(
                    crop.left, crop.top, crop.width(), crop.height(), rotation,
                    roi.x(), roi.y(), roi.width(), roi.height(), outputWidth, outputHeight
            ) : null;
            if (area) return;

            int index = 0;
            for (int y = 0; y < outputHeight; y++) {
                double displayV = roi.y()
                        + (y + 0.5) / outputHeight * roi.height();
                for (int x = 0; x < outputWidth; x++) {
                    double displayU = roi.x()
                            + (x + 0.5) / outputWidth * roi.width();
                    double sourceU;
                    double sourceV;
                    switch (rotation) {
                        case 90 -> { sourceU = displayV; sourceV = 1 - displayU; }
                        case 180 -> { sourceU = 1 - displayU; sourceV = 1 - displayV; }
                        case 270 -> { sourceU = 1 - displayV; sourceV = displayU; }
                        default -> { sourceU = displayU; sourceV = displayV; }
                    }
                    int sourceX = clamp(
                            crop.left + (int) Math.floor(sourceU * crop.width()),
                            crop.left, crop.right - 1
                    );
                    int sourceY = clamp(
                            crop.top + (int) Math.floor(sourceV * crop.height()),
                            crop.top, crop.bottom - 1
                    );
                    yOffsets[index] = sourceY * yRowStride + sourceX * yPixelStride;
                    int chromaX = sourceX / 2;
                    int chromaY = sourceY / 2;
                    uOffsets[index] = chromaY * uRowStride + chromaX * uPixelStride;
                    vOffsets[index] = chromaY * vRowStride + chromaX * vPixelStride;
                    index++;
                }
            }
        }

        boolean matches(Image image) {
            Image.Plane[] planes = image.getPlanes();
            if (planes.length < 3 || !crop.equals(image.getCropRect())) return false;
            return yRowStride == planes[0].getRowStride()
                    && yPixelStride == planes[0].getPixelStride()
                    && uRowStride == planes[1].getRowStride()
                    && uPixelStride == planes[1].getPixelStride()
                    && vRowStride == planes[2].getRowStride()
                    && vPixelStride == planes[2].getPixelStride();
        }

        Mat convert(Image image, YuvColorConversion color) {
            Image.Plane[] planes = image.getPlanes();
            ByteBuffer yBuffer = planes[0].getBuffer().duplicate();
            ByteBuffer uBuffer = planes[1].getBuffer().duplicate();
            ByteBuffer vBuffer = planes[2].getBuffer().duplicate();
            if (areaResampler != null) {
                byte[] downsampled = areaResampler.convert(
                        yBuffer, yRowStride, yPixelStride,
                        uBuffer, uRowStride, uPixelStride,
                        vBuffer, vRowStride, vPixelStride, color
                );
                Mat result = new Mat(outputHeight, outputWidth, CvType.CV_8UC4);
                result.put(0, 0, downsampled);
                return result;
            }
            int outputIndex = 0;
            for (int index = 0; index < pixelCount; index++) {
                int yValue = yBuffer.get(yOffsets[index]) & 0xff;
                int uValue = uBuffer.get(uOffsets[index]) & 0xff;
                int vValue = vBuffer.get(vOffsets[index]) & 0xff;
                int rgb = color.rgb(yValue, uValue, vValue);
                rgba[outputIndex++] = (byte) (rgb >> 16);
                rgba[outputIndex++] = (byte) (rgb >> 8);
                rgba[outputIndex++] = (byte) rgb;
                rgba[outputIndex++] = (byte) 255;
            }
            Mat result = new Mat(
                    outputHeight,
                    outputWidth,
                    CvType.CV_8UC4
            );
            result.put(0, 0, rgba);
            return result;
        }
    }

    static int findTrack(MediaExtractor extractor, String prefix) {
        for (int index = 0; index < extractor.getTrackCount(); index++) {
            String mime = extractor.getTrackFormat(index).getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith(prefix)) return index;
        }
        return -1;
    }

    /** Join a codec callback thread without allowing executor cancellation to skip the join. */
    private static void joinHandlerThread(HandlerThread thread) {
        boolean interrupted = false;
        try {
            while (thread.isAlive()) {
                try {
                    thread.join(5_000);
                } catch (InterruptedException error) {
                    // shutdownNow() interrupts the analysis thread while callback teardown still
                    // needs to finish. Preserve the flag after the callback thread is quiescent.
                    interrupted = true;
                }
            }
        } finally {
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    private static int clamp(int value, int lower, int upper) {
        return Math.max(lower, Math.min(upper, value));
    }

    /**
     * Per-chunk sequential OpenCV feature worker for multi-chunk parallel decoding.
     * Saves {@code firstRgba} (for chunks {@code > 0}) and {@code lastRgba} so the coordinator
     * can compute bit-exact cross-chunk boundary rows via {@code extractPair}.
     */
    private static final class ChunkFeatureWorker implements RowSink, AutoCloseable {
        private static final int QUEUE_CAPACITY = 4;
        private static final ChunkTask FINISH = new ChunkTask(-1, null);

        private final float[] output;
        private final int chunkIndex;
        private final int rowStart;
        private final int rowEnd;
        private final ArrayBlockingQueue<ChunkTask> queue = new ArrayBlockingQueue<>(QUEUE_CAPACITY);
        private final AtomicReference<Throwable> failure = new AtomicReference<>();
        private final NanoProfiler profiler = new NanoProfiler();
        private final VisualFeatureExtractor extractor = new VisualFeatureExtractor(
                FeatureSchema.ANALYSIS_WIDTH,
                FeatureSchema.ANALYSIS_HEIGHT
        );
        private final Thread thread;
        private volatile boolean closeRequested;
        private volatile Mat firstRgba;
        private volatile Mat lastRgba;

        ChunkFeatureWorker(float[] output, int chunkIndex, int rowStart, int rowEnd) {
            this.output = output;
            this.chunkIndex = chunkIndex;
            this.rowStart = rowStart;
            this.rowEnd = rowEnd;
            this.thread = new Thread(this::run, "VolleySplice-OpenCV-Chunk-" + chunkIndex);
            this.thread.start();
        }

        @Override
        public void submit(int rowIndex, Mat rgba, boolean storeResult, BooleanSupplier cancelled)
                throws IOException {
            ChunkTask task = new ChunkTask(rowIndex, rgba);
            try {
                while (true) {
                    throwIfFailed();
                    if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                    if (queue.offer(task, 10, TimeUnit.MILLISECONDS)) return;
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while waiting for chunk OpenCV worker", interrupted);
            }
        }

        void finish(BooleanSupplier cancelled) throws IOException {
            try {
                while (thread.isAlive()) {
                    throwIfFailed();
                    if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                    if (queue.offer(FINISH, 10, TimeUnit.MILLISECONDS)) break;
                }
                while (thread.isAlive()) {
                    thread.join(25);
                    if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                }
                throwIfFailed();
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while finishing chunk OpenCV worker", interrupted);
            }
        }

        @Override
        public void throwIfFailed() throws IOException {
            Throwable error = failure.get();
            if (error == null) return;
            if (error instanceof IOException io) throw io;
            throw new IOException("Chunk OpenCV worker failed", error);
        }

        Mat firstRgba() { return firstRgba; }
        Mat lastRgba() { return lastRgba; }

        Map<String, Double> performanceMilliseconds() {
            return profiler.milliseconds();
        }

        private void run() {
            long wallStarted = System.nanoTime();
            long cpuStarted = Debug.threadCpuTimeNanos();
            try {
                while (true) {
                    ChunkTask task = queue.take();
                    if (task == FINISH) break;
                    try {
                        int rowIndex = task.rowIndex();
                        Mat rgba = task.rgba();
                        if (chunkIndex > 0 && rowIndex == rowStart) {
                            firstRgba = rgba.clone();
                            if (rowIndex == rowEnd - 1) {
                                lastRgba = rgba.clone();
                            } else {
                                // Seed extractor.previousGray so rowStart + 1 matches sequential decode.
                                long operationStarted = System.nanoTime();
                                extractor.extract(rgba);
                                profiler.add("opencv_feature_call", System.nanoTime() - operationStarted);
                            }
                        } else {
                            long operationStarted = System.nanoTime();
                            float[] row = extractor.extract(rgba);
                            profiler.add("opencv_feature_call", System.nanoTime() - operationStarted);
                            operationStarted = System.nanoTime();
                            System.arraycopy(
                                    row, 0, output,
                                    rowIndex * FeatureSchema.FRAME.size(), row.length
                            );
                            profiler.add("feature_matrix_copy", System.nanoTime() - operationStarted);
                            if (rowIndex == rowEnd - 1) {
                                lastRgba = rgba.clone();
                            }
                        }
                    } finally {
                        task.release();
                    }
                }
            } catch (Throwable error) {
                if (!closeRequested || !(error instanceof InterruptedException)) {
                    failure.compareAndSet(null, error);
                }
            } finally {
                ChunkTask pending;
                while ((pending = queue.poll()) != null) pending.release();
                extractor.close();
                mergeProfilerMilliseconds(profiler, "opencv/", extractor.performanceMilliseconds());
                profiler.add("feature_worker_thread_cpu", Debug.threadCpuTimeNanos() - cpuStarted);
                profiler.add("feature_worker_wall", System.nanoTime() - wallStarted);
            }
        }

        @Override
        public void close() {
            closeRequested = true;
            if (thread.isAlive()) thread.interrupt();
            boolean interrupted = false;
            while (thread.isAlive()) {
                try {
                    thread.join(5_000);
                } catch (InterruptedException error) {
                    interrupted = true;
                }
            }
            ChunkTask pending;
            while ((pending = queue.poll()) != null) pending.release();
            if (firstRgba != null) {
                firstRgba.release();
                firstRgba = null;
            }
            if (lastRgba != null) {
                lastRgba.release();
                lastRgba = null;
            }
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    private record ChunkTask(int rowIndex, Mat rgba) {
        void release() {
            if (rgba != null) rgba.release();
        }
    }

    /**
     * Multi-threaded OpenCV feature worker pool for single-codec mode ({@code K = 1}).
     * Uses stateless {@link VisualFeatureExtractor#extractPair(Mat, Mat)} across up to 2 worker
     * threads with ordered commit to {@code output} and {@code cacheWriter}.
     */
    private static final class FeatureWorker implements RowSink, AutoCloseable {
        private static final int QUEUE_CAPACITY = 8;
        private static final SampleTask FINISH = new SampleTask(-1, -1, null, null);

        private final float[] output;
        private final double[] times;
        private final NativeFeatureCache.VisualWriter cacheWriter;
        private final ArrayBlockingQueue<SampleTask> queue = new ArrayBlockingQueue<>(QUEUE_CAPACITY);
        private final AtomicReference<Throwable> failure = new AtomicReference<>();
        private final NanoProfiler profiler = new NanoProfiler();
        private final Thread[] threads;
        private final long wallStarted = System.nanoTime();
        private final Object commitLock = new Object();
        private final HashMap<Integer, CompletedRow> pendingCommits = new HashMap<>();
        private int nextSubmitSeq;
        private int nextCommitSeq;
        private Mat lastSubmittedRgba;
        private volatile boolean closeRequested;

        FeatureWorker(float[] output) {
            this(output, null, null);
        }

        FeatureWorker(
                float[] output,
                double[] times,
                NativeFeatureCache.VisualWriter cacheWriter
        ) {
            this.output = output;
            this.times = times;
            this.cacheWriter = cacheWriter;
            int workerCount = Math.min(2, Math.max(1, Runtime.getRuntime().availableProcessors()));
            this.threads = new Thread[workerCount];
            for (int i = 0; i < workerCount; i++) {
                final int workerId = i;
                threads[i] = new Thread(() -> runWorker(workerId), "VolleySplice-OpenCV-" + i);
                threads[i].start();
            }
        }

        void submit(int rowIndex, Mat rgba, BooleanSupplier cancelled) throws IOException {
            submit(rowIndex, rgba, true, cancelled);
        }

        @Override
        public void submit(
                int rowIndex,
                Mat rgba,
                boolean storeResult,
                BooleanSupplier cancelled
        ) throws IOException {
            throwIfFailed();
            if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
            Mat prevCopy = lastSubmittedRgba != null ? lastSubmittedRgba.clone() : null;
            Mat nextLast = rgba.clone();
            if (!storeResult) {
                // Resume priming row only needs to seed prevRgba for the next row.
                if (lastSubmittedRgba != null) lastSubmittedRgba.release();
                lastSubmittedRgba = nextLast;
                if (prevCopy != null) prevCopy.release();
                rgba.release();
                return;
            }
            SampleTask task = new SampleTask(nextSubmitSeq, rowIndex, prevCopy, rgba);
            boolean enqueued = false;
            try {
                while (true) {
                    throwIfFailed();
                    if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                    if (queue.offer(task, 10, TimeUnit.MILLISECONDS)) {
                        enqueued = true;
                        nextSubmitSeq++;
                        if (lastSubmittedRgba != null) lastSubmittedRgba.release();
                        lastSubmittedRgba = nextLast;
                        return;
                    }
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while waiting for OpenCV feature worker", interrupted);
            } finally {
                if (!enqueued) {
                    // Caller releases rgba on throw; only release our internal clones.
                    if (prevCopy != null) prevCopy.release();
                    nextLast.release();
                }
            }
        }

        void finish(BooleanSupplier cancelled) throws IOException {
            try {
                for (int i = 0; i < threads.length; i++) {
                    while (anyAlive()) {
                        throwIfFailed();
                        if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                        if (queue.offer(FINISH, 10, TimeUnit.MILLISECONDS)) break;
                    }
                }
                for (Thread thread : threads) {
                    while (thread.isAlive()) {
                        thread.join(25);
                        if (cancelled.getAsBoolean()) throw new InterruptedExceptionAsIo();
                    }
                }
                profiler.add("feature_worker_wall", System.nanoTime() - wallStarted);
                throwIfFailed();
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while finishing OpenCV feature worker", interrupted);
            } finally {
                if (lastSubmittedRgba != null) {
                    lastSubmittedRgba.release();
                    lastSubmittedRgba = null;
                }
            }
        }

        private boolean anyAlive() {
            for (Thread thread : threads) {
                if (thread.isAlive()) return true;
            }
            return false;
        }

        @Override
        public void throwIfFailed() throws IOException {
            Throwable error = failure.get();
            if (error == null) return;
            if (error instanceof IOException io) throw io;
            throw new IOException("OpenCV feature worker failed", error);
        }

        Map<String, Double> performanceMilliseconds() {
            return profiler.milliseconds();
        }

        private void runWorker(int workerId) {
            long cpuStarted = Debug.threadCpuTimeNanos();
            VisualFeatureExtractor extractor = new VisualFeatureExtractor(
                    FeatureSchema.ANALYSIS_WIDTH,
                    FeatureSchema.ANALYSIS_HEIGHT
            );
            try {
                while (true) {
                    SampleTask task = queue.take();
                    if (task == FINISH) break;
                    try {
                        long operationStarted = System.nanoTime();
                        float[] row = extractor.extractPair(task.prevRgba(), task.rgba());
                        profiler.add("opencv_feature_call", System.nanoTime() - operationStarted);
                        commitRow(task.seq(), task.rowIndex(), row);
                    } finally {
                        task.release();
                    }
                }
            } catch (Throwable error) {
                if (!closeRequested || !(error instanceof InterruptedException)) {
                    failure.compareAndSet(null, error);
                }
            } finally {
                extractor.close();
                mergeProfilerMilliseconds(profiler, "opencv/", extractor.performanceMilliseconds());
                profiler.add("feature_worker_thread_cpu", Debug.threadCpuTimeNanos() - cpuStarted);
            }
        }

        private void commitRow(int seq, int rowIndex, float[] row) throws IOException {
            synchronized (commitLock) {
                pendingCommits.put(seq, new CompletedRow(rowIndex, row));
                CompletedRow ready;
                while ((ready = pendingCommits.remove(nextCommitSeq)) != null) {
                    long operationStarted = System.nanoTime();
                    System.arraycopy(
                            ready.values(), 0, output,
                            ready.rowIndex() * FeatureSchema.FRAME.size(), ready.values().length
                    );
                    profiler.add("feature_matrix_copy", System.nanoTime() - operationStarted);
                    if (cacheWriter != null) {
                        cacheWriter.append(ready.rowIndex(), times[ready.rowIndex()], ready.values());
                    }
                    nextCommitSeq++;
                }
            }
        }

        @Override
        public void close() {
            closeRequested = true;
            for (Thread thread : threads) {
                if (thread.isAlive()) thread.interrupt();
            }
            boolean interrupted = false;
            for (Thread thread : threads) {
                while (thread.isAlive()) {
                    try {
                        thread.join(5_000);
                    } catch (InterruptedException error) {
                        interrupted = true;
                    }
                }
            }
            SampleTask pending;
            while ((pending = queue.poll()) != null) pending.release();
            if (lastSubmittedRgba != null) {
                lastSubmittedRgba.release();
                lastSubmittedRgba = null;
            }
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    private record CompletedRow(int rowIndex, float[] values) {}

    private record SampleTask(int seq, int rowIndex, Mat prevRgba, Mat rgba) {
        void release() {
            if (prevRgba != null) prevRgba.release();
            if (rgba != null) rgba.release();
        }
    }

    /** MediaExtractor flags are not the same bit field as MediaCodec flags. */
    private static int codecInputFlags(int extractorFlags) {
        return (extractorFlags & MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME) != 0
                ? MediaCodec.BUFFER_FLAG_PARTIAL_FRAME
                : 0;
    }

    private static final class InterruptedExceptionAsIo extends IOException {
        InterruptedExceptionAsIo() {
            super("Analysis cancelled");
        }
    }
}
