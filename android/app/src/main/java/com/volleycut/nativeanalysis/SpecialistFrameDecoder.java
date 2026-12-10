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
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;

import com.volleycut.video.AnalysisVideoDecoder;
import com.volleycut.video.DecodedVideoColor;
import com.volleycut.video.Mp4SampleReader;
import com.volleycut.video.Mp4TrackIndex;
import com.volleycut.video.NativeYuvArea;
import com.volleycut.video.NearestFrameSelection;
import com.volleycut.video.YuvColorConversion;

import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.io.Closeable;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.IntPredicate;

/**
 * One gap-aware decoder for the serving-side and team-switch specialists. Each dense segment is
 * decoded sequentially from its preceding sync frame using in-process MP4 sample reading,
 * {@code BUFFER_FLAG_DECODE_ONLY} + disposable non-reference frame skipping, reusable async
 * {@link MediaCodec} workers, and direct native YUV point conversion.
 */
final class SpecialistFrameDecoder {
    private static final long TIMEOUT_US = 10_000;
    private static final int MAX_WORKERS = 3;
    private static final int REORDER_LOOKAHEAD_PACKETS = 64;
    static final double MAX_SEQUENTIAL_GAP_SECONDS = 5.0;

    record Stats(
            int segments,
            int requestedFrames,
            long decoderOutputFrames,
            long convertedOutputFrames,
            double setupMilliseconds,
            double conversionMilliseconds,
            double wallMilliseconds
    ) {}

    record Samples(
            Map<Double, byte[]> servingGray,
            Map<Double, byte[]> sideSwitchBgr,
            Stats stats
    ) {}

    record Request(double time, boolean serving, boolean sideSwitch) {}

    record SegmentPlan(
            int seekSampleIndex,
            int endSampleIndexExclusive,
            Set<Long> materializedPts
    ) {}

    private record Converted(byte[] servingGray, byte[] sideSwitchBgr) {}

    private record SegmentResult(
            int completed,
            long decoderOutputFrames,
            long convertedOutputFrames,
            long setupNanos,
            long conversionNanos
    ) {}

    private static final class ContainerSource implements Closeable {
        final FileChannel channel;
        final Mp4TrackIndex.TrackIndex videoTrack;
        private final FileInputStream ownedStream;
        private final AssetFileDescriptor ownedAfd;

        ContainerSource(
                FileChannel channel,
                FileInputStream ownedStream,
                AssetFileDescriptor ownedAfd,
                Mp4TrackIndex.TrackIndex videoTrack
        ) {
            this.channel = channel;
            this.ownedStream = ownedStream;
            this.ownedAfd = ownedAfd;
            this.videoTrack = videoTrack;
        }

        @Override
        public void close() {
            try { channel.close(); } catch (IOException ignored) {}
            if (ownedStream != null) {
                try { ownedStream.close(); } catch (IOException ignored) {}
            }
            if (ownedAfd != null) {
                try { ownedAfd.close(); } catch (IOException ignored) {}
            }
        }
    }

    private final Context context;
    private final double maximumSequentialGapSeconds;
    private final boolean exactServingFrames;

    SpecialistFrameDecoder(Context context) {
        this(context, MAX_SEQUENTIAL_GAP_SECONDS);
    }

    SpecialistFrameDecoder(Context context, double maximumSequentialGapSeconds) {
        this(context, maximumSequentialGapSeconds, false);
    }

    private SpecialistFrameDecoder(
            Context context, double maximumSequentialGapSeconds, boolean exactServingFrames) {
        this.context = context.getApplicationContext();
        if (!(maximumSequentialGapSeconds > 0)) {
            throw new IllegalArgumentException("Maximum sequential gap must be positive");
        }
        this.maximumSequentialGapSeconds = maximumSequentialGapSeconds;
        this.exactServingFrames = exactServingFrames;
    }

    /** Neural serving quality features use the production web's preceding-frame contract. */
    Samples decodePrecedingServing(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] servingTimes,
            double[] sideSwitchTimes,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        return decodePrecedingServing(
                uri, media, roi, servingTimes, sideSwitchTimes, progress, cancelled, null
        );
    }

    /** Neural serving quality features with optional pre-indexed sorted presentation timestamps. */
    Samples decodePrecedingServing(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] servingTimes,
            double[] sideSwitchTimes,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled,
            long[] sortedVideoPresentationUs
    ) throws IOException {
        validate(servingTimes, "Serving-side");
        if (servingTimes.length == 0) {
            return decode(
                    uri, media, roi, servingTimes, sideSwitchTimes,
                    progress, cancelled, sortedVideoPresentationUs
            );
        }
        long started = System.nanoTime();
        progress.onProgress("specialist-frames", 0, "Reading serving-frame timestamps");
        ContainerSource container = null;
        try {
            long[] sorted;
            if (sortedVideoPresentationUs != null && sortedVideoPresentationUs.length > 0) {
                sorted = sortedVideoPresentationUs;
            } else {
                container = tryOpenContainer(uri);
                if (container != null) {
                    sorted = container.videoTrack.sortedPresentationUs();
                } else {
                    sorted = scanVideoPresentationUsWithExtractor(uri, cancelled);
                }
            }
            long[] selected = NearestFrameSelection.preceding(sorted, servingTimes);
            double[] actual = Arrays.stream(selected).mapToDouble(pts -> pts / 1e6).toArray();
            double planningMs = (System.nanoTime() - started) / 1e6;
            Samples sampled = new SpecialistFrameDecoder(
                    context, maximumSequentialGapSeconds, true
            ).decodeInternal(
                    uri, media, roi, Arrays.stream(actual).distinct().toArray(),
                    sideSwitchTimes, progress, cancelled, container
            );
            LinkedHashMap<Double, byte[]> serving = new LinkedHashMap<>();
            for (int i = 0; i < servingTimes.length; i++) {
                byte[] frame = sampled.servingGray().get(actual[i]);
                if (frame == null) throw new IOException("A preceding serving image is missing");
                serving.put(servingTimes[i], frame);
            }
            Stats stats = sampled.stats();
            return new Samples(
                    Map.copyOf(serving),
                    sampled.sideSwitchBgr(),
                    new Stats(
                            stats.segments(),
                            servingTimes.length + sideSwitchTimes.length,
                            stats.decoderOutputFrames(),
                            stats.convertedOutputFrames(),
                            stats.setupMilliseconds() + planningMs,
                            stats.conversionMilliseconds(),
                            stats.wallMilliseconds() + planningMs
                    )
            );
        } finally {
            if (container != null) container.close();
        }
    }

    Samples decode(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] servingTimes,
            double[] sideSwitchTimes,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        return decode(
                uri, media, roi, servingTimes, sideSwitchTimes, progress, cancelled, null
        );
    }

    Samples decode(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] servingTimes,
            double[] sideSwitchTimes,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled,
            long[] sortedVideoPresentationUs
    ) throws IOException {
        return decodeInternal(
                uri, media, roi, servingTimes, sideSwitchTimes, progress, cancelled, null
        );
    }

    private Samples decodeInternal(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] servingTimes,
            double[] sideSwitchTimes,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled,
            ContainerSource preopenedContainer
    ) throws IOException {
        validate(servingTimes, "Serving-side");
        validate(sideSwitchTimes, "Team-switch");
        TreeMap<Double, boolean[]> merged = new TreeMap<>();
        for (double time : servingTimes) {
            merged.computeIfAbsent(time, ignored -> new boolean[2])[0] = true;
        }
        for (double time : sideSwitchTimes) {
            merged.computeIfAbsent(time, ignored -> new boolean[2])[1] = true;
        }
        if (merged.isEmpty()) {
            return new Samples(Map.of(), Map.of(), new Stats(0, 0, 0, 0, 0, 0, 0));
        }
        ArrayList<Request> requests = new ArrayList<>(merged.size());
        merged.forEach((time, flags) -> requests.add(new Request(time, flags[0], flags[1])));
        List<List<Request>> segments = segments(requests, maximumSequentialGapSeconds);

        ContainerSource ownedContainer = null;
        try {
            ContainerSource container = preopenedContainer;
            if (container == null) {
                ownedContainer = tryOpenContainer(uri);
                container = ownedContainer;
            }
            if (container != null) {
                return decodeWithMp4Index(
                        uri, media, roi, requests, segments, servingTimes.length,
                        sideSwitchTimes.length, container, progress, cancelled
                );
            }
            return decodeWithExtractorFallback(
                    uri, media, roi, requests, segments, servingTimes.length,
                    sideSwitchTimes.length, progress, cancelled
            );
        } finally {
            if (ownedContainer != null) ownedContainer.close();
        }
    }

    private Samples decodeWithMp4Index(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            List<Request> allRequests,
            List<List<Request>> segments,
            int expectedServingCount,
            int expectedSideSwitchCount,
            ContainerSource container,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        long wallStarted = System.nanoTime();
        long initialSetupStarted = System.nanoTime();
        MediaFormat baseFormat = extractVideoTrackFormat(uri);
        String baseMime = baseFormat.getString(MediaFormat.KEY_MIME);
        if (baseMime == null) throw new IOException("Video track has no MIME type");

        long durationUs = Math.round(media.durationSeconds() * 1_000_000);
        // Probe codec once to determine resolved MIME and maxSupportedInstances.
        MediaFormat firstWorkerFormat = prepareWorkerFormat(baseFormat);
        MediaCodec firstCodec = AnalysisVideoDecoder.create(firstWorkerFormat);
        String resolvedMime = firstWorkerFormat.getString(MediaFormat.KEY_MIME);
        if (resolvedMime == null) resolvedMime = baseMime;
        int maxSupportedInstances = 1;
        try {
            MediaCodecInfo.CodecCapabilities caps =
                    firstCodec.getCodecInfo().getCapabilitiesForType(resolvedMime);
            maxSupportedInstances = Math.max(1, caps.getMaxSupportedInstances());
        } catch (RuntimeException ignored) {
            maxSupportedInstances = 1;
        }

        int desiredWorkers = Math.min(
                segments.size(),
                Math.min(
                        MAX_WORKERS,
                        Math.min(
                                Math.max(1, Runtime.getRuntime().availableProcessors() - 1),
                                maxSupportedInstances
                        )
                )
        );

        // Precompute exact per-segment decode plans once before launching workers.
        List<SegmentPlan> plans = new ArrayList<>(segments.size());
        try (Mp4SampleReader planReader = new Mp4SampleReader(
                container.channel, container.videoTrack, false)) {
            String planMime = resolvedMime;
            IntPredicate idrCheck = sampleIndex -> {
                try {
                    planReader.seekToSample(sampleIndex);
                    return planReader.isCurrentSampleIdr(planMime);
                } catch (IOException ignored) {
                    return false;
                }
            };
            for (List<Request> segment : segments) {
                plans.add(planSegment(
                        container.videoTrack, segment, durationUs, exactServingFrames, idrCheck
                ));
            }
        }
        long initialSetupNanos = System.nanoTime() - initialSetupStarted;

        ConcurrentHashMap<Double, byte[]> serving = new ConcurrentHashMap<>(expectedServingCount * 2);
        ConcurrentHashMap<Double, byte[]> switches = new ConcurrentHashMap<>(expectedSideSwitchCount * 2);
        AtomicInteger nextSegmentIdx = new AtomicInteger(0);
        AtomicInteger completedFrames = new AtomicInteger(0);
        Object progressLock = new Object();
        AtomicLong totalDecodedOutputs = new AtomicLong(0);
        AtomicLong totalConvertedOutputs = new AtomicLong(0);
        AtomicLong totalSetupNanos = new AtomicLong(initialSetupNanos);
        AtomicLong totalConversionNanos = new AtomicLong(0);
        AtomicReference<Throwable> firstError = new AtomicReference<>();

        List<AsyncCodecWorker> workers = new ArrayList<>(desiredWorkers);
        try {
            // Configure worker 0 using firstCodec.
            long w0SetupStart = System.nanoTime();
            workers.add(new AsyncCodecWorker(
                    0, firstCodec, firstWorkerFormat, resolvedMime,
                    container, media, roi, durationUs, exactServingFrames,
                    allRequests.size(), segments, plans, nextSegmentIdx,
                    serving, switches, completedFrames, progressLock,
                    totalDecodedOutputs, totalConvertedOutputs, totalConversionNanos,
                    firstError, progress, cancelled
            ));
            firstCodec = null;
            totalSetupNanos.addAndGet(System.nanoTime() - w0SetupStart);

            // Best-effort additional workers; fall back cleanly on codec instance limits.
            for (int w = 1; w < desiredWorkers; w++) {
                long wSetupStart = System.nanoTime();
                MediaCodec extraCodec = null;
                try {
                    MediaFormat workerFormat = prepareWorkerFormat(baseFormat);
                    extraCodec = AnalysisVideoDecoder.create(workerFormat);
                    String workerMime = workerFormat.getString(MediaFormat.KEY_MIME);
                    if (workerMime == null) workerMime = resolvedMime;
                    workers.add(new AsyncCodecWorker(
                            w, extraCodec, workerFormat, workerMime,
                            container, media, roi, durationUs, exactServingFrames,
                            allRequests.size(), segments, plans, nextSegmentIdx,
                            serving, switches, completedFrames, progressLock,
                            totalDecodedOutputs, totalConvertedOutputs, totalConversionNanos,
                            firstError, progress, cancelled
                    ));
                    extraCodec = null;
                    totalSetupNanos.addAndGet(System.nanoTime() - wSetupStart);
                } catch (RuntimeException | IOException ignored) {
                    if (extraCodec != null) {
                        try { extraCodec.release(); } catch (RuntimeException ignored2) {}
                    }
                    break;
                }
            }

            if (workers.size() == 1) {
                workers.get(0).runLoop();
            } else {
                List<Thread> threads = new ArrayList<>(workers.size() - 1);
                for (int w = 1; w < workers.size(); w++) {
                    AsyncCodecWorker worker = workers.get(w);
                    Thread t = new Thread(worker::runLoop, "volleycut-specialist-w" + w);
                    t.start();
                    threads.add(t);
                }
                workers.get(0).runLoop();
                boolean interrupted = false;
                for (Thread t : threads) {
                    while (t.isAlive()) {
                        try {
                            t.join();
                        } catch (InterruptedException e) {
                            interrupted = true;
                        }
                    }
                }
                if (interrupted) Thread.currentThread().interrupt();
            }
        } finally {
            if (firstCodec != null) {
                try { firstCodec.release(); } catch (RuntimeException ignored) {}
            }
            for (AsyncCodecWorker worker : workers) {
                worker.close();
            }
        }

        Throwable error = firstError.get();
        if (error != null) {
            if (error instanceof IOException io) throw io;
            if (error instanceof RuntimeException rt) throw rt;
            throw new IOException("Specialist frame decode failed", error);
        }
        if (cancelled.getAsBoolean()) {
            throw new IOException("Analysis cancelled");
        }
        if (serving.size() != expectedServingCount || switches.size() != expectedSideSwitchCount) {
            throw new IOException("Specialist frame sampling ended early");
        }
        long wallNanos = System.nanoTime() - wallStarted;
        return new Samples(
                Map.copyOf(serving),
                Map.copyOf(switches),
                new Stats(
                        segments.size(),
                        allRequests.size(),
                        totalDecodedOutputs.get(),
                        totalConvertedOutputs.get(),
                        totalSetupNanos.get() / 1_000_000.0,
                        totalConversionNanos.get() / 1_000_000.0,
                        wallNanos / 1_000_000.0
                )
        );
    }

    private Samples decodeWithExtractorFallback(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            List<Request> requests,
            List<List<Request>> segments,
            int expectedServingCount,
            int expectedSideSwitchCount,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        LinkedHashMap<Double, byte[]> serving = new LinkedHashMap<>();
        LinkedHashMap<Double, byte[]> switches = new LinkedHashMap<>();
        FrameConverter converter = new FrameConverter(media, roi);
        int completed = 0;
        long decodedOutputs = 0;
        long convertedOutputs = 0;
        long setupNanos = 0;
        long conversionNanos = 0;
        long wallNanos = 0;
        for (int segmentIndex = 0; segmentIndex < segments.size(); segmentIndex++) {
            if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
            List<Request> segment = segments.get(segmentIndex);
            long segmentStarted = System.nanoTime();
            SegmentResult result = decodeSegmentWithExtractor(
                    uri, media, segment, serving, switches,
                    converter, completed, requests.size(), segmentIndex, segments.size(),
                    progress, cancelled
            );
            wallNanos += System.nanoTime() - segmentStarted;
            completed += result.completed;
            decodedOutputs += result.decoderOutputFrames;
            convertedOutputs += result.convertedOutputFrames;
            setupNanos += result.setupNanos;
            conversionNanos += result.conversionNanos;
        }
        if (serving.size() != expectedServingCount || switches.size() != expectedSideSwitchCount) {
            throw new IOException("Specialist frame sampling ended early");
        }
        return new Samples(
                Map.copyOf(serving),
                Map.copyOf(switches),
                new Stats(
                        segments.size(), requests.size(), decodedOutputs, convertedOutputs,
                        setupNanos / 1_000_000.0,
                        conversionNanos / 1_000_000.0,
                        wallNanos / 1_000_000.0
                )
        );
    }

    private ContainerSource tryOpenContainer(Uri uri) {
        FileChannel channel = null;
        FileInputStream fis = null;
        AssetFileDescriptor afd = null;
        try {
            long baseOffset;
            long length;
            if ("file".equals(uri.getScheme()) && uri.getPath() != null) {
                File file = new File(uri.getPath());
                if (!file.isFile()) return null;
                channel = FileChannel.open(file.toPath(), StandardOpenOption.READ);
                baseOffset = 0L;
                length = channel.size();
            } else {
                afd = context.getContentResolver().openAssetFileDescriptor(uri, "r");
                if (afd == null) return null;
                fis = new FileInputStream(afd.getFileDescriptor());
                channel = fis.getChannel();
                baseOffset = afd.getStartOffset();
                length = afd.getLength();
            }
            Mp4TrackIndex.ContainerIndex index = Mp4TrackIndex.parse(channel, baseOffset, length);
            if (index == null || index.videoTrack() == null || index.videoTrack().sampleCount() <= 0) {
                closeQuietly(channel, fis, afd);
                return null;
            }
            return new ContainerSource(channel, fis, afd, index.videoTrack());
        } catch (IOException | SecurityException | IllegalArgumentException ignored) {
            closeQuietly(channel, fis, afd);
            return null;
        }
    }

    private static void closeQuietly(
            FileChannel channel, FileInputStream fis, AssetFileDescriptor afd) {
        if (channel != null) {
            try { channel.close(); } catch (IOException ignored) {}
        }
        if (fis != null) {
            try { fis.close(); } catch (IOException ignored) {}
        }
        if (afd != null) {
            try { afd.close(); } catch (IOException ignored) {}
        }
    }

    private MediaFormat extractVideoTrackFormat(Uri uri) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "video/");
            if (track < 0) throw new IOException("The selected file has no video track");
            return extractor.getTrackFormat(track);
        } finally {
            extractor.release();
        }
    }

    private static MediaFormat prepareWorkerFormat(MediaFormat baseFormat) {
        MediaFormat copy = new MediaFormat(baseFormat);
        copy.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
        );
        copy.setInteger(MediaFormat.KEY_OPERATING_RATE, 240);
        copy.setInteger(MediaFormat.KEY_PRIORITY, 1);
        return copy;
    }

    private long[] scanVideoPresentationUsWithExtractor(
            Uri uri, BooleanSupplier cancelled) throws IOException {
        ArrayList<Long> timestamps = new ArrayList<>();
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "video/");
            if (track < 0) throw new IOException("The selected file has no video track");
            extractor.selectTrack(track);
            do {
                if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
                long pts = extractor.getSampleTime();
                if (pts < 0) break;
                timestamps.add(pts);
            } while (extractor.advance());
        } finally {
            extractor.release();
        }
        return timestamps.stream().mapToLong(Long::longValue).sorted().toArray();
    }

    private static List<List<Request>> segments(List<Request> requests, double maximumGapSeconds) {
        ArrayList<List<Request>> result = new ArrayList<>();
        ArrayList<Request> current = new ArrayList<>();
        for (Request request : requests) {
            if (!current.isEmpty()
                    && request.time - current.get(current.size() - 1).time > maximumGapSeconds) {
                result.add(List.copyOf(current));
                current.clear();
            }
            current.add(request);
        }
        if (!current.isEmpty()) result.add(List.copyOf(current));
        return List.copyOf(result);
    }

    static int plannedSegmentCount(double[] sortedTimes) {
        validate(sortedTimes, "Specialist");
        if (sortedTimes.length == 0) return 0;
        int count = 1;
        for (int index = 1; index < sortedTimes.length; index++) {
            if (sortedTimes[index] - sortedTimes[index - 1] > MAX_SEQUENTIAL_GAP_SECONDS) count++;
        }
        return count;
    }

    static boolean shouldConvertOutput(
            long presentationUs,
            long targetUs,
            long durationUs,
            boolean finalOutput
    ) {
        boolean atOrAfterTarget = presentationUs + 1_000 >= targetUs;
        boolean nearDeclaredEnd = targetUs + 1_000_000 >= durationUs;
        boolean nearEndFallback = nearDeclaredEnd && presentationUs + 1_000_000 >= targetUs;
        return finalOutput || atOrAfterTarget || nearEndFallback;
    }

    static int terminalConversionEnd(
            int satisfiedEnd,
            int requestCount,
            long presentationUs,
            long lastTargetUs,
            long durationUs
    ) {
        // EOS can arrive in a separate empty output buffer. Preserve the last
        // actual image for a request just beyond its PTS, even when this image
        // also satisfies the preceding request. Include both consumers' formats.
        boolean terminal = lastTargetUs + 1_000_000 >= durationUs
                && presentationUs + 1_000_000 >= lastTargetUs;
        return satisfiedEnd < requestCount && terminal ? requestCount : satisfiedEnd;
    }

    /**
     * Computes the exact sync-frame start index, decode-order end index, and set of presentation
     * timestamps that must be materialized (not {@code BUFFER_FLAG_DECODE_ONLY} and not skipped)
     * for one segment.
     */
    static SegmentPlan planSegment(
            Mp4TrackIndex.TrackIndex track,
            List<Request> requests,
            long durationUs,
            boolean exactServingFrames,
            IntPredicate isSampleIdr
    ) {
        long firstTargetUs = Math.max(0L, Math.round(requests.get(0).time * 1_000_000));
        return planSegment(
                track.presentationUs(),
                track.syncSampleIndices(),
                track.findPreviousSyncIndex(firstTargetUs),
                requests,
                durationUs,
                exactServingFrames,
                isSampleIdr
        );
    }

    static SegmentPlan planSegment(
            long[] pts,
            int[] syncIndices,
            int initialSeekIdx,
            List<Request> requests,
            long durationUs,
            boolean exactServingFrames,
            IntPredicate isSampleIdr
    ) {
        int sampleCount = pts.length;
        long firstTargetUs = Math.max(0L, Math.round(requests.get(0).time * 1_000_000));
        long lastTargetUs = Math.round(requests.get(requests.size() - 1).time * 1_000_000);
        int seekIdx = initialSeekIdx;

        // Ensure open-GOP / exact-serving leading frames are never skipped by seeking too late.
        if (exactServingFrames) {
            int firstDecodeIdx = findDecodeIndexByPts(pts, firstTargetUs, seekIdx);
            if (firstDecodeIdx >= 0 && firstDecodeIdx < seekIdx) {
                seekIdx = latestSyncAtOrBefore(syncIndices, firstDecodeIdx);
            }
        }
        while (seekIdx > 0) {
            boolean syncAfterTarget = pts[seekIdx] > firstTargetUs;
            boolean openGopBeforeSync = isSampleIdr != null
                    && !isSampleIdr.test(seekIdx)
                    && firstTargetUs < pts[seekIdx];
            if ((exactServingFrames && syncAfterTarget) || openGopBeforeSync) {
                seekIdx = previousSyncBefore(syncIndices, seekIdx);
            } else {
                break;
            }
        }

        // Scan forward in decode order past lastTargetUs + reorder lookahead (or to EOF near end).
        boolean nearEnd = lastTargetUs + 1_000_000 >= durationUs;
        int pastLastTarget = 0;
        int scanEnd = seekIdx;
        while (scanEnd < sampleCount) {
            if (!nearEnd && pts[scanEnd] >= lastTargetUs) {
                pastLastTarget++;
                if (pastLastTarget >= REORDER_LOOKAHEAD_PACKETS) {
                    scanEnd++;
                    break;
                }
            }
            scanEnd++;
        }

        // On an open-GOP CRA seek (seekIdx > 0 and non-IDR), decoders discard leading RASL frames
        // whose PTS precedes the CRA's PTS; exclude those from simulation so we never rely on them
        // as the sole satisfier, while still materializing any RADL candidate within the 1ms window.
        boolean filterCraLeading = seekIdx > 0 && isSampleIdr != null && !isSampleIdr.test(seekIdx);
        long seekPts = pts[seekIdx];
        HashSet<Long> materialized = new HashSet<>(requests.size() * 2);
        int maxPacketIdx = seekIdx;
        int candCapacity = Math.max(0, scanEnd - seekIdx);
        Integer[] order = new Integer[candCapacity];
        int candCount = 0;
        for (int i = seekIdx; i < scanEnd; i++) {
            if (filterCraLeading && pts[i] < seekPts) {
                if (pts[i] + 1_000 >= firstTargetUs) {
                    materialized.add(pts[i]);
                    if (i > maxPacketIdx) maxPacketIdx = i;
                }
                continue;
            }
            order[candCount++] = i;
        }
        Arrays.sort(order, 0, candCount, (a, b) -> {
            int cmp = Long.compare(pts[a], pts[b]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });

        int target = 0;
        for (int k = 0; k < candCount && target < requests.size(); k++) {
            int pktIdx = order[k];
            long candPts = pts[pktIdx];
            boolean finalOutput = (scanEnd == sampleCount && k == candCount - 1);
            long targetUs = Math.round(requests.get(target).time * 1_000_000);
            boolean atOrAfterTarget = candPts + 1_000 >= targetUs;
            if (shouldConvertOutput(candPts, targetUs, durationUs, finalOutput)) {
                materialized.add(candPts);
                if (pktIdx > maxPacketIdx) maxPacketIdx = pktIdx;
                if (finalOutput || atOrAfterTarget) {
                    while (target < requests.size()
                            && (finalOutput || candPts + 1_000 >= Math.round(
                                    requests.get(target).time * 1_000_000))) {
                        target++;
                    }
                }
            }
        }

        if (exactServingFrames) {
            for (Request req : requests) {
                if (!req.serving) continue;
                long reqPts = Math.round(req.time * 1_000_000);
                materialized.add(reqPts);
                for (int i = seekIdx; i < scanEnd; i++) {
                    if (pts[i] == reqPts) {
                        if (i > maxPacketIdx) maxPacketIdx = i;
                        break;
                    }
                }
            }
        }

        int endPacketIdx = target < requests.size()
                ? sampleCount
                : Math.min(sampleCount, maxPacketIdx + 1);
        return new SegmentPlan(seekIdx, endPacketIdx, materialized);
    }

    private static int findDecodeIndexByPts(long[] pts, long targetPts, int hintIdx) {
        int n = pts.length;
        if (n == 0) return -1;
        int clamped = Math.max(0, Math.min(n - 1, hintIdx));
        if (pts[clamped] == targetPts) return clamped;
        for (int delta = 1; delta < n; delta++) {
            int right = clamped + delta;
            if (right < n && pts[right] == targetPts) return right;
            int left = clamped - delta;
            if (left >= 0 && pts[left] == targetPts) return left;
            if (right >= n && left < 0) break;
        }
        return -1;
    }

    private static int latestSyncAtOrBefore(int[] syncIndices, int sampleIndex) {
        if (syncIndices.length == 0) return 0;
        int lo = 0;
        int hi = syncIndices.length - 1;
        if (syncIndices[0] > sampleIndex) return 0;
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (syncIndices[mid] <= sampleIndex) lo = mid;
            else hi = mid - 1;
        }
        return syncIndices[lo];
    }

    private static int previousSyncBefore(int[] syncIndices, int currentSyncIndex) {
        if (syncIndices.length == 0) return 0;
        int prev = 0;
        for (int idx : syncIndices) {
            if (idx < currentSyncIndex) prev = idx;
            else break;
        }
        return prev;
    }

    /**
     * Reusable async {@link MediaCodec} worker that pulls segments from a shared queue and
     * serializes {@code flush() + start()} on its own {@link HandlerThread} to avoid callback races.
     */
    private static final class AsyncCodecWorker implements Closeable {
        private final MediaCodec codec;
        private final MediaFormat configuredFormat;
        private final String resolvedMime;
        private final Mp4SampleReader reader;
        private final FrameConverter converter;
        private final HandlerThread callbackThread;
        private final Handler callbackHandler;
        private final AnalysisTypes.MediaInfo media;
        private final long durationUs;
        private final boolean exactServingFrames;
        private final int totalRequests;
        private final List<List<Request>> segments;
        private final List<SegmentPlan> plans;
        private final AtomicInteger nextSegmentIdx;
        private final Map<Double, byte[]> serving;
        private final Map<Double, byte[]> switches;
        private final AtomicInteger completedFrames;
        private final Object progressLock;
        private final AtomicLong totalDecodedOutputs;
        private final AtomicLong totalConvertedOutputs;
        private final AtomicLong totalConversionNanos;
        private final AtomicReference<Throwable> firstError;
        private final AnalysisTypes.ProgressListener progress;
        private final BooleanSupplier cancelled;

        private boolean codecStarted;
        private SegmentState activeState;
        private int generation;

        private static final class SegmentState {
            final int generation;
            final int segmentIndex;
            final List<Request> requests;
            final SegmentPlan plan;
            final CountDownLatch done = new CountDownLatch(1);
            final AtomicReference<Throwable> error = new AtomicReference<>();
            boolean inputEnded;
            boolean finished;
            int target;
            Converted fallback;
            long decodedOutputs;
            long convertedOutputs;
            long conversionNanos;

            SegmentState(int generation, int segmentIndex, List<Request> requests, SegmentPlan plan) {
                this.generation = generation;
                this.segmentIndex = segmentIndex;
                this.requests = requests;
                this.plan = plan;
            }

            void complete() {
                finished = true;
                done.countDown();
            }

            void fail(Throwable t) {
                error.compareAndSet(null, t);
                finished = true;
                done.countDown();
            }
        }

        AsyncCodecWorker(
                int workerId,
                MediaCodec codec,
                MediaFormat configuredFormat,
                String resolvedMime,
                ContainerSource container,
                AnalysisTypes.MediaInfo media,
                AnalysisTypes.Roi roi,
                long durationUs,
                boolean exactServingFrames,
                int totalRequests,
                List<List<Request>> segments,
                List<SegmentPlan> plans,
                AtomicInteger nextSegmentIdx,
                Map<Double, byte[]> serving,
                Map<Double, byte[]> switches,
                AtomicInteger completedFrames,
                Object progressLock,
                AtomicLong totalDecodedOutputs,
                AtomicLong totalConvertedOutputs,
                AtomicLong totalConversionNanos,
                AtomicReference<Throwable> firstError,
                AnalysisTypes.ProgressListener progress,
                BooleanSupplier cancelled
        ) throws IOException {
            this.codec = codec;
            this.configuredFormat = configuredFormat;
            this.resolvedMime = resolvedMime;
            this.reader = new Mp4SampleReader(container.channel, container.videoTrack, false);
            this.converter = new FrameConverter(media, roi);
            this.media = media;
            this.durationUs = durationUs;
            this.exactServingFrames = exactServingFrames;
            this.totalRequests = totalRequests;
            this.segments = segments;
            this.plans = plans;
            this.nextSegmentIdx = nextSegmentIdx;
            this.serving = serving;
            this.switches = switches;
            this.completedFrames = completedFrames;
            this.progressLock = progressLock;
            this.totalDecodedOutputs = totalDecodedOutputs;
            this.totalConvertedOutputs = totalConvertedOutputs;
            this.totalConversionNanos = totalConversionNanos;
            this.firstError = firstError;
            this.progress = progress;
            this.cancelled = cancelled;

            this.callbackThread = new HandlerThread("volleycut-specialist-cb-" + workerId);
            this.callbackThread.start();
            this.callbackHandler = new Handler(callbackThread.getLooper());
            boolean configured = false;
            try {
                codec.setCallback(new Callback(), callbackHandler);
                codec.configure(configuredFormat, null, null, 0);
                AnalysisVideoDecoder.requireConfiguration(codec, configuredFormat);
                configured = true;
            } finally {
                if (!configured) {
                    callbackThread.quitSafely();
                    joinThread(callbackThread);
                    try { reader.close(); } catch (IOException ignored) {}
                }
            }
        }

        void runLoop() {
            while (firstError.get() == null && !cancelled.getAsBoolean()) {
                int segIdx = nextSegmentIdx.getAndIncrement();
                if (segIdx >= segments.size()) break;
                try {
                    runSegment(segIdx);
                } catch (Throwable t) {
                    firstError.compareAndSet(null, t);
                    break;
                }
            }
        }

        private void runSegment(int segIdx) throws IOException {
            List<Request> segRequests = segments.get(segIdx);
            SegmentPlan plan = plans.get(segIdx);
            SegmentState[] holder = new SegmentState[1];
            Throwable[] startError = new Throwable[1];
            CountDownLatch startedLatch = new CountDownLatch(1);
            if (codecStarted) {
                // Flush while activeState is null so Codec2 enters Flushed state and cannot post
                // any further callbacks from the previous segment.
                CountDownLatch flushedLatch = new CountDownLatch(1);
                Throwable[] flushError = new Throwable[1];
                callbackHandler.post(() -> {
                    try {
                        activeState = null;
                        generation++;
                        codec.flush();
                    } catch (Throwable t) {
                        flushError[0] = t;
                    } finally {
                        flushedLatch.countDown();
                    }
                });
                awaitLatch(flushedLatch, "flushing specialist codec between segments");
                if (flushError[0] != null) {
                    rethrow(flushError[0]);
                }
                // Drain any pre-flush callback messages already queued in the callback Looper
                // before installing the new SegmentState and restarting the codec.
                CountDownLatch drainLatch = new CountDownLatch(1);
                callbackHandler.post(drainLatch::countDown);
                awaitLatch(drainLatch, "draining pre-flush specialist codec callbacks");
            }
            callbackHandler.post(() -> {
                try {
                    generation++;
                    SegmentState state = new SegmentState(generation, segIdx, segRequests, plan);
                    activeState = state;
                    holder[0] = state;
                    reader.seekToSample(plan.seekSampleIndex());
                    codec.start();
                    codecStarted = true;
                } catch (Throwable t) {
                    startError[0] = t;
                } finally {
                    startedLatch.countDown();
                }
            });
            awaitLatch(startedLatch, "starting specialist codec segment");
            if (startError[0] != null) {
                rethrow(startError[0]);
            }
            SegmentState state = holder[0];
            try {
                while (!state.done.await(25, TimeUnit.MILLISECONDS)) {
                    if (cancelled.getAsBoolean()) {
                        state.fail(new IOException("Analysis cancelled"));
                        break;
                    }
                    if (firstError.get() != null) {
                        state.fail(firstError.get());
                        break;
                    }
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while decoding specialist frames", e);
            }

            // Ensure any in-flight callback sees this segment as finished before we read counters.
            CountDownLatch barrier = new CountDownLatch(1);
            callbackHandler.post(() -> {
                if (activeState == state) activeState = null;
                barrier.countDown();
            });
            awaitLatch(barrier, "draining specialist codec callbacks");

            Throwable err = state.error.get();
            if (err != null) {
                rethrow(err);
            }
            totalDecodedOutputs.addAndGet(state.decodedOutputs);
            totalConvertedOutputs.addAndGet(state.convertedOutputs);
            totalConversionNanos.addAndGet(state.conversionNanos);
        }

        private final class Callback extends MediaCodec.Callback {
            @Override
            public void onInputBufferAvailable(MediaCodec mc, int inputIndex) {
                SegmentState st = activeState;
                if (st == null || st.generation != generation || st.finished || st.inputEnded) {
                    return;
                }
                if (cancelled.getAsBoolean()) {
                    st.fail(new IOException("Analysis cancelled"));
                    return;
                }
                if (firstError.get() != null) {
                    st.fail(firstError.get());
                    return;
                }
                try {
                    while (true) {
                        int idx = reader.sampleIndex();
                        if (idx < 0 || idx >= st.plan.endSampleIndexExclusive()) {
                            mc.queueInputBuffer(
                                    inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            );
                            st.inputEnded = true;
                            return;
                        }
                        long pts = reader.sampleTimeUs();
                        boolean materialized = st.plan.materializedPts().contains(pts);
                        if (!materialized && !reader.isSyncSample()
                                && reader.isCurrentSampleDisposableNonReference(resolvedMime)) {
                            reader.advance();
                            continue;
                        }
                        ByteBuffer buffer = mc.getInputBuffer(inputIndex);
                        if (buffer == null) {
                            st.fail(new IOException("Video decoder returned no input buffer"));
                            return;
                        }
                        int size = reader.readSampleData(buffer, 0);
                        if (size < 0) {
                            mc.queueInputBuffer(
                                    inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            );
                            st.inputEnded = true;
                            return;
                        }
                        int flags = (!materialized && Build.VERSION.SDK_INT >= 34)
                                ? MediaCodec.BUFFER_FLAG_DECODE_ONLY
                                : 0;
                        mc.queueInputBuffer(inputIndex, 0, size, pts, flags);
                        reader.advance();
                        return;
                    }
                } catch (Throwable t) {
                    st.fail(t);
                }
            }

            @Override
            public void onOutputBufferAvailable(
                    MediaCodec mc, int outputIndex, MediaCodec.BufferInfo info) {
                SegmentState st = activeState;
                if (st == null || st.generation != generation || st.finished) {
                    if (st != null && st.generation == generation) {
                        try { mc.releaseOutputBuffer(outputIndex, false); } catch (RuntimeException ignored) {}
                    }
                    return;
                }
                boolean released = false;
                try {
                    if (cancelled.getAsBoolean()) {
                        st.fail(new IOException("Analysis cancelled"));
                        return;
                    }
                    if (firstError.get() != null) {
                        st.fail(firstError.get());
                        return;
                    }
                    boolean finalOutput = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    if (info.size > 0) st.decodedOutputs++;
                    List<Request> requests = st.requests;
                    int previousTarget = st.target;
                    if (st.target < requests.size() && info.size > 0) {
                        long targetUs = Math.round(requests.get(st.target).time * 1_000_000);
                        boolean atOrAfterTarget = info.presentationTimeUs + 1_000 >= targetUs;
                        if (shouldConvertOutput(
                                info.presentationTimeUs, targetUs, durationUs, finalOutput
                        )) {
                            int satisfiedEnd = st.target;
                            if (finalOutput || atOrAfterTarget) {
                                while (satisfiedEnd < requests.size()
                                        && (finalOutput || info.presentationTimeUs + 1_000 >= Math.round(
                                                requests.get(satisfiedEnd).time * 1_000_000))) {
                                    satisfiedEnd++;
                                }
                            } else {
                                satisfiedEnd = requests.size();
                            }
                            boolean produceServing = false;
                            boolean produceSideSwitch = false;
                            int conversionEnd = terminalConversionEnd(
                                    satisfiedEnd, requests.size(), info.presentationTimeUs,
                                    Math.round(requests.get(requests.size() - 1).time * 1_000_000),
                                    durationUs
                            );
                            for (int index = st.target; index < conversionEnd; index++) {
                                produceServing |= requests.get(index).serving;
                                produceSideSwitch |= requests.get(index).sideSwitch;
                            }
                            Image image = mc.getOutputImage(outputIndex);
                            if (image == null || image.getFormat() != ImageFormat.YUV_420_888) {
                                if (image != null) image.close();
                                throw new IOException(
                                        "The device decoder did not expose YUV_420_888 output"
                                );
                            }
                            Converted converted;
                            try (image) {
                                MediaFormat outFmt = mc.getOutputFormat(outputIndex);
                                AnalysisVideoDecoder.requireOutput(outFmt, configuredFormat);
                                long conversionStarted = System.nanoTime();
                                converted = converter.convert(
                                        image, produceServing, produceSideSwitch,
                                        DecodedVideoColor.resolve(outFmt, configuredFormat)
                                                .conversion()
                                );
                                st.conversionNanos += System.nanoTime() - conversionStarted;
                                st.convertedOutputs++;
                            }
                            if (finalOutput || atOrAfterTarget) {
                                while (st.target < satisfiedEnd) {
                                    if (exactServingFrames && requests.get(st.target).serving
                                            && Math.round(requests.get(st.target).time * 1e6)
                                                    != info.presentationTimeUs) {
                                        throw new IOException(
                                                "Decoder missed the planned preceding serving image"
                                                        + " (planned="
                                                        + Math.round(requests.get(st.target).time * 1e6)
                                                        + "us, decoded=" + info.presentationTimeUs
                                                        + "us, segment=" + (st.segmentIndex + 1) + ")"
                                        );
                                    }
                                    put(requests.get(st.target), converted, serving, switches);
                                    st.target++;
                                }
                                st.fallback = conversionEnd > satisfiedEnd ? converted : null;
                            } else {
                                st.fallback = converted;
                            }
                        }
                    }

                    mc.releaseOutputBuffer(outputIndex, false);
                    released = true;

                    int delta = st.target - previousTarget;
                    if (delta > 0) {
                        reportProgress(delta, st.segmentIndex);
                    }

                    if (st.target >= requests.size()) {
                        st.complete();
                    } else if (finalOutput) {
                        int beforeFallback = st.target;
                        if (st.fallback != null) {
                            while (st.target < requests.size()) {
                                if (exactServingFrames && requests.get(st.target).serving) {
                                    throw new IOException(
                                            "Decoder ended before the planned preceding serving image"
                                    );
                                }
                                put(requests.get(st.target++), st.fallback, serving, switches);
                            }
                        }
                        if (st.target > beforeFallback) {
                            reportProgress(st.target - beforeFallback, st.segmentIndex);
                        }
                        if (st.target != requests.size()) {
                            throw new IOException(
                                    "Specialist frame segment ended early (" + st.target + "/"
                                            + requests.size() + "; next="
                                            + requests.get(st.target).time + "; duration="
                                            + media.durationSeconds() + ")"
                            );
                        }
                        st.complete();
                    }
                } catch (Throwable t) {
                    st.fail(t);
                } finally {
                    if (!released) {
                        try { mc.releaseOutputBuffer(outputIndex, false); } catch (RuntimeException ignored) {}
                    }
                }
            }

            @Override
            public void onError(MediaCodec mc, MediaCodec.CodecException e) {
                SegmentState st = activeState;
                if (st != null && st.generation == generation) {
                    st.fail(e);
                }
            }

            @Override
            public void onOutputFormatChanged(MediaCodec mc, MediaFormat format) {
                // Resolved per output buffer via mc.getOutputFormat(outputIndex).
            }
        }

        private void reportProgress(int delta, int segmentIndex) {
            synchronized (progressLock) {
                int completed = completedFrames.addAndGet(delta);
                progress.onProgress(
                        "specialist-frames",
                        completed / (double) totalRequests,
                        "Shared score-feature decode · " + completed + "/" + totalRequests
                                + " frames · segment " + (segmentIndex + 1) + "/" + segments.size()
                );
            }
        }

        @Override
        public void close() {
            CountDownLatch stopped = new CountDownLatch(1);
            boolean posted = callbackHandler.post(() -> {
                activeState = null;
                try {
                    if (codecStarted) {
                        codec.stop();
                        codecStarted = false;
                    }
                } catch (RuntimeException ignored) {}
                try { codec.release(); } catch (RuntimeException ignored) {}
                stopped.countDown();
            });
            if (posted) {
                try {
                    stopped.await(5, TimeUnit.SECONDS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            } else {
                try { codec.release(); } catch (RuntimeException ignored) {}
            }
            callbackThread.quitSafely();
            joinThread(callbackThread);
            try { reader.close(); } catch (IOException ignored) {}
        }

        private static void awaitLatch(CountDownLatch latch, String description) throws IOException {
            try {
                if (!latch.await(10, TimeUnit.SECONDS)) {
                    throw new IOException("Timed out " + description);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while " + description, e);
            }
        }

        private static void rethrow(Throwable t) throws IOException {
            if (t instanceof IOException io) throw io;
            if (t instanceof RuntimeException rt) throw rt;
            throw new IOException("Specialist frame decode failed", t);
        }

        private static void joinThread(HandlerThread thread) {
            boolean interrupted = false;
            try {
                while (thread.isAlive()) {
                    try {
                        thread.join(5_000);
                    } catch (InterruptedException e) {
                        interrupted = true;
                    }
                }
            } finally {
                if (interrupted) Thread.currentThread().interrupt();
            }
        }
    }

    private SegmentResult decodeSegmentWithExtractor(
            Uri uri,
            AnalysisTypes.MediaInfo media,
            List<Request> requests,
            Map<Double, byte[]> serving,
            Map<Double, byte[]> switches,
            FrameConverter converter,
            int alreadyCompleted,
            int total,
            int segmentIndex,
            int segmentCount,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        MediaCodec codec = null;
        long setupStarted = System.nanoTime();
        long setupNanos = 0;
        long conversionNanos = 0;
        long decodedOutputs = 0;
        long convertedOutputs = 0;
        try {
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "video/");
            if (track < 0) throw new IOException("The selected file has no video track");
            extractor.selectTrack(track);
            MediaFormat format = extractor.getTrackFormat(track);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (mime == null) throw new IOException("Video track has no MIME type");
            long firstTargetUs = Math.max(0, Math.round(requests.get(0).time * 1_000_000));
            long seekUs = firstTargetUs;
            while (true) {
                if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
                extractor.seekTo(seekUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
                if (!exactServingFrames || extractor.getSampleTime() <= firstTargetUs || seekUs == 0) break;
                seekUs = Math.max(0, seekUs - 1_000_000);
            }
            format.setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            );
            format.setInteger(MediaFormat.KEY_OPERATING_RATE, 240);
            format.setInteger(MediaFormat.KEY_PRIORITY, 1);
            codec = AnalysisVideoDecoder.create(format);
            codec.configure(format, null, null, 0);
            AnalysisVideoDecoder.requireConfiguration(codec, format);
            codec.start();
            setupNanos = System.nanoTime() - setupStarted;
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            boolean inputEnded = false;
            boolean outputEnded = false;
            int target = 0;
            Converted fallback = null;
            while (!outputEnded && target < requests.size()) {
                if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
                if (!inputEnded) {
                    int inputIndex = codec.dequeueInputBuffer(TIMEOUT_US);
                    if (inputIndex >= 0) {
                        ByteBuffer buffer = codec.getInputBuffer(inputIndex);
                        if (buffer == null) throw new IOException("Video decoder returned no input buffer");
                        int size = extractor.readSampleData(buffer, 0);
                        if (size < 0) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputEnded = true;
                        } else {
                            codec.queueInputBuffer(inputIndex, 0, size, extractor.getSampleTime(), 0);
                            extractor.advance();
                        }
                    }
                }
                int outputIndex = codec.dequeueOutputBuffer(info, TIMEOUT_US);
                if (outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER) continue;
                if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED
                        || outputIndex == MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED) continue;
                if (outputIndex < 0) continue;
                try {
                    boolean finalOutput = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    if (info.size > 0) decodedOutputs++;
                    long targetUs = Math.round(requests.get(target).time * 1_000_000);
                    boolean atOrAfterTarget = info.presentationTimeUs + 1_000 >= targetUs;
                    long durationUs = Math.round(media.durationSeconds() * 1_000_000);
                    if (info.size > 0 && shouldConvertOutput(
                            info.presentationTimeUs, targetUs, durationUs, finalOutput
                    )) {
                        int satisfiedEnd = target;
                        if (finalOutput || atOrAfterTarget) {
                            while (satisfiedEnd < requests.size()
                                    && (finalOutput || info.presentationTimeUs + 1_000 >= Math.round(
                                            requests.get(satisfiedEnd).time * 1_000_000))) {
                                satisfiedEnd++;
                            }
                        } else {
                            satisfiedEnd = requests.size();
                        }
                        boolean produceServing = false;
                        boolean produceSideSwitch = false;
                        int conversionEnd = terminalConversionEnd(
                                satisfiedEnd, requests.size(), info.presentationTimeUs,
                                Math.round(requests.get(requests.size() - 1).time * 1_000_000),
                                durationUs
                        );
                        for (int index = target; index < conversionEnd; index++) {
                            produceServing |= requests.get(index).serving;
                            produceSideSwitch |= requests.get(index).sideSwitch;
                        }
                        Image image = codec.getOutputImage(outputIndex);
                        if (image == null || image.getFormat() != ImageFormat.YUV_420_888) {
                            if (image != null) image.close();
                            throw new IOException("The device decoder did not expose YUV_420_888 output");
                        }
                        Converted converted;
                        try (image) {
                            AnalysisVideoDecoder.requireOutput(codec.getOutputFormat(outputIndex), format);
                            long conversionStarted = System.nanoTime();
                            converted = converter.convert(
                                    image, produceServing, produceSideSwitch,
                                    DecodedVideoColor.resolve(codec.getOutputFormat(outputIndex), format)
                                            .conversion()
                            );
                            conversionNanos += System.nanoTime() - conversionStarted;
                            convertedOutputs++;
                        }
                        if (finalOutput || atOrAfterTarget) {
                            while (target < satisfiedEnd) {
                                if (exactServingFrames && requests.get(target).serving
                                        && Math.round(requests.get(target).time * 1e6)
                                                != info.presentationTimeUs) {
                                    throw new IOException(
                                            "Decoder missed the planned preceding serving image"
                                                    + " (planned="
                                                    + Math.round(requests.get(target).time * 1e6)
                                                    + "us, decoded=" + info.presentationTimeUs
                                                    + "us, segment=" + (segmentIndex + 1) + ")"
                                    );
                                }
                                put(requests.get(target), converted, serving, switches);
                                target++;
                            }
                            fallback = conversionEnd > satisfiedEnd ? converted : null;
                        } else {
                            fallback = converted;
                        }
                        int completed = alreadyCompleted + target;
                        progress.onProgress(
                                "specialist-frames",
                                completed / (double) total,
                                "Shared score-feature decode · " + completed + "/" + total
                                        + " frames · segment " + (segmentIndex + 1) + "/" + segmentCount
                        );
                    }
                } finally {
                    codec.releaseOutputBuffer(outputIndex, false);
                }
                outputEnded = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
            }
            if (target < requests.size() && fallback != null) {
                while (target < requests.size()) {
                    if (exactServingFrames && requests.get(target).serving) {
                        throw new IOException("Decoder ended before the planned preceding serving image");
                    }
                    put(requests.get(target++), fallback, serving, switches);
                }
            }
            if (target != requests.size()) {
                throw new IOException("Specialist frame segment ended early (" + target + "/"
                        + requests.size() + "; next=" + requests.get(target).time
                        + "; duration=" + media.durationSeconds() + ")");
            }
            return new SegmentResult(
                    target, decodedOutputs, convertedOutputs, setupNanos, conversionNanos
            );
        } finally {
            if (codec != null) {
                try { codec.stop(); } catch (RuntimeException ignored) {}
                codec.release();
            }
            extractor.release();
        }
    }

    private static final class FrameConverter {
        private final AnalysisTypes.MediaInfo media;
        private final AnalysisTypes.Roi roi;
        private NativePointGeometry servingGeometry;
        private NativePointGeometry switchGeometry;
        private NativeVideoDecoder.YuvCropSampler servingSampler;
        private NativeVideoDecoder.YuvCropSampler switchSampler;

        FrameConverter(AnalysisTypes.MediaInfo media, AnalysisTypes.Roi roi) {
            this.media = media;
            this.roi = roi;
        }

        Converted convert(
                Image image,
                boolean produceServing,
                boolean produceSideSwitch,
                YuvColorConversion color
        ) {
            Image.Plane[] planes = image.getPlanes();
            if (NativeYuvArea.AVAILABLE && planes.length >= 3) {
                ByteBuffer yBuf = planes[0].getBuffer();
                ByteBuffer uBuf = planes[1].getBuffer();
                ByteBuffer vBuf = planes[2].getBuffer();
                if (yBuf.isDirect() && uBuf.isDirect() && vBuf.isDirect()
                        && yBuf.position() == 0 && uBuf.position() == 0 && vBuf.position() == 0) {
                    int yRow = planes[0].getRowStride();
                    int yPix = planes[0].getPixelStride();
                    int uRow = planes[1].getRowStride();
                    int uPix = planes[1].getPixelStride();
                    int vRow = planes[2].getRowStride();
                    int vPix = planes[2].getPixelStride();
                    int[] tables = color.nativeTables();
                    byte[] gray = null;
                    byte[] bgr = null;
                    if (produceServing) {
                        if (servingGeometry == null || !servingGeometry.matches(image)) {
                            servingGeometry = new NativePointGeometry(
                                    image, roi, media.rotation(),
                                    ServingSideModelsKt.SERVING_SIDE_WIDTH,
                                    ServingSideModelsKt.SERVING_SIDE_HEIGHT
                            );
                        }
                        gray = new byte[ServingSideModelsKt.SERVING_SIDE_WIDTH
                                * ServingSideModelsKt.SERVING_SIDE_HEIGHT];
                        NativeYuvArea.yuvPointToGray(
                                yBuf, yRow, yPix, yBuf.limit(),
                                uBuf, uRow, uPix, uBuf.limit(),
                                vBuf, vRow, vPix, vBuf.limit(),
                                servingGeometry.yOffsets,
                                servingGeometry.uOffsets,
                                servingGeometry.vOffsets,
                                tables, gray
                        );
                    }
                    if (produceSideSwitch) {
                        if (switchGeometry == null || !switchGeometry.matches(image)) {
                            switchGeometry = new NativePointGeometry(
                                    image, roi, media.rotation(),
                                    SideSwitchModelsKt.SIDE_SWITCH_WIDTH,
                                    SideSwitchModelsKt.SIDE_SWITCH_HEIGHT
                            );
                        }
                        bgr = new byte[SideSwitchModelsKt.SIDE_SWITCH_WIDTH
                                * SideSwitchModelsKt.SIDE_SWITCH_HEIGHT * 3];
                        NativeYuvArea.yuvPointToBgr(
                                yBuf, yRow, yPix, yBuf.limit(),
                                uBuf, uRow, uPix, uBuf.limit(),
                                vBuf, vRow, vPix, vBuf.limit(),
                                switchGeometry.yOffsets,
                                switchGeometry.uOffsets,
                                switchGeometry.vOffsets,
                                tables, bgr
                        );
                    }
                    return new Converted(gray, bgr);
                }
            }
            return convertWithOpenCvFallback(image, produceServing, produceSideSwitch, color);
        }

        private Converted convertWithOpenCvFallback(
                Image image,
                boolean produceServing,
                boolean produceSideSwitch,
                YuvColorConversion color
        ) {
            Mat servingRgba = null;
            Mat servingGray = null;
            Mat switchRgba = null;
            Mat switchBgr = null;
            try {
                byte[] gray = null;
                byte[] bgr = null;
                if (produceServing) {
                    if (servingSampler == null || !servingSampler.matches(image)) {
                        servingSampler = new NativeVideoDecoder.YuvCropSampler(
                                image, roi, media.rotation(),
                                ServingSideModelsKt.SERVING_SIDE_WIDTH,
                                ServingSideModelsKt.SERVING_SIDE_HEIGHT
                        );
                    }
                    servingRgba = servingSampler.convert(image, color);
                    servingGray = new Mat(
                            ServingSideModelsKt.SERVING_SIDE_HEIGHT,
                            ServingSideModelsKt.SERVING_SIDE_WIDTH,
                            CvType.CV_8UC1
                    );
                    Imgproc.cvtColor(servingRgba, servingGray, Imgproc.COLOR_RGBA2GRAY);
                    gray = new byte[ServingSideModelsKt.SERVING_SIDE_WIDTH
                            * ServingSideModelsKt.SERVING_SIDE_HEIGHT];
                    servingGray.get(0, 0, gray);
                }
                if (produceSideSwitch) {
                    if (switchSampler == null || !switchSampler.matches(image)) {
                        switchSampler = new NativeVideoDecoder.YuvCropSampler(
                                image, roi, media.rotation(),
                                SideSwitchModelsKt.SIDE_SWITCH_WIDTH,
                                SideSwitchModelsKt.SIDE_SWITCH_HEIGHT
                        );
                    }
                    switchRgba = switchSampler.convert(image, color);
                    switchBgr = new Mat(
                            SideSwitchModelsKt.SIDE_SWITCH_HEIGHT,
                            SideSwitchModelsKt.SIDE_SWITCH_WIDTH,
                            CvType.CV_8UC3
                    );
                    Imgproc.cvtColor(switchRgba, switchBgr, Imgproc.COLOR_RGBA2BGR);
                    bgr = new byte[SideSwitchModelsKt.SIDE_SWITCH_WIDTH
                            * SideSwitchModelsKt.SIDE_SWITCH_HEIGHT * 3];
                    switchBgr.get(0, 0, bgr);
                }
                return new Converted(gray, bgr);
            } finally {
                if (servingRgba != null) servingRgba.release();
                if (servingGray != null) servingGray.release();
                if (switchRgba != null) switchRgba.release();
                if (switchBgr != null) switchBgr.release();
            }
        }
    }

    /** Precomputed YUV byte offsets matching {@link NativeVideoDecoder.YuvCropSampler} exactly. */
    private static final class NativePointGeometry {
        final Rect crop;
        final int yRowStride;
        final int yPixelStride;
        final int uRowStride;
        final int uPixelStride;
        final int vRowStride;
        final int vPixelStride;
        final int[] yOffsets;
        final int[] uOffsets;
        final int[] vOffsets;

        NativePointGeometry(
                Image image,
                AnalysisTypes.Roi roi,
                int rotation,
                int outputWidth,
                int outputHeight
        ) {
            Image.Plane[] planes = image.getPlanes();
            this.crop = new Rect(image.getCropRect());
            this.yRowStride = planes[0].getRowStride();
            this.yPixelStride = planes[0].getPixelStride();
            this.uRowStride = planes[1].getRowStride();
            this.uPixelStride = planes[1].getPixelStride();
            this.vRowStride = planes[2].getRowStride();
            this.vPixelStride = planes[2].getPixelStride();
            int pixelCount = outputWidth * outputHeight;
            this.yOffsets = new int[pixelCount];
            this.uOffsets = new int[pixelCount];
            this.vOffsets = new int[pixelCount];

            int index = 0;
            for (int y = 0; y < outputHeight; y++) {
                double displayV = roi.y() + (y + 0.5) / outputHeight * roi.height();
                for (int x = 0; x < outputWidth; x++) {
                    double displayU = roi.x() + (x + 0.5) / outputWidth * roi.width();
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

        private static int clamp(int value, int min, int max) {
            return Math.max(min, Math.min(max, value));
        }
    }

    private static void put(
            Request request,
            Converted converted,
            Map<Double, byte[]> serving,
            Map<Double, byte[]> switches
    ) {
        if (request.serving) serving.put(request.time, converted.servingGray.clone());
        if (request.sideSwitch) switches.put(request.time, converted.sideSwitchBgr.clone());
    }

    private static void validate(double[] times, String label) {
        for (int index = 0; index < times.length; index++) {
            if (!Double.isFinite(times[index]) || times[index] < 0
                    || (index > 0 && times[index] <= times[index - 1])) {
                throw new IllegalArgumentException(
                        label + " timestamps must be finite, unique, and sorted"
                );
            }
        }
    }
}
