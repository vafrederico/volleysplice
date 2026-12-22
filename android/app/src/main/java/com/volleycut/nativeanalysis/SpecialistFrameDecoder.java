package com.volleycut.nativeanalysis;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.Handler;
import android.os.HandlerThread;

import com.volleycut.video.AnalysisVideoDecoder;
import com.volleycut.video.DecodedVideoColor;
import com.volleycut.video.Mp4ContainerSource;
import com.volleycut.video.Mp4SampleReader;
import com.volleycut.video.Mp4TrackIndex;
import com.volleycut.video.NativeYuvArea;
import com.volleycut.video.NearestFrameSelection;
import com.volleycut.video.YuvColorConversion;

import java.io.Closeable;
import java.io.IOException;
import java.nio.ByteBuffer;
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
 * Gap-aware decoder for serving-side and team-switch specialists. Decodes dense request segments
 * sequentially from preceding sync frames via reusable async {@link MediaCodec} workers fed by
 * in-process MP4 reading (with {@code BUFFER_FLAG_DECODE_ONLY} + disposable non-reference skipping)
 * or a {@link MediaExtractor} fallback, and converts YUV frames directly in native C++.
 */
final class SpecialistFrameDecoder {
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

    private interface SegmentPacketSource extends Closeable {
        void seekToSegment(List<Request> requests, SegmentPlan plan) throws IOException;
        /** Writes next packet into {@code dst}, storing {@code [ptsUs, codecFlags]} in {@code outMeta}, or returns -1 on segment EOS. */
        int readNextPacket(ByteBuffer dst, long[] outMeta, SegmentPlan plan) throws IOException;
        @Override void close();
    }

    private static final class Mp4SegmentPacketSource implements SegmentPacketSource {
        private final Mp4SampleReader reader;
        private final String mime;

        Mp4SegmentPacketSource(Mp4ContainerSource container, String mime) {
            this.reader = new Mp4SampleReader(container.channel(), container.track(), false);
            this.mime = mime;
        }

        @Override
        public void seekToSegment(List<Request> requests, SegmentPlan plan) {
            reader.seekToSample(plan.seekSampleIndex());
        }

        @Override
        public int readNextPacket(ByteBuffer dst, long[] outMeta, SegmentPlan plan) throws IOException {
            while (true) {
                int idx = reader.sampleIndex();
                if (idx < 0 || idx >= plan.endSampleIndexExclusive()) return -1;
                long pts = reader.sampleTimeUs();
                boolean materialized = plan.materializedPts().contains(pts);
                if (!materialized && !reader.isSyncSample()
                        && reader.isCurrentSampleDisposableNonReference(mime)) {
                    reader.advance();
                    continue;
                }
                int size = reader.readSampleData(dst, 0);
                if (size < 0) return -1;
                outMeta[0] = pts;
                outMeta[1] = materialized ? 0L : MediaCodec.BUFFER_FLAG_DECODE_ONLY;
                reader.advance();
                return size;
            }
        }

        @Override
        public void close() {
            try { reader.close(); } catch (IOException ignored) {}
        }
    }

    private static final class ExtractorSegmentPacketSource implements SegmentPacketSource {
        private final MediaExtractor extractor;
        private final boolean exactServingFrames;
        private final BooleanSupplier cancelled;

        ExtractorSegmentPacketSource(
                Context context, Uri uri, boolean exactServingFrames, BooleanSupplier cancelled)
                throws IOException {
            this.exactServingFrames = exactServingFrames;
            this.cancelled = cancelled;
            this.extractor = new MediaExtractor();
            boolean ok = false;
            try {
                extractor.setDataSource(context, uri, null);
                int track = NativeVideoDecoder.findTrack(extractor, "video/");
                if (track < 0) throw new IOException("The selected file has no video track");
                extractor.selectTrack(track);
                ok = true;
            } finally {
                if (!ok) extractor.release();
            }
        }

        @Override
        public void seekToSegment(List<Request> requests, SegmentPlan plan) throws IOException {
            long firstTargetUs = Math.max(0, Math.round(requests.get(0).time * 1_000_000));
            long seekUs = firstTargetUs;
            while (true) {
                if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
                extractor.seekTo(seekUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
                if (!exactServingFrames || extractor.getSampleTime() <= firstTargetUs || seekUs == 0) break;
                seekUs = Math.max(0, seekUs - 1_000_000);
            }
        }

        @Override
        public int readNextPacket(ByteBuffer dst, long[] outMeta, SegmentPlan plan) {
            int size = extractor.readSampleData(dst, 0);
            if (size < 0) return -1;
            outMeta[0] = extractor.getSampleTime();
            outMeta[1] = CodecThreading.codecInputFlags(extractor.getSampleFlags());
            extractor.advance();
            return size;
        }

        @Override
        public void close() {
            extractor.release();
        }
    }

    private final Context context;
    private final double maximumSequentialGapSeconds;
    private final PlayerVideo players;

    SpecialistFrameDecoder(Context context) {
        this(context, MAX_SEQUENTIAL_GAP_SECONDS);
    }

    SpecialistFrameDecoder(Context context, double maximumSequentialGapSeconds) {
        this(context, maximumSequentialGapSeconds, null);
    }

    SpecialistFrameDecoder(Context context, double maximumSequentialGapSeconds, PlayerVideo players) {
        this.context = context.getApplicationContext();
        this.players = players;
        if (!(maximumSequentialGapSeconds > 0)) {
            throw new IllegalArgumentException("Maximum sequential gap must be positive");
        }
        this.maximumSequentialGapSeconds = maximumSequentialGapSeconds;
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
            return decode(uri, media, roi, servingTimes, sideSwitchTimes, progress, cancelled);
        }
        long started = System.nanoTime();
        progress.onProgress("specialist-frames", 0, "Reading serving-frame timestamps");
        Mp4ContainerSource container = null;
        try {
            long[] sorted;
            if (sortedVideoPresentationUs != null && sortedVideoPresentationUs.length > 0) {
                sorted = sortedVideoPresentationUs;
            } else {
                container = Mp4ContainerSource.tryOpenVideo(context, uri, null);
                sorted = container != null
                        ? container.track().sortedPresentationUs()
                        : scanVideoPresentationUsWithExtractor(uri, cancelled);
            }
            long[] selected = NearestFrameSelection.preceding(sorted, servingTimes);
            double[] actual = Arrays.stream(selected).mapToDouble(pts -> pts / 1e6).toArray();
            double planningMs = (System.nanoTime() - started) / 1e6;
            Samples sampled = decodeInternal(
                    uri, media, roi, Arrays.stream(actual).distinct().toArray(),
                    sideSwitchTimes, progress, cancelled, true, container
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
        return decodeInternal(
                uri, media, roi, servingTimes, sideSwitchTimes, progress, cancelled, false, null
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
            boolean exactServingFrames,
            Mp4ContainerSource preopenedContainer
    ) throws IOException {
        validate(servingTimes, "Serving-side");
        validate(sideSwitchTimes, "Team-switch");
        TreeMap<Double, boolean[]> merged = new TreeMap<>();
        // When there is no fresh rally decode, stream the same 2 Hz player
        // samples alongside serving frames. Do not retain a video-sized map of crops.
        if (players != null) {
            long[] pts;
            if (preopenedContainer != null) {
                pts = preopenedContainer.track().sortedPresentationUs();
            } else {
                try (Mp4ContainerSource index = Mp4ContainerSource.tryOpenVideo(context, uri, null)) {
                    pts = index == null ? scanVideoPresentationUsWithExtractor(uri, cancelled)
                            : index.track().sortedPresentationUs();
                }
            }
            for (long time : players.planStandalone(pts)) {
                merged.put(time / 1e6, new boolean[2]);
            }
        }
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

        long wallStarted = System.nanoTime();
        long initialSetupStarted = System.nanoTime();
        MediaFormat baseFormat = extractVideoTrackFormat(uri);
        String baseMime = baseFormat.getString(MediaFormat.KEY_MIME);
        if (baseMime == null) throw new IOException("Video track has no MIME type");

        Mp4ContainerSource ownedContainer = null;
        try {
            Mp4ContainerSource container = preopenedContainer;
            if (container != null && !Mp4ContainerSource.isCompatibleVideoTrack(container.track(), baseMime)) {
                container = null;
            } else if (container == null) {
                ownedContainer = Mp4ContainerSource.tryOpenVideo(context, uri, baseMime);
                container = ownedContainer;
            }

            long durationUs = Math.round(media.durationSeconds() * 1_000_000);
            MediaFormat firstWorkerFormat = prepareWorkerFormat(baseFormat);
            MediaCodec firstCodec = AnalysisVideoDecoder.create(firstWorkerFormat);
            String resolvedMime = firstWorkerFormat.getString(MediaFormat.KEY_MIME);
            if (resolvedMime == null) resolvedMime = baseMime;

            int desiredWorkers;
            List<SegmentPlan> plans = null;
            if (container != null) {
                int maxInstances = CodecThreading.maxSupportedInstances(firstCodec, resolvedMime);
                desiredWorkers = Math.min(
                        segments.size(),
                        Math.min(
                                MAX_WORKERS,
                                Math.min(
                                        Math.max(1, Runtime.getRuntime().availableProcessors() - 1),
                                        maxInstances
                                )
                        )
                );
                plans = new ArrayList<>(segments.size());
                try (Mp4SampleReader planReader = new Mp4SampleReader(
                        container.channel(), container.track(), false)) {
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
                                container.track(), segment, durationUs, exactServingFrames, idrCheck
                        ));
                    }
                }
            } else {
                desiredWorkers = 1;
            }
            long initialSetupNanos = System.nanoTime() - initialSetupStarted;

            ConcurrentHashMap<Double, byte[]> serving = new ConcurrentHashMap<>(servingTimes.length * 2);
            ConcurrentHashMap<Double, byte[]> switches = new ConcurrentHashMap<>(sideSwitchTimes.length * 2);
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
                long w0SetupStart = System.nanoTime();
                SegmentPacketSource w0Source = container != null
                        ? new Mp4SegmentPacketSource(container, resolvedMime)
                        : new ExtractorSegmentPacketSource(context, uri, exactServingFrames, cancelled);
                workers.add(new AsyncCodecWorker(
                        0, firstCodec, firstWorkerFormat, w0Source, players,
                        media, roi, durationUs, exactServingFrames,
                        requests.size(), segments, plans, nextSegmentIdx,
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
                                w, extraCodec, workerFormat,
                                new Mp4SegmentPacketSource(container, workerMime), players,
                                media, roi, durationUs, exactServingFrames,
                                requests.size(), segments, plans, nextSegmentIdx,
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
                    for (Thread t : threads) CodecThreading.joinThread(t);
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
            if (error != null) rethrow(error);
            if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
            if (serving.size() != servingTimes.length || switches.size() != sideSwitchTimes.length) {
                throw new IOException("Specialist frame sampling ended early");
            }
            long wallNanos = System.nanoTime() - wallStarted;
            return new Samples(
                    Map.copyOf(serving),
                    Map.copyOf(switches),
                    new Stats(
                            segments.size(),
                            requests.size(),
                            totalDecodedOutputs.get(),
                            totalConvertedOutputs.get(),
                            totalSetupNanos.get() / 1_000_000.0,
                            totalConversionNanos.get() / 1_000_000.0,
                            wallNanos / 1_000_000.0
                    )
            );
        } finally {
            if (ownedContainer != null) ownedContainer.close();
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
            long presentationUs, long targetUs, long durationUs, boolean finalOutput) {
        boolean atOrAfterTarget = presentationUs + 1_000 >= targetUs;
        boolean nearDeclaredEnd = targetUs + 1_000_000 >= durationUs;
        boolean nearEndFallback = nearDeclaredEnd && presentationUs + 1_000_000 >= targetUs;
        return finalOutput || atOrAfterTarget || nearEndFallback;
    }

    static int terminalConversionEnd(
            int satisfiedEnd, int requestCount, long presentationUs, long lastTargetUs, long durationUs) {
        boolean terminal = lastTargetUs + 1_000_000 >= durationUs
                && presentationUs + 1_000_000 >= lastTargetUs;
        return satisfiedEnd < requestCount && terminal ? requestCount : satisfiedEnd;
    }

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

        boolean nearEnd = lastTargetUs + 1_000_000 >= durationUs;
        int pastLastTarget = 0;
        int scanEnd = seekIdx;
        while (scanEnd < sampleCount) {
            if (!nearEnd && pts[scanEnd] >= lastTargetUs) {
                if (++pastLastTarget >= REORDER_LOOKAHEAD_PACKETS) {
                    scanEnd++;
                    break;
                }
            }
            scanEnd++;
        }

        boolean filterCraLeading = seekIdx > 0 && isSampleIdr != null && !isSampleIdr.test(seekIdx);
        long seekPts = pts[seekIdx];
        HashSet<Long> materialized = new HashSet<>(requests.size() * 2);
        int maxPacketIdx = seekIdx;
        Integer[] order = new Integer[Math.max(0, scanEnd - seekIdx)];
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
        if (syncIndices.length == 0 || syncIndices[0] > sampleIndex) return 0;
        int lo = 0, hi = syncIndices.length - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (syncIndices[mid] <= sampleIndex) lo = mid;
            else hi = mid - 1;
        }
        return syncIndices[lo];
    }

    private static int previousSyncBefore(int[] syncIndices, int currentSyncIndex) {
        int prev = 0;
        for (int idx : syncIndices) {
            if (idx < currentSyncIndex) prev = idx;
            else break;
        }
        return prev;
    }

    private static void rethrow(Throwable t) throws IOException {
        if (t instanceof IOException io) throw io;
        if (t instanceof RuntimeException rt) throw rt;
        throw new IOException("Specialist frame decode failed", t);
    }

    /**
     * Reusable async {@link MediaCodec} worker that pulls segments from a shared queue and
     * serializes {@code flush() + start()} on its own {@link HandlerThread} to avoid callback races.
     */
    private static final class AsyncCodecWorker implements Closeable {
        private final MediaCodec codec;
        private final MediaFormat configuredFormat;
        private final SegmentPacketSource packetSource;
        private final FrameConverter converter;
        private final PlayerVideo players;
        private final HandlerThread callbackThread;
        private final Handler callbackHandler;
        private final AnalysisTypes.MediaInfo media;
        private final long durationUs;
        private final boolean exactServingFrames;
        private final int totalRequests;
        private final List<List<Request>> segments;
        private final List<SegmentPlan> plans; // null in MediaExtractor fallback mode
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
        private final long[] packetMeta = new long[2];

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
                SegmentPacketSource packetSource,
                PlayerVideo players,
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
            this.packetSource = packetSource;
            this.players = players;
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
                    CodecThreading.joinHandlerThread(callbackThread);
                    packetSource.close();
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
            SegmentPlan plan = plans != null ? plans.get(segIdx) : null;
            if (codecStarted) {
                runOnCallback("flushing specialist codec between segments", () -> {
                    activeState = null;
                    generation++;
                    codec.flush();
                });
                // Drain any pre-flush callback messages already queued in the callback Looper.
                runOnCallback("draining pre-flush specialist codec callbacks", () -> {});
            }
            SegmentState[] holder = new SegmentState[1];
            runOnCallback("starting specialist codec segment", () -> {
                generation++;
                SegmentState state = new SegmentState(generation, segIdx, segRequests, plan);
                activeState = state;
                holder[0] = state;
                packetSource.seekToSegment(segRequests, plan);
                codec.start();
                codecStarted = true;
            });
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

            runOnCallback("draining specialist codec callbacks", () -> {
                if (activeState == state) activeState = null;
            });

            Throwable err = state.error.get();
            if (err != null) rethrow(err);
            totalDecodedOutputs.addAndGet(state.decodedOutputs);
            totalConvertedOutputs.addAndGet(state.convertedOutputs);
            totalConversionNanos.addAndGet(state.conversionNanos);
        }

        @FunctionalInterface
        private interface ThrowingAction {
            void run() throws Exception;
        }

        private void runOnCallback(String description, ThrowingAction action) throws IOException {
            CountDownLatch latch = new CountDownLatch(1);
            Throwable[] error = new Throwable[1];
            callbackHandler.post(() -> {
                try {
                    action.run();
                } catch (Throwable t) {
                    error[0] = t;
                } finally {
                    latch.countDown();
                }
            });
            try {
                if (!latch.await(10, TimeUnit.SECONDS)) {
                    throw new IOException("Timed out " + description);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while " + description, e);
            }
            if (error[0] != null) rethrow(error[0]);
        }

        private final class Callback extends MediaCodec.Callback {
            @Override
            public void onInputBufferAvailable(MediaCodec mc, int inputIndex) {
                SegmentState st = activeState;
                if (st == null || st.generation != generation || st.finished || st.inputEnded) return;
                if (cancelled.getAsBoolean()) {
                    st.fail(new IOException("Analysis cancelled"));
                    return;
                }
                if (firstError.get() != null) {
                    st.fail(firstError.get());
                    return;
                }
                try {
                    ByteBuffer buffer = mc.getInputBuffer(inputIndex);
                    if (buffer == null) {
                        st.fail(new IOException("Video decoder returned no input buffer"));
                        return;
                    }
                    int size = packetSource.readNextPacket(buffer, packetMeta, st.plan);
                    if (size < 0) {
                        mc.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                        st.inputEnded = true;
                        return;
                    }
                    mc.queueInputBuffer(inputIndex, 0, size, packetMeta[0], (int) packetMeta[1]);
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
                        if (shouldConvertOutput(info.presentationTimeUs, targetUs, durationUs, finalOutput)) {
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
                                throw new IOException("The device decoder did not expose YUV_420_888 output");
                            }
                            Converted converted;
                            try (image) {
                                MediaFormat outFmt = mc.getOutputFormat(outputIndex);
                                AnalysisVideoDecoder.requireOutput(outFmt, configuredFormat);
                                long conversionStarted = System.nanoTime();
                                YuvColorConversion.Profile color = DecodedVideoColor.resolve(outFmt, configuredFormat);
                                if (players != null) players.acceptSpecialist(image, info.presentationTimeUs, color);
                                converted = converter.convert(image, produceServing, produceSideSwitch, color.conversion());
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
                                    put(requests.get(st.target++), converted, serving, switches);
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
                    if (delta > 0) reportProgress(delta, st.segmentIndex);

                    if (st.target >= requests.size()) {
                        st.complete();
                    } else if (finalOutput) {
                        int beforeFallback = st.target;
                        if (st.fallback != null) {
                            while (st.target < requests.size()) {
                                if (exactServingFrames && requests.get(st.target).serving) {
                                    throw new IOException(
                                            "Decoder ended before the planned preceding serving image");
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
                if (st != null && st.generation == generation) st.fail(e);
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
            CodecThreading.joinHandlerThread(callbackThread);
            packetSource.close();
        }
    }

    private static final class FrameConverter {
        private final AnalysisTypes.MediaInfo media;
        private final AnalysisTypes.Roi roi;
        private NativePointGeometry servingGeometry;
        private NativePointGeometry switchGeometry;

        FrameConverter(AnalysisTypes.MediaInfo media, AnalysisTypes.Roi roi) {
            this.media = media;
            this.roi = roi;
        }

        private NativePointGeometry geometryFor(Image image, boolean serving) {
            if (serving) {
                if (servingGeometry == null || !servingGeometry.matches(image)) {
                    servingGeometry = new NativePointGeometry(
                            image, roi, media.rotation(),
                            ServingSideModelsKt.SERVING_SIDE_WIDTH,
                            ServingSideModelsKt.SERVING_SIDE_HEIGHT
                    );
                }
                return servingGeometry;
            }
            if (switchGeometry == null || !switchGeometry.matches(image)) {
                switchGeometry = new NativePointGeometry(
                        image, roi, media.rotation(),
                        SideSwitchModelsKt.SIDE_SWITCH_WIDTH,
                        SideSwitchModelsKt.SIDE_SWITCH_HEIGHT
                );
            }
            return switchGeometry;
        }

        Converted convert(
                Image image, boolean produceServing, boolean produceSideSwitch, YuvColorConversion color) {
            Image.Plane[] planes = image.getPlanes();
            ByteBuffer yBuf = planes[0].getBuffer();
            ByteBuffer uBuf = planes[1].getBuffer();
            ByteBuffer vBuf = planes[2].getBuffer();
            boolean useNative = NativeYuvArea.AVAILABLE
                    && yBuf.isDirect() && uBuf.isDirect() && vBuf.isDirect()
                    && yBuf.position() == 0 && uBuf.position() == 0 && vBuf.position() == 0;
            byte[] gray = null;
            byte[] bgr = null;
            if (useNative) {
                int yRow = planes[0].getRowStride(), yPix = planes[0].getPixelStride();
                int uRow = planes[1].getRowStride(), uPix = planes[1].getPixelStride();
                int vRow = planes[2].getRowStride(), vPix = planes[2].getPixelStride();
                int[] tables = color.nativeTables();
                if (produceServing) {
                    NativePointGeometry g = geometryFor(image, true);
                    gray = new byte[g.yOffsets.length];
                    NativeYuvArea.yuvPointToGray(
                            yBuf, yRow, yPix, yBuf.limit(),
                            uBuf, uRow, uPix, uBuf.limit(),
                            vBuf, vRow, vPix, vBuf.limit(),
                            g.yOffsets, g.uOffsets, g.vOffsets, tables, gray
                    );
                }
                if (produceSideSwitch) {
                    NativePointGeometry g = geometryFor(image, false);
                    bgr = new byte[g.yOffsets.length * 3];
                    NativeYuvArea.yuvPointToBgr(
                            yBuf, yRow, yPix, yBuf.limit(),
                            uBuf, uRow, uPix, uBuf.limit(),
                            vBuf, vRow, vPix, vBuf.limit(),
                            g.yOffsets, g.uOffsets, g.vOffsets, tables, bgr
                    );
                }
                return new Converted(gray, bgr);
            }
            // Portable Java fallback matching vision_kernels.cpp & OpenCV COLOR_RGBA2GRAY bit-for-bit.
            int yBase = yBuf.position(), uBase = uBuf.position(), vBase = vBuf.position();
            if (produceServing) {
                NativePointGeometry g = geometryFor(image, true);
                gray = new byte[g.yOffsets.length];
                for (int i = 0; i < gray.length; i++) {
                    int rgb = color.rgb(
                            yBuf.get(yBase + g.yOffsets[i]) & 255,
                            uBuf.get(uBase + g.uOffsets[i]) & 255,
                            vBuf.get(vBase + g.vOffsets[i]) & 255
                    );
                    gray[i] = (byte) ((((rgb >>> 16) & 255) * 9798
                            + ((rgb >>> 8) & 255) * 19235
                            + (rgb & 255) * 3735 + 16384) >> 15);
                }
            }
            if (produceSideSwitch) {
                NativePointGeometry g = geometryFor(image, false);
                bgr = new byte[g.yOffsets.length * 3];
                for (int i = 0, out = 0; i < g.yOffsets.length; i++, out += 3) {
                    int rgb = color.rgb(
                            yBuf.get(yBase + g.yOffsets[i]) & 255,
                            uBuf.get(uBase + g.uOffsets[i]) & 255,
                            vBuf.get(vBase + g.vOffsets[i]) & 255
                    );
                    bgr[out] = (byte) (rgb & 255);
                    bgr[out + 1] = (byte) ((rgb >>> 8) & 255);
                    bgr[out + 2] = (byte) ((rgb >>> 16) & 255);
                }
            }
            return new Converted(gray, bgr);
        }
    }

    /** Precomputed YUV byte offsets for specialist nearest-point sampling. */
    private static final class NativePointGeometry {
        final Rect crop;
        final int yRowStride, yPixelStride, uRowStride, uPixelStride, vRowStride, vPixelStride;
        final int[] yOffsets, uOffsets, vOffsets;

        NativePointGeometry(
                Image image, AnalysisTypes.Roi roi, int rotation, int outputWidth, int outputHeight) {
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
                    double sourceU, sourceV;
                    switch (rotation) {
                        case 90 -> { sourceU = displayV; sourceV = 1 - displayU; }
                        case 180 -> { sourceU = 1 - displayU; sourceV = 1 - displayV; }
                        case 270 -> { sourceU = 1 - displayV; sourceV = displayU; }
                        default -> { sourceU = displayU; sourceV = displayV; }
                    }
                    int sourceX = Math.max(crop.left, Math.min(crop.right - 1,
                            crop.left + (int) Math.floor(sourceU * crop.width())));
                    int sourceY = Math.max(crop.top, Math.min(crop.bottom - 1,
                            crop.top + (int) Math.floor(sourceV * crop.height())));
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
            return planes.length >= 3 && crop.equals(image.getCropRect())
                    && yRowStride == planes[0].getRowStride()
                    && yPixelStride == planes[0].getPixelStride()
                    && uRowStride == planes[1].getRowStride()
                    && uPixelStride == planes[1].getPixelStride()
                    && vRowStride == planes[2].getRowStride()
                    && vPixelStride == planes[2].getPixelStride();
        }
    }

    private static void put(
            Request request, Converted converted, Map<Double, byte[]> serving, Map<Double, byte[]> switches) {
        if (request.serving) serving.put(request.time, converted.servingGray.clone());
        if (request.sideSwitch) switches.put(request.time, converted.sideSwitchBgr.clone());
    }

    private static void validate(double[] times, String label) {
        for (int index = 0; index < times.length; index++) {
            if (!Double.isFinite(times[index]) || times[index] < 0
                    || (index > 0 && times[index] <= times[index - 1])) {
                throw new IllegalArgumentException(
                        label + " timestamps must be finite, unique, and sorted");
            }
        }
    }
}
