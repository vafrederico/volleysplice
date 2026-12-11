package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;
import android.os.Bundle;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.volleycut.video.AnalysisVideoDecoder;
import com.volleycut.video.DecodedVideoColor;
import com.volleycut.video.Mp4ContainerSource;
import com.volleycut.video.NearestFrameSelection;
import com.volleycut.video.YuvColorConversion;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Instrumented byte-for-byte parity test for {@link SpecialistFrameDecoder} comparing the fast
 * MP4-indexed async multi-worker native-YUV path against an independent synchronous
 * {@link MediaExtractor} + OpenCV reference implementation.
 */
@RunWith(AndroidJUnit4.class)
public final class SpecialistFrameDecoderParityInstrumentedTest {
    private static final int FIXTURE_WIDTH = 320;
    private static final int FIXTURE_HEIGHT = 180;
    private static final int FIXTURE_FPS = 30;
    private static final int FIXTURE_DURATION_SECONDS = 18;

    @Test
    public void syntheticMultiSegmentDecodeMatchesReferenceByteForByte() throws Exception {
        assertTrue("OpenCV failed to initialize", OpenCVLoader.initLocal());
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        File mp4 = createSyntheticMultiGopMp4(context);
        try {
            Uri uri = Uri.fromFile(mp4);
            AnalysisTypes.MediaInfo media = new AnalysisTypes.MediaInfo(
                    FIXTURE_DURATION_SECONDS, FIXTURE_WIDTH, FIXTURE_HEIGHT, 0,
                    MediaFormat.MIMETYPE_VIDEO_AVC, ""
            );
            AnalysisTypes.Roi roi = new AnalysisTypes.Roi(0.05, 0.08, 0.88, 0.84, "Synthetic ROI");
            // 3 segments separated by >5s gaps to exercise multi-worker pool + flush()/start() reuse.
            double[] servingTimes = new double[]{0.35, 1.25, 7.15, 8.40, 14.20, 16.85};
            double[] sideSwitchTimes = new double[]{0.80, 1.25, 7.60, 14.90, 17.75};

            List<Double> progressFractions = new ArrayList<>();
            AnalysisTypes.ProgressListener progress = (stage, fraction, detail) -> {
                if ("specialist-frames".equals(stage)) {
                    synchronized (progressFractions) {
                        progressFractions.add(fraction);
                    }
                }
            };

            SpecialistFrameDecoder decoder = new SpecialistFrameDecoder(context);
            SpecialistFrameDecoder.Samples fastDecode = decoder.decode(
                    uri, media, roi, servingTimes, sideSwitchTimes, progress, () -> false
            );
            assertMonotonicProgress(progressFractions);
            assertEquals(3, fastDecode.stats().segments());
            assertEquals(servingTimes.length, fastDecode.servingGray().size());
            assertEquals(sideSwitchTimes.length, fastDecode.sideSwitchBgr().size());

            Map<Double, byte[]> refServing = new LinkedHashMap<>();
            Map<Double, byte[]> refSwitch = new LinkedHashMap<>();
            decodeReference(
                    context, uri, media, roi, servingTimes, sideSwitchTimes, false,
                    refServing, refSwitch
            );
            assertByteMapParity("decode servingGray", refServing, fastDecode.servingGray());
            assertByteMapParity("decode sideSwitchBgr", refSwitch, fastDecode.sideSwitchBgr());

            // Verify decodePrecedingServing with both null and pre-indexed sortedVideoPresentationUs.
            long[] sortedPts;
            try (Mp4ContainerSource source = Mp4ContainerSource.tryOpenVideo(context, uri, null)) {
                assertNotNull("Synthetic MP4 must parse cleanly", source);
                sortedPts = source.track().sortedPresentationUs();
            }

            progressFractions.clear();
            SpecialistFrameDecoder.Samples fastPrecedingAuto = decoder.decodePrecedingServing(
                    uri, media, roi, servingTimes, sideSwitchTimes, progress, () -> false
            );
            assertMonotonicProgress(progressFractions);

            progressFractions.clear();
            SpecialistFrameDecoder.Samples fastPrecedingSupplied = decoder.decodePrecedingServing(
                    uri, media, roi, servingTimes, sideSwitchTimes, progress, () -> false, sortedPts
            );
            assertMonotonicProgress(progressFractions);

            long[] selectedPts = NearestFrameSelection.preceding(sortedPts, servingTimes);
            double[] actualServing = Arrays.stream(selectedPts).mapToDouble(p -> p / 1e6).toArray();
            Map<Double, byte[]> refPrecServingActual = new LinkedHashMap<>();
            Map<Double, byte[]> refPrecSwitch = new LinkedHashMap<>();
            decodeReference(
                    context, uri, media, roi,
                    Arrays.stream(actualServing).distinct().toArray(),
                    sideSwitchTimes, true,
                    refPrecServingActual, refPrecSwitch
            );
            Map<Double, byte[]> refPrecServing = new LinkedHashMap<>();
            for (int i = 0; i < servingTimes.length; i++) {
                refPrecServing.put(servingTimes[i], refPrecServingActual.get(actualServing[i]));
            }

            assertByteMapParity("preceding(auto) servingGray", refPrecServing, fastPrecedingAuto.servingGray());
            assertByteMapParity("preceding(auto) sideSwitchBgr", refPrecSwitch, fastPrecedingAuto.sideSwitchBgr());
            assertByteMapParity("preceding(supplied) servingGray", refPrecServing, fastPrecedingSupplied.servingGray());
            assertByteMapParity("preceding(supplied) sideSwitchBgr", refPrecSwitch, fastPrecedingSupplied.sideSwitchBgr());
        } finally {
            //noinspection ResultOfMethodCallIgnored
            mp4.delete();
        }
    }

    @Test
    public void optionalRealVideoUriMatchesReferenceByteForByte() throws Exception {
        Bundle args = InstrumentationRegistry.getArguments();
        String uriStr = args.getString("specialist_parity_uri");
        if (uriStr == null || uriStr.isBlank()) return;
        assertTrue("OpenCV failed to initialize", OpenCVLoader.initLocal());
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        Uri uri = Uri.parse(uriStr);
        AnalysisTypes.MediaInfo media = probeMediaInfo(context, uri);
        AnalysisTypes.Roi roi = AnalysisTypes.Roi.fullFrame();
        double duration = media.durationSeconds();
        double[] servingTimes = buildSpreadTimes(duration, 6, 0.15);
        double[] sideSwitchTimes = buildSpreadTimes(duration, 5, 0.28);

        SpecialistFrameDecoder decoder = new SpecialistFrameDecoder(context);
        SpecialistFrameDecoder.Samples fast = decoder.decodePrecedingServing(
                uri, media, roi, servingTimes, sideSwitchTimes,
                (stage, fraction, detail) -> {}, () -> false
        );

        long[] sortedPts = scanPtsWithExtractor(context, uri);
        long[] selectedPts = NearestFrameSelection.preceding(sortedPts, servingTimes);
        double[] actualServing = Arrays.stream(selectedPts).mapToDouble(p -> p / 1e6).toArray();
        Map<Double, byte[]> refServingActual = new LinkedHashMap<>();
        Map<Double, byte[]> refSwitch = new LinkedHashMap<>();
        decodeReference(
                context, uri, media, roi,
                Arrays.stream(actualServing).distinct().toArray(),
                sideSwitchTimes, true,
                refServingActual, refSwitch
        );
        Map<Double, byte[]> refServing = new LinkedHashMap<>();
        for (int i = 0; i < servingTimes.length; i++) {
            refServing.put(servingTimes[i], refServingActual.get(actualServing[i]));
        }
        assertByteMapParity("real-uri servingGray", refServing, fast.servingGray());
        assertByteMapParity("real-uri sideSwitchBgr", refSwitch, fast.sideSwitchBgr());
    }

    private static AnalysisTypes.MediaInfo probeMediaInfo(Context context, Uri uri)
            throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "video/");
            if (track < 0) throw new IOException("No video track");
            MediaFormat fmt = extractor.getTrackFormat(track);
            int width = fmt.getInteger(MediaFormat.KEY_WIDTH);
            int height = fmt.getInteger(MediaFormat.KEY_HEIGHT);
            int rotation = fmt.containsKey(MediaFormat.KEY_ROTATION)
                    ? fmt.getInteger(MediaFormat.KEY_ROTATION)
                    : 0;
            double duration = fmt.getLong(MediaFormat.KEY_DURATION) / 1_000_000.0;
            String mime = fmt.getString(MediaFormat.KEY_MIME);
            return new AnalysisTypes.MediaInfo(
                    duration, width, height, rotation, mime != null ? mime : "", ""
            );
        } finally {
            extractor.release();
        }
    }

    private static double[] buildSpreadTimes(double duration, int count, double offset) {
        double safeEnd = Math.max(0.5, duration - 0.5);
        double[] times = new double[count];
        for (int i = 0; i < count; i++) {
            double frac = (i + offset) / count;
            times[i] = Math.round(frac * safeEnd * 1000.0) / 1000.0;
        }
        return Arrays.stream(times).distinct().sorted().toArray();
    }

    private static Mat pointSampleRgba(
            Image image, AnalysisTypes.Roi roi, int rotation,
            int outWidth, int outHeight, YuvColorConversion color) {
        Image.Plane[] planes = image.getPlanes();
        Rect crop = image.getCropRect();
        ByteBuffer yBuf = planes[0].getBuffer(), uBuf = planes[1].getBuffer(), vBuf = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPix = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPix = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPix = planes[2].getPixelStride();
        byte[] rgba = new byte[outWidth * outHeight * 4];
        int out = 0;
        for (int y = 0; y < outHeight; y++) {
            double dv = roi.y() + (y + 0.5) / outHeight * roi.height();
            for (int x = 0; x < outWidth; x++) {
                double du = roi.x() + (x + 0.5) / outWidth * roi.width();
                double su, sv;
                switch (rotation) {
                    case 90 -> { su = dv; sv = 1 - du; }
                    case 180 -> { su = 1 - du; sv = 1 - dv; }
                    case 270 -> { su = 1 - dv; sv = du; }
                    default -> { su = du; sv = dv; }
                }
                int sx = Math.max(crop.left, Math.min(crop.right - 1, crop.left + (int) Math.floor(su * crop.width())));
                int sy = Math.max(crop.top, Math.min(crop.bottom - 1, crop.top + (int) Math.floor(sv * crop.height())));
                int rgb = color.rgb(
                        yBuf.get(sy * yRow + sx * yPix) & 255,
                        uBuf.get((sy / 2) * uRow + (sx / 2) * uPix) & 255,
                        vBuf.get((sy / 2) * vRow + (sx / 2) * vPix) & 255);
                rgba[out++] = (byte) (rgb >> 16);
                rgba[out++] = (byte) (rgb >> 8);
                rgba[out++] = (byte) rgb;
                rgba[out++] = (byte) 255;
            }
        }
        Mat mat = new Mat(outHeight, outWidth, CvType.CV_8UC4);
        mat.put(0, 0, rgba);
        return mat;
    }

    private static void assertMonotonicProgress(List<Double> fractions) {
        assertTrue("Expected at least one progress callback", !fractions.isEmpty());
        double prev = -1.0;
        for (double f : fractions) {
            assertTrue("Progress out of bounds: " + f, f >= 0.0 && f <= 1.0);
            assertTrue("Progress went backwards: " + prev + " -> " + f, f >= prev);
            prev = f;
        }
    }

    private static void assertByteMapParity(
            String label, Map<Double, byte[]> expected, Map<Double, byte[]> actual) {
        assertEquals(label + " key count", expected.size(), actual.size());
        for (Map.Entry<Double, byte[]> entry : expected.entrySet()) {
            byte[] got = actual.get(entry.getKey());
            assertNotNull(label + " missing key " + entry.getKey(), got);
            assertArrayEquals(label + " byte mismatch at " + entry.getKey(), entry.getValue(), got);
        }
    }

    private static long[] scanPtsWithExtractor(Context context, Uri uri) throws IOException {
        ArrayList<Long> timestamps = new ArrayList<>();
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "video/");
            extractor.selectTrack(track);
            do {
                long pts = extractor.getSampleTime();
                if (pts < 0) break;
                timestamps.add(pts);
            } while (extractor.advance());
        } finally {
            extractor.release();
        }
        return timestamps.stream().mapToLong(Long::longValue).sorted().toArray();
    }

    /** Independent synchronous MediaExtractor + OpenCV reference implementation. */
    private static void decodeReference(
            Context context,
            Uri uri,
            AnalysisTypes.MediaInfo media,
            AnalysisTypes.Roi roi,
            double[] servingTimes,
            double[] sideSwitchTimes,
            boolean exactServingFrames,
            Map<Double, byte[]> servingOut,
            Map<Double, byte[]> switchOut
    ) throws IOException {
        TreeMap<Double, boolean[]> merged = new TreeMap<>();
        for (double t : servingTimes) merged.computeIfAbsent(t, k -> new boolean[2])[0] = true;
        for (double t : sideSwitchTimes) merged.computeIfAbsent(t, k -> new boolean[2])[1] = true;
        List<SpecialistFrameDecoder.Request> requests = new ArrayList<>();
        merged.forEach((t, f) -> requests.add(new SpecialistFrameDecoder.Request(t, f[0], f[1])));

        MediaExtractor extractor = new MediaExtractor();
        MediaCodec codec = null;
        try {
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "video/");
            extractor.selectTrack(track);
            MediaFormat format = extractor.getTrackFormat(track);
            format.setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            );
            codec = AnalysisVideoDecoder.create(format);
            codec.configure(format, null, null, 0);
            codec.start();

            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            boolean inputEnded = false;
            boolean outputEnded = false;
            int target = 0;
            byte[] fallbackGray = null;
            byte[] fallbackBgr = null;
            long durationUs = Math.round(media.durationSeconds() * 1_000_000);

            while (!outputEnded && target < requests.size()) {
                if (!inputEnded) {
                    int inIdx = codec.dequeueInputBuffer(10_000);
                    if (inIdx >= 0) {
                        ByteBuffer buf = codec.getInputBuffer(inIdx);
                        int size = extractor.readSampleData(buf, 0);
                        if (size < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputEnded = true;
                        } else {
                            codec.queueInputBuffer(inIdx, 0, size, extractor.getSampleTime(), 0);
                            extractor.advance();
                        }
                    }
                }
                int outIdx = codec.dequeueOutputBuffer(info, 10_000);
                if (outIdx < 0) continue;
                try {
                    boolean finalOutput = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    long targetUs = Math.round(requests.get(target).time() * 1_000_000);
                    boolean atOrAfter = info.presentationTimeUs + 1_000 >= targetUs;
                    if (info.size > 0 && SpecialistFrameDecoder.shouldConvertOutput(
                            info.presentationTimeUs, targetUs, durationUs, finalOutput
                    )) {
                        int satisfiedEnd = target;
                        if (finalOutput || atOrAfter) {
                            while (satisfiedEnd < requests.size()
                                    && (finalOutput || info.presentationTimeUs + 1_000 >= Math.round(
                                            requests.get(satisfiedEnd).time() * 1_000_000))) {
                                satisfiedEnd++;
                            }
                        } else {
                            satisfiedEnd = requests.size();
                        }
                        int convEnd = SpecialistFrameDecoder.terminalConversionEnd(
                                satisfiedEnd, requests.size(), info.presentationTimeUs,
                                Math.round(requests.get(requests.size() - 1).time() * 1_000_000),
                                durationUs
                        );
                        boolean needServing = false;
                        boolean needSwitch = false;
                        for (int i = target; i < convEnd; i++) {
                            needServing |= requests.get(i).serving();
                            needSwitch |= requests.get(i).sideSwitch();
                        }
                        Image image = codec.getOutputImage(outIdx);
                        YuvColorConversion color = DecodedVideoColor.resolve(
                                codec.getOutputFormat(outIdx), format
                        ).conversion();
                        byte[] gray = null;
                        byte[] bgr = null;
                        try (image) {
                            if (needServing) {
                                Mat rgba = pointSampleRgba(
                                        image, roi, media.rotation(),
                                        ServingSideModelsKt.SERVING_SIDE_WIDTH,
                                        ServingSideModelsKt.SERVING_SIDE_HEIGHT, color);
                                Mat gMat = new Mat(
                                        ServingSideModelsKt.SERVING_SIDE_HEIGHT,
                                        ServingSideModelsKt.SERVING_SIDE_WIDTH,
                                        CvType.CV_8UC1
                                );
                                try {
                                    Imgproc.cvtColor(rgba, gMat, Imgproc.COLOR_RGBA2GRAY);
                                    gray = new byte[ServingSideModelsKt.SERVING_SIDE_WIDTH
                                            * ServingSideModelsKt.SERVING_SIDE_HEIGHT];
                                    gMat.get(0, 0, gray);
                                } finally {
                                    rgba.release();
                                    gMat.release();
                                }
                            }
                            if (needSwitch) {
                                Mat rgba = pointSampleRgba(
                                        image, roi, media.rotation(),
                                        SideSwitchModelsKt.SIDE_SWITCH_WIDTH,
                                        SideSwitchModelsKt.SIDE_SWITCH_HEIGHT, color);
                                Mat bMat = new Mat(
                                        SideSwitchModelsKt.SIDE_SWITCH_HEIGHT,
                                        SideSwitchModelsKt.SIDE_SWITCH_WIDTH,
                                        CvType.CV_8UC3
                                );
                                try {
                                    Imgproc.cvtColor(rgba, bMat, Imgproc.COLOR_RGBA2BGR);
                                    bgr = new byte[SideSwitchModelsKt.SIDE_SWITCH_WIDTH
                                            * SideSwitchModelsKt.SIDE_SWITCH_HEIGHT * 3];
                                    bMat.get(0, 0, bgr);
                                } finally {
                                    rgba.release();
                                    bMat.release();
                                }
                            }
                        }
                        if (finalOutput || atOrAfter) {
                            while (target < satisfiedEnd) {
                                SpecialistFrameDecoder.Request req = requests.get(target);
                                if (exactServingFrames && req.serving()) {
                                    assertEquals(
                                            Math.round(req.time() * 1e6), info.presentationTimeUs
                                    );
                                }
                                if (req.serving()) servingOut.put(req.time(), gray.clone());
                                if (req.sideSwitch()) switchOut.put(req.time(), bgr.clone());
                                target++;
                            }
                            if (convEnd > satisfiedEnd) {
                                fallbackGray = gray;
                                fallbackBgr = bgr;
                            } else {
                                fallbackGray = null;
                                fallbackBgr = null;
                            }
                        } else {
                            fallbackGray = gray;
                            fallbackBgr = bgr;
                        }
                    }
                } finally {
                    codec.releaseOutputBuffer(outIdx, false);
                }
                outputEnded = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
            }
            while (target < requests.size()) {
                SpecialistFrameDecoder.Request req = requests.get(target++);
                if (req.serving() && fallbackGray != null) servingOut.put(req.time(), fallbackGray.clone());
                if (req.sideSwitch() && fallbackBgr != null) switchOut.put(req.time(), fallbackBgr.clone());
            }
        } finally {
            if (codec != null) {
                try { codec.stop(); } catch (RuntimeException ignored) {}
                codec.release();
            }
            extractor.release();
        }
    }

    /** Generates a self-contained multi-GOP H.264 MP4 with visually distinct frames. */
    private static File createSyntheticMultiGopMp4(Context context) throws IOException {
        File outFile = File.createTempFile("specialist_parity_", ".mp4", context.getCacheDir());
        MediaFormat encFormat = MediaFormat.createVideoFormat(
                MediaFormat.MIMETYPE_VIDEO_AVC, FIXTURE_WIDTH, FIXTURE_HEIGHT
        );
        encFormat.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
        );
        encFormat.setInteger(MediaFormat.KEY_BIT_RATE, 800_000);
        encFormat.setInteger(MediaFormat.KEY_FRAME_RATE, FIXTURE_FPS);
        encFormat.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);

        MediaCodec encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
        MediaMuxer muxer = new MediaMuxer(outFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        int muxerTrack = -1;
        boolean muxerStarted = false;
        try {
            encoder.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoder.start();

            int totalFrames = FIXTURE_FPS * FIXTURE_DURATION_SECONDS;
            int submitted = 0;
            boolean inputDone = false;
            boolean outputDone = false;
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();

            while (!outputDone) {
                if (!inputDone) {
                    int inIdx = encoder.dequeueInputBuffer(10_000);
                    if (inIdx >= 0) {
                        if (submitted >= totalFrames) {
                            encoder.queueInputBuffer(
                                    inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            );
                            inputDone = true;
                        } else {
                            Image image = encoder.getInputImage(inIdx);
                            assertNotNull(image);
                            fillDistinctYuvFrame(image, submitted);
                            long ptsUs = Math.round(submitted * 1_000_000.0 / FIXTURE_FPS);
                            int bufSize = FIXTURE_WIDTH * FIXTURE_HEIGHT * 3 / 2;
                            encoder.queueInputBuffer(inIdx, 0, bufSize, ptsUs, 0);
                            submitted++;
                        }
                    }
                }
                int outIdx = encoder.dequeueOutputBuffer(info, 10_000);
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    muxerTrack = muxer.addTrack(encoder.getOutputFormat());
                    muxer.start();
                    muxerStarted = true;
                } else if (outIdx >= 0) {
                    ByteBuffer outBuf = encoder.getOutputBuffer(outIdx);
                    if (outBuf != null && info.size > 0
                            && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                        outBuf.position(info.offset);
                        outBuf.limit(info.offset + info.size);
                        muxer.writeSampleData(muxerTrack, outBuf, info);
                    }
                    encoder.releaseOutputBuffer(outIdx, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        outputDone = true;
                    }
                }
            }
        } finally {
            try { encoder.stop(); } catch (RuntimeException ignored) {}
            encoder.release();
            if (muxerStarted) {
                try { muxer.stop(); } catch (RuntimeException ignored) {}
            }
            muxer.release();
        }
        return outFile;
    }

    private static void fillDistinctYuvFrame(Image image, int frameIndex) {
        Image.Plane[] planes = image.getPlanes();
        int width = image.getWidth();
        int height = image.getHeight();
        ByteBuffer yBuf = planes[0].getBuffer();
        int yRow = planes[0].getRowStride();
        int yPix = planes[0].getPixelStride();
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int val = 16 + ((x * 2 + y + frameIndex * 11) % 219);
                yBuf.put(y * yRow + x * yPix, (byte) val);
            }
        }
        ByteBuffer uBuf = planes[1].getBuffer();
        ByteBuffer vBuf = planes[2].getBuffer();
        int uRow = planes[1].getRowStride();
        int uPix = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride();
        int vPix = planes[2].getPixelStride();
        int chromaW = width / 2;
        int chromaH = height / 2;
        for (int cy = 0; cy < chromaH; cy++) {
            for (int cx = 0; cx < chromaW; cx++) {
                int u = 32 + ((cx * 3 + frameIndex * 7) % 192);
                int v = 32 + ((cy * 5 + frameIndex * 13) % 192);
                uBuf.put(cy * uRow + cx * uPix, (byte) u);
                vBuf.put(cy * vRow + cx * vPix, (byte) v);
            }
        }
    }
}
