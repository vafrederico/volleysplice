package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import android.content.Context;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;
import android.os.Bundle;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.volleycut.video.Mp4ContainerSource;
import com.volleycut.video.Mp4TrackIndex;

import org.junit.Test;
import org.junit.runner.RunWith;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

/**
 * Instrumented parity test verifying that the optimized {@link NativeVideoDecoder#decode} path
 * (in-process MP4 index, non-reference frame skipping, partial-window bounds, and multi-chunk
 * closed-GOP parallel decoding with cross-chunk boundary recomputation) matches
 * matches {@link VideoDecoderTestSupport#decodeSynchronous} across full and partial windows.
 */
@RunWith(AndroidJUnit4.class)
public final class NativeVideoDecoderParityInstrumentedTest {

    @Test
    public void multiChunkOptimizedDecodeMatchesSynchronousOnSyntheticMultiGopClip() throws Exception {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        File fixture = new File(context.getCacheDir(), "parity-multi-gop-fixture.mp4");
        try {
            // 300 frames at 30 fps = 10s, IDR every 2 seconds (60 frames) => 5 clean closed GOPs.
            // Satisfies >= 240 packets and >= 8 analysis rows so multi-chunk parallel decode activates.
            synthesizeMultiGopAvcMp4(fixture, 320, 180, 30, 300, 2);

            Uri uri = Uri.fromFile(fixture);
            try (Mp4ContainerSource source = Mp4ContainerSource.tryOpenVideo(context, uri, null)) {
                assertNotNull("Synthesized MP4 must parse via Mp4ContainerSource", source);
                Mp4TrackIndex.TrackIndex track = source.track();
                assertTrue("Expected >= 240 samples", track.sampleCount() >= 240);
                assertTrue("Expected multiple closed-GOP cuts",
                        track.cleanClosedGopCutIndices().length >= 3);
            }
            AnalysisTypes.MediaInfo media = new AnalysisEngine(context).probe(uri);
            AnalysisTypes.Roi roi = AnalysisTypes.Roi.fullFrame();
            AnalysisTypes.VideoDecoderOptions options = AnalysisTypes.VideoDecoderOptions.defaults();
            NativeVideoDecoder decoder = new NativeVideoDecoder(context);

            // 1. Full window at 4 fps (40 rows across 5 GOPs).
            double[] fullTimes = buildGrid(0.0, media.durationSeconds(), FeatureSchema.ANALYSIS_FPS);
            List<Double> progressFractions = new ArrayList<>();
            AnalysisTypes.ProgressListener trackingProgress = (stage, fraction, detail) -> {
                if ("video".equals(stage)) {
                    synchronized (progressFractions) {
                        progressFractions.add(fraction);
                    }
                }
            };

            AnalysisTypes.VideoFeatures sync = VideoDecoderTestSupport.decodeSynchronous(
                    context, uri, media, roi, fullTimes, Integer.MAX_VALUE,
                    options, (s, f, d) -> {}, () -> false
            );
            AnalysisTypes.VideoFeatures optimized = decoder.decode(
                    uri, media, roi, fullTimes, Integer.MAX_VALUE,
                    options, NativeFeatureCache.LoadedVisual.empty(), null,
                    trackingProgress, () -> false
            );

            assertArrayEquals(sync.analysisTimes(), optimized.analysisTimes(), 0.0);
            assertEquals(sync.decodedSourceFrames(), optimized.decodedSourceFrames());
            assertNotNull(optimized.sortedPresentationUs());
            assertArrayEquals(sync.sortedPresentationUs(), optimized.sortedPresentationUs());
            assertEquals(sync.values().length, optimized.values().length);
            assertArrayEquals("Full-clip visual features must match synchronous control",
                    sync.values(), optimized.values(), 1e-5f);

            // Progress fractions reported by "video" stage must be strictly non-decreasing.
            for (int i = 1; i < progressFractions.size(); i++) {
                assertTrue("Progress regressed at index " + i + ": "
                                + progressFractions.get(i - 1) + " -> " + progressFractions.get(i),
                        progressFractions.get(i) >= progressFractions.get(i - 1) - 1e-9);
            }

            // 2. Partial game window [4.0s, 8.0s] verifying leading/trailing GOP skipping parity.
            double[] subWindowTimes = buildGrid(4.0, 8.0, FeatureSchema.ANALYSIS_FPS);
            AnalysisTypes.VideoFeatures syncSub = VideoDecoderTestSupport.decodeSynchronous(
                    context, uri, media, roi, subWindowTimes, Integer.MAX_VALUE,
                    options, (s, f, d) -> {}, () -> false
            );
            AnalysisTypes.VideoFeatures optSub = decoder.decode(
                    uri, media, roi, subWindowTimes, Integer.MAX_VALUE,
                    options, NativeFeatureCache.LoadedVisual.empty(), null,
                    (s, f, d) -> {}, () -> false
            );

            assertArrayEquals(syncSub.analysisTimes(), optSub.analysisTimes(), 0.0);
            assertArrayEquals("Partial-window visual features must match synchronous control",
                    syncSub.values(), optSub.values(), 1e-5f);
            assertTrue("Partial-window decode should skip dead footage compared to full decode",
                    optSub.decoderOutputFrames() < sync.decoderOutputFrames());
        } finally {
            //noinspection ResultOfMethodCallIgnored
            fixture.delete();
        }
    }

    @Test
    public void optionalRealVideoUriParityWhenProvidedViaInstrumentationArgs() throws Exception {
        Bundle args = InstrumentationRegistry.getArguments();
        String uriText = args.getString("parityVideoUri");
        if (uriText == null || uriText.isBlank()) {
            return;
        }
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        Uri uri = Uri.parse(uriText);
        AnalysisTypes.MediaInfo media = new AnalysisEngine(context).probe(uri);
        double windowEnd = Math.min(media.durationSeconds(), 20.0);
        double[] times = buildGrid(0.0, windowEnd, FeatureSchema.ANALYSIS_FPS);
        AnalysisTypes.Roi roi = AnalysisTypes.Roi.fullFrame();
        AnalysisTypes.VideoDecoderOptions options = AnalysisTypes.VideoDecoderOptions.defaults();
        NativeVideoDecoder decoder = new NativeVideoDecoder(context);

        AnalysisTypes.VideoFeatures sync = VideoDecoderTestSupport.decodeSynchronous(
                context, uri, media, roi, times, Integer.MAX_VALUE, options, (s, f, d) -> {}, () -> false);
        AnalysisTypes.VideoFeatures optimized = decoder.decode(
                uri, media, roi, times, Integer.MAX_VALUE, options,
                NativeFeatureCache.LoadedVisual.empty(), null, (s, f, d) -> {}, () -> false);

        assertArrayEquals(sync.analysisTimes(), optimized.analysisTimes(), 0.0);
        assertArrayEquals(sync.values(), optimized.values(), 1e-4f);
        assertNotNull(optimized.sortedPresentationUs());
        assertArrayEquals(sync.sortedPresentationUs(), optimized.sortedPresentationUs());
    }

    private static double[] buildGrid(double startSec, double endSec, double fps) {
        int count = Math.max(1, (int) Math.floor((endSec - startSec) * fps));
        double[] times = new double[count];
        for (int i = 0; i < count; i++) {
            times[i] = startSec + i / fps;
        }
        return times;
    }

    /** Encodes a deterministic moving-pattern H.264 MP4 with closed-GOP IDR keyframes. */
    private static void synthesizeMultiGopAvcMp4(
            File outFile, int width, int height, int fps, int frameCount, int iFrameIntervalSec
    ) throws IOException {
        MediaFormat format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height);
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        format.setInteger(MediaFormat.KEY_BIT_RATE, 800_000);
        format.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
        format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, iFrameIntervalSec);

        MediaCodec encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
        MediaMuxer muxer = new MediaMuxer(outFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        boolean muxerStarted = false;
        int trackIndex = -1;
        try {
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoder.start();

            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            int ySize = width * height;
            int uvSize = ySize / 2;
            byte[] yuv = new byte[ySize + uvSize];
            int submitted = 0;
            boolean inputDone = false;
            boolean outputDone = false;

            while (!outputDone) {
                if (!inputDone) {
                    int inIdx = encoder.dequeueInputBuffer(10_000);
                    if (inIdx >= 0) {
                        if (submitted >= frameCount) {
                            encoder.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputDone = true;
                        } else {
                            long ptsUs = Math.round(submitted * 1_000_000.0 / fps);
                            Image inputImage = encoder.getInputImage(inIdx);
                            if (inputImage != null) {
                                fillMovingPatternImage(inputImage, width, height, submitted);
                                inputImage.close();
                                encoder.queueInputBuffer(inIdx, 0, yuv.length, ptsUs, 0);
                            } else {
                                fillMovingPatternYuv(yuv, width, height, submitted);
                                ByteBuffer inBuf = encoder.getInputBuffer(inIdx);
                                if (inBuf == null) throw new IOException("Encoder returned null input buffer");
                                inBuf.clear();
                                inBuf.put(yuv);
                                encoder.queueInputBuffer(inIdx, 0, yuv.length, ptsUs, 0);
                            }
                            submitted++;
                        }
                    }
                }

                int outIdx = encoder.dequeueOutputBuffer(info, 10_000);
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    if (muxerStarted) throw new IOException("Encoder output format changed twice");
                    trackIndex = muxer.addTrack(encoder.getOutputFormat());
                    muxer.start();
                    muxerStarted = true;
                } else if (outIdx >= 0) {
                    ByteBuffer outBuf = encoder.getOutputBuffer(outIdx);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && info.size > 0 && outBuf != null) {
                        if (!muxerStarted) throw new IOException("Encoded sample before format change");
                        outBuf.position(info.offset);
                        outBuf.limit(info.offset + info.size);
                        muxer.writeSampleData(trackIndex, outBuf, info);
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
    }

    private static void fillMovingPatternImage(Image image, int width, int height, int frameIndex) {
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer yBuf = planes[0].getBuffer();
        int yRowStride = planes[0].getRowStride();
        int yPixStride = planes[0].getPixelStride();
        int boxX = (frameIndex * 7) % Math.max(1, width - 32);
        int boxY = (frameIndex * 5) % Math.max(1, height - 32);
        for (int y = 0; y < height; y++) {
            int rowOff = y * yRowStride;
            for (int x = 0; x < width; x++) {
                boolean inBox = x >= boxX && x < boxX + 32 && y >= boxY && y < boxY + 32;
                int luma = inBox ? 220 : ((x + y + frameIndex * 3) & 0x7f) + 32;
                yBuf.put(rowOff + x * yPixStride, (byte) luma);
            }
        }
        ByteBuffer uBuf = planes[1].getBuffer();
        ByteBuffer vBuf = planes[2].getBuffer();
        int uRowStride = planes[1].getRowStride();
        int uPixStride = planes[1].getPixelStride();
        int vRowStride = planes[2].getRowStride();
        int vPixStride = planes[2].getPixelStride();
        byte uVal = (byte) (96 + ((frameIndex * 5) % 64));
        byte vVal = (byte) (160 - ((frameIndex * 3) % 64));
        int cw = width / 2;
        int ch = height / 2;
        for (int y = 0; y < ch; y++) {
            for (int x = 0; x < cw; x++) {
                uBuf.put(y * uRowStride + x * uPixStride, uVal);
                vBuf.put(y * vRowStride + x * vPixStride, vVal);
            }
        }
    }

    private static void fillMovingPatternYuv(byte[] yuv, int width, int height, int frameIndex) {
        int ySize = width * height;
        int boxX = (frameIndex * 7) % Math.max(1, width - 32);
        int boxY = (frameIndex * 5) % Math.max(1, height - 32);
        for (int y = 0; y < height; y++) {
            int row = y * width;
            for (int x = 0; x < width; x++) {
                boolean inBox = x >= boxX && x < boxX + 32 && y >= boxY && y < boxY + 32;
                int luma = inBox ? 220 : ((x + y + frameIndex * 3) & 0x7f) + 32;
                yuv[row + x] = (byte) luma;
            }
        }
        int uvStart = ySize;
        byte uVal = (byte) (96 + ((frameIndex * 5) % 64));
        byte vVal = (byte) (160 - ((frameIndex * 3) % 64));
        for (int i = 0; i < ySize / 2; i += 2) {
            yuv[uvStart + i] = uVal;
            yuv[uvStart + i + 1] = vVal;
        }
    }
}
