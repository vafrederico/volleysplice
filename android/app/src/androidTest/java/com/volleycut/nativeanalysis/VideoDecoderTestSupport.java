package com.volleycut.nativeanalysis;

import android.content.Context;
import android.graphics.ImageFormat;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.Debug;

import com.volleycut.video.AnalysisVideoDecoder;
import com.volleycut.video.DecodedVideoColor;

import org.opencv.core.Mat;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;

/**
 * Synchronous MediaCodec video-decoding control implementation kept in {@code androidTest}
 * solely for direct parity comparisons against the production async/parallel decoder.
 */
final class VideoDecoderTestSupport {
    private static final long CODEC_TIMEOUT_US = 10_000;

    private VideoDecoderTestSupport() {}

    static AnalysisTypes.VideoFeatures decodeSynchronous(
            Context context,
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
        VisualFeatureExtractor featureExtractor = new VisualFeatureExtractor(
                FeatureSchema.ANALYSIS_WIDTH, FeatureSchema.ANALYSIS_HEIGHT);
        try {
            long setupStarted = System.nanoTime();
            extractor.setDataSource(context, uri, null);
            int trackIndex = NativeVideoDecoder.findTrack(extractor, "video/");
            if (trackIndex < 0) throw new IOException("The selected file has no video track");
            extractor.selectTrack(trackIndex);
            MediaFormat format = extractor.getTrackFormat(trackIndex);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (mime == null) throw new IOException("Video track has no MIME type");
            NativeVideoDecoder.SamplePlan samplePlan = NativeVideoDecoder.buildSamplePlan(
                    extractor, times, sourceFrameLimit, media.durationSeconds(), progress, cancelled);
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

            float[] output = new float[times.length * FeatureSchema.FRAME.size()];
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            NativeVideoDecoder.YuvCropSampler sampler = null;
            boolean inputEnded = false;
            boolean outputEnded = false;
            int target = 0;
            int decodedSourceFrames = 0;
            int queuedSourceFrames = 0;
            double sampleTimestampErrorTotalMs = 0;
            double sampleTimestampErrorMaxMs = 0;
            while (!outputEnded && target < samplePlan.sampleCount()) {
                if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
                if (!inputEnded) {
                    int inputIndex = codec.dequeueInputBuffer(CODEC_TIMEOUT_US);
                    if (inputIndex >= 0) {
                        ByteBuffer input = codec.getInputBuffer(inputIndex);
                        if (input == null) throw new IOException("Video decoder returned no input buffer");
                        int sampleSize = queuedSourceFrames >= samplePlan.inputFrameCount()
                                ? -1 : extractor.readSampleData(input, 0);
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputEnded = true;
                        } else {
                            codec.queueInputBuffer(
                                    inputIndex, 0, sampleSize, extractor.getSampleTime(),
                                    CodecThreading.codecInputFlags(extractor.getSampleFlags())
                            );
                            queuedSourceFrames++;
                            extractor.advance();
                        }
                    }
                }
                int outputIndex = codec.dequeueOutputBuffer(info, CODEC_TIMEOUT_US);
                if (outputIndex < 0) continue;
                boolean eos = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                long presentationUs = info.presentationTimeUs;
                if (info.size > 0) decodedSourceFrames++;
                if (info.size > 0 && target < samplePlan.sampleCount()
                        && presentationUs == samplePlan.selectedPresentationUs()[target]) {
                    Image image = codec.getOutputImage(outputIndex);
                    if (image == null || image.getFormat() != ImageFormat.YUV_420_888) {
                        if (image != null) image.close();
                        throw new IOException("The device decoder did not expose YUV_420_888 output");
                    }
                    try (image) {
                        AnalysisVideoDecoder.requireOutput(codec.getOutputFormat(outputIndex), format);
                        if (sampler == null || !sampler.matches(image)) {
                            sampler = new NativeVideoDecoder.YuvCropSampler(image, roi, media.rotation());
                        }
                        Mat rgba = sampler.convert(image,
                                DecodedVideoColor.resolve(codec.getOutputFormat(outputIndex), format).conversion());
                        try {
                            while (target < samplePlan.sampleCount()
                                    && samplePlan.selectedPresentationUs()[target] == presentationUs) {
                                float[] row = featureExtractor.extract(rgba);
                                System.arraycopy(row, 0, output, target * FeatureSchema.FRAME.size(), row.length);
                                double err = Math.abs(presentationUs / 1000.0 - times[target] * 1000.0);
                                sampleTimestampErrorTotalMs += err;
                                sampleTimestampErrorMaxMs = Math.max(sampleTimestampErrorMaxMs, err);
                                target++;
                            }
                        } finally {
                            rgba.release();
                        }
                    }
                }
                codec.releaseOutputBuffer(outputIndex, false);
                outputEnded = eos;
            }
            if (target != samplePlan.sampleCount()) {
                throw new IOException(String.format(Locale.US,
                        "Video ended after %d of %d planned analysis frames",
                        target, samplePlan.sampleCount()));
            }
            double analyzedDurationSeconds = samplePlan.sourceFrameLimitReached()
                    ? Math.min(media.durationSeconds(),
                            (samplePlan.lastPresentationUs() + samplePlan.frameDurationUs()) / 1_000_000.0)
                    : media.durationSeconds();
            profiler.add("video_pipeline_wall", System.nanoTime() - pipelineStartedNanos);
            return new AnalysisTypes.VideoFeatures(
                    Arrays.copyOf(output, target * FeatureSchema.FRAME.size()),
                    Arrays.copyOf(times, target),
                    analyzedDurationSeconds,
                    samplePlan.sourceFrameLimitReached(),
                    decoderName,
                    hardware,
                    samplePlan.sourceFrameCount(),
                    0,
                    decodedSourceFrames,
                    (Debug.threadCpuTimeNanos() - threadCpuStartedNanos) / 1_000_000.0,
                    target > 0 ? sampleTimestampErrorTotalMs / target : 0,
                    sampleTimestampErrorMaxMs,
                    profiler.milliseconds(),
                    samplePlan.sortedPresentationUs().clone()
            );
        } finally {
            featureExtractor.close();
            if (codec != null) {
                try { codec.stop(); } catch (RuntimeException ignored) {}
                codec.release();
            }
            extractor.release();
        }
    }
}
