package com.volleycut.nativeanalysis;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.media.AudioFormat;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.Build;
import android.os.Debug;
import android.os.Handler;
import android.os.HandlerThread;

import androidx.annotation.RequiresApi;

import com.volleycut.video.Mp4SampleReader;
import com.volleycut.video.Mp4TrackIndex;

import java.io.Closeable;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;

final class NativeAudioDecoder {
    record Result(
            float[] features,
            String decoderName,
            long decodedPcmFrames,
            long resampledOutputSamples,
            int audioFeatureFrames,
            int codecOperatingRate,
            int codecPriority,
            boolean multipleFramesSupported,
            String decoderMode,
            long inputAccessUnits,
            long inputBatches,
            long outputAccessUnits,
            long outputBatches,
            String featureSha256,
            double threadCpuMilliseconds,
            Map<String, Double> profileMilliseconds
    ) {}

    private static final long CODEC_TIMEOUT_US = 10_000;
    private static final float CODEC_OPERATING_RATE_MULTIPLIER = 4f;
    private static final int CODEC_PRIORITY = 0;
    private static final int MAX_BATCH_ACCESS_UNITS = 128;
    private final Context context;

    private interface AudioPacketSource extends Closeable {
        long sampleTimeUs();
        long sampleSize();
        int sampleFlags();
        int readSampleData(ByteBuffer dst, int offset) throws IOException;
        boolean advance();
        @Override void close();
    }

    private static final class ExtractorAudioPacketSource implements AudioPacketSource {
        private final MediaExtractor extractor;

        ExtractorAudioPacketSource(MediaExtractor extractor) {
            this.extractor = extractor;
        }

        @Override public long sampleTimeUs() { return extractor.getSampleTime(); }
        @Override public long sampleSize() { return extractor.getSampleSize(); }
        @Override public int sampleFlags() { return extractor.getSampleFlags(); }

        @Override
        public int readSampleData(ByteBuffer dst, int offset) {
            return extractor.readSampleData(dst, offset);
        }

        @Override public boolean advance() { return extractor.advance(); }
        @Override public void close() { extractor.release(); }
    }

    private static final class Mp4AudioPacketSource implements AudioPacketSource {
        private final Mp4SampleReader reader;
        private final FileInputStream ownedStream;
        private final AssetFileDescriptor ownedAfd;

        Mp4AudioPacketSource(
                Mp4SampleReader reader,
                FileInputStream ownedStream,
                AssetFileDescriptor ownedAfd
        ) {
            this.reader = reader;
            this.ownedStream = ownedStream;
            this.ownedAfd = ownedAfd;
        }

        @Override public long sampleTimeUs() { return reader.sampleTimeUs(); }
        @Override public long sampleSize() { return reader.sampleSize(); }

        @Override
        public int sampleFlags() {
            return reader.isSyncSample() ? MediaExtractor.SAMPLE_FLAG_SYNC : 0;
        }

        @Override
        public int readSampleData(ByteBuffer dst, int offset) throws IOException {
            return reader.readSampleData(dst, offset);
        }

        @Override public boolean advance() { return reader.advance(); }

        @Override
        public void close() {
            try { reader.close(); } catch (IOException ignored) {}
            if (ownedStream != null) {
                try { ownedStream.close(); } catch (IOException ignored) {}
            }
            if (ownedAfd != null) {
                try { ownedAfd.close(); } catch (IOException ignored) {}
            }
        }
    }

    NativeAudioDecoder(Context context) {
        this.context = context.getApplicationContext();
    }

    Result decode(
            Uri uri,
            AnalysisTypes.AnalysisWindow analysisWindow,
            double[] analysisTimes,
            AnalysisTypes.AudioDecoderMode decoderMode,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        try {
            return decodeAttempt(uri, analysisWindow, analysisTimes, decoderMode, progress, cancelled);
        } catch (BatchFramingException error) {
            if (decoderMode != AnalysisTypes.AudioDecoderMode.AUTO || cancelled.getAsBoolean()) throw error;
            // decodeAttempt has released its codec/extractor before restarting.
            progress.onProgress("audio", 0, "Restarting audio with verified single-unit timing");
            return decodeAttempt(uri, analysisWindow, analysisTimes,
                    AnalysisTypes.AudioDecoderMode.SINGLE_ACCESS_UNIT, progress, cancelled);
        }
    }

    private Result decodeAttempt(
            Uri uri, AnalysisTypes.AnalysisWindow analysisWindow, double[] analysisTimes,
            AnalysisTypes.AudioDecoderMode decoderMode, AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled
    ) throws IOException {
        long pipelineStartedNanos = System.nanoTime();
        long threadCpuStartedNanos = Debug.threadCpuTimeNanos();
        NanoProfiler profiler = new NanoProfiler();
        MediaExtractor extractor = new MediaExtractor();
        AudioPacketSource packetSource = null;
        MediaCodec codec = null;
        double analysisDuration = analysisWindow.end() - analysisWindow.start();
        long startUs = Math.max(0, Math.round(analysisWindow.start() * 1_000_000));
        long endUs = Math.max(startUs + 1, Math.round(analysisWindow.end() * 1_000_000));
        try {
            long setupStarted = System.nanoTime();
            extractor.setDataSource(context, uri, null);
            int track = NativeVideoDecoder.findTrack(extractor, "audio/");
            if (track < 0) {
                progress.onProgress("audio", 1, "No audio track; using zero audio features");
                return new Result(
                        new float[analysisTimes.length * FeatureSchema.AUDIO.size()],
                        "none", 0, 0, 0, 0, -1, false,
                        decoderMode.wireName(), 0, 0, 0, 0, "",
                        (Debug.threadCpuTimeNanos() - threadCpuStartedNanos) / 1_000_000.0,
                        Map.of()
                );
            }
            MediaFormat inputFormat = extractor.getTrackFormat(track);
            packetSource = tryOpenMp4AudioSource(uri, startUs);
            if (packetSource != null) {
                extractor.release();
                extractor = null;
            } else {
                extractor.selectTrack(track);
                extractor.seekTo(startUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
                packetSource = new ExtractorAudioPacketSource(extractor);
                extractor = null;
            }
            String mime = inputFormat.getString(MediaFormat.KEY_MIME);
            if (mime == null) throw new IOException("Audio track has no MIME type");
            int sampleRate = inputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE);
            int codecOperatingRate = Math.round(sampleRate * CODEC_OPERATING_RATE_MULTIPLIER);
            inputFormat.setFloat(MediaFormat.KEY_OPERATING_RATE, codecOperatingRate);
            inputFormat.setInteger(MediaFormat.KEY_PRIORITY, CODEC_PRIORITY);
            codec = MediaCodec.createDecoderByType(mime);
            String decoderName = codec.getName();
            boolean multipleFramesSupported = codec.getCodecInfo()
                    .getCapabilitiesForType(mime)
                    .isFeatureSupported(MediaCodecInfo.CodecCapabilities.FEATURE_MultipleFrames);
            boolean batchingAvailable = Build.VERSION.SDK_INT >= 35 && multipleFramesSupported;
            AacLcFrameLayout framing = "audio/mp4a-latm".equals(mime)
                    ? AacLcFrameLayout.parse(inputFormat.getByteBuffer("csd-0"), sampleRate,
                            inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)) : null;
            if (decoderMode == AnalysisTypes.AudioDecoderMode.BATCHED_ACCESS_UNITS
                    && !batchingAvailable) {
                throw new IOException(Build.VERSION.SDK_INT < 35
                        ? "Batched audio decoding requires Android 15 or newer"
                        : "The selected audio decoder does not support multiple frames");
            }
            if (Build.VERSION.SDK_INT >= 35
                    && framing != null
                    && (decoderMode == AnalysisTypes.AudioDecoderMode.BATCHED_ACCESS_UNITS
                    || decoderMode == AnalysisTypes.AudioDecoderMode.AUTO && batchingAvailable)) {
                return decodeBatched(
                        packetSource, codec, inputFormat, analysisWindow, analysisTimes,
                        startUs, endUs, analysisDuration, sampleRate, codecOperatingRate,
                        decoderName, multipleFramesSupported, setupStarted, pipelineStartedNanos,
                        threadCpuStartedNanos, profiler, progress, cancelled, framing
                );
            }
            if (decoderMode == AnalysisTypes.AudioDecoderMode.BATCHED_ACCESS_UNITS) {
                throw new IOException("Batched audio requires a supported AAC-LC frame configuration");
            }
            codec.configure(inputFormat, null, null, 0);
            codec.start();
            profiler.add("setup", System.nanoTime() - setupStarted);
            progress.onProgress("audio", 0, "Decoding PCM + resampling + per-frame FFT");

            int channels = inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
            int encoding = AudioFormat.ENCODING_PCM_16BIT;
            AudioFeatureExtractor accumulator = new AudioFeatureExtractor();
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            short[] pcmScratch = new short[0];
            boolean inputEnded = false;
            boolean outputEnded = false;
            long lastReportedSecond = -1;
            long decodedPcmFrames = 0;
            long inputAccessUnits = 0;
            long outputAccessUnits = 0;
            while (!outputEnded) {
                if (cancelled.getAsBoolean()) throw new IOException("Analysis cancelled");
                if (!inputEnded) {
                    long operationStarted = System.nanoTime();
                    int inputIndex = codec.dequeueInputBuffer(CODEC_TIMEOUT_US);
                    profiler.add("codec_input_dequeue", System.nanoTime() - operationStarted);
                    if (inputIndex >= 0) {
                        ByteBuffer input = codec.getInputBuffer(inputIndex);
                        if (input == null) throw new IOException("Audio decoder returned no input buffer");
                        operationStarted = System.nanoTime();
                        long nextSampleTime = packetSource.sampleTimeUs();
                        int sampleSize = nextSampleTime == -1 || nextSampleTime >= endUs
                                ? -1
                                : packetSource.readSampleData(input, 0);
                        long sampleTime = sampleSize < 0 ? 0 : nextSampleTime;
                        int sampleFlags = sampleSize < 0 ? 0 : packetSource.sampleFlags();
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
                            inputAccessUnits++;
                            profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                            operationStarted = System.nanoTime();
                            packetSource.advance();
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
                if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    MediaFormat outputFormat = codec.getOutputFormat();
                    sampleRate = outputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE);
                    channels = outputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
                    if (outputFormat.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                        encoding = outputFormat.getInteger(MediaFormat.KEY_PCM_ENCODING);
                    }
                    continue;
                }
                if (outputIndex < 0) continue;
                if (info.size > 0 && info.presentationTimeUs < endUs) {
                    outputAccessUnits++;
                    operationStarted = System.nanoTime();
                    ByteBuffer buffer = codec.getOutputBuffer(outputIndex);
                    if (buffer == null) throw new IOException("Audio decoder returned no output buffer");
                    if (encoding == AudioFormat.ENCODING_PCM_16BIT) {
                        int neededShorts = info.size / 2;
                        if (pcmScratch.length < neededShorts) {
                            pcmScratch = new short[neededShorts];
                        }
                    }
                    float[] mono = pcmToMono(buffer, info.offset, info.size, channels, encoding, pcmScratch);
                    long remainingUs = endUs - info.presentationTimeUs;
                    int framesToKeep = (int) Math.min(
                            mono.length,
                            Math.max(0, (remainingUs * sampleRate + 999_999) / 1_000_000)
                    );
                    if (framesToKeep != mono.length) {
                        mono = java.util.Arrays.copyOf(mono, framesToKeep);
                    }
                    profiler.add("pcm_copy_and_downmix", System.nanoTime() - operationStarted);
                    decodedPcmFrames += mono.length;
                    operationStarted = System.nanoTime();
                    accumulator.push(
                            mono,
                            info.presentationTimeUs / 1_000_000.0 - analysisWindow.start(),
                            sampleRate
                    );
                    profiler.add("accumulator_push", System.nanoTime() - operationStarted);
                    long second = Math.max(
                            0,
                            (info.presentationTimeUs - startUs) / 1_000_000
                    );
                    if (second != lastReportedSecond) {
                        lastReportedSecond = second;
                        progress.onProgress(
                                "audio",
                                Math.min(0.80, 0.80 * second / analysisDuration),
                                String.format(
                                        java.util.Locale.US,
                                        "Decoding PCM + resampling + per-frame FFT · %d / %.0f s",
                                        second,
                                        analysisDuration
                                )
                        );
                    }
                }
                outputEnded = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                operationStarted = System.nanoTime();
                codec.releaseOutputBuffer(outputIndex, false);
                profiler.add("codec_output_release", System.nanoTime() - operationStarted);
            }
            long finishStarted = System.nanoTime();
            double[] relativeTimes = new double[analysisTimes.length];
            for (int index = 0; index < analysisTimes.length; index++) {
                relativeTimes[index] = analysisTimes[index] - analysisWindow.start();
            }
            float[] features = accumulator.finishAndPool(
                    relativeTimes,
                    (fraction, detail) -> progress.onProgress("audio", fraction, detail)
            );
            profiler.add("dsp_finish_and_pool_call", System.nanoTime() - finishStarted);
            profiler.appendMilliseconds("dsp/", accumulator.performanceMilliseconds());
            profiler.add("audio_pipeline_wall", System.nanoTime() - pipelineStartedNanos);
            return new Result(
                    features,
                    decoderName,
                    decodedPcmFrames,
                    accumulator.resampledOutputSamples(),
                    accumulator.audioFeatureFrameCount(),
                    codecOperatingRate,
                    CODEC_PRIORITY,
                    multipleFramesSupported,
                    AnalysisTypes.AudioDecoderMode.SINGLE_ACCESS_UNIT.wireName(),
                    inputAccessUnits,
                    inputAccessUnits,
                    outputAccessUnits,
                    outputAccessUnits,
                    featureSha256(features),
                    (Debug.threadCpuTimeNanos() - threadCpuStartedNanos) / 1_000_000.0,
                    profiler.milliseconds()
            );
        } finally {
            if (codec != null) {
                try { codec.stop(); } catch (RuntimeException ignored) {}
                codec.release();
            }
            if (packetSource != null) {
                packetSource.close();
            }
            if (extractor != null) {
                extractor.release();
            }
        }
    }

    private AudioPacketSource tryOpenMp4AudioSource(Uri uri, long startUs) {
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
            if (index == null || index.audioTrack() == null || index.audioTrack().sampleCount() <= 0) {
                closeQuietly(channel, fis, afd);
                return null;
            }
            Mp4TrackIndex.TrackIndex audioTrack = index.audioTrack();
            Mp4SampleReader reader = new Mp4SampleReader(channel, audioTrack, true);
            int seekIdx = audioTrack.findPreviousSyncIndex(startUs);
            reader.seekToSample(seekIdx);
            return new Mp4AudioPacketSource(reader, fis, afd);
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

    @RequiresApi(35)
    private Result decodeBatched(
            AudioPacketSource packetSource,
            MediaCodec codec,
            MediaFormat inputFormat,
            AnalysisTypes.AnalysisWindow analysisWindow,
            double[] analysisTimes,
            long startUs,
            long endUs,
            double analysisDuration,
            int initialSampleRate,
            int codecOperatingRate,
            String decoderName,
            boolean multipleFramesSupported,
            long setupStarted,
            long pipelineStartedNanos,
            long threadCpuStartedNanos,
            NanoProfiler profiler,
            AnalysisTypes.ProgressListener progress,
            BooleanSupplier cancelled,
            AacLcFrameLayout framing
    ) throws IOException {
        int initialChannels = inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
        int oneSecondPcmBytes = Math.min(
                1_048_576,
                Math.max(16_384, initialSampleRate * initialChannels * 2)
        );
        inputFormat.setInteger(MediaFormat.KEY_BUFFER_BATCH_MAX_OUTPUT_SIZE, oneSecondPcmBytes);
        inputFormat.setInteger(
                MediaFormat.KEY_BUFFER_BATCH_THRESHOLD_OUTPUT_SIZE,
                oneSecondPcmBytes / 2
        );

        HandlerThread codecThread = new HandlerThread("volleycut-audio-codec");
        codecThread.start();
        Handler codecHandler = new Handler(codecThread.getLooper());
        AudioFeatureExtractor accumulator = new AudioFeatureExtractor();
        BatchedDecodeState state = new BatchedDecodeState(
                packetSource, analysisWindow, startUs, endUs, analysisDuration,
                initialSampleRate, initialChannels, accumulator, profiler, progress, cancelled, framing
        );
        try {
            codec.setCallback(state, codecHandler);
            codec.configure(inputFormat, null, null, 0);
            codec.start();
            profiler.add("setup", System.nanoTime() - setupStarted);
            progress.onProgress(
                    "audio", 0,
                    "Decoding batched PCM + resampling + per-frame FFT"
            );
            state.awaitCompletion();

            CountDownLatch callbacksDrained = new CountDownLatch(1);
            codecHandler.post(callbacksDrained::countDown);
            try {
                if (!callbacksDrained.await(5, TimeUnit.SECONDS)) {
                    throw new IOException("Timed out draining audio codec callbacks");
                }
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while draining audio codec callbacks", error);
            }

            state.pcmAssembler.verifyComplete();
            if (accumulator.overlapTrimmedSamples() > 2L * framing.framesPerUnit()) {
                throw new BatchFramingException("Batched audio discarded unexplained overlapping PCM");
            }

            long finishStarted = System.nanoTime();
            double[] relativeTimes = new double[analysisTimes.length];
            for (int index = 0; index < analysisTimes.length; index++) {
                relativeTimes[index] = analysisTimes[index] - analysisWindow.start();
            }
            float[] features = accumulator.finishAndPool(
                    relativeTimes,
                    (fraction, detail) -> progress.onProgress("audio", fraction, detail)
            );
            profiler.add("dsp_finish_and_pool_call", System.nanoTime() - finishStarted);
            profiler.appendMilliseconds("dsp/", accumulator.performanceMilliseconds());
            profiler.add("audio_pipeline_wall", System.nanoTime() - pipelineStartedNanos);
            return new Result(
                    features,
                    decoderName,
                    state.decodedPcmFrames,
                    accumulator.resampledOutputSamples(),
                    accumulator.audioFeatureFrameCount(),
                    codecOperatingRate,
                    CODEC_PRIORITY,
                    multipleFramesSupported,
                    AnalysisTypes.AudioDecoderMode.BATCHED_ACCESS_UNITS.wireName(),
                    state.inputAccessUnits,
                    state.inputBatches,
                    state.outputAccessUnits,
                    state.outputBatches,
                    featureSha256(features),
                    (Debug.threadCpuTimeNanos() - threadCpuStartedNanos
                            + state.callbackCpuNanos) / 1_000_000.0,
                    profiler.milliseconds()
            );
        } finally {
            codecThread.quitSafely();
            joinHandlerThread(codecThread);
        }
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

    static final class BatchFramingException extends IllegalStateException {
        BatchFramingException(String message) { super(message); }
    }

    static final class DecodedAccessUnitAssembler {
        @FunctionalInterface
        interface Consumer {
            void accept(float[] frames, long presentationTimeUs);
        }

        private final ArrayDeque<Long> inputTimes = new ArrayDeque<>();
        private int framesPerUnit;
        private int encoderDelayFrames;
        private int encoderPaddingFrames;
        private float[] pendingFrames = new float[0];
        private int pendingLength;
        private int pendingTargetLength;
        private long pendingTimeUs;
        private boolean gaplessStartApplied;

        void addInputTimes(long[] timestamps) {
            for (long timestamp : timestamps) inputTimes.add(timestamp);
        }

        void setFramesPerUnit(int framesPerUnit) {
            if (framesPerUnit <= 0 || (this.framesPerUnit != 0 && this.framesPerUnit != framesPerUnit)) {
                throw new BatchFramingException("Invalid or changing decoded audio frame size");
            }
            if (this.framesPerUnit == framesPerUnit) return;
            this.framesPerUnit = framesPerUnit;
            pendingFrames = new float[framesPerUnit];
        }

        void setGaplessTrimming(int encoderDelayFrames, int encoderPaddingFrames) {
            this.encoderDelayFrames = Math.max(0, encoderDelayFrames);
            this.encoderPaddingFrames = Math.max(0, encoderPaddingFrames);
        }

        int accept(
                float[] frames,
                long fallbackTimeUs,
                int sampleRate,
            Consumer consumer
        ) {
            if (frames.length == 0) return 0;
            if (framesPerUnit == 0) {
                throw new BatchFramingException("Decoded audio frame size was not established");
            }
            if (!gaplessStartApplied) {
                int delayedUnits = (encoderDelayFrames + framesPerUnit - 1) / framesPerUnit;
                for (int index = 0; index < delayedUnits && !inputTimes.isEmpty(); index++) {
                    inputTimes.poll();
                }
                int partialFrames = encoderPaddingFrames % framesPerUnit;
                pendingTargetLength = partialFrames == 0
                        ? framesPerUnit
                        : framesPerUnit - partialFrames;
                gaplessStartApplied = true;
            }
            int emitted = 0;
            int offset = 0;
            while (offset < frames.length) {
                if (pendingLength == 0) {
                    long offsetUs = Math.round(offset * 1_000_000.0 / sampleRate);
                    pendingTimeUs = takeTime(fallbackTimeUs + offsetUs);
                }
                int copied = Math.min(
                        pendingTargetLength - pendingLength,
                        frames.length - offset
                );
                System.arraycopy(frames, offset, pendingFrames, pendingLength, copied);
                pendingLength += copied;
                offset += copied;
                if (pendingLength == pendingTargetLength) {
                    consumer.accept(
                            java.util.Arrays.copyOf(pendingFrames, pendingLength),
                            pendingTimeUs
                    );
                    pendingLength = 0;
                    pendingTargetLength = framesPerUnit;
                    emitted++;
                }
            }
            return emitted;
        }

        int flush(Consumer consumer) {
            if (pendingLength == 0) return 0;
            consumer.accept(java.util.Arrays.copyOf(pendingFrames, pendingLength), pendingTimeUs);
            pendingLength = 0;
            return 1;
        }

        int pendingInputTimeCount() {
            return inputTimes.size();
        }

        void verifyComplete() {
            if (framesPerUnit <= 0) throw new BatchFramingException("Missing AAC frame configuration");
            int allowedTrailingUnits = (encoderPaddingFrames + framesPerUnit - 1) / framesPerUnit + 1;
            if (pendingLength != 0 || inputTimes.size() > allowedTrailingUnits) {
                throw new BatchFramingException("Batched audio left unexplained input timestamps");
            }
        }

        private long takeTime(long fallbackTimeUs) {
            Long inputTimeUs = inputTimes.poll();
            if (inputTimeUs == null) throw new BatchFramingException("Decoded PCM has no input timestamp");
            return inputTimeUs;
        }
    }

    @RequiresApi(35)
    private static final class BatchedDecodeState extends MediaCodec.Callback {
        private final AudioPacketSource packetSource;
        private final AnalysisTypes.AnalysisWindow analysisWindow;
        private final long startUs;
        private final long endUs;
        private final double analysisDuration;
        private final AudioFeatureExtractor accumulator;
        private final NanoProfiler profiler;
        private final AnalysisTypes.ProgressListener progress;
        private final BooleanSupplier cancelled;
        private final CountDownLatch completion = new CountDownLatch(1);
        private final AtomicReference<Throwable> failure = new AtomicReference<>();
        private final AtomicBoolean terminal = new AtomicBoolean();
        private final DecodedAccessUnitAssembler pcmAssembler =
                new DecodedAccessUnitAssembler();
        private final AacLcFrameLayout framing;
        private short[] pcmScratch = new short[0];
        private int sampleRate;
        private int channels;
        private int encoding = AudioFormat.ENCODING_PCM_16BIT;
        private boolean inputEnded;
        private long lastReportedSecond = -1;
        private long decodedPcmFrames;
        private long inputAccessUnits;
        private long inputBatches;
        private long outputAccessUnits;
        private long outputBatches;
        private long callbackCpuNanos;

        BatchedDecodeState(
                AudioPacketSource packetSource,
                AnalysisTypes.AnalysisWindow analysisWindow,
                long startUs,
                long endUs,
                double analysisDuration,
                int sampleRate,
                int channels,
                AudioFeatureExtractor accumulator,
                NanoProfiler profiler,
                AnalysisTypes.ProgressListener progress,
                BooleanSupplier cancelled,
                AacLcFrameLayout framing
        ) {
            this.packetSource = packetSource;
            this.analysisWindow = analysisWindow;
            this.startUs = startUs;
            this.endUs = endUs;
            this.analysisDuration = analysisDuration;
            this.sampleRate = sampleRate;
            this.channels = channels;
            this.accumulator = accumulator;
            this.profiler = profiler;
            this.progress = progress;
            this.cancelled = cancelled;
            this.framing = framing;
            pcmAssembler.setFramesPerUnit(framing.framesPerUnit());
        }

        @Override
        public void onInputBufferAvailable(MediaCodec codec, int index) {
            long callbackCpuStarted = Debug.threadCpuTimeNanos();
            try {
                if (terminal.get()) return;
                if (cancelled.getAsBoolean()) {
                    fail(new IOException("Analysis cancelled"));
                    return;
                }
                if (inputEnded) return;
                ByteBuffer input = codec.getInputBuffer(index);
                if (input == null) throw new IOException("Audio decoder returned no input buffer");
                input.clear();
                ArrayDeque<MediaCodec.BufferInfo> infos = new ArrayDeque<>();
                int offset = 0;
                boolean reachedEnd = false;
                while (infos.size() < MAX_BATCH_ACCESS_UNITS) {
                    long sampleTime = packetSource.sampleTimeUs();
                    if (sampleTime == -1 || sampleTime >= endUs) {
                        reachedEnd = true;
                        break;
                    }
                    long declaredSize = packetSource.sampleSize();
                    if (declaredSize > input.capacity() - offset) {
                        if (infos.isEmpty()) {
                            throw new IOException(String.format(
                                    java.util.Locale.US,
                                    "Audio access unit %,d bytes exceeds codec input capacity %,d",
                                    declaredSize, input.capacity()
                            ));
                        }
                        break;
                    }
                    if (declaredSize < 0 && !infos.isEmpty()) break;
                    long operationStarted = System.nanoTime();
                    int sampleSize = packetSource.readSampleData(input, offset);
                    profiler.add("demux_read", System.nanoTime() - operationStarted);
                    if (sampleSize < 0) {
                        reachedEnd = true;
                        break;
                    }
                    MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
                    info.set(
                            offset,
                            sampleSize,
                            sampleTime,
                            codecInputFlags(packetSource.sampleFlags())
                    );
                    infos.add(info);
                    offset += sampleSize;
                    operationStarted = System.nanoTime();
                    packetSource.advance();
                    profiler.add("demux_advance", System.nanoTime() - operationStarted);
                }
                if (infos.isEmpty()) {
                    if (!reachedEnd) {
                        throw new IOException("Could not fill an audio codec input batch");
                    }
                    long operationStarted = System.nanoTime();
                    codec.queueInputBuffer(
                            index, 0, 0, endUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                    );
                    profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                    inputEnded = true;
                    return;
                }
                long operationStarted = System.nanoTime();
                long[] batchTimes = new long[infos.size()];
                int timestampIndex = 0;
                for (MediaCodec.BufferInfo info : infos) {
                    batchTimes[timestampIndex++] = info.presentationTimeUs;
                }
                codec.queueInputBuffers(index, infos);
                profiler.add("codec_input_queue", System.nanoTime() - operationStarted);
                pcmAssembler.addInputTimes(batchTimes);
                inputAccessUnits += infos.size();
                inputBatches++;
            } catch (Throwable error) {
                fail(error);
            } finally {
                callbackCpuNanos += Debug.threadCpuTimeNanos() - callbackCpuStarted;
            }
        }

        @Override
        public void onOutputBufferAvailable(
                MediaCodec codec,
                int index,
                MediaCodec.BufferInfo info
        ) {
            ArrayDeque<MediaCodec.BufferInfo> infos = new ArrayDeque<>();
            infos.add(info);
            handleOutputBuffers(codec, index, infos);
        }

        @Override
        public void onOutputBuffersAvailable(
                MediaCodec codec,
                int index,
                ArrayDeque<MediaCodec.BufferInfo> infos
        ) {
            handleOutputBuffers(codec, index, infos);
        }

        private void handleOutputBuffers(
                MediaCodec codec,
                int index,
                ArrayDeque<MediaCodec.BufferInfo> infos
        ) {
            long callbackCpuStarted = Debug.threadCpuTimeNanos();
            boolean outputEnded = false;
            try {
                if (terminal.get()) return;
                ByteBuffer buffer = codec.getOutputBuffer(index);
                boolean containsPcm = false;
                for (MediaCodec.BufferInfo info : infos) {
                    outputEnded |= (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    if (info.size <= 0 || info.presentationTimeUs >= endUs) continue;
                    if (buffer == null) {
                        throw new IOException("Audio decoder returned no output buffer");
                    }
                    containsPcm = true;
                    long operationStarted = System.nanoTime();
                    if (encoding == AudioFormat.ENCODING_PCM_16BIT) {
                        int neededShorts = info.size / 2;
                        if (pcmScratch.length < neededShorts) {
                            pcmScratch = new short[neededShorts];
                        }
                    }
                    float[] mono = pcmToMono(buffer, info.offset, info.size, channels, encoding, pcmScratch);
                    profiler.add("pcm_copy_and_downmix", System.nanoTime() - operationStarted);
                    operationStarted = System.nanoTime();
                    pcmAssembler.accept(
                            mono,
                            info.presentationTimeUs,
                            sampleRate,
                            this::pushOutputAccessUnit
                    );
                    profiler.add("accumulator_push", System.nanoTime() - operationStarted);
                    reportProgress(info.presentationTimeUs);
                }
                if (containsPcm) outputBatches++;
                if (outputEnded) {
                    long operationStarted = System.nanoTime();
                    pcmAssembler.flush(this::pushOutputAccessUnit);
                    profiler.add("accumulator_push", System.nanoTime() - operationStarted);
                }
            } catch (Throwable error) {
                fail(error);
            } finally {
                try {
                    long operationStarted = System.nanoTime();
                    codec.releaseOutputBuffer(index, false);
                    profiler.add("codec_output_release", System.nanoTime() - operationStarted);
                } catch (Throwable error) {
                    fail(error);
                }
                callbackCpuNanos += Debug.threadCpuTimeNanos() - callbackCpuStarted;
            }
            if (outputEnded) complete();
        }

        private void pushOutputAccessUnit(float[] mono, long presentationTimeUs) {
            int framesToKeep = outputFramesToKeep(
                    mono.length, presentationTimeUs, endUs, sampleRate
            );
            if (framesToKeep != mono.length) {
                mono = java.util.Arrays.copyOf(mono, framesToKeep);
            }
            if (mono.length > 0) {
                accumulator.push(
                        mono,
                        presentationTimeUs / 1_000_000.0 - analysisWindow.start(),
                        sampleRate
                );
            }
            decodedPcmFrames += mono.length;
            outputAccessUnits++;
        }

        private void reportProgress(long presentationTimeUs) {
            long second = Math.max(0, (presentationTimeUs - startUs) / 1_000_000);
            if (second == lastReportedSecond) return;
            lastReportedSecond = second;
            progress.onProgress(
                    "audio",
                    Math.min(0.80, 0.80 * second / analysisDuration),
                    String.format(
                            java.util.Locale.US,
                            "Decoding batched PCM + resampling + per-frame FFT · %d / %.0f s",
                            second,
                            analysisDuration
                    )
            );
        }

        @Override
        public void onOutputFormatChanged(MediaCodec codec, MediaFormat format) {
            long callbackCpuStarted = Debug.threadCpuTimeNanos();
            try {
                sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE);
                channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
                if (sampleRate != framing.sampleRate() || channels != framing.channels()) {
                    throw new BatchFramingException("Decoded audio format differs from AAC framing");
                }
                pcmAssembler.setGaplessTrimming(
                        format.containsKey(MediaFormat.KEY_ENCODER_DELAY)
                                ? format.getInteger(MediaFormat.KEY_ENCODER_DELAY)
                                : 0,
                        format.containsKey(MediaFormat.KEY_ENCODER_PADDING)
                                ? format.getInteger(MediaFormat.KEY_ENCODER_PADDING)
                                : 0
                );
                if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                    encoding = format.getInteger(MediaFormat.KEY_PCM_ENCODING);
                }
            } catch (Throwable error) {
                fail(error);
            } finally {
                callbackCpuNanos += Debug.threadCpuTimeNanos() - callbackCpuStarted;
            }
        }

        @Override
        public void onError(MediaCodec codec, MediaCodec.CodecException error) {
            fail(error);
        }

        private void complete() {
            if (terminal.compareAndSet(false, true)) completion.countDown();
        }

        private void fail(Throwable error) {
            failure.compareAndSet(null, error);
            if (terminal.compareAndSet(false, true)) completion.countDown();
        }

        void awaitCompletion() throws IOException {
            try {
                while (!completion.await(25, TimeUnit.MILLISECONDS)) {
                    if (cancelled.getAsBoolean()) fail(new IOException("Analysis cancelled"));
                }
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while decoding audio", error);
            }
            Throwable error = failure.get();
            if (error == null) return;
            if (error instanceof IOException ioError) throw ioError;
            if (error instanceof RuntimeException runtimeError) throw runtimeError;
            throw new IOException("Batched audio decode failed", error);
        }
    }

    static int outputFramesToKeep(
            int decodedFrames,
            long presentationTimeUs,
            long endUs,
            int sampleRate
    ) {
        long remainingUs = endUs - presentationTimeUs;
        return (int) Math.min(
                decodedFrames,
                Math.max(0, (remainingUs * sampleRate + 999_999) / 1_000_000)
        );
    }

    static String featureSha256(float[] features) {
        MessageDigest digest = newSha256();
        updateFloatDigest(digest, features);
        return hexDigest(digest);
    }

    private static MessageDigest newSha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 is unavailable", impossible);
        }
    }

    private static void updateFloatDigest(MessageDigest digest, float[] values) {
        ByteBuffer words = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.BIG_ENDIAN);
        for (float value : values) {
            words.putInt(Float.floatToIntBits(value));
        }
        digest.update(words.array());
    }

    private static String hexDigest(MessageDigest digest) {
        StringBuilder result = new StringBuilder(64);
        for (byte value : digest.digest()) result.append(String.format("%02x", value));
        return result.toString();
    }

    /** MediaExtractor flags are not the same bit field as MediaCodec flags. */
    private static int codecInputFlags(int extractorFlags) {
        return (extractorFlags & MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME) != 0
                ? MediaCodec.BUFFER_FLAG_PARTIAL_FRAME
                : 0;
    }

    static float[] pcmToMono(ByteBuffer source, int offset, int size, int channels, int encoding)
            throws IOException {
        return pcmToMono(source, offset, size, channels, encoding, null);
    }

    static float[] pcmToMono(
            ByteBuffer source, int offset, int size, int channels, int encoding, short[] scratch
    ) throws IOException {
        ByteBuffer buffer = source.duplicate().order(ByteOrder.nativeOrder());
        buffer.position(offset);
        buffer.limit(offset + size);
        if (encoding == AudioFormat.ENCODING_PCM_16BIT) {
            int frames = size / 2 / channels;
            float[] mono = new float[frames];
            if (frames == 0) return mono;
            int totalSamples = frames * channels;
            short[] pcm = scratch != null && scratch.length >= totalSamples
                    ? scratch
                    : new short[totalSamples];
            buffer.asShortBuffer().get(pcm, 0, totalSamples);
            if (channels == 2) {
                for (int frame = 0, i = 0; frame < frames; frame++, i += 2) {
                    double total = pcm[i] / 32768f;
                    total += pcm[i + 1] / 32768f;
                    mono[frame] = (float) (total / 2);
                }
            } else if (channels == 1) {
                for (int frame = 0; frame < frames; frame++) {
                    mono[frame] = pcm[frame] / 32768f;
                }
            } else {
                for (int frame = 0, i = 0; frame < frames; frame++) {
                    double total = 0;
                    for (int channel = 0; channel < channels; channel++) {
                        total += pcm[i++] / 32768f;
                    }
                    mono[frame] = (float) (total / channels);
                }
            }
            return mono;
        }
        if (encoding != AudioFormat.ENCODING_PCM_FLOAT) {
            throw new IOException("Unsupported decoded PCM encoding: " + encoding);
        }
        int frames = size / 4 / channels;
        float[] mono = new float[frames];
        for (int frame = 0; frame < frames; frame++) {
            double total = 0;
            for (int channel = 0; channel < channels; channel++) {
                total += buffer.getFloat();
            }
            mono[frame] = (float) (total / channels);
        }
        return mono;
    }
}
