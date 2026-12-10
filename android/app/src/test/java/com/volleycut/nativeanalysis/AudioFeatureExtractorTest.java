package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

public final class AudioFeatureExtractorTest {
    @Test
    public void rollingNoiseFloorPreservesIntegerQuantilesDuringStartup() {
        float[] values = new float[210];
        for (int i = 0; i < values.length; i++) values[i] = i + 1;
        float[] floors = AudioFeatureExtractor.rollingPercentile(values, 200, 0.2);
        for (int i = 0; i < values.length; i++) {
            double expected = Math.max(0, i - 199) + 1 + .2 * (Math.min(i + 1, 200) - 1);
            assertEquals(expected, floors[i], 1e-5);
        }
    }

    @Test
    public void rollingPercentileMatchesReferenceImplementationBitForBit() {
        Random random = new Random(42L);
        float[] heavyTies = new float[600];
        for (int i = 0; i < heavyTies.length; i++) {
            int bucket = random.nextInt(12);
            heavyTies[i] = bucket == 0 ? 0.0f : bucket == 1 ? -0.0f : (bucket - 5) * 0.25f;
        }
        float[] continuous = new float[450];
        for (int i = 0; i < continuous.length; i++) {
            continuous[i] = (random.nextFloat() - 0.3f) * 100f;
        }
        float[] descending = new float[250];
        for (int i = 0; i < descending.length; i++) descending[i] = 250 - i;
        float[] constant = new float[120];
        java.util.Arrays.fill(constant, 3.5f);

        float[][] datasets = {new float[0], {7f}, heavyTies, continuous, descending, constant};
        int[] windows = {1, 2, 7, 50, 200};
        double[] percentiles = {0.0, 0.2, 0.5, 0.85, 1.0};

        for (float[] data : datasets) {
            for (int window : windows) {
                for (double percentile : percentiles) {
                    float[] expected = referenceRollingPercentile(data, window, percentile);
                    float[] actual = AudioFeatureExtractor.rollingPercentile(data, window, percentile);
                    assertEquals(expected.length, actual.length);
                    for (int i = 0; i < expected.length; i++) {
                        assertEquals(
                                Float.floatToRawIntBits(expected[i]),
                                Float.floatToRawIntBits(actual[i])
                        );
                    }
                }
            }
        }
    }

    @Test
    public void resamplesChunked48KhzPcmWithoutCrossingTheSourceBuffer() {
        AudioFeatureExtractor extractor = new AudioFeatureExtractor();
        int sampleRate = 48_000;
        int sourceFrames = sampleRate;
        int offset = 0;
        while (offset < sourceFrames) {
            int length = Math.min(1_024, sourceFrames - offset);
            float[] chunk = new float[length];
            for (int index = 0; index < length; index++) {
                chunk[index] = (float) Math.sin(2 * Math.PI * 440 * (offset + index) / sampleRate);
            }
            extractor.push(chunk, offset / (double) sampleRate, sampleRate);
            offset += length;
        }

        double[] analysisTimes = {0, 0.25, 0.5, 0.75};
        float[] features = extractor.finishAndPool(analysisTimes);
        assertEquals(analysisTimes.length * FeatureSchema.AUDIO.size(), features.length);
        assertTrue(extractor.resampledOutputSamples() >= 15_999);
        for (int row = 0; row < analysisTimes.length; row++) {
            assertEquals(1, features[row * FeatureSchema.AUDIO.size()], 0);
        }
    }

    @Test
    public void slidingSourceBufferHandlesPrimingGapsOverlapsAndReusedFftCleanly() {
        AudioFeatureExtractor optimized = new AudioFeatureExtractor();
        ReferenceAudioFeatureExtractor reference = new ReferenceAudioFeatureExtractor();
        int sampleRate = 44_100;
        int totalFrames = sampleRate * 3;
        float[] waveform = new float[totalFrames];
        for (int i = 0; i < totalFrames; i++) {
            double t = i / (double) sampleRate;
            float burst = (t > 1.0 && t < 1.2) ? 0.6f : 0.1f;
            waveform[i] = burst * (float) (
                    Math.sin(2 * Math.PI * 300 * t)
                            + 0.5 * Math.sin(2 * Math.PI * 1600 * t)
                            + 0.25 * Math.sin(2 * Math.PI * 4800 * t)
            );
        }

        // Push a priming negative-timestamp chunk, regular chunks, an overlap, and a gap.
        float[] priming = new float[]{0.5f, -0.5f, 0.25f};
        optimized.push(priming, -3.0 / sampleRate, sampleRate);
        reference.push(priming, -3.0 / sampleRate, sampleRate);
        int pos = 0;
        while (pos < sampleRate) {
            int len = Math.min(973, sampleRate - pos);
            float[] chunk = java.util.Arrays.copyOfRange(waveform, pos, pos + len);
            double ts = pos / (double) sampleRate;
            optimized.push(chunk, ts, sampleRate);
            reference.push(chunk, ts, sampleRate);
            pos += len;
        }
        // Push overlapping tail of second 1 -> should be trimmed cleanly
        float[] overlap = java.util.Arrays.copyOfRange(waveform, sampleRate - 200, sampleRate);
        double overlapTs = (sampleRate - 200) / (double) sampleRate;
        optimized.push(overlap, overlapTs, sampleRate);
        reference.push(overlap, overlapTs, sampleRate);
        assertEquals(200, optimized.overlapTrimmedSamples());
        // Leave a 0.5s silence gap (sampleRate / 2 samples) then push remaining
        int afterGap = sampleRate + sampleRate / 2;
        while (afterGap < totalFrames) {
            int len = Math.min(2048, totalFrames - afterGap);
            float[] chunk = java.util.Arrays.copyOfRange(waveform, afterGap, afterGap + len);
            double ts = afterGap / (double) sampleRate;
            optimized.push(chunk, ts, sampleRate);
            reference.push(chunk, ts, sampleRate);
            afterGap += len;
        }

        double[] analysisTimes = {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75};
        float[] actual = optimized.finishAndPool(analysisTimes);
        float[] expected = reference.finishAndPool(analysisTimes);

        assertEquals(reference.resampledOutputSamples, optimized.resampledOutputSamples());
        assertEquals(reference.rms.size(), optimized.audioFeatureFrameCount());
        assertEquals(NativeAudioDecoder.featureSha256(expected), NativeAudioDecoder.featureSha256(actual));
        assertArrayEquals(expected, actual, 0f);
    }

    @Test
    public void radix2FftReusedBuffersMatchFreshInstancesAcrossRepeatedCalls() {
        Radix2Fft reused = new Radix2Fft(1024);
        Random random = new Random(12345L);
        float[] reusableOut = new float[513];
        for (int trial = 0; trial < 8; trial++) {
            float[] input = new float[1024];
            if (trial == 0) {
                input[0] = 1f;
            } else if (trial == 1) {
                // all zeros
            } else {
                for (int i = 0; i < 800; i++) {
                    input[i] = (random.nextFloat() * 2f - 1f);
                }
            }
            float[] expected = new Radix2Fft(1024).magnitudes(input);
            float[] actual = reused.magnitudes(input);
            reused.magnitudes(input, reusableOut);
            assertArrayEquals(expected, actual, 0f);
            assertArrayEquals(expected, reusableOut, 0f);
        }
    }

    @Test
    public void reportsPostDecodeAudioFeatureStepsInOrder() {
        AudioFeatureExtractor extractor = new AudioFeatureExtractor();
        extractor.push(new float[48_000], 0, 48_000);
        List<String> steps = new ArrayList<>();

        extractor.finishAndPool(
                new double[] {0, 0.25, 0.5, 0.75},
                (fraction, detail) -> steps.add(String.format("%.3f %s", fraction, detail))
        );

        assertEquals(List.of(
                "0.820 Flushing resampler + final FFT frames",
                "0.880 Computing audio ranks + rolling noise floors",
                "0.950 Pooling audio features to 4 Hz video timestamps",
                "0.990 Audio DSP complete; preparing feature cache"
        ), steps);
    }

    @Test
    public void fullAudioPipelineMatchesOriginalHypotAndBoxedReferenceSha256() {
        int sampleRate = 48_000;
        int totalFrames = sampleRate * 5;
        float[] waveform = new float[totalFrames];
        Random random = new Random(777L);
        for (int i = 0; i < totalFrames; i++) {
            double t = i / (double) sampleRate;
            float env = (t > 1.2 && t < 1.35) || (t > 3.0 && t < 3.15) ? 0.75f : 0.08f;
            float tone = (float) (0.5 * Math.sin(2 * Math.PI * 220 * t)
                    + 0.35 * Math.sin(2 * Math.PI * 1150 * t)
                    + 0.25 * Math.sin(2 * Math.PI * 3400 * t)
                    + 0.1 * (random.nextFloat() * 2f - 1f));
            waveform[i] = Math.max(-1f, Math.min(1f, env * tone));
        }

        AudioFeatureExtractor optimized = new AudioFeatureExtractor();
        ReferenceAudioFeatureExtractor reference = new ReferenceAudioFeatureExtractor();
        int offset = 0;
        while (offset < totalFrames) {
            int len = Math.min(1024, totalFrames - offset);
            float[] chunk = java.util.Arrays.copyOfRange(waveform, offset, offset + len);
            double ts = offset / (double) sampleRate;
            optimized.push(chunk, ts, sampleRate);
            reference.push(chunk, ts, sampleRate);
            offset += len;
        }
        double[] analysisTimes = new double[20];
        for (int i = 0; i < analysisTimes.length; i++) analysisTimes[i] = i * 0.25;
        float[] actual = optimized.finishAndPool(analysisTimes);
        float[] expected = reference.finishAndPool(analysisTimes);

        assertEquals(reference.resampledOutputSamples, optimized.resampledOutputSamples());
        assertEquals(reference.rms.size(), optimized.audioFeatureFrameCount());
        assertEquals(NativeAudioDecoder.featureSha256(expected), NativeAudioDecoder.featureSha256(actual));
        assertArrayEquals(expected, actual, 0f);
    }

    private static float[] referenceRollingPercentile(float[] values, int window, double percentile) {
        float[] output = new float[values.length];
        ArrayList<Float> sorted = new ArrayList<>();
        for (int i = 0; i < values.length; i++) {
            int insertion = Collections.binarySearch(sorted, values[i]);
            if (insertion < 0) insertion = -insertion - 1;
            sorted.add(insertion, values[i]);
            if (i >= window) {
                int removal = Collections.binarySearch(sorted, values[i - window]);
                sorted.remove(removal);
            }
            double position = (sorted.size() - 1) * percentile;
            int lower = (int) Math.floor(position);
            int upper = (int) Math.ceil(position);
            double fraction = position - lower;
            output[i] = (float) (sorted.get(lower) * (1 - fraction) + sorted.get(upper) * fraction);
        }
        return output;
    }

    /** Unoptimized pre-refactor reference using boxed lists, Arrays.copyOf, and Math.hypot. */
    private static final class ReferenceAudioFeatureExtractor {
        private static final int TARGET_SAMPLE_RATE = 16_000;
        private static final int FRAME_SAMPLES = 800;
        private static final double FRAME_SECONDS = 0.05;
        private static final int FFT_SIZE = 1024;
        private static final int[][] BAND_BOUNDS = {
                {80, 250}, {250, 500}, {500, 1000},
                {1000, 2000}, {2000, 4000}, {4000, 7800}
        };
        private static final String[] BAND_LABELS = {
                "80_250", "250_500", "500_1000", "1000_2000", "2000_4000", "4000_7800"
        };
        private final double[] cos = new double[FFT_SIZE / 2];
        private final double[] sin = new double[FFT_SIZE / 2];
        private final float[] window = new float[FRAME_SAMPLES];
        private final int[][] bandIndexes = new int[BAND_BOUNDS.length][];
        final ArrayList<Float> rms = new ArrayList<>();
        private final ArrayList<Float> peak = new ArrayList<>();
        private final ArrayList<Float> spectralFlux = new ArrayList<>();
        private final List<ArrayList<Float>> bandPower = new ArrayList<>();
        private float[] previousSpectrum;
        private int sourceRate;
        private long nextSourceFrame;
        private float[] sourceBuffer = new float[0];
        private double sourcePosition;
        private final float[] outputFrame = new float[FRAME_SAMPLES];
        private int outputFrameLength;
        long resampledOutputSamples;

        ReferenceAudioFeatureExtractor() {
            for (int i = 0; i < FFT_SIZE / 2; i++) {
                cos[i] = Math.cos(2 * Math.PI * i / FFT_SIZE);
                sin[i] = Math.sin(2 * Math.PI * i / FFT_SIZE);
            }
            for (int i = 0; i < FRAME_SAMPLES; i++) {
                window[i] = (float) (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FRAME_SAMPLES - 1)));
            }
            for (int band = 0; band < BAND_BOUNDS.length; band++) {
                ArrayList<Integer> indexes = new ArrayList<>();
                for (int bin = 0; bin <= FFT_SIZE / 2; bin++) {
                    double frequency = bin * TARGET_SAMPLE_RATE / (double) FFT_SIZE;
                    if (frequency >= BAND_BOUNDS[band][0] && frequency < BAND_BOUNDS[band][1]) indexes.add(bin);
                }
                bandIndexes[band] = indexes.stream().mapToInt(Integer::intValue).toArray();
                bandPower.add(new ArrayList<>());
            }
        }

        void push(float[] mono, double timestampSeconds, int sampleRate) {
            sourceRate = sampleRate;
            long startFrame = Math.round(timestampSeconds * sampleRate);
            int primingFrames = (int) Math.min(mono.length, Math.max(0, -startFrame));
            int presentedFrames = mono.length - primingFrames;
            if (presentedFrames == 0) return;
            long presentedStart = startFrame + primingFrames;
            long gapFrames = Math.max(0, presentedStart - nextSourceFrame);
            int overlapFrames = (int) Math.min(presentedFrames, Math.max(0, nextSourceFrame - presentedStart));
            int trimFrames = primingFrames + overlapFrames;
            if (gapFrames > 0) appendSource(new float[(int) gapFrames]);
            if (trimFrames < mono.length) appendSource(java.util.Arrays.copyOfRange(mono, trimFrames, mono.length));
            nextSourceFrame = Math.max(nextSourceFrame, presentedStart + presentedFrames);
        }

        private void appendSource(float[] mono) {
            float[] combined = java.util.Arrays.copyOf(sourceBuffer, sourceBuffer.length + mono.length);
            System.arraycopy(mono, 0, combined, sourceBuffer.length, mono.length);
            sourceBuffer = combined;
            double step = sourceRate / (double) TARGET_SAMPLE_RATE;
            while (sourcePosition + 1 < sourceBuffer.length) {
                int lower = (int) Math.floor(sourcePosition);
                double fraction = sourcePosition - lower;
                double value = sourceBuffer[lower] * (1 - fraction) + sourceBuffer[lower + 1] * fraction;
                int quantized = (int) Math.round(value * 32768);
                pushOutput(Math.max(-32768, Math.min(32767, quantized)) / 32768f);
                sourcePosition += step;
            }
            int consumed = Math.min(sourceBuffer.length, (int) Math.floor(sourcePosition));
            if (consumed > 0) {
                sourceBuffer = java.util.Arrays.copyOfRange(sourceBuffer, consumed, sourceBuffer.length);
                sourcePosition -= consumed;
            }
        }

        private void pushOutput(float value) {
            resampledOutputSamples++;
            outputFrame[outputFrameLength++] = value;
            if (outputFrameLength == FRAME_SAMPLES) {
                processFrame(outputFrame);
                outputFrameLength = 0;
            }
        }

        private void processFrame(float[] frame) {
            double squareTotal = 0;
            float maximum = 0;
            float[] fftInput = new float[FFT_SIZE];
            for (int i = 0; i < FRAME_SAMPLES; i++) {
                float value = frame[i];
                squareTotal += value * value;
                maximum = Math.max(maximum, Math.abs(value));
                fftInput[i] = value * window[i];
            }
            rms.add((float) Math.sqrt(squareTotal / FRAME_SAMPLES));
            peak.add(maximum);
            float[] spectrum = fftMagnitudesHypot(fftInput);
            double spectrumTotal = 0;
            for (float value : spectrum) spectrumTotal += value;
            for (int band = 0; band < bandIndexes.length; band++) {
                double power = 0;
                for (int bin : bandIndexes[band]) power += spectrum[bin] * spectrum[bin];
                bandPower.get(band).add((float) power);
            }
            double divisor = Math.max(spectrumTotal, 1e-8);
            for (int bin = 0; bin < spectrum.length; bin++) spectrum[bin] /= divisor;
            double fluxSquares = 0;
            if (previousSpectrum != null) {
                for (int bin = 0; bin < spectrum.length; bin++) {
                    double difference = Math.max(spectrum[bin] - previousSpectrum[bin], 0);
                    fluxSquares += difference * difference;
                }
            }
            spectralFlux.add((float) Math.sqrt(fluxSquares));
            previousSpectrum = spectrum;
        }

        private float[] fftMagnitudesHypot(float[] input) {
            double[] real = new double[FFT_SIZE];
            double[] imaginary = new double[FFT_SIZE];
            int levels = 31 - Integer.numberOfLeadingZeros(FFT_SIZE);
            for (int i = 0; i < FFT_SIZE; i++) {
                real[Integer.reverse(i) >>> (32 - levels)] = input[i];
            }
            for (int block = 2; block <= FFT_SIZE; block <<= 1) {
                int half = block >>> 1;
                int tableStep = FFT_SIZE / block;
                for (int start = 0; start < FFT_SIZE; start += block) {
                    for (int j = 0; j < half; j++) {
                        int table = j * tableStep;
                        int even = start + j;
                        int odd = even + half;
                        double oddReal = real[odd] * cos[table] + imaginary[odd] * sin[table];
                        double oddImaginary = -real[odd] * sin[table] + imaginary[odd] * cos[table];
                        real[odd] = real[even] - oddReal;
                        imaginary[odd] = imaginary[even] - oddImaginary;
                        real[even] += oddReal;
                        imaginary[even] += oddImaginary;
                    }
                }
            }
            float[] magnitudes = new float[FFT_SIZE / 2 + 1];
            for (int i = 0; i < magnitudes.length; i++) {
                magnitudes[i] = (float) Math.hypot(real[i], imaginary[i]);
            }
            return magnitudes;
        }

        float[] finishAndPool(double[] analysisTimes) {
            if (sourceBuffer.length > 0) {
                while (sourcePosition < sourceBuffer.length) {
                    pushOutput(sourceBuffer[Math.min(sourceBuffer.length - 1, (int) Math.floor(sourcePosition))]);
                    sourcePosition += sourceRate / (double) TARGET_SAMPLE_RATE;
                }
            }
            if (outputFrameLength > 0) {
                java.util.Arrays.fill(outputFrame, outputFrameLength, FRAME_SAMPLES, 0);
                processFrame(outputFrame);
                outputFrameLength = 0;
            }
            float[] rmsValues = toArray(rms);
            float[] peakValues = toArray(peak);
            float[] fluxValuesRaw = toArray(spectralFlux);
            int count = rmsValues.length;
            float[] rmsNovelty = new float[count];
            for (int i = 1; i < count; i++) rmsNovelty[i] = Math.max(rmsValues[i] - rmsValues[i - 1], 0);
            float[] peakRank = FeatureMath.percentileRanks(peakValues, count, 1);
            float[] noveltyRank = FeatureMath.percentileRanks(rmsNovelty, count, 1);
            float[] fluxRank = FeatureMath.percentileRanks(fluxValuesRaw, count, 1);
            float[] onsetStrength = new float[count];
            float[] contactLike = new float[count];
            for (int i = 0; i < count; i++) {
                onsetStrength[i] = 0.45f * fluxRank[i] + 0.35f * noveltyRank[i] + 0.2f * peakRank[i];
                contactLike[i] = onsetStrength[i] * (float) Math.sqrt(peakRank[i]);
            }
            float strongThreshold = Math.max(0.72f, FeatureMath.quantile(contactLike, 0.85));
            float[] cadence = FeatureMath.rollingMean(contactLike, (int) Math.round(2 / FRAME_SECONDS), false);
            float[] futureCadence = FeatureMath.rollingMean(contactLike, (int) Math.round(1 / FRAME_SECONDS), true);
            float[] cadenceCollapse = new float[count];
            float[] elapsed = new float[count];
            java.util.Arrays.fill(elapsed, 10);
            Double lastTime = null;
            for (int i = 0; i < count; i++) {
                cadenceCollapse[i] = Math.max(cadence[i] - futureCadence[i], 0);
                double timestamp = (i + 0.5) * FRAME_SECONDS;
                if (contactLike[i] >= strongThreshold && peakRank[i] >= 0.6) {
                    lastTime = timestamp;
                    elapsed[i] = 0;
                } else if (lastTime != null) elapsed[i] = (float) Math.min(10, timestamp - lastTime);
            }
            int noiseWindow = (int) Math.round(10 / FRAME_SECONDS);
            float[] noiseFloor = referenceRollingPercentile(rmsValues, noiseWindow, 0.2);
            float[] snr = new float[count];
            float[] peakToRms = new float[count];
            for (int i = 0; i < count; i++) {
                snr[i] = (float) Math.log1p(Math.max(rmsValues[i] - noiseFloor[i], 0) / (noiseFloor[i] + 1e-4));
                peakToRms[i] = Math.min(30, Math.max(0, peakValues[i] / (rmsValues[i] + 1e-5f)));
            }
            java.util.Map<String, float[]> sources = new java.util.HashMap<>();
            sources.put("audio_rms", rmsValues);
            sources.put("audio_peak", peakValues);
            sources.put("audio_peak_to_rms", peakToRms);
            sources.put("audio_noise_floor", noiseFloor);
            sources.put("audio_snr", snr);
            sources.put("audio_spectral_flux", fluxValuesRaw);
            sources.put("audio_rms_novelty", rmsNovelty);
            sources.put("audio_onset_strength", onsetStrength);
            sources.put("audio_contact_like_transient", contactLike);
            sources.put("audio_onset_cadence", cadence);
            sources.put("audio_cadence_collapse", cadenceCollapse);
            sources.put("audio_seconds_since_transient", elapsed);
            float[] broadbandNumerator = new float[count];
            float[] broadbandDenominator = new float[count];
            float[] normalizedFluxSquares = new float[count];
            for (int band = 0; band < bandPower.size(); band++) {
                float[] power = toArray(bandPower.get(band));
                float[] floor = referenceRollingPercentile(power, noiseWindow, 0.2);
                float[] snrValues = new float[count];
                float[] bandFlux = new float[count];
                for (int i = 0; i < count; i++) {
                    float excess = Math.max(power[i] - floor[i], 0);
                    snrValues[i] = (float) Math.log1p(excess / (floor[i] + 1e-8));
                    bandFlux[i] = Math.max(snrValues[i] - snrValues[Math.max(0, i - 1)], 0);
                    broadbandNumerator[i] += excess;
                    broadbandDenominator[i] += floor[i];
                    normalizedFluxSquares[i] += bandFlux[i] * bandFlux[i];
                }
                sources.put("audio_band_" + BAND_LABELS[band] + "_snr", snrValues);
                sources.put("audio_band_" + BAND_LABELS[band] + "_snr_flux", bandFlux);
            }
            float[] broadband = new float[count];
            float[] normalizedFlux = new float[count];
            for (int i = 0; i < count; i++) {
                broadband[i] = (float) Math.log1p(broadbandNumerator[i] / (broadbandDenominator[i] + 1e-8));
                normalizedFlux[i] = (float) Math.sqrt(normalizedFluxSquares[i]);
            }
            sources.put("audio_noise_removed_broadband", broadband);
            sources.put("audio_noise_normalized_flux", normalizedFlux);
            double[] audioTimes = new double[rms.size()];
            for (int i = 0; i < audioTimes.length; i++) audioTimes[i] = (i + 0.5) * FRAME_SECONDS;
            double halfWidth = 0.5 / FeatureSchema.ANALYSIS_FPS;
            List<String> meanPooled = List.of(
                    "audio_rms", "audio_noise_floor", "audio_snr", "audio_onset_cadence",
                    "audio_cadence_collapse", "audio_seconds_since_transient"
            );
            float[] output = new float[analysisTimes.length * FeatureSchema.AUDIO.size()];
            for (int row = 0; row < analysisTimes.length; row++) {
                output[row * FeatureSchema.AUDIO.size()] = 1;
                int left = FeatureMath.lowerBound(audioTimes, analysisTimes[row] - halfWidth);
                int right = FeatureMath.upperBound(audioTimes, analysisTimes[row] + halfWidth);
                if (right <= left) {
                    int nearest = Math.min(audioTimes.length - 1,
                            Math.max(0, (int) Math.round(analysisTimes[row] / FRAME_SECONDS - 0.5)));
                    left = nearest;
                    right = nearest + 1;
                }
                for (int column = 1; column < FeatureSchema.AUDIO.size(); column++) {
                    String name = FeatureSchema.AUDIO.get(column);
                    float[] source = sources.get(name);
                    float pooled;
                    if (meanPooled.contains(name)) {
                        pooled = (float) FeatureMath.mean(source, left, right);
                    } else {
                        float max = -Float.MAX_VALUE;
                        for (int i = left; i < right; i++) max = Math.max(max, source[i]);
                        pooled = max;
                    }
                    output[row * FeatureSchema.AUDIO.size() + column] = pooled;
                }
            }
            return output;
        }

        private static float[] toArray(List<Float> values) {
            float[] output = new float[values.size()];
            for (int i = 0; i < values.size(); i++) output[i] = values.get(i);
            return output;
        }
    }
}
