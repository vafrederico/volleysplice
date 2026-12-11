package com.volleycut.nativeanalysis;

import android.net.Uri;

import java.util.LinkedHashSet;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

public final class AnalysisTypes {
    public static final double MIN_ANALYSIS_WINDOW_SECONDS = 1.0;

    public record AnalysisWindow(double start, double end) {
        static AnalysisWindow full(double duration) {
            return new AnalysisWindow(0, Math.max(0, duration));
        }

        static AnalysisWindow normalize(AnalysisWindow requested, double duration) {
            double safeDuration = Double.isFinite(duration) ? Math.max(0, duration) : 0;
            if (requested == null || !Double.isFinite(requested.start())
                    || !Double.isFinite(requested.end())) {
                return full(safeDuration);
            }
            double start = Math.max(0, Math.min(safeDuration, requested.start()));
            double end = Math.max(start, Math.min(safeDuration, requested.end()));
            return new AnalysisWindow(start, end);
        }

        boolean isFull(double duration) {
            AnalysisWindow normalized = normalize(this, duration);
            return normalized.start() <= 1e-9
                    && Math.abs(normalized.end() - duration) <= 1e-9;
        }
    }

    public record Roi(double x, double y, double width, double height, String label) {
        static Roi fullFrame() {
            return new Roi(0, 0, 1, 1, "Full frame");
        }
    }

    public record VideoDecoderOptions(int operatingRate, int priority) {
        static VideoDecoderOptions defaults() {
            return new VideoDecoderOptions(240, 1);
        }
    }

    public enum AudioDecoderMode {
        AUTO("auto"),
        SINGLE_ACCESS_UNIT("single"),
        BATCHED_ACCESS_UNITS("batched");

        private final String wireName;

        AudioDecoderMode(String wireName) {
            this.wireName = wireName;
        }

        static AudioDecoderMode fromWireName(String value) {
            if (value == null || value.isBlank() || value.equalsIgnoreCase("single")) {
                return SINGLE_ACCESS_UNIT;
            }
            if (value.equalsIgnoreCase("auto")) return AUTO;
            if (value.equalsIgnoreCase("batched")) return BATCHED_ACCESS_UNITS;
            throw new IllegalArgumentException("Invalid audio decoder mode: " + value);
        }

        String wireName() {
            return wireName;
        }
    }

    public record AnalysisStages(
            boolean videoFeatures,
            boolean audioFeatures,
            boolean inference
    ) {
        static AnalysisStages all() {
            return new AnalysisStages(true, true, true);
        }

        static AnalysisStages fromWireName(String value) {
            if (value == null || value.isBlank() || value.equalsIgnoreCase("all")) return all();
            Set<String> stages = new LinkedHashSet<>();
            for (String part : value.toLowerCase(Locale.US).split(",")) {
                String stage = part.trim();
                if (!stage.isEmpty()) stages.add(stage);
            }
            if (stages.isEmpty() || stages.stream().anyMatch(
                    stage -> !Set.of("video", "audio", "inference").contains(stage)
            )) {
                throw new IllegalArgumentException("Invalid analysis stages: " + value);
            }
            return new AnalysisStages(
                    stages.contains("video"),
                    stages.contains("audio"),
                    stages.contains("inference")
            );
        }

        String wireName() {
            if (equals(all())) return "video,audio,inference";
            List<String> stages = new java.util.ArrayList<>();
            if (videoFeatures) stages.add("video");
            if (audioFeatures) stages.add("audio");
            if (inference) stages.add("inference");
            return String.join(",", stages);
        }
    }

    public record Interval(double start, double end, float confidence, String agreement) {
        public Interval(double start, double end, float confidence) {
            this(start, end, confidence, null);
        }
    }

    public record Serve(double time, float confidence) {}

    public record ProductionComponents(
            List<Interval> allLabelsV2,
            List<Interval> previousProduction
    ) {
        public static ProductionComponents empty() {
            return new ProductionComponents(List.of(), List.of());
        }
    }

    public record ProductionServeOutput(
            String modelId,
            double[] times,
            float[] probabilities,
            List<Serve> detections
    ) {
        public static ProductionServeOutput empty(String modelId) {
            return new ProductionServeOutput(modelId, new double[0], new float[0], List.of());
        }

        @Override public boolean equals(Object value) {
            if (this == value) return true;
            if (!(value instanceof ProductionServeOutput other)) return false;
            return modelId.equals(other.modelId)
                    && Arrays.equals(times, other.times)
                    && Arrays.equals(probabilities, other.probabilities)
                    && detections.equals(other.detections);
        }

        @Override public int hashCode() {
            int result = modelId.hashCode();
            result = 31 * result + Arrays.hashCode(times);
            result = 31 * result + Arrays.hashCode(probabilities);
            return 31 * result + detections.hashCode();
        }
    }

    public record ProductionServeOutputs(
            ProductionServeOutput allLabelsV2,
            ProductionServeOutput previousProduction
    ) {
        public static ProductionServeOutputs empty() {
            return new ProductionServeOutputs(
                    ProductionServeOutput.empty(FeatureSchema.ALL_LABELS_V2_MODEL_ID),
                    ProductionServeOutput.empty(FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID)
            );
        }
    }

    public record ProductionStateOutput(
            String modelId,
            double[] times,
            float[] rallyProbabilities,
            float[] deadStateProbabilities
    ) {
        public static ProductionStateOutput empty(String modelId) {
            return new ProductionStateOutput(
                    modelId, new double[0], new float[0], new float[0]
            );
        }

        @Override public boolean equals(Object value) {
            if (this == value) return true;
            if (!(value instanceof ProductionStateOutput other)) return false;
            return modelId.equals(other.modelId)
                    && Arrays.equals(times, other.times)
                    && Arrays.equals(rallyProbabilities, other.rallyProbabilities)
                    && Arrays.equals(deadStateProbabilities, other.deadStateProbabilities);
        }

        @Override public int hashCode() {
            int result = modelId.hashCode();
            result = 31 * result + Arrays.hashCode(times);
            result = 31 * result + Arrays.hashCode(rallyProbabilities);
            return 31 * result + Arrays.hashCode(deadStateProbabilities);
        }
    }

    public record ProductionStateOutputs(
            ProductionStateOutput allLabelsV2,
            ProductionStateOutput previousProduction
    ) {
        public static ProductionStateOutputs empty() {
            return new ProductionStateOutputs(
                    ProductionStateOutput.empty(FeatureSchema.ALL_LABELS_V2_MODEL_ID),
                    ProductionStateOutput.empty(FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID)
            );
        }
    }

    public record SuppressionSuggestion(
            String logicalId,
            String fragmentId,
            long startMs,
            long endMs,
            float score,
            List<String> sourceProductionIds,
            List<String> eligiblePolicyIds
    ) {}

    public record SuppressionAnalysis(
            String modelId,
            String artifactSha256,
            String weightsSha256,
            String decoderVersion,
            float[] probabilities,
            List<Interval> decodedIntervals,
            List<SuppressionSuggestion> suggestions
    ) {}

    public record MediaInfo(
            double durationSeconds,
            int width,
            int height,
            int rotation,
            String videoMime,
            String audioMime
    ) {}

    public record VideoFeatures(
            float[] values,
            double[] analysisTimes,
            double analyzedDurationSeconds,
            boolean sourceFrameLimitReached,
            String decoderName,
            boolean hardwareDecoder,
            int decodedSourceFrames,
            int decodeOnlySourceFrames,
            int decoderOutputFrames,
            double threadCpuMilliseconds,
            double meanSampleTimestampErrorMilliseconds,
            double maxSampleTimestampErrorMilliseconds,
            Map<String, Double> profileMilliseconds,
            long[] sortedPresentationUs
    ) {
        public VideoFeatures(
                float[] values,
                double[] analysisTimes,
                double analyzedDurationSeconds,
                boolean sourceFrameLimitReached,
                String decoderName,
                boolean hardwareDecoder,
                int decodedSourceFrames,
                int decodeOnlySourceFrames,
                int decoderOutputFrames,
                double threadCpuMilliseconds,
                double meanSampleTimestampErrorMilliseconds,
                double maxSampleTimestampErrorMilliseconds,
                Map<String, Double> profileMilliseconds
        ) {
            this(
                    values,
                    analysisTimes,
                    analyzedDurationSeconds,
                    sourceFrameLimitReached,
                    decoderName,
                    hardwareDecoder,
                    decodedSourceFrames,
                    decodeOnlySourceFrames,
                    decoderOutputFrames,
                    threadCpuMilliseconds,
                    meanSampleTimestampErrorMilliseconds,
                    maxSampleTimestampErrorMilliseconds,
                    profileMilliseconds,
                    null
            );
        }
    }

    public record PerformanceStats(
            int generatedFrames,
            int totalFrames,
            int decodedSourceFrames,
            double generatedVideoSeconds,
            double elapsedSeconds,
            double framesPerSecond,
            double realtimeRatio,
            double etaSeconds,
            long usedHeapBytes,
            long maxHeapBytes
    ) {}

    public record AnalysisResult(
            Uri source,
            String displayName,
            MediaInfo media,
            Roi roi,
            double analyzedDurationSeconds,
            int sourceFrameLimit,
            boolean sourceFrameLimitReached,
            int sampleRows,
            int decodedSourceFrames,
            int decodeOnlySourceFrames,
            int decoderOutputFrames,
            long decodedAudioFrames,
            long resampledAudioSamples,
            int audioFeatureFrames,
            String videoDecoder,
            boolean hardwareVideoDecoder,
            int codecOperatingRate,
            int codecPriority,
            String audioDecoder,
            int audioCodecOperatingRate,
            int audioCodecPriority,
            boolean audioMultipleFramesSupported,
            String audioDecoderMode,
            long audioInputAccessUnits,
            long audioInputBatches,
            long audioOutputAccessUnits,
            long audioOutputBatches,
            String audioFeatureSha256,
            List<Interval> ranges,
            ProductionComponents productionComponents,
            ProductionServeOutputs productionServeOutputs,
            ProductionStateOutputs productionStateOutputs,
            ServingSideOutput servingSide,
            String servingSideError,
            SideSwitchOutput sideSwitch,
            String sideSwitchError,
            SuppressionAnalysis suppression,
            Map<String, Long> stageMilliseconds,
            Map<String, Double> profileMilliseconds,
            double threadCpuMilliseconds,
            int thermalStatusStart,
            int thermalStatusEnd,
            long gcCountDelta,
            double gcMillisecondsDelta,
            long javaHeapUsedBytes,
            long nativeHeapAllocatedBytes,
            long pssKilobytes,
            int availableProcessors,
            long totalMilliseconds,
            NativeFeatureCache.CacheStats featureCache
    ) {}

    public interface ProgressListener {
        void onProgress(String stage, double fraction, String detail);

        default void onPerformance(PerformanceStats stats) {}
    }

    private AnalysisTypes() {}
}
