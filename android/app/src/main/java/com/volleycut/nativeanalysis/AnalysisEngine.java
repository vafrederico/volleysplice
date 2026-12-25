package com.volleycut.nativeanalysis;

import android.content.Context;
import android.database.Cursor;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.Debug;
import android.os.PowerManager;
import android.provider.OpenableColumns;

import org.json.JSONException;

import java.io.IOException;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;

final class AnalysisEngine {
    private final Context context;
    interface RallyOverride {
        default SharedVideoFrameConsumer prepareSharedVideo(AnalysisTypes.MediaInfo media,
                AnalysisTypes.Roi roi, AnalysisTypes.AnalysisWindow window,
                int sourceFrameLimit, java.util.function.BooleanSupplier cancelled) throws IOException {
            return null;
        }
        List<AnalysisTypes.Interval> run(Uri uri, AnalysisTypes.Roi roi, double[] times,
                float[] contextual, double duration, Map<String, Double> profile) throws IOException;
        default List<AnalysisTypes.Interval> run(Uri uri, AnalysisTypes.Roi roi, double[] times,
                float[] contextual, double duration, Map<String, Double> profile,
                AnalysisTypes.ProgressListener progress) throws IOException {
            return run(uri, roi, times, contextual, duration, profile);
        }
    }
    private final RallyOverride rallyOverride;

    AnalysisEngine(Context context) {
        this(context, null);
    }

    AnalysisEngine(Context context, RallyOverride rallyOverride) {
        this.context = context.getApplicationContext();
        this.rallyOverride = rallyOverride;
    }

    AnalysisTypes.AnalysisResult analyze(
            Uri uri,
            int sourceFrameLimit,
            AnalysisTypes.VideoDecoderOptions decoderOptions,
            NativeFeatureCache.Mode cacheMode,
            AnalysisTypes.AnalysisWindow requestedWindow,
            AtomicBoolean cancelled,
            AnalysisTypes.ProgressListener progress,
            boolean includeServingSide,
            boolean includeSideSwitch
    ) throws IOException, JSONException {
        return analyze(
                uri, sourceFrameLimit, decoderOptions, cacheMode, requestedWindow,
                AnalysisTypes.AnalysisStages.all(), AnalysisTypes.AudioDecoderMode.AUTO,
                cancelled, progress, includeServingSide, includeSideSwitch
        );
    }

    AnalysisTypes.AnalysisResult analyze(
            Uri uri,
            int sourceFrameLimit,
            AnalysisTypes.VideoDecoderOptions decoderOptions,
            NativeFeatureCache.Mode cacheMode,
            AnalysisTypes.AnalysisWindow requestedWindow,
            AnalysisTypes.AnalysisStages stages,
            AnalysisTypes.AudioDecoderMode audioDecoderMode,
            AtomicBoolean cancelled,
            AnalysisTypes.ProgressListener progress
    ) throws IOException, JSONException {
        return analyze(
                uri, sourceFrameLimit, decoderOptions, cacheMode, requestedWindow,
                stages, audioDecoderMode, cancelled, progress, true, true
        );
    }

    AnalysisTypes.AnalysisResult analyze(
            Uri uri,
            int sourceFrameLimit,
            AnalysisTypes.VideoDecoderOptions decoderOptions,
            NativeFeatureCache.Mode cacheMode,
            AnalysisTypes.AnalysisWindow requestedWindow,
            AnalysisTypes.AnalysisStages stages,
            AnalysisTypes.AudioDecoderMode audioDecoderMode,
            AtomicBoolean cancelled,
            AnalysisTypes.ProgressListener progress,
            boolean includeServingSide,
            boolean includeSideSwitch
    ) throws IOException, JSONException {
        long totalStarted = System.nanoTime();
        long threadCpuStarted = Debug.threadCpuTimeNanos();
        long gcCountStart = runtimeStat("art.gc.gc-count");
        long gcTimeStart = runtimeStat("art.gc.gc-time");
        PowerManager power = context.getSystemService(PowerManager.class);
        int thermalStart = power == null ? -1 : power.getCurrentThermalStatus();
        LinkedHashMap<String, Long> timings = new LinkedHashMap<>();
        LinkedHashMap<String, Double> profile = new LinkedHashMap<>();

        long stage = System.nanoTime();
        progress.onProgress("opening", 0, "Opening the video and checking saved analysis");
        String displayName = displayName(uri);
        AnalysisTypes.MediaInfo media = probe(uri);
        AnalysisTypes.Roi roi = AnalysisTypes.Roi.fullFrame();
        AnalysisTypes.AnalysisWindow analysisWindow = AnalysisTypes.AnalysisWindow.normalize(
                requestedWindow, media.durationSeconds()
        );
        if (analysisWindow.end() - analysisWindow.start()
                < AnalysisTypes.MIN_ANALYSIS_WINDOW_SECONDS) {
            throw new IOException("The marked game must be at least one second long");
        }
        double[] requestedTimes = analysisTimes(
                media.durationSeconds(), analysisWindow.start(), analysisWindow.end()
        );
        NativeFeatureCache cache = NativeFeatureCache.open(
                context, uri, displayName, media, roi, sourceFrameLimit,
                requestedTimes.length, analysisWindow, cacheMode
        );
        timings.put("open", elapsedMs(stage));
        progress.onProgress("opening", 1, "Checking saved video features before scanning frames");

        stage = System.nanoTime();
        long cacheReadStarted = System.nanoTime();
        NativeFeatureCache.LoadedVisual cachedVisual = cache.loadVisual();
        if (!cache.timesMatch(cachedVisual, requestedTimes)) {
            cachedVisual = NativeFeatureCache.LoadedVisual.empty();
        }
        profile.put("cache/visual_read", elapsedMilliseconds(cacheReadStarted));
        AnalysisTypes.VideoFeatures video;
        NativeFeatureCache.VisualWriter visualWriter = cache.newVisualWriter(cachedVisual);
        double[] times;
        double analyzedDurationSeconds;
        NativeAudioDecoder.Result audio;
        PlayerVideo playerVideo = null;
        boolean usePlayerVideo = includeServingSide && stages.inference()
                && sourceFrameLimit == FeatureSchema.FULL_SOURCE_FRAME_LIMIT
                && (rallyOverride == null || rallyOverride instanceof NeuralRallyPipeline)
                && (includeSideSwitch ? PlayerSwitchInference.INSTANCE.supports(media, roi)
                                      : JointServingInference.INSTANCE.supports(media, roi));
        SpeculativeAudioTask speculativeAudio = null;
        try {
            if (!stages.videoFeatures()) {
                if (stages.inference()) {
                    if (!cachedVisual.complete() || cachedVisual.rows() <= 0) {
                        throw new IOException(
                                "Inference without video features requires a complete matching feature cache"
                        );
                    }
                    progress.onProgress("video", 1, String.format(
                            Locale.US, "Skipped video generation; loaded %,d cached rows", cachedVisual.rows()
                    ));
                    video = cachedVideoFeatures(cachedVisual);
                } else {
                    progress.onProgress("video", 1, "Video feature generation not selected");
                    video = emptyVideoFeatures(requestedTimes, analysisWindow.end());
                }
            } else if (cachedVisual.complete() && cachedVisual.rows() > 0) {
                progress.onProgress("video", 1, String.format(
                        Locale.US, "Loaded %,d cached visual feature rows", cachedVisual.rows()
                ));
                video = cachedVideoFeatures(cachedVisual);
            } else {
                boolean runAudioInParallel = stages.audioFeatures()
                        && sourceFrameLimit == FeatureSchema.FULL_SOURCE_FRAME_LIMIT
                        && !cachedVisual.complete()
                        && cache.loadAudio(requestedTimes.length) == null;
                if (runAudioInParallel) {
                    AnalysisTypes.AnalysisWindow speculativeWindow = new AnalysisTypes.AnalysisWindow(
                            analysisWindow.start(), analysisWindow.end()
                    );
                    speculativeAudio = new SpeculativeAudioTask(
                            (audioProgress, audioCancelled) -> new NativeAudioDecoder(context).decode(
                                    uri,
                                    speculativeWindow,
                                    requestedTimes,
                                    audioDecoderMode,
                                    audioProgress,
                                    audioCancelled
                            ),
                            progress,
                            cancelled::get
                    );
                }
                if (cachedVisual.rows() > 0) {
                    progress.onProgress("video", 0, String.format(
                            Locale.US, "Resuming after %,d cached visual feature rows",
                            cachedVisual.rows()
                    ));
                }
                progress.onProgress("video-preparing", 0,
                        "Preparing image analysis. Frame scanning starts after setup.");
                SharedVideoFrameConsumer encoder = rallyOverride != null && cachedVisual.rows() == 0
                        ? rallyOverride.prepareSharedVideo(media, roi, analysisWindow,
                                sourceFrameLimit, cancelled::get) : null;
                if (usePlayerVideo && cachedVisual.rows() == 0) {
                    playerVideo = new PlayerVideo(context, media.rotation(), analysisWindow, cancelled::get, encoder, includeSideSwitch);
                }
                try (SharedVideoFrameConsumer shared = playerVideo != null ? playerVideo : encoder) {
                    video = new NativeVideoDecoder(context).decode(
                            uri, media, roi, requestedTimes, sourceFrameLimit, decoderOptions,
                            cachedVisual, visualWriter, progress, cancelled::get, shared
                    );
                    visualWriter.finish(video);
                } catch (IOException | RuntimeException error) {
                    visualWriter.checkpoint();
                    throw error;
                }
            }
            profile.put("cache/visual_write", visualWriter.writeMilliseconds());
            times = video.analysisTimes();
            analyzedDurationSeconds = Math.min(
                    analysisWindow.end(), video.analyzedDurationSeconds()
            );
            timings.put("video_decode_and_features", stages.videoFeatures() ? elapsedMs(stage) : 0L);
            appendProfile(profile, "video/", video.profileMilliseconds());
            profile.put("video/thread_cpu", video.threadCpuMilliseconds());
            profile.put("video/mean_sample_timestamp_error", video.meanSampleTimestampErrorMilliseconds());
            profile.put("video/max_sample_timestamp_error", video.maxSampleTimestampErrorMilliseconds());

            stage = System.nanoTime();
            boolean speculativeMatches = speculativeAudio != null
                    && !cancelled.get()
                    && times.length == requestedTimes.length
                    && Math.abs(analyzedDurationSeconds - analysisWindow.end()) <= 1e-6
                    && Arrays.equals(times, requestedTimes);
            if (speculativeMatches) {
                profile.put("cache/audio_read", 0.0);
                SpeculativeAudioTask activeAudio = speculativeAudio;
                speculativeAudio = null;
                audio = activeAudio.awaitResult();
                long cacheWriteStarted = System.nanoTime();
                progress.onProgress("audio", 0.995, "Saving audio features to local cache");
                cache.storeAudio(audio.features(), times.length);
                profile.put("cache/audio_write", elapsedMilliseconds(cacheWriteStarted));
                progress.onProgress("audio", 1, "Audio feature generation complete");
                profile.put("audio/audio_pipeline_wall", activeAudio.wallMilliseconds());
            } else {
                if (speculativeAudio != null) {
                    speculativeAudio.cancelAndJoin();
                    speculativeAudio = null;
                }
                progress.onProgress("audio", 0, "Checking audio feature cache");
                cacheReadStarted = System.nanoTime();
                float[] cachedAudio = cache.loadAudio(times.length);
                profile.put("cache/audio_read", elapsedMilliseconds(cacheReadStarted));
                if (!stages.audioFeatures()) {
                    if (stages.inference()) {
                        if (cachedAudio == null) {
                            throw new IOException(
                                    "Inference without audio features requires a complete matching feature cache"
                            );
                        }
                        progress.onProgress("audio", 1, "Skipped audio generation; loaded cached features");
                        audio = cachedAudioFeatures(cachedAudio);
                    } else {
                        progress.onProgress("audio", 1, "Audio feature generation not selected");
                        audio = emptyAudioFeatures(times.length);
                    }
                } else if (cachedAudio != null) {
                    progress.onProgress("audio", 1, "Loaded cached audio features");
                    audio = cachedAudioFeatures(cachedAudio);
                } else {
                    audio = new NativeAudioDecoder(context).decode(
                            uri,
                            new AnalysisTypes.AnalysisWindow(analysisWindow.start(), analyzedDurationSeconds),
                            times,
                            audioDecoderMode,
                            progress,
                            cancelled::get
                    );
                    long cacheWriteStarted = System.nanoTime();
                    progress.onProgress("audio", 0.995, "Saving audio features to local cache");
                    cache.storeAudio(audio.features(), times.length);
                    profile.put("cache/audio_write", elapsedMilliseconds(cacheWriteStarted));
                    progress.onProgress("audio", 1, "Audio feature generation complete");
                }
            }
        } finally {
            if (speculativeAudio != null) {
                speculativeAudio.cancelAndJoin();
            }
        }
        timings.put("audio_decode_and_features", stages.audioFeatures() ? elapsedMs(stage) : 0L);
        appendProfile(profile, "audio/", audio.profileMilliseconds());
        profile.put("audio/thread_cpu", audio.threadCpuMilliseconds());
        if (cancelled.get()) throw new IOException("Analysis cancelled");

        stage = System.nanoTime();
        float[] contextual = null;
        if (stages.inference()) {
            cacheReadStarted = System.nanoTime();
            contextual = cache.loadContext(times.length);
            profile.put("cache/context_read", elapsedMilliseconds(cacheReadStarted));
        }
        if (stages.inference() && contextual == null) {
            long operation = System.nanoTime();
            float[] temporal = FeatureMath.temporalVisualFeatures(video.values(), times.length);
            profile.put("context/temporal_visual_features", elapsedMilliseconds(operation));
            operation = System.nanoTime();
            float[] base = FeatureMath.combineBase(video.values(), temporal, audio.features(), times.length);
            profile.put("context/base_matrix_combine", elapsedMilliseconds(operation));
            progress.onProgress("normalizing", 0, "Game-window percentile ranks + ±2 s context");
            FeatureMath.ContextResult contextResult = FeatureMath.contextualizeProfiled(
                    times, base, FeatureSchema.BASE
            );
            contextual = contextResult.values();
            profile.put("context/percentile_ranks", contextResult.percentileRankMilliseconds());
            profile.put("context/absolute_feature_restore", contextResult.absoluteRestoreMilliseconds());
            profile.put("context/context_gather", contextResult.contextGatherMilliseconds());
            long cacheWriteStarted = System.nanoTime();
            cache.storeContext(contextual, times.length);
            profile.put("cache/context_write", elapsedMilliseconds(cacheWriteStarted));
        } else if (stages.inference()) {
            progress.onProgress("normalizing", 1, "Loaded cached contextual features");
        }
        timings.put("contextualize", stages.inference() ? elapsedMs(stage) : 0L);

        stage = System.nanoTime();
        List<AnalysisTypes.Interval> ranges = List.of();
        AnalysisTypes.ProductionComponents productionComponents =
                AnalysisTypes.ProductionComponents.empty();
        AnalysisTypes.ProductionServeOutputs productionServeOutputs =
                AnalysisTypes.ProductionServeOutputs.empty();
        AnalysisTypes.ProductionStateOutputs productionStateOutputs =
                AnalysisTypes.ProductionStateOutputs.empty();
        ServingSideOutput servingSide = null;
        String servingSideError = null;
        SideSwitchOutput sideSwitch = null;
        String sideSwitchError = null;
        AnalysisTypes.SuppressionAnalysis suppression = null;
        if (stages.inference()) {
            progress.onProgress("inference", 0, "Running all-labels v2 model stack on CPU");
            long operation = System.nanoTime();
            ModelRunner allLabelsRunner = new ModelRunner(context, FeatureSchema.ALL_LABELS_V2_MODEL_ID);
            profile.put("inference/all_labels_v2_model_asset_parse", elapsedMilliseconds(operation));
            ModelRunner.RunResult allLabelsResult = allLabelsRunner.runProfiled(
                    times, contextual, analyzedDurationSeconds
            );
            appendProfile(profile, "inference/all_labels_v2/", allLabelsResult.profileMilliseconds());
            progress.onProgress("inference", .5, "Running previous production model stack on CPU");
            operation = System.nanoTime();
            ModelRunner previousRunner = new ModelRunner(
                    context, FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID
            );
            profile.put("inference/previous_production_model_asset_parse", elapsedMilliseconds(operation));
            ModelRunner.RunResult previousResult = previousRunner.runProfiled(
                    times, contextual, analyzedDurationSeconds
            );
            appendProfile(profile, "inference/previous_production/", previousResult.profileMilliseconds());
            List<AnalysisTypes.Interval> allLabelsRaw = clipIntervals(
                    allLabelsResult.intervals(), analysisWindow.start(), analyzedDurationSeconds
            );
            List<AnalysisTypes.Interval> previousRaw = clipIntervals(
                    previousResult.intervals(), analysisWindow.start(), analyzedDurationSeconds
            );
            productionComponents = new AnalysisTypes.ProductionComponents(
                    allLabelsRaw, previousRaw
            );
            productionServeOutputs = new AnalysisTypes.ProductionServeOutputs(
                    new AnalysisTypes.ProductionServeOutput(
                            FeatureSchema.ALL_LABELS_V2_MODEL_ID,
                            times.clone(),
                            allLabelsResult.serveProbabilities().clone(),
                            allLabelsResult.serveDetections()
                    ),
                    new AnalysisTypes.ProductionServeOutput(
                            FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID,
                            times.clone(),
                            previousResult.serveProbabilities().clone(),
                            previousResult.serveDetections()
                    )
            );
            productionStateOutputs = new AnalysisTypes.ProductionStateOutputs(
                    new AnalysisTypes.ProductionStateOutput(
                            FeatureSchema.ALL_LABELS_V2_MODEL_ID,
                            times.clone(),
                            allLabelsResult.rallyProbabilities().clone(),
                            allLabelsResult.deadStateProbabilities().clone()
                    ),
                    new AnalysisTypes.ProductionStateOutput(
                            FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID,
                            times.clone(),
                            previousResult.rallyProbabilities().clone(),
                            previousResult.deadStateProbabilities().clone()
                    )
            );
            if (rallyOverride == null) {
                operation = System.nanoTime();
                SuppressionModelRunner.Result suppressionResult =
                        new SuppressionModelRunner(context).run(
                                times, contextual, analyzedDurationSeconds
                        );
                suppression = SuppressionPolicyEngine.build(
                        allLabelsRaw,
                        previousRaw,
                        suppressionResult.probabilities(),
                        clipIntervals(
                                suppressionResult.decodedIntervals(),
                                analysisWindow.start(),
                                analyzedDurationSeconds
                        ),
                        analyzedDurationSeconds
                );
                profile.put("inference/suppression", elapsedMilliseconds(operation));
            }
            if (rallyOverride != null) {
                // Production signals remain available to the frozen score specialists.
                // The override alone determines the selected rally boundaries.
                progress.onProgress("inference", .65, "Running the selected neural rally model");
                List<AnalysisTypes.Interval> predictions;
                // Cached visual features skip the shared decoder. The neural encoder
                // still reads images, so attach to it when the sample grids coincide.
                if (usePlayerVideo && playerVideo == null && rallyOverride instanceof NeuralRallyPipeline neural
                        && times.length > 0 && Math.floor(times[0] * 2) == Math.floor(analysisWindow.start() * 2)) {
                    try (PlayerVideo players = new PlayerVideo(context, media.rotation(), analysisWindow,
                            cancelled::get, null, includeSideSwitch)) {
                        predictions = neural.run(uri, roi, times, contextual, analyzedDurationSeconds,
                                profile, progress, players);
                        players.finish();
                        playerVideo = players;
                    }
                } else {
                    predictions = rallyOverride.run(uri, roi, times, contextual, analyzedDurationSeconds, profile, progress);
                }
                ranges = clipIntervals(predictions, analysisWindow.start(), analyzedDurationSeconds);
            } else {
                operation = System.nanoTime();
                ranges = ProductionEnsemble.merge(allLabelsRaw, previousRaw);
                profile.put("inference/ensemble_merge", elapsedMilliseconds(operation));
            }
            operation = System.nanoTime();
            if (includeServingSide) {
                try {
                    ScoreSpecialistInference.Result scoreSpecialists =
                            ScoreSpecialistInference.INSTANCE.run(
                            context, uri, media, roi, ranges, productionServeOutputs,
                            productionStateOutputs, productionComponents, progress, cancelled::get,
                            includeSideSwitch,
                            rallyOverride instanceof NeuralRallyPipeline neural ? neural.modelId() : FeatureSchema.MODEL_ID,
                            rallyOverride instanceof NeuralRallyPipeline neural ? neural : null,
                            null,
                            video.sortedPresentationUs(), analysisWindow, playerVideo
                    );
                    servingSide = scoreSpecialists.getServingSide();
                    sideSwitch = scoreSpecialists.getSideSwitch();
                    appendProfile(
                            profile, "", scoreSpecialists.getProfile().measurementProfile()
                    );
                } catch (Exception error) {
                    if (cancelled.get()) throw new IOException("Analysis cancelled", error);
                    servingSideError = error.getMessage() == null
                            ? "Score-specialist analysis failed" : error.getMessage();
                    sideSwitchError = includeSideSwitch ? servingSideError : null;
                    android.util.Log.w("VolleySpliceAnalysis", "Recoverable score-specialist failure", error);
                    progress.onProgress(
                            "score-specialists", 1,
                            includeSideSwitch
                                    ? "Score tracking features unavailable; rally analysis is complete"
                                    : "Serving-side features unavailable; rally analysis is complete"
                    );
                }
            } else {
                progress.onProgress(
                        "score-specialists", 1,
                        "Score features skipped; enable score tracking later to generate them"
                );
            }
            profile.put("inference/score_specialists", elapsedMilliseconds(operation));
            timings.put("rally_inference", Math.max(
                    0L,
                    elapsedMs(stage) - Math.round(profile.get("inference/score_specialists"))
            ));
            timings.put(
                    "score_specialists",
                    Math.round(profile.get("inference/score_specialists"))
            );
        } else {
            progress.onProgress("inference", 1, "Model inference not selected");
            timings.put("rally_inference", 0L);
            timings.put("score_specialists", 0L);
        }
        timings.put("inference", stages.inference() ? elapsedMs(stage) : 0L);
        long total = elapsedMs(totalStarted);
        double threadCpuMilliseconds = (Debug.threadCpuTimeNanos() - threadCpuStarted) / 1_000_000.0
                + video.profileMilliseconds().getOrDefault("feature_worker_thread_cpu", 0.0)
                + audio.threadCpuMilliseconds();
        int thermalEnd = power == null ? -1 : power.getCurrentThermalStatus();
        long gcCountDelta = Math.max(0, runtimeStat("art.gc.gc-count") - gcCountStart);
        double gcMillisecondsDelta = Math.max(0, runtimeStat("art.gc.gc-time") - gcTimeStart);
        Runtime runtime = Runtime.getRuntime();
        progress.onProgress("complete", 1, ranges.size() + " merged candidate ranges");
        return new AnalysisTypes.AnalysisResult(
                uri,
                displayName,
                media,
                roi,
                analyzedDurationSeconds,
                sourceFrameLimit,
                video.sourceFrameLimitReached(),
                times.length,
                video.decodedSourceFrames(),
                video.decodeOnlySourceFrames(),
                video.decoderOutputFrames(),
                audio.decodedPcmFrames(),
                audio.resampledOutputSamples(),
                audio.audioFeatureFrames(),
                video.decoderName(),
                video.hardwareDecoder(),
                decoderOptions.operatingRate(),
                decoderOptions.priority(),
                audio.decoderName(),
                audio.codecOperatingRate(),
                audio.codecPriority(),
                audio.multipleFramesSupported(),
                audio.decoderMode(),
                audio.inputAccessUnits(),
                audio.inputBatches(),
                audio.outputAccessUnits(),
                audio.outputBatches(),
                audio.featureSha256(),
                List.copyOf(ranges),
                productionComponents,
                productionServeOutputs,
                productionStateOutputs,
                servingSide,
                servingSideError,
                sideSwitch,
                sideSwitchError,
                suppression,
                timings,
                profile,
                threadCpuMilliseconds,
                thermalStart,
                thermalEnd,
                gcCountDelta,
                gcMillisecondsDelta,
                runtime.totalMemory() - runtime.freeMemory(),
                Debug.getNativeHeapAllocatedSize(),
                Debug.getPss(),
                runtime.availableProcessors(),
                total,
                cache.stats()
        );
    }

    private static List<AnalysisTypes.Interval> clipIntervals(
            List<AnalysisTypes.Interval> intervals, double start, double end
    ) {
        return intervals.stream().map(interval -> new AnalysisTypes.Interval(
                Math.max(start, interval.start()),
                Math.min(end, interval.end()),
                interval.confidence(),
                interval.agreement()
        )).filter(interval -> interval.end() > interval.start()).toList();
    }

    private static AnalysisTypes.VideoFeatures emptyVideoFeatures(
            double[] times,
            double analyzedDurationSeconds
    ) {
        return new AnalysisTypes.VideoFeatures(
                new float[times.length * FeatureSchema.FRAME.size()],
                times,
                analyzedDurationSeconds,
                false,
                "not-selected",
                false,
                0,
                0,
                0,
                0,
                0,
                0,
                Map.of()
        );
    }

    private static NativeAudioDecoder.Result cachedAudioFeatures(float[] features) {
        return new NativeAudioDecoder.Result(
                features, "feature-cache", 0, 0, 0, 0, -1, false,
                "cache", 0, 0, 0, 0, NativeAudioDecoder.featureSha256(features), 0, Map.of()
        );
    }

    private static NativeAudioDecoder.Result emptyAudioFeatures(int rows) {
        return new NativeAudioDecoder.Result(
                new float[rows * FeatureSchema.AUDIO.size()],
                "not-selected", 0, 0, 0, 0, -1, false,
                "not-selected", 0, 0, 0, 0, "", 0, Map.of()
        );
    }

    private static AnalysisTypes.VideoFeatures cachedVideoFeatures(
            NativeFeatureCache.LoadedVisual cached
    ) {
        return new AnalysisTypes.VideoFeatures(
                cached.values(),
                cached.times(),
                cached.analyzedDurationSeconds(),
                cached.sourceFrameLimitReached(),
                cached.decoderName(),
                cached.hardwareDecoder(),
                cached.decodedSourceFrames(),
                cached.decodeOnlySourceFrames(),
                cached.decoderOutputFrames(),
                0,
                0,
                0,
                Map.of("feature_cache_hit", 1.0)
        );
    }

    AnalysisTypes.MediaInfo probe(Uri uri) throws IOException {
        if (RecordingTimeline.INSTANCE.isPlaylist(uri)) return RecordingTimeline.INSTANCE.probe(context, uri);
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(context, uri, null);
            int videoTrack = NativeVideoDecoder.findTrack(extractor, "video/");
            if (videoTrack < 0) throw new IOException("The selected file has no video track");
            MediaFormat video = extractor.getTrackFormat(videoTrack);
            int audioTrack = NativeVideoDecoder.findTrack(extractor, "audio/");
            String audioMime = audioTrack < 0 ? null
                    : extractor.getTrackFormat(audioTrack).getString(MediaFormat.KEY_MIME);
            long durationUs = video.containsKey(MediaFormat.KEY_DURATION)
                    ? video.getLong(MediaFormat.KEY_DURATION)
                    : 0;
            if (durationUs <= 0) throw new IOException("The video duration is unavailable");
            return new AnalysisTypes.MediaInfo(
                    durationUs / 1_000_000.0,
                    video.getInteger(MediaFormat.KEY_WIDTH),
                    video.getInteger(MediaFormat.KEY_HEIGHT),
                    video.containsKey(MediaFormat.KEY_ROTATION) ? video.getInteger(MediaFormat.KEY_ROTATION) : 0,
                    video.getString(MediaFormat.KEY_MIME),
                    audioMime
            );
        } finally {
            extractor.release();
        }
    }

    String displayName(Uri uri) {
        try (Cursor cursor = context.getContentResolver().query(
                uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null
        )) {
            if (cursor != null && cursor.moveToFirst()) {
                int index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (index >= 0) return cursor.getString(index);
            }
        }
        return uri.getLastPathSegment() == null ? "selected-video" : uri.getLastPathSegment();
    }

    static double[] analysisTimes(double duration, double start, double end) {
        double safeEnd = Math.min(duration, end);
        int firstIndex = Math.max(
                0,
                (int) Math.ceil(start * FeatureSchema.ANALYSIS_FPS - 1e-9)
        );
        int capacity = Math.max(
                1,
                (int) Math.ceil((safeEnd - start) * FeatureSchema.ANALYSIS_FPS) + 1
        );
        double[] provisional = new double[capacity];
        int count = 0;
        for (int index = firstIndex; count < capacity; index++) {
            double timestamp = index / (double) FeatureSchema.ANALYSIS_FPS;
            if (timestamp >= safeEnd - 1e-9) break;
            provisional[count++] = timestamp;
        }
        return java.util.Arrays.copyOf(provisional, count);
    }

    private static long elapsedMs(long startedNanos) {
        return Math.round((System.nanoTime() - startedNanos) / 1_000_000.0);
    }

    private static double elapsedMilliseconds(long startedNanos) {
        return (System.nanoTime() - startedNanos) / 1_000_000.0;
    }

    private static void appendProfile(
            Map<String, Double> target,
            String prefix,
            Map<String, Double> source
    ) {
        for (Map.Entry<String, Double> entry : source.entrySet()) {
            target.put(prefix + entry.getKey(), entry.getValue());
        }
    }

    private static long runtimeStat(String name) {
        String value = Debug.getRuntimeStat(name);
        if (value == null) return 0;
        try {
            return Long.parseLong(value);
        } catch (NumberFormatException ignored) {
            return 0;
        }
    }

    static final class GatedAudioProgressListener implements AnalysisTypes.ProgressListener {
        private static final double MAX_PRE_CACHE_FRACTION = 0.99;
        private final AnalysisTypes.ProgressListener delegate;
        private final Object lock = new Object();
        private boolean gateOpen;
        private boolean discarded;
        private boolean hasPending;
        private String pendingStage;
        private double pendingFraction;
        private String pendingDetail;
        private double highestForwarded = -1.0;

        GatedAudioProgressListener(AnalysisTypes.ProgressListener delegate) {
            this.delegate = delegate;
        }

        @Override
        public void onProgress(String stage, double fraction, String detail) {
            synchronized (lock) {
                if (discarded) return;
                double clamped = Math.max(0.0, Math.min(MAX_PRE_CACHE_FRACTION, fraction));
                if (!gateOpen) {
                    pendingStage = stage;
                    pendingFraction = clamped;
                    pendingDetail = detail;
                    hasPending = true;
                    return;
                }
                forwardLocked(stage, clamped, detail);
            }
        }

        void openGate() {
            synchronized (lock) {
                if (discarded || gateOpen) return;
                gateOpen = true;
                if (hasPending) {
                    forwardLocked(pendingStage, pendingFraction, pendingDetail);
                    hasPending = false;
                } else {
                    forwardLocked("audio", 0.0, "Waiting for audio feature extraction");
                }
            }
        }

        void discard() {
            synchronized (lock) {
                discarded = true;
                gateOpen = false;
                hasPending = false;
            }
        }

        private void forwardLocked(String stage, double fraction, String detail) {
            double monotonic = Math.max(highestForwarded, fraction);
            highestForwarded = monotonic;
            delegate.onProgress(stage, monotonic, detail);
        }
    }

    static final class SpeculativeAudioTask {
        @FunctionalInterface
        interface Runner {
            NativeAudioDecoder.Result run(
                    AnalysisTypes.ProgressListener progress,
                    BooleanSupplier cancelled
            ) throws IOException;
        }

        private final GatedAudioProgressListener gatedProgress;
        private final AtomicBoolean localCancelled = new AtomicBoolean(false);
        private final AtomicReference<NativeAudioDecoder.Result> result = new AtomicReference<>();
        private final AtomicReference<Throwable> failure = new AtomicReference<>();
        private final Thread thread;
        private volatile double wallMilliseconds;
        private boolean joined;

        SpeculativeAudioTask(
                Runner runner,
                AnalysisTypes.ProgressListener progress,
                BooleanSupplier externalCancelled
        ) {
            this.gatedProgress = new GatedAudioProgressListener(progress);
            this.thread = new Thread(() -> {
                long started = System.nanoTime();
                try {
                    NativeAudioDecoder.Result decoded = runner.run(
                            gatedProgress,
                            () -> externalCancelled.getAsBoolean() || localCancelled.get()
                    );
                    result.set(decoded);
                } catch (Throwable error) {
                    failure.set(error);
                } finally {
                    wallMilliseconds = (System.nanoTime() - started) / 1_000_000.0;
                }
            }, "VolleySplice-Audio");
            this.thread.start();
        }

        NativeAudioDecoder.Result awaitResult() throws IOException {
            gatedProgress.openGate();
            joinUninterruptibly();
            Throwable error = failure.get();
            if (error != null) {
                if (error instanceof IOException ioError) throw ioError;
                if (error instanceof RuntimeException runtimeError) throw runtimeError;
                if (error instanceof Error fatalError) throw fatalError;
                throw new IOException("Audio decoding failed", error);
            }
            NativeAudioDecoder.Result decoded = result.get();
            if (decoded == null) {
                throw new IOException("Audio decoding produced no result");
            }
            return decoded;
        }

        double wallMilliseconds() {
            return wallMilliseconds;
        }

        void cancelAndJoin() {
            gatedProgress.discard();
            localCancelled.set(true);
            if (!joined) {
                thread.interrupt();
                joinUninterruptibly();
            }
        }

        private void joinUninterruptibly() {
            if (joined) return;
            boolean interrupted = false;
            try {
                while (thread.isAlive()) {
                    try {
                        thread.join();
                    } catch (InterruptedException ignored) {
                        interrupted = true;
                        localCancelled.set(true);
                        thread.interrupt();
                    }
                }
                joined = true;
            } finally {
                if (interrupted) Thread.currentThread().interrupt();
            }
        }
    }
}
