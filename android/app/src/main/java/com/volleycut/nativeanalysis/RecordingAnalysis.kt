package com.volleycut.nativeanalysis

import android.content.Context
import android.net.Uri
import com.volleycut.nativeanalysis.AnalysisTypes.*
import java.util.concurrent.atomic.AtomicBoolean

/** Each decoder sees local timestamps. Shift results once, including serve evidence and rally IDs. */
internal class RecordingAnalysis(
    val clip: Recording, val result: AnalysisResult, val scores: NeuralRallyScores?, val precedingRanges: Int,
    val continuation: Boolean,
) {
    val offset = clip.startMs / 1000.0
    fun interval(local: Interval) = Interval(local.start() + offset, local.end() + offset, local.confidence(), local.agreement())
    fun id(local: String): String {
        val index = local.removePrefix("R").toIntOrNull() ?: return local
        return "R" + (precedingRanges + index).toString().padStart(3, '0')
    }
    fun evidence(local: ServingSideHeadEvidence) = local.copy(peakTime = local.peakTime + offset,
        nearestDetection = local.nearestDetection?.let { Serve(it.time() + offset, it.confidence()) })
    // Use the exact same millisecond clock as timelineRanges and the persisted serving-side cache.
    private fun time(local: Double) = (clip.startMs + secondsToMs(local)) / 1000.0
    fun candidate(local: ServingSideCandidate) = local.copy(id = id(local.id), anchor = time(local.anchor),
        intervalStart = time(local.intervalStart), intervalEnd = time(local.intervalEnd),
        allLabelsV2Evidence = evidence(local.allLabelsV2Evidence), previousProductionEvidence = evidence(local.previousProductionEvidence))
}

internal fun NativeProject.recordingDurations(): List<Double> {
    val uri = Uri.parse(source.uri)
    if (!RecordingTimeline.isPlaylist(uri)) return emptyList()
    return RecordingTimeline.parts(uri).mapNotNull { part ->
        part.window(analysisWindow)?.let { it.end() - it.start() }
    }
}

internal fun NativeProject.analyzeRecordings(context: Context, cancelled: AtomicBoolean,
    listener: ProgressListener, serving: Boolean): List<RecordingAnalysis> {
    val clips = RecordingTimeline.parts(Uri.parse(source.uri), secondsToMs(media.durationSeconds()))
    var count = 0
    var tail: NeuralRallyPipeline.Tail? = null
    var lastEnd: Double? = null
    return clips.mapIndexedNotNull { index, clip ->
        val window = if (clips.size == 1) analysisWindow else clip.window(analysisWindow) ?: return@mapIndexedNotNull null
        val updates = if (clips.size == 1) listener else object : ProgressListener {
            override fun onProgress(stage: String, fraction: Double, detail: String) {
                listener.onProgress(stage, fraction, "Video ${index + 1} of ${clips.size} · $detail")
            }
            override fun onPerformance(stats: PerformanceStats) = listener.onPerformance(stats)
        }
        if (clips.size > 1) updates.onProgress("opening", 0.0, "Opening recording")
        val info = if (clips.size == 1) media else AnalysisEngine(context).probe(clip.uri)
        val neural = DistilledRallyModels.open(context, modelId, info, roi, cancelled::get)
        if (clips.size > 1 && clip.startMode == null) neural?.continueFrom(tail)
        val result = neural.use { AnalysisEngine(context, it).analyze(
            clip.uri, FeatureSchema.FULL_SOURCE_FRAME_LIMIT, VideoDecoderOptions.defaults(),
            NativeFeatureCache.Mode.fromWireName(cacheMode), window, cancelled, updates, serving, sideSwitchEnabled,
        ) }
        tail = neural?.tail()
        val boundary = clip.startMs / 1000.0
        val crossing = neural?.crossing()
        val first = result.ranges().firstOrNull()
        val continues = clip.startMode == null && crossing != null && first != null && first.start() < crossing.end() &&
            lastEnd?.let { it > boundary + crossing.start() } == true
        if (continues) count--
        lastEnd = result.ranges().lastOrNull()?.let { boundary + it.end() }
        RecordingAnalysis(clip, result, neural?.scores(), count, continues).also { count += result.ranges().size }
    }.also { require(it.isNotEmpty()) { "The game window is empty." } }
}

internal fun List<RecordingAnalysis>.serves(): ServingSideOutput? {
    val outputs = map { it.result.servingSide() ?: return null }
    val template = outputs.firstOrNull { it.rows > 0 } ?: outputs.first()
    if (outputs.any { it.rows > 0 && it.modelId != template.modelId }) return null
    // A continuation has one serve, at the original rally start.
    val candidates = mutableListOf<ServingSideCandidate>()
    val features = DoubleArray(outputs.sumOf { it.rawFeatures.size })
    forEachIndexed { index, piece ->
        val output = outputs[index]
        output.candidates.forEachIndexed { row, local ->
            val candidate = piece.candidate(local)
            if (piece.continuation && row == 0 && candidates.lastOrNull()?.id == candidate.id) {
                candidates[candidates.lastIndex] = candidates.last().copy(intervalEnd = candidate.intervalEnd)
            } else {
                output.rawFeatures.copyInto(features, candidates.size * template.columns,
                    row * output.columns, (row + 1) * output.columns)
                candidates.add(candidate)
            }
        }
    }
    return template.copy(rows = candidates.size, rawFeatures = features.copyOf(candidates.size * template.columns),
        candidates = candidates)
}

internal fun List<RecordingAnalysis>.switches(): SideSwitchOutput? {
    val outputs = map { it.result.sideSwitch() ?: return null }
    val template = outputs.firstOrNull { it.rows > 0 } ?: outputs.first()
    if (outputs.any { it.rows > 0 && it.modelId != template.modelId }) return null
    return template.copy(rows = outputs.sumOf { it.rows },
        features = outputs.flatMap { it.features.asList() }.toDoubleArray(),
        candidates = flatMap { piece -> piece.result.sideSwitch().candidates.map { item ->
            item.copy(id = "${piece.clip.startMs}-${item.id}", timestamp = item.timestamp + piece.offset,
                sourceRangeIds = item.sourceRangeIds.map(piece::id))
        } })
}

private fun List<RecordingAnalysis>.stateSignals(select: (ProductionStateOutputs) -> ProductionStateOutput): ProductionStateOutput {
    val signals = map { select(it.result.productionStateOutputs()) }
    return ProductionStateOutput(signals.first().modelId(),
        flatMapIndexed { i, part -> signals[i].times().map { it + part.offset } }.toDoubleArray(),
        signals.flatMap { it.rallyProbabilities().asList() }.toFloatArray(),
        signals.flatMap { it.deadStateProbabilities().asList() }.toFloatArray())
}

private fun List<RecordingAnalysis>.serveSignals(select: (ProductionServeOutputs) -> ProductionServeOutput): ProductionServeOutput {
    val signals = map { select(it.result.productionServeOutputs()) }
    return ProductionServeOutput(signals.first().modelId(),
        flatMapIndexed { i, part -> signals[i].times().map { it + part.offset } }.toDoubleArray(),
        signals.flatMap { it.probabilities().asList() }.toFloatArray(),
        flatMapIndexed { i, part -> signals[i].detections().map { Serve(it.time() + part.offset, it.confidence()) } })
}

internal fun List<RecordingAnalysis>.timelineRanges(): List<SeedRange> = buildList {
    for (part in this@timelineRanges) {
        part.result.ranges().forEachIndexed { index, local ->
            val start = part.clip.startMs + secondsToMs(local.start())
            val end = part.clip.startMs + secondsToMs(local.end())
            if (index == 0 && part.continuation) {
                val previous = last()
                val left = previous.endMs - previous.startMs
                val right = end - start
                val confidence = (previous.confidence * left + local.confidence() * right) / (left + right)
                set(lastIndex, previous.copy(endMs = end, confidence = confidence))
            } else {
                add(SeedRange(start, end, local.confidence(), local.agreement()))
            }
        }
    }
}

internal fun NativeProject.onTimeline(original: NativeProject, parts: List<RecordingAnalysis>): NativeProject {
    val serve = parts.serves()
    val switches = parts.switches()
    val timestamps = mutableListOf<Double>()
    val probabilities = mutableListOf<Float>()
    for (part in parts) part.scores?.let { scores ->
        scores.timestamps.forEachIndexed { i, t ->
            val time = part.offset + t
            if (time < part.clip.endMs / 1000.0 && (timestamps.lastOrNull() ?: -1.0) < time) {
                timestamps.add(time)
                repeat(4) { probabilities.add(scores.probabilities[4 * i + it]) }
            }
        }
    }
    val components = ProductionComponents(
        parts.flatMap { it.result.productionComponents().allLabelsV2().map(it::interval) },
        parts.flatMap { it.result.productionComponents().previousProduction().map(it::interval) })
    // Rebuild policy suggestions after shifting intervals so their IDs match the global ranges.
    val suppression = if (parts.all { it.result.suppression() != null }) {
        SuppressionPolicyEngine.build(components.allLabelsV2(), components.previousProduction(),
            parts.flatMap { it.result.suppression().probabilities().asList() }.toFloatArray(),
            parts.flatMap { it.result.suppression().decodedIntervals().map(it::interval) },
            original.media.durationSeconds())
    } else null
    val enabled = original.servingSideStatus != ServingSideAnalysisStatus.DISABLED
    return copy(source = original.source, media = original.media,
        neuralScores = if (timestamps.isEmpty()) null else NeuralRallyScores(modelId, timestamps.toDoubleArray(), probabilities.toFloatArray()),
        ranges = parts.timelineRanges(),
        productionComponents = components,
        productionStateOutputs = ProductionStateOutputs(
            parts.stateSignals { it.allLabelsV2() }, parts.stateSignals { it.previousProduction() }),
        productionServeOutputs = ProductionServeOutputs(
            parts.serveSignals { it.allLabelsV2() }, parts.serveSignals { it.previousProduction() }),
        suppression = suppression, servingSide = serve, sideSwitch = switches,
        servingSideStatus = when {
            !enabled -> ServingSideAnalysisStatus.DISABLED
            serve != null && (!sideSwitchEnabled || switches != null) -> ServingSideAnalysisStatus.READY
            else -> ServingSideAnalysisStatus.ERROR
        },
        servingSideError = parts.firstNotNullOfOrNull { it.result.servingSideError() },
        sideSwitchError = parts.firstNotNullOfOrNull { it.result.sideSwitchError() })
}
