import AVFoundation
import Foundation

/// Player sampling normally piggybacks on rally decoding. A deferred score request
/// has no decoder, so it uses the same timestamp selector on a separate pass.
enum JointScoreRuntime {
    struct Outputs {
        var serving: ServingSideOutput?
        var switches: SideSwitchOutput?
        var stageSeconds: [String: Double] = [:]
    }

    private struct Cache: Codable {
        var schema = JointServingModel.modelFingerprint
        var start, end: Double
        var candidates: [ServingSideInference.CandidateInterval]
        var raw: [Double] = []
        var switches: SideSwitchOutput?
    }

    static func evaluate(
        url: URL, media: MediaDescription, roi: AnalysisRegion, ranges: [Interval], ids: [String]?,
        candidates: [ServingSideInference.CandidateInterval], all: ProductionServeOutput,
        previous: ProductionServeOutput, cacheURL: URL, players: PlayerVideo?, start: Double,
        end: Double, switches: Bool, progress: (Double, String) -> Void
    ) async throws -> Outputs {
        var result = Outputs()
        let wantsSwitches = switches && ranges.count >= 4
        guard !candidates.isEmpty, PlayerVideo.supports(media: media, roi: roi, switches: wantsSwitches) else {
            return result
        }
        let file = cacheURL.deletingPathExtension().appendingPathExtension("joint.plist")
        var cache = Cache(start: start, end: end, candidates: candidates)
        if let data = try? Data(contentsOf: file), let saved = try? PropertyListDecoder().decode(Cache.self, from: data),
           saved.schema == cache.schema, saved.start == start, saved.end == end, saved.candidates == candidates {
            if saved.raw.count == candidates.count * JointServingModel.rawColumns, saved.raw.allSatisfy(\.isFinite) {
                cache.raw = saved.raw
            }
            if let output = saved.switches, output.modelId == PlayerSwitch.modelID,
               output.modelFingerprint == PlayerSwitch.modelFingerprint, output.columns == PlayerSwitch.columns,
               output.featureVersion == PlayerSwitch.featureVersion, output.candidateContract == PlayerSwitch.candidateContract,
               output.rows > 0, output.rows <= ranges.count - 3, output.features.count == output.columns * output.rows,
               output.features.allSatisfy(\.isFinite) {
                cache.switches = output
                if wantsSwitches { result.switches = output }
            }
        }
        var dirty = false
        do {
            let assets = try players?.assets ?? JointAssets.load()
            let useBall = media.rotation == 0
            let needBall = useBall && cache.raw.isEmpty
            let needSwitch = wantsSwitches && result.switches == nil
            if useBall && !needBall {
                let prediction = try JointServingModel.score(raw: cache.raw, primary: Data(contentsOf: assets.url("primary")),
                    fallback: Data(contentsOf: assets.url("fallback")), cancelled: { Task.isCancelled })
                result.serving = try JointScoreInference.serving(candidates: candidates, prediction: prediction,
                                                                 allLabelsV2: all, previousProduction: previous)
            }
            if needBall || needSwitch {
                guard let detector = players ?? PlayerVideo.make(media: media, roi: roi, start: start, end: end, switches: needSwitch) else {
                    return result
                }
                if players == nil {
                    try await sample(url: url, start: 0, end: end, targets: detector.times, reset: detector.reset) { i, _, buffer in
                        detector.accept(i, buffer)
                        progress(0.25 * Double(i + 1) / Double(detector.times.count), "Finding players")
                    }
                }
                let people = try detector.finish()
                try Task.checkCancellation()
                if needSwitch {
                    result.switches = try? JointScoreInference.switches(people: people, ranges: ranges, ids: ids,
                                                                      cancelled: { Task.isCancelled })
                    try Task.checkCancellation()
                    cache.switches = result.switches
                    dirty = result.switches != nil
                }
                if needBall && !people.isEmpty {
                    let starts = candidates.map(\.start)
                    let ball = try ServingBallVideo(assets: assets)
                    let ticks = ServingBallVideo.ticks(starts, start: start, end: end)
                    let began = Date()
                    try await sample(url: url, start: start, end: end, targets: ticks.map { Double($0) / 10 }, reset: ball.reset) { i, pts, buffer in
                        try ball.accept(ticks[i], pts, buffer)
                        progress(0.25 + 0.65 * Double(i + 1) / Double(ticks.count), "Tracking the ball near serves")
                    }
                    let sampled = Date()
                    let peaks = try ball.finish(ticks: ticks)
                    // Worker time overlaps sampling and is summed across concurrent calls.
                    result.stageSeconds["ballSample"] = max(0, sampled.timeIntervalSince(began) - ball.enqueueSeconds)
                    result.stageSeconds["ballWait"] = ball.enqueueSeconds + Date().timeIntervalSince(sampled)
                    result.stageSeconds["ballInferenceWorkerSum"] = ball.inferenceWorkerSeconds
                    let prediction = try JointServingModel.predict(
                        people: people, sampleCount: detector.times.count, gridStart: detector.gridStart,
                        starts: starts, peaks: peaks, start: start, end: end,
                        primary: Data(contentsOf: assets.url("primary")), fallback: Data(contentsOf: assets.url("fallback")),
                        cancelled: { Task.isCancelled })
                    cache.raw = prediction.rawFeatures
                    dirty = true
                    result.serving = try JointScoreInference.serving(candidates: candidates, prediction: prediction,
                                                                     allLabelsV2: all, previousProduction: previous)
                }
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // A missing or unsupported detector must not discard the other specialist.
            try Task.checkCancellation()
        }
        if dirty {
            let encoder = PropertyListEncoder()
            encoder.outputFormat = .binary
            try? encoder.encode(cache).write(to: file, options: .atomic)
        }
        return result
    }

    /// Snap to the nearest presentation time first. Then group nearby windows
    /// and seek to an independently decodable packet for each group.
    private static func sample(
        url: URL, start: Double, end: Double, targets: [Double], reset: () -> Void,
        consume: (Int, Double, CVPixelBuffer) throws -> Void
    ) async throws {
        guard !targets.isEmpty else { return }
        do {
            if let prepared = try await VideoToolboxDecoder.prepare(url: url) {
                let pts = prepared.trackIndex.ptsSeconds
                let selected = try VideoFrameSelection.select(presentationTimes: prepared.trackIndex.sortedPresentationTimes.filter { $0 >= start },
                                                              targets: targets, end: end)
                let unique = Array(Set(selected)).sorted()
                let decoder = try VideoToolboxDecoder(prepared: prepared)
                defer { decoder.close() }
                guard selected.count == targets.count, let segments = try VideoDecodePlan.planSpecialistSegments(
                    ptsSeconds: pts, syncIndices: prepared.trackIndex.syncSampleIndices, targets: unique,
                    duration: end, isIdr: decoder.isSampleIdr
                ), segments.flatMap(\.targetPresentationTimes) == unique else {
                    throw AnalysisError.invalid("Cannot seek to the detector samples")
                }
                var next = 0, cursor = 0
                while cursor < segments.count {
                    try Task.checkCancellation()
                    if cursor > 0 { try decoder.resetForSeek() }
                    let first = segments[cursor].seekSyncIndex
                    var last = segments[cursor].endSampleIndexExclusive
                    var requested = segments[cursor].materializedSampleIndices
                    cursor += 1
                    // Open GOPs can force several windows to seek to the same
                    // earlier IDR. Decode those reference packets only once.
                    while cursor < segments.count, segments[cursor].seekSyncIndex <= last {
                        last = max(last, segments[cursor].endSampleIndexExclusive)
                        requested.formUnion(segments[cursor].materializedSampleIndices)
                        cursor += 1
                    }
                    try decoder.decodeRange(startIndex: first, endIndex: last, materializedIndices: requested) { _, pts, buffer in
                        try Task.checkCancellation()
                        guard next < selected.count, selected[next] == pts else { throw AnalysisError.invalid("Detector frame mismatch") }
                        while next < selected.count, selected[next] == pts {
                            try consume(next, pts, buffer)
                            next += 1
                        }
                    }
                }
                if next == targets.count { return }
                throw AnalysisError.invalid("Incomplete detector frame sequence")
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            reset()
        }
        var next = 0
        // HDR, edits and non-indexed tracks require AVFoundation. Bound the reader
        // to each group so long pauses between serves never require a full decode.
        while next < targets.count {
            var last = next
            while last + 1 < targets.count, targets[last + 1] - targets[last] <= 2 { last += 1 }
            let group = Array(targets[next...last])
            try await MediaDecoder.frames(url: url, end: min(end, targets[last] + 0.25), targets: group,
                                          minimumPTS: start, seekFrom: max(0, targets[next] - 0.25)) { _, pts, buffer in
                try consume(next, pts, buffer)
                next += 1
            }
        }
    }
}
