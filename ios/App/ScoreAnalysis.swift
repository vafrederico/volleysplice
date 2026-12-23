import Foundation
import CryptoKit

enum ScoreAnalysis {
    struct Result: Sendable {
        var servingSide: ServingSideOutput
        var sideSwitch: SideSwitchOutput?
        var error: String?
        var stageSeconds: [String: Double] = [:]
    }

    private final class SideSwitchProgressGate: @unchecked Sendable {
        private let lock = NSLock()
        private var isOpen = false
        private var buffered: [(Double, String)] = []
        private let progress: @Sendable (Double, String) -> Void
        private let stepProgress: @Sendable (AnalysisProgressEvent) -> Void

        init(
            progress: @escaping @Sendable (Double, String) -> Void,
            stepProgress: @escaping @Sendable (AnalysisProgressEvent) -> Void
        ) {
            self.progress = progress
            self.stepProgress = stepProgress
        }

        func emit(fraction: Double, detail: String) {
            lock.lock()
            if isOpen {
                progress(0.86 + fraction * 0.14, detail)
                stepProgress(.init(.sideSwitch, fraction: fraction * 0.98, detail: detail))
            } else {
                buffered.append((fraction, detail))
            }
            lock.unlock()
        }

        func open() {
            lock.lock()
            isOpen = true
            let pending = buffered
            buffered.removeAll(keepingCapacity: false)
            for (fraction, detail) in pending {
                progress(0.86 + fraction * 0.14, detail)
                stepProgress(.init(.sideSwitch, fraction: fraction * 0.98, detail: detail))
            }
            lock.unlock()
        }
    }

    static func prepare(project: ProjectDocument, source: URL, cacheFolder: URL,
                        stepProgress: @escaping @Sendable (AnalysisProgressEvent) -> Void = { _ in },
                        progress: @escaping @Sendable (Double, String) -> Void) async throws -> Result {
        stepProgress(.init(.servingSide, fraction: 0, detail: "Reusing project features for score preparation"))
        guard let feedback = project.feedback,
              let analysis = try ProjectArchive.retainedAnalysis(feedback, expectedFeatureNames: FeatureSchema.base),
              let initial = feedback["initialInference"]?["ranges"]?.array,
              let region = feedback["source"]?["featureRoi"] else {
            throw ProjectError.invalid("Preparing scores requires the original project features and inference")
        }
        let media = try await MediaDecoder.describe(source)
        let roi = AnalysisRegion(x: region["x"]?.double ?? 0, y: region["y"]?.double ?? 0,
                                 width: region["width"]?.double ?? 1, height: region["height"]?.double ?? 1)
        let ranges = try initial.map { range -> Interval in
            guard let start = range["start"]?.double, let end = range["end"]?.double,
                  start.isFinite, end.isFinite, start >= 0, end > start else { throw ProjectError.invalid("Missing score anchor") }
            return Interval(start: start, end: end, confidence: Float(range["confidence"]?.double ?? 1), agreement: range["agreement"]?.string)
        }
        progress(0, "Reusing project features for score preparation")
        let contextual = try FeatureMath.contextualize(times: analysis.timestamps, base: analysis.baseFeatures, names: FeatureSchema.base)
        let switches = feedback["source"]?["generateSideSwitchMarkers"]?.bool ?? true
        let rallyModel = ProjectArchive.rallyModel(feedback)
        let neural = rallyModel.isNeural
        let timestamps = analysis.timestamps
        let end = Double(project.gameWindow.endMs) / 1000
        let runEvidenceOnly = neural && !switches
        @Sendable func loadEvidence(_ id: String) async throws -> ModelRunner.RunResult {
            try Task.checkCancellation()
            let model = try AnalysisPipeline.loadModel(id)
            return try runEvidenceOnly
                ? model.runEvidence(times: timestamps, contextual: contextual, duration: end)
                : model.run(times: timestamps, contextual: contextual, duration: end)
        }
        async let allResult = loadEvidence("model-1ca43e38eefc")
        async let previousResult = loadEvidence("model-9c92b8e9333f")
        let (all, previous) = try await (allResult, previousResult)
        try FileManager.default.createDirectory(at: cacheFolder, withIntermediateDirectories: true)
        let safeID = project.id.filter { $0.isLetter || $0.isNumber || $0 == "-" }
        let sourceKey = try ProjectArchive.sampledFingerprint(url: source)
        let geometry = try JSONEncoder().encode([roi.x, roi.y, roi.width, roi.height, Double(media.rotation), media.duration])
        let cacheKey = SHA256.hash(data: Data(sourceKey.utf8) + geometry).map { String(format: "%02x", $0) }.joined()
        return try await run(url: source, media: media, roi: roi, ranges: ranges,
            all: ProductionServeOutput(modelId: "model-1ca43e38eefc", times: analysis.timestamps, probabilities: all.serveProbabilities, detections: all.serveDetections),
            previous: ProductionServeOutput(modelId: "model-9c92b8e9333f", times: analysis.timestamps, probabilities: previous.serveProbabilities, detections: previous.serveDetections),
            cacheURL: cacheFolder.appendingPathComponent("project-\(safeID)-\(cacheKey)-serving.plist"),
            rallyModel: rallyModel, windowStart: Double(project.gameWindow.startMs) / 1000, windowEnd: end,
            candidateIDs: initial.enumerated().map { $0.element["id"]?.string ?? String(format: "R%03d", $0.offset + 1) },
            switchInput: switches
                ? input(ranges: ranges, times: analysis.timestamps, all: all, previous: previous) : nil, stepProgress: stepProgress, progress: progress)
    }
    static func input(ranges: [Interval], times: [Double], all: ModelRunner.RunResult, previous: ModelRunner.RunResult) -> SideSwitchAnalysisInput {
        SideSwitchAnalysisInput(intervals: ranges, allLabelsV2Components: all.intervals, previousProductionComponents: previous.intervals,
            allLabelsV2State: ProductionStateOutput(modelId: "model-1ca43e38eefc", times: times, rallyProbabilities: all.rallyProbabilities, deadStateProbabilities: all.deadStateProbabilities),
            previousProductionState: ProductionStateOutput(modelId: "model-9c92b8e9333f", times: times, rallyProbabilities: previous.rallyProbabilities, deadStateProbabilities: previous.deadStateProbabilities))
    }
    private struct Cache: Codable {
        var schema = "ios-serving-gray-area-sdr709-opencv412-v3"
        var candidates: [ServingSideInference.CandidateInterval]
        var rawFeatures: [Double] = []
    }
    private struct SwitchCache: Codable {
        var schema = "ios-switch-bgr-area-sdr709-opencv412-v3"
        var plan: SideSwitchInference.FramePlan
        var visual: [Double]
    }
    static func run(url: URL, media: MediaDescription, roi: AnalysisRegion, ranges: [Interval],
                        all: ProductionServeOutput, previous: ProductionServeOutput, cacheURL: URL,
                        rallyModel: RallyModel = .legacy, rallyRuntime: NeuralRallyRuntime? = nil,
                        players: PlayerVideo? = nil, windowStart: Double = 0, windowEnd: Double? = nil,
                        candidateIDs: [String]? = nil,
                        switchInput requestedSwitches: SideSwitchAnalysisInput? = nil,
                        stepProgress: @escaping @Sendable (AnalysisProgressEvent) -> Void = { _ in },
                        progress: @escaping @Sendable (Double, String) -> Void) async throws -> Result {
        stepProgress(.init(.servingSide, fraction: 0, detail: "Finding serve markers"))
        let candidates = try ServingSideInference.candidates(ranges: ranges, ids: candidateIDs)
        let joint = try await JointScoreRuntime.evaluate(
            url: url, media: media, roi: roi, ranges: ranges, ids: candidateIDs, candidates: candidates,
            all: all, previous: previous, cacheURL: cacheURL, players: players, start: windowStart,
            end: windowEnd ?? media.duration, switches: requestedSwitches != nil
        ) { fraction, detail in
            progress(0.85 * fraction, detail)
            stepProgress(.init(.servingSide, fraction: fraction, detail: detail))
        }
        let switchInput = joint.switches == nil ? requestedSwitches : nil
        if let serving = joint.serving, switchInput == nil {
            stepProgress(.init(.servingSide, fraction: 1, detail: "Serve markers ready"))
            if joint.switches != nil { stepProgress(.init(.sideSwitch, fraction: 1, detail: "Team switches ready")) }
            return Result(servingSide: serving, sideSwitch: joint.switches, error: nil, stageSeconds: joint.stageSeconds)
        }
        func evaluate(_ raw: [Double]) async throws -> ServingSideOutput {
            if let serving = joint.serving { return serving }
            let modelURL = Bundle.main.url(forResource: "serving-side-85bc3325fbd4", withExtension: "json")!
            let model = try ServingSideInference.cached(url: modelURL)
            let specialist = try model.evaluate(candidates: candidates, rawFeatures: raw, allLabelsV2: all, previousProduction: previous)
            guard rallyModel.isNeural else { return specialist }
            return try await NeuralServingRuntime.evaluate(specialist, model: rallyModel, url: url, media: media, roi: roi,
                cacheFolder: cacheURL.deletingLastPathComponent(), rallyRuntime: rallyRuntime) { fraction, detail in
                    progress(0.85 + fraction * 0.1, detail)
                    stepProgress(.init(.servingSide, fraction: 0.85 + fraction * 0.14, detail: detail))
                }
        }
        let switchModel: SideSwitchInference?
        let switchPlan: SideSwitchInference.FramePlan?
        if let switchInput {
            let switchModelURL = Bundle.main.url(forResource: "side-switch-c2570481c30d", withExtension: "json")!
            let model = try SideSwitchInference.cached(url: switchModelURL)
            switchModel = model
            switchPlan = try model.framePlan(input: switchInput, duration: media.duration)
        } else {
            switchModel = nil; switchPlan = nil
        }
        let switchCacheURL = cacheURL.deletingPathExtension().appendingPathExtension("switch.plist")
        var switchVisual: [Double]?
        var switchError: String?
        if let switchPlan, let data = try? Data(contentsOf: switchCacheURL),
           let saved = try? PropertyListDecoder().decode(SwitchCache.self, from: data),
           saved.schema == "ios-switch-bgr-area-sdr709-opencv412-v3", saved.plan == switchPlan,
           saved.visual.count == switchPlan.candidates.count * 22, saved.visual.allSatisfy(\.isFinite) { switchVisual = saved.visual }
        var cache = Cache(candidates: candidates)
        if joint.serving == nil, let data = try? Data(contentsOf: cacheURL), let saved = try? PropertyListDecoder().decode(Cache.self, from: data),
           saved.schema == cache.schema, saved.candidates == cache.candidates,
           saved.rawFeatures.count % ServingSideInference.columns == 0,
           saved.rawFeatures.count <= candidates.count * ServingSideInference.columns,
           saved.rawFeatures.allSatisfy(\.isFinite) { cache = saved }
        let completed = cache.rawFeatures.count / ServingSideInference.columns
        let pending = joint.serving == nil ? Array(candidates.dropFirst(completed)) : []
        let targets = try ServingSideInference.requestedTimestamps(candidates: pending, duration: media.duration)
        let switchTargets = switchVisual == nil ? switchPlan?.requestedTimes ?? [] : []
        if !targets.isEmpty || !switchTargets.isEmpty {
            let frames = try await SpecialistFrameDecoder.decode(url: url, media: media, roi: roi, servingTimes: targets, sideSwitchTimes: switchTargets) {
                progress($0 * 0.6, $1)
                stepProgress(.init(.servingSide, fraction: $0 * 0.68, detail: $1))
            }
            let encoder = PropertyListEncoder(); encoder.outputFormat = .binary
            if !pending.isEmpty {
                let pendingCount = pending.count
                let totalCandidates = candidates.count
                let extracted = try ServingSideFeatureExtractor.extractBatch(
                    candidates: pending,
                    duration: media.duration,
                    grayByTime: frames.servingGray
                ) { fraction, _ in
                    let done = min(pendingCount, max(1, Int((fraction * Double(pendingCount)).rounded())))
                    progress(0.6 + fraction * 0.25, "Serving side \(completed + done)/\(totalCandidates)")
                    stepProgress(.init(.servingSide, fraction: 0.68 + fraction * 0.30,
                                       detail: "Serve markers \(completed + done)/\(totalCandidates)"))
                }
                cache.rawFeatures += extracted
                try encoder.encode(cache).write(to: cacheURL, options: .atomic)
            }
            // Evaluate serves before emitting team-switch progress; overlap neural serving with side-switch extraction.
            stepProgress(.init(.servingSide, fraction: 0.99, detail: "Checking serve markers"))
            let serving: ServingSideOutput
            if let switchPlan, switchVisual == nil, rallyModel.isNeural, joint.serving == nil {
                let switchGate = SideSwitchProgressGate(progress: progress, stepProgress: stepProgress)
                let bgrByTime = frames.sideSwitchBGR
                let duration = media.duration
                let switchTask = Task<Swift.Result<[Double], Error>, Never> {
                    do {
                        let visual = try SideSwitchFeatureExtractor.visualFeatures(
                            plan: switchPlan,
                            duration: duration,
                            bgrByTime: bgrByTime
                        ) { fraction, detail in
                            switchGate.emit(fraction: fraction, detail: detail)
                        }
                        return .success(visual)
                    } catch {
                        return .failure(error)
                    }
                }
                do {
                    serving = try await evaluate(cache.rawFeatures)
                } catch {
                    switchTask.cancel()
                    _ = await switchTask.value
                    throw error
                }
                stepProgress(.init(.servingSide, fraction: 1, detail: "Serve markers ready"))
                progress(0.86, "Generating team-switch features")
                stepProgress(.init(.sideSwitch, fraction: 0, detail: "Generating team-switch features"))
                switchGate.open()
                let switchOutcome = await withTaskCancellationHandler {
                    await switchTask.value
                } onCancel: {
                    switchTask.cancel()
                }
                switch switchOutcome {
                case .success(let visual):
                    try Task.checkCancellation()
                    switchVisual = visual
                    do {
                        try encoder.encode(SwitchCache(plan: switchPlan, visual: visual)).write(to: switchCacheURL, options: .atomic)
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        switchError = "Team-switch features: \(error)"
                    }
                case .failure(let error):
                    if error is CancellationError { throw CancellationError() }
                    switchError = "Team-switch features: \(error)"
                }
            } else {
                serving = try await evaluate(cache.rawFeatures)
                stepProgress(.init(.servingSide, fraction: 1, detail: "Serve markers ready"))
                if let switchPlan, switchVisual == nil {
                    progress(0.86, "Generating team-switch features")
                    stepProgress(.init(.sideSwitch, fraction: 0, detail: "Generating team-switch features"))
                    do {
                        switchVisual = try SideSwitchFeatureExtractor.visualFeatures(plan: switchPlan, duration: media.duration, bgrByTime: frames.sideSwitchBGR) {
                            progress(0.86 + $0 * 0.14, $1)
                            stepProgress(.init(.sideSwitch, fraction: $0 * 0.98, detail: $1))
                        }
                        try encoder.encode(SwitchCache(plan: switchPlan, visual: switchVisual!)).write(to: switchCacheURL, options: .atomic)
                    } catch is CancellationError { throw CancellationError() }
                    catch { switchError = "Team-switch features: \(error)" }
                }
            }
            return try finish(serving: serving, switchModel: switchModel, switchPlan: switchPlan, switchInput: switchInput,
                              switchVisual: switchVisual, switchError: switchError, joint: joint, stepProgress: stepProgress)
        }
        let serving = try await evaluate(cache.rawFeatures)
        stepProgress(.init(.servingSide, fraction: 1, detail: "Serve markers ready"))
        return try finish(serving: serving, switchModel: switchModel, switchPlan: switchPlan, switchInput: switchInput,
                          switchVisual: switchVisual, switchError: switchError, joint: joint, stepProgress: stepProgress)
    }
    private static func finish(serving: ServingSideOutput, switchModel: SideSwitchInference?, switchPlan: SideSwitchInference.FramePlan?,
                               switchInput: SideSwitchAnalysisInput?, switchVisual: [Double]?, switchError: String?,
                               joint: JointScoreRuntime.Outputs, stepProgress: @Sendable (AnalysisProgressEvent) -> Void) throws -> Result {
        var switchError = switchError
        var switches = joint.switches
        if let switchModel, let switchPlan, let switchInput, switchVisual != nil || switchPlan.candidates.isEmpty {
            stepProgress(.init(.sideSwitch, fraction: 0.98, detail: "Checking team switches"))
            do { switches = try switchModel.evaluate(input: switchInput, plan: switchPlan, visualFeatures: switchVisual ?? []) }
            catch is CancellationError { throw CancellationError() }
            catch { switchError = "Team-switch inference: \(error)" }
        }
        if switchInput != nil || joint.switches != nil {
            stepProgress(.init(.sideSwitch, fraction: switchError == nil ? 1 : 0.98,
                               detail: switchError ?? "Team switches ready", failed: switchError != nil))
        }
        return Result(servingSide: serving, sideSwitch: switches, error: switchError, stageSeconds: joint.stageSeconds)
    }
}
