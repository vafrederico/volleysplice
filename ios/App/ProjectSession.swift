import Foundation

enum ProjectSession {
    static func create(sourceURL: URL, result: AnalysisResult) throws -> ProjectDocument {
        guard let rallyModel = result.rallyModel, rallyModel.isNeural else { throw ProjectError.invalid("Missing rally model") }
        let window = try AnalysisWindowBounds.normalize(start: result.start, end: result.end, duration: result.media.duration)
        let cuts = result.intervals.enumerated().map { index, interval in
            EditableCut(id: String(format: "R%03d", index + 1), coreStartMs: ms(interval.start), coreEndMs: ms(interval.end),
                        confidence: interval.confidence, agreement: interval.agreement)
        }
        var draft = EditorMath.newDraft(ranges: cuts, durationMs: ms(result.media.duration), gameWindow: window, sourceRevision: result.cacheIdentity)
        draft.selectedSuppressionPolicy = "none"
        var tracking = BoardStyleDefaults.newProject(enabled: result.servingSide != nil)
        if let serving = result.servingSide {
            tracking = try ScoreReducer.seedModelMarkers(tracking, output: serving, sideSwitchOutput: result.sideSwitch)
        }
        tracking = RecordingTimeline.seed(tracking, sections: try RecordingTimeline.sections(sourceURL), cuts: draft.cuts, window: window)
        draft.scoreTracking = try tracking.jsonValue()
        var project = ProjectDocument(sourceName: sourceURL.lastPathComponent, durationMs: ms(result.media.duration), gameWindow: window, draft: draft)
        let properties = try sourceURL.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        var source = ProjectArchive.source(projectId: project.id, name: sourceURL.lastPathComponent,
            sizeBytes: Int64(properties.fileSize ?? 0), lastModifiedMs: Int64((properties.contentModificationDate?.timeIntervalSince1970 ?? 0) * 1000),
            fingerprint: try ProjectArchive.sampledFingerprint(url: sourceURL), duration: result.media.duration,
            width: result.media.width, height: result.media.height, rotation: result.media.rotation,
            videoCodec: result.media.videoCodec ?? "unknown", audioCodec: result.media.audioCodec,
            gameWindow: window, roi: [result.roi.x, result.roi.y, result.roi.width, result.roi.height], rallyModel: rallyModel)
        if let list = try RecordingTimeline.manifest(sourceURL) { source["recordings"] = list }
        var inference = ProjectArchive.initialInference(ranges: draft.cuts, rallyModel: rallyModel)
        if let scores = result.neuralScores {
            guard scores.modelId == rallyModel.modelId else { throw ProjectError.invalid("Neural scores belong to a different rally model") }
            inference["neuralScores"] = try ProjectArchive.neuralScoresJSON(scores)
        } else { throw ProjectError.invalid("Neural rally scores are missing") }
        if let serving = result.servingSide { inference["servingSide"] = try servingFeedback(serving) }
        if let switches = result.sideSwitch { inference["sideSwitch"] = try switchFeedback(switches) }
        let analysis = FeedbackAnalysis(timestamps: result.times, baseFeatures: result.base, featureNames: FeatureSchema.base,
            rallyProbabilities: result.allLabels.rallyProbabilities, serveProbabilities: result.allLabels.serveProbabilities,
            deadStateProbabilities: result.allLabels.deadStateProbabilities)
        project.feedback = try ProjectArchive.create(source: source, initialInference: inference, draft: draft, analysis: analysis)
        if let error = result.scoreError { project.feedback?["scorePreparationError"] = .string(error) }
        return project
    }
    static func switchFeedback(_ output: SideSwitchOutput) throws -> JSONValue {
        .object(["modelId": .string(output.modelId), "modelFingerprint": .string(output.modelFingerprint),
            "featureVersion": .string(output.featureVersion), "candidateContract": .string(output.candidateContract),
            "features": .object(["rows": .number(Double(output.rows)), "columns": .number(Double(output.columns)),
                                  "values": try FeedbackNumericArray(output.features, shape: [output.rows, output.columns]).json]),
            "candidates": .array(output.candidates.map { value in
                .object(["id": .string(value.id), "timestamp": .number(value.timestamp), "probability": .number(value.probability),
                         "kind": .string(value.kind.rawValue), "sourceRangeIds": .array(value.sourceRangeIds.map(JSONValue.string))])
            })])
    }
    static func servingFeedback(_ output: ServingSideOutput) throws -> JSONValue {
        .object([
            "modelId": .string(output.modelId), "modelFingerprint": .string(output.modelFingerprint),
            "featureVersion": .string(output.featureVersion), "anchorContract": .string(output.anchorContract),
            "features": .object(["rows": .number(Double(output.rows)), "columns": .number(Double(output.columns)),
                                  "values": try FeedbackNumericArray(output.rawFeatures, shape: [output.rows, output.columns]).json]),
            "candidates": .array(output.candidates.map { candidate in
                var interval: JSONValue = .object(["start": .number(candidate.intervalStart), "end": .number(candidate.intervalEnd)])
                if let agreement = candidate.agreement { interval["agreement"] = .string(agreement) }
                return .object(["id": .string(candidate.id), "anchor": .number(candidate.anchor), "interval": interval,
                    "nearProbability": .number(candidate.nearProbability), "side": .string(candidate.side.rawValue),
                    "verdict": .string(candidate.verdict.rawValue), "serveDecisionSource": .string(candidate.serveDecisionSource.rawValue),
                    "reviewReasons": .array(candidate.reviewReasons.map { .string($0.rawValue) }),
                    "serveEvidence": .object(["allLabelsV2": candidate.allLabelsV2Evidence ?? .null,
                                              "previousProduction": candidate.previousProductionEvidence ?? .null])])
            })])
    }
    static func ms(_ seconds: Double) -> Int64 { Int64(floor(seconds * 1000 + 0.5)) }
}
