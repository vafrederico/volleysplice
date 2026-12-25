import Foundation

public enum ServingSide: String, Codable, Sendable { case near, far, review }
public enum ServingSideVerdict: String, Codable, Sendable { case near, far, review, notServe = "not-serve" }
public enum ServingSideDecisionSource: String, Codable, Sendable {
    case serveHead = "serve-head", productionRallyRecovery = "production-rally-recovery"
    case neuralRallyRecovery = "neural-rally-recovery", none
}
public enum ServingSideReviewReason: String, Codable, Sendable {
    case sideScore = "side-score", productionRallyRecovery = "production-rally-recovery", neuralRallyRecovery = "neural-rally-recovery"
}
public enum ScoreTeamId: String, Codable, Sendable { case team1 = "team-1", team2 = "team-2" }
public enum ServeMarkerOrigin: String, Codable, Sendable { case model, manual }
public enum ScorePointStatus: String, Codable, Sendable { case counted, ignored, review }
public enum SideSwitchCandidateKind: String, Codable, Sendable {
    case adjacentRallyBoundary = "adjacent-rally-boundary", internalDeadStatePeak = "internal-dead-state-peak"
}

public struct ServingSideCandidate: Codable, Equatable, Sendable {
    public var id: String
    public var anchor: Double
    public var intervalStart: Double
    public var intervalEnd: Double
    public var agreement: String?
    public var nearProbability: Double
    public var side: ServingSide
    public var verdict: ServingSideVerdict
    public var serveDecisionSource: ServingSideDecisionSource
    public var reviewReasons: [ServingSideReviewReason]
    // Retains the complete specialist evidence without running specialist inference.
    public var allLabelsV2Evidence: JSONValue?
    public var previousProductionEvidence: JSONValue?
    public init(id: String, anchor: Double, intervalStart: Double? = nil, intervalEnd: Double,
                agreement: String? = nil, nearProbability: Double = 0.5, side: ServingSide,
                verdict: ServingSideVerdict, serveDecisionSource: ServingSideDecisionSource = .none,
                reviewReasons: [ServingSideReviewReason] = [], allLabelsV2Evidence: JSONValue? = nil,
                previousProductionEvidence: JSONValue? = nil) {
        self.id = id; self.anchor = anchor; self.intervalStart = intervalStart ?? anchor; self.intervalEnd = intervalEnd
        self.agreement = agreement; self.nearProbability = nearProbability; self.side = side; self.verdict = verdict
        self.serveDecisionSource = serveDecisionSource; self.reviewReasons = reviewReasons
        self.allLabelsV2Evidence = allLabelsV2Evidence; self.previousProductionEvidence = previousProductionEvidence
    }

    /// A legacy serve-head miss must not hide a rally found independently by the neural model.
    /// Preserve the side estimate and weak evidence, but require human review before scoring.
    public func withNeuralRallyRecovery() -> ServingSideCandidate {
        guard agreement == "neural", verdict == .notServe else { return self }
        var value = self
        value.verdict = .review; value.serveDecisionSource = .neuralRallyRecovery
        if !value.reviewReasons.contains(.neuralRallyRecovery) { value.reviewReasons.append(.neuralRallyRecovery) }
        return value
    }
}
public struct ServingSideOutput: Codable, Equatable, Sendable {
    public var modelId = "serving-side-fixed-flight-v3"
    public var modelFingerprint = "85bc3325fbd43abba6ba3726ac091dc6a3a1eafc68d63d979cb2a7450eb49e06"
    public var featureVersion = "SERVSIDE237-FLIGHT"
    public var anchorContract = "merged-production-interval-start-v1"
    public var rows: Int
    public var columns = 237
    public var rawFeatures: [Double]
    public var candidates: [ServingSideCandidate]
    public init(candidates: [ServingSideCandidate], rawFeatures: [Double] = []) {
        self.candidates = candidates; self.rows = candidates.count; self.rawFeatures = rawFeatures
    }
}
public struct SideSwitchPrediction: Codable, Equatable, Sendable {
    public var id: String
    public var timestamp: Double
    public var probability: Double
    public var kind: SideSwitchCandidateKind
    public var sourceRangeIds: [String]
    public init(id: String, timestamp: Double, probability: Double, kind: SideSwitchCandidateKind,
                sourceRangeIds: [String] = []) {
        self.id = id; self.timestamp = timestamp; self.probability = probability
        self.kind = kind; self.sourceRangeIds = sourceRangeIds
    }
}
public struct SideSwitchOutput: Codable, Equatable, Sendable {
    public var modelId = "side-switch-hard-negative-mining-v1/union34-top2-x2"
    public var modelFingerprint = "sha256:c2570481c30dec62f56ac3284cd4028763ffd8e72a9ad07e9908fec10df387e3"
    public var featureVersion = "SIDE-SWITCH-UNION34-V1"
    public var candidateContract = "range-boundaries-dead-peaks-v1"
    public var rows: Int
    public var columns = 34
    public var features: [Double]
    public var candidates: [SideSwitchPrediction]
    public init(candidates: [SideSwitchPrediction], features: [Double] = []) {
        self.candidates = candidates; self.rows = candidates.count; self.features = features
    }
}

private func scoreMilliseconds(_ seconds: Double) throws -> Int64 {
    guard seconds.isFinite, seconds >= 0, seconds < Double(Int64.max) / 1000 - 1 else {
        throw ProjectError.invalid("Invalid score source timestamp")
    }
    return Int64(floor(seconds * 1000 + 0.5))
}
public struct ServeMarker: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var timestampMs: Int64
    public var side: ServingSide
    public var origin: ServeMarkerOrigin
    public var modelSide: ServingSide?
    public var ignorePreviousPoint: Bool
    public var rallyId: String?
    public init(id: String, timestampMs: Int64, side: ServingSide, origin: ServeMarkerOrigin = .manual,
                modelSide: ServingSide? = nil, ignorePreviousPoint: Bool = false, rallyId: String? = nil) {
        self.id = id; self.timestampMs = timestampMs; self.side = side; self.origin = origin
        self.modelSide = modelSide; self.ignorePreviousPoint = ignorePreviousPoint; self.rallyId = rallyId
    }
    enum CodingKeys: String, CodingKey { case id, timestamp, side, origin, modelSide, ignorePreviousPoint, rallyId }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        timestampMs = try scoreMilliseconds(c.decode(Double.self, forKey: .timestamp))
        side = try c.decode(ServingSide.self, forKey: .side); origin = try c.decode(ServeMarkerOrigin.self, forKey: .origin)
        modelSide = try c.decodeIfPresent(ServingSide.self, forKey: .modelSide)
        ignorePreviousPoint = try c.decode(Bool.self, forKey: .ignorePreviousPoint)
        rallyId = try c.decodeIfPresent(String.self, forKey: .rallyId)
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id); try c.encode(Double(timestampMs) / 1000, forKey: .timestamp)
        try c.encode(side, forKey: .side); try c.encode(origin, forKey: .origin)
        try c.encodeIfPresent(modelSide, forKey: .modelSide); try c.encode(ignorePreviousPoint, forKey: .ignorePreviousPoint)
        try c.encodeIfPresent(rallyId, forKey: .rallyId)
    }
}
public struct SideSwitchMarker: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var timestampMs: Int64
    public var origin: ServeMarkerOrigin
    public var modelConfidence: Double?
    public var modelEventId: String?
    public var rallyIds: [String]
    public init(id: String, timestampMs: Int64, origin: ServeMarkerOrigin = .manual,
                modelConfidence: Double? = nil, modelEventId: String? = nil, rallyIds: [String] = []) {
        self.id = id; self.timestampMs = timestampMs; self.origin = origin; self.modelConfidence = modelConfidence
        self.modelEventId = modelEventId; self.rallyIds = rallyIds
    }
    enum CodingKeys: String, CodingKey { case id, timestamp, origin, modelConfidence, modelEventId, rallyIds }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id); timestampMs = try scoreMilliseconds(c.decode(Double.self, forKey: .timestamp))
        origin = try c.decodeIfPresent(ServeMarkerOrigin.self, forKey: .origin) ?? .manual
        modelConfidence = try c.decodeIfPresent(Double.self, forKey: .modelConfidence)
        modelEventId = try c.decodeIfPresent(String.self, forKey: .modelEventId)
        rallyIds = try c.decodeIfPresent([String].self, forKey: .rallyIds) ?? []
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id); try c.encode(Double(timestampMs) / 1000, forKey: .timestamp)
        try c.encode(origin, forKey: .origin); try c.encodeIfPresent(modelConfidence, forKey: .modelConfidence)
        try c.encodeIfPresent(modelEventId, forKey: .modelEventId)
        if !rallyIds.isEmpty { try c.encode(rallyIds, forKey: .rallyIds) }
    }
}
public struct ScoreTracking: Codable, Equatable, Sendable {
    public var version = 3
    public var scoreChanges: [ScoreChange] = []
    public var enabled: Bool
    public var team1Name: String
    public var team2Name: String
    public var serveMarkers: [ServeMarker]
    public var sideSwitchMarkers: [SideSwitchMarker]
    public var removedModelMarkerIds: Set<String>
    public init(enabled: Bool = true, team1Name: String = "Team 1", team2Name: String = "Team 2",
                serveMarkers: [ServeMarker] = [], sideSwitchMarkers: [SideSwitchMarker] = [],
                removedModelMarkerIds: Set<String> = []) {
        self.enabled = enabled; self.team1Name = team1Name; self.team2Name = team2Name
        self.serveMarkers = serveMarkers; self.sideSwitchMarkers = sideSwitchMarkers; self.removedModelMarkerIds = removedModelMarkerIds
    }
    enum CodingKeys: String, CodingKey { case version, scoreChanges, enabled, team1Name, team2Name, serveMarkers, sideSwitchMarkers, removedModelMarkerIds }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        guard (1...3).contains(try c.decode(Int.self, forKey: .version)) else { throw ProjectError.invalid("Unsupported score schema") }
        scoreChanges = try c.decodeIfPresent([ScoreChange].self, forKey: .scoreChanges) ?? []
        enabled = try c.decode(Bool.self, forKey: .enabled)
        team1Name = try c.decode(String.self, forKey: .team1Name); team2Name = try c.decode(String.self, forKey: .team2Name)
        serveMarkers = try c.decode([ServeMarker].self, forKey: .serveMarkers)
        sideSwitchMarkers = try c.decode([SideSwitchMarker].self, forKey: .sideSwitchMarkers)
        let removed = try c.decodeIfPresent([String].self, forKey: .removedModelMarkerIds) ?? []
        guard Set(removed).count == removed.count else { throw ProjectError.invalid("Duplicate removed score marker IDs") }
        removedModelMarkerIds = Set(removed)
        try validate()
    }
    public func encode(to encoder: Encoder) throws {
        try validate()
        var c = encoder.container(keyedBy: CodingKeys.self)
        if !scoreChanges.isEmpty { try c.encode(scoreChanges, forKey: .scoreChanges) }
        try c.encode(version, forKey: .version); try c.encode(enabled, forKey: .enabled)
        try c.encode(team1Name, forKey: .team1Name); try c.encode(team2Name, forKey: .team2Name)
        try c.encode(serveMarkers, forKey: .serveMarkers); try c.encode(sideSwitchMarkers, forKey: .sideSwitchMarkers)
        try c.encode(removedModelMarkerIds.sorted(), forKey: .removedModelMarkerIds)
    }
    public func validate(durationMs: Int64 = .max) throws {
        func blank(_ text: String) -> Bool { text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let ids = serveMarkers.map(\.id) + sideSwitchMarkers.map(\.id)
        guard durationMs >= 0, Set(scoreChanges.map(\.id)).count == scoreChanges.count,
              Set(scoreChanges.map(\.timestampMs)).count == scoreChanges.count,
              scoreChanges.allSatisfy({ $0.valid(durationMs) }) else { throw ProjectError.invalid("Invalid score changes") }
        guard version == 3, durationMs >= 0, !blank(team1Name), !blank(team2Name), Set(ids).count == ids.count,
              Set(ids).isDisjoint(with: removedModelMarkerIds), !removedModelMarkerIds.contains(where: blank),
              serveMarkers.allSatisfy({ !blank($0.id) && (0...durationMs).contains($0.timestampMs) && !($0.rallyId.map(blank) ?? false) }),
              sideSwitchMarkers.allSatisfy({ !blank($0.id) && (0...durationMs).contains($0.timestampMs) &&
                  ($0.modelConfidence.map { $0.isFinite && (0...1).contains($0) } ?? true) &&
                  !($0.modelEventId.map(blank) ?? false) && !$0.rallyIds.contains(where: blank) && Set($0.rallyIds).count == $0.rallyIds.count }) else {
            throw ProjectError.invalid("Invalid score tracking state, source bounds or marker IDs")
        }
    }
    public static func fromJSON(_ value: JSONValue, durationMs: Int64 = .max) throws -> Self {
        let result = try JSONDecoder().decode(Self.self, from: JSONEncoder().encode(value))
        try result.validate(durationMs: durationMs); return result
    }
    public func jsonValue() throws -> JSONValue { try JSONDecoder().decode(JSONValue.self, from: JSONEncoder().encode(self)) }
}

public struct DerivedScorePoint: Equatable, Sendable {
    public var serveMarkerId: String
    public var timestampMs: Int64
    public var servingSide: ServingSide
    public var winnerTeamId: ScoreTeamId?
    public var status: ScorePointStatus
    public var team1ScoreAfter: Int
    public var team2ScoreAfter: Int
}
public struct DerivedScore: Equatable, Sendable {
    public var team1Score: Int
    public var team2Score: Int
    public var servingTeamId: ScoreTeamId?
    public var servingSide: ServingSide?
    public var points: [DerivedScorePoint]
    public var ignoredPointCount: Int
    public var reviewPointCount: Int
    public func jsonValue() -> JSONValue {
        .object(["team1Score": .number(Double(team1Score)), "team2Score": .number(Double(team2Score)),
                 "servingTeamId": servingTeamId.map { .string($0.rawValue) } ?? .null,
                 "servingSide": servingSide.map { .string($0.rawValue) } ?? .null,
                 "ignoredPointCount": .number(Double(ignoredPointCount)), "reviewPointCount": .number(Double(reviewPointCount)),
                 "points": .array(points.map { .object([
                    "serveMarkerId": .string($0.serveMarkerId), "timestamp": .number(Double($0.timestampMs) / 1000),
                    "servingSide": .string($0.servingSide.rawValue), "winnerTeamId": $0.winnerTeamId.map { .string($0.rawValue) } ?? .null,
                    "status": .string($0.status.rawValue), "team1ScoreAfter": .number(Double($0.team1ScoreAfter)),
                    "team2ScoreAfter": .number(Double($0.team2ScoreAfter))]) })])
    }
}
public struct ScoreRallyRange: Equatable, Sendable {
    public var coreStartMs: Int64, coreEndMs: Int64, keepStartMs: Int64, keepEndMs: Int64
    public init(coreStartMs: Int64, coreEndMs: Int64, keepStartMs: Int64, keepEndMs: Int64) {
        self.coreStartMs = coreStartMs; self.coreEndMs = coreEndMs; self.keepStartMs = keepStartMs; self.keepEndMs = keepEndMs
    }
}
public typealias ScoreMergedRange = TimeRange

public enum ScoreReducer {
    static func serveOrder(_ a: ServeMarker, _ b: ServeMarker) -> Bool { (a.timestampMs, a.id) < (b.timestampMs, b.id) }
    static func switchOrder(_ a: SideSwitchMarker, _ b: SideSwitchMarker) -> Bool { (a.timestampMs, a.id) < (b.timestampMs, b.id) }
    public static func seedModelMarkers(_ current: ScoreTracking, output: ServingSideOutput?,
                                       sideSwitchOutput: SideSwitchOutput? = nil, sideSwitchEnabled: Bool = true) throws -> ScoreTracking {
        if output == nil && sideSwitchOutput == nil && sideSwitchEnabled { return current }
        var existingByRally: [String: ServeMarker] = [:]
        for marker in current.serveMarkers { if let id = marker.rallyId { existingByRally[id] = marker } }
        var tracking = current
        if output != nil { tracking.serveMarkers.removeAll { $0.origin != .manual } }
        for storedCandidate in output?.candidates ?? [] {
            let candidate = storedCandidate.withNeuralRallyRecovery()
            let id = "serve-\(candidate.id)", existing = existingByRally[candidate.id]
            let corrected = existing?.modelSide != nil && existing?.side != existing?.modelSide
            if existing?.origin == .manual || (candidate.verdict == .notServe && !corrected) { continue }
            let modelSide: ServingSide = (candidate.verdict == .near || candidate.verdict == .far) ? candidate.side : .review
            if usedIds(tracking).contains(id) { continue }
            tracking.serveMarkers.append(.init(id: id, timestampMs: try scoreMilliseconds(candidate.anchor),
                side: corrected ? existing!.side : modelSide, origin: .model, modelSide: modelSide,
                ignorePreviousPoint: existing?.ignorePreviousPoint ?? false, rallyId: candidate.id))
            tracking.serveMarkers.sort(by: serveOrder)
        }
        if !sideSwitchEnabled { tracking.sideSwitchMarkers.removeAll { $0.origin != .manual } }
        else if let sideSwitchOutput {
            tracking.sideSwitchMarkers.removeAll { $0.origin != .manual }
            for candidate in sideSwitchOutput.candidates {
                let id = "switch-\(candidate.id)"
                if usedIds(tracking).contains(id) { continue }
                var rallyIds: [String] = []
                for source in candidate.sourceRangeIds where !rallyIds.contains(source) { rallyIds.append(source) }
                tracking.sideSwitchMarkers.append(.init(id: id, timestampMs: try scoreMilliseconds(candidate.timestamp),
                    origin: .model, modelConfidence: candidate.probability, modelEventId: candidate.id, rallyIds: rallyIds))
                tracking.sideSwitchMarkers.sort(by: switchOrder)
            }
        }
        try tracking.validate(); return tracking
    }
    public static func visibleTracking(_ tracking: ScoreTracking, ignoredIntervals: [IgnoredSourceInterval], excludedRallyIds: Set<String>) -> ScoreTracking {
        var value = tracking
        value.serveMarkers.removeAll { marker in ignoredIntervals.contains { marker.timestampMs >= $0.startMs && marker.timestampMs < $0.endMs }
            || (marker.rallyId.map { excludedRallyIds.contains($0) } ?? false) }
        value.sideSwitchMarkers.removeAll { marker in ignoredIntervals.contains { marker.timestampMs >= $0.startMs && marker.timestampMs < $0.endMs } }
        return value
    }
    public static func teamForServingSide(_ side: ServingSide, sideSwitchCount: Int) -> ScoreTeamId? {
        let switched = sideSwitchCount % 2 != 0
        switch side { case .near: return switched ? .team2 : .team1; case .far: return switched ? .team1 : .team2; case .review: return nil }
    }
    public static func deriveAt(_ tracking: ScoreTracking, sourceTimestampMs: Int64 = .max) -> DerivedScore {
        let context = tracking.context(at: sourceTimestampMs)
        let start = context.sides
        let lower = start?.timestampMs ?? 0
        let corrections = tracking.scoreChanges.filter {
            $0.kind == .correction && $0.timestampMs >= lower && $0.timestampMs <= sourceTimestampMs
        }.sorted { $0.timestampMs < $1.timestampMs }
        let serves = tracking.serveMarkers.sorted(by: serveOrder).filter {
            $0.timestampMs >= lower && $0.timestampMs <= max(0, sourceTimestampMs)
        }
        let switches = tracking.sideSwitchMarkers.filter { $0.timestampMs > (start?.timestampMs ?? -1) }.sorted(by: switchOrder)
        var switchIndex = 0, correctionIndex = 0
        var change = start
        var firstServe = true
        var score = DerivedScore(team1Score: start?.team1Score ?? 0, team2Score: start?.team2Score ?? 0,
                                 points: [], ignoredPointCount: 0, reviewPointCount: 0)
        // Corrections replace totals, never the real point history within this set.
        func applyCorrections(through timestampMs: Int64) {
            while correctionIndex < corrections.count, corrections[correctionIndex].timestampMs <= timestampMs {
                let correction = corrections[correctionIndex]
                change = correction
                score.team1Score = correction.team1Score
                score.team2Score = correction.team2Score
                score.servingSide = nil
                score.servingTeamId = nil
                firstServe = true
                correctionIndex += 1
            }
        }
        for serve in serves {
            applyCorrections(through: serve.timestampMs)
            while switchIndex < switches.count && switches[switchIndex].timestampMs <= serve.timestampMs { switchIndex += 1 }
            score.servingSide = serve.side
            score.servingTeamId = teamForServingSide(serve.side, sideSwitchCount: switchIndex + (start?.nearTeam ?? 1) - 1)
            if firstServe {
                firstServe = false
                // The boundary rally may have been excluded. In that case its successor still earns a point.
                if change == nil || change?.timestampMs == 0 || serve.timestampMs == change?.timestampMs ||
                    change?.rallyId == nil || serve.rallyId == nil || serve.rallyId == change?.rallyId { continue }
            }
            let status: ScorePointStatus
            if serve.ignorePreviousPoint { status = .ignored; score.ignoredPointCount += 1 }
            else if score.servingTeamId == nil { status = .review; score.reviewPointCount += 1 }
            else { status = .counted; if score.servingTeamId == .team1 { score.team1Score += 1 } else { score.team2Score += 1 } }
            score.points.append(.init(serveMarkerId: serve.id, timestampMs: serve.timestampMs, servingSide: serve.side,
                                      winnerTeamId: score.servingTeamId, status: status,
                                      team1ScoreAfter: score.team1Score, team2ScoreAfter: score.team2Score))
        }
        applyCorrections(through: sourceTimestampMs)
        return score
    }
    public static func scoreBoundaryTimestamp(_ playbackTimestampMs: Int64, rallyRanges: [ScoreRallyRange],
                                               tracking: ScoreTracking, mergedRanges: [ScoreMergedRange] = []) -> Int64 {
        let timestamp = max(0, playbackTimestampMs), serves = (tracking.serveMarkers.map(\.timestampMs) + tracking.scoreChanges.map(\.timestampMs)).sorted()
        guard let range = rallyRanges.filter({ timestamp >= $0.keepStartMs && timestamp < $0.coreStartMs }).min(by: { $0.coreStartMs < $1.coreStartMs }) else { return timestamp }
        if tracking.scoreChanges.contains(where: { $0.timestampMs == range.coreStartMs }) {
            // A joined interval can contain the next rally's padding while the previous rally is still live.
            if rallyRanges.contains(where: { $0.coreStartMs <= timestamp && timestamp < $0.coreEndMs }) { return timestamp }
            return range.coreStartMs
        }
        let inPadding = serves.filter { $0 >= range.keepStartMs && $0 < range.coreStartMs }
        if inPadding.contains(where: { $0 <= timestamp }) { return timestamp }
        return inPadding.first ?? serves.first { $0 >= timestamp && $0 < range.coreEndMs } ?? timestamp
    }
    private static func usedIds(_ tracking: ScoreTracking) -> Set<String> {
        Set(tracking.serveMarkers.map(\.id) + tracking.sideSwitchMarkers.map(\.id)).union(tracking.removedModelMarkerIds)
    }
    public static func nextMarkerId(prefix: String, tracking: ScoreTracking) -> String {
        let used = usedIds(tracking)
        for index in 1..<10_000 { let id = String(format: "%@%03d", prefix, index); if !used.contains(id) { return id } }
        return prefix + String(Int64(Date().timeIntervalSince1970 * 1000))
    }
    public static func addServe(_ tracking: ScoreTracking, timestampMs: Int64, side: ServingSide, rallyId: String? = nil) -> ScoreTracking {
        guard timestampMs >= 0 else { return tracking }; var result = tracking
        result.serveMarkers.append(.init(id: nextMarkerId(prefix: "S", tracking: tracking), timestampMs: timestampMs, side: side, rallyId: rallyId))
        result.serveMarkers.sort(by: serveOrder); return result
    }
    public static func addSideSwitch(_ tracking: ScoreTracking, timestampMs: Int64, rallyId: String? = nil) -> ScoreTracking {
        guard timestampMs >= 0 else { return tracking }; var result = tracking
        result.sideSwitchMarkers.append(.init(id: nextMarkerId(prefix: "X", tracking: tracking), timestampMs: timestampMs,
                                              rallyIds: rallyId.map { [$0] } ?? []))
        result.sideSwitchMarkers.sort(by: switchOrder); return result
    }
    public static func removeServe(_ tracking: ScoreTracking, markerId: String) -> ScoreTracking {
        var result = tracking
        guard let marker = tracking.serveMarkers.first(where: { $0.id == markerId }) else { return result }
        result.serveMarkers.removeAll { $0.id == markerId }
        if marker.origin == .model { result.removedModelMarkerIds.insert(markerId) }
        if let id = marker.rallyId, !result.serveMarkers.contains(where: { $0.rallyId == id }) {
            result.removedModelMarkerIds.insert("serve-\(id)")
        }
        return result
    }
    public static func removeSideSwitch(_ tracking: ScoreTracking, markerId: String) -> ScoreTracking {
        var result = tracking
        if tracking.sideSwitchMarkers.first(where: { $0.id == markerId })?.origin == .model { result.removedModelMarkerIds.insert(markerId) }
        result.sideSwitchMarkers.removeAll { $0.id == markerId }; return result
    }
}

public struct BoardStyle: Codable, Equatable, Sendable {
    public var rows = 1
    public var size = 100
    public var showSets = true
    public var colors = ["#d9342b", "#ffffff", "#2367c9", "#ffffff", "#20292b", "#ffffff", "#ffffff", "#121517"]
    public init() {}
    public func lowContrast(pair: Int) -> Bool {
        func luminance(_ hex: String) -> Double {
            let rgb = UInt32(hex.dropFirst(), radix: 16) ?? 0
            func channel(_ shift: Int) -> Double {
                let c = Double((rgb >> shift) & 255) / 255
                return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
            }
            return 0.2126 * channel(16) + 0.7152 * channel(8) + 0.0722 * channel(0)
        }
        guard (0..<4).contains(pair), colors.count == 8 else { return true }
        let a = luminance(colors[pair * 2]), b = luminance(colors[pair * 2 + 1])
        return (max(a, b) + 0.05) / (min(a, b) + 0.05) < 4.5
    }
    var valid: Bool {
        (1...2).contains(rows) && (75...160).contains(size) && size % 5 == 0 && colors.count == 8 &&
            colors.allSatisfy { $0.count == 7 && $0.first == "#" && $0.dropFirst().allSatisfy { $0.isHexDigit } }
    }
}

/// Only these fields follow the user to future projects and matches. Reading an
/// existing match always uses its saved style, regardless of device preferences.
struct BoardStyleDefaults: Codable, Equatable {
    static let key = "scoreboard.appearance.v1"
    private let rows: Int
    private let size: Int
    private let colors: [String]

    private init(_ style: BoardStyle) {
        rows = style.rows
        size = style.size
        colors = style.colors
    }

    static func load(from defaults: UserDefaults = .standard) -> BoardStyle {
        guard let data = defaults.data(forKey: key),
              let stored = try? JSONDecoder().decode(Self.self, from: data) else { return BoardStyle() }
        var style = BoardStyle()
        style.rows = stored.rows
        style.size = stored.size
        style.colors = stored.colors
        return style.valid ? style : BoardStyle()
    }

    static func apply(_ style: BoardStyle, replacing original: BoardStyle, reset: Bool = false,
                      in defaults: UserDefaults = .standard) {
        let next = Self(style)
        guard style.valid, reset || next != Self(original) else { return }
        if next == Self(BoardStyle()) {
            defaults.removeObject(forKey: key)
        } else if let data = try? JSONEncoder().encode(next) {
            defaults.set(data, forKey: key)
        }
    }

    static func newProject(enabled: Bool, from defaults: UserDefaults = .standard) -> ScoreTracking {
        let tracking = ScoreTracking(enabled: enabled)
        let style = load(from: defaults)
        guard style != BoardStyle() else { return tracking }
        var opening = tracking.context(at: 0).match
        opening.style = style
        return tracking.replacing(opening)
    }
}

public struct ScoreChange: Codable, Identifiable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable { case match, set, correction }
    public var id: String
    public var timestamp: Double
    public var timestampMs: Int64 { (try? scoreMilliseconds(timestamp)) ?? -1 }
    public var kind: Kind
    public var rallyId: String?
    public var team1Score = 0, team2Score = 0
    public var nearTeam: Int?
    public var winner: Int?
    public var trackSets: Bool?
    public var team1Sets: Int?, team2Sets: Int?
    public var team1Name: String?, team2Name: String?
    public var style: BoardStyle?

    public init(id: String = UUID().uuidString, at: Int64, kind: Kind, rallyId: String? = nil) {
        self.id = id
        self.timestamp = Double(at) / 1000
        self.kind = kind
        self.rallyId = rallyId
        if kind != .correction { nearTeam = 1; trackSets = kind == .set }
        if kind == .match { team1Sets = 0; team2Sets = 0 }
    }
    public var label: String {
        switch kind {
        case .match: return (team1Name ?? "") + " vs " + (team2Name ?? "") + " · \(team1Score)–\(team2Score)"
        case .set: return "New set · \(team1Score)–\(team2Score)"
        case .correction: return "Correction · \(team1Score)–\(team2Score)"
        }
    }
    func valid(_ duration: Int64) -> Bool {
        guard !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              rallyId?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != true,
              (0...duration).contains(timestampMs),
              [team1Score, team2Score].allSatisfy({ (0...9999).contains($0) }), style?.valid != false else { return false }
        if kind == .correction { return true }
        guard (1...2).contains(nearTeam ?? 0), trackSets != nil else { return false }
        if kind == .set { return (0...2).contains(winner ?? -1) }
        return [team1Name, team2Name].allSatisfy { $0?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false } &&
            [team1Sets,team2Sets].allSatisfy { (0...9999).contains($0 ?? -1) }
    }
}

public struct ScoreContext: Sendable {
    public var match: ScoreChange
    public var latest: ScoreChange?
    public var sides: ScoreChange?
    public var set = 1
    public var wins = [0,0]
    public var nearTeam = 1
    public var laterSetTracksWins = false
    public var trackSets: Bool { sides?.trackSets == true || laterSetTracksWins }
    public var style: BoardStyle { match.style ?? BoardStyle() }
}

extension ScoreTracking {
    public func context(at ms: Int64) -> ScoreContext {
        var first = ScoreChange(id:"start", at:0, kind:.match)
        first.team1Name = team1Name; first.team2Name = team2Name
        var state = ScoreContext(match:first)
        for c in scoreChanges.sorted(by: { $0.timestampMs < $1.timestampMs }) {
            // A tracked set makes the set column available earlier in this match.
            // Only the display flag looks ahead. Wins, scores and sides stay chronological.
            if c.timestampMs > ms {
                if c.kind == .match { break }
                if c.kind == .set && c.trackSets == true {
                    state.laterSetTracksWins = true
                    break
                }
                continue
            }
            state.latest = c
            if c.kind == .correction { continue }
            state.sides = c
            if c.kind == .match {
                state.match = c
                state.wins = [c.team1Sets ?? 0, c.team2Sets ?? 0]
                state.set = 1 + state.wins.reduce(0,+)
            } else {
                if let winner = c.winner, (1...2).contains(winner) { state.wins[winner - 1] += 1 }
                state.set += 1
            }
        }
        let flips = sideSwitchMarkers.filter { $0.timestampMs > (state.sides?.timestampMs ?? -1) && $0.timestampMs <= ms }.count
        state.nearTeam = 1 + ((state.sides?.nearTeam ?? 1) - 1 + flips) % 2
        return state
    }

    public func replacing(_ c: ScoreChange) -> Self {
        var result = self
        result.scoreChanges.removeAll { $0.id == c.id || $0.timestampMs == c.timestampMs }
        result.scoreChanges.append(c)
        result.scoreChanges.sort { $0.timestampMs < $1.timestampMs }
        if c.timestampMs == 0 {
            result.team1Name = c.team1Name ?? team1Name
            result.team2Name = c.team2Name ?? team2Name
        }
        return result
    }
}
