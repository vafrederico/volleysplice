import Foundation
import XCTest
@testable import VolleyCore

final class JointServingModelTests: XCTestCase {
    private func head(_ name: String) throws -> Data {
        let fixtures = ProcessInfo.processInfo.environment["VOLLEY_FIXTURES"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .deletingLastPathComponent().appendingPathComponent("Fixtures")
        return try Data(contentsOf: fixtures.appendingPathComponent("serving-models/joint-v1/\(name).bin"))
    }

    /// Synthetic projected trajectories shared with the Android and Python tests.
    private func arc(_ anchor: Int, _ depth: Double) -> [Int: [Float]] {
        var peaks: [Int: [Float]] = [:]
        for tick in (anchor - 5)...(anchor + 20) {
            let t = Double(tick - anchor - 6)
            var values = [Float](repeating: 0, count: 36)
            if abs(t) <= 7 {
                values[0] = Float(580 - 14 * t / (1 + depth * t))
                values[1] = Float(170 + 2 * t * t / (1 + depth * t))
                values[2] = 0.68
            }
            peaks[tick] = values
        }
        return peaks
    }

    func testBothHeadsAndMissingEvidenceMatchReference() throws {
        let peaks = arc(50, 0.06).merging(arc(150, -0.06)) { p, _ in p }
        let result = try JointServingModel.predict(
            people: [], sampleCount: 60, gridStart: 0, starts: [5, 15, 25], peaks: peaks,
            start: 0, end: 30, primary: head("primary"), fallback: head("shift-primary-late")
        )
        let raw = result.rawFeatures
        XCTAssertEqual(raw.count, 3 * 470)
        XCTAssertEqual(raw[289], 0.6718339920043945, accuracy: 1e-7)
        XCTAssertEqual(raw[380], 0.4757324755191803, accuracy: 1e-7)
        XCTAssertEqual(raw[2 * 470 + 288], 1)
        XCTAssertEqual(raw[2 * 470 + 379], 1)
        let expected = [0.9388401106692107, 0.2876885605888901, 0.22872407515141557]
        for (actual, reference) in zip(result.near, expected) { XCTAssertEqual(actual, reference, accuracy: 1e-8) }
        XCTAssertEqual(result.accepted, [true, false, false])
    }

    func testTripletContextAndGaps() throws {
        let peaks = arc(50, 0.06)
        var missing = [Double](repeating: 0, count: 91)
        missing[0] = 1
        func row(_ input: [Int: [Float]], _ t: Double = 5) throws -> [Double] {
            try JointTrajectory.primary.row(anchor: t, peaks: input, start: 0, end: 10)
        }
        XCTAssertEqual(try JointTrajectory.primary.row(anchor: 5, peaks: peaks, start: 5, end: 5.2), missing)
        XCTAssertEqual(try row(peaks.filter { $0.key != 50 }), missing)
        XCTAssertEqual(try row(peaks.filter { $0.key < 56 }), try row(peaks.filter { $0.key != 56 }))
        XCTAssertEqual(try row(peaks), try row(peaks, 5.05))
        var bad = peaks
        bad[50] = []
        XCTAssertThrowsError(try row(bad))
    }

    func testFormationUsesEarlierTickForTiesAndCountsEmptyFrames() throws {
        let players = [10.0, 10.5, 12, 12.5].map {
            PlayerSwitch.Person(time: $0, top: 200, bottom: 400, confidence: 0.75, left: 420, right: 540)
        }
        let row = try JointFormation.rows(players, starts: [12.25], sampleCount: 11, gridStart: 10, start: 10, end: 15.5)[0]
        XCTAssertEqual(row.count, 288)
        XCTAssertEqual(row[0], 1)
        XCTAssertEqual(row[36], 1.0 / 3, accuracy: 1e-7)
        XCTAssertEqual(row[72], 1.0 / 3, accuracy: 1e-7)
        XCTAssertEqual(row[108], 0)
        XCTAssertEqual(row[144], -2.0 / 3, accuracy: 1e-7)
        XCTAssertEqual(row[1], 0.75)
        XCTAssertEqual(row[9], 0)
        let clipped = try JointFormation.rows(players, starts: [12.25], sampleCount: 11, gridStart: 10, start: 10.1, end: 12.5)[0]
        XCTAssertEqual(clipped[0], 0)
        XCTAssertEqual(clipped[36], 1.0 / 3, accuracy: 1e-7)
        XCTAssertEqual(clipped[72], 0)
        XCTAssertThrowsError(try JointFormation.rows(players.reversed(), starts: [12], sampleCount: 11, gridStart: 10, start: 10, end: 15))
    }

    func testSecondWindowOnlyReplacesAReviewWhenConfident() {
        let a = JointServingModel.primaryCutoff, b = JointServingModel.fallbackCutoff
        let result = JointServingModel.combine(raw: [], primary: [a, 0.45, 0.55, 0.20], fallback: [0.01, b, 0.02, b - 0.001])
        XCTAssertEqual(result.near, [a, b, 0.02, 0.20])
        XCTAssertEqual(result.accepted, [true, true, true, false])
        XCTAssertEqual(JointServingModel.midrank([-0.0, 0.0, 1, 3], 0), -0.25)
        XCTAssertEqual(JointServingModel.midrank([1], 1), 0)
    }

    func testBadModelAndCancellationThrow() throws {
        let row = [Double](repeating: 0, count: 470)
        let primary = try head("primary"), fallback = try head("shift-primary-late")
        XCTAssertThrowsError(try JointServingModel.score(raw: row, primary: Data(), fallback: fallback))
        XCTAssertThrowsError(try JointServingModel.score(raw: row, primary: Data(count: primary.count), fallback: fallback))
        XCTAssertThrowsError(try JointServingModel.score(raw: row, primary: primary, fallback: fallback, cancelled: { true })) {
            XCTAssertTrue($0 is CancellationError)
        }
    }

    func testGateReviewCacheAndFeedbackIdentity() throws {
        let starts = [1.0, 4.0, 7.0]
        let ranges = starts.map { Interval(start: $0, end: $0 + 2, confidence: 1, agreement: "neural") }
        let candidates = try ServingSideInference.candidates(ranges: ranges)
        func head(_ id: String) -> ProductionServeOutput {
            .init(modelId: id, times: starts, probabilities: [0.1, 0.99, 0.99])
        }
        let prediction = JointServingModel.Prediction(rawFeatures: [Double](repeating: 0, count: 3 * 470),
                                                      near: [0.99, 0.49, 0.04], accepted: [true, false, true])
        var result = try JointScoreInference.serving(candidates: candidates, prediction: prediction,
            allLabelsV2: head("model-1ca43e38eefc"), previousProduction: head("model-9c92b8e9333f"))
        XCTAssertEqual(result.columns, 470)
        XCTAssertEqual(result.candidates.map(\.verdict), [.review, .review, .far])
        XCTAssertEqual(result.candidates[0].reviewReasons, [.neuralRallyRecovery])
        XCTAssertEqual(result.candidates[1].reviewReasons, [.sideScore])
        XCTAssertEqual(result.candidates[1].side, .far)
        XCTAssertEqual(try JSONDecoder().decode(ServingSideOutput.self, from: JSONEncoder().encode(result)), result)
        XCTAssertTrue(ServingSideInference.isReusable(result, ranges: ranges))
        result.modelFingerprint = ServingSideInference.fingerprint
        XCTAssertFalse(ServingSideInference.isReusable(result, ranges: ranges))
        result.modelFingerprint = JointServingModel.modelFingerprint
        result.columns = 237
        XCTAssertFalse(ServingSideInference.isReusable(result, ranges: ranges))
    }

    func testArchivePreservesBothMatricesAndRejectsMixedContracts() throws {
        let cuts = [EditableCut(id: "R001", coreStartMs: 1000, coreEndMs: 3000, confidence: 0.9)]
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: cuts)
        func features(_ width: Int) throws -> JSONValue {
            let values = try FeedbackNumericArray([Double](repeating: 0, count: width), shape: [1, width])
            return .object(["rows": .number(1), "columns": .number(Double(width)), "values": try values.json])
        }
        var inference = ProjectArchive.initialInference(ranges: cuts)
        inference["servingSide"] = .object([
            "modelId": .string(JointServingModel.modelID), "modelFingerprint": .string(JointServingModel.modelFingerprint),
            "featureVersion": .string(JointServingModel.featureVersion), "anchorContract": .string(ServingSideInference.anchorContract),
            "features": try features(470), "candidates": .array([.object(["id": .string("R001")])])
        ])
        inference["sideSwitch"] = .object([
            "modelId": .string(PlayerSwitch.modelID), "modelFingerprint": .string(PlayerSwitch.modelFingerprint),
            "featureVersion": .string(PlayerSwitch.featureVersion), "candidateContract": .string(PlayerSwitch.candidateContract),
            "features": try features(8), "candidates": .array([])
        ])
        let source = ProjectArchive.source(projectId: "fixture", name: "synthetic.mp4", sizeBytes: 100,
                                           lastModifiedMs: 0, duration: 10, width: 1920, height: 1080)
        let bundle = try ProjectArchive.create(source: source, initialInference: inference, draft: draft, analysis: nil)
        let imported = try ProjectArchive.importBundle(bundle)
        XCTAssertEqual(imported.feedback?["initialInference"]?["servingSide"], inference["servingSide"])
        XCTAssertEqual(imported.feedback?["initialInference"]?["sideSwitch"], inference["sideSwitch"])
        var bad = bundle
        bad["initialInference"]?["servingSide"]?["features"] = try features(237)
        XCTAssertThrowsError(try ProjectArchive.importBundle(bad))
        bad = bundle
        bad["initialInference"]?["servingSide"]?["modelId"] = .string(ServingSideInference.modelId)
        bad["initialInference"]?["servingSide"]?["featureVersion"] = .string(ServingSideInference.featureVersion)
        XCTAssertThrowsError(try ProjectArchive.importBundle(bad))
        bad = bundle
        bad["initialInference"]?["sideSwitch"]?["features"] = try features(34)
        XCTAssertThrowsError(try ProjectArchive.importBundle(bad))
    }
}
