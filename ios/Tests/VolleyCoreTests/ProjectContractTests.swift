import Foundation
import XCTest
@testable import VolleyCore

final class ProjectContractTests: XCTestCase {
    private func explicitGroupFixture() throws -> JSONValue {
        let fixtures = ProcessInfo.processInfo.environment["VOLLEY_FIXTURES"].map { URL(fileURLWithPath: $0) } ??
            URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .deletingLastPathComponent().appendingPathComponent("Fixtures")
        return try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: fixtures.appendingPathComponent("explicit-rally-groups.json")))
    }
    func testSharedExplicitGroupArchiveFixtureRoundTripResetAndInvalidTokens() throws {
        let fixture = try explicitGroupFixture()
        var archive = try bundle()
        archive["source"]?["media"]?["duration"] = .number(40)
        archive["source"]?["gameWindow"]?["end"] = .number(40)
        archive["corrections"]?["correctedRanges"] = fixture["correctedRanges"]
        let imported = try ProjectArchive.importBundle(archive)
        let expected = try XCTUnwrap(fixture["correctedRanges"]?.array)
        XCTAssertEqual(imported.draft.cuts.map(\.editableGroupId), expected.map { $0["editableGroupId"]?.string })
        XCTAssertEqual(EditorPresentation(draft: imported.draft, suggestions: [], bounds: imported.gameWindow,
            durationMs: imported.durationMs).groups.count, 4)
        let reopened = try JSONDecoder().decode(ProjectDocument.self, from: JSONEncoder().encode(imported))
        try ProjectArchive.updateCorrections(&archive, draft: reopened.draft)
        XCTAssertEqual(try ProjectArchive.importBundle(archive).draft.cuts, imported.draft.cuts)
        for invalid in try XCTUnwrap(fixture["invalidGroupIds"]?.array) + [.string("valid\n"), .string(String(repeating: "a", count: 129))] {
            var value = archive
            var cuts = expected; cuts[0]["editableGroupId"] = invalid
            value["corrections"]?["correctedRanges"] = .array(cuts)
            XCTAssertThrowsError(try ProjectArchive.importBundle(value), "\(invalid)")
        }
        var resetArchive = archive
        resetArchive["initialInference"]?["ranges"] = fixture["fullReset"]?["modelRanges"]
        resetArchive["corrections"]?["correctedRanges"] = fixture["fullReset"]?["correctedRanges"]
        let changed = try ProjectArchive.importBundle(resetArchive)
        let restored = try ProjectArchive.restoredModelDraft(changed)
        XCTAssertEqual(restored.cuts.map(\.id), ["R001", "R009"])
        XCTAssertEqual(restored.cuts.map { [$0.coreStartMs, $0.coreEndMs] }, [[10000, 20000], [30000, 35000]])
        XCTAssertTrue(restored.cuts.allSatisfy { $0.editableGroupId == nil && $0.included })
        XCTAssertEqual(restored.scoreTracking, changed.draft.scoreTracking)
    }
    func testExplicitMetadataAbsentInLegacyDraftsAndPresentNullRejected() throws {
        let original = EditorDraft(sourceRevision: "legacy", cuts: [
            .init(id: "R001", coreStartMs: 1000, coreEndMs: 2000)])
        let encoded = try JSONEncoder().encode(original)
        let legacy = try JSONDecoder().decode(EditorDraft.self, from: encoded)
        XCTAssertNil(legacy.cuts[0].editableGroupId)
        var value = try JSONDecoder().decode(JSONValue.self, from: encoded)
        var cuts = try XCTUnwrap(value["cuts"]?.array)
        cuts[0]["editableGroupId"] = .null; value["cuts"] = .array(cuts)
        XCTAssertThrowsError(try JSONDecoder().decode(EditorDraft.self, from: JSONEncoder().encode(value)))
        var explicitCut = original.cuts[0]; explicitCut.editableGroupId = "opaque"
        var explicit = original; explicit.cuts = [explicitCut]
        XCTAssertEqual(try JSONDecoder().decode(EditorDraft.self, from: JSONEncoder().encode(explicit)), explicit)
    }
    func testNewDraftUsesAutomaticDefaultsWithScoreTrackingDisabled() throws {
        // Android EditorMathTest.newDraftUsesSimpleAutomaticDefaults and the
        // skipped-serving branch. Core newDraft has no initially-enabled input.
        let draft = EditorMath.newDraft(ranges: [], durationMs: 10_000, sourceRevision: "fixture")
        XCTAssertEqual(draft.selectedSuppressionPolicy, "aggressive")
        XCTAssertFalse(try ScoreTracking.fromJSON(draft.scoreTracking).enabled)
        XCTAssertTrue(draft.renderScoreOverlay)
        XCTAssertTrue(draft.renderScoreTimeline)
        XCTAssertTrue(draft.reviewedCutIds.isEmpty)
        XCTAssertEqual(draft.beforePaddingMs, 2_000)
        XCTAssertEqual(draft.afterPaddingMs, 2_000)
        XCTAssertEqual(draft.joinGapMs, 3_000)
        try draft.validate(durationMs: 10_000)
    }
    func testInvalidOrEmptySeedsAreFilteredBeforeAssigningContiguousIds() throws {
        // Android EditorMathTest.invalidOrEmptySeedRangesAreSkippedAndIdsRemainContiguous.
        let ranges: [EditableCut] = [
            .init(id: "outside", coreStartMs: 10_000, coreEndMs: 11_000, confidence: 0.2),
            .init(id: "valid", coreStartMs: 2_000, coreEndMs: 3_000, confidence: 0.8)
        ]
        let original = EditorMath.newDraft(ranges: ranges, durationMs: 10_000, sourceRevision: "fixture")
        XCTAssertEqual(original.cuts.map(\.id), ["R001"])
        XCTAssertEqual(original.cuts.first?.keepStartMs, 0)
        XCTAssertEqual(original.cuts.first?.keepEndMs, 5_000)
        // Zero-length and reversed seeds also consume no IDs between valid cuts.
        let extra: [EditableCut] = [.init(id: "empty", coreStartMs: 4_000, coreEndMs: 4_000),
            .init(id: "reversed", coreStartMs: 6_000, coreEndMs: 5_000),
            .init(id: "second", coreStartMs: 7_000, coreEndMs: 8_000)]
        let draft = EditorMath.newDraft(ranges: ranges + extra, durationMs: 10_000, sourceRevision: "fixture")
        XCTAssertEqual(draft.cuts.map(\.id), ["R001", "R002"])
        XCTAssertEqual(draft.cuts.map(\.coreStartMs), [2_000, 7_000])
        try draft.validate(durationMs: 10_000)
    }
    func testStrictJoinThresholdAndIgnoredGapAreNotRejoined() {
        var draft = EditorDraft(sourceRevision: "test", cuts: [
            .init(id: "R001", coreStartMs: 0, coreEndMs: 1_000),
            .init(id: "R002", coreStartMs: 3_999, coreEndMs: 5_000),
            .init(id: "R003", coreStartMs: 8_000, coreEndMs: 9_000)
        ])
        XCTAssertEqual(EditorMath.finalIntervals(draft).map(\.endMs), [5_000, 9_000])
        XCTAssertEqual(EditorMath.finalIntervals(draft)[0].joinedGaps, [.init(startMs: 1_000, endMs: 3_999)])
        draft.ignoredIntervals = [.init(id: "I001", startMs: 500, endMs: 750)]
        let result = EditorMath.finalIntervals(draft)
        XCTAssertEqual(result.map(\.startMs), [0, 750, 8_000])
        XCTAssertEqual(result.map(\.endMs), [500, 5_000, 9_000])
        XCTAssertEqual(result[0].cutIds, ["R001"])
    }
    func testZeroJoinStillMergesTouchingAndOverlappingRanges() {
        var draft = EditorDraft(sourceRevision: "test", cuts: [
            .init(id: "A", coreStartMs: 0, coreEndMs: 1_000),
            .init(id: "B", coreStartMs: 1_000, coreEndMs: 2_000),
            .init(id: "C", coreStartMs: 2_001, coreEndMs: 3_000)
        ])
        draft.joinGapMs = 0
        XCTAssertEqual(EditorMath.finalIntervals(draft).map(\.endMs), [2_000, 3_000])
    }
    func testPaddingClipsToGameAndRepadsManualCuts() {
        var draft = EditorMath.newDraft(ranges: [.init(id: "x", coreStartMs: 500, coreEndMs: 9_500)],
            durationMs: 10_000, gameWindow: .init(startMs: 1_000, endMs: 9_000), sourceRevision: "test")
        XCTAssertEqual(draft.cuts[0].coreStartMs, 1_000)
        XCTAssertEqual(draft.cuts[0].coreEndMs, 9_000)
        XCTAssertEqual(draft.ignoredIntervals.map(\.reason), ["outside-game-window", "outside-game-window"])
        draft = EditorMath.addManual(draft, startMs: 4_000, endMs: 5_000, bounds: .init(startMs: 1_000, endMs: 9_000))
        XCTAssertEqual(draft.cuts[1].keepStartMs, 2_000); XCTAssertEqual(draft.cuts[1].keepEndMs, 7_000)
        let padded = EditorMath.applyPadding(draft, beforeMs: 20_000, afterMs: -1, durationMs: 10_000, gameWindow: .init(startMs: 1_000, endMs: 9_000))
        XCTAssertEqual(padded.beforePaddingMs, 10_000); XCTAssertEqual(padded.afterPaddingMs, 0)
        XCTAssertEqual(padded.cuts[1].keepStartMs, 1_000); XCTAssertEqual(padded.cuts[1].keepEndMs, 5_000)
        XCTAssertEqual(padded.cuts[1].coreStartMs, 4_000); XCTAssertEqual(padded.cuts[1].coreEndMs, 5_000)
    }
    func testManualRallyUsesCurrentPaddingThroughEditsAndExport() throws {
        let bounds = TimeRange(startMs: 1_000, endMs: 39_000)
        var draft = EditorDraft(sourceRevision: "fixture", cuts: [])
        draft.beforePaddingMs = 3_000; draft.afterPaddingMs = 1_500
        draft = EditorMath.addManual(draft, startMs: 10_000, endMs: 20_000, bounds: bounds)
        XCTAssertEqual(EditorMath.finalIntervals(draft), [.init(startMs: 7_000, endMs: 21_500, cutIds: ["M001"])])
        draft = EditorMath.setCoreRange(draft, cutId: "M001", startMs: 12_000, endMs: 18_000, bounds: bounds)
        XCTAssertEqual(draft.cuts[0].keepStartMs, 9_000); XCTAssertEqual(draft.cuts[0].keepEndMs, 19_500)
        draft = EditorMath.applyPadding(draft, beforeMs: 1_000, afterMs: 4_000, durationMs: 40_000, gameWindow: bounds)
        XCTAssertEqual(EditorMath.finalIntervals(draft), [.init(startMs: 11_000, endMs: 22_000, cutIds: ["M001"])])
        XCTAssertEqual(try JSONDecoder().decode(EditorDraft.self, from: JSONEncoder().encode(draft)), draft)
        let edge = EditorMath.addManual(draft, startMs: 38_500, endMs: 1_500, bounds: bounds)
        XCTAssertEqual(edge.cuts[1].keepStartMs, 1_000); XCTAssertEqual(edge.cuts[1].keepEndMs, 39_000)
        let zero = EditorMath.applyPadding(edge, beforeMs: 0, afterMs: 0, durationMs: 40_000, gameWindow: bounds)
        XCTAssertEqual(zero.cuts[1].keepStartMs, 1_500); XCTAssertEqual(zero.cuts[1].keepEndMs, 38_500)
    }
    func testManualCutSurvivesWholeRallySuppressionAndTouchOverridesDefault() {
        var draft = EditorDraft(sourceRevision: "test", cuts: [
            .init(id: "R001", coreStartMs: 1_000, coreEndMs: 5_000),
            .init(id: "M001", coreStartMs: 2_000, coreEndMs: 3_000, origin: .manual)
        ])
        let suggestion = SuppressionRegion(id: "s1", logicalId: "s", startMs: 2_000, endMs: 3_000, eligiblePolicyIds: ["aggressive"])
        XCTAssertEqual(EditorMath.finalIntervals(draft, suppression: [suggestion]).flatMap(\.cutIds), ["M001"])
        draft.userTouchedCutIds = ["R001"]
        XCTAssertEqual(EditorMath.finalIntervals(draft, suppression: [suggestion]).first?.startMs, 1_000)
        draft.suppressionDecisionOverrides = ["s": "suppress"]
        XCTAssertEqual(EditorMath.finalIntervals(draft, suppression: [suggestion]).flatMap(\.cutIds), ["M001"])
    }
    func testVetoRegionIsHardBarrierEvenWithPaddingAndShortJoin() {
        var draft = EditorDraft(sourceRevision: "test", cuts: [.init(id: "R001", coreStartMs: 2_000, coreEndMs: 8_000, keepStartMs: 0, keepEndMs: 10_000)])
        draft.suppressionScopeOverrides = ["s": "veto-region"]
        let suggestion = SuppressionRegion(id: "s1", logicalId: "s", startMs: 4_000, endMs: 5_000, eligiblePolicyIds: ["aggressive"])
        let result = EditorMath.finalIntervals(draft, suppression: [suggestion])
        XCTAssertEqual(result.map(\.startMs), [0, 5_000]); XCTAssertEqual(result.map(\.endMs), [4_000, 10_000])
    }
    func testVetoFragmentPaddingClipsToKnownGameBoundsAndIgnoredFragmentsKeepOneRallyIdentity() throws {
        var draft = EditorDraft(sourceRevision: "test", cuts: [.init(id: "R001", coreStartMs: 2_500, coreEndMs: 5_500, keepStartMs: 2_000, keepEndMs: 6_000)])
        draft.beforePaddingMs = 10_000; draft.afterPaddingMs = 10_000
        draft.suppressionScopeOverrides = ["s": "veto-region"]
        draft.ignoredIntervals = [.init(id: "I001", startMs: 4_900, endMs: 5_100)]
        let suggestion = SuppressionRegion(id: "s1", logicalId: "s", startMs: 3_000, endMs: 4_800, eligiblePolicyIds: ["aggressive"])
        let intervals = EditorMath.finalIntervals(draft, suppression: [suggestion], bounds: .init(startMs: 2_000, endMs: 6_000))
        XCTAssertEqual(intervals.map(\.startMs), [2_000, 4_800, 5_100])
        XCTAssertEqual(intervals.map(\.endMs), [3_000, 4_900, 6_000])
        XCTAssertEqual(intervals.map(\.cutIds), [["R001"], ["R001"], ["R001"]])
        XCTAssertTrue(intervals.allSatisfy { $0.joinedGaps.isEmpty })
        let groups = EditorMath.editableRallyGroups(cuts: draft.cuts, intervals: intervals, serveMarkers: [])
        XCTAssertEqual(groups.map(\.id), ["R001"])
        XCTAssertEqual(groups.flatMap(\.cuts).map(\.id), ["R001"])
        XCTAssertEqual(EditorMath.totalFinalMs(intervals), 2_000)
        try draft.validate(durationMs: 6_000)
    }
    func testCoreEditAndSplitPreservePaddingAndTrackUserChanges() throws {
        var draft = EditorDraft(sourceRevision: "test", cuts: [.init(id: "R001", coreStartMs: 2_000, coreEndMs: 8_000, keepStartMs: 1_000, keepEndMs: 9_000)])
        draft = EditorMath.setCoreRange(draft, cutId: "R001", startMs: 3_000, endMs: 7_000, bounds: .init(startMs: 0, endMs: 10_000))
        XCTAssertEqual(draft.cuts[0].keepStartMs, 2_000); XCTAssertEqual(draft.cuts[0].keepEndMs, 8_000)
        let split = try XCTUnwrap(EditorMath.splitCut(draft, cutId: "R001", positionMs: 5_000, bounds: .init(startMs: 0, endMs: 10_000)))
        XCTAssertEqual(split.cuts.map(\.id), ["R001", "R002"])
        XCTAssertEqual(split.userTouchedCutIds, ["R001", "R002"])
        XCTAssertNil(EditorMath.splitCut(draft, cutId: "R001", positionMs: 3_050, bounds: .init(startMs: 0, endMs: 10_000)))
    }
    func testIndependentCoreEdgeCannotPushOppositeEdgeAndOuterPaddingDoesNotChangeLabels() throws {
        let bounds = TimeRange(startMs: 0, endMs: 10_000)
        let original = EditorDraft(sourceRevision: "test", cuts: [.init(id: "R001", coreStartMs: 2_000, coreEndMs: 8_000, keepStartMs: 1_000, keepEndMs: 9_000)])
        let edge = EditorMath.setCoreStart(original, cutId: "R001", valueMs: 9_000, minimumMs: 0)
        XCTAssertEqual(edge.cuts[0].coreStartMs, 7_900); XCTAssertEqual(edge.cuts[0].coreEndMs, 8_000)
        XCTAssertEqual(edge.cuts[0].keepStartMs, 6_900); XCTAssertEqual(edge.cuts[0].keepEndMs, 9_000)
        var padded = EditorMath.setKeepBoundary(original, cutId: "R001", valueMs: 500, isStart: true, bounds: bounds)
        XCTAssertEqual(padded.cuts[0].coreStartMs, 2_000); XCTAssertEqual(padded.cuts[0].keepStartMs, 500)
        padded = EditorMath.resetExtraTime(padded, cutIds: ["R001"], bounds: bounds)
        XCTAssertEqual(padded.cuts[0].keepStartMs, 0); XCTAssertEqual(padded.cuts[0].keepEndMs, 10_000)
        try padded.validate(durationMs: 10_000)
    }
    func testManualOuterBoundaryPreservesCoreAndDeletePreservesInferredCuts() throws {
        let original = EditorDraft(sourceRevision: "test", cuts: [
            .init(id: "R001", coreStartMs: 1_000, coreEndMs: 2_000),
            .init(id: "M001", coreStartMs: 4_000, coreEndMs: 6_000, origin: .manual)])
        var edited = EditorMath.setKeepBoundary(original, cutId: "M001", valueMs: 3_500, isStart: true, bounds: .init(startMs: 0, endMs: 10_000))
        XCTAssertEqual(edited.cuts[1].coreStartMs, 4_000); XCTAssertEqual(edited.cuts[1].keepStartMs, 3_500)
        edited = EditorMath.setKeepBoundary(edited, cutId: "M001", valueMs: 7_000, isStart: false, bounds: .init(startMs: 0, endMs: 10_000))
        XCTAssertEqual(edited.cuts[1].coreEndMs, 6_000); XCTAssertEqual(edited.cuts[1].keepEndMs, 7_000)
        edited = EditorMath.resetExtraTime(edited, cutIds: ["M001"], bounds: .init(startMs: 0, endMs: 10_000))
        XCTAssertEqual(edited.cuts[1].keepStartMs, 2_000); XCTAssertEqual(edited.cuts[1].keepEndMs, 8_000)
        edited.reviewedCutIds = ["M001"]
        edited = EditorMath.deleteManualCuts(edited, cutIds: ["R001", "M001"])
        XCTAssertEqual(edited.cuts, [original.cuts[0]])
        XCTAssertTrue(edited.reviewedCutIds.isEmpty); XCTAssertTrue(edited.userTouchedCutIds.isEmpty)
        try edited.validate(durationMs: 10_000)
    }
    func testNumericEncodingMatchesKnownLittleEndianBits() throws {
        let array = try FeedbackNumericArray([Float(1), Float(-2), Float(0.5)], shape: [1, 3])
        XCTAssertEqual(array.data, "AACAPwAAAMAAAAA/")
        XCTAssertEqual(try array.decoded(), [1, -2, 0.5])
        XCTAssertEqual(try FeedbackNumericArray([Double(0), Double(0.25)], shape: [2]).decoded(), [0, 0.25])
        var corrupt = array; corrupt.shape = [4]
        XCTAssertThrowsError(try corrupt.decoded())
        corrupt = array; corrupt.byteOrder = "big-endian"
        XCTAssertThrowsError(try corrupt.decoded())
        XCTAssertThrowsError(try FeedbackNumericArray([Float.nan], shape: [1]))
    }
    private func bundle() throws -> JSONValue {
        let cuts = [EditableCut(id: "R001", coreStartMs: 1_000, coreEndMs: 3_000, keepStartMs: 0, keepEndMs: 5_000, confidence: 0.8)]
        let draft = EditorDraft(sourceRevision: "golden", cuts: cuts)
        let analysis = FeedbackAnalysis(timestamps: [0, 0.25], baseFeatures: [1, 2, 3, 4], featureNames: ["one", "two"],
            rallyProbabilities: [0.2, 0.8], serveProbabilities: [0.1, 0.9], deadStateProbabilities: [0.7, 0.1])
        var inference = ProjectArchive.initialInference(ranges: cuts)
        inference["futureModelMetadata"] = .object(["value": .string("preserve-me")])
        return try ProjectArchive.create(source: ProjectArchive.source(projectId: "golden", name: "known.mp4", sizeBytes: 500,
            lastModifiedMs: 0, duration: 10, width: 1920, height: 1080), initialInference: inference, draft: draft, analysis: analysis,
            generatedAt: Date(timeIntervalSince1970: 0))
    }
    func testFeedbackRoundTripRetainsFeaturesInferenceUserEditsAndIgnoredTime() throws {
        let initial = try bundle()
        var project = try ProjectArchive.importBundle(initial, expectedFeatureNames: ["one", "two"])
        project.draft = EditorMath.setIncluded(project.draft, cutId: "R001", included: false)
        project.draft = EditorMath.addManual(project.draft, startMs: 4_000, endMs: 8_000, bounds: .init(startMs: 0, endMs: 10_000))
        project.draft = EditorMath.addIgnored(project.draft, startMs: 5_000, endMs: 6_000, durationMs: 10_000, reason: "replay")
        var updated = try XCTUnwrap(project.feedback)
        try ProjectArchive.updateCorrections(&updated, draft: project.draft)
        XCTAssertEqual(updated["features"], initial["features"])
        XCTAssertEqual(updated["initialInference"], initial["initialInference"])
        let imported = try ProjectArchive.importBundle(updated)
        XCTAssertEqual(imported.draft.cuts, project.draft.cuts)
        XCTAssertEqual(imported.draft.ignoredIntervals, project.draft.ignoredIntervals)
        XCTAssertEqual(updated["corrections"]?["labels"]?["falsePositives"]?.array?.count, 1)
        XCTAssertEqual(updated["finalExportIntervals"]?.array?.count, 2)
        XCTAssertEqual(try ProjectArchive.retainedAnalysis(updated)?.baseFeatures, [1, 2, 3, 4])
    }
    func testFeedbackRejectsWrongModelTimelineShapeAndDraftBounds() throws {
        let original = try bundle()
        var invalid = original; var inference = invalid["initialInference"]!
        inference["modelId"] = .string("different-model"); invalid["initialInference"] = inference
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        invalid = original; var features = invalid["features"]!
        features["timestamps"] = try FeedbackNumericArray([Double(0), Double(0.5)], shape: [2]).json
        invalid["features"] = features
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        var draft = try ProjectArchive.importBundle(original).draft
        draft.cuts[0].keepEndMs = 10_001
        XCTAssertThrowsError(try draft.validate(durationMs: 10_000))
        XCTAssertThrowsError(try ProjectArchive.importBundle(original, expectedFeatureNames: ["different"]))
    }
    private func neuralBundle(_ model: RallyModel) throws -> JSONValue {
        var value = try bundle()
        let scores = try NeuralRallyScores(modelId: model.modelId, times: [0, 0.5],
                                          probabilities: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        let cut = EditableCut(id: "R001", coreStartMs: 1_000, coreEndMs: 3_000, confidence: 0.8, agreement: "neural")
        var inference = ProjectArchive.initialInference(ranges: [cut], rallyModel: model)
        inference["neuralScores"] = try ProjectArchive.neuralScoresJSON(scores)
        inference["timestamps"] = value["initialInference"]?["timestamps"]
        inference["probabilities"] = value["initialInference"]?["probabilities"]
        value["initialInference"] = inference
        var corrected = value["corrections"]?["correctedRanges"]?.array ?? []
        corrected[0]["agreement"] = .string("neural")
        value["corrections"]?["correctedRanges"] = .array(corrected)
        return value
    }
    func testNeuralFeedbackRetainsChosenModelAndFourScoresWithoutEmbeddings() throws {
        for model in [RallyModel.balanced, .maximumCoverage] {
            var value = try neuralBundle(model)
            var project = try ProjectArchive.importBundle(value)
            XCTAssertEqual(ProjectArchive.rallyModel(project.feedback), model)
            XCTAssertEqual(value["initialInference"]?["modelSelection"]?.string, model.variantKey)
            XCTAssertEqual(value["initialInference"]?["componentsRole"]?.string, "score-support")
            XCTAssertEqual(value["initialInference"]?["probabilityModelIds"]?["rally"]?.string, ProjectArchive.componentIds[0])
            let scores = try XCTUnwrap(ProjectArchive.retainedNeuralScores(value))
            XCTAssertEqual(scores.times, [0, 0.5])
            XCTAssertEqual(scores.probabilities, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
            project.draft = EditorMath.setIncluded(project.draft, cutId: "R001", included: false)
            try ProjectArchive.updateCorrections(&value, draft: project.draft)
            XCTAssertEqual(try ProjectArchive.retainedNeuralScores(value), scores)
            XCTAssertEqual(try ProjectArchive.importBundle(value).draft.cuts.first?.agreement, "neural")
            XCTAssertNil(value["embeddings"])
            XCTAssertNil(value["initialInference"]?["embeddings"])
            XCTAssertEqual(try ProjectArchive.retainedAnalysis(value)?.baseFeatures, [1, 2, 3, 4])
        }
        XCTAssertEqual(ProjectArchive.rallyModel(try bundle()), .legacy)
        XCTAssertEqual(ProjectArchive.rallyModel(nil), .legacy)
    }
    func testNeuralFeedbackRejectsWrongVariantHeadOrderShapeProbabilityAndWindow() throws {
        let original = try neuralBundle(.maximumCoverage)
        var invalid = original
        invalid["initialInference"]?["neuralScores"]?["modelId"] = .string(RallyModel.balanced.modelId)
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        invalid = original
        invalid["initialInference"]?["neuralScores"]?["heads"] = .array(["live", "end", "serve", "keep"].map(JSONValue.string))
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        invalid = original
        invalid["initialInference"]?["neuralScores"]?["probabilities"] = try FeedbackNumericArray([Float](repeating: 0, count: 6), shape: [2, 3]).json
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        invalid = original
        invalid["initialInference"]?["neuralScores"]?["probabilities"] = try FeedbackNumericArray([Float](repeating: 1.01, count: 8), shape: [2, 4]).json
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        invalid = original
        invalid["initialInference"]?["neuralScores"]?["timestamps"] = try FeedbackNumericArray([Double(0), 10], shape: [2]).json
        XCTAssertThrowsError(try ProjectArchive.importBundle(invalid))
        XCTAssertThrowsError(try NeuralRallyScores(modelId: RallyModel.maximumCoverage.modelId, times: [0.5, 0], probabilities: [Float](repeating: 0, count: 8)))
        XCTAssertThrowsError(try NeuralRallyScores(modelId: ProjectArchive.modelId, times: [0], probabilities: [0, 0, 0, 0]))
    }
    func testAtomicLocalProjectRoundTrip() throws {
        let project = try ProjectArchive.importBundle(bundle())
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".json")
        defer { try? FileManager.default.removeItem(at: path) }
        try project.save(to: path)
        XCTAssertEqual(try ProjectDocument.load(from: path), project)
    }
    func testChapterPreferencesSurviveLocalSaveAndFeedbackWithoutChangingFeatures() throws {
        var feedback = try bundle()
        var project = try ProjectArchive.importBundle(feedback)
        XCTAssertNil(project.draft.chapterOptions)
        let legacyData = try JSONEncoder().encode(project)
        XCTAssertNil(try JSONDecoder().decode(ProjectDocument.self, from: legacyData).draft.chapterOptions)
        let selected = YouTubeChapterOptions(includeRallyNumber: false, includeServeNumber: true,
            includeScore: false, includeServingTeam: true, includeSideSwitches: false, includeCredit: false)
        project.draft.chapterOptions = selected
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".json")
        defer { try? FileManager.default.removeItem(at: path) }
        try project.save(to: path)
        let restored = try ProjectDocument.load(from: path)
        XCTAssertEqual(restored.draft.chapterOptions, selected)
        let originalFeatures = feedback["features"], originalInference = feedback["initialInference"]
        feedback["corrections"]?["ui"] = .object(["preferences": .object(["futurePreference": .string("retain")])])
        try ProjectArchive.updateCorrections(&feedback, draft: restored.draft)
        XCTAssertEqual(try ProjectArchive.importBundle(feedback).draft.chapterOptions, selected)
        XCTAssertEqual(feedback["corrections"]?["ui"]?["preferences"]?["futurePreference"]?.string, "retain")
        XCTAssertEqual(feedback["features"], originalFeatures)
        XCTAssertEqual(feedback["initialInference"], originalInference)
        feedback["corrections"]?["ui"]?["preferences"]?["chapterOptions"]?["includeScore"] = .string("invalid")
        XCTAssertThrowsError(try ProjectArchive.importBundle(feedback))
    }
    func testNonGridGameStartUsesGlobalSourceGrid() throws {
        var original = try bundle()
        var source = original["source"]!
        source["gameWindow"] = .object(["start": .number(0.1), "end": .number(10)])
        original["source"] = source
        var features = original["features"]!; var inference = original["initialInference"]!
        let times = try FeedbackNumericArray([Double(0.25), Double(0.5)], shape: [2]).json
        features["timestamps"] = times; inference["timestamps"] = times
        original["features"] = features; original["initialInference"] = inference
        XCTAssertEqual(try ProjectArchive.retainedAnalysis(original)?.timestamps, [0.25, 0.5])
        let invalid = try FeedbackNumericArray([Double(0.1), Double(0.35)], shape: [2]).json
        features["timestamps"] = invalid; inference["timestamps"] = invalid
        original["features"] = features; original["initialInference"] = inference
        XCTAssertThrowsError(try ProjectArchive.retainedAnalysis(original))
    }
    func testScoreboardProjectExportRestoresEachMatchAndEffectiveScores() throws {
        let cuts = (0..<6).map { index -> EditableCut in
            let start = Int64(1_000 + 4_000 * index)
            return EditableCut(id: String(format: "R%03d", index + 1), coreStartMs: start,
                               coreEndMs: start + 2_000, agreement: "both-models")
        }
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: cuts)
        draft.beforePaddingMs = 0
        draft.afterPaddingMs = 0
        let samples = [Float](repeating: 0, count: 96)
        let analysis = FeedbackAnalysis(timestamps: (0..<96).map { Double($0) / 4 },
            baseFeatures: .init(repeating: 0, count: samples.count * FeatureSchema.base.count), featureNames: FeatureSchema.base,
            rallyProbabilities: samples, serveProbabilities: samples, deadStateProbabilities: samples)
        var source = ProjectArchive.source(projectId: "scoreboard-example",
            name: "practice.mp4", sizeBytes: 1, lastModifiedMs: 0, duration: 24, width: 1280, height: 720)
        func part(_ id: String, _ duration: Double, _ mode: String? = nil) -> JSONValue {
            var item: JSONValue = .object(["name": .string(id + ".mp4"), "durationMs": .number(duration),
                "sampledFingerprint": .string("sampled-sha256-v1:" + String(repeating: id, count: 64))])
            if let mode { item["startMode"] = .string(mode) }
            return item
        }
        source["recordings"] = .array([part("a", 8000), part("b", 4000), part("c", 4000, "set"), part("d", 8000, "match")])
        let initial = try ProjectArchive.create(source: source,
            initialInference: ProjectArchive.initialInference(ranges: cuts), draft: draft, analysis: analysis)
        var project = try ProjectArchive.importBundle(initial, expectedFeatureNames: FeatureSchema.base)
        let serves = cuts.map { ServeMarker(id: "serve-" + $0.id, timestampMs: $0.coreStartMs, side: .near, rallyId: $0.id) }
        var game = ScoreTracking(team1Name: "Cedar", team2Name: "Harbor", serveMarkers: serves,
            sideSwitchMarkers: [.init(id: "swap", timestampMs: 20_000, rallyIds: ["R006"])],
            removedModelMarkerIds: ["removed-serve"])
        var first = game.context(at: 0).match
        first.team1Score = 12
        first.team2Score = 11
        var large = BoardStyle()
        large.rows = 2
        large.size = 150
        large.colors = ["#16324F", "#FFE36B", "#FFD059", "#24163E", "#673AB7", "#FFFFFF", "#0F766E", "#FFF4C2"]
        first.style = large
        var correction = ScoreChange(id: "fix", at: 5_000, kind: .correction, rallyId: "R002")
        correction.team1Score = 17
        correction.team2Score = 16
        var secondSet = ScoreChange(id: "set-two", at: 13_000, kind: .set, rallyId: "R004")
        secondSet.winner = 1
        secondSet.nearTeam = 2
        secondSet.trackSets = true
        var second = ScoreChange(id: "match-two", at: 17_000, kind: .match, rallyId: "R005")
        second.team1Name = "Pine"
        second.team2Name = "Tide"
        second.team1Score = 5
        second.team2Score = 3
        second.team2Sets = 1
        second.trackSets = true
        var small = BoardStyle()
        small.size = 85
        small.showSets = false
        small.colors = ["#254E35", "#FDF4CB", "#3A1D62", "#FED7AA", "#FFE87A", "#273044", "#FEF2F2", "#991B1B"]
        second.style = small
        game = game.replacing(first).replacing(correction).replacing(secondSet).replacing(second)
        project.draft.scoreTracking = try game.jsonValue()
        project.draft.renderScoreTimeline = false
        project.draft.fadeScoreOverlay = true
        project.draft.chapterOptions = .init(includeRallyNumber: false, includeServeNumber: false, includeScore: true,
            includeServingTeam: true, includeSideSwitches: true, includeCredit: false,
            includeMatchStarts: true, includeSetStarts: true, includeMatchSet: true)

        // Start with stale retained feedback, as the app does when exporting new edits.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let local = folder.appendingPathComponent("practice.volleyproject.json")
        try project.save(to: local)
        let saved = try ProjectDocument.load(from: local)
        var feedback = try XCTUnwrap(saved.feedback)
        try ProjectArchive.updateCorrections(&feedback, draft: saved.draft)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let exported = folder.appendingPathComponent("practice.model-feedback.json")
        try encoder.encode(feedback).write(to: exported, options: .atomic)
        let bytes = try Data(contentsOf: exported)
        let raw = try JSONDecoder().decode(JSONValue.self, from: bytes)
        XCTAssertEqual(raw["source"]?["recordings"], source["recordings"])
        XCTAssertEqual(raw["corrections"]?["scoreTracking"]?["state"], project.draft.scoreTracking)
        XCTAssertEqual(raw["corrections"]?["scoreTracking"]?["derivedFinalScore"], ScoreReducer.deriveAt(game).jsonValue())
        XCTAssertEqual(raw["features"], initial["features"])
        XCTAssertEqual(raw["initialInference"], initial["initialInference"])
        let restored = try ProjectArchive.importData(bytes, expectedFeatureNames: FeatureSchema.base)
        XCTAssertEqual(try ScoreTracking.fromJSON(restored.draft.scoreTracking), game)
        XCTAssertEqual(restored.draft.cuts, cuts)
        XCTAssertEqual(restored.draft.chapterOptions, project.draft.chapterOptions)
        XCTAssertTrue(restored.draft.renderScoreOverlay)
        XCTAssertFalse(restored.draft.renderScoreTimeline)
        XCTAssertEqual(restored.draft.fadeScoreOverlay, true)

        let editor = EditorPresentation(draft: restored.draft, suggestions: [], bounds: restored.gameWindow,
                                        durationMs: restored.durationMs)
        let overlay = PreparedScoreOverlay(tracking: editor.visibleScore, rallyRanges: editor.scoreRallyRanges)
        let expected = [[12, 11], [17, 16], [18, 16], [0, 0], [5, 3], [5, 4]]
        for (i, cut) in cuts.enumerated() {
            let snapshot = overlay.snapshot(at: cut.coreStartMs)
            XCTAssertEqual([snapshot.score.team1Score, snapshot.score.team2Score], expected[i])
            XCTAssertEqual(snapshot.sets, i < 3 ? [0, 0] : i == 3 ? [1, 0] : nil)
            XCTAssertEqual(snapshot.style, i < 4 ? large : small)
            XCTAssertEqual([snapshot.team1Name, snapshot.team2Name], i < 4 ? ["Cedar", "Harbor"] : ["Pine", "Tide"])
        }
        XCTAssertEqual(overlay.snapshot(at: 13_000).score.servingTeamId, .team2)
        XCTAssertEqual(editor.visibleScore.context(at: 17_000).wins, [0, 1])

        // Turning the scoreboard off must not erase a previously saved match or its appearance.
        var disabled = game
        disabled.enabled = false
        var hiddenDraft = restored.draft
        hiddenDraft.scoreTracking = try disabled.jsonValue()
        var hiddenArchive = try XCTUnwrap(restored.feedback)
        try ProjectArchive.updateCorrections(&hiddenArchive, draft: hiddenDraft)
        let hidden = try ProjectArchive.importData(encoder.encode(hiddenArchive), expectedFeatureNames: FeatureSchema.base)
        XCTAssertEqual(hidden.feedback?["source"]?["recordings"], source["recordings"])
        XCTAssertEqual(try ScoreTracking.fromJSON(hidden.draft.scoreTracking), disabled)

        // The interoperability runner can collect the same bytes for the other clients.
        if let path = ProcessInfo.processInfo.environment["VOLLEYSPLICE_SCOREBOARD_FIXTURE"] {
            try bytes.write(to: URL(fileURLWithPath: path), options: .atomic)
        }
    }

    func testFeedbackRecomputesScoreAfterIgnoredServe() throws {
        var original = try bundle()
        var project = try ProjectArchive.importBundle(original)
        var score = ScoreTracking(enabled: true)
        score = ScoreReducer.addServe(score, timestampMs: 1_000, side: .near)
        score = ScoreReducer.addServe(score, timestampMs: 2_000, side: .near)
        project.draft.scoreTracking = try score.jsonValue()
        try ProjectArchive.updateCorrections(&original, draft: project.draft)
        XCTAssertEqual(original["corrections"]?["scoreTracking"]?["derivedFinalScore"]?["team1Score"]?.double, 1)
        project.draft = EditorMath.addIgnored(project.draft, startMs: 1_500, endMs: 2_500, durationMs: 10_000, reason: "replay")
        try ProjectArchive.updateCorrections(&original, draft: project.draft)
        XCTAssertEqual(original["corrections"]?["scoreTracking"]?["derivedFinalScore"]?["team1Score"]?.double, 0)
        XCTAssertEqual(original["corrections"]?["scoreTracking"]?["state"]?["serveMarkers"]?.array?.count, 2)
    }
    #if canImport(CryptoKit)
    func testLocationMaskedRecordingFingerprintLeavesVideoSampleIntact() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        func box(_ type: String, _ data: Data) -> Data {
            var size = UInt32(data.count + 8).bigEndian
            return withUnsafeBytes(of: &size) { Data($0) } + Data(type.utf8) + data
        }
        let tag = box("loci", Data(repeating: 11, count: 27))
        for sample in [tag, Data(repeating: 0, count: 2_200_000)] {
            let video = box("mdat", sample)
            try video.write(to: url)
            XCTAssertNil(try ProjectArchive.recordingFingerprints(url: url).redacted)
            let original = video + box("moov", box("udta", tag))
            try original.write(to: url)
            let hashes = try ProjectArchive.recordingFingerprints(url: url)
            XCTAssertEqual(hashes.original, try ProjectArchive.sampledFingerprint(url: url))
            try (original.dropLast(31) + Data(repeating: 0, count: 31)).write(to: url)
            XCTAssertEqual(hashes.redacted, try ProjectArchive.sampledFingerprint(url: url))
        }
    }

    func testSourceFingerprintIncludesLittleEndianLengthAndAcceptsRenamedCopy() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mp4")
        defer { try? FileManager.default.removeItem(at: path) }
        try Data("abc".utf8).write(to: path)
        let fingerprint = try ProjectArchive.sampledFingerprint(url: path)
        XCTAssertEqual(fingerprint, "sampled-sha256-v1:ce91dc5eec0139adf091900d225971d6ad246a845bad791b5693a9d0d55dd391")
        let source = ProjectArchive.source(projectId: "test", name: "old-name.mp4", sizeBytes: 3, lastModifiedMs: 1,
            fingerprint: fingerprint, duration: 10, width: 10, height: 10)
        XCTAssertNoThrow(try ProjectArchive.verifySource(url: path, source: source))
        try Data("abd".utf8).write(to: path)
        XCTAssertThrowsError(try ProjectArchive.verifySource(url: path, source: source))
    }
    #endif
    /// Allows the serial lab runner to collect a real Swift-produced archive for Android/browser validation.
    func testWriteInteroperabilityFixtureWhenRequested() throws {
        guard let path = ProcessInfo.processInfo.environment["VOLLEYSPLICE_FEEDBACK_FIXTURE"] else { return }
        var fixture = try bundle()
        var features = fixture["features"]!
        features["names"] = .array(FeatureSchema.base.map(JSONValue.string))
        features["columns"] = .number(Double(FeatureSchema.base.count))
        features["values"] = try FeedbackNumericArray([Float](repeating: 0, count: 2 * FeatureSchema.base.count), shape: [2, FeatureSchema.base.count]).json
        fixture["features"] = features
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(fixture).write(to: URL(fileURLWithPath: path), options: .atomic)
        for model in [RallyModel.balanced, .maximumCoverage] {
            var neural = try neuralBundle(model)
            neural["features"] = features
            try encoder.encode(neural).write(to: URL(fileURLWithPath: path).deletingPathExtension()
                .appendingPathExtension(model.variantKey! + ".json"), options: .atomic)
        }
    }
}
