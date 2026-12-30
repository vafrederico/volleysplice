import XCTest
@testable import VolleyCore

final class EditorReviewTests: XCTestCase {
    private func region(_ id: String, _ start: Int64, _ end: Int64, logical: String? = nil) -> SuppressionRegion {
        .init(id: id, logicalId: logical ?? id, startMs: start, endMs: end, eligiblePolicyIds: ["aggressive"])
    }
    func testReviewSkipsIgnoredUnionAndUsesHalfOpenEndpoints() {
        let ignored: [IgnoredSourceInterval] = [.init(id: "a", startMs: 1_000, endMs: 3_000),
            .init(id: "b", startMs: 2_000, endMs: 4_000), .init(id: "c", startMs: 5_000, endMs: 6_000)]
        XCTAssertEqual(EditorReview.firstReviewableTime(startMs: 1_500, endMs: 4_500, ignored: ignored), 4_000)
        XCTAssertNil(EditorReview.firstReviewableTime(startMs: 1_500, endMs: 4_000, ignored: ignored))
        XCTAssertEqual(EditorReview.firstReviewableTime(startMs: 4_000, endMs: 4_000, ignored: ignored), 4_000)
        XCTAssertNil(EditorReview.firstReviewableTime(startMs: 1_000, endMs: 1_000, ignored: ignored))
    }
    func testSavedPartialExclusionsPreserveTheRestOfTheRally() throws {
        var draft = EditorDraft(sourceRevision: "fixture", cuts: [.init(id: "R001", coreStartMs: 1_000, coreEndMs: 10_000)])
        draft.beforePaddingMs = 0; draft.afterPaddingMs = 0
        draft.suppressionScopeOverrides["logical"] = "veto-region"
        let fragments = [region("a", 3_000, 4_000, logical: "logical"), region("b", 6_000, 7_000, logical: "logical")]
        var removed = draft
        removed.suppressionDecisionOverrides["logical"] = "suppress"
        let presentation = EditorPresentation(draft: removed, suggestions: fragments, bounds: .init(startMs: 0, endMs: 12_000), durationMs: 12_000)
        XCTAssertEqual(presentation.intervals.map { [$0.startMs, $0.endMs] }, [[1_000, 3_000], [4_000, 6_000], [7_000, 10_000]])
        let kept = RallyReview.decide(removed, rally: .init(cuts: draft.cuts), suggestions: fragments, keep: true)
        XCTAssertEqual(EditorMath.totalFinalMs(EditorMath.finalIntervals(kept, suppression: fragments)), 9_000)
    }
}
