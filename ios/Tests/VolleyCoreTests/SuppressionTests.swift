import XCTest
@testable import VolleyCore

final class SuppressionTests: XCTestCase {
    func testSavedSuppressionDecisionsSurviveEditing() {
        let region = SuppressionRegion(id: "fragment", logicalId: "event", startMs: 13000, endMs: 14000, eligiblePolicyIds: ["aggressive"])
        var draft = EditorDraft(sourceRevision: "test", cuts: [.init(id: "R001", coreStartMs: 10000, coreEndMs: 20000)])
        draft.beforePaddingMs = 0; draft.afterPaddingMs = 0
        XCTAssertEqual(draft.selectedSuppressionPolicy, "aggressive")
        XCTAssertEqual(draft.suppressionInitialBehavior, "disable-initially")
        XCTAssertTrue(EditorMath.finalIntervals(draft, suppression: [region]).isEmpty)
        draft.suppressionInitialBehavior = "highlight-only"
        XCTAssertEqual(EditorMath.finalIntervals(draft, suppression: [region]).count, 1)
        draft.suppressionInitialBehavior = "disable-initially"
        draft.userTouchedCutIds.insert("R001")
        XCTAssertEqual(EditorMath.effectiveDecision(draft, suggestion: region), "keep")
        XCTAssertEqual(EditorMath.finalIntervals(draft, suppression: [region]).count, 1)
        draft.suppressionDecisionOverrides[region.logicalId] = "suppress"
        XCTAssertTrue(EditorMath.finalIntervals(draft, suppression: [region]).isEmpty)
        draft.suppressionScopeOverrides[region.logicalId] = "veto-region"
        let veto = EditorMath.finalIntervals(draft, suppression: [region])
        XCTAssertEqual(veto.map { [$0.startMs, $0.endMs] }, [[10000, 13000], [14000, 20000]])
        // The 1-second excluded veto gap must survive the normal 3-second join rule.
        draft.selectedSuppressionPolicy = "none"
        XCTAssertEqual(EditorMath.finalIntervals(draft, suppression: [region]).map { [$0.startMs, $0.endMs] }, [[10000, 20000]])
    }
}
