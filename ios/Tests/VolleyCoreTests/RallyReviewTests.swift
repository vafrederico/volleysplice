import XCTest
@testable import VolleyCore

final class RallyReviewTests: XCTestCase {
    private let bounds = TimeRange(startMs: 0, endMs: 60_000)
    private func cut(_ id: String, _ start: Int64, _ end: Int64, included: Bool = true) -> EditableCut {
        var value = EditableCut(id: id, coreStartMs: start, coreEndMs: end, confidence: 0.3)
        value.included = included
        return value
    }
    private func presentation(_ draft: EditorDraft, cleanup: [SuppressionRegion] = []) -> EditorPresentation {
        .init(draft: draft, suggestions: cleanup, bounds: bounds, durationMs: bounds.endMs)
    }
    func testRejectingServeKeepsOverlappingRalliesSeparateAfterReopening() throws {
        var draft = EditorDraft(sourceRevision: "fixture", cuts: [
            cut("A", 1000, 5000), cut("B", 5500, 9000), cut("C", 20000, 23000)])
        draft.cuts[0].keepEndMs = 5700
        draft.cuts[1].keepStartMs = 4800
        draft.reviewedCutIds = ["A", "C"]
        let score = ScoreTracking(enabled: true, serveMarkers: [
            .init(id: "serve-A", timestampMs: 1000, side: .near, origin: .model, rallyId: "A"),
            .init(id: "serve-B", timestampMs: 5500, side: .review, origin: .model, rallyId: "B"),
            .init(id: "serve-C", timestampMs: 20000, side: .far, origin: .model, rallyId: "C")])
        draft.scoreTracking = try score.jsonValue()
        let before = presentation(draft)
        XCTAssertEqual(before.groups.map(\.id), ["A", "B", "C"])
        let target = before.groups[1]
        var navigation = RallyDeckNavigation()
        navigation.selectInBrowser(target)
        XCTAssertEqual(navigation.selectedId, "B")
        XCTAssertEqual(navigation.listCenterId, "B")
        draft = RallyReview.decide(draft, rally: target, cleanup: [], keep: true)
        draft.scoreTracking = try ScoreReducer.removeServe(score, markerId: "serve-B").jsonValue()
        let reopened = presentation(try JSONDecoder().decode(EditorDraft.self, from: JSONEncoder().encode(draft)))
        XCTAssertEqual(reopened.groups.map(\.id), ["A", "B", "C"])
        XCTAssertTrue(reopened.pendingConfidenceIds.isEmpty)
        XCTAssertEqual(reopened.score.serveMarkers, score.serveMarkers.filter { $0.rallyId != "B" })
        XCTAssertEqual(before.groups.map { RallyReview.noServeSelected(for: $0, tracking: reopened.score, candidates: []) },
                       [false, true, false])
    }

    func testMissingServeIsNeutralUntilExplicitDecisionOrModelRejection() throws {
        let rally = EditableRallyGroup(cuts: [cut("B", 5500, 9000)])
        let score = ScoreTracking(enabled: true)
        XCTAssertFalse(RallyReview.noServeSelected(for: rally, tracking: score, candidates: []))
        var candidate: JSONValue = .object(["id": .string("B"), "verdict": .string("not-serve")])
        XCTAssertTrue(RallyReview.noServeSelected(for: rally, tracking: score, candidates: [candidate]))
        candidate["interval"] = .object(["agreement": .string("neural")])
        XCTAssertFalse(RallyReview.noServeSelected(for: rally, tracking: score, candidates: [candidate]))
        let manual = ScoreReducer.addServe(score, timestampMs: 5500, side: .near, rallyId: rally.id)
        let predictions = ServingSideOutput(candidates: [
            .init(id: "B", anchor: 5.5, intervalEnd: 9, side: .far, verdict: .far)])
        XCTAssertEqual(try ScoreReducer.seedModelMarkers(manual, output: predictions).serveMarkers, manual.serveMarkers)
        let rejected = ScoreReducer.removeServe(manual, markerId: try XCTUnwrap(manual.serveMarkers.first?.id))
        XCTAssertTrue(RallyReview.noServeSelected(for: rally, tracking: rejected, candidates: []))
        XCTAssertTrue(try ScoreReducer.seedModelMarkers(rejected, output: predictions).serveMarkers.isEmpty)
    }

    func testDecisionSelectionFollowsRallyAcrossServeOnlyAndClipReviews() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [
            .init(id: "ready", coreStartMs: 1_000, coreEndMs: 4_000),
            .init(id: "serve", coreStartMs: 12_000, coreEndMs: 16_000),
            cut("clip", 25_000, 30_000),
            .init(id: "cleanup", coreStartMs: 40_000, coreEndMs: 45_000)
        ])
        draft.scoreTracking = try ScoreTracking(serveMarkers: [
            .init(id: "s", timestampMs: 12_000, side: .review, rallyId: "serve")
        ]).jsonValue()
        let cleanup = SuppressionRegion(id: "c", logicalId: "c", startMs: 41_000, endMs: 42_000, eligiblePolicyIds: ["aggressive"])
        let p = presentation(draft, cleanup: [cleanup])
        let queue = RallyReview.queue(presentation: p, ignored: [])
        func selection(_ rally: EditableRallyGroup) -> Bool? {
            RallyReview.selectedDecision(for: rally, queue: queue, effectiveIds: p.keptIds)
        }
        let ready = try XCTUnwrap(p.groups.first { $0.id == "ready" })
        let serve = try XCTUnwrap(RallyReview.neighbor(of: ready, direction: 1, rallies: p.groups))
        XCTAssertEqual(serve.id, "serve")
        XCTAssertEqual(selection(serve), true)
        XCTAssertFalse(RallyReview.canAdvance(focus: nil, selected: serve, queue: queue))
        let previous = try XCTUnwrap(RallyReview.neighbor(of: serve, direction: -1, rallies: p.groups))
        XCTAssertEqual(selection(previous), true)
        XCTAssertNil(selection(try XCTUnwrap(p.groups.first { $0.id == "clip" })))
        XCTAssertNil(selection(try XCTUnwrap(p.groups.first { $0.id == "cleanup" })))
    }
    func testNextReviewAfterRemovalFollowsRallyOrderThroughOverlappingPadding() throws {
        var a = cut("a", 10_000, 14_000), b = cut("b", 17_750, 20_000)
        a.keepEndMs = 16_000
        b.keepStartMs = 15_750
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [a, b, cut("c", 30_000, 35_000)])
        draft.scoreTracking = try ScoreTracking(serveMarkers: [
            .init(id: "s", timestampMs: b.coreStartMs, side: .review, rallyId: b.id)
        ]).jsonValue()
        let initial = presentation(draft)
        let focus = try XCTUnwrap(RallyReview.queue(presentation: initial, ignored: []).first)
        draft = RallyReview.decide(draft, rally: initial.groups[0], cleanup: [], keep: false)
        let p = presentation(draft)
        let queue = RallyReview.queue(presentation: p, ignored: [])
        let next = try XCTUnwrap(RallyReview.nextReview(focus: focus, selected: p.groups[0], rallies: p.groups, queue: queue))
        XCTAssertLessThan(next.startMs, p.groups[0].keepEndMs)
        XCTAssertEqual(next.rallyId, b.id)
        XCTAssertTrue(next.clipReview)
        XCTAssertEqual(next.serveIds, ["s"])
        let previous = try XCTUnwrap(RallyReview.neighbor(of: p.groups[1], direction: -1, rallies: p.groups))
        XCTAssertEqual(previous.id, a.id)
        XCTAssertEqual(RallyReview.selectedDecision(for: previous, queue: queue, effectiveIds: p.keptIds), false)
        XCTAssertNil(RallyReview.nextReview(focus: next, selected: p.groups[1], rallies: p.groups, queue: queue))

        draft = RallyReview.decide(draft, rally: p.groups[1], cleanup: [], keep: true)
        let updated = presentation(draft)
        let remaining = RallyReview.queue(presentation: updated, ignored: [])
        XCTAssertEqual(RallyReview.nextReview(focus: nil, selected: updated.groups[0], rallies: updated.groups,
                                              queue: remaining)?.rallyId, b.id, "Serve-only review must remain reachable")
        draft = RallyReview.decide(draft, rally: updated.groups[2], cleanup: [], keep: true)
        let last = presentation(draft)
        XCTAssertEqual(RallyReview.nextReview(focus: nil, selected: last.groups[2], rallies: last.groups,
                                              queue: RallyReview.queue(presentation: last, ignored: []))?.rallyId, b.id)
    }
    func testNextReviewWaitsForClipCleanupAndEveryServingDecision() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)])
        draft.scoreTracking = try ScoreTracking(serveMarkers: [
            .init(id: "first", timestampMs: 10_000, side: .review, rallyId: "a"),
            .init(id: "second", timestampMs: 13_000, side: .review, rallyId: "a")
        ]).jsonValue()
        let cleanup = SuppressionRegion(id: "cleanup", logicalId: "cleanup", startMs: 11_000, endMs: 12_000, eligiblePolicyIds: ["aggressive"])
        draft.suppressionScopeOverrides[cleanup.logicalId] = "veto-region"
        let initial = presentation(draft, cleanup: [cleanup])
        let focus = try XCTUnwrap(RallyReview.queue(presentation: initial, ignored: []).first)
        func canAdvance(_ draft: EditorDraft) -> Bool {
            let p = presentation(draft, cleanup: [cleanup])
            return RallyReview.canAdvance(focus: focus, selected: p.groups.first { $0.cutIds.contains("a") },
                queue: RallyReview.queue(presentation: p, ignored: []))
        }
        XCTAssertTrue(focus.clipReview); XCTAssertEqual(focus.cleanupIds, ["cleanup"])
        XCTAssertEqual(focus.serveIds, ["first", "second"])
        XCTAssertFalse(canAdvance(draft))
        draft = RallyReview.decide(draft, rally: initial.groups.first { $0.cutIds.contains("a") }, cleanup: [cleanup], keep: true)
        XCTAssertFalse(canAdvance(draft), "Keep resolves clip/cleanup, while both serves still need decisions")
        var score = try ScoreTracking.fromJSON(draft.scoreTracking, durationMs: bounds.endMs)
        score.serveMarkers[0].side = .near; draft.scoreTracking = try score.jsonValue()
        XCTAssertFalse(canAdvance(draft), "Every unresolved serve must be decided")
        draft.scoreTracking = try ScoreReducer.removeServe(score, markerId: "second").jsonValue()
        XCTAssertTrue(canAdvance(draft), "Not a serve resolves the last serving decision")
        XCTAssertEqual(presentation(draft, cleanup: [cleanup]).pendingConfidenceIds, ["b"])
    }
    func testNextReviewGatesSelectedRalliesOpenedWithoutAReviewFocus() {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)])
        let p = presentation(draft), queue = RallyReview.queue(presentation: p, ignored: [])
        XCTAssertFalse(RallyReview.canAdvance(focus: nil, selected: p.groups[0], queue: queue))
        // A regrouped selection must also wait for pending work on another member.
        XCTAssertFalse(RallyReview.canAdvance(focus: nil, selected: .init(cuts: draft.cuts), queue: [queue[1]]))
        draft.reviewedCutIds = ["a"]
        let updated = presentation(draft)
        XCTAssertTrue(RallyReview.canAdvance(focus: nil, selected: updated.groups[0],
            queue: RallyReview.queue(presentation: updated, ignored: [])))
        XCTAssertFalse(RallyReview.canAdvance(focus: nil, selected: updated.groups[0], queue: []))
    }
    func testNextReviewWaitsForOrphanCleanupDecisions() throws {
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("b", 30_000, 35_000)])
        let cleanup = SuppressionRegion(id: "gap", logicalId: "gap", startMs: 10_000, endMs: 12_000, eligiblePolicyIds: ["aggressive"])
        let queue = RallyReview.queue(presentation: presentation(draft, cleanup: [cleanup]), ignored: [])
        let focus = try XCTUnwrap(queue.first)
        XCTAssertNil(focus.rallyId)
        XCTAssertFalse(RallyReview.canAdvance(focus: focus, selected: nil, queue: queue))
        let resolved = RallyReview.decide(draft, rally: nil, cleanup: [cleanup], keep: false)
        XCTAssertTrue(RallyReview.canAdvance(focus: focus, selected: nil,
            queue: RallyReview.queue(presentation: presentation(resolved, cleanup: [cleanup]), ignored: [])))
    }
    func testQueueCoalescesRelatedWorkAndRetainsOrphanEvidence() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000)])
        draft.scoreTracking = try ScoreTracking(serveMarkers: [
            .init(id: "inside", timestampMs: 10_000, side: .review, rallyId: "a"),
            .init(id: "orphan", timestampMs: 40_000, side: .review)
        ]).jsonValue()
        let cleanup = [SuppressionRegion(id: "c", logicalId: "c", startMs: 11_000, endMs: 12_000, eligiblePolicyIds: ["aggressive"]),
            SuppressionRegion(id: "gap", logicalId: "gap", startMs: 30_000, endMs: 32_000, eligiblePolicyIds: ["aggressive"])]
        draft.suppressionScopeOverrides["c"] = "veto-region"
        let queue = RallyReview.queue(presentation: presentation(draft, cleanup: cleanup), ignored: [])
        XCTAssertEqual(queue.map(\.id), ["rally-a", "cleanup-gap", "serve-orphan"])
        XCTAssertTrue(queue[0].clipReview)
        XCTAssertEqual(queue[0].cleanupIds, ["c"])
        XCTAssertEqual(queue[0].serveIds, ["inside"])
        XCTAssertEqual(RallyReview.nextReview(focus: queue[0], selected: nil, rallies: presentation(draft).groups,
                                              queue: Array(queue.dropFirst()))?.id, "cleanup-gap")
        XCTAssertEqual(RallyReview.nextReview(focus: queue[1], selected: nil, rallies: presentation(draft).groups,
                                              queue: [queue[0], queue[2]])?.id, "serve-orphan")
    }
    func testFullyIgnoredEvidenceNeverEntersQueueButPartiallyVisibleWorkDoes() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)])
        draft.ignoredIntervals = [.init(id: "ignore", startMs: 10_000, endMs: 20_000), .init(id: "part", startMs: 30_000, endMs: 31_000)]
        draft.scoreTracking = try ScoreTracking(serveMarkers: [.init(id: "s", timestampMs: 12_000, side: .review)]).jsonValue()
        let queue = RallyReview.queue(presentation: presentation(draft), ignored: draft.ignoredIntervals)
        XCTAssertEqual(queue.map(\.rallyId), ["b"])
        XCTAssertEqual(EditorReview.firstReviewableTime(startMs: queue[0].startMs, endMs: queue[0].endMs, ignored: draft.ignoredIntervals), 31_000)
    }
    func testServeIdentityWinsOverOverlappingPadding() throws {
        var a = cut("a", 10_000, 15_000), b = cut("b", 16_000, 20_000)
        a.keepEndMs = 18_000; b.keepStartMs = 14_000
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [a, b])
        draft.reviewedCutIds = ["a", "b"]
        draft.scoreTracking = try ScoreTracking(serveMarkers: [.init(id: "s", timestampMs: 14_500, side: .review, rallyId: "b")]).jsonValue()
        let p = presentation(draft)
        XCTAssertEqual(RallyReview.queue(presentation: p, ignored: []).first?.rallyId, "b")
        XCTAssertTrue(RallyReview.serves(for: .init(cuts: [a]), in: p.score.serveMarkers).isEmpty)
    }
    func testSeekingIntoGapRetainsSelectionAndOnlyChangesNavigation() {
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)])
        let p = presentation(draft)
        var navigation = RallyDeckNavigation(); navigation.selectedId = "a"; navigation.browsing = true
        navigation.follow(time: 28_000, rallies: p.groups)
        XCTAssertEqual(navigation.selectedId, "a")
        XCTAssertEqual(navigation.listCenterId, "b")
        XCTAssertTrue(navigation.browsing)
        XCTAssertNil(RallyReview.at(28_000, in: p.groups))
        XCTAssertEqual(p.pendingConfidenceIds, ["a", "b"])
        navigation.follow(time: 32_000, rallies: p.groups)
        XCTAssertEqual(navigation.selectedId, "b")
    }
    func testVisitingReviewLeavesAllDraftDecisionsPending() {
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)])
        let p = presentation(draft), queue = RallyReview.queue(presentation: presentation(draft), ignored: [])
        var navigation = RallyDeckNavigation()
        navigation.visit(queue[0]); navigation.visit(queue[1]); navigation.visit(queue[0])
        XCTAssertEqual(p.pendingConfidenceIds, ["a", "b"])
        XCTAssertTrue(draft.reviewedCutIds.isEmpty)
        XCTAssertEqual(navigation.focus?.id, "rally-a")
    }
    func testNeighborsAndTimelineIncludeRemovedAndFullyExcludedRallies() {
        let groups = [cut("a", 3_000, 6_000), cut("removed", 10_000, 12_000, included: false),
                      cut("selected", 20_000, 23_000), cut("excluded", 30_000, 33_000), cut("z", 42_000, 45_000)].map { EditableRallyGroup(cuts: [$0]) }
        XCTAssertEqual(RallyReview.neighbor(of: groups[2], direction: -1, rallies: groups)?.id, "removed")
        XCTAssertEqual(RallyReview.neighbor(of: groups[2], direction: 1, rallies: groups)?.id, "excluded")
        XCTAssertEqual(RallyReview.context(for: groups[2], rallies: groups, bounds: bounds), .init(startMs: 8_000, endMs: 35_000))
    }
    func testMissingRangeClipsToUnoccupiedGapAndCannotCrossIgnoredTime() {
        let occupied: [TimeRange] = [.init(startMs: 10_000, endMs: 15_000), .init(startMs: 19_000, endMs: 21_000), .init(startMs: 24_000, endMs: 28_000)]
        XCTAssertEqual(RallyReview.missingRange(at: 17_000, bounds: bounds, occupied: occupied), .init(startMs: 15_000, endMs: 19_000))
        XCTAssertNil(RallyReview.missingRange(at: 20_000, bounds: bounds, occupied: occupied))
        XCTAssertNil(RallyReview.missingRange(at: 60_000, bounds: bounds, occupied: occupied))
        XCTAssertNil(RallyReview.missingRange(at: 100, bounds: .init(startMs: 0, endMs: 400), occupied: []))
    }
    func testExplicitDecisionsResolveCleanupFragmentsAndClipButNotServe() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000)])
        draft.scoreTracking = try ScoreTracking(serveMarkers: [.init(id: "s", timestampMs: 10_000, side: .review, rallyId: "a")]).jsonValue()
        let cleanup = SuppressionRegion(id: "c", logicalId: "logical", startMs: 11_000, endMs: 12_000, eligiblePolicyIds: ["aggressive"])
        let kept = RallyReview.decide(draft, rally: .init(cuts: draft.cuts), cleanup: [cleanup], keep: true)
        XCTAssertEqual(kept.reviewedCutIds, ["a"])
        XCTAssertEqual(kept.suppressionDecisionOverrides["logical"], "keep")
        XCTAssertTrue(presentation(kept, cleanup: [cleanup]).reviewCuts.isEmpty)
        XCTAssertEqual(presentation(kept, cleanup: [cleanup]).reviewServes.map(\.id), ["s"])
        let removed = RallyReview.decide(kept, rally: .init(cuts: kept.cuts), cleanup: [cleanup], keep: false)
        XCTAssertFalse(removed.cuts[0].included)
        XCTAssertTrue(presentation(removed, cleanup: [cleanup]).intervals.isEmpty)
        XCTAssertEqual(removed.scoreTracking, kept.scoreTracking)
    }
    func testDecisionsOnManualAndMixedRalliesPreserveValidReviewIdentities() throws {
        let inferred = cut("a", 10_000, 15_000)
        let manual = EditableCut(id: "manual", coreStartMs: 16_000, coreEndMs: 20_000, origin: .manual)
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [inferred, manual])
        for keep in [true, false] {
            let manualOnly = RallyReview.decide(draft, rally: .init(cuts: [manual]), cleanup: [], keep: keep)
            XCTAssertTrue(manualOnly.reviewedCutIds.isEmpty)
            let p = presentation(manualOnly)
            let group = try XCTUnwrap(p.groups.first { $0.cutIds.contains(manual.id) })
            XCTAssertEqual(RallyReview.selectedDecision(for: group, queue: RallyReview.queue(presentation: p, ignored: []),
                                                        effectiveIds: p.keptIds), keep)
            try manualOnly.validate(durationMs: bounds.endMs)
            let mixed = RallyReview.decide(draft, rally: .init(cuts: draft.cuts), cleanup: [], keep: keep)
            XCTAssertEqual(mixed.reviewedCutIds, [inferred.id])
            XCTAssertTrue(mixed.cuts.allSatisfy { $0.included == keep })
            try mixed.validate(durationMs: bounds.endMs)
        }
    }
    func testTrimKeepsInRangeFrameAndClampsOnlyExcludedFrameWithServeAlignment() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000)])
        draft.scoreTracking = try ScoreTracking(serveMarkers: [.init(id: "s", timestampMs: 10_000, side: .near, rallyId: "a")]).jsonValue()
        let trimmed = EditorMath.setCoreStart(draft, cutId: "a", valueMs: 11_000, minimumMs: 0)
        let range = TimeRange(startMs: trimmed.cuts[0].coreStartMs, endMs: trimmed.cuts[0].coreEndMs)
        XCTAssertEqual(RallyReview.frameAfterTrim(12_000, range: range), 12_000)
        XCTAssertEqual(RallyReview.frameAfterTrim(10_500, range: range), 11_000)
        XCTAssertEqual(RallyReview.frameAfterTrim(16_000, range: range), 15_000)
        XCTAssertEqual(try ScoreTracking.fromJSON(trimmed.scoreTracking, durationMs: 60_000).serveMarkers[0].timestampMs, 11_000)
        try trimmed.validate(durationMs: 60_000)
    }
    func testUnrelatedEndTrimRetainsFrameInStartPadding() throws {
        var padded = cut("a", 10_000, 15_000); padded.keepStartMs = 8_000; padded.keepEndMs = 17_000
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [padded])
        let trimmed = EditorMath.setCoreEnd(draft, cutId: "a", valueMs: 14_000, maximumMs: 60_000)
        let range = TimeRange(startMs: trimmed.cuts[0].keepStartMs, endMs: trimmed.cuts[0].keepEndMs)
        XCTAssertEqual(range, .init(startMs: 8_000, endMs: 16_000))
        XCTAssertEqual(RallyReview.frameAfterTrim(9_000, range: range), 9_000)
        XCTAssertEqual(RallyReview.frameAfterTrim(16_500, range: range), 16_000)
        try trimmed.validate(durationMs: 60_000)
    }
    func testHourLongGapsKeepBothNeighborsAtTrueSourceTime() {
        let groups = [cut("a", 1_000, 6_000), cut("b", 3_600_000, 3_605_000), cut("c", 7_200_000, 7_205_000)].map { EditableRallyGroup(cuts: [$0]) }
        let window = RallyReview.context(for: groups[1], rallies: groups, bounds: .init(startMs: 0, endMs: 8_000_000))
        XCTAssertEqual(window, .init(startMs: 0, endMs: 7_207_000))
        let scale = RallyTrimScale(core: .init(startMs: 3_600_000, endMs: 3_605_000), bounds: .init(startMs: 0, endMs: 8_000_000), width: 306, context: window)
        XCTAssertEqual(scale.window, window)
        XCTAssertEqual(scale.x(3_601_000) - scale.x(3_600_000), scale.x(2_001_000) - scale.x(2_000_000), accuracy: 0.000001)
        XCTAssertFalse(scale.handles(for: .init(startMs: 3_600_000, endMs: 3_605_000), spreadForTouch: false).spreadForTouch)
        XCTAssertEqual(RallyReview.neighbor(of: groups[1], direction: -1, rallies: groups)?.id, "a")
        XCTAssertEqual(RallyReview.context(for: groups[1], rallies: [groups[1]], bounds: .init(startMs: 0, endMs: 8_000_000)), .init(startMs: 3_592_000, endMs: 3_613_000))
    }
    func testSelectedCoreIsCenteredWithUnequalNeighborGapsAndPadding() {
        var selected = cut("selected", 50_000, 55_000)
        selected.keepStartMs = 43_000; selected.keepEndMs = 56_000
        var previous = cut("previous", 20_000, 25_000)
        previous.keepStartMs = 18_000; previous.keepEndMs = 27_000
        var next = cut("next", 62_000, 67_000)
        next.keepStartMs = 60_000; next.keepEndMs = 69_000
        let groups = [previous, selected, next].map { EditableRallyGroup(cuts: [$0]) }
        let bounds = TimeRange(startMs: 0, endMs: 120_000)
        let context = RallyReview.context(for: groups[1], rallies: groups, bounds: bounds)
        XCTAssertEqual(context, .init(startMs: 16_000, endMs: 89_000))
        let scale = RallyTrimScale(core: .init(startMs: 50_000, endMs: 55_000), bounds: bounds, width: 306, context: context)
        XCTAssertEqual(scale.x(52_500), scale.width / 2, accuracy: 0.000001)
        XCTAssertLessThanOrEqual(context.startMs, previous.keepStartMs)
        XCTAssertGreaterThanOrEqual(context.endMs, next.keepEndMs)
        XCTAssertEqual(scale.x(51_000) - scale.x(50_000), scale.x(31_000) - scale.x(30_000), accuracy: 0.000001)
        for rallies in [Array(groups.prefix(2)), Array(groups.suffix(2))] {
            let window = RallyReview.context(for: groups[1], rallies: rallies, bounds: bounds)
            XCTAssertEqual(window.startMs + window.endMs, selected.coreStartMs + selected.coreEndMs)
        }
    }
    func testMissingRallyRequiresExplicitStartAndValidEndWithoutChangingTheDraft() {
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000)])
        let occupied = [TimeRange(startMs: 10_000, endMs: 15_000)]
        var selection = MissingRallySelection()
        XCTAssertNil(selection.range(endingAt: 20_000, bounds: bounds, occupied: occupied))
        XCTAssertFalse(selection.markStart(at: 12_000, bounds: bounds, occupied: occupied))
        XCTAssertNil(selection.startMs)
        XCTAssertTrue(selection.markStart(at: 20_000, bounds: bounds, occupied: occupied))
        XCTAssertNil(selection.range(endingAt: 19_000, bounds: bounds, occupied: occupied))
        XCTAssertNil(selection.range(endingAt: 20_499, bounds: bounds, occupied: occupied))
        XCTAssertEqual(selection.range(endingAt: 20_500, bounds: bounds, occupied: occupied), .init(startMs: 20_000, endMs: 20_500))
        XCTAssertEqual(selection.range(endingAt: 24_000, bounds: bounds, occupied: occupied), .init(startMs: 20_000, endMs: 24_000))
        XCTAssertEqual(selection.startMs, 20_000, "Seeking or playback must leave the start anchored")
        XCTAssertEqual(draft.cuts.count, 1)
        XCTAssertTrue(draft.userTouchedCutIds.isEmpty)
        selection.reset()
        XCTAssertNil(selection.startMs)
        XCTAssertNil(selection.range(endingAt: 24_000, bounds: bounds, occupied: occupied))
    }
    func testMissingRallyCannotCrossRalliesOrIgnoredFootageAndCanTouchTheirEdges() {
        let occupied = [TimeRange(startMs: 10_000, endMs: 15_000), TimeRange(startMs: 25_000, endMs: 28_000)]
        var selection = MissingRallySelection()
        XCTAssertFalse(selection.markStart(at: 9_600, bounds: bounds, occupied: occupied))
        XCTAssertTrue(selection.markStart(at: 15_000, bounds: bounds, occupied: occupied))
        XCTAssertEqual(selection.range(endingAt: 25_000, bounds: bounds, occupied: occupied), .init(startMs: 15_000, endMs: 25_000))
        XCTAssertNil(selection.range(endingAt: 26_000, bounds: bounds, occupied: occupied))
        XCTAssertNil(selection.range(endingAt: 30_000, bounds: bounds, occupied: occupied), "An end in another gap cannot cross ignored footage")
        XCTAssertEqual(selection.startMs, 15_000)
        XCTAssertEqual(selection.range(endingAt: 20_000, bounds: bounds, occupied: occupied), .init(startMs: 15_000, endMs: 20_000))
    }
    func testMissingRallyUsesGameBoundsAndAllowsAnEndAtTheSourceBoundary() {
        let window = TimeRange(startMs: 5_000, endMs: 50_000)
        var selection = MissingRallySelection()
        XCTAssertFalse(selection.markStart(at: 4_999, bounds: window, occupied: []))
        XCTAssertFalse(selection.markStart(at: 49_501, bounds: window, occupied: []))
        XCTAssertTrue(selection.markStart(at: 49_500, bounds: window, occupied: []))
        XCTAssertEqual(selection.range(endingAt: 50_000, bounds: window, occupied: []), .init(startMs: 49_500, endMs: 50_000))
        XCTAssertNil(selection.range(endingAt: 50_001, bounds: window, occupied: []))
        XCTAssertNil(selection.range(endingAt: 50_000, bounds: window, occupied: [.init(startMs: 49_750, endMs: 50_000)]), "Revalidate against current occupancy at confirmation")
    }
    func testAddModePlaysFullSourceAndPreservesTheRallySelectionUntilCancelled() {
        let groups = [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)].map { EditableRallyGroup(cuts: [$0]) }
        var navigation = RallyDeckNavigation()
        navigation.selectedId = "a"; navigation.browsing = true; navigation.addingMissing = true
        navigation.missingSelection.markStart(at: 24_000, bounds: bounds,
            occupied: groups.map { .init(startMs: $0.keepStartMs, endMs: $0.keepEndMs) })
        navigation.sourceSeek(time: 32_000, rallies: groups)
        XCTAssertEqual(navigation.selectedId, "a")
        XCTAssertEqual(navigation.missingSelection.startMs, 24_000)
        XCTAssertEqual(navigation.playbackRange(rally: groups[0], bounds: bounds), bounds)
        XCTAssertEqual(RallyReview.focusedPlayback(frameMs: 24_000, retained: navigation.playbackRange(rally: groups[0], bounds: bounds)).positionMs, 24_000)
        navigation.addingMissing = false
        XCTAssertEqual(navigation.playbackRange(rally: groups[0], bounds: bounds), bounds)
        navigation.sourceSeek(time: 32_000, rallies: groups)
        XCTAssertEqual(navigation.selectedId, "b")
        navigation.browsing = false
        XCTAssertEqual(navigation.playbackRange(rally: groups[1], bounds: bounds), .init(startMs: 30_000, endMs: 35_000))
    }
    func testOpeningPendingRallyReturnsToReviewAndReadyRallyOpensEditing() {
        let draft = EditorDraft(sourceRevision: "synthetic", cuts: [cut("a", 10_000, 15_000), cut("b", 30_000, 35_000)])
        let p = presentation(draft), queue = RallyReview.queue(presentation: p, ignored: [])
        var navigation = RallyDeckNavigation()
        navigation.browsing = true
        navigation.edit(p.groups[0], queue: queue)
        XCTAssertEqual(navigation.mode(selected: p.groups[0], queue: queue), .review)
        XCTAssertFalse(navigation.editingRally)
        XCTAssertEqual(navigation.focus?.rallyId, "a")
        let remaining = queue.filter { $0.rallyId != "a" }
        navigation.edit(p.groups[0], queue: remaining)
        XCTAssertEqual(navigation.mode(selected: p.groups[0], queue: remaining), .editing)
        navigation.browsing = true
        XCTAssertEqual(navigation.mode(selected: p.groups[0], queue: remaining), .allRallies)
        navigation.addingMissing = true
        XCTAssertEqual(navigation.mode(selected: p.groups[0], queue: remaining), .adding)
        navigation.visit(queue[1])
        XCTAssertEqual(navigation.mode(selected: p.groups[1], queue: queue), .review)
    }
    func testPendingMemberPreventsMergedRallyFromOpeningAsCompletedEditing() {
        let group = EditableRallyGroup(cuts: [cut("a", 10_000, 15_000), cut("b", 16_000, 20_000)])
        let pending = RallyReviewStop(id: "rally-b", rallyId: "b", startMs: 16_000, endMs: 20_000, clipReview: true)
        var navigation = RallyDeckNavigation()
        navigation.edit(group, queue: [pending])
        XCTAssertEqual(navigation.mode(selected: group, queue: [pending]), .review)
        XCTAssertEqual(navigation.focus, pending)
    }
    func testNewPendingWorkReturnsEditingToReviewWithoutLeavingBrowserOrAdd() {
        let group = EditableRallyGroup(cuts: [cut("a", 10_000, 15_000)])
        let pending = RallyReviewStop(id: "rally-a", rallyId: "a", startMs: 10_000, endMs: 15_000, clipReview: true)
        var navigation = RallyDeckNavigation()
        navigation.edit(group, queue: [])
        navigation.reconcileReview(selected: group, queue: [pending])
        XCTAssertEqual(navigation.mode(selected: group, queue: [pending]), .review)
        XCTAssertEqual(navigation.mode(selected: group, queue: []), .review, "Resolving work stays in the review flow")
        navigation.browsing = true
        navigation.reconcileReview(selected: group, queue: [pending])
        XCTAssertEqual(navigation.mode(selected: group, queue: [pending]), .allRallies)
        navigation.addingMissing = true
        navigation.reconcileReview(selected: group, queue: [pending])
        XCTAssertEqual(navigation.mode(selected: group, queue: [pending]), .adding)
    }
    func testSourceColumnsPreserveSourceBoundsAndHaveOneOwnerAtTheMidpoint() {
        let columns = SourceTimelineColumns(bounds: .init(startMs: 4_000, endMs: 24_001))
        XCTAssertEqual(columns.ranges, [.init(startMs: 4_000, endMs: 14_000), .init(startMs: 14_000, endMs: 24_001)])
        XCTAssertEqual(columns.column(at: 4_000), 0)
        XCTAssertEqual(columns.column(at: 13_999), 0)
        XCTAssertEqual(columns.column(at: 14_000), 1)
        XCTAssertEqual(columns.column(at: 24_001), 1)
        XCTAssertEqual(columns.time(in: 0, fraction: 0.5), 9_000)
        XCTAssertEqual(columns.time(in: 0, fraction: 1), 14_000)
        XCTAssertEqual(columns.time(in: 1, fraction: 0), 14_000)
        XCTAssertEqual(columns.time(in: 1, fraction: 0.5), 19_001)
        XCTAssertEqual(columns.time(in: 1, fraction: 1), 24_001)
        XCTAssertEqual(columns.time(in: 0, fraction: -1), 4_000)
        XCTAssertEqual(columns.time(in: 1, fraction: 2), 24_001)
        XCTAssertEqual(columns.time(in: 1, fraction: .nan), 14_000)
    }

}

extension RallyReviewTests {
    func testTurningOffSkipsOnlyServeWorkAndRestoresItWithoutLosingClipChoices() throws {
        var draft = EditorDraft(sourceRevision: "synthetic", cuts: [
            .init(id: "ready", coreStartMs: 1_000, coreEndMs: 3_000),
            .init(id: "side", coreStartMs: 11_000, coreEndMs: 13_000),
            cut("clip", 21_000, 23_000), cut("both", 31_000, 33_000)
        ])
        var game = ScoreTracking(serveMarkers: [
            .init(id: "a", timestampMs: 11_000, side: .review, rallyId: "side"),
            .init(id: "b", timestampMs: 31_000, side: .review, rallyId: "both"),
            .init(id: "c", timestampMs: 32_000, side: .review, rallyId: "both")
        ])
        func queue() -> [RallyReviewStop] { RallyReview.queue(presentation: presentation(draft), ignored: []) }
        draft.scoreTracking = try game.jsonValue()
        let original = queue()
        XCTAssertEqual(original.compactMap(\.rallyId), ["side", "clip", "both"])
        XCTAssertEqual(original.last?.serveIds, ["b", "c"])
        game.enabled = false
        draft.scoreTracking = try game.jsonValue()
        let off = presentation(draft)
        XCTAssertEqual(queue().compactMap(\.rallyId), ["clip", "both"])
        XCTAssertTrue(off.reviewServes.isEmpty)
        XCTAssertEqual(RallyReview.nextReview(focus: original.first, selected: off.groups[1],
            rallies: off.groups, queue: queue())?.rallyId, "clip")
        draft = RallyReview.decide(draft, rally: off.groups[3], cleanup: [], keep: true)
        XCTAssertEqual(queue().compactMap(\.rallyId), ["clip"])
        game.enabled = true
        draft.scoreTracking = try game.jsonValue()
        XCTAssertEqual(queue().last?.serveIds, ["b", "c"])
        XCTAssertEqual(queue().last?.clipReview, false)
    }
}
