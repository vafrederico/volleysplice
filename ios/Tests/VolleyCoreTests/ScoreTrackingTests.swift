import XCTest
@testable import VolleyCore

final class ScoreTrackingTests: XCTestCase {
    private func serve(_ id: String, _ time: Int64, _ side: ServingSide, rallyId: String? = nil) -> ServeMarker {
        .init(id: id, timestampMs: time, side: side, rallyId: rallyId)
    }
    private func output(_ verdict: ServingSideVerdict) -> ServingSideOutput {
        .init(candidates: [.init(id: "R001", anchor: 1, intervalEnd: 2, nearProbability: 0.9, side: .near, verdict: verdict)])
    }
    func testFirstServeEstablishesServerAndNextServesAwardPreviousPoints() {
        let tracking = ScoreTracking(serveMarkers: [serve("S1", 1000, .near), serve("S2", 2000, .near), serve("S3", 3000, .far)])
        let score = ScoreReducer.deriveAt(tracking)
        XCTAssertEqual(score.team1Score, 1); XCTAssertEqual(score.team2Score, 1)
        XCTAssertEqual(score.points.count, 2); XCTAssertEqual(score.servingTeamId, .team2)
        XCTAssertEqual(ScoreReducer.deriveAt(tracking, sourceTimestampMs: 1000).team1Score, 0)
        XCTAssertNil(ScoreReducer.deriveAt(tracking, sourceTimestampMs: 999).servingTeamId)
    }
    func testFinalRallyRemainsUnawardedUntilManualNextServe() throws {
        // Android ScoreReducerTest.finalRallyIsUnawardedUntilManualNextServeExists.
        let oneServe = ScoreTracking(serveMarkers: [serve("S1", 1_000, .near)])
        let unfinished = ScoreReducer.deriveAt(oneServe)
        XCTAssertEqual(unfinished.team1Score, 0)
        XCTAssertTrue(unfinished.points.isEmpty)
        let completed = ScoreReducer.addServe(oneServe, timestampMs: 5_000, side: .near)
        let manual = try XCTUnwrap(completed.serveMarkers.last)
        XCTAssertEqual(manual.origin, .manual)
        XCTAssertEqual(ScoreReducer.deriveAt(completed, sourceTimestampMs: 4_999).team1Score, 0)
        let score = ScoreReducer.deriveAt(completed)
        XCTAssertEqual(score.team1Score, 1)
        XCTAssertEqual(score.team2Score, 0)
        XCTAssertEqual(score.points.map(\.serveMarkerId), [manual.id])
        XCTAssertEqual(oneServe.serveMarkers.count, 1)
    }
    func testFirstLeadingPaddingStopsLookaheadAfterItsFirstServe() {
        // Exact Android firstLeadingPaddingStopsLookingAheadAfterCrossingItsServeMarker fixture.
        let ranges: [ScoreRallyRange] = [.init(coreStartMs: 5_000, coreEndMs: 12_000, keepStartMs: 3_000, keepEndMs: 14_000)]
        let merged: [ScoreMergedRange] = [.init(startMs: 3_000, endMs: 14_000)]
        let crossed = ScoreTracking(serveMarkers: [serve("S1", 2_500, .near), serve("S2", 20_000, .far)])
        for time in [Int64(3_000), 3_500, 4_500] {
            XCTAssertEqual(ScoreReducer.scoreBoundaryTimestamp(time, rallyRanges: ranges, tracking: crossed, mergedRanges: merged), time)
        }
        // Additional guardrail for Android's servesInsidePadding rule: a second
        // serve inside the same leading pad must not be revealed prematurely.
        let multiple = ScoreTracking(serveMarkers: [serve("S2", 4_500, .far), serve("S1", 3_500, .near)])
        let cases: [(Int64, Int64)] = [(2_999, 2_999), (3_000, 3_500), (3_500, 3_500), (4_000, 4_000), (4_500, 4_500), (5_000, 5_000)]
        for (time, expected) in cases {
            let boundary = ScoreReducer.scoreBoundaryTimestamp(time, rallyRanges: ranges, tracking: multiple, mergedRanges: merged)
            XCTAssertEqual(boundary, expected)
            XCTAssertEqual(ScoreReducer.deriveAt(multiple, sourceTimestampMs: boundary).team2Score, time < 4_500 ? 0 : 1)
        }
    }
    func testWireRejectsInvalidOptionalModelSideButAcceptsAbsentOrNull() throws {
        // Android ScoreReducerTest rejects the optional modelSide value "left".
        var json = try ScoreTracking(serveMarkers: [.init(id: "S001", timestampMs: 1_000, side: .near, modelSide: .near)]).jsonValue()
        var marker = try XCTUnwrap(json["serveMarkers"]?.array?.first)
        marker["modelSide"] = .string("left"); json["serveMarkers"] = .array([marker])
        XCTAssertThrowsError(try ScoreTracking.fromJSON(json, durationMs: 5_000))
        marker["modelSide"] = nil; json["serveMarkers"] = .array([marker])
        XCTAssertNil(try ScoreTracking.fromJSON(json, durationMs: 5_000).serveMarkers.first?.modelSide)
        marker["modelSide"] = .null; json["serveMarkers"] = .array([marker])
        XCTAssertNil(try ScoreTracking.fromJSON(json, durationMs: 5_000).serveMarkers.first?.modelSide)
    }
    func testReviewReplayAndSimultaneousSwitch() {
        var replay = serve("S3", 3000, .far); replay.ignorePreviousPoint = true
        let tracking = ScoreTracking(serveMarkers: [serve("S1", 1000, .near), serve("S2", 2000, .review), replay])
        let score = ScoreReducer.deriveAt(tracking)
        XCTAssertEqual(score.team1Score + score.team2Score, 0)
        XCTAssertEqual(score.reviewPointCount, 1); XCTAssertEqual(score.ignoredPointCount, 1)
        let switched = ScoreTracking(serveMarkers: [serve("S1", 1000, .near), serve("S2", 2000, .near)],
                                     sideSwitchMarkers: [.init(id: "X1", timestampMs: 2000)])
        XCTAssertEqual(ScoreReducer.deriveAt(switched).team2Score, 1)
        XCTAssertEqual(ScoreReducer.deriveAt(switched).team1Score, 0)
    }
    func testSourceOrderingAndSwitchDoesNotRetroactivelyChangeServerBetweenServes() {
        let tracking = ScoreTracking(serveMarkers: [serve("B", 1000, .far), serve("A", 1000, .near)],
                                     sideSwitchMarkers: [.init(id: "X", timestampMs: 2000)])
        let score = ScoreReducer.deriveAt(tracking, sourceTimestampMs: 2500)
        XCTAssertEqual(score.points.map(\.serveMarkerId), ["B"])
        XCTAssertEqual(score.team2Score, 1); XCTAssertEqual(score.servingTeamId, .team2)
    }
    func testIgnoredHalfOpenTimesAndExcludedRalliesDoNotDeleteStateOrSwitches() {
        let tracking = ScoreTracking(serveMarkers: [serve("S1", 1000, .near, rallyId: "R1"),
            serve("S2", 2000, .near, rallyId: "R2"), serve("S3", 3000, .near)],
            sideSwitchMarkers: [.init(id: "X1", timestampMs: 1500), .init(id: "X2", timestampMs: 3000, rallyIds: ["R2"])])
        let visible = ScoreReducer.visibleTracking(tracking, ignoredIntervals: [.init(id: "I", startMs: 1000, endMs: 2000)], excludedRallyIds: ["R2"])
        XCTAssertEqual(visible.serveMarkers.map(\.id), ["S3"])
        XCTAssertEqual(visible.sideSwitchMarkers.map(\.id), ["X2"])
        XCTAssertEqual(tracking.serveMarkers.count, 3)
    }
    func testLeadingPaddingAndInternalMergedGaps() {
        let tracking = ScoreTracking(serveMarkers: [serve("S1", 5000, .near), serve("S2", 18000, .far), serve("S3", 30000, .near)])
        let ranges: [ScoreRallyRange] = [.init(coreStartMs: 5000, coreEndMs: 12000, keepStartMs: 3000, keepEndMs: 14000),
                                       .init(coreStartMs: 20000, coreEndMs: 25000, keepStartMs: 16000, keepEndMs: 27000)]
        let cases: [(Int64, Int64)] = [(13000, 13000), (15000, 15000), (16000, 18000), (19000, 19000), (21000, 21000)]
        for (input, expected) in cases {
            XCTAssertEqual(ScoreReducer.scoreBoundaryTimestamp(input, rallyRanges: ranges, tracking: tracking,
                mergedRanges: [.init(startMs: 3000, endMs: 27000)]), expected)
        }
    }
    func testTombstonesPreventReseedingAndPreserveToggle() throws {
        let seeded = try ScoreReducer.seedModelMarkers(ScoreTracking(enabled: false), output: output(.near))
        XCTAssertFalse(seeded.enabled)
        let removed = ScoreReducer.removeServe(seeded, markerId: "serve-R001")
        let reseeded = try ScoreReducer.seedModelMarkers(removed, output: output(.near))
        XCTAssertEqual(reseeded.removedModelMarkerIds, ["serve-R001"]); XCTAssertTrue(reseeded.serveMarkers.isEmpty)
    }
    func testCorrectedNotServeCanonicalizesIdAndRetainsReplayAndManual() throws {
        let tracking = ScoreTracking(serveMarkers: [.init(id: "imported-id", timestampMs: 999, side: .far, origin: .model,
            modelSide: .near, ignorePreviousPoint: true, rallyId: "R001"), serve("S001", 4000, .near)])
        let reseeded = try ScoreReducer.seedModelMarkers(tracking, output: output(.notServe))
        let marker = try XCTUnwrap(reseeded.serveMarkers.first { $0.origin == .model })
        XCTAssertEqual(marker.id, "serve-R001"); XCTAssertEqual(marker.timestampMs, 1000)
        XCTAssertEqual(marker.side, .far); XCTAssertEqual(marker.modelSide, .review); XCTAssertTrue(marker.ignorePreviousPoint)
        XCTAssertTrue(reseeded.serveMarkers.contains { $0.id == "S001" })
        XCTAssertTrue(try ScoreReducer.seedModelMarkers(ScoreTracking(), output: output(.notServe)).serveMarkers.isEmpty)
    }
    func testSwitchSeedingDeletionAndDisableKeepManualMarkers() throws {
        let output = SideSwitchOutput(candidates: [.init(id: "boundary", timestamp: 3, probability: 0.91,
            kind: .adjacentRallyBoundary, sourceRangeIds: ["R1", "R2", "R1"])])
        let initial = ScoreTracking(sideSwitchMarkers: [.init(id: "X001", timestampMs: 1000)])
        let seeded = try ScoreReducer.seedModelMarkers(initial, output: nil, sideSwitchOutput: output)
        XCTAssertEqual(seeded.sideSwitchMarkers[1].rallyIds, ["R1", "R2"])
        XCTAssertEqual(seeded.sideSwitchMarkers[1].modelConfidence, 0.91)
        let disabled = try ScoreReducer.seedModelMarkers(seeded, output: nil, sideSwitchEnabled: false)
        XCTAssertEqual(disabled.sideSwitchMarkers.map(\.id), ["X001"])
        let deleted = ScoreReducer.removeSideSwitch(seeded, markerId: "switch-boundary")
        XCTAssertEqual(try ScoreReducer.seedModelMarkers(deleted, output: nil, sideSwitchOutput: output).sideSwitchMarkers.map(\.id), ["X001"])
    }
    func testWireRoundTripMigrationAndValidation() throws {
        let value = ScoreTracking(team1Name: "Falcons", serveMarkers: [.init(id: "S", timestampMs: 1250, side: .far,
            modelSide: .near, rallyId: "R1")], sideSwitchMarkers: [.init(id: "X", timestampMs: 2000)], removedModelMarkerIds: ["serve-R009"])
        let json = try value.jsonValue()
        XCTAssertEqual(json["serveMarkers"]?.array?.first?["timestamp"], .number(1.25))
        XCTAssertNil(json["serveMarkers"]?.array?.first?["timestampMs"])
        XCTAssertEqual(try ScoreTracking.fromJSON(json, durationMs: 5000), value)
        var legacy = try ScoreTracking().jsonValue(); legacy["version"] = .number(1); legacy["removedModelMarkerIds"] = nil
        XCTAssertEqual(try ScoreTracking.fromJSON(legacy).version, 3)
        var invalid = json; invalid["enabled"] = nil
        XCTAssertThrowsError(try ScoreTracking.fromJSON(invalid))
        invalid = json; invalid["removedModelMarkerIds"] = .array([.string("gone"), .string("gone")])
        XCTAssertThrowsError(try ScoreTracking.fromJSON(invalid))
        XCTAssertThrowsError(try ScoreTracking.fromJSON(json, durationMs: 1000))
        invalid = json; invalid["removedModelMarkerIds"] = .array([.string("S")])
        XCTAssertThrowsError(try ScoreTracking.fromJSON(invalid))
    }
    func testExportScoreKeepsNullsAndSourceSeconds() {
        let score = ScoreReducer.deriveAt(.init(serveMarkers: [serve("A", 1000, .near), serve("B", 2250, .review)])).jsonValue()
        XCTAssertEqual(score["servingTeamId"], .null)
        XCTAssertEqual(score["points"]?.array?.first?["timestamp"], .number(2.25))
        XCTAssertEqual(score["points"]?.array?.first?["winnerTeamId"], .null)
    }
}

extension ScoreTrackingTests {
    func testCorrectionsPreserveHistoryAndSetStartsResetPointsWithoutChangingTeamIdentity() throws {
        var game = ScoreTracking(team1Name: "Cedar", team2Name: "Harbor", serveMarkers: [
            serve("a", 1_000, .near), serve("b", 5_000, .far),
            serve("c", 10_000, .far, rallyId: "r3"), serve("d", 20_000, .near),
            serve("e", 30_000, .near), serve("f", 40_000, .far)
        ], sideSwitchMarkers: [.init(id: "swap", timestampMs: 30_000)])
        var correction = ScoreChange(id: "c1", at: 10_000, kind: .correction, rallyId: "r3")
        correction.team1Score = 12
        correction.team2Score = 11
        var set = ScoreChange(id: "s2", at: 30_000, kind: .set)
        set.winner = 1
        set.nearTeam = 2
        game = game.replacing(set).replacing(correction)
        let corrected = ScoreReducer.deriveAt(game, sourceTimestampMs: 10_000)
        XCTAssertEqual(corrected.team1Score, 12)
        XCTAssertEqual(corrected.team2Score, 11)
        XCTAssertEqual(corrected.servingTeamId, .team2)
        XCTAssertEqual(corrected.points.map(\.serveMarkerId), ["b"])
        game.serveMarkers[1].side = .near
        let next = ScoreReducer.deriveAt(game, sourceTimestampMs: 20_000)
        XCTAssertEqual(next.team1Score, 13)
        XCTAssertEqual(next.team2Score, 11)
        XCTAssertEqual(next.points.map(\.serveMarkerId), ["b", "d"])
        let reset = ScoreReducer.deriveAt(game, sourceTimestampMs: 30_000)
        XCTAssertEqual(reset.team1Score, 0)
        XCTAssertTrue(reset.points.isEmpty)
        XCTAssertEqual(reset.servingTeamId, .team2)
        XCTAssertEqual(game.context(at: 30_000).wins, [1, 0])
        XCTAssertEqual(ScoreReducer.deriveAt(game).team1Score, 1)
        set.winner = 0
        XCTAssertEqual(game.replacing(set).context(at: .max).wins, [0, 0])
        set.winner = 2
        XCTAssertEqual(game.replacing(set).replacing(set).context(at: .max).wins, [0, 1])
        XCTAssertEqual(try ScoreTracking.fromJSON(game.jsonValue()), game)
    }

    func testLaterTrackedSetEnablesEarlierSetsWithinItsMatchWithoutRewritingHistory() throws {
        var game = ScoreTracking(team1Name: "Cedar", team2Name: "Harbor")
        var opening = game.context(at: 0).match
        opening.team1Sets = 1
        opening.team1Score = 7
        var earlier = ScoreChange(at: 10_000, kind: .set)
        earlier.winner = 2
        earlier.trackSets = false
        var correction = ScoreChange(at: 12_000, kind: .correction)
        correction.team2Score = 6
        var tracked = ScoreChange(at: 20_000, kind: .set)
        tracked.winner = 1
        tracked.nearTeam = 2
        tracked.team1Score = 3
        var off = ScoreChange(at: 30_000, kind: .set)
        off.winner = 0
        off.trackSets = false
        var match = ScoreChange(at: 40_000, kind: .match)
        match.team1Name = "Pine"; match.team2Name = "Tide"
        var last = ScoreChange(at: 50_000, kind: .set)
        last.winner = 2
        game.scoreChanges = [last, earlier, tracked, opening, off, match, correction]
        let restored = try ScoreTracking.fromJSON(game.jsonValue())
        XCTAssertTrue(restored.context(at: 0).laterSetTracksWins)
        XCTAssertTrue(restored.context(at: 0).trackSets)
        XCTAssertEqual(restored.context(at: 0).wins, [1, 0])
        XCTAssertEqual(restored.context(at: 0).sides, opening)
        XCTAssertEqual(ScoreReducer.deriveAt(restored, sourceTimestampMs: 0).team1Score, 7)
        let before = restored.context(at: 19_999)
        XCTAssertTrue(before.trackSets)
        XCTAssertTrue(before.laterSetTracksWins)
        XCTAssertEqual(before.sides, earlier)
        XCTAssertEqual(before.latest, correction)
        XCTAssertEqual(before.wins, [1, 1])
        XCTAssertEqual(before.nearTeam, 1)
        XCTAssertEqual(ScoreReducer.deriveAt(restored, sourceTimestampMs: 19_999).team2Score, 6)
        XCTAssertTrue(restored.context(at: 20_000).trackSets)
        XCTAssertFalse(restored.context(at: 20_000).laterSetTracksWins)
        XCTAssertEqual(restored.context(at: 20_000).wins, [2, 1])
        XCTAssertFalse(restored.context(at: 30_000).trackSets)
        XCTAssertFalse(restored.context(at: 39_999).trackSets)
        XCTAssertTrue(restored.context(at: 40_000).trackSets)
        XCTAssertEqual(restored.context(at: 40_000).wins, [0, 0])
        XCTAssertEqual(restored.scoreChanges, game.scoreChanges)

        var undo = restored
        undo.scoreChanges.removeAll { $0.id == tracked.id }
        XCTAssertFalse(undo.context(at: 0).trackSets)
        XCTAssertFalse(undo.context(at: 10_000).trackSets)
        XCTAssertTrue(undo.context(at: 40_000).trackSets)
    }

    func testAppliedAppearanceSeedsOnlyFutureProjectsAndMatches() throws {
        let suite = "scoreboard-test-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let original = BoardStyleDefaults.newProject(enabled: true, from: defaults)
        XCTAssertTrue(original.scoreChanges.isEmpty)
        var first = original.context(at: 0).match
        first.team1Name = "Cedar"
        first.team2Name = "Harbor"
        first.trackSets = true
        var custom = BoardStyle()
        custom.rows = 2
        custom.size = 150
        custom.showSets = false
        custom.colors = ["#16324F", "#FFE36B", "#FFD059", "#24163E", "#673AB7", "#FFFFFF", "#0F766E", "#FFF4C2"]
        first.style = custom
        let edited = original.replacing(first)
        XCTAssertEqual(BoardStyleDefaults.load(from: defaults), BoardStyle(), "A preview alone must not save the preference")
        BoardStyleDefaults.apply(custom, replacing: BoardStyle(), in: defaults)
        var expected = custom
        expected.showSets = true
        for enabled in [true, false] {
            let created = BoardStyleDefaults.newProject(enabled: enabled, from: defaults)
            XCTAssertEqual(created.enabled, enabled)
            let next = try ScoreTracking.fromJSON(created.jsonValue()).context(at: 0)
            XCTAssertEqual(next.style, expected)
            XCTAssertEqual(next.match.team1Name, "Team 1")
            XCTAssertEqual(next.match.team2Name, "Team 2")
            XCTAssertFalse(next.trackSets)
        }
        var second = ScoreChange(at: 5_000, kind: .match)
        second.style = BoardStyleDefaults.load(from: defaults)
        second.team1Name = "Pine"
        second.team2Name = "Tide"
        let saved = try edited.replacing(second).jsonValue()
        BoardStyleDefaults.apply(BoardStyle(), replacing: BoardStyle(), reset: true, in: defaults)
        XCTAssertEqual(BoardStyleDefaults.load(from: defaults), BoardStyle())
        let reopened = try ScoreTracking.fromJSON(saved)
        XCTAssertEqual(reopened.context(at: 0).match, first)
        XCTAssertEqual(reopened.context(at: 5_000).match, second)
        XCTAssertEqual(reopened.context(at: 5_000).style, expected)
        XCTAssertEqual(original.context(at: 0).style, BoardStyle())
    }

    func testNamesAndSetVisibilityCannotReplaceDeviceStyleAndInvalidDefaultsAreIgnored() throws {
        let suite = "scoreboard-test-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        var preferred = BoardStyle()
        preferred.size = 125
        BoardStyleDefaults.apply(preferred, replacing: BoardStyle(), in: defaults)

        // Applying a name edit or changing only set visibility in an older project
        // must not turn that project's other appearance fields into defaults.
        BoardStyleDefaults.apply(BoardStyle(), replacing: BoardStyle(), in: defaults)
        var older = BoardStyle()
        older.showSets = false
        BoardStyleDefaults.apply(older, replacing: BoardStyle(), in: defaults)
        XCTAssertEqual(BoardStyleDefaults.load(from: defaults), preferred)

        BoardStyleDefaults.apply(BoardStyle(), replacing: preferred, in: defaults)
        XCTAssertNil(defaults.data(forKey: BoardStyleDefaults.key))
        preferred.colors = ["#bad"]
        defaults.set(try JSONEncoder().encode(preferred), forKey: BoardStyleDefaults.key)
        XCTAssertEqual(BoardStyleDefaults.load(from: defaults), BoardStyle())
    }

    func testPortableMatchStyleAndStartingSetsSurviveIndependentEdits() throws {
        var game = ScoreTracking(team1Name: "Cedar", team2Name: "Harbor")
        var opening = game.context(at: 0).match
        opening.team1Sets = 1
        opening.trackSets = true
        opening.team1Score = 8
        opening.team2Score = 5
        var match = ScoreChange(id: "next", at: 50_000, kind: .match, rallyId: "r5")
        match.team1Name = "Pine"; match.team2Name = "Bay"
        match.style = BoardStyle(); match.style?.rows = 2; match.style?.size = 125
        game = game.replacing(opening).replacing(match)
        let json = try game.jsonValue()
        XCTAssertEqual(json["scoreChanges"]?.array?.last?["timestamp"]?.double, 50)
        let restored = try ScoreTracking.fromJSON(json)
        XCTAssertEqual(restored.context(at: 0).set, 2)
        XCTAssertEqual(restored.context(at: 49_999).match.team1Name, "Cedar")
        XCTAssertEqual(restored.context(at: 50_000).match.team1Name, "Pine")
        XCTAssertEqual(restored.context(at: 50_000).wins, [0, 0])
        XCTAssertEqual(restored.context(at: 50_000).style.size, 125)
        XCTAssertFalse(restored.context(at: 50_000).trackSets)
        XCTAssertEqual(ScoreReducer.deriveAt(restored, sourceTimestampMs: 0).team1Score, 8)
        XCTAssertEqual(ScoreReducer.deriveAt(restored).team1Score, 0)
        match.style?.size = 124
        XCTAssertThrowsError(try restored.replacing(match).jsonValue())
        match.style?.size = 125
        match.style?.colors[0] = "#ffffff"
        XCTAssertEqual(match.style?.lowContrast(pair: 0), true)
        match.style?.colors[0] = "bad"
        XCTAssertThrowsError(try restored.replacing(match).jsonValue())
    }
}
