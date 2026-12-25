import XCTest
@testable import VolleyCore

final class ScoreOverlayTests: XCTestCase {
    private func prepared() -> PreparedScoreOverlay {
        .init(tracking: .init(team1Name: "Falcons", team2Name: "Waves", serveMarkers: [
            .init(id: "S1", timestampMs: 1000, side: .near),
            .init(id: "S2", timestampMs: 5000, side: .near),
            .init(id: "S3", timestampMs: 10000, side: .far)]), rallyRanges: [
                .init(coreStartMs: 1000, coreEndMs: 3000, keepStartMs: 500, keepEndMs: 3500),
                .init(coreStartMs: 5000, coreEndMs: 8000, keepStartMs: 4000, keepEndMs: 8500),
                .init(coreStartMs: 10000, coreEndMs: 13000, keepStartMs: 9000, keepEndMs: 13500)])
    }
    func testAndroidScoreLabelsAndPalette() {
        XCTAssertEqual([0, 9, 10, 123, -1].map(ScoreOverlay.formatScore), ["00", "09", "10", "123", "00"])
        XCTAssertEqual(ScoreOverlay.formatTeamLabel("Falcons", serving: true), "Falcons \u{1F3D0}")
        XCTAssertEqual(ScoreOverlay.formatTeamLabel("Falcons", serving: false), "Falcons")
        XCTAssertEqual(ScoreOverlay.team1RGB, 0xd9342b)
        XCTAssertEqual(ScoreOverlay.team2RGB, 0x2367c9)
    }
    func testPointTimelineAppearsInLeadingPaddingAndFadesInSourceTime() {
        let model = prepared()
        XCTAssertTrue(model.snapshot(at: 3999).points.isEmpty)
        let first = model.snapshot(at: 4000)
        XCTAssertEqual(first.points.map(\.serveMarkerId), ["S2"])
        XCTAssertEqual(first.points.map(\.teamPointNumber), [1])
        XCTAssertEqual(first.revealTimestampMs, 4000)
        XCTAssertEqual(first.effectiveTimestampMs, 5000)
        XCTAssertEqual(first.currentServeId, "S2")
        XCTAssertEqual(model.snapshot(at: 5125).effectiveTimestampMs, 5125)
        XCTAssertEqual([4000, 4125, 4250, 6250, 6425, 6600].map { model.snapshot(at: $0).opacity }, [0, 0.5, 1, 1, 0.5, 0])
        XCTAssertEqual(model.snapshot(at: 8999).score.servingTeamId, .team1)
        XCTAssertEqual(model.snapshot(at: 9000).score.servingTeamId, .team2)
        XCTAssertEqual(model.snapshot(at: 9250).points.map(\.teamPointNumber), [1, 1])
        XCTAssertEqual(model.snapshot(at: 9250).points.map(\.winnerTeamId), [.team1, .team2])
    }
    func testCutMappingDoesNotRestartFadeAndExactCutUsesNextSource() throws {
        let model = prepared()
        let timeline = try ExportTimeline(intervals: [.init(startMs: 4000, endMs: 5000), .init(startMs: 6000, endMs: 6800), .init(startMs: 9000, endMs: 10000)])
        XCTAssertEqual(model.snapshot(at: try XCTUnwrap(timeline.sourceTimestamp(atOutputMs: 125))).opacity, 0.5)
        XCTAssertEqual(timeline.sourceTimestamp(atOutputMs: 1000), 6000)
        XCTAssertEqual(model.snapshot(at: try XCTUnwrap(timeline.sourceTimestamp(atOutputMs: 1000))).opacity, 1)
        XCTAssertEqual(model.snapshot(at: try XCTUnwrap(timeline.sourceTimestamp(atOutputMs: 1425))).opacity, 0.5)
        XCTAssertEqual(model.snapshot(at: try XCTUnwrap(timeline.sourceTimestamp(atOutputMs: 1600))).opacity, 0)
        XCTAssertEqual(model.snapshot(at: try XCTUnwrap(timeline.sourceTimestamp(atOutputMs: 1925))).opacity, 0.5)
    }
    func testAndroidIntegerMeasurementsAndTrailingPointWindow() {
        let snapshot = PreparedScoreOverlay(tracking: .init(), rallyRanges: []).snapshot(at: 0)
        let layout = ScoreOverlay.layout(videoWidth: 1920, videoHeight: 1080, snapshot: snapshot) { _, _ in 200 }
        XCTAssertEqual(layout.team1Width, 234); XCTAssertEqual(layout.team2Width, 234)
        XCTAssertEqual(layout.width, 648); XCTAssertEqual(layout.height, 69)
        let points = (0..<38).map { ScorePointTimelineEntry(serveMarkerId: "S\($0 + 1)", winnerTeamId: $0 % 2 == 0 ? .team1 : .team2, teamPointNumber: $0 / 2 + 1) }
        let visible = ScoreOverlay.visiblePoints(videoWidth: 1920, layout: layout, points: points)
        XCTAssertEqual(visible.count, 31)
        XCTAssertEqual(visible.first?.serveMarkerId, "S8"); XCTAssertEqual(visible.last?.serveMarkerId, "S38")
        let point = ScoreOverlay.pointLayout(videoWidth: 1920, videoHeight: 1080, score: layout, pointCount: visible.count)
        XCTAssertEqual(point.startX, 648)
        XCTAssertEqual(point.columnSpacing, Float(layout.height) * 0.58, accuracy: 0.0001)
        XCTAssertLessThanOrEqual(point.columnSpacing * Float(visible.count), Float(1920 - layout.width))
        XCTAssertGreaterThan(point.team2CenterY, point.team1CenterY)
        XCTAssertGreaterThan(point.circleRadius, Float(layout.height) * 0.17)
        XCTAssertGreaterThanOrEqual(point.lineWidth, 2)
    }
    func testLongNamesAndPortraitNeverReserveNegativePointWidth() {
        let model = PreparedScoreOverlay(tracking: .init(team1Name: String(repeating: "Long first ", count: 10),
            team2Name: String(repeating: "Long second ", count: 12)), rallyRanges: [])
        for (width, height) in [(640, 480), (1920, 1080), (3840, 2160), (240, 320)] {
            let layout = ScoreOverlay.layout(videoWidth: width, videoHeight: height, snapshot: model.snapshot(at: 0)) { text, font in Double(text.count * font) * 0.55 }
            XCTAssertTrue((36...76).contains(layout.height))
            XCTAssertLessThanOrEqual(layout.width, max(Int((Double(layout.height) * 2.25).rounded()) * 2 + layout.scoreWidth * 2, Int(Double(width) * 0.96)))
            XCTAssertEqual(layout.borderWidth, min(width, height) >= 720 ? 2 : 1)
            let point = ScoreOverlay.pointLayout(videoWidth: width, videoHeight: height, score: layout, pointCount: 10)
            XCTAssertGreaterThanOrEqual(point.columnSpacing, 0)
        }
    }
    func testIgnoredReviewAndExcludedPointsDoNotBecomeTimelineEntries() {
        let tracking = ScoreTracking(serveMarkers: [
            .init(id: "S1", timestampMs: 1000, side: .near),
            .init(id: "S2", timestampMs: 5000, side: .near, ignorePreviousPoint: true),
            .init(id: "S3", timestampMs: 10000, side: .review),
            .init(id: "S4", timestampMs: 15000, side: .far),
            .init(id: "S5", timestampMs: 20000, side: .near),
            .init(id: "S6", timestampMs: 23000, side: .near, rallyId: "R6")])
        let visible = ScoreReducer.visibleTracking(tracking,
            ignoredIntervals: [.init(id: "I1", startMs: 19000, endMs: 21000, reason: "")], excludedRallyIds: ["R6"])
        let snapshot = PreparedScoreOverlay(tracking: visible, rallyRanges: []).snapshot(at: 25000)
        XCTAssertEqual(snapshot.points.map(\.serveMarkerId), ["S4"])
        XCTAssertEqual(snapshot.points.map(\.teamPointNumber), [1])
        XCTAssertEqual(snapshot.score.ignoredPointCount, 1); XCTAssertEqual(snapshot.score.reviewPointCount, 1)
        XCTAssertEqual(snapshot.revealTimestampMs, 15000); XCTAssertEqual(snapshot.opacity, 0)
    }
}

extension ScoreOverlayTests {
    func testImplicitOpeningShowsZeroWinsBeforeTrackedSetAndRespectsMatchVisibility() {
        var next = ScoreChange(at: 10_000, kind: .set)
        next.winner = 1
        next.team2Score = 4
        let game = ScoreTracking(serveMarkers: [
            .init(id: "a", timestampMs: 1_000, side: .near),
            .init(id: "b", timestampMs: 5_000, side: .far)
        ]).replacing(next)
        let playback = PreparedScoreOverlay(tracking: game, rallyRanges: [])
        XCTAssertEqual(playback.snapshot(at: 0).sets, [0, 0])
        let earlier = playback.snapshot(at: 9_999)
        XCTAssertEqual(earlier.sets, [0, 0])
        XCTAssertEqual(earlier.score.team2Score, 1)
        XCTAssertEqual(playback.snapshot(at: 10_000).sets, [1, 0])
        XCTAssertEqual(playback.snapshot(at: 10_000).score.team2Score, 4)
        var opening = game.context(at: 0).match
        opening.style = BoardStyle()
        opening.style?.showSets = false
        let hidden = game.replacing(opening)
        XCTAssertTrue(hidden.context(at: 0).trackSets)
        XCTAssertNil(PreparedScoreOverlay(still: hidden, at: 0).snapshot(at: 0).sets)
        XCTAssertNil(PreparedScoreOverlay(tracking: hidden, rallyRanges: []).snapshot(at: 10_000).sets)
    }

    func testMatchStartsDuringJoinedPaddingWithoutLeakingIntoPreviousRally() {
        var match = ScoreChange(at: 60_000, kind: .match, rallyId: "b")
        match.team1Name = "Oak"; match.team2Name = "Elm"
        match.team1Score = 4
        match.style = BoardStyle(); match.style?.rows = 2
        let game = ScoreTracking(team1Name: "Pine", serveMarkers: [
            .init(id: "a", timestampMs: 50_000, side: .near),
            .init(id: "b", timestampMs: 60_000, side: .far, rallyId: "b")
        ]).replacing(match)
        let ranges: [ScoreRallyRange] = [
            .init(coreStartMs: 50_000, coreEndMs: 57_000, keepStartMs: 48_000, keepEndMs: 59_000),
            .init(coreStartMs: 60_000, coreEndMs: 65_000, keepStartMs: 58_000, keepEndMs: 67_000)
        ]
        let prepared = PreparedScoreOverlay(tracking: game, rallyRanges: ranges,
            mergedRanges: [.init(startMs: 48_000, endMs: 67_000)])
        XCTAssertEqual(prepared.snapshot(at: 57_999).team1Name, "Pine")
        XCTAssertEqual(prepared.snapshot(at: 58_000).team1Name, "Oak")
        XCTAssertEqual(prepared.snapshot(at: 58_000).style.rows, 2)
        let still = PreparedScoreOverlay(still: game, at: 60_000).snapshot(at: 60_000)
        XCTAssertEqual(still.score, prepared.snapshot(at: 58_000).score)
        XCTAssertEqual(still.style, prepared.snapshot(at: 58_000).style)
        XCTAssertEqual(prepared.snapshot(at: 58_000).score.team1Score, 4)
        XCTAssertEqual(prepared.snapshot(at: 58_000).score.servingTeamId, .team2)
        XCTAssertEqual(prepared.snapshot(at: 56_000).team1Name, "Pine")
        var overlapping = ranges
        overlapping[1].keepStartMs = 56_000
        let overlap = PreparedScoreOverlay(tracking: game, rallyRanges: overlapping)
        XCTAssertEqual(overlap.snapshot(at: 56_500).team1Name, "Pine")
        XCTAssertEqual(overlap.snapshot(at: 57_000).team1Name, "Oak")
    }

    func testSizeScalesAllCellsAndTypographyAndTwoRowsAlign() {
        var snapshot = prepared().snapshot(at: 4_000)
        snapshot.sets = [1, 0]
        for rows in [1, 2] {
            snapshot.style.rows = rows
            let layouts = [75, 100, 125, 160].map { size in
                snapshot.style.size = size
                return ScoreOverlay.layout(videoWidth: 1920, videoHeight: 1080, snapshot: snapshot) { text, font in
                    Double(text.count * font) * 0.55
                }
            }
            for (a, b) in zip(layouts, layouts.dropFirst()) {
                XCTAssertLessThan(a.width, b.width)
                XCTAssertLessThan(a.height, b.height)
                XCTAssertLessThan(a.fontSize, b.fontSize)
                XCTAssertLessThan(a.scoreWidth, b.scoreWidth)
                XCTAssertLessThan(a.setWidth, b.setWidth)
                XCTAssertLessThan(a.team1Width, b.team1Width)
                XCTAssertLessThan(a.horizontalPadding, b.horizontalPadding)
                if rows == 2 { XCTAssertEqual(b.team1Width, b.team2Width) }
            }
            let narrow = ScoreOverlay.layout(videoWidth: 220, videoHeight: 400, snapshot: snapshot) { _, _ in 600 }
            XCTAssertLessThanOrEqual(narrow.width, 220)
            XCTAssertGreaterThan(narrow.scoreWidth, 0)
        }
    }
}
