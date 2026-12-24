import XCTest
#if canImport(FoundationXML)
import FoundationXML
#endif
@testable import VolleyCore

final class ExportTimelineTests: XCTestCase {
    func testTimelineFilesUseSourceFramesAndContiguousOffsets() throws {
        let source = EditorTimeline(name: "folder/A & B#.mov", durationMs: 30000, fps: 29.97,
                                    width: 1080, height: 1920, channels: 2, sampleRate: 48000)
        let cuts: [FinalCutInterval] = [.init(startMs: 1001, endMs: 3003), .init(startMs: 5005, endMs: 6006)]
        let xml = try source.render(.xml, intervals: cuts)
        XCTAssertTrue(XMLParser(data: Data(xml.utf8)).parse())
        XCTAssertEqual(xml.components(separatedBy: "<pathurl>").count - 1, 6)
        XCTAssertTrue(xml.contains("<start>60</start><end>90</end><in>150</in><out>180</out>"))
        XCTAssertTrue(xml.contains("file://localhost/A%20%26%20B%23.mov"))
        XCTAssertTrue(xml.contains("<linkclipref>clip-2-2</linkclipref>"))
        XCTAssertFalse(xml.contains("folder"))
        let fcpxml = try source.render(.fcpxml, intervals: cuts)
        XCTAssertTrue(XMLParser(data: Data(fcpxml.utf8)).parse())
        XCTAssertTrue(fcpxml.contains("frameDuration=\"1001/30000s\""))
        XCTAssertTrue(fcpxml.contains("A &amp; B#.mov\" offset=\"60060/30000s\" start=\"150150/30000s\" duration=\"30030/30000s\""))
        XCTAssertThrowsError(try source.render(.xml, intervals: []))
        XCTAssertThrowsError(try source.render(.fcpxml, intervals: [.init(startMs: 1, endMs: 2)]))
    }

    func testExactCutBoundaryMapsToNextSourceAndRetainedGapSurvives() throws {
        let timeline = try ExportTimeline(intervals: [.init(startMs: 3000, endMs: 17000), .init(startMs: 28000, endMs: 44000)])
        XCTAssertEqual(timeline.durationMs, 30000)
        XCTAssertEqual(timeline.sourceTimestamp(atOutputMs: 0), 3000)
        XCTAssertEqual(timeline.sourceTimestamp(atOutputMs: 13999), 16999)
        XCTAssertEqual(timeline.sourceTimestamp(atOutputMs: 14000), 28000)
        XCTAssertNil(timeline.sourceTimestamp(atOutputMs: 30000))
        XCTAssertNil(timeline.sourceTimestamp(atOutputMs: -1))
        let joined = try ExportTimeline(intervals: [.init(startMs: 3000, endMs: 44000)])
        XCTAssertEqual(joined.sourceTimestamp(atOutputMs: 17000), 20000)
        XCTAssertThrowsError(try ExportTimeline(intervals: [.init(startMs: 3, endMs: 2)]))
        XCTAssertThrowsError(try ExportTimeline(intervals: [.init(startMs: 0, endMs: 10), .init(startMs: 9, endMs: 20)]))
    }
    func testScoreAppearsInLeadingPaddingButDoesNotJumpInsideJoinedDeadGap() throws {
        let tracking = ScoreTracking(serveMarkers: [.init(id: "S1", timestampMs: 5000, side: .near),
            .init(id: "S2", timestampMs: 20000, side: .far)])
        let ranges: [ScoreRallyRange] = [.init(coreStartMs: 5000, coreEndMs: 12000, keepStartMs: 3000, keepEndMs: 14000),
            .init(coreStartMs: 20000, coreEndMs: 25000, keepStartMs: 16000, keepEndMs: 27000)]
        let timeline = try ExportTimeline(intervals: [.init(startMs: 3000, endMs: 27000)])
        let overlay = PreparedScoreOverlay(tracking: tracking, rallyRanges: ranges)
        let samples: [(outputMs: Int64, team2Score: Int)] = [
            (0, 0), (10999, 0), (11000, 0), (12999, 0),
            (13000, 1), (16999, 1), (17000, 1), (23999, 1)
        ]
        for sample in samples {
            let source = try XCTUnwrap(timeline.sourceTimestamp(atOutputMs: sample.outputMs))
            XCTAssertEqual(overlay.snapshot(at: source).score.team2Score, sample.team2Score,
                           "Incorrect score at output time \(sample.outputMs)")
        }
        XCTAssertEqual(ExportTimeline.pointRevealTimestamp(20000, tracking: tracking, rallyRanges: ranges), 16000)
    }
    func testPointTimelineFadeMatchesAndroidSourceAge() {
        let ages: [Int64] = [-1, 0, 125, 250, 2249, 2250, 2425, 2600]
        let expected: [Float] = [0, 0, 0.5, 1, 1, 1, 0.5, 0]
        XCTAssertEqual(ages.map { ExportTimeline.pointTimelineOpacity(sourceTimestampMs: 1000 + $0, revealTimestampMs: 1000) }, expected)
    }
}
