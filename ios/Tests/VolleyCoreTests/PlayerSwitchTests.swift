import Foundation
import XCTest
@testable import VolleyCore

final class PlayerSwitchTests: XCTestCase {
    private let rallies: [(Double, Double)] = (0..<6).map { i in
        let start = Double(i) * 12
        return (start, start + 4)
    }

    /// A blue stripe on a red BGR patch, matching the Android synthetic fixture.
    private func patch(_ width: Int) -> [UInt8] {
        (0..<(16 * 32 * 3)).map { i in
            let channel = (i / 3) % 16 < 3 + width ? 0 : 2
            return i % 3 == channel ? 255 : 0
        }
    }

    private func people(_ widths: [Int]) throws -> [PlayerSwitch.Person] {
        try widths.enumerated().map { i, width in
            let descriptor = try PlayerSwitch.describe(patch(width))
            return PlayerSwitch.Person(time: Double(i) * 12 + 2, top: 180, bottom: 425, confidence: 1, descriptor: descriptor)
        }
    }

    func testDetectorDecodesOffsetsSuppressesOverlapAndRestoresCoordinates() throws {
        let grid = 56 * 24
        var values = [Float](repeating: -10, count: grid * 5)
        for i in [56 * 10 + 25, 56 * 10 + 26] {
            values[i] = 1
            values[i + grid] = 0
            values[i + 2 * grid] = 0
            values[i + 3 * grid] = 1
            values[i + 4 * grid] = 1
        }
        let result = try PlayerDetector.decode(time: 4, output: values) { left, top, right, bottom in
            XCTAssertEqual([left, top, right, bottom], [96, 27, 108, 57])
            return self.patch(0)
        }
        XCTAssertEqual(result.count, 1)
        let person = try XCTUnwrap(result.first)
        XCTAssertEqual(person.left, 96 * 960.0 / 224, accuracy: 1e-10)
        XCTAssertEqual(person.top, 57 * 960.0 / 224, accuracy: 1e-10)
        XCTAssertEqual(person.descriptor.count, 128)
        for region in 0..<4 {
            XCTAssertEqual((0..<32).filter { person.descriptor[region * 32 + $0] != 0 }, [6, 25, 26])
        }
        XCTAssertEqual(try PlayerDetector.decode(time: 4, output: values).first?.descriptor, [])
        XCTAssertThrowsError(try PlayerDetector.decode(time: 4, output: []))
        XCTAssertThrowsError(try PlayerSwitch.describe([]))
    }

    func testSwitchFeaturesAndProbabilitiesMatchAndroid() throws {
        let observations = try people([0, 1, 0, 3, 4, 3])
        let result = try PlayerSwitch.score(people: observations, ranges: rallies)
        XCTAssertEqual(result.map(\.leftIndex), [1, 2, 3])
        XCTAssertEqual(result.filter(\.selected).map(\.leftIndex), [2])
        let expected = [0.0012298661222812075, 0.9712223592187633, 0.015811288454378913]
        for (gap, reference) in zip(result, expected) { XCTAssertEqual(gap.probability, reference, accuracy: 1e-7) }
        let features = [
            0.9642557024111095, 1.0352238907071791, 0.6914946595377232, 0.5495582829455837,
            0.9941254466307761, 0.47739059889172664, 0.047315746545791626, 1.0,
        ]
        let gap = try XCTUnwrap(result.first(where: \.selected))
        for (actual, reference) in zip(gap.features, features) { XCTAssertEqual(actual, reference, accuracy: 1e-7) }
        let intervals = rallies.map { Interval(start: $0.0, end: $0.1, confidence: 1) }
        let output = try XCTUnwrap(JointScoreInference.switches(
            people: observations, ranges: intervals.reversed(), ids: ["f", "e", "d", "c", "b", "a"]
        ))
        XCTAssertEqual(output.modelId, PlayerSwitch.modelID)
        XCTAssertEqual(output.rows, 3)
        XCTAssertEqual(output.columns, 8)
        XCTAssertEqual(output.features.count, 24)
        XCTAssertEqual(output.candidates.map(\.id), ["switch:boundary:c:d"])
        XCTAssertEqual(output.candidates.first?.timestamp, 32)
        XCTAssertEqual(try JSONDecoder().decode(SideSwitchOutput.self, from: JSONEncoder().encode(output)), output)
    }

    func testStableTeamsAreDistinctFromUnavailableEvidence() throws {
        let observations = try people([0, 0, 0, 0])
        let ranges = rallies.prefix(4).map { Interval(start: $0.0, end: $0.1, confidence: 1) }
        let stable = try XCTUnwrap(JointScoreInference.switches(people: observations, ranges: ranges))
        XCTAssertEqual(stable.rows, 1)
        XCTAssertTrue(stable.candidates.isEmpty)
        XCTAssertNil(try JointScoreInference.switches(people: [], ranges: ranges))
        XCTAssertNil(try JointScoreInference.switches(people: Array(observations.dropFirst()), ranges: ranges))
        var touching = ranges
        touching[1].end = touching[2].start
        XCTAssertNil(try JointScoreInference.switches(people: observations, ranges: touching))
        XCTAssertNil(try JointScoreInference.switches(people: observations, ranges: Array(ranges.prefix(3))))
        XCTAssertThrowsError(try JointScoreInference.switches(people: observations.reversed(), ranges: ranges))
        XCTAssertThrowsError(try PlayerSwitch.score(people: observations, ranges: rallies, cancelled: { true })) {
            XCTAssertTrue($0 is CancellationError)
        }
    }
}
