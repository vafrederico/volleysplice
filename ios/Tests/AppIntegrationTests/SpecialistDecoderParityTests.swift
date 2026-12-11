import AVFoundation
import CoreVideo
import Foundation
import XCTest
@testable import VolleySplice

/// Byte-for-byte parity tests comparing the VideoToolbox parallel specialist decoder
/// and direct NV12 gray/BGR conversions against legacy AVAssetReader + RGBA sampling,
/// plus ScoreAnalysis.run determinism with cached loaders and overlapped neural serving.
final class SpecialistDecoderParityTests: XCTestCase {

    private final class ProgressRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var fractions: [Double] = []
        private var events: [AnalysisProgressEvent] = []

        func record(fraction: Double) {
            lock.lock()
            fractions.append(fraction)
            lock.unlock()
        }

        func record(event: AnalysisProgressEvent) {
            lock.lock()
            events.append(event)
            lock.unlock()
        }

        var recordedFractions: [Double] {
            lock.lock()
            defer { lock.unlock() }
            return fractions
        }

        var recordedEvents: [AnalysisProgressEvent] {
            lock.lock()
            defer { lock.unlock() }
            return events
        }
    }

    /// Pre-optimization reference path: AVAssetReader + MediaDecoder.sampleRGBA + OpenCV RGBA2GRAY / Swift RGBA->BGR.
    private func decodeLegacy(
        url: URL,
        media: MediaDescription,
        roi: AnalysisRegion,
        servingTimes: [Double],
        sideSwitchTimes: [Double]
    ) async throws -> SpecialistFrameDecoder.Samples {
        try roi.validate()
        let requested = try ServingSideInference.sharedRequestedTimestamps(
            serving: servingTimes,
            sideSwitch: sideSwitchTimes
        )
        let serving = Set(servingTimes)
        let switches = Set(sideSwitchTimes)
        var groups: [[Double]] = []
        for time in requested {
            if let last = groups.last?.last, time - last <= 5 {
                groups[groups.count - 1].append(time)
            } else {
                groups.append([time])
            }
        }
        var result = SpecialistFrameDecoder.Samples()
        result.segments = groups.count
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw AnalysisError.invalid("Missing specialist video track")
        }
        let outputSettings = try await AnalysisVideoColor.outputSettings(for: track)
        for group in groups {
            try SpecialistFrameReader.read(
                asset: asset,
                track: track,
                targets: group,
                duration: media.duration,
                outputSettings: outputSettings
            ) { buffer, pts, indices in
                let targets = group[indices]
                let gray = try targets.contains(where: { serving.contains($0) })
                    ? ServingSideFeatureExtractor.grayscale(MediaDecoder.sampleRGBA(buffer, roi: roi, rotation: media.rotation))
                    : nil
                var bgr: [UInt8]?
                if targets.contains(where: { switches.contains($0) }) {
                    let rgba = try MediaDecoder.sampleRGBA(
                        buffer,
                        roi: roi,
                        rotation: media.rotation,
                        outputWidth: 256,
                        outputHeight: 144
                    )
                    var pixels = [UInt8](repeating: 0, count: 256 * 144 * 3)
                    for p in 0..<(256 * 144) {
                        pixels[p * 3] = rgba[p * 4 + 2]
                        pixels[p * 3 + 1] = rgba[p * 4 + 1]
                        pixels[p * 3 + 2] = rgba[p * 4]
                    }
                    bgr = pixels
                }
                for time in targets {
                    if serving.contains(time) { result.servingGray[time] = gray }
                    if switches.contains(time) { result.sideSwitchBGR[time] = bgr }
                    result.decodedTimes[time] = pts
                }
            }
        }
        return result
    }

    private func buildSampleTargets(duration: Double) -> (serving: [Double], sideSwitch: [Double]) {
        let maxTime = max(0.05, duration - 0.02)
        var serving: [Double] = [
            0.0,
            min(0.15, maxTime),
            min(0.45, maxTime),
            min(duration * 0.5, maxTime),
            maxTime
        ]
        var sideSwitch: [Double] = [
            min(0.15, maxTime),
            min(0.30, maxTime),
            min(duration * 0.75, maxTime),
            maxTime
        ]
        // Include multi-segment gaps (> 5s) when the fixture duration supports it.
        if duration > 6.5 {
            serving.append(min(6.2, maxTime))
            sideSwitch.append(min(6.2, maxTime))
        }
        let sortedServing = Array(Set(serving.filter { $0 >= 0 && $0 < duration })).sorted()
        let sortedSideSwitch = Array(Set(sideSwitch.filter { $0 >= 0 && $0 < duration })).sorted()
        return (sortedServing, sortedSideSwitch)
    }

    func testSpecialistFrameDecoderByteExactParityAcrossFixturesAndRotations() async throws {
        let fixtureNames = [
            "ios-editor-fixture",
            "overlay-fixture-90",
            "overlay-fixture-180",
            "overlay-fixture-270"
        ]
        let rois: [AnalysisRegion] = [
            .fullFrame,
            AnalysisRegion(x: 0.05, y: 0.10, width: 0.88, height: 0.82)
        ]

        for name in fixtureNames {
            let url = try XCTUnwrap(
                Bundle.main.url(forResource: name, withExtension: "mp4"),
                "Missing bundled fixture \(name).mp4"
            )
            let media = try await MediaDecoder.describe(url)
            let prepared = try await VideoToolboxDecoder.prepare(url: url)
            XCTAssertNotNil(prepared, "Expected VideoToolboxDecoder.prepare to succeed for \(name)")

            let (servingTimes, sideSwitchTimes) = buildSampleTargets(duration: media.duration)
            XCTAssertFalse(servingTimes.isEmpty)
            XCTAssertFalse(sideSwitchTimes.isEmpty)

            for roi in rois {
                let recorder = ProgressRecorder()
                let actual = try await SpecialistFrameDecoder.decode(
                    url: url,
                    media: media,
                    roi: roi,
                    servingTimes: servingTimes,
                    sideSwitchTimes: sideSwitchTimes
                ) { fraction, _ in
                    recorder.record(fraction: fraction)
                }
                let expected = try await decodeLegacy(
                    url: url,
                    media: media,
                    roi: roi,
                    servingTimes: servingTimes,
                    sideSwitchTimes: sideSwitchTimes
                )

                XCTAssertEqual(actual.segments, expected.segments, "\(name) segment count mismatch")
                XCTAssertEqual(Set(actual.decodedTimes.keys), Set(expected.decodedTimes.keys), "\(name) decodedTimes key mismatch")
                for (target, expectedPts) in expected.decodedTimes {
                    let actualPts = try XCTUnwrap(actual.decodedTimes[target], "\(name) missing decodedTime for \(target)")
                    XCTAssertEqual(actualPts, expectedPts, accuracy: 1e-9, "\(name) decodedTime mismatch at \(target)")
                }

                XCTAssertEqual(actual.servingGray.count, expected.servingGray.count, "\(name) servingGray count mismatch")
                for (target, expectedGray) in expected.servingGray {
                    let actualGray = try XCTUnwrap(actual.servingGray[target], "\(name) missing servingGray at \(target)")
                    XCTAssertEqual(actualGray, expectedGray, "\(name) servingGray byte mismatch at \(target)")
                }

                XCTAssertEqual(actual.sideSwitchBGR.count, expected.sideSwitchBGR.count, "\(name) sideSwitchBGR count mismatch")
                for (target, expectedBGR) in expected.sideSwitchBGR {
                    let actualBGR = try XCTUnwrap(actual.sideSwitchBGR[target], "\(name) missing sideSwitchBGR at \(target)")
                    XCTAssertEqual(actualBGR, expectedBGR, "\(name) sideSwitchBGR byte mismatch at \(target)")
                }

                let fractions = recorder.recordedFractions
                XCTAssertFalse(fractions.isEmpty, "\(name) emitted no progress")
                XCTAssertTrue(fractions.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 }, "\(name) invalid progress fraction")
                XCTAssertTrue(zip(fractions, fractions.dropFirst()).allSatisfy { $0.0 <= $0.1 }, "\(name) non-monotonic progress")
                XCTAssertEqual(fractions.last ?? 0, 1.0, accuracy: 1e-9, "\(name) final progress should be 1.0")
            }
        }
    }

    func testScoreAnalysisRunDeterminismWithCachedLoadersAndOverlappedSideSwitchNeuralServing() async throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "ios-editor-fixture", withExtension: "mp4"))
        let media = try await MediaDecoder.describe(url)
        let roi = AnalysisRegion.fullFrame
        let duration = media.duration
        let times = try VideoFrameSelection.targets(start: 0, end: duration, fps: 4)
        let zeros = [Float](repeating: 0.1, count: times.count)
        let highDead = [Float](repeating: 0.85, count: times.count)

        let firstEnd = min(duration * 0.4, max(0.5, duration - 1.0))
        let secondStart = min(duration * 0.6, max(firstEnd + 0.25, duration - 0.5))
        let secondEnd = min(duration - 0.05, secondStart + 0.4)
        let ranges: [Interval] = secondEnd > secondStart
            ? [
                Interval(start: 0.1, end: firstEnd, confidence: 0.9, agreement: "neural"),
                Interval(start: secondStart, end: secondEnd, confidence: 0.9, agreement: "neural")
            ]
            : [Interval(start: 0.1, end: max(0.3, duration - 0.1), confidence: 0.9, agreement: "neural")]

        let all = ProductionServeOutput(modelId: "model-1ca43e38eefc", times: times, probabilities: zeros, detections: [])
        let previous = ProductionServeOutput(modelId: "model-9c92b8e9333f", times: times, probabilities: zeros, detections: [])
        let allState = ProductionStateOutput(
            modelId: "model-1ca43e38eefc",
            times: times,
            rallyProbabilities: zeros,
            deadStateProbabilities: highDead
        )
        let prevState = ProductionStateOutput(
            modelId: "model-9c92b8e9333f",
            times: times,
            rallyProbabilities: zeros,
            deadStateProbabilities: highDead
        )
        let switchInput = SideSwitchAnalysisInput(
            intervals: ranges,
            allLabelsV2Components: ranges,
            previousProductionComponents: ranges,
            allLabelsV2State: allState,
            previousProductionState: prevState
        )

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("spec-decoder-parity-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        // Run 1: cold neural run (exercises overlapped SideSwitchFeatureExtractor.visualFeatures + NeuralServingRuntime.evaluate).
        let coldDir = root.appendingPathComponent("neural-cold")
        try FileManager.default.createDirectory(at: coldDir, withIntermediateDirectories: true)
        let coldCache = coldDir.appendingPathComponent("serving.plist")
        let coldRecorder = ProgressRecorder()
        let coldResult = try await ScoreAnalysis.run(
            url: url,
            media: media,
            roi: roi,
            ranges: ranges,
            all: all,
            previous: previous,
            cacheURL: coldCache,
            rallyModel: .maximumCoverage,
            switchInput: switchInput,
            stepProgress: { coldRecorder.record(event: $0) },
            progress: { _, _ in }
        )
        XCTAssertNil(coldResult.error, "Unexpected score error: \(coldResult.error ?? "")")
        XCTAssertTrue(FileManager.default.fileExists(atPath: coldCache.path))

        // Verify .sideSwitch progress is strictly gated until after .servingSide reports fraction == 1.
        let events = coldRecorder.recordedEvents
        let servingDoneIndex = events.firstIndex(where: { $0.step == .servingSide && $0.fraction >= 1.0 - 1e-9 })
        let firstSideSwitchIndex = events.firstIndex(where: { $0.step == .sideSwitch })
        XCTAssertNotNil(servingDoneIndex, "Expected .servingSide to reach fraction 1.0")
        if let servingDoneIndex, let firstSideSwitchIndex {
            XCTAssertGreaterThan(
                firstSideSwitchIndex,
                servingDoneIndex,
                ".sideSwitch progress must not be emitted before .servingSide reaches fraction 1.0"
            )
        }

        // Run 2: second cold neural run in a separate directory (verifies determinism + cached model loaders).
        let coldDir2 = root.appendingPathComponent("neural-cold-2")
        try FileManager.default.createDirectory(at: coldDir2, withIntermediateDirectories: true)
        let coldResult2 = try await ScoreAnalysis.run(
            url: url,
            media: media,
            roi: roi,
            ranges: ranges,
            all: all,
            previous: previous,
            cacheURL: coldDir2.appendingPathComponent("serving.plist"),
            rallyModel: .maximumCoverage,
            switchInput: switchInput,
            progress: { _, _ in }
        )
        XCTAssertNil(coldResult2.error)
        XCTAssertEqual(coldResult2.servingSide, coldResult.servingSide)
        XCTAssertEqual(coldResult2.sideSwitch, coldResult.sideSwitch)

        // Run 3: warm cache reuse in coldDir (verifies single binary plist cache write schema compatibility).
        let warmResult = try await ScoreAnalysis.run(
            url: url,
            media: media,
            roi: roi,
            ranges: ranges,
            all: all,
            previous: previous,
            cacheURL: coldCache,
            rallyModel: .maximumCoverage,
            switchInput: switchInput,
            progress: { _, _ in }
        )
        XCTAssertNil(warmResult.error)
        XCTAssertEqual(warmResult.servingSide, coldResult.servingSide)
        XCTAssertEqual(warmResult.sideSwitch, coldResult.sideSwitch)
    }
}
