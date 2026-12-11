import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import XCTest
@testable import VolleySplice

/// Hosted parity tests comparing the optimized VideoToolbox + parallel-chunk + overlapped-audio
/// `AnalysisPipeline` against a pure single-stream sequential `AVAssetReader` reference.
final class VideoPipelineParityTests: XCTestCase {
    private struct ReferenceOutput {
        let times: [Double]
        let decodedTimes: [Double]
        let base: [Float]
        let contextual: [Float]
        let intervals: [Interval]
        let neuralScores: NeuralRallyScores?
    }

    private final class StepRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var events: [AnalysisProgressEvent] = []

        func append(_ event: AnalysisProgressEvent) {
            lock.lock()
            events.append(event)
            lock.unlock()
        }

        func snapshot() -> [AnalysisProgressEvent] {
            lock.lock()
            defer { lock.unlock() }
            return events
        }
    }

    private func fixtureURL(_ name: String) throws -> URL {
        try XCTUnwrap(Bundle.main.url(forResource: name, withExtension: "mp4"), "Missing \(name).mp4")
    }

    private func temporaryRoot(_ prefix: String) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("video-pipeline-parity-\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    /// Pure single-stream sequential `AVAssetReader` reference matching the pre-optimization contract.
    private func referenceAnalyze(
        url: URL,
        roi: AnalysisRegion,
        start requestedStart: Double,
        end requestedEnd: Double,
        rallyModel: RallyModel,
        cacheFolder: URL
    ) async throws -> ReferenceOutput {
        let media = try await MediaDecoder.describe(url)
        try roi.validate()
        let window = try AnalysisWindowBounds.normalize(start: requestedStart, end: requestedEnd, duration: media.duration)
        let start = Double(window.startMs) / 1000
        let end = Double(window.endMs) / 1000
        try FileManager.default.createDirectory(at: cacheFolder, withIntermediateDirectories: true)

        let targets = try VideoFrameSelection.targets(start: start, end: end, fps: 4)
        let neural = try rallyModel.isNeural
            ? NeuralRallyRuntime(
                model: rallyModel,
                media: media,
                roi: roi,
                start: start,
                end: end,
                sourceIdentity: "ref-\(UUID().uuidString)",
                cacheFolder: cacheFolder
            )
            : nil
        let neuralTargets = neural == nil ? [] : try VideoFrameSelection.targets(start: floor(start * 2) / 2, end: end, fps: 2)
        let combinedTargets = Array(Set(targets + neuralTargets)).sorted()

        let asset = AVURLAsset(url: url)
        let loadedVideoTrack = try await asset.loadTracks(withMediaType: .video).first
        let videoTrack = try XCTUnwrap(loadedVideoTrack)
        let videoReader = try AVAssetReader(asset: asset)
        let videoOutput = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: try await AnalysisVideoColor.outputSettings(for: videoTrack)
        )
        videoOutput.alwaysCopiesSampleData = false
        XCTAssertTrue(videoReader.canAdd(videoOutput))
        videoReader.add(videoOutput)
        XCTAssertTrue(videoReader.startReading())
        defer { videoReader.cancelReading() }

        let visualExtractor = VisualFeatureExtractor()
        var times: [Double] = []
        var decodedTimes: [Double] = []
        var visual: [Float] = []
        var neuralRow = 0
        var visualRow = 0

        func consume(_ target: Double, _ pts: Double, _ buffer: CVPixelBuffer) throws {
            if neuralRow < neuralTargets.count && target == neuralTargets[neuralRow], let neural {
                let frame = try MediaDecoder.sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
                try neural.encode(target: target, presentation: pts, rgb: frame.pixels, geometry: frame.geometry)
                neuralRow += 1
            }
            if visualRow < targets.count && targets[visualRow] == target {
                let features = try visualExtractor.extract(MediaDecoder.sampleRGBA(buffer, roi: roi, rotation: media.rotation))
                times.append(target)
                decodedTimes.append(pts)
                visual += features
                visualRow += 1
            }
        }

        var previous: (Double, CVPixelBuffer)?
        var row = 0
        while let sample = videoOutput.copyNextSampleBuffer() {
            let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            if pts >= end { break }
            if let previous, pts == previous.0 { continue }
            let buffer = try XCTUnwrap(CMSampleBufferGetImageBuffer(sample))
            while row < combinedTargets.count && combinedTargets[row] <= pts {
                let chosen: (Double, CVPixelBuffer)
                if let previous, VideoFrameSelection.prefersEarlier(target: combinedTargets[row], earlier: previous.0, later: pts) {
                    chosen = previous
                } else {
                    chosen = (pts, buffer)
                }
                try autoreleasepool { try consume(combinedTargets[row], chosen.0, chosen.1) }
                row += 1
            }
            previous = (pts, buffer)
            if row == combinedTargets.count { break }
        }
        XCTAssertNotEqual(videoReader.status, .failed)
        if let previous {
            while row < combinedTargets.count {
                try autoreleasepool { try consume(combinedTargets[row], previous.0, previous.1) }
                row += 1
            }
        }
        XCTAssertEqual(times, targets)
        XCTAssertEqual(neuralRow, neuralTargets.count)

        let audio = try await referenceAudio(url: url, times: times, start: start, end: end)
        let temporal = try TemporalFeatures.generate(visual: visual, rows: times.count)
        var base: [Float] = []
        base.reserveCapacity(times.count * 104)
        for r in times.indices {
            base += visual[(r * 73)..<((r + 1) * 73)]
            base += temporal[(r * 4)..<((r + 1) * 4)]
            base += audio[(r * 27)..<((r + 1) * 27)]
        }
        let contextual = try FeatureMath.contextualize(times: times, base: base, names: FeatureSchema.base)

        let allModel = try AnalysisPipeline.loadModel("model-1ca43e38eefc")
        let previousModel = try AnalysisPipeline.loadModel("model-9c92b8e9333f")
        let all = try neural == nil
            ? allModel.run(times: times, contextual: contextual, duration: end)
            : allModel.runEvidence(times: times, contextual: contextual, duration: end)
        let prev = try neural == nil
            ? previousModel.run(times: times, contextual: contextual, duration: end)
            : previousModel.runEvidence(times: times, contextual: contextual, duration: end)

        var merged = ProductionEnsemble.merge(allLabelsV2: all.intervals, previousProduction: prev.intervals).compactMap { interval -> Interval? in
            let lower = max(start, interval.start), upper = min(end, interval.end)
            return upper > lower ? Interval(start: lower, end: upper, confidence: interval.confidence, agreement: interval.agreement) : nil
        }
        var neuralScores: NeuralRallyScores?
        if let neural {
            let output = try neural.run(times: times, contextual: contextual, start: start, end: end) { _, _ in }
            merged = output.intervals
            neuralScores = output.scores
        }

        return ReferenceOutput(
            times: times,
            decodedTimes: decodedTimes,
            base: base,
            contextual: contextual,
            intervals: merged,
            neuralScores: neuralScores
        )
    }

    private func referenceAudio(url: URL, times: [Double], start: Double, end: Double) async throws -> [Float] {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
            return [Float](repeating: 0, count: times.count * 27)
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsNonInterleaved: false,
            AVLinearPCMIsBigEndianKey: false
        ])
        output.alwaysCopiesSampleData = false
        XCTAssertTrue(reader.canAdd(output))
        reader.add(output)
        reader.timeRange = CMTimeRange(
            start: CMTime(seconds: start, preferredTimescale: 60000),
            end: CMTime(seconds: end, preferredTimescale: 60000)
        )
        XCTAssertTrue(reader.startReading())
        defer { reader.cancelReading() }
        let extractor = AudioFeatureExtractor()
        while let sample = output.copyNextSampleBuffer() {
            let format = try XCTUnwrap(CMSampleBufferGetFormatDescription(sample))
            let asbd = try XCTUnwrap(CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee)
            let buffer = try XCTUnwrap(CMSampleBufferGetDataBuffer(sample))
            let channels = Int(asbd.mChannelsPerFrame)
            let count = CMSampleBufferGetNumSamples(sample)
            var pcm = [Float](repeating: 0, count: count * channels)
            let status = pcm.withUnsafeMutableBytes {
                CMBlockBufferCopyDataBytes(buffer, atOffset: 0, dataLength: $0.count, destination: $0.baseAddress!)
            }
            XCTAssertEqual(status, kCMBlockBufferNoErr)
            var mono = [Float](repeating: 0, count: count)
            for frame in 0..<count {
                var sum = 0.0
                for ch in 0..<channels { sum += Double(pcm[frame * channels + ch]) }
                mono[frame] = Float(sum / Double(channels))
            }
            let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            let kept = min(mono.count, max(0, Int(ceil((end - pts) * asbd.mSampleRate))))
            try extractor.push(Array(mono.prefix(kept)), timestampSeconds: pts - start, sampleRate: Int(asbd.mSampleRate))
        }
        XCTAssertNotEqual(reader.status, .failed)
        return try extractor.finishAndPool(times.map { $0 - start })
    }

    private func assertParity(
        actual: AnalysisResult,
        expected: ReferenceOutput,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.times, expected.times, "\(context): times mismatch", file: file, line: line)
        XCTAssertEqual(actual.decodedTimes.count, expected.decodedTimes.count, "\(context): decodedTimes count mismatch", file: file, line: line)
        for i in actual.decodedTimes.indices {
            XCTAssertEqual(actual.decodedTimes[i], expected.decodedTimes[i], accuracy: 1e-9,
                           "\(context): decodedTimes[\(i)] mismatch", file: file, line: line)
        }
        XCTAssertEqual(actual.base, expected.base, "\(context): base feature matrix mismatch", file: file, line: line)
        XCTAssertEqual(actual.contextual, expected.contextual, "\(context): contextual feature matrix mismatch", file: file, line: line)
        XCTAssertEqual(actual.intervals, expected.intervals, "\(context): intervals mismatch", file: file, line: line)
        XCTAssertEqual(actual.neuralScores, expected.neuralScores, "\(context): neuralScores mismatch", file: file, line: line)
    }

    func testEndToEndParityAcrossAllRallyModelsOnEditorFixture() async throws {
        let url = try fixtureURL("ios-editor-fixture")
        let media = try await MediaDecoder.describe(url)
        let end = min(4.0, media.duration)
        let root = try temporaryRoot("editor-models")
        defer { try? FileManager.default.removeItem(at: root) }

        for model in [RallyModel.legacy, .maximumCoverage, .balanced] {
            let recorder = StepRecorder()
            let actual = try await AnalysisPipeline.analyze(
                url: url,
                roi: .fullFrame,
                start: 0,
                end: end,
                cacheFolder: root.appendingPathComponent("actual-\(model.rawValue)"),
                rallyModel: model,
                prepareScore: false,
                generateSideSwitchMarkers: false,
                stepProgress: { recorder.append($0) },
                progress: { _, _ in }
            )
            let expected = try await referenceAnalyze(
                url: url,
                roi: .fullFrame,
                start: 0,
                end: end,
                rallyModel: model,
                cacheFolder: root.appendingPathComponent("ref-\(model.rawValue)")
            )
            assertParity(actual: actual, expected: expected, context: "ios-editor-fixture/\(model.rawValue)")

            // Verify overlapped audio never emits `.audio` stepProgress while `.video` is still active.
            let events = recorder.snapshot()
            let lastVideoIdx = events.lastIndex { $0.step == .video }
            let firstAudioIdx = events.firstIndex { $0.step == .audio }
            if let lastVideoIdx, let firstAudioIdx {
                XCTAssertLessThan(lastVideoIdx, firstAudioIdx,
                                  "\(model.rawValue): .audio progress emitted before .video completed")
            }
        }
    }

    func testEndToEndParityOnRotatedFixtures() async throws {
        let root = try temporaryRoot("rotated")
        defer { try? FileManager.default.removeItem(at: root) }

        for name in ["overlay-fixture-90", "overlay-fixture-180", "overlay-fixture-270"] {
            let url = try fixtureURL(name)
            let media = try await MediaDecoder.describe(url)
            let end = min(2.0, media.duration)
            let roi = AnalysisRegion()

            for model in [RallyModel.legacy, .maximumCoverage] {
                let actual = try await AnalysisPipeline.analyze(
                    url: url,
                    roi: roi,
                    start: 0,
                    end: end,
                    cacheFolder: root.appendingPathComponent("actual-\(name)-\(model.rawValue)"),
                    rallyModel: model,
                    prepareScore: false,
                    generateSideSwitchMarkers: false,
                    progress: { _, _ in }
                )
                let expected = try await referenceAnalyze(
                    url: url,
                    roi: roi,
                    start: 0,
                    end: end,
                    rallyModel: model,
                    cacheFolder: root.appendingPathComponent("ref-\(name)-\(model.rawValue)")
                )
                assertParity(actual: actual, expected: expected, context: "\(name)/\(model.rawValue)")
            }
        }
    }

    func testColdVsCachedAVAndEmbeddingCacheExactParity() async throws {
        let url = try fixtureURL("ios-editor-fixture")
        let media = try await MediaDecoder.describe(url)
        let end = min(4.0, media.duration)
        let root = try temporaryRoot("cache-parity")
        defer { try? FileManager.default.removeItem(at: root) }

        let sharedCache = root.appendingPathComponent("shared")
        let legacy = try await AnalysisPipeline.analyze(
            url: url,
            roi: .fullFrame,
            start: 0,
            end: end,
            cacheFolder: sharedCache,
            rallyModel: .legacy,
            prepareScore: false,
            generateSideSwitchMarkers: false,
            progress: { _, _ in }
        )
        XCTAssertFalse(legacy.cacheHit)

        for model in [RallyModel.maximumCoverage, .balanced] {
            let cold = try await AnalysisPipeline.analyze(
                url: url,
                roi: .fullFrame,
                start: 0,
                end: end,
                cacheFolder: root.appendingPathComponent("cold-\(model.rawValue)"),
                rallyModel: model,
                prepareScore: false,
                generateSideSwitchMarkers: false,
                progress: { _, _ in }
            )
            XCTAssertFalse(cold.cacheHit)
            XCTAssertNil(cold.stageSeconds["embeddingVideoPass"])

            // Cached AV path exercises MediaDecoder.embeddings(..., neuralRuntime:).
            let cachedAV = try await AnalysisPipeline.analyze(
                url: url,
                roi: .fullFrame,
                start: 0,
                end: end,
                cacheFolder: sharedCache,
                rallyModel: model,
                prepareScore: false,
                generateSideSwitchMarkers: false,
                progress: { _, _ in }
            )
            XCTAssertTrue(cachedAV.cacheHit)
            XCTAssertNotNil(cachedAV.stageSeconds["embeddingVideoPass"])
            XCTAssertEqual(cachedAV.times, cold.times)
            XCTAssertEqual(cachedAV.decodedTimes, cold.decodedTimes)
            XCTAssertEqual(cachedAV.base, cold.base)
            XCTAssertEqual(cachedAV.contextual, cold.contextual)
            XCTAssertEqual(cachedAV.intervals, cold.intervals)
            XCTAssertEqual(cachedAV.neuralScores, cold.neuralScores)

            // Warm embedding cache hit skips embeddingVideoPass.
            let warmAll = try await AnalysisPipeline.analyze(
                url: url,
                roi: .fullFrame,
                start: 0,
                end: end,
                cacheFolder: sharedCache,
                rallyModel: model,
                prepareScore: false,
                generateSideSwitchMarkers: false,
                progress: { _, _ in }
            )
            XCTAssertTrue(warmAll.cacheHit)
            XCTAssertNil(warmAll.stageSeconds["embeddingVideoPass"])
            XCTAssertEqual(warmAll.intervals, cold.intervals)
            XCTAssertEqual(warmAll.neuralScores, cold.neuralScores)
        }
    }

    func testPartialWindowParity() async throws {
        let url = try fixtureURL("ios-editor-fixture")
        let media = try await MediaDecoder.describe(url)
        let start = 0.26
        let end = min(2.1, media.duration)
        let root = try temporaryRoot("partial-window")
        defer { try? FileManager.default.removeItem(at: root) }

        for model in [RallyModel.legacy, .maximumCoverage] {
            let actual = try await AnalysisPipeline.analyze(
                url: url,
                roi: AnalysisRegion(),
                start: start,
                end: end,
                cacheFolder: root.appendingPathComponent("actual-\(model.rawValue)"),
                rallyModel: model,
                prepareScore: false,
                generateSideSwitchMarkers: false,
                progress: { _, _ in }
            )
            let expected = try await referenceAnalyze(
                url: url,
                roi: AnalysisRegion(),
                start: start,
                end: end,
                rallyModel: model,
                cacheFolder: root.appendingPathComponent("ref-\(model.rawValue)")
            )
            assertParity(actual: actual, expected: expected, context: "partial-window/\(model.rawValue)")
        }
    }

    func testCleanCancellation() async throws {
        let url = try fixtureURL("ios-editor-fixture")
        let media = try await MediaDecoder.describe(url)
        let end = min(4.0, media.duration)
        let root = try temporaryRoot("cancellation")
        defer { try? FileManager.default.removeItem(at: root) }

        let task = Task {
            try await AnalysisPipeline.analyze(
                url: url,
                roi: .fullFrame,
                start: 0,
                end: end,
                cacheFolder: root.appendingPathComponent("cancelled"),
                rallyModel: .maximumCoverage,
                prepareScore: false,
                generateSideSwitchMarkers: false,
                progress: { _, _ in }
            )
        }
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Expected CancellationError from cancelled analysis")
        } catch is CancellationError {
            // Expected.
        }
    }
}
