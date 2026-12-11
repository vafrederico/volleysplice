import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import XCTest
@testable import VolleySplice

final class VideoToolboxParityTests: XCTestCase {
    private struct ReferenceFrame {
        let pts: Double
        let cleanRect: CGRect
        let ycbcrMatrix: String?
        let rgba: [UInt8]
        let embeddingPixels: [Float]
        let embeddingGeometry: NeuralImageGeometry
    }

    private func decodeReferenceFrames(
        url: URL,
        media: MediaDescription,
        roi: AnalysisRegion = .fullFrame
    ) async throws -> [ReferenceFrame] {
        let asset = AVURLAsset(url: url)
        let loadedTrack = try await asset.loadTracks(withMediaType: .video).first
        let track = try XCTUnwrap(loadedTrack)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: try await AnalysisVideoColor.outputSettings(for: track)
        )
        output.alwaysCopiesSampleData = false
        XCTAssertTrue(reader.canAdd(output))
        reader.add(output)
        XCTAssertTrue(reader.startReading())
        defer { reader.cancelReading() }

        var frames: [ReferenceFrame] = []
        while let sample = output.copyNextSampleBuffer() {
            let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            let buffer = try XCTUnwrap(CMSampleBufferGetImageBuffer(sample))
            let rgba = try MediaDecoder.sampleRGBA(buffer, roi: roi, rotation: media.rotation)
            let embedding = try MediaDecoder.sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
            let matrix = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil) as? String
            frames.append(ReferenceFrame(
                pts: pts,
                cleanRect: CVImageBufferGetCleanRect(buffer),
                ycbcrMatrix: matrix,
                rgba: rgba,
                embeddingPixels: embedding.pixels,
                embeddingGeometry: embedding.geometry
            ))
        }
        XCTAssertNotEqual(reader.status, .failed)
        return frames
    }

    func testFullFrameAndPixelParityAcrossAllBundledFixtures() async throws {
        let fixtureNames = [
            "ios-editor-fixture",
            "ios-export-fixture",
            "overlay-fixture",
            "overlay-fixture-90",
            "overlay-fixture-180",
            "overlay-fixture-270"
        ]
        for name in fixtureNames {
            let url = try XCTUnwrap(Bundle.main.url(forResource: name, withExtension: "mp4"), "Missing \(name).mp4")
            let media = try await MediaDecoder.describe(url)
            let reference = try await decodeReferenceFrames(url: url, media: media)
            XCTAssertFalse(reference.isEmpty, "\(name) produced no reference frames")

            let openedDecoder = try await VideoToolboxDecoder.open(url: url)
            let decoder = try XCTUnwrap(
                openedDecoder,
                "VideoToolboxDecoder failed to open SDR H.264 fixture \(name)"
            )
            defer { decoder.close() }

            let sampleCount = decoder.trackIndex.sampleCount
            XCTAssertEqual(sampleCount, reference.count, "Sample count mismatch for \(name)")

            var decodedCount = 0
            let stats = try decoder.decodeRange(
                startIndex: 0,
                endIndex: sampleCount,
                materializedIndices: Set(0..<sampleCount)
            ) { _, pts, buffer in
                let ref = reference[decodedCount]
                XCTAssertEqual(pts, ref.pts, accuracy: 1e-9, "\(name) frame \(decodedCount) PTS mismatch")
                XCTAssertEqual(
                    CVImageBufferGetCleanRect(buffer),
                    ref.cleanRect,
                    "\(name) frame \(decodedCount) clean rect mismatch"
                )
                let vtMatrix = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil) as? String
                XCTAssertEqual(vtMatrix, ref.ycbcrMatrix, "\(name) frame \(decodedCount) YCbCr matrix mismatch")

                let vtRgba = try MediaDecoder.sampleRGBA(buffer, roi: .fullFrame, rotation: media.rotation)
                XCTAssertEqual(vtRgba, ref.rgba, "\(name) frame \(decodedCount) RGBA mismatch")

                let vtEmbedding = try MediaDecoder.sampleEmbeddingFrame(buffer, roi: .fullFrame, rotation: media.rotation)
                XCTAssertEqual(vtEmbedding.geometry, ref.embeddingGeometry, "\(name) frame \(decodedCount) geometry mismatch")
                XCTAssertEqual(vtEmbedding.pixels, ref.embeddingPixels, "\(name) frame \(decodedCount) embedding float mismatch")

                decodedCount += 1
            }

            XCTAssertEqual(decodedCount, reference.count, "\(name) incomplete frame callback count")
            XCTAssertEqual(stats.materializedFramesDelivered, sampleCount)
            XCTAssertEqual(stats.skippedNonReferenceFrames, 0)
            XCTAssertEqual(stats.decodeOnlyReferenceFrames, 0)
        }
    }

    func testPartialWindowDoNotOutputFrameNonRefSkipAndParallelClosedGopChunksParity() async throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "ios-editor-fixture", withExtension: "mp4"))
        let media = try await MediaDecoder.describe(url)
        let roi = AnalysisRegion()
        let reference = try await decodeReferenceFrames(url: url, media: media, roi: roi)

        let preparedSource = try await VideoToolboxDecoder.prepare(url: url)
        let prepared = try XCTUnwrap(preparedSource)
        let probeReader = prepared.makeReader()
        defer { probeReader.close() }

        let targets = try VideoFrameSelection.targets(start: 2.5, end: 16.5, fps: 4)
        let plan = try VideoDecodePlan.planMainVideo(
            ptsSeconds: prepared.trackIndex.ptsSeconds,
            syncIndices: prepared.trackIndex.syncSampleIndices,
            cleanCutIndices: prepared.trackIndex.cleanClosedGopCutIndices,
            targets: targets,
            end: 16.5,
            maxChunks: 2,
            minParallelTotalPackets: 80,
            minChunkPackets: 40,
            minParallelTargets: 8,
            isIdr: { prepared.isSampleIdr($0, using: probeReader) }
        )

        XCTAssertGreaterThan(plan.startSampleIndex, 0, "Clipped window must skip leading closed GOPs")
        XCTAssertLessThan(plan.endSampleIndexExclusive, prepared.trackIndex.sampleCount, "Clipped window must trim tail")
        XCTAssertEqual(plan.chunks.count, 2, "Should split 14s window across 2 verified closed-GOP chunks")

        // 1. Single decoder verifying DoNotOutputFrame + disposable non-ref skipping.
        let singleDecoder = try VideoToolboxDecoder(prepared: prepared)
        defer { singleDecoder.close() }

        var singleRgbaBySample: [Int: [UInt8]] = [:]
        var singlePtsOrder: [Double] = []
        let singleStats = try singleDecoder.decodeRange(
            startIndex: plan.startSampleIndex,
            endIndex: plan.endSampleIndexExclusive,
            materializedIndices: plan.materializedSampleIndices
        ) { sampleIndex, pts, buffer in
            singlePtsOrder.append(pts)
            let ref = try XCTUnwrap(reference.min(by: { abs($0.pts - pts) < abs($1.pts - pts) }))
            XCTAssertEqual(pts, ref.pts, accuracy: 1e-9, "Unexpected PTS \(pts) at sample \(sampleIndex)")
            let vtRgba = try MediaDecoder.sampleRGBA(buffer, roi: roi, rotation: media.rotation)
            XCTAssertEqual(vtRgba, ref.rgba, "RGBA mismatch at sample \(sampleIndex)")
            let vtEmbed = try MediaDecoder.sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
            XCTAssertEqual(vtEmbed.pixels, ref.embeddingPixels, "Embedding mismatch at sample \(sampleIndex)")
            singleRgbaBySample[sampleIndex] = vtRgba
        }

        XCTAssertGreaterThan(singleStats.skippedNonReferenceFrames, 0, "Expected disposable non-reference frames to be skipped")
        XCTAssertGreaterThan(singleStats.decodeOnlyReferenceFrames, 0, "Expected DoNotOutputFrame on non-materialized references")
        XCTAssertEqual(singleStats.materializedFramesDelivered, plan.materializedSampleIndices.count)
        XCTAssertEqual(singlePtsOrder, singlePtsOrder.sorted(), "Output frames must be in strict presentation order")

        // 2. Two independent decoders sharing one Mp4FileDescriptor across the 2 closed-GOP chunks.
        var chunkRgbaBySample: [Int: [UInt8]] = [:]
        for chunk in plan.chunks {
            let chunkDecoder = try VideoToolboxDecoder(prepared: prepared)
            defer { chunkDecoder.close() }
            let chunkStats = try chunkDecoder.decodeRange(
                startIndex: chunk.startSampleIndex,
                endIndex: chunk.endSampleIndexExclusive,
                materializedIndices: chunk.materializedSampleIndices
            ) { sampleIndex, pts, buffer in
                let ref = try XCTUnwrap(reference.min(by: { abs($0.pts - pts) < abs($1.pts - pts) }))
                XCTAssertEqual(pts, ref.pts, accuracy: 1e-9)
                let vtRgba = try MediaDecoder.sampleRGBA(buffer, roi: roi, rotation: media.rotation)
                XCTAssertEqual(vtRgba, ref.rgba)
                chunkRgbaBySample[sampleIndex] = vtRgba
            }
            XCTAssertEqual(chunkStats.materializedFramesDelivered, chunk.materializedSampleIndices.count)
        }
        XCTAssertEqual(chunkRgbaBySample.count, singleRgbaBySample.count)
        for (sampleIdx, expected) in singleRgbaBySample {
            XCTAssertEqual(chunkRgbaBySample[sampleIdx], expected)
        }
    }

    func testReusableSessionMultiSegmentSpecialistSeekMatchesAVAssetReader() async throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "ios-editor-fixture", withExtension: "mp4"))
        let media = try await MediaDecoder.describe(url)
        let targets = [1.35, 1.85, 8.25, 8.75, 14.15, media.duration - 0.01]

        let openedDecoder = try await VideoToolboxDecoder.open(url: url)
        let decoder = try XCTUnwrap(openedDecoder)
        defer { decoder.close() }

        let segments = try XCTUnwrap(try VideoDecodePlan.planSpecialistSegments(
            ptsSeconds: decoder.trackIndex.ptsSeconds,
            syncIndices: decoder.trackIndex.syncSampleIndices,
            targets: targets,
            duration: media.duration,
            maxGapSeconds: 5.0,
            isIdr: { decoder.isSampleIdr($0) }
        ))
        XCTAssertEqual(segments.count, 4)

        // Decode all 4 segments sequentially using ONE reused VTDecompressionSession via resetForSeek().
        var vtPtsByTarget: [Double: Double] = [:]
        var vtRgbaByTarget: [Double: [UInt8]] = [:]
        var totalSkippedNonRef = 0
        var totalDecodeOnlyRef = 0

        for (segPos, segment) in segments.enumerated() {
            if segPos > 0 {
                try decoder.resetForSeek()
            }
            var rgbaBySample: [Int: [UInt8]] = [:]
            var ptsBySample: [Int: Double] = [:]
            let stats = try decoder.decodeRange(
                startIndex: segment.seekSyncIndex,
                endIndex: segment.endSampleIndexExclusive,
                materializedIndices: segment.materializedSampleIndices
            ) { sampleIndex, pts, buffer in
                ptsBySample[sampleIndex] = pts
                rgbaBySample[sampleIndex] = try MediaDecoder.sampleRGBA(
                    buffer,
                    roi: .fullFrame,
                    rotation: media.rotation,
                    outputWidth: 256,
                    outputHeight: 144
                )
            }
            totalSkippedNonRef += stats.skippedNonReferenceFrames
            totalDecodeOnlyRef += stats.decodeOnlyReferenceFrames

            for (i, target) in segment.targets.enumerated() {
                let sampleIdx = segment.targetSampleIndices[i]
                vtPtsByTarget[target] = try XCTUnwrap(ptsBySample[sampleIdx])
                vtRgbaByTarget[target] = try XCTUnwrap(rgbaBySample[sampleIdx])
            }
        }

        XCTAssertGreaterThan(totalSkippedNonRef, 0, "Expected non-reference frames skipped across specialist segments")
        XCTAssertGreaterThan(totalDecodeOnlyRef, 0, "Expected DoNotOutputFrame on reference frames across specialist segments")

        // Reference via production SpecialistFrameReader (AVAssetReader).
        let asset = AVURLAsset(url: url)
        let loadedTrack = try await asset.loadTracks(withMediaType: .video).first
        let track = try XCTUnwrap(loadedTrack)
        let outputSettings = try await AnalysisVideoColor.outputSettings(for: track)

        for segment in segments {
            try SpecialistFrameReader.read(
                asset: asset,
                track: track,
                targets: segment.targets,
                duration: media.duration,
                outputSettings: outputSettings
            ) { buffer, pts, indices in
                let avRgba = try MediaDecoder.sampleRGBA(
                    buffer,
                    roi: .fullFrame,
                    rotation: media.rotation,
                    outputWidth: 256,
                    outputHeight: 144
                )
                for target in segment.targets[indices] {
                    XCTAssertEqual(try XCTUnwrap(vtPtsByTarget[target]), pts, accuracy: 1e-9, "PTS mismatch for target \(target)")
                    XCTAssertEqual(vtRgbaByTarget[target], avRgba, "Pixel mismatch for target \(target)")
                }
            }
        }
    }

    func testFailClosedOnInvalidInputsAndClosedSession() async throws {
        // Non-MP4 file returns nil cleanly
        let badURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("not-mp4-\(UUID().uuidString).mp4")
        try Data([0x1A, 0x45, 0xDF, 0xA3, 0, 0, 0, 0]).write(to: badURL)
        defer { try? FileManager.default.removeItem(at: badURL) }
        let openedBad = try await VideoToolboxDecoder.open(url: badURL)
        XCTAssertNil(openedBad)

        let url = try XCTUnwrap(Bundle.main.url(forResource: "overlay-fixture", withExtension: "mp4"))
        let openedDecoder = try await VideoToolboxDecoder.open(url: url)
        let decoder = try XCTUnwrap(openedDecoder)

        // Out-of-range materialized sample index fails closed
        XCTAssertThrowsError(
            try decoder.decodeRange(startIndex: 0, endIndex: 5, materializedIndices: [5]) { _, _, _ in }
        ) { error in
            XCTAssertEqual(
                error as? VideoToolboxDecoderError,
                .invalidRange(startIndex: 0, endIndex: 5, sampleCount: decoder.trackIndex.sampleCount)
            )
        }

        decoder.close()
        XCTAssertThrowsError(try decoder.resetForSeek()) { error in
            XCTAssertEqual(error as? VideoToolboxDecoderError, .sessionClosed)
        }
        XCTAssertThrowsError(
            try decoder.decodeRange(startIndex: 0, endIndex: 1, materializedIndices: [0]) { _, _, _ in }
        ) { error in
            XCTAssertEqual(error as? VideoToolboxDecoderError, .sessionClosed)
        }
    }
}
