import AVFoundation
import CoreVideo
import Foundation

/// One shared native decode schedule, restarting after gaps over five seconds.
/// Samples use Android's first PTS + 1 ms at/after target rule and terminal fallback.
enum SpecialistFrameDecoder {
    struct Samples: Sendable {
        var servingGray: [Double: [UInt8]] = [:]
        var sideSwitchBGR: [Double: [UInt8]] = [:]
        var decodedTimes: [Double: Double] = [:]
        var segments = 0
    }

    private final class CancellationFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false

        func cancel() {
            lock.lock()
            cancelled = true
            lock.unlock()
        }

        var isCancelled: Bool {
            lock.lock()
            defer { lock.unlock() }
            return cancelled
        }
    }

    private final class ParallelDecodeState: @unchecked Sendable {
        private let lock = NSLock()
        private let segments: [VideoDecodePlan.SpecialistSegmentPlan]
        private let totalTargets: Int
        private var nextSegmentIndex = 0
        private var result = Samples()
        private var error: Error?

        init(segments: [VideoDecodePlan.SpecialistSegmentPlan], totalTargets: Int) {
            self.segments = segments
            self.totalTargets = totalTargets
            self.result.segments = segments.count
            self.result.decodedTimes.reserveCapacity(totalTargets)
        }

        func claimNextSegment() -> VideoDecodePlan.SpecialistSegmentPlan? {
            lock.lock()
            defer { lock.unlock() }
            if error != nil || nextSegmentIndex >= segments.count {
                return nil
            }
            let segment = segments[nextSegmentIndex]
            nextSegmentIndex += 1
            return segment
        }

        func recordFrame(
            targets: [Double],
            pts: Double,
            serving: Set<Double>,
            switches: Set<Double>,
            gray: [UInt8]?,
            bgr: [UInt8]?,
            progress: @Sendable (Double, String) -> Void
        ) {
            lock.lock()
            for time in targets {
                if serving.contains(time) { result.servingGray[time] = gray }
                if switches.contains(time) { result.sideSwitchBGR[time] = bgr }
                result.decodedTimes[time] = pts
            }
            let done = result.decodedTimes.count
            progress(Double(done) / Double(max(1, totalTargets)), "Score frames \(done)/\(totalTargets)")
            lock.unlock()
        }

        func recordError(_ newError: Error) {
            lock.lock()
            if error == nil || newError is CancellationError {
                error = newError
            }
            lock.unlock()
        }

        var firstError: Error? {
            lock.lock()
            defer { lock.unlock() }
            return error
        }

        func snapshot() -> Samples {
            lock.lock()
            defer { lock.unlock() }
            return result
        }
    }

    private static func withNV12<T>(
        _ buffer: CVPixelBuffer,
        _ body: (UnsafePointer<UInt8>, Int32, UnsafePointer<UInt8>, Int32, CGRect, Int32, Int32) throws -> T
    ) throws -> T {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard [kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange].contains(format),
              CVPixelBufferGetPlaneCount(buffer) == 2 else {
            throw AnalysisError.invalid("Decoder did not return 8-bit NV12")
        }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)?.assumingMemoryBound(to: UInt8.self),
              let uv = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)?.assumingMemoryBound(to: UInt8.self) else {
            throw AnalysisError.invalid("Missing YUV planes")
        }
        let bounds = CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        let clean = CVImageBufferGetCleanRect(buffer).intersection(bounds)
        guard !clean.isNull, clean.width >= 1, clean.height >= 1 else {
            throw AnalysisError.invalid("Invalid video clean aperture")
        }
        let matrix: Int32
        if let value = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil) {
            if CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_709_2) { matrix = 1 }
            else if CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_601_4) { matrix = 0 }
            else if CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_2020) { matrix = 2 }
            else { throw AnalysisError.invalid("Unsupported decoded YUV matrix") }
        } else {
            matrix = 0 // Explicit BT.601 fallback, matching Android.
        }
        return try body(
            y, Int32(CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)),
            uv, Int32(CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)),
            clean, matrix,
            format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? 1 : 0
        )
    }

    static func sampleServingGray(_ buffer: CVPixelBuffer, roi: AnalysisRegion, rotation: Int) throws -> [UInt8] {
        try roi.validate()
        let width = ServingSideFeatureExtractor.width
        let height = ServingSideFeatureExtractor.height
        var gray = [UInt8](repeating: 0, count: width * height)
        let status = try withNV12(buffer) { y, ys, uv, uvs, clean, matrix, full in
            vc_nv12_area_gray(
                y, ys, uv, uvs,
                Int32(clean.minX), Int32(clean.minY), Int32(clean.width), Int32(clean.height),
                Int32(rotation), matrix, full,
                [roi.x, roi.y, roi.width, roi.height],
                Int32(width), Int32(height), &gray
            )
        }
        guard status == 0 else { throw AnalysisError.invalid("NV12 serving-side gray sampling failed") }
        return gray
    }

    static func sampleSideSwitchBGR(_ buffer: CVPixelBuffer, roi: AnalysisRegion, rotation: Int) throws -> [UInt8] {
        try roi.validate()
        let width = SideSwitchFeatureExtractor.width
        let height = SideSwitchFeatureExtractor.height
        var bgr = [UInt8](repeating: 0, count: width * height * 3)
        let status = try withNV12(buffer) { y, ys, uv, uvs, clean, matrix, full in
            vc_nv12_area_bgr(
                y, ys, uv, uvs,
                Int32(clean.minX), Int32(clean.minY), Int32(clean.width), Int32(clean.height),
                Int32(rotation), matrix, full,
                [roi.x, roi.y, roi.width, roi.height],
                Int32(width), Int32(height), &bgr
            )
        }
        guard status == 0 else { throw AnalysisError.invalid("NV12 side-switch BGR sampling failed") }
        return bgr
    }

    static func decode(url: URL, media: MediaDescription, roi: AnalysisRegion,
                       servingTimes: [Double], sideSwitchTimes: [Double] = [],
                       progress: @Sendable (Double, String) -> Void) async throws -> Samples {
        try roi.validate()
        let requested = try ServingSideInference.sharedRequestedTimestamps(serving: servingTimes, sideSwitch: sideSwitchTimes)
        guard requested.allSatisfy({ $0 < media.duration }) else { throw AnalysisError.invalid("Specialist timestamp exceeds source") }
        let serving = Set(servingTimes), switches = Set(sideSwitchTimes)
        if requested.isEmpty { return Samples() }

        if let samples = try await decodeWithVideoToolbox(
            url: url,
            media: media,
            roi: roi,
            requested: requested,
            serving: serving,
            switches: switches,
            progress: progress
        ) {
            return samples
        }

        return try await decodeWithAssetReader(
            url: url,
            media: media,
            roi: roi,
            requested: requested,
            serving: serving,
            switches: switches,
            progress: progress
        )
    }

    private static func decodeWithVideoToolbox(
        url: URL,
        media: MediaDescription,
        roi: AnalysisRegion,
        requested: [Double],
        serving: Set<Double>,
        switches: Set<Double>,
        progress: @Sendable (Double, String) -> Void
    ) async throws -> Samples? {
        try Task.checkCancellation()
        guard let prepared = try await VideoToolboxDecoder.prepare(url: url) else {
            return nil
        }

        let planReader = prepared.makeReader()
        defer { planReader.close() }
        let segments: [VideoDecodePlan.SpecialistSegmentPlan]
        do {
            guard let planned = try VideoDecodePlan.planSpecialistSegments(
                ptsSeconds: prepared.trackIndex.ptsSeconds,
                syncIndices: prepared.trackIndex.syncSampleIndices,
                targets: requested,
                duration: media.duration,
                maxGapSeconds: 5.0,
                isIdr: { prepared.isSampleIdr($0, using: planReader) }
            ) else {
                return nil
            }
            segments = planned
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return nil
        }
        if segments.isEmpty {
            return Samples()
        }

        let workerCount = min(3, segments.count, max(1, ProcessInfo.processInfo.activeProcessorCount))
        let state = ParallelDecodeState(segments: segments, totalTargets: requested.count)
        let cancellation = CancellationFlag()

        func runWorker() {
            let decoder: VideoToolboxDecoder
            do {
                decoder = try VideoToolboxDecoder(prepared: prepared)
            } catch {
                state.recordError(error)
                return
            }
            defer { decoder.close() }

            var hasDecodedSegment = false
            while let segment = state.claimNextSegment() {
                if cancellation.isCancelled || Task.isCancelled {
                    state.recordError(CancellationError())
                    return
                }
                do {
                    if hasDecodedSegment {
                        try decoder.resetForSeek()
                    }
                    hasDecodedSegment = true

                    var targetsBySample: [Int: [Double]] = [:]
                    targetsBySample.reserveCapacity(segment.materializedSampleIndices.count)
                    for idx in segment.targets.indices {
                        targetsBySample[segment.targetSampleIndices[idx], default: []].append(segment.targets[idx])
                    }

                    try decoder.decodeRange(
                        startIndex: segment.seekSyncIndex,
                        endIndex: segment.endSampleIndexExclusive,
                        materializedIndices: segment.materializedSampleIndices
                    ) { sampleIndex, pts, buffer in
                        if cancellation.isCancelled || Task.isCancelled {
                            throw CancellationError()
                        }
                        guard let matchedTargets = targetsBySample[sampleIndex], !matchedTargets.isEmpty else {
                            return
                        }
                        let gray = try matchedTargets.contains(where: { serving.contains($0) })
                            ? sampleServingGray(buffer, roi: roi, rotation: media.rotation)
                            : nil
                        let bgr = try matchedTargets.contains(where: { switches.contains($0) })
                            ? sampleSideSwitchBGR(buffer, roi: roi, rotation: media.rotation)
                            : nil
                        state.recordFrame(
                            targets: matchedTargets,
                            pts: pts,
                            serving: serving,
                            switches: switches,
                            gray: gray,
                            bgr: bgr,
                            progress: progress
                        )
                    }
                } catch {
                    state.recordError(error)
                    return
                }
            }
        }

        do {
            try await withTaskCancellationHandler {
                try Task.checkCancellation()
                if workerCount == 1 {
                    runWorker()
                } else {
                    DispatchQueue.concurrentPerform(iterations: workerCount) { _ in
                        runWorker()
                    }
                }
                if let error = state.firstError {
                    throw error
                }
                try Task.checkCancellation()
            } onCancel: {
                cancellation.cancel()
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch is VideoToolboxDecoderError {
            try Task.checkCancellation()
            return nil
        } catch is Mp4ReaderError {
            try Task.checkCancellation()
            return nil
        }

        let result = state.snapshot()
        guard result.decodedTimes.count == requested.count else {
            return nil
        }
        return result
    }

    private static func decodeWithAssetReader(
        url: URL,
        media: MediaDescription,
        roi: AnalysisRegion,
        requested: [Double],
        serving: Set<Double>,
        switches: Set<Double>,
        progress: @Sendable (Double, String) -> Void
    ) async throws -> Samples {
        var groups: [[Double]] = []
        for time in requested {
            if let last = groups.last?.last, time - last <= 5 { groups[groups.count - 1].append(time) }
            else { groups.append([time]) }
        }
        var result = Samples(); result.segments = groups.count
        let asset = RecordingTimeline.asset(url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw AnalysisError.invalid("Missing specialist video track") }
        let outputSettings = try await AnalysisVideoColor.outputSettings(for: track)
        for group in groups {
            try Task.checkCancellation()
            try SpecialistFrameReader.read(asset: asset, track: track, targets: group, duration: media.duration,
                                           outputSettings: outputSettings) { buffer, pts, indices in
                let targets = group[indices]
                let gray = try targets.contains(where: { serving.contains($0) })
                    ? sampleServingGray(buffer, roi: roi, rotation: media.rotation)
                    : nil
                let bgr = try targets.contains(where: { switches.contains($0) })
                    ? sampleSideSwitchBGR(buffer, roi: roi, rotation: media.rotation)
                    : nil
                for time in targets {
                    if serving.contains(time) { result.servingGray[time] = gray }
                    if switches.contains(time) { result.sideSwitchBGR[time] = bgr }
                    result.decodedTimes[time] = pts
                }
                progress(Double(result.decodedTimes.count) / Double(max(1, requested.count)), "Score frames \(result.decodedTimes.count)/\(requested.count)")
            }
        }
        return result
    }
}
