import AVFoundation
import CoreVideo
import Foundation

struct AnalysisRegion: Codable, Equatable, Sendable {
    var x = 0.03, y = 0.12, width = 0.94, height = 0.86
    /// New analyses use every pixel; retain the legacy default for old projects.
    static let fullFrame = AnalysisRegion(x: 0, y: 0, width: 1, height: 1)
    /// Android AnalysisEngine.inferRoi: ordered, case-sensitive filename matches.
    static func inferred(filename: String) -> AnalysisRegion {
        let profiles: [(String, AnalysisRegion)] = [
            ("beach-source-02", AnalysisRegion(x: 0.02, y: 0.12, width: 0.96, height: 0.86)),
            ("beach-source-01", AnalysisRegion(x: 0.02, y: 0.12, width: 0.96, height: 0.86)),
            ("Dm", AnalysisRegion(x: 0.02, y: 0.22, width: 0.96, height: 0.76)),
            ("GYU", AnalysisRegion(x: 0.02, y: 0.18, width: 0.96, height: 0.80)),
            ("qpd", AnalysisRegion(x: 0.02, y: 0.18, width: 0.96, height: 0.80)),
            ("rSs", AnalysisRegion(x: 0.02, y: 0.22, width: 0.96, height: 0.76)),
            ("9lc", AnalysisRegion(x: 0.04, y: 0.14, width: 0.92, height: 0.84)),
            ("indoor-source-07", AnalysisRegion(x: 0.04, y: 0.14, width: 0.92, height: 0.84)),
            ("tds", AnalysisRegion(x: 0.03, y: 0.12, width: 0.94, height: 0.86))
        ]
        return profiles.first { filename.contains($0.0) }?.1 ?? AnalysisRegion()
    }
    func validate() throws {
        guard [x,y,width,height].allSatisfy(\.isFinite), x >= 0, y >= 0, width > 0, height > 0,
              x + width <= 1, y + height <= 1 else { throw AnalysisError.invalid("Invalid court region") }
    }
}

struct MediaDescription: Codable, Sendable {
    var duration: Double
    var width: Int
    var height: Int
    var rotation: Int
    var audio: Bool
    var videoCodec: String?
    var audioCodec: String?
}

/// Used on the device. The lab Mac has no GPU acceleration and runs math tests only.
enum MediaDecoder {
    static func describe(_ url: URL) async throws -> MediaDescription {
        let asset = RecordingTimeline.asset(url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw AnalysisError.invalid("No video track")
        }
        let duration = try await asset.load(.duration).seconds
        let size = try await track.load(.naturalSize), transform = try await track.load(.preferredTransform)
        let rotation = (Int((atan2(transform.b, transform.a) * 180 / .pi).rounded()) + 360) % 360
        guard duration.isFinite, duration > 0, [0,90,180,270].contains(rotation), transform.determinant > 0 else {
            throw AnalysisError.invalid("Unsupported video duration or display transform")
        }
        let audioTrack = try await asset.loadTracks(withMediaType: .audio).first
        let videoFormat = try await track.load(.formatDescriptions).first
        let audioFormat = try await audioTrack?.load(.formatDescriptions).first
        func codec(_ format: CMFormatDescription?) -> String? {
            guard let format else { return nil }
            switch CMFormatDescriptionGetMediaSubType(format) {
            case kCMVideoCodecType_H264: return "video/avc"
            case kCMVideoCodecType_HEVC: return "video/hevc"
            case kAudioFormatMPEG4AAC: return "audio/mp4a-latm"
            default: return "fourcc:\(CMFormatDescriptionGetMediaSubType(format))"
            }
        }
        return MediaDescription(duration: duration, width: Int(size.width), height: Int(size.height), rotation: rotation,
                                audio: audioTrack != nil, videoCodec: codec(videoFormat), audioCodec: codec(audioFormat))
    }

    /// The optional neural consumer runs in the same decoder pass.
    /// RGB values are fractional 0...255 HWC pixels, with a black 224-square
    /// letterbox. When `neuralRuntime` is provided, NV12 frames are prepared directly
    /// into normalized CHW + quality via `vc_nv12_neural_prepare` and encoded asynchronously.
    static func video(url: URL, media: MediaDescription, roi: AnalysisRegion, start: Double, end: Double,
                      resumeTimes: [Double] = [], resumeVisual: [Float] = [],
                      embeddingFrame: ((Double, Double, [Float], NeuralImageGeometry) throws -> Void)? = nil,
                      neuralRuntime: NeuralRallyRuntime? = nil,
                      players: PlayerVideo? = nil,
                      measurement: @escaping @Sendable (Double, Int, Double) -> Void = { _, _, _ in },
                      progress: @escaping @Sendable (Double, String) -> Void,
                      checkpoint: ([Double], [Double], [Float]) throws -> Void) async throws -> (times: [Double], decodedTimes: [Double], visual: [Float]) {
        try roi.validate()
        let targets = try VideoFrameSelection.targets(start: start, end: end, fps: 4)
        let activeNeural = (neuralRuntime?.ready == false) ? neuralRuntime : nil
        guard activeNeural == nil || embeddingFrame == nil else {
            throw AnalysisError.invalid("Cannot combine neuralRuntime and embeddingFrame")
        }
        let wantsNeural = activeNeural != nil || embeddingFrame != nil
        guard end <= media.duration + 0.001, resumeVisual.count == resumeTimes.count * 73,
              resumeTimes == Array(targets.prefix(resumeTimes.count)), resumeTimes.count <= targets.count,
              !wantsNeural || resumeTimes.isEmpty else {
            throw AnalysisError.invalid("Invalid analysis window/cache")
        }
        let firstRow = max(0, resumeTimes.count - 1)
        let neuralTargets = !wantsNeural && players == nil ? [] : try VideoFrameSelection.targets(start: floor(start * 2) / 2, end: end, fps: 2)
        let combinedTargets = Array(Set(Array(targets.dropFirst(firstRow)) + neuralTargets)).sorted()

        var visualRowForCombined = [Int](repeating: -1, count: combinedTargets.count)
        var neuralRowForCombined = [Int](repeating: -1, count: combinedTargets.count)
        var vCursor = firstRow, nCursor = 0
        for i in 0..<combinedTargets.count {
            let t = combinedTargets[i]
            if vCursor < targets.count && targets[vCursor] == t {
                visualRowForCombined[i] = vCursor
                vCursor += 1
            }
            if nCursor < neuralTargets.count && neuralTargets[nCursor] == t {
                neuralRowForCombined[i] = nCursor
                nCursor += 1
            }
        }

        if let prepared = try await VideoToolboxDecoder.prepare(url: url) {
            let probeReader = prepared.makeReader()
            defer { probeReader.close() }
            let maxChunks = (resumeTimes.isEmpty && embeddingFrame == nil)
                ? min(3, max(1, ProcessInfo.processInfo.activeProcessorCount))
                : 1
            let plan = try VideoDecodePlan.planMainVideo(
                ptsSeconds: prepared.trackIndex.ptsSeconds,
                syncIndices: prepared.trackIndex.syncSampleIndices,
                cleanCutIndices: prepared.trackIndex.cleanClosedGopCutIndices,
                targets: combinedTargets,
                end: end,
                maxChunks: maxChunks,
                isIdr: { idx in prepared.isSampleIdr(idx, using: probeReader) }
            )
            do {
                if plan.chunks.count == 1 {
                    return try decodeVideoSingleChunk(
                        prepared: prepared,
                        plan: plan,
                        media: media,
                        roi: roi,
                        start: start,
                        end: end,
                        targets: targets,
                        neuralTargets: neuralTargets,
                        combinedTargets: combinedTargets,
                        visualRowForCombined: visualRowForCombined,
                        neuralRowForCombined: neuralRowForCombined,
                        resumeTimes: resumeTimes,
                        resumeVisual: resumeVisual,
                        embeddingFrame: embeddingFrame,
                        activeNeural: activeNeural,
                        players: players,
                        measurement: measurement,
                        progress: progress,
                        checkpoint: checkpoint
                    )
                } else if plan.chunks.count > 1 {
                    return try await decodeVideoParallelChunks(
                        prepared: prepared,
                        plan: plan,
                        media: media,
                        roi: roi,
                        targets: targets,
                        combinedTargets: combinedTargets,
                        visualRowForCombined: visualRowForCombined,
                        neuralRowForCombined: neuralRowForCombined,
                        activeNeural: activeNeural,
                        players: players,
                        measurement: measurement,
                        progress: progress,
                        checkpoint: checkpoint
                    )
                }
            } catch is CancellationError {
                activeNeural?.cancelAsyncEncoding()
                throw CancellationError()
            } catch is VideoToolboxDecoderError {
                activeNeural?.cancelAsyncEncoding()
                // Fail closed to AVAssetReader fallback below.
            } catch is Mp4ReaderError {
                activeNeural?.cancelAsyncEncoding()
                // Fail closed to AVAssetReader fallback below.
            } catch {
                activeNeural?.cancelAsyncEncoding()
                throw error
            }
        }

        // Seamless AVAssetReader fallback (HDR, non-H264/HEVC, fragmented MP4, or VideoToolbox error).
        players?.reset()
        var times = resumeTimes, decodedTimes: [Double] = [], visual = resumeVisual
        let extractor = VisualFeatureExtractor()
        var neuralRow = 0, visualRow = firstRow
        if let activeNeural {
            let workers = min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
            activeNeural.beginAsyncEncoding(workerCount: workers)
        }
        do {
            try await frames(url: url, end: end, targets: combinedTargets) { target, pts, buffer in
                try Task.checkCancellation()
                if neuralRow < neuralTargets.count && target == neuralTargets[neuralRow] {
                    players?.accept(neuralRow, buffer)
                    if let activeNeural {
                        var prepared = try sampleNeuralPrepared(buffer, roi: roi, rotation: media.rotation)
                        prepared.quality[5] = Float((pts * 1_000_000).rounded() / 1_000_000 - target)
                        try activeNeural.enqueuePrepared(
                            index: neuralRow,
                            target: target,
                            presentation: pts,
                            chw: prepared.chw,
                            quality: prepared.quality,
                            geometry: prepared.geometry
                        )
                    } else if let embeddingFrame {
                        let frame = try sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
                        try embeddingFrame(target, pts, frame.pixels, frame.geometry)
                    }
                    neuralRow += 1
                }
                // The neural plan can include a half-second tick before a clipped game.
                if visualRow < targets.count && targets[visualRow] == target {
                    let features = try extractor.extract(sampleRGBA(buffer, roi: roi, rotation: media.rotation))
                    if visualRow >= resumeTimes.count {
                        times.append(target); decodedTimes.append(pts); visual += features
                        if times.count % 64 == 0 { try checkpoint(times, decodedTimes, visual) }
                    }
                    visualRow += 1
                }
                let fraction = min(1, max(0, (target - start + 0.25) / (end - start)))
                progress(fraction, !wantsNeural ? "Decoded \(times.count) video samples" : "Video features + selected model images: \(times.count) samples")
                measurement(fraction, times.count, Double(times.count) / Double(FeatureSchema.analysisFPS))
            }
            guard times.count == targets.count, !times.isEmpty, neuralRow == neuralTargets.count else {
                throw AnalysisError.invalid("Incomplete video sampling")
            }
            if let activeNeural { try activeNeural.waitForAsyncEncoding() }
        } catch {
            activeNeural?.cancelAsyncEncoding()
            throw error
        }
        try checkpoint(times, decodedTimes, visual)
        return (times, decodedTimes, visual)
    }

    private static func decodeVideoSingleChunk(
        prepared: VideoToolboxDecoder.PreparedSource,
        plan: VideoDecodePlan.MainVideoPlan,
        media: MediaDescription,
        roi: AnalysisRegion,
        start: Double,
        end: Double,
        targets: [Double],
        neuralTargets: [Double],
        combinedTargets: [Double],
        visualRowForCombined: [Int],
        neuralRowForCombined: [Int],
        resumeTimes: [Double],
        resumeVisual: [Float],
        embeddingFrame: ((Double, Double, [Float], NeuralImageGeometry) throws -> Void)?,
        activeNeural: NeuralRallyRuntime?,
        players: PlayerVideo?,
        measurement: @Sendable (Double, Int, Double) -> Void,
        progress: @Sendable (Double, String) -> Void,
        checkpoint: ([Double], [Double], [Float]) throws -> Void
    ) throws -> (times: [Double], decodedTimes: [Double], visual: [Float]) {
        let chunk = plan.chunks[0]
        let decoder = try VideoToolboxDecoder(prepared: prepared)
        defer { decoder.close() }
        let extractor = VisualFeatureExtractor()
        var times = resumeTimes
        var decodedTimes: [Double] = []
        var visual = resumeVisual
        times.reserveCapacity(targets.count)
        decodedTimes.reserveCapacity(max(0, targets.count - resumeTimes.count))
        visual.reserveCapacity(targets.count * VisualFeatureExtractor.featureCount)

        let wantsNeural = activeNeural != nil || embeddingFrame != nil
        if let activeNeural {
            let workers = min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
            activeNeural.beginAsyncEncoding(workerCount: workers)
        }

        var combinedCursor = chunk.targetRange.lowerBound
        var neuralCompleted = 0
        try decoder.decodeRange(
            startIndex: chunk.startSampleIndex,
            endIndex: chunk.endSampleIndexExclusive,
            materializedIndices: chunk.materializedSampleIndices
        ) { sampleIndex, pts, buffer in
            try Task.checkCancellation()
            guard combinedCursor < chunk.targetRange.upperBound,
                  plan.targetSampleIndices[combinedCursor] == sampleIndex else {
                throw VideoToolboxDecoderError.incompleteDelivery(
                    delivered: combinedCursor - chunk.targetRange.lowerBound,
                    expected: chunk.targetRange.count
                )
            }
            var cachedRGBA: [UInt8]?
            var cachedNeural: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)?
            var cachedEmbedding: (pixels: [Float], geometry: NeuralImageGeometry)?
            while combinedCursor < chunk.targetRange.upperBound && plan.targetSampleIndices[combinedCursor] == sampleIndex {
                try Task.checkCancellation()
                let target = combinedTargets[combinedCursor]
                let neuralRow = neuralRowForCombined[combinedCursor]
                let visualRow = visualRowForCombined[combinedCursor]

                if neuralRow >= 0 {
                    players?.accept(neuralRow, buffer)
                    if let activeNeural {
                        let preparedFrame: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)
                        if let existing = cachedNeural {
                            preparedFrame = existing
                        } else {
                            preparedFrame = try sampleNeuralPrepared(buffer, roi: roi, rotation: media.rotation)
                            cachedNeural = preparedFrame
                        }
                        var rowQuality = preparedFrame.quality
                        rowQuality[5] = Float((pts * 1_000_000).rounded() / 1_000_000 - target)
                        try activeNeural.enqueuePrepared(
                            index: neuralRow,
                            target: target,
                            presentation: pts,
                            chw: preparedFrame.chw,
                            quality: rowQuality,
                            geometry: preparedFrame.geometry
                        )
                    } else if let embeddingFrame {
                        let frame: (pixels: [Float], geometry: NeuralImageGeometry)
                        if let existing = cachedEmbedding {
                            frame = existing
                        } else {
                            frame = try sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
                            cachedEmbedding = frame
                        }
                        try embeddingFrame(target, pts, frame.pixels, frame.geometry)
                    }
                    neuralCompleted += 1
                }

                if visualRow >= 0 {
                    let rgba: [UInt8]
                    if let existing = cachedRGBA {
                        rgba = existing
                    } else {
                        rgba = try sampleRGBA(buffer, roi: roi, rotation: media.rotation)
                        cachedRGBA = rgba
                    }
                    let features = try extractor.extract(rgba)
                    if visualRow >= resumeTimes.count {
                        times.append(target)
                        decodedTimes.append(pts)
                        visual += features
                        if times.count % 64 == 0 {
                            try checkpoint(times, decodedTimes, visual)
                        }
                    }
                }

                let fraction = min(1, max(0, (target - start + 0.25) / (end - start)))
                progress(fraction, !wantsNeural ? "Decoded \(times.count) video samples" : "Video features + selected model images: \(times.count) samples")
                measurement(fraction, times.count, Double(times.count) / Double(FeatureSchema.analysisFPS))
                combinedCursor += 1
            }
        }

        guard combinedCursor == chunk.targetRange.upperBound,
              times.count == targets.count,
              !times.isEmpty,
              neuralCompleted == neuralTargets.count else {
            throw AnalysisError.invalid("Incomplete video sampling")
        }
        if let activeNeural { try activeNeural.waitForAsyncEncoding() }
        try checkpoint(times, decodedTimes, visual)
        return (times, decodedTimes, visual)
    }

    private final class ParallelProgressTracker: @unchecked Sendable {
        private let lock = NSLock()
        private var completed = 0
        private let total: Int

        init(total: Int) {
            self.total = max(1, total)
        }

        func incrementAndEmit(_ emit: (Int, Double) -> Void) {
            lock.lock()
            completed += 1
            let count = completed
            let fraction = min(1.0, max(0.0, Double(count) / Double(total)))
            emit(count, fraction)
            lock.unlock()
        }
    }

    private struct ParallelChunkOutput: Sendable {
        let chunkIndex: Int
        let times: [Double]
        let decodedTimes: [Double]
        var visual: [Float]
        let firstRGBA: [UInt8]?
        let lastGray: [UInt8]?
    }

    private struct UncheckedSendableBox<Value>: @unchecked Sendable {
        let value: Value
    }

    private static func decodeVideoParallelChunks(
        prepared: VideoToolboxDecoder.PreparedSource,
        plan: VideoDecodePlan.MainVideoPlan,
        media: MediaDescription,
        roi: AnalysisRegion,
        targets: [Double],
        combinedTargets: [Double],
        visualRowForCombined: [Int],
        neuralRowForCombined: [Int],
        activeNeural: NeuralRallyRuntime?,
        players: PlayerVideo?,
        measurement: @escaping @Sendable (Double, Int, Double) -> Void,
        progress: @escaping @Sendable (Double, String) -> Void,
        checkpoint: ([Double], [Double], [Float]) throws -> Void
    ) async throws -> (times: [Double], decodedTimes: [Double], visual: [Float]) {
        let chunkCount = plan.chunks.count
        let wantsNeural = activeNeural != nil
        if let activeNeural {
            let workers = min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
            activeNeural.beginAsyncEncoding(workerCount: workers)
        }

        let tracker = ParallelProgressTracker(total: targets.count)
        let rotation = media.rotation
        let targetSampleIndices = plan.targetSampleIndices
        let neuralBox = UncheckedSendableBox(value: activeNeural)

        var outputs = [ParallelChunkOutput?](repeating: nil, count: chunkCount)
        try await withThrowingTaskGroup(of: ParallelChunkOutput.self) { group in
            for chunk in plan.chunks {
                group.addTask {
                    try Task.checkCancellation()
                    let activeNeural = neuralBox.value
                    let decoder = try VideoToolboxDecoder(prepared: prepared)
                    defer { decoder.close() }
                    let extractor = VisualFeatureExtractor()

                    var chunkVisualTotal = 0
                    for idx in chunk.targetRange where visualRowForCombined[idx] >= 0 {
                        chunkVisualTotal += 1
                    }

                    var chunkTimes: [Double] = []
                    var chunkDecodedTimes: [Double] = []
                    var chunkVisual: [Float] = []
                    chunkTimes.reserveCapacity(chunkVisualTotal)
                    chunkDecodedTimes.reserveCapacity(chunkVisualTotal)
                    chunkVisual.reserveCapacity(chunkVisualTotal * VisualFeatureExtractor.featureCount)

                    var firstRGBA: [UInt8]?
                    var lastGray: [UInt8]?
                    var localVisualIdx = 0
                    var combinedCursor = chunk.targetRange.lowerBound
                    let needFirstRGBA = chunk.chunkIndex > 0
                    let needLastGray = chunk.chunkIndex < chunkCount - 1

                    try decoder.decodeRange(
                        startIndex: chunk.startSampleIndex,
                        endIndex: chunk.endSampleIndexExclusive,
                        materializedIndices: chunk.materializedSampleIndices
                    ) { sampleIndex, pts, buffer in
                        try Task.checkCancellation()
                        guard combinedCursor < chunk.targetRange.upperBound,
                              targetSampleIndices[combinedCursor] == sampleIndex else {
                            throw VideoToolboxDecoderError.incompleteDelivery(
                                delivered: combinedCursor - chunk.targetRange.lowerBound,
                                expected: chunk.targetRange.count
                            )
                        }
                        var cachedRGBA: [UInt8]?
                        var cachedNeural: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)?

                        while combinedCursor < chunk.targetRange.upperBound && targetSampleIndices[combinedCursor] == sampleIndex {
                            try Task.checkCancellation()
                            let target = combinedTargets[combinedCursor]
                            let neuralRow = neuralRowForCombined[combinedCursor]
                            let visualRow = visualRowForCombined[combinedCursor]

                            if neuralRow >= 0 { players?.accept(neuralRow, buffer) }
                            if neuralRow >= 0, let activeNeural {
                                let preparedFrame: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)
                                if let existing = cachedNeural {
                                    preparedFrame = existing
                                } else {
                                    preparedFrame = try sampleNeuralPrepared(buffer, roi: roi, rotation: rotation)
                                    cachedNeural = preparedFrame
                                }
                                var rowQuality = preparedFrame.quality
                                rowQuality[5] = Float((pts * 1_000_000).rounded() / 1_000_000 - target)
                                try activeNeural.enqueuePrepared(
                                    index: neuralRow,
                                    target: target,
                                    presentation: pts,
                                    chw: preparedFrame.chw,
                                    quality: rowQuality,
                                    geometry: preparedFrame.geometry
                                )
                            }

                            if visualRow >= 0 {
                                let rgba: [UInt8]
                                if let existing = cachedRGBA {
                                    rgba = existing
                                } else {
                                    rgba = try sampleRGBA(buffer, roi: roi, rotation: rotation)
                                    cachedRGBA = rgba
                                }
                                if localVisualIdx == 0 && needFirstRGBA {
                                    firstRGBA = rgba
                                }
                                let features: [Float]
                                if localVisualIdx == chunkVisualTotal - 1 && needLastGray {
                                    let extracted = try extractor.extractWithGray(rgba)
                                    features = extracted.features
                                    lastGray = extracted.gray
                                } else {
                                    features = try extractor.extract(rgba)
                                }
                                chunkTimes.append(target)
                                chunkDecodedTimes.append(pts)
                                chunkVisual += features
                                localVisualIdx += 1

                                tracker.incrementAndEmit { count, fraction in
                                    progress(
                                        fraction,
                                        !wantsNeural
                                            ? "Decoded \(count) video samples"
                                            : "Video features + selected model images: \(count) samples"
                                    )
                                    measurement(fraction, count, Double(count) / Double(FeatureSchema.analysisFPS))
                                }
                            }

                            combinedCursor += 1
                        }
                    }

                    guard combinedCursor == chunk.targetRange.upperBound,
                          localVisualIdx == chunkVisualTotal else {
                        throw VideoToolboxDecoderError.incompleteDelivery(
                            delivered: combinedCursor - chunk.targetRange.lowerBound,
                            expected: chunk.targetRange.count
                        )
                    }

                    return ParallelChunkOutput(
                        chunkIndex: chunk.chunkIndex,
                        times: chunkTimes,
                        decodedTimes: chunkDecodedTimes,
                        visual: chunkVisual,
                        firstRGBA: firstRGBA,
                        lastGray: lastGray
                    )
                }
            }

            for try await output in group {
                outputs[output.chunkIndex] = output
            }
        }

        // Stitch chunk boundaries: recompute only row 0 of each chunk c > 0 using previous chunk's lastGray.
        var times: [Double] = []
        var decodedTimes: [Double] = []
        var visual: [Float] = []
        times.reserveCapacity(targets.count)
        decodedTimes.reserveCapacity(targets.count)
        visual.reserveCapacity(targets.count * VisualFeatureExtractor.featureCount)

        var previousChunkLastGray: [UInt8]?
        let boundaryExtractor = VisualFeatureExtractor()
        for c in 0..<chunkCount {
            guard var chunkOut = outputs[c] else {
                throw AnalysisError.invalid("Incomplete video sampling")
            }
            if c > 0, !chunkOut.times.isEmpty, let prevGray = previousChunkLastGray, let firstRGBA = chunkOut.firstRGBA {
                let boundary = try boundaryExtractor.extractPair(previousGray: prevGray, rgba: firstRGBA)
                chunkOut.visual.replaceSubrange(0..<VisualFeatureExtractor.featureCount, with: boundary.features)
            }
            if let lastGray = chunkOut.lastGray {
                previousChunkLastGray = lastGray
            }
            times.append(contentsOf: chunkOut.times)
            decodedTimes.append(contentsOf: chunkOut.decodedTimes)
            visual.append(contentsOf: chunkOut.visual)
        }

        guard times.count == targets.count, !times.isEmpty else {
            throw AnalysisError.invalid("Incomplete video sampling")
        }
        if let activeNeural { try activeNeural.waitForAsyncEncoding() }
        try checkpoint(times, decodedTimes, visual)
        return (times, decodedTimes, visual)
    }

    /// Cached AV features can reuse the same sampler without recomputing OpenCV.
    static func embeddings(url: URL, media: MediaDescription, roi: AnalysisRegion, start: Double, end: Double,
                           requestedTimes: [Double]? = nil,
                           progress: @Sendable (Double, String) -> Void,
                           embeddingFrame: (Double, Double, [Float], NeuralImageGeometry) throws -> Void) async throws {
        try roi.validate()
        guard end <= media.duration + 0.001 else { throw AnalysisError.invalid("Invalid embedding window") }
        let targets = try requestedTimes ?? VideoFrameSelection.targets(start: floor(start * 2) / 2, end: end, fps: 2)
        if targets.isEmpty { return }

        if let prepared = try await VideoToolboxDecoder.prepare(url: url) {
            let probeReader = prepared.makeReader()
            defer { probeReader.close() }
            let plan = try VideoDecodePlan.planMainVideo(
                ptsSeconds: prepared.trackIndex.ptsSeconds,
                syncIndices: prepared.trackIndex.syncSampleIndices,
                cleanCutIndices: prepared.trackIndex.cleanClosedGopCutIndices,
                targets: targets,
                end: end,
                maxChunks: 1,
                isIdr: { idx in prepared.isSampleIdr(idx, using: probeReader) }
            )
            do {
                let decoder = try VideoToolboxDecoder(prepared: prepared)
                defer { decoder.close() }
                var completed = 0
                try decoder.decodeRange(
                    startIndex: plan.startSampleIndex,
                    endIndex: plan.endSampleIndexExclusive,
                    materializedIndices: plan.materializedSampleIndices
                ) { sampleIndex, pts, buffer in
                    try Task.checkCancellation()
                    guard completed < targets.count, plan.targetSampleIndices[completed] == sampleIndex else {
                        throw VideoToolboxDecoderError.incompleteDelivery(delivered: completed, expected: targets.count)
                    }
                    var cachedFrame: (pixels: [Float], geometry: NeuralImageGeometry)?
                    while completed < targets.count && plan.targetSampleIndices[completed] == sampleIndex {
                        try Task.checkCancellation()
                        let frame: (pixels: [Float], geometry: NeuralImageGeometry)
                        if let existing = cachedFrame {
                            frame = existing
                        } else {
                            frame = try sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
                            cachedFrame = frame
                        }
                        try embeddingFrame(targets[completed], pts, frame.pixels, frame.geometry)
                        completed += 1
                        progress(Double(completed) / Double(targets.count), "Selected model images: \(completed) / \(targets.count)")
                    }
                }
                guard completed == targets.count else { throw AnalysisError.invalid("Incomplete embedding sampling") }
                return
            } catch is CancellationError {
                throw CancellationError()
            } catch is VideoToolboxDecoderError {
                // Fall back to AVAssetReader below.
            } catch is Mp4ReaderError {
                // Fall back to AVAssetReader below.
            }
        }

        var completed = 0
        try await frames(url: url, end: end, targets: targets) { target, pts, buffer in
            let frame = try sampleEmbeddingFrame(buffer, roi: roi, rotation: media.rotation)
            try embeddingFrame(target, pts, frame.pixels, frame.geometry)
            completed += 1
            progress(Double(completed) / Double(targets.count), "Selected model images: \(completed) / \(targets.count)")
        }
        guard completed == targets.count else { throw AnalysisError.invalid("Incomplete embedding sampling") }
    }

    /// Fused NV12 -> CHW + quality + async parallel VideoToolbox embeddings pass for `NeuralRallyRuntime`.
    static func embeddings(url: URL, media: MediaDescription, roi: AnalysisRegion, start: Double, end: Double,
                           requestedTimes: [Double]? = nil,
                           neuralRuntime: NeuralRallyRuntime,
                           progress: @escaping @Sendable (Double, String) -> Void) async throws {
        try roi.validate()
        guard end <= media.duration + 0.001 else { throw AnalysisError.invalid("Invalid embedding window") }
        let targets = try requestedTimes ?? VideoFrameSelection.targets(start: floor(start * 2) / 2, end: end, fps: 2)
        if targets.isEmpty { return }

        if let prepared = try await VideoToolboxDecoder.prepare(url: url) {
            let probeReader = prepared.makeReader()
            defer { probeReader.close() }
            let maxChunks = min(3, max(1, ProcessInfo.processInfo.activeProcessorCount))
            let plan = try VideoDecodePlan.planMainVideo(
                ptsSeconds: prepared.trackIndex.ptsSeconds,
                syncIndices: prepared.trackIndex.syncSampleIndices,
                cleanCutIndices: prepared.trackIndex.cleanClosedGopCutIndices,
                targets: targets,
                end: end,
                maxChunks: maxChunks,
                isIdr: { idx in prepared.isSampleIdr(idx, using: probeReader) }
            )
            do {
                let workers = min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
                neuralRuntime.beginAsyncEncoding(workerCount: workers)
                let tracker = ParallelProgressTracker(total: targets.count)
                let rotation = media.rotation
                let targetSampleIndices = plan.targetSampleIndices
                let totalTargets = targets.count

                if plan.chunks.count == 1 {
                    let chunk = plan.chunks[0]
                    let decoder = try VideoToolboxDecoder(prepared: prepared)
                    defer { decoder.close() }
                    var cursor = chunk.targetRange.lowerBound
                    try decoder.decodeRange(
                        startIndex: chunk.startSampleIndex,
                        endIndex: chunk.endSampleIndexExclusive,
                        materializedIndices: chunk.materializedSampleIndices
                    ) { sampleIndex, pts, buffer in
                        try Task.checkCancellation()
                        guard cursor < chunk.targetRange.upperBound, targetSampleIndices[cursor] == sampleIndex else {
                            throw VideoToolboxDecoderError.incompleteDelivery(
                                delivered: cursor - chunk.targetRange.lowerBound,
                                expected: chunk.targetRange.count
                            )
                        }
                        var cachedPrepared: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)?
                        while cursor < chunk.targetRange.upperBound && targetSampleIndices[cursor] == sampleIndex {
                            try Task.checkCancellation()
                            let target = targets[cursor]
                            let preparedFrame: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)
                            if let existing = cachedPrepared {
                                preparedFrame = existing
                            } else {
                                preparedFrame = try sampleNeuralPrepared(buffer, roi: roi, rotation: rotation)
                                cachedPrepared = preparedFrame
                            }
                            var rowQuality = preparedFrame.quality
                            rowQuality[5] = Float((pts * 1_000_000).rounded() / 1_000_000 - target)
                            try neuralRuntime.enqueuePrepared(
                                index: cursor,
                                target: target,
                                presentation: pts,
                                chw: preparedFrame.chw,
                                quality: rowQuality,
                                geometry: preparedFrame.geometry
                            )
                            cursor += 1
                            progress(Double(cursor) / Double(totalTargets), "Selected model images: \(cursor) / \(totalTargets)")
                        }
                    }
                    guard cursor == chunk.targetRange.upperBound else {
                        throw AnalysisError.invalid("Incomplete embedding sampling")
                    }
                } else {
                    let neuralBox = UncheckedSendableBox(value: neuralRuntime)
                    try await withThrowingTaskGroup(of: Void.self) { group in
                        for chunk in plan.chunks {
                            group.addTask {
                                try Task.checkCancellation()
                                let neuralRuntime = neuralBox.value
                                let decoder = try VideoToolboxDecoder(prepared: prepared)
                                defer { decoder.close() }
                                var cursor = chunk.targetRange.lowerBound
                                try decoder.decodeRange(
                                    startIndex: chunk.startSampleIndex,
                                    endIndex: chunk.endSampleIndexExclusive,
                                    materializedIndices: chunk.materializedSampleIndices
                                ) { sampleIndex, pts, buffer in
                                    try Task.checkCancellation()
                                    guard cursor < chunk.targetRange.upperBound, targetSampleIndices[cursor] == sampleIndex else {
                                        throw VideoToolboxDecoderError.incompleteDelivery(
                                            delivered: cursor - chunk.targetRange.lowerBound,
                                            expected: chunk.targetRange.count
                                        )
                                    }
                                    var cachedPrepared: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)?
                                    while cursor < chunk.targetRange.upperBound && targetSampleIndices[cursor] == sampleIndex {
                                        try Task.checkCancellation()
                                        let target = targets[cursor]
                                        let preparedFrame: (chw: [Float], quality: [Float], geometry: NeuralImageGeometry)
                                        if let existing = cachedPrepared {
                                            preparedFrame = existing
                                        } else {
                                            preparedFrame = try sampleNeuralPrepared(buffer, roi: roi, rotation: rotation)
                                            cachedPrepared = preparedFrame
                                        }
                                        var rowQuality = preparedFrame.quality
                                        rowQuality[5] = Float((pts * 1_000_000).rounded() / 1_000_000 - target)
                                        try neuralRuntime.enqueuePrepared(
                                            index: cursor,
                                            target: target,
                                            presentation: pts,
                                            chw: preparedFrame.chw,
                                            quality: rowQuality,
                                            geometry: preparedFrame.geometry
                                        )
                                        cursor += 1
                                        tracker.incrementAndEmit { count, fraction in
                                            progress(fraction, "Selected model images: \(count) / \(totalTargets)")
                                        }
                                    }
                                }
                                guard cursor == chunk.targetRange.upperBound else {
                                    throw VideoToolboxDecoderError.incompleteDelivery(
                                        delivered: cursor - chunk.targetRange.lowerBound,
                                        expected: chunk.targetRange.count
                                    )
                                }
                            }
                        }
                        try await group.waitForAll()
                    }
                }

                try neuralRuntime.waitForAsyncEncoding()
                return
            } catch is CancellationError {
                neuralRuntime.cancelAsyncEncoding()
                throw CancellationError()
            } catch is VideoToolboxDecoderError {
                neuralRuntime.cancelAsyncEncoding()
                // Fall back to AVAssetReader below.
            } catch is Mp4ReaderError {
                neuralRuntime.cancelAsyncEncoding()
                // Fall back to AVAssetReader below.
            } catch {
                neuralRuntime.cancelAsyncEncoding()
                throw error
            }
        }

        // Seamless AVAssetReader fallback with fused neural preparation + async encoding.
        let workers = min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
        neuralRuntime.beginAsyncEncoding(workerCount: workers)
        var completed = 0
        do {
            try await frames(url: url, end: end, targets: targets) { target, pts, buffer in
                var preparedFrame = try sampleNeuralPrepared(buffer, roi: roi, rotation: media.rotation)
                preparedFrame.quality[5] = Float((pts * 1_000_000).rounded() / 1_000_000 - target)
                try neuralRuntime.enqueuePrepared(
                    index: completed,
                    target: target,
                    presentation: pts,
                    chw: preparedFrame.chw,
                    quality: preparedFrame.quality,
                    geometry: preparedFrame.geometry
                )
                completed += 1
                progress(Double(completed) / Double(targets.count), "Selected model images: \(completed) / \(targets.count)")
            }
            guard completed == targets.count else { throw AnalysisError.invalid("Incomplete embedding sampling") }
            try neuralRuntime.waitForAsyncEncoding()
        } catch {
            neuralRuntime.cancelAsyncEncoding()
            throw error
        }
    }

    /// Keep only two decoded NV12 buffers, and process each target as soon as its
    /// bracketing source frame arrives. Repeated target selections intentionally
    /// reuse the same image, including at low or variable source frame rates.
    static func frames(url: URL, end: Double, targets: [Double], minimumPTS: Double? = nil,
                       seekFrom: Double? = nil, consume: (Double, Double, CVPixelBuffer) throws -> Void) async throws {
        guard !targets.isEmpty else { return }
        let asset = RecordingTimeline.asset(url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw AnalysisError.invalid("No video track") }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: try await AnalysisVideoColor.outputSettings(for: track))
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw AnalysisError.invalid("Video decoder unavailable") }
        reader.add(output)
        // Read source PTS, never infer them from average FPS or seek per target.
        // Rally analysis starts at zero. Sparse detector passes include pre-roll
        // to retain the earlier side of the nearest-frame comparison.
        if let seekFrom, seekFrom > 0 {
            reader.timeRange = CMTimeRange(start: CMTime(seconds: seekFrom, preferredTimescale: 60000),
                                           end: CMTime(seconds: end, preferredTimescale: 60000))
        }
        guard reader.startReading() else { throw reader.error ?? AnalysisError.invalid("Video decode did not start") }
        defer { reader.cancelReading() }
        var previous: (Double, CVPixelBuffer)?, row = 0
        while let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            guard pts.isFinite else { throw AnalysisError.invalid("Invalid frame timestamp") }
            if let minimumPTS, pts < minimumPTS { continue }
            if pts >= end { break } // Same exclusive source-frame limit as Android.
            if let previous {
                guard pts >= previous.0 else { throw AnalysisError.invalid("Unsorted decoded frame timestamps") }
                if pts == previous.0 { continue } // First image wins duplicate PTS.
            }
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { throw AnalysisError.invalid("Missing decoded pixels") }
            while row < targets.count && targets[row] <= pts {
                let chosen: (Double, CVPixelBuffer)
                if let previous, VideoFrameSelection.prefersEarlier(target: targets[row], earlier: previous.0, later: pts) {
                    chosen = previous
                } else { chosen = (pts, buffer) }
                try autoreleasepool { try consume(targets[row], chosen.0, chosen.1) }
                row += 1
            }
            previous = (pts, buffer)
            if row == targets.count { break }
        }
        if reader.status == .failed { throw reader.error ?? AnalysisError.invalid("Video decode failed") }
        if let previous {
            while row < targets.count {
                try Task.checkCancellation()
                try autoreleasepool { try consume(targets[row], previous.0, previous.1) }
                row += 1
            }
        }
        guard row == targets.count else { throw AnalysisError.invalid("No video samples in game window") }
    }

    static func audio(url: URL, times: [Double], start: Double, end: Double,
                      progress: @Sendable (Double, String) -> Void) async throws -> [Float] {
        let asset = RecordingTimeline.asset(url)
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
            return [Float](repeating: 0, count: times.count * 27)
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMIsFloatKey: true,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsNonInterleaved: false, AVLinearPCMIsBigEndianKey: false
        ])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw AnalysisError.invalid("Audio decoder unavailable") }
        reader.add(output)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 60000), end: CMTime(seconds: end, preferredTimescale: 60000))
        guard reader.startReading() else { throw reader.error ?? AnalysisError.invalid("Audio decode did not start") }
        defer { reader.cancelReading() }
        let extractor = AudioFeatureExtractor()
        var pcm: [Float] = []
        var mono: [Float] = []
        while let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let format = CMSampleBufferGetFormatDescription(sample),
                  let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee,
                  let buffer = CMSampleBufferGetDataBuffer(sample) else { throw AnalysisError.invalid("Invalid PCM buffer") }
            let channels = Int(asbd.mChannelsPerFrame), count = CMSampleBufferGetNumSamples(sample)
            guard channels > 0, count >= 0, asbd.mBitsPerChannel == 32 else { throw AnalysisError.invalid("Unsupported PCM layout") }
            let sampleFloats = count * channels
            if pcm.count < sampleFloats {
                pcm = [Float](repeating: 0, count: sampleFloats)
            }
            if sampleFloats > 0 {
                let byteLength = sampleFloats * MemoryLayout<Float>.stride
                let status = pcm.withUnsafeMutableBytes {
                    CMBlockBufferCopyDataBytes(buffer, atOffset: 0, dataLength: byteLength, destination: $0.baseAddress!)
                }
                guard status == kCMBlockBufferNoErr else { throw AnalysisError.invalid("PCM copy failed") }
            }
            let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            let kept = min(count, max(0, Int(ceil((end - pts) * asbd.mSampleRate))))
            if mono.count != kept {
                mono = [Float](repeating: 0, count: kept)
            }
            if kept > 0 {
                pcm.withUnsafeBufferPointer { pcmBuf in
                    mono.withUnsafeMutableBufferPointer { monoBuf in
                        let src = pcmBuf.baseAddress!
                        let dst = monoBuf.baseAddress!
                        if channels == 1 {
                            _ = memcpy(dst, src, kept * MemoryLayout<Float>.stride)
                        } else if channels == 2 {
                            for frame in 0..<kept {
                                let base = frame &* 2
                                dst[frame] = Float((Double(src[base]) + Double(src[base &+ 1])) / 2.0)
                            }
                        } else {
                            let divisor = Double(channels)
                            for frame in 0..<kept {
                                let base = frame &* channels
                                var sum = 0.0
                                for channel in 0..<channels {
                                    sum += Double(src[base &+ channel])
                                }
                                dst[frame] = Float(sum / divisor)
                            }
                        }
                    }
                }
            }
            try extractor.push(mono, timestampSeconds: pts - start, sampleRate: Int(asbd.mSampleRate))
            progress(min(0.8, max(0, 0.8 * (pts - start) / (end - start))), "Decoding audio + generating feature frames")
        }
        if reader.status == .failed { throw reader.error ?? AnalysisError.invalid("Audio decode failed") }
        try Task.checkCancellation()
        let features = try extractor.finishAndPool(times.map { $0 - start }, progress: progress)
        try Task.checkCancellation()
        return features
    }

    static func withNV12<T>(_ buffer: CVPixelBuffer,
                                    _ body: (UnsafePointer<UInt8>, Int32, UnsafePointer<UInt8>, Int32, CGRect, Int32, Int32) throws -> T) throws -> T {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard [kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange].contains(format),
              CVPixelBufferGetPlaneCount(buffer) == 2 else { throw AnalysisError.invalid("Decoder did not return 8-bit NV12") }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)?.assumingMemoryBound(to: UInt8.self),
              let uv = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)?.assumingMemoryBound(to: UInt8.self) else { throw AnalysisError.invalid("Missing YUV planes") }
        let bounds = CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        let clean = CVImageBufferGetCleanRect(buffer).intersection(bounds)
        guard !clean.isNull, clean.width >= 1, clean.height >= 1 else { throw AnalysisError.invalid("Invalid video clean aperture") }
        let matrix: Int32
        if let value = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil) {
            if CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_709_2) { matrix = 1 }
            else if CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_601_4) { matrix = 0 }
            else if CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_2020) { matrix = 2 }
            else { throw AnalysisError.invalid("Unsupported decoded YUV matrix") }
        } else { matrix = 0 } // Explicit BT.601 fallback, matching Android.
        return try body(y, Int32(CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)), uv,
                        Int32(CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)), clean, matrix,
                        format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? 1 : 0)
    }

    static func sampleRGBA(_ buffer: CVPixelBuffer, roi: AnalysisRegion, rotation: Int, outputWidth: Int = 192, outputHeight: Int = 108) throws -> [UInt8] {
        try roi.validate()
        guard outputWidth > 0, outputHeight > 0 else { throw AnalysisError.invalid("Invalid sample dimensions") }
        var rgba = [UInt8](repeating: 0, count: outputWidth * outputHeight * 4)
        let status = try withNV12(buffer) { y, ys, uv, uvs, clean, matrix, full in
            vc_nv12_area(y, ys, uv, uvs, Int32(clean.minX), Int32(clean.minY), Int32(clean.width), Int32(clean.height),
                         Int32(rotation), matrix, full, [roi.x, roi.y, roi.width, roi.height], Int32(outputWidth), Int32(outputHeight), &rgba)
        }
        guard status == 0 else { throw AnalysisError.invalid("NV12 area sampling failed") }
        return rgba
    }

    /// Return the exact clean-aperture geometry used to prepare these pixels.
    /// Encoded track dimensions can include padding and must not set pool masks.
    static func sampleEmbeddingFrame(_ buffer: CVPixelBuffer, roi: AnalysisRegion, rotation: Int) throws -> (pixels: [Float], geometry: NeuralImageGeometry) {
        try roi.validate()
        var rgb = [Float](repeating: 0, count: 224 * 224 * 3)
        return try withNV12(buffer) { y, ys, uv, uvs, clean, matrix, full in
            let geometry = try NeuralRallyContract.geometry(width: Int(clean.width), height: Int(clean.height), rotation: rotation,
                                                           roi: [roi.x, roi.y, roi.width, roi.height])
            let values = [geometry.x, geometry.y, geometry.cropWidth, geometry.cropHeight, geometry.resizedWidth, geometry.resizedHeight, geometry.left, geometry.top].map(Int32.init)
            let status = vc_nv12_letterbox(y, ys, uv, uvs, Int32(clean.minX), Int32(clean.minY), Int32(clean.width), Int32(clean.height),
                                          Int32(rotation), matrix, full, values, 224, &rgb)
            guard status == 0 else { throw AnalysisError.invalid("NV12 embedding sampling failed") }
            return (rgb, geometry)
        }
    }

    /// Direct NV12 -> ImageNet-normalized CHW + 6-element quality vector via C bridge
    /// (zero intermediate HWC `[Float]` allocation and zero Swift CHW/quality loops).
    static func sampleNeuralPrepared(_ buffer: CVPixelBuffer, roi: AnalysisRegion, rotation: Int) throws -> (chw: [Float], quality: [Float], geometry: NeuralImageGeometry) {
        try roi.validate()
        var chw = [Float](repeating: 0, count: 3 * 224 * 224)
        var quality = [Float](repeating: 0, count: 6)
        return try withNV12(buffer) { y, ys, uv, uvs, clean, matrix, full in
            let geometry = try NeuralRallyContract.geometry(width: Int(clean.width), height: Int(clean.height), rotation: rotation,
                                                           roi: [roi.x, roi.y, roi.width, roi.height])
            let values = [geometry.x, geometry.y, geometry.cropWidth, geometry.cropHeight, geometry.resizedWidth, geometry.resizedHeight, geometry.left, geometry.top].map(Int32.init)
            let status = vc_nv12_neural_prepare(y, ys, uv, uvs, Int32(clean.minX), Int32(clean.minY), Int32(clean.width), Int32(clean.height),
                                                Int32(rotation), matrix, full, values, 224, &chw, &quality)
            guard status == 0 else { throw AnalysisError.invalid("NV12 neural preparation failed") }
            return (chw, quality, geometry)
        }
    }
}

private extension CGAffineTransform { var determinant: CGFloat { a * d - b * c } }
