import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

enum VideoToolboxDecoderError: Error, Equatable, Sendable {
    case sessionClosed
    case sessionCreationFailed(OSStatus)
    case sampleBufferCreationFailed(OSStatus)
    case decodeFrameFailed(sampleIndex: Int, status: OSStatus)
    case callbackDecodeFailed(sampleIndex: Int, status: OSStatus)
    case missingPixelBuffer(sampleIndex: Int)
    case unsupportedPixelBufferFormat(OSType)
    case unsupportedColorMatrix
    case invalidCleanAperture
    case flushFailed(OSStatus)
    case invalidRange(startIndex: Int, endIndex: Int, sampleCount: Int)
    case emptySample(sampleIndex: Int)
    case incompleteDelivery(delivered: Int, expected: Int)
}

/// Hardware-accelerated SDR H.264/HEVC decoder backed by `VTDecompressionSession` and
/// in-process `Mp4TrackIndex` + `Mp4BufferedReader`.
///
/// Key optimizations over `AVAssetReader`:
/// 1. Completely skips disposable non-reference samples (via `BitstreamFrameClassifier`)
///    before constructing a `CMSampleBuffer` or calling VideoToolbox.
/// 2. Decodes non-materialized reference frames with `kVTDecodeFrame_DoNotOutputFrame` so
///    VideoToolbox updates its DPB without allocating/copying output `CVPixelBuffer`s.
/// 3. Supports reusing one `VTDecompressionSession` across non-contiguous segments via
///    `resetForSeek()`, and sharing one lock-free `Mp4FileDescriptor` across parallel workers.
///
/// Fails closed (returns `nil` from `prepare`/`open`, or throws `VideoToolboxDecoderError`)
/// on HDR/10-bit/Dolby Vision, unsupported codecs, fragmented/encrypted/trimmed containers,
/// or any incomplete/corrupt decode so callers cleanly fall back to `AVAssetReader`.
final class VideoToolboxDecoder {
    struct DecodeStats: Equatable, Sendable {
        var totalSamplesInRange: Int = 0
        var skippedNonReferenceFrames: Int = 0
        var decodeOnlyReferenceFrames: Int = 0
        var materializedFramesSubmitted: Int = 0
        var materializedFramesDelivered: Int = 0
    }

    /// Reusable, thread-safe prepared source that can be shared across parallel decoder workers.
    final class PreparedSource: @unchecked Sendable {
        let url: URL
        let trackIndex: Mp4TrackIndex.TrackIndex
        let formatDescription: CMVideoFormatDescription
        let fileDescriptor: Mp4FileDescriptor
        let formatYCbCrMatrix: CFTypeRef?
        let formatCleanAperture: CFTypeRef?
        let formatColorPrimaries: CFTypeRef?
        let formatTransferFunction: CFTypeRef?

        fileprivate init(
            url: URL,
            trackIndex: Mp4TrackIndex.TrackIndex,
            formatDescription: CMVideoFormatDescription,
            fileDescriptor: Mp4FileDescriptor,
            formatYCbCrMatrix: CFTypeRef?,
            formatCleanAperture: CFTypeRef?,
            formatColorPrimaries: CFTypeRef?,
            formatTransferFunction: CFTypeRef?
        ) {
            self.url = url
            self.trackIndex = trackIndex
            self.formatDescription = formatDescription
            self.fileDescriptor = fileDescriptor
            self.formatYCbCrMatrix = formatYCbCrMatrix
            self.formatCleanAperture = formatCleanAperture
            self.formatColorPrimaries = formatColorPrimaries
            self.formatTransferFunction = formatTransferFunction
        }

        func makeReader() -> Mp4BufferedReader {
            Mp4BufferedReader(descriptor: fileDescriptor)
        }

        func isSampleIdr(_ sampleIndex: Int, using reader: Mp4BufferedReader) -> Bool {
            (try? reader.isSampleIdr(track: trackIndex, sampleIndex: sampleIndex)) ?? false
        }
    }

    private static let maxInFlightMaterialized = 8

    let prepared: PreparedSource
    var trackIndex: Mp4TrackIndex.TrackIndex { prepared.trackIndex }

    private var session: VTDecompressionSession?
    private let reader: Mp4BufferedReader
    private let callbackState: CallbackState

    /// Inspects `url` and prepares an in-process MP4 index + authoritative `CMVideoFormatDescription`.
    /// Returns `nil` (fail-closed) if the track is not eligible for direct VideoToolbox decoding
    /// (e.g., HDR HLG/PQ, >8-bit, Dolby Vision, non-H.264/HEVC, fragmented/encrypted MP4,
    /// multiple sample descriptions, or edit-list clipping).
    static func prepare(url: URL) async throws -> PreparedSource? {
        try Task.checkCancellation()
        guard url.isFileURL,
              let descriptor = try? Mp4FileDescriptor(url: url),
              let trackIndex = Mp4TrackIndex.parse(
                  descriptor: descriptor,
                  wantVideo: true,
                  wantAudio: false
              )?.videoTrack else {
            return nil
        }

        guard trackIndex.sampleCount > 0,
              trackIndex.naluLengthSize >= 1,
              trackIndex.naluLengthSize <= 4,
              trackIndex.mimeType != "video/dolby-vision" else {
            return nil
        }

        let asset = AVURLAsset(url: url)
        let track: AVAssetTrack
        let formats: [CMFormatDescription]
        do {
            guard let loadedTrack = try await asset.loadTracks(withMediaType: .video).first else {
                return nil
            }
            track = loadedTrack
            formats = try await track.load(.formatDescriptions)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return nil
        }
        guard formats.count == 1 else {
            return nil
        }
        let formatDescription = formats[0]
        let subtype = CMFormatDescriptionGetMediaSubType(formatDescription)
        guard subtype == kCMVideoCodecType_H264 || subtype == kCMVideoCodecType_HEVC else {
            return nil
        }

        // Fail closed on HDR (HLG/PQ) or >8-bit streams; AVAssetReader handles HDR-to-SDR tone mapping.
        let transferExt = CMFormatDescriptionGetExtension(
            formatDescription,
            extensionKey: kCMFormatDescriptionExtension_TransferFunction
        )
        if let transfer = transferExt as? String,
           transfer == AVVideoTransferFunction_ITU_R_2100_HLG
            || transfer == AVVideoTransferFunction_SMPTE_ST_2084_PQ {
            return nil
        }
        if let bits = CMFormatDescriptionGetExtension(
            formatDescription,
            extensionKey: kCMFormatDescriptionExtension_BitsPerComponent
        ) as? NSNumber, bits.intValue > 8 {
            return nil
        }

        let matrixExt = CMFormatDescriptionGetExtension(
            formatDescription,
            extensionKey: kCMFormatDescriptionExtension_YCbCrMatrix
        )
        if let matrixExt, !isSupportedYCbCrMatrix(matrixExt) {
            return nil
        }

        let cleanApertureExt = CMFormatDescriptionGetExtension(
            formatDescription,
            extensionKey: kCMFormatDescriptionExtension_CleanAperture
        )
        let primariesExt = CMFormatDescriptionGetExtension(
            formatDescription,
            extensionKey: kCMFormatDescriptionExtension_ColorPrimaries
        )

        let codecMatches = (subtype == kCMVideoCodecType_H264 && trackIndex.codec == .avc)
            || (subtype == kCMVideoCodecType_HEVC && trackIndex.codec == .hevc)
        guard codecMatches else {
            return nil
        }

        // Fail closed if edit list clips samples before t = 0 or trims frames off the end.
        guard !trackIndex.hasNegativePresentationTime else {
            return nil
        }
        if let editEnd = trackIndex.editSegmentEndSeconds,
           let lastPts = trackIndex.sortedPresentationTimes.last,
           editEnd < lastPts - 0.05 {
            return nil
        }

        return PreparedSource(
            url: url,
            trackIndex: trackIndex,
            formatDescription: formatDescription,
            fileDescriptor: descriptor,
            formatYCbCrMatrix: matrixExt,
            formatCleanAperture: cleanApertureExt,
            formatColorPrimaries: primariesExt,
            formatTransferFunction: transferExt
        )
    }

    /// Convenience one-shot opener for single-worker decoding.
    static func open(url: URL) async throws -> VideoToolboxDecoder? {
        guard let prepared = try await prepare(url: url) else { return nil }
        return try VideoToolboxDecoder(prepared: prepared)
    }

    init(prepared: PreparedSource) throws {
        self.prepared = prepared
        self.reader = prepared.makeReader()
        self.callbackState = CallbackState(
            formatYCbCrMatrix: prepared.formatYCbCrMatrix,
            formatCleanAperture: prepared.formatCleanAperture,
            formatColorPrimaries: prepared.formatColorPrimaries,
            formatTransferFunction: prepared.formatTransferFunction
        )

        let destinationAttributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        ]
        #if os(macOS)
        let decoderSpecification: [CFString: Any]? = [
            kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: true
        ]
        #else
        let decoderSpecification: [CFString: Any]? = nil
        #endif

        var callbackRecord = VTDecompressionOutputCallbackRecord(
            decompressionOutputCallback: videoToolboxOutputCallback,
            decompressionOutputRefCon: Unmanaged.passUnretained(callbackState).toOpaque()
        )

        var createdSession: VTDecompressionSession?
        let status = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            formatDescription: prepared.formatDescription,
            decoderSpecification: decoderSpecification as CFDictionary?,
            imageBufferAttributes: destinationAttributes as CFDictionary,
            outputCallback: &callbackRecord,
            decompressionSessionOut: &createdSession
        )
        guard status == noErr, let createdSession else {
            reader.close()
            throw VideoToolboxDecoderError.sessionCreationFailed(status)
        }
        _ = VTSessionSetProperty(
            createdSession,
            key: kVTDecompressionPropertyKey_RealTime,
            value: kCFBooleanFalse
        )
        self.session = createdSession
    }

    deinit {
        close()
    }

    func isSampleIdr(_ sampleIndex: Int) -> Bool {
        prepared.isSampleIdr(sampleIndex, using: reader)
    }

    /// Decodes `[startIndex, endIndex)` and yields `(sampleIndex, ptsSeconds, CVPixelBuffer)`
    /// in strict presentation order for every index in `materializedIndices`.
    ///
    /// Guarantees every index in `materializedIndices` is delivered with a valid NV12
    /// `CVPixelBuffer` (with color matrix and clean aperture validated/propagated), or throws
    /// `VideoToolboxDecoderError` / `CancellationError`.
    @discardableResult
    func decodeRange(
        startIndex: Int,
        endIndex: Int,
        materializedIndices: Set<Int>,
        onFrame: (Int, Double, CVPixelBuffer) throws -> Void
    ) throws -> DecodeStats {
        guard let session else {
            throw VideoToolboxDecoderError.sessionClosed
        }
        let track = prepared.trackIndex
        guard startIndex >= 0,
              startIndex <= endIndex,
              endIndex <= track.sampleCount else {
            throw VideoToolboxDecoderError.invalidRange(
                startIndex: startIndex,
                endIndex: endIndex,
                sampleCount: track.sampleCount
            )
        }
        for index in materializedIndices {
            guard index >= startIndex && index < endIndex else {
                throw VideoToolboxDecoderError.invalidRange(
                    startIndex: startIndex,
                    endIndex: endIndex,
                    sampleCount: track.sampleCount
                )
            }
        }

        var stats = DecodeStats(totalSamplesInRange: endIndex - startIndex)
        if materializedIndices.isEmpty {
            return stats
        }

        let expectedDeliveryOrder = materializedIndices.sorted { lhs, rhs in
            let ptL = track.ptsTicks[lhs]
            let ptR = track.ptsTicks[rhs]
            return ptL != ptR ? ptL < ptR : lhs < rhs
        }
        var nextDeliveryPos = 0

        callbackState.prepareForRange(expectedMaterialized: materializedIndices)
        var completedCleanly = false
        defer {
            if !completedCleanly {
                callbackState.beginDiscard()
                _ = VTDecompressionSessionFinishDelayedFrames(session)
                _ = VTDecompressionSessionWaitForAsynchronousFrames(session)
                callbackState.endDiscard()
            }
        }

        func drainReadyFrames() throws {
            while nextDeliveryPos < expectedDeliveryOrder.count {
                try Task.checkCancellation()
                if let err = callbackState.takeError() {
                    throw err
                }
                let expectedSample = expectedDeliveryOrder[nextDeliveryPos]
                guard let pixelBuffer = callbackState.popReadyBuffer(for: expectedSample) else {
                    break
                }
                let pts = track.ptsSeconds[expectedSample]
                try autoreleasepool {
                    try onFrame(expectedSample, pts, pixelBuffer)
                }
                nextDeliveryPos += 1
                stats.materializedFramesDelivered += 1
            }
            if let err = callbackState.takeError() {
                throw err
            }
        }

        for sampleIndex in startIndex..<endIndex {
            try Task.checkCancellation()
            try drainReadyFrames()

            let isMaterialized = materializedIndices.contains(sampleIndex)
            let isSync = track.isSyncSample(sampleIndex)
            let isDisposable: Bool
            if !isMaterialized && !isSync {
                isDisposable = try reader.isSampleDisposableNonReference(
                    track: track,
                    sampleIndex: sampleIndex
                )
            } else {
                isDisposable = false
            }

            let action = VideoDecodePlan.classifyPacketAction(
                isMaterialized: isMaterialized,
                isSync: isSync,
                isDisposableNonReference: isDisposable
            )
            if action == .skipDisposableNonReference {
                stats.skippedNonReferenceFrames += 1
                continue
            }

            // Bound outstanding CVPixelBuffer allocations without risking B-frame reorder deadlock.
            if action == .decodeAndOutput
                && callbackState.inFlightCount() >= Self.maxInFlightMaterialized {
                let waitStatus = VTDecompressionSessionWaitForAsynchronousFrames(session)
                guard waitStatus == noErr else {
                    throw VideoToolboxDecoderError.flushFailed(waitStatus)
                }
                try drainReadyFrames()
            }

            let sampleBuffer = try createSampleBuffer(sampleIndex: sampleIndex)
            let decodeFlags: VTDecodeFrameFlags
            if action == .decodeAndOutput {
                decodeFlags = [._EnableAsynchronousDecompression]
                callbackState.noteMaterializedSubmitted()
                stats.materializedFramesSubmitted += 1
            } else {
                decodeFlags = [._EnableAsynchronousDecompression, ._DoNotOutputFrame]
                stats.decodeOnlyReferenceFrames += 1
            }

            var infoFlags = VTDecodeInfoFlags()
            let frameRefcon = UnsafeMutableRawPointer(bitPattern: sampleIndex + 1)
            let status = VTDecompressionSessionDecodeFrame(
                session,
                sampleBuffer: sampleBuffer,
                flags: decodeFlags,
                frameRefcon: frameRefcon,
                infoFlagsOut: &infoFlags
            )
            guard status == noErr else {
                throw VideoToolboxDecoderError.decodeFrameFailed(sampleIndex: sampleIndex, status: status)
            }

            try drainReadyFrames()
        }

        let finishStatus = VTDecompressionSessionFinishDelayedFrames(session)
        guard finishStatus == noErr else {
            throw VideoToolboxDecoderError.flushFailed(finishStatus)
        }
        let waitStatus = VTDecompressionSessionWaitForAsynchronousFrames(session)
        guard waitStatus == noErr else {
            throw VideoToolboxDecoderError.flushFailed(waitStatus)
        }

        try drainReadyFrames()
        if let err = callbackState.takeError() {
            throw err
        }
        guard nextDeliveryPos == expectedDeliveryOrder.count else {
            throw VideoToolboxDecoderError.incompleteDelivery(
                delivered: nextDeliveryPos,
                expected: expectedDeliveryOrder.count
            )
        }

        callbackState.clearAfterRange()
        completedCleanly = true
        return stats
    }

    /// Flushes any delayed/asynchronous frames and resets internal state so the same
    /// `VTDecompressionSession` can decode a non-contiguous segment starting at a new sync frame.
    func resetForSeek() throws {
        guard let session else {
            throw VideoToolboxDecoderError.sessionClosed
        }
        callbackState.beginDiscard()
        let finishStatus = VTDecompressionSessionFinishDelayedFrames(session)
        let waitStatus = VTDecompressionSessionWaitForAsynchronousFrames(session)
        callbackState.endDiscard()
        if finishStatus != noErr {
            throw VideoToolboxDecoderError.flushFailed(finishStatus)
        }
        if waitStatus != noErr {
            throw VideoToolboxDecoderError.flushFailed(waitStatus)
        }
    }

    /// Synchronously drains and invalidates the decompression session and closes the reader.
    func close() {
        guard let activeSession = session else {
            reader.close()
            return
        }
        session = nil
        callbackState.beginDiscard()
        _ = VTDecompressionSessionWaitForAsynchronousFrames(activeSession)
        VTDecompressionSessionInvalidate(activeSession)
        callbackState.endDiscard()
        reader.close()
    }

    // MARK: - Private helpers

    private func createSampleBuffer(sampleIndex: Int) throws -> CMSampleBuffer {
        let track = prepared.trackIndex
        let byteLength = Int(track.sizes[sampleIndex])
        guard byteLength > 0 else {
            throw VideoToolboxDecoderError.emptySample(sampleIndex: sampleIndex)
        }
        let byteOffset = track.offsets[sampleIndex]

        var blockBuffer: CMBlockBuffer?
        let allocStatus = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault,
            memoryBlock: nil,
            blockLength: byteLength,
            blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil,
            offsetToData: 0,
            dataLength: byteLength,
            flags: kCMBlockBufferAssureMemoryNowFlag,
            blockBufferOut: &blockBuffer
        )
        guard allocStatus == kCMBlockBufferNoErr, let blockBuffer else {
            throw VideoToolboxDecoderError.sampleBufferCreationFailed(allocStatus)
        }

        var lengthAtOffset = 0
        var totalLength = 0
        var dataPointer: UnsafeMutablePointer<CChar>?
        let ptrStatus = CMBlockBufferGetDataPointer(
            blockBuffer,
            atOffset: 0,
            lengthAtOffsetOut: &lengthAtOffset,
            totalLengthOut: &totalLength,
            dataPointerOut: &dataPointer
        )
        guard ptrStatus == kCMBlockBufferNoErr, let dataPointer, lengthAtOffset >= byteLength else {
            throw VideoToolboxDecoderError.sampleBufferCreationFailed(ptrStatus)
        }

        try reader.copyBytes(
            offset: byteOffset,
            length: byteLength,
            into: UnsafeMutableRawPointer(dataPointer)
        )

        let timescale = track.mediaTimescale
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: track.durationsTicks[sampleIndex], timescale: timescale),
            presentationTimeStamp: CMTime(value: track.ptsTicks[sampleIndex], timescale: timescale),
            decodeTimeStamp: CMTime(value: track.dtsTicks[sampleIndex], timescale: timescale)
        )
        var sampleSize = byteLength
        var sampleBuffer: CMSampleBuffer?
        let sampleStatus = CMSampleBufferCreateReady(
            allocator: kCFAllocatorDefault,
            dataBuffer: blockBuffer,
            formatDescription: prepared.formatDescription,
            sampleCount: 1,
            sampleTimingEntryCount: 1,
            sampleTimingArray: &timing,
            sampleSizeEntryCount: 1,
            sampleSizeArray: &sampleSize,
            sampleBufferOut: &sampleBuffer
        )
        guard sampleStatus == noErr, let sampleBuffer else {
            throw VideoToolboxDecoderError.sampleBufferCreationFailed(sampleStatus)
        }
        return sampleBuffer
    }

    fileprivate static func isSupportedYCbCrMatrix(_ value: CFTypeRef) -> Bool {
        CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_709_2)
            || CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_601_4)
            || CFEqual(value, kCVImageBufferYCbCrMatrix_ITU_R_2020)
    }

    fileprivate final class CallbackState: @unchecked Sendable {
        private let lock = NSLock()
        private let formatYCbCrMatrix: CFTypeRef?
        private let formatCleanAperture: CFTypeRef?
        private let formatColorPrimaries: CFTypeRef?
        private let formatTransferFunction: CFTypeRef?

        private var discarding = false
        private var expectedMaterialized: Set<Int> = []
        private var readyBuffers: [Int: CVPixelBuffer] = [:]
        private var inFlightMaterializedCount = 0
        private var firstError: VideoToolboxDecoderError?

        init(
            formatYCbCrMatrix: CFTypeRef?,
            formatCleanAperture: CFTypeRef?,
            formatColorPrimaries: CFTypeRef?,
            formatTransferFunction: CFTypeRef?
        ) {
            self.formatYCbCrMatrix = formatYCbCrMatrix
            self.formatCleanAperture = formatCleanAperture
            self.formatColorPrimaries = formatColorPrimaries
            self.formatTransferFunction = formatTransferFunction
        }

        func prepareForRange(expectedMaterialized: Set<Int>) {
            lock.lock()
            self.discarding = false
            self.expectedMaterialized = expectedMaterialized
            self.readyBuffers.removeAll(keepingCapacity: true)
            self.inFlightMaterializedCount = 0
            self.firstError = nil
            lock.unlock()
        }

        func clearAfterRange() {
            lock.lock()
            self.expectedMaterialized.removeAll(keepingCapacity: true)
            self.readyBuffers.removeAll(keepingCapacity: true)
            self.inFlightMaterializedCount = 0
            self.firstError = nil
            lock.unlock()
        }

        func beginDiscard() {
            lock.lock()
            self.discarding = true
            self.readyBuffers.removeAll(keepingCapacity: false)
            self.inFlightMaterializedCount = 0
            lock.unlock()
        }

        func endDiscard() {
            lock.lock()
            self.discarding = false
            self.expectedMaterialized.removeAll(keepingCapacity: false)
            self.readyBuffers.removeAll(keepingCapacity: false)
            self.inFlightMaterializedCount = 0
            self.firstError = nil
            lock.unlock()
        }

        func noteMaterializedSubmitted() {
            lock.lock()
            inFlightMaterializedCount += 1
            lock.unlock()
        }

        func inFlightCount() -> Int {
            lock.lock()
            let count = inFlightMaterializedCount
            lock.unlock()
            return count
        }

        func popReadyBuffer(for sampleIndex: Int) -> CVPixelBuffer? {
            lock.lock()
            let buffer = readyBuffers.removeValue(forKey: sampleIndex)
            lock.unlock()
            return buffer
        }

        func takeError() -> VideoToolboxDecoderError? {
            lock.lock()
            let err = firstError
            lock.unlock()
            return err
        }

        func handleOutput(
            sourceFrameRefCon: UnsafeMutableRawPointer?,
            status: OSStatus,
            infoFlags: VTDecodeInfoFlags,
            imageBuffer: CVImageBuffer?
        ) {
            guard let sourceFrameRefCon else { return }
            let sampleIndex = Int(bitPattern: sourceFrameRefCon) - 1

            lock.lock()
            if discarding {
                lock.unlock()
                return
            }
            let isExpected = expectedMaterialized.contains(sampleIndex)
            if isExpected {
                inFlightMaterializedCount = max(0, inFlightMaterializedCount - 1)
            }
            if status != noErr {
                if firstError == nil {
                    firstError = .callbackDecodeFailed(sampleIndex: sampleIndex, status: status)
                }
                lock.unlock()
                return
            }
            if !isExpected {
                // Non-materialized reference frame decoded with DoNotOutputFrame.
                lock.unlock()
                return
            }
            guard !infoFlags.contains(.frameDropped), let imageBuffer else {
                if firstError == nil {
                    firstError = .missingPixelBuffer(sampleIndex: sampleIndex)
                }
                lock.unlock()
                return
            }
            lock.unlock()

            // Validate pixel buffer format and propagate missing color/aperture attachments
            // from CMVideoFormatDescription so MediaDecoder.withNV12 matches AVAssetReader.
            let pixelFormat = CVPixelBufferGetPixelFormatType(imageBuffer)
            guard (pixelFormat == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                   || pixelFormat == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
                  CVPixelBufferGetPlaneCount(imageBuffer) == 2 else {
                recordError(.unsupportedPixelBufferFormat(pixelFormat))
                return
            }

            if CVBufferCopyAttachment(imageBuffer, kCVImageBufferYCbCrMatrixKey, nil) == nil,
               let matrix = formatYCbCrMatrix {
                CVBufferSetAttachment(imageBuffer, kCVImageBufferYCbCrMatrixKey, matrix, .shouldPropagate)
            }
            if let finalMatrix = CVBufferCopyAttachment(imageBuffer, kCVImageBufferYCbCrMatrixKey, nil),
               !VideoToolboxDecoder.isSupportedYCbCrMatrix(finalMatrix) {
                recordError(.unsupportedColorMatrix)
                return
            }

            if CVBufferCopyAttachment(imageBuffer, kCVImageBufferCleanApertureKey, nil) == nil,
               let cleanAperture = formatCleanAperture {
                CVBufferSetAttachment(
                    imageBuffer,
                    kCVImageBufferCleanApertureKey,
                    cleanAperture,
                    .shouldPropagate
                )
            }
            let bounds = CGRect(
                x: 0,
                y: 0,
                width: CVPixelBufferGetWidth(imageBuffer),
                height: CVPixelBufferGetHeight(imageBuffer)
            )
            let cleanRect = CVImageBufferGetCleanRect(imageBuffer).intersection(bounds)
            guard !cleanRect.isNull, cleanRect.width >= 1, cleanRect.height >= 1 else {
                recordError(.invalidCleanAperture)
                return
            }

            if CVBufferCopyAttachment(imageBuffer, kCVImageBufferColorPrimariesKey, nil) == nil,
               let primaries = formatColorPrimaries {
                CVBufferSetAttachment(imageBuffer, kCVImageBufferColorPrimariesKey, primaries, .shouldPropagate)
            }
            if CVBufferCopyAttachment(imageBuffer, kCVImageBufferTransferFunctionKey, nil) == nil,
               let transfer = formatTransferFunction {
                CVBufferSetAttachment(imageBuffer, kCVImageBufferTransferFunctionKey, transfer, .shouldPropagate)
            }

            lock.lock()
            if !discarding {
                readyBuffers[sampleIndex] = imageBuffer
            }
            lock.unlock()
        }

        private func recordError(_ error: VideoToolboxDecoderError) {
            lock.lock()
            if !discarding && firstError == nil {
                firstError = error
            }
            lock.unlock()
        }
    }
}

private let videoToolboxOutputCallback: VTDecompressionOutputCallback = {
    (
        decompressionOutputRefCon: UnsafeMutableRawPointer?,
        sourceFrameRefCon: UnsafeMutableRawPointer?,
        status: OSStatus,
        infoFlags: VTDecodeInfoFlags,
        imageBuffer: CVImageBuffer?,
        _: CMTime,
        _: CMTime
    ) in
    guard let decompressionOutputRefCon else { return }
    let state = Unmanaged<VideoToolboxDecoder.CallbackState>
        .fromOpaque(decompressionOutputRefCon)
        .takeUnretainedValue()
    state.handleOutput(
        sourceFrameRefCon: sourceFrameRefCon,
        status: status,
        infoFlags: infoFlags,
        imageBuffer: imageBuffer
    )
}
