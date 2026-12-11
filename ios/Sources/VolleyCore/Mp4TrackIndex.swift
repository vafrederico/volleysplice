import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

public enum Mp4ReaderError: Error, Equatable, Sendable {
    case openFailed(Int32)
    case statFailed(Int32)
    case readFailed(Int32)
    case unexpectedEOF
    case invalidOffset
    case invalidLength
    case closed
}

/// Thread-safe read-only POSIX file descriptor wrapper for lock-free positional `pread`.
///
/// Multiple `Mp4BufferedReader` instances (e.g., parallel decode workers) may share a single
/// `Mp4FileDescriptor` safely because POSIX `pread` never mutates the file offset and the
/// underlying descriptor is closed only in `deinit` after all references are released.
public final class Mp4FileDescriptor: @unchecked Sendable {
    public let fileDescriptor: Int32
    public let fileSize: UInt64

    public convenience init(url: URL) throws {
        try self.init(path: url.path)
    }

    public init(path: String) throws {
        #if canImport(Darwin) || canImport(Glibc)
        let fd: Int32 = path.withCString { cPath in
            #if canImport(Darwin)
            return Darwin.open(cPath, O_RDONLY)
            #else
            return Glibc.open(cPath, O_RDONLY)
            #endif
        }
        guard fd >= 0 else {
            throw Mp4ReaderError.openFailed(errno)
        }
        var st = stat()
        #if canImport(Darwin)
        let statResult = Darwin.fstat(fd, &st)
        #else
        let statResult = Glibc.fstat(fd, &st)
        #endif
        if statResult != 0 {
            let err = errno
            #if canImport(Darwin)
            _ = Darwin.close(fd)
            #else
            _ = Glibc.close(fd)
            #endif
            throw Mp4ReaderError.statFailed(err)
        }
        self.fileDescriptor = fd
        self.fileSize = st.st_size > 0 ? UInt64(st.st_size) : 0
        #else
        throw Mp4ReaderError.openFailed(-1)
        #endif
    }

    deinit {
        #if canImport(Darwin)
        _ = Darwin.close(fileDescriptor)
        #elseif canImport(Glibc)
        _ = Glibc.close(fileDescriptor)
        #endif
    }

    fileprivate func preadExact(
        destination: UnsafeMutableRawPointer,
        count: Int,
        offset: UInt64
    ) throws {
        guard count >= 0 else { throw Mp4ReaderError.invalidLength }
        if count == 0 { return }
        #if canImport(Darwin) || canImport(Glibc)
        var totalRead = 0
        while totalRead < count {
            let (currentOffset, overflow) = offset.addingReportingOverflow(UInt64(totalRead))
            guard !overflow, currentOffset <= UInt64(Int64.max) else {
                throw Mp4ReaderError.invalidOffset
            }
            #if canImport(Darwin)
            let n = Darwin.pread(
                fileDescriptor,
                destination.advanced(by: totalRead),
                count - totalRead,
                off_t(currentOffset)
            )
            #else
            let n = Glibc.pread(
                fileDescriptor,
                destination.advanced(by: totalRead),
                count - totalRead,
                off_t(currentOffset)
            )
            #endif
            if n > 0 {
                totalRead += n
            } else if n == 0 {
                throw Mp4ReaderError.unexpectedEOF
            } else {
                if errno == EINTR { continue }
                throw Mp4ReaderError.readFailed(errno)
            }
        }
        #else
        throw Mp4ReaderError.readFailed(-1)
        #endif
    }

    fileprivate func preadUpTo(
        destination: UnsafeMutableRawPointer,
        maxCount: Int,
        offset: UInt64
    ) throws -> Int {
        guard maxCount >= 0 else { throw Mp4ReaderError.invalidLength }
        if maxCount == 0 { return 0 }
        #if canImport(Darwin) || canImport(Glibc)
        var totalRead = 0
        while totalRead < maxCount {
            let (currentOffset, overflow) = offset.addingReportingOverflow(UInt64(totalRead))
            guard !overflow, currentOffset <= UInt64(Int64.max) else {
                break
            }
            #if canImport(Darwin)
            let n = Darwin.pread(
                fileDescriptor,
                destination.advanced(by: totalRead),
                maxCount - totalRead,
                off_t(currentOffset)
            )
            #else
            let n = Glibc.pread(
                fileDescriptor,
                destination.advanced(by: totalRead),
                maxCount - totalRead,
                off_t(currentOffset)
            )
            #endif
            if n > 0 {
                totalRead += n
            } else if n == 0 {
                break
            } else {
                if errno == EINTR { continue }
                throw Mp4ReaderError.readFailed(errno)
            }
        }
        return totalRead
        #else
        throw Mp4ReaderError.readFailed(-1)
        #endif
    }
}

/// Reusable 1 MiB positional buffered reader over a POSIX file descriptor.
///
/// Designed to be owned per worker thread (optionally sharing one `Mp4FileDescriptor` across
/// parallel workers) with zero `FileHandle` lock contention and minimal syscalls.
public final class Mp4BufferedReader {
    public static let defaultBufferSize = 1024 * 1024 // 1 MiB

    private var descriptor: Mp4FileDescriptor?
    private let bufferSize: Int
    private var cacheBuffer: UnsafeMutableRawBufferPointer
    private var largeBuffer: UnsafeMutableRawBufferPointer?
    private var cacheFileOffset: UInt64 = 0
    private var cacheValidLength: Int = 0
    private var hasCache = false

    public convenience init(url: URL, bufferSize: Int = Mp4BufferedReader.defaultBufferSize) throws {
        let fd = try Mp4FileDescriptor(url: url)
        self.init(descriptor: fd, bufferSize: bufferSize)
    }

    public convenience init(path: String, bufferSize: Int = Mp4BufferedReader.defaultBufferSize) throws {
        let fd = try Mp4FileDescriptor(path: path)
        self.init(descriptor: fd, bufferSize: bufferSize)
    }

    public init(descriptor: Mp4FileDescriptor, bufferSize: Int = Mp4BufferedReader.defaultBufferSize) {
        let effectiveSize = max(4096, bufferSize)
        self.descriptor = descriptor
        self.bufferSize = effectiveSize
        self.cacheBuffer = UnsafeMutableRawBufferPointer.allocate(byteCount: effectiveSize, alignment: 64)
    }

    deinit {
        close()
        cacheBuffer.deallocate()
        largeBuffer?.deallocate()
    }

    public func close() {
        descriptor = nil
        hasCache = false
        cacheValidLength = 0
    }

    /// Invokes `body` with a zero-copy view of `[offset, offset + length)` inside the reusable buffer.
    public func withSampleBytes<R>(
        offset: UInt64,
        length: Int,
        _ body: (UnsafeRawBufferPointer) throws -> R
    ) throws -> R {
        guard length >= 0 else { throw Mp4ReaderError.invalidLength }
        guard let descriptor else { throw Mp4ReaderError.closed }
        if length == 0 {
            return try body(UnsafeRawBufferPointer(start: nil, count: 0))
        }
        if length <= bufferSize {
            let rel = try ensureCached(descriptor: descriptor, offset: offset, length: length)
            let base = cacheBuffer.baseAddress!.advanced(by: rel)
            return try body(UnsafeRawBufferPointer(start: base, count: length))
        }
        let large = ensureLargeBuffer(capacity: length)
        try copyBytesInternal(
            descriptor: descriptor,
            offset: offset,
            length: length,
            destination: large.baseAddress!
        )
        return try body(UnsafeRawBufferPointer(start: large.baseAddress, count: length))
    }

    /// Copies exact sample bytes `[offset, offset + length)` directly into `destination`.
    public func copyBytes(
        offset: UInt64,
        length: Int,
        into destination: UnsafeMutableRawPointer
    ) throws {
        guard length >= 0 else { throw Mp4ReaderError.invalidLength }
        guard let descriptor else { throw Mp4ReaderError.closed }
        if length == 0 { return }
        try copyBytesInternal(
            descriptor: descriptor,
            offset: offset,
            length: length,
            destination: destination
        )
    }

    /// Reads `[offset, offset + length)` into a newly allocated `Data` buffer.
    public func readSampleData(offset: UInt64, length: Int) throws -> Data {
        guard length >= 0 else { throw Mp4ReaderError.invalidLength }
        if length == 0 { return Data() }
        var data = Data(count: length)
        try data.withUnsafeMutableBytes { raw in
            try copyBytes(offset: offset, length: length, into: raw.baseAddress!)
        }
        return data
    }

    /// Classifies whether `sampleIndex` is a guaranteed disposable non-reference frame.
    /// Uses zero-allocation cache views for normal samples and streaming NALU-header peeks for
    /// oversized samples (> bufferSize).
    public func isSampleDisposableNonReference(
        track: Mp4TrackIndex.TrackIndex,
        sampleIndex: Int
    ) throws -> Bool {
        try classifySample(track: track, sampleIndex: sampleIndex, wantIdr: false)
    }

    /// Classifies whether `sampleIndex` is a closed-GOP IDR frame (AVC type 5; HEVC type 19/20).
    public func isSampleIdr(
        track: Mp4TrackIndex.TrackIndex,
        sampleIndex: Int
    ) throws -> Bool {
        try classifySample(track: track, sampleIndex: sampleIndex, wantIdr: true)
    }

    private func classifySample(
        track: Mp4TrackIndex.TrackIndex,
        sampleIndex: Int,
        wantIdr: Bool
    ) throws -> Bool {
        guard let descriptor else { throw Mp4ReaderError.closed }
        guard sampleIndex >= 0,
              sampleIndex < track.sampleCount,
              track.naluLengthSize >= 1,
              track.naluLengthSize <= 4,
              track.codec != .unknown else {
            return false
        }
        let rawSize = Int(track.sizes[sampleIndex])
        if rawSize <= 0 {
            return false
        }
        let fileOffset = track.offsets[sampleIndex]
        let naluLengthSize = track.naluLengthSize

        if rawSize <= bufferSize {
            let rel = try ensureCached(descriptor: descriptor, offset: fileOffset, length: rawSize)
            let view = UnsafeRawBufferPointer(start: cacheBuffer.baseAddress!.advanced(by: rel), count: rawSize)
            return wantIdr
                ? BitstreamFrameClassifier.isIdrLengthPrefixed(
                    codec: track.codec,
                    data: view,
                    offset: 0,
                    length: rawSize,
                    naluLengthSize: naluLengthSize
                )
                : BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                    codec: track.codec,
                    data: view,
                    offset: 0,
                    length: rawSize,
                    naluLengthSize: naluLengthSize
                )
        }

        // Streaming NALU-header peek for oversized (> 1 MiB) samples without scratch heap allocation.
        let minHeader = BitstreamFrameClassifier.headerSize(for: track.codec)
        var peek: (UInt8, UInt8, UInt8, UInt8) = (0, 0, 0, 0)
        var pos = fileOffset
        let (end, overflow) = fileOffset.addingReportingOverflow(UInt64(rawSize))
        guard !overflow else { return false }
        var vclCount = 0

        while pos < end {
            if end - pos < UInt64(naluLengthSize) { return false }
            let nalLen: UInt64 = try withUnsafeMutableBytes(of: &peek) { raw in
                try descriptor.preadExact(destination: raw.baseAddress!, count: naluLengthSize, offset: pos)
                return BitstreamFrameClassifier.readUnsignedBigEndian(
                    UnsafeRawBufferPointer(raw),
                    offset: 0,
                    byteCount: naluLengthSize
                )
            }
            pos += UInt64(naluLengthSize)
            if nalLen > end - pos { return false }
            if nalLen == 0 { continue }
            if nalLen < UInt64(minHeader) { return false }
            let (b0, b1): (UInt8, UInt8) = try withUnsafeMutableBytes(of: &peek) { raw in
                try descriptor.preadExact(destination: raw.baseAddress!, count: minHeader, offset: pos)
                let first = raw[0]
                let second: UInt8 = minHeader == 2 ? raw[1] : 0
                return (first, second)
            }
            switch BitstreamFrameClassifier.classifyNaluHeader(
                codec: track.codec,
                b0: b0,
                b1: b1,
                wantIdr: wantIdr
            ) {
            case .reject:
                return false
            case .nonVclOk:
                break
            case .vclMatch:
                vclCount += 1
            }
            pos += nalLen
        }
        return vclCount > 0
    }

    private func ensureCached(
        descriptor: Mp4FileDescriptor,
        offset: UInt64,
        length: Int
    ) throws -> Int {
        if hasCache && offset >= cacheFileOffset {
            let rel = offset - cacheFileOffset
            if rel <= UInt64(cacheValidLength) && Int(rel) <= cacheValidLength - length {
                return Int(rel)
            }
        }

        let basePtr = cacheBuffer.baseAddress!
        var keep = 0
        if hasCache && offset >= cacheFileOffset {
            let rel = offset - cacheFileOffset
            if rel < UInt64(cacheValidLength) {
                keep = cacheValidLength - Int(rel)
                memmove(basePtr, basePtr.advanced(by: Int(rel)), keep)
            }
        }

        let filled = try descriptor.preadUpTo(
            destination: basePtr.advanced(by: keep),
            maxCount: bufferSize - keep,
            offset: offset + UInt64(keep)
        )
        cacheFileOffset = offset
        cacheValidLength = keep + filled
        hasCache = true
        guard cacheValidLength >= length else {
            throw Mp4ReaderError.unexpectedEOF
        }
        return 0
    }

    private func copyBytesInternal(
        descriptor: Mp4FileDescriptor,
        offset: UInt64,
        length: Int,
        destination: UnsafeMutableRawPointer
    ) throws {
        if length <= bufferSize {
            let rel = try ensureCached(descriptor: descriptor, offset: offset, length: length)
            memcpy(destination, cacheBuffer.baseAddress!.advanced(by: rel), length)
            return
        }

        var copied = 0
        if hasCache && offset >= cacheFileOffset {
            let rel = offset - cacheFileOffset
            if rel < UInt64(cacheValidLength) {
                copied = min(length, cacheValidLength - Int(rel))
                memcpy(destination, cacheBuffer.baseAddress!.advanced(by: Int(rel)), copied)
            }
        }
        let remaining = length - copied
        if remaining > 0 {
            try descriptor.preadExact(
                destination: destination.advanced(by: copied),
                count: remaining,
                offset: offset + UInt64(copied)
            )
        }
    }

    private func ensureLargeBuffer(capacity: Int) -> UnsafeMutableRawBufferPointer {
        if let existing = largeBuffer, existing.count >= capacity {
            return existing
        }
        largeBuffer?.deallocate()
        let allocated = UnsafeMutableRawBufferPointer.allocate(byteCount: capacity, alignment: 64)
        largeBuffer = allocated
        return allocated
    }
}

/// Fast, in-process ISO-BMFF (MP4/MOV) sample-table indexer.
///
/// Parses `moov`/`mvhd`/`trak`/`tkhd`/`edts`/`elst`/`mdia`/`mdhd`/`hdlr`/`minf`/`stbl`
/// (`stsd` + `avcC`/`hvcC`, `stts`, `ctts` v0 & v1, `stsc`, `stsz`/`stz2`, `stco`/`co64`, `stss`).
/// Fails closed (`nil`) on fragmented MP4 (`mvex`/`moof`), multiple sample descriptions,
/// encrypted tracks (`encv`/`enca`/`drmi`/`sinf`/`saiz`/`saio`/`senc`), unsupported edit lists,
/// or malformed/truncated sample tables.
public enum Mp4TrackIndex {
    private static let maxMoovBytes = 64 * 1024 * 1024
    private static let maxSampleCount = 20_000_000

    private static let boxMoov = fourCC("moov")
    private static let boxMoof = fourCC("moof")
    private static let boxMvex = fourCC("mvex")
    private static let boxMvhd = fourCC("mvhd")
    private static let boxTrak = fourCC("trak")
    private static let boxTkhd = fourCC("tkhd")
    private static let boxEdts = fourCC("edts")
    private static let boxElst = fourCC("elst")
    private static let boxMdia = fourCC("mdia")
    private static let boxMdhd = fourCC("mdhd")
    private static let boxHdlr = fourCC("hdlr")
    private static let boxMinf = fourCC("minf")
    private static let boxStbl = fourCC("stbl")
    private static let boxStsd = fourCC("stsd")
    private static let boxStts = fourCC("stts")
    private static let boxCtts = fourCC("ctts")
    private static let boxStsc = fourCC("stsc")
    private static let boxStsz = fourCC("stsz")
    private static let boxStz2 = fourCC("stz2")
    private static let boxStco = fourCC("stco")
    private static let boxCo64 = fourCC("co64")
    private static let boxStss = fourCC("stss")
    private static let boxAvcC = fourCC("avcC")
    private static let boxHvcC = fourCC("hvcC")
    private static let boxSinf = fourCC("sinf")
    private static let boxSaiz = fourCC("saiz")
    private static let boxSaio = fourCC("saio")
    private static let boxSenc = fourCC("senc")

    private static let handlerVide = fourCC("vide")
    private static let handlerSoun = fourCC("soun")

    public static let codecAvc1 = fourCC("avc1")
    public static let codecAvc3 = fourCC("avc3")
    public static let codecHvc1 = fourCC("hvc1")
    public static let codecHev1 = fourCC("hev1")
    public static let codecDvh1 = fourCC("dvh1")
    public static let codecDvhe = fourCC("dvhe")
    public static let codecMp4a = fourCC("mp4a")
    private static let codecEncv = fourCC("encv")
    private static let codecEnca = fourCC("enca")
    private static let codecDrmi = fourCC("drmi")

    private static let fixedPointOne: Int32 = 0x0001_0000

    public struct ContainerIndex: Sendable {
        public let videoTrack: TrackIndex?
        public let audioTrack: TrackIndex?

        public init(videoTrack: TrackIndex?, audioTrack: TrackIndex?) {
            self.videoTrack = videoTrack
            self.audioTrack = audioTrack
        }
    }

    public struct TrackIndex: Sendable {
        public let sampleCount: Int
        public let offsets: [UInt64]
        public let sizes: [UInt32]
        public let dtsTicks: [Int64]
        public let ptsTicks: [Int64]
        public let durationsTicks: [Int64]
        /// Exact `Double(ptsTicks[i]) / Double(mediaTimescale)`, matching `CMTime(value: ptsTicks[i], timescale: mediaTimescale).seconds`.
        public let ptsSeconds: [Double]
        /// Sorted presentation times in seconds (for video tracks; empty for audio).
        public let sortedPresentationTimes: [Double]
        public let mediaTimescale: Int32
        public let movieTimescale: UInt32
        /// `nil` means `stss` was absent and every sample is a sync sample.
        public let syncFlags: [Bool]?
        /// Sorted 0-based sync sample indices (all indices for video when `stss` is absent).
        public let syncSampleIndices: [Int]
        /// Sync sample indices `s` where every sample before `s` has `pts < pts[s]` and every sample at/after `s` has `pts >= pts[s]`.
        public let cleanClosedGopCutIndices: [Int]
        public let codec: BitstreamFrameClassifier.CodecKind
        public let codecFourCC: UInt32
        public let mimeType: String
        public let naluLengthSize: Int
        public let hasEditList: Bool
        public let hasNegativePresentationTime: Bool
        public let editSegmentEndSeconds: Double?

        private let syncPtsMonotonic: Bool

        public init(
            offsets: [UInt64],
            sizes: [UInt32],
            dtsTicks: [Int64],
            ptsTicks: [Int64],
            durationsTicks: [Int64],
            ptsSeconds: [Double],
            sortedPresentationTimes: [Double],
            mediaTimescale: Int32,
            movieTimescale: UInt32,
            syncFlags: [Bool]?,
            syncSampleIndices: [Int],
            cleanClosedGopCutIndices: [Int],
            codec: BitstreamFrameClassifier.CodecKind,
            codecFourCC: UInt32,
            mimeType: String,
            naluLengthSize: Int,
            hasEditList: Bool,
            hasNegativePresentationTime: Bool,
            editSegmentEndSeconds: Double?
        ) {
            self.sampleCount = ptsTicks.count
            self.offsets = offsets
            self.sizes = sizes
            self.dtsTicks = dtsTicks
            self.ptsTicks = ptsTicks
            self.durationsTicks = durationsTicks
            self.ptsSeconds = ptsSeconds
            self.sortedPresentationTimes = sortedPresentationTimes
            self.mediaTimescale = mediaTimescale
            self.movieTimescale = movieTimescale
            self.syncFlags = syncFlags
            self.syncSampleIndices = syncSampleIndices
            self.cleanClosedGopCutIndices = cleanClosedGopCutIndices
            self.codec = codec
            self.codecFourCC = codecFourCC
            self.mimeType = mimeType
            self.naluLengthSize = naluLengthSize
            self.hasEditList = hasEditList
            self.hasNegativePresentationTime = hasNegativePresentationTime
            self.editSegmentEndSeconds = editSegmentEndSeconds

            var monotonic = true
            if syncFlags == nil {
                if ptsTicks.count > 1 {
                    for i in 1..<ptsTicks.count where ptsTicks[i] < ptsTicks[i - 1] {
                        monotonic = false
                        break
                    }
                }
            } else if syncSampleIndices.count > 1 {
                for i in 1..<syncSampleIndices.count {
                    if ptsTicks[syncSampleIndices[i]] < ptsTicks[syncSampleIndices[i - 1]] {
                        monotonic = false
                        break
                    }
                }
            }
            self.syncPtsMonotonic = monotonic
        }

        public func isSyncSample(_ index: Int) -> Bool {
            guard index >= 0 && index < sampleCount else { return false }
            guard let syncFlags else { return true }
            return syncFlags[index]
        }

        /// Returns the latest sync sample index with `ptsTicks[idx] <= targetTicks`, or `0` if none.
        public func findPreviousSyncIndex(forPtsTicks targetTicks: Int64) -> Int {
            guard sampleCount > 0 else { return 0 }
            if syncFlags == nil {
                if syncPtsMonotonic {
                    if ptsTicks[0] > targetTicks { return 0 }
                    var lo = 0
                    var hi = sampleCount - 1
                    while lo < hi {
                        let mid = (lo + hi + 1) >> 1
                        if ptsTicks[mid] <= targetTicks { lo = mid }
                        else { hi = mid - 1 }
                    }
                    return lo
                }
                for i in stride(from: sampleCount - 1, through: 0, by: -1) where ptsTicks[i] <= targetTicks {
                    return i
                }
                return 0
            }
            guard !syncSampleIndices.isEmpty else { return 0 }
            if syncPtsMonotonic {
                if ptsTicks[syncSampleIndices[0]] > targetTicks { return 0 }
                var lo = 0
                var hi = syncSampleIndices.count - 1
                while lo < hi {
                    let mid = (lo + hi + 1) >> 1
                    if ptsTicks[syncSampleIndices[mid]] <= targetTicks { lo = mid }
                    else { hi = mid - 1 }
                }
                return syncSampleIndices[lo]
            }
            for k in stride(from: syncSampleIndices.count - 1, through: 0, by: -1) {
                let idx = syncSampleIndices[k]
                if ptsTicks[idx] <= targetTicks { return idx }
            }
            return 0
        }

        /// Returns the latest sync sample index with `ptsSeconds[idx] <= targetSeconds`, or `0` if none.
        public func findPreviousSyncIndex(forPresentationTime targetSeconds: Double) -> Int {
            guard sampleCount > 0, targetSeconds.isFinite else { return 0 }
            if syncFlags == nil {
                if syncPtsMonotonic {
                    if ptsSeconds[0] > targetSeconds { return 0 }
                    var lo = 0
                    var hi = sampleCount - 1
                    while lo < hi {
                        let mid = (lo + hi + 1) >> 1
                        if ptsSeconds[mid] <= targetSeconds { lo = mid }
                        else { hi = mid - 1 }
                    }
                    return lo
                }
                for i in stride(from: sampleCount - 1, through: 0, by: -1) where ptsSeconds[i] <= targetSeconds {
                    return i
                }
                return 0
            }
            guard !syncSampleIndices.isEmpty else { return 0 }
            if syncPtsMonotonic {
                if ptsSeconds[syncSampleIndices[0]] > targetSeconds { return 0 }
                var lo = 0
                var hi = syncSampleIndices.count - 1
                while lo < hi {
                    let mid = (lo + hi + 1) >> 1
                    if ptsSeconds[syncSampleIndices[mid]] <= targetSeconds { lo = mid }
                    else { hi = mid - 1 }
                }
                return syncSampleIndices[lo]
            }
            for k in stride(from: syncSampleIndices.count - 1, through: 0, by: -1) {
                let idx = syncSampleIndices[k]
                if ptsSeconds[idx] <= targetSeconds { return idx }
            }
            return 0
        }

        /// Computes sync sample indices where every prior sample has strictly smaller PTS and
        /// every subsequent sample has PTS >= sync PTS.
        public static func computeCleanClosedGopCutIndices(
            ptsTicks: [Int64],
            syncSampleIndices: [Int]
        ) -> [Int] {
            let n = ptsTicks.count
            guard n > 0, !syncSampleIndices.isEmpty else { return [] }
            let sortedSyncs: [Int]
            if zip(syncSampleIndices, syncSampleIndices.dropFirst()).allSatisfy({ $0.0 < $0.1 }) {
                sortedSyncs = syncSampleIndices
            } else {
                var unique: [Int] = []
                for idx in syncSampleIndices.sorted() where idx >= 0 && idx < n && unique.last != idx {
                    unique.append(idx)
                }
                sortedSyncs = unique
            }
            var suffixMin = [Int64](repeating: Int64.max, count: n)
            var minSoFar = Int64.max
            for i in stride(from: n - 1, through: 0, by: -1) {
                if ptsTicks[i] < minSoFar { minSoFar = ptsTicks[i] }
                suffixMin[i] = minSoFar
            }

            var result: [Int] = []
            result.reserveCapacity(sortedSyncs.count)
            var prefixMax = Int64.min
            var syncPtr = 0
            for i in 0..<n where syncPtr < sortedSyncs.count {
                while syncPtr < sortedSyncs.count && sortedSyncs[syncPtr] < i {
                    syncPtr += 1
                }
                if syncPtr < sortedSyncs.count && i == sortedSyncs[syncPtr] {
                    let pts = ptsTicks[i]
                    if (i == 0 || prefixMax < pts) && suffixMin[i] >= pts {
                        result.append(i)
                    }
                    syncPtr += 1
                }
                if ptsTicks[i] > prefixMax { prefixMax = ptsTicks[i] }
            }
            return result
        }

        /// Convenience overload for `Double` presentation timestamps.
        public static func computeCleanClosedGopCutIndices(
            ptsSeconds: [Double],
            syncSampleIndices: [Int]
        ) -> [Int] {
            let n = ptsSeconds.count
            guard n > 0, !syncSampleIndices.isEmpty else { return [] }
            let sortedSyncs: [Int]
            if zip(syncSampleIndices, syncSampleIndices.dropFirst()).allSatisfy({ $0.0 < $0.1 }) {
                sortedSyncs = syncSampleIndices
            } else {
                var unique: [Int] = []
                for idx in syncSampleIndices.sorted() where idx >= 0 && idx < n && unique.last != idx {
                    unique.append(idx)
                }
                sortedSyncs = unique
            }
            var suffixMin = [Double](repeating: .infinity, count: n)
            var minSoFar = Double.infinity
            for i in stride(from: n - 1, through: 0, by: -1) {
                if ptsSeconds[i] < minSoFar { minSoFar = ptsSeconds[i] }
                suffixMin[i] = minSoFar
            }

            var result: [Int] = []
            result.reserveCapacity(sortedSyncs.count)
            var prefixMax = -Double.infinity
            var syncPtr = 0
            for i in 0..<n where syncPtr < sortedSyncs.count {
                while syncPtr < sortedSyncs.count && sortedSyncs[syncPtr] < i {
                    syncPtr += 1
                }
                if syncPtr < sortedSyncs.count && i == sortedSyncs[syncPtr] {
                    let pts = ptsSeconds[i]
                    if (i == 0 || prefixMax < pts) && suffixMin[i] >= pts {
                        result.append(i)
                    }
                    syncPtr += 1
                }
                if ptsSeconds[i] > prefixMax { prefixMax = ptsSeconds[i] }
            }
            return result
        }
    }

    // MARK: - Public parse entry points

    public static func parseVideoTrack(url: URL) -> TrackIndex? {
        parse(url: url, wantVideo: true, wantAudio: false)?.videoTrack
    }

    public static func parse(
        url: URL,
        wantVideo: Bool = true,
        wantAudio: Bool = false
    ) -> ContainerIndex? {
        parse(path: url.path, baseOffset: 0, length: nil, wantVideo: wantVideo, wantAudio: wantAudio)
    }

    public static func parse(
        path: String,
        baseOffset: UInt64 = 0,
        length: UInt64? = nil,
        wantVideo: Bool = true,
        wantAudio: Bool = false
    ) -> ContainerIndex? {
        guard let descriptor = try? Mp4FileDescriptor(path: path) else { return nil }
        return parse(
            descriptor: descriptor,
            baseOffset: baseOffset,
            length: length,
            wantVideo: wantVideo,
            wantAudio: wantAudio
        )
    }

    public static func parse(
        descriptor: Mp4FileDescriptor,
        baseOffset: UInt64 = 0,
        length: UInt64? = nil,
        wantVideo: Bool = true,
        wantAudio: Bool = false
    ) -> ContainerIndex? {
        guard wantVideo || wantAudio else { return nil }
        let fileSize = descriptor.fileSize
        guard baseOffset < fileSize else { return nil }
        let effectiveEnd: UInt64
        if let length {
            guard length > 0, length <= fileSize - baseOffset else { return nil }
            effectiveEnd = baseOffset + length
        } else {
            effectiveEnd = fileSize
        }
        guard effectiveEnd - baseOffset >= 8 else { return nil }

        var headerBytes = [UInt8](repeating: 0, count: 16)
        var pos = baseOffset
        var moovPayloadStart: UInt64?
        var moovPayloadLen: UInt64 = 0

        while pos < effectiveEnd {
            if effectiveEnd - pos < 8 { return nil }
            let okHeader: Bool = (try? headerBytes.withUnsafeMutableBytes { raw in
                try descriptor.preadExact(destination: raw.baseAddress!, count: 8, offset: pos)
                return true
            }) ?? false
            if !okHeader { return nil }

            let rawSize = UInt64(readUInt32(headerBytes, 0))
            let type = readUInt32(headerBytes, 4)
            var headerSize: UInt64 = 8
            let boxSize: UInt64
            if rawSize == 0 {
                boxSize = effectiveEnd - pos
            } else if rawSize == 1 {
                if effectiveEnd - pos < 16 { return nil }
                let okLarge: Bool = (try? headerBytes.withUnsafeMutableBytes { raw in
                    try descriptor.preadExact(destination: raw.baseAddress!.advanced(by: 8), count: 8, offset: pos + 8)
                    return true
                }) ?? false
                if !okLarge { return nil }
                let largeSize = readUInt64(headerBytes, 8)
                guard largeSize >= 16 else { return nil }
                boxSize = largeSize
                headerSize = 16
            } else if rawSize >= 8 {
                boxSize = rawSize
            } else {
                return nil
            }
            guard boxSize <= effectiveEnd - pos else { return nil }

            if type == boxMoof {
                return nil // fragmented MP4
            } else if type == boxMoov {
                if moovPayloadStart != nil { return nil } // duplicate moov
                moovPayloadStart = pos + headerSize
                moovPayloadLen = boxSize - headerSize
            }
            pos += boxSize
        }

        guard let payloadStart = moovPayloadStart,
              moovPayloadLen > 0,
              moovPayloadLen <= UInt64(maxMoovBytes) else {
            return nil
        }

        var moov = [UInt8](repeating: 0, count: Int(moovPayloadLen))
        let okMoov: Bool = (try? moov.withUnsafeMutableBytes { raw in
            try descriptor.preadExact(destination: raw.baseAddress!, count: Int(moovPayloadLen), offset: payloadStart)
            return true
        }) ?? false
        guard okMoov else { return nil }

        return moov.withUnsafeBytes { raw in
            parseMoov(raw, baseOffset: baseOffset, effectiveEnd: effectiveEnd, wantVideo: wantVideo, wantAudio: wantAudio)
        }
    }

    public static func parse(
        data: Data,
        wantVideo: Bool = true,
        wantAudio: Bool = false
    ) -> ContainerIndex? {
        data.withUnsafeBytes { raw in
            parse(bytes: raw, wantVideo: wantVideo, wantAudio: wantAudio)
        }
    }

    public static func parse(
        bytes: UnsafeRawBufferPointer,
        wantVideo: Bool = true,
        wantAudio: Bool = false
    ) -> ContainerIndex? {
        guard wantVideo || wantAudio, bytes.count >= 8 else { return nil }
        let totalEnd = bytes.count
        var pos = 0
        var moovStart: Int?
        var moovEnd = 0

        while pos < totalEnd {
            guard let box = readMemBox(bytes, pos: pos, limit: totalEnd) else { return nil }
            if box.type == boxMoof {
                return nil // fragmented MP4
            } else if box.type == boxMoov {
                if moovStart != nil { return nil }
                moovStart = box.payloadStart
                moovEnd = box.boxEnd
            }
            pos = box.boxEnd
        }

        guard let start = moovStart,
              moovEnd > start,
              moovEnd - start <= maxMoovBytes else {
            return nil
        }

        let moovSlice = UnsafeRawBufferPointer(rebasing: bytes[start..<moovEnd])
        return parseMoov(
            moovSlice,
            baseOffset: 0,
            effectiveEnd: UInt64(totalEnd),
            wantVideo: wantVideo,
            wantAudio: wantAudio
        )
    }

    // MARK: - Box parsing internals

    private struct BoxHeader {
        let type: UInt32
        let payloadStart: Int
        let boxEnd: Int
    }

    private enum StblSlot: Int {
        case stts = 0
        case ctts = 1
        case stsc = 2
        case stsz = 3
        case stco = 4
        case stss = 5
    }

    private struct RawTrack {
        var seenTkhd = false
        var seenMdhd = false
        var seenStsd = false
        var seenElst = false
        var malformed = false
        var encrypted = false
        var unsupportedCodec = false
        var elstUnsupported = false

        var handlerType: UInt32 = 0
        var timescale: Int32 = 0
        var elstInitialEmptyEditMovieTicks: UInt64 = 0
        var elstShiftStartTicks: Int64 = 0
        var elstMediaSegmentDurationMovieTicks: UInt64 = 0

        var codec: BitstreamFrameClassifier.CodecKind = .unknown
        var codecFourCC: UInt32 = 0
        var mimeType: String = ""
        var naluLengthSize: Int = 0
        var stcoIs64 = false
        var stszIsStz2 = false

        var boxStart: [Int] = [-1, -1, -1, -1, -1, -1]
        var boxEnd: [Int] = [-1, -1, -1, -1, -1, -1]

        mutating func recordStbl(_ slot: StblSlot, _ box: BoxHeader) {
            if boxStart[slot.rawValue] >= 0 {
                malformed = true
            } else {
                boxStart[slot.rawValue] = box.payloadStart
                boxEnd[slot.rawValue] = box.boxEnd
            }
        }
    }

    private static func parseMoov(
        _ moov: UnsafeRawBufferPointer,
        baseOffset: UInt64,
        effectiveEnd: UInt64,
        wantVideo: Bool,
        wantAudio: Bool
    ) -> ContainerIndex? {
        var movieTimescale: UInt32 = 0
        var seenMvhd = false
        var tracks: [RawTrack] = []

        var pos = 0
        let end = moov.count
        while pos < end {
            guard let box = readMemBox(moov, pos: pos, limit: end) else { return nil }
            if box.type == boxMvex {
                return nil // fragmented MP4
            } else if box.type == boxMvhd {
                if seenMvhd { return nil }
                seenMvhd = true
                guard let ts = parseMvhdTimescale(moov, start: box.payloadStart, end: box.boxEnd) else {
                    return nil
                }
                movieTimescale = ts
            } else if box.type == boxTrak {
                guard let raw = parseTrak(moov, start: box.payloadStart, end: box.boxEnd) else {
                    return nil
                }
                if raw.encrypted { return nil }
                tracks.append(raw)
            }
            pos = box.boxEnd
        }

        guard seenMvhd, movieTimescale > 0 else { return nil }

        var videoTrack: TrackIndex?
        var audioTrack: TrackIndex?
        var seenVideo = false
        var seenAudio = false

        for raw in tracks {
            if raw.handlerType == handlerVide {
                if !wantVideo || seenVideo { continue }
                seenVideo = true
                if raw.unsupportedCodec { continue }
                guard let built = buildTrackIndex(
                    moov,
                    raw: raw,
                    movieTimescale: movieTimescale,
                    baseOffset: baseOffset,
                    effectiveEnd: effectiveEnd
                ) else {
                    return nil
                }
                videoTrack = built
            } else if raw.handlerType == handlerSoun {
                if !wantAudio || seenAudio { continue }
                seenAudio = true
                if raw.unsupportedCodec { continue }
                guard let built = buildTrackIndex(
                    moov,
                    raw: raw,
                    movieTimescale: movieTimescale,
                    baseOffset: baseOffset,
                    effectiveEnd: effectiveEnd
                ) else {
                    return nil
                }
                audioTrack = built
            }
        }

        guard videoTrack != nil || audioTrack != nil else { return nil }
        return ContainerIndex(videoTrack: videoTrack, audioTrack: audioTrack)
    }

    private static func parseMvhdTimescale(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int
    ) -> UInt32? {
        let len = end - start
        guard len >= 4 else { return nil }
        let version = data[start]
        let timescale: UInt32
        if version == 0 {
            guard len >= 96 else { return nil }
            timescale = readUInt32(data, start + 12)
        } else if version == 1 {
            guard len >= 108 else { return nil }
            timescale = readUInt32(data, start + 20)
        } else {
            return nil
        }
        return timescale > 0 ? timescale : nil
    }

    private static func parseTrak(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int
    ) -> RawTrack? {
        var track = RawTrack()
        var pos = start
        while pos < end {
            guard let box = readMemBox(data, pos: pos, limit: end) else { return nil }
            if box.type == boxTkhd {
                let len = box.boxEnd - box.payloadStart
                let version = len >= 4 ? Int(data[box.payloadStart]) : -1
                if (version == 0 && len >= 84) || (version == 1 && len >= 96) {
                    track.seenTkhd = true
                } else {
                    track.malformed = true
                }
            } else if box.type == boxEdts {
                parseEdts(data, start: box.payloadStart, end: box.boxEnd, track: &track)
            } else if box.type == boxMdia {
                parseMdia(data, start: box.payloadStart, end: box.boxEnd, track: &track)
            }
            if track.encrypted { return track }
            pos = box.boxEnd
        }
        return track
    }

    private static func parseEdts(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) {
        var pos = start
        while pos < end {
            guard let box = readMemBox(data, pos: pos, limit: end) else {
                track.malformed = true
                return
            }
            if box.type == boxElst {
                if track.seenElst {
                    track.elstUnsupported = true
                    return
                }
                track.seenElst = true
                parseElst(data, start: box.payloadStart, end: box.boxEnd, track: &track)
            }
            pos = box.boxEnd
        }
    }

    private static func parseElst(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) {
        let len = end - start
        guard len >= 8 else { track.malformed = true; return }
        let version = data[start]
        guard version == 0 || version == 1 else { track.elstUnsupported = true; return }
        let entryCountU32 = readUInt32(data, start + 4)
        let entrySize = version == 0 ? 12 : 20
        guard entryCountU32 <= 2 else { track.elstUnsupported = true; return }
        let entryCount = Int(entryCountU32)
        guard len - 8 >= entryCount * entrySize else { track.malformed = true; return }

        var p = start + 8
        var emptyEditPresent = false
        for i in 0..<entryCount {
            let segmentDuration: Int64
            let mediaTime: Int64
            let mediaRate: Int32
            if version == 0 {
                segmentDuration = Int64(readUInt32(data, p))
                mediaTime = Int64(readInt32(data, p + 4))
                mediaRate = readInt32(data, p + 8)
            } else {
                segmentDuration = readInt64(data, p)
                mediaTime = readInt64(data, p + 8)
                mediaRate = readInt32(data, p + 16)
            }
            p += entrySize

            if segmentDuration < 0 {
                track.elstUnsupported = true
                return
            }

            if i == 0 && mediaTime == -1 {
                if entryCount == 1 || (mediaRate != fixedPointOne && mediaRate != 0) {
                    track.elstUnsupported = true
                    return
                }
                emptyEditPresent = true
                track.elstInitialEmptyEditMovieTicks = UInt64(segmentDuration)
            } else if mediaTime >= 0
                && mediaRate == fixedPointOne
                && ((i == 0 && entryCount == 1) || (i == 1 && emptyEditPresent)) {
                track.elstShiftStartTicks = mediaTime
                track.elstMediaSegmentDurationMovieTicks = UInt64(segmentDuration)
            } else {
                track.elstUnsupported = true
                return
            }
        }
    }

    private static func parseMdia(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) {
        var minfStart = -1
        var minfEnd = -1
        var pos = start
        while pos < end {
            guard let box = readMemBox(data, pos: pos, limit: end) else {
                track.malformed = true
                return
            }
            if box.type == boxMdhd {
                if !parseMdhd(data, start: box.payloadStart, end: box.boxEnd, track: &track) {
                    track.malformed = true
                }
            } else if box.type == boxHdlr {
                if box.boxEnd - box.payloadStart < 24 {
                    track.malformed = true
                } else {
                    track.handlerType = readUInt32(data, box.payloadStart + 8)
                }
            } else if box.type == boxMinf {
                minfStart = box.payloadStart
                minfEnd = box.boxEnd
            }
            pos = box.boxEnd
        }
        if (track.handlerType == handlerVide || track.handlerType == handlerSoun) && minfStart >= 0 {
            parseMinf(data, start: minfStart, end: minfEnd, track: &track)
        }
    }

    private static func parseMdhd(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) -> Bool {
        let len = end - start
        guard len >= 4 else { return false }
        let version = data[start]
        let timescale: UInt32
        if version == 0 {
            guard len >= 24 else { return false }
            timescale = readUInt32(data, start + 12)
        } else if version == 1 {
            guard len >= 36 else { return false }
            timescale = readUInt32(data, start + 20)
        } else {
            return false
        }
        guard timescale > 0, timescale <= UInt32(Int32.max) else { return false }
        track.seenMdhd = true
        track.timescale = Int32(timescale)
        return true
    }

    private static func parseMinf(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) {
        var pos = start
        while pos < end {
            guard let box = readMemBox(data, pos: pos, limit: end) else {
                track.malformed = true
                return
            }
            if box.type == boxStbl {
                parseStbl(data, start: box.payloadStart, end: box.boxEnd, track: &track)
                if track.encrypted { return }
            }
            pos = box.boxEnd
        }
    }

    private static func parseStbl(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) {
        var pos = start
        while pos < end {
            guard let box = readMemBox(data, pos: pos, limit: end) else {
                track.malformed = true
                return
            }
            switch box.type {
            case boxSinf, boxSaiz, boxSaio, boxSenc:
                track.encrypted = true
                return
            case boxStsd:
                parseStsd(data, start: box.payloadStart, end: box.boxEnd, track: &track)
                if track.encrypted { return }
            case boxStts:
                track.recordStbl(.stts, box)
            case boxCtts:
                track.recordStbl(.ctts, box)
            case boxStsc:
                track.recordStbl(.stsc, box)
            case boxStsz, boxStz2:
                track.stszIsStz2 = (box.type == boxStz2)
                track.recordStbl(.stsz, box)
            case boxStco, boxCo64:
                track.stcoIs64 = (box.type == boxCo64)
                track.recordStbl(.stco, box)
            case boxStss:
                track.recordStbl(.stss, box)
            default:
                break
            }
            pos = box.boxEnd
        }
    }

    private static func parseStsd(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        track: inout RawTrack
    ) {
        if track.seenStsd {
            track.malformed = true
            return
        }
        guard end - start >= 8, readUInt32(data, start + 4) == 1 else {
            track.malformed = true
            return
        }
        guard let entry = readMemBox(data, pos: start + 8, limit: end) else {
            track.malformed = true
            return
        }
        let codec = entry.type
        if codec == codecEncv || codec == codecEnca || codec == codecDrmi {
            track.encrypted = true
            return
        }

        if track.handlerType == handlerVide {
            let isAvc = (codec == codecAvc1 || codec == codecAvc3)
            let isHevcOrDv = (codec == codecHvc1 || codec == codecHev1
                              || codec == codecDvh1 || codec == codecDvhe)
            guard isAvc || isHevcOrDv else {
                track.unsupportedCodec = true
                return
            }
            guard entry.boxEnd - entry.payloadStart >= 78 else {
                track.malformed = true
                return
            }
            var avcNaluLen = 0
            var hevcNaluLen = 0
            var childPos = entry.payloadStart + 78
            while childPos < entry.boxEnd {
                guard let child = readMemBox(data, pos: childPos, limit: entry.boxEnd) else {
                    track.malformed = true
                    return
                }
                if child.type == boxSinf {
                    track.encrypted = true
                    return
                } else if child.type == boxAvcC {
                    guard child.boxEnd - child.payloadStart >= 5 else {
                        track.malformed = true
                        return
                    }
                    avcNaluLen = Int(data[child.payloadStart + 4] & 0x03) + 1
                } else if child.type == boxHvcC {
                    guard child.boxEnd - child.payloadStart >= 23 else {
                        track.malformed = true
                        return
                    }
                    hevcNaluLen = Int(data[child.payloadStart + 21] & 0x03) + 1
                }
                childPos = child.boxEnd
            }
            // Dolby Vision (dvh1/dvhe) requires HEVC base (hvcC); fail closed if only avcC is present.
            let resolvedNaluLen = isAvc ? avcNaluLen : hevcNaluLen
            guard resolvedNaluLen >= 1 && resolvedNaluLen <= 4 else {
                track.malformed = true
                return
            }
            track.codec = isAvc ? .avc : .hevc
            track.codecFourCC = codec
            track.mimeType = mimeForCodec(codec)
            track.naluLengthSize = resolvedNaluLen
            track.seenStsd = true
        } else if track.handlerType == handlerSoun {
            guard codec == codecMp4a else {
                track.unsupportedCodec = true
                return
            }
            let payloadLen = entry.boxEnd - entry.payloadStart
            guard payloadLen >= 28 else { track.malformed = true; return }
            let audioVersion = readUInt16(data, entry.payloadStart + 8)
            let headerBytes: Int
            switch audioVersion {
            case 0: headerBytes = 28
            case 1: headerBytes = 44
            case 2: headerBytes = 64
            default: track.malformed = true; return
            }
            guard payloadLen >= headerBytes else { track.malformed = true; return }
            var childPos = entry.payloadStart + headerBytes
            while childPos < entry.boxEnd {
                guard let child = readMemBox(data, pos: childPos, limit: entry.boxEnd) else {
                    track.malformed = true
                    return
                }
                if child.type == boxSinf {
                    track.encrypted = true
                    return
                }
                childPos = child.boxEnd
            }
            track.codec = .unknown
            track.codecFourCC = codec
            track.mimeType = "audio/mp4a-latm"
            track.naluLengthSize = 0
            track.seenStsd = true
        }
    }

    private static func mimeForCodec(_ codec: UInt32) -> String {
        switch codec {
        case codecAvc1, codecAvc3: return "video/avc"
        case codecHvc1, codecHev1: return "video/hevc"
        case codecDvh1, codecDvhe: return "video/dolby-vision"
        case codecMp4a: return "audio/mp4a-latm"
        default: return ""
        }
    }

    private static func buildTrackIndex(
        _ data: UnsafeRawBufferPointer,
        raw: RawTrack,
        movieTimescale: UInt32,
        baseOffset: UInt64,
        effectiveEnd: UInt64
    ) -> TrackIndex? {
        guard !raw.malformed,
              !raw.encrypted,
              !raw.elstUnsupported,
              raw.seenTkhd,
              raw.seenMdhd,
              raw.seenStsd,
              raw.boxStart[StblSlot.stts.rawValue] >= 0,
              raw.boxStart[StblSlot.stsc.rawValue] >= 0,
              raw.boxStart[StblSlot.stsz.rawValue] >= 0,
              raw.boxStart[StblSlot.stco.rawValue] >= 0 else {
            return nil
        }

        let sizes: [UInt32]?
        if raw.stszIsStz2 {
            sizes = parseStz2(
                data,
                start: raw.boxStart[StblSlot.stsz.rawValue],
                end: raw.boxEnd[StblSlot.stsz.rawValue]
            )
        } else {
            sizes = parseStsz(
                data,
                start: raw.boxStart[StblSlot.stsz.rawValue],
                end: raw.boxEnd[StblSlot.stsz.rawValue]
            )
        }
        guard let sizes, !sizes.isEmpty else { return nil }
        let sampleCount = sizes.count

        guard let chunkOffsets = parseChunkOffsets(
            data,
            start: raw.boxStart[StblSlot.stco.rawValue],
            end: raw.boxEnd[StblSlot.stco.rawValue],
            is64: raw.stcoIs64
        ), !chunkOffsets.isEmpty else {
            return nil
        }

        guard let offsets = buildSampleOffsets(
            data,
            start: raw.boxStart[StblSlot.stsc.rawValue],
            end: raw.boxEnd[StblSlot.stsc.rawValue],
            chunkOffsets: chunkOffsets,
            sizes: sizes,
            baseOffset: baseOffset,
            effectiveEnd: effectiveEnd
        ) else {
            return nil
        }

        guard let (dtsTicks, durationsTicks) = parseStts(
            data,
            start: raw.boxStart[StblSlot.stts.rawValue],
            end: raw.boxEnd[StblSlot.stts.rawValue],
            sampleCount: sampleCount
        ) else {
            return nil
        }

        let rawCts: [Int64]
        if raw.boxStart[StblSlot.ctts.rawValue] >= 0 {
            guard let applied = applyCtts(
                data,
                start: raw.boxStart[StblSlot.ctts.rawValue],
                end: raw.boxEnd[StblSlot.ctts.rawValue],
                dts: dtsTicks
            ) else {
                return nil
            }
            rawCts = applied
        } else {
            rawCts = dtsTicks
        }

        var elstInitialEmptyEditTicks: Int64 = 0
        if raw.elstInitialEmptyEditMovieTicks > 0 {
            guard let rescaled = rescaleRoundHalfUp(
                value: raw.elstInitialEmptyEditMovieTicks,
                numerator: UInt64(raw.timescale),
                denominator: UInt64(movieTimescale)
            ) else {
                return nil
            }
            elstInitialEmptyEditTicks = rescaled
        }

        let elstShiftStartTicks = raw.elstShiftStartTicks
        let timescaleDouble = Double(raw.timescale)
        var shiftedDtsTicks = [Int64](repeating: 0, count: sampleCount)
        var ptsTicks = [Int64](repeating: 0, count: sampleCount)
        var ptsSeconds = [Double](repeating: 0, count: sampleCount)
        var hasNegativePts = false

        for i in 0..<sampleCount {
            var dts = dtsTicks[i]
            var cts = rawCts[i]
            if elstInitialEmptyEditTicks > 0 {
                let (addedDts, ovD) = dts.addingReportingOverflow(elstInitialEmptyEditTicks)
                let (addedCts, ovC) = cts.addingReportingOverflow(elstInitialEmptyEditTicks)
                if ovD || ovC { return nil }
                dts = addedDts
                cts = addedCts
            }
            if elstShiftStartTicks > 0 {
                let (shiftedDts, ovD) = dts.subtractingReportingOverflow(elstShiftStartTicks)
                let (shiftedCts, ovC) = cts.subtractingReportingOverflow(elstShiftStartTicks)
                if ovD || ovC { return nil }
                dts = shiftedDts
                cts = shiftedCts
            }
            if cts < 0 { hasNegativePts = true }
            shiftedDtsTicks[i] = dts
            ptsTicks[i] = cts
            ptsSeconds[i] = Double(cts) / timescaleDouble
        }

        let isVideo = raw.handlerType == handlerVide
        let sortedPresentationTimes: [Double] = isVideo ? ptsSeconds.sorted() : []

        let syncFlags: [Bool]?
        let syncSampleIndices: [Int]
        if raw.boxStart[StblSlot.stss.rawValue] < 0 {
            // Absent stss means every sample is sync (ISO/IEC 14496-12 §8.6.2).
            syncFlags = nil
            syncSampleIndices = isVideo ? Array(0..<sampleCount) : []
        } else {
            guard let parsed = parseStss(
                data,
                start: raw.boxStart[StblSlot.stss.rawValue],
                end: raw.boxEnd[StblSlot.stss.rawValue],
                sampleCount: sampleCount
            ) else {
                return nil
            }
            syncFlags = parsed.flags
            syncSampleIndices = parsed.indices
        }

        let cleanClosedGopCutIndices = isVideo
            ? TrackIndex.computeCleanClosedGopCutIndices(
                ptsTicks: ptsTicks,
                syncSampleIndices: syncSampleIndices
            )
            : []

        let editSegmentEndSeconds: Double?
        if raw.seenElst && raw.elstMediaSegmentDurationMovieTicks > 0 {
            let (totalMovieTicks, ov) = raw.elstInitialEmptyEditMovieTicks
                .addingReportingOverflow(raw.elstMediaSegmentDurationMovieTicks)
            editSegmentEndSeconds = ov ? nil : Double(totalMovieTicks) / Double(movieTimescale)
        } else {
            editSegmentEndSeconds = nil
        }

        return TrackIndex(
            offsets: offsets,
            sizes: sizes,
            dtsTicks: shiftedDtsTicks,
            ptsTicks: ptsTicks,
            durationsTicks: durationsTicks,
            ptsSeconds: ptsSeconds,
            sortedPresentationTimes: sortedPresentationTimes,
            mediaTimescale: raw.timescale,
            movieTimescale: movieTimescale,
            syncFlags: syncFlags,
            syncSampleIndices: syncSampleIndices,
            cleanClosedGopCutIndices: cleanClosedGopCutIndices,
            codec: raw.codec,
            codecFourCC: raw.codecFourCC,
            mimeType: raw.mimeType,
            naluLengthSize: raw.naluLengthSize,
            hasEditList: raw.seenElst,
            hasNegativePresentationTime: hasNegativePts,
            editSegmentEndSeconds: editSegmentEndSeconds
        )
    }

    private static func parseStsz(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int
    ) -> [UInt32]? {
        let len = end - start
        guard len >= 12, readUInt32(data, start) == 0 else { return nil }
        let sampleCountU32 = readUInt32(data, start + 8)
        guard sampleCountU32 > 0, sampleCountU32 <= UInt32(maxSampleCount) else { return nil }
        let sampleCount = Int(sampleCountU32)
        let constantSize = readUInt32(data, start + 4)
        guard constantSize <= UInt32(Int32.max) else { return nil }
        if constantSize > 0 {
            return [UInt32](repeating: constantSize, count: sampleCount)
        }
        guard UInt64(len - 12) >= UInt64(sampleCount) * 4 else { return nil }
        var sizes = [UInt32](repeating: 0, count: sampleCount)
        var p = start + 12
        for i in 0..<sampleCount {
            let sz = readUInt32(data, p)
            guard sz <= UInt32(Int32.max) else { return nil }
            sizes[i] = sz
            p += 4
        }
        return sizes
    }

    private static func parseStz2(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int
    ) -> [UInt32]? {
        let len = end - start
        guard len >= 12, readUInt32(data, start) == 0 else { return nil }
        let reservedAndFieldSize = readUInt32(data, start + 4)
        guard (reservedAndFieldSize & 0xFFFF_FF00) == 0 else { return nil }
        let fieldSize = Int(reservedAndFieldSize & 0xFF)
        guard fieldSize == 4 || fieldSize == 8 || fieldSize == 16 else { return nil }
        let sampleCountU32 = readUInt32(data, start + 8)
        guard sampleCountU32 > 0, sampleCountU32 <= UInt32(maxSampleCount) else { return nil }
        let sampleCount = Int(sampleCountU32)
        let payloadLen = len - 12
        var sizes = [UInt32](repeating: 0, count: sampleCount)
        var p = start + 12
        switch fieldSize {
        case 16:
            guard UInt64(payloadLen) >= UInt64(sampleCount) * 2 else { return nil }
            for i in 0..<sampleCount {
                sizes[i] = UInt32(readUInt16(data, p))
                p += 2
            }
        case 8:
            guard payloadLen >= sampleCount else { return nil }
            for i in 0..<sampleCount {
                sizes[i] = UInt32(data[p])
                p += 1
            }
        case 4:
            let neededBytes = (sampleCount + 1) / 2
            guard payloadLen >= neededBytes else { return nil }
            var i = 0
            while i < sampleCount {
                let byte = data[p]
                sizes[i] = UInt32((byte >> 4) & 0x0F)
                if i + 1 < sampleCount {
                    sizes[i + 1] = UInt32(byte & 0x0F)
                }
                i += 2
                p += 1
            }
        default:
            return nil
        }
        return sizes
    }

    private static func parseChunkOffsets(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        is64: Bool
    ) -> [UInt64]? {
        let len = end - start
        guard len >= 8, readUInt32(data, start) == 0 else { return nil }
        let countU32 = readUInt32(data, start + 4)
        guard countU32 > 0, countU32 <= UInt32(maxSampleCount) else { return nil }
        let count = Int(countU32)
        let entryBytes: UInt64 = is64 ? 8 : 4
        guard UInt64(len - 8) >= UInt64(count) * entryBytes else { return nil }
        var chunkOffsets = [UInt64](repeating: 0, count: count)
        var p = start + 8
        if is64 {
            for i in 0..<count {
                let off = readUInt64(data, p)
                guard off <= UInt64(Int64.max) else { return nil }
                chunkOffsets[i] = off
                p += 8
            }
        } else {
            for i in 0..<count {
                chunkOffsets[i] = UInt64(readUInt32(data, p))
                p += 4
            }
        }
        return chunkOffsets
    }

    private static func buildSampleOffsets(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        chunkOffsets: [UInt64],
        sizes: [UInt32],
        baseOffset: UInt64,
        effectiveEnd: UInt64
    ) -> [UInt64]? {
        let len = end - start
        guard len >= 8, readUInt32(data, start) == 0 else { return nil }
        let entryCountU32 = readUInt32(data, start + 4)
        guard entryCountU32 > 0, entryCountU32 <= UInt32(maxSampleCount) else { return nil }
        let entryCount = Int(entryCountU32)
        guard UInt64(len - 8) >= UInt64(entryCount) * 12 else { return nil }

        var firstChunk = [Int](repeating: 0, count: entryCount)
        var samplesPerChunk = [Int](repeating: 0, count: entryCount)
        var p = start + 8
        for e in 0..<entryCount {
            let fc = readUInt32(data, p)
            let spc = readUInt32(data, p + 4)
            let sdi = readUInt32(data, p + 8)
            p += 12
            guard fc > 0,
                  Int(fc) <= chunkOffsets.count,
                  spc > 0,
                  spc <= UInt32(maxSampleCount),
                  sdi == 1,
                  (e > 0 || fc == 1),
                  (e == 0 || Int(fc) > firstChunk[e - 1]) else {
                return nil
            }
            firstChunk[e] = Int(fc)
            samplesPerChunk[e] = Int(spc)
        }

        let sampleCount = sizes.count
        var offsets = [UInt64](repeating: 0, count: sampleCount)
        var sampleIdx = 0
        let maxRelativeOffset = effectiveEnd - baseOffset

        for e in 0..<entryCount {
            if sampleIdx >= sampleCount { break }
            let chunkStart = firstChunk[e] - 1
            let chunkEnd = (e + 1 < entryCount) ? (firstChunk[e + 1] - 1) : chunkOffsets.count
            let spc = samplesPerChunk[e]
            for c in chunkStart..<chunkEnd {
                if sampleIdx >= sampleCount { break }
                let relOffset = chunkOffsets[c]
                guard relOffset <= maxRelativeOffset else { return nil }
                var pos = baseOffset + relOffset
                for _ in 0..<spc {
                    if sampleIdx >= sampleCount { break }
                    let sz = UInt64(sizes[sampleIdx])
                    guard pos <= effectiveEnd, sz <= effectiveEnd - pos else { return nil }
                    offsets[sampleIdx] = pos
                    sampleIdx += 1
                    pos += sz
                }
            }
        }
        return sampleIdx == sampleCount ? offsets : nil
    }

    private static func parseStts(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        sampleCount: Int
    ) -> (dts: [Int64], durations: [Int64])? {
        let len = end - start
        guard len >= 8, readUInt32(data, start) == 0 else { return nil }
        let entryCountU32 = readUInt32(data, start + 4)
        guard entryCountU32 > 0, entryCountU32 <= UInt32(maxSampleCount) else { return nil }
        let entryCount = Int(entryCountU32)
        guard UInt64(len - 8) >= UInt64(entryCount) * 8 else { return nil }

        var dts = [Int64](repeating: 0, count: sampleCount)
        var durations = [Int64](repeating: 0, count: sampleCount)
        var sampleIdx = 0
        var currentDts: Int64 = 0
        var p = start + 8
        for _ in 0..<entryCount {
            if sampleIdx >= sampleCount { break }
            let count = UInt64(readUInt32(data, p))
            let delta = Int64(readUInt32(data, p + 4))
            p += 8
            let remaining = UInt64(sampleCount - sampleIdx)
            let take = Int(min(count, remaining))
            for _ in 0..<take {
                dts[sampleIdx] = currentDts
                durations[sampleIdx] = delta
                sampleIdx += 1
                let (nextDts, ov) = currentDts.addingReportingOverflow(delta)
                if ov { return nil }
                currentDts = nextDts
            }
        }
        guard sampleIdx == sampleCount else { return nil }
        return (dts, durations)
    }

    private static func applyCtts(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        dts: [Int64]
    ) -> [Int64]? {
        let len = end - start
        guard len >= 8 else { return nil }
        let verFlags = readUInt32(data, start)
        let version = verFlags >> 24
        guard (version == 0 || version == 1), (verFlags & 0x00FF_FFFF) == 0 else { return nil }
        let entryCountU32 = readUInt32(data, start + 4)
        guard entryCountU32 <= UInt32(maxSampleCount) else { return nil }
        let entryCount = Int(entryCountU32)
        guard UInt64(len - 8) == UInt64(entryCount) * 8 else { return nil }

        let sampleCount = dts.count
        var rawCts = [Int64](repeating: 0, count: sampleCount)
        var sampleIdx = 0
        var p = start + 8
        for _ in 0..<entryCount {
            if sampleIdx >= sampleCount { break }
            let count = UInt64(readUInt32(data, p))
            let offset: Int64 = version == 0
                ? Int64(readUInt32(data, p + 4))
                : Int64(readInt32(data, p + 4))
            p += 8
            let remaining = UInt64(sampleCount - sampleIdx)
            let take = Int(min(count, remaining))
            for _ in 0..<take {
                let (c, ov) = dts[sampleIdx].addingReportingOverflow(offset)
                if ov || c < 0 { return nil }
                rawCts[sampleIdx] = c
                sampleIdx += 1
            }
        }
        while sampleIdx < sampleCount {
            rawCts[sampleIdx] = dts[sampleIdx]
            sampleIdx += 1
        }
        return rawCts
    }

    private static func parseStss(
        _ data: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        sampleCount: Int
    ) -> (flags: [Bool], indices: [Int])? {
        let len = end - start
        guard len >= 8, readUInt32(data, start) == 0 else { return nil }
        let entryCountU32 = readUInt32(data, start + 4)
        guard entryCountU32 <= UInt32(maxSampleCount) else { return nil }
        let entryCount = Int(entryCountU32)
        guard UInt64(len - 8) >= UInt64(entryCount) * 4 else { return nil }

        var flags = [Bool](repeating: false, count: sampleCount)
        var indices = [Int](repeating: 0, count: entryCount)
        var strictlyIncreasing = true
        var p = start + 8
        for i in 0..<entryCount {
            let sampleNum = readUInt32(data, p)
            p += 4
            guard sampleNum > 0, Int(sampleNum) <= sampleCount else { return nil }
            let idx = Int(sampleNum - 1)
            indices[i] = idx
            flags[idx] = true
            if i > 0 && idx <= indices[i - 1] {
                strictlyIncreasing = false
            }
        }
        if strictlyIncreasing {
            return (flags, indices)
        }
        indices.sort()
        var unique: [Int] = []
        unique.reserveCapacity(indices.count)
        for idx in indices where unique.last != idx {
            unique.append(idx)
        }
        return (flags, unique)
    }

    private static func rescaleRoundHalfUp(
        value: UInt64,
        numerator: UInt64,
        denominator: UInt64
    ) -> Int64? {
        guard denominator > 0 else { return nil }
        if value == 0 { return 0 }
        let prod = value.multipliedFullWidth(by: numerator)
        let (lowWithRound, carry) = prod.low.addingReportingOverflow(denominator >> 1)
        let (highWithRound, highOverflow) = prod.high.addingReportingOverflow(carry ? 1 : 0)
        guard !highOverflow, highWithRound < denominator else { return nil }
        let (quotient, _) = denominator.dividingFullWidth((high: highWithRound, low: lowWithRound))
        guard quotient <= UInt64(Int64.max) else { return nil }
        return Int64(quotient)
    }

    private static func readMemBox(
        _ data: UnsafeRawBufferPointer,
        pos: Int,
        limit: Int
    ) -> BoxHeader? {
        guard limit - pos >= 8 else { return nil }
        let rawSize = UInt64(readUInt32(data, pos))
        let type = readUInt32(data, pos + 4)
        let headerSize: Int
        let boxSize: UInt64
        if rawSize == 0 {
            headerSize = 8
            boxSize = UInt64(limit - pos)
        } else if rawSize == 1 {
            guard limit - pos >= 16 else { return nil }
            let largeSize = readUInt64(data, pos + 8)
            guard largeSize >= 16 else { return nil }
            headerSize = 16
            boxSize = largeSize
        } else if rawSize >= 8 {
            headerSize = 8
            boxSize = rawSize
        } else {
            return nil
        }
        guard boxSize <= UInt64(limit - pos) else { return nil }
        return BoxHeader(type: type, payloadStart: pos + headerSize, boxEnd: pos + Int(boxSize))
    }

    private static func readUInt16(_ data: UnsafeRawBufferPointer, _ off: Int) -> UInt16 {
        (UInt16(data[off]) << 8) | UInt16(data[off + 1])
    }

    private static func readUInt32(_ data: UnsafeRawBufferPointer, _ off: Int) -> UInt32 {
        (UInt32(data[off]) << 24)
            | (UInt32(data[off + 1]) << 16)
            | (UInt32(data[off + 2]) << 8)
            | UInt32(data[off + 3])
    }

    private static func readUInt32(_ data: [UInt8], _ off: Int) -> UInt32 {
        (UInt32(data[off]) << 24)
            | (UInt32(data[off + 1]) << 16)
            | (UInt32(data[off + 2]) << 8)
            | UInt32(data[off + 3])
    }

    private static func readInt32(_ data: UnsafeRawBufferPointer, _ off: Int) -> Int32 {
        Int32(bitPattern: readUInt32(data, off))
    }

    private static func readUInt64(_ data: UnsafeRawBufferPointer, _ off: Int) -> UInt64 {
        (UInt64(readUInt32(data, off)) << 32) | UInt64(readUInt32(data, off + 4))
    }

    private static func readUInt64(_ data: [UInt8], _ off: Int) -> UInt64 {
        (UInt64(readUInt32(data, off)) << 32) | UInt64(readUInt32(data, off + 4))
    }

    private static func readInt64(_ data: UnsafeRawBufferPointer, _ off: Int) -> Int64 {
        Int64(bitPattern: readUInt64(data, off))
    }

    private static func fourCC(_ text: StaticString) -> UInt32 {
        text.withUTF8Buffer { buf in
            (UInt32(buf[0]) << 24) | (UInt32(buf[1]) << 16) | (UInt32(buf[2]) << 8) | UInt32(buf[3])
        }
    }
}
