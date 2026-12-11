import Foundation

/// Fail-safe H.264 (AVC) and H.265 (HEVC / Dolby Vision HEVC base) access-unit classifier.
///
/// Identifies disposable non-reference frames that can be omitted from decoder input without
/// corrupting subsequent frames, as well as closed-GOP IDR frames for parallel chunk boundary
/// verification. Unknown codecs and malformed bitstreams always fail closed (`false`).
public enum BitstreamFrameClassifier {
    public enum CodecKind: String, Sendable, Equatable, Hashable {
        case avc
        case hevc
        case unknown
    }

    public enum NaluClassification: Sendable, Equatable {
        case reject
        case nonVclOk
        case vclMatch
    }

    public static func codecKind(forMime mime: String?) -> CodecKind {
        switch mime {
        case "video/avc":
            return .avc
        case "video/hevc", "video/dolby-vision":
            return .hevc
        default:
            return .unknown
        }
    }

    public static func headerSize(for codec: CodecKind) -> Int {
        switch codec {
        case .avc: return 1
        case .hevc: return 2
        case .unknown: return 0
        }
    }

    /// Returns `true` only if the length-prefixed MP4 sample (AVCC/HVCC) is guaranteed to be
    /// a disposable non-reference frame with no parameter sets and at least one VCL NALU.
    public static func isNonReferenceLengthPrefixed(
        codec: CodecKind,
        data: UnsafeRawBufferPointer,
        offset: Int,
        length: Int,
        naluLengthSize: Int
    ) -> Bool {
        classifyLengthPrefixed(
            codec: codec,
            data: data,
            offset: offset,
            length: length,
            naluLengthSize: naluLengthSize,
            wantIdr: false
        )
    }

    /// Zero-allocation overload operating directly on `UnsafeBufferPointer<UInt8>`.
    public static func isNonReferenceLengthPrefixed(
        codec: CodecKind,
        data: UnsafeBufferPointer<UInt8>,
        offset: Int,
        length: Int,
        naluLengthSize: Int
    ) -> Bool {
        classifyLengthPrefixed(
            codec: codec,
            data: UnsafeRawBufferPointer(data),
            offset: offset,
            length: length,
            naluLengthSize: naluLengthSize,
            wantIdr: false
        )
    }

    /// Convenience overload operating on `[UInt8]` without heap allocations.
    public static func isNonReferenceLengthPrefixed(
        codec: CodecKind,
        data: [UInt8],
        offset: Int = 0,
        length: Int? = nil,
        naluLengthSize: Int
    ) -> Bool {
        let resolvedLength = length ?? (data.count - offset)
        return data.withUnsafeBytes { raw in
            classifyLengthPrefixed(
                codec: codec,
                data: raw,
                offset: offset,
                length: resolvedLength,
                naluLengthSize: naluLengthSize,
                wantIdr: false
            )
        }
    }

    /// Convenience overload operating on `Data` without heap allocations.
    public static func isNonReferenceLengthPrefixed(
        codec: CodecKind,
        data: Data,
        offset: Int = 0,
        length: Int? = nil,
        naluLengthSize: Int
    ) -> Bool {
        let resolvedLength = length ?? (data.count - offset)
        return data.withUnsafeBytes { raw in
            classifyLengthPrefixed(
                codec: codec,
                data: raw,
                offset: offset,
                length: resolvedLength,
                naluLengthSize: naluLengthSize,
                wantIdr: false
            )
        }
    }

    /// Returns `true` only if the length-prefixed MP4 sample (AVCC/HVCC) contains at least
    /// one VCL NALU and every VCL NALU is a closed-GOP IDR frame (AVC type 5; HEVC type 19 or 20;
    /// never open-GOP CRA type 21).
    public static func isIdrLengthPrefixed(
        codec: CodecKind,
        data: UnsafeRawBufferPointer,
        offset: Int,
        length: Int,
        naluLengthSize: Int
    ) -> Bool {
        classifyLengthPrefixed(
            codec: codec,
            data: data,
            offset: offset,
            length: length,
            naluLengthSize: naluLengthSize,
            wantIdr: true
        )
    }

    /// Zero-allocation overload operating directly on `UnsafeBufferPointer<UInt8>`.
    public static func isIdrLengthPrefixed(
        codec: CodecKind,
        data: UnsafeBufferPointer<UInt8>,
        offset: Int,
        length: Int,
        naluLengthSize: Int
    ) -> Bool {
        classifyLengthPrefixed(
            codec: codec,
            data: UnsafeRawBufferPointer(data),
            offset: offset,
            length: length,
            naluLengthSize: naluLengthSize,
            wantIdr: true
        )
    }

    /// Convenience overload operating on `[UInt8]` without heap allocations.
    public static func isIdrLengthPrefixed(
        codec: CodecKind,
        data: [UInt8],
        offset: Int = 0,
        length: Int? = nil,
        naluLengthSize: Int
    ) -> Bool {
        let resolvedLength = length ?? (data.count - offset)
        return data.withUnsafeBytes { raw in
            classifyLengthPrefixed(
                codec: codec,
                data: raw,
                offset: offset,
                length: resolvedLength,
                naluLengthSize: naluLengthSize,
                wantIdr: true
            )
        }
    }

    /// Convenience overload operating on `Data` without heap allocations.
    public static func isIdrLengthPrefixed(
        codec: CodecKind,
        data: Data,
        offset: Int = 0,
        length: Int? = nil,
        naluLengthSize: Int
    ) -> Bool {
        let resolvedLength = length ?? (data.count - offset)
        return data.withUnsafeBytes { raw in
            classifyLengthPrefixed(
                codec: codec,
                data: raw,
                offset: offset,
                length: resolvedLength,
                naluLengthSize: naluLengthSize,
                wantIdr: true
            )
        }
    }

    /// Classifies a single NALU header byte pair (`b1` is ignored for AVC).
    public static func classifyNaluHeader(
        codec: CodecKind,
        b0: UInt8,
        b1: UInt8,
        wantIdr: Bool
    ) -> NaluClassification {
        switch codec {
        case .avc:
            return classifyAvcHeader(b0, wantIdr: wantIdr)
        case .hevc:
            return classifyHevcHeader(b0: b0, b1: b1, wantIdr: wantIdr)
        case .unknown:
            return .reject
        }
    }

    static func readUnsignedBigEndian(
        _ data: UnsafeRawBufferPointer,
        offset: Int,
        byteCount: Int
    ) -> UInt64 {
        var value: UInt64 = 0
        for i in 0..<byteCount {
            value = (value << 8) | UInt64(data[offset + i])
        }
        return value
    }

    private static func classifyAvcHeader(_ headerByte: UInt8, wantIdr: Bool) -> NaluClassification {
        if (headerByte & 0x80) != 0 {
            return .reject // forbidden_zero_bit set
        }
        let nalRefIdc = (headerByte >> 5) & 0x03
        let nalUnitType = headerByte & 0x1F
        if wantIdr {
            if nalUnitType == 5 {
                return .vclMatch
            }
            if (nalUnitType >= 1 && nalUnitType <= 4)
                || nalUnitType == 19 || nalUnitType == 20 || nalUnitType == 21
                || nalUnitType == 0 || nalUnitType >= 22 {
                return .reject
            }
            return .nonVclOk
        }
        if nalUnitType >= 1 && nalUnitType <= 5 {
            return (nalUnitType != 5 && nalRefIdc == 0) ? .vclMatch : .reject
        }
        // Reject parameter sets (7, 8, 13, 15), EOS/EOStream (10, 11), extensions, reserved.
        return (nalUnitType == 6 || nalUnitType == 9 || nalUnitType == 12) ? .nonVclOk : .reject
    }

    private static func classifyHevcHeader(
        b0: UInt8,
        b1: UInt8,
        wantIdr: Bool
    ) -> NaluClassification {
        if (b0 & 0x80) != 0 || (b1 & 0x07) == 0 {
            return .reject // forbidden_zero_bit set or invalid nuh_temporal_id_plus1 == 0
        }
        let nalUnitType = (b0 >> 1) & 0x3F
        let layerId = ((b0 & 0x01) << 5) | ((b1 & 0xF8) >> 3)
        if nalUnitType <= 31 {
            if layerId != 0 {
                return .reject
            }
            if wantIdr {
                // Closed-GOP IDR only: IDR_W_RADL (19) or IDR_N_LP (20); CRA (21) is open-GOP.
                return (nalUnitType == 19 || nalUnitType == 20) ? .vclMatch : .reject
            }
            // Non-reference sub-layer types: TRAIL_N (0), TSA_N (2), STSA_N (4), RADL_N (6), RASL_N (8).
            return (nalUnitType == 0 || nalUnitType == 2 || nalUnitType == 4
                    || nalUnitType == 6 || nalUnitType == 8) ? .vclMatch : .reject
        }
        if nalUnitType == 35 || nalUnitType == 38 || nalUnitType == 39
            || nalUnitType == 40 || nalUnitType == 62 {
            return .nonVclOk
        }
        if wantIdr && (nalUnitType == 32 || nalUnitType == 33 || nalUnitType == 34) {
            return .nonVclOk
        }
        return .reject
    }

    private static func classifyLengthPrefixed(
        codec: CodecKind,
        data: UnsafeRawBufferPointer,
        offset: Int,
        length: Int,
        naluLengthSize: Int,
        wantIdr: Bool
    ) -> Bool {
        guard codec != .unknown,
              offset >= 0,
              length > 0,
              offset <= data.count,
              length <= data.count - offset,
              naluLengthSize >= 1,
              naluLengthSize <= 4 else {
            return false
        }
        var pos = offset
        let end = offset + length
        let minHeader = headerSize(for: codec)
        var vclCount = 0

        while pos < end {
            if end - pos < naluLengthSize {
                return false
            }
            let nalLen = readUnsignedBigEndian(data, offset: pos, byteCount: naluLengthSize)
            pos += naluLengthSize
            if nalLen > UInt64(end - pos) {
                return false
            }
            if nalLen == 0 {
                continue
            }
            if nalLen < UInt64(minHeader) {
                return false
            }
            let b0 = data[pos]
            let b1: UInt8 = minHeader == 2 ? data[pos + 1] : 0
            switch classifyNaluHeader(codec: codec, b0: b0, b1: b1, wantIdr: wantIdr) {
            case .reject:
                return false
            case .nonVclOk:
                break
            case .vclMatch:
                vclCount += 1
            }
            pos += Int(nalLen)
        }
        return vclCount > 0
    }
}
