package com.volleycut.video;

import java.nio.ByteBuffer;

/**
 * Fail-safe H.264 (AVC) and H.265 (HEVC / Dolby Vision HEVC base) access-unit classifier.
 *
 * <p>Identifies disposable non-reference frames that can be safely omitted from decoder input
 * without corrupting any subsequent decoded frame, as well as closed-GOP IDR frames for parallel
 * chunk boundary verification. Unknown codecs and malformed bitstreams always fail closed
 * ({@code false}).
 */
public final class BitstreamFrameClassifier {
    public static final String MIME_AVC = "video/avc";
    public static final String MIME_HEVC = "video/hevc";
    public static final String MIME_DOLBY_VISION = "video/dolby-vision";
    public static final String MIME_AAC = "audio/mp4a-latm";

    private BitstreamFrameClassifier() {}

    public static boolean isAvcMime(String mime) {
        return MIME_AVC.equals(mime);
    }

    public static boolean isHevcOrDolbyVisionMime(String mime) {
        return MIME_HEVC.equals(mime) || MIME_DOLBY_VISION.equals(mime);
    }

    /** Maps a supported ISO BMFF codec fourcc to its Android MediaFormat MIME type, or null. */
    public static String mimeForFourCc(String fourCc) {
        if (fourCc == null) return null;
        return switch (fourCc) {
            case "avc1", "avc3" -> MIME_AVC;
            case "hvc1", "hev1" -> MIME_HEVC;
            case "dvh1", "dvhe" -> MIME_DOLBY_VISION;
            case "mp4a" -> MIME_AAC;
            default -> null;
        };
    }

    /**
     * Returns {@code true} only if the length-prefixed MP4 sample (AVCC/HVCC) is guaranteed to be
     * a disposable non-reference frame with no parameter sets and at least one VCL NALU.
     */
    public static boolean isNonReferenceLengthPrefixed(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        int codec = codecKind(mime);
        if (codec == CODEC_UNKNOWN || !isValidSlice(data, offset, length)
                || naluLengthSize < 1 || naluLengthSize > 4) {
            return false;
        }
        return classifyLengthPrefixed(codec, data, offset, length, naluLengthSize, false);
    }

    /** Convenience alias for AVCC/length-prefixed non-reference classification. */
    public static boolean isNonReferenceAvcc(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        return isNonReferenceLengthPrefixed(mime, data, offset, length, naluLengthSize);
    }

    /** Convenience alias for HVCC/length-prefixed non-reference classification. */
    public static boolean isNonReferenceHvcc(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        return isNonReferenceLengthPrefixed(mime, data, offset, length, naluLengthSize);
    }

    /**
     * Returns {@code true} only if the Annex-B sample in {@code data[offset..offset+length)} is
     * guaranteed to be a disposable non-reference frame. Does not modify {@code data}'s position
     * or limit.
     */
    public static boolean isNonReferenceAnnexB(
            String mime, ByteBuffer data, int offset, int length) {
        int codec = codecKind(mime);
        if (codec == CODEC_UNKNOWN || data == null || offset < 0 || length <= 0
                || offset > data.limit() || length > data.limit() - offset) {
            return false;
        }
        if (data.hasArray()) {
            return classifyAnnexBArray(
                    codec, data.array(), data.arrayOffset() + offset, length, false);
        }
        return classifyAnnexBBuffer(codec, data, offset, length, false);
    }

    /** Byte-array overload of {@link #isNonReferenceAnnexB(String, ByteBuffer, int, int)}. */
    public static boolean isNonReferenceAnnexB(
            String mime, byte[] data, int offset, int length) {
        int codec = codecKind(mime);
        if (codec == CODEC_UNKNOWN || !isValidSlice(data, offset, length)) {
            return false;
        }
        return classifyAnnexBArray(codec, data, offset, length, false);
    }

    /**
     * Returns {@code true} only if the length-prefixed MP4 sample (AVCC/HVCC) contains at least
     * one VCL NALU and every VCL NALU is an IDR frame (H.264 type 5; HEVC type 19 or 20).
     */
    public static boolean isIdrLengthPrefixed(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        int codec = codecKind(mime);
        if (codec == CODEC_UNKNOWN || !isValidSlice(data, offset, length)
                || naluLengthSize < 1 || naluLengthSize > 4) {
            return false;
        }
        return classifyLengthPrefixed(codec, data, offset, length, naluLengthSize, true);
    }

    /** Convenience alias for AVCC/length-prefixed IDR classification. */
    public static boolean isIdrAvcc(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        return isIdrLengthPrefixed(mime, data, offset, length, naluLengthSize);
    }

    /** Convenience alias for HVCC/length-prefixed IDR classification. */
    public static boolean isIdrHvcc(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        return isIdrLengthPrefixed(mime, data, offset, length, naluLengthSize);
    }

    /**
     * Returns {@code true} only if the Annex-B sample in {@code data[offset..offset+length)}
     * contains at least one VCL NALU and every VCL NALU is an IDR frame (H.264 type 5; HEVC type
     * 19 or 20). Does not modify {@code data}'s position or limit.
     */
    public static boolean isIdrAnnexB(String mime, ByteBuffer data, int offset, int length) {
        int codec = codecKind(mime);
        if (codec == CODEC_UNKNOWN || data == null || offset < 0 || length <= 0
                || offset > data.limit() || length > data.limit() - offset) {
            return false;
        }
        if (data.hasArray()) {
            return classifyAnnexBArray(
                    codec, data.array(), data.arrayOffset() + offset, length, true);
        }
        return classifyAnnexBBuffer(codec, data, offset, length, true);
    }

    // --- Package-private single-source-of-truth header classifiers for streaming peeks ---

    static final int CODEC_UNKNOWN = 0;
    static final int CODEC_AVC = 1;
    static final int CODEC_HEVC = 2;

    static final int NALU_REJECT = -1;
    static final int NALU_NON_VCL_OK = 0;
    static final int NALU_VCL_MATCH = 1;

    static int codecKind(String mime) {
        if (isAvcMime(mime)) return CODEC_AVC;
        if (isHevcOrDolbyVisionMime(mime)) return CODEC_HEVC;
        return CODEC_UNKNOWN;
    }

    static int headerSizeForCodec(int codec) {
        return codec == CODEC_HEVC ? 2 : 1;
    }

    /**
     * Classifies one NALU header for either non-reference ({@code wantIdr == false}) or IDR
     * ({@code wantIdr == true}) detection.
     */
    static int classifyNaluHeader(int codec, int b0, int b1, boolean wantIdr) {
        if (codec == CODEC_AVC) {
            return wantIdr ? classifyAvcIdrHeader(b0) : classifyAvcNonRefHeader(b0);
        }
        if (codec == CODEC_HEVC) {
            return wantIdr ? classifyHevcIdrHeader(b0, b1) : classifyHevcNonRefHeader(b0, b1);
        }
        return NALU_REJECT;
    }

    private static int classifyAvcNonRefHeader(int headerByte) {
        if ((headerByte & 0x80) != 0) {
            return NALU_REJECT; // forbidden_zero_bit set
        }
        int nalRefIdc = (headerByte >>> 5) & 0x03;
        int nalUnitType = headerByte & 0x1F;
        if (nalUnitType >= 1 && nalUnitType <= 5) {
            // VCL NALU: must not be IDR (type 5) and must have nal_ref_idc == 0.
            if (nalUnitType == 5 || nalRefIdc != 0) {
                return NALU_REJECT;
            }
            return NALU_VCL_MATCH;
        }
        // Reject parameter sets (7 SPS, 8 PPS, 13 SPS ext, 15 Subset SPS), EOS/EOStream,
        // SVC/MVC extensions, and reserved/unspecified types. Only allow benign SEI/AUD/Filler.
        if (nalUnitType == 6 || nalUnitType == 9 || nalUnitType == 12) {
            return NALU_NON_VCL_OK;
        }
        return NALU_REJECT;
    }

    private static int classifyAvcIdrHeader(int headerByte) {
        if ((headerByte & 0x80) != 0) {
            return NALU_REJECT;
        }
        int nalUnitType = headerByte & 0x1F;
        if (nalUnitType == 5) {
            return NALU_VCL_MATCH;
        }
        if (nalUnitType >= 1 && nalUnitType <= 4) {
            return NALU_REJECT; // non-IDR VCL slice
        }
        if (nalUnitType == 19 || nalUnitType == 20 || nalUnitType == 21) {
            return NALU_REJECT; // auxiliary / extension coded slice
        }
        if (nalUnitType == 0 || nalUnitType >= 22) {
            return NALU_REJECT; // unspecified / reserved
        }
        return NALU_NON_VCL_OK;
    }

    private static int classifyHevcNonRefHeader(int b0, int b1) {
        if ((b0 & 0x80) != 0) {
            return NALU_REJECT; // forbidden_zero_bit set
        }
        int temporalIdPlus1 = b1 & 0x07;
        if (temporalIdPlus1 == 0) {
            return NALU_REJECT; // invalid nuh_temporal_id_plus1
        }
        int nalUnitType = (b0 >>> 1) & 0x3F;
        int layerId = ((b0 & 0x01) << 5) | ((b1 & 0xF8) >>> 3);
        if (nalUnitType <= 31) {
            // VCL NALU: single-layer and strictly one of the non-reference sub-layer types:
            // TRAIL_N (0), TSA_N (2), STSA_N (4), RADL_N (6), RASL_N (8).
            if (layerId != 0) {
                return NALU_REJECT;
            }
            if (nalUnitType == 0 || nalUnitType == 2 || nalUnitType == 4
                    || nalUnitType == 6 || nalUnitType == 8) {
                return NALU_VCL_MATCH;
            }
            return NALU_REJECT;
        }
        // Reject VPS (32), SPS (33), PPS (34), EOS (36), EOB (37), DV EL (63), reserved.
        // Allow AUD (35), FD_NUT filler (38), PREFIX_SEI (39), SUFFIX_SEI (40), and DV RPU (62).
        if (nalUnitType == 35 || nalUnitType == 38 || nalUnitType == 39
                || nalUnitType == 40 || nalUnitType == 62) {
            return NALU_NON_VCL_OK;
        }
        return NALU_REJECT;
    }

    private static int classifyHevcIdrHeader(int b0, int b1) {
        if ((b0 & 0x80) != 0) {
            return NALU_REJECT;
        }
        int temporalIdPlus1 = b1 & 0x07;
        if (temporalIdPlus1 == 0) {
            return NALU_REJECT;
        }
        int nalUnitType = (b0 >>> 1) & 0x3F;
        int layerId = ((b0 & 0x01) << 5) | ((b1 & 0xF8) >>> 3);
        if (nalUnitType <= 31) {
            if (layerId != 0) {
                return NALU_REJECT;
            }
            // Closed-GOP IDR only: IDR_W_RADL (19) or IDR_N_LP (20). CRA (21) is open-GOP.
            return (nalUnitType == 19 || nalUnitType == 20) ? NALU_VCL_MATCH : NALU_REJECT;
        }
        if (nalUnitType == 32 || nalUnitType == 33 || nalUnitType == 34 || nalUnitType == 35
                || nalUnitType == 38 || nalUnitType == 39 || nalUnitType == 40
                || nalUnitType == 62) {
            return NALU_NON_VCL_OK;
        }
        return NALU_REJECT;
    }

    private static boolean classifyLengthPrefixed(
            int codec, byte[] data, int offset, int length, int naluLengthSize, boolean wantIdr) {
        int pos = offset;
        int end = offset + length;
        int minHeader = headerSizeForCodec(codec);
        int vclCount = 0;

        while (pos < end) {
            if (end - pos < naluLengthSize) {
                return false;
            }
            long nalLen = readUnsignedBigEndian(data, pos, naluLengthSize);
            pos += naluLengthSize;
            if (nalLen > end - pos) {
                return false;
            }
            if (nalLen == 0) {
                continue;
            }
            if (nalLen < minHeader) {
                return false;
            }
            int b0 = data[pos] & 0xFF;
            int b1 = minHeader == 2 ? (data[pos + 1] & 0xFF) : 0;
            int result = classifyNaluHeader(codec, b0, b1, wantIdr);
            if (result == NALU_REJECT) {
                return false;
            }
            if (result == NALU_VCL_MATCH) {
                vclCount++;
            }
            pos += (int) nalLen;
        }
        return vclCount > 0;
    }

    private static boolean classifyAnnexBArray(
            int codec, byte[] data, int offset, int length, boolean wantIdr) {
        int end = offset + length;
        int minHeader = headerSizeForCodec(codec);
        int vclCount = 0;

        int pos = findFirstAnnexBStartCodeArray(data, offset, end);
        if (pos < 0) {
            return false;
        }

        while (pos < end) {
            int nextCode = findNextStartCodeArray(data, pos, end);
            int nalEnd = nextCode < 0 ? end : trimPrecedingZeroArray(data, pos, nextCode);
            if (nalEnd - pos < minHeader) {
                return false;
            }
            int b0 = data[pos] & 0xFF;
            int b1 = minHeader == 2 ? (data[pos + 1] & 0xFF) : 0;
            int result = classifyNaluHeader(codec, b0, b1, wantIdr);
            if (result == NALU_REJECT) {
                return false;
            }
            if (result == NALU_VCL_MATCH) {
                vclCount++;
            }
            if (nextCode < 0) {
                break;
            }
            pos = nextCode + 3;
            if (pos >= end) {
                return false; // trailing empty start code
            }
        }
        return vclCount > 0;
    }

    private static boolean classifyAnnexBBuffer(
            int codec, ByteBuffer data, int offset, int length, boolean wantIdr) {
        int end = offset + length;
        int minHeader = headerSizeForCodec(codec);
        int vclCount = 0;

        int pos = findFirstAnnexBStartCodeBuffer(data, offset, end);
        if (pos < 0) {
            return false;
        }

        while (pos < end) {
            int nextCode = findNextStartCodeBuffer(data, pos, end);
            int nalEnd = nextCode < 0 ? end : trimPrecedingZeroBuffer(data, pos, nextCode);
            if (nalEnd - pos < minHeader) {
                return false;
            }
            int b0 = data.get(pos) & 0xFF;
            int b1 = minHeader == 2 ? (data.get(pos + 1) & 0xFF) : 0;
            int result = classifyNaluHeader(codec, b0, b1, wantIdr);
            if (result == NALU_REJECT) {
                return false;
            }
            if (result == NALU_VCL_MATCH) {
                vclCount++;
            }
            if (nextCode < 0) {
                break;
            }
            pos = nextCode + 3;
            if (pos >= end) {
                return false; // trailing empty start code
            }
        }
        return vclCount > 0;
    }

    /**
     * Validates that the Annex-B payload starts with a 3-byte ({@code 00 00 01}) or 4+-byte
     * ({@code 00 00 00 01}) start code (with only zero padding allowed before it), returning the
     * index of the first byte of the first NALU, or {@code -1} if malformed.
     */
    private static int findFirstAnnexBStartCodeArray(byte[] data, int offset, int end) {
        int zeros = 0;
        for (int i = offset; i < end; i++) {
            int b = data[i] & 0xFF;
            if (b == 0) {
                zeros++;
            } else if (b == 1 && zeros >= 2) {
                return i + 1 < end ? i + 1 : -1;
            } else {
                return -1;
            }
        }
        return -1;
    }

    private static int findFirstAnnexBStartCodeBuffer(ByteBuffer data, int offset, int end) {
        int zeros = 0;
        for (int i = offset; i < end; i++) {
            int b = data.get(i) & 0xFF;
            if (b == 0) {
                zeros++;
            } else if (b == 1 && zeros >= 2) {
                return i + 1 < end ? i + 1 : -1;
            } else {
                return -1;
            }
        }
        return -1;
    }

    /** Returns the index of the first byte of the next {@code 00 00 01} sequence, or {@code -1}. */
    private static int findNextStartCodeArray(byte[] data, int from, int end) {
        int limit = end - 2;
        for (int i = from; i < limit; i++) {
            if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
                return i;
            }
        }
        return -1;
    }

    private static int findNextStartCodeBuffer(ByteBuffer data, int from, int end) {
        int limit = end - 2;
        for (int i = from; i < limit; i++) {
            if (data.get(i) == 0 && data.get(i + 1) == 0 && data.get(i + 2) == 1) {
                return i;
            }
        }
        return -1;
    }

    private static int trimPrecedingZeroArray(byte[] data, int nalStart, int startCode3Pos) {
        int nalEnd = startCode3Pos;
        while (nalEnd > nalStart && data[nalEnd - 1] == 0) {
            nalEnd--;
        }
        return nalEnd;
    }

    private static int trimPrecedingZeroBuffer(ByteBuffer data, int nalStart, int startCode3Pos) {
        int nalEnd = startCode3Pos;
        while (nalEnd > nalStart && data.get(nalEnd - 1) == 0) {
            nalEnd--;
        }
        return nalEnd;
    }

    static long readUnsignedBigEndian(byte[] data, int offset, int byteCount) {
        return switch (byteCount) {
            case 4 -> ((data[offset] & 0xFFL) << 24)
                    | ((data[offset + 1] & 0xFFL) << 16)
                    | ((data[offset + 2] & 0xFFL) << 8)
                    | (data[offset + 3] & 0xFFL);
            case 3 -> ((data[offset] & 0xFFL) << 16)
                    | ((data[offset + 1] & 0xFFL) << 8)
                    | (data[offset + 2] & 0xFFL);
            case 2 -> ((data[offset] & 0xFFL) << 8)
                    | (data[offset + 1] & 0xFFL);
            case 1 -> data[offset] & 0xFFL;
            default -> throw new IllegalArgumentException("Unsupported NALU length size: " + byteCount);
        };
    }

    private static boolean isValidSlice(byte[] data, int offset, int length) {
        return data != null && offset >= 0 && length > 0
                && offset <= data.length && length <= data.length - offset;
    }
}
