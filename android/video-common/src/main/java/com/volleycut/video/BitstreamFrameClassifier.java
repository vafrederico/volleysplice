package com.volleycut.video;

import java.nio.ByteBuffer;

/**
 * Fail-safe H.264 (AVC) and H.265 (HEVC / Dolby Vision HEVC base) access-unit classifier.
 *
 * <p>Identifies disposable non-reference frames that can be omitted from decoder input without
 * corrupting subsequent frames, as well as closed-GOP IDR frames for parallel chunk boundary
 * verification. Unknown codecs and malformed bitstreams always fail closed ({@code false}).
 */
public final class BitstreamFrameClassifier {
    private BitstreamFrameClassifier() {}

    /**
     * Returns {@code true} only if the length-prefixed MP4 sample (AVCC/HVCC) is guaranteed to be
     * a disposable non-reference frame with no parameter sets and at least one VCL NALU.
     */
    public static boolean isNonReferenceLengthPrefixed(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        return classifyLengthPrefixed(mime, data, offset, length, naluLengthSize, false);
    }

    /**
     * Returns {@code true} only if the length-prefixed MP4 sample (AVCC/HVCC) contains at least
     * one VCL NALU and every VCL NALU is an IDR frame (H.264 type 5; HEVC type 19 or 20).
     */
    public static boolean isIdrLengthPrefixed(
            String mime, byte[] data, int offset, int length, int naluLengthSize) {
        return classifyLengthPrefixed(mime, data, offset, length, naluLengthSize, true);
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
        int end = offset + length;
        int minHeader = headerSizeForCodec(codec);
        int pos = findFirstAnnexBStartCode(data, offset, end);
        if (pos < 0) {
            return false;
        }
        int vclCount = 0;
        while (pos < end) {
            int nextCode = findNextStartCode(data, pos, end);
            int nalEnd = nextCode < 0 ? end : trimPrecedingZero(data, pos, nextCode);
            if (nalEnd - pos < minHeader) {
                return false;
            }
            int b0 = data.get(pos) & 0xFF;
            int b1 = minHeader == 2 ? (data.get(pos + 1) & 0xFF) : 0;
            int result = classifyNaluHeader(codec, b0, b1, false);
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
                return false;
            }
        }
        return vclCount > 0;
    }

    // --- Package-private header classifiers shared with Mp4SampleReader streaming peeks ---

    static final int CODEC_UNKNOWN = 0;
    static final int CODEC_AVC = 1;
    static final int CODEC_HEVC = 2;

    static final int NALU_REJECT = -1;
    static final int NALU_NON_VCL_OK = 0;
    static final int NALU_VCL_MATCH = 1;

    static int codecKind(String mime) {
        if ("video/avc".equals(mime)) return CODEC_AVC;
        if ("video/hevc".equals(mime) || "video/dolby-vision".equals(mime)) return CODEC_HEVC;
        return CODEC_UNKNOWN;
    }

    static int headerSizeForCodec(int codec) {
        return codec == CODEC_HEVC ? 2 : 1;
    }

    static int classifyNaluHeader(int codec, int b0, int b1, boolean wantIdr) {
        if (codec == CODEC_AVC) return classifyAvcHeader(b0, wantIdr);
        if (codec == CODEC_HEVC) return classifyHevcHeader(b0, b1, wantIdr);
        return NALU_REJECT;
    }

    private static int classifyAvcHeader(int headerByte, boolean wantIdr) {
        if ((headerByte & 0x80) != 0) {
            return NALU_REJECT; // forbidden_zero_bit set
        }
        int nalRefIdc = (headerByte >>> 5) & 0x03;
        int nalUnitType = headerByte & 0x1F;
        if (wantIdr) {
            if (nalUnitType == 5) return NALU_VCL_MATCH;
            if ((nalUnitType >= 1 && nalUnitType <= 4)
                    || nalUnitType == 19 || nalUnitType == 20 || nalUnitType == 21
                    || nalUnitType == 0 || nalUnitType >= 22) {
                return NALU_REJECT;
            }
            return NALU_NON_VCL_OK;
        }
        if (nalUnitType >= 1 && nalUnitType <= 5) {
            return (nalUnitType != 5 && nalRefIdc == 0) ? NALU_VCL_MATCH : NALU_REJECT;
        }
        // Reject parameter sets (7, 8, 13, 15), EOS/EOStream, extensions, reserved.
        return (nalUnitType == 6 || nalUnitType == 9 || nalUnitType == 12)
                ? NALU_NON_VCL_OK : NALU_REJECT;
    }

    private static int classifyHevcHeader(int b0, int b1, boolean wantIdr) {
        if ((b0 & 0x80) != 0 || (b1 & 0x07) == 0) {
            return NALU_REJECT; // forbidden_zero_bit set or invalid nuh_temporal_id_plus1
        }
        int nalUnitType = (b0 >>> 1) & 0x3F;
        int layerId = ((b0 & 0x01) << 5) | ((b1 & 0xF8) >>> 3);
        if (nalUnitType <= 31) {
            if (layerId != 0) return NALU_REJECT;
            if (wantIdr) {
                // Closed-GOP IDR only: IDR_W_RADL (19) or IDR_N_LP (20); CRA (21) is open-GOP.
                return (nalUnitType == 19 || nalUnitType == 20) ? NALU_VCL_MATCH : NALU_REJECT;
            }
            // Non-reference sub-layer types: TRAIL_N (0), TSA_N (2), STSA_N (4), RADL_N (6), RASL_N (8).
            return (nalUnitType == 0 || nalUnitType == 2 || nalUnitType == 4
                    || nalUnitType == 6 || nalUnitType == 8) ? NALU_VCL_MATCH : NALU_REJECT;
        }
        if (nalUnitType == 35 || nalUnitType == 38 || nalUnitType == 39
                || nalUnitType == 40 || nalUnitType == 62) {
            return NALU_NON_VCL_OK;
        }
        if (wantIdr && (nalUnitType == 32 || nalUnitType == 33 || nalUnitType == 34)) {
            return NALU_NON_VCL_OK;
        }
        return NALU_REJECT;
    }

    private static boolean classifyLengthPrefixed(
            String mime, byte[] data, int offset, int length, int naluLengthSize, boolean wantIdr) {
        int codec = codecKind(mime);
        if (codec == CODEC_UNKNOWN || data == null || offset < 0 || length <= 0
                || offset > data.length || length > data.length - offset
                || naluLengthSize < 1 || naluLengthSize > 4) {
            return false;
        }
        int pos = offset;
        int end = offset + length;
        int minHeader = headerSizeForCodec(codec);
        int vclCount = 0;

        while (pos < end) {
            if (end - pos < naluLengthSize) return false;
            long nalLen = readUnsignedBigEndian(data, pos, naluLengthSize);
            pos += naluLengthSize;
            if (nalLen > end - pos) return false;
            if (nalLen == 0) continue;
            if (nalLen < minHeader) return false;
            int b0 = data[pos] & 0xFF;
            int b1 = minHeader == 2 ? (data[pos + 1] & 0xFF) : 0;
            int result = classifyNaluHeader(codec, b0, b1, wantIdr);
            if (result == NALU_REJECT) return false;
            if (result == NALU_VCL_MATCH) vclCount++;
            pos += (int) nalLen;
        }
        return vclCount > 0;
    }

    private static int findFirstAnnexBStartCode(ByteBuffer data, int offset, int end) {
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

    private static int findNextStartCode(ByteBuffer data, int from, int end) {
        int limit = end - 2;
        for (int i = from; i < limit; i++) {
            if (data.get(i) == 0 && data.get(i + 1) == 0 && data.get(i + 2) == 1) {
                return i;
            }
        }
        return -1;
    }

    private static int trimPrecedingZero(ByteBuffer data, int nalStart, int startCode3Pos) {
        int nalEnd = startCode3Pos;
        while (nalEnd > nalStart && data.get(nalEnd - 1) == 0) {
            nalEnd--;
        }
        return nalEnd;
    }

    static long readUnsignedBigEndian(byte[] data, int offset, int byteCount) {
        if (byteCount < 1 || byteCount > 4) {
            throw new IllegalArgumentException("Unsupported NALU length size: " + byteCount);
        }
        long value = 0L;
        for (int i = 0; i < byteCount; i++) {
            value = (value << 8) | (data[offset + i] & 0xFFL);
        }
        return value;
    }
}
