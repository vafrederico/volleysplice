package com.volleycut.video;

import static org.junit.Assert.*;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import org.junit.Test;

public final class BitstreamFrameClassifierTest {

    @Test
    public void h264NonReferenceAvccAcrossAllNaluLengthSizes() {
        for (int lenSize = 1; lenSize <= 4; lenSize++) {
            // Non-ref slice (type 1, nal_ref_idc = 0 -> 0x01) with AUD (9), SEI (6), Filler (12)
            byte[] nonRef = lengthPrefixed(lenSize,
                    new byte[]{0x09, 0x30},
                    new byte[]{0x06, 0x05, 0x01, 0x02},
                    new byte[]{0x0C, (byte) 0xFF},
                    new byte[]{0x01, (byte) 0x9A, 0x24});
            assertTrue("lenSize=" + lenSize,
                    BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", nonRef, 0, nonRef.length, lenSize));
            assertFalse("lenSize=" + lenSize,
                    BitstreamFrameClassifier.isIdrLengthPrefixed("video/avc", nonRef, 0, nonRef.length, lenSize));

            // Multi-slice non-ref frame
            byte[] multiSliceNonRef = lengthPrefixed(lenSize,
                    new byte[]{0x01, 0x11},
                    new byte[]{0x01, 0x22});
            assertTrue(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                    "video/avc", multiSliceNonRef, 0, multiSliceNonRef.length, lenSize));
        }
    }

    @Test
    public void h264RejectsReferenceSlicesIdrAndParameterSets() {
        // Reference slice: nal_ref_idc = 1 (0x21), 2 (0x41), 3 (0x61)
        for (int hdr : new int[]{0x21, 0x41, 0x61, 0x22, 0x43, 0x64}) {
            byte[] sample = lengthPrefixed(4, new byte[]{(byte) hdr, 0x10, 0x20});
            assertFalse("hdr=0x" + Integer.toHexString(hdr),
                    BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", sample, 0, sample.length, 4));
            assertFalse("hdr=0x" + Integer.toHexString(hdr),
                    BitstreamFrameClassifier.isIdrLengthPrefixed("video/avc", sample, 0, sample.length, 4));
        }

        // Mixed non-ref + ref slice in one access unit -> must return false
        byte[] mixed = lengthPrefixed(4, new byte[]{0x01, 0x10}, new byte[]{0x41, 0x20});
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", mixed, 0, mixed.length, 4));

        // IDR (type 5) -> never disposable, always IDR
        byte[] idr = lengthPrefixed(4,
                new byte[]{0x09, 0x10},
                new byte[]{0x67, 0x42, 0x00, 0x1F}, // SPS (7)
                new byte[]{0x68, (byte) 0xCE, 0x3C}, // PPS (8)
                new byte[]{0x65, (byte) 0x88, (byte) 0x84}); // IDR (5)
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", idr, 0, idr.length, 4));
        assertTrue(BitstreamFrameClassifier.isIdrLengthPrefixed("video/avc", idr, 0, idr.length, 4));

        // Even malformed IDR with nal_ref_idc == 0 (0x05) is never disposable
        byte[] idrZeroRef = lengthPrefixed(4, new byte[]{0x05, (byte) 0x88});
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", idrZeroRef, 0, idrZeroRef.length, 4));
        assertTrue(BitstreamFrameClassifier.isIdrLengthPrefixed("video/avc", idrZeroRef, 0, idrZeroRef.length, 4));

        // Non-ref slice accompanied by parameter sets (SPS=7, PPS=8, SPS_EXT=13, SUBSET_SPS=15)
        for (int paramType : new int[]{7, 8, 13, 15}) {
            byte[] withParam = lengthPrefixed(4,
                    new byte[]{(byte) (0x60 | paramType), 0x01},
                    new byte[]{0x01, 0x02});
            assertFalse("paramType=" + paramType,
                    BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", withParam, 0, withParam.length, 4));
        }

        // Non-VCL only (AUD + SEI) -> no VCL NALU -> false
        byte[] nonVclOnly = lengthPrefixed(4, new byte[]{0x09, 0x10}, new byte[]{0x06, 0x05});
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", nonVclOnly, 0, nonVclOnly.length, 4));
        assertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed("video/avc", nonVclOnly, 0, nonVclOnly.length, 4));

        // Forbidden zero bit set (0x81) -> malformed -> false
        byte[] forbidden = lengthPrefixed(4, new byte[]{(byte) 0x81, 0x10});
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", forbidden, 0, forbidden.length, 4));
    }

    @Test
    public void hevcAndDolbyVisionClassificationRules() {
        String[] hevcMimes = {"video/hevc", "video/dolby-vision"};
        int[] disposableTypes = {0, 2, 4, 6, 8}; // TRAIL_N, TSA_N, STSA_N, RADL_N, RASL_N
        int[] referenceTypes = {1, 3, 5, 7, 9, 16, 17, 18, 21}; // *_R, BLA, CRA (open-GOP)
        int[] idrTypes = {19, 20}; // IDR_W_RADL, IDR_N_LP

        for (String mime : hevcMimes) {
            for (int type : disposableTypes) {
                byte[] sample = lengthPrefixed(4,
                        hevcNalu(35, 0, 1, 0x50), // AUD
                        hevcNalu(39, 0, 1, 0x01), // PREFIX_SEI
                        hevcNalu(type, 0, 2, 0xAA, 0xBB),
                        hevcNalu(62, 0, 1, 0x7E)); // Dolby Vision RPU
                assertTrue(mime + " type=" + type,
                        BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, sample, 0, sample.length, 4));
                assertFalse(mime + " type=" + type,
                        BitstreamFrameClassifier.isIdrLengthPrefixed(mime, sample, 0, sample.length, 4));
            }

            for (int type : referenceTypes) {
                byte[] sample = lengthPrefixed(4, hevcNalu(type, 0, 1, 0xAA));
                assertFalse(mime + " ref type=" + type,
                        BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, sample, 0, sample.length, 4));
                assertFalse(mime + " not IDR type=" + type,
                        BitstreamFrameClassifier.isIdrLengthPrefixed(mime, sample, 0, sample.length, 4));
            }

            for (int type : idrTypes) {
                byte[] sample = lengthPrefixed(4,
                        hevcNalu(32, 0, 1, 0x01), // VPS
                        hevcNalu(33, 0, 1, 0x02), // SPS
                        hevcNalu(34, 0, 1, 0x03), // PPS
                        hevcNalu(type, 0, 1, 0xAA));
                assertFalse(mime + " idr type=" + type,
                        BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, sample, 0, sample.length, 4));
                assertTrue(mime + " idr type=" + type,
                        BitstreamFrameClassifier.isIdrLengthPrefixed(mime, sample, 0, sample.length, 4));
            }

            // Parameter sets alongside TRAIL_N must NOT be disposable
            for (int psType : new int[]{32, 33, 34, 63}) {
                byte[] withPs = lengthPrefixed(4,
                        hevcNalu(psType, 0, 1, 0x01),
                        hevcNalu(0, 0, 1, 0xAA));
                assertFalse(mime + " psType=" + psType,
                        BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, withPs, 0, withPs.length, 4));
            }

            // Invalid temporal_id_plus1 == 0 or non-zero layer_id -> fail-safe false
            byte[] badTid = lengthPrefixed(4, hevcNalu(0, 0, 0, 0xAA));
            assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, badTid, 0, badTid.length, 4));
            byte[] nonZeroLayer = lengthPrefixed(4, hevcNalu(0, 1, 1, 0xAA));
            assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, nonZeroLayer, 0, nonZeroLayer.length, 4));
            // Single-byte truncated HEVC NALU -> false
            byte[] truncatedNalu = lengthPrefixed(4, new byte[]{0x00});
            assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(mime, truncatedNalu, 0, truncatedNalu.length, 4));
        }
    }

    @Test
    public void annexBSupports3And4ByteStartCodesAndDirectAndHeapBuffersWithoutMutatingState() {
        byte[] avcNonRef = annexB(
                true, new byte[]{0x09, 0x10},
                false, new byte[]{0x01, 0x55, 0x00, 0x00, 0x03, 0x01}); // includes emulation prevention 00 00 03
        byte[] avcIdr = annexB(
                true, new byte[]{0x67, 0x42},
                false, new byte[]{0x65, (byte) 0x88, 0x11});
        byte[] hevcNonRef = annexB(
                false, hevcNalu(35, 0, 1, 0x50),
                true, hevcNalu(0, 0, 2, 0x77, 0x88));

        for (boolean direct : new boolean[]{false, true}) {
            ByteBuffer buf = direct ? ByteBuffer.allocateDirect(avcNonRef.length + 10)
                    : ByteBuffer.allocate(avcNonRef.length + 10);
            buf.position(3);
            buf.put(avcNonRef);
            buf.position(2);
            buf.limit(3 + avcNonRef.length);
            assertTrue("direct=" + direct,
                    BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", buf, 3, avcNonRef.length));
            assertEquals("position must be unchanged", 2, buf.position());
            assertEquals("limit must be unchanged", 3 + avcNonRef.length, buf.limit());

            ByteBuffer idrBuf = direct ? ByteBuffer.allocateDirect(avcIdr.length)
                    : ByteBuffer.allocate(avcIdr.length);
            idrBuf.put(avcIdr).flip();
            assertFalse(BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", idrBuf, 0, avcIdr.length));

            ByteBuffer hevcBuf = direct ? ByteBuffer.allocateDirect(hevcNonRef.length)
                    : ByteBuffer.allocate(hevcNonRef.length);
            hevcBuf.put(hevcNonRef).flip();
            assertTrue(BitstreamFrameClassifier.isNonReferenceAnnexB("video/hevc", hevcBuf, 0, hevcNonRef.length));
        }
    }

    @Test
    public void malformedAndUnknownCodecsAlwaysFailSafeToFalse() {
        byte[] validAvcNonRef = lengthPrefixed(4, new byte[]{0x01, 0x10});
        // Unknown MIME types
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/vp9", validAvcNonRef, 0, validAvcNonRef.length, 4));
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/av01", validAvcNonRef, 0, validAvcNonRef.length, 4));
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("audio/mp4a-latm", validAvcNonRef, 0, validAvcNonRef.length, 4));
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(null, validAvcNonRef, 0, validAvcNonRef.length, 4));

        // Corrupt length prefixes
        byte[] tooLong = new byte[]{0x00, 0x00, 0x00, 0x10, 0x01, 0x02};
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", tooLong, 0, tooLong.length, 4));
        byte[] unsignedOverflowLen = new byte[]{(byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF, 0x01};
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", unsignedOverflowLen, 0, unsignedOverflowLen.length, 4));
        byte[] truncatedPrefix = new byte[]{0x00, 0x00, 0x01};
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", truncatedPrefix, 0, truncatedPrefix.length, 4));
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", validAvcNonRef, 0, validAvcNonRef.length, 0));
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", validAvcNonRef, 0, validAvcNonRef.length, 5));
        assertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed("video/avc", null, 0, 4, 4));

        // Malformed Annex-B inputs
        byte[] noStartCode = new byte[]{0x01, 0x02, 0x03, 0x04};
        assertFalse(BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", ByteBuffer.wrap(noStartCode), 0, noStartCode.length));
        byte[] emptyNalu = new byte[]{0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x01, 0x10};
        assertFalse(BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", ByteBuffer.wrap(emptyNalu), 0, emptyNalu.length));
        byte[] trailingStartCode = new byte[]{0x00, 0x00, 0x00, 0x01, 0x01, 0x10, 0x00, 0x00, 0x01};
        assertFalse(BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", ByteBuffer.wrap(trailingStartCode), 0, trailingStartCode.length));
        assertFalse(BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", ByteBuffer.wrap(validAvcNonRef), -1, 2));
        assertFalse(BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", ByteBuffer.wrap(validAvcNonRef), 0, 999));
    }

    private static byte[] hevcNalu(int type, int layerId, int temporalIdPlus1, int... payload) {
        byte[] out = new byte[2 + payload.length];
        out[0] = (byte) (((type & 0x3F) << 1) | ((layerId >>> 5) & 0x01));
        out[1] = (byte) (((layerId & 0x1F) << 3) | (temporalIdPlus1 & 0x07));
        for (int i = 0; i < payload.length; i++) {
            out[2 + i] = (byte) payload[i];
        }
        return out;
    }

    private static byte[] lengthPrefixed(int naluLengthSize, byte[]... nalus) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (byte[] nalu : nalus) {
            int len = nalu.length;
            for (int shift = (naluLengthSize - 1) * 8; shift >= 0; shift -= 8) {
                out.write((len >>> shift) & 0xFF);
            }
            out.write(nalu, 0, len);
        }
        return out.toByteArray();
    }

    private static byte[] annexB(Object... items) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (int i = 0; i < items.length; i += 2) {
            boolean fourByte = (Boolean) items[i];
            byte[] nalu = (byte[]) items[i + 1];
            if (fourByte) out.write(0);
            out.write(0);
            out.write(0);
            out.write(1);
            out.write(nalu, 0, nalu.length);
        }
        return out.toByteArray();
    }
}
