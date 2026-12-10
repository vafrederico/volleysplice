package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import android.media.AudioFormat;

import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * JVM unit tests for {@link SpecialistFrameDecoder#planSegment} and
 * {@link NativeAudioDecoder#pcmToMono} bit-exact parity.
 */
public final class SpecialistFrameDecoderPlanTest {

    @Test
    public void plansExactMaterializedPtsAndTightDecodeEndWithBFrameReordering() {
        // 30fps-like decode order with B-frame reordering across 2 GOPs (sync at 0 and 12).
        // Decode indices:
        // GOP 0: 0(I:0ms), 1(P:100ms), 2(B:33ms), 3(B:67ms), 4(P:200ms), 5(B:133ms), 6(B:167ms),
        //        7(P:300ms), 8(B:233ms), 9(B:267ms), 10(P:367ms), 11(B:333ms)
        // GOP 1: 12(I:400ms), 13(P:500ms), 14(B:433ms), 15(B:467ms), 16(P:600ms), 17(B:533ms),
        //        18(B:567ms), 19(P:700ms), 20(B:633ms), 21(B:667ms)
        long[] pts = new long[]{
                0L, 100_000L, 33_333L, 66_667L, 200_000L, 133_333L, 166_667L,
                300_000L, 233_333L, 266_667L, 366_667L, 333_333L,
                400_000L, 500_000L, 433_333L, 466_667L, 600_000L, 533_333L,
                566_667L, 700_000L, 633_333L, 666_667L
        };
        int[] syncIndices = new int[]{0, 12};
        // Request 466.667ms (serving) and 533.333ms (sideSwitch) inside GOP 1.
        List<SpecialistFrameDecoder.Request> requests = List.of(
                new SpecialistFrameDecoder.Request(0.466667, true, false),
                new SpecialistFrameDecoder.Request(0.533333, false, true)
        );
        SpecialistFrameDecoder.SegmentPlan plan = SpecialistFrameDecoder.planSegment(
                pts, syncIndices, 12, requests, 5_000_000L, true, idx -> true
        );

        assertEquals(12, plan.seekSampleIndex());
        assertEquals(Set.of(466_667L, 533_333L), plan.materializedPts());
        // Packet 17 holds 533_333us in decode order (packet 16 is its future P-ref at 600_000us).
        // Stopping at 18 feeds [12..17] + EOS, skipping packets 18..21 completely!
        assertEquals(18, plan.endSampleIndexExclusive());
        assertFalse(plan.materializedPts().contains(400_000L));
        assertFalse(plan.materializedPts().contains(500_000L));
        assertFalse(plan.materializedPts().contains(600_000L));
    }

    @Test
    public void stepsSeekIndexBackForExactServingFrameBeforeSyncSample() {
        // Sync at 0 (PTS 0) and 6 (PTS 200ms). Target is 166.667ms at decode index 5 (before sync 6).
        // Even if initialSeekIdx mistakenly lands on 6 (e.g. open-GOP sync quirk), exactServingFrames
        // must step back to sync 0.
        long[] pts = new long[]{
                0L, 66_667L, 33_333L, 133_333L, 100_000L, 166_667L,
                200_000L, 266_667L, 233_333L
        };
        int[] syncIndices = new int[]{0, 6};
        List<SpecialistFrameDecoder.Request> requests = List.of(
                new SpecialistFrameDecoder.Request(0.166667, true, false)
        );
        SpecialistFrameDecoder.SegmentPlan plan = SpecialistFrameDecoder.planSegment(
                pts, syncIndices, 6, requests, 5_000_000L, true, idx -> idx == 0
        );

        assertEquals(0, plan.seekSampleIndex());
        assertTrue(plan.materializedPts().contains(166_667L));
        assertEquals(6, plan.endSampleIndexExclusive());
    }

    @Test
    public void openGopCraKeepsSyncMaterializedWhenLeadingFrameMayBeDropped() {
        // Sync at 0 (IDR: 0ms) and 4 (CRA: 200ms). Packet 5 is a leading frame at 199.5ms (< CRA 200ms
        // but within 1ms of target 200ms). Both 199.5ms (in case it is RADL) and 200ms (in case it
        // is RASL and discarded by decoder) must be materialized.
        long[] pts = new long[]{
                0L, 50_000L, 100_000L, 150_000L,
                200_000L, 199_500L, 250_000L, 300_000L
        };
        int[] syncIndices = new int[]{0, 4};
        List<SpecialistFrameDecoder.Request> requests = List.of(
                new SpecialistFrameDecoder.Request(0.200, false, true)
        );
        SpecialistFrameDecoder.SegmentPlan plan = SpecialistFrameDecoder.planSegment(
                pts, syncIndices, 4, requests, 5_000_000L, false, idx -> idx == 0
        );

        assertEquals(4, plan.seekSampleIndex());
        assertTrue(plan.materializedPts().contains(199_500L));
        assertTrue(plan.materializedPts().contains(200_000L));
        assertEquals(6, plan.endSampleIndexExclusive());
    }

    @Test
    public void includesTerminalFallbackWhenRequestIsNearEndBeyondLastFrame() {
        // Stream ends at 9.80s, declared duration is 10.00s, request asks for 9.95s.
        long[] pts = new long[]{
                9_000_000L, 9_200_000L, 9_400_000L, 9_600_000L, 9_800_000L
        };
        int[] syncIndices = new int[]{0};
        List<SpecialistFrameDecoder.Request> requests = List.of(
                new SpecialistFrameDecoder.Request(9.95, false, true)
        );
        SpecialistFrameDecoder.SegmentPlan plan = SpecialistFrameDecoder.planSegment(
                pts, syncIndices, 0, requests, 10_000_000L, false, idx -> true
        );

        assertEquals(0, plan.seekSampleIndex());
        assertEquals(pts.length, plan.endSampleIndexExclusive());
        assertTrue(plan.materializedPts().contains(9_800_000L));
    }

    @Test
    public void pcmToMonoMatchesReferenceBitForBitAcrossChannelCountsAndEncodings()
            throws IOException {
        Random rng = new Random(20260410L);
        int[] channelCounts = {1, 2, 6};
        for (int channels : channelCounts) {
            int frames = 257;
            int offsetBytes = 6;
            int payloadBytes = frames * channels * 2;
            ByteBuffer buf = ByteBuffer.allocateDirect(offsetBytes + payloadBytes + 4)
                    .order(ByteOrder.nativeOrder());
            // Fill padding + edge values + random samples.
            for (int i = 0; i < offsetBytes; i++) buf.put((byte) 0x5A);
            for (int f = 0; f < frames; f++) {
                for (int c = 0; c < channels; c++) {
                    short s;
                    if (f == 0) s = Short.MIN_VALUE;
                    else if (f == 1) s = Short.MAX_VALUE;
                    else if (f == 2) s = (short) ((c % 2 == 0) ? -1 : 1);
                    else if (f == 3) s = 0;
                    else s = (short) (rng.nextInt(65536) - 32768);
                    buf.putShort(s);
                }
            }
            float[] expected = referencePcmToMono(
                    buf, offsetBytes, payloadBytes, channels, AudioFormat.ENCODING_PCM_16BIT
            );
            float[] actualNoScratch = NativeAudioDecoder.pcmToMono(
                    buf, offsetBytes, payloadBytes, channels, AudioFormat.ENCODING_PCM_16BIT
            );
            short[] scratch = new short[frames * channels + 16];
            float[] actualWithScratch = NativeAudioDecoder.pcmToMono(
                    buf, offsetBytes, payloadBytes, channels, AudioFormat.ENCODING_PCM_16BIT, scratch
            );
            assertFloatArrayBitExact(expected, actualNoScratch);
            assertFloatArrayBitExact(expected, actualWithScratch);
        }

        // Float PCM 2-channel parity.
        int floatFrames = 128;
        int floatOffset = 8;
        int floatBytes = floatFrames * 2 * 4;
        ByteBuffer floatBuf = ByteBuffer.allocateDirect(floatOffset + floatBytes)
                .order(ByteOrder.nativeOrder());
        floatBuf.position(floatOffset);
        for (int i = 0; i < floatFrames * 2; i++) {
            floatBuf.putFloat((rng.nextFloat() * 2f) - 1f);
        }
        float[] expectedFloat = referencePcmToMono(
                floatBuf, floatOffset, floatBytes, 2, AudioFormat.ENCODING_PCM_FLOAT
        );
        float[] actualFloat = NativeAudioDecoder.pcmToMono(
                floatBuf, floatOffset, floatBytes, 2, AudioFormat.ENCODING_PCM_FLOAT
        );
        assertFloatArrayBitExact(expectedFloat, actualFloat);

        assertThrows(IOException.class, () -> NativeAudioDecoder.pcmToMono(
                floatBuf, 0, 16, 2, AudioFormat.ENCODING_PCM_8BIT
        ));
    }

    private static float[] referencePcmToMono(
            ByteBuffer source, int offset, int size, int channels, int encoding) {
        ByteBuffer buffer = source.duplicate().order(ByteOrder.nativeOrder());
        buffer.position(offset);
        buffer.limit(offset + size);
        int bytesPerSample = encoding == AudioFormat.ENCODING_PCM_FLOAT ? 4 : 2;
        int frames = size / bytesPerSample / channels;
        float[] mono = new float[frames];
        for (int frame = 0; frame < frames; frame++) {
            double total = 0;
            for (int channel = 0; channel < channels; channel++) {
                total += encoding == AudioFormat.ENCODING_PCM_FLOAT
                        ? buffer.getFloat()
                        : buffer.getShort() / 32768f;
            }
            mono[frame] = (float) (total / channels);
        }
        return mono;
    }

    private static void assertFloatArrayBitExact(float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length);
        int[] expectedBits = new int[expected.length];
        int[] actualBits = new int[actual.length];
        for (int i = 0; i < expected.length; i++) {
            expectedBits[i] = Float.floatToRawIntBits(expected[i]);
            actualBits[i] = Float.floatToRawIntBits(actual[i]);
        }
        assertArrayEquals(expectedBits, actualBits);
    }
}
