package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.volleycut.video.YuvColorConversion;

import org.json.JSONArray;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class NativeVideoDecoderOptimizationTest {
    @Rule
    public final TemporaryFolder tempFolder = new TemporaryFolder();

    @Test
    public void computePacketBoundsSkipsLeadingAndTrailingDeadFootageOnVerifiedIdr() {
        int total = 600;
        long[] decodeOrderPts = new long[total];
        long[] sortedPts = new long[total];
        for (int i = 0; i < total; i++) {
            decodeOrderPts[i] = i * 33_333L;
            sortedPts[i] = decodeOrderPts[i];
        }
        // Clean closed-GOP cuts every 60 frames; mark cut 240 as non-IDR to verify fallback to 180.
        int[] cuts = {0, 60, 120, 180, 240, 300, 360, 420, 480, 540};
        Set<Long> materialized = new HashSet<>();
        for (int i = 250; i <= 380; i += 10) {
            materialized.add(decodeOrderPts[i]);
        }

        NativeVideoDecoder.PacketBounds bounds = NativeVideoDecoder.computePacketBounds(
                decodeOrderPts,
                sortedPts,
                total,
                cuts,
                materialized,
                idx -> idx != 240
        );

        // Cut 240 is <= 250*33333 but not verified IDR, so it must fall back to verified cut 180.
        assertEquals(180, bounds.startPacketIdx());
        // Last materialized packet is 380, so endPacketIdx = 381 (skips 381..599).
        assertEquals(381, bounds.endPacketIdx());
    }

    @Test
    public void computePacketBoundsHandlesBFrameReorderAtTail() {
        // Decode order: I(0), P(3), B(1), B(2), P(6), B(4), B(5)
        long[] decodePts = {0L, 3000L, 1000L, 2000L, 6000L, 4000L, 5000L};
        long[] sortedPts = {0L, 1000L, 2000L, 3000L, 4000L, 5000L, 6000L};
        Set<Long> materialized = Set.of(1000L, 2000L);

        NativeVideoDecoder.PacketBounds bounds = NativeVideoDecoder.computePacketBounds(
                decodePts,
                sortedPts,
                decodePts.length,
                new int[]{0},
                materialized,
                idx -> idx == 0
        );

        assertEquals(0, bounds.startPacketIdx());
        // B(2) is at decode index 3 (and its reference P(3) is at index 1), so endPacketIdx = 4.
        assertEquals(4, bounds.endPacketIdx());
    }

    @Test
    public void planChunksBalancesThreeChunksWithoutSplittingRepeatedPts() {
        int totalPackets = 600;
        long[] decodePts = new long[totalPackets];
        for (int i = 0; i < totalPackets; i++) {
            decodePts[i] = i * 16_667L;
        }
        int[] cuts = {0, 100, 200, 300, 400, 500};
        // Include repeated PTS values right around cut boundaries (cut 200 and cut 400).
        long[] selected = {
                decodePts[10], decodePts[50], decodePts[199], decodePts[199],
                decodePts[200], decodePts[200], decodePts[260], decodePts[350],
                decodePts[400], decodePts[400], decodePts[450], decodePts[520]
        };
        // Shared frames cover only the first two chunks (chunk 2 has 0 shared frames).
        long[] shared = {
                decodePts[20], decodePts[150], decodePts[200], decodePts[200], decodePts[310]
        };
        Set<Long> materialized = new HashSet<>();
        for (long p : selected) materialized.add(p);
        for (long p : shared) materialized.add(p);

        List<NativeVideoDecoder.ChunkPlan> chunks = NativeVideoDecoder.planChunks(
                0,
                totalPackets,
                decodePts,
                cuts,
                selected,
                shared,
                materialized,
                3,
                idx -> true
        );

        assertEquals(3, chunks.size());

        // Chunk 0: packets [0, 200) trimmed to last materialized packet 199 + 1 = 200
        assertEquals(0, chunks.get(0).startPacketIdx());
        assertEquals(200, chunks.get(0).endPacketIdx());
        assertEquals(0, chunks.get(0).rowStart());
        assertEquals(4, chunks.get(0).rowEnd());
        assertEquals(0, chunks.get(0).sharedStart());
        assertEquals(2, chunks.get(0).sharedEnd());

        // Chunk 1: packets [200, 400) trimmed to last materialized packet 350 + 1 = 351
        assertEquals(200, chunks.get(1).startPacketIdx());
        assertEquals(351, chunks.get(1).endPacketIdx());
        assertEquals(4, chunks.get(1).rowStart());
        assertEquals(8, chunks.get(1).rowEnd());
        assertEquals(2, chunks.get(1).sharedStart());
        assertEquals(5, chunks.get(1).sharedEnd());

        // Chunk 2: packets [400, 600) trimmed to last materialized packet 520 + 1 = 521
        assertEquals(400, chunks.get(2).startPacketIdx());
        assertEquals(521, chunks.get(2).endPacketIdx());
        assertEquals(8, chunks.get(2).rowStart());
        assertEquals(12, chunks.get(2).rowEnd());
        assertEquals(5, chunks.get(2).sharedStart());
        assertEquals(5, chunks.get(2).sharedEnd());

        // Verify repeated PTS at boundaries were never split across chunks.
        for (int c = 1; c < chunks.size(); c++) {
            long prevEndPts = selected[chunks.get(c - 1).rowEnd() - 1];
            long curStartPts = selected[chunks.get(c).rowStart()];
            assertTrue("Boundary must not split repeated PTS", prevEndPts < curStartPts);
        }
    }

    @Test
    public void planChunksFallsBackToSingleChunkWhenShortOrNoVerifiedIdrCuts() {
        long[] decodePts = new long[300];
        for (int i = 0; i < decodePts.length; i++) decodePts[i] = i * 33_333L;
        long[] selected = new long[10];
        Set<Long> materialized = new HashSet<>();
        for (int i = 0; i < selected.length; i++) {
            selected[i] = decodePts[i * 25];
            materialized.add(selected[i]);
        }

        // No verified IDR cuts -> single chunk.
        List<NativeVideoDecoder.ChunkPlan> noIdr = NativeVideoDecoder.planChunks(
                0, 300, decodePts, new int[]{0, 150}, selected, null, materialized, 3, idx -> false);
        assertEquals(1, noIdr.size());
        assertEquals(0, noIdr.get(0).startPacketIdx());
        assertEquals(300, noIdr.get(0).endPacketIdx());

        // Below 240 packets -> single chunk.
        List<NativeVideoDecoder.ChunkPlan> tooShort = NativeVideoDecoder.planChunks(
                0, 200, decodePts, new int[]{0, 100}, selected, null, materialized, 3, idx -> true);
        assertEquals(1, tooShort.size());
    }

    @Test
    public void classifyPacketActionNeverSkipsMaterializedOrSyncOrReferenceFrames() {
        assertEquals(NativeVideoDecoder.PacketAction.QUEUE_MATERIALIZED,
                NativeVideoDecoder.classifyPacketAction(true, false, true));
        assertEquals(NativeVideoDecoder.PacketAction.QUEUE_MATERIALIZED,
                NativeVideoDecoder.classifyPacketAction(true, true, false));
        assertEquals(NativeVideoDecoder.PacketAction.QUEUE_DECODE_ONLY,
                NativeVideoDecoder.classifyPacketAction(false, true, true));
        assertEquals(NativeVideoDecoder.PacketAction.QUEUE_DECODE_ONLY,
                NativeVideoDecoder.classifyPacketAction(false, false, false));
        assertEquals(NativeVideoDecoder.PacketAction.SKIP_DISPOSABLE_NON_REF,
                NativeVideoDecoder.classifyPacketAction(false, false, true));
    }

    @Test
    public void indexedAssemblerMatchesSequentialTokensAndMetadataByteForByte() throws Exception {
        double[] targetSeconds = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0};
        long[] ptsUs = {0L, 500_000L, 500_000L, 1_500_000L, 2_000_000L, 2_500_000L, 3_000_000L};
        YuvColorConversion.Profile bt709 = new YuvColorConversion.Profile(
                YuvColorConversion.BT709, YuvColorConversion.LIMITED, "output", "output");
        YuvColorConversion.Profile bt601 = new YuvColorConversion.Profile(
                YuvColorConversion.BT601_NTSC, YuvColorConversion.FULL, "output", "output");

        // Groups: [0,1), [1,3) (repeated PTS), [3,4), [4,5), [5,7)
        int[][] ranges = {{0, 1}, {1, 3}, {3, 4}, {4, 5}, {5, 7}};
        YuvColorConversion.Profile[] groupColors = {bt709, bt709, bt601, bt601, bt709};
        String[] groupHashes = {"h0", "h1", "h2", "h3", "h4"};
        float[][] groupTokens = new float[ranges.length][16];
        float[][] groupQuality = new float[ranges.length][6];
        for (int g = 0; g < ranges.length; g++) {
            for (int f = 0; f < 16; f++) groupTokens[g][f] = g * 100.0f + f * 0.25f;
            for (int q = 0; q < 5; q++) groupQuality[g][q] = 0.1f * (g + 1) + 0.01f * q;
        }

        File seqFile = tempFolder.newFile("seq-tokens.f32");
        File parFile = tempFolder.newFile("par-tokens.f32");

        SharedEmbeddingConsumer.IndexedAssembler seqAsm =
                new SharedEmbeddingConsumer.IndexedAssembler(targetSeconds, true);
        SharedEmbeddingConsumer.IndexedAssembler parAsm =
                new SharedEmbeddingConsumer.IndexedAssembler(targetSeconds, true);

        ByteBuffer buf = ByteBuffer.allocate(16 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        try (FileChannel seqCh = FileChannel.open(seqFile.toPath(),
                StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            for (int g = 0; g < ranges.length; g++) {
                buf.clear();
                buf.asFloatBuffer().put(groupTokens[g]);
                seqAsm.recordEncoded(seqCh, buf, 16 * Float.BYTES,
                        ranges[g][0], ranges[g][1], ptsUs[ranges[g][0]],
                        groupQuality[g], groupHashes[g], groupColors[g], false);
            }
        }

        // Submit the exact same groups out of order (simulating 3 parallel chunks completing in scrambled order).
        int[] arrivalOrder = {4, 1, 3, 0, 2};
        try (FileChannel parCh = FileChannel.open(parFile.toPath(),
                StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            for (int g : arrivalOrder) {
                buf.clear();
                buf.asFloatBuffer().put(groupTokens[g]);
                parAsm.recordEncoded(parCh, buf, 16 * Float.BYTES,
                        ranges[g][0], ranges[g][1], ptsUs[ranges[g][0]],
                        groupQuality[g], groupHashes[g], groupColors[g], true);
            }
        }

        byte[] seqBytes = Files.readAllBytes(seqFile.toPath());
        byte[] parBytes = Files.readAllBytes(parFile.toPath());
        assertArrayEquals("tokens.f32 must be byte-for-byte identical", seqBytes, parBytes);
        assertEquals(sha256(seqBytes), sha256(parBytes));

        SharedEmbeddingConsumer.AssembledMetadata seqMeta = seqAsm.buildMetadata();
        SharedEmbeddingConsumer.AssembledMetadata parMeta = parAsm.buildMetadata();
        assertEquals(seqMeta.timestamps().toString(), parMeta.timestamps().toString());
        assertEquals(seqMeta.qualities().toString(), parMeta.qualities().toString());
        assertEquals(seqMeta.hashes().toString(), parMeta.hashes().toString());
        assertEquals(seqMeta.colorProfiles().toString(), parMeta.colorProfiles().toString());
        // Verify colorProfiles deduplicated transitions: bt709@0.0, bt601@1.5, bt709@2.5 -> 3 entries
        JSONArray profiles = parMeta.colorProfiles();
        assertEquals(3, profiles.length());
        assertEquals(YuvColorConversion.BT709, profiles.getJSONObject(0).getInt("standard"));
        assertEquals(YuvColorConversion.BT601_NTSC, profiles.getJSONObject(1).getInt("standard"));
        assertEquals(YuvColorConversion.BT709, profiles.getJSONObject(2).getInt("standard"));
    }

    @Test
    public void indexedAssemblerRejectsDuplicateWriteAndIncompleteFinish() throws Exception {
        double[] targetSeconds = {0.0, 0.5};
        SharedEmbeddingConsumer.IndexedAssembler asm =
                new SharedEmbeddingConsumer.IndexedAssembler(targetSeconds, false);
        File file = tempFolder.newFile("dup-tokens.f32");
        ByteBuffer buf = ByteBuffer.allocate(4 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        try (FileChannel ch = FileChannel.open(file.toPath(),
                StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            asm.recordEncoded(ch, buf, 4 * Float.BYTES, 0, 1, 0L, new float[6], null, null, true);
            assertThrows(IOException.class, () ->
                    asm.recordEncoded(ch, buf, 4 * Float.BYTES, 0, 1, 0L, new float[6], null, null, true));
        }
        assertThrows(IOException.class, asm::buildMetadata);
    }

    @Test
    public void videoFeaturesBackwardCompatibleConstructorDefaultsSortedPresentationUsToNull() {
        AnalysisTypes.VideoFeatures legacy = new AnalysisTypes.VideoFeatures(
                new float[0], new double[0], 10.0, false, "dec", true, 300, 100, 200,
                50.0, 1.0, 2.0, Map.of());
        assertNull(legacy.sortedPresentationUs());

        long[] pts = {0L, 33_333L};
        AnalysisTypes.VideoFeatures modern = new AnalysisTypes.VideoFeatures(
                new float[0], new double[0], 10.0, false, "dec", true, 300, 100, 200,
                50.0, 1.0, 2.0, Map.of(), pts);
        assertNotNull(modern.sortedPresentationUs());
        assertArrayEquals(pts, modern.sortedPresentationUs());
    }

    private static String sha256(byte[] bytes) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        byte[] hash = digest.digest(bytes);
        StringBuilder sb = new StringBuilder();
        for (byte b : hash) sb.append(String.format("%02x", b & 0xff));
        return sb.toString();
    }
}
