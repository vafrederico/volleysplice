package com.volleycut.video;

import static org.junit.Assert.*;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Base64;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public final class Mp4TrackIndexTest {
    @Rule
    public final TemporaryFolder tempFolder = new TemporaryFolder();

    @Test
    public void parsesCheckedInDraftRecoveryFixtureWithVideoCttsElstAndNegativeAudioPriming()
            throws Exception {
        File mp4 = decodeFixture("draft-recovery-fixture.mp4.b64");
        Mp4TrackIndex.ContainerIndex container = parseFile(mp4);
        assertNotNull(container);

        Mp4TrackIndex.TrackIndex video = container.videoTrack();
        assertNotNull(video);
        assertEquals("video/avc", video.mimeType());
        assertEquals(4, video.naluLengthSize());
        assertEquals(10, video.sampleCount());

        // stts: 10*1024; ctts(v0): 2048,5120,2048,0,1024,5120,2048,0,1024,2048; elst media_time=2048
        long[] expectedVideoPts = {
                0L, 400_000L, 200_000L, 100_000L, 300_000L,
                800_000L, 600_000L, 500_000L, 700_000L, 900_000L
        };
        assertArrayEquals(expectedVideoPts, video.presentationUs());
        long[] expectedSortedVideoPts = {
                0L, 100_000L, 200_000L, 300_000L, 400_000L,
                500_000L, 600_000L, 700_000L, 800_000L, 900_000L
        };
        assertArrayEquals(expectedSortedVideoPts, video.sortedPresentationUs());
        assertArrayEquals(new int[]{0}, video.syncSampleIndices());
        assertArrayEquals(new int[]{0}, video.cleanClosedGopCutIndices());
        assertTrue(video.syncFlags[0]);
        for (int i = 1; i < video.sampleCount(); i++) {
            assertFalse(video.syncFlags[i]);
        }

        // Audio track: 48 AAC frames at 48 kHz, elst media_time = 1024 -> sample 0 at -21333 us
        Mp4TrackIndex.TrackIndex audio = container.audioTrack();
        assertNotNull(audio);
        assertEquals("audio/mp4a-latm", audio.mimeType());
        assertEquals(0, audio.naluLengthSize());
        assertEquals(48, audio.sampleCount());
        assertNull("Audio track skips video-only sortedPresentationUs", audio.sortedPresentationUs());
        assertNull("Audio track without stss skips redundant syncSampleIndices array", audio.syncSampleIndices());
        assertEquals(-21_333L, audio.presentationUs()[0]);
        assertEquals(0L, audio.presentationUs()[1]);
        assertEquals(21_333L, audio.presentationUs()[2]);
        assertEquals(0, audio.findPreviousSyncIndex(-50_000L));
        assertEquals(1, audio.findPreviousSyncIndex(0L));
        assertEquals(2, audio.findPreviousSyncIndex(25_000L));

        // Verify selective track parsing skips unrequested tracks
        try (FileChannel ch = FileChannel.open(mp4.toPath(), StandardOpenOption.READ)) {
            Mp4TrackIndex.ContainerIndex videoOnly = Mp4TrackIndex.parse(ch, 0L, ch.size(), true, false);
            assertNotNull(videoOnly);
            assertNotNull(videoOnly.videoTrack());
            assertNull(videoOnly.audioTrack());

            Mp4TrackIndex.ContainerIndex audioOnly = Mp4TrackIndex.parse(ch, 0L, ch.size(), false, true);
            assertNotNull(audioOnly);
            assertNull(audioOnly.videoTrack());
            assertNotNull(audioOnly.audioTrack());
        }

        // Read every video & audio sample through Mp4SampleReader and verify Annex-B / non-ref consistency
        try (FileChannel ch = FileChannel.open(mp4.toPath(), StandardOpenOption.READ);
                Mp4SampleReader videoReader = new Mp4SampleReader(ch, video);
                Mp4SampleReader audioReader = new Mp4SampleReader(ch, audio)) {
            ByteBuffer directBuf = ByteBuffer.allocateDirect(64 * 1024);
            ByteBuffer heapBuf = ByteBuffer.allocate(64 * 1024);
            int nonRefCount = 0;
            for (int i = 0; i < video.sampleCount(); i++) {
                assertEquals(i, videoReader.sampleIndex());
                assertEquals(expectedVideoPts[i], videoReader.sampleTimeUs());
                assertEquals(i == 0, videoReader.isSyncSample());
                boolean peekNonRef = videoReader.isCurrentSampleDisposableNonReference("video/avc");
                boolean peekIdr = videoReader.isCurrentSampleIdr("video/avc");
                if (i == 0) {
                    assertTrue("Sample 0 must be IDR", peekIdr);
                    assertFalse("Sample 0 must not be disposable", peekNonRef);
                }
                int directLen = videoReader.readSampleData(directBuf, 0);
                int heapLen = videoReader.readSampleData(heapBuf, 7);
                assertEquals(directLen, heapLen);
                assertEquals(0, directBuf.position());
                assertEquals(directLen, directBuf.limit());
                assertEquals(7, heapBuf.position());
                assertEquals(7 + heapLen, heapBuf.limit());
                assertTrue(directLen >= 5);
                assertEquals(0, directBuf.get(0));
                assertEquals(0, directBuf.get(1));
                assertEquals(0, directBuf.get(2));
                assertEquals(1, directBuf.get(3));
                for (int b = 0; b < directLen; b++) {
                    assertEquals(directBuf.get(b), heapBuf.get(7 + b));
                }
                assertEquals(peekNonRef,
                        BitstreamFrameClassifier.isNonReferenceAnnexB("video/avc", directBuf, 0, directLen));
                if (peekNonRef) nonRefCount++;
                assertEquals(i < video.sampleCount() - 1, videoReader.advance());
            }
            assertTrue("B-frame fixture should contain disposable non-reference frames", nonRefCount > 0);
            assertEquals(-1, videoReader.sampleIndex());
            assertEquals(-1L, videoReader.sampleTimeUs());
            assertEquals(-1, videoReader.sampleSize());
            assertFalse(videoReader.isSyncSample());
            assertEquals(-1, videoReader.readSampleData(directBuf, 0));
            assertFalse(videoReader.advance());

            int audioPackets = 0;
            while (audioReader.sampleIndex() >= 0) {
                assertTrue("Audio without stss marks every sample sync", audioReader.isSyncSample());
                int sz = audioReader.readSampleData(heapBuf, 0);
                assertEquals(audio.sizes[audioPackets], sz);
                audioPackets++;
                audioReader.advance();
            }
            assertEquals(48, audioPackets);
        }
    }

    @Test
    public void parsesCheckedInOverlayMoovAfterMdatAndRallySeekAndNonZeroBaseOffset()
            throws Exception {
        // overlay-fixture-90 has moov AFTER mdat
        File moovAtEnd = decodeFixture("overlay-fixture-90.mp4.b64");
        Mp4TrackIndex.ContainerIndex rotContainer = parseFile(moovAtEnd);
        assertNotNull(rotContainer);
        assertNotNull(rotContainer.videoTrack());
        assertNull(rotContainer.audioTrack());
        assertEquals(10, rotContainer.videoTrack().sampleCount());
        assertEquals(0L, rotContainer.videoTrack().presentationUs()[0]);

        // rally-seek-fixture has 200 frames, sync at 0 and 100
        File rallySeek = decodeFixture("rally-seek-fixture.mp4.b64");
        Mp4TrackIndex.ContainerIndex seekContainer = parseFile(rallySeek);
        assertNotNull(seekContainer);
        Mp4TrackIndex.TrackIndex seekTrack = seekContainer.videoTrack();
        assertNotNull(seekTrack);
        assertEquals(200, seekTrack.sampleCount());
        assertArrayEquals(new int[]{0, 100}, seekTrack.syncSampleIndices());
        assertArrayEquals(new int[]{0, 100}, seekTrack.cleanClosedGopCutIndices());
        assertEquals(0, seekTrack.findPreviousSyncIndex(-100L));
        assertEquals(0, seekTrack.findPreviousSyncIndex(0L));
        assertEquals(0, seekTrack.findPreviousSyncIndex(9_999_999L));
        assertEquals(100, seekTrack.findPreviousSyncIndex(10_000_000L));
        assertEquals(100, seekTrack.findPreviousSyncIndex(19_900_000L));

        // Wrap draft-recovery-fixture inside an outer container at non-zero baseOffset
        byte[] raw = Files.readAllBytes(decodeFixture("draft-recovery-fixture.mp4.b64").toPath());
        int prefixLen = 1_234;
        byte[] wrapped = new byte[prefixLen + raw.length + 567];
        Arrays.fill(wrapped, 0, prefixLen, (byte) 0x5A);
        System.arraycopy(raw, 0, wrapped, prefixLen, raw.length);
        File wrappedFile = tempFolder.newFile("embedded.bin");
        Files.write(wrappedFile.toPath(), wrapped);

        try (FileChannel ch = FileChannel.open(wrappedFile.toPath(), StandardOpenOption.READ)) {
            ch.position(77);
            Mp4TrackIndex.ContainerIndex embedded = Mp4TrackIndex.parse(ch, prefixLen, raw.length);
            assertNotNull(embedded);
            assertEquals("parse must not mutate channel position", 77L, ch.position());
            assertEquals(10, embedded.videoTrack().sampleCount());
            assertEquals(48, embedded.audioTrack().sampleCount());

            ByteBuffer a = ByteBuffer.allocate(8192);
            ByteBuffer b = ByteBuffer.allocate(8192);
            File plain = decodeFixture("draft-recovery-fixture.mp4.b64");
            Mp4TrackIndex.ContainerIndex plainIdx = parseFile(plain);
            try (FileChannel plainCh = FileChannel.open(plain.toPath(), StandardOpenOption.READ);
                    Mp4SampleReader embReader = new Mp4SampleReader(ch, embedded.videoTrack());
                    Mp4SampleReader plainReader = new Mp4SampleReader(plainCh, plainIdx.videoTrack())) {
                for (int i = 0; i < 10; i++) {
                    int n1 = embReader.readSampleData(a, 0);
                    int n2 = plainReader.readSampleData(b, 0);
                    assertEquals(n2, n1);
                    for (int k = 0; k < n1; k++) assertEquals(b.get(k), a.get(k));
                    embReader.advance();
                    plainReader.advance();
                }
            }
        }
    }

    @Test
    public void handlesSignedCttsV1TwoEntryElstLargeSizeCo64AndSmallNaluLengthSizes()
            throws Exception {
        // Test 1: ctts v1 (signed negative offsets) + 2-entry elst (empty edit + media shift)
        // + largesize boxes + co64 + naluLengthSize=2 + hvc1 + ignored meta track
        byte[][] samples = {
                lenPrefix(2, hevcNalu(19, 0, 1, 0xAA, 0xBB)),       // sample 0: IDR_W_RADL
                lenPrefix(2, hevcNalu(1, 0, 1, 0x11, 0x22, 0x33)),  // sample 1: TRAIL_R
                lenPrefix(2, hevcNalu(0, 0, 2, 0x44)),              // sample 2: TRAIL_N (disposable!)
                lenPrefix(2, hevcNalu(0, 0, 2, 0x55, 0x66)),        // sample 3: TRAIL_N (disposable!)
        };
        byte[] mp4 = new SyntheticMp4Builder()
                .movieTimescale(1_000)
                .trackTimescale(10_000)
                .codec("hvc1", 2)
                .samples(samples)
                .stts(new int[]{4}, new int[]{1_000})
                .ctts(1, new int[]{1, 1, 1, 1}, new int[]{0, 2_000, -1_000, -1_000})
                .elstV1(new long[]{250L, 10_000L}, new long[]{-1L, 500L}, new int[]{0x00010000, 0x00010000})
                .stss(new int[]{1})
                .useCo64(true)
                .useLargeSizeMoov(true)
                .addIgnoredMetaTrack(true)
                .build();

        File file = writeTemp("synthetic-hevc.mp4", mp4);
        Mp4TrackIndex.ContainerIndex idx = parseFile(file);
        assertNotNull(idx);
        Mp4TrackIndex.TrackIndex track = idx.videoTrack();
        assertNotNull(track);
        assertEquals("video/hevc", track.mimeType());
        assertEquals(2, track.naluLengthSize());
        assertArrayEquals(new long[]{200_000L, 500_000L, 300_000L, 400_000L}, track.presentationUs());
        assertArrayEquals(new long[]{200_000L, 300_000L, 400_000L, 500_000L}, track.sortedPresentationUs());

        // Verify Annex-B expansion (2-byte length -> 4-byte 00 00 00 01 start code!)
        try (FileChannel ch = FileChannel.open(file.toPath(), StandardOpenOption.READ);
                Mp4SampleReader reader = new Mp4SampleReader(ch, track)) {
            ByteBuffer dst = ByteBuffer.allocate(256);
            assertTrue(reader.isCurrentSampleIdr("video/hevc"));
            assertFalse(reader.isCurrentSampleDisposableNonReference("video/hevc"));
            int len0 = reader.readSampleData(dst, 0);
            assertEquals(samples[0].length + 2, len0); // 2-byte prefix expanded to 4-byte start code
            assertEquals(0, dst.get(0));
            assertEquals(0, dst.get(1));
            assertEquals(0, dst.get(2));
            assertEquals(1, dst.get(3));

            reader.seekToSample(2);
            assertTrue(reader.isCurrentSampleDisposableNonReference("video/hevc"));
            assertFalse(reader.isCurrentSampleIdr("video/hevc"));
        }

        // Verify constant stsz + dvh1 + avc3 + naluLengthSize 1 & 3
        for (int naluLen : new int[]{1, 3}) {
            byte[][] tiny = {
                    lenPrefix(naluLen, new byte[]{0x65, 0x11, 0x22}),
                    lenPrefix(naluLen, new byte[]{0x01, 0x33, 0x44}),
            };
            byte[] avc3 = new SyntheticMp4Builder()
                    .codec("avc3", naluLen)
                    .samples(tiny)
                    .stts(new int[]{2}, new int[]{1_000})
                    .build();
            File f = writeTemp("avc3-" + naluLen + ".mp4", avc3);
            Mp4TrackIndex.ContainerIndex c = parseFile(f);
            assertNotNull(c);
            assertEquals("video/avc", c.videoTrack().mimeType());
            assertEquals(naluLen, c.videoTrack().naluLengthSize());
            try (FileChannel ch = FileChannel.open(f.toPath(), StandardOpenOption.READ);
                    Mp4SampleReader r = new Mp4SampleReader(ch, c.videoTrack())) {
                ByteBuffer buf = ByteBuffer.allocate(64);
                int n = r.readSampleData(buf, 0);
                assertEquals(4 + 3, n);
                assertEquals((byte) 0x65, buf.get(4));
            }
        }

        byte[] dvh1 = new SyntheticMp4Builder()
                .codec("dvh1", 4)
                .samples(new byte[][]{lenPrefix(4, hevcNalu(20, 0, 1, 0x12))})
                .stts(new int[]{1}, new int[]{1_000})
                .useConstantStsz(true)
                .build();
        Mp4TrackIndex.ContainerIndex dvIdx = parseFile(writeTemp("dv.mp4", dvh1));
        assertNotNull(dvIdx);
        assertEquals("video/dolby-vision", dvIdx.videoTrack().mimeType());
        assertEquals(4, dvIdx.videoTrack().naluLengthSize());
    }

    @Test
    public void cleanClosedGopCutIndicesExcludesOpenGopAndCrossingBFrames() {
        // Closed GOP at 0 and 4; Open-GOP CRA at 8 where RASL at 9 crosses pts[8]=1000
        long[] pts = {
                0, 300, 100, 200,         // GOP 0: max = 300
                400, 700, 500, 600,       // GOP 1 (clean closed): min = 400 > 300
                1000, 800, 900,           // GOP 2 (open GOP): idx 9 has 800 < 1000!
                1100, 1200                // GOP 3 (clean closed): min = 1100 > 1000
        };
        int[] syncs = {0, 4, 8, 11};
        int[] clean = Mp4TrackIndex.computeCleanClosedGopCutIndices(pts, syncs);
        assertArrayEquals(new int[]{0, 4, 11}, clean);

        // Previous GOP frame with PTS >= sync PTS must also reject sync point
        long[] crossingFromLeft = {0, 500, 100, 400, 600};
        assertArrayEquals(new int[]{0},
                Mp4TrackIndex.computeCleanClosedGopCutIndices(crossingFromLeft, new int[]{0, 3}));
    }

    @Test
    public void readerHandlesLargeSamplesOver256KbWindowAndCorruptNaluThrowsIoException()
            throws Exception {
        // Create two frames: a 300 KB non-ref H.264 frame (>256 KB buffer window) and a corrupt frame
        byte[] hugePayload = new byte[300 * 1024];
        hugePayload[0] = 0x01; // non-ref VCL slice
        Arrays.fill(hugePayload, 1, hugePayload.length, (byte) 0xAB);
        byte[] hugeSample = lenPrefix(4, hugePayload);

        // Corrupt sample: declares NALU length 9999 inside a 6-byte sample
        byte[] corruptSample = new byte[]{0x00, 0x00, 0x27, 0x0F, 0x01, 0x02};

        byte[] mp4 = new SyntheticMp4Builder()
                .codec("avc1", 4)
                .samples(new byte[][]{hugeSample, corruptSample})
                .stts(new int[]{2}, new int[]{1_000})
                .stss(new int[]{1})
                .build();
        File file = writeTemp("large-and-corrupt.mp4", mp4);
        Mp4TrackIndex.ContainerIndex idx = parseFile(file);
        assertNotNull(idx);

        try (FileChannel ch = FileChannel.open(file.toPath(), StandardOpenOption.READ);
                Mp4SampleReader reader = new Mp4SampleReader(ch, idx.videoTrack())) {
            // Streaming NALU header peek on >256 KB sample
            assertTrue(reader.isCurrentSampleDisposableNonReference("video/avc"));
            assertFalse(reader.isCurrentSampleIdr("video/avc"));

            // Too-small destination buffer throws IOException
            ByteBuffer tinyDst = ByteBuffer.allocate(1024);
            assertThrows(IOException.class, () -> reader.readSampleData(tinyDst, 0));

            // Full read of >256 KB sample succeeds into both direct & heap buffers
            ByteBuffer bigDst = ByteBuffer.allocateDirect(hugeSample.length + 16);
            int written = reader.readSampleData(bigDst, 0);
            assertEquals(hugeSample.length, written);
            assertEquals(0, bigDst.get(0));
            assertEquals(0, bigDst.get(1));
            assertEquals(0, bigDst.get(2));
            assertEquals(1, bigDst.get(3));
            assertEquals(0x01, bigDst.get(4));
            assertEquals((byte) 0xAB, bigDst.get(written - 1));

            // Advance to corrupt NALU sample: classifier returns false, readSampleData throws IOException
            assertTrue(reader.advance());
            assertFalse(reader.isCurrentSampleDisposableNonReference("video/avc"));
            assertThrows(IOException.class, () -> reader.readSampleData(bigDst, 0));
        }
    }

    @Test
    public void failsClosedOnFragmentedEncryptedMalformedAndComplexElstContainers()
            throws Exception {
        byte[][] validSample = {lenPrefix(4, new byte[]{0x65, 0x01, 0x02})};

        // 1. Fragmented MP4 (mvex inside moov)
        byte[] withMvex = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .addMvex(true).build();
        assertNull("mvex must fail closed", parseFile(writeTemp("mvex.mp4", withMvex)));

        // 2. Fragmented MP4 (top-level moof)
        byte[] withMoof = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .addTopLevelMoof(true).build();
        assertNull("moof must fail closed", parseFile(writeTemp("moof.mp4", withMoof)));

        // 3. Encrypted video (encv)
        byte[] encv = new SyntheticMp4Builder()
                .codec("encv", 4).samples(validSample).stts(new int[]{1}, new int[]{1000}).build();
        assertNull("encv must fail closed", parseFile(writeTemp("encv.mp4", encv)));

        // 4. Encrypted via sinf inside avc1
        byte[] sinf = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .addSinf(true).build();
        assertNull("sinf must fail closed", parseFile(writeTemp("sinf.mp4", sinf)));

        // 5. Encrypted audio (enca)
        byte[] enca = new SyntheticMp4Builder()
                .handler("soun").codec("enca", 0).samples(validSample)
                .stts(new int[]{1}, new int[]{1024}).build();
        assertNull("enca must fail closed", parseFile(writeTemp("enca.mp4", enca)));

        // 6. Complex multi-segment elst (3 entries)
        byte[] elst3 = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .elstV0(new int[]{100, 100, 100}, new int[]{-1, 0, 500},
                        new int[]{0x00010000, 0x00010000, 0x00010000})
                .build();
        assertNull("3-entry elst must fail closed", parseFile(writeTemp("elst3.mp4", elst3)));

        // 7. Two media-segment elst (no empty edit)
        byte[] elst2Media = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .elstV0(new int[]{100, 100}, new int[]{0, 500},
                        new int[]{0x00010000, 0x00010000})
                .build();
        assertNull("2-media elst must fail closed", parseFile(writeTemp("elst2m.mp4", elst2Media)));

        // 8. Non-1.0 elst playback rate
        byte[] elstSlowMo = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .elstV0(new int[]{1000}, new int[]{0}, new int[]{0x00008000})
                .build();
        assertNull("non-1x elst rate must fail closed", parseFile(writeTemp("elst-rate.mp4", elstSlowMo)));

        // 9. Zero sample count
        byte[] zeroSamples = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(new byte[0][]).stts(new int[0], new int[0]).build();
        assertNull("0 samples must fail closed", parseFile(writeTemp("zero.mp4", zeroSamples)));

        // 10. Missing stts
        byte[] missingStts = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).omitStts(true).build();
        assertNull("missing stts must fail closed", parseFile(writeTemp("nostts.mp4", missingStts)));

        // 11. Non-MP4 bytes (EBML/Matroska header)
        File mkv = writeTemp("fake.mkv", new byte[]{0x1A, 0x45, (byte) 0xDF, (byte) 0xA3, 0, 0, 0, 0, 0, 0, 0, 0});
        assertNull("non-MP4 must fail closed", parseFile(mkv));

        // 12. Truncated file (sample extends beyond EOF)
        byte[] valid = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000}).build();
        byte[] truncated = Arrays.copyOf(valid, valid.length - 2);
        assertNull("truncated MP4 must fail closed", parseFile(writeTemp("trunc.mp4", truncated)));

        // 13. Compact stz2 falls back to MediaExtractor
        byte[] withStz2 = new SyntheticMp4Builder()
                .codec("avc1", 4).samples(validSample).stts(new int[]{1}, new int[]{1000})
                .useStz2FieldSize(8).build();
        assertNull("stz2 must fail closed", parseFile(writeTemp("stz2.mp4", withStz2)));

        // 14. Dolby Vision (dvh1) with avcC instead of hvcC must fail closed (AVC base != HEVC classifier)
        byte[] dvWithAvcc = new SyntheticMp4Builder()
                .codec("dvh1", 4).forceAvcConfig(true).samples(validSample)
                .stts(new int[]{1}, new int[]{1000}).build();
        assertNull("dvh1 with avcC must fail closed", parseFile(writeTemp("dv-avcc.mp4", dvWithAvcc)));
    }

    private static Mp4TrackIndex.ContainerIndex parseFile(File file) throws IOException {
        try (FileChannel ch = FileChannel.open(file.toPath(), StandardOpenOption.READ)) {
            return Mp4TrackIndex.parse(ch, 0L, ch.size());
        }
    }

    private File decodeFixture(String assetName) throws IOException {
        File candidate = new File("src/androidTest/assets/" + assetName);
        if (!candidate.isFile()) {
            candidate = new File("android/app/src/androidTest/assets/" + assetName);
        }
        assertTrue("Fixture asset not found: " + assetName, candidate.isFile());
        String b64 = Files.readString(candidate.toPath(), StandardCharsets.UTF_8);
        byte[] bytes = Base64.getMimeDecoder().decode(b64);
        return writeTemp(assetName.replace(".b64", ""), bytes);
    }

    private int tempCounter;

    private File writeTemp(String name, byte[] bytes) throws IOException {
        File file = tempFolder.newFile((tempCounter++) + "-" + name);
        Files.write(file.toPath(), bytes);
        return file;
    }

    private static byte[] lenPrefix(int lenSize, byte[]... nalus) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (byte[] n : nalus) {
            for (int shift = (lenSize - 1) * 8; shift >= 0; shift -= 8) {
                out.write((n.length >>> shift) & 0xFF);
            }
            out.write(n, 0, n.length);
        }
        return out.toByteArray();
    }

    private static byte[] hevcNalu(int type, int layerId, int temporalIdPlus1, int... payload) {
        byte[] out = new byte[2 + payload.length];
        out[0] = (byte) (((type & 0x3F) << 1) | ((layerId >>> 5) & 0x01));
        out[1] = (byte) (((layerId & 0x1F) << 3) | (temporalIdPlus1 & 0x07));
        for (int i = 0; i < payload.length; i++) out[2 + i] = (byte) payload[i];
        return out;
    }

    /** Minimal deterministic ISO BMFF generator for unit testing edge cases. */
    private static final class SyntheticMp4Builder {
        private int movieTimescale = 1_000;
        private int trackTimescale = 10_000;
        private String handler = "vide";
        private String codecFourCc = "avc1";
        private int naluLengthSize = 4;
        private byte[][] samples = new byte[0][];
        private int[] sttsCounts = new int[0];
        private int[] sttsDeltas = new int[0];
        private boolean omitStts;
        private int cttsVersion = -1;
        private int[] cttsCounts;
        private int[] cttsOffsets;
        private int elstVersion = -1;
        private long[] elstDurations;
        private long[] elstMediaTimes;
        private int[] elstRates;
        private int[] stssEntries;
        private boolean useCo64;
        private boolean useConstantStsz;
        private int stz2FieldSize;
        private boolean useLargeSizeMoov;
        private boolean addMvex;
        private boolean addTopLevelMoof;
        private boolean addSinf;
        private boolean addIgnoredMetaTrack;
        private boolean forceAvcConfig;

        SyntheticMp4Builder movieTimescale(int ts) { this.movieTimescale = ts; return this; }
        SyntheticMp4Builder trackTimescale(int ts) { this.trackTimescale = ts; return this; }
        SyntheticMp4Builder handler(String h) { this.handler = h; return this; }
        SyntheticMp4Builder codec(String fourCc, int naluLen) { this.codecFourCc = fourCc; this.naluLengthSize = naluLen; return this; }
        SyntheticMp4Builder samples(byte[][] s) { this.samples = s; return this; }
        SyntheticMp4Builder stts(int[] c, int[] d) { this.sttsCounts = c; this.sttsDeltas = d; return this; }
        SyntheticMp4Builder omitStts(boolean v) { this.omitStts = v; return this; }
        SyntheticMp4Builder ctts(int ver, int[] c, int[] off) { this.cttsVersion = ver; this.cttsCounts = c; this.cttsOffsets = off; return this; }
        SyntheticMp4Builder elstV0(int[] d, int[] mt, int[] r) {
            this.elstVersion = 0;
            this.elstDurations = Arrays.stream(d).mapToLong(Integer::toUnsignedLong).toArray();
            this.elstMediaTimes = Arrays.stream(mt).asLongStream().toArray();
            this.elstRates = r;
            return this;
        }
        SyntheticMp4Builder elstV1(long[] d, long[] mt, int[] r) {
            this.elstVersion = 1; this.elstDurations = d; this.elstMediaTimes = mt; this.elstRates = r; return this;
        }
        SyntheticMp4Builder stss(int[] entries) { this.stssEntries = entries; return this; }
        SyntheticMp4Builder useCo64(boolean v) { this.useCo64 = v; return this; }
        SyntheticMp4Builder useConstantStsz(boolean v) { this.useConstantStsz = v; return this; }
        SyntheticMp4Builder useStz2FieldSize(int bits) { this.stz2FieldSize = bits; return this; }
        SyntheticMp4Builder useLargeSizeMoov(boolean v) { this.useLargeSizeMoov = v; return this; }
        SyntheticMp4Builder addMvex(boolean v) { this.addMvex = v; return this; }
        SyntheticMp4Builder addTopLevelMoof(boolean v) { this.addTopLevelMoof = v; return this; }
        SyntheticMp4Builder addSinf(boolean v) { this.addSinf = v; return this; }
        SyntheticMp4Builder addIgnoredMetaTrack(boolean v) { this.addIgnoredMetaTrack = v; return this; }
        SyntheticMp4Builder forceAvcConfig(boolean v) { this.forceAvcConfig = v; return this; }

        byte[] build() throws IOException {
            byte[] ftyp = box("ftyp", concat("isom".getBytes(StandardCharsets.US_ASCII), new byte[4], "isom".getBytes(StandardCharsets.US_ASCII)));
            ByteArrayOutputStream mdatData = new ByteArrayOutputStream();
            for (byte[] s : samples) mdatData.write(s);
            byte[] mdatPayload = mdatData.toByteArray();
            // Place mdat before moov so chunk offset is known up front!
            long firstSampleOffset = ftyp.length + 8L;
            byte[] mdat = box("mdat", mdatPayload);
            byte[] moovPayload = buildMoovPayload(firstSampleOffset);
            byte[] moov = useLargeSizeMoov ? largeBox("moov", moovPayload) : box("moov", moovPayload);
            ByteArrayOutputStream file = new ByteArrayOutputStream();
            file.write(ftyp);
            file.write(mdat);
            file.write(moov);
            if (addTopLevelMoof) {
                file.write(box("moof", new byte[8]));
            }
            return file.toByteArray();
        }

        private byte[] buildMoovPayload(long chunkOffset) throws IOException {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            out.write(buildMvhd());
            if (addIgnoredMetaTrack) {
                out.write(buildIgnoredMetaTrack());
            }
            out.write(buildTrak(chunkOffset));
            if (addMvex) {
                out.write(box("mvex", box("trex", new byte[24])));
            }
            return out.toByteArray();
        }

        private byte[] buildMvhd() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0); // ver/flags
            d.writeInt(0); d.writeInt(0); // create/mod
            d.writeInt(movieTimescale);
            d.writeInt(movieTimescale); // duration 1s
            d.write(new byte[76]); // remainder of 96-byte mvhd v0
            return box("mvhd", b.toByteArray());
        }

        private byte[] buildIgnoredMetaTrack() throws IOException {
            byte[] tkhd = box("tkhd", new byte[84]);
            byte[] mdhd = buildMdhd(1000, 0);
            byte[] hdlr = buildHdlr("meta");
            byte[] mdia = box("mdia", concat(mdhd, hdlr));
            return box("trak", concat(tkhd, mdia));
        }

        private byte[] buildTrak(long chunkOffset) throws IOException {
            ByteArrayOutputStream trak = new ByteArrayOutputStream();
            trak.write(box("tkhd", new byte[84]));
            if (elstVersion >= 0) {
                trak.write(box("edts", buildElst()));
            }
            ByteArrayOutputStream stbl = new ByteArrayOutputStream();
            stbl.write(buildStsd());
            if (!omitStts) stbl.write(buildStts());
            if (cttsVersion >= 0) stbl.write(buildCtts());
            stbl.write(buildStsc());
            stbl.write(buildStszOrStz2());
            stbl.write(buildStcoOrCo64(chunkOffset));
            if (stssEntries != null) stbl.write(buildStss());

            byte[] minf = box("minf", box("stbl", stbl.toByteArray()));
            byte[] mdia = box("mdia", concat(buildMdhd(trackTimescale, trackTimescale), buildHdlr(handler), minf));
            trak.write(mdia);
            return box("trak", trak.toByteArray());
        }

        private byte[] buildMdhd(int ts, int dur) throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0);
            d.writeInt(0); d.writeInt(0);
            d.writeInt(ts);
            d.writeInt(dur);
            d.writeInt(0);
            return box("mdhd", b.toByteArray());
        }

        private byte[] buildHdlr(String h) throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0); d.writeInt(0);
            d.write(h.getBytes(StandardCharsets.US_ASCII));
            d.write(new byte[12]);
            return box("hdlr", b.toByteArray());
        }

        private byte[] buildElst() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(elstVersion << 24);
            d.writeInt(elstDurations.length);
            for (int i = 0; i < elstDurations.length; i++) {
                if (elstVersion == 0) {
                    d.writeInt((int) elstDurations[i]);
                    d.writeInt((int) elstMediaTimes[i]);
                } else {
                    d.writeLong(elstDurations[i]);
                    d.writeLong(elstMediaTimes[i]);
                }
                d.writeInt(elstRates[i]);
            }
            return box("elst", b.toByteArray());
        }

        private byte[] buildStsd() throws IOException {
            ByteArrayOutputStream entryPayload = new ByteArrayOutputStream();
            if ("vide".equals(handler)) {
                entryPayload.write(new byte[78]); // VisualSampleEntry header
                if (forceAvcConfig || codecFourCc.startsWith("avc")) {
                    byte[] avcc = new byte[7];
                    avcc[0] = 1;
                    avcc[4] = (byte) (0xFC | ((naluLengthSize - 1) & 0x03));
                    entryPayload.write(box("avcC", avcc));
                } else if (codecFourCc.startsWith("hvc") || codecFourCc.startsWith("hev")
                        || codecFourCc.startsWith("dv")) {
                    byte[] hvcc = new byte[23];
                    hvcc[0] = 1;
                    hvcc[21] = (byte) (0xFC | ((naluLengthSize - 1) & 0x03));
                    entryPayload.write(box("hvcC", hvcc));
                }
            } else {
                entryPayload.write(new byte[28]); // AudioSampleEntry v0 header
            }
            if (addSinf) {
                entryPayload.write(box("sinf", new byte[8]));
            }
            byte[] entry = box(codecFourCc, entryPayload.toByteArray());
            ByteArrayOutputStream stsd = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(stsd);
            d.writeInt(0);
            d.writeInt(1);
            d.write(entry);
            return box("stsd", stsd.toByteArray());
        }

        private byte[] buildStts() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0);
            d.writeInt(sttsCounts.length);
            for (int i = 0; i < sttsCounts.length; i++) {
                d.writeInt(sttsCounts[i]);
                d.writeInt(sttsDeltas[i]);
            }
            return box("stts", b.toByteArray());
        }

        private byte[] buildCtts() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(cttsVersion << 24);
            d.writeInt(cttsCounts.length);
            for (int i = 0; i < cttsCounts.length; i++) {
                d.writeInt(cttsCounts[i]);
                d.writeInt(cttsOffsets[i]);
            }
            return box("ctts", b.toByteArray());
        }

        private byte[] buildStsc() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0);
            d.writeInt(1);
            d.writeInt(1);
            d.writeInt(Math.max(1, samples.length));
            d.writeInt(1);
            return box("stsc", b.toByteArray());
        }

        private byte[] buildStszOrStz2() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            if (stz2FieldSize > 0) {
                d.writeInt(0);
                d.writeInt(stz2FieldSize);
                d.writeInt(samples.length);
                if (stz2FieldSize == 16) {
                    for (byte[] s : samples) d.writeShort(s.length);
                } else if (stz2FieldSize == 8) {
                    for (byte[] s : samples) d.writeByte(s.length);
                } else if (stz2FieldSize == 4) {
                    for (int i = 0; i < samples.length; i += 2) {
                        int hi = samples[i].length & 0x0F;
                        int lo = (i + 1 < samples.length) ? (samples[i + 1].length & 0x0F) : 0;
                        d.writeByte((hi << 4) | lo);
                    }
                }
                return box("stz2", b.toByteArray());
            }
            d.writeInt(0);
            if (useConstantStsz && samples.length > 0) {
                d.writeInt(samples[0].length);
                d.writeInt(samples.length);
            } else {
                d.writeInt(0);
                d.writeInt(samples.length);
                for (byte[] s : samples) d.writeInt(s.length);
            }
            return box("stsz", b.toByteArray());
        }

        private byte[] buildStcoOrCo64(long offset) throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0);
            d.writeInt(1);
            if (useCo64) {
                d.writeLong(offset);
                return box("co64", b.toByteArray());
            }
            d.writeInt((int) offset);
            return box("stco", b.toByteArray());
        }

        private byte[] buildStss() throws IOException {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream d = new DataOutputStream(b);
            d.writeInt(0);
            d.writeInt(stssEntries.length);
            for (int e : stssEntries) d.writeInt(e);
            return box("stss", b.toByteArray());
        }

        private static byte[] box(String type, byte[] payload) throws IOException {
            ByteArrayOutputStream out = new ByteArrayOutputStream(8 + payload.length);
            DataOutputStream d = new DataOutputStream(out);
            d.writeInt(8 + payload.length);
            d.write(type.getBytes(StandardCharsets.US_ASCII));
            d.write(payload);
            return out.toByteArray();
        }

        private static byte[] largeBox(String type, byte[] payload) throws IOException {
            ByteArrayOutputStream out = new ByteArrayOutputStream(16 + payload.length);
            DataOutputStream d = new DataOutputStream(out);
            d.writeInt(1);
            d.write(type.getBytes(StandardCharsets.US_ASCII));
            d.writeLong(16L + payload.length);
            d.write(payload);
            return out.toByteArray();
        }

        private static byte[] concat(byte[]... parts) throws IOException {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            for (byte[] p : parts) out.write(p);
            return out.toByteArray();
        }
    }
}
