package com.volleycut.video;

import static org.junit.Assert.*;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.util.Base64;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.StandardOpenOption;
import org.junit.Assume;
import org.junit.Test;
import org.junit.runner.RunWith;

/**
 * Packet-by-packet parity verification comparing {@link Mp4TrackIndex} + {@link Mp4SampleReader}
 * against Android {@link MediaExtractor} on checked-in MP4 fixtures and an optional runtime URI
 * passed via {@code -e parityVideoUri <uri>}.
 */
@RunWith(AndroidJUnit4.class)
public final class Mp4DemuxParityInstrumentedTest {

    @Test
    public void overlayFixtureMatchesMediaExtractorPacketForPacket() throws Exception {
        verifyFixtureAsset("overlay-fixture.mp4.b64", true, false);
    }

    @Test
    public void overlayFixtureMoovAfterMdatMatchesMediaExtractorPacketForPacket() throws Exception {
        verifyFixtureAsset("overlay-fixture-90.mp4.b64", true, false);
    }

    @Test
    public void draftRecoveryFixtureVideoAndAudioMatchMediaExtractorPacketForPacket()
            throws Exception {
        verifyFixtureAsset("draft-recovery-fixture.mp4.b64", true, true);
    }

    @Test
    public void rallySeekFixtureMatchesMediaExtractorPacketForPacket() throws Exception {
        verifyFixtureAsset("rally-seek-fixture.mp4.b64", true, false);
    }

    @Test
    public void optionalParityVideoUriMatchesMediaExtractorPacketForPacket() throws Exception {
        String uriArg = InstrumentationRegistry.getArguments().getString("parityVideoUri");
        Assume.assumeTrue("Pass -e parityVideoUri <uri> to verify a runtime recording",
                uriArg != null && !uriArg.isEmpty());

        Context targetContext = InstrumentationRegistry.getInstrumentation().getTargetContext();
        Uri uri = Uri.parse(uriArg);

        Mp4TrackIndex.ContainerIndex container;
        try (AssetFileDescriptor afd = targetContext.getContentResolver()
                .openAssetFileDescriptor(uri, "r")) {
            assertNotNull("Could not open parityVideoUri", afd);
            try (FileInputStream fis = new FileInputStream(afd.getFileDescriptor())) {
                container = Mp4TrackIndex.parse(
                        fis.getChannel(), afd.getStartOffset(), afd.getLength());
            }
        }
        assertNotNull("Mp4TrackIndex returned null for parityVideoUri", container);
        assertNotNull("Expected a video track in parityVideoUri", container.videoTrack());

        // Compare video track via AssetFileDescriptor reader against MediaExtractor
        MediaExtractor videoExtractor = new MediaExtractor();
        try {
            videoExtractor.setDataSource(targetContext, uri, null);
            int videoTrackIdx = findTrack(videoExtractor, "video/");
            assertTrue("MediaExtractor found no video track", videoTrackIdx >= 0);
            videoExtractor.selectTrack(videoTrackIdx);
            MediaFormat format = videoExtractor.getTrackFormat(videoTrackIdx);
            String mime = format.getString(MediaFormat.KEY_MIME);
            assertNotNull(mime);

            try (AssetFileDescriptor afd = targetContext.getContentResolver()
                    .openAssetFileDescriptor(uri, "r")) {
                assertNotNull(afd);
                try (FileInputStream fis = new FileInputStream(afd.getFileDescriptor());
                        Mp4SampleReader reader = new Mp4SampleReader(fis.getChannel(), container.videoTrack())) {
                    compareTrackPacketByPacket("parityVideoUri:video", videoExtractor, reader, container.videoTrack(), mime);
                    verifySyncSeekParity("parityVideoUri:video", videoExtractor, reader, container.videoTrack());
                }
            }
        } finally {
            videoExtractor.release();
        }

        // Compare audio track when supported and indexed
        if (container.audioTrack() != null) {
            MediaExtractor audioExtractor = new MediaExtractor();
            try {
                audioExtractor.setDataSource(targetContext, uri, null);
                int audioTrackIdx = findTrack(audioExtractor, "audio/");
                assertTrue("MediaExtractor found no audio track", audioTrackIdx >= 0);
                audioExtractor.selectTrack(audioTrackIdx);
                String mime = audioExtractor.getTrackFormat(audioTrackIdx)
                        .getString(MediaFormat.KEY_MIME);

                try (AssetFileDescriptor afd = targetContext.getContentResolver()
                        .openAssetFileDescriptor(uri, "r")) {
                    assertNotNull(afd);
                    try (FileInputStream fis = new FileInputStream(afd.getFileDescriptor());
                            Mp4SampleReader reader = new Mp4SampleReader(fis.getChannel(), container.audioTrack())) {
                        compareTrackPacketByPacket(
                                "parityVideoUri:audio", audioExtractor, reader, container.audioTrack(), mime);
                    }
                }
            } finally {
                audioExtractor.release();
            }
        }
    }

    private void verifyFixtureAsset(String assetName, boolean expectVideo, boolean expectAudio)
            throws Exception {
        Context testContext = InstrumentationRegistry.getInstrumentation().getContext();
        Context targetContext = InstrumentationRegistry.getInstrumentation().getTargetContext();
        File mp4 = File.createTempFile("mp4-parity-", ".mp4", targetContext.getCacheDir());
        try {
            writeDecodedAsset(testContext, assetName, mp4);

            Mp4TrackIndex.ContainerIndex container;
            try (FileChannel ch = FileChannel.open(mp4.toPath(), StandardOpenOption.READ)) {
                container = Mp4TrackIndex.parse(ch, 0L, ch.size());
            }
            assertNotNull("Failed to parse " + assetName, container);

            if (expectVideo) {
                assertNotNull("Missing video track in " + assetName, container.videoTrack());
                verifyLocalFileTrack(assetName + ":video", mp4, "video/", container.videoTrack());
            } else {
                assertNull("Unexpected video track in " + assetName, container.videoTrack());
            }

            if (expectAudio) {
                assertNotNull("Missing audio track in " + assetName, container.audioTrack());
                verifyLocalFileTrack(assetName + ":audio", mp4, "audio/", container.audioTrack());
            } else {
                assertNull("Unexpected audio track in " + assetName, container.audioTrack());
            }
        } finally {
            //noinspection ResultOfMethodCallIgnored
            mp4.delete();
        }
    }

    private void verifyLocalFileTrack(
            String label, File mp4, String mimePrefix, Mp4TrackIndex.TrackIndex track)
            throws Exception {
        // Pass 1: FileChannel-backed Mp4SampleReader
        MediaExtractor extractor = new MediaExtractor();
        try (FileChannel ch = FileChannel.open(mp4.toPath(), StandardOpenOption.READ);
                Mp4SampleReader reader = new Mp4SampleReader(ch, track)) {
            extractor.setDataSource(mp4.getAbsolutePath());
            int trackIdx = findTrack(extractor, mimePrefix);
            assertTrue(label + ": MediaExtractor track missing", trackIdx >= 0);
            extractor.selectTrack(trackIdx);
            String mime = extractor.getTrackFormat(trackIdx).getString(MediaFormat.KEY_MIME);

            compareTrackPacketByPacket(label + ":channel", extractor, reader, track, mime);
            if ("video/".equals(mimePrefix)) {
                verifySyncSeekParity(label, extractor, reader, track);
            }
        } finally {
            extractor.release();
        }

        // Pass 2: AssetFileDescriptor-backed FileChannel + Mp4SampleReader
        MediaExtractor afdExtractor = new MediaExtractor();
        try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(mp4, ParcelFileDescriptor.MODE_READ_ONLY);
                AssetFileDescriptor afd = new AssetFileDescriptor(pfd, 0L, mp4.length());
                FileInputStream fis = new FileInputStream(afd.getFileDescriptor());
                Mp4SampleReader reader = new Mp4SampleReader(fis.getChannel(), track)) {
            afdExtractor.setDataSource(mp4.getAbsolutePath());
            int trackIdx = findTrack(afdExtractor, mimePrefix);
            assertTrue(label + ": MediaExtractor track missing (AFD)", trackIdx >= 0);
            afdExtractor.selectTrack(trackIdx);
            String mime = afdExtractor.getTrackFormat(trackIdx).getString(MediaFormat.KEY_MIME);

            compareTrackPacketByPacket(label + ":afd", afdExtractor, reader, track, mime);
        } finally {
            afdExtractor.release();
        }
    }

    private static void compareTrackPacketByPacket(
            String label,
            MediaExtractor extractor,
            Mp4SampleReader reader,
            Mp4TrackIndex.TrackIndex track,
            String mime)
            throws IOException {
        int maxSampleSize = 0;
        for (int sz : track.sizes) {
            if (sz > maxSampleSize) maxSampleSize = sz;
        }
        int cap = Math.max(2 * 1024 * 1024,
                maxSampleSize + Math.min(maxSampleSize, 2 * 1024 * 1024) + 65_536);
        ByteBuffer extractorBuf = ByteBuffer.allocateDirect(cap);
        ByteBuffer readerDirectBuf = ByteBuffer.allocateDirect(cap);
        ByteBuffer readerHeapBuf = ByteBuffer.allocate(cap);
        byte[] expectedBytes = new byte[cap];
        byte[] actualDirectBytes = new byte[cap];

        int packetCount = 0;
        while (true) {
            extractorBuf.clear();
            int extSize = extractor.readSampleData(extractorBuf, 0);
            if (extSize < 0) {
                assertEquals(label + ": reader should reach EOS at packet " + packetCount,
                        -1, reader.readSampleData(readerDirectBuf, 0));
                assertEquals(label + ": reader sampleIndex should be -1 at EOS",
                        -1, reader.sampleIndex());
                assertEquals(label + ": reader sampleTimeUs should be -1 at EOS",
                        -1L, reader.sampleTimeUs());
                break;
            }

            long extPts = extractor.getSampleTime();
            boolean extSync = (extractor.getSampleFlags() & MediaExtractor.SAMPLE_FLAG_SYNC) != 0;

            assertEquals(label + " packet " + packetCount + " index",
                    packetCount, reader.sampleIndex());
            assertEquals(label + " packet " + packetCount + " PTS",
                    extPts, reader.sampleTimeUs());
            assertEquals(label + " packet " + packetCount + " sync flag",
                    extSync, reader.isSyncSample());

            boolean peekNonRef = reader.isCurrentSampleDisposableNonReference(mime);
            if (track.naluLengthSize() > 0) {
                boolean annexBNonRef = BitstreamFrameClassifier.isNonReferenceAnnexB(
                        mime, extractorBuf, 0, extSize);
                assertEquals(label + " packet " + packetCount + " non-ref classification",
                        annexBNonRef, peekNonRef);
            } else {
                assertFalse(label + " audio packet must not be classified as disposable video",
                        peekNonRef);
            }

            int directSize = reader.readSampleData(readerDirectBuf, 0);
            assertEquals(label + " packet " + packetCount + " direct size", extSize, directSize);
            assertEquals(0, readerDirectBuf.position());
            assertEquals(directSize, readerDirectBuf.limit());

            extractorBuf.position(0);
            extractorBuf.get(expectedBytes, 0, extSize);
            readerDirectBuf.position(0);
            readerDirectBuf.get(actualDirectBytes, 0, directSize);
            for (int b = 0; b < extSize; b++) {
                if (expectedBytes[b] != actualDirectBytes[b]) {
                    fail(label + " packet " + packetCount + " direct byte mismatch at offset " + b
                            + ": expected=" + (expectedBytes[b] & 0xFF)
                            + " actual=" + (actualDirectBytes[b] & 0xFF));
                }
            }

            // Spot-check heap ByteBuffer path with non-zero offset as well
            if (packetCount < 16 || (packetCount & 63) == 0) {
                int heapOffset = 13;
                int heapSize = reader.readSampleData(readerHeapBuf, heapOffset);
                assertEquals(label + " packet " + packetCount + " heap size", extSize, heapSize);
                assertEquals(heapOffset, readerHeapBuf.position());
                assertEquals(heapOffset + heapSize, readerHeapBuf.limit());
                byte[] heapArr = readerHeapBuf.array();
                int heapBase = readerHeapBuf.arrayOffset() + heapOffset;
                for (int b = 0; b < extSize; b++) {
                    if (expectedBytes[b] != heapArr[heapBase + b]) {
                        fail(label + " packet " + packetCount + " heap byte mismatch at offset " + b);
                    }
                }
            }

            boolean extAdvanced = extractor.advance();
            boolean readerAdvanced = reader.advance();
            assertEquals(label + " packet " + packetCount + " advance parity",
                    extAdvanced, readerAdvanced);
            packetCount++;
        }

        assertEquals(label + ": total packet count", track.sampleCount(), packetCount);
    }

    private static void verifySyncSeekParity(
            String label,
            MediaExtractor extractor,
            Mp4SampleReader reader,
            Mp4TrackIndex.TrackIndex track) {
        long[] sorted = track.sortedPresentationUs();
        if (sorted.length == 0) return;

        long[] probeTargets = {
                0L,
                sorted[sorted.length / 4],
                sorted[sorted.length / 2],
                sorted[(sorted.length * 3) / 4],
                sorted[sorted.length - 1]
        };
        for (long targetUs : probeTargets) {
            extractor.seekTo(targetUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
            long extSyncPts = extractor.getSampleTime();
            int syncIdx = track.findPreviousSyncIndex(targetUs);
            reader.seekToSample(syncIdx);
            assertTrue(label + " seek target=" + targetUs + " must land on sync or index 0",
                    syncIdx == 0 || reader.isSyncSample());
            if (extSyncPts <= targetUs) {
                assertEquals(label + " seek target=" + targetUs, extSyncPts, reader.sampleTimeUs());
            } else {
                assertTrue(label + " seek target=" + targetUs + " must not exceed target",
                        reader.sampleTimeUs() <= targetUs || syncIdx == 0);
            }
        }
    }

    private static int findTrack(MediaExtractor extractor, String mimePrefix) {
        int count = extractor.getTrackCount();
        for (int i = 0; i < count; i++) {
            String mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith(mimePrefix)) {
                return i;
            }
        }
        return -1;
    }

    private static void writeDecodedAsset(Context context, String assetName, File target)
            throws IOException {
        ByteArrayOutputStream raw = new ByteArrayOutputStream();
        try (InputStream in = context.getAssets().open(assetName)) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) >= 0) {
                raw.write(buf, 0, n);
            }
        }
        String encoded = new String(raw.toByteArray(), StandardCharsets.UTF_8);
        byte[] decoded = Base64.decode(encoded, Base64.DEFAULT);
        try (FileOutputStream out = new FileOutputStream(target)) {
            out.write(decoded);
        }
    }
}
