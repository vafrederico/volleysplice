package com.volleycut.video;

import java.io.Closeable;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;

/**
 * Buffered, in-process MP4/MOV sample reader backed by {@link Mp4TrackIndex.TrackIndex}.
 *
 * <p>Uses positional {@link FileChannel#read(ByteBuffer, long)} into a reusable 256 KB window to
 * avoid per-sample syscalls without mutating channel position. Converts length-prefixed
 * AVC/HEVC/Dolby-Vision NALUs into Annex-B ({@code 00 00 00 01}) framing matching
 * {@link android.media.MediaExtractor} byte-for-byte.
 */
public final class Mp4SampleReader implements Closeable {
    private static final int BUFFER_SIZE = 256 * 1024;
    private static final byte[] ANNEX_B_START_CODE = new byte[]{0, 0, 0, 1};

    private final FileChannel channel;
    private final Mp4TrackIndex.TrackIndex track;
    private final boolean closeChannel;

    private final byte[] cache = new byte[BUFFER_SIZE];
    private final ByteBuffer cacheView = ByteBuffer.wrap(cache);
    private byte[] largeSampleBuffer;

    private long cacheFilePos = -1L;
    private int cacheLength;
    private int currentIndex;
    private boolean closed;

    /** Opens a reader on a caller-owned {@link FileChannel} (never closed by this reader). */
    public Mp4SampleReader(FileChannel channel, Mp4TrackIndex.TrackIndex track) {
        this(channel, track, false);
    }

    /** Opens a reader on {@code channel} with explicit ownership control for {@link #close()}. */
    public Mp4SampleReader(
            FileChannel channel, Mp4TrackIndex.TrackIndex track, boolean closeChannel) {
        if (channel == null) throw new IllegalArgumentException("FileChannel is null");
        if (track == null) throw new IllegalArgumentException("TrackIndex is null");
        this.channel = channel;
        this.track = track;
        this.closeChannel = closeChannel;
    }

    public void seekToSample(int sampleIndex) {
        if (sampleIndex < 0 || sampleIndex >= track.sampleCount) {
            throw new IndexOutOfBoundsException("Sample index " + sampleIndex
                    + " out of range [0, " + track.sampleCount + ")");
        }
        currentIndex = sampleIndex;
    }

    public int sampleIndex() {
        return currentIndex < track.sampleCount ? currentIndex : -1;
    }

    public long sampleTimeUs() {
        return currentIndex < track.sampleCount ? track.presentationUs[currentIndex] : -1L;
    }

    public int sampleSize() {
        return currentIndex < track.sampleCount ? track.sizes[currentIndex] : -1;
    }

    public boolean isSyncSample() {
        if (currentIndex >= track.sampleCount) return false;
        return track.syncFlags == null || track.syncFlags[currentIndex];
    }

    public boolean advance() {
        if (currentIndex < track.sampleCount) {
            currentIndex++;
        }
        return currentIndex < track.sampleCount;
    }

    /**
     * Reads the current sample into {@code dst} at {@code offset}, setting limit to
     * {@code offset + bytesRead} and position to {@code offset} (matching {@code MediaExtractor}).
     *
     * @return number of bytes written, or {@code -1} at end of stream.
     */
    public int readSampleData(ByteBuffer dst, int offset) throws IOException {
        ensureOpen();
        if (dst == null) throw new IllegalArgumentException("Destination ByteBuffer is null");
        if (offset < 0 || offset > dst.capacity()) {
            throw new IllegalArgumentException("Offset " + offset
                    + " out of destination capacity " + dst.capacity());
        }
        if (currentIndex >= track.sampleCount) {
            return -1;
        }

        int rawSize = track.sizes[currentIndex];
        long fileOffset = track.offsets[currentIndex];
        int naluLengthSize = track.naluLengthSize;

        if (naluLengthSize == 0) {
            if (rawSize > dst.capacity() - offset) {
                throw new IOException("Destination buffer capacity " + dst.capacity()
                        + " too small for sample size " + rawSize + " at offset " + offset);
            }
            readFullyIntoByteBuffer(fileOffset, dst, offset, rawSize);
            dst.limit(offset + rawSize);
            dst.position(offset);
            return rawSize;
        }

        if (rawSize == 0) {
            dst.limit(offset);
            dst.position(offset);
            return 0;
        }

        if (rawSize <= BUFFER_SIZE) {
            int cacheOffset = ensureCached(fileOffset, rawSize);
            return convertLengthPrefixedToAnnexB(
                    cache, cacheOffset, rawSize, naluLengthSize, dst, offset);
        }

        if (largeSampleBuffer == null || largeSampleBuffer.length < rawSize) {
            largeSampleBuffer = new byte[rawSize];
        }
        readFullyIntoArray(fileOffset, largeSampleBuffer, 0, rawSize);
        return convertLengthPrefixedToAnnexB(
                largeSampleBuffer, 0, rawSize, naluLengthSize, dst, offset);
    }

    public boolean isCurrentSampleDisposableNonReference(String mime) throws IOException {
        return classifyCurrentSample(mime, false);
    }

    public boolean isCurrentSampleIdr(String mime) throws IOException {
        return classifyCurrentSample(mime, true);
    }

    private boolean classifyCurrentSample(String mime, boolean wantIdr) throws IOException {
        ensureOpen();
        if (currentIndex >= track.sampleCount || track.naluLengthSize == 0) {
            return false;
        }
        int codec = BitstreamFrameClassifier.codecKind(mime);
        if (codec == BitstreamFrameClassifier.CODEC_UNKNOWN) {
            return false;
        }
        int rawSize = track.sizes[currentIndex];
        if (rawSize <= 0) {
            return false;
        }
        long fileOffset = track.offsets[currentIndex];
        int naluLengthSize = track.naluLengthSize;

        if (rawSize <= BUFFER_SIZE) {
            int cacheOffset = ensureCached(fileOffset, rawSize);
            return wantIdr
                    ? BitstreamFrameClassifier.isIdrLengthPrefixed(
                            mime, cache, cacheOffset, rawSize, naluLengthSize)
                    : BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                            mime, cache, cacheOffset, rawSize, naluLengthSize);
        }

        // Streaming NALU-header peek for oversized (>256 KB) samples without allocating scratch RAM.
        int minHeader = BitstreamFrameClassifier.headerSizeForCodec(codec);
        byte[] peek = new byte[4];
        long pos = fileOffset;
        long end = fileOffset + rawSize;
        int vclCount = 0;
        while (pos < end) {
            if (end - pos < naluLengthSize) return false;
            readFullyIntoArray(pos, peek, 0, naluLengthSize);
            long nalLen = BitstreamFrameClassifier.readUnsignedBigEndian(peek, 0, naluLengthSize);
            pos += naluLengthSize;
            if (nalLen > end - pos) return false;
            if (nalLen == 0L) continue;
            if (nalLen < minHeader) return false;
            readFullyIntoArray(pos, peek, 0, minHeader);
            int b0 = peek[0] & 0xFF;
            int b1 = minHeader == 2 ? (peek[1] & 0xFF) : 0;
            int result = BitstreamFrameClassifier.classifyNaluHeader(codec, b0, b1, wantIdr);
            if (result == BitstreamFrameClassifier.NALU_REJECT) return false;
            if (result == BitstreamFrameClassifier.NALU_VCL_MATCH) vclCount++;
            pos += nalLen;
        }
        return vclCount > 0;
    }

    private int convertLengthPrefixedToAnnexB(
            byte[] src,
            int srcStart,
            int srcLength,
            int naluLengthSize,
            ByteBuffer dst,
            int dstStart)
            throws IOException {
        int srcPos = srcStart;
        int srcEnd = srcStart + srcLength;
        int dstPos = dstStart;
        int dstCap = dst.capacity();

        dst.limit(dstCap);
        dst.position(dstStart);
        while (srcPos < srcEnd) {
            if (srcEnd - srcPos < naluLengthSize) {
                throw new IOException("Truncated NALU length prefix at sample " + currentIndex);
            }
            long nalLen = BitstreamFrameClassifier.readUnsignedBigEndian(
                    src, srcPos, naluLengthSize);
            srcPos += naluLengthSize;
            if (nalLen > srcEnd - srcPos) {
                throw new IOException("Corrupt NALU length " + nalLen
                        + " exceeds remaining sample bytes " + (srcEnd - srcPos)
                        + " at sample " + currentIndex);
            }
            if (nalLen == 0L) continue;
            int nalLenInt = (int) nalLen;
            if (dstCap - dstPos < 4 || nalLenInt > dstCap - dstPos - 4) {
                throw new IOException("Destination buffer capacity " + dstCap
                        + " too small for Annex-B sample at offset " + dstStart);
            }
            dst.put(ANNEX_B_START_CODE);
            dst.put(src, srcPos, nalLenInt);
            srcPos += nalLenInt;
            dstPos += 4 + nalLenInt;
        }

        int written = dstPos - dstStart;
        dst.limit(dstStart + written);
        dst.position(dstStart);
        return written;
    }

    private int ensureCached(long fileOffset, int length) throws IOException {
        if (cacheFilePos >= 0L && fileOffset >= cacheFilePos) {
            long rel = fileOffset - cacheFilePos;
            if (rel <= cacheLength - length) {
                return (int) rel;
            }
        }

        int keep = 0;
        if (cacheFilePos >= 0L && fileOffset >= cacheFilePos) {
            long rel = fileOffset - cacheFilePos;
            if (rel < cacheLength) {
                keep = cacheLength - (int) rel;
                System.arraycopy(cache, (int) rel, cache, 0, keep);
            }
        }

        long readPos = fileOffset + keep;
        cacheView.clear();
        cacheView.position(keep);
        cacheView.limit(BUFFER_SIZE);
        while (cacheView.hasRemaining()) {
            int n = channel.read(cacheView, readPos);
            if (n < 0) break;
            readPos += n;
        }

        cacheFilePos = fileOffset;
        cacheLength = cacheView.position();
        if (cacheLength < length) {
            throw new EOFException("Unexpected EOF reading sample at offset " + fileOffset
                    + " (wanted " + length + " bytes, got " + cacheLength + ")");
        }
        return 0;
    }

    private void readFullyIntoArray(long fileOffset, byte[] dst, int dstOffset, int length)
            throws IOException {
        if (length == 0) return;
        if (length <= BUFFER_SIZE) {
            int off = ensureCached(fileOffset, length);
            System.arraycopy(cache, off, dst, dstOffset, length);
            return;
        }

        int copied = 0;
        if (cacheFilePos >= 0L && fileOffset >= cacheFilePos) {
            long rel = fileOffset - cacheFilePos;
            if (rel < cacheLength) {
                copied = Math.min(length, cacheLength - (int) rel);
                System.arraycopy(cache, (int) rel, dst, dstOffset, copied);
            }
        }

        int remaining = length - copied;
        if (remaining > 0) {
            ByteBuffer wrap = ByteBuffer.wrap(dst, dstOffset + copied, remaining);
            long pos = fileOffset + copied;
            while (wrap.hasRemaining()) {
                int n = channel.read(wrap, pos);
                if (n < 0) {
                    throw new EOFException("Unexpected EOF reading sample at offset " + pos);
                }
                pos += n;
            }
        }
    }

    private void readFullyIntoByteBuffer(long fileOffset, ByteBuffer dst, int dstOffset, int length)
            throws IOException {
        if (length == 0) return;
        dst.limit(dstOffset + length);
        dst.position(dstOffset);
        if (length <= BUFFER_SIZE) {
            int off = ensureCached(fileOffset, length);
            dst.put(cache, off, length);
            return;
        }
        long pos = fileOffset;
        while (dst.hasRemaining()) {
            int n = channel.read(dst, pos);
            if (n < 0) {
                throw new EOFException("Unexpected EOF reading sample at offset " + pos);
            }
            pos += n;
        }
    }

    private void ensureOpen() throws IOException {
        if (closed) {
            throw new IOException("Mp4SampleReader is closed");
        }
    }

    @Override
    public void close() throws IOException {
        if (closed) return;
        closed = true;
        if (closeChannel) {
            channel.close();
        }
    }
}
