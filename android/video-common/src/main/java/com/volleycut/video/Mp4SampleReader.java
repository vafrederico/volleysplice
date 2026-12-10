package com.volleycut.video;

import android.content.res.AssetFileDescriptor;

import java.io.Closeable;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;

/**
 * Buffered, in-process MP4/MOV sample reader backed by {@link Mp4TrackIndex.TrackIndex}.
 *
 * <p>Uses positional {@link FileChannel#read(ByteBuffer, long)} into a reusable 256 KB read window
 * to avoid per-sample syscalls and never mutates the underlying channel's file position. Converts
 * length-prefixed AVC/HEVC/Dolby-Vision NALUs into Annex-B ({@code 00 00 00 01}) format directly
 * into the destination {@link ByteBuffer}, matching Android {@link android.media.MediaExtractor}
 * byte-for-byte.
 */
public final class Mp4SampleReader implements Closeable {
    private static final int BUFFER_SIZE = 256 * 1024;
    private static final byte[] ANNEX_B_START_CODE = new byte[]{0, 0, 0, 1};

    private final FileChannel channel;
    private final Mp4TrackIndex.TrackIndex track;
    private final boolean closeChannel;
    private final FileInputStream ownedStream;
    private final AssetFileDescriptor ownedAfd;

    private final byte[] cache = new byte[BUFFER_SIZE];
    private final ByteBuffer cacheView = ByteBuffer.wrap(cache);
    private final byte[] peekScratch = new byte[8];
    private byte[] largeSampleBuffer;

    private long cacheFilePos = -1L;
    private int cacheLength;
    private int currentIndex;
    private boolean closed;

    /**
     * Opens a reader owning {@code afd}. Calling {@link #close()} closes both the underlying stream
     * and {@code afd}.
     */
    public Mp4SampleReader(AssetFileDescriptor afd, Mp4TrackIndex.TrackIndex track)
            throws IOException {
        if (afd == null) throw new IllegalArgumentException("AssetFileDescriptor is null");
        if (track == null) throw new IllegalArgumentException("TrackIndex is null");
        if (afd.getStartOffset() != track.baseOffset) {
            throw new IllegalArgumentException("AssetFileDescriptor startOffset "
                    + afd.getStartOffset() + " does not match TrackIndex baseOffset "
                    + track.baseOffset);
        }
        FileInputStream stream = new FileInputStream(afd.getFileDescriptor());
        this.channel = stream.getChannel();
        this.track = track;
        this.closeChannel = true;
        this.ownedStream = stream;
        this.ownedAfd = afd;
    }

    /**
     * Opens a reader on a caller-owned {@link FileChannel}. Calling {@link #close()} does not close
     * {@code channel}, allowing multiple readers to share one channel via positional reads.
     */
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
        this.ownedStream = null;
        this.ownedAfd = null;
    }

    /** Opens a read-only reader owning its {@link FileChannel} for a local file. */
    public Mp4SampleReader(File file, Mp4TrackIndex.TrackIndex track) throws IOException {
        if (file == null) throw new IllegalArgumentException("File is null");
        if (track == null) throw new IllegalArgumentException("TrackIndex is null");
        this.channel = FileChannel.open(file.toPath(), StandardOpenOption.READ);
        this.track = track;
        this.closeChannel = true;
        this.ownedStream = null;
        this.ownedAfd = null;
    }

    public Mp4TrackIndex.TrackIndex trackIndex() {
        return track;
    }

    /** Moves the cursor to the 0-based {@code sampleIndex}. Retains the read cache window. */
    public void seekToSample(int sampleIndex) {
        if (sampleIndex < 0 || sampleIndex >= track.sampleCount) {
            throw new IndexOutOfBoundsException("Sample index " + sampleIndex
                    + " out of range [0, " + track.sampleCount + ")");
        }
        currentIndex = sampleIndex;
    }

    /** Current 0-based sample index, or {@code -1} at end of stream. */
    public int sampleIndex() {
        return currentIndex < track.sampleCount ? currentIndex : -1;
    }

    /** Current sample presentation timestamp in microseconds, or {@code -1L} at end of stream. */
    public long sampleTimeUs() {
        return currentIndex < track.sampleCount ? track.presentationUs[currentIndex] : -1L;
    }

    /** Current raw container sample size in bytes, or {@code -1} at end of stream. */
    public int sampleSize() {
        return currentIndex < track.sampleCount ? track.sizes[currentIndex] : -1;
    }

    /** Whether the current sample is marked as a sync (key) frame; {@code false} at end of stream. */
    public boolean isSyncSample() {
        return currentIndex < track.sampleCount && track.syncFlags[currentIndex];
    }

    /**
     * Advances to the next sample.
     *
     * @return {@code true} if a sample is available at the new position, {@code false} on EOS.
     */
    public boolean advance() {
        if (currentIndex < track.sampleCount) {
            currentIndex++;
        }
        return currentIndex < track.sampleCount;
    }

    /**
     * Reads the current sample into {@code dst} starting at {@code offset}, setting {@code dst}'s
     * limit to {@code offset + bytesRead} and position to {@code offset} (matching Android
     * {@link android.media.MediaExtractor#readSampleData(ByteBuffer, int)}).
     *
     * <p>For video tracks ({@code naluLengthSize > 0}), converts MP4 length-prefixed NALUs into
     * Annex-B ({@code 00 00 00 01}) start-code framing. Corrupt or truncated NALU lengths throw
     * {@link IOException} rather than indexing out of bounds.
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

    /**
     * Peeks the current sample's NALU headers without advancing the reader and returns {@code true}
     * only if {@link BitstreamFrameClassifier} guarantees the frame is a disposable non-reference
     * frame.
     */
    public boolean isCurrentSampleDisposableNonReference(String mime) throws IOException {
        return classifyCurrentSample(mime, false);
    }

    /**
     * Peeks the current sample's NALU headers without advancing the reader and returns {@code true}
     * only if {@link BitstreamFrameClassifier} confirms it is a closed-GOP IDR frame (H.264 type 5;
     * HEVC type 19/20).
     */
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
        long pos = fileOffset;
        long end = fileOffset + rawSize;
        int vclCount = 0;
        while (pos < end) {
            if (end - pos < naluLengthSize) {
                return false;
            }
            readFullyIntoArray(pos, peekScratch, 0, naluLengthSize);
            long nalLen = BitstreamFrameClassifier.readUnsignedBigEndian(
                    peekScratch, 0, naluLengthSize);
            pos += naluLengthSize;
            if (nalLen > end - pos) {
                return false;
            }
            if (nalLen == 0L) {
                continue;
            }
            if (nalLen < minHeader) {
                return false;
            }
            readFullyIntoArray(pos, peekScratch, 0, minHeader);
            int b0 = peekScratch[0] & 0xFF;
            int b1 = minHeader == 2 ? (peekScratch[1] & 0xFF) : 0;
            int result = BitstreamFrameClassifier.classifyNaluHeader(codec, b0, b1, wantIdr);
            if (result == BitstreamFrameClassifier.NALU_REJECT) {
                return false;
            }
            if (result == BitstreamFrameClassifier.NALU_VCL_MATCH) {
                vclCount++;
            }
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

        boolean hasArray = dst.hasArray();
        byte[] dstArr = hasArray ? dst.array() : null;
        int dstArrOff = hasArray ? dst.arrayOffset() : 0;
        if (!hasArray) {
            dst.limit(dstCap);
            dst.position(dstStart);
        }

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
            if (nalLen == 0L) {
                continue;
            }
            int nalLenInt = (int) nalLen;
            if (dstCap - dstPos < 4 || nalLenInt > dstCap - dstPos - 4) {
                throw new IOException("Destination buffer capacity " + dstCap
                        + " too small for Annex-B sample at offset " + dstStart);
            }
            if (hasArray) {
                int p = dstArrOff + dstPos;
                dstArr[p] = 0;
                dstArr[p + 1] = 0;
                dstArr[p + 2] = 0;
                dstArr[p + 3] = 1;
                System.arraycopy(src, srcPos, dstArr, p + 4, nalLenInt);
            } else {
                dst.put(ANNEX_B_START_CODE);
                dst.put(src, srcPos, nalLenInt);
            }
            srcPos += nalLenInt;
            dstPos += 4 + nalLenInt;
        }

        int written = dstPos - dstStart;
        dst.limit(dstStart + written);
        dst.position(dstStart);
        return written;
    }

    /**
     * Ensures {@code [fileOffset, fileOffset + length)} (with {@code length <= BUFFER_SIZE}) is
     * resident in {@link #cache} and returns the starting index inside {@link #cache}.
     */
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
            if (n < 0) {
                break;
            }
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
        if (dst.hasArray()) {
            readFullyIntoArray(fileOffset, dst.array(), dst.arrayOffset() + dstOffset, length);
            return;
        }
        if (length <= BUFFER_SIZE) {
            int off = ensureCached(fileOffset, length);
            dst.limit(dstOffset + length);
            dst.position(dstOffset);
            dst.put(cache, off, length);
            return;
        }

        dst.limit(dstOffset + length);
        dst.position(dstOffset);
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
        IOException firstError = null;
        if (ownedStream != null) {
            try {
                ownedStream.close();
            } catch (IOException e) {
                firstError = e;
            }
        } else if (closeChannel) {
            try {
                channel.close();
            } catch (IOException e) {
                firstError = e;
            }
        }
        if (ownedAfd != null) {
            try {
                ownedAfd.close();
            } catch (IOException e) {
                if (firstError == null) firstError = e;
            }
        }
        if (firstError != null) {
            throw firstError;
        }
    }
}
