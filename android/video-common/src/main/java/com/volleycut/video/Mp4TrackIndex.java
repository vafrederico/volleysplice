package com.volleycut.video;

import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Fast, in-process ISO BMFF (MP4/MOV) sample-table indexer that matches Android
 * {@link android.media.MediaExtractor} timestamps, sync flags, and sample offsets without Binder
 * IPC overhead.
 *
 * <p>Unsupported or malformed containers (fragmented MP4 with {@code mvex}/{@code moof}, encrypted
 * tracks with {@code encv}/{@code enca}/{@code sinf}, complex multi-segment {@code elst} edits,
 * missing/corrupt sample tables, or zero-sample tracks) fail closed by returning {@code null} so
 * callers can cleanly fall back to {@link android.media.MediaExtractor}.
 */
public final class Mp4TrackIndex {
    private static final int MAX_MOOV_BYTES = 64 * 1024 * 1024;
    private static final int MAX_SAMPLE_COUNT = 20_000_000;
    private static final int MAX_BOX_DEPTH = 16;

    private static final int BOX_FTYP = fourCc('f', 't', 'y', 'p');
    private static final int BOX_MOOV = fourCc('m', 'o', 'o', 'v');
    private static final int BOX_MOOF = fourCc('m', 'o', 'o', 'f');
    private static final int BOX_MVEX = fourCc('m', 'v', 'e', 'x');
    private static final int BOX_MVHD = fourCc('m', 'v', 'h', 'd');
    private static final int BOX_TRAK = fourCc('t', 'r', 'a', 'k');
    private static final int BOX_TKHD = fourCc('t', 'k', 'h', 'd');
    private static final int BOX_EDTS = fourCc('e', 'd', 't', 's');
    private static final int BOX_ELST = fourCc('e', 'l', 's', 't');
    private static final int BOX_MDIA = fourCc('m', 'd', 'i', 'a');
    private static final int BOX_MDHD = fourCc('m', 'd', 'h', 'd');
    private static final int BOX_HDLR = fourCc('h', 'd', 'l', 'r');
    private static final int BOX_MINF = fourCc('m', 'i', 'n', 'f');
    private static final int BOX_STBL = fourCc('s', 't', 'b', 'l');
    private static final int BOX_STSD = fourCc('s', 't', 's', 'd');
    private static final int BOX_STTS = fourCc('s', 't', 't', 's');
    private static final int BOX_CTTS = fourCc('c', 't', 't', 's');
    private static final int BOX_STSC = fourCc('s', 't', 's', 'c');
    private static final int BOX_STSZ = fourCc('s', 't', 's', 'z');
    private static final int BOX_STZ2 = fourCc('s', 't', 'z', '2');
    private static final int BOX_STCO = fourCc('s', 't', 'c', 'o');
    private static final int BOX_CO64 = fourCc('c', 'o', '6', '4');
    private static final int BOX_STSS = fourCc('s', 't', 's', 's');
    private static final int BOX_AVCC = fourCc('a', 'v', 'c', 'C');
    private static final int BOX_HVCC = fourCc('h', 'v', 'c', 'C');
    private static final int BOX_SINF = fourCc('s', 'i', 'n', 'f');
    private static final int BOX_SAIZ = fourCc('s', 'a', 'i', 'z');
    private static final int BOX_SAIO = fourCc('s', 'a', 'i', 'o');
    private static final int BOX_SENC = fourCc('s', 'e', 'n', 'c');
    private static final int BOX_UUID = fourCc('u', 'u', 'i', 'd');

    private static final int HANDLER_VIDE = fourCc('v', 'i', 'd', 'e');
    private static final int HANDLER_SOUN = fourCc('s', 'o', 'u', 'n');

    private static final int CODEC_AVC1 = fourCc('a', 'v', 'c', '1');
    private static final int CODEC_AVC3 = fourCc('a', 'v', 'c', '3');
    private static final int CODEC_HVC1 = fourCc('h', 'v', 'c', '1');
    private static final int CODEC_HEV1 = fourCc('h', 'e', 'v', '1');
    private static final int CODEC_DVH1 = fourCc('d', 'v', 'h', '1');
    private static final int CODEC_DVHE = fourCc('d', 'v', 'h', 'e');
    private static final int CODEC_MP4A = fourCc('m', 'p', '4', 'a');
    private static final int CODEC_ENCV = fourCc('e', 'n', 'c', 'v');
    private static final int CODEC_ENCA = fourCc('e', 'n', 'c', 'a');
    private static final int CODEC_DRMI = fourCc('d', 'r', 'm', 'i');

    private static final int FIXED_POINT_ONE = 0x00010000;

    private Mp4TrackIndex() {}

    /** Container-level index holding the primary video and audio tracks parsed from {@code moov}. */
    public static final class ContainerIndex {
        private final TrackIndex videoTrack;
        private final TrackIndex audioTrack;
        private final long movieTimescale;
        private final long movieDurationUs;

        ContainerIndex(
                TrackIndex videoTrack,
                TrackIndex audioTrack,
                long movieTimescale,
                long movieDurationUs) {
            this.videoTrack = videoTrack;
            this.audioTrack = audioTrack;
            this.movieTimescale = movieTimescale;
            this.movieDurationUs = movieDurationUs;
        }

        public TrackIndex videoTrack() {
            return videoTrack;
        }

        public TrackIndex audioTrack() {
            return audioTrack;
        }

        public long movieTimescale() {
            return movieTimescale;
        }

        public long movieDurationUs() {
            return movieDurationUs;
        }
    }

    /** Per-track sample table index with O(1) sample lookup and O(log K) sync-frame search. */
    public static final class TrackIndex {
        final long baseOffset;
        final int sampleCount;
        final long[] presentationUs;
        final long[] sortedPresentationUs;
        final long[] offsets;
        final int[] sizes;
        final boolean[] syncFlags;
        final int[] syncSampleIndices;
        final int[] cleanClosedGopCutIndices;
        final int naluLengthSize;
        final String codecFourCc;
        final String mimeType;
        final long durationUs;
        final int timescale;
        final int maxSampleSize;
        private final boolean syncPtsMonotonic;

        TrackIndex(
                long baseOffset,
                long[] presentationUs,
                long[] sortedPresentationUs,
                long[] offsets,
                int[] sizes,
                boolean[] syncFlags,
                int[] syncSampleIndices,
                int[] cleanClosedGopCutIndices,
                int naluLengthSize,
                String codecFourCc,
                String mimeType,
                long durationUs,
                int timescale,
                int maxSampleSize) {
            this.baseOffset = baseOffset;
            this.sampleCount = presentationUs.length;
            this.presentationUs = presentationUs;
            this.sortedPresentationUs = sortedPresentationUs;
            this.offsets = offsets;
            this.sizes = sizes;
            this.syncFlags = syncFlags;
            this.syncSampleIndices = syncSampleIndices;
            this.cleanClosedGopCutIndices = cleanClosedGopCutIndices;
            this.naluLengthSize = naluLengthSize;
            this.codecFourCc = codecFourCc;
            this.mimeType = mimeType;
            this.durationUs = durationUs;
            this.timescale = timescale;
            this.maxSampleSize = maxSampleSize;

            boolean monotonic = true;
            for (int i = 1; i < syncSampleIndices.length; i++) {
                if (presentationUs[syncSampleIndices[i]] < presentationUs[syncSampleIndices[i - 1]]) {
                    monotonic = false;
                    break;
                }
            }
            this.syncPtsMonotonic = monotonic;
        }

        public int sampleCount() {
            return sampleCount;
        }

        /** Presentation timestamps in microseconds in decode order. Do not mutate. */
        public long[] presentationUs() {
            return presentationUs;
        }

        /** Presentation timestamps in microseconds sorted in ascending presentation order. Do not mutate. */
        public long[] sortedPresentationUs() {
            return sortedPresentationUs;
        }

        /** Absolute channel byte offsets for each sample (includes {@link #baseOffset()}). Do not mutate. */
        public long[] offsets() {
            return offsets;
        }

        /** Raw byte sizes for each sample in the container. Do not mutate. */
        public int[] sizes() {
            return sizes;
        }

        /** Per-sample sync (keyframe) flags. Do not mutate. */
        public boolean[] syncFlags() {
            return syncFlags;
        }

        /** Ascending 0-based sample indices of all sync samples. Do not mutate. */
        public int[] syncSampleIndices() {
            return syncSampleIndices;
        }

        /**
         * Subset of {@link #syncSampleIndices()} where every earlier packet {@code j < i} has
         * {@code pts[j] < pts[i]} and every packet {@code j >= i} has {@code pts[j] >= pts[i]}
         * (zero B-frame PTS crossing the sync boundary). Do not mutate.
         */
        public int[] cleanClosedGopCutIndices() {
            return cleanClosedGopCutIndices;
        }

        /** NALU length-prefix size (1..4) for AVC/HEVC/DV video tracks, or {@code 0} for audio. */
        public int naluLengthSize() {
            return naluLengthSize;
        }

        public String codecFourCc() {
            return codecFourCc;
        }

        public String mimeType() {
            return mimeType;
        }

        public long durationUs() {
            return durationUs;
        }

        public int timescale() {
            return timescale;
        }

        public long baseOffset() {
            return baseOffset;
        }

        public int maxSampleSize() {
            return maxSampleSize;
        }

        /**
         * Returns the latest sync sample index whose presentation timestamp is {@code <= targetUs},
         * or {@code 0} if no sync sample meets that condition.
         */
        public int findPreviousSyncIndex(long targetUs) {
            if (syncSampleIndices.length == 0) {
                return 0;
            }
            if (syncPtsMonotonic) {
                if (presentationUs[syncSampleIndices[0]] > targetUs) {
                    return 0;
                }
                int lo = 0;
                int hi = syncSampleIndices.length - 1;
                while (lo < hi) {
                    int mid = (lo + hi + 1) >>> 1;
                    if (presentationUs[syncSampleIndices[mid]] <= targetUs) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                return syncSampleIndices[lo];
            }
            for (int k = syncSampleIndices.length - 1; k >= 0; k--) {
                int idx = syncSampleIndices[k];
                if (presentationUs[idx] <= targetUs) {
                    return idx;
                }
            }
            return 0;
        }
    }

    /** Convenience overload that indexes a whole local MP4/MOV file. */
    public static ContainerIndex parse(File file) throws IOException {
        if (file == null || !file.isFile()) return null;
        try (FileChannel channel = FileChannel.open(file.toPath(), StandardOpenOption.READ)) {
            return parse(channel, 0L, channel.size());
        }
    }

    /** Convenience overload that indexes an entire {@link FileChannel} from offset 0. */
    public static ContainerIndex parse(FileChannel channel) throws IOException {
        if (channel == null) return null;
        return parse(channel, 0L, channel.size());
    }

    /**
     * Parses ISO BMFF track indexes from {@code channel} within {@code [baseOffset, baseOffset +
     * length)}. Passing {@code length == -1L} (matching {@code AssetFileDescriptor.UNKNOWN_LENGTH})
     * reads through {@code channel.size()}. Never mutates {@code channel.position()}.
     *
     * @return a {@link ContainerIndex} with at least one supported video or audio track, or
     *     {@code null} if the container is unsupported, fragmented, encrypted, or malformed.
     */
    public static ContainerIndex parse(FileChannel channel, long baseOffset, long length)
            throws IOException {
        if (channel == null || baseOffset < 0 || length == 0 || length < -1L) {
            return null;
        }
        long channelSize = channel.size();
        if (baseOffset >= channelSize) {
            return null;
        }
        long effectiveEnd;
        if (length == -1L) {
            effectiveEnd = channelSize;
        } else {
            if (length > channelSize - baseOffset) {
                return null; // truncated slice
            }
            effectiveEnd = baseOffset + length;
        }
        if (effectiveEnd - baseOffset < 8) {
            return null;
        }

        // Top-level box walk using positional reads (O(number of top-level boxes), typically 3-5).
        ByteBuffer headerBuf = ByteBuffer.allocate(16);
        long pos = baseOffset;
        long moovPayloadStart = -1L;
        long moovPayloadLen = -1L;

        while (pos < effectiveEnd) {
            if (effectiveEnd - pos < 8) {
                return null; // trailing truncated top-level box header
            }
            readFullyPositional(channel, pos, headerBuf, 8);
            long rawSize = Integer.toUnsignedLong(headerBuf.getInt(0));
            int type = headerBuf.getInt(4);
            long headerSize = 8L;
            long boxSize;
            if (rawSize == 0L) {
                boxSize = effectiveEnd - pos;
            } else if (rawSize == 1L) {
                if (effectiveEnd - pos < 16) {
                    return null;
                }
                readFullyPositional(channel, pos + 8, headerBuf, 8);
                boxSize = headerBuf.getLong(0);
                if (boxSize < 16L) {
                    return null; // negative (uint64 overflow) or smaller than largesize header
                }
                headerSize = 16L;
            } else if (rawSize >= 8L) {
                boxSize = rawSize;
            } else {
                return null; // invalid size 2..7
            }
            if (boxSize > effectiveEnd - pos) {
                return null; // box extends past file/slice end
            }
            if (type == BOX_UUID) {
                if (boxSize < headerSize + 16L) {
                    return null;
                }
                headerSize += 16L;
            }

            if (type == BOX_MOOF) {
                return null; // fragmented MP4
            } else if (type == BOX_FTYP) {
                if (boxSize - headerSize < 8L) {
                    return null;
                }
            } else if (type == BOX_MOOV) {
                if (moovPayloadStart >= 0L) {
                    return null; // duplicate moov
                }
                moovPayloadStart = pos + headerSize;
                moovPayloadLen = boxSize - headerSize;
            }

            pos += boxSize;
        }

        if (moovPayloadStart < 0L || moovPayloadLen <= 0L || moovPayloadLen > MAX_MOOV_BYTES) {
            return null;
        }

        byte[] moov = new byte[(int) moovPayloadLen];
        readFullyPositional(channel, moovPayloadStart, ByteBuffer.wrap(moov), moov.length);
        return parseMoov(moov, baseOffset, effectiveEnd);
    }

    private static ContainerIndex parseMoov(byte[] moov, long baseOffset, long effectiveEnd) {
        long movieTimescale = -1L;
        long movieDurationTicks = 0L;
        boolean seenMvhd = false;
        List<RawTrack> tracks = new ArrayList<>();

        int pos = 0;
        int end = moov.length;
        while (pos < end) {
            BoxHeader box = readMemBox(moov, pos, end);
            if (box == null) {
                return null;
            }
            if (box.type == BOX_MVEX) {
                return null; // fragmented MP4
            } else if (box.type == BOX_MVHD) {
                if (seenMvhd) {
                    return null;
                }
                seenMvhd = true;
                long[] mvhd = parseMvhd(moov, box.payloadStart, box.boxEnd);
                if (mvhd == null) {
                    return null;
                }
                movieTimescale = mvhd[0];
                movieDurationTicks = mvhd[1];
            } else if (box.type == BOX_TRAK) {
                RawTrack raw = parseTrak(moov, box.payloadStart, box.boxEnd, 1);
                if (raw == null) {
                    return null; // structural corruption or encryption
                }
                if (raw.encrypted) {
                    return null;
                }
                tracks.add(raw);
            }
            pos = box.boxEnd;
        }

        if (!seenMvhd || movieTimescale <= 0L) {
            return null;
        }

        TrackIndex videoTrack = null;
        TrackIndex audioTrack = null;
        boolean seenVideo = false;
        boolean seenAudio = false;

        for (RawTrack raw : tracks) {
            if (raw.handlerType == HANDLER_VIDE) {
                if (seenVideo) continue;
                seenVideo = true;
                if (raw.unsupportedCodec) continue;
                TrackIndex built = buildTrackIndex(raw, movieTimescale, baseOffset, effectiveEnd);
                if (built == null) {
                    return null;
                }
                videoTrack = built;
            } else if (raw.handlerType == HANDLER_SOUN) {
                if (seenAudio) continue;
                seenAudio = true;
                if (raw.unsupportedCodec) continue;
                TrackIndex built = buildTrackIndex(raw, movieTimescale, baseOffset, effectiveEnd);
                if (built == null) {
                    return null;
                }
                audioTrack = built;
            }
        }

        if (videoTrack == null && audioTrack == null) {
            return null;
        }

        long movieDurationUs = movieDurationTicks > 0L
                ? ticksToUsUnsigned(movieDurationTicks, movieTimescale)
                : 0L;
        return new ContainerIndex(videoTrack, audioTrack, movieTimescale, movieDurationUs);
    }

    private static long[] parseMvhd(byte[] data, int start, int end) {
        int len = end - start;
        if (len < 4) return null;
        int version = data[start] & 0xFF;
        long timescale;
        long duration;
        if (version == 0) {
            if (len < 96) return null;
            timescale = readUint32(data, start + 12);
            duration = readUint32(data, start + 16);
        } else if (version == 1) {
            if (len < 108) return null;
            timescale = readUint32(data, start + 20);
            duration = readInt64(data, start + 24);
            if (duration < 0L) duration = 0L;
        } else {
            return null;
        }
        if (timescale <= 0L) return null;
        return new long[]{timescale, duration};
    }

    private static RawTrack parseTrak(byte[] data, int start, int end, int depth) {
        if (depth > MAX_BOX_DEPTH) return null;
        RawTrack track = new RawTrack();
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) return null;
            if (box.type == BOX_TKHD) {
                if (!validateTkhd(data, box.payloadStart, box.boxEnd)) {
                    track.malformed = true;
                } else {
                    track.seenTkhd = true;
                }
            } else if (box.type == BOX_EDTS) {
                parseEdts(data, box.payloadStart, box.boxEnd, track, depth + 1);
            } else if (box.type == BOX_MDIA) {
                parseMdia(data, box.payloadStart, box.boxEnd, track, depth + 1);
            }
            if (track.encrypted) return track;
            pos = box.boxEnd;
        }
        return track;
    }

    private static boolean validateTkhd(byte[] data, int start, int end) {
        int len = end - start;
        if (len < 4) return false;
        int version = data[start] & 0xFF;
        if (version == 0) return len >= 84;
        if (version == 1) return len >= 96;
        return false;
    }

    private static void parseEdts(byte[] data, int start, int end, RawTrack track, int depth) {
        if (depth > MAX_BOX_DEPTH) {
            track.malformed = true;
            return;
        }
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) {
                track.malformed = true;
                return;
            }
            if (box.type == BOX_ELST) {
                if (track.seenElst) {
                    track.elstUnsupported = true;
                    return;
                }
                track.seenElst = true;
                parseElst(data, box.payloadStart, box.boxEnd, track);
            }
            pos = box.boxEnd;
        }
    }

    private static void parseElst(byte[] data, int start, int end, RawTrack track) {
        int len = end - start;
        if (len < 8) {
            track.malformed = true;
            return;
        }
        int version = data[start] & 0xFF;
        if (version != 0 && version != 1) {
            track.elstUnsupported = true;
            return;
        }
        long entryCountLong = readUint32(data, start + 4);
        int entrySize = version == 0 ? 12 : 20;
        if (entryCountLong > 2L) {
            // Complex multi-segment edit list: fail closed to MediaExtractor.
            track.elstUnsupported = true;
            return;
        }
        int entryCount = (int) entryCountLong;
        if (len - 8 < entryCount * entrySize) {
            track.malformed = true;
            return;
        }
        if (entryCount == 0) {
            return;
        }

        int p = start + 8;
        boolean emptyEditPresent = false;
        for (int i = 0; i < entryCount; i++) {
            long segmentDuration;
            long mediaTime;
            int mediaRate;
            if (version == 0) {
                segmentDuration = readUint32(data, p);
                mediaTime = readInt32(data, p + 4);
                mediaRate = readInt32(data, p + 8);
                p += 12;
            } else {
                segmentDuration = readInt64(data, p);
                mediaTime = readInt64(data, p + 8);
                mediaRate = readInt32(data, p + 16);
                p += 20;
                if (segmentDuration < 0L) {
                    track.elstUnsupported = true;
                    return;
                }
            }

            if (i == 0 && mediaTime == -1L) {
                if (entryCount == 1) {
                    // Empty-only edit with no media segment.
                    track.elstUnsupported = true;
                    return;
                }
                if (mediaRate != FIXED_POINT_ONE && mediaRate != 0) {
                    track.elstUnsupported = true;
                    return;
                }
                emptyEditPresent = true;
                track.elstInitialEmptyEditMovieTicks = segmentDuration;
            } else if (i == 0 && mediaTime >= 0L) {
                if (entryCount != 1 || mediaRate != FIXED_POINT_ONE) {
                    track.elstUnsupported = true;
                    return;
                }
                track.elstShiftStartTicks = mediaTime;
            } else if (i == 1 && emptyEditPresent && mediaTime >= 0L) {
                if (mediaRate != FIXED_POINT_ONE) {
                    track.elstUnsupported = true;
                    return;
                }
                track.elstShiftStartTicks = mediaTime;
            } else {
                track.elstUnsupported = true;
                return;
            }
        }
    }

    private static void parseMdia(byte[] data, int start, int end, RawTrack track, int depth) {
        if (depth > MAX_BOX_DEPTH) {
            track.malformed = true;
            return;
        }
        int minfStart = -1;
        int minfEnd = -1;
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) {
                track.malformed = true;
                return;
            }
            if (box.type == BOX_MDHD) {
                if (!parseMdhd(data, box.payloadStart, box.boxEnd, track)) {
                    track.malformed = true;
                }
            } else if (box.type == BOX_HDLR) {
                if (!parseHdlr(data, box.payloadStart, box.boxEnd, track)) {
                    track.malformed = true;
                }
            } else if (box.type == BOX_MINF) {
                minfStart = box.payloadStart;
                minfEnd = box.boxEnd;
            }
            pos = box.boxEnd;
        }
        // Only parse minf/stbl for video and audio tracks; ignore metadata/timecode/subtitle tracks.
        if ((track.handlerType == HANDLER_VIDE || track.handlerType == HANDLER_SOUN)
                && minfStart >= 0) {
            parseMinf(data, minfStart, minfEnd, track, depth + 1);
        }
    }

    private static boolean parseMdhd(byte[] data, int start, int end, RawTrack track) {
        int len = end - start;
        if (len < 4) return false;
        int version = data[start] & 0xFF;
        long timescale;
        long duration;
        if (version == 0) {
            if (len < 24) return false;
            timescale = readUint32(data, start + 12);
            duration = readUint32(data, start + 16);
            if (duration == 0xFFFFFFFFL) duration = 0L;
        } else if (version == 1) {
            if (len < 36) return false;
            timescale = readUint32(data, start + 20);
            duration = readInt64(data, start + 24);
            if (duration == -1L) duration = 0L;
            if (duration < 0L) return false;
        } else {
            return false;
        }
        if (timescale <= 0L || timescale > Integer.MAX_VALUE) {
            return false;
        }
        track.seenMdhd = true;
        track.timescale = (int) timescale;
        track.mdhdDurationTicks = duration;
        return true;
    }

    private static boolean parseHdlr(byte[] data, int start, int end, RawTrack track) {
        int len = end - start;
        if (len < 24) return false;
        track.handlerType = readInt32(data, start + 8);
        return true;
    }

    private static void parseMinf(byte[] data, int start, int end, RawTrack track, int depth) {
        if (depth > MAX_BOX_DEPTH) {
            track.malformed = true;
            return;
        }
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) {
                track.malformed = true;
                return;
            }
            if (box.type == BOX_STBL) {
                parseStbl(data, box.payloadStart, box.boxEnd, track, depth + 1);
                if (track.encrypted) return;
            }
            pos = box.boxEnd;
        }
    }

    private static void parseStbl(byte[] data, int start, int end, RawTrack track, int depth) {
        if (depth > MAX_BOX_DEPTH) {
            track.malformed = true;
            return;
        }
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) {
                track.malformed = true;
                return;
            }
            int type = box.type;
            if (type == BOX_SINF || type == BOX_SAIZ || type == BOX_SAIO || type == BOX_SENC) {
                track.encrypted = true;
                return;
            } else if (type == BOX_STSD) {
                parseStsd(data, box.payloadStart, box.boxEnd, track);
                if (track.encrypted) return;
            } else if (type == BOX_STTS) {
                if (track.sttsStart >= 0) {
                    track.malformed = true;
                } else {
                    track.sttsStart = box.payloadStart;
                    track.sttsEnd = box.boxEnd;
                }
            } else if (type == BOX_CTTS) {
                if (track.cttsStart >= 0) {
                    track.malformed = true;
                } else {
                    track.cttsStart = box.payloadStart;
                    track.cttsEnd = box.boxEnd;
                }
            } else if (type == BOX_STSC) {
                if (track.stscStart >= 0) {
                    track.malformed = true;
                } else {
                    track.stscStart = box.payloadStart;
                    track.stscEnd = box.boxEnd;
                }
            } else if (type == BOX_STSZ || type == BOX_STZ2) {
                if (track.stszStart >= 0) {
                    track.malformed = true;
                } else {
                    track.stszIsCompact = (type == BOX_STZ2);
                    track.stszStart = box.payloadStart;
                    track.stszEnd = box.boxEnd;
                }
            } else if (type == BOX_STCO || type == BOX_CO64) {
                if (track.stcoStart >= 0) {
                    track.malformed = true;
                } else {
                    track.stcoIs64 = (type == BOX_CO64);
                    track.stcoStart = box.payloadStart;
                    track.stcoEnd = box.boxEnd;
                }
            } else if (type == BOX_STSS) {
                if (track.stssStart >= 0) {
                    track.malformed = true;
                } else {
                    track.stssStart = box.payloadStart;
                    track.stssEnd = box.boxEnd;
                }
            }
            pos = box.boxEnd;
        }
        track.moovData = data;
    }

    private static void parseStsd(byte[] data, int start, int end, RawTrack track) {
        int len = end - start;
        if (len < 8) {
            track.malformed = true;
            return;
        }
        long entryCount = readUint32(data, start + 4);
        if (entryCount != 1L) {
            track.malformed = true;
            return;
        }
        BoxHeader entry = readMemBox(data, start + 8, end);
        if (entry == null) {
            track.malformed = true;
            return;
        }
        int codec = entry.type;
        if (codec == CODEC_ENCV || codec == CODEC_ENCA || codec == CODEC_DRMI) {
            track.encrypted = true;
            return;
        }

        if (track.handlerType == HANDLER_VIDE) {
            boolean isAvc = (codec == CODEC_AVC1 || codec == CODEC_AVC3);
            boolean isHevc = (codec == CODEC_HVC1 || codec == CODEC_HEV1);
            boolean isDv = (codec == CODEC_DVH1 || codec == CODEC_DVHE);
            if (!isAvc && !isHevc && !isDv) {
                track.unsupportedCodec = true;
                return;
            }
            int payloadLen = entry.boxEnd - entry.payloadStart;
            if (payloadLen < 78) {
                track.malformed = true;
                return;
            }
            track.codecFourCc = fourCcToString(codec);
            track.mimeType = BitstreamFrameClassifier.mimeForFourCc(track.codecFourCc);

            int avcNaluLen = 0;
            int hevcNaluLen = 0;
            int childPos = entry.payloadStart + 78;
            while (childPos < entry.boxEnd) {
                BoxHeader child = readMemBox(data, childPos, entry.boxEnd);
                if (child == null) {
                    track.malformed = true;
                    return;
                }
                if (child.type == BOX_SINF) {
                    track.encrypted = true;
                    return;
                } else if (child.type == BOX_AVCC) {
                    if (child.boxEnd - child.payloadStart < 5) {
                        track.malformed = true;
                        return;
                    }
                    avcNaluLen = (data[child.payloadStart + 4] & 0x03) + 1;
                } else if (child.type == BOX_HVCC) {
                    if (child.boxEnd - child.payloadStart < 23) {
                        track.malformed = true;
                        return;
                    }
                    hevcNaluLen = (data[child.payloadStart + 21] & 0x03) + 1;
                }
                childPos = child.boxEnd;
            }
            if (isAvc) {
                if (avcNaluLen == 0) {
                    track.malformed = true;
                    return;
                }
                track.naluLengthSize = avcNaluLen;
            } else if (isHevc) {
                if (hevcNaluLen == 0) {
                    track.malformed = true;
                    return;
                }
                track.naluLengthSize = hevcNaluLen;
            } else {
                // Dolby Vision (dvh1/dvhe): typically HEVC base (hvcC), occasionally AVC (avcC).
                int resolved = hevcNaluLen != 0 ? hevcNaluLen : avcNaluLen;
                if (resolved == 0) {
                    track.malformed = true;
                    return;
                }
                track.naluLengthSize = resolved;
            }
            track.seenStsd = true;
        } else if (track.handlerType == HANDLER_SOUN) {
            if (codec != CODEC_MP4A) {
                track.unsupportedCodec = true;
                return;
            }
            int payloadLen = entry.boxEnd - entry.payloadStart;
            if (payloadLen < 28) {
                track.malformed = true;
                return;
            }
            int audioVersion = readUint16(data, entry.payloadStart + 8);
            int headerBytes;
            if (audioVersion == 0) {
                headerBytes = 28;
            } else if (audioVersion == 1) {
                headerBytes = 44;
            } else if (audioVersion == 2) {
                headerBytes = 64;
            } else {
                track.malformed = true;
                return;
            }
            if (payloadLen < headerBytes) {
                track.malformed = true;
                return;
            }
            int childPos = entry.payloadStart + headerBytes;
            while (childPos < entry.boxEnd) {
                BoxHeader child = readMemBox(data, childPos, entry.boxEnd);
                if (child == null) {
                    track.malformed = true;
                    return;
                }
                if (child.type == BOX_SINF) {
                    track.encrypted = true;
                    return;
                }
                childPos = child.boxEnd;
            }
            track.codecFourCc = fourCcToString(codec);
            track.mimeType = BitstreamFrameClassifier.mimeForFourCc(track.codecFourCc);
            track.naluLengthSize = 0;
            track.seenStsd = true;
        }
    }

    private static TrackIndex buildTrackIndex(
            RawTrack raw, long movieTimescale, long baseOffset, long effectiveEnd) {
        if (raw.malformed || raw.encrypted || raw.elstUnsupported
                || !raw.seenTkhd || !raw.seenMdhd || !raw.seenStsd || raw.moovData == null
                || raw.sttsStart < 0 || raw.stscStart < 0
                || raw.stszStart < 0 || raw.stcoStart < 0) {
            return null;
        }
        byte[] data = raw.moovData;

        // 1. Parse stsz / stz2 -> per-sample byte sizes.
        int[] sizes = parseSampleSizes(data, raw.stszStart, raw.stszEnd, raw.stszIsCompact);
        if (sizes == null || sizes.length == 0) {
            return null;
        }
        int sampleCount = sizes.length;
        int maxSampleSize = 0;
        for (int sz : sizes) {
            if (sz > maxSampleSize) {
                maxSampleSize = sz;
            }
        }

        // 2. Parse stco / co64 -> chunk offsets (relative to baseOffset).
        long[] chunkOffsets = parseChunkOffsets(data, raw.stcoStart, raw.stcoEnd, raw.stcoIs64);
        if (chunkOffsets == null || chunkOffsets.length == 0) {
            return null;
        }

        // 3. Parse stsc & expand chunk offsets -> per-sample absolute channel offsets.
        long[] offsets = buildSampleOffsets(
                data, raw.stscStart, raw.stscEnd, chunkOffsets, sizes, baseOffset, effectiveEnd);
        if (offsets == null) {
            return null;
        }

        // 4. Parse stts -> decoding timestamps (ticks) & total duration ticks.
        long[] dts = new long[sampleCount];
        long totalSttsTicks = parseStts(data, raw.sttsStart, raw.sttsEnd, dts);
        if (totalSttsTicks < 0L) {
            return null;
        }

        // 5. Parse optional ctts (v0 unsigned, v1 signed) -> raw composition timestamps (ticks).
        long[] rawCts;
        if (raw.cttsStart >= 0) {
            rawCts = applyCtts(data, raw.cttsStart, raw.cttsEnd, dts);
            if (rawCts == null) {
                return null;
            }
        } else {
            rawCts = dts;
        }

        // 6. Apply elst shift & initial empty edit exactly like Android MPEG4Extractor.
        long elstInitialEmptyEditTicks = 0L;
        if (raw.elstInitialEmptyEditMovieTicks > 0L) {
            elstInitialEmptyEditTicks = rescaleRoundHalfUp(
                    raw.elstInitialEmptyEditMovieTicks, raw.timescale, movieTimescale);
            if (elstInitialEmptyEditTicks < 0L) {
                return null;
            }
        }
        long elstShiftStartTicks = raw.elstShiftStartTicks;
        long[] presentationUs = new long[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            long cts = rawCts[i];
            if (elstInitialEmptyEditTicks > 0L) {
                if (cts > Long.MAX_VALUE - elstInitialEmptyEditTicks) {
                    return null;
                }
                cts += elstInitialEmptyEditTicks;
            }
            if (elstShiftStartTicks > 0L) {
                // Intentionally allows negative cts (e.g., audio encoder-delay priming samples),
                // matching AOSP MPEG4Source::read().
                cts -= elstShiftStartTicks;
            }
            presentationUs[i] = ticksToUsSigned(cts, raw.timescale);
        }

        long[] sortedPresentationUs = presentationUs.clone();
        Arrays.sort(sortedPresentationUs);

        // 7. Parse optional stss -> sync flags & sorted sync sample indices.
        boolean[] syncFlags = new boolean[sampleCount];
        int[] syncSampleIndices;
        if (raw.stssStart < 0) {
            // Absent stss means every sample is a sync sample (ISO/IEC 14496-12 §8.6.2).
            Arrays.fill(syncFlags, true);
            syncSampleIndices = new int[sampleCount];
            for (int i = 0; i < sampleCount; i++) {
                syncSampleIndices[i] = i;
            }
        } else {
            syncSampleIndices = parseStss(data, raw.stssStart, raw.stssEnd, sampleCount, syncFlags);
            if (syncSampleIndices == null) {
                return null;
            }
        }

        // 8. Compute clean closed-GOP cut indices in O(N) via prefix max & suffix min.
        int[] cleanClosedGopCutIndices = computeCleanClosedGopCutIndices(
                presentationUs, syncSampleIndices);

        long durationTicks = raw.mdhdDurationTicks > 0L ? raw.mdhdDurationTicks : totalSttsTicks;
        long durationUs = ticksToUsUnsigned(durationTicks, raw.timescale);

        return new TrackIndex(
                baseOffset,
                presentationUs,
                sortedPresentationUs,
                offsets,
                sizes,
                syncFlags,
                syncSampleIndices,
                cleanClosedGopCutIndices,
                raw.naluLengthSize,
                raw.codecFourCc,
                raw.mimeType,
                durationUs,
                raw.timescale,
                maxSampleSize);
    }

    private static int[] parseSampleSizes(byte[] data, int start, int end, boolean compact) {
        int len = end - start;
        if (len < 12) return null;
        if (readInt32(data, start) != 0) return null; // version 0, flags 0
        long sampleCountLong = readUint32(data, start + 8);
        if (sampleCountLong <= 0L || sampleCountLong > MAX_SAMPLE_COUNT) {
            return null;
        }
        int sampleCount = (int) sampleCountLong;
        int[] sizes = new int[sampleCount];

        if (!compact) {
            long constantSize = readUint32(data, start + 4);
            if (constantSize > Integer.MAX_VALUE) return null;
            if (constantSize > 0L) {
                Arrays.fill(sizes, (int) constantSize);
                return sizes;
            }
            if ((long) (len - 12) < (long) sampleCount * 4L) {
                return null;
            }
            int p = start + 12;
            for (int i = 0; i < sampleCount; i++, p += 4) {
                long sz = readUint32(data, p);
                if (sz > Integer.MAX_VALUE) return null;
                sizes[i] = (int) sz;
            }
            return sizes;
        } else {
            // stz2: bytes 4..6 reserved (0), byte 7 field_size in {4, 8, 16}
            if (data[start + 4] != 0 || data[start + 5] != 0 || data[start + 6] != 0) {
                return null;
            }
            int fieldSize = data[start + 7] & 0xFF;
            int p = start + 12;
            if (fieldSize == 16) {
                if ((long) (len - 12) < (long) sampleCount * 2L) return null;
                for (int i = 0; i < sampleCount; i++, p += 2) {
                    sizes[i] = readUint16(data, p);
                }
                return sizes;
            } else if (fieldSize == 8) {
                if (len - 12 < sampleCount) return null;
                for (int i = 0; i < sampleCount; i++, p++) {
                    sizes[i] = data[p] & 0xFF;
                }
                return sizes;
            } else if (fieldSize == 4) {
                int needed = (sampleCount + 1) >>> 1;
                if (len - 12 < needed) return null;
                for (int i = 0; i < sampleCount; i++) {
                    int b = data[p + (i >>> 1)] & 0xFF;
                    sizes[i] = (i & 1) == 0 ? (b >>> 4) : (b & 0x0F);
                }
                return sizes;
            } else {
                return null;
            }
        }
    }

    private static long[] parseChunkOffsets(byte[] data, int start, int end, boolean is64) {
        int len = end - start;
        if (len < 8) return null;
        if (readInt32(data, start) != 0) return null; // version 0, flags 0
        long countLong = readUint32(data, start + 4);
        if (countLong <= 0L || countLong > MAX_SAMPLE_COUNT) {
            return null;
        }
        int count = (int) countLong;
        int entryBytes = is64 ? 8 : 4;
        if ((long) (len - 8) < (long) count * entryBytes) {
            return null;
        }
        long[] chunkOffsets = new long[count];
        int p = start + 8;
        if (is64) {
            for (int i = 0; i < count; i++, p += 8) {
                long off = readInt64(data, p);
                if (off < 0L) return null;
                chunkOffsets[i] = off;
            }
        } else {
            for (int i = 0; i < count; i++, p += 4) {
                chunkOffsets[i] = readUint32(data, p);
            }
        }
        return chunkOffsets;
    }

    private static long[] buildSampleOffsets(
            byte[] data,
            int start,
            int end,
            long[] chunkOffsets,
            int[] sizes,
            long baseOffset,
            long effectiveEnd) {
        int len = end - start;
        if (len < 8) return null;
        if (readInt32(data, start) != 0) return null; // version 0, flags 0
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong <= 0L || entryCountLong > MAX_SAMPLE_COUNT) {
            return null;
        }
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) < (long) entryCount * 12L) {
            return null;
        }

        int[] firstChunk = new int[entryCount];
        int[] samplesPerChunk = new int[entryCount];
        int p = start + 8;
        for (int e = 0; e < entryCount; e++, p += 12) {
            long fc = readUint32(data, p);
            long spc = readUint32(data, p + 4);
            long sdi = readUint32(data, p + 8);
            if (fc <= 0L || fc > chunkOffsets.length || spc <= 0L || spc > MAX_SAMPLE_COUNT) {
                return null;
            }
            if (sdi != 1L) {
                return null; // multi-stsd sample description switching not supported
            }
            if (e == 0 && fc != 1L) {
                return null;
            }
            if (e > 0 && fc <= firstChunk[e - 1]) {
                return null;
            }
            firstChunk[e] = (int) fc;
            samplesPerChunk[e] = (int) spc;
        }

        int sampleCount = sizes.length;
        long[] offsets = new long[sampleCount];
        int sampleIdx = 0;
        long maxRelativeOffset = effectiveEnd - baseOffset;

        for (int e = 0; e < entryCount && sampleIdx < sampleCount; e++) {
            int chunkStart = firstChunk[e] - 1;
            int chunkEnd = (e + 1 < entryCount) ? (firstChunk[e + 1] - 1) : chunkOffsets.length;
            int spc = samplesPerChunk[e];
            for (int c = chunkStart; c < chunkEnd && sampleIdx < sampleCount; c++) {
                long relOffset = chunkOffsets[c];
                if (relOffset < 0L || relOffset > maxRelativeOffset) {
                    return null;
                }
                long pos = baseOffset + relOffset;
                for (int k = 0; k < spc && sampleIdx < sampleCount; k++) {
                    int sz = sizes[sampleIdx];
                    if (sz < 0 || pos > effectiveEnd - sz) {
                        return null;
                    }
                    offsets[sampleIdx] = pos;
                    pos += sz;
                    sampleIdx++;
                }
            }
        }
        return sampleIdx == sampleCount ? offsets : null;
    }

    private static long parseStts(byte[] data, int start, int end, long[] outDts) {
        int len = end - start;
        if (len < 8) return -1L;
        if (readInt32(data, start) != 0) return -1L; // version 0, flags 0
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong <= 0L || entryCountLong > MAX_SAMPLE_COUNT) {
            return -1L;
        }
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) < (long) entryCount * 8L) {
            return -1L;
        }

        int sampleCount = outDts.length;
        int sampleIdx = 0;
        long currentDts = 0L;
        int p = start + 8;
        for (int e = 0; e < entryCount && sampleIdx < sampleCount; e++, p += 8) {
            long count = readUint32(data, p);
            long delta = readUint32(data, p + 4);
            long take = Math.min(count, (long) (sampleCount - sampleIdx));
            for (long k = 0; k < take; k++) {
                outDts[sampleIdx++] = currentDts;
                if (currentDts > Long.MAX_VALUE - delta) {
                    return -1L;
                }
                currentDts += delta;
            }
        }
        return sampleIdx == sampleCount ? currentDts : -1L;
    }

    private static long[] applyCtts(byte[] data, int start, int end, long[] dts) {
        int len = end - start;
        if (len < 8) return null;
        int verFlags = readInt32(data, start);
        int version = verFlags >>> 24;
        int flags = verFlags & 0x00FFFFFF;
        if ((version != 0 && version != 1) || flags != 0) {
            return null;
        }
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong > MAX_SAMPLE_COUNT) {
            return null;
        }
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) != (long) entryCount * 8L) {
            return null; // matches AOSP SampleTable::setCompositionTimeToSampleParams
        }

        int sampleCount = dts.length;
        long[] rawCts = new long[sampleCount];
        int sampleIdx = 0;
        int p = start + 8;
        for (int e = 0; e < entryCount && sampleIdx < sampleCount; e++, p += 8) {
            long count = readUint32(data, p);
            int rawOffset = readInt32(data, p + 4);
            // Version 0: unsigned 32-bit offset; version 1: signed 32-bit offset.
            long offset = (version == 0) ? Integer.toUnsignedLong(rawOffset) : (long) rawOffset;
            long take = Math.min(count, (long) (sampleCount - sampleIdx));
            for (long k = 0; k < take; k++) {
                long d = dts[sampleIdx];
                if (offset > 0L && d > Long.MAX_VALUE - offset) {
                    return null;
                }
                long c = d + offset;
                if (c < 0L) {
                    return null; // matches AOSP SampleIterator underflow check
                }
                rawCts[sampleIdx++] = c;
            }
        }
        // Samples beyond the end of ctts default to offset 0 (matches AOSP CompositionDeltaLookup).
        while (sampleIdx < sampleCount) {
            rawCts[sampleIdx] = dts[sampleIdx];
            sampleIdx++;
        }
        return rawCts;
    }

    private static int[] parseStss(
            byte[] data, int start, int end, int sampleCount, boolean[] syncFlags) {
        int len = end - start;
        if (len < 8) return null;
        if (readInt32(data, start) != 0) return null; // version 0, flags 0
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong > MAX_SAMPLE_COUNT) {
            return null;
        }
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) < (long) entryCount * 4L) {
            return null;
        }
        int[] indices = new int[entryCount];
        boolean strictlyIncreasing = true;
        int p = start + 8;
        for (int i = 0; i < entryCount; i++, p += 4) {
            long sampleNum = readUint32(data, p);
            if (sampleNum <= 0L || sampleNum > sampleCount) {
                return null;
            }
            int idx = (int) (sampleNum - 1L);
            indices[i] = idx;
            syncFlags[idx] = true;
            if (i > 0 && idx <= indices[i - 1]) {
                strictlyIncreasing = false;
            }
        }
        if (strictlyIncreasing) {
            return indices;
        }
        // Deduplicate & sort defensively if a muxer wrote unsorted or repeated stss entries.
        Arrays.sort(indices);
        int unique = 0;
        for (int i = 0; i < indices.length; i++) {
            if (i == 0 || indices[i] != indices[i - 1]) {
                indices[unique++] = indices[i];
            }
        }
        return unique == indices.length ? indices : Arrays.copyOf(indices, unique);
    }

    static int[] computeCleanClosedGopCutIndices(long[] presentationUs, int[] syncSampleIndices) {
        int n = presentationUs.length;
        if (n == 0 || syncSampleIndices.length == 0) {
            return new int[0];
        }
        long[] suffixMin = new long[n];
        long minSoFar = Long.MAX_VALUE;
        for (int i = n - 1; i >= 0; i--) {
            if (presentationUs[i] < minSoFar) {
                minSoFar = presentationUs[i];
            }
            suffixMin[i] = minSoFar;
        }

        int[] tmp = new int[syncSampleIndices.length];
        int count = 0;
        long prefixMax = Long.MIN_VALUE;
        int syncPtr = 0;
        for (int i = 0; i < n && syncPtr < syncSampleIndices.length; i++) {
            if (i == syncSampleIndices[syncPtr]) {
                long pts = presentationUs[i];
                boolean leftClean = (i == 0) || (prefixMax < pts);
                boolean rightClean = (suffixMin[i] >= pts);
                if (leftClean && rightClean) {
                    tmp[count++] = i;
                }
                syncPtr++;
            }
            if (presentationUs[i] > prefixMax) {
                prefixMax = presentationUs[i];
            }
        }
        return count == tmp.length ? tmp : Arrays.copyOf(tmp, count);
    }

    /**
     * Converts signed media ticks to microseconds truncating toward zero, matching C++
     * {@code (int64_t)(((long double)cts * 1000000) / timescale)} without 64-bit overflow.
     */
    static long ticksToUsSigned(long ticks, int timescale) {
        long ts = timescale;
        return (ticks / ts) * 1_000_000L + ((ticks % ts) * 1_000_000L) / ts;
    }

    private static long ticksToUsUnsigned(long ticks, long timescale) {
        if (ticks <= 0L || timescale <= 0L) return 0L;
        if (timescale <= Integer.MAX_VALUE) {
            return (ticks / timescale) * 1_000_000L + ((ticks % timescale) * 1_000_000L) / timescale;
        }
        return BigInteger.valueOf(ticks)
                .multiply(BigInteger.valueOf(1_000_000L))
                .divide(BigInteger.valueOf(timescale))
                .longValue();
    }

    /**
     * Rescales {@code (value * num + den / 2) / den} matching AOSP's
     * {@code elst_initial_empty_edit_ticks} movie-to-media timescale conversion.
     */
    private static long rescaleRoundHalfUp(long value, long num, long den) {
        if (value == 0L) return 0L;
        BigInteger scaled = BigInteger.valueOf(value)
                .multiply(BigInteger.valueOf(num))
                .add(BigInteger.valueOf(den >>> 1))
                .divide(BigInteger.valueOf(den));
        if (scaled.bitLength() >= 63) {
            return -1L;
        }
        return scaled.longValue();
    }

    private static BoxHeader readMemBox(byte[] data, int pos, int limit) {
        if (limit - pos < 8) return null;
        long rawSize = readUint32(data, pos);
        int type = readInt32(data, pos + 4);
        int headerSize = 8;
        long boxSize;
        if (rawSize == 0L) {
            boxSize = limit - pos;
        } else if (rawSize == 1L) {
            if (limit - pos < 16) return null;
            boxSize = readInt64(data, pos + 8);
            if (boxSize < 16L) return null;
            headerSize = 16;
        } else if (rawSize >= 8L) {
            boxSize = rawSize;
        } else {
            return null;
        }
        if (boxSize > limit - pos) return null;
        if (type == BOX_UUID) {
            if (boxSize < headerSize + 16L) return null;
            headerSize += 16;
        }
        return new BoxHeader(type, pos + headerSize, pos + (int) boxSize);
    }

    private static void readFullyPositional(
            FileChannel channel, long position, ByteBuffer dst, int count) throws IOException {
        dst.clear();
        dst.limit(count);
        long pos = position;
        while (dst.hasRemaining()) {
            int read = channel.read(dst, pos);
            if (read < 0) {
                throw new EOFException("Unexpected EOF reading MP4 box at offset " + pos);
            }
            pos += read;
        }
        dst.flip();
    }

    private static int readUint16(byte[] data, int off) {
        return ((data[off] & 0xFF) << 8) | (data[off + 1] & 0xFF);
    }

    private static int readInt32(byte[] data, int off) {
        return ((data[off] & 0xFF) << 24)
                | ((data[off + 1] & 0xFF) << 16)
                | ((data[off + 2] & 0xFF) << 8)
                | (data[off + 3] & 0xFF);
    }

    private static long readUint32(byte[] data, int off) {
        return Integer.toUnsignedLong(readInt32(data, off));
    }

    private static long readInt64(byte[] data, int off) {
        return (((long) readInt32(data, off)) << 32) | readUint32(data, off + 4);
    }

    private static int fourCc(char a, char b, char c, char d) {
        return ((a & 0xFF) << 24) | ((b & 0xFF) << 16) | ((c & 0xFF) << 8) | (d & 0xFF);
    }

    private static String fourCcToString(int fourCc) {
        return new String(new char[]{
                (char) ((fourCc >>> 24) & 0xFF),
                (char) ((fourCc >>> 16) & 0xFF),
                (char) ((fourCc >>> 8) & 0xFF),
                (char) (fourCc & 0xFF)
        });
    }

    private record BoxHeader(int type, int payloadStart, int boxEnd) {}

    private static final class RawTrack {
        boolean seenTkhd;
        boolean seenMdhd;
        boolean seenStsd;
        boolean seenElst;
        boolean malformed;
        boolean encrypted;
        boolean unsupportedCodec;
        boolean elstUnsupported;

        int handlerType;
        int timescale;
        long mdhdDurationTicks;
        long elstInitialEmptyEditMovieTicks;
        long elstShiftStartTicks;

        String codecFourCc;
        String mimeType;
        int naluLengthSize;

        byte[] moovData;
        int sttsStart = -1, sttsEnd = -1;
        int cttsStart = -1, cttsEnd = -1;
        int stscStart = -1, stscEnd = -1;
        int stszStart = -1, stszEnd = -1;
        boolean stszIsCompact;
        int stcoStart = -1, stcoEnd = -1;
        boolean stcoIs64;
        int stssStart = -1, stssEnd = -1;
    }
}
