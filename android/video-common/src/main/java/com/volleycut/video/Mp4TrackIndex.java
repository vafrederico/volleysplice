package com.volleycut.video;

import java.io.EOFException;
import java.io.IOException;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Fast, in-process ISO BMFF (MP4/MOV) sample-table indexer matching Android
 * {@link android.media.MediaExtractor} timestamps, sync flags, and sample offsets without Binder
 * IPC overhead.
 *
 * <p>Unsupported or malformed containers (fragmented MP4 with {@code mvex}/{@code moof}, encrypted
 * tracks with {@code encv}/{@code enca}/{@code sinf}, compact {@code stz2}, complex multi-segment
 * {@code elst} edits, missing/corrupt sample tables, or zero-sample tracks) fail closed by
 * returning {@code null} so callers fall back to {@link android.media.MediaExtractor}.
 */
public final class Mp4TrackIndex {
    private static final int MAX_MOOV_BYTES = 64 * 1024 * 1024;
    private static final int MAX_SAMPLE_COUNT = 20_000_000;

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

    private static final int STBL_STTS = 0;
    private static final int STBL_CTTS = 1;
    private static final int STBL_STSC = 2;
    private static final int STBL_STSZ = 3;
    private static final int STBL_STCO = 4;
    private static final int STBL_STSS = 5;
    private static final int STBL_COUNT = 6;

    private Mp4TrackIndex() {}

    /** Container-level index holding the primary requested video and/or audio tracks from {@code moov}. */
    public record ContainerIndex(TrackIndex videoTrack, TrackIndex audioTrack) {}

    /** Per-track sample table index with O(1) sample lookup and O(log K) sync-frame search. */
    public static final class TrackIndex {
        final int sampleCount;
        final long[] presentationUs;
        final long[] sortedPresentationUs;
        final long[] offsets;
        final int[] sizes;
        final boolean[] syncFlags; // null means every sample is a sync sample
        final int[] syncSampleIndices; // null when every audio sample is sync (absent stss)
        final int[] cleanClosedGopCutIndices;
        final int naluLengthSize;
        final String mimeType;
        private final boolean syncPtsMonotonic;

        TrackIndex(
                long[] presentationUs,
                long[] sortedPresentationUs,
                long[] offsets,
                int[] sizes,
                boolean[] syncFlags,
                int[] syncSampleIndices,
                int[] cleanClosedGopCutIndices,
                int naluLengthSize,
                String mimeType) {
            this.sampleCount = presentationUs.length;
            this.presentationUs = presentationUs;
            this.sortedPresentationUs = sortedPresentationUs;
            this.offsets = offsets;
            this.sizes = sizes;
            this.syncFlags = syncFlags;
            this.syncSampleIndices = syncSampleIndices;
            this.cleanClosedGopCutIndices = cleanClosedGopCutIndices;
            this.naluLengthSize = naluLengthSize;
            this.mimeType = mimeType;

            boolean monotonic = true;
            if (syncSampleIndices == null) {
                for (int i = 1; i < sampleCount; i++) {
                    if (presentationUs[i] < presentationUs[i - 1]) {
                        monotonic = false;
                        break;
                    }
                }
            } else {
                for (int i = 1; i < syncSampleIndices.length; i++) {
                    if (presentationUs[syncSampleIndices[i]] < presentationUs[syncSampleIndices[i - 1]]) {
                        monotonic = false;
                        break;
                    }
                }
            }
            this.syncPtsMonotonic = monotonic;
        }

        public int sampleCount() { return sampleCount; }
        public long[] presentationUs() { return presentationUs; }
        public long[] sortedPresentationUs() { return sortedPresentationUs; }
        public int[] syncSampleIndices() { return syncSampleIndices; }
        public int[] cleanClosedGopCutIndices() { return cleanClosedGopCutIndices; }
        public int naluLengthSize() { return naluLengthSize; }
        public String mimeType() { return mimeType; }

        /**
         * Returns the latest sync sample index whose presentation timestamp is {@code <= targetUs},
         * or {@code 0} if no sync sample meets that condition.
         */
        public int findPreviousSyncIndex(long targetUs) {
            if (syncSampleIndices == null) {
                if (sampleCount == 0) return 0;
                if (syncPtsMonotonic) {
                    if (presentationUs[0] > targetUs) return 0;
                    int lo = 0;
                    int hi = sampleCount - 1;
                    while (lo < hi) {
                        int mid = (lo + hi + 1) >>> 1;
                        if (presentationUs[mid] <= targetUs) lo = mid;
                        else hi = mid - 1;
                    }
                    return lo;
                }
                for (int i = sampleCount - 1; i >= 0; i--) {
                    if (presentationUs[i] <= targetUs) return i;
                }
                return 0;
            }
            if (syncSampleIndices.length == 0) return 0;
            if (syncPtsMonotonic) {
                if (presentationUs[syncSampleIndices[0]] > targetUs) return 0;
                int lo = 0;
                int hi = syncSampleIndices.length - 1;
                while (lo < hi) {
                    int mid = (lo + hi + 1) >>> 1;
                    if (presentationUs[syncSampleIndices[mid]] <= targetUs) lo = mid;
                    else hi = mid - 1;
                }
                return syncSampleIndices[lo];
            }
            for (int k = syncSampleIndices.length - 1; k >= 0; k--) {
                int idx = syncSampleIndices[k];
                if (presentationUs[idx] <= targetUs) return idx;
            }
            return 0;
        }
    }

    /** Parses both video and audio track indexes from {@code channel} within {@code [baseOffset, baseOffset + length)}. */
    public static ContainerIndex parse(FileChannel channel, long baseOffset, long length)
            throws IOException {
        return parse(channel, baseOffset, length, true, true);
    }

    /**
     * Parses requested ISO BMFF track indexes from {@code channel} within {@code [baseOffset,
     * baseOffset + length)}. Passing {@code length == -1L} reads through {@code channel.size()}.
     * Never mutates {@code channel.position()}.
     */
    public static ContainerIndex parse(
            FileChannel channel, long baseOffset, long length, boolean wantVideo, boolean wantAudio)
            throws IOException {
        if ((!wantVideo && !wantAudio) || channel == null || baseOffset < 0 || length == 0 || length < -1L) {
            return null;
        }
        long channelSize = channel.size();
        if (baseOffset >= channelSize) return null;
        long effectiveEnd;
        if (length == -1L) {
            effectiveEnd = channelSize;
        } else {
            if (length > channelSize - baseOffset) return null;
            effectiveEnd = baseOffset + length;
        }
        if (effectiveEnd - baseOffset < 8) return null;

        ByteBuffer headerBuf = ByteBuffer.allocate(16);
        long pos = baseOffset;
        long moovPayloadStart = -1L;
        long moovPayloadLen = -1L;

        while (pos < effectiveEnd) {
            if (effectiveEnd - pos < 8) return null;
            readFullyPositional(channel, pos, headerBuf, 8);
            long rawSize = Integer.toUnsignedLong(headerBuf.getInt(0));
            int type = headerBuf.getInt(4);
            long headerSize = 8L;
            long boxSize;
            if (rawSize == 0L) {
                boxSize = effectiveEnd - pos;
            } else if (rawSize == 1L) {
                if (effectiveEnd - pos < 16) return null;
                readFullyPositional(channel, pos + 8, headerBuf, 8);
                boxSize = headerBuf.getLong(0);
                if (boxSize < 16L) return null;
                headerSize = 16L;
            } else if (rawSize >= 8L) {
                boxSize = rawSize;
            } else {
                return null;
            }
            if (boxSize > effectiveEnd - pos) return null;

            if (type == BOX_MOOF) {
                return null; // fragmented MP4
            } else if (type == BOX_MOOV) {
                if (moovPayloadStart >= 0L) return null;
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
        return parseMoov(moov, baseOffset, effectiveEnd, wantVideo, wantAudio);
    }

    private static ContainerIndex parseMoov(
            byte[] moov, long baseOffset, long effectiveEnd, boolean wantVideo, boolean wantAudio) {
        long movieTimescale = -1L;
        boolean seenMvhd = false;
        List<RawTrack> tracks = new ArrayList<>();

        int pos = 0;
        int end = moov.length;
        while (pos < end) {
            BoxHeader box = readMemBox(moov, pos, end);
            if (box == null) return null;
            if (box.type == BOX_MVEX) {
                return null; // fragmented MP4
            } else if (box.type == BOX_MVHD) {
                if (seenMvhd) return null;
                seenMvhd = true;
                movieTimescale = parseMvhdTimescale(moov, box.payloadStart, box.boxEnd);
                if (movieTimescale <= 0L) return null;
            } else if (box.type == BOX_TRAK) {
                RawTrack raw = parseTrak(moov, box.payloadStart, box.boxEnd);
                if (raw == null || raw.encrypted) return null;
                tracks.add(raw);
            }
            pos = box.boxEnd;
        }

        if (!seenMvhd || movieTimescale <= 0L) return null;

        TrackIndex videoTrack = null;
        TrackIndex audioTrack = null;
        boolean seenVideo = false;
        boolean seenAudio = false;

        for (RawTrack raw : tracks) {
            if (raw.handlerType == HANDLER_VIDE) {
                if (!wantVideo || seenVideo) continue;
                seenVideo = true;
                if (raw.unsupportedCodec) continue;
                TrackIndex built = buildTrackIndex(moov, raw, movieTimescale, baseOffset, effectiveEnd);
                if (built == null) return null;
                videoTrack = built;
            } else if (raw.handlerType == HANDLER_SOUN) {
                if (!wantAudio || seenAudio) continue;
                seenAudio = true;
                if (raw.unsupportedCodec) continue;
                TrackIndex built = buildTrackIndex(moov, raw, movieTimescale, baseOffset, effectiveEnd);
                if (built == null) return null;
                audioTrack = built;
            }
        }

        if (videoTrack == null && audioTrack == null) return null;
        return new ContainerIndex(videoTrack, audioTrack);
    }

    private static long parseMvhdTimescale(byte[] data, int start, int end) {
        int len = end - start;
        if (len < 4) return -1L;
        int version = data[start] & 0xFF;
        long timescale;
        if (version == 0) {
            if (len < 96) return -1L;
            timescale = readUint32(data, start + 12);
        } else if (version == 1) {
            if (len < 108) return -1L;
            timescale = readUint32(data, start + 20);
        } else {
            return -1L;
        }
        return timescale > 0L ? timescale : -1L;
    }

    private static RawTrack parseTrak(byte[] data, int start, int end) {
        RawTrack track = new RawTrack();
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) return null;
            if (box.type == BOX_TKHD) {
                int len = box.boxEnd - box.payloadStart;
                int version = len >= 4 ? (data[box.payloadStart] & 0xFF) : -1;
                if ((version == 0 && len >= 84) || (version == 1 && len >= 96)) {
                    track.seenTkhd = true;
                } else {
                    track.malformed = true;
                }
            } else if (box.type == BOX_EDTS) {
                parseEdts(data, box.payloadStart, box.boxEnd, track);
            } else if (box.type == BOX_MDIA) {
                parseMdia(data, box.payloadStart, box.boxEnd, track);
            }
            if (track.encrypted) return track;
            pos = box.boxEnd;
        }
        return track;
    }

    private static void parseEdts(byte[] data, int start, int end, RawTrack track) {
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
        if (len < 8) { track.malformed = true; return; }
        int version = data[start] & 0xFF;
        if (version != 0 && version != 1) { track.elstUnsupported = true; return; }
        long entryCountLong = readUint32(data, start + 4);
        int entrySize = version == 0 ? 12 : 20;
        if (entryCountLong > 2L) { track.elstUnsupported = true; return; }
        int entryCount = (int) entryCountLong;
        if (len - 8 < entryCount * entrySize) { track.malformed = true; return; }

        int p = start + 8;
        boolean emptyEditPresent = false;
        for (int i = 0; i < entryCount; i++, p += entrySize) {
            long segmentDuration = version == 0 ? readUint32(data, p) : readInt64(data, p);
            long mediaTime = version == 0 ? readInt32(data, p + 4) : readInt64(data, p + 8);
            int mediaRate = readInt32(data, p + (version == 0 ? 8 : 16));
            if (segmentDuration < 0L) { track.elstUnsupported = true; return; }

            if (i == 0 && mediaTime == -1L) {
                if (entryCount == 1 || (mediaRate != FIXED_POINT_ONE && mediaRate != 0)) {
                    track.elstUnsupported = true;
                    return;
                }
                emptyEditPresent = true;
                track.elstInitialEmptyEditMovieTicks = segmentDuration;
            } else if (mediaTime >= 0L && mediaRate == FIXED_POINT_ONE
                    && ((i == 0 && entryCount == 1) || (i == 1 && emptyEditPresent))) {
                track.elstShiftStartTicks = mediaTime;
            } else {
                track.elstUnsupported = true;
                return;
            }
        }
    }

    private static void parseMdia(byte[] data, int start, int end, RawTrack track) {
        int minfStart = -1;
        int minfEnd = -1;
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) { track.malformed = true; return; }
            if (box.type == BOX_MDHD) {
                if (!parseMdhd(data, box.payloadStart, box.boxEnd, track)) track.malformed = true;
            } else if (box.type == BOX_HDLR) {
                if (box.boxEnd - box.payloadStart < 24) track.malformed = true;
                else track.handlerType = readInt32(data, box.payloadStart + 8);
            } else if (box.type == BOX_MINF) {
                minfStart = box.payloadStart;
                minfEnd = box.boxEnd;
            }
            pos = box.boxEnd;
        }
        if ((track.handlerType == HANDLER_VIDE || track.handlerType == HANDLER_SOUN) && minfStart >= 0) {
            parseMinf(data, minfStart, minfEnd, track);
        }
    }

    private static boolean parseMdhd(byte[] data, int start, int end, RawTrack track) {
        int len = end - start;
        if (len < 4) return false;
        int version = data[start] & 0xFF;
        long timescale;
        if (version == 0) {
            if (len < 24) return false;
            timescale = readUint32(data, start + 12);
        } else if (version == 1) {
            if (len < 36) return false;
            timescale = readUint32(data, start + 20);
        } else {
            return false;
        }
        if (timescale <= 0L || timescale > Integer.MAX_VALUE) return false;
        track.seenMdhd = true;
        track.timescale = (int) timescale;
        return true;
    }

    private static void parseMinf(byte[] data, int start, int end, RawTrack track) {
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) { track.malformed = true; return; }
            if (box.type == BOX_STBL) {
                parseStbl(data, box.payloadStart, box.boxEnd, track);
                if (track.encrypted) return;
            }
            pos = box.boxEnd;
        }
    }

    private static void parseStbl(byte[] data, int start, int end, RawTrack track) {
        int pos = start;
        while (pos < end) {
            BoxHeader box = readMemBox(data, pos, end);
            if (box == null) { track.malformed = true; return; }
            int type = box.type;
            if (type == BOX_SINF || type == BOX_SAIZ || type == BOX_SAIO || type == BOX_SENC) {
                track.encrypted = true;
                return;
            } else if (type == BOX_STSD) {
                parseStsd(data, box.payloadStart, box.boxEnd, track);
                if (track.encrypted) return;
            } else if (type == BOX_STZ2) {
                track.malformed = true; // compact stz2 falls back to MediaExtractor
            } else if (type == BOX_STTS) {
                track.recordStbl(STBL_STTS, box);
            } else if (type == BOX_CTTS) {
                track.recordStbl(STBL_CTTS, box);
            } else if (type == BOX_STSC) {
                track.recordStbl(STBL_STSC, box);
            } else if (type == BOX_STSZ) {
                track.recordStbl(STBL_STSZ, box);
            } else if (type == BOX_STCO || type == BOX_CO64) {
                track.stcoIs64 = (type == BOX_CO64);
                track.recordStbl(STBL_STCO, box);
            } else if (type == BOX_STSS) {
                track.recordStbl(STBL_STSS, box);
            }
            pos = box.boxEnd;
        }
    }

    private static void parseStsd(byte[] data, int start, int end, RawTrack track) {
        if (end - start < 8 || readUint32(data, start + 4) != 1L) {
            track.malformed = true;
            return;
        }
        BoxHeader entry = readMemBox(data, start + 8, end);
        if (entry == null) { track.malformed = true; return; }
        int codec = entry.type;
        if (codec == CODEC_ENCV || codec == CODEC_ENCA || codec == CODEC_DRMI) {
            track.encrypted = true;
            return;
        }

        if (track.handlerType == HANDLER_VIDE) {
            boolean isAvc = (codec == CODEC_AVC1 || codec == CODEC_AVC3);
            boolean isHevcOrDv = (codec == CODEC_HVC1 || codec == CODEC_HEV1
                    || codec == CODEC_DVH1 || codec == CODEC_DVHE);
            if (!isAvc && !isHevcOrDv) {
                track.unsupportedCodec = true;
                return;
            }
            if (entry.boxEnd - entry.payloadStart < 78) {
                track.malformed = true;
                return;
            }
            int avcNaluLen = 0;
            int hevcNaluLen = 0;
            int childPos = entry.payloadStart + 78;
            while (childPos < entry.boxEnd) {
                BoxHeader child = readMemBox(data, childPos, entry.boxEnd);
                if (child == null) { track.malformed = true; return; }
                if (child.type == BOX_SINF) {
                    track.encrypted = true;
                    return;
                } else if (child.type == BOX_AVCC) {
                    if (child.boxEnd - child.payloadStart < 5) { track.malformed = true; return; }
                    avcNaluLen = (data[child.payloadStart + 4] & 0x03) + 1;
                } else if (child.type == BOX_HVCC) {
                    if (child.boxEnd - child.payloadStart < 23) { track.malformed = true; return; }
                    hevcNaluLen = (data[child.payloadStart + 21] & 0x03) + 1;
                }
                childPos = child.boxEnd;
            }
            // Dolby Vision (dvh1/dvhe) requires HEVC base (hvcC); fail closed if only avcC is present.
            int resolvedNaluLen = isAvc ? avcNaluLen : hevcNaluLen;
            if (resolvedNaluLen == 0) {
                track.malformed = true;
                return;
            }
            track.mimeType = mimeForCodec(codec);
            track.naluLengthSize = resolvedNaluLen;
            track.seenStsd = true;
        } else if (track.handlerType == HANDLER_SOUN) {
            if (codec != CODEC_MP4A) {
                track.unsupportedCodec = true;
                return;
            }
            int payloadLen = entry.boxEnd - entry.payloadStart;
            if (payloadLen < 28) { track.malformed = true; return; }
            int audioVersion = readUint16(data, entry.payloadStart + 8);
            int headerBytes = audioVersion == 0 ? 28 : audioVersion == 1 ? 44 : audioVersion == 2 ? 64 : -1;
            if (headerBytes < 0 || payloadLen < headerBytes) { track.malformed = true; return; }
            int childPos = entry.payloadStart + headerBytes;
            while (childPos < entry.boxEnd) {
                BoxHeader child = readMemBox(data, childPos, entry.boxEnd);
                if (child == null) { track.malformed = true; return; }
                if (child.type == BOX_SINF) { track.encrypted = true; return; }
                childPos = child.boxEnd;
            }
            track.mimeType = "audio/mp4a-latm";
            track.naluLengthSize = 0;
            track.seenStsd = true;
        }
    }

    private static String mimeForCodec(int codec) {
        if (codec == CODEC_AVC1 || codec == CODEC_AVC3) return "video/avc";
        if (codec == CODEC_HVC1 || codec == CODEC_HEV1) return "video/hevc";
        if (codec == CODEC_DVH1 || codec == CODEC_DVHE) return "video/dolby-vision";
        return null;
    }

    private static TrackIndex buildTrackIndex(
            byte[] data, RawTrack raw, long movieTimescale, long baseOffset, long effectiveEnd) {
        if (raw.malformed || raw.encrypted || raw.elstUnsupported
                || !raw.seenTkhd || !raw.seenMdhd || !raw.seenStsd
                || raw.boxStart[STBL_STTS] < 0 || raw.boxStart[STBL_STSC] < 0
                || raw.boxStart[STBL_STSZ] < 0 || raw.boxStart[STBL_STCO] < 0) {
            return null;
        }

        int[] sizes = parseStsz(data, raw.boxStart[STBL_STSZ], raw.boxEnd[STBL_STSZ]);
        if (sizes == null || sizes.length == 0) return null;
        int sampleCount = sizes.length;

        long[] chunkOffsets = parseChunkOffsets(
                data, raw.boxStart[STBL_STCO], raw.boxEnd[STBL_STCO], raw.stcoIs64);
        if (chunkOffsets == null || chunkOffsets.length == 0) return null;

        long[] offsets = buildSampleOffsets(
                data, raw.boxStart[STBL_STSC], raw.boxEnd[STBL_STSC],
                chunkOffsets, sizes, baseOffset, effectiveEnd);
        if (offsets == null) return null;

        long[] dts = new long[sampleCount];
        if (!parseStts(data, raw.boxStart[STBL_STTS], raw.boxEnd[STBL_STTS], dts)) return null;

        long[] rawCts = raw.boxStart[STBL_CTTS] >= 0
                ? applyCtts(data, raw.boxStart[STBL_CTTS], raw.boxEnd[STBL_CTTS], dts)
                : dts;
        if (rawCts == null) return null;

        long elstInitialEmptyEditTicks = 0L;
        if (raw.elstInitialEmptyEditMovieTicks > 0L) {
            elstInitialEmptyEditTicks = rescaleRoundHalfUp(
                    raw.elstInitialEmptyEditMovieTicks, raw.timescale, movieTimescale);
            if (elstInitialEmptyEditTicks < 0L) return null;
        }
        long elstShiftStartTicks = raw.elstShiftStartTicks;
        long[] presentationUs = new long[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            long cts = rawCts[i];
            if (elstInitialEmptyEditTicks > 0L) {
                if (cts > Long.MAX_VALUE - elstInitialEmptyEditTicks) return null;
                cts += elstInitialEmptyEditTicks;
            }
            if (elstShiftStartTicks > 0L) {
                cts -= elstShiftStartTicks; // intentionally allows negative priming PTS
            }
            presentationUs[i] = ticksToUsSigned(cts, raw.timescale);
        }

        boolean isVideo = raw.handlerType == HANDLER_VIDE;
        long[] sortedPresentationUs = null;
        if (isVideo) {
            sortedPresentationUs = presentationUs.clone();
            Arrays.sort(sortedPresentationUs);
        }

        boolean[] syncFlags;
        int[] syncSampleIndices;
        if (raw.boxStart[STBL_STSS] < 0) {
            // Absent stss means every sample is sync (ISO/IEC 14496-12 §8.6.2).
            syncFlags = null;
            if (isVideo) {
                syncSampleIndices = new int[sampleCount];
                for (int i = 0; i < sampleCount; i++) syncSampleIndices[i] = i;
            } else {
                syncSampleIndices = null;
            }
        } else {
            syncFlags = new boolean[sampleCount];
            syncSampleIndices = parseStss(
                    data, raw.boxStart[STBL_STSS], raw.boxEnd[STBL_STSS], sampleCount, syncFlags);
            if (syncSampleIndices == null) return null;
        }

        int[] cleanClosedGopCutIndices = isVideo
                ? computeCleanClosedGopCutIndices(presentationUs, syncSampleIndices)
                : new int[0];

        return new TrackIndex(
                presentationUs,
                sortedPresentationUs,
                offsets,
                sizes,
                syncFlags,
                syncSampleIndices,
                cleanClosedGopCutIndices,
                raw.naluLengthSize,
                raw.mimeType);
    }

    private static int[] parseStsz(byte[] data, int start, int end) {
        int len = end - start;
        if (len < 12 || readInt32(data, start) != 0) return null;
        long sampleCountLong = readUint32(data, start + 8);
        if (sampleCountLong <= 0L || sampleCountLong > MAX_SAMPLE_COUNT) return null;
        int sampleCount = (int) sampleCountLong;
        int[] sizes = new int[sampleCount];
        long constantSize = readUint32(data, start + 4);
        if (constantSize > Integer.MAX_VALUE) return null;
        if (constantSize > 0L) {
            Arrays.fill(sizes, (int) constantSize);
            return sizes;
        }
        if ((long) (len - 12) < (long) sampleCount * 4L) return null;
        int p = start + 12;
        for (int i = 0; i < sampleCount; i++, p += 4) {
            long sz = readUint32(data, p);
            if (sz > Integer.MAX_VALUE) return null;
            sizes[i] = (int) sz;
        }
        return sizes;
    }

    private static long[] parseChunkOffsets(byte[] data, int start, int end, boolean is64) {
        int len = end - start;
        if (len < 8 || readInt32(data, start) != 0) return null;
        long countLong = readUint32(data, start + 4);
        if (countLong <= 0L || countLong > MAX_SAMPLE_COUNT) return null;
        int count = (int) countLong;
        int entryBytes = is64 ? 8 : 4;
        if ((long) (len - 8) < (long) count * entryBytes) return null;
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
            byte[] data, int start, int end, long[] chunkOffsets, int[] sizes,
            long baseOffset, long effectiveEnd) {
        int len = end - start;
        if (len < 8 || readInt32(data, start) != 0) return null;
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong <= 0L || entryCountLong > MAX_SAMPLE_COUNT) return null;
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) < (long) entryCount * 12L) return null;

        int[] firstChunk = new int[entryCount];
        int[] samplesPerChunk = new int[entryCount];
        int p = start + 8;
        for (int e = 0; e < entryCount; e++, p += 12) {
            long fc = readUint32(data, p);
            long spc = readUint32(data, p + 4);
            long sdi = readUint32(data, p + 8);
            if (fc <= 0L || fc > chunkOffsets.length || spc <= 0L || spc > MAX_SAMPLE_COUNT
                    || sdi != 1L || (e == 0 && fc != 1L) || (e > 0 && fc <= firstChunk[e - 1])) {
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
                if (relOffset < 0L || relOffset > maxRelativeOffset) return null;
                long pos = baseOffset + relOffset;
                for (int k = 0; k < spc && sampleIdx < sampleCount; k++) {
                    int sz = sizes[sampleIdx];
                    if (sz < 0 || pos > effectiveEnd - sz) return null;
                    offsets[sampleIdx++] = pos;
                    pos += sz;
                }
            }
        }
        return sampleIdx == sampleCount ? offsets : null;
    }

    private static boolean parseStts(byte[] data, int start, int end, long[] outDts) {
        int len = end - start;
        if (len < 8 || readInt32(data, start) != 0) return false;
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong <= 0L || entryCountLong > MAX_SAMPLE_COUNT) return false;
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) < (long) entryCount * 8L) return false;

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
                if (currentDts > Long.MAX_VALUE - delta) return false;
                currentDts += delta;
            }
        }
        return sampleIdx == sampleCount;
    }

    private static long[] applyCtts(byte[] data, int start, int end, long[] dts) {
        int len = end - start;
        if (len < 8) return null;
        int verFlags = readInt32(data, start);
        int version = verFlags >>> 24;
        if ((version != 0 && version != 1) || (verFlags & 0x00FFFFFF) != 0) return null;
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong > MAX_SAMPLE_COUNT) return null;
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) != (long) entryCount * 8L) return null;

        int sampleCount = dts.length;
        long[] rawCts = new long[sampleCount];
        int sampleIdx = 0;
        int p = start + 8;
        for (int e = 0; e < entryCount && sampleIdx < sampleCount; e++, p += 8) {
            long count = readUint32(data, p);
            int rawOffset = readInt32(data, p + 4);
            long offset = (version == 0) ? Integer.toUnsignedLong(rawOffset) : (long) rawOffset;
            long take = Math.min(count, (long) (sampleCount - sampleIdx));
            for (long k = 0; k < take; k++) {
                long d = dts[sampleIdx];
                if (offset > 0L && d > Long.MAX_VALUE - offset) return null;
                long c = d + offset;
                if (c < 0L) return null;
                rawCts[sampleIdx++] = c;
            }
        }
        while (sampleIdx < sampleCount) {
            rawCts[sampleIdx] = dts[sampleIdx];
            sampleIdx++;
        }
        return rawCts;
    }

    private static int[] parseStss(
            byte[] data, int start, int end, int sampleCount, boolean[] syncFlags) {
        int len = end - start;
        if (len < 8 || readInt32(data, start) != 0) return null;
        long entryCountLong = readUint32(data, start + 4);
        if (entryCountLong > MAX_SAMPLE_COUNT) return null;
        int entryCount = (int) entryCountLong;
        if ((long) (len - 8) < (long) entryCount * 4L) return null;
        int[] indices = new int[entryCount];
        boolean strictlyIncreasing = true;
        int p = start + 8;
        for (int i = 0; i < entryCount; i++, p += 4) {
            long sampleNum = readUint32(data, p);
            if (sampleNum <= 0L || sampleNum > sampleCount) return null;
            int idx = (int) (sampleNum - 1L);
            indices[i] = idx;
            syncFlags[idx] = true;
            if (i > 0 && idx <= indices[i - 1]) strictlyIncreasing = false;
        }
        if (strictlyIncreasing) return indices;
        Arrays.sort(indices);
        int unique = 0;
        for (int i = 0; i < indices.length; i++) {
            if (i == 0 || indices[i] != indices[i - 1]) indices[unique++] = indices[i];
        }
        return unique == indices.length ? indices : Arrays.copyOf(indices, unique);
    }

    static int[] computeCleanClosedGopCutIndices(long[] presentationUs, int[] syncSampleIndices) {
        int n = presentationUs.length;
        if (n == 0 || syncSampleIndices.length == 0) return new int[0];
        long[] suffixMin = new long[n];
        long minSoFar = Long.MAX_VALUE;
        for (int i = n - 1; i >= 0; i--) {
            if (presentationUs[i] < minSoFar) minSoFar = presentationUs[i];
            suffixMin[i] = minSoFar;
        }

        int[] tmp = new int[syncSampleIndices.length];
        int count = 0;
        long prefixMax = Long.MIN_VALUE;
        int syncPtr = 0;
        for (int i = 0; i < n && syncPtr < syncSampleIndices.length; i++) {
            if (i == syncSampleIndices[syncPtr]) {
                long pts = presentationUs[i];
                if ((i == 0 || prefixMax < pts) && suffixMin[i] >= pts) {
                    tmp[count++] = i;
                }
                syncPtr++;
            }
            if (presentationUs[i] > prefixMax) prefixMax = presentationUs[i];
        }
        return count == tmp.length ? tmp : Arrays.copyOf(tmp, count);
    }

    static long ticksToUsSigned(long ticks, int timescale) {
        long ts = timescale;
        return (ticks / ts) * 1_000_000L + ((ticks % ts) * 1_000_000L) / ts;
    }

    private static long rescaleRoundHalfUp(long value, long num, long den) {
        if (value == 0L) return 0L;
        BigInteger scaled = BigInteger.valueOf(value)
                .multiply(BigInteger.valueOf(num))
                .add(BigInteger.valueOf(den >>> 1))
                .divide(BigInteger.valueOf(den));
        return scaled.bitLength() >= 63 ? -1L : scaled.longValue();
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
        return new BoxHeader(type, pos + headerSize, pos + (int) boxSize);
    }

    private static void readFullyPositional(
            FileChannel channel, long position, ByteBuffer dst, int count) throws IOException {
        dst.clear();
        dst.limit(count);
        long pos = position;
        while (dst.hasRemaining()) {
            int read = channel.read(dst, pos);
            if (read < 0) throw new EOFException("Unexpected EOF reading MP4 box at offset " + pos);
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
        long elstInitialEmptyEditMovieTicks;
        long elstShiftStartTicks;

        String mimeType;
        int naluLengthSize;
        boolean stcoIs64;
        final int[] boxStart = {-1, -1, -1, -1, -1, -1};
        final int[] boxEnd = {-1, -1, -1, -1, -1, -1};

        void recordStbl(int slot, BoxHeader box) {
            if (boxStart[slot] >= 0) {
                malformed = true;
            } else {
                boxStart[slot] = box.payloadStart;
                boxEnd[slot] = box.boxEnd;
            }
        }
    }
}
