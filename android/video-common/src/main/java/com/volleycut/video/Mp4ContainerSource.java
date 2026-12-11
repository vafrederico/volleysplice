package com.volleycut.video;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.net.Uri;

import java.io.Closeable;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;

/**
 * Shared fail-closed opener for in-process MP4/MOV container access across video and audio
 * decoders. Handles {@code content://}, {@code file://}, and direct {@link File} inputs and owns
 * the underlying {@link FileChannel} / {@link AssetFileDescriptor} without double-closing.
 */
public final class Mp4ContainerSource implements Closeable {
    private final Mp4TrackIndex.TrackIndex track;
    private final FileChannel channel;
    private final FileInputStream stream;
    private final AssetFileDescriptor afd;

    private Mp4ContainerSource(
            Mp4TrackIndex.TrackIndex track,
            FileChannel channel,
            FileInputStream stream,
            AssetFileDescriptor afd) {
        this.track = track;
        this.channel = channel;
        this.stream = stream;
        this.afd = afd;
    }

    public Mp4TrackIndex.TrackIndex track() {
        return track;
    }

    public FileChannel channel() {
        return channel;
    }

    public static Mp4ContainerSource tryOpenVideo(Context context, Uri uri, String expectedMime) {
        return tryOpen(context, uri, null, true, expectedMime);
    }

    public static Mp4ContainerSource tryOpenVideo(
            Context context, Uri uri, File fallbackFile, String expectedMime) {
        return tryOpen(context, uri, fallbackFile, true, expectedMime);
    }

    public static Mp4ContainerSource tryOpenAudio(Context context, Uri uri, String expectedMime) {
        return tryOpen(context, uri, null, false, expectedMime);
    }

    public static boolean isCompatibleVideoTrack(
            Mp4TrackIndex.TrackIndex track, String expectedMime) {
        if (track == null || track.sampleCount() <= 0 || track.naluLengthSize() <= 0) {
            return false;
        }
        return expectedMime == null || track.mimeType() == null || track.mimeType().equals(expectedMime);
    }

    private static Mp4ContainerSource tryOpen(
            Context context, Uri uri, File fallbackFile, boolean video, String expectedMime) {
        FileChannel channel = null;
        FileInputStream stream = null;
        AssetFileDescriptor afd = null;
        try {
            long baseOffset;
            long length;
            if (uri != null && "file".equals(uri.getScheme()) && uri.getPath() != null) {
                File file = new File(uri.getPath());
                if (!file.isFile()) return null;
                channel = FileChannel.open(file.toPath(), StandardOpenOption.READ);
                baseOffset = 0L;
                length = channel.size();
            } else if (uri != null && context != null) {
                afd = context.getContentResolver().openAssetFileDescriptor(uri, "r");
                if (afd == null) return null;
                stream = new FileInputStream(afd.getFileDescriptor());
                channel = stream.getChannel();
                baseOffset = afd.getStartOffset();
                length = afd.getLength();
            } else if (fallbackFile != null && fallbackFile.isFile()) {
                channel = FileChannel.open(fallbackFile.toPath(), StandardOpenOption.READ);
                baseOffset = 0L;
                length = channel.size();
            } else {
                return null;
            }

            Mp4TrackIndex.ContainerIndex index =
                    Mp4TrackIndex.parse(channel, baseOffset, length, video, !video);
            if (index != null) {
                Mp4TrackIndex.TrackIndex track = video ? index.videoTrack() : index.audioTrack();
                boolean compatible = video
                        ? isCompatibleVideoTrack(track, expectedMime)
                        : (track != null && track.sampleCount() > 0
                                && (expectedMime == null || track.mimeType() == null
                                        || track.mimeType().equals(expectedMime)));
                if (compatible) {
                    return new Mp4ContainerSource(track, channel, stream, afd);
                }
            }
        } catch (IOException | RuntimeException ignored) {
            // Fall back seamlessly to MediaExtractor.
        }
        closeQuietly(stream != null ? stream : channel);
        closeQuietly(afd);
        return null;
    }

    @Override
    public void close() throws IOException {
        IOException first = null;
        Closeable primary = stream != null ? stream : channel;
        if (primary != null) {
            try {
                primary.close();
            } catch (IOException e) {
                first = e;
            }
        }
        if (afd != null) {
            try {
                afd.close();
            } catch (IOException e) {
                if (first == null) first = e;
            }
        }
        if (first != null) throw first;
    }

    private static void closeQuietly(Closeable closeable) {
        if (closeable != null) {
            try {
                closeable.close();
            } catch (IOException | RuntimeException ignored) {
            }
        }
    }
}
