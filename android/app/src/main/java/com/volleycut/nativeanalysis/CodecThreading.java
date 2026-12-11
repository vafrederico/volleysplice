package com.volleycut.nativeanalysis;

import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.os.HandlerThread;

/** Shared MediaCodec threading, capability, and input-flag helpers across decoders. */
final class CodecThreading {
    private CodecThreading() {}

    /** Joins a codec callback HandlerThread without letting executor cancellation skip the join. */
    static void joinHandlerThread(HandlerThread thread) {
        joinThread(thread, 5_000);
    }

    static void joinThread(Thread thread) {
        joinThread(thread, 0);
    }

    private static void joinThread(Thread thread, long pollMs) {
        boolean interrupted = false;
        try {
            while (thread.isAlive()) {
                try {
                    if (pollMs > 0) thread.join(pollMs);
                    else thread.join();
                } catch (InterruptedException ignored) {
                    interrupted = true;
                }
            }
        } finally {
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    /** MediaExtractor sample flags are not the same bit field as MediaCodec buffer flags. */
    static int codecInputFlags(int extractorFlags) {
        return (extractorFlags & MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME) != 0
                ? MediaCodec.BUFFER_FLAG_PARTIAL_FRAME
                : 0;
    }

    static int maxSupportedInstances(MediaCodec codec, String mime) {
        try {
            MediaCodecInfo.CodecCapabilities caps = codec.getCodecInfo().getCapabilitiesForType(mime);
            return Math.max(1, caps.getMaxSupportedInstances());
        } catch (RuntimeException ignored) {
            return 1;
        }
    }
}
