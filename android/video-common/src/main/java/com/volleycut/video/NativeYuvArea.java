package com.volleycut.video;

import java.nio.ByteBuffer;

/** Stateless JNI bridge; direct Image planes and native Mats remain owned by the caller. */
public final class NativeYuvArea {
    public static final boolean AVAILABLE = load();

    private static boolean load() {
        try {
            System.loadLibrary("volleycut_yuv");
            return true;
        } catch (UnsatisfiedLinkError unavailable) {
            // Desktop JVM tests and unsupported runtimes retain the same Java math.
            return false;
        }
    }

    static native void resample(ByteBuffer y, int yRow, int yPixel, int yLimit,
            ByteBuffer u, int uRow, int uPixel, int uLimit,
            ByteBuffer v, int vRow, int vPixel, int vLimit,
            int[] geometry, int[] colorTables, byte[] output);

    public static native void neuralPrepare(
            ByteBuffer y, int yRow, int yPixel, int yPos, int yLimit,
            ByteBuffer u, int uRow, int uPixel, int uPos, int uLimit,
            ByteBuffer v, int vRow, int vPixel, int vPos, int vLimit,
            int[] geometry, int[] colorTables, float[] output);

    public static native void neuralQuality(
            float[] chw, int size, int left, int top, int w, int h, float[] outQuality);

    public static native void yuvPointToGray(
            ByteBuffer y, int yRow, int yPixel, int yLimit,
            ByteBuffer u, int uRow, int uPixel, int uLimit,
            ByteBuffer v, int vRow, int vPixel, int vLimit,
            int[] yOffsets, int[] uOffsets, int[] vOffsets,
            int[] colorTables, byte[] outGray);

    public static native void yuvPointToBgr(
            ByteBuffer y, int yRow, int yPixel, int yLimit,
            ByteBuffer u, int uRow, int uPixel, int uLimit,
            ByteBuffer v, int vRow, int vPixel, int vLimit,
            int[] yOffsets, int[] uOffsets, int[] vOffsets,
            int[] colorTables, byte[] outBgr);

    public static native void reduceVisualFeatures(
            int width, int height,
            long rgbaAddr, long grayAddr, long prevGrayAddr,
            long edgesAddr, long laplacianAddr,
            long gradXAddr, long gradYAddr, long flowAddr,
            double shiftX, double shiftY, double shiftResponse,
            float[] outFeatures, long[] outTimingsNs);

    private NativeYuvArea() {}
}
