package com.volleycut.nativeanalysis;

import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import androidx.annotation.Keep;
import com.volleycut.video.NativeYuvArea;
import com.volleycut.video.YuvColorConversion;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/** Pixel contract for the CPU player detector. All supplied buffers remain caller-owned. */
@Keep
final class PlayerPixels {
    static final int CROP_BYTES = 224 * 96 * 3;

    private PlayerPixels() {}

    /** Dimensions describe the decoded crop before applying clockwise display rotation. */
    static boolean supports(int width, int height, int rotation) {
        if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) return false;
        boolean transpose = rotation == 90 || rotation == 270;
        int w = transpose ? height : width;
        int h = transpose ? width : height;
        return w >= 224 && h >= 126 && w * 9L == h * 16L;
    }

    /** Retain rows 30..125 of a 224 × 126 BGR resize without materializing the full frame. */
    static void tiny(Image image, YuvColorConversion.Profile color, int rotation, byte[] output) {
        Rect crop = image.getCropRect();
        if (image.getFormat() != ImageFormat.YUV_420_888 ||
                !supports(crop.width(), crop.height(), rotation)) {
            throw new IllegalArgumentException("Expected a landscape 16:9 YUV420 display frame");
        }
        if (!NativeYuvArea.AVAILABLE) throw new IllegalStateException("Native image module missing");
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer y = planes[0].getBuffer(), u = planes[1].getBuffer(), v = planes[2].getBuffer();
        crop(y, planes[0].getRowStride(), planes[0].getPixelStride(), y.position(), y.limit(),
                u, planes[1].getRowStride(), planes[1].getPixelStride(), u.position(), u.limit(),
                v, planes[2].getRowStride(), planes[2].getPixelStride(), v.position(), v.limit(),
                crop.left, crop.top, crop.width(), crop.height(), rotation,
                color.conversion().nativeTables(), output);
    }

    /** FP32 NCHW planes of normalized BGR followed by absolute BGR differences.
     * Pass the current crop as its own reference for the first sample. */
    static void tinyInput(byte[] image, byte[] previous, FloatBuffer output) {
        if (!output.isDirect() || output.isReadOnly() || output.order() != ByteOrder.nativeOrder()
                || output.position() != 0 || output.limit() != 2 * CROP_BYTES) {
            throw new IllegalArgumentException("Expected a direct native-endian 6 × 96 × 224 float tensor");
        }
        if (!NativeYuvArea.AVAILABLE) throw new IllegalStateException("Native image module missing");
        pack(image, previous, output);
    }

    static native void crop(
            ByteBuffer y, int yRow, int yPixel, int yPos, int yLimit,
            ByteBuffer u, int uRow, int uPixel, int uPos, int uLimit,
            ByteBuffer v, int vRow, int vPixel, int vPos, int vLimit,
            int left, int top, int width, int height, int rotation,
            int[] tables, byte[] output);

    private static native void pack(byte[] image, byte[] previous, FloatBuffer output);
}
