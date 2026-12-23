package com.volleycut.nativeanalysis;

import static org.junit.Assert.*;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.volleycut.video.NativeYuvArea;
import com.volleycut.video.YuvColorConversion;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Random;
import org.junit.BeforeClass;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

@RunWith(AndroidJUnit4.class)
public final class PlayerPixelsInstrumentedTest {
    @BeforeClass public static void requireNativeAndOpenCv() {
        assertTrue(NativeYuvArea.AVAILABLE);
        assertTrue(OpenCVLoader.initLocal());
    }

    @Test public void directCropMatchesFullBgrResizeWithPaddedPlanes() {
        compare(960, 540, 0, 1, 0, 0);
        compare(720, 1280, 90, 2, 1, 3);
        compare(1920, 1080, 180, 2, 2, 1);
        compare(540, 960, 270, 1, 3, 2);
        compare(3840, 2160, 0, 2, 0, 0);
    }

    private static ByteBuffer plane(Random random, int size) {
        // The limit is the last addressed sample plus one, without trailing padding.
        byte[] bytes = new byte[size + 7];
        random.nextBytes(bytes);
        ByteBuffer buffer = ByteBuffer.allocateDirect(size + 17).put(bytes);
        buffer.flip().position(7);
        return buffer;
    }

    private static void compare(int width, int height, int rotation, int step, int left, int top) {
        int lastX = left + width - 1, lastY = top + height - 1;
        int yRow = width + left + 17, uRow = (lastX / 2 + 1) * step + 13, vRow = uRow + 4;
        Random random = new Random(151);
        ByteBuffer y = plane(random, yRow * lastY + lastX + 1);
        ByteBuffer u = plane(random, uRow * (lastY / 2) + lastX / 2 * step + 1);
        ByteBuffer v = plane(random, vRow * (lastY / 2) + lastX / 2 * step + 1);
        YuvColorConversion color = YuvColorConversion.of(
                YuvColorConversion.BT709, step == 1 ? YuvColorConversion.FULL : YuvColorConversion.LIMITED);
        byte[] actual = new byte[PlayerPixels.CROP_BYTES];
        PlayerPixels.crop(y, yRow, 1, y.position(), y.limit(),
                u, uRow, step, u.position(), u.limit(), v, vRow, step, v.position(), v.limit(),
                left, top, width, height, rotation, color.nativeTables(), actual);
        assertEquals(7, y.position());
        assertEquals(7, u.position());
        assertEquals(7, v.position());
        assertThrows(IllegalArgumentException.class, () -> PlayerPixels.crop(
                y, yRow, 1, y.position(), y.limit(), u, uRow, step, u.position(), u.limit(),
                v, vRow, step, v.position(), v.limit() - 1, left, top, width, height, rotation,
                color.nativeTables(), actual));

        Mat full = new Mat(height, width, CvType.CV_8UC3);
        Mat resized = new Mat();
        try {
            byte[] row = new byte[width * 3];
            for (int sy = top; sy <= lastY; ++sy) {
                int p = 0;
                for (int sx = left; sx <= lastX; ++sx) {
                    int rgb = color.rgb(
                            y.get(y.position() + sy * yRow + sx) & 255,
                            u.get(u.position() + sy / 2 * uRow + sx / 2 * step) & 255,
                            v.get(v.position() + sy / 2 * vRow + sx / 2 * step) & 255);
                    row[p++] = (byte) rgb;
                    row[p++] = (byte) (rgb >> 8);
                    row[p++] = (byte) (rgb >> 16);
                }
                full.put(sy - top, 0, row);
            }
            if (rotation != 0) {
                Core.rotate(full, full, rotation == 90 ? Core.ROTATE_90_CLOCKWISE
                        : rotation == 180 ? Core.ROTATE_180 : Core.ROTATE_90_COUNTERCLOCKWISE);
            }
            Imgproc.resize(full, resized, new Size(224, 126), 0, 0, Imgproc.INTER_LINEAR);
            byte[] expected = new byte[actual.length];
            assertEquals(expected.length, resized.get(30, 0, expected));
            assertArrayEquals(width + "x" + height + " rotation " + rotation, expected, actual);
        } finally {
            resized.release();
            full.release();
        }
    }

    @Test public void packPreservesBgrAndUsesAbsoluteMotionOrZeroForFirstFrame() {
        int size = PlayerPixels.CROP_BYTES;
        byte[] crop = new byte[size], previous = new byte[size];
        Random random = new Random(42);
        random.nextBytes(crop);
        random.nextBytes(previous);
        FloatBuffer tensor = ByteBuffer.allocateDirect(2 * size * Float.BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        for (byte[] reference : new byte[][]{previous, crop}) {
            PlayerPixels.tinyInput(crop, reference, tensor);
            assertEquals(0, tensor.position());
            for (int i = 0; i < size; ++i) {
                int index = i / 3 + i % 3 * (size / 3);
                int value = crop[i] & 255;
                assertEquals((value - 128) / 128f, tensor.get(index), 0f);
                assertEquals(Math.abs(value - (reference[i] & 255)) / 128f, tensor.get(size + index), 0f);
            }
        }
        assertThrows(IllegalArgumentException.class,
                () -> PlayerPixels.tinyInput(crop, previous, tensor.asReadOnlyBuffer()));
        assertThrows(IllegalArgumentException.class,
                () -> PlayerPixels.tinyInput(crop, new byte[size - 1], tensor));
    }
}
