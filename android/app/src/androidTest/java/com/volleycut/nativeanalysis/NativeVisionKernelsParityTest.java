package com.volleycut.nativeanalysis;

import static org.junit.Assert.*;

import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import android.media.ImageReader;
import android.media.ImageWriter;
import androidx.test.ext.junit.runners.AndroidJUnit4;

import com.volleycut.neural.NeuralVideoEncoder;
import com.volleycut.video.NativeYuvArea;
import com.volleycut.video.YuvColorConversion;

import org.junit.BeforeClass;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.nio.ByteBuffer;
import java.util.Map;

/**
 * Verifies numerical parity of all native C++ JNI vision kernels (neuralPrepare,
 * neuralQuality, yuvPointToGray, yuvPointToBgr, and VisualFeatureExtractor reductions)
 * against their Java and OpenCV references across rotations, strides, color matrices,
 * and edge cases.
 */
@RunWith(AndroidJUnit4.class)
public final class NativeVisionKernelsParityTest {

    @BeforeClass
    public static void requireNativeAndOpenCv() {
        assertTrue("Packaged libvolleycut_yuv JNI library loads", NativeYuvArea.AVAILABLE);
        assertTrue("OpenCV initializes", OpenCVLoader.initLocal());
    }

    @Test
    public void neuralPrepareAndQualityMatchJavaAcrossRotationsRoisAndMatrices() {
        final int imgW = 320;
        final int imgH = 180;
        final int size = 224;
        final int totalFloats = 3 * size * size;
        double[][] rois = {
                {0.0, 0.0, 1.0, 1.0},
                {0.071, 0.113, 0.819, 0.731},
                {0.25, 0.05, 0.5, 0.9}
        };
        try (ImageReader reader = ImageReader.newInstance(imgW, imgH, ImageFormat.YUV_420_888, 2);
             ImageWriter writer = ImageWriter.newInstance(reader.getSurface(), 2);
             Image image = writer.dequeueInputImage()) {
            fillSyntheticImage(image, imgW, imgH);
            float[] expected = new float[totalFloats];
            float[] actual = new float[totalFloats];
            for (int rotation : new int[]{0, 90, 180, 270}) {
                Rect oriented = NeuralVideoEncoder.orientedBounds(image.getCropRect(), rotation);
                for (double[] roi : rois) {
                    for (int standard : new int[]{YuvColorConversion.BT601_NTSC,
                            YuvColorConversion.BT709, YuvColorConversion.BT2020}) {
                        for (int range : new int[]{YuvColorConversion.FULL, YuvColorConversion.LIMITED}) {
                            YuvColorConversion color = YuvColorConversion.of(standard, range);
                            NeuralVideoEncoder.prepareJava(image, expected, size, roi, color, rotation);
                            NeuralVideoEncoder.prepare(image, actual, size, roi, color, rotation);
                            assertArrayEquals(
                                    "neuralPrepare mismatch rot=" + rotation + " std=" + standard + " rng=" + range,
                                    expected, actual, 1e-6f);

                            float[] expectedQ = NeuralVideoEncoder.qualityJava(expected, size, oriented, roi);
                            float[] actualQ = NeuralVideoEncoder.quality(actual, size, oriented, roi);
                            assertArrayEquals(
                                    "neuralQuality mismatch rot=" + rotation + " std=" + standard + " rng=" + range,
                                    expectedQ, actualQ, 1e-6f);
                        }
                    }
                }
            }
        }
    }

    @Test
    public void neuralPrepareDirectBuffersRespectNonZeroPositionStridesCropAndLimitChecks() {
        for (int chromaPixel : new int[]{1, 2}) {
            YuvFixture f = new YuvFixture(128, 96, chromaPixel);
            YuvColorConversion color = YuvColorConversion.of(YuvColorConversion.BT709, YuvColorConversion.LIMITED);
            int size = 64;
            int srcLeft = 4, srcTop = 6, srcWidth = 116, srcHeight = 82;
            for (int rotation : new int[]{0, 90, 180, 270}) {
                boolean transpose = rotation == 90 || rotation == 270;
                int bw = transpose ? srcHeight : srcWidth;
                int bh = transpose ? srcWidth : srcHeight;
                double[] roi = {0.08, 0.12, 0.78, 0.72};
                int x0 = (int) Math.round(roi[0] * bw);
                int y0 = (int) Math.round(roi[1] * bh);
                int w = (int) Math.round(roi[2] * bw);
                int h = (int) Math.round(roi[3] * bh);
                double scale = Math.min((double) size / w, (double) size / h);
                int rw = (int) Math.round(w * scale);
                int rh = (int) Math.round(h * scale);
                int left = (size - rw) / 2;
                int top = (size - rh) / 2;

                int[] geom = {srcLeft, srcTop, srcWidth, srcHeight, x0, y0, w, h, rw, rh, left, top, size, rotation};
                float[] actual = new float[3 * size * size];
                int yPos = f.y.position(), uPos = f.u.position(), vPos = f.v.position();
                NativeYuvArea.neuralPrepare(
                        f.y, f.yStride, 1, yPos, f.y.limit(),
                        f.u, f.uStride, chromaPixel, uPos, f.u.limit(),
                        f.v, f.vStride, chromaPixel, vPos, f.v.limit(),
                        geom, color.nativeTables(), actual);
                assertEquals(yPos, f.y.position());
                assertEquals(uPos, f.u.position());
                assertEquals(vPos, f.v.position());

                float[] expected = prepareReferenceFromFixture(
                        f, srcLeft, srcTop, srcWidth, srcHeight, x0, y0, w, h, rw, rh, left, top, size, rotation, color);
                assertArrayEquals("Direct neuralPrepare rot=" + rotation + " chroma=" + chromaPixel,
                        expected, actual, 1e-6f);
            }

            // Truncated plane limit must be rejected cleanly.
            int[] badGeom = {0, 0, f.width, f.height, 0, 0, f.width, f.height, size, 48, 0, 8, size, 0};
            float[] out = new float[3 * size * size];
            assertThrows(IllegalArgumentException.class, () -> NativeYuvArea.neuralPrepare(
                    f.y, f.yStride, 1, 0, f.y.limit() - 200,
                    f.u, f.uStride, chromaPixel, 0, f.u.limit(),
                    f.v, f.vStride, chromaPixel, 0, f.v.limit(),
                    badGeom, color.nativeTables(), out));
        }
    }

    @Test
    public void neuralQualityMatchesJavaOnEdgeCasesAndRejectsInvalidArgs() {
        int size = 16;
        float[] chw = new float[3 * size * size];
        // Mix dark/clipped, midtone, and bright/clipped values.
        for (int i = 0; i < size * size; i++) {
            float r = (i % 5 == 0) ? 0f : (i % 5 == 1 ? 255f : ((i * 29) & 255));
            float g = (i % 5 == 0) ? 1f : (i % 5 == 1 ? 254f : ((i * 53 + 17) & 255));
            float b = (i % 5 == 0) ? 2f : (i % 5 == 1 ? 255f : ((i * 97 + 41) & 255));
            chw[i] = (r / 255f - 0.485f) / 0.229f;
            chw[size * size + i] = (g / 255f - 0.456f) / 0.224f;
            chw[2 * size * size + i] = (b / 255f - 0.406f) / 0.225f;
        }
        double[][] rois = {{0, 0, 1, 1}, {0.25, 0.25, 0.5, 0.5}, {0, 0, 0.0625, 0.0625}};
        Rect bounds = new Rect(0, 0, 16, 16);
        for (double[] roi : rois) {
            float[] expected = NeuralVideoEncoder.qualityJava(chw, size, bounds, roi);
            float[] actual = NeuralVideoEncoder.quality(chw, size, bounds, roi);
            assertArrayEquals(expected, actual, 1e-6f);
        }
        assertThrows(IllegalArgumentException.class,
                () -> NativeYuvArea.neuralQuality(chw, size, 0, 0, size + 1, size, new float[6]));
    }

    @Test
    public void yuvPointToGrayAndBgrMatchOpenCvBitForBit() {
        for (int chromaPixel : new int[]{1, 2}) {
            YuvFixture f = new YuvFixture(386, 218, chromaPixel);
            int outW = 192, outH = 108;
            int n = outW * outH;
            int[] yOff = new int[n];
            int[] uOff = new int[n];
            int[] vOff = new int[n];
            byte[] rgba = new byte[n * 4];
            byte[] expectedGray = new byte[n];
            byte[] actualGray = new byte[n];
            byte[] expectedBgr = new byte[n * 3];
            byte[] actualBgr = new byte[n * 3];

            Mat rgbaMat = new Mat(outH, outW, CvType.CV_8UC4);
            Mat grayMat = new Mat(outH, outW, CvType.CV_8UC1);
            Mat bgrMat = new Mat(outH, outW, CvType.CV_8UC3);
            try {
                for (int rotation : new int[]{0, 90, 180, 270}) {
                    buildPointSampleOffsets(
                            3, 5, 378, 208, rotation, 0.071, 0.113, 0.819, 0.731,
                            outW, outH, f.yStride, 1, f.uStride, chromaPixel, f.vStride, chromaPixel,
                            yOff, uOff, vOff);
                    for (int standard : new int[]{YuvColorConversion.BT601_NTSC,
                            YuvColorConversion.BT709, YuvColorConversion.BT2020}) {
                        for (int range : new int[]{YuvColorConversion.FULL, YuvColorConversion.LIMITED}) {
                            YuvColorConversion color = YuvColorConversion.of(standard, range);
                            for (int i = 0; i < n; i++) {
                                int rgb = color.rgb(
                                        f.y.get(yOff[i]) & 255,
                                        f.u.get(uOff[i]) & 255,
                                        f.v.get(vOff[i]) & 255);
                                rgba[i * 4] = (byte) (rgb >>> 16);
                                rgba[i * 4 + 1] = (byte) (rgb >>> 8);
                                rgba[i * 4 + 2] = (byte) rgb;
                                rgba[i * 4 + 3] = (byte) 255;
                            }
                            rgbaMat.put(0, 0, rgba);
                            Imgproc.cvtColor(rgbaMat, grayMat, Imgproc.COLOR_RGBA2GRAY);
                            grayMat.get(0, 0, expectedGray);
                            Imgproc.cvtColor(rgbaMat, bgrMat, Imgproc.COLOR_RGBA2BGR);
                            bgrMat.get(0, 0, expectedBgr);

                            NativeYuvArea.yuvPointToGray(
                                    f.y, f.yStride, 1, f.y.limit(),
                                    f.u, f.uStride, chromaPixel, f.u.limit(),
                                    f.v, f.vStride, chromaPixel, f.v.limit(),
                                    yOff, uOff, vOff, color.nativeTables(), actualGray);
                            assertArrayEquals(
                                    "yuvPointToGray bit-exact mismatch rot=" + rotation + " std=" + standard + " rng=" + range,
                                    expectedGray, actualGray);

                            NativeYuvArea.yuvPointToBgr(
                                    f.y, f.yStride, 1, f.y.limit(),
                                    f.u, f.uStride, chromaPixel, f.u.limit(),
                                    f.v, f.vStride, chromaPixel, f.v.limit(),
                                    yOff, uOff, vOff, color.nativeTables(), actualBgr);
                            assertArrayEquals(
                                    "yuvPointToBgr bit-exact mismatch rot=" + rotation + " std=" + standard + " rng=" + range,
                                    expectedBgr, actualBgr);
                        }
                    }
                }
            } finally {
                rgbaMat.release();
                grayMat.release();
                bgrMat.release();
            }

            // Bounds checks on out-of-range offsets.
            int[] badY = yOff.clone();
            badY[badY.length - 1] = f.y.limit();
            YuvColorConversion bt709 = YuvColorConversion.of(YuvColorConversion.BT709, YuvColorConversion.LIMITED);
            assertThrows(IllegalArgumentException.class, () -> NativeYuvArea.yuvPointToGray(
                    f.y, f.yStride, 1, f.y.limit(),
                    f.u, f.uStride, chromaPixel, f.u.limit(),
                    f.v, f.vStride, chromaPixel, f.v.limit(),
                    badY, uOff, vOff, bt709.nativeTables(), actualGray));
            badY[badY.length - 1] = -1;
            assertThrows(IllegalArgumentException.class, () -> NativeYuvArea.yuvPointToBgr(
                    f.y, f.yStride, 1, f.y.limit(),
                    f.u, f.uStride, chromaPixel, f.u.limit(),
                    f.v, f.vStride, chromaPixel, f.v.limit(),
                    badY, uOff, vOff, bt709.nativeTables(), actualBgr));
        }
    }

    @Test
    public void visualFeatureExtractorNativeMatchesJavaReferenceAndSaturationEdgeCases() {
        // Test 1: Exhaustive (max, min) HSV saturation coverage in a 256x256 RGBA Mat.
        int satW = 256, satH = 256;
        byte[] satPixels = new byte[satW * satH * 4];
        for (int v = 0; v < 256; v++) {
            for (int m = 0; m < 256; m++) {
                int vmin = Math.min(v, m);
                int vmid = (v + vmin) / 2;
                int idx = (v * satW + m) * 4;
                // Rotate which channel holds max/mid/min across rows.
                int perm = (v + m) % 3;
                satPixels[idx] = (byte) (perm == 0 ? v : perm == 1 ? vmin : vmid);
                satPixels[idx + 1] = (byte) (perm == 0 ? vmid : perm == 1 ? v : vmin);
                satPixels[idx + 2] = (byte) (perm == 0 ? vmin : perm == 1 ? vmid : v);
                satPixels[idx + 3] = (byte) 255;
            }
        }
        Mat satMat = new Mat(satH, satW, CvType.CV_8UC4);
        try (VisualFeatureExtractor nativeSat = new VisualFeatureExtractor(satW, satH);
             VisualFeatureExtractor javaSat = new VisualFeatureExtractor(satW, satH)) {
            satMat.put(0, 0, satPixels);
            float[] nativeRow = nativeSat.extract(satMat);
            float[] javaRow = javaSat.extractJava(satMat);
            // OpenCV 4.12.0's ARM64 NEON HAL cvtBGRtoHSV differs by +-1/255 on ~0.03% of pixels
            // compared to its scalar sdiv_table implementation; native matches scalar sdiv_table.
            assertEquals("saturation_mean exact parity", javaRow[2], nativeRow[2], 1e-5f);
            assertEquals("saturation_std exact parity", javaRow[3], nativeRow[3], 1e-5f);
            assertArrayEquals("all features on exhaustive RGB grid", javaRow, nativeRow, 1e-5f);
        } finally {
            satMat.release();
        }

        // Test 2: Realistic 5-frame 192x108 sequence testing camera pan, local player motion,
        // occlusion, dark/bright exposure, static frame, extractPair, and NanoProfiler keys.
        int w = FeatureSchema.ANALYSIS_WIDTH;
        int h = FeatureSchema.ANALYSIS_HEIGHT;
        Mat[] frames = new Mat[5];
        for (int f = 0; f < frames.length; f++) {
            frames[f] = syntheticAnalysisFrame(w, h, f);
        }
        try (VisualFeatureExtractor nativeExt = new VisualFeatureExtractor(w, h);
             VisualFeatureExtractor javaExt = new VisualFeatureExtractor(w, h);
             VisualFeatureExtractor pairExt = new VisualFeatureExtractor(w, h)) {
            Mat prevGray = new Mat();
            try {
                for (int f = 0; f < frames.length; f++) {
                    float[] nativeRow = nativeExt.extract(frames[f]);
                    float[] javaRow = javaExt.extractJava(frames[f]);
                    assertEquals(FeatureSchema.FRAME.size(), nativeRow.length);
                    assertEquals("frame " + f + " saturation_mean", javaRow[2], nativeRow[2], 1e-5f);
                    assertEquals("frame " + f + " saturation_std", javaRow[3], nativeRow[3], 1e-5f);
                    for (int col = 0; col < nativeRow.length; col++) {
                        assertEquals("frame " + f + " feature " + col + " (" + FeatureSchema.FRAME.get(col) + ")",
                                javaRow[col], nativeRow[col], 1e-5f);
                    }

                    // Stateless extractPair with CV_8UC1 previous gray must match extract() bit-for-bit.
                    float[] pairFromGray = pairExt.extractPair(f == 0 ? null : prevGray, frames[f]);
                    assertArrayEquals("frame " + f + " extractPair(gray) matches extract()", nativeRow, pairFromGray, 0.0f);

                    // Stateless extractPair with CV_8UC4 previous RGBA must also match extract() bit-for-bit.
                    float[] pairFromRgba = pairExt.extractPair(f == 0 ? null : frames[f - 1], frames[f]);
                    assertArrayEquals("frame " + f + " extractPair(rgba) matches extract()", nativeRow, pairFromRgba, 0.0f);

                    Imgproc.cvtColor(frames[f], prevGray, Imgproc.COLOR_RGBA2GRAY);
                }
            } finally {
                prevGray.release();
            }

            Map<String, Double> profile = nativeExt.performanceMilliseconds();
            for (String expectedKey : new String[]{
                    "opencv_filters", "mat_readback", "static_diff_quality_reductions",
                    "phase_correlation", "farneback_optical_flow", "flow_and_residual_reductions",
                    "frame_state_and_result_copy", "mat_cleanup", "opencv_feature_total"}) {
                assertTrue("Missing NanoProfiler key: " + expectedKey, profile.containsKey(expectedKey));
            }
        } finally {
            for (Mat frame : frames) frame.release();
        }
    }

    private static Mat syntheticAnalysisFrame(int w, int h, int frameIndex) {
        byte[] rgba = new byte[w * h * 4];
        int panX = frameIndex == 1 ? 4 : 0;
        int panY = frameIndex == 1 ? 2 : 0;
        int blobX = frameIndex == 2 ? 128 : 56;
        int blobY = frameIndex == 2 ? 68 : 42;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int sx = (x + panX + w) % w;
                int sy = (y + panY + h) % h;
                int r = (sx * 5 + sy * 3 + ((sx / 12 + sy / 12) % 2) * 90) & 255;
                int g = (sx * 2 + sy * 7 + ((sx / 8) % 2) * 70) & 255;
                int b = (sx * 11 + sy * 2 + ((sy / 10) % 2) * 80) & 255;
                // Moving high-contrast player blob on frame 2.
                if (Math.abs(x - blobX) < 14 && Math.abs(y - blobY) < 16) {
                    r = 245;
                    g = 40;
                    b = 30;
                }
                // Dark occluded top-left cell and bright bottom-right cell on frames 3 and 4.
                if (frameIndex >= 3) {
                    if (x < w / 3 && y < h / 3) {
                        r = 4; g = 5; b = 6;
                    } else if (x >= (2 * w) / 3 && y >= (2 * h) / 3) {
                        r = 250; g = 251; b = 252;
                    }
                }
                int idx = (y * w + x) * 4;
                rgba[idx] = (byte) r;
                rgba[idx + 1] = (byte) g;
                rgba[idx + 2] = (byte) b;
                rgba[idx + 3] = (byte) 255;
            }
        }
        Mat mat = new Mat(h, w, CvType.CV_8UC4);
        mat.put(0, 0, rgba);
        return mat;
    }

    private static void fillSyntheticImage(Image image, int w, int h) {
        Image.Plane[] planes = image.getPlanes();
        for (int c = 0; c < 3; c++) {
            ByteBuffer buf = planes[c].getBuffer();
            int pw = c == 0 ? w : w / 2;
            int ph = c == 0 ? h : h / 2;
            int rowStride = planes[c].getRowStride();
            int pixelStride = planes[c].getPixelStride();
            for (int y = 0; y < ph; y++) {
                for (int x = 0; x < pw; x++) {
                    int val = c == 0 ? ((x * 37 + y * 73) & 255)
                            : c == 1 ? ((x * 47 + y * 13 + 32) & 255)
                            : ((x * 11 + y * 61 + 96) & 255);
                    buf.put(y * rowStride + x * pixelStride, (byte) val);
                }
            }
        }
    }

    private static float[] prepareReferenceFromFixture(
            YuvFixture f, int srcLeft, int srcTop, int srcWidth, int srcHeight,
            int x0, int y0, int width, int height, int rw, int rh, int left, int top,
            int size, int rotation, YuvColorConversion color) {
        byte[] yBytes = copyRemaining(f.y);
        byte[] uBytes = copyRemaining(f.u);
        byte[] vBytes = copyRemaining(f.v);
        float[] out = new float[3 * size * size];
        float[] mean = {0.485f, 0.456f, 0.406f};
        float[] std = {0.229f, 0.224f, 0.225f};
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                boolean inside = x >= left && x < left + rw && y >= top && y < top + rh;
                int a = 0, b = 0, c = 0, d = 0;
                float dx = 0, dy = 0;
                if (inside) {
                    double sx = Math.max(0, Math.min(width - 1, (x - left + 0.5) * width / rw - 0.5));
                    double sy = Math.max(0, Math.min(height - 1, (y - top + 0.5) * height / rh - 0.5));
                    int ix = (int) sx, iy = (int) sy;
                    dx = (float) (sx - ix);
                    dy = (float) (sy - iy);
                    a = sampleOriented(yBytes, uBytes, vBytes, f, srcLeft, srcTop, srcWidth, srcHeight,
                            x0 + ix, y0 + iy, rotation, color);
                    b = sampleOriented(yBytes, uBytes, vBytes, f, srcLeft, srcTop, srcWidth, srcHeight,
                            x0 + Math.min(width - 1, ix + 1), y0 + iy, rotation, color);
                    c = sampleOriented(yBytes, uBytes, vBytes, f, srcLeft, srcTop, srcWidth, srcHeight,
                            x0 + ix, y0 + Math.min(height - 1, iy + 1), rotation, color);
                    d = sampleOriented(yBytes, uBytes, vBytes, f, srcLeft, srcTop, srcWidth, srcHeight,
                            x0 + Math.min(width - 1, ix + 1), y0 + Math.min(height - 1, iy + 1), rotation, color);
                }
                for (int channel = 0; channel < 3; channel++) {
                    int shift = 16 - channel * 8;
                    float value = inside
                            ? (((a >> shift) & 255) * (1 - dx) * (1 - dy)
                            + ((b >> shift) & 255) * dx * (1 - dy)
                            + ((c >> shift) & 255) * (1 - dx) * dy
                            + ((d >> shift) & 255) * dx * dy)
                            : 0;
                    out[channel * size * size + y * size + x] = (value / 255 - mean[channel]) / std[channel];
                }
            }
        }
        return out;
    }

    private static int sampleOriented(byte[] yBytes, byte[] uBytes, byte[] vBytes, YuvFixture f,
            int srcLeft, int srcTop, int srcWidth, int srcHeight,
            int ox, int oy, int rotation, YuvColorConversion color) {
        int sx = ox, sy = oy;
        if (rotation == 90) { sx = oy; sy = srcHeight - 1 - ox; }
        else if (rotation == 180) { sx = srcWidth - 1 - ox; sy = srcHeight - 1 - oy; }
        else if (rotation == 270) { sx = srcWidth - 1 - oy; sy = ox; }
        int px = srcLeft + sx;
        int py = srcTop + sy;
        int yv = yBytes[py * f.yStride + px] & 255;
        int uv = uBytes[(py / 2) * f.uStride + (px / 2) * f.chromaPixel] & 255;
        int vv = vBytes[(py / 2) * f.vStride + (px / 2) * f.chromaPixel] & 255;
        return color.rgb(yv, uv, vv);
    }

    private static byte[] copyRemaining(ByteBuffer buf) {
        ByteBuffer dup = buf.duplicate();
        byte[] bytes = new byte[dup.remaining()];
        dup.get(bytes);
        return bytes;
    }

    private static void buildPointSampleOffsets(
            int cropLeft, int cropTop, int cropWidth, int cropHeight, int rotation,
            double roiX, double roiY, double roiWidth, double roiHeight,
            int outW, int outH,
            int yRow, int yPix, int uRow, int uPix, int vRow, int vPix,
            int[] yOff, int[] uOff, int[] vOff) {
        int cropRight = cropLeft + cropWidth;
        int cropBottom = cropTop + cropHeight;
        int index = 0;
        for (int y = 0; y < outH; y++) {
            double displayV = roiY + (y + 0.5) / outH * roiHeight;
            for (int x = 0; x < outW; x++) {
                double displayU = roiX + (x + 0.5) / outW * roiWidth;
                double sourceU, sourceV;
                switch (rotation) {
                    case 90 -> { sourceU = displayV; sourceV = 1 - displayU; }
                    case 180 -> { sourceU = 1 - displayU; sourceV = 1 - displayV; }
                    case 270 -> { sourceU = 1 - displayV; sourceV = displayU; }
                    default -> { sourceU = displayU; sourceV = displayV; }
                }
                int sourceX = Math.max(cropLeft, Math.min(cropRight - 1,
                        cropLeft + (int) Math.floor(sourceU * cropWidth)));
                int sourceY = Math.max(cropTop, Math.min(cropBottom - 1,
                        cropTop + (int) Math.floor(sourceV * cropHeight)));
                yOff[index] = sourceY * yRow + sourceX * yPix;
                uOff[index] = (sourceY / 2) * uRow + (sourceX / 2) * uPix;
                vOff[index] = (sourceY / 2) * vRow + (sourceX / 2) * vPix;
                index++;
            }
        }
    }

    private static final class YuvFixture {
        final int width, height, yStride, uStride, vStride, chromaPixel;
        final ByteBuffer y, u, v;

        YuvFixture(int width, int height, int chromaPixel) {
            this.width = width;
            this.height = height;
            this.chromaPixel = chromaPixel;
            yStride = width + 13;
            uStride = ((width + 1) / 2) * chromaPixel + 9;
            vStride = uStride + 5;
            int ySize = yStride * height;
            int uSize = uStride * ((height + 1) / 2);
            int vSize = vStride * ((height + 1) / 2);
            y = slicedBuffer(ySize + 5);
            u = slicedBuffer(uSize + 5);
            v = slicedBuffer(vSize + 5);
            for (int row = 0; row < height; row++) {
                for (int col = 0; col < width; col++) {
                    y.put(row * yStride + col, (byte) ((col * 37 + row * 73) & 255));
                }
            }
            for (int row = 0; row < (height + 1) / 2; row++) {
                for (int col = 0; col < (width + 1) / 2; col++) {
                    u.put(row * uStride + col * chromaPixel, (byte) ((col * 47 + row * 13) & 255));
                    v.put(row * vStride + col * chromaPixel, (byte) ((col * 11 + row * 61) & 255));
                }
            }
            y.limit((height - 1) * yStride + width + 3);
            u.limit(((height - 1) / 2) * uStride + ((width - 1) / 2) * chromaPixel + 3);
            v.limit(((height - 1) / 2) * vStride + ((width - 1) / 2) * chromaPixel + 2);
            y.position(3);
            u.position(2);
            v.position(1);
        }

        private static ByteBuffer slicedBuffer(int size) {
            ByteBuffer storage = ByteBuffer.allocateDirect(size + 19);
            storage.position(7);
            storage.limit(7 + size);
            return storage.slice();
        }
    }
}
