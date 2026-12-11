package com.volleycut.nativeanalysis;

import com.volleycut.video.NativeYuvArea;

import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.imgproc.Imgproc;
import org.opencv.video.Video;

import java.lang.ref.Reference;

final class VisualFeatureExtractor implements AutoCloseable {
    private final int width;
    private final int height;
    private final NanoProfiler profiler = new NanoProfiler();
    private final double[] phaseResponse = new double[1];
    private final long[] nativeTimingsNs = new long[2];

    private Mat gray;
    private Mat previousGray;
    private Mat prevGrayScratch;
    private Mat edges;
    private Mat laplacian;
    private Mat gradientX;
    private Mat gradientY;
    private Mat flow;
    private Mat phaseFirst;
    private Mat phaseSecond;
    private Mat phaseWindow;
    private boolean hasPrevious;
    private boolean closed;

    VisualFeatureExtractor(int width, int height) {
        this.width = width;
        this.height = height;
    }

    float[] extract(Mat rgba) {
        ensureMats();
        return extractInternal(hasPrevious ? previousGray : null, rgba, true);
    }

    /**
     * Stateless pair extraction for parallel workers: accepts an optional previous
     * grayscale (CV_8UC1) or RGBA (CV_8UC4) frame without mutating sequential state.
     */
    float[] extractPair(Mat prevFrame, Mat currentRgba) {
        ensureMats();
        Mat prev = null;
        if (prevFrame != null && !prevFrame.empty()) {
            if (prevFrame.type() == CvType.CV_8UC4) {
                Imgproc.cvtColor(prevFrame, prevGrayScratch, Imgproc.COLOR_RGBA2GRAY);
                prev = prevGrayScratch;
            } else {
                prev = prevFrame;
            }
        }
        return extractInternal(prev, currentRgba, false);
    }

    private float[] extractInternal(Mat prevGray, Mat rgba, boolean updateState) {
        long extractStarted = System.nanoTime();
        try {
            long segmentStarted = System.nanoTime();
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY);
            Imgproc.Canny(gray, edges, 60, 140);
            Imgproc.Laplacian(gray, laplacian, CvType.CV_32F);
            Imgproc.Sobel(gray, gradientX, CvType.CV_32F, 1, 0, 3);
            Imgproc.Sobel(gray, gradientY, CvType.CV_32F, 0, 1, 3);
            profiler.add("opencv_filters", System.nanoTime() - segmentStarted);

            double shiftX = 0;
            double shiftY = 0;
            double shiftResponse = 0;
            segmentStarted = System.nanoTime();
            if (prevGray != null) {
                try {
                    prevGray.convertTo(phaseFirst, CvType.CV_32F);
                    gray.convertTo(phaseSecond, CvType.CV_32F);
                    phaseResponse[0] = 0;
                    Point shift = Imgproc.phaseCorrelate(phaseFirst, phaseSecond, phaseWindow, phaseResponse);
                    shiftX = shift.x;
                    shiftY = shift.y;
                    shiftResponse = Math.max(0, Math.min(1, phaseResponse[0]));
                } catch (RuntimeException ignored) {
                    // Optional camera-motion features use the same zero fallback as the web path.
                }
            }
            profiler.add("phase_correlation", System.nanoTime() - segmentStarted);

            segmentStarted = System.nanoTime();
            if (prevGray != null) {
                Video.calcOpticalFlowFarneback(prevGray, gray, flow, 0.5, 2, 13, 2, 5, 1.1, 0);
            }
            profiler.add("farneback_optical_flow", System.nanoTime() - segmentStarted);

            if (!canUseNativeReduction(rgba, prevGray)) {
                throw new IllegalStateException("Native visual feature reduction unavailable for " + width + "x" + height);
            }
            profiler.add("mat_readback", 0L);
            float[] result = new float[FeatureSchema.FRAME.size()];
            long prevAddr = prevGray != null ? prevGray.dataAddr() : 0L;
            long flowAddr = prevGray != null ? flow.dataAddr() : 0L;
            NativeYuvArea.reduceVisualFeatures(
                    width, height,
                    rgba.dataAddr(), gray.dataAddr(), prevAddr,
                    edges.dataAddr(), laplacian.dataAddr(),
                    gradientX.dataAddr(), gradientY.dataAddr(), flowAddr,
                    shiftX, shiftY, shiftResponse,
                    result, nativeTimingsNs
            );
            Reference.reachabilityFence(rgba);
            Reference.reachabilityFence(prevGray);
            Reference.reachabilityFence(gray);
            Reference.reachabilityFence(edges);
            Reference.reachabilityFence(laplacian);
            Reference.reachabilityFence(gradientX);
            Reference.reachabilityFence(gradientY);
            Reference.reachabilityFence(flow);
            profiler.add("static_diff_quality_reductions", nativeTimingsNs[0]);
            profiler.add("flow_and_residual_reductions", nativeTimingsNs[1]);

            segmentStarted = System.nanoTime();
            if (updateState) {
                Mat swapped = previousGray;
                previousGray = gray;
                gray = swapped;
                hasPrevious = true;
            }
            profiler.add("frame_state_and_result_copy", System.nanoTime() - segmentStarted);
            return result;
        } finally {
            long cleanupStarted = System.nanoTime();
            profiler.add("mat_cleanup", System.nanoTime() - cleanupStarted);
            profiler.add("opencv_feature_total", System.nanoTime() - extractStarted);
        }
    }

    private boolean canUseNativeReduction(Mat rgba, Mat prevGray) {
        if (!NativeYuvArea.AVAILABLE || FeatureSchema.FRAME.size() != 73) return false;
        if (!isValidContinuousMat(rgba, CvType.CV_8UC4)) return false;
        if (!isValidContinuousMat(gray, CvType.CV_8UC1)) return false;
        if (!isValidContinuousMat(edges, CvType.CV_8UC1)) return false;
        if (!isValidContinuousMat(laplacian, CvType.CV_32FC1)) return false;
        if (!isValidContinuousMat(gradientX, CvType.CV_32FC1)) return false;
        if (!isValidContinuousMat(gradientY, CvType.CV_32FC1)) return false;
        if (prevGray != null) {
            if (!isValidContinuousMat(prevGray, CvType.CV_8UC1)) return false;
            if (!isValidContinuousMat(flow, CvType.CV_32FC2)) return false;
        }
        return true;
    }

    private boolean isValidContinuousMat(Mat mat, int expectedType) {
        return mat != null && !mat.empty() && mat.isContinuous()
                && mat.type() == expectedType
                && mat.cols() == width && mat.rows() == height
                && mat.dataAddr() != 0L;
    }

    private void ensureMats() {
        if (closed) {
            throw new IllegalStateException("VisualFeatureExtractor is closed");
        }
        if (gray != null) return;
        gray = new Mat();
        previousGray = new Mat();
        prevGrayScratch = new Mat();
        edges = new Mat();
        laplacian = new Mat();
        gradientX = new Mat();
        gradientY = new Mat();
        flow = new Mat();
        phaseFirst = new Mat();
        phaseSecond = new Mat();
        phaseWindow = new Mat();
    }

    java.util.Map<String, Double> performanceMilliseconds() {
        return profiler.milliseconds();
    }

    private static void releaseMat(Mat mat) {
        if (mat != null) mat.release();
    }

    @Override
    public void close() {
        closed = true;
        hasPrevious = false;
        releaseMat(gray);
        releaseMat(previousGray);
        releaseMat(prevGrayScratch);
        releaseMat(edges);
        releaseMat(laplacian);
        releaseMat(gradientX);
        releaseMat(gradientY);
        releaseMat(flow);
        releaseMat(phaseFirst);
        releaseMat(phaseSecond);
        releaseMat(phaseWindow);
        gray = null;
        previousGray = null;
        prevGrayScratch = null;
        edges = null;
        laplacian = null;
        gradientX = null;
        gradientY = null;
        flow = null;
        phaseFirst = null;
        phaseSecond = null;
        phaseWindow = null;
    }
}
