package com.volleycut.nativeanalysis;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/** Exact native port of the frozen SIDE-SWITCH-UNION34-V1 visual feature contract. */
final class SideSwitchFeatureExtractor {
    private static final int WIDTH = SideSwitchModelsKt.SIDE_SWITCH_WIDTH;
    private static final int HEIGHT = SideSwitchModelsKt.SIDE_SWITCH_HEIGHT;
    private static final int CHANNELS = 3;
    private static final int SIZE = WIDTH * HEIGHT;
    private static final int SIDE_FRAME_COUNT = 7;
    private static final double CANONICAL_NET_Y = .5;
    private static final int CALIBRATION_HEIGHT = Math.round(HEIGHT * .42f);
    private static final int CALIBRATION_SIZE = WIDTH * CALIBRATION_HEIGHT;

    private static final int BROAD_LEFT = Math.round(WIDTH * .06f);
    private static final int BROAD_RIGHT = Math.round(WIDTH * .94f);
    private static final int BROAD_FAR_TOP = Math.round(HEIGHT * .15f);
    private static final int BROAD_FAR_BOTTOM = Math.round(HEIGHT * .6f);
    private static final int BROAD_NEAR_TOP = Math.round(HEIGHT * .44f);
    private static final int BROAD_NEAR_BOTTOM = Math.round(HEIGHT * .98f);
    private static final int TIGHT_FAR_TOP = Math.round(HEIGHT * .27f);
    private static final int TIGHT_FAR_BOTTOM = Math.round(HEIGHT * .53f);
    private static final int TIGHT_NEAR_TOP = Math.round(HEIGHT * .56f);
    private static final int TIGHT_NEAR_BOTTOM = Math.round(HEIGHT * .91f);
    private static final int GLOBAL_TOP = Math.round(HEIGHT * .08f);
    private static final int GLOBAL_BOTTOM = Math.round(HEIGHT * .98f);

    private static final double[] HANNING_WINDOW = createHanningWindow();
    private static final float[] REMAP_X = createRemapX();
    private static final double[] DIV_255 = new double[256];
    private static final double[] BROAD_DIFF_TERM = new double[256];
    private static final double[] BROAD_MOTION_TERM = new double[256];
    private static final int[] FLOOR_DIFF_255 = new int[256];
    private static final int[] HUE_BIN = new int[256];

    private static final Size FRAME_SIZE = new Size(WIDTH, HEIGHT);
    private static final Size BLUR_5X5 = new Size(5, 5);
    private static final Size BLUR_7X7 = new Size(7, 7);
    private static final Scalar ZERO_SCALAR = Scalar.all(0);

    static {
        for (int i = 0; i < 256; i++) {
            double ratio = i / 255.0;
            DIV_255[i] = ratio;
            BROAD_DIFF_TERM[i] = Math.max(ratio - 2 / 255.0, 0);
            BROAD_MOTION_TERM[i] = .2 * Math.max(ratio - 5 / 255.0, 0);
            FLOOR_DIFF_255[i] = (int) clamp(Math.floor(ratio * 255), 0, 255);
            HUE_BIN[i] = Math.min(11, i / 15) * 4;
        }
    }

    record CourtGeometry(double netYRatio, double confidence) {}
    private record Palette(double[] values, double instability) {}
    private record PaletteSummary(double[] near, double[] far, double instability) {}
    record BroadSummary(
            PaletteSummary broad,
            PaletteSummary tight,
            double[] global,
            double foregroundCoverage,
            double maximumCameraShift,
            double minimumAlignmentResponse
    ) {}
    private record WeightedPalette(double[] palette, double weight) {}
    record PlayerSummary(
            double[] near,
            double[] far,
            double[] global,
            double instability,
            double proposalCoverage,
            double proposalCount,
            double nearSupport,
            double farSupport
    ) {}
    record Box(int x, int y, int width, int height, int area) {}
    private record ScoredBox(Box box, double score) {}

    /**
     * Per-worker reusable OpenCV Mat, remap table, and primitive scratch session.
     * Not thread-safe; each worker thread must own its own instance and close it in a finally block.
     */
    static final class Session implements AutoCloseable {
        // Shared Mats
        private Mat bgrSource;
        private Mat grayMat;

        // Geometry-only Mats
        private Mat geomBlurred;
        private Mat geomEdges;

        // Extract-only Mats
        private Mat grayRoi;
        private Mat hsvMat;
        private Mat mapX;
        private Mat mapY;
        private double cachedNetY = Double.NaN;
        private Mat[] normalizedMats;
        private Mat blurMat;
        private Mat refWindowedMat;
        private Mat windowedMat;
        private Mat emptyPhaseWindow;
        private Mat transformMat;
        private Mat alignedMat;

        // Reusable primitive scratch buffers
        final float[] remapYValues = new float[SIZE];
        final byte[] blurBytes = new byte[CALIBRATION_SIZE];
        final float[] windowValues = new float[CALIBRATION_SIZE];
        final double[] phaseResponse = new double[1];
        final double[] transformData = {1, 0, 0, 0, 1, 0};

        final byte[][] frameGrays = new byte[SIDE_FRAME_COUNT][SIZE];
        final byte[][] frameHsvs = new byte[SIDE_FRAME_COUNT][SIZE * CHANNELS];
        final int[] median = new int[SIZE];
        final int[] motionDiff = new int[SIZE];
        final double[] difference = new double[SIZE];
        final byte[] numeric = new byte[SIZE];
        final int[] histogram = new int[256];
        final byte[] mask = new byte[SIZE];
        final byte[] dilated = new byte[SIZE];
        final byte[] eroded = new byte[SIZE];
        final byte[] seen = new byte[SIZE];
        final byte[] covered = new byte[SIZE];
        final int[] queue = new int[SIZE];

        private double lastMaximumShift;
        private double lastMinimumResponse;
        private int lastActiveMotionPixels;

        private void ensureBaseMats() {
            if (bgrSource == null) bgrSource = new Mat(HEIGHT, WIDTH, CvType.CV_8UC3);
            if (grayMat == null) grayMat = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
        }

        private void ensureGeometryMats() {
            ensureBaseMats();
            if (geomBlurred == null) geomBlurred = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
            if (geomEdges == null) geomEdges = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
        }

        private void ensureExtractMats(CourtGeometry geometry) {
            ensureBaseMats();
            if (grayRoi == null) {
                grayRoi = grayMat.submat(new Rect(0, 0, WIDTH, CALIBRATION_HEIGHT));
            }
            if (hsvMat == null) hsvMat = new Mat(HEIGHT, WIDTH, CvType.CV_8UC3);
            if (mapX == null) {
                mapX = new Mat(HEIGHT, WIDTH, CvType.CV_32FC1);
                mapX.put(0, 0, REMAP_X);
            }
            if (mapY == null) mapY = new Mat(HEIGHT, WIDTH, CvType.CV_32FC1);
            double clampedNet = clamp(geometry.netYRatio, .2, .8);
            if (Double.doubleToLongBits(clampedNet) != Double.doubleToLongBits(cachedNetY)) {
                buildRemapY(clampedNet, remapYValues);
                mapY.put(0, 0, remapYValues);
                cachedNetY = clampedNet;
            }
            if (normalizedMats == null) {
                normalizedMats = new Mat[SIDE_FRAME_COUNT];
                for (int i = 0; i < SIDE_FRAME_COUNT; i++) {
                    normalizedMats[i] = new Mat(HEIGHT, WIDTH, CvType.CV_8UC3);
                }
            }
            if (blurMat == null) blurMat = new Mat(CALIBRATION_HEIGHT, WIDTH, CvType.CV_8UC1);
            if (refWindowedMat == null) {
                refWindowedMat = new Mat(CALIBRATION_HEIGHT, WIDTH, CvType.CV_32FC1);
            }
            if (windowedMat == null) {
                windowedMat = new Mat(CALIBRATION_HEIGHT, WIDTH, CvType.CV_32FC1);
            }
            if (emptyPhaseWindow == null) emptyPhaseWindow = new Mat();
            if (transformMat == null) transformMat = new Mat(2, 3, CvType.CV_64FC1);
            if (alignedMat == null) alignedMat = new Mat(HEIGHT, WIDTH, CvType.CV_8UC3);
        }

        double[] horizontalLineCandidate(byte[] frame) {
            if (frame.length != SIZE * CHANNELS) {
                throw new IllegalArgumentException("Invalid side-switch frame");
            }
            ensureGeometryMats();
            bgrSource.put(0, 0, frame);
            Imgproc.cvtColor(bgrSource, grayMat, Imgproc.COLOR_BGR2GRAY);
            Imgproc.GaussianBlur(grayMat, geomBlurred, BLUR_5X5, 0);
            Imgproc.Canny(geomBlurred, geomEdges, 45, 110);
            Mat lines = new Mat();
            try {
                Imgproc.HoughLinesP(
                        geomEdges, lines, 1, Math.PI / 180,
                        Math.max(24, WIDTH / 10), WIDTH * .32, WIDTH * .12
                );
                // An empty Hough result has no integer backing data; use the no-evidence fallback.
                if (lines.empty()) return null;
                int[] data = new int[(int) (lines.total() * lines.channels())];
                lines.get(0, 0, data);
                double[] best = null;
                for (int index = 0; index + 3 < data.length; index += 4) {
                    int x1 = data[index];
                    int y1 = data[index + 1];
                    int x2 = data[index + 2];
                    int y2 = data[index + 3];
                    double length = Math.hypot(x2 - x1, y2 - y1);
                    double coverage = (double) Math.abs(x2 - x1) / WIDTH;
                    double position = (double) (y1 + y2) / (2 * HEIGHT);
                    double slope = (double) Math.abs(y2 - y1) / Math.max(Math.abs(x2 - x1), 1);
                    if (position < .25 || position > .68 || slope > .08 || coverage < .3) continue;
                    double score = Math.min(1, coverage * (1 + .35 * position) + .1 * length / WIDTH);
                    if (best == null || score > best[1]) best = new double[]{position, score};
                }
                return best;
            } finally {
                lines.release();
            }
        }

        double[] extract(byte[][] beforeFrames, byte[][] afterFrames, CourtGeometry geometry) {
            if (beforeFrames.length != SIDE_FRAME_COUNT || afterFrames.length != SIDE_FRAME_COUNT) {
                throw new IllegalArgumentException("Side-switch comparisons require seven frames per side");
            }
            prepareSide(beforeFrames, geometry);
            BroadSummary beforeBroad = summarizeBroadInPlace();
            PlayerSummary beforePlayers = summarizePlayersInPlace();

            prepareSide(afterFrames, geometry);
            BroadSummary afterBroad = summarizeBroadInPlace();
            PlayerSummary afterPlayers = summarizePlayersInPlace();

            double[] broad = broadFeatures(beforeBroad, afterBroad);
            double[] result = playerFeatures(beforePlayers, afterPlayers, broad);
            if (result.length != 22) {
                throw new IllegalStateException("Side-switch visual feature contract changed");
            }
            for (double value : result) {
                if (!Double.isFinite(value)) {
                    throw new IllegalStateException("Side-switch visual feature contract changed");
                }
            }
            return result;
        }

        private void prepareSide(byte[][] frames, CourtGeometry geometry) {
            ensureExtractMats(geometry);
            for (int index = 0; index < SIDE_FRAME_COUNT; index++) {
                byte[] frame = frames[index];
                if (frame.length != SIZE * CHANNELS) {
                    throw new IllegalArgumentException("Invalid side-switch frame");
                }
                bgrSource.put(0, 0, frame);
                Imgproc.remap(
                        bgrSource, normalizedMats[index], mapX, mapY, Imgproc.INTER_LINEAR,
                        Core.BORDER_REPLICATE, ZERO_SCALAR
                );
            }

            int refIndex = SIDE_FRAME_COUNT / 2;
            Imgproc.cvtColor(normalizedMats[refIndex], grayMat, Imgproc.COLOR_BGR2GRAY);
            Imgproc.GaussianBlur(grayRoi, blurMat, BLUR_7X7, 0);
            hanningWindowedInto(blurMat, refWindowedMat);

            double maximumShift = 0;
            double minimumResponse = Double.POSITIVE_INFINITY;
            for (int index = 0; index < SIDE_FRAME_COUNT; index++) {
                Mat source = normalizedMats[index];
                Mat alignedSource;
                try {
                    if (index == refIndex) {
                        refWindowedMat.copyTo(windowedMat);
                    } else {
                        Imgproc.cvtColor(source, grayMat, Imgproc.COLOR_BGR2GRAY);
                        Imgproc.GaussianBlur(grayRoi, blurMat, BLUR_7X7, 0);
                        hanningWindowedInto(blurMat, windowedMat);
                    }
                    Point shift = Imgproc.phaseCorrelate(
                            refWindowedMat, windowedMat, emptyPhaseWindow, phaseResponse
                    );
                    double normalizedShift = Math.hypot(shift.x / WIDTH, shift.y / HEIGHT);
                    double finiteResponse = Double.isFinite(phaseResponse[0]) ? phaseResponse[0] : 0;
                    minimumResponse = Math.min(minimumResponse, finiteResponse);
                    if (Double.isFinite(normalizedShift) && finiteResponse >= .02 && normalizedShift <= .12) {
                        transformData[2] = -shift.x;
                        transformData[5] = -shift.y;
                        transformMat.put(0, 0, transformData);
                        Imgproc.warpAffine(
                                source, alignedMat, transformMat, FRAME_SIZE,
                                Imgproc.INTER_LINEAR, Core.BORDER_REFLECT, ZERO_SCALAR
                        );
                        maximumShift = Math.max(maximumShift, normalizedShift);
                        alignedSource = alignedMat;
                    } else {
                        alignedSource = source;
                    }
                } catch (RuntimeException ignored) {
                    minimumResponse = Math.min(minimumResponse, 0);
                    alignedSource = source;
                }
                Imgproc.cvtColor(alignedSource, grayMat, Imgproc.COLOR_BGR2GRAY);
                Imgproc.cvtColor(alignedSource, hsvMat, Imgproc.COLOR_BGR2HSV);
                grayMat.get(0, 0, frameGrays[index]);
                hsvMat.get(0, 0, frameHsvs[index]);
            }
            if (!Double.isFinite(minimumResponse)) minimumResponse = 0;
            lastMaximumShift = maximumShift;
            lastMinimumResponse = minimumResponse;
            lastActiveMotionPixels = computeMedianAndMotion7(frameGrays, median, motionDiff);
        }

        private void hanningWindowedInto(Mat blurSource, Mat target) {
            blurSource.get(0, 0, blurBytes);
            for (int i = 0; i < CALIBRATION_SIZE; i++) {
                windowValues[i] = (float) ((blurBytes[i] & 0xff) * HANNING_WINDOW[i]);
            }
            target.put(0, 0, windowValues);
        }

        BroadSummary summarizeBroadInPlace() {
            return summarizeBroadFromPrepared(
                    frameGrays, frameHsvs, median, motionDiff,
                    lastActiveMotionPixels, lastMaximumShift, lastMinimumResponse
            );
        }

        PlayerSummary summarizePlayersInPlace() {
            ArrayList<WeightedPalette> near = new ArrayList<>();
            ArrayList<WeightedPalette> far = new ArrayList<>();
            ArrayList<WeightedPalette> global = new ArrayList<>();
            double[] coverages = new double[SIDE_FRAME_COUNT];
            double[] counts = new double[SIDE_FRAME_COUNT];
            double nearSupport = 0;
            double farSupport = 0;
            for (int frameIndex = 0; frameIndex < SIDE_FRAME_COUNT; frameIndex++) {
                byte[] gray = frameGrays[frameIndex];
                byte[] hsv = frameHsvs[frameIndex];
                Arrays.fill(histogram, 0);
                for (int pixel = 0; pixel < SIZE; pixel++) {
                    int diff = Math.abs((gray[pixel] & 0xff) - median[pixel]);
                    difference[pixel] = DIV_255[diff];
                    int val = FLOOR_DIFF_255[diff];
                    numeric[pixel] = (byte) val;
                    histogram[val]++;
                }
                List<Box> boxes = proposalBoxesInPlace();
                Arrays.fill(covered, (byte) 0);
                int coveredPixels = 0;
                counts[frameIndex] = boxes.size();
                for (Box box : boxes) {
                    double[] bins = new double[52];
                    double support = 0;
                    double total = 0;
                    int yEnd = box.y + box.height;
                    int xEnd = box.x + box.width;
                    for (int y = box.y; y < yEnd; y++) {
                        int rowBase = y * WIDTH;
                        for (int x = box.x; x < xEnd; x++) {
                            int pixel = rowBase + x;
                            if (covered[pixel] == 0) {
                                covered[pixel] = 1;
                                coveredPixels++;
                            }
                            int offset = pixel * CHANNELS;
                            int satByte = hsv[offset + 1] & 0xff;
                            double saturation = DIV_255[satByte];
                            double weight = difference[pixel]
                                    + .15 * DIV_255[motionDiff[pixel]]
                                    + .01 * saturation;
                            support += weight;
                            if (weight <= 0) continue;
                            bins[HUE_BIN[hsv[offset] & 0xff] + (satByte >>> 6)] += weight;
                            bins[48 + ((hsv[offset + 2] & 0xff) >>> 6)] += weight;
                            total += weight * 2;
                        }
                    }
                    support = Math.max(support, 1e-8);
                    if (total < 1e-8) {
                        Arrays.fill(bins, 1.0 / bins.length);
                    } else {
                        for (int i = 0; i < bins.length; i++) bins[i] /= total;
                    }
                    double footY = (double) (box.y + box.height) / HEIGHT;
                    double nearProbability = 1 / (1 + Math.exp(-(footY - .63) / .06));
                    double farProbability = 1 - nearProbability;
                    if (nearProbability >= .08) {
                        double itemWeight = support * nearProbability;
                        near.add(new WeightedPalette(bins, itemWeight));
                        nearSupport += itemWeight;
                    }
                    if (farProbability >= .08) {
                        double itemWeight = support * farProbability;
                        far.add(new WeightedPalette(bins, itemWeight));
                        farSupport += itemWeight;
                    }
                    global.add(new WeightedPalette(bins, support));
                }
                coverages[frameIndex] = (double) coveredPixels / SIZE;
            }
            Palette nearPalette = pooledWeightedPalettes(near);
            Palette farPalette = pooledWeightedPalettes(far);
            Palette globalPalette = pooledWeightedPalettes(global);
            double totalSupport = Math.max(nearSupport + farSupport, 1e-12);
            return new PlayerSummary(
                    nearPalette.values, farPalette.values, globalPalette.values,
                    (nearPalette.instability + farPalette.instability) / 2,
                    mean(coverages), mean(counts),
                    nearSupport / totalSupport, farSupport / totalSupport
            );
        }

        private List<Box> proposalBoxesInPlace() {
            int threshold = Math.max(12, (int) Math.floor(histogramQuantile(histogram, SIZE, .94)));
            for (int index = 0; index < SIZE; index++) {
                mask[index] = (byte) ((numeric[index] & 0xff) >= threshold ? 1 : 0);
            }
            closeMaskInto(mask, dilated, eroded);
            List<Box> rawBoxes = componentsInPlace(eroded);
            ArrayList<ScoredBox> candidates = new ArrayList<>(rawBoxes.size());
            for (Box box : rawBoxes) {
                int bottom = box.y + box.height;
                double aspect = (double) box.height / Math.max(box.width, 1);
                if (box.area < 10 || box.area > SIZE * .035 || box.width < 2 || box.height < 4
                        || box.width > WIDTH * .18 || box.height > HEIGHT * .48
                        || aspect < .45 || aspect > 5.5 || bottom < HEIGHT * .35 || box.y > HEIGHT * .95) {
                    continue;
                }
                int padX = Math.max(1, Math.round(box.width * .18f));
                int padY = Math.max(1, Math.round(box.height * .1f));
                int x = Math.max(0, box.x - padX);
                int y = Math.max(0, box.y - padY);
                int right = Math.min(WIDTH, box.x + box.width + padX);
                int lower = Math.min(HEIGHT, bottom + padY);
                Box expanded = new Box(x, y, right - x, lower - y, box.area);
                double factor = .5 + (double) lower / HEIGHT;
                double score = box.area * (factor * factor) * Math.min(aspect, 2.5);
                candidates.add(new ScoredBox(expanded, score));
            }
            candidates.sort(Comparator.comparingDouble(ScoredBox::score).reversed());
            ArrayList<Box> selected = new ArrayList<>(6);
            for (ScoredBox candidate : candidates) {
                boolean disjoint = true;
                for (int i = 0; i < selected.size(); i++) {
                    if (iou(candidate.box, selected.get(i)) >= .35) {
                        disjoint = false;
                        break;
                    }
                }
                if (disjoint) {
                    selected.add(candidate.box);
                    if (selected.size() == 6) break;
                }
            }
            return selected;
        }

        private List<Box> componentsInPlace(byte[] binaryMask) {
            Arrays.fill(seen, (byte) 0);
            ArrayList<Box> result = new ArrayList<>();
            for (int origin = 0; origin < SIZE; origin++) {
                if (binaryMask[origin] == 0 || seen[origin] != 0) continue;
                int head = 0;
                int tail = 0;
                int minX = WIDTH;
                int maxX = 0;
                int minY = HEIGHT;
                int maxY = 0;
                queue[tail++] = origin;
                seen[origin] = 1;
                while (head < tail) {
                    int pixel = queue[head++];
                    int y = pixel / WIDTH;
                    int x = pixel - y * WIDTH;
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                    int ny0 = y > 0 ? y - 1 : 0;
                    int ny1 = y + 1 < HEIGHT ? y + 1 : HEIGHT - 1;
                    int nx0 = x > 0 ? x - 1 : 0;
                    int nx1 = x + 1 < WIDTH ? x + 1 : WIDTH - 1;
                    for (int nextY = ny0; nextY <= ny1; nextY++) {
                        int rowOffset = nextY * WIDTH;
                        for (int nextX = nx0; nextX <= nx1; nextX++) {
                            if (nextX == x && nextY == y) continue;
                            int next = rowOffset + nextX;
                            if (binaryMask[next] != 0 && seen[next] == 0) {
                                seen[next] = 1;
                                queue[tail++] = next;
                            }
                        }
                    }
                }
                result.add(new Box(minX, minY, maxX - minX + 1, maxY - minY + 1, tail));
            }
            return result;
        }

        @Override
        public void close() {
            // Release submat header before parent grayMat.
            if (grayRoi != null) { grayRoi.release(); grayRoi = null; }
            if (bgrSource != null) { bgrSource.release(); bgrSource = null; }
            if (grayMat != null) { grayMat.release(); grayMat = null; }
            if (geomBlurred != null) { geomBlurred.release(); geomBlurred = null; }
            if (geomEdges != null) { geomEdges.release(); geomEdges = null; }
            if (hsvMat != null) { hsvMat.release(); hsvMat = null; }
            if (mapX != null) { mapX.release(); mapX = null; }
            if (mapY != null) { mapY.release(); mapY = null; }
            if (normalizedMats != null) {
                for (int i = 0; i < normalizedMats.length; i++) {
                    if (normalizedMats[i] != null) {
                        normalizedMats[i].release();
                        normalizedMats[i] = null;
                    }
                }
                normalizedMats = null;
            }
            if (blurMat != null) { blurMat.release(); blurMat = null; }
            if (refWindowedMat != null) { refWindowedMat.release(); refWindowedMat = null; }
            if (windowedMat != null) { windowedMat.release(); windowedMat = null; }
            if (emptyPhaseWindow != null) { emptyPhaseWindow.release(); emptyPhaseWindow = null; }
            if (transformMat != null) { transformMat.release(); transformMat = null; }
            if (alignedMat != null) { alignedMat.release(); alignedMat = null; }
            cachedNetY = Double.NaN;
        }
    }

    private SideSwitchFeatureExtractor() {}

    static CourtGeometry estimateCourtGeometry(byte[][] frames) {
        if (frames.length == 0) return new CourtGeometry(.5, 0);
        double[][] perFrame = new double[frames.length][];
        try (Session session = new Session()) {
            for (int i = 0; i < frames.length; i++) {
                perFrame[i] = session.horizontalLineCandidate(frames[i]);
            }
        }
        return aggregateCourtGeometry(perFrame, frames.length);
    }

    static CourtGeometry aggregateCourtGeometry(double[][] perFrameCandidates, int totalFrames) {
        int count = 0;
        for (double[] candidate : perFrameCandidates) {
            if (candidate != null) count++;
        }
        if (count == 0 || totalFrames <= 0) return new CourtGeometry(.5, 0);
        double[] positions = new double[count];
        double[] scores = new double[count];
        int cursor = 0;
        for (double[] candidate : perFrameCandidates) {
            if (candidate != null) {
                positions[cursor] = candidate[0];
                scores[cursor] = candidate[1];
                cursor++;
            }
        }
        double initialCenter = quantile(positions, .5);
        double[] deviations = new double[count];
        for (int i = 0; i < count; i++) {
            deviations[i] = Math.abs(positions[i] - initialCenter);
        }
        double dispersion = quantile(deviations, .5);
        double cutoff = Math.max(.035, dispersion * 2.5);
        double weighted = 0;
        double weight = 0;
        for (int index = 0; index < count; index++) {
            if (deviations[index] <= cutoff) {
                weighted += positions[index] * scores[index];
                weight += scores[index];
            }
        }
        double center = weight > 0 ? weighted / weight : initialCenter;
        return new CourtGeometry(
                clamp(center, .25, .68),
                clamp((double) count / totalFrames * Math.max(0, 1 - dispersion / .1), 0, 1)
        );
    }

    static double[] extract(byte[][] beforeFrames, byte[][] afterFrames, CourtGeometry geometry) {
        try (Session session = new Session()) {
            return session.extract(beforeFrames, afterFrames, geometry);
        }
    }

    /**
     * Computes per-pixel median and max-minus-min across 7 grayscale frames using an optimal
     * 16-comparator 7-element sorting network (zero allocations, 100% bit-exact).
     *
     * @return count of pixels where {@code motionDiff[pixel] > 10} (equivalent to {@code motion > 10 / 255.0}).
     */
    static int computeMedianAndMotion7(byte[][] grays, int[] medianOut, int[] motionDiffOut) {
        byte[] g0 = grays[0];
        byte[] g1 = grays[1];
        byte[] g2 = grays[2];
        byte[] g3 = grays[3];
        byte[] g4 = grays[4];
        byte[] g5 = grays[5];
        byte[] g6 = grays[6];
        int active = 0;
        for (int pixel = 0; pixel < SIZE; pixel++) {
            int v0 = g0[pixel] & 0xff;
            int v1 = g1[pixel] & 0xff;
            int v2 = g2[pixel] & 0xff;
            int v3 = g3[pixel] & 0xff;
            int v4 = g4[pixel] & 0xff;
            int v5 = g5[pixel] & 0xff;
            int v6 = g6[pixel] & 0xff;
            int t;
            if (v1 > v2) { t = v1; v1 = v2; v2 = t; }
            if (v3 > v4) { t = v3; v3 = v4; v4 = t; }
            if (v5 > v6) { t = v5; v5 = v6; v6 = t; }
            if (v0 > v2) { t = v0; v0 = v2; v2 = t; }
            if (v3 > v5) { t = v3; v3 = v5; v5 = t; }
            if (v4 > v6) { t = v4; v4 = v6; v6 = t; }
            if (v0 > v1) { t = v0; v0 = v1; v1 = t; }
            if (v4 > v5) { t = v4; v4 = v5; v5 = t; }
            if (v2 > v6) { t = v2; v2 = v6; v6 = t; }
            if (v0 > v4) { t = v0; v0 = v4; v4 = t; }
            if (v1 > v5) { t = v1; v1 = v5; v5 = t; }
            if (v0 > v3) { t = v0; v0 = v3; v3 = t; }
            if (v2 > v5) { t = v2; v2 = v5; v5 = t; }
            if (v1 > v3) { t = v1; v1 = v3; v3 = t; }
            if (v2 > v4) { t = v2; v2 = v4; v4 = t; }
            if (v2 > v3) { t = v2; v2 = v3; v3 = t; }
            medianOut[pixel] = v3;
            int diff = v6 - v0;
            motionDiffOut[pixel] = diff;
            if (diff > 10) active++;
        }
        return active;
    }

    /**
     * Single-pass accumulation of all 5 broad regions (broadFar, broadNear, tightFar, tightNear,
     * global) per frame, computing pixel weights once instead of 5 times (100% bit-exact).
     */
    static BroadSummary summarizeBroadFromPrepared(
            byte[][] frameGrays,
            byte[][] frameHsvs,
            int[] median,
            int[] motionDiff,
            int activeMotionPixels,
            double maximumShift,
            double minimumResponse
    ) {
        int frameCount = frameGrays.length;
        double[][] broadFarPalettes = new double[frameCount][];
        double[][] broadNearPalettes = new double[frameCount][];
        double[][] tightFarPalettes = new double[frameCount][];
        double[][] tightNearPalettes = new double[frameCount][];
        double[][] globalPalettes = new double[frameCount][];

        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++) {
            byte[] gray = frameGrays[frameIndex];
            byte[] hsv = frameHsvs[frameIndex];
            double[] bfBins = new double[52];
            double[] bnBins = new double[52];
            double[] tfBins = new double[52];
            double[] tnBins = new double[52];
            double[] glBins = new double[52];
            double bfTotal = 0;
            double bnTotal = 0;
            double tfTotal = 0;
            double tnTotal = 0;
            double glTotal = 0;

            for (int y = GLOBAL_TOP; y < GLOBAL_BOTTOM; y++) {
                boolean inBroadFar = y >= BROAD_FAR_TOP && y < BROAD_FAR_BOTTOM;
                boolean inBroadNear = y >= BROAD_NEAR_TOP && y < BROAD_NEAR_BOTTOM;
                boolean inTightFar = y >= TIGHT_FAR_TOP && y < TIGHT_FAR_BOTTOM;
                boolean inTightNear = y >= TIGHT_NEAR_TOP && y < TIGHT_NEAR_BOTTOM;
                int rowBase = y * WIDTH;
                for (int x = BROAD_LEFT; x < BROAD_RIGHT; x++) {
                    int pixel = rowBase + x;
                    int diff = Math.abs((gray[pixel] & 0xff) - median[pixel]);
                    double weight = BROAD_DIFF_TERM[diff] + BROAD_MOTION_TERM[motionDiff[pixel]];
                    if (weight <= 0) continue;
                    int offset = pixel * CHANNELS;
                    int hueSatBin = HUE_BIN[hsv[offset] & 0xff] + ((hsv[offset + 1] & 0xff) >>> 6);
                    int valBin = 48 + ((hsv[offset + 2] & 0xff) >>> 6);
                    double twoWeight = weight * 2;
                    glBins[hueSatBin] += weight;
                    glBins[valBin] += weight;
                    glTotal += twoWeight;
                    if (inBroadFar) {
                        bfBins[hueSatBin] += weight;
                        bfBins[valBin] += weight;
                        bfTotal += twoWeight;
                    }
                    if (inBroadNear) {
                        bnBins[hueSatBin] += weight;
                        bnBins[valBin] += weight;
                        bnTotal += twoWeight;
                    }
                    if (inTightFar) {
                        tfBins[hueSatBin] += weight;
                        tfBins[valBin] += weight;
                        tfTotal += twoWeight;
                    }
                    if (inTightNear) {
                        tnBins[hueSatBin] += weight;
                        tnBins[valBin] += weight;
                        tnTotal += twoWeight;
                    }
                }
            }
            broadFarPalettes[frameIndex] = finalizeBroadPalette(
                    bfBins, bfTotal, hsv, BROAD_LEFT, BROAD_FAR_TOP, BROAD_RIGHT, BROAD_FAR_BOTTOM
            );
            broadNearPalettes[frameIndex] = finalizeBroadPalette(
                    bnBins, bnTotal, hsv, BROAD_LEFT, BROAD_NEAR_TOP, BROAD_RIGHT, BROAD_NEAR_BOTTOM
            );
            tightFarPalettes[frameIndex] = finalizeBroadPalette(
                    tfBins, tfTotal, hsv, BROAD_LEFT, TIGHT_FAR_TOP, BROAD_RIGHT, TIGHT_FAR_BOTTOM
            );
            tightNearPalettes[frameIndex] = finalizeBroadPalette(
                    tnBins, tnTotal, hsv, BROAD_LEFT, TIGHT_NEAR_TOP, BROAD_RIGHT, TIGHT_NEAR_BOTTOM
            );
            globalPalettes[frameIndex] = finalizeBroadPalette(
                    glBins, glTotal, hsv, BROAD_LEFT, GLOBAL_TOP, BROAD_RIGHT, GLOBAL_BOTTOM
            );
        }

        Palette broadFar = finalizeRegionPalette(broadFarPalettes);
        Palette broadNear = finalizeRegionPalette(broadNearPalettes);
        Palette tightFar = finalizeRegionPalette(tightFarPalettes);
        Palette tightNear = finalizeRegionPalette(tightNearPalettes);
        Palette global = finalizeRegionPalette(globalPalettes);

        return new BroadSummary(
                new PaletteSummary(
                        broadNear.values, broadFar.values,
                        (broadNear.instability + broadFar.instability) / 2
                ),
                new PaletteSummary(
                        tightNear.values, tightFar.values,
                        (tightNear.instability + tightFar.instability) / 2
                ),
                global.values,
                (double) activeMotionPixels / SIZE,
                maximumShift,
                minimumResponse
        );
    }

    private static double[] finalizeBroadPalette(
            double[] bins, double total, byte[] hsv, int left, int top, int right, int bottom
    ) {
        if (total < 1e-8) {
            return uniformPalette(hsv, left, top, right, bottom);
        }
        for (int index = 0; index < bins.length; index++) bins[index] /= total;
        return bins;
    }

    private static double[] uniformPalette(byte[] hsv, int left, int top, int right, int bottom) {
        double[] bins = new double[52];
        int count = (bottom - top) * (right - left);
        if (count <= 0) {
            Arrays.fill(bins, 1.0 / bins.length);
            return bins;
        }
        for (int y = top; y < bottom; y++) {
            int rowBase = y * WIDTH;
            for (int x = left; x < right; x++) {
                int offset = (rowBase + x) * CHANNELS;
                bins[HUE_BIN[hsv[offset] & 0xff] + ((hsv[offset + 1] & 0xff) >>> 6)] += 1.0;
                bins[48 + ((hsv[offset + 2] & 0xff) >>> 6)] += 1.0;
            }
        }
        double total = count * 2.0;
        for (int index = 0; index < bins.length; index++) bins[index] /= total;
        return bins;
    }

    private static Palette finalizeRegionPalette(double[][] palettes) {
        double[] palette = normalizedAverageUnweighted(palettes);
        double[] differences = new double[palettes.length];
        for (int index = 0; index < palettes.length; index++) {
            differences[index] = hellinger(palettes[index], palette);
        }
        return new Palette(palette, quantileInPlace(differences, differences.length, .5));
    }

    private static double[] normalizedAverageUnweighted(double[][] values) {
        if (values.length == 0) {
            double[] uniform = new double[52];
            Arrays.fill(uniform, 1.0 / uniform.length);
            return uniform;
        }
        int length = values[0].length;
        double[] output = new double[length];
        double weightTotal = values.length;
        for (double[] row : values) {
            for (int index = 0; index < length; index++) {
                output[index] += row[index];
            }
        }
        double denom = Math.max(weightTotal, 1e-12);
        double total = 0;
        for (int index = 0; index < length; index++) {
            output[index] /= denom;
            total += output[index];
        }
        double norm = Math.max(total, 1e-12);
        for (int index = 0; index < length; index++) output[index] /= norm;
        return output;
    }

    private static Palette pooledWeightedPalettes(List<WeightedPalette> values) {
        if (values.isEmpty()) {
            double[] uniform = new double[52];
            Arrays.fill(uniform, 1.0 / uniform.length);
            return new Palette(uniform, 0);
        }
        int length = values.get(0).palette.length;
        double[] palette = new double[length];
        double weightTotal = 0;
        for (int row = 0; row < values.size(); row++) {
            WeightedPalette item = values.get(row);
            double weight = item.weight;
            weightTotal += weight;
            double[] p = item.palette;
            for (int index = 0; index < length; index++) {
                palette[index] += p[index] * weight;
            }
        }
        double denom = Math.max(weightTotal, 1e-12);
        double total = 0;
        for (int index = 0; index < length; index++) {
            palette[index] /= denom;
            total += palette[index];
        }
        double norm = Math.max(total, 1e-12);
        for (int index = 0; index < length; index++) palette[index] /= norm;

        double[] differences = new double[values.size()];
        for (int row = 0; row < values.size(); row++) {
            differences[row] = hellinger(values.get(row).palette, palette);
        }
        return new Palette(palette, quantileInPlace(differences, differences.length, .5));
    }

    static void closeMaskInto(byte[] mask, byte[] dilated, byte[] eroded) {
        // Dilate with 4-connected plus-shaped structuring element.
        // Top row (y = 0)
        dilated[0] = (byte) (mask[0] | mask[1] | mask[WIDTH]);
        for (int x = 1; x < WIDTH - 1; x++) {
            dilated[x] = (byte) (mask[x] | mask[x - 1] | mask[x + 1] | mask[x + WIDTH]);
        }
        dilated[WIDTH - 1] = (byte) (mask[WIDTH - 1] | mask[WIDTH - 2] | mask[2 * WIDTH - 1]);

        // Interior rows (1 <= y <= HEIGHT - 2)
        for (int y = 1; y < HEIGHT - 1; y++) {
            int row = y * WIDTH;
            dilated[row] = (byte) (mask[row] | mask[row + 1] | mask[row - WIDTH] | mask[row + WIDTH]);
            for (int x = 1; x < WIDTH - 1; x++) {
                int p = row + x;
                dilated[p] = (byte) (mask[p] | mask[p - 1] | mask[p + 1] | mask[p - WIDTH] | mask[p + WIDTH]);
            }
            int last = row + WIDTH - 1;
            dilated[last] = (byte) (mask[last] | mask[last - 1] | mask[last - WIDTH] | mask[last + WIDTH]);
        }

        // Bottom row (y = HEIGHT - 1)
        int bottomRow = (HEIGHT - 1) * WIDTH;
        dilated[bottomRow] = (byte) (mask[bottomRow] | mask[bottomRow + 1] | mask[bottomRow - WIDTH]);
        for (int x = 1; x < WIDTH - 1; x++) {
            int p = bottomRow + x;
            dilated[p] = (byte) (mask[p] | mask[p - 1] | mask[p + 1] | mask[p - WIDTH]);
        }
        int bottomLast = bottomRow + WIDTH - 1;
        dilated[bottomLast] = (byte) (mask[bottomLast] | mask[bottomLast - 1] | mask[bottomLast - WIDTH]);

        // Erode with 4-connected plus-shaped structuring element.
        // Out-of-bounds neighbors count as 0, so the 1-pixel image border is always 0.
        Arrays.fill(eroded, 0, WIDTH, (byte) 0);
        Arrays.fill(eroded, bottomRow, SIZE, (byte) 0);
        for (int y = 1; y < HEIGHT - 1; y++) {
            int row = y * WIDTH;
            eroded[row] = 0;
            for (int x = 1; x < WIDTH - 1; x++) {
                int p = row + x;
                eroded[p] = (byte) (dilated[p] & dilated[p - 1] & dilated[p + 1]
                        & dilated[p - WIDTH] & dilated[p + WIDTH]);
            }
            eroded[row + WIDTH - 1] = 0;
        }
    }

    static double histogramQuantile(int[] histogram, int count, double probability) {
        if (count == 0) return 0;
        double position = (count - 1) * clamp(probability, 0, 1);
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        int cumulative = 0;
        int lowerVal = -1;
        int upperVal = 0;
        for (int value = 0; value < 256; value++) {
            cumulative += histogram[value];
            if (lowerVal == -1 && cumulative > lower) {
                lowerVal = value;
            }
            if (cumulative > upper) {
                upperVal = value;
                break;
            }
        }
        if (lower == upper) return lowerVal;
        return lowerVal * (upper - position) + upperVal * (position - lower);
    }

    static double[] broadFeatures(BroadSummary before, BroadSummary after) {
        double[] broad = assignment(before.broad, after.broad);
        double[] tight = assignment(before.tight, after.tight);
        return new double[]{
                broad[0],
                tight[0],
                (broad[2] + tight[2]) / 2,
                hellinger(before.global, after.global),
                Math.max(before.maximumCameraShift, after.maximumCameraShift),
                Math.min(before.minimumAlignmentResponse, after.minimumAlignmentResponse),
        };
    }

    static double[] playerFeatures(PlayerSummary before, PlayerSummary after, double[] v4) {
        double same = (hellinger(before.near, after.near) + hellinger(before.far, after.far)) / 2;
        double swapped = (hellinger(before.near, after.far) + hellinger(before.far, after.near)) / 2;
        double[] beforeOrientation = subtract(before.near, before.far);
        double[] afterOrientation = subtract(after.near, after.far);
        double beforeSeparation = hellinger(before.near, before.far);
        double afterSeparation = hellinger(after.near, after.far);
        return new double[]{
                v4[0], v4[1], v4[2], v4[3], v4[4], v4[5],
                same, swapped, same - swapped, -cosine(beforeOrientation, afterOrientation),
                Math.min(beforeSeparation, afterSeparation),
                Math.abs(beforeSeparation - afterSeparation),
                before.instability, after.instability,
                hellinger(before.global, after.global),
                Math.min(before.proposalCoverage, after.proposalCoverage),
                Math.abs(before.proposalCoverage - after.proposalCoverage),
                Math.min(before.proposalCount, after.proposalCount),
                Math.abs(before.proposalCount - after.proposalCount),
                Math.min(before.nearSupport, after.nearSupport),
                Math.min(before.farSupport, after.farSupport),
                Math.abs(Math.abs(before.nearSupport - before.farSupport)
                        - Math.abs(after.nearSupport - after.farSupport)),
        };
    }

    private static double[] assignment(PaletteSummary before, PaletteSummary after) {
        double same = (hellinger(before.near, after.near) + hellinger(before.far, after.far)) / 2;
        double swapped = (hellinger(before.near, after.far) + hellinger(before.far, after.near)) / 2;
        double[] beforeOrientation = subtract(before.near, before.far);
        double[] afterOrientation = subtract(after.near, after.far);
        return new double[]{same, swapped, same - swapped, -cosine(beforeOrientation, afterOrientation)};
    }

    private static double iou(Box first, Box second) {
        int width = Math.max(0, Math.min(first.x + first.width, second.x + second.width)
                - Math.max(first.x, second.x));
        int height = Math.max(0, Math.min(first.y + first.height, second.y + second.height)
                - Math.max(first.y, second.y));
        int intersection = width * height;
        int union = first.width * first.height + second.width * second.height - intersection;
        return union == 0 ? 0 : (double) intersection / union;
    }

    private static double[] subtract(double[] left, double[] right) {
        double[] result = new double[left.length];
        for (int index = 0; index < result.length; index++) result[index] = left[index] - right[index];
        return result;
    }

    private static double hellinger(double[] left, double[] right) {
        double total = 0;
        for (int index = 0; index < left.length; index++) {
            double diff = Math.sqrt(Math.max(left[index], 0)) - Math.sqrt(Math.max(right[index], 0));
            total += diff * diff;
        }
        return Math.sqrt(total) / Math.sqrt(2);
    }

    private static double cosine(double[] left, double[] right) {
        double dot = 0;
        double leftNorm = 0;
        double rightNorm = 0;
        for (int index = 0; index < left.length; index++) {
            dot += left[index] * right[index];
            leftNorm += left[index] * left[index];
            rightNorm += right[index] * right[index];
        }
        double denominator = Math.sqrt(leftNorm * rightNorm);
        return denominator > 1e-12 ? dot / denominator : 0;
    }

    static double quantile(double[] values, double probability) {
        if (values.length == 0) return 0;
        return quantileInPlace(values.clone(), values.length, probability);
    }

    /**
     * Exact O(N) quickselect quantile matching {@code Arrays.sort} + linear interpolation bit-for-bit.
     * Mutates {@code values[0..length-1]} in place.
     */
    static double quantileInPlace(double[] values, int length, double probability) {
        if (length == 0) return 0;
        if (length == 1) return values[0];
        double position = (length - 1) * clamp(probability, 0, 1);
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        int equalEnd = quickSelect3Way(values, 0, length - 1, lower);
        double lowerVal = values[lower];
        if (lower == upper) return lowerVal;
        double upperVal;
        if (upper <= equalEnd) {
            upperVal = lowerVal;
        } else {
            upperVal = values[upper];
            for (int i = upper + 1; i < length; i++) {
                if (values[i] < upperVal) upperVal = values[i];
            }
        }
        return lowerVal * (upper - position) + upperVal * (position - lower);
    }

    private static int quickSelect3Way(double[] a, int left, int right, int k) {
        while (right - left > 16) {
            int mid = (left + right) >>> 1;
            if (a[mid] < a[left]) swap(a, left, mid);
            if (a[right] < a[left]) swap(a, left, right);
            if (a[right] < a[mid]) swap(a, mid, right);
            double pivot = a[mid];
            int lt = left;
            int i = left;
            int gt = right;
            while (i <= gt) {
                double v = a[i];
                if (v < pivot) {
                    a[i] = a[lt];
                    a[lt] = v;
                    lt++;
                    i++;
                } else if (v > pivot) {
                    a[i] = a[gt];
                    a[gt] = v;
                    gt--;
                } else {
                    i++;
                }
            }
            if (k < lt) {
                right = lt - 1;
            } else if (k > gt) {
                left = gt + 1;
            } else {
                return gt;
            }
        }
        for (int i = left + 1; i <= right; i++) {
            double v = a[i];
            int j = i - 1;
            while (j >= left && a[j] > v) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = v;
        }
        return k;
    }

    private static void swap(double[] a, int i, int j) {
        double tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }

    static double[] hanningWindow() {
        return HANNING_WINDOW;
    }

    static float[] remapX() {
        return REMAP_X;
    }

    static void buildRemapY(double clampedNetY, float[] target) {
        double heightDenom = Math.max(HEIGHT - 1, 1);
        for (int y = 0; y < HEIGHT; y++) {
            double outputY = (double) y / heightDenom;
            double sourceY = outputY <= CANONICAL_NET_Y
                    ? outputY * clampedNetY / CANONICAL_NET_Y
                    : clampedNetY + (outputY - CANONICAL_NET_Y) * (1 - clampedNetY) / (1 - CANONICAL_NET_Y);
            float mappedY = (float) (sourceY * (HEIGHT - 1));
            Arrays.fill(target, y * WIDTH, (y + 1) * WIDTH, mappedY);
        }
    }

    private static double[] createHanningWindow() {
        double[] window = new double[CALIBRATION_SIZE];
        for (int y = 0; y < CALIBRATION_HEIGHT; y++) {
            double vertical = CALIBRATION_HEIGHT <= 1 ? 1
                    : .5 * (1 - Math.cos(2 * Math.PI * y / (CALIBRATION_HEIGHT - 1)));
            for (int x = 0; x < WIDTH; x++) {
                double horizontal = WIDTH <= 1 ? 1
                        : .5 * (1 - Math.cos(2 * Math.PI * x / (WIDTH - 1)));
                window[y * WIDTH + x] = Math.sqrt(vertical * horizontal);
            }
        }
        return window;
    }

    private static float[] createRemapX() {
        float[] values = new float[SIZE];
        for (int y = 0; y < HEIGHT; y++) {
            int rowBase = y * WIDTH;
            for (int x = 0; x < WIDTH; x++) {
                values[rowBase + x] = x;
            }
        }
        return values;
    }

    private static double mean(double[] values) {
        return values.length == 0 ? 0 : Arrays.stream(values).average().orElse(0);
    }

    private static double clamp(double value, double minimum, double maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }
}
