package com.volleycut.nativeanalysis;

import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.video.Video;

import java.util.Arrays;

/** Exact native port of the frozen SERVSIDE237-FLIGHT raw feature contract. */
final class ServingSideFeatureExtractor {
    private static final int WIDTH = ServingSideModelsKt.SERVING_SIDE_WIDTH;
    private static final int HEIGHT = ServingSideModelsKt.SERVING_SIDE_HEIGHT;
    private static final int SIZE = WIDTH * HEIGHT;
    private static final int GRID_ROWS = 4;
    private static final int GRID_COLUMNS = 6;
    private static final int COURT_BAND = Math.max(1, Math.round(HEIGHT * .32f));
    private static final int AFFINE_STRIDE = Math.max(1, Math.min(WIDTH, HEIGHT) / 24);
    private static final int AFFINE_SAMPLE_COUNT =
            ((HEIGHT + AFFINE_STRIDE - 1) / AFFINE_STRIDE)
                    * ((WIDTH + AFFINE_STRIDE - 1) / AFFINE_STRIDE);
    private static final double LOG_SIZE = Math.max(Math.log(SIZE), 1);
    private static final double FLIGHT_DIAGONAL = Math.hypot(HEIGHT, WIDTH);
    private static final double COURT_DIAGONAL = Math.hypot(COURT_BAND, WIDTH);
    private static final double SMALL_COMPONENT_THRESHOLD = Math.max(4, SIZE * .0025);

    private static final int[][][] COURT_PHASE_PAIRS = {
            {{0, 1}, {1, 2}},
            {{2, 3}, {3, 4}, {4, 5}},
            {{5, 6}, {6, 7}},
    };

    private static final int[][] FLIGHT_PHASE_INDICES = {
            {0, 1, 2},
            {3, 4, 5},
            {6, 7},
    };

    // Indices in flightGlobalStatistics for:
    // centroidY, spreadY, entropy, flowY, divergence, bottomMinusTop,
    // smallComponentEnergyFraction, smallComponentCentroidY, smallComponentFlowY
    private static final int[] FLIGHT_TRAJECTORY_INDICES = {3, 5, 6, 9, 10, 11, 12, 13, 14};

    private static final double[] NORM_X = new double[WIDTH];
    private static final double[] NORM_Y = new double[HEIGHT];

    static {
        double widthDenom = Math.max(WIDTH - 1, 1);
        for (int x = 0; x < WIDTH; x++) {
            NORM_X[x] = x / widthDenom;
        }
        double heightDenom = Math.max(HEIGHT - 1, 1);
        for (int y = 0; y < HEIGHT; y++) {
            NORM_Y[y] = y / heightDenom;
        }
    }

    /**
     * Per-worker reusable OpenCV Mat and primitive scratch session.
     * Not thread-safe; each worker thread must own its own instance and close it in a finally block.
     */
    static final class Session implements AutoCloseable {
        private Mat beforeMat;
        private Mat afterMat;
        private Mat flowMat;
        private Mat morphSrc;
        private Mat morphDst;
        private Mat morphKernel;

        final float[] flowValues = new float[SIZE * 2];
        final double[] xValues = new double[SIZE];
        final double[] yValues = new double[SIZE];
        final float[] residual = new float[SIZE * 2];
        final double[] magnitude = new double[SIZE];
        final double[] quantileScratch = new double[SIZE];
        final byte[] active = new byte[SIZE];
        final byte[] opened = new byte[SIZE];
        final byte[] localActive = new byte[WIDTH * COURT_BAND];
        final double[] localMagnitudes = new double[WIDTH * COURT_BAND];
        final double[] flowX = new double[SIZE];
        final double[] flowY = new double[SIZE];
        final double[] energy = new double[SIZE];
        final double[] sampleResiduals = new double[AFFINE_SAMPLE_COUNT];
        final double[] sampleResidualsScratch = new double[AFFINE_SAMPLE_COUNT];
        final byte[] retained = new byte[AFFINE_SAMPLE_COUNT];
        final int[] ccLabels = new int[SIZE];
        final int[] ccQueue = new int[SIZE];
        int[] ccAreas = new int[256];
        double[] ccCentroidX = new double[256];
        double[] ccCentroidY = new double[256];
        boolean[] ccIsSmall = new boolean[256];
        int ccCount;

        private void ensureFlowMats() {
            if (beforeMat == null) beforeMat = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
            if (afterMat == null) afterMat = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
            if (flowMat == null) flowMat = new Mat(HEIGHT, WIDTH, CvType.CV_32FC2);
        }

        private void ensureMorphMats() {
            if (morphSrc == null) morphSrc = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
            if (morphDst == null) morphDst = new Mat(HEIGHT, WIDTH, CvType.CV_8UC1);
            if (morphKernel == null) {
                morphKernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
            }
        }

        private void ensureComponentCapacity(int count) {
            if (count <= ccAreas.length) return;
            int next = Math.max(count, ccAreas.length * 2);
            ccAreas = Arrays.copyOf(ccAreas, next);
            ccCentroidX = Arrays.copyOf(ccCentroidX, next);
            ccCentroidY = Arrays.copyOf(ccCentroidY, next);
        }

        private boolean[] ensureSmallLabels(int count) {
            if (count > ccIsSmall.length) {
                ccIsSmall = new boolean[Math.max(count, ccIsSmall.length * 2)];
            }
            return ccIsSmall;
        }

        double[] extract(byte[][] courtFrames, byte[][] flightFrames) {
            double[] result = new double[ServingSideModelsKt.SERVING_SIDE_FEATURE_COLUMNS];
            extractCourtFlowRawFeaturesInto(courtFrames, result, 0);
            extractFlightRawFeaturesInto(flightFrames, result, 82);
            return result;
        }

        double[] extractCourtFlowRawFeatures(byte[][] frames) {
            double[] result = new double[82];
            extractCourtFlowRawFeaturesInto(frames, result, 0);
            return result;
        }

        double[] extractFlightRawFeatures(byte[][] frames) {
            double[] result = new double[155];
            extractFlightRawFeaturesInto(frames, result, 0);
            return result;
        }

        private void extractCourtFlowRawFeaturesInto(byte[][] frames, double[] output, int offset) {
            if (frames.length != 8) {
                throw new IllegalArgumentException(
                        "Court-flow extraction requires eight ordered frames"
                );
            }
            double[][][] phases = new double[3][2][9];
            double[] zoneScratch = new double[9];
            for (int phase = 0; phase < COURT_PHASE_PAIRS.length; phase++) {
                int[][] pairs = COURT_PHASE_PAIRS[phase];
                double[] nearMean = phases[phase][0];
                double[] farMean = phases[phase][1];
                for (int[] pair : pairs) {
                    computeFlowIntoBuffer(
                            frames[pair[0]], frames[pair[1]],
                            .5, 2, 13, 2, 5, 1.1, 0
                    );
                    processCourtFlowPair(flowValues, nearMean, farMean, zoneScratch);
                }
                double count = pairs.length;
                for (int i = 0; i < 9; i++) {
                    nearMean[i] /= count;
                    farMean[i] /= count;
                }
            }
            assembleCourtFlowFeatures(phases, output, offset);
        }

        void processCourtFlowPair(
                float[] flow,
                double[] nearAccumulator,
                double[] farAccumulator,
                double[] zoneScratch
        ) {
            for (int i = 0; i < SIZE; i++) {
                xValues[i] = flow[i * 2];
                yValues[i] = flow[i * 2 + 1];
            }
            double medianX = (float) quantileInPlace(xValues, SIZE, .5);
            double medianY = (float) quantileInPlace(yValues, SIZE, .5);
            for (int i = 0; i < SIZE; i++) {
                float x = (float) (flow[i * 2] - medianX);
                float y = (float) (flow[i * 2 + 1] - medianY);
                residual[i * 2] = x;
                residual[i * 2 + 1] = y;
                double dx = x;
                double dy = y;
                double mag = (float) Math.sqrt(dx * dx + dy * dy);
                magnitude[i] = mag;
                active[i] = mag >= 1 ? (byte) 255 : 0;
            }
            opened3x3InPlace();
            courtZoneStatisticsInto(HEIGHT - COURT_BAND, HEIGHT, zoneScratch);
            for (int i = 0; i < 9; i++) nearAccumulator[i] += zoneScratch[i];
            courtZoneStatisticsInto(0, COURT_BAND, zoneScratch);
            for (int i = 0; i < 9; i++) farAccumulator[i] += zoneScratch[i];
        }

        void courtZoneStatisticsInto(int y0, int y1, double[] out) {
            int height = y1 - y0;
            int size = WIDTH * height;
            int activePixels = 0;
            double sumFlowX = 0;
            double sumFlowY = 0;
            double total = 0;
            for (int y = y0; y < y1; y++) {
                int sourceRow = y * WIDTH;
                int targetRow = (y - y0) * WIDTH;
                for (int x = 0; x < WIDTH; x++) {
                    int source = sourceRow + x;
                    int target = targetRow + x;
                    double mag = magnitude[source];
                    localMagnitudes[target] = mag;
                    total += mag;
                    if (opened[source] != 0) {
                        localActive[target] = 1;
                        activePixels++;
                        sumFlowX += residual[source * 2];
                        sumFlowY += residual[source * 2 + 1];
                    } else {
                        localActive[target] = 0;
                    }
                }
            }
            connectedComponentsInPlace(localActive, WIDTH, height);
            int largest = 0;
            double centroidX = 0;
            double centroidY = 0;
            double widthDenom = Math.max(WIDTH - 1, 1);
            double heightDenom = Math.max(height - 1, 1);
            for (int i = 0; i < ccCount; i++) {
                if (ccAreas[i] > largest) {
                    largest = ccAreas[i];
                    centroidX = ccCentroidX[i] / widthDenom;
                    centroidY = ccCentroidY[i] / heightDenom;
                }
            }
            double diagonal = height == COURT_BAND ? COURT_DIAGONAL : Math.hypot(height, WIDTH);
            out[0] = total / size / diagonal;
            out[1] = quantileInPlace(localMagnitudes, size, .9) / diagonal;
            out[2] = (double) activePixels / size;
            out[3] = (double) largest / size;
            out[4] = (double) ccCount / Math.max(size / 1000.0, 1);
            out[5] = centroidX;
            out[6] = centroidY;
            out[7] = activePixels == 0 ? 0 : sumFlowX / activePixels / WIDTH;
            out[8] = activePixels == 0 ? 0 : sumFlowY / activePixels / height;
        }

        private void extractFlightRawFeaturesInto(byte[][] frames, double[] output, int offset) {
            if (frames.length != 9) {
                throw new IllegalArgumentException(
                        "Flight extraction requires nine ordered frames"
                );
            }
            double[][] pairGrids = new double[8][GRID_ROWS * GRID_COLUMNS];
            double[][] pairRows = new double[8][GRID_ROWS];
            double[][] pairStats = new double[8][15];
            for (int i = 0; i < 8; i++) {
                computeFlowIntoBuffer(
                        frames[i], frames[i + 1],
                        .5, 3, 15, 3, 5, 1.1, 0
                );
                summarizeFlightFlowInto(flowValues, pairGrids[i], pairRows[i], pairStats[i]);
            }
            assembleFlightFeatures(pairGrids, pairRows, pairStats, output, offset);
        }

        void summarizeFlightFlowInto(
                float[] flow,
                double[] gridOut,
                double[] rowsOut,
                double[] statsOut
        ) {
            double[][] coefficients = affineCoefficients(flow, null);
            double c00 = coefficients[0][0], c01 = coefficients[0][1], c02 = coefficients[0][2];
            double c10 = coefficients[1][0], c11 = coefficients[1][1], c12 = coefficients[1][2];
            int sampleCount = 0;
            for (int y = 0; y < HEIGHT; y += AFFINE_STRIDE) {
                double designY = NORM_Y[y];
                double yTerm0 = designY * c01;
                double yTerm1 = designY * c11;
                int rowOffset = y * WIDTH;
                for (int x = 0; x < WIDTH; x += AFFINE_STRIDE) {
                    double designX = NORM_X[x];
                    int offset = (rowOffset + x) * 2;
                    double predictedX = designX * c00 + yTerm0 + c02;
                    double predictedY = designX * c10 + yTerm1 + c12;
                    double rx = flow[offset] - predictedX;
                    double ry = flow[offset + 1] - predictedY;
                    sampleResiduals[sampleCount++] = Math.sqrt(rx * rx + ry * ry);
                }
            }
            System.arraycopy(sampleResiduals, 0, sampleResidualsScratch, 0, sampleCount);
            double cutoff = quantileInPlace(sampleResidualsScratch, sampleCount, .75);
            int retainedCount = 0;
            for (int i = 0; i < sampleCount; i++) {
                if (sampleResiduals[i] <= cutoff) {
                    retained[i] = 1;
                    retainedCount++;
                } else {
                    retained[i] = 0;
                }
            }
            if (retainedCount >= 6) {
                coefficients = affineCoefficients(flow, retained);
                c00 = coefficients[0][0]; c01 = coefficients[0][1]; c02 = coefficients[0][2];
                c10 = coefficients[1][0]; c11 = coefficients[1][1]; c12 = coefficients[1][2];
            }
            for (int y = 0; y < HEIGHT; y++) {
                double designY = NORM_Y[y];
                double yTerm0 = designY * c01;
                double yTerm1 = designY * c11;
                int rowOffset = y * WIDTH;
                for (int x = 0; x < WIDTH; x++) {
                    int index = rowOffset + x;
                    double designX = NORM_X[x];
                    float predictedX = (float) (designX * c00 + yTerm0 + c02);
                    float predictedY = (float) (designX * c10 + yTerm1 + c12);
                    float residualX = (float) ((double) flow[index * 2] - predictedX);
                    float residualY = (float) ((double) flow[index * 2 + 1] - predictedY);
                    flowX[index] = (float) (residualX / WIDTH);
                    flowY[index] = (float) (residualY / HEIGHT);
                    double rdx = residualX;
                    double rdy = residualY;
                    magnitude[index] = (float) (Math.sqrt(rdx * rdx + rdy * rdy) / FLIGHT_DIAGONAL);
                }
            }
            System.arraycopy(magnitude, 0, quantileScratch, 0, SIZE);
            double threshold = Math.max(7.5e-4, quantileInPlace(quantileScratch, SIZE, .9));
            double total = 0;
            for (int i = 0; i < SIZE; i++) {
                double e = (float) Math.max(magnitude[i] - threshold, 0);
                energy[i] = e;
                total += e;
                active[i] = e > 0 ? (byte) 1 : 0;
            }
            summarizeFlightMotionInto(total, gridOut, rowsOut, statsOut);
        }

        private void summarizeFlightMotionInto(
                double total,
                double[] grid,
                double[] rows,
                double[] statistics
        ) {
            double centroidX = .5;
            double centroidY = .5;
            double spreadX = 0;
            double spreadY = 0;
            double entropy = 0;
            if (total > 0) {
                centroidX = 0;
                centroidY = 0;
                for (int y = 0; y < HEIGHT; y++) {
                    double ny = NORM_Y[y];
                    int rowBase = y * WIDTH;
                    for (int x = 0; x < WIDTH; x++) {
                        double e = energy[rowBase + x];
                        if (e == 0) continue;
                        centroidX += NORM_X[x] * e;
                        centroidY += ny * e;
                    }
                }
                centroidX /= total;
                centroidY /= total;
                double varianceX = 0;
                double varianceY = 0;
                for (int y = 0; y < HEIGHT; y++) {
                    double dy = NORM_Y[y] - centroidY;
                    double dy2 = dy * dy;
                    int rowBase = y * WIDTH;
                    for (int x = 0; x < WIDTH; x++) {
                        double e = energy[rowBase + x];
                        if (e == 0) continue;
                        double dx = NORM_X[x] - centroidX;
                        varianceX += (dx * dx) * e;
                        varianceY += dy2 * e;
                        double probability = e / total;
                        entropy -= probability * Math.log(probability);
                    }
                }
                spreadX = Math.sqrt(Math.max(0, varianceX / total));
                spreadY = Math.sqrt(Math.max(0, varianceY / total));
                entropy /= LOG_SIZE;
            }
            for (int row = 0; row < GRID_ROWS; row++) {
                int y0 = row * HEIGHT / GRID_ROWS;
                int y1 = (row + 1) * HEIGHT / GRID_ROWS;
                double rowTotal = 0;
                for (int column = 0; column < GRID_COLUMNS; column++) {
                    int x0 = column * WIDTH / GRID_COLUMNS;
                    int x1 = (column + 1) * WIDTH / GRID_COLUMNS;
                    double cellTotal = 0;
                    for (int y = y0; y < y1; y++) {
                        int rowBase = y * WIDTH;
                        for (int x = x0; x < x1; x++) {
                            cellTotal += energy[rowBase + x];
                        }
                    }
                    grid[row * GRID_COLUMNS + column] = total > 0 ? cellTotal / total : 0;
                    rowTotal += cellTotal;
                }
                if (rowTotal > 0) {
                    double rowFlow = 0;
                    for (int y = y0; y < y1; y++) {
                        int rowBase = y * WIDTH;
                        for (int x = 0; x < WIDTH; x++) {
                            int index = rowBase + x;
                            double e = energy[index];
                            if (e == 0) continue;
                            rowFlow += flowY[index] * e;
                        }
                    }
                    rows[row] = rowFlow / rowTotal;
                } else {
                    rows[row] = 0;
                }
            }
            connectedComponentsInPlace(active, WIDTH, HEIGHT);
            int largestArea = 0;
            boolean[] isSmall = ensureSmallLabels(ccCount);
            for (int label = 0; label < ccCount; label++) {
                int area = ccAreas[label];
                if (area > largestArea) largestArea = area;
                isSmall[label] = area <= SMALL_COMPONENT_THRESHOLD;
            }
            double largestComponent = largestArea / (double) SIZE;
            int activeCount = 0;
            double bottom = 0;
            double top = 0;
            double smallTotal = 0;
            double smallY = 0;
            double smallFlowY = 0;
            double weightedFlowX = 0;
            double weightedFlowY = 0;
            double weightedDiv = 0;
            int halfHeight = HEIGHT / 2;
            for (int y = 0; y < HEIGHT; y++) {
                double ny = NORM_Y[y];
                int rowBase = y * WIDTH;
                boolean isBottom = y >= halfHeight;
                for (int x = 0; x < WIDTH; x++) {
                    int index = rowBase + x;
                    double e = energy[index];
                    if (e <= 0) continue;
                    activeCount++;
                    if (isBottom) bottom += e; else top += e;
                    int label = ccLabels[index];
                    if (label >= 0 && isSmall[label]) {
                        smallTotal += e;
                        smallY += ny * e;
                        smallFlowY += flowY[index] * e;
                    }
                    weightedFlowX += flowX[index] * e;
                    weightedFlowY += flowY[index] * e;
                    double dx = x == 0 ? flowX[index + 1] - flowX[index]
                            : x == WIDTH - 1 ? flowX[index] - flowX[index - 1]
                            : (flowX[index + 1] - flowX[index - 1]) / 2;
                    double dy = y == 0 ? flowY[index + WIDTH] - flowY[index]
                            : y == HEIGHT - 1 ? flowY[index] - flowY[index - WIDTH]
                            : (flowY[index + WIDTH] - flowY[index - WIDTH]) / 2;
                    double div = (float) (dx * WIDTH + dy * HEIGHT);
                    weightedDiv += div * e;
                }
            }
            statistics[0] = total / SIZE;
            statistics[1] = activeCount / (double) SIZE;
            statistics[2] = centroidX;
            statistics[3] = centroidY;
            statistics[4] = spreadX;
            statistics[5] = spreadY;
            statistics[6] = entropy;
            statistics[7] = largestComponent;
            statistics[8] = total > 0 ? weightedFlowX / total : 0;
            statistics[9] = total > 0 ? weightedFlowY / total : 0;
            statistics[10] = total > 0 ? weightedDiv / total : 0;
            statistics[11] = total > 0 ? (bottom - top) / total : 0;
            statistics[12] = total > 0 ? smallTotal / total : 0;
            statistics[13] = smallTotal > 0 ? smallY / smallTotal : 0;
            statistics[14] = smallTotal > 0 ? smallFlowY / smallTotal : 0;
        }

        private void computeFlowIntoBuffer(
                byte[] before, byte[] after, double pyrScale, int levels, int winsize,
                int iterations, int polyN, double polySigma, int flags
        ) {
            if (before.length != SIZE || after.length != SIZE) {
                throw new IllegalArgumentException(
                        "Serving-side grayscale frame has the wrong size"
                );
            }
            ensureFlowMats();
            beforeMat.put(0, 0, before);
            afterMat.put(0, 0, after);
            Video.calcOpticalFlowFarneback(
                    beforeMat, afterMat, flowMat, pyrScale, levels, winsize,
                    iterations, polyN, polySigma, flags
            );
            flowMat.get(0, 0, flowValues);
        }

        private void opened3x3InPlace() {
            ensureMorphMats();
            morphSrc.put(0, 0, active);
            Imgproc.morphologyEx(morphSrc, morphDst, Imgproc.MORPH_OPEN, morphKernel);
            morphDst.get(0, 0, opened);
        }

        private void connectedComponentsInPlace(byte[] activeMask, int width, int height) {
            int size = width * height;
            Arrays.fill(ccLabels, 0, size, -1);
            int count = 0;
            for (int origin = 0; origin < size; origin++) {
                if (activeMask[origin] == 0 || ccLabels[origin] != -1) continue;
                int label = count++;
                ensureComponentCapacity(count);
                int head = 0;
                int tail = 0;
                long sumX = 0;
                long sumY = 0;
                ccQueue[tail++] = origin;
                ccLabels[origin] = label;
                while (head < tail) {
                    int index = ccQueue[head++];
                    int y = index / width;
                    int x = index - y * width;
                    sumX += x;
                    sumY += y;
                    int minY = y > 0 ? y - 1 : 0;
                    int maxY = y + 1 < height ? y + 1 : height - 1;
                    int minX = x > 0 ? x - 1 : 0;
                    int maxX = x + 1 < width ? x + 1 : width - 1;
                    for (int nextY = minY; nextY <= maxY; nextY++) {
                        int rowOffset = nextY * width;
                        for (int nextX = minX; nextX <= maxX; nextX++) {
                            if (nextX == x && nextY == y) continue;
                            int next = rowOffset + nextX;
                            if (activeMask[next] != 0 && ccLabels[next] == -1) {
                                ccLabels[next] = label;
                                ccQueue[tail++] = next;
                            }
                        }
                    }
                }
                ccAreas[label] = tail;
                ccCentroidX[label] = sumX / (double) tail;
                ccCentroidY[label] = sumY / (double) tail;
            }
            ccCount = count;
        }

        @Override
        public void close() {
            if (beforeMat != null) {
                beforeMat.release();
                beforeMat = null;
            }
            if (afterMat != null) {
                afterMat.release();
                afterMat = null;
            }
            if (flowMat != null) {
                flowMat.release();
                flowMat = null;
            }
            if (morphSrc != null) {
                morphSrc.release();
                morphSrc = null;
            }
            if (morphDst != null) {
                morphDst.release();
                morphDst = null;
            }
            if (morphKernel != null) {
                morphKernel.release();
                morphKernel = null;
            }
        }
    }

    private ServingSideFeatureExtractor() {}

    static double[] extract(byte[][] courtFrames, byte[][] flightFrames) {
        try (Session session = new Session()) {
            return session.extract(courtFrames, flightFrames);
        }
    }

    static double[] extractCourtFlowRawFeatures(byte[][] frames) {
        try (Session session = new Session()) {
            return session.extractCourtFlowRawFeatures(frames);
        }
    }

    static double[] extractFlightRawFeatures(byte[][] frames) {
        try (Session session = new Session()) {
            return session.extractFlightRawFeatures(frames);
        }
    }

    static void assembleCourtFlowFeatures(double[][][] phases, double[] output, int offset) {
        int cursor = offset;
        for (int phase = 0; phase < 3; phase++) {
            double[] near = phases[phase][0];
            double[] far = phases[phase][1];
            System.arraycopy(near, 0, output, cursor, 9);
            cursor += 9;
            System.arraycopy(far, 0, output, cursor, 9);
            cursor += 9;
            for (int index = 0; index < 5; index++) {
                output[cursor++] = near[index] - far[index];
            }
        }
        for (int zone = 0; zone < 2; zone++) {
            double[] pre = phases[0][zone];
            double[] contact = phases[1][zone];
            double[] post = phases[2][zone];
            output[cursor++] = contact[0] - pre[0];
            output[cursor++] = contact[2] - pre[2];
            output[cursor++] = contact[3] - pre[3];
            output[cursor++] = post[0] - contact[0];
            output[cursor++] = post[2] - contact[2];
        }
        output[cursor++] = (phases[1][0][0] - phases[0][0][0]) - (phases[1][1][0] - phases[0][1][0]);
        output[cursor++] = (phases[1][0][2] - phases[0][0][2]) - (phases[1][1][2] - phases[0][1][2]);
        output[cursor++] = (phases[1][0][3] - phases[0][0][3]) - (phases[1][1][3] - phases[0][1][3]);
        validateFiniteSlice(output, offset, cursor - offset, 82, "Court-flow");
    }

    static void assembleFlightFeatures(
            double[][] pairGrids,
            double[][] pairRows,
            double[][] pairStats,
            double[] output,
            int offset
    ) {
        double[][] phaseGrids = new double[3][GRID_ROWS * GRID_COLUMNS];
        double[][] phaseRows = new double[3][GRID_ROWS];
        double[][] phaseStats = new double[3][15];
        int cursor = offset;
        for (int phase = 0; phase < FLIGHT_PHASE_INDICES.length; phase++) {
            int[] indices = FLIGHT_PHASE_INDICES[phase];
            double[] gridMean = phaseGrids[phase];
            double[] rowMean = phaseRows[phase];
            double[] statMean = phaseStats[phase];
            for (int idx : indices) {
                double[] g = pairGrids[idx];
                for (int i = 0; i < gridMean.length; i++) gridMean[i] += g[i];
                double[] r = pairRows[idx];
                for (int i = 0; i < rowMean.length; i++) rowMean[i] += r[i];
                double[] s = pairStats[idx];
                for (int i = 0; i < statMean.length; i++) statMean[i] += s[i];
            }
            double count = indices.length;
            for (int i = 0; i < gridMean.length; i++) gridMean[i] /= count;
            for (int i = 0; i < rowMean.length; i++) rowMean[i] /= count;
            for (int i = 0; i < statMean.length; i++) statMean[i] /= count;
            System.arraycopy(gridMean, 0, output, cursor, gridMean.length);
            cursor += gridMean.length;
            System.arraycopy(rowMean, 0, output, cursor, rowMean.length);
            cursor += rowMean.length;
            System.arraycopy(statMean, 0, output, cursor, statMean.length);
            cursor += statMean.length;
        }
        for (int t = 0; t < 2; t++) {
            double[] beforeStats = phaseStats[t];
            double[] afterStats = phaseStats[t + 1];
            for (int index : FLIGHT_TRAJECTORY_INDICES) {
                output[cursor++] = afterStats[index] - beforeStats[index];
            }
            double[] beforeGrid = phaseGrids[t];
            double[] afterGrid = phaseGrids[t + 1];
            for (int row = 0; row < GRID_ROWS; row++) {
                double before = 0;
                double after = 0;
                int rowOffset = row * GRID_COLUMNS;
                for (int column = 0; column < GRID_COLUMNS; column++) {
                    before += beforeGrid[rowOffset + column];
                    after += afterGrid[rowOffset + column];
                }
                output[cursor++] = after - before;
            }
        }
        validateFiniteSlice(output, offset, cursor - offset, 155, "Flight");
    }

    private static double[][] affineCoefficients(float[] flow, byte[] retained) {
        double m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
        double tx0 = 0, tx1 = 0, tx2 = 0;
        double ty0 = 0, ty1 = 0, ty2 = 0;
        int sampleIndex = 0;
        for (int y = 0; y < HEIGHT; y += AFFINE_STRIDE) {
            double dy = NORM_Y[y];
            int rowOffset = y * WIDTH;
            for (int x = 0; x < WIDTH; x += AFFINE_STRIDE) {
                boolean include = retained == null || retained[sampleIndex] != 0;
                sampleIndex++;
                if (!include) continue;
                double dx = NORM_X[x];
                int offset = (rowOffset + x) * 2;
                double fx = flow[offset];
                double fy = flow[offset + 1];
                tx0 += dx * fx;
                tx1 += dy * fx;
                tx2 += fx;
                ty0 += dx * fy;
                ty1 += dy * fy;
                ty2 += fy;
                m00 += dx * dx;
                m01 += dx * dy;
                m02 += dx;
                m11 += dy * dy;
                m12 += dy;
                m22 += 1.0;
            }
        }
        double[] matrix = {m00, m01, m02, m01, m11, m12, m02, m12, m22};
        double[] targetX = {tx0, tx1, tx2};
        double[] targetY = {ty0, ty1, ty2};
        return new double[][]{
                solveThreeByThree(matrix, targetX),
                solveThreeByThree(matrix, targetY)
        };
    }

    private static double[] solveThreeByThree(double[] matrix, double[] vector) {
        double[][] work = {
                {matrix[0], matrix[1], matrix[2], vector[0]},
                {matrix[3], matrix[4], matrix[5], vector[1]},
                {matrix[6], matrix[7], matrix[8], vector[2]},
        };
        for (int column = 0; column < 3; column++) {
            int pivot = column;
            for (int row = column + 1; row < 3; row++) {
                if (Math.abs(work[row][column]) > Math.abs(work[pivot][column])) pivot = row;
            }
            double[] swap = work[column];
            work[column] = work[pivot];
            work[pivot] = swap;
            if (Math.abs(work[column][column]) < 1e-12) return new double[3];
            for (int row = column + 1; row < 3; row++) {
                double factor = work[row][column] / work[column][column];
                for (int index = column; index < 4; index++) {
                    work[row][index] -= factor * work[column][index];
                }
            }
        }
        double[] result = new double[3];
        for (int row = 2; row >= 0; row--) {
            double value = work[row][3];
            for (int column = row + 1; column < 3; column++) value -= work[row][column] * result[column];
            result[row] = value / work[row][row];
        }
        return result;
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
        return quantileInPlace(values, length, probability, false);
    }

    static double quantileInPlace(
            double[] values, int length, double probability, boolean upperWeightFromCeiling
    ) {
        if (length == 0) return 0;
        if (length == 1) return values[0];
        double position = (length - 1) * Math.max(0, Math.min(1, probability));
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        int equalEnd = quickSelect3Way(values, 0, length - 1, lower);
        double lowerVal = values[lower];
        if (lower == upper) {
            return lowerVal;
        }
        double upperVal;
        if (upper <= equalEnd) {
            upperVal = lowerVal;
        } else {
            upperVal = values[upper];
            for (int i = upper + 1; i < length; i++) {
                if (values[i] < upperVal) upperVal = values[i];
            }
        }
        double fraction = position - lower;
        double lowerWeight = upperWeightFromCeiling ? (upper - position) : (1 - fraction);
        return lowerVal * lowerWeight + upperVal * fraction;
    }

    /**
     * Partitions {@code a[left..right]} using 3-way Dutch National Flag quickselect so {@code a[k]}
     * is the exact k-th order statistic, all elements at {@code i < k} are {@code <= a[k]}, and
     * all elements at {@code i > k} are {@code >= a[k]}.
     *
     * @return an upper index {@code >= k} such that {@code a[k..return]} are all equal to {@code a[k]}.
     */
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
        // Insertion sort small subarray a[left..right]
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

    private static void validateFiniteSlice(
            double[] values, int offset, int actualCount, int expected, String label
    ) {
        if (actualCount != expected) {
            throw new IllegalStateException(label + " feature count changed: " + actualCount);
        }
        for (int i = 0; i < expected; i++) {
            if (!Double.isFinite(values[offset + i])) {
                throw new IllegalStateException(label + " feature became non-finite at " + i);
            }
        }
    }
}
