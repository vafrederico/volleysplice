package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

import org.junit.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * Pure-JVM bit-exact and numerical parity tests for optimized ServingSideFeatureExtractor
 * and SideSwitchFeatureExtractor algorithms against the original reference implementations.
 */
public final class SpecialistFeatureParityTest {
    private static final int SS_W = ServingSideModelsKt.SERVING_SIDE_WIDTH;
    private static final int SS_H = ServingSideModelsKt.SERVING_SIDE_HEIGHT;
    private static final int SS_SIZE = SS_W * SS_H;

    private static final int SW_W = SideSwitchModelsKt.SIDE_SWITCH_WIDTH;
    private static final int SW_H = SideSwitchModelsKt.SIDE_SWITCH_HEIGHT;
    private static final int SW_SIZE = SW_W * SW_H;

    @Test
    public void servingSideQuantileMatchesReferenceSortExactly() {
        double[] probs = {0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.94, 0.99, 1.0};
        assertEquals(0.0, ServingSideFeatureExtractor.quantile(new double[0], 0.5), 0.0);
        assertEquals(42.5, ServingSideFeatureExtractor.quantile(new double[]{42.5}, 0.5), 0.0);

        Random rng = new Random(1337L);
        int[] lengths = {2, 3, 4, 7, 15, 16, 17, 32, 33, 100, 1296, 6720, SS_SIZE};
        for (int len : lengths) {
            double[][] cases = {
                    new double[len],
                    constantArray(len, 7.25),
                    ascendingArray(len),
                    descendingArray(len),
                    heavyTieArray(len, rng),
                    randomDoubleArray(len, rng),
            };
            for (double[] data : cases) {
                for (double p : probs) {
                    double expected = refServingQuantile(data, p);
                    double actual = ServingSideFeatureExtractor.quantile(data, p);
                    assertEquals(
                            "Mismatch for len=" + len + " p=" + p,
                            expected,
                            actual,
                            0.0
                    );
                }
            }
        }
    }

    @Test
    public void sideSwitchQuantileAndHistogramQuantileMatchReferenceSortExactly() {
        double[] probs = {0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.94, 1.0};
        assertEquals(0.0, SideSwitchFeatureExtractor.quantile(new double[0], 0.5), 0.0);
        assertEquals(19.0, SideSwitchFeatureExtractor.quantile(new double[]{19.0}, 0.94), 0.0);

        Random rng = new Random(2026L);
        int[] lengths = {2, 5, 7, 16, 17, 49, 257, 4096};
        for (int len : lengths) {
            double[][] cases = {
                    new double[len],
                    constantArray(len, 123.0),
                    heavyTieArray(len, rng),
                    randomDoubleArray(len, rng),
            };
            for (double[] data : cases) {
                for (double p : probs) {
                    double expected = refSideSwitchQuantile(data, p);
                    double actual = SideSwitchFeatureExtractor.quantile(data, p);
                    assertEquals("SideSwitch quantile mismatch len=" + len + " p=" + p, expected, actual, 0.0);
                }
            }
        }

        // Verify 256-bucket histogram quantile on full 256x144 image against Arrays.sort.
        double[] unsigned = new double[SW_SIZE];
        int[] hist = new int[256];
        for (int trial = 0; trial < 5; trial++) {
            Arrays.fill(hist, 0);
            for (int i = 0; i < SW_SIZE; i++) {
                int v = trial == 0 ? 0
                        : trial == 1 ? 255
                        : trial == 2 ? (i % 5) * 40
                        : rng.nextInt(256);
                unsigned[i] = v;
                hist[v]++;
            }
            for (double p : probs) {
                double expected = refSideSwitchQuantile(unsigned, p);
                double actual = SideSwitchFeatureExtractor.histogramQuantile(hist, SW_SIZE, p);
                assertEquals("Histogram quantile mismatch trial=" + trial + " p=" + p, expected, actual, 0.0);
            }
        }
    }

    @Test
    public void sevenElementMedianAndMotionNetworkMatchesReferenceOnAllBinaryAndRandomInputs() {
        // Zero-one principle proof: verify all 2^7 = 128 binary inputs in the first 128 pixels,
        // plus random uint8 values across the remaining 36,736 pixels.
        byte[][] grays = new byte[7][SW_SIZE];
        Random rng = new Random(9001L);
        for (int mask = 0; mask < 128; mask++) {
            for (int f = 0; f < 7; f++) {
                grays[f][mask] = (byte) (((mask >> f) & 1) * 255);
            }
        }
        for (int pixel = 128; pixel < SW_SIZE; pixel++) {
            for (int f = 0; f < 7; f++) {
                grays[f][pixel] = (byte) rng.nextInt(256);
            }
        }

        int[] actualMedian = new int[SW_SIZE];
        int[] actualMotionDiff = new int[SW_SIZE];
        int actualActive = SideSwitchFeatureExtractor.computeMedianAndMotion7(
                grays, actualMedian, actualMotionDiff
        );

        double[] scratch = new double[7];
        int expectedActive = 0;
        for (int pixel = 0; pixel < SW_SIZE; pixel++) {
            for (int f = 0; f < 7; f++) {
                scratch[f] = grays[f][pixel] & 0xff;
            }
            Arrays.sort(scratch);
            double expectedMedian = refSideSwitchQuantile(scratch, 0.5);
            double expectedMotion = (scratch[6] - scratch[0]) / 255.0;
            if (expectedMotion > 10 / 255.0) expectedActive++;
            assertEquals("Median mismatch at pixel " + pixel, expectedMedian, actualMedian[pixel], 0.0);
            assertEquals(
                    "Motion mismatch at pixel " + pixel,
                    expectedMotion,
                    actualMotionDiff[pixel] / 255.0,
                    0.0
            );
        }
        assertEquals(expectedActive, actualActive);
    }

    @Test
    public void hanningWindowAndRemapTablesMatchReferenceFormulasBitForBit() {
        int calHeight = Math.round(SW_H * .42f);
        double[] window = SideSwitchFeatureExtractor.hanningWindow();
        assertEquals(SW_W * calHeight, window.length);
        for (int y = 0; y < calHeight; y++) {
            double vertical = .5 * (1 - Math.cos(2 * Math.PI * y / (calHeight - 1)));
            for (int x = 0; x < SW_W; x++) {
                double horizontal = .5 * (1 - Math.cos(2 * Math.PI * x / (SW_W - 1)));
                double expected = Math.sqrt(vertical * horizontal);
                assertEquals(expected, window[y * SW_W + x], 0.0);
            }
        }

        float[] mapX = SideSwitchFeatureExtractor.remapX();
        assertEquals(SW_SIZE, mapX.length);
        for (int y = 0; y < SW_H; y++) {
            for (int x = 0; x < SW_W; x++) {
                assertEquals((float) x, mapX[y * SW_W + x], 0.0f);
            }
        }

        float[] mapY = new float[SW_SIZE];
        for (double net : new double[]{0.2, 0.37, 0.5, 0.68, 0.8}) {
            SideSwitchFeatureExtractor.buildRemapY(net, mapY);
            for (int y = 0; y < SW_H; y++) {
                double outputY = (double) y / Math.max(SW_H - 1, 1);
                double sourceY = outputY <= .5
                        ? outputY * net / .5
                        : net + (outputY - .5) * (1 - net) / (1 - .5);
                float expected = (float) (sourceY * (SW_H - 1));
                for (int x = 0; x < SW_W; x++) {
                    assertEquals(expected, mapY[y * SW_W + x], 0.0f);
                }
            }
        }
    }

    @Test
    public void sideSwitchCloseMaskMatchesReferenceLoopIncludingBorders() {
        Random rng = new Random(4242L);
        byte[] dilated = new byte[SW_SIZE];
        byte[] eroded = new byte[SW_SIZE];
        // Pre-dirty buffers to prove closeMaskInto leaves no stale bytes.
        Arrays.fill(dilated, (byte) 1);
        Arrays.fill(eroded, (byte) 1);

        byte[][] masks = new byte[3][SW_SIZE];
        // Case 0: random dense including borders
        for (int i = 0; i < SW_SIZE; i++) masks[0][i] = (byte) (rng.nextDouble() < 0.35 ? 1 : 0);
        // Case 1: all ones (exercises border zeroing on erosion!)
        Arrays.fill(masks[1], (byte) 1);
        // Case 2: sparse blobs + corners
        masks[2][0] = 1;
        masks[2][SW_W - 1] = 1;
        masks[2][(SW_H - 1) * SW_W] = 1;
        masks[2][SW_SIZE - 1] = 1;
        for (int y = 40; y < 55; y++) {
            for (int x = 100; x < 108; x++) masks[2][y * SW_W + x] = 1;
        }

        for (int c = 0; c < masks.length; c++) {
            byte[] expected = refCloseMask(masks[c]);
            SideSwitchFeatureExtractor.closeMaskInto(masks[c], dilated, eroded);
            assertArrayEquals("closeMask mismatch on case " + c, expected, eroded);
        }
    }

    @Test
    public void sideSwitchBroadAndPlayerSummariesMatchReferenceAndReuseSessionCleanly() {
        Random rng = new Random(7777L);
        try (SideSwitchFeatureExtractor.Session session = new SideSwitchFeatureExtractor.Session()) {
            // Run 3 distinct side pairs through the SAME Session to verify both exact parity and
            // zero stale state across repeated calls (including static uniform-fallback frames).
            for (int trial = 0; trial < 3; trial++) {
                byte[][] beforeGrays = new byte[7][SW_SIZE];
                byte[][] beforeHsvs = new byte[7][SW_SIZE * 3];
                byte[][] afterGrays = new byte[7][SW_SIZE];
                byte[][] afterHsvs = new byte[7][SW_SIZE * 3];

                if (trial == 0) {
                    // Static frames -> triggers uniform fallback in broad and empty boxes in players.
                    fillStaticSide(beforeGrays, beforeHsvs, 80, 30, 120, 180);
                    fillStaticSide(afterGrays, afterHsvs, 95, 110, 200, 150);
                } else {
                    // Moving synthetic player blobs in near & far court zones + background noise.
                    fillDynamicSide(beforeGrays, beforeHsvs, rng, trial == 1);
                    fillDynamicSide(afterGrays, afterHsvs, rng, trial != 1);
                }

                // Optimized path via Session
                copyIntoSession(session, beforeGrays, beforeHsvs);
                int beforeActive = SideSwitchFeatureExtractor.computeMedianAndMotion7(
                        session.frameGrays, session.median, session.motionDiff
                );
                SideSwitchFeatureExtractor.BroadSummary optBeforeBroad =
                        SideSwitchFeatureExtractor.summarizeBroadFromPrepared(
                                session.frameGrays, session.frameHsvs, session.median,
                                session.motionDiff, beforeActive, 0.03, 0.72
                        );
                SideSwitchFeatureExtractor.PlayerSummary optBeforePlayers =
                        session.summarizePlayersInPlace();

                copyIntoSession(session, afterGrays, afterHsvs);
                int afterActive = SideSwitchFeatureExtractor.computeMedianAndMotion7(
                        session.frameGrays, session.median, session.motionDiff
                );
                SideSwitchFeatureExtractor.BroadSummary optAfterBroad =
                        SideSwitchFeatureExtractor.summarizeBroadFromPrepared(
                                session.frameGrays, session.frameHsvs, session.median,
                                session.motionDiff, afterActive, 0.05, 0.65
                        );
                SideSwitchFeatureExtractor.PlayerSummary optAfterPlayers =
                        session.summarizePlayersInPlace();

                double[] optBroad = SideSwitchFeatureExtractor.broadFeatures(optBeforeBroad, optAfterBroad);
                double[] optVisual = SideSwitchFeatureExtractor.playerFeatures(
                        optBeforePlayers, optAfterPlayers, optBroad
                );

                // Reference path using original algorithms
                double[] refVisual = refSideSwitchVisualFeatures(
                        beforeGrays, beforeHsvs, 0.03, 0.72,
                        afterGrays, afterHsvs, 0.05, 0.65
                );

                assertArrayEquals("SideSwitch visual parity failed on trial " + trial, refVisual, optVisual, 0.0);
            }
        }
    }

    @Test
    public void sideSwitchAggregateCourtGeometryPreservesOrderAndFallback() {
        SideSwitchFeatureExtractor.CourtGeometry empty =
                SideSwitchFeatureExtractor.aggregateCourtGeometry(new double[0][], 0);
        assertEquals(0.5, empty.netYRatio(), 0.0);
        assertEquals(0.0, empty.confidence(), 0.0);

        SideSwitchFeatureExtractor.CourtGeometry allNull =
                SideSwitchFeatureExtractor.aggregateCourtGeometry(new double[][]{null, null, null}, 3);
        assertEquals(0.5, allNull.netYRatio(), 0.0);
        assertEquals(0.0, allNull.confidence(), 0.0);

        double[][] candidates = {
                {0.48, 0.82},
                null,
                {0.51, 0.76},
                {0.66, 0.90}, // outlier
                {0.49, 0.88},
                {0.50, 0.79},
                null,
        };
        SideSwitchFeatureExtractor.CourtGeometry actual =
                SideSwitchFeatureExtractor.aggregateCourtGeometry(candidates, candidates.length);
        SideSwitchFeatureExtractor.CourtGeometry expected = refAggregateGeometry(candidates);
        assertEquals(expected.netYRatio(), actual.netYRatio(), 0.0);
        assertEquals(expected.confidence(), actual.confidence(), 0.0);
    }

    @Test
    public void servingSideCourtZoneAndFlightPairMatchReferenceWithinParityTolerance() {
        Random rng = new Random(314159L);
        try (ServingSideFeatureExtractor.Session session = new ServingSideFeatureExtractor.Session()) {
            // Trial 0: zero flow (exact zeros); Trial 1 & 2: affine pan + large & small moving blobs.
            for (int trial = 0; trial < 3; trial++) {
                float[][] flightFlows = new float[8][SS_SIZE * 2];
                for (int pair = 0; pair < 8; pair++) {
                    if (trial > 0) {
                        fillSyntheticFlow(flightFlows[pair], rng, trial * 10 + pair);
                    }
                }

                // Flight features via reusable Session
                double[][] optGrids = new double[8][24];
                double[][] optRows = new double[8][4];
                double[][] optStats = new double[8][15];
                for (int pair = 0; pair < 8; pair++) {
                    session.summarizeFlightFlowInto(
                            flightFlows[pair], optGrids[pair], optRows[pair], optStats[pair]
                    );
                }
                double[] optFlight = new double[155];
                ServingSideFeatureExtractor.assembleFlightFeatures(
                        optGrids, optRows, optStats, optFlight, 0
                );

                // Reference flight features using original Math.hypot + HashSet + Arrays.sort
                double[] refFlight = refFlightFeatures(flightFlows);

                double delta = trial == 0 ? 0.0 : 1e-12;
                assertArrayEquals("Flight feature parity failed on trial " + trial, refFlight, optFlight, delta);

                // Court zone statistics via reusable Session (using synthetic opened mask)
                int band = Math.max(1, Math.round(SS_H * .32f));
                double[] refResidual = new double[SS_SIZE * 2];
                double[] refMagnitude = new double[SS_SIZE];
                byte[] refOpened = new byte[SS_SIZE];
                float[] flow = flightFlows[0];
                double[] xs = new double[SS_SIZE];
                double[] ys = new double[SS_SIZE];
                for (int i = 0; i < SS_SIZE; i++) {
                    xs[i] = flow[i * 2];
                    ys[i] = flow[i * 2 + 1];
                }
                double medX = (float) refServingQuantile(xs, .5);
                double medY = (float) refServingQuantile(ys, .5);
                for (int i = 0; i < SS_SIZE; i++) {
                    float rx = (float) (flow[i * 2] - medX);
                    float ry = (float) (flow[i * 2 + 1] - medY);
                    refResidual[i * 2] = rx;
                    refResidual[i * 2 + 1] = ry;
                    refMagnitude[i] = (float) Math.hypot(rx, ry);
                    session.residual[i * 2] = rx;
                    session.residual[i * 2 + 1] = ry;
                    session.magnitude[i] = (float) Math.sqrt((double) rx * rx + (double) ry * ry);
                    byte active = session.magnitude[i] >= 1 ? (byte) 255 : 0;
                    session.opened[i] = active;
                    refOpened[i] = active != 0 ? (byte) 1 : 0;
                }
                double[] optNear = new double[9];
                double[] optFar = new double[9];
                session.courtZoneStatisticsInto(SS_H - band, SS_H, optNear);
                session.courtZoneStatisticsInto(0, band, optFar);
                double[] refNear = refCourtZoneStatistics(refResidual, refMagnitude, refOpened, SS_H - band, SS_H);
                double[] refFar = refCourtZoneStatistics(refResidual, refMagnitude, refOpened, 0, band);
                assertArrayEquals("Court near parity failed on trial " + trial, refNear, optNear, delta);
                assertArrayEquals("Court far parity failed on trial " + trial, refFar, optFar, delta);
            }
        }
    }

    // ---- Test fixture generators ----

    private static void copyIntoSession(
            SideSwitchFeatureExtractor.Session session,
            byte[][] grays,
            byte[][] hsvs
    ) {
        for (int f = 0; f < 7; f++) {
            System.arraycopy(grays[f], 0, session.frameGrays[f], 0, SW_SIZE);
            System.arraycopy(hsvs[f], 0, session.frameHsvs[f], 0, SW_SIZE * 3);
        }
    }

    private static void fillStaticSide(
            byte[][] grays, byte[][] hsvs, int grayVal, int h, int s, int v
    ) {
        for (int f = 0; f < 7; f++) {
            Arrays.fill(grays[f], (byte) grayVal);
            for (int p = 0; p < SW_SIZE; p++) {
                hsvs[f][p * 3] = (byte) h;
                hsvs[f][p * 3 + 1] = (byte) s;
                hsvs[f][p * 3 + 2] = (byte) v;
            }
        }
    }

    private static void fillDynamicSide(
            byte[][] grays, byte[][] hsvs, Random rng, boolean nearWarm
    ) {
        byte[] bgGray = new byte[SW_SIZE];
        byte[] bgHsv = new byte[SW_SIZE * 3];
        for (int p = 0; p < SW_SIZE; p++) {
            bgGray[p] = (byte) (90 + rng.nextInt(25));
            bgHsv[p * 3] = (byte) (30 + rng.nextInt(40));
            bgHsv[p * 3 + 1] = (byte) (40 + rng.nextInt(50));
            bgHsv[p * 3 + 2] = (byte) (100 + rng.nextInt(60));
        }
        for (int f = 0; f < 7; f++) {
            System.arraycopy(bgGray, 0, grays[f], 0, SW_SIZE);
            System.arraycopy(bgHsv, 0, hsvs[f], 0, SW_SIZE * 3);
            // Slight per-frame jitter
            for (int p = 0; p < SW_SIZE; p++) {
                int g = (grays[f][p] & 0xff) + rng.nextInt(7) - 3;
                grays[f][p] = (byte) Math.max(0, Math.min(255, g));
            }
            // Add moving player-sized blobs in far zone (y=55..75) and near zone (y=90..120)
            drawBlob(grays[f], hsvs[f], 50 + f * 6, 55, 8, 18, 220, nearWarm ? 110 : 10, 210, 220);
            drawBlob(grays[f], hsvs[f], 160 - f * 5, 58, 7, 16, 210, nearWarm ? 115 : 15, 200, 210);
            drawBlob(grays[f], hsvs[f], 70 + f * 7, 92, 12, 26, 235, nearWarm ? 12 : 115, 230, 235);
            drawBlob(grays[f], hsvs[f], 175 - f * 6, 95, 11, 24, 230, nearWarm ? 18 : 120, 220, 230);
        }
    }

    private static void drawBlob(
            byte[] gray, byte[] hsv, int x0, int y0, int w, int h,
            int gVal, int hVal, int sVal, int vVal
    ) {
        for (int y = y0; y < Math.min(SW_H, y0 + h); y++) {
            for (int x = x0; x < Math.min(SW_W, x0 + w); x++) {
                int p = y * SW_W + x;
                gray[p] = (byte) gVal;
                hsv[p * 3] = (byte) hVal;
                hsv[p * 3 + 1] = (byte) sVal;
                hsv[p * 3 + 2] = (byte) vVal;
            }
        }
    }

    private static void fillSyntheticFlow(float[] flow, Random rng, int seedOffset) {
        for (int y = 0; y < SS_H; y++) {
            for (int x = 0; x < SS_W; x++) {
                int idx = (y * SS_W + x) * 2;
                float fx = 0.25f + 0.002f * x - 0.001f * y + (rng.nextFloat() - 0.5f) * 0.05f;
                float fy = -0.15f + 0.0015f * y + (rng.nextFloat() - 0.5f) * 0.05f;
                flow[idx] = fx;
                flow[idx + 1] = fy;
            }
        }
        // Small ball-like moving blob (area ~16 pixels <= smallThreshold ~51.84)
        int bx = 30 + (seedOffset * 7) % 120;
        int by = 18 + (seedOffset * 5) % 65;
        for (int y = by; y < by + 4; y++) {
            for (int x = bx; x < bx + 4; x++) {
                int idx = (y * SS_W + x) * 2;
                flow[idx] += 3.5f;
                flow[idx + 1] += -4.2f;
            }
        }
        // Large player-like moving blob (area ~160 pixels > smallThreshold)
        int px = 80 + (seedOffset * 3) % 70;
        int py = 55 + (seedOffset * 2) % 30;
        for (int y = py; y < py + 16; y++) {
            for (int x = px; x < px + 10; x++) {
                int idx = (y * SS_W + x) * 2;
                flow[idx] += -2.1f;
                flow[idx + 1] += 2.8f;
            }
        }
    }

    private static double[] constantArray(int len, double v) {
        double[] a = new double[len];
        Arrays.fill(a, v);
        return a;
    }

    private static double[] ascendingArray(int len) {
        double[] a = new double[len];
        for (int i = 0; i < len; i++) a[i] = i * 0.37 - 10.0;
        return a;
    }

    private static double[] descendingArray(int len) {
        double[] a = new double[len];
        for (int i = 0; i < len; i++) a[i] = (len - i) * 0.37 - 10.0;
        return a;
    }

    private static double[] heavyTieArray(int len, Random rng) {
        double[] a = new double[len];
        for (int i = 0; i < len; i++) a[i] = (rng.nextInt(5) - 2) * 1.5;
        return a;
    }

    private static double[] randomDoubleArray(int len, Random rng) {
        double[] a = new double[len];
        for (int i = 0; i < len; i++) a[i] = (rng.nextDouble() - 0.5) * 100.0;
        return a;
    }

    // ---- Original reference implementations for bit-exact parity checks ----

    private static double refServingQuantile(double[] values, double probability) {
        if (values.length == 0) return 0;
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double position = (sorted.length - 1) * Math.max(0, Math.min(1, probability));
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        double fraction = position - lower;
        return sorted[lower] * (1 - fraction) + sorted[upper] * fraction;
    }

    private static double refSideSwitchQuantile(double[] values, double probability) {
        if (values.length == 0) return 0;
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double position = (sorted.length - 1) * Math.max(0, Math.min(1, probability));
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        if (lower == upper) return sorted[lower];
        return sorted[lower] * (upper - position) + sorted[upper] * (position - lower);
    }

    private static byte[] refCloseMask(byte[] mask) {
        int[][] offsets = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        byte[] dilated = new byte[SW_SIZE];
        for (int y = 0; y < SW_H; y++) for (int x = 0; x < SW_W; x++) {
            for (int[] offset : offsets) {
                int nextX = x + offset[0];
                int nextY = y + offset[1];
                if (nextX >= 0 && nextX < SW_W && nextY >= 0 && nextY < SW_H
                        && mask[nextY * SW_W + nextX] > 0) {
                    dilated[y * SW_W + x] = 1;
                    break;
                }
            }
        }
        byte[] eroded = new byte[SW_SIZE];
        for (int y = 0; y < SW_H; y++) for (int x = 0; x < SW_W; x++) {
            boolean all = true;
            for (int[] offset : offsets) {
                int nextX = x + offset[0];
                int nextY = y + offset[1];
                if (nextX < 0 || nextX >= SW_W || nextY < 0 || nextY >= SW_H
                        || dilated[nextY * SW_W + nextX] == 0) {
                    all = false;
                    break;
                }
            }
            eroded[y * SW_W + x] = (byte) (all ? 1 : 0);
        }
        return eroded;
    }

    private static SideSwitchFeatureExtractor.CourtGeometry refAggregateGeometry(double[][] perFrame) {
        ArrayList<double[]> candidates = new ArrayList<>();
        for (double[] c : perFrame) if (c != null) candidates.add(c);
        if (candidates.isEmpty()) return new SideSwitchFeatureExtractor.CourtGeometry(.5, 0);
        double[] positions = candidates.stream().mapToDouble(v -> v[0]).toArray();
        double center = refSideSwitchQuantile(positions, .5);
        double initialCenter = center;
        double[] deviations = Arrays.stream(positions).map(v -> Math.abs(v - initialCenter)).toArray();
        double cutoff = Math.max(.035, refSideSwitchQuantile(deviations, .5) * 2.5);
        double weighted = 0;
        double weight = 0;
        for (int i = 0; i < candidates.size(); i++) {
            if (deviations[i] <= cutoff) {
                weighted += candidates.get(i)[0] * candidates.get(i)[1];
                weight += candidates.get(i)[1];
            }
        }
        if (weight > 0) center = weighted / weight;
        double median = refSideSwitchQuantile(positions, .5);
        double dispersion = refSideSwitchQuantile(
                Arrays.stream(positions).map(v -> Math.abs(v - median)).toArray(), .5
        );
        return new SideSwitchFeatureExtractor.CourtGeometry(
                Math.max(.25, Math.min(.68, center)),
                Math.max(0, Math.min(1, (double) candidates.size() / perFrame.length * Math.max(0, 1 - dispersion / .1)))
        );
    }

    private static double[] refSideSwitchVisualFeatures(
            byte[][] beforeGrays, byte[][] beforeHsvs, double beforeShift, double beforeResp,
            byte[][] afterGrays, byte[][] afterHsvs, double afterShift, double afterResp
    ) {
        RefSide before = refPrepareSide(beforeGrays, beforeHsvs, beforeShift, beforeResp);
        RefSide after = refPrepareSide(afterGrays, afterHsvs, afterShift, afterResp);
        double[] broadNearB = refPooledRegion(before, .44, .98);
        double[] broadFarB = refPooledRegion(before, .15, .6);
        double[] tightNearB = refPooledRegion(before, .56, .91);
        double[] tightFarB = refPooledRegion(before, .27, .53);
        double[] globalB = refPooledRegion(before, .08, .98);

        double[] broadNearA = refPooledRegion(after, .44, .98);
        double[] broadFarA = refPooledRegion(after, .15, .6);
        double[] tightNearA = refPooledRegion(after, .56, .91);
        double[] tightFarA = refPooledRegion(after, .27, .53);
        double[] globalA = refPooledRegion(after, .08, .98);

        double broadSame = (refHellinger(broadNearB, broadNearA) + refHellinger(broadFarB, broadFarA)) / 2;
        double broadSwapped = (refHellinger(broadNearB, broadFarA) + refHellinger(broadFarB, broadNearA)) / 2;
        double tightSame = (refHellinger(tightNearB, tightNearA) + refHellinger(tightFarB, tightFarA)) / 2;
        double tightSwapped = (refHellinger(tightNearB, tightFarA) + refHellinger(tightFarB, tightNearA)) / 2;
        double[] v4 = {
                broadSame,
                tightSame,
                ((broadSame - broadSwapped) + (tightSame - tightSwapped)) / 2,
                refHellinger(globalB, globalA),
                Math.max(beforeShift, afterShift),
                Math.min(beforeResp, afterResp),
        };
        RefPlayers pB = refSummarizePlayers(before);
        RefPlayers pA = refSummarizePlayers(after);
        double same = (refHellinger(pB.near, pA.near) + refHellinger(pB.far, pA.far)) / 2;
        double swapped = (refHellinger(pB.near, pA.far) + refHellinger(pB.far, pA.near)) / 2;
        double[] bOri = refSubtract(pB.near, pB.far);
        double[] aOri = refSubtract(pA.near, pA.far);
        double bSep = refHellinger(pB.near, pB.far);
        double aSep = refHellinger(pA.near, pA.far);
        return new double[]{
                v4[0], v4[1], v4[2], v4[3], v4[4], v4[5],
                same, swapped, same - swapped, -refCosine(bOri, aOri),
                Math.min(bSep, aSep),
                Math.abs(bSep - aSep),
                pB.instability, pA.instability,
                refHellinger(pB.global, pA.global),
                Math.min(pB.coverage, pA.coverage),
                Math.abs(pB.coverage - pA.coverage),
                Math.min(pB.count, pA.count),
                Math.abs(pB.count - pA.count),
                Math.min(pB.nearSupport, pA.nearSupport),
                Math.min(pB.farSupport, pA.farSupport),
                Math.abs(Math.abs(pB.nearSupport - pB.farSupport)
                        - Math.abs(pA.nearSupport - pA.farSupport)),
        };
    }

    private record RefSide(byte[][] grays, byte[][] hsvs, double[] median, double[] motion, double shift, double resp) {}
    private record RefPlayers(double[] near, double[] far, double[] global, double instability, double coverage, double count, double nearSupport, double farSupport) {}
    private record RefBox(int x, int y, int width, int height, int area) {}
    private record RefScoredBox(RefBox box, double score) {}

    private static RefSide refPrepareSide(byte[][] grays, byte[][] hsvs, double shift, double resp) {
        double[] median = new double[SW_SIZE];
        double[] motion = new double[SW_SIZE];
        double[] values = new double[grays.length];
        for (int pixel = 0; pixel < SW_SIZE; pixel++) {
            for (int f = 0; f < grays.length; f++) values[f] = grays[f][pixel] & 0xff;
            Arrays.sort(values);
            median[pixel] = refSideSwitchQuantile(values, .5);
            motion[pixel] = (values[values.length - 1] - values[0]) / 255;
        }
        return new RefSide(grays, hsvs, median, motion, shift, resp);
    }

    private static double[] refPooledRegion(RefSide side, double topRatio, double bottomRatio) {
        int top = Math.round(SW_H * (float) topRatio);
        int bottom = Math.round(SW_H * (float) bottomRatio);
        int left = Math.round(SW_W * .06f);
        int right = Math.round(SW_W * .94f);
        double[][] palettes = new double[side.grays.length][];
        for (int f = 0; f < side.grays.length; f++) {
            double[] weights = new double[SW_SIZE];
            for (int p = 0; p < SW_SIZE; p++) {
                weights[p] = Math.max(Math.abs((side.grays[f][p] & 0xff) - side.median[p]) / 255 - 2 / 255.0, 0)
                        + .2 * Math.max(side.motion[p] - 5 / 255.0, 0);
            }
            palettes[f] = refWeightedPalette(side.hsvs[f], weights, left, top, right, bottom, false);
        }
        return refNormalizedAverage(Arrays.asList(palettes), null);
    }

    private static double[] refWeightedPalette(
            byte[] hsv, double[] weights, int left, int top, int right, int bottom, boolean uniformWhenEmpty
    ) {
        double[] bins = new double[52];
        double total = 0;
        for (int y = top; y < bottom; y++) {
            for (int x = left; x < right; x++) {
                int pixel = y * SW_W + x;
                double weight = weights[pixel];
                if (weight <= 0) continue;
                int offset = pixel * 3;
                int hue = Math.min(11, (hsv[offset] & 0xff) / 15);
                int sat = Math.min(3, (hsv[offset + 1] & 0xff) / 64);
                int val = Math.min(3, (hsv[offset + 2] & 0xff) / 64);
                bins[hue * 4 + sat] += weight;
                bins[48 + val] += weight;
                total += weight * 2;
            }
        }
        if (total < 1e-8) {
            if (uniformWhenEmpty) {
                Arrays.fill(bins, 1.0 / bins.length);
                return bins;
            }
            double[] uniform = new double[weights.length];
            Arrays.fill(uniform, 1);
            return refWeightedPalette(hsv, uniform, left, top, right, bottom, true);
        }
        for (int i = 0; i < bins.length; i++) bins[i] /= total;
        return bins;
    }

    private static RefPlayers refSummarizePlayers(RefSide side) {
        ArrayList<double[]> nearP = new ArrayList<>();
        ArrayList<Double> nearW = new ArrayList<>();
        ArrayList<double[]> farP = new ArrayList<>();
        ArrayList<Double> farW = new ArrayList<>();
        ArrayList<double[]> globalP = new ArrayList<>();
        ArrayList<Double> globalW = new ArrayList<>();
        double[] coverages = new double[side.grays.length];
        double[] counts = new double[side.grays.length];
        double nearSupport = 0;
        double farSupport = 0;
        for (int f = 0; f < side.grays.length; f++) {
            double[] diff = new double[SW_SIZE];
            for (int p = 0; p < SW_SIZE; p++) {
                diff[p] = Math.abs((side.grays[f][p] & 0xff) - side.median[p]) / 255;
            }
            List<RefBox> boxes = refProposalBoxes(diff);
            byte[] covered = new byte[SW_SIZE];
            counts[f] = boxes.size();
            for (RefBox box : boxes) {
                double[] weights = new double[SW_SIZE];
                double support = 0;
                for (int y = box.y; y < box.y + box.height; y++) {
                    for (int x = box.x; x < box.x + box.width; x++) {
                        int p = y * SW_W + x;
                        covered[p] = 1;
                        double sat = (side.hsvs[f][p * 3 + 1] & 0xff) / 255.0;
                        weights[p] = diff[p] + .15 * side.motion[p] + .01 * sat;
                        support += weights[p];
                    }
                }
                support = Math.max(support, 1e-8);
                double[] palette = refWeightedPalette(
                        side.hsvs[f], weights, box.x, box.y, box.x + box.width, box.y + box.height, true
                );
                double footY = (double) (box.y + box.height) / SW_H;
                double nearProb = 1 / (1 + Math.exp(-(footY - .63) / .06));
                double farProb = 1 - nearProb;
                if (nearProb >= .08) {
                    double iw = support * nearProb;
                    nearP.add(palette); nearW.add(iw); nearSupport += iw;
                }
                if (farProb >= .08) {
                    double iw = support * farProb;
                    farP.add(palette); farW.add(iw); farSupport += iw;
                }
                globalP.add(palette); globalW.add(support);
            }
            int coveredPixels = 0;
            for (byte b : covered) coveredPixels += b;
            coverages[f] = (double) coveredPixels / SW_SIZE;
        }
        double[] np = refNormalizedAverage(nearP, nearW);
        double[] fp = refNormalizedAverage(farP, farW);
        double[] gp = refNormalizedAverage(globalP, globalW);
        double ni = nearP.isEmpty() ? 0 : refSideSwitchQuantile(nearP.stream().mapToDouble(p -> refHellinger(p, np)).toArray(), .5);
        double fi = farP.isEmpty() ? 0 : refSideSwitchQuantile(farP.stream().mapToDouble(p -> refHellinger(p, fp)).toArray(), .5);
        double totalSupport = Math.max(nearSupport + farSupport, 1e-12);
        return new RefPlayers(
                np, fp, gp, (ni + fi) / 2,
                Arrays.stream(coverages).average().orElse(0),
                Arrays.stream(counts).average().orElse(0),
                nearSupport / totalSupport, farSupport / totalSupport
        );
    }

    private static List<RefBox> refProposalBoxes(double[] diff) {
        byte[] numeric = new byte[SW_SIZE];
        double[] unsigned = new double[SW_SIZE];
        for (int i = 0; i < SW_SIZE; i++) {
            int v = (int) Math.max(0, Math.min(255, Math.floor(diff[i] * 255)));
            numeric[i] = (byte) v;
            unsigned[i] = v;
        }
        int threshold = Math.max(12, (int) Math.floor(refSideSwitchQuantile(unsigned, .94)));
        byte[] mask = new byte[SW_SIZE];
        for (int i = 0; i < SW_SIZE; i++) mask[i] = (byte) ((numeric[i] & 0xff) >= threshold ? 1 : 0);
        byte[] closed = refCloseMask(mask);
        byte[] seen = new byte[SW_SIZE];
        int[] queue = new int[SW_SIZE];
        ArrayList<RefScoredBox> candidates = new ArrayList<>();
        for (int origin = 0; origin < SW_SIZE; origin++) {
            if (closed[origin] == 0 || seen[origin] != 0) continue;
            int head = 0, tail = 0;
            int minX = SW_W, maxX = 0, minY = SW_H, maxY = 0;
            queue[tail++] = origin;
            seen[origin] = 1;
            while (head < tail) {
                int p = queue[head++];
                int y = p / SW_W, x = p - y * SW_W;
                minX = Math.min(minX, x); maxX = Math.max(maxX, x);
                minY = Math.min(minY, y); maxY = Math.max(maxY, y);
                for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = x + dx, ny = y + dy;
                    if (nx < 0 || nx >= SW_W || ny < 0 || ny >= SW_H) continue;
                    int next = ny * SW_W + nx;
                    if (closed[next] != 0 && seen[next] == 0) { seen[next] = 1; queue[tail++] = next; }
                }
            }
            RefBox box = new RefBox(minX, minY, maxX - minX + 1, maxY - minY + 1, tail);
            int bottom = box.y + box.height;
            double aspect = (double) box.height / Math.max(box.width, 1);
            if (box.area < 10 || box.area > SW_SIZE * .035 || box.width < 2 || box.height < 4
                    || box.width > SW_W * .18 || box.height > SW_H * .48
                    || aspect < .45 || aspect > 5.5 || bottom < SW_H * .35 || box.y > SW_H * .95) {
                continue;
            }
            int padX = Math.max(1, Math.round(box.width * .18f));
            int padY = Math.max(1, Math.round(box.height * .1f));
            int x = Math.max(0, box.x - padX);
            int y = Math.max(0, box.y - padY);
            int right = Math.min(SW_W, box.x + box.width + padX);
            int lower = Math.min(SW_H, bottom + padY);
            RefBox expanded = new RefBox(x, y, right - x, lower - y, box.area);
            double score = box.area * Math.pow(.5 + (double) lower / SW_H, 2) * Math.min(aspect, 2.5);
            candidates.add(new RefScoredBox(expanded, score));
        }
        candidates.sort(Comparator.comparingDouble(RefScoredBox::score).reversed());
        ArrayList<RefBox> selected = new ArrayList<>();
        for (RefScoredBox c : candidates) {
            if (selected.stream().allMatch(b -> refIou(c.box, b) < .35)) selected.add(c.box);
            if (selected.size() == 6) break;
        }
        return selected;
    }

    private static double refIou(RefBox a, RefBox b) {
        int w = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
        int h = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
        int inter = w * h;
        int union = a.width * a.height + b.width * b.height - inter;
        return union == 0 ? 0 : (double) inter / union;
    }

    private static double[] refNormalizedAverage(List<double[]> values, List<Double> weights) {
        if (values.isEmpty()) {
            double[] uniform = new double[52];
            Arrays.fill(uniform, 1.0 / uniform.length);
            return uniform;
        }
        double[] out = new double[values.get(0).length];
        double wt = 0;
        for (int r = 0; r < values.size(); r++) {
            double w = weights == null ? 1 : weights.get(r);
            wt += w;
            for (int i = 0; i < out.length; i++) out[i] += values.get(r)[i] * w;
        }
        double total = 0;
        for (int i = 0; i < out.length; i++) {
            out[i] /= Math.max(wt, 1e-12);
            total += out[i];
        }
        for (int i = 0; i < out.length; i++) out[i] /= Math.max(total, 1e-12);
        return out;
    }

    private static double[] refSubtract(double[] l, double[] r) {
        double[] out = new double[l.length];
        for (int i = 0; i < out.length; i++) out[i] = l[i] - r[i];
        return out;
    }

    private static double refHellinger(double[] l, double[] r) {
        double total = 0;
        for (int i = 0; i < l.length; i++) {
            total += Math.pow(Math.sqrt(Math.max(l[i], 0)) - Math.sqrt(Math.max(r[i], 0)), 2);
        }
        return Math.sqrt(total) / Math.sqrt(2);
    }

    private static double refCosine(double[] l, double[] r) {
        double dot = 0, ln = 0, rn = 0;
        for (int i = 0; i < l.length; i++) {
            dot += l[i] * r[i]; ln += l[i] * l[i]; rn += r[i] * r[i];
        }
        double d = Math.sqrt(ln * rn);
        return d > 1e-12 ? dot / d : 0;
    }

    // ---- Reference ServingSide math (original Math.hypot + HashSet + Arrays.sort) ----

    private static double[] refCourtZoneStatistics(
            double[] residual, double[] magnitude, byte[] opened, int y0, int y1
    ) {
        int height = y1 - y0;
        int size = SS_W * height;
        byte[] localActive = new byte[size];
        double[] localMagnitudes = new double[size];
        int activePixels = 0;
        double flowX = 0, flowY = 0;
        for (int y = y0; y < y1; y++) {
            for (int x = 0; x < SS_W; x++) {
                int src = y * SS_W + x;
                int dst = (y - y0) * SS_W + x;
                localMagnitudes[dst] = magnitude[src];
                if (opened[src] != 0) {
                    localActive[dst] = 1;
                    activePixels++;
                    flowX += residual[src * 2];
                    flowY += residual[src * 2 + 1];
                }
            }
        }
        RefCC cc = refConnectedComponents(localActive, SS_W, height);
        int largest = 0;
        double cx = 0, cy = 0;
        for (int i = 0; i < cc.areas.length; i++) {
            if (cc.areas[i] > largest) {
                largest = cc.areas[i];
                cx = cc.cx[i] / Math.max(SS_W - 1, 1);
                cy = cc.cy[i] / Math.max(height - 1, 1);
            }
        }
        double total = 0;
        for (double v : localMagnitudes) total += v;
        double diag = Math.hypot(height, SS_W);
        return new double[]{
                total / size / diag,
                refServingQuantile(localMagnitudes, .9) / diag,
                (double) activePixels / size,
                (double) largest / size,
                (double) cc.areas.length / Math.max(size / 1000.0, 1),
                cx, cy,
                activePixels == 0 ? 0 : flowX / activePixels / SS_W,
                activePixels == 0 ? 0 : flowY / activePixels / height,
        };
    }

    private static double[] refFlightFeatures(float[][] pairFlows) {
        double[][] grids = new double[8][];
        double[][] rows = new double[8][];
        double[][] stats = new double[8][];
        for (int p = 0; p < 8; p++) {
            double[] flow = new double[SS_SIZE * 2];
            for (int i = 0; i < flow.length; i++) flow[i] = pairFlows[p][i];
            double[][] coeff = refAffine(flow, null);
            int stride = Math.max(1, Math.min(SS_W, SS_H) / 24);
            ArrayList<Double> sampleRes = new ArrayList<>();
            for (int y = 0; y < SS_H; y += stride) {
                for (int x = 0; x < SS_W; x += stride) {
                    double dx = x / (double) Math.max(SS_W - 1, 1);
                    double dy = y / (double) Math.max(SS_H - 1, 1);
                    int off = (y * SS_W + x) * 2;
                    double px = dx * coeff[0][0] + dy * coeff[0][1] + coeff[0][2];
                    double py = dx * coeff[1][0] + dy * coeff[1][1] + coeff[1][2];
                    sampleRes.add(Math.hypot(flow[off] - px, flow[off + 1] - py));
                }
            }
            double cutoff = refServingQuantile(sampleRes.stream().mapToDouble(Double::doubleValue).toArray(), .75);
            byte[] retained = new byte[sampleRes.size()];
            int retainedCount = 0;
            for (int i = 0; i < retained.length; i++) {
                if (sampleRes.get(i) <= cutoff) { retained[i] = 1; retainedCount++; }
            }
            if (retainedCount >= 6) coeff = refAffine(flow, retained);
            double[] flowX = new double[SS_SIZE];
            double[] flowY = new double[SS_SIZE];
            double[] mag = new double[SS_SIZE];
            double diag = Math.hypot(SS_H, SS_W);
            for (int y = 0; y < SS_H; y++) {
                for (int x = 0; x < SS_W; x++) {
                    int idx = y * SS_W + x;
                    double dx = x / (double) Math.max(SS_W - 1, 1);
                    double dy = y / (double) Math.max(SS_H - 1, 1);
                    float px = (float) (dx * coeff[0][0] + dy * coeff[0][1] + coeff[0][2]);
                    float py = (float) (dx * coeff[1][0] + dy * coeff[1][1] + coeff[1][2]);
                    float rx = (float) (flow[idx * 2] - px);
                    float ry = (float) (flow[idx * 2 + 1] - py);
                    flowX[idx] = (float) (rx / SS_W);
                    flowY[idx] = (float) (ry / SS_H);
                    mag[idx] = (float) (Math.hypot(rx, ry) / diag);
                }
            }
            double threshold = Math.max(7.5e-4, refServingQuantile(mag, .9));
            double[] energy = new double[SS_SIZE];
            for (int i = 0; i < SS_SIZE; i++) energy[i] = (float) Math.max(mag[i] - threshold, 0);
            double[] div = new double[SS_SIZE];
            for (int y = 0; y < SS_H; y++) {
                for (int x = 0; x < SS_W; x++) {
                    int idx = y * SS_W + x;
                    double dx = x == 0 ? flowX[idx + 1] - flowX[idx]
                            : x == SS_W - 1 ? flowX[idx] - flowX[idx - 1]
                            : (flowX[idx + 1] - flowX[idx - 1]) / 2;
                    double dy = y == 0 ? flowY[idx + SS_W] - flowY[idx]
                            : y == SS_H - 1 ? flowY[idx] - flowY[idx - SS_W]
                            : (flowY[idx + SS_W] - flowY[idx - SS_W]) / 2;
                    div[idx] = (float) (dx * SS_W + dy * SS_H);
                }
            }
            double total = 0;
            for (double v : energy) total += v;
            double cx = .5, cy = .5, sx = 0, sy = 0, ent = 0;
            if (total > 0) {
                cx = 0; cy = 0;
                for (int y = 0; y < SS_H; y++) for (int x = 0; x < SS_W; x++) {
                    double e = energy[y * SS_W + x];
                    cx += x / (double) Math.max(SS_W - 1, 1) * e;
                    cy += y / (double) Math.max(SS_H - 1, 1) * e;
                }
                cx /= total; cy /= total;
                double vx = 0, vy = 0;
                for (int y = 0; y < SS_H; y++) for (int x = 0; x < SS_W; x++) {
                    double e = energy[y * SS_W + x];
                    vx += Math.pow(x / (double) Math.max(SS_W - 1, 1) - cx, 2) * e;
                    vy += Math.pow(y / (double) Math.max(SS_H - 1, 1) - cy, 2) * e;
                    if (e > 0) { double prob = e / total; ent -= prob * Math.log(prob); }
                }
                sx = Math.sqrt(Math.max(0, vx / total));
                sy = Math.sqrt(Math.max(0, vy / total));
                ent /= Math.max(Math.log(SS_SIZE), 1);
            }
            double[] grid = new double[24];
            double[] rowF = new double[4];
            for (int r = 0; r < 4; r++) {
                int y0 = r * SS_H / 4, y1 = (r + 1) * SS_H / 4;
                double rt = 0, rf = 0;
                for (int c = 0; c < 6; c++) {
                    int x0 = c * SS_W / 6, x1 = (c + 1) * SS_W / 6;
                    double ct = 0;
                    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) ct += energy[y * SS_W + x];
                    grid[r * 6 + c] = total > 0 ? ct / total : 0;
                    rt += ct;
                }
                if (rt > 0) {
                    for (int y = y0; y < y1; y++) for (int x = 0; x < SS_W; x++) {
                        int idx = y * SS_W + x;
                        rf += flowY[idx] * energy[idx];
                    }
                    rowF[r] = rf / rt;
                }
            }
            byte[] active = new byte[SS_SIZE];
            for (int i = 0; i < SS_SIZE; i++) active[i] = energy[i] > 0 ? (byte) 1 : 0;
            RefCC cc = refConnectedComponents(active, SS_W, SS_H);
            int largestArea = 0;
            for (int a : cc.areas) largestArea = Math.max(largestArea, a);
            double smallThr = Math.max(4, SS_SIZE * .0025);
            Set<Integer> small = new HashSet<>();
            for (int l = 0; l < cc.areas.length; l++) if (cc.areas[l] <= smallThr) small.add(l);
            int activeCount = 0;
            double bottom = 0, top = 0, smallT = 0, smallY = 0, smallFY = 0;
            for (int y = 0; y < SS_H; y++) for (int x = 0; x < SS_W; x++) {
                int idx = y * SS_W + x;
                double e = energy[idx];
                if (e > 0) activeCount++;
                if (y >= SS_H / 2) bottom += e; else top += e;
                if (e > 0 && small.contains(cc.labels[idx])) {
                    smallT += e;
                    smallY += y / (double) Math.max(SS_H - 1, 1) * e;
                    smallFY += flowY[idx] * e;
                }
            }
            grids[p] = grid;
            rows[p] = rowF;
            stats[p] = new double[]{
                    total / SS_SIZE, activeCount / (double) SS_SIZE,
                    cx, cy, sx, sy, ent, largestArea / (double) SS_SIZE,
                    refWeightedMean(flowX, energy, total),
                    refWeightedMean(flowY, energy, total),
                    refWeightedMean(div, energy, total),
                    total > 0 ? (bottom - top) / total : 0,
                    total > 0 ? smallT / total : 0,
                    smallT > 0 ? smallY / smallT : 0,
                    smallT > 0 ? smallFY / smallT : 0,
            };
        }
        double[] out = new double[155];
        ServingSideFeatureExtractor.assembleFlightFeatures(grids, rows, stats, out, 0);
        return out;
    }

    private static double[][] refAffine(double[] flow, byte[] retained) {
        int stride = Math.max(1, Math.min(SS_W, SS_H) / 24);
        double[] m = new double[9], tx = new double[3], ty = new double[3];
        int si = 0;
        for (int y = 0; y < SS_H; y += stride) for (int x = 0; x < SS_W; x += stride) {
            boolean inc = retained == null || retained[si] != 0;
            si++;
            if (!inc) continue;
            double[] d = {x / (double) Math.max(SS_W - 1, 1), y / (double) Math.max(SS_H - 1, 1), 1};
            int off = (y * SS_W + x) * 2;
            for (int r = 0; r < 3; r++) {
                tx[r] += d[r] * flow[off];
                ty[r] += d[r] * flow[off + 1];
                for (int c = 0; c < 3; c++) m[r * 3 + c] += d[r] * d[c];
            }
        }
        return new double[][]{refSolve3(m, tx), refSolve3(m, ty)};
    }

    private static double[] refSolve3(double[] m, double[] v) {
        double[][] w = {{m[0], m[1], m[2], v[0]}, {m[3], m[4], m[5], v[1]}, {m[6], m[7], m[8], v[2]}};
        for (int c = 0; c < 3; c++) {
            int piv = c;
            for (int r = c + 1; r < 3; r++) if (Math.abs(w[r][c]) > Math.abs(w[piv][c])) piv = r;
            double[] sw = w[c]; w[c] = w[piv]; w[piv] = sw;
            if (Math.abs(w[c][c]) < 1e-12) return new double[3];
            for (int r = c + 1; r < 3; r++) {
                double f = w[r][c] / w[c][c];
                for (int i = c; i < 4; i++) w[r][i] -= f * w[c][i];
            }
        }
        double[] res = new double[3];
        for (int r = 2; r >= 0; r--) {
            double val = w[r][3];
            for (int c = r + 1; c < 3; c++) val -= w[r][c] * res[c];
            res[r] = val / w[r][r];
        }
        return res;
    }

    private record RefCC(int[] labels, int[] areas, double[] cx, double[] cy) {}

    private static RefCC refConnectedComponents(byte[] active, int width, int height) {
        int[] labels = new int[active.length];
        Arrays.fill(labels, -1);
        int[] queue = new int[active.length];
        ArrayList<Integer> areas = new ArrayList<>();
        ArrayList<Double> cx = new ArrayList<>();
        ArrayList<Double> cy = new ArrayList<>();
        for (int origin = 0; origin < active.length; origin++) {
            if (active[origin] == 0 || labels[origin] != -1) continue;
            int label = areas.size(), head = 0, tail = 0;
            long sx = 0, sy = 0;
            queue[tail++] = origin;
            labels[origin] = label;
            while (head < tail) {
                int idx = queue[head++];
                int y = idx / width, x = idx - y * width;
                sx += x; sy += y;
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= height) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        if (dx == 0 && dy == 0) continue;
                        int nx = x + dx;
                        if (nx < 0 || nx >= width) continue;
                        int next = ny * width + nx;
                        if (active[next] != 0 && labels[next] == -1) {
                            labels[next] = label;
                            queue[tail++] = next;
                        }
                    }
                }
            }
            areas.add(tail);
            cx.add(sx / (double) tail);
            cy.add(sy / (double) tail);
        }
        return new RefCC(
                labels,
                areas.stream().mapToInt(Integer::intValue).toArray(),
                cx.stream().mapToDouble(Double::doubleValue).toArray(),
                cy.stream().mapToDouble(Double::doubleValue).toArray()
        );
    }

    private static double refWeightedMean(double[] values, double[] weights, double total) {
        if (total <= 0) return 0;
        double sum = 0;
        for (int i = 0; i < values.length; i++) sum += values[i] * weights[i];
        return sum / total;
    }
}
