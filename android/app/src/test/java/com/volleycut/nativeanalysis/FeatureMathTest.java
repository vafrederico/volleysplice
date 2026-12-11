package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

import org.junit.Test;

import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Random;

public final class FeatureMathTest {
    @Test
    public void quantileMatchesSortedReferenceBitForBitWithoutMutatingInput() {
        Random random = new Random(101L);
        int[] lengths = {0, 1, 2, 3, 17, 100, 1023};
        double[] percentiles = {0.0, 0.01, 0.2, 0.5, 0.85, 0.9, 1.0};
        for (int length : lengths) {
            float[][] datasets = new float[5][];
            datasets[0] = new float[length];
            for (int i = 0; i < length; i++) datasets[0][i] = (random.nextFloat() - 0.5f) * 200f;
            datasets[1] = new float[length];
            Arrays.fill(datasets[1], 4.25f);
            datasets[2] = new float[length];
            for (int i = 0; i < length; i++) datasets[2][i] = i % 5 == 0 ? random.nextFloat() : 0f;
            datasets[3] = new float[length];
            for (int i = 0; i < length; i++) datasets[3][i] = length - i;
            datasets[4] = new float[length];
            for (int i = 0; i < length; i++) datasets[4][i] = (i % 3 == 0) ? -0.0f : (i % 3 == 1 ? 0.0f : 1.0f);

            for (float[] data : datasets) {
                float[] snapshot = data.clone();
                for (double percentile : percentiles) {
                    float expected = referenceQuantile(data, percentile);
                    float actual = FeatureMath.quantile(data, percentile);
                    assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual));
                    assertArrayEquals(snapshot, data, 0f);
                }
            }
        }
    }

    @Test
    public void percentileRanksMatchesBoxedReferenceBitForBit() {
        Random random = new Random(202L);
        int[] rowCounts = {0, 1, 2, 23, 24, 25, 250};
        int[] columnCounts = {1, 7, 104};
        for (int rows : rowCounts) {
            for (int columns : columnCounts) {
                float[] values = new float[rows * columns];
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < columns; c++) {
                        int idx = r * columns + c;
                        if (c % 5 == 0) {
                            values[idx] = 1.0f; // constant column
                        } else if (c % 5 == 1) {
                            values[idx] = r; // already ascending
                        } else if (c % 5 == 2) {
                            values[idx] = rows - r; // descending
                        } else if (c % 5 == 3) {
                            int bucket = random.nextInt(6);
                            values[idx] = bucket == 0 ? -0.0f : bucket == 1 ? 0.0f : bucket * 0.5f;
                        } else {
                            values[idx] = (random.nextFloat() - 0.5f) * 100f;
                        }
                    }
                }
                float[] expected = referencePercentileRanks(values, rows, columns);
                float[] actual = FeatureMath.percentileRanks(values, rows, columns);
                assertEquals(expected.length, actual.length);
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]));
                }
            }
        }
    }

    @Test
    public void contextualizeTwoPointerMatchesBinarySearchReference() {
        Random random = new Random(303L);
        List<String> names = FeatureSchema.BASE;
        int columns = names.size();
        int rows = 120;
        float[] base = new float[rows * columns];
        for (int i = 0; i < base.length; i++) base[i] = random.nextFloat() * 10f;

        // 1. Uniform 4 Hz monotonic timestamps
        double[] uniform = new double[rows];
        for (int i = 0; i < rows; i++) uniform[i] = i * 0.25;
        assertContextualizeMatchesReference(uniform, base, names);

        // 2. Non-uniform monotonic timestamps with ties and gaps
        double[] gapped = new double[rows];
        double t = 0.5;
        for (int i = 0; i < rows; i++) {
            if (i % 11 == 0) t += 1.7;
            else if (i % 7 != 0) t += 0.13 + (i % 4) * 0.07;
            gapped[i] = t;
        }
        assertContextualizeMatchesReference(gapped, base, names);

        // 3. Non-monotonic timestamps (fallback path)
        double[] nonMonotonic = uniform.clone();
        nonMonotonic[10] = 50.0;
        nonMonotonic[11] = 2.0;
        assertContextualizeMatchesReference(nonMonotonic, base, names);
    }

    private static void assertContextualizeMatchesReference(
            double[] times, float[] base, List<String> names
    ) {
        float[] actual = FeatureMath.contextualize(times, base, names);
        float[] expected = referenceContextualize(times, base, names);
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]));
        }
    }

    private static float referenceQuantile(float[] values, double percentile) {
        if (values.length == 0) return 0;
        float[] sorted = values.clone();
        Arrays.sort(sorted);
        double position = (sorted.length - 1) * Math.max(0, Math.min(1, percentile));
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        double weight = position - lower;
        return (float) (sorted[lower] * (1 - weight) + sorted[upper] * weight);
    }

    private static float[] referencePercentileRanks(float[] values, int rows, int columns) {
        if (rows == 0) return values.clone();
        if (rows == 1) {
            float[] single = new float[columns];
            Arrays.fill(single, 0.5f);
            return single;
        }
        float[] result = new float[values.length];
        Integer[] order = new Integer[rows];
        for (int column = 0; column < columns; column++) {
            for (int row = 0; row < rows; row++) order[row] = row;
            int selectedColumn = column;
            Arrays.sort(order, Comparator.comparingDouble(row -> values[row * columns + selectedColumn]));
            int start = 0;
            while (start < rows) {
                float value = values[order[start] * columns + column];
                int end = start + 1;
                while (end < rows && values[order[end] * columns + column] == value) end++;
                float midrank = (float) ((start + end - 1) / 2.0 / (rows - 1));
                for (int i = start; i < end; i++) result[order[i] * columns + column] = midrank;
                start = end;
            }
        }
        return result;
    }

    private static float[] referenceContextualize(double[] times, float[] base, List<String> featureNames) {
        int rows = times.length;
        int columns = featureNames.size();
        float[] ranked = referencePercentileRanks(base, rows, columns);
        for (int column = 0; column < columns; column++) {
            if (!FeatureSchema.ABSOLUTE.contains(featureNames.get(column))) continue;
            for (int row = 0; row < rows; row++) ranked[row * columns + column] = base[row * columns + column];
        }
        int blockColumns = columns * FeatureSchema.CONTEXT_OFFSETS_SECONDS.length;
        float[] output = new float[rows * blockColumns];
        for (int block = 0; block < FeatureSchema.CONTEXT_OFFSETS_SECONDS.length; block++) {
            int offset = FeatureSchema.CONTEXT_OFFSETS_SECONDS[block];
            for (int row = 0; row < rows; row++) {
                double target = times[row] + offset;
                int source;
                if (target <= times[0]) source = 0;
                else if (target >= times[rows - 1]) source = rows - 1;
                else {
                    int right = Math.min(rows - 1, FeatureMath.lowerBound(times, target));
                    int left = Math.max(0, right - 1);
                    source = Math.abs(times[left] - target) <= Math.abs(times[right] - target) ? left : right;
                }
                System.arraycopy(ranked, source * columns, output, row * blockColumns + block * columns, columns);
            }
        }
        return output;
    }
}
