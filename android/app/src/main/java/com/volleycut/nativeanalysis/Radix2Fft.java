package com.volleycut.nativeanalysis;

import java.util.Arrays;

final class Radix2Fft {
    private final int size;
    private final int[] bitReversed;
    private final double[] cos;
    private final double[] sin;
    private final double[] real;
    private final double[] imaginary;

    Radix2Fft(int size) {
        if (Integer.bitCount(size) != 1) throw new IllegalArgumentException("FFT size must be a power of two");
        this.size = size;
        int levels = 31 - Integer.numberOfLeadingZeros(size);
        this.bitReversed = new int[size];
        for (int i = 0; i < size; i++) {
            this.bitReversed[i] = Integer.reverse(i) >>> (32 - levels);
        }
        this.cos = new double[size / 2];
        this.sin = new double[size / 2];
        for (int i = 0; i < size / 2; i++) {
            cos[i] = Math.cos(2 * Math.PI * i / size);
            sin[i] = Math.sin(2 * Math.PI * i / size);
        }
        this.real = new double[size];
        this.imaginary = new double[size];
    }

    float[] magnitudes(float[] input) {
        float[] magnitudes = new float[size / 2 + 1];
        magnitudes(input, magnitudes);
        return magnitudes;
    }

    void magnitudes(float[] input, float[] output) {
        if (input.length != size) throw new IllegalArgumentException("FFT input size mismatch");
        if (output.length != size / 2 + 1) throw new IllegalArgumentException("FFT output size mismatch");
        Arrays.fill(imaginary, 0.0);
        for (int i = 0; i < size; i++) {
            real[bitReversed[i]] = input[i];
        }
        for (int block = 2; block <= size; block <<= 1) {
            int half = block >>> 1;
            int tableStep = size / block;
            for (int start = 0; start < size; start += block) {
                for (int j = 0; j < half; j++) {
                    int table = j * tableStep;
                    int even = start + j;
                    int odd = even + half;
                    double oddReal = real[odd] * cos[table] + imaginary[odd] * sin[table];
                    double oddImaginary = -real[odd] * sin[table] + imaginary[odd] * cos[table];
                    real[odd] = real[even] - oddReal;
                    imaginary[odd] = imaginary[even] - oddImaginary;
                    real[even] += oddReal;
                    imaginary[even] += oddImaginary;
                }
            }
        }
        for (int i = 0; i < output.length; i++) {
            double r = real[i];
            double im = imaginary[i];
            output[i] = (float) Math.sqrt(r * r + im * im);
        }
    }
}
