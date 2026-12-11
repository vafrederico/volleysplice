#include "yuv_common.h"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
using volleycut_yuv::DirectPlane;
using volleycut_yuv::ScopedScratch;
using volleycut_yuv::clamp255;
using volleycut_yuv::invalid;
using volleycut_yuv::resolvePlane;
using volleycut_yuv::roundEvenInt;
using volleycut_yuv::yuvToRgb;

inline int javaRoundFloat(float value) {
    const double d = static_cast<double>(value);
    const double f = std::floor(d);
    return static_cast<int>(static_cast<int64_t>(f) + ((d - f) >= 0.5 ? 1 : 0));
}

inline int64_t javaRoundDouble(double value) {
    const double f = std::floor(value);
    return static_cast<int64_t>(f) + ((value - f) >= 0.5 ? 1 : 0);
}

inline int64_t monotonicNanos() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000LL + int64_t(ts.tv_nsec);
}

template <int Rotation>
void neuralPrepareOriented(const DirectPlane& yPlane, const DirectPlane& uPlane,
                           const DirectPlane& vPlane, const jint* tables,
                           int srcLeft, int srcTop, int srcWidth, int srcHeight,
                           int x0, int y0, int xStart, int xStop, int yStart, int yStop,
                           int size,
                           const int* ixArr, const int* ix1Arr, const float* dxArr,
                           const int* iyArr, const int* iy1Arr, const float* dyArr,
                           float* outR, float* outG, float* outB) {
    const uint8_t* yData = yPlane.data;
    const uint8_t* uData = uPlane.data;
    const uint8_t* vData = vPlane.data;
    const int yRow = yPlane.row, yPix = yPlane.pixel;
    const int uRow = uPlane.row, uPix = uPlane.pixel;
    const int vRow = vPlane.row, vPix = vPlane.pixel;

    auto sampleAt = [&](int ox, int oy, int& r, int& g, int& b) {
        int sx = ox, sy = oy;
        if constexpr (Rotation == 90) {
            sx = oy; sy = srcHeight - 1 - ox;
        } else if constexpr (Rotation == 180) {
            sx = srcWidth - 1 - ox; sy = srcHeight - 1 - oy;
        } else if constexpr (Rotation == 270) {
            sx = srcWidth - 1 - oy; sy = ox;
        }
        const int px = srcLeft + sx;
        const int py = srcTop + sy;
        const int cx = px >> 1;
        const int cy = py >> 1;
        yuvToRgb(yData[int64_t(py) * yRow + int64_t(px) * yPix],
                 uData[int64_t(cy) * uRow + int64_t(cx) * uPix],
                 vData[int64_t(cy) * vRow + int64_t(cx) * vPix],
                 tables, r, g, b);
    };

    const int xCount = xStop - xStart;
    const int yCount = yStop - yStart;
    for (int yi = 0; yi < yCount; ++yi) {
        const int y = yStart + yi;
        const int oy0 = y0 + iyArr[yi];
        const int oy1 = y0 + iy1Arr[yi];
        const float dy = dyArr[yi];
        const float omy = 1.0f - dy;
        const int rowBase = y * size;
        for (int xi = 0; xi < xCount; ++xi) {
            const int x = xStart + xi;
            const int ox0 = x0 + ixArr[xi];
            const int ox1 = x0 + ix1Arr[xi];
            const float dx = dxArr[xi];
            const float omx = 1.0f - dx;

            int ra, ga, ba, rb, gb, bb, rc, gc, bc, rd, gd, bd;
            sampleAt(ox0, oy0, ra, ga, ba);
            sampleAt(ox1, oy0, rb, gb, bb);
            sampleAt(ox0, oy1, rc, gc, bc);
            sampleAt(ox1, oy1, rd, gd, bd);

            // Preserve Java's exact left-associative float arithmetic (with -ffp-contract=off).
            const float rVal = (((static_cast<float>(ra) * omx) * omy
                               + (static_cast<float>(rb) * dx) * omy)
                               + (static_cast<float>(rc) * omx) * dy)
                               + (static_cast<float>(rd) * dx) * dy;
            const float gVal = (((static_cast<float>(ga) * omx) * omy
                               + (static_cast<float>(gb) * dx) * omy)
                               + (static_cast<float>(gc) * omx) * dy)
                               + (static_cast<float>(gd) * dx) * dy;
            const float bVal = (((static_cast<float>(ba) * omx) * omy
                               + (static_cast<float>(bb) * dx) * omy)
                               + (static_cast<float>(bc) * omx) * dy)
                               + (static_cast<float>(bd) * dx) * dy;

            const int outIdx = rowBase + x;
            outR[outIdx] = (rVal / 255.0f - 0.485f) / 0.229f;
            outG[outIdx] = (gVal / 255.0f - 0.456f) / 0.224f;
            outB[outIdx] = (bVal / 255.0f - 0.406f) / 0.225f;
        }
    }
}

// OpenCV 4.12.0 RGB2HSV_b exact fixed-point 8-bit saturation reciprocal table (hsv_shift = 12).
const int* opencvHsvSdivTable() {
    static int table[256] = {};
    static const bool init = []() {
        table[0] = 0;
        for (int i = 1; i < 256; ++i) {
            table[i] = roundEvenInt(static_cast<double>(255 << 12) / static_cast<double>(i));
        }
        return true;
    }();
    (void)init;
    return table;
}

float quantileInPlace(float* data, int n, double percentile) {
    if (n <= 0) return 0.0f;
    const double p = std::max(0.0, std::min(1.0, percentile));
    const double position = static_cast<double>(n - 1) * p;
    const int lower = static_cast<int>(std::floor(position));
    const int upper = static_cast<int>(std::ceil(position));
    const double weight = position - lower;
    std::nth_element(data, data + lower, data + n);
    const float lo = data[lower];
    if (upper == lower) return lo;
    const float hi = *std::min_element(data + lower + 1, data + n);
    return static_cast<float>(lo * (1.0 - weight) + hi * weight);
}

float quantileFromHist256(const int hist[256], int n, double percentile) {
    if (n <= 0) return 0.0f;
    const double p = std::max(0.0, std::min(1.0, percentile));
    const double position = static_cast<double>(n - 1) * p;
    const int lower = static_cast<int>(std::floor(position));
    const int upper = static_cast<int>(std::ceil(position));
    const double weight = position - lower;
    int cum = 0, loVal = 0, hiVal = 0;
    bool haveLo = false;
    for (int v = 0; v < 256; ++v) {
        cum += hist[v];
        if (!haveLo && cum > lower) { loVal = v; haveLo = true; }
        if (cum > upper) { hiVal = v; break; }
    }
    return static_cast<float>(loVal * (1.0 - weight) + hiVal * weight);
}

struct PointSampleScratch {
    std::vector<jint> yOff, uOff, vOff;
    std::vector<uint8_t> out;
};
thread_local PointSampleScratch gPointSampleScratch;

// Unified point-sampling YUV -> Gray / BGR kernel sharing a single thread_local scratch pool.
template <bool ToBgr>
void yuvPointSample(JNIEnv* env,
                    jobject yBuffer, jint yRow, jint yPixel, jint yLimit,
                    jobject uBuffer, jint uRow, jint uPixel, jint uLimit,
                    jobject vBuffer, jint vRow, jint vPixel, jint vLimit,
                    jintArray yOffsets, jintArray uOffsets, jintArray vOffsets,
                    jintArray tables, jbyteArray output) {
    constexpr int kChannels = ToBgr ? 3 : 1;
    if (!yOffsets || !uOffsets || !vOffsets || !tables || !output
            || env->GetArrayLength(tables) != 1280) {
        invalid(env, ToBgr ? "Invalid yuvPointToBgr arguments" : "Invalid yuvPointToGray arguments");
        return;
    }
    const jsize n = env->GetArrayLength(yOffsets);
    if (n < 0 || int64_t(n) > std::numeric_limits<int>::max() / kChannels
            || env->GetArrayLength(uOffsets) != n
            || env->GetArrayLength(vOffsets) != n
            || env->GetArrayLength(output) != n * kChannels) {
        invalid(env, ToBgr ? "Mismatched yuvPointToBgr array lengths" : "Mismatched yuvPointToGray array lengths");
        return;
    }
    DirectPlane yPlane{}, uPlane{}, vPlane{};
    if (!resolvePlane(env, yBuffer, yRow, yPixel, 0, yLimit, yPlane)
            || !resolvePlane(env, uBuffer, uRow, uPixel, 0, uLimit, uPlane)
            || !resolvePlane(env, vBuffer, vRow, vPixel, 0, vLimit, vPlane)) {
        return;
    }
    if (n == 0) return;

    jint colorTables[1280];
    env->GetIntArrayRegion(tables, 0, 1280, colorTables);

    const size_t outBytes = size_t(n) * kChannels;
    constexpr size_t kOffsetCap = 262144;
    ScopedScratch<jint, kOffsetCap> yOff(gPointSampleScratch.yOff, size_t(n));
    ScopedScratch<jint, kOffsetCap> uOff(gPointSampleScratch.uOff, size_t(n));
    ScopedScratch<jint, kOffsetCap> vOff(gPointSampleScratch.vOff, size_t(n));
    ScopedScratch<uint8_t, kOffsetCap * 3> outBuf(gPointSampleScratch.out, outBytes);

    jint* yOffPtr = yOff.data();
    jint* uOffPtr = uOff.data();
    jint* vOffPtr = vOff.data();
    uint8_t* outPtr = outBuf.data();

    env->GetIntArrayRegion(yOffsets, 0, n, yOffPtr);
    env->GetIntArrayRegion(uOffsets, 0, n, uOffPtr);
    env->GetIntArrayRegion(vOffsets, 0, n, vOffPtr);
    if (env->ExceptionCheck()) return;

    const uint32_t yLimU = static_cast<uint32_t>(yPlane.remaining);
    const uint32_t uLimU = static_cast<uint32_t>(uPlane.remaining);
    const uint32_t vLimU = static_cast<uint32_t>(vPlane.remaining);
    for (jsize i = 0; i < n; ++i) {
        if (static_cast<uint32_t>(yOffPtr[i]) >= yLimU
                || static_cast<uint32_t>(uOffPtr[i]) >= uLimU
                || static_cast<uint32_t>(vOffPtr[i]) >= vLimU) {
            invalid(env, "Point-sampling offset exceeds YUV plane limit");
            return;
        }
    }

    const uint8_t* yData = yPlane.data;
    const uint8_t* uData = uPlane.data;
    const uint8_t* vData = vPlane.data;
    if constexpr (ToBgr) {
        uint8_t* dst = outPtr;
        for (jsize i = 0; i < n; ++i, dst += 3) {
            int r, g, b;
            yuvToRgb(yData[yOffPtr[i]], uData[uOffPtr[i]], vData[vOffPtr[i]], colorTables, r, g, b);
            dst[0] = static_cast<uint8_t>(b);
            dst[1] = static_cast<uint8_t>(g);
            dst[2] = static_cast<uint8_t>(r);
        }
    } else {
        // Matches OpenCV 4.12.0 COLOR_RGBA2GRAY (15-bit fixed-point RY15/GY15/BY15).
        for (jsize i = 0; i < n; ++i) {
            int r, g, b;
            yuvToRgb(yData[yOffPtr[i]], uData[uOffPtr[i]], vData[vOffPtr[i]], colorTables, r, g, b);
            outPtr[i] = static_cast<uint8_t>((r * 9798 + g * 19235 + b * 3735 + 16384) >> 15);
        }
    }

    env->SetByteArrayRegion(output, 0, static_cast<jsize>(outBytes), reinterpret_cast<const jbyte*>(outPtr));
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_video_NativeYuvArea_neuralPrepare(JNIEnv* env, jclass,
        jobject yBuffer, jint yRow, jint yPixel, jint yPos, jint yLimit,
        jobject uBuffer, jint uRow, jint uPixel, jint uPos, jint uLimit,
        jobject vBuffer, jint vRow, jint vPixel, jint vPos, jint vLimit,
        jintArray geometry, jintArray tables, jfloatArray output) {
    if (!geometry || !tables || !output
            || env->GetArrayLength(geometry) != 14
            || env->GetArrayLength(tables) != 1280) {
        invalid(env, "Invalid neural prepare arguments");
        return;
    }
    jint g[14];
    env->GetIntArrayRegion(geometry, 0, 14, g);
    const int srcLeft = g[0], srcTop = g[1], srcWidth = g[2], srcHeight = g[3];
    const int x0 = g[4], y0 = g[5], width = g[6], height = g[7];
    const int rw = g[8], rh = g[9], left = g[10], top = g[11];
    const int size = g[12], rotation = g[13];

    if (size <= 0 || int64_t(size) * size > std::numeric_limits<int>::max() / 3
            || env->GetArrayLength(output) < size * size * 3
            || (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270)
            || srcLeft < 0 || srcTop < 0 || srcWidth <= 0 || srcHeight <= 0) {
        invalid(env, "Invalid neural prepare geometry");
        return;
    }

    const int xStart = std::max(0, left);
    const int xStop = std::min(size, left + rw);
    const int yStart = std::max(0, top);
    const int yStop = std::min(size, top + rh);
    const bool hasInside = (xStart < xStop) && (yStart < yStop);

    DirectPlane yPlane{}, uPlane{}, vPlane{};
    jint colorTables[1280];
    std::vector<int> ixArr, ix1Arr, iyArr, iy1Arr;
    std::vector<float> dxArr, dyArr;

    if (hasInside) {
        if (width <= 0 || height <= 0 || rw <= 0 || rh <= 0) {
            invalid(env, "Invalid neural prepare ROI dimensions");
            return;
        }
        if (!resolvePlane(env, yBuffer, yRow, yPixel, yPos, yLimit, yPlane)
                || !resolvePlane(env, uBuffer, uRow, uPixel, uPos, uLimit, uPlane)
                || !resolvePlane(env, vBuffer, vRow, vPixel, vPos, vLimit, vPlane)) {
            return;
        }

        const int xCount = xStop - xStart;
        const int yCount = yStop - yStart;
        ixArr.resize(xCount); ix1Arr.resize(xCount); dxArr.resize(xCount);
        iyArr.resize(yCount); iy1Arr.resize(yCount); dyArr.resize(yCount);

        int minOx = std::numeric_limits<int>::max(), maxOx = std::numeric_limits<int>::min();
        for (int xi = 0; xi < xCount; ++xi) {
            const double sx = std::max(0.0, std::min(double(width - 1),
                    (double(xStart + xi - left) + 0.5) * width / rw - 0.5));
            const int ix = static_cast<int>(sx);
            const int ix1 = std::min(width - 1, ix + 1);
            ixArr[xi] = ix; ix1Arr[xi] = ix1; dxArr[xi] = static_cast<float>(sx - ix);
            minOx = std::min(minOx, x0 + ix); maxOx = std::max(maxOx, x0 + ix1);
        }

        int minOy = std::numeric_limits<int>::max(), maxOy = std::numeric_limits<int>::min();
        for (int yi = 0; yi < yCount; ++yi) {
            const double sy = std::max(0.0, std::min(double(height - 1),
                    (double(yStart + yi - top) + 0.5) * height / rh - 0.5));
            const int iy = static_cast<int>(sy);
            const int iy1 = std::min(height - 1, iy + 1);
            iyArr[yi] = iy; iy1Arr[yi] = iy1; dyArr[yi] = static_cast<float>(sy - iy);
            minOy = std::min(minOy, y0 + iy); maxOy = std::max(maxOy, y0 + iy1);
        }

        int minPx, maxPx, minPy, maxPy;
        if (rotation == 90) {
            minPx = srcLeft + minOy; maxPx = srcLeft + maxOy;
            minPy = srcTop + srcHeight - 1 - maxOx; maxPy = srcTop + srcHeight - 1 - minOx;
        } else if (rotation == 180) {
            minPx = srcLeft + srcWidth - 1 - maxOx; maxPx = srcLeft + srcWidth - 1 - minOx;
            minPy = srcTop + srcHeight - 1 - maxOy; maxPy = srcTop + srcHeight - 1 - minOy;
        } else if (rotation == 270) {
            minPx = srcLeft + srcWidth - 1 - maxOy; maxPx = srcLeft + srcWidth - 1 - minOy;
            minPy = srcTop + minOx; maxPy = srcTop + maxOx;
        } else {
            minPx = srcLeft + minOx; maxPx = srcLeft + maxOx;
            minPy = srcTop + minOy; maxPy = srcTop + maxOy;
        }

        const int64_t lastY = int64_t(maxPy) * yPlane.row + int64_t(maxPx) * yPlane.pixel;
        const int64_t lastU = int64_t(maxPy / 2) * uPlane.row + int64_t(maxPx / 2) * uPlane.pixel;
        const int64_t lastV = int64_t(maxPy / 2) * vPlane.row + int64_t(maxPx / 2) * vPlane.pixel;
        if (minPx < 0 || minPy < 0
                || lastY >= yPlane.remaining || lastU >= uPlane.remaining || lastV >= vPlane.remaining) {
            invalid(env, "YUV plane does not contain the neural prepare ROI within its limit");
            return;
        }

        env->GetIntArrayRegion(tables, 0, 1280, colorTables);
        if (env->ExceptionCheck()) return;
    }

    const int plane = size * size;
    const size_t totalFloats = size_t(plane) * 3;
    thread_local std::vector<float> scratch;
    ScopedScratch<float, 3 * 512 * 512> outBuf(scratch, totalFloats);
    float* outR = outBuf.data();
    float* outG = outR + plane;
    float* outB = outR + 2 * plane;

    const float padR = (0.0f / 255.0f - 0.485f) / 0.229f;
    const float padG = (0.0f / 255.0f - 0.456f) / 0.224f;
    const float padB = (0.0f / 255.0f - 0.406f) / 0.225f;
    auto fillPad = [&](int offset, int count) {
        std::fill_n(outR + offset, count, padR);
        std::fill_n(outG + offset, count, padG);
        std::fill_n(outB + offset, count, padB);
    };

    if (!hasInside) {
        fillPad(0, plane);
    } else {
        if (yStart > 0) fillPad(0, yStart * size);
        if (yStop < size) fillPad(yStop * size, (size - yStop) * size);
        if (xStart > 0 || xStop < size) {
            for (int y = yStart; y < yStop; ++y) {
                const int rowOff = y * size;
                if (xStart > 0) fillPad(rowOff, xStart);
                if (xStop < size) fillPad(rowOff + xStop, size - xStop);
            }
        }
        auto dispatch = [&](auto rotTag) {
            neuralPrepareOriented<decltype(rotTag)::value>(
                    yPlane, uPlane, vPlane, colorTables,
                    srcLeft, srcTop, srcWidth, srcHeight, x0, y0,
                    xStart, xStop, yStart, yStop, size,
                    ixArr.data(), ix1Arr.data(), dxArr.data(),
                    iyArr.data(), iy1Arr.data(), dyArr.data(),
                    outR, outG, outB);
        };
        if (rotation == 90) dispatch(std::integral_constant<int, 90>{});
        else if (rotation == 180) dispatch(std::integral_constant<int, 180>{});
        else if (rotation == 270) dispatch(std::integral_constant<int, 270>{});
        else dispatch(std::integral_constant<int, 0>{});
    }

    env->SetFloatArrayRegion(output, 0, static_cast<jsize>(totalFloats), outBuf.data());
}

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_video_NativeYuvArea_neuralQuality(JNIEnv* env, jclass,
        jfloatArray chw, jint size, jint left, jint top, jint w, jint h,
        jfloatArray outQuality) {
    if (!chw || !outQuality || env->GetArrayLength(outQuality) != 6
            || size <= 0 || w <= 0 || h <= 0 || left < 0 || top < 0
            || left + w > size || top + h > size
            || int64_t(size) * size > std::numeric_limits<int>::max() / 3
            || env->GetArrayLength(chw) < size * size * 3) {
        invalid(env, "Invalid neural quality arguments");
        return;
    }

    const int plane = size * size;
    const int n = w * h;
    thread_local std::vector<float> grayRetained;
    ScopedScratch<float, 512 * 512> grayBuf(grayRetained, size_t(n));
    float* gray = grayBuf.data();

    const float* chwPtr = static_cast<const float*>(env->GetPrimitiveArrayCritical(chw, nullptr));
    if (!chwPtr) return;

    double sum = 0.0, squares = 0.0, clipped = 0.0;
    const float* rPlane = chwPtr;
    const float* gPlane = chwPtr + plane;
    const float* bPlane = chwPtr + 2 * plane;
    const float clipLow = 2.0f / 255.0f;
    const float clipHigh = 253.0f / 255.0f;

    for (int y = 0; y < h; ++y) {
        const int rowOff = (y + top) * size + left;
        float* grayRow = gray + y * w;
        for (int x = 0; x < w; ++x) {
            const int i = rowOff + x;
            const int r = javaRoundFloat((rPlane[i] * 0.229f + 0.485f) * 255.0f);
            const int g = javaRoundFloat((gPlane[i] * 0.224f + 0.456f) * 255.0f);
            const int b = javaRoundFloat((bPlane[i] * 0.225f + 0.406f) * 255.0f);
            const float v = static_cast<float>(javaRoundDouble(0.299 * r + 0.587 * g + 0.114 * b)) / 255.0f;
            grayRow[x] = v;
            sum += v;
            squares += static_cast<double>(v * v);
            if (v <= clipLow || v >= clipHigh) clipped += 1.0;
        }
    }
    env->ReleasePrimitiveArrayCritical(chw, const_cast<float*>(chwPtr), JNI_ABORT);

    double lapSum = 0.0, lapSquares = 0.0;
    for (int y = 0; y < h; ++y) {
        const int yu = (y == 0) ? std::min(1, h - 1) : (y - 1);
        const int yd = (y == h - 1) ? std::max(0, h - 2) : (y + 1);
        const float* rowC = gray + y * w;
        const float* rowU = gray + yu * w;
        const float* rowD = gray + yd * w;
        auto accumLap = [&](int x, int xl, int xr) {
            const double v = static_cast<double>(
                    (((rowC[xl] + rowC[xr]) + rowU[x]) + rowD[x]) - 4.0f * rowC[x]);
            lapSum += v;
            lapSquares += v * v;
        };
        accumLap(0, std::min(1, w - 1), w == 1 ? 0 : 1);
        for (int x = 1; x < w - 1; ++x) accumLap(x, x - 1, x + 1);
        if (w > 1) accumLap(w - 1, w - 2, std::max(0, w - 2));
    }

    const double dn = static_cast<double>(n);
    const jfloat result[6] = {
        static_cast<float>(n) / static_cast<float>(plane),
        static_cast<float>(sum / dn),
        static_cast<float>(std::sqrt(std::max(0.0, squares / dn - sum * sum / dn / dn))),
        static_cast<float>(std::max(0.0, lapSquares / dn - lapSum * lapSum / dn / dn)),
        static_cast<float>(clipped / dn),
        0.0f
    };
    env->SetFloatArrayRegion(outQuality, 0, 6, result);
}

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_video_NativeYuvArea_yuvPointToGray(JNIEnv* env, jclass,
        jobject yBuffer, jint yRow, jint yPixel, jint yLimit,
        jobject uBuffer, jint uRow, jint uPixel, jint uLimit,
        jobject vBuffer, jint vRow, jint vPixel, jint vLimit,
        jintArray yOffsets, jintArray uOffsets, jintArray vOffsets,
        jintArray tables, jbyteArray outGray) {
    yuvPointSample<false>(env, yBuffer, yRow, yPixel, yLimit, uBuffer, uRow, uPixel, uLimit,
            vBuffer, vRow, vPixel, vLimit, yOffsets, uOffsets, vOffsets, tables, outGray);
}

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_video_NativeYuvArea_yuvPointToBgr(JNIEnv* env, jclass,
        jobject yBuffer, jint yRow, jint yPixel, jint yLimit,
        jobject uBuffer, jint uRow, jint uPixel, jint uLimit,
        jobject vBuffer, jint vRow, jint vPixel, jint vLimit,
        jintArray yOffsets, jintArray uOffsets, jintArray vOffsets,
        jintArray tables, jbyteArray outBgr) {
    yuvPointSample<true>(env, yBuffer, yRow, yPixel, yLimit, uBuffer, uRow, uPixel, uLimit,
            vBuffer, vRow, vPixel, vLimit, yOffsets, uOffsets, vOffsets, tables, outBgr);
}

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_video_NativeYuvArea_reduceVisualFeatures(JNIEnv* env, jclass,
        jint width, jint height,
        jlong rgbaAddr, jlong grayAddr, jlong prevGrayAddr,
        jlong edgesAddr, jlong laplacianAddr,
        jlong gradXAddr, jlong gradYAddr, jlong flowAddr,
        jdouble shiftX, jdouble shiftY, jdouble shiftResponse,
        jfloatArray outFeatures, jlongArray outTimingsNs) {
    if (width <= 0 || height <= 0
            || int64_t(width) * height > std::numeric_limits<int>::max() / 4
            || rgbaAddr == 0 || grayAddr == 0 || edgesAddr == 0
            || laplacianAddr == 0 || gradXAddr == 0 || gradYAddr == 0
            || (prevGrayAddr != 0 && flowAddr == 0)
            || !outFeatures || env->GetArrayLength(outFeatures) != 73
            || (outTimingsNs != nullptr && env->GetArrayLength(outTimingsNs) < 2)) {
        invalid(env, "Invalid reduceVisualFeatures arguments");
        return;
    }

    const int64_t staticStarted = monotonicNanos();
    const int n = width * height;
    const double dn = static_cast<double>(n);
    const double diagonal = std::hypot(static_cast<double>(width), static_cast<double>(height));

    const auto* rgba = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(rgbaAddr));
    const auto* gray = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grayAddr));
    const auto* prevGray = prevGrayAddr != 0
            ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(prevGrayAddr)) : nullptr;
    const auto* edges = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(edgesAddr));
    const auto* laplacian = reinterpret_cast<const float*>(static_cast<uintptr_t>(laplacianAddr));
    const auto* gradX = reinterpret_cast<const float*>(static_cast<uintptr_t>(gradXAddr));
    const auto* gradY = reinterpret_cast<const float*>(static_cast<uintptr_t>(gradYAddr));
    const auto* flow = flowAddr != 0
            ? reinterpret_cast<const float*>(static_cast<uintptr_t>(flowAddr)) : nullptr;

    const int* sdivTable = opencvHsvSdivTable();

    int rowBounds[4], colBounds[4];
    for (int i = 0; i <= 3; ++i) {
        rowBounds[i] = javaRoundFloat(static_cast<float>(i * height) / 3.0f);
        colBounds[i] = javaRoundFloat(static_cast<float>(i * width) / 3.0f);
    }

    int grayHist[256] = {}, satHist[256] = {}, diffHist[256] = {};
    int64_t lumaCellSum[9] = {}, lumaCellSumSq[9] = {}, diffCellSum[9] = {};
    int cellCount[9] = {};
    int edgeCount = 0, lowTexture = 0;
    double lapSum = 0.0;

    for (int gr = 0; gr < 3; ++gr) {
        const int y0 = rowBounds[gr], y1 = rowBounds[gr + 1];
        for (int gc = 0; gc < 3; ++gc) {
            cellCount[gr * 3 + gc] = std::max(0, y1 - y0) * std::max(0, colBounds[gc + 1] - colBounds[gc]);
        }
        for (int y = y0; y < y1; ++y) {
            const int rowBase = y * width;
            for (int gc = 0; gc < 3; ++gc) {
                const int cell = gr * 3 + gc;
                const int x0 = colBounds[gc], x1 = colBounds[gc + 1];
                int64_t cLumaSum = 0, cLumaSumSq = 0, cDiffSum = 0;
                for (int x = x0; x < x1; ++x) {
                    const int i = rowBase + x;
                    const int g = gray[i];
                    ++grayHist[g];
                    cLumaSum += g;
                    cLumaSumSq += int64_t(g) * g;

                    const uint8_t* p = rgba + i * 4;
                    const int r = p[0], grn = p[1], b = p[2];
                    const int vmax = std::max(r, std::max(grn, b));
                    const int vmin = std::min(r, std::min(grn, b));
                    ++satHist[((vmax - vmin) * sdivTable[vmax] + 2048) >> 12];

                    if (edges[i] > 0) ++edgeCount;
                    lapSum += laplacian[i];

                    const double gx = static_cast<double>(gradX[i]);
                    const double gy = static_cast<double>(gradY[i]);
                    if (gx * gx + gy * gy < 64.0) ++lowTexture;

                    if (prevGray != nullptr) {
                        const int d = std::abs(g - static_cast<int>(prevGray[i]));
                        ++diffHist[d];
                        cDiffSum += d;
                    }
                }
                lumaCellSum[cell] += cLumaSum;
                lumaCellSumSq[cell] += cLumaSumSq;
                diffCellSum[cell] += cDiffSum;
            }
        }
    }

    if (prevGray == nullptr) diffHist[0] = n;

    const double lapMean = lapSum / dn;
    double lapVarSum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double delta = static_cast<double>(laplacian[i]) - lapMean;
        lapVarSum += delta * delta;
    }
    const double lapStd = std::sqrt(lapVarSum / dn);
    const double laplacianVariance = lapStd * lapStd;

    double lumaTotal = 0.0, satTotal = 0.0, diffTotal = 0.0;
    int dark = 0, bright = 0, activeDiff = 0;
    for (int v = 0; v < 256; ++v) {
        lumaTotal += double(v) * grayHist[v];
        satTotal += double(v) * satHist[v];
        diffTotal += double(v) * diffHist[v];
        if (v <= 12) dark += grayHist[v];
        if (v >= 243) bright += grayHist[v];
        if (v >= 18) activeDiff += diffHist[v];
    }
    const double lumaMean = lumaTotal / dn;
    const double satMean = satTotal / dn;
    const double diffMean = diffTotal / dn;

    double lumaVarSum = 0.0, satVarSum = 0.0, diffVarSum = 0.0;
    for (int v = 0; v < 256; ++v) {
        if (grayHist[v] != 0) { const double d = double(v) - lumaMean; lumaVarSum += d * d * grayHist[v]; }
        if (satHist[v] != 0) { const double d = double(v) - satMean; satVarSum += d * d * satHist[v]; }
        if (diffHist[v] != 0) { const double d = double(v) - diffMean; diffVarSum += d * d * diffHist[v]; }
    }
    const double lumaStd = std::sqrt(lumaVarSum / dn);
    const double satStd = std::sqrt(satVarSum / dn);
    const double diffStd = std::sqrt(diffVarSum / dn);
    const float diffP90 = quantileFromHist256(diffHist, n, 0.9);

    int occludedCells = 0;
    for (int cell = 0; cell < 9; ++cell) {
        const int cnt = cellCount[cell];
        const double cellMean = cnt == 0 ? 0.0 : double(lumaCellSum[cell]) / cnt;
        if (cellMean <= 16.0 || cellMean >= 239.0) {
            const int64_t exactNum = int64_t(cnt) * lumaCellSumSq[cell]
                    - lumaCellSum[cell] * lumaCellSum[cell];
            const double cellVar = cnt == 0 ? 0.0
                    : std::max(0.0, double(exactNum) / (double(cnt) * double(cnt)));
            if (std::sqrt(cellVar) <= 8.0) ++occludedCells;
        }
    }

    const double focusQuality = laplacianVariance / (laplacianVariance + 100.0);
    const double blurProbability = 1.0 - focusQuality;
    const double darkFraction = double(dark) / dn;
    const double brightFraction = double(bright) / dn;
    const double occlusionFraction = occludedCells / 9.0;
    const double exposureQuality = std::max(0.0, 1.0 - std::min(1.0, darkFraction + brightFraction));
    const double contrastQuality = std::min(1.0, lumaStd / 255.0 / 0.12);
    const double visibilityQuality = std::sqrt(std::max(0.0, focusQuality * exposureQuality * contrastQuality))
            * (1.0 - occlusionFraction);

    const int64_t staticDone = monotonicNanos();

    jfloat out[73] = {};
    out[0] = static_cast<float>(lumaMean / 255.0);
    out[1] = static_cast<float>(lumaStd / 255.0);
    out[2] = static_cast<float>(satMean / 255.0);
    out[3] = static_cast<float>(satStd / 255.0);
    out[4] = static_cast<float>(double(edgeCount) / dn);
    out[5] = static_cast<float>(std::min(laplacianVariance / 2000.0, 5.0));
    for (int cell = 0; cell < 9; ++cell) {
        const float cellMean = cellCount[cell] == 0 ? 0.0f
                : static_cast<float>(double(lumaCellSum[cell]) / cellCount[cell]);
        out[6 + cell] = static_cast<float>(double(cellMean) * (1.0 / 255.0));
    }
    out[15] = static_cast<float>(diffMean / 255.0);
    out[16] = static_cast<float>(diffStd / 255.0);
    out[17] = static_cast<float>(double(diffP90) / 255.0);
    out[18] = static_cast<float>(double(activeDiff) / dn);
    for (int cell = 0; cell < 9; ++cell) {
        const float cellMean = cellCount[cell] == 0 ? 0.0f
                : static_cast<float>(double(diffCellSum[cell]) / cellCount[cell]);
        out[19 + cell] = static_cast<float>(double(cellMean) * (1.0 / 255.0));
    }

    const double cameraShiftMagnitude = std::hypot(shiftX, shiftY) / diagonal;
    out[28] = static_cast<float>(focusQuality);
    out[29] = static_cast<float>(blurProbability);
    out[30] = static_cast<float>(darkFraction);
    out[31] = static_cast<float>(brightFraction);
    out[32] = static_cast<float>(double(lowTexture) / dn);
    out[33] = static_cast<float>(occlusionFraction);
    out[34] = static_cast<float>(visibilityQuality);
    out[35] = static_cast<float>(shiftX / width);
    out[36] = static_cast<float>(shiftY / height);
    out[37] = static_cast<float>(cameraShiftMagnitude);
    out[38] = static_cast<float>(shiftResponse);

    const int64_t flowStarted = monotonicNanos();
    if (prevGray == nullptr || flow == nullptr) {
        out[58] = 0.5f;
        out[59] = 0.5f;
    } else {
        constexpr size_t kFlowCap = 262144;
        thread_local std::vector<float> scratchX, scratchY, scratchMag;
        thread_local std::vector<double> scratchXw, scratchYw;
        ScopedScratch<float, kFlowCap> bufX(scratchX, size_t(n));
        ScopedScratch<float, kFlowCap> bufY(scratchY, size_t(n));
        ScopedScratch<float, kFlowCap> bufMag(scratchMag, size_t(n));
        ScopedScratch<double, kFlowCap> xWeightsBuf(scratchXw, size_t(width));
        ScopedScratch<double, kFlowCap> yWeightsBuf(scratchYw, size_t(height));
        float* xPtr = bufX.data();
        float* yPtr = bufY.data();
        float* magPtr = bufMag.data();
        double* xWeights = xWeightsBuf.data();
        double* yWeights = yWeightsBuf.data();

        double magSum = 0.0;
        int activeFlow = 0;
        double flowCellSum[9] = {};

        for (int gr = 0; gr < 3; ++gr) {
            const int y0 = rowBounds[gr], y1 = rowBounds[gr + 1];
            for (int y = y0; y < y1; ++y) {
                const int rowBase = y * width;
                for (int gc = 0; gc < 3; ++gc) {
                    const int cell = gr * 3 + gc;
                    const int x0 = colBounds[gc], x1 = colBounds[gc + 1];
                    double cMagSum = 0.0;
                    for (int x = x0; x < x1; ++x) {
                        const int i = rowBase + x;
                        const float fx = flow[i * 2], fy = flow[i * 2 + 1];
                        xPtr[i] = fx; yPtr[i] = fy;
                        const float m = static_cast<float>(std::sqrt(double(fx) * double(fx) + double(fy) * double(fy)));
                        magPtr[i] = m;
                        if (m >= 1.0f) ++activeFlow;
                        cMagSum += m;
                    }
                    flowCellSum[cell] += cMagSum;
                    magSum += cMagSum;
                }
            }
        }

        const float medianX = quantileInPlace(xPtr, n, 0.5);
        const float medianY = quantileInPlace(yPtr, n, 0.5);
        const float magP90 = quantileInPlace(magPtr, n, 0.9);

        out[39] = static_cast<float>((magSum / dn) / diagonal);
        out[40] = static_cast<float>(double(magP90) / diagonal);
        out[41] = static_cast<float>(double(activeFlow) / dn);
        out[42] = static_cast<float>(double(medianX) / width);
        out[43] = static_cast<float>(double(medianY) / height);
        for (int cell = 0; cell < 9; ++cell) {
            const float cellMean = cellCount[cell] == 0 ? 0.0f
                    : static_cast<float>(flowCellSum[cell] / cellCount[cell]);
            out[44 + cell] = static_cast<float>(double(cellMean) * (1.0 / diagonal));
        }

        std::fill_n(xWeights, width, 0.0);
        std::fill_n(yWeights, height, 0.0);

        int activeResidual = 0;
        double activeVectorX = 0.0, activeVectorY = 0.0, activeMagnitude = 0.0;
        double resSum = 0.0, geoTotal = 0.0;
        double resCellSum[9] = {};
        const double medX = static_cast<double>(medianX);
        const double medY = static_cast<double>(medianY);

        for (int gr = 0; gr < 3; ++gr) {
            const int y0 = rowBounds[gr], y1 = rowBounds[gr + 1];
            for (int y = y0; y < y1; ++y) {
                const int rowBase = y * width;
                double rowWeight = 0.0;
                for (int gc = 0; gc < 3; ++gc) {
                    const int cell = gr * 3 + gc;
                    const int x0 = colBounds[gc], x1 = colBounds[gc + 1];
                    double cResSum = 0.0;
                    for (int x = x0; x < x1; ++x) {
                        const int i = rowBase + x;
                        const double rx = static_cast<double>(flow[i * 2]) - medX;
                        const double ry = static_cast<double>(flow[i * 2 + 1]) - medY;
                        const float res = static_cast<float>(std::sqrt(rx * rx + ry * ry));
                        magPtr[i] = res;
                        cResSum += res;
                        if (res >= 0.5f) {
                            xWeights[x] += res;
                            rowWeight += res;
                            geoTotal += res;
                            if (res >= 1.0f) {
                                ++activeResidual;
                                activeVectorX += rx;
                                activeVectorY += ry;
                                activeMagnitude += res;
                            }
                        }
                    }
                    resCellSum[cell] += cResSum;
                    resSum += cResSum;
                }
                yWeights[y] = rowWeight;
            }
        }

        const float resP90 = quantileInPlace(magPtr, n, 0.9);

        float residualGrid[9];
        double gridTotal = 0.0;
        int activeZones = 0;
        for (int cell = 0; cell < 9; ++cell) {
            residualGrid[cell] = cellCount[cell] == 0 ? 0.0f
                    : static_cast<float>(resCellSum[cell] / cellCount[cell]);
            gridTotal += residualGrid[cell];
            if (residualGrid[cell] >= 0.75f) ++activeZones;
        }

        double entropy = 0.0;
        if (gridTotal > 1e-9) {
            for (int cell = 0; cell < 9; ++cell) {
                const double probability = residualGrid[cell] / gridTotal;
                if (probability > 0.0) entropy -= probability * std::log(probability);
            }
            entropy /= std::log(9.0);
        }

        double centroidX = 0.5, centroidY = 0.5, spreadX = 0.0, spreadY = 0.0;
        if (geoTotal > 1e-9) {
            double cx = 0.0, cy = 0.0;
            for (int x = 0; x < width; ++x) cx += xWeights[x] * ((x + 0.5) / width);
            for (int y = 0; y < height; ++y) cy += yWeights[y] * ((y + 0.5) / height);
            centroidX = cx / geoTotal;
            centroidY = cy / geoTotal;
            double varX = 0.0, varY = 0.0;
            for (int x = 0; x < width; ++x) {
                const double d = (x + 0.5) / width - centroidX;
                varX += xWeights[x] * (d * d);
            }
            for (int y = 0; y < height; ++y) {
                const double d = (y + 0.5) / height - centroidY;
                varY += yWeights[y] * (d * d);
            }
            spreadX = std::sqrt(std::max(0.0, varX / geoTotal));
            spreadY = std::sqrt(std::max(0.0, varY / geoTotal));
        }

        const double coherence = activeResidual > 0
                ? std::hypot(activeVectorX / activeResidual, activeVectorY / activeResidual)
                  / std::max(activeMagnitude / activeResidual, 1e-6)
                : 0.0;
        const double cameraGate = std::max(0.0, 1.0 - std::min(1.0, cameraShiftMagnitude / 0.03));
        const double residualMean = (resSum / dn) / diagonal;

        out[53] = static_cast<float>(residualMean);
        out[54] = static_cast<float>(double(resP90) / diagonal);
        out[55] = static_cast<float>(double(activeResidual) / dn);
        out[56] = static_cast<float>(activeZones / 9.0);
        out[57] = static_cast<float>(entropy);
        out[58] = static_cast<float>(centroidX);
        out[59] = static_cast<float>(centroidY);
        out[60] = static_cast<float>(spreadX);
        out[61] = static_cast<float>(spreadY);
        out[62] = static_cast<float>(coherence);
        out[63] = static_cast<float>(residualMean * visibilityQuality * cameraGate);
        for (int cell = 0; cell < 9; ++cell) {
            out[64 + cell] = static_cast<float>(double(residualGrid[cell]) * (1.0 / diagonal));
        }
    }
    const int64_t flowDone = monotonicNanos();

    env->SetFloatArrayRegion(outFeatures, 0, 73, out);
    if (outTimingsNs != nullptr) {
        const jlong timings[2] = {staticDone - staticStarted, flowDone - flowStarted};
        env->SetLongArrayRegion(outTimingsNs, 0, 2, timings);
    }
}
