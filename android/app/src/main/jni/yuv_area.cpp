#include "yuv_common.h"

#include <algorithm>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define VOLLEYCUT_HAVE_NEON 1
#endif

namespace {
using volleycut_yuv::DirectPlane;
using volleycut_yuv::ScopedScratch;
using volleycut_yuv::clamp255;
using volleycut_yuv::invalid;
using volleycut_yuv::resolvePlane;
using volleycut_yuv::roundEvenByte;
using volleycut_yuv::yuvToRgb;

bool resolveBoundedPlane(JNIEnv* env, jobject buffer, int row, int pixel, int limit,
                         int lastX, int lastY, DirectPlane& out) {
    if (!resolvePlane(env, buffer, row, pixel, 0, limit, out)) return false;
    const int64_t last = int64_t(lastY) * row + int64_t(lastX) * pixel;
    if (last >= out.remaining) {
        invalid(env, "YUV plane does not contain the complete crop within its limit");
        return false;
    }
    return true;
}

struct Output {
    uint8_t* base;
    int64_t stepX;
    int64_t stepY;

    Output(uint8_t* data, int width, int height, int rotation) {
        const int64_t rowBytes = int64_t(width) * 4;
        switch (rotation) {
            case 90:
                base = data + int64_t(width - 1) * 4;
                stepX = rowBytes;
                stepY = -4;
                break;
            case 180:
                base = data + (int64_t(height - 1) * width + (width - 1)) * 4;
                stepX = -4;
                stepY = -rowBytes;
                break;
            case 270:
                base = data + int64_t(height - 1) * rowBytes;
                stepX = -rowBytes;
                stepY = 4;
                break;
            default:
                base = data;
                stepX = 4;
                stepY = rowBytes;
                break;
        }
    }

    inline uint8_t* rowStart(int dy) const {
        return base + int64_t(dy) * stepY;
    }
};

inline void putPixel(uint8_t* pixel, double r, double g, double b) {
    pixel[0] = roundEvenByte(r);
    pixel[1] = roundEvenByte(g);
    pixel[2] = roundEvenByte(b);
    pixel[3] = 255;
}

#if defined(VOLLEYCUT_HAVE_NEON)
inline int32x4_t clamp255_v4(int32x4_t v, int32x4_t zero, int32x4_t v255) {
    return vminq_s32(vmaxq_s32(v, zero), v255);
}
inline int64_t hsum_v4(int32x4_t v) {
    return int64_t(vgetq_lane_s32(v, 0)) + int64_t(vgetq_lane_s32(v, 1))
         + int64_t(vgetq_lane_s32(v, 2)) + int64_t(vgetq_lane_s32(v, 3));
}
#endif

inline void accumulateSingleRow(const uint8_t* yRow, const uint8_t* uRow, const uint8_t* vRow,
                                int x0, int xEnd, int yPixel, int uPixel, int vPixel,
                                const jint* tables,
                                int64_t& red, int64_t& green, int64_t& blue) {
    const jint* luma = tables;
    const jint* redV = tables + 256;
    const jint* greenU = tables + 512;
    const jint* greenV = tables + 768;
    const jint* blueU = tables + 1024;
    int sx = x0;
    int64_t yOff = int64_t(sx) * yPixel;
    int64_t uOff = int64_t(sx >> 1) * uPixel;
    int64_t vOff = int64_t(sx >> 1) * vPixel;

    if ((sx & 1) != 0 && sx < xEnd) {
        int r, g, b;
        yuvToRgb(yRow[yOff], uRow[uOff], vRow[vOff], tables, r, g, b);
        red += r; green += g; blue += b;
        ++sx;
        yOff += yPixel;
        uOff += uPixel;
        vOff += vPixel;
    }

    while (sx + 1 < xEnd) {
        const int uVal = uRow[uOff];
        const int vVal = vRow[vOff];
        const int rv = redV[vVal] + 32768;
        const int gg = greenU[uVal] + greenV[vVal] + 32768;
        const int bu = blueU[uVal] + 32768;
        const int l0 = luma[yRow[yOff]];
        const int l1 = luma[yRow[yOff + yPixel]];
        red += clamp255((l0 + rv) >> 16) + clamp255((l1 + rv) >> 16);
        green += clamp255((l0 + gg) >> 16) + clamp255((l1 + gg) >> 16);
        blue += clamp255((l0 + bu) >> 16) + clamp255((l1 + bu) >> 16);
        sx += 2;
        yOff += int64_t(yPixel) * 2;
        uOff += uPixel;
        vOff += vPixel;
    }

    if (sx < xEnd) {
        int r, g, b;
        yuvToRgb(yRow[yOff], uRow[uOff], vRow[vOff], tables, r, g, b);
        red += r; green += g; blue += b;
    }
}

void integerArea(const DirectPlane& y, const DirectPlane& u, const DirectPlane& v,
                 const jint* tables, const Output& output,
                 int left, int top, int width, int height, int rw, int rh) {
    const int scaleX = width / rw;
    const int scaleY = height / rh;
    const double denominator = double(scaleX) * scaleY;
    const jint* luma = tables;
    const jint* redV = tables + 256;
    const jint* greenU = tables + 512;
    const jint* greenV = tables + 768;
    const jint* blueU = tables + 1024;
    const int yRowStride = y.row, yPixel = y.pixel;
    const int uRowStride = u.row, uPixel = u.pixel;
    const int vRowStride = v.row, vPixel = v.pixel;
    const int64_t stepX = output.stepX;
#if defined(VOLLEYCUT_HAVE_NEON)
    // 4-lane int32 accumulators hold at most (scaleX * scaleY / 4) * 255 per lane.
    const bool useNeon = int64_t(scaleX) * scaleY <= 8000000 && yPixel == 1;
    const int32x4_t vZero = vdupq_n_s32(0);
    const int32x4_t v255 = vdupq_n_s32(255);
#endif

    for (int dy = 0; dy < rh; ++dy) {
        const int y0 = top + dy * scaleY;
        const int yEnd = y0 + scaleY;
        uint8_t* outPtr = output.rowStart(dy);
        for (int dx = 0; dx < rw; ++dx, outPtr += stepX) {
            const int x0 = left + dx * scaleX;
            const int xEnd = x0 + scaleX;
            int64_t red = 0, green = 0, blue = 0;
#if defined(VOLLEYCUT_HAVE_NEON)
            int32x4_t accR = vZero, accG = vZero, accB = vZero;
#endif
            int sy = y0;
            if ((sy & 1) != 0 && sy < yEnd) {
                accumulateSingleRow(
                        y.data + int64_t(sy) * yRowStride,
                        u.data + int64_t(sy >> 1) * uRowStride,
                        v.data + int64_t(sy >> 1) * vRowStride,
                        x0, xEnd, yPixel, uPixel, vPixel, tables, red, green, blue);
                ++sy;
            }

            while (sy + 1 < yEnd) {
                const uint8_t* yRow0 = y.data + int64_t(sy) * yRowStride;
                const uint8_t* yRow1 = yRow0 + yRowStride;
                const uint8_t* uRow = u.data + int64_t(sy >> 1) * uRowStride;
                const uint8_t* vRow = v.data + int64_t(sy >> 1) * vRowStride;

                int sx = x0;
                int64_t yOff = int64_t(sx) * yPixel;
                int64_t uOff = int64_t(sx >> 1) * uPixel;
                int64_t vOff = int64_t(sx >> 1) * vPixel;

                auto accumVerticalPair = [&]() {
                    const int uVal = uRow[uOff];
                    const int vVal = vRow[vOff];
                    const int rv = redV[vVal] + 32768;
                    const int gg = greenU[uVal] + greenV[vVal] + 32768;
                    const int bu = blueU[uVal] + 32768;
                    const int l0 = luma[yRow0[yOff]];
                    const int l1 = luma[yRow1[yOff]];
                    red += clamp255((l0 + rv) >> 16) + clamp255((l1 + rv) >> 16);
                    green += clamp255((l0 + gg) >> 16) + clamp255((l1 + gg) >> 16);
                    blue += clamp255((l0 + bu) >> 16) + clamp255((l1 + bu) >> 16);
                };

                if ((sx & 1) != 0 && sx < xEnd) {
                    accumVerticalPair();
                    ++sx;
                    yOff += yPixel;
                    uOff += uPixel;
                    vOff += vPixel;
                }

#if defined(VOLLEYCUT_HAVE_NEON)
                if (useNeon) {
                    while (sx + 1 < xEnd) {
                        const int uVal = uRow[uOff];
                        const int vVal = vRow[vOff];
                        const int rv = redV[vVal] + 32768;
                        const int gg = greenU[uVal] + greenV[vVal] + 32768;
                        const int bu = blueU[uVal] + 32768;
                        const int32_t lumas[4] = {
                                luma[yRow0[yOff]], luma[yRow0[yOff + 1]],
                                luma[yRow1[yOff]], luma[yRow1[yOff + 1]]
                        };
                        const int32x4_t vl = vld1q_s32(lumas);
                        accR = vaddq_s32(accR, clamp255_v4(vshrq_n_s32(vaddq_s32(vl, vdupq_n_s32(rv)), 16), vZero, v255));
                        accG = vaddq_s32(accG, clamp255_v4(vshrq_n_s32(vaddq_s32(vl, vdupq_n_s32(gg)), 16), vZero, v255));
                        accB = vaddq_s32(accB, clamp255_v4(vshrq_n_s32(vaddq_s32(vl, vdupq_n_s32(bu)), 16), vZero, v255));
                        sx += 2;
                        yOff += 2;
                        uOff += uPixel;
                        vOff += vPixel;
                    }
                } else
#endif
                {
                    while (sx + 1 < xEnd) {
                        const int uVal = uRow[uOff];
                        const int vVal = vRow[vOff];
                        const int rv = redV[vVal] + 32768;
                        const int gg = greenU[uVal] + greenV[vVal] + 32768;
                        const int bu = blueU[uVal] + 32768;
                        const int l00 = luma[yRow0[yOff]];
                        const int l01 = luma[yRow0[yOff + yPixel]];
                        const int l10 = luma[yRow1[yOff]];
                        const int l11 = luma[yRow1[yOff + yPixel]];
                        red += clamp255((l00 + rv) >> 16) + clamp255((l01 + rv) >> 16)
                             + clamp255((l10 + rv) >> 16) + clamp255((l11 + rv) >> 16);
                        green += clamp255((l00 + gg) >> 16) + clamp255((l01 + gg) >> 16)
                               + clamp255((l10 + gg) >> 16) + clamp255((l11 + gg) >> 16);
                        blue += clamp255((l00 + bu) >> 16) + clamp255((l01 + bu) >> 16)
                              + clamp255((l10 + bu) >> 16) + clamp255((l11 + bu) >> 16);
                        sx += 2;
                        yOff += int64_t(yPixel) * 2;
                        uOff += uPixel;
                        vOff += vPixel;
                    }
                }

                if (sx < xEnd) {
                    accumVerticalPair();
                }
                sy += 2;
            }

            if (sy < yEnd) {
                accumulateSingleRow(
                        y.data + int64_t(sy) * yRowStride,
                        u.data + int64_t(sy >> 1) * uRowStride,
                        v.data + int64_t(sy >> 1) * vRowStride,
                        x0, xEnd, yPixel, uPixel, vPixel, tables, red, green, blue);
            }

#if defined(VOLLEYCUT_HAVE_NEON)
            if (useNeon) {
                red += hsum_v4(accR);
                green += hsum_v4(accG);
                blue += hsum_v4(accB);
            }
#endif
            putPixel(outPtr, red / denominator, green / denominator, blue / denominator);
        }
    }
}

struct FlatSpans {
    std::vector<int> first;
    std::vector<int> offset;
    std::vector<int> count;
    std::vector<double> weights;
};

FlatSpans buildSpans(int source, int target) {
    FlatSpans result;
    result.first.resize(target);
    result.offset.resize(target);
    result.count.resize(target);
    result.weights.reserve(size_t(source) + size_t(target) * 2);
    const double scale = double(source) / target;
    for (int i = 0; i < target; ++i) {
        const double start = i * scale;
        const double end = std::min(double(source), (i + 1) * scale);
        const int first = static_cast<int>(std::floor(start));
        const int count = static_cast<int>(std::ceil(end)) - first;
        result.first[i] = first;
        result.offset[i] = static_cast<int>(result.weights.size());
        result.count[i] = count;
        for (int k = 0; k < count; ++k) {
            const int pixel = first + k;
            result.weights.push_back(std::max(0.0, std::min(end, double(pixel + 1)) - std::max(start, double(pixel))));
        }
    }
    return result;
}

void weightedArea(const DirectPlane& y, const DirectPlane& u, const DirectPlane& v,
                  const jint* tables, const Output& output,
                  int left, int top, int width, int height, int rw, int rh) {
    const FlatSpans columns = buildSpans(width, rw);
    const FlatSpans rows = buildSpans(height, rh);
    const double denominator = (double(width) / rw) * (double(height) / rh);
    const jint* luma = tables;
    const jint* redV = tables + 256;
    const jint* greenU = tables + 512;
    const jint* greenV = tables + 768;
    const jint* blueU = tables + 1024;
    const int yRowStride = y.row, yPixel = y.pixel;
    const int uRowStride = u.row, uPixel = u.pixel;
    const int vRowStride = v.row, vPixel = v.pixel;
    const int64_t stepX = output.stepX;
    const double* rowWeightsAll = rows.weights.data();
    const double* colWeightsAll = columns.weights.data();

    for (int dy = 0; dy < rh; ++dy) {
        const int rowFirst = rows.first[dy];
        const int rowCount = rows.count[dy];
        const double* rowWeights = rowWeightsAll + rows.offset[dy];
        uint8_t* outPtr = output.rowStart(dy);
        for (int dx = 0; dx < rw; ++dx, outPtr += stepX) {
            const int colCount = columns.count[dx];
            const double* colWeights = colWeightsAll + columns.offset[dx];
            const int sxStart = left + columns.first[dx];
            double red = 0.0, green = 0.0, blue = 0.0;
            for (int iy = 0; iy < rowCount; ++iy) {
                const int sy = top + rowFirst + iy;
                const double wy = rowWeights[iy];
                const uint8_t* yRow = y.data + int64_t(sy) * yRowStride;
                const uint8_t* uRow = u.data + int64_t(sy >> 1) * uRowStride;
                const uint8_t* vRow = v.data + int64_t(sy >> 1) * vRowStride;
                int ix = 0;
                int sx = sxStart;
                int64_t yOff = int64_t(sx) * yPixel;
                int64_t uOff = int64_t(sx >> 1) * uPixel;
                int64_t vOff = int64_t(sx >> 1) * vPixel;

                if ((sx & 1) != 0 && ix < colCount) {
                    int r, g, b;
                    yuvToRgb(yRow[yOff], uRow[uOff], vRow[vOff], tables, r, g, b);
                    const double w = wy * colWeights[ix];
                    red += r * w; green += g * w; blue += b * w;
                    ++ix; ++sx;
                    yOff += yPixel; uOff += uPixel; vOff += vPixel;
                }

                while (ix + 1 < colCount) {
                    const int uVal = uRow[uOff];
                    const int vVal = vRow[vOff];
                    const int rv = redV[vVal] + 32768;
                    const int gg = greenU[uVal] + greenV[vVal] + 32768;
                    const int bu = blueU[uVal] + 32768;

                    const int l0 = luma[yRow[yOff]];
                    const double w0 = wy * colWeights[ix];
                    red += clamp255((l0 + rv) >> 16) * w0;
                    green += clamp255((l0 + gg) >> 16) * w0;
                    blue += clamp255((l0 + bu) >> 16) * w0;

                    const int l1 = luma[yRow[yOff + yPixel]];
                    const double w1 = wy * colWeights[ix + 1];
                    red += clamp255((l1 + rv) >> 16) * w1;
                    green += clamp255((l1 + gg) >> 16) * w1;
                    blue += clamp255((l1 + bu) >> 16) * w1;

                    ix += 2; sx += 2;
                    yOff += int64_t(yPixel) * 2;
                    uOff += uPixel; vOff += vPixel;
                }

                if (ix < colCount) {
                    int r, g, b;
                    yuvToRgb(yRow[yOff], uRow[uOff], vRow[vOff], tables, r, g, b);
                    const double w = wy * colWeights[ix];
                    red += r * w; green += g * w; blue += b * w;
                }
            }
            putPixel(outPtr, red / denominator, green / denominator, blue / denominator);
        }
    }
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_video_NativeYuvArea_resample(JNIEnv* env, jclass,
        jobject yBuffer, jint yRow, jint yPixel, jint yLimit,
        jobject uBuffer, jint uRow, jint uPixel, jint uLimit,
        jobject vBuffer, jint vRow, jint vPixel, jint vLimit,
        jintArray geometry, jintArray tables, jbyteArray rgba) {
    if (!geometry || !tables || !rgba || env->GetArrayLength(geometry) != 9
            || env->GetArrayLength(tables) != 1280) {
        invalid(env, "Invalid area conversion plan"); return;
    }
    jint g[9]; env->GetIntArrayRegion(geometry, 0, 9, g);
    const int left = g[0], top = g[1], width = g[2], height = g[3], rw = g[4], rh = g[5];
    const int rotation = g[6], ow = g[7], oh = g[8];
    const bool transpose = rotation == 90 || rotation == 270;
    if (left < 0 || top < 0 || width <= 0 || height <= 0 || rw <= 0 || rh <= 0
            || ow <= 0 || oh <= 0 || int64_t(left) + width > std::numeric_limits<int>::max()
            || int64_t(top) + height > std::numeric_limits<int>::max()
            || rotation < 0 || rotation >= 360 || rotation % 90 != 0
            || rw != (transpose ? oh : ow) || rh != (transpose ? ow : oh)
            || int64_t(ow) * oh > std::numeric_limits<int>::max() / 4
            || int64_t(ow) * oh * 4 != env->GetArrayLength(rgba)) {
        invalid(env, "Invalid area conversion geometry"); return;
    }
    DirectPlane y{}, u{}, v{};
    const int lastX = left + width - 1, lastY = top + height - 1;
    if (!resolveBoundedPlane(env, yBuffer, yRow, yPixel, yLimit, lastX, lastY, y)
            || !resolveBoundedPlane(env, uBuffer, uRow, uPixel, uLimit, lastX / 2, lastY / 2, u)
            || !resolveBoundedPlane(env, vBuffer, vRow, vPixel, vLimit, lastX / 2, lastY / 2, v)) return;
    jint colorTables[1280];
    env->GetIntArrayRegion(tables, 0, 1280, colorTables);
    if (env->ExceptionCheck()) return;

    const size_t outBytes = size_t(ow) * size_t(oh) * 4;
    thread_local std::vector<uint8_t> scratch;
    ScopedScratch<uint8_t, 262144> outBuf(scratch, outBytes);

    Output output(outBuf.data(), ow, oh, rotation);
    if (width % rw == 0 && height % rh == 0) {
        integerArea(y, u, v, colorTables, output, left, top, width, height, rw, rh);
    } else {
        weightedArea(y, u, v, colorTables, output, left, top, width, height, rw, rh);
    }
    env->SetByteArrayRegion(rgba, 0, static_cast<jsize>(outBytes), reinterpret_cast<const jbyte*>(outBuf.data()));
}
