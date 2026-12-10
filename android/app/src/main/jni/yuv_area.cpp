#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define VOLLEYCUT_HAVE_NEON 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define VOLLEYCUT_HAVE_SSE2 1
#endif

namespace {
void invalid(JNIEnv* env, const char* message) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), message);
}

struct Plane {
    const uint8_t* data;
    int row, pixel;
};

bool plane(JNIEnv* env, jobject buffer, int row, int pixel, int limit,
           int lastX, int lastY, Plane& out) {
    if (!buffer) { invalid(env, "Missing YUV plane"); return false; }
    auto* data = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buffer));
    const jlong capacity = env->GetDirectBufferCapacity(buffer);
    const int64_t last = int64_t(lastY) * row + int64_t(lastX) * pixel;
    if (!data || row <= 0 || pixel <= 0 || limit < 0 || capacity < limit || last >= limit) {
        invalid(env, "YUV plane does not contain the complete crop within its limit");
        return false;
    }
    out = {data, row, pixel};
    return true;
}

inline int clamp255(int value) {
    return value < 0 ? 0 : (value > 255 ? 255 : value);
}

struct Color {
    jint table[1280];
    const jint* luma() const { return table; }
    const jint* redV() const { return table + 256; }
    const jint* greenU() const { return table + 512; }
    const jint* greenV() const { return table + 768; }
    const jint* blueU() const { return table + 1024; }
};

inline uint8_t roundEvenByte(double value) {
    const int low = static_cast<int>(std::floor(value));
    const double fraction = value - low;
    return static_cast<uint8_t>(low + (fraction > .5 || (fraction == .5 && (low & 1))));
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
#elif defined(VOLLEYCUT_HAVE_SSE2)
inline __m128i clamp255_v4(__m128i v, __m128i zero, __m128i v255) {
    __m128i pos = _mm_and_si128(v, _mm_cmpgt_epi32(v, zero));
    __m128i gt = _mm_cmpgt_epi32(pos, v255);
    return _mm_or_si128(_mm_andnot_si128(gt, pos), _mm_and_si128(gt, v255));
}
inline int64_t hsum_v4(__m128i v) {
    alignas(16) int32_t lanes[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), v);
    return int64_t(lanes[0]) + int64_t(lanes[1]) + int64_t(lanes[2]) + int64_t(lanes[3]);
}
#endif

inline void accumulateSingleRow(const uint8_t* yRow, const uint8_t* uRow, const uint8_t* vRow,
                                int x0, int xEnd, int yPixel, int uPixel, int vPixel,
                                const jint* luma, const jint* redV, const jint* greenU,
                                const jint* greenV, const jint* blueU,
                                int64_t& red, int64_t& green, int64_t& blue) {
    int sx = x0;
    int64_t yOff = int64_t(sx) * yPixel;
    int64_t uOff = int64_t(sx >> 1) * uPixel;
    int64_t vOff = int64_t(sx >> 1) * vPixel;

    if ((sx & 1) != 0 && sx < xEnd) {
        const int uVal = uRow[uOff];
        const int vVal = vRow[vOff];
        const int l = luma[yRow[yOff]];
        red += clamp255((l + redV[vVal] + 32768) >> 16);
        green += clamp255((l + greenU[uVal] + greenV[vVal] + 32768) >> 16);
        blue += clamp255((l + blueU[uVal] + 32768) >> 16);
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
        const int uVal = uRow[uOff];
        const int vVal = vRow[vOff];
        const int l = luma[yRow[yOff]];
        red += clamp255((l + redV[vVal] + 32768) >> 16);
        green += clamp255((l + greenU[uVal] + greenV[vVal] + 32768) >> 16);
        blue += clamp255((l + blueU[uVal] + 32768) >> 16);
    }
}

void integerArea(const Plane& y, const Plane& u, const Plane& v, const Color& color,
                 const Output& output, int left, int top, int width, int height, int rw, int rh) {
    const int scaleX = width / rw;
    const int scaleY = height / rh;
    const double denominator = double(scaleX) * scaleY;
    const jint* luma = color.luma();
    const jint* redV = color.redV();
    const jint* greenU = color.greenU();
    const jint* greenV = color.greenV();
    const jint* blueU = color.blueU();
    const int yRowStride = y.row;
    const int yPixel = y.pixel;
    const int uRowStride = u.row;
    const int uPixel = u.pixel;
    const int vRowStride = v.row;
    const int vPixel = v.pixel;
    const int64_t stepX = output.stepX;
#if defined(VOLLEYCUT_HAVE_NEON) || defined(VOLLEYCUT_HAVE_SSE2)
    // 4-lane int32 accumulators hold at most (scaleX * scaleY / 4) * 255 per lane.
    const bool useSimd = int64_t(scaleX) * scaleY <= 8000000;
#endif
#if defined(VOLLEYCUT_HAVE_NEON)
    const int32x4_t vZero = vdupq_n_s32(0);
    const int32x4_t v255 = vdupq_n_s32(255);
#elif defined(VOLLEYCUT_HAVE_SSE2)
    const __m128i vZero = _mm_setzero_si128();
    const __m128i v255 = _mm_set1_epi32(255);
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
#elif defined(VOLLEYCUT_HAVE_SSE2)
            __m128i accR = vZero, accG = vZero, accB = vZero;
#endif
            int sy = y0;
            if ((sy & 1) != 0 && sy < yEnd) {
                accumulateSingleRow(
                        y.data + int64_t(sy) * yRowStride,
                        u.data + int64_t(sy >> 1) * uRowStride,
                        v.data + int64_t(sy >> 1) * vRowStride,
                        x0, xEnd, yPixel, uPixel, vPixel,
                        luma, redV, greenU, greenV, blueU,
                        red, green, blue);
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

                if ((sx & 1) != 0 && sx < xEnd) {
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
                    ++sx;
                    yOff += yPixel;
                    uOff += uPixel;
                    vOff += vPixel;
                }

#if defined(VOLLEYCUT_HAVE_NEON)
                if (useSimd && yPixel == 1) {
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
#elif defined(VOLLEYCUT_HAVE_SSE2)
                if (useSimd && yPixel == 1) {
                    while (sx + 1 < xEnd) {
                        const int uVal = uRow[uOff];
                        const int vVal = vRow[vOff];
                        const int rv = redV[vVal] + 32768;
                        const int gg = greenU[uVal] + greenV[vVal] + 32768;
                        const int bu = blueU[uVal] + 32768;
                        const __m128i vl = _mm_set_epi32(
                                luma[yRow1[yOff + 1]], luma[yRow1[yOff]],
                                luma[yRow0[yOff + 1]], luma[yRow0[yOff]]);
                        accR = _mm_add_epi32(accR, clamp255_v4(_mm_srai_epi32(_mm_add_epi32(vl, _mm_set1_epi32(rv)), 16), vZero, v255));
                        accG = _mm_add_epi32(accG, clamp255_v4(_mm_srai_epi32(_mm_add_epi32(vl, _mm_set1_epi32(gg)), 16), vZero, v255));
                        accB = _mm_add_epi32(accB, clamp255_v4(_mm_srai_epi32(_mm_add_epi32(vl, _mm_set1_epi32(bu)), 16), vZero, v255));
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
                }
                sy += 2;
            }

            if (sy < yEnd) {
                accumulateSingleRow(
                        y.data + int64_t(sy) * yRowStride,
                        u.data + int64_t(sy >> 1) * uRowStride,
                        v.data + int64_t(sy >> 1) * vRowStride,
                        x0, xEnd, yPixel, uPixel, vPixel,
                        luma, redV, greenU, greenV, blueU,
                        red, green, blue);
            }

#if defined(VOLLEYCUT_HAVE_NEON) || defined(VOLLEYCUT_HAVE_SSE2)
            if (useSimd && yPixel == 1) {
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
        const int last = static_cast<int>(std::ceil(end));
        const int count = last - first;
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

void weightedArea(const Plane& y, const Plane& u, const Plane& v, const Color& color,
                  const Output& output, int left, int top, int width, int height, int rw, int rh) {
    const FlatSpans columns = buildSpans(width, rw);
    const FlatSpans rows = buildSpans(height, rh);
    const double denominator = (double(width) / rw) * (double(height) / rh);
    const jint* luma = color.luma();
    const jint* redV = color.redV();
    const jint* greenU = color.greenU();
    const jint* greenV = color.greenV();
    const jint* blueU = color.blueU();
    const int yRowStride = y.row;
    const int yPixel = y.pixel;
    const int uRowStride = u.row;
    const int uPixel = u.pixel;
    const int vRowStride = v.row;
    const int vPixel = v.pixel;
    const int64_t stepX = output.stepX;
    const double* rowWeightsAll = rows.weights.data();
    const double* colWeightsAll = columns.weights.data();

    for (int dy = 0; dy < rh; ++dy) {
        const int rowFirst = rows.first[dy];
        const int rowCount = rows.count[dy];
        const double* rowWeights = rowWeightsAll + rows.offset[dy];
        uint8_t* outPtr = output.rowStart(dy);
        for (int dx = 0; dx < rw; ++dx, outPtr += stepX) {
            const int colFirst = columns.first[dx];
            const int colCount = columns.count[dx];
            const double* colWeights = colWeightsAll + columns.offset[dx];
            const int sxStart = left + colFirst;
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
                    const int uVal = uRow[uOff];
                    const int vVal = vRow[vOff];
                    const int l = luma[yRow[yOff]];
                    const int r = clamp255((l + redV[vVal] + 32768) >> 16);
                    const int g = clamp255((l + greenU[uVal] + greenV[vVal] + 32768) >> 16);
                    const int b = clamp255((l + blueU[uVal] + 32768) >> 16);
                    const double w = wy * colWeights[ix];
                    red += r * w;
                    green += g * w;
                    blue += b * w;
                    ++ix;
                    ++sx;
                    yOff += yPixel;
                    uOff += uPixel;
                    vOff += vPixel;
                }

                while (ix + 1 < colCount) {
                    const int uVal = uRow[uOff];
                    const int vVal = vRow[vOff];
                    const int rv = redV[vVal] + 32768;
                    const int gg = greenU[uVal] + greenV[vVal] + 32768;
                    const int bu = blueU[uVal] + 32768;

                    const int l0 = luma[yRow[yOff]];
                    const int r0 = clamp255((l0 + rv) >> 16);
                    const int g0 = clamp255((l0 + gg) >> 16);
                    const int b0 = clamp255((l0 + bu) >> 16);
                    const double w0 = wy * colWeights[ix];
                    red += r0 * w0;
                    green += g0 * w0;
                    blue += b0 * w0;

                    const int l1 = luma[yRow[yOff + yPixel]];
                    const int r1 = clamp255((l1 + rv) >> 16);
                    const int g1 = clamp255((l1 + gg) >> 16);
                    const int b1 = clamp255((l1 + bu) >> 16);
                    const double w1 = wy * colWeights[ix + 1];
                    red += r1 * w1;
                    green += g1 * w1;
                    blue += b1 * w1;

                    ix += 2;
                    sx += 2;
                    yOff += int64_t(yPixel) * 2;
                    uOff += uPixel;
                    vOff += vPixel;
                }

                if (ix < colCount) {
                    const int uVal = uRow[uOff];
                    const int vVal = vRow[vOff];
                    const int l = luma[yRow[yOff]];
                    const int r = clamp255((l + redV[vVal] + 32768) >> 16);
                    const int g = clamp255((l + greenU[uVal] + greenV[vVal] + 32768) >> 16);
                    const int b = clamp255((l + blueU[uVal] + 32768) >> 16);
                    const double w = wy * colWeights[ix];
                    red += r * w;
                    green += g * w;
                    blue += b * w;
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
    Plane y{}, u{}, v{};
    const int lastX = left + width - 1, lastY = top + height - 1;
    if (!plane(env, yBuffer, yRow, yPixel, yLimit, lastX, lastY, y)
            || !plane(env, uBuffer, uRow, uPixel, uLimit, lastX / 2, lastY / 2, u)
            || !plane(env, vBuffer, vRow, vPixel, vLimit, lastX / 2, lastY / 2, v)) return;
    Color color{}; env->GetIntArrayRegion(tables, 0, 1280, color.table);
    if (env->ExceptionCheck()) return;

    const size_t outBytes = size_t(ow) * size_t(oh) * 4;
    constexpr size_t kScratchRetentionCap = 262144;
    thread_local std::vector<uint8_t> scratch;
    std::vector<uint8_t> largeBuffer;
    uint8_t* outPtr;
    if (outBytes <= kScratchRetentionCap) {
        if (scratch.size() < outBytes) scratch.resize(outBytes);
        outPtr = scratch.data();
    } else {
        largeBuffer.resize(outBytes);
        outPtr = largeBuffer.data();
    }

    Output output(outPtr, ow, oh, rotation);
    if (width % rw == 0 && height % rh == 0) {
        integerArea(y, u, v, color, output, left, top, width, height, rw, rh);
    } else {
        weightedArea(y, u, v, color, output, left, top, width, height, rw, rh);
    }
    env->SetByteArrayRegion(rgba, 0, static_cast<jsize>(outBytes), reinterpret_cast<const jbyte*>(outPtr));
}
