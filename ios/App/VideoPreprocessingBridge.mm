#include "VideoPreprocessingBridge.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define VOLLEYCUT_HAVE_NEON 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif
#define VOLLEYCUT_HAVE_SSE2 1
#endif

// Disable FMA contraction so ARM64 matches x86_64/Android IEEE-754 area sums on exact .5 ties.
#pragma STDC FP_CONTRACT OFF

namespace {
inline int clamp255(int v) {
    return v < 0 ? 0 : (v > 255 ? 255 : v);
}

struct Color {
    std::array<int, 256> luma, redV, greenU, greenV, blueU;
    Color(double kr, double kb, bool full) {
        double kg = 1 - kr - kb, ys = full ? 1 : 255.0 / 219, cs = full ? 1 : 255.0 / 224;
        auto fixed = [](double v) { return int(std::floor(v * 65536 + 0.5)); };
        for (int i = 0; i < 256; i++) {
            double c = (i - 128) * cs;
            luma[i] = fixed((i - (full ? 0 : 16)) * ys);
            redV[i] = fixed(2 * (1 - kr) * c);
            blueU[i] = fixed(2 * (1 - kb) * c);
            greenU[i] = fixed(-2 * kb * (1 - kb) / kg * c);
            greenV[i] = fixed(-2 * kr * (1 - kr) / kg * c);
        }
    }
    inline void rgb(int y, int u, int v, int &r, int &g, int &b) const {
        const int l = luma[y];
        r = clamp255((l + redV[v] + 32768) >> 16);
        g = clamp255((l + greenU[u] + greenV[v] + 32768) >> 16);
        b = clamp255((l + blueU[u] + 32768) >> 16);
    }
};

const Color &color(int matrix, bool full) {
    static const Color tables[3][2] = {
        {Color(.299, .114, false), Color(.299, .114, true)},
        {Color(.2126, .0722, false), Color(.2126, .0722, true)},
        {Color(.2627, .0593, false), Color(.2627, .0593, true)}
    };
    return tables[matrix][full ? 1 : 0];
}

bool valid(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
           int left, int top, int w, int h, int rotation, int matrix) {
    return y && uv && left >= 0 && top >= 0 && w > 0 && h > 0
        && int64_t(left) + w <= std::numeric_limits<int>::max()
        && int64_t(top) + h <= std::numeric_limits<int>::max()
        && ys >= left + w && uvs >= ((left + w + 1) / 2) * 2
        && (rotation == 0 || rotation == 90 || rotation == 180 || rotation == 270)
        && matrix >= 0 && matrix <= 2;
}

template <typename T, size_t Cap>
struct ScopedScratch {
    std::vector<T> overflow;
    T *ptr = nullptr;

    ScopedScratch(std::vector<T> &retained, size_t count) {
        if (count <= Cap) {
            if (retained.size() < count) retained.resize(count);
            ptr = retained.data();
        } else {
            overflow.resize(count);
            ptr = overflow.data();
        }
    }

    T *data() const { return ptr; }
};

enum class AreaFormat { Rgba, Bgr, Gray };

template <AreaFormat Format>
constexpr int formatChannels() {
    if constexpr (Format == AreaFormat::Rgba) return 4;
    else if constexpr (Format == AreaFormat::Bgr) return 3;
    else return 1;
}

template <int Channels>
struct AreaOutput {
    uint8_t *base;
    int64_t stepX;
    int64_t stepY;

    AreaOutput(uint8_t *data, int width, int height, int rotation) {
        const int64_t rowBytes = int64_t(width) * Channels;
        switch (rotation) {
            case 90:
                base = data + int64_t(width - 1) * Channels;
                stepX = rowBytes;
                stepY = -Channels;
                break;
            case 180:
                base = data + (int64_t(height - 1) * width + (width - 1)) * Channels;
                stepX = -Channels;
                stepY = -rowBytes;
                break;
            case 270:
                base = data + int64_t(height - 1) * rowBytes;
                stepX = -rowBytes;
                stepY = Channels;
                break;
            default:
                base = data;
                stepX = Channels;
                stepY = rowBytes;
                break;
        }
    }

    inline uint8_t *rowStart(int row) const {
        return base + int64_t(row) * stepY;
    }
};

template <AreaFormat Format>
inline void putAreaPixel(uint8_t *dst, double rVal, double gVal, double bVal) {
    const uint8_t r = uint8_t(std::clamp(int(std::nearbyint(rVal)), 0, 255));
    const uint8_t g = uint8_t(std::clamp(int(std::nearbyint(gVal)), 0, 255));
    const uint8_t b = uint8_t(std::clamp(int(std::nearbyint(bVal)), 0, 255));
    if constexpr (Format == AreaFormat::Rgba) {
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = 255;
    } else if constexpr (Format == AreaFormat::Bgr) {
        dst[0] = b;
        dst[1] = g;
        dst[2] = r;
    } else {
        // Matches OpenCV 4.12.0 COLOR_RGBA2GRAY (15-bit fixed-point RY15/GY15/BY15).
        dst[0] = uint8_t((int(r) * 9798 + int(g) * 19235 + int(b) * 3735 + 16384) >> 15);
    }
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
#if defined(__SSE4_1__)
    return _mm_min_epi32(_mm_max_epi32(v, zero), v255);
#else
    (void)v255;
    const __m128i p16 = _mm_packs_epi32(v, v);
    const __m128i p8 = _mm_packus_epi16(p16, p16);
    const __m128i u16 = _mm_unpacklo_epi8(p8, zero);
    return _mm_unpacklo_epi16(u16, zero);
#endif
}
inline int64_t hsum_v4(__m128i v) {
    alignas(16) int32_t lanes[4];
    _mm_store_si128(reinterpret_cast<__m128i *>(lanes), v);
    return int64_t(lanes[0]) + int64_t(lanes[1]) + int64_t(lanes[2]) + int64_t(lanes[3]);
}
#endif

inline void accumulateSingleRowNV12(const uint8_t *yRow, const uint8_t *uvRow,
                                    int x0, int xEnd, const Color &conv,
                                    int64_t &red, int64_t &green, int64_t &blue) {
    const int *luma = conv.luma.data();
    const int *redV = conv.redV.data();
    const int *greenU = conv.greenU.data();
    const int *greenV = conv.greenV.data();
    const int *blueU = conv.blueU.data();
    int sx = x0;

    if ((sx & 1) != 0 && sx < xEnd) {
        int r, g, b;
        conv.rgb(yRow[sx], uvRow[sx - 1], uvRow[sx], r, g, b);
        red += r;
        green += g;
        blue += b;
        ++sx;
    }

    while (sx + 1 < xEnd) {
        const int uVal = uvRow[sx];
        const int vVal = uvRow[sx + 1];
        const int rv = redV[vVal] + 32768;
        const int gg = greenU[uVal] + greenV[vVal] + 32768;
        const int bu = blueU[uVal] + 32768;
        const int l0 = luma[yRow[sx]];
        const int l1 = luma[yRow[sx + 1]];
        red += clamp255((l0 + rv) >> 16) + clamp255((l1 + rv) >> 16);
        green += clamp255((l0 + gg) >> 16) + clamp255((l1 + gg) >> 16);
        blue += clamp255((l0 + bu) >> 16) + clamp255((l1 + bu) >> 16);
        sx += 2;
    }

    if (sx < xEnd) {
        int r, g, b;
        conv.rgb(yRow[sx], uvRow[sx], uvRow[sx + 1], r, g, b);
        red += r;
        green += g;
        blue += b;
    }
}

template <AreaFormat Format>
void integerAreaNV12(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                     const Color &conv, const AreaOutput<formatChannels<Format>()> &output,
                     int srcLeft, int srcTop, int sw, int sh, int rw, int rh) {
    const int scaleX = sw / rw;
    const int scaleY = sh / rh;
    const double denominator = double(scaleX) * double(scaleY);
    const int *luma = conv.luma.data();
    const int *redV = conv.redV.data();
    const int *greenU = conv.greenU.data();
    const int *greenV = conv.greenV.data();
    const int *blueU = conv.blueU.data();
    const int64_t stepX = output.stepX;
#if defined(VOLLEYCUT_HAVE_NEON)
    // 4-lane int32 accumulators hold at most ceil(scaleX * scaleY / 4) * 255 per lane.
    const bool useSimd = int64_t(scaleX) * scaleY <= 8000000;
    const int32x4_t vZero = vdupq_n_s32(0);
    const int32x4_t v255 = vdupq_n_s32(255);
#elif defined(VOLLEYCUT_HAVE_SSE2)
    const bool useSimd = int64_t(scaleX) * scaleY <= 8000000;
    const __m128i vZero = _mm_setzero_si128();
    const __m128i v255 = _mm_set1_epi32(255);
#endif

    for (int row = 0; row < rh; ++row) {
        const int y0 = srcTop + row * scaleY;
        const int yEnd = y0 + scaleY;
        uint8_t *outPtr = output.rowStart(row);
        for (int col = 0; col < rw; ++col, outPtr += stepX) {
            const int x0 = srcLeft + col * scaleX;
            const int xEnd = x0 + scaleX;
            int64_t red = 0, green = 0, blue = 0;
#if defined(VOLLEYCUT_HAVE_NEON)
            int32x4_t accR = vZero, accG = vZero, accB = vZero;
#elif defined(VOLLEYCUT_HAVE_SSE2)
            __m128i accR = vZero, accG = vZero, accB = vZero;
#endif
            int sy = y0;
            if ((sy & 1) != 0 && sy < yEnd) {
                accumulateSingleRowNV12(
                    y + int64_t(sy) * ys,
                    uv + int64_t(sy >> 1) * uvs,
                    x0, xEnd, conv, red, green, blue);
                ++sy;
            }

            while (sy + 1 < yEnd) {
                const uint8_t *yRow0 = y + int64_t(sy) * ys;
                const uint8_t *yRow1 = yRow0 + ys;
                const uint8_t *uvRow = uv + int64_t(sy >> 1) * uvs;
                int sx = x0;

                if ((sx & 1) != 0 && sx < xEnd) {
                    const int uVal = uvRow[sx - 1];
                    const int vVal = uvRow[sx];
                    const int rv = redV[vVal] + 32768;
                    const int gg = greenU[uVal] + greenV[vVal] + 32768;
                    const int bu = blueU[uVal] + 32768;
                    const int l0 = luma[yRow0[sx]];
                    const int l1 = luma[yRow1[sx]];
                    red += clamp255((l0 + rv) >> 16) + clamp255((l1 + rv) >> 16);
                    green += clamp255((l0 + gg) >> 16) + clamp255((l1 + gg) >> 16);
                    blue += clamp255((l0 + bu) >> 16) + clamp255((l1 + bu) >> 16);
                    ++sx;
                }

#if defined(VOLLEYCUT_HAVE_NEON)
                if (useSimd) {
                    while (sx + 1 < xEnd) {
                        const int uVal = uvRow[sx];
                        const int vVal = uvRow[sx + 1];
                        const int rv = redV[vVal] + 32768;
                        const int gg = greenU[uVal] + greenV[vVal] + 32768;
                        const int bu = blueU[uVal] + 32768;
                        const int32_t lumas[4] = {
                            luma[yRow0[sx]], luma[yRow0[sx + 1]],
                            luma[yRow1[sx]], luma[yRow1[sx + 1]]
                        };
                        const int32x4_t vl = vld1q_s32(lumas);
                        accR = vaddq_s32(accR, clamp255_v4(vshrq_n_s32(vaddq_s32(vl, vdupq_n_s32(rv)), 16), vZero, v255));
                        accG = vaddq_s32(accG, clamp255_v4(vshrq_n_s32(vaddq_s32(vl, vdupq_n_s32(gg)), 16), vZero, v255));
                        accB = vaddq_s32(accB, clamp255_v4(vshrq_n_s32(vaddq_s32(vl, vdupq_n_s32(bu)), 16), vZero, v255));
                        sx += 2;
                    }
                } else
#elif defined(VOLLEYCUT_HAVE_SSE2)
                if (useSimd) {
                    while (sx + 1 < xEnd) {
                        const int uVal = uvRow[sx];
                        const int vVal = uvRow[sx + 1];
                        const int rv = redV[vVal] + 32768;
                        const int gg = greenU[uVal] + greenV[vVal] + 32768;
                        const int bu = blueU[uVal] + 32768;
                        const __m128i vl = _mm_set_epi32(
                            luma[yRow1[sx + 1]], luma[yRow1[sx]],
                            luma[yRow0[sx + 1]], luma[yRow0[sx]]);
                        accR = _mm_add_epi32(accR, clamp255_v4(_mm_srai_epi32(_mm_add_epi32(vl, _mm_set1_epi32(rv)), 16), vZero, v255));
                        accG = _mm_add_epi32(accG, clamp255_v4(_mm_srai_epi32(_mm_add_epi32(vl, _mm_set1_epi32(gg)), 16), vZero, v255));
                        accB = _mm_add_epi32(accB, clamp255_v4(_mm_srai_epi32(_mm_add_epi32(vl, _mm_set1_epi32(bu)), 16), vZero, v255));
                        sx += 2;
                    }
                } else
#endif
                {
                    while (sx + 1 < xEnd) {
                        const int uVal = uvRow[sx];
                        const int vVal = uvRow[sx + 1];
                        const int rv = redV[vVal] + 32768;
                        const int gg = greenU[uVal] + greenV[vVal] + 32768;
                        const int bu = blueU[uVal] + 32768;
                        const int l00 = luma[yRow0[sx]];
                        const int l01 = luma[yRow0[sx + 1]];
                        const int l10 = luma[yRow1[sx]];
                        const int l11 = luma[yRow1[sx + 1]];
                        red += clamp255((l00 + rv) >> 16) + clamp255((l01 + rv) >> 16)
                             + clamp255((l10 + rv) >> 16) + clamp255((l11 + rv) >> 16);
                        green += clamp255((l00 + gg) >> 16) + clamp255((l01 + gg) >> 16)
                               + clamp255((l10 + gg) >> 16) + clamp255((l11 + gg) >> 16);
                        blue += clamp255((l00 + bu) >> 16) + clamp255((l01 + bu) >> 16)
                              + clamp255((l10 + bu) >> 16) + clamp255((l11 + bu) >> 16);
                        sx += 2;
                    }
                }

                if (sx < xEnd) {
                    const int uVal = uvRow[sx];
                    const int vVal = uvRow[sx + 1];
                    const int rv = redV[vVal] + 32768;
                    const int gg = greenU[uVal] + greenV[vVal] + 32768;
                    const int bu = blueU[uVal] + 32768;
                    const int l0 = luma[yRow0[sx]];
                    const int l1 = luma[yRow1[sx]];
                    red += clamp255((l0 + rv) >> 16) + clamp255((l1 + rv) >> 16);
                    green += clamp255((l0 + gg) >> 16) + clamp255((l1 + gg) >> 16);
                    blue += clamp255((l0 + bu) >> 16) + clamp255((l1 + bu) >> 16);
                }
                sy += 2;
            }

            if (sy < yEnd) {
                accumulateSingleRowNV12(
                    y + int64_t(sy) * ys,
                    uv + int64_t(sy >> 1) * uvs,
                    x0, xEnd, conv, red, green, blue);
            }

#if defined(VOLLEYCUT_HAVE_NEON) || defined(VOLLEYCUT_HAVE_SSE2)
            if (useSimd) {
                red += hsum_v4(accR);
                green += hsum_v4(accG);
                blue += hsum_v4(accB);
            }
#endif
            putAreaPixel<Format>(outPtr, double(red) / denominator, double(green) / denominator, double(blue) / denominator);
        }
    }
}

struct FlatSpans {
    std::vector<int> first;
    std::vector<int> offset;
    std::vector<int> count;
    std::vector<double> weights;

    void build(int source, int target) {
        first.resize(target);
        offset.resize(target);
        count.resize(target);
        weights.clear();
        const size_t approx = size_t(source) + size_t(target) * 2;
        if (weights.capacity() < approx) weights.reserve(approx);
        const double scale = double(source) / target;
        for (int i = 0; i < target; ++i) {
            const double start = i * scale;
            const double end = std::min(double(source), (i + 1) * scale);
            const int f = int(std::floor(start));
            const int c = std::max(0, int(std::ceil(end)) - f);
            first[i] = f;
            offset[i] = int(weights.size());
            count[i] = c;
            for (int k = 0; k < c; ++k) {
                const int pixel = f + k;
                weights.push_back(std::max(0.0, std::min(end, double(pixel + 1)) - std::max(start, double(pixel))));
            }
        }
    }
};

struct AreaSpanScratch {
    FlatSpans columns;
    FlatSpans rows;
};
thread_local AreaSpanScratch gAreaSpanScratch;

template <AreaFormat Format>
void weightedAreaNV12(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                      const Color &conv, const AreaOutput<formatChannels<Format>()> &output,
                      int srcLeft, int srcTop, int sw, int sh, int rw, int rh) {
    FlatSpans localCols, localRows;
    const bool useTls = (sw <= 16384 && sh <= 16384 && rw <= 4096 && rh <= 4096);
    FlatSpans &columns = useTls ? gAreaSpanScratch.columns : localCols;
    FlatSpans &rows = useTls ? gAreaSpanScratch.rows : localRows;
    columns.build(sw, rw);
    rows.build(sh, rh);

    const double denominator = (double(sw) / rw) * (double(sh) / rh);
    const int *luma = conv.luma.data();
    const int *redV = conv.redV.data();
    const int *greenU = conv.greenU.data();
    const int *greenV = conv.greenV.data();
    const int *blueU = conv.blueU.data();
    const int64_t stepX = output.stepX;
    const double *rowWeightsAll = rows.weights.data();
    const double *colWeightsAll = columns.weights.data();

    for (int row = 0; row < rh; ++row) {
        const int rowFirst = rows.first[row];
        const int rowCount = rows.count[row];
        const double *rowWeights = rowWeightsAll + rows.offset[row];
        uint8_t *outPtr = output.rowStart(row);
        for (int col = 0; col < rw; ++col, outPtr += stepX) {
            const int colCount = columns.count[col];
            const double *colWeights = colWeightsAll + columns.offset[col];
            const int sxStart = srcLeft + columns.first[col];
            double red = 0.0, green = 0.0, blue = 0.0;
            for (int iy = 0; iy < rowCount; ++iy) {
                const int sy = srcTop + rowFirst + iy;
                const double wy = rowWeights[iy];
                const uint8_t *yRow = y + int64_t(sy) * ys;
                const uint8_t *uvRow = uv + int64_t(sy >> 1) * uvs;
                int ix = 0;
                int sx = sxStart;

                if ((sx & 1) != 0 && ix < colCount) {
                    int r, g, b;
                    conv.rgb(yRow[sx], uvRow[sx - 1], uvRow[sx], r, g, b);
                    const double w = wy * colWeights[ix];
                    red += r * w;
                    green += g * w;
                    blue += b * w;
                    ++ix;
                    ++sx;
                }

                while (ix + 1 < colCount) {
                    const int uVal = uvRow[sx];
                    const int vVal = uvRow[sx + 1];
                    const int rv = redV[vVal] + 32768;
                    const int gg = greenU[uVal] + greenV[vVal] + 32768;
                    const int bu = blueU[uVal] + 32768;

                    const int l0 = luma[yRow[sx]];
                    const double w0 = wy * colWeights[ix];
                    red += clamp255((l0 + rv) >> 16) * w0;
                    green += clamp255((l0 + gg) >> 16) * w0;
                    blue += clamp255((l0 + bu) >> 16) * w0;

                    const int l1 = luma[yRow[sx + 1]];
                    const double w1 = wy * colWeights[ix + 1];
                    red += clamp255((l1 + rv) >> 16) * w1;
                    green += clamp255((l1 + gg) >> 16) * w1;
                    blue += clamp255((l1 + bu) >> 16) * w1;

                    ix += 2;
                    sx += 2;
                }

                if (ix < colCount) {
                    int r, g, b;
                    conv.rgb(yRow[sx], uvRow[sx], uvRow[sx + 1], r, g, b);
                    const double w = wy * colWeights[ix];
                    red += r * w;
                    green += g * w;
                    blue += b * w;
                }
            }
            putAreaPixel<Format>(outPtr, red / denominator, green / denominator, blue / denominator);
        }
    }
}

template <AreaFormat Format>
int nv12AreaImpl(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                 int left, int top, int w, int h, int rotation, int matrix,
                 int full, const double *roi, int ow, int oh, uint8_t *out) {
    if (!valid(y, ys, uv, uvs, left, top, w, h, rotation, matrix) || !roi || !out || ow <= 0 || oh <= 0) return -1;
    for (int i = 0; i < 4; ++i) if (!std::isfinite(roi[i])) return -1;
    if (roi[0] < 0 || roi[1] < 0 || roi[2] <= 0 || roi[3] <= 0 || roi[0] + roi[2] > 1 || roi[1] + roi[3] > 1) return -1;
    const int dw = (rotation == 90 || rotation == 270) ? h : w;
    const int dh = (rotation == 90 || rotation == 270) ? w : h;
    const int x0 = std::clamp(int(std::nearbyint(roi[0] * dw)), 0, dw - 1);
    const int y0 = std::clamp(int(std::nearbyint(roi[1] * dh)), 0, dh - 1);
    const int cw = std::clamp(int(std::nearbyint((roi[0] + roi[2]) * dw)), x0 + 1, dw) - x0;
    const int ch = std::clamp(int(std::nearbyint((roi[1] + roi[3]) * dh)), y0 + 1, dh) - y0;
    const bool transpose = rotation == 90 || rotation == 270;
    const int sw = transpose ? ch : cw;
    const int sh = transpose ? cw : ch;
    const int rw = transpose ? oh : ow;
    const int rh = transpose ? ow : oh;
    const int sx0 = rotation == 90 ? y0 : rotation == 180 ? w - x0 - cw : rotation == 270 ? w - y0 - ch : x0;
    const int sy0 = rotation == 90 ? h - x0 - cw : rotation == 180 ? h - y0 - ch : rotation == 270 ? x0 : y0;
    // Resample in source orientation, then rotate the reduced result. Besides
    // contiguous source access this preserves Android's floating-point sums.
    const Color &conv = color(matrix, full != 0);
    const AreaOutput<formatChannels<Format>()> output(out, ow, oh, rotation);
    if (sw % rw == 0 && sh % rh == 0) {
        integerAreaNV12<Format>(y, ys, uv, uvs, conv, output, left + sx0, top + sy0, sw, sh, rw, rh);
    } else {
        weightedAreaNV12<Format>(y, ys, uv, uvs, conv, output, left + sx0, top + sy0, sw, sh, rw, rh);
    }
    return 0;
}

struct BilinearTableScratch {
    std::vector<int> ix, ix1, iy, iy1;
    std::vector<float> dx, dy;
    std::vector<float> gray;
};
thread_local BilinearTableScratch gBilinearScratch;

inline float bilinearChannel(int a, int b, int c, int d, float omx, float dx, float omy, float dy) {
    // Preserve exact left-associative float arithmetic matching the scalar loop.
    const float value = (((float(a) * omx) * omy
                        + (float(b) * dx) * omy)
                        + (float(c) * omx) * dy)
                        + (float(d) * dx) * dy;
    return std::clamp(value, 0.0f, 255.0f);
}

template <int Rotation, typename EmitFn>
void bilinearOrientedNV12(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                          const Color &conv, int left, int top, int w, int h,
                          int x0, int y0, int rw, int rh,
                          const int *ixArr, const int *ix1Arr, const float *dxArr,
                          const int *iyArr, const int *iy1Arr, const float *dyArr,
                          EmitFn &&emit) {
    for (int row = 0; row < rh; ++row) {
        const int oy0 = y0 + iyArr[row];
        const int oy1 = y0 + iy1Arr[row];
        const float dy = dyArr[row];
        const float omy = 1.0f - dy;

        if constexpr (Rotation == 0 || Rotation == 180) {
            const int py0 = top + (Rotation == 0 ? oy0 : (h - 1 - oy0));
            const int py1 = top + (Rotation == 0 ? oy1 : (h - 1 - oy1));
            const uint8_t *yRow0 = y + int64_t(py0) * ys;
            const uint8_t *yRow1 = y + int64_t(py1) * ys;
            const uint8_t *uvRow0 = uv + int64_t(py0 >> 1) * uvs;
            const uint8_t *uvRow1 = uv + int64_t(py1 >> 1) * uvs;

            for (int x = 0; x < rw; ++x) {
                const int ox0 = x0 + ixArr[x];
                const int ox1 = x0 + ix1Arr[x];
                const int px0 = left + (Rotation == 0 ? ox0 : (w - 1 - ox0));
                const int px1 = left + (Rotation == 0 ? ox1 : (w - 1 - ox1));
                const int c0 = (px0 >> 1) * 2;
                const int c1 = (px1 >> 1) * 2;
                const float dx = dxArr[x];
                const float omx = 1.0f - dx;

                int ra, ga, ba, rb, gb, bb, rc, gc, bc, rd, gd, bd;
                conv.rgb(yRow0[px0], uvRow0[c0], uvRow0[c0 + 1], ra, ga, ba);
                conv.rgb(yRow0[px1], uvRow0[c1], uvRow0[c1 + 1], rb, gb, bb);
                conv.rgb(yRow1[px0], uvRow1[c0], uvRow1[c0 + 1], rc, gc, bc);
                conv.rgb(yRow1[px1], uvRow1[c1], uvRow1[c1 + 1], rd, gd, bd);

                emit(row, x,
                     bilinearChannel(ra, rb, rc, rd, omx, dx, omy, dy),
                     bilinearChannel(ga, gb, gc, gd, omx, dx, omy, dy),
                     bilinearChannel(ba, bb, bc, bd, omx, dx, omy, dy));
            }
        } else {
            const int px0 = left + (Rotation == 90 ? oy0 : (w - 1 - oy0));
            const int px1 = left + (Rotation == 90 ? oy1 : (w - 1 - oy1));
            const int c0 = (px0 >> 1) * 2;
            const int c1 = (px1 >> 1) * 2;

            for (int x = 0; x < rw; ++x) {
                const int ox0 = x0 + ixArr[x];
                const int ox1 = x0 + ix1Arr[x];
                const int py0 = top + (Rotation == 90 ? (h - 1 - ox0) : ox0);
                const int py1 = top + (Rotation == 90 ? (h - 1 - ox1) : ox1);
                const uint8_t *yRow0 = y + int64_t(py0) * ys;
                const uint8_t *yRow1 = y + int64_t(py1) * ys;
                const uint8_t *uvRow0 = uv + int64_t(py0 >> 1) * uvs;
                const uint8_t *uvRow1 = uv + int64_t(py1 >> 1) * uvs;
                const float dx = dxArr[x];
                const float omx = 1.0f - dx;

                int ra, ga, ba, rb, gb, bb, rc, gc, bc, rd, gd, bd;
                conv.rgb(yRow0[px0], uvRow0[c0], uvRow0[c0 + 1], ra, ga, ba);
                conv.rgb(yRow1[px0], uvRow1[c0], uvRow1[c0 + 1], rb, gb, bb);
                conv.rgb(yRow0[px1], uvRow0[c1], uvRow0[c1 + 1], rc, gc, bc);
                conv.rgb(yRow1[px1], uvRow1[c1], uvRow1[c1 + 1], rd, gd, bd);

                emit(row, x,
                     bilinearChannel(ra, rb, rc, rd, omx, dx, omy, dy),
                     bilinearChannel(ga, gb, gc, gd, omx, dx, omy, dy),
                     bilinearChannel(ba, bb, bc, bd, omx, dx, omy, dy));
            }
        }
    }
}

void buildBilinearTables(int cw, int ch, int rw, int rh,
                         int *ixArr, int *ix1Arr, float *dxArr,
                         int *iyArr, int *iy1Arr, float *dyArr) {
    for (int x = 0; x < rw; ++x) {
        const double sx = std::clamp((x + 0.5) * cw / rw - 0.5, 0.0, double(cw - 1));
        const int ix = int(sx);
        ixArr[x] = ix;
        ix1Arr[x] = std::min(cw - 1, ix + 1);
        dxArr[x] = float(sx - ix);
    }
    for (int row = 0; row < rh; ++row) {
        const double sy = std::clamp((row + 0.5) * ch / rh - 0.5, 0.0, double(ch - 1));
        const int iy = int(sy);
        iyArr[row] = iy;
        iy1Arr[row] = std::min(ch - 1, iy + 1);
        dyArr[row] = float(sy - iy);
    }
}

template <typename EmitFn>
void dispatchBilinearOriented(int rotation, const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                              const Color &conv, int left, int top, int w, int h,
                              int x0, int y0, int rw, int rh,
                              const int *ixArr, const int *ix1Arr, const float *dxArr,
                              const int *iyArr, const int *iy1Arr, const float *dyArr,
                              EmitFn &&emit) {
    if (rotation == 90) {
        bilinearOrientedNV12<90>(y, ys, uv, uvs, conv, left, top, w, h, x0, y0, rw, rh,
                                 ixArr, ix1Arr, dxArr, iyArr, iy1Arr, dyArr, emit);
    } else if (rotation == 180) {
        bilinearOrientedNV12<180>(y, ys, uv, uvs, conv, left, top, w, h, x0, y0, rw, rh,
                                  ixArr, ix1Arr, dxArr, iyArr, iy1Arr, dyArr, emit);
    } else if (rotation == 270) {
        bilinearOrientedNV12<270>(y, ys, uv, uvs, conv, left, top, w, h, x0, y0, rw, rh,
                                  ixArr, ix1Arr, dxArr, iyArr, iy1Arr, dyArr, emit);
    } else {
        bilinearOrientedNV12<0>(y, ys, uv, uvs, conv, left, top, w, h, x0, y0, rw, rh,
                                ixArr, ix1Arr, dxArr, iyArr, iy1Arr, dyArr, emit);
    }
}
} // namespace

// Android's player crop converts the four contributing pixels before interpolation.
// Keep the same Q11 weights and intermediate truncation as the byte resize kernel.
int vc_player_crop(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                   int left, int top, int w, int h, int rotation, int matrix, int full, uint8_t *out) {
    const bool transpose = rotation == 90 || rotation == 270;
    const int width = transpose ? h : w, height = transpose ? w : h;
    if (!out || width < 224 || height < 126 || width * 9LL != height * 16LL ||
        !valid(y, ys, uv, uvs, left, top, w, h, rotation, matrix)) return -1;
    struct Axis { int a, b, weight; };
    auto axes = [](Axis *dst, int n, int skip, int length, int origin, bool reverse) {
        const double scale = double(length) / (skip + n);
        auto pos = [&](int index) { return origin + (reverse ? length - 1 - index : index); };
        for (int i = 0; i < n; ++i) {
            const float center = float((i + skip + .5) * scale - .5);
            const int first = std::min(int(center), length - 1);
            dst[i] = {pos(first), pos(std::min(first + 1, length - 1)), int(std::nearbyint((center - first) * 2048))};
        }
    };
    Axis cols[224], rows[96];
    axes(cols, 224, 0, width, transpose ? top : left, rotation == 90 || rotation == 180);
    axes(rows, 96, 30, height, transpose ? left : top, rotation == 180 || rotation == 270);
    const auto &table = color(matrix, full);
    auto read = [&](int x, int row) {
        if (transpose) std::swap(x, row);
        const auto *chroma = uv + (row / 2) * uvs + (x / 2) * 2;
        std::array<int, 3> bgr;
        table.rgb(y[row * ys + x], chroma[0], chroma[1], bgr[2], bgr[1], bgr[0]);
        return bgr;
    };
    for (auto row : rows) for (auto col : cols) {
        const auto a = read(col.a, row.a), b = read(col.b, row.a);
        const auto c = read(col.a, row.b), d = read(col.b, row.b);
        for (int i = 0; i < 3; ++i) {
            const int upper = ((a[i] << 11) + (b[i] - a[i]) * col.weight) >> 4;
            const int lower = ((c[i] << 11) + (d[i] - c[i]) * col.weight) >> 4;
            *out++ = ((upper * (2048 - row.weight) >> 16) + (lower * row.weight >> 16) + 2) >> 2;
        }
    }
    return 0;
}

void vc_player_pack(const uint8_t *current, const uint8_t *previous, float *chw) {
    constexpr int n = 224 * 96;
    for (int i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) {
        int value = current[3 * i + c];
        chw[c * n + i] = (value - 128) / 128.f;
        chw[(c + 3) * n + i] = std::abs(value - previous[3 * i + c]) / 128.f;
    }
}

// Same Float32 operation order as the original graph up to the first convolution.
// Each pixel yields center BGR, mean motion to each neighbor, and their minimum.
void vc_ball_pack(const uint8_t *a, const uint8_t *b, const uint8_t *c, float *out) {
    constexpr int n = 512 * 288;
    static const auto normalized = [] {
        std::array<float, 256> table{};
        for (int i = 0; i < 256; ++i) table[i] = (i - 114) / 60.f;
        return table;
    }();
    for (int i = 0; i < n; ++i) {
        float left = 0, right = 0;
        for (int ch = 0; ch < 3; ++ch) {
            const int j = i * 3 + ch;
            const float value = normalized[b[j]];
            out[ch * n + i] = value;
            left += std::abs(value - normalized[a[j]]);
            right += std::abs(value - normalized[c[j]]);
        }
        left /= 3.f;
        right /= 3.f;
        out[3*n+i] = left;
        out[4*n+i] = right;
        out[5*n+i] = std::min(left, right);
    }
}

// Ball input uses independently resized luma and interleaved chroma.
void vc_ball_bgr(const uint8_t *y, const uint8_t *uv, int matrix, int full, uint8_t *out) {
    const auto &table = color(matrix, full);
    for (int i = 0; i < 512 * 288; ++i) {
        int r, g, b;
        table.rgb(y[i], uv[2*i], uv[2*i+1], r, g, b);
        *out++ = b; *out++ = g; *out++ = r;
    }
}

int vc_nv12_area(const uint8_t *y, int ys, const uint8_t *uv, int uvs, int left, int top, int w, int h,
                 int rotation, int matrix, int full, const double *roi, int ow, int oh, uint8_t *rgba) {
    return nv12AreaImpl<AreaFormat::Rgba>(y, ys, uv, uvs, left, top, w, h, rotation, matrix, full, roi, ow, oh, rgba);
}

int vc_nv12_area_gray(const uint8_t *y, int ys, const uint8_t *uv, int uvs, int left, int top, int w, int h,
                      int rotation, int matrix, int full, const double *roi, int ow, int oh, uint8_t *gray) {
    return nv12AreaImpl<AreaFormat::Gray>(y, ys, uv, uvs, left, top, w, h, rotation, matrix, full, roi, ow, oh, gray);
}

int vc_nv12_area_bgr(const uint8_t *y, int ys, const uint8_t *uv, int uvs, int left, int top, int w, int h,
                     int rotation, int matrix, int full, const double *roi, int ow, int oh, uint8_t *bgr) {
    return nv12AreaImpl<AreaFormat::Bgr>(y, ys, uv, uvs, left, top, w, h, rotation, matrix, full, roi, ow, oh, bgr);
}

int vc_nv12_letterbox(const uint8_t *y, int ys, const uint8_t *uv, int uvs, int left, int top, int w, int h,
                      int rotation, int matrix, int full, const int *g, int size, float *rgb) {
    if (!valid(y, ys, uv, uvs, left, top, w, h, rotation, matrix) || !g || !rgb || size <= 0
        || int64_t(size) * size > std::numeric_limits<int>::max() / 3) return -1;
    const int x0 = g[0], y0 = g[1], cw = g[2], ch = g[3], rw = g[4], rh = g[5], padX = g[6], padY = g[7];
    const int dw = (rotation == 90 || rotation == 270) ? h : w;
    const int dh = (rotation == 90 || rotation == 270) ? w : h;
    if (x0 < 0 || y0 < 0 || cw <= 0 || ch <= 0 || x0 + cw > dw || y0 + ch > dh
        || rw <= 0 || rh <= 0 || padX < 0 || padY < 0 || padX + rw > size || padY + rh > size) return -1;

    constexpr size_t kTableCap = 4096;
    ScopedScratch<int, kTableCap> ixBuf(gBilinearScratch.ix, size_t(rw));
    ScopedScratch<int, kTableCap> ix1Buf(gBilinearScratch.ix1, size_t(rw));
    ScopedScratch<float, kTableCap> dxBuf(gBilinearScratch.dx, size_t(rw));
    ScopedScratch<int, kTableCap> iyBuf(gBilinearScratch.iy, size_t(rh));
    ScopedScratch<int, kTableCap> iy1Buf(gBilinearScratch.iy1, size_t(rh));
    ScopedScratch<float, kTableCap> dyBuf(gBilinearScratch.dy, size_t(rh));
    buildBilinearTables(cw, ch, rw, rh, ixBuf.data(), ix1Buf.data(), dxBuf.data(),
                        iyBuf.data(), iy1Buf.data(), dyBuf.data());

    // Zero only letterbox padding borders; content rect is completely overwritten below.
    if (padY > 0) std::fill_n(rgb, size_t(padY) * size * 3, 0.0f);
    if (padY + rh < size) std::fill_n(rgb + size_t(padY + rh) * size * 3, size_t(size - padY - rh) * size * 3, 0.0f);
    if (padX > 0 || padX + rw < size) {
        for (int row = padY; row < padY + rh; ++row) {
            float *dstRow = rgb + size_t(row) * size * 3;
            if (padX > 0) std::fill_n(dstRow, size_t(padX) * 3, 0.0f);
            if (padX + rw < size) std::fill_n(dstRow + size_t(padX + rw) * 3, size_t(size - padX - rw) * 3, 0.0f);
        }
    }

    const Color &conv = color(matrix, full != 0);
    dispatchBilinearOriented(
        rotation, y, ys, uv, uvs, conv, left, top, w, h, x0, y0, rw, rh,
        ixBuf.data(), ix1Buf.data(), dxBuf.data(), iyBuf.data(), iy1Buf.data(), dyBuf.data(),
        [&](int row, int x, float rVal, float gVal, float bVal) {
            float *dst = rgb + (size_t(row + padY) * size + size_t(x + padX)) * 3;
            dst[0] = rVal;
            dst[1] = gVal;
            dst[2] = bVal;
        });
    return 0;
}

int vc_nv12_neural_prepare(const uint8_t *y, int ys, const uint8_t *uv, int uvs, int left, int top, int w, int h,
                           int rotation, int matrix, int full, const int *g, int size,
                           float *outCHW, float *outQuality6) {
    if (!valid(y, ys, uv, uvs, left, top, w, h, rotation, matrix) || !g || !outCHW || !outQuality6 || size <= 0
        || int64_t(size) * size > std::numeric_limits<int>::max() / 3) return -1;
    const int x0 = g[0], y0 = g[1], cw = g[2], ch = g[3], rw = g[4], rh = g[5], padX = g[6], padY = g[7];
    const int dw = (rotation == 90 || rotation == 270) ? h : w;
    const int dh = (rotation == 90 || rotation == 270) ? w : h;
    if (x0 < 0 || y0 < 0 || cw <= 0 || ch <= 0 || x0 + cw > dw || y0 + ch > dh
        || rw <= 0 || rh <= 0 || padX < 0 || padY < 0 || padX + rw > size || padY + rh > size) return -1;

    constexpr size_t kTableCap = 4096;
    ScopedScratch<int, kTableCap> ixBuf(gBilinearScratch.ix, size_t(rw));
    ScopedScratch<int, kTableCap> ix1Buf(gBilinearScratch.ix1, size_t(rw));
    ScopedScratch<float, kTableCap> dxBuf(gBilinearScratch.dx, size_t(rw));
    ScopedScratch<int, kTableCap> iyBuf(gBilinearScratch.iy, size_t(rh));
    ScopedScratch<int, kTableCap> iy1Buf(gBilinearScratch.iy1, size_t(rh));
    ScopedScratch<float, kTableCap> dyBuf(gBilinearScratch.dy, size_t(rh));
    buildBilinearTables(cw, ch, rw, rh, ixBuf.data(), ix1Buf.data(), dxBuf.data(),
                        iyBuf.data(), iy1Buf.data(), dyBuf.data());

    const int plane = size * size;
    const int n = rw * rh;
    ScopedScratch<float, 512 * 512> grayBuf(gBilinearScratch.gray, size_t(n));
    float *gray = grayBuf.data();

    float *outR = outCHW;
    float *outG = outCHW + plane;
    float *outB = outCHW + 2 * plane;

    // Exact ImageNet normalized values for black padding (rgb == 0.0f).
    constexpr float kMeanR = 0.485f, kMeanG = 0.456f, kMeanB = 0.406f;
    constexpr float kScaleR = 0.229f, kScaleG = 0.224f, kScaleB = 0.225f;
    const float padR = (0.0f / 255.0f - kMeanR) / kScaleR;
    const float padG = (0.0f / 255.0f - kMeanG) / kScaleG;
    const float padB = (0.0f / 255.0f - kMeanB) / kScaleB;
    auto fillPad = [&](int offset, int count) {
        std::fill_n(outR + offset, count, padR);
        std::fill_n(outG + offset, count, padG);
        std::fill_n(outB + offset, count, padB);
    };
    if (padY > 0) fillPad(0, padY * size);
    if (padY + rh < size) fillPad((padY + rh) * size, (size - padY - rh) * size);
    if (padX > 0 || padX + rw < size) {
        for (int row = padY; row < padY + rh; ++row) {
            const int rowOff = row * size;
            if (padX > 0) fillPad(rowOff, padX);
            if (padX + rw < size) fillPad(rowOff + padX + rw, size - padX - rw);
        }
    }

    const float clipLow = 2.0f / 255.0f;
    const float clipHigh = 253.0f / 255.0f;
    double sum = 0.0, squares = 0.0, clipped = 0.0;

    const Color &conv = color(matrix, full != 0);
    dispatchBilinearOriented(
        rotation, y, ys, uv, uvs, conv, left, top, w, h, x0, y0, rw, rh,
        ixBuf.data(), ix1Buf.data(), dxBuf.data(), iyBuf.data(), iy1Buf.data(), dyBuf.data(),
        [&](int row, int x, float rVal, float gVal, float bVal) {
            const float normR = (rVal / 255.0f - kMeanR) / kScaleR;
            const float normG = (gVal / 255.0f - kMeanG) / kScaleG;
            const float normB = (bVal / 255.0f - kMeanB) / kScaleB;
            const int outIdx = (row + padY) * size + (x + padX);
            outR[outIdx] = normR;
            outG[outIdx] = normG;
            outB[outIdx] = normB;

            // Round-trip through normalized CHW values to match NeuralRallyContract.quality bit-for-bit.
            const double r = std::floor(double((normR * kScaleR + kMeanR) * 255.0f) + 0.5);
            const double g = std::floor(double((normG * kScaleG + kMeanG) * 255.0f) + 0.5);
            const double b = std::floor(double((normB * kScaleB + kMeanB) * 255.0f) + 0.5);
            const float v = float(std::floor(0.299 * r + 0.587 * g + 0.114 * b + 0.5)) / 255.0f;
            gray[row * rw + x] = v;
            sum += double(v);
            squares += double(v * v);
            if (v <= clipLow || v >= clipHigh) clipped += 1.0;
        });

    double lapSum = 0.0, lapSquares = 0.0;
    for (int row = 0; row < rh; ++row) {
        const int yu = (row == 0) ? std::min(1, rh - 1) : (row - 1);
        const int yd = (row == rh - 1) ? std::max(0, rh - 2) : (row + 1);
        const float *rowC = gray + row * rw;
        const float *rowU = gray + yu * rw;
        const float *rowD = gray + yd * rw;
        auto accumLap = [&](int x, int xl, int xr) {
            const double v = double((((rowC[xl] + rowC[xr]) + rowU[x]) + rowD[x]) - 4.0f * rowC[x]);
            lapSum += v;
            lapSquares += v * v;
        };
        accumLap(0, std::min(1, rw - 1), rw == 1 ? 0 : 1);
        for (int x = 1; x < rw - 1; ++x) accumLap(x, x - 1, x + 1);
        if (rw > 1) accumLap(rw - 1, rw - 2, std::max(0, rw - 2));
    }

    const double count = double(n);
    outQuality6[0] = float(n) / float(plane);
    outQuality6[1] = float(sum / count);
    outQuality6[2] = float(std::sqrt(std::max(0.0, squares / count - sum * sum / count / count)));
    outQuality6[3] = float(std::max(0.0, lapSquares / count - lapSum * lapSum / count / count));
    outQuality6[4] = float(clipped / count);
    outQuality6[5] = 0.0f;
    return 0;
}
