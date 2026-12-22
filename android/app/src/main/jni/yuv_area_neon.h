#pragma once
#include "yuv_common.h"
#include <arm_neon.h>
#include <algorithm>
#include <cstring>

namespace volleycut_yuv::area_neon {

// The 5:1 AV reduction processes two output rows at a time. Computing both
// halves of each chroma pair together avoids repeated loads for adjacent bins.
constexpr int width = 960, height = 540;

// Represent all 256 entries of a production lookup table exactly by two
// multiply-adds. A least-squares approximation would shift near-tie pixels.
struct Linear {
    int32_t integer, base;
    uint32_t fraction, bias;

    static int64_t floorDiv(int64_t a, int b) { return a / b - (a % b < 0); }
    bool fit(const jint *tab) {
        constexpr int64_t q = 65536;
        int64_t lo = -200000 * q, hi = 200000 * q;
        for (int i = 1; i < 256; i++) {
            if (std::abs(int64_t(tab[i])) > 40000000 || std::abs(int64_t(tab[0])) > 40000000)
                return false;
            // Find the intersection of all slope intervals whose quantized
            // differences could give the exact table. The fractional part
            // of each unrounded entry lies in [0,q), so the difference
            // has an unknown error of at most q-1 in either direction.
            for (int j = 0; j < i; j++) {
                const int64_t d = (int64_t(tab[i]) - tab[j]) * q;
                lo = std::max(lo, -floorDiv(-d + q - 1, i - j));
                hi = std::min(hi, floorDiv(d + q - 1, i - j));
            }
        }
        if (lo > hi) return false;
        // Verify every entry before using the SIMD path. Unknown or
        // non-linear tables use the general area implementation.
        const int64_t k = (lo + hi) / 2;
        int64_t b = int64_t(tab[0]) * q;
        for (int i = 1; i < 256; i++) b = std::max(b, int64_t(tab[i]) * q - k * i);
        integer = static_cast<int32_t>(floorDiv(k, q));
        fraction = static_cast<uint32_t>(k - q * integer);
        base = tab[0];
        bias = static_cast<uint32_t>(b - q * base);
        if (bias >= q) return false;
        for (int i = 0; i < 256; i++) {
            if (base + i * integer + int((bias + fraction * i) >> 16) != tab[i]) return false;
        }
        return true;
    }
    inline int32x4_t apply(uint32x4_t x) const {
        const uint32x4_t frac = vmlaq_n_u32(vdupq_n_u32(bias), x, fraction);
        const int32x4_t whole = vmlaq_n_s32(vdupq_n_s32(base), vreinterpretq_s32_u32(x), integer);
        return vreinterpretq_s32_u32(vsraq_n_u32(vreinterpretq_u32_s32(whole), frac, 16));
    }
};
struct Coefficients {
    Linear y, rv, gu, gv, bu;
    jint previous[1280]{};
    bool valid = false;
    bool init(const jint *tab) {
        if (valid && !std::memcmp(previous, tab, sizeof previous)) return true;
        valid = y.fit(tab) && rv.fit(tab + 256) && gu.fit(tab + 512) && gv.fit(tab + 768) &&
                bu.fit(tab + 1024);
        if (valid) std::memcpy(previous, tab, sizeof previous);
        return valid;
    }
};

struct Pair {
    int32x4_t lo, hi;
};
struct Color {
    Pair r, g, b;
};
struct Pixels {
    uint8x16_t r, g, b;
};

inline Pair expand(uint8x8_t x, const Linear &linear) {
    const auto w = vmovl_u8(x);
    return {linear.apply(vmovl_u16(vget_low_u16(w))), linear.apply(vmovl_high_u16(w))};
}

inline uint8x8_t chroma(const uint8_t *src, int step, int x) {
    if (step == 1) return vld1_u8(src + x / 2);
    // Last sample of an interleaved row may be exactly the last byte of
    // the buffer. Offset the load to avoid ever reading the next byte.
    if (x == width - 16) return vld2_u8(src + x - 1).val[1];
    return vld2_u8(src + x).val[0];
}

inline Color uv(const DirectPlane &u, const DirectPlane &v, int x, int row, const Coefficients &c) {
    const auto cu = chroma(u.data + int64_t(row) * u.row, u.pixel, x);
    const auto cv = chroma(v.data + int64_t(row) * v.row, v.pixel, x);
    const auto a = expand(cu, c.gu), b = expand(cv, c.gv);
    return {expand(cv, c.rv), {vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi)}, expand(cu, c.bu)};
}

inline uint8x8_t clipped(Pair y, Pair offset) {
    const auto a = vrshrn_n_s32(vaddq_s32(y.lo, offset.lo), 16);
    const auto b = vrshrn_high_n_s32(a, vaddq_s32(y.hi, offset.hi), 16);
    return vqmovun_s16(b);
}
inline uint8x16_t channel(Pair even, Pair odd, Pair offset) {
    const auto packed = vzip_u8(clipped(even, offset), clipped(odd, offset));
    return vcombine_u8(packed.val[0], packed.val[1]);
}
inline Pixels rgb(const uint8_t *src, Color offs, const Coefficients &c) {
    const auto l = vld2_u8(src);
    const auto even = expand(l.val[0], c.y), odd = expand(l.val[1], c.y);
    return {channel(even, odd, offs.r), channel(even, odd, offs.g), channel(even, odd, offs.b)};
}
// Accumulate full-resolution clipped values, maintaining the integral area
// contract on odd-size filters. Adjacent 5x5 bins can share chroma samples.
struct Sums {
    uint16x8_t lo{}, hi{};
    inline void add(uint8x16_t px) {
        lo = vaddw_u8(lo, vget_low_u8(px));
        hi = vaddw_high_u8(hi, px);
    }
    inline void store(uint16_t *dst) const {
        vst1q_u16(dst, lo);
        vst1q_u16(dst + 8, hi);
    }
};
struct RgbSums {
    Sums r, g, b;
    inline void add(Pixels p) {
        r.add(p.r);
        g.add(p.g);
        b.add(p.b);
    }
};
inline uint8_t pack5(const uint16_t *p) {
    // Denominator 25 is odd, so no half-integer ties exist.
    return static_cast<uint8_t>((p[0] + p[1] + p[2] + p[3] + p[4] + 12) / 25);
}
inline bool reduce(const DirectPlane &y, const DirectPlane &u, const DirectPlane &v, const jint *tables,
                   uint8_t *dst) {
    if (y.pixel != 1 || u.pixel > 2 || v.pixel > 2) return false;
    thread_local Coefficients coeff;
    if (!coeff.init(tables)) return false;
    alignas(64) uint16_t r[width * 2], g[width * 2], b[width * 2];
    for (int row = 0; row < height; row += 10) {
        for (int x = 0; x < width; x += 16) {
            RgbSums first{}, second{};
            for (int d = 0; d < 10; d += 2) {
                const auto *luma = y.data + int64_t(row + d) * y.row + x;
                const Color offs = uv(u, v, x, (row + d) / 2, coeff);
                (d < 5 ? first : second).add(rgb(luma, offs, coeff));
                (d + 1 < 5 ? first : second).add(rgb(luma + y.row, offs, coeff));
            }
            first.r.store(r + x);
            first.g.store(g + x);
            first.b.store(b + x);
            second.r.store(r + width + x);
            second.g.store(g + width + x);
            second.b.store(b + width + x);
        }
        for (int i = 0; i < width * 2; i += 5, dst += 4) {
            dst[0] = pack5(r + i);
            dst[1] = pack5(g + i);
            dst[2] = pack5(b + i);
            dst[3] = 255;
        }
    }
    return true;
}
}  // namespace volleycut_yuv::area_neon
