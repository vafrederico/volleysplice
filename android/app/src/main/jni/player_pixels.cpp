#include "yuv_common.h"

#include <algorithm>
#include <limits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
using volleycut_yuv::DirectPlane;
using volleycut_yuv::invalid;
using volleycut_yuv::resolveBoundedPlane;

constexpr int kWidth = 224, kHeight = 96, kSkip = 30;
constexpr int kPixels = kWidth * kHeight;
constexpr int kBytes = 3 * kPixels;

// Folding rotation, crop origin and the plane strides into each axis keeps the
// sample loop identical for all four rotations, including odd crop origins.
struct Offsets {
    int y, u, v;
};
struct Axis {
    Offsets first, second;
    int weight;
};

void makeAxis(Axis* axis, int count, int skip, int origin, int length, bool reverse, Offsets steps) {
    auto offsets = [&](int index) -> Offsets {
        const int p = origin + (reverse ? length - 1 - index : index);
        return {p * steps.y, (p / 2) * steps.u, (p / 2) * steps.v};
    };
    // Match OpenCV INTER_LINEAR for CV_8U. Compute centers in double, then
    // convert to float before quantizing the fractional coefficient to Q11.
    const double scale = double(length) / (count + skip);
    for (int i = 0; i < count; ++i) {
        const float center = static_cast<float>((i + skip + .5) * scale - .5);
        const int first = std::min(static_cast<int>(center), length - 1);
        const int weight = volleycut_yuv::roundEvenInt((center - first) * 2048);
        axis[i] = {offsets(first), offsets(std::min(first + 1, length - 1)), weight};
    }
}

struct Bgr {
    int b, g, r;
};

inline uint8_t bilinear(int a, int b, int c, int d, int wx, int wy) {
    // The byte resize kernel truncates the two vertical products independently
    // before rounding the final two bits.
    const int top = ((a << 11) + (b - a) * wx) >> 4;
    const int bottom = ((c << 11) + (d - c) * wx) >> 4;
    return static_cast<uint8_t>(((top * (2048 - wy) >> 16) + (bottom * wy >> 16) + 2) >> 2);
}

void cropPixels(const DirectPlane& y, const DirectPlane& u, const DirectPlane& v,
                int left, int top, int width, int height, int rotation,
                const jint* table, uint8_t* out) {
    const Offsets stride{y.row, u.row, v.row}, pixel{y.pixel, u.pixel, v.pixel};
    const bool transpose = rotation == 90 || rotation == 270;
    Axis columns[kWidth], rows[kHeight];
    makeAxis(columns, kWidth, 0, transpose ? top : left, transpose ? height : width,
             rotation == 90 || rotation == 180, transpose ? stride : pixel);
    makeAxis(rows, kHeight, kSkip, transpose ? left : top, transpose ? width : height,
             rotation == 180 || rotation == 270, transpose ? pixel : stride);

    // Convert and clip the four contributing pixels before interpolating.
    auto sample = [&](Offsets row, Offsets col) -> Bgr {
        Bgr color;
        volleycut_yuv::yuvToRgb(y.data[row.y + col.y], u.data[row.u + col.u],
                                v.data[row.v + col.v], table, color.r, color.g, color.b);
        return color;
    };
    for (const Axis& row : rows) {
        for (const Axis& col : columns) {
            const Bgr a = sample(row.first, col.first);
            const Bgr b = sample(row.first, col.second);
            const Bgr c = sample(row.second, col.first);
            const Bgr d = sample(row.second, col.second);
            *out++ = bilinear(a.b, b.b, c.b, d.b, col.weight, row.weight);
            *out++ = bilinear(a.g, b.g, c.g, d.g, col.weight, row.weight);
            *out++ = bilinear(a.r, b.r, c.r, d.r, col.weight, row.weight);
        }
    }
}

void packPixels(const uint8_t* image, const uint8_t* previous, float* dst) {
#if defined(__aarch64__)
    static_assert(kPixels % 8 == 0);
    for (int i = 0; i < kPixels; i += 8) {
        const auto now = vld3_u8(image + i * 3);
        const auto prev = vld3_u8(previous + i * 3);
        for (int c = 0; c < 3; ++c) {
            const auto pixel = vmovl_u8(now.val[c]);
            const auto delta = vabdl_u8(now.val[c], prev.val[c]);
            const auto centered = vsubq_s16(vreinterpretq_s16_u16(pixel), vdupq_n_s16(128));
            float* color = dst + c * kPixels + i;
            float* motion = color + 3 * kPixels;
            vst1q_f32(color, vcvtq_n_f32_s32(vmovl_s16(vget_low_s16(centered)), 7));
            vst1q_f32(color + 4, vcvtq_n_f32_s32(vmovl_high_s16(centered), 7));
            vst1q_f32(motion, vcvtq_n_f32_u32(vmovl_u16(vget_low_u16(delta)), 7));
            vst1q_f32(motion + 4, vcvtq_n_f32_u32(vmovl_high_u16(delta), 7));
        }
    }
#else
    for (int i = 0; i < kPixels; ++i) {
        for (int c = 0; c < 3; ++c) {
            const int a = image[3 * i + c], b = previous[3 * i + c];
            dst[c * kPixels + i] = (a - 128) / 128.f;
            dst[(3 + c) * kPixels + i] = std::abs(a - b) / 128.f;
        }
    }
#endif
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_nativeanalysis_PlayerPixels_crop(JNIEnv* env, jclass,
        jobject yBuffer, jint yRow, jint yPixel, jint yPos, jint yLimit,
        jobject uBuffer, jint uRow, jint uPixel, jint uPos, jint uLimit,
        jobject vBuffer, jint vRow, jint vPixel, jint vPos, jint vLimit,
        jint left, jint top, jint width, jint height, jint rotation,
        jintArray tables, jbyteArray output) {
    const bool transpose = rotation == 90 || rotation == 270;
    const int w = transpose ? height : width, h = transpose ? width : height;
    if (left < 0 || top < 0 || int64_t(left) + width > std::numeric_limits<int>::max()
            || int64_t(top) + height > std::numeric_limits<int>::max()
            || rotation < 0 || rotation >= 360 || rotation % 90 != 0
            || w < kWidth || h < kHeight + kSkip || int64_t(w) * 9 != int64_t(h) * 16
            || !tables || env->GetArrayLength(tables) != 1280
            || !output || env->GetArrayLength(output) != kBytes) {
        invalid(env, "Invalid player crop geometry or buffers");
        return;
    }
    const int lastX = left + width - 1, lastY = top + height - 1;
    DirectPlane y{}, u{}, v{};
    if (!resolveBoundedPlane(env, yBuffer, yRow, yPixel, yLimit, lastX, lastY, y, yPos)
            || !resolveBoundedPlane(env, uBuffer, uRow, uPixel, uLimit, lastX / 2, lastY / 2, u, uPos)
            || !resolveBoundedPlane(env, vBuffer, vRow, vPixel, vLimit, lastX / 2, lastY / 2, v, vPos)) return;
    jint colorTables[1280];
    env->GetIntArrayRegion(tables, 0, 1280, colorTables);
    if (env->ExceptionCheck()) return;
    thread_local std::vector<uint8_t> pixels(kBytes);
    cropPixels(y, u, v, left, top, width, height, rotation, colorTables, pixels.data());
    env->SetByteArrayRegion(output, 0, kBytes, reinterpret_cast<const jbyte*>(pixels.data()));
}

extern "C" JNIEXPORT void JNICALL
Java_com_volleycut_nativeanalysis_PlayerPixels_pack(JNIEnv* env, jclass, jbyteArray image,
                                                   jbyteArray previous, jobject output) {
    if (!image || env->GetArrayLength(image) != kBytes || !previous
            || env->GetArrayLength(previous) != kBytes || !output
            || env->GetDirectBufferCapacity(output) < 6 * kPixels) {
        invalid(env, "Invalid player input tensor shape");
        return;
    }
    auto* dst = static_cast<float*>(env->GetDirectBufferAddress(output));
    if (!dst || uintptr_t(dst) % alignof(float) != 0) {
        invalid(env, "Invalid player input float buffer");
        return;
    }
    const bool same = env->IsSameObject(image, previous);
    jbyte* p = env->GetByteArrayElements(image, nullptr);
    if (!p) return;
    jbyte* q = same ? p : env->GetByteArrayElements(previous, nullptr);
    if (q) {
        packPixels(reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(q), dst);
        if (!same) env->ReleaseByteArrayElements(previous, q, JNI_ABORT);
    }
    env->ReleaseByteArrayElements(image, p, JNI_ABORT);
}
