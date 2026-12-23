#ifndef VOLLEYCUT_YUV_COMMON_H_
#define VOLLEYCUT_YUV_COMMON_H_

#include <jni.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace volleycut_yuv {

inline void invalid(JNIEnv* env, const char* message) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), message);
}

inline int clamp255(int value) {
    return value < 0 ? 0 : (value > 255 ? 255 : value);
}

inline int roundEvenInt(double value) {
    const int low = static_cast<int>(std::floor(value));
    const double fraction = value - low;
    return low + (fraction > 0.5 || (fraction == 0.5 && (low & 1)));
}

inline uint8_t roundEvenByte(double value) {
    return static_cast<uint8_t>(roundEvenInt(value));
}

struct DirectPlane {
    const uint8_t* data;
    int row;
    int pixel;
    int remaining;
};

inline bool resolvePlane(JNIEnv* env, jobject buffer, int row, int pixel, int pos, int limit,
                         DirectPlane& out) {
    if (!buffer) {
        invalid(env, "Missing YUV plane");
        return false;
    }
    auto* base = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buffer));
    const jlong capacity = env->GetDirectBufferCapacity(buffer);
    if (!base || row <= 0 || pixel <= 0 || pos < 0 || limit < pos || capacity < limit) {
        invalid(env, "Invalid direct YUV plane buffer");
        return false;
    }
    out = {base + pos, row, pixel, limit - pos};
    return true;
}

inline bool resolveBoundedPlane(JNIEnv* env, jobject buffer, int row, int pixel, int limit,
                                int lastX, int lastY, DirectPlane& out, int pos = 0) {
    if (!resolvePlane(env, buffer, row, pixel, pos, limit, out)) return false;
    const int64_t last = int64_t(lastY) * row + int64_t(lastX) * pixel;
    if (last >= out.remaining) {
        invalid(env, "YUV plane does not contain the complete crop within its limit");
        return false;
    }
    return true;
}

inline void yuvToRgb(int yVal, int uVal, int vVal, const jint* tables,
                     int& r, int& g, int& b) {
    const int l = tables[yVal];
    r = clamp255((l + tables[256 + vVal] + 32768) >> 16);
    g = clamp255((l + tables[512 + uVal] + tables[768 + vVal] + 32768) >> 16);
    b = clamp255((l + tables[1024 + uVal] + 32768) >> 16);
}

template <typename T, size_t Cap>
struct ScopedScratch {
    std::vector<T> overflow;
    T* ptr = nullptr;

    ScopedScratch(std::vector<T>& retained, size_t count) {
        if (count <= Cap) {
            if (retained.size() < count) retained.resize(count);
            ptr = retained.data();
        } else {
            overflow.resize(count);
            ptr = overflow.data();
        }
    }

    T* data() const { return ptr; }
};

} // namespace volleycut_yuv

#endif // VOLLEYCUT_YUV_COMMON_H_
