#include "VideoPreprocessingBridge.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

int vc_player_patch(const uint8_t *image, int left, int top, int right, int bottom, uint8_t *out) {
    if (!image || !out || left < 0 || right > 224 || top < 0 || bottom > 96 ||
        left >= right || top >= bottom) return -1;
    try {
        cv::Mat source(96, 224, CV_8UC3, const_cast<uint8_t *>(image));
        cv::Mat patch, small(32, 16, CV_8UC3, out);
        cv::resize(source(cv::Rect(left, top, right-left, bottom-top)), patch, {40, 80}, 0, 0, cv::INTER_LINEAR);
        cv::resize(patch, small, small.size(), 0, 0, cv::INTER_AREA);
        return 0;
    } catch (...) { return -1; }
}

int vc_ball_crop(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                 int left, int top, int w, int h, int matrix, int full, uint8_t *out) {
    if (!y || !uv || !out || left < 0 || top < 0 || w < 2 || h < 2 || w * 9LL != h * 16LL ||
        left + w > ys || left + w > uvs || matrix < 0 || matrix > 2) return -1;
    try {
        cv::Mat luma(h, w, CV_8UC1, const_cast<uint8_t *>(y) + top * ys + left, ys);
        cv::Mat chroma(h/2, w/2, CV_8UC2, const_cast<uint8_t *>(uv) + top/2 * uvs + left/2 * 2, uvs);
        cv::Mat scaledY, scaledUV;
        cv::resize(luma, scaledY, {512, 288}, 0, 0, cv::INTER_LINEAR);
        cv::resize(chroma, scaledUV, {512, 288}, 0, 0, cv::INTER_LINEAR);
        vc_ball_bgr(scaledY.data, scaledUV.data, matrix, full, out);
        return 0;
    } catch (...) { return -1; }
}
