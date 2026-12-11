#include "SideSwitchBridge.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

// Disable FMA contraction so ARM64 matches Swift/Android IEEE-754 reductions bit-for-bit.
#pragma STDC FP_CONTRACT OFF

namespace {
constexpr int W = 256;
constexpr int H = 144;
constexpr int N = W * H;
constexpr int CALIB_H = 60; // rounded(144.0f * 0.42f)
constexpr int CALIB_N = W * CALIB_H;
constexpr int SIDE_FRAMES = 7;
constexpr int PALETTE_BINS = 52;

inline int roundedFloat(float value) {
    return static_cast<int>(std::floor(static_cast<double>(value) + 0.5));
}

struct SwitchTables {
    std::array<double, CALIB_N> hanning{};
    std::array<float, N> remapX{};
    std::array<double, 256> div255{};
    std::array<double, 256> broadDiffTerm{};
    std::array<double, 256> broadMotionTerm{};
    std::array<uint8_t, 256> floorDiff255{};
    std::array<int, 256> hueBin{};

    int broadLeft = 0;
    int broadRight = 0;
    int broadNearTop = 0;
    int broadNearBottom = 0;
    int broadFarTop = 0;
    int broadFarBottom = 0;
    int tightNearTop = 0;
    int tightNearBottom = 0;
    int tightFarTop = 0;
    int tightFarBottom = 0;
    int globalTop = 0;
    int globalBottom = 0;

    SwitchTables() {
        for (int y = 0; y < CALIB_H; ++y) {
            const double vertical = 0.5 * (1.0 - std::cos(2.0 * CV_PI * y / (CALIB_H - 1)));
            for (int x = 0; x < W; ++x) {
                const double horizontal = 0.5 * (1.0 - std::cos(2.0 * CV_PI * x / (W - 1)));
                hanning[y * W + x] = std::sqrt(vertical * horizontal);
            }
        }
        for (int y = 0; y < H; ++y) {
            const int row = y * W;
            for (int x = 0; x < W; ++x) remapX[row + x] = static_cast<float>(x);
        }
        for (int i = 0; i < 256; ++i) {
            const double ratio = static_cast<double>(i) / 255.0;
            div255[i] = ratio;
            broadDiffTerm[i] = std::max(ratio - 2.0 / 255.0, 0.0);
            broadMotionTerm[i] = 0.2 * std::max(ratio - 5.0 / 255.0, 0.0);
            const int floored = static_cast<int>(std::floor(ratio * 255.0));
            floorDiff255[i] = static_cast<uint8_t>(std::clamp(floored, 0, 255));
            hueBin[i] = std::min(11, i / 15) * 4;
        }
        broadLeft = roundedFloat(static_cast<float>(W) * 0.06f);
        broadRight = roundedFloat(static_cast<float>(W) * 0.94f);
        broadNearTop = roundedFloat(static_cast<float>(H) * 0.44f);
        broadNearBottom = roundedFloat(static_cast<float>(H) * 0.98f);
        broadFarTop = roundedFloat(static_cast<float>(H) * 0.15f);
        broadFarBottom = roundedFloat(static_cast<float>(H) * 0.6f);
        tightNearTop = roundedFloat(static_cast<float>(H) * 0.56f);
        tightNearBottom = roundedFloat(static_cast<float>(H) * 0.91f);
        tightFarTop = roundedFloat(static_cast<float>(H) * 0.27f);
        tightFarBottom = roundedFloat(static_cast<float>(H) * 0.53f);
        globalTop = roundedFloat(static_cast<float>(H) * 0.08f);
        globalBottom = roundedFloat(static_cast<float>(H) * 0.98f);
    }
};

const SwitchTables &tables() {
    static const SwitchTables instance;
    return instance;
}

void hanningWindowInto(const cv::Mat &blurSource, cv::Mat &targetFloat) {
    const auto &win = tables().hanning;
    const uint8_t *src = blurSource.ptr<uint8_t>();
    float *dst = targetFloat.ptr<float>();
    for (int i = 0; i < CALIB_N; ++i) {
        dst[i] = static_cast<float>(src[i] * win[i]);
    }
}

void buildRemapY(double clampedNetY, cv::Mat &mapY) {
    float *dst = mapY.ptr<float>();
    for (int y = 0; y < H; ++y) {
        const double outputY = static_cast<double>(y) / static_cast<double>(H - 1);
        const double sourceY = outputY <= 0.5
            ? outputY * clampedNetY / 0.5
            : clampedNetY + (outputY - 0.5) * (1.0 - clampedNetY) / 0.5;
        const float mapped = static_cast<float>(sourceY * static_cast<double>(H - 1));
        std::fill_n(dst + y * W, W, mapped);
    }
}

double quantileSideSwitchInPlace(double *values, int count, double p) {
    if (count <= 0) return 0.0;
    if (count == 1) return values[0];
    const double clamped = std::min(std::max(p, 0.0), 1.0);
    const double position = static_cast<double>(count - 1) * clamped;
    const int lower = static_cast<int>(std::floor(position));
    const int upper = static_cast<int>(std::ceil(position));
    std::nth_element(values, values + lower, values + count);
    const double lowerVal = values[lower];
    if (lower == upper) return lowerVal;
    const double upperVal = *std::min_element(values + lower + 1, values + count);
    return lowerVal * (static_cast<double>(upper) - position)
        + upperVal * (position - static_cast<double>(lower));
}

double histogramQuantile(const int histogram[256], int count, double p) {
    if (count <= 0) return 0.0;
    const double clamped = std::min(std::max(p, 0.0), 1.0);
    const double position = static_cast<double>(count - 1) * clamped;
    const int lower = static_cast<int>(std::floor(position));
    const int upper = static_cast<int>(std::ceil(position));
    int cumulative = 0;
    int lowerVal = -1;
    int upperVal = 0;
    for (int value = 0; value < 256; ++value) {
        cumulative += histogram[value];
        if (lowerVal == -1 && cumulative > lower) lowerVal = value;
        if (cumulative > upper) {
            upperVal = value;
            break;
        }
    }
    if (lower == upper) return static_cast<double>(lowerVal);
    return static_cast<double>(lowerVal) * (static_cast<double>(upper) - position)
        + static_cast<double>(upperVal) * (position - static_cast<double>(lower));
}

double hellinger(const double *a, const double *b) {
    double total = 0.0;
    for (int i = 0; i < PALETTE_BINS; ++i) {
        const double diff = std::sqrt(std::max(a[i], 0.0)) - std::sqrt(std::max(b[i], 0.0));
        total += diff * diff;
    }
    return std::sqrt(total) / std::sqrt(2.0);
}

double cosineDiff(const double *aNear, const double *aFar, const double *bNear, const double *bFar) {
    double dot = 0.0;
    double an = 0.0;
    double bn = 0.0;
    for (int i = 0; i < PALETTE_BINS; ++i) {
        const double a = aNear[i] - aFar[i];
        const double b = bNear[i] - bFar[i];
        dot += a * b;
        an += a * a;
        bn += b * b;
    }
    const double denominator = std::sqrt(an * bn);
    return denominator > 1e-12 ? dot / denominator : 0.0;
}

void finalizeBroadPalette(double bins[PALETTE_BINS], double total, const uint8_t *hsv,
                          int left, int top, int right, int bottom) {
    if (total < 1e-8) {
        std::fill_n(bins, PALETTE_BINS, 0.0);
        const int count = (bottom - top) * (right - left);
        if (count <= 0) {
            std::fill_n(bins, PALETTE_BINS, 1.0 / static_cast<double>(PALETTE_BINS));
            return;
        }
        const auto &hueBin = tables().hueBin;
        for (int y = top; y < bottom; ++y) {
            const int rowBase = y * W;
            for (int x = left; x < right; ++x) {
                const int offset = (rowBase + x) * 3;
                bins[hueBin[hsv[offset]] + (hsv[offset + 1] >> 6)] += 1.0;
                bins[48 + (hsv[offset + 2] >> 6)] += 1.0;
            }
        }
        const double uniformTotal = static_cast<double>(count) * 2.0;
        for (int i = 0; i < PALETTE_BINS; ++i) bins[i] /= uniformTotal;
        return;
    }
    for (int i = 0; i < PALETTE_BINS; ++i) bins[i] /= total;
}

void normalizedAverage7(const double palettes[SIDE_FRAMES][PALETTE_BINS], double out[PALETTE_BINS]) {
    std::fill_n(out, PALETTE_BINS, 0.0);
    for (int f = 0; f < SIDE_FRAMES; ++f) {
        for (int i = 0; i < PALETTE_BINS; ++i) out[i] += palettes[f][i];
    }
    const double denom = std::max(static_cast<double>(SIDE_FRAMES), 1e-12);
    double total = 0.0;
    for (int i = 0; i < PALETTE_BINS; ++i) {
        out[i] /= denom;
        total += out[i];
    }
    const double norm = std::max(total, 1e-12);
    for (int i = 0; i < PALETTE_BINS; ++i) out[i] /= norm;
}

struct Box {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    int area = 0;
};

struct ScoredBox {
    Box box;
    double score = 0.0;
    int order = 0;
};

struct WeightedPalette {
    std::array<double, PALETTE_BINS> palette{};
    double weight = 0.0;
};

double boxIoU(const Box &a, const Box &b) {
    const int w = std::max(0, std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x));
    const int h = std::max(0, std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y));
    const int intersection = w * h;
    const int uni = a.width * a.height + b.width * b.height - intersection;
    return uni == 0 ? 0.0 : static_cast<double>(intersection) / static_cast<double>(uni);
}

void closeMaskInto(const uint8_t *mask, uint8_t *dilated, uint8_t *eroded) {
    // Dilate with 4-connected plus structuring element.
    dilated[0] = static_cast<uint8_t>(mask[0] | mask[1] | mask[W]);
    for (int x = 1; x < W - 1; ++x) {
        dilated[x] = static_cast<uint8_t>(mask[x] | mask[x - 1] | mask[x + 1] | mask[x + W]);
    }
    dilated[W - 1] = static_cast<uint8_t>(mask[W - 1] | mask[W - 2] | mask[2 * W - 1]);

    for (int y = 1; y < H - 1; ++y) {
        const int row = y * W;
        dilated[row] = static_cast<uint8_t>(mask[row] | mask[row + 1] | mask[row - W] | mask[row + W]);
        for (int x = 1; x < W - 1; ++x) {
            const int p = row + x;
            dilated[p] = static_cast<uint8_t>(mask[p] | mask[p - 1] | mask[p + 1] | mask[p - W] | mask[p + W]);
        }
        const int last = row + W - 1;
        dilated[last] = static_cast<uint8_t>(mask[last] | mask[last - 1] | mask[last - W] | mask[last + W]);
    }

    const int bottomRow = (H - 1) * W;
    dilated[bottomRow] = static_cast<uint8_t>(mask[bottomRow] | mask[bottomRow + 1] | mask[bottomRow - W]);
    for (int x = 1; x < W - 1; ++x) {
        const int p = bottomRow + x;
        dilated[p] = static_cast<uint8_t>(mask[p] | mask[p - 1] | mask[p + 1] | mask[p - W]);
    }
    const int bottomLast = bottomRow + W - 1;
    dilated[bottomLast] = static_cast<uint8_t>(mask[bottomLast] | mask[bottomLast - 1] | mask[bottomLast - W]);

    // Erode with 4-connected plus structuring element; out-of-bounds neighbors count as 0.
    std::fill_n(eroded, W, static_cast<uint8_t>(0));
    std::fill_n(eroded + bottomRow, W, static_cast<uint8_t>(0));
    for (int y = 1; y < H - 1; ++y) {
        const int row = y * W;
        eroded[row] = 0;
        for (int x = 1; x < W - 1; ++x) {
            const int p = row + x;
            eroded[p] = static_cast<uint8_t>(dilated[p] & dilated[p - 1] & dilated[p + 1]
                                             & dilated[p - W] & dilated[p + W]);
        }
        eroded[row + W - 1] = 0;
    }
}

struct SideSummary {
    double broadNear[PALETTE_BINS] = {};
    double broadFar[PALETTE_BINS] = {};
    double tightNear[PALETTE_BINS] = {};
    double tightFar[PALETTE_BINS] = {};
    double broadGlobal[PALETTE_BINS] = {};
    double maximumShift = 0.0;
    double minimumResponse = 0.0;

    double playerNear[PALETTE_BINS] = {};
    double playerFar[PALETTE_BINS] = {};
    double playerGlobal[PALETTE_BINS] = {};
    double playerInstability = 0.0;
    double coverage = 0.0;
    double count = 0.0;
    double nearSupport = 0.0;
    double farSupport = 0.0;
};

struct VCSideSwitchWorkspace {
    // Reusable OpenCV Mats
    cv::Mat grayMat;
    cv::Mat grayRoi;
    cv::Mat geomBlur;
    cv::Mat geomEdges;
    cv::Mat mapX;
    cv::Mat mapY;
    uint64_t cachedNetBits = 0;
    bool hasCachedNet = false;

    std::array<cv::Mat, SIDE_FRAMES> normalized;
    std::array<cv::Mat, SIDE_FRAMES> frameGrays;
    std::array<cv::Mat, SIDE_FRAMES> frameHsvs;
    cv::Mat blurMat;
    cv::Mat refWindowed;
    cv::Mat windowed;
    cv::Mat alignedMat;
    cv::Mat transformMat;

    // Reusable scratch buffers
    std::vector<cv::Vec4i> houghLines;
    std::array<int, N> median{};
    std::array<int, N> motionDiff{};
    std::array<double, N> difference{};
    std::array<uint8_t, N> numeric{};
    std::array<int, 256> histogram{};
    std::array<uint8_t, N> mask{};
    std::array<uint8_t, N> dilated{};
    std::array<uint8_t, N> eroded{};
    std::array<uint8_t, N> seen{};
    std::array<uint8_t, N> covered{};
    std::array<int, N> queue{};

    std::vector<Box> rawBoxes;
    std::vector<ScoredBox> candidateBoxes;
    std::vector<Box> selectedBoxes;
    std::vector<WeightedPalette> nearWeighted;
    std::vector<WeightedPalette> farWeighted;
    std::vector<WeightedPalette> globalWeighted;
    std::vector<double> instabilityScratch;

    VCSideSwitchWorkspace()
        : grayMat(H, W, CV_8UC1),
          grayRoi(grayMat(cv::Rect(0, 0, W, CALIB_H))),
          geomBlur(H, W, CV_8UC1),
          geomEdges(H, W, CV_8UC1),
          mapX(H, W, CV_32F, const_cast<float *>(tables().remapX.data())),
          mapY(H, W, CV_32F),
          blurMat(CALIB_H, W, CV_8UC1),
          refWindowed(CALIB_H, W, CV_32F),
          windowed(CALIB_H, W, CV_32F),
          alignedMat(H, W, CV_8UC3),
          transformMat(2, 3, CV_64F) {
        for (int i = 0; i < SIDE_FRAMES; ++i) {
            normalized[i].create(H, W, CV_8UC3);
            frameGrays[i].create(H, W, CV_8UC1);
            frameHsvs[i].create(H, W, CV_8UC3);
        }
        transformMat.at<double>(0, 0) = 1.0;
        transformMat.at<double>(0, 1) = 0.0;
        transformMat.at<double>(0, 2) = 0.0;
        transformMat.at<double>(1, 0) = 0.0;
        transformMat.at<double>(1, 1) = 1.0;
        transformMat.at<double>(1, 2) = 0.0;
        houghLines.reserve(128);
        rawBoxes.reserve(64);
        candidateBoxes.reserve(64);
        selectedBoxes.reserve(6);
        nearWeighted.reserve(42);
        farWeighted.reserve(42);
        globalWeighted.reserve(42);
        instabilityScratch.reserve(42);
    }

    int netLine(const uint8_t *bgr, double *result2) {
        cv::Mat source(H, W, CV_8UC3, const_cast<uint8_t *>(bgr));
        cv::cvtColor(source, grayMat, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(grayMat, geomBlur, cv::Size(5, 5), 0);
        cv::Canny(geomBlur, geomEdges, 45, 110);
        houghLines.clear();
        cv::HoughLinesP(geomEdges, houghLines, 1, CV_PI / 180.0,
                        std::max(24, W / 10), W * 0.32, W * 0.12);
        bool found = false;
        for (const auto &line : houghLines) {
            const int dx = line[2] - line[0];
            const int dy = line[3] - line[1];
            const double coverage = static_cast<double>(std::abs(dx)) / static_cast<double>(W);
            const double position = static_cast<double>(line[1] + line[3]) / static_cast<double>(2 * H);
            const double slope = static_cast<double>(std::abs(dy)) / static_cast<double>(std::max(std::abs(dx), 1));
            if (position < 0.25 || position > 0.68 || slope > 0.08 || coverage < 0.3) continue;
            const double score = std::min(1.0, coverage * (1.0 + 0.35 * position) + 0.1 * std::hypot(dx, dy) / static_cast<double>(W));
            if (!found || score > result2[1]) {
                result2[0] = position;
                result2[1] = score;
                found = true;
            }
        }
        return found ? 1 : 0;
    }

    void ensureRemapY(double netYRatio) {
        const double clamped = std::clamp(netYRatio, 0.2, 0.8);
        uint64_t bits = 0;
        std::memcpy(&bits, &clamped, sizeof(bits));
        if (!hasCachedNet || bits != cachedNetBits) {
            buildRemapY(clamped, mapY);
            cachedNetBits = bits;
            hasCachedNet = true;
        }
    }

    void prepareSide(const uint8_t * const *frames7, double netYRatio,
                     double &maximumShift, double &minimumResponse) {
        ensureRemapY(netYRatio);
        for (int i = 0; i < SIDE_FRAMES; ++i) {
            cv::Mat input(H, W, CV_8UC3, const_cast<uint8_t *>(frames7[i]));
            cv::remap(input, normalized[i], mapX, mapY, cv::INTER_LINEAR,
                      cv::BORDER_REPLICATE, cv::Scalar::all(0));
        }
        constexpr int refIndex = 3;
        cv::cvtColor(normalized[refIndex], grayMat, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(grayRoi, blurMat, cv::Size(7, 7), 0);
        hanningWindowInto(blurMat, refWindowed);

        maximumShift = 0.0;
        minimumResponse = std::numeric_limits<double>::infinity();
        for (int i = 0; i < SIDE_FRAMES; ++i) {
            const cv::Mat *alignedPtr = &normalized[i];
            try {
                if (i == refIndex) {
                    refWindowed.copyTo(windowed);
                } else {
                    cv::cvtColor(normalized[i], grayMat, cv::COLOR_BGR2GRAY);
                    cv::GaussianBlur(grayRoi, blurMat, cv::Size(7, 7), 0);
                    hanningWindowInto(blurMat, windowed);
                }
                double response = 0.0;
                const cv::Point2d shift = cv::phaseCorrelate(refWindowed, windowed, cv::noArray(), &response);
                const double magnitude = std::hypot(shift.x / static_cast<double>(W),
                                                    shift.y / static_cast<double>(H));
                if (!std::isfinite(response)) response = 0.0;
                minimumResponse = std::min(minimumResponse, response);
                if (std::isfinite(magnitude) && response >= 0.02 && magnitude <= 0.12) {
                    transformMat.at<double>(0, 2) = -shift.x;
                    transformMat.at<double>(1, 2) = -shift.y;
                    cv::warpAffine(normalized[i], alignedMat, transformMat, cv::Size(W, H),
                                   cv::INTER_LINEAR, cv::BORDER_REFLECT, cv::Scalar::all(0));
                    alignedPtr = &alignedMat;
                    maximumShift = std::max(maximumShift, magnitude);
                }
            } catch (const cv::Exception &) {
                minimumResponse = std::min(minimumResponse, 0.0);
            }
            cv::cvtColor(*alignedPtr, frameGrays[i], cv::COLOR_BGR2GRAY);
            cv::cvtColor(*alignedPtr, frameHsvs[i], cv::COLOR_BGR2HSV);
        }
        if (!std::isfinite(minimumResponse)) minimumResponse = 0.0;

        // 7-element median and max-minus-min via optimal 16-comparator sorting network.
        const uint8_t *g0 = frameGrays[0].ptr<uint8_t>();
        const uint8_t *g1 = frameGrays[1].ptr<uint8_t>();
        const uint8_t *g2 = frameGrays[2].ptr<uint8_t>();
        const uint8_t *g3 = frameGrays[3].ptr<uint8_t>();
        const uint8_t *g4 = frameGrays[4].ptr<uint8_t>();
        const uint8_t *g5 = frameGrays[5].ptr<uint8_t>();
        const uint8_t *g6 = frameGrays[6].ptr<uint8_t>();
        auto cmpSwap = [](int &a, int &b) {
            if (a > b) { const int tmp = a; a = b; b = tmp; }
        };
        for (int p = 0; p < N; ++p) {
            int v0 = g0[p], v1 = g1[p], v2 = g2[p], v3 = g3[p], v4 = g4[p], v5 = g5[p], v6 = g6[p];
            cmpSwap(v1, v2); cmpSwap(v3, v4); cmpSwap(v5, v6);
            cmpSwap(v0, v2); cmpSwap(v3, v5); cmpSwap(v4, v6);
            cmpSwap(v0, v1); cmpSwap(v4, v5); cmpSwap(v2, v6);
            cmpSwap(v0, v4); cmpSwap(v1, v5);
            cmpSwap(v0, v3); cmpSwap(v2, v5);
            cmpSwap(v1, v3); cmpSwap(v2, v4);
            cmpSwap(v2, v3);
            median[p] = v3;
            motionDiff[p] = v6 - v0;
        }
    }

    void summarizeBroad(SideSummary &summary) {
        const auto &t = tables();
        double bnPalettes[SIDE_FRAMES][PALETTE_BINS];
        double bfPalettes[SIDE_FRAMES][PALETTE_BINS];
        double tnPalettes[SIDE_FRAMES][PALETTE_BINS];
        double tfPalettes[SIDE_FRAMES][PALETTE_BINS];
        double glPalettes[SIDE_FRAMES][PALETTE_BINS];

        for (int f = 0; f < SIDE_FRAMES; ++f) {
            const uint8_t *gray = frameGrays[f].ptr<uint8_t>();
            const uint8_t *hsv = frameHsvs[f].ptr<uint8_t>();
            double *bnBins = bnPalettes[f];
            double *bfBins = bfPalettes[f];
            double *tnBins = tnPalettes[f];
            double *tfBins = tfPalettes[f];
            double *glBins = glPalettes[f];
            std::fill_n(bnBins, PALETTE_BINS, 0.0);
            std::fill_n(bfBins, PALETTE_BINS, 0.0);
            std::fill_n(tnBins, PALETTE_BINS, 0.0);
            std::fill_n(tfBins, PALETTE_BINS, 0.0);
            std::fill_n(glBins, PALETTE_BINS, 0.0);
            double bnTotal = 0.0, bfTotal = 0.0, tnTotal = 0.0, tfTotal = 0.0, glTotal = 0.0;

            for (int y = t.globalTop; y < t.globalBottom; ++y) {
                const bool inBN = (y >= t.broadNearTop && y < t.broadNearBottom);
                const bool inBF = (y >= t.broadFarTop && y < t.broadFarBottom);
                const bool inTN = (y >= t.tightNearTop && y < t.tightNearBottom);
                const bool inTF = (y >= t.tightFarTop && y < t.tightFarBottom);
                const int rowBase = y * W;
                for (int x = t.broadLeft; x < t.broadRight; ++x) {
                    const int pixel = rowBase + x;
                    const int diff = std::abs(static_cast<int>(gray[pixel]) - median[pixel]);
                    const double weight = t.broadDiffTerm[diff] + t.broadMotionTerm[motionDiff[pixel]];
                    if (weight <= 0.0) continue;
                    const int offset = pixel * 3;
                    const int hueSat = t.hueBin[hsv[offset]] + (hsv[offset + 1] >> 6);
                    const int val = 48 + (hsv[offset + 2] >> 6);
                    const double twoW = weight * 2.0;
                    glBins[hueSat] += weight;
                    glBins[val] += weight;
                    glTotal += twoW;
                    if (inBN) { bnBins[hueSat] += weight; bnBins[val] += weight; bnTotal += twoW; }
                    if (inBF) { bfBins[hueSat] += weight; bfBins[val] += weight; bfTotal += twoW; }
                    if (inTN) { tnBins[hueSat] += weight; tnBins[val] += weight; tnTotal += twoW; }
                    if (inTF) { tfBins[hueSat] += weight; tfBins[val] += weight; tfTotal += twoW; }
                }
            }
            finalizeBroadPalette(bnBins, bnTotal, hsv, t.broadLeft, t.broadNearTop, t.broadRight, t.broadNearBottom);
            finalizeBroadPalette(bfBins, bfTotal, hsv, t.broadLeft, t.broadFarTop, t.broadRight, t.broadFarBottom);
            finalizeBroadPalette(tnBins, tnTotal, hsv, t.broadLeft, t.tightNearTop, t.broadRight, t.tightNearBottom);
            finalizeBroadPalette(tfBins, tfTotal, hsv, t.broadLeft, t.tightFarTop, t.broadRight, t.tightFarBottom);
            finalizeBroadPalette(glBins, glTotal, hsv, t.broadLeft, t.globalTop, t.broadRight, t.globalBottom);
        }

        normalizedAverage7(bnPalettes, summary.broadNear);
        normalizedAverage7(bfPalettes, summary.broadFar);
        normalizedAverage7(tnPalettes, summary.tightNear);
        normalizedAverage7(tfPalettes, summary.tightFar);
        normalizedAverage7(glPalettes, summary.broadGlobal);
    }

    void componentsIntoBoxes(const uint8_t *binaryMask) {
        std::fill_n(seen.data(), N, static_cast<uint8_t>(0));
        rawBoxes.clear();
        for (int origin = 0; origin < N; ++origin) {
            if (binaryMask[origin] == 0 || seen[origin] != 0) continue;
            int head = 0;
            int tail = 0;
            int minX = W, maxX = 0, minY = H, maxY = 0;
            queue[tail++] = origin;
            seen[origin] = 1;
            while (head < tail) {
                const int pixel = queue[head++];
                const int y = pixel / W;
                const int x = pixel - y * W;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
                const int ny0 = y > 0 ? y - 1 : 0;
                const int ny1 = y + 1 < H ? y + 1 : H - 1;
                const int nx0 = x > 0 ? x - 1 : 0;
                const int nx1 = x + 1 < W ? x + 1 : W - 1;
                for (int ny = ny0; ny <= ny1; ++ny) {
                    const int row = ny * W;
                    for (int nx = nx0; nx <= nx1; ++nx) {
                        if (nx == x && ny == y) continue;
                        const int next = row + nx;
                        if (binaryMask[next] != 0 && seen[next] == 0) {
                            seen[next] = 1;
                            queue[tail++] = next;
                        }
                    }
                }
            }
            rawBoxes.push_back(Box{minX, minY, maxX - minX + 1, maxY - minY + 1, tail});
        }
    }

    void proposalBoxes() {
        const int threshold = std::max(12, static_cast<int>(std::floor(histogramQuantile(histogram.data(), N, 0.94))));
        for (int i = 0; i < N; ++i) {
            mask[i] = (numeric[i] >= threshold) ? 1 : 0;
        }
        closeMaskInto(mask.data(), dilated.data(), eroded.data());
        componentsIntoBoxes(eroded.data());

        candidateBoxes.clear();
        for (const auto &box : rawBoxes) {
            const int bottom = box.y + box.height;
            const double aspect = static_cast<double>(box.height) / static_cast<double>(std::max(box.width, 1));
            if (box.area < 10
                || static_cast<double>(box.area) > static_cast<double>(N) * 0.035
                || box.width < 2
                || box.height < 4
                || static_cast<double>(box.width) > static_cast<double>(W) * 0.18
                || static_cast<double>(box.height) > static_cast<double>(H) * 0.48
                || aspect < 0.45
                || aspect > 5.5
                || static_cast<double>(bottom) < static_cast<double>(H) * 0.35
                || static_cast<double>(box.y) > static_cast<double>(H) * 0.95) {
                continue;
            }
            const int px = std::max(1, roundedFloat(static_cast<float>(box.width) * 0.18f));
            const int py = std::max(1, roundedFloat(static_cast<float>(box.height) * 0.1f));
            const int x = std::max(0, box.x - px);
            const int y = std::max(0, box.y - py);
            const int right = std::min(W, box.x + box.width + px);
            const int lower = std::min(H, bottom + py);
            const Box expanded{x, y, right - x, lower - y, box.area};
            const double factor = 0.5 + static_cast<double>(lower) / static_cast<double>(H);
            const double score = static_cast<double>(box.area) * (factor * factor) * std::min(aspect, 2.5);
            candidateBoxes.push_back(ScoredBox{expanded, score, static_cast<int>(candidateBoxes.size())});
        }
        std::sort(candidateBoxes.begin(), candidateBoxes.end(), [](const ScoredBox &a, const ScoredBox &b) {
            if (a.score == b.score) return a.order < b.order;
            return a.score > b.score;
        });
        selectedBoxes.clear();
        for (const auto &candidate : candidateBoxes) {
            bool disjoint = true;
            for (const auto &kept : selectedBoxes) {
                if (boxIoU(candidate.box, kept) >= 0.35) {
                    disjoint = false;
                    break;
                }
            }
            if (disjoint) {
                selectedBoxes.push_back(candidate.box);
                if (selectedBoxes.size() == 6) break;
            }
        }
    }

    double poolWeighted(const std::vector<WeightedPalette> &items, double out[PALETTE_BINS]) {
        if (items.empty()) {
            std::fill_n(out, PALETTE_BINS, 1.0 / static_cast<double>(PALETTE_BINS));
            return 0.0;
        }
        std::fill_n(out, PALETTE_BINS, 0.0);
        double weightTotal = 0.0;
        for (const auto &item : items) {
            weightTotal += item.weight;
            for (int i = 0; i < PALETTE_BINS; ++i) out[i] += item.palette[i] * item.weight;
        }
        const double denom = std::max(weightTotal, 1e-12);
        double total = 0.0;
        for (int i = 0; i < PALETTE_BINS; ++i) {
            out[i] /= denom;
            total += out[i];
        }
        const double norm = std::max(total, 1e-12);
        for (int i = 0; i < PALETTE_BINS; ++i) out[i] /= norm;

        instabilityScratch.clear();
        instabilityScratch.reserve(items.size());
        for (const auto &item : items) {
            instabilityScratch.push_back(hellinger(item.palette.data(), out));
        }
        return quantileSideSwitchInPlace(instabilityScratch.data(),
                                         static_cast<int>(instabilityScratch.size()), 0.5);
    }

    void summarizePlayers(SideSummary &summary) {
        const auto &t = tables();
        nearWeighted.clear();
        farWeighted.clear();
        globalWeighted.clear();
        double coverageSum = 0.0;
        double countSum = 0.0;
        double nearSupport = 0.0;
        double farSupport = 0.0;

        for (int f = 0; f < SIDE_FRAMES; ++f) {
            const uint8_t *gray = frameGrays[f].ptr<uint8_t>();
            const uint8_t *hsv = frameHsvs[f].ptr<uint8_t>();
            std::fill(histogram.begin(), histogram.end(), 0);
            for (int p = 0; p < N; ++p) {
                const int diff = std::abs(static_cast<int>(gray[p]) - median[p]);
                difference[p] = t.div255[diff];
                const uint8_t val = t.floorDiff255[diff];
                numeric[p] = val;
                ++histogram[val];
            }
            proposalBoxes();
            std::fill_n(covered.data(), N, static_cast<uint8_t>(0));
            int coveredPixels = 0;
            countSum += static_cast<double>(selectedBoxes.size());

            for (const auto &box : selectedBoxes) {
                std::array<double, PALETTE_BINS> bins{};
                double support = 0.0;
                double total = 0.0;
                const int yEnd = box.y + box.height;
                const int xEnd = box.x + box.width;
                for (int y = box.y; y < yEnd; ++y) {
                    const int rowBase = y * W;
                    for (int x = box.x; x < xEnd; ++x) {
                        const int p = rowBase + x;
                        if (covered[p] == 0) {
                            covered[p] = 1;
                            ++coveredPixels;
                        }
                        const int offset = p * 3;
                        const uint8_t satByte = hsv[offset + 1];
                        const double weight = difference[p]
                            + 0.15 * t.div255[motionDiff[p]]
                            + 0.01 * t.div255[satByte];
                        support += weight;
                        if (weight <= 0.0) continue;
                        bins[t.hueBin[hsv[offset]] + (satByte >> 6)] += weight;
                        bins[48 + (hsv[offset + 2] >> 6)] += weight;
                        total += weight * 2.0;
                    }
                }
                support = std::max(support, 1e-8);
                if (total < 1e-8) {
                    bins.fill(1.0 / static_cast<double>(PALETTE_BINS));
                } else {
                    for (int i = 0; i < PALETTE_BINS; ++i) bins[i] /= total;
                }
                const double footY = static_cast<double>(box.y + box.height) / static_cast<double>(H);
                const double nearProb = 1.0 / (1.0 + std::exp(-(footY - 0.63) / 0.06));
                const double farProb = 1.0 - nearProb;
                if (nearProb >= 0.08) {
                    const double itemW = support * nearProb;
                    nearWeighted.push_back(WeightedPalette{bins, itemW});
                    nearSupport += itemW;
                }
                if (farProb >= 0.08) {
                    const double itemW = support * farProb;
                    farWeighted.push_back(WeightedPalette{bins, itemW});
                    farSupport += itemW;
                }
                globalWeighted.push_back(WeightedPalette{bins, support});
            }
            coverageSum += static_cast<double>(coveredPixels) / static_cast<double>(N);
        }

        const double nearInstability = poolWeighted(nearWeighted, summary.playerNear);
        const double farInstability = poolWeighted(farWeighted, summary.playerFar);
        (void)poolWeighted(globalWeighted, summary.playerGlobal);
        const double totalSupport = std::max(nearSupport + farSupport, 1e-12);
        summary.playerInstability = (nearInstability + farInstability) / 2.0;
        summary.coverage = coverageSum / static_cast<double>(SIDE_FRAMES);
        summary.count = countSum / static_cast<double>(SIDE_FRAMES);
        summary.nearSupport = nearSupport / totalSupport;
        summary.farSupport = farSupport / totalSupport;
    }

    void extractSide(const uint8_t * const *frames7, double netYRatio, SideSummary &summary) {
        prepareSide(frames7, netYRatio, summary.maximumShift, summary.minimumResponse);
        summarizeBroad(summary);
        summarizePlayers(summary);
    }

    int extract(const uint8_t * const *before7, const uint8_t * const *after7,
                double netYRatio, double *out22) {
        if (!std::isfinite(netYRatio)) return -1;
        SideSummary before{};
        SideSummary after{};
        extractSide(before7, netYRatio, before);
        extractSide(after7, netYRatio, after);

        const double broadSame = (hellinger(before.broadNear, after.broadNear)
                                  + hellinger(before.broadFar, after.broadFar)) / 2.0;
        const double broadSwapped = (hellinger(before.broadNear, after.broadFar)
                                     + hellinger(before.broadFar, after.broadNear)) / 2.0;
        const double broadMargin = broadSame - broadSwapped;

        const double tightSame = (hellinger(before.tightNear, after.tightNear)
                                  + hellinger(before.tightFar, after.tightFar)) / 2.0;
        const double tightSwapped = (hellinger(before.tightNear, after.tightFar)
                                     + hellinger(before.tightFar, after.tightNear)) / 2.0;
        const double tightMargin = tightSame - tightSwapped;

        const double playerSame = (hellinger(before.playerNear, after.playerNear)
                                   + hellinger(before.playerFar, after.playerFar)) / 2.0;
        const double playerSwapped = (hellinger(before.playerNear, after.playerFar)
                                      + hellinger(before.playerFar, after.playerNear)) / 2.0;
        const double beforeSep = hellinger(before.playerNear, before.playerFar);
        const double afterSep = hellinger(after.playerNear, after.playerFar);

        out22[0] = broadSame;
        out22[1] = tightSame;
        out22[2] = (broadMargin + tightMargin) / 2.0;
        out22[3] = hellinger(before.broadGlobal, after.broadGlobal);
        out22[4] = std::max(before.maximumShift, after.maximumShift);
        out22[5] = std::min(before.minimumResponse, after.minimumResponse);
        out22[6] = playerSame;
        out22[7] = playerSwapped;
        out22[8] = playerSame - playerSwapped;
        out22[9] = -cosineDiff(before.playerNear, before.playerFar, after.playerNear, after.playerFar);
        out22[10] = std::min(beforeSep, afterSep);
        out22[11] = std::abs(beforeSep - afterSep);
        out22[12] = before.playerInstability;
        out22[13] = after.playerInstability;
        out22[14] = hellinger(before.playerGlobal, after.playerGlobal);
        out22[15] = std::min(before.coverage, after.coverage);
        out22[16] = std::abs(before.coverage - after.coverage);
        out22[17] = std::min(before.count, after.count);
        out22[18] = std::abs(before.count - after.count);
        out22[19] = std::min(before.nearSupport, after.nearSupport);
        out22[20] = std::min(before.farSupport, after.farSupport);
        out22[21] = std::abs(std::abs(before.nearSupport - before.farSupport)
                             - std::abs(after.nearSupport - after.farSupport));

        for (int i = 0; i < 22; ++i) {
            if (!std::isfinite(out22[i])) return -1;
        }
        return 0;
    }
};
} // namespace

int vc_switch_net_line(const uint8_t *bgr, double *result) {
    if (!bgr || !result) return -1;
    try {
        cv::Mat source(H, W, CV_8UC3, const_cast<uint8_t *>(bgr)), gray, blur, edges;
        cv::cvtColor(source, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);
        cv::Canny(blur, edges, 45, 110);
        std::vector<cv::Vec4i> lines;
        cv::HoughLinesP(edges, lines, 1, CV_PI / 180.0, std::max(24, W / 10), W * 0.32, W * 0.12);
        bool found = false;
        for (const auto &line : lines) {
            const int dx = line[2] - line[0], dy = line[3] - line[1];
            const double coverage = double(std::abs(dx)) / W, position = double(line[1] + line[3]) / (2 * H);
            const double slope = double(std::abs(dy)) / std::max(std::abs(dx), 1);
            if (position < 0.25 || position > 0.68 || slope > 0.08 || coverage < 0.3) continue;
            const double score = std::min(1.0, coverage * (1.0 + 0.35 * position) + 0.1 * std::hypot(dx, dy) / W);
            if (!found || score > result[1]) {
                result[0] = position;
                result[1] = score;
                found = true;
            }
        }
        return found ? 1 : 0;
    } catch (const cv::Exception &) { return -1; }
}

int vc_switch_prepare(const uint8_t *frames, double net, uint8_t *grays, uint8_t *hsvs, double *quality) {
    if (!frames || !grays || !hsvs || !quality || !std::isfinite(net)) return -1;
    try {
        net = std::clamp(net, 0.2, 0.8);
        cv::Mat mapX(H, W, CV_32F, const_cast<float *>(tables().remapX.data()));
        cv::Mat mapY(H, W, CV_32F);
        buildRemapY(net, mapY);

        std::array<cv::Mat, SIDE_FRAMES> normalized;
        for (int i = 0; i < SIDE_FRAMES; ++i) {
            cv::Mat input(H, W, CV_8UC3, const_cast<uint8_t *>(frames + i * N * 3));
            cv::remap(input, normalized[i], mapX, mapY, cv::INTER_LINEAR, cv::BORDER_REPLICATE, cv::Scalar::all(0));
        }
        cv::Mat grayBuf(H, W, CV_8UC1);
        cv::Mat grayRoi = grayBuf(cv::Rect(0, 0, W, CALIB_H));
        cv::Mat blurBuf(CALIB_H, W, CV_8UC1);
        cv::Mat reference(CALIB_H, W, CV_32F);
        cv::Mat window(CALIB_H, W, CV_32F);
        cv::Mat alignedBuf(H, W, CV_8UC3);
        cv::Mat transform = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, 0);

        cv::cvtColor(normalized[3], grayBuf, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(grayRoi, blurBuf, cv::Size(7, 7), 0);
        hanningWindowInto(blurBuf, reference);

        quality[0] = 0.0;
        quality[1] = std::numeric_limits<double>::infinity();
        for (int i = 0; i < SIDE_FRAMES; ++i) {
            const cv::Mat *alignedPtr = &normalized[i];
            try {
                if (i == 3) {
                    reference.copyTo(window);
                } else {
                    cv::cvtColor(normalized[i], grayBuf, cv::COLOR_BGR2GRAY);
                    cv::GaussianBlur(grayRoi, blurBuf, cv::Size(7, 7), 0);
                    hanningWindowInto(blurBuf, window);
                }
                double response = 0.0;
                const cv::Point2d shift = cv::phaseCorrelate(reference, window, cv::noArray(), &response);
                const double magnitude = std::hypot(shift.x / W, shift.y / H);
                if (!std::isfinite(response)) response = 0.0;
                quality[1] = std::min(quality[1], response);
                if (std::isfinite(magnitude) && response >= 0.02 && magnitude <= 0.12) {
                    transform.at<double>(0, 2) = -shift.x;
                    transform.at<double>(1, 2) = -shift.y;
                    cv::warpAffine(normalized[i], alignedBuf, transform, cv::Size(W, H),
                                   cv::INTER_LINEAR, cv::BORDER_REFLECT, cv::Scalar::all(0));
                    alignedPtr = &alignedBuf;
                    quality[0] = std::max(quality[0], magnitude);
                }
            } catch (const cv::Exception &) { quality[1] = std::min(quality[1], 0.0); }
            cv::Mat gray(H, W, CV_8UC1, grays + i * N);
            cv::Mat hsv(H, W, CV_8UC3, hsvs + i * N * 3);
            cv::cvtColor(*alignedPtr, gray, cv::COLOR_BGR2GRAY);
            cv::cvtColor(*alignedPtr, hsv, cv::COLOR_BGR2HSV);
        }
        if (!std::isfinite(quality[1])) quality[1] = 0.0;
        return 0;
    } catch (const cv::Exception &) { return -1; }
}

void *vc_switch_workspace_create(void) {
    try {
        return new (std::nothrow) VCSideSwitchWorkspace();
    } catch (const cv::Exception &) { return nullptr; }
}

void vc_switch_workspace_destroy(void *ws) {
    delete static_cast<VCSideSwitchWorkspace *>(ws);
}

int vc_switch_net_line_ws(void *ws, const uint8_t *bgr, double *result2) {
    if (!ws || !bgr || !result2) return -1;
    try {
        return static_cast<VCSideSwitchWorkspace *>(ws)->netLine(bgr, result2);
    } catch (const cv::Exception &) { return -1; }
}

int vc_switch_extract_ws(void *ws, const uint8_t * const *before7, const uint8_t * const *after7,
                         double netYRatio, double *out22) {
    if (!ws || !before7 || !after7 || !out22) return -1;
    for (int i = 0; i < SIDE_FRAMES; ++i) {
        if (!before7[i] || !after7[i]) return -1;
    }
    try {
        return static_cast<VCSideSwitchWorkspace *>(ws)->extract(before7, after7, netYRatio, out22);
    } catch (const cv::Exception &) { return -1; }
}
