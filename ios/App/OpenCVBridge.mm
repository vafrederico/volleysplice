#include "OpenCVBridge.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

// Disable FMA contraction so ARM64 matches x86_64/Swift IEEE-754 feature reductions.
#pragma STDC FP_CONTRACT OFF

namespace {
struct VCVisualWorkspace {
    int width = 0;
    int height = 0;
    bool hasPrev = false;
    cv::Mat gray;
    cv::Mat prevGray;
    cv::Mat edges;
    cv::Mat laplacian;
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat flow;
    cv::Mat first32f;
    cv::Mat second32f;
    std::vector<float> scratchX;
    std::vector<float> scratchY;
    std::vector<float> scratchMag;
    std::vector<double> xWeights;
    std::vector<double> yWeights;
    int rowBounds[4] = {};
    int colBounds[4] = {};
    int cellCount[9] = {};
    double diagonal = 0.0;

    void configure(int w, int h) {
        if (width == w && height == h
            && !gray.empty() && gray.isContinuous()
            && !prevGray.empty() && prevGray.isContinuous()
            && !edges.empty() && edges.isContinuous()
            && !laplacian.empty() && laplacian.isContinuous()
            && !gx.empty() && gx.isContinuous()
            && !gy.empty() && gy.isContinuous()
            && !flow.empty() && flow.isContinuous()) {
            return;
        }
        width = w;
        height = h;
        hasPrev = false;
        gray.create(h, w, CV_8UC1);
        prevGray.create(h, w, CV_8UC1);
        edges.create(h, w, CV_8UC1);
        laplacian.create(h, w, CV_32FC1);
        gx.create(h, w, CV_32FC1);
        gy.create(h, w, CV_32FC1);
        flow.create(h, w, CV_32FC2);
        first32f.create(h, w, CV_32FC1);
        second32f.create(h, w, CV_32FC1);
        const size_t n = size_t(w) * size_t(h);
        scratchX.resize(n);
        scratchY.resize(n);
        scratchMag.resize(n);
        xWeights.resize(size_t(w));
        yWeights.resize(size_t(h));
        for (int i = 0; i <= 3; ++i) {
            rowBounds[i] = int(std::roundf(float(i * h) / 3.0f));
            colBounds[i] = int(std::roundf(float(i * w) / 3.0f));
        }
        for (int gr = 0; gr < 3; ++gr) {
            const int rows = std::max(0, rowBounds[gr + 1] - rowBounds[gr]);
            for (int gc = 0; gc < 3; ++gc) {
                const int cols = std::max(0, colBounds[gc + 1] - colBounds[gc]);
                cellCount[gr * 3 + gc] = rows * cols;
            }
        }
        diagonal = std::hypot(double(w), double(h));
    }
};

// OpenCV 4.12.0 RGB2HSV_b exact 12-bit fixed-point saturation reciprocal table (hsv_shift = 12).
const int *opencvHsvSdivTable() {
    static int table[256] = {};
    static const bool initialized = []() {
        table[0] = 0;
        for (int i = 1; i < 256; ++i) {
            table[i] = int(std::nearbyint(double(255 << 12) / double(i)));
        }
        return true;
    }();
    (void)initialized;
    return table;
}

float quantileInPlace(float *data, int n, double percentile) {
    if (n <= 0) return 0.0f;
    const double p = std::max(0.0, std::min(1.0, percentile));
    const double position = double(n - 1) * p;
    const int lower = int(std::floor(position));
    const int upper = int(std::ceil(position));
    const double weight = position - double(lower);
    std::nth_element(data, data + lower, data + n);
    const float lo = data[lower];
    if (upper == lower) return lo;
    const float hi = *std::min_element(data + lower + 1, data + n);
    return float(double(lo) * (1.0 - weight) + double(hi) * weight);
}

float quantileFromHist256(const int hist[256], int n, double percentile) {
    if (n <= 0) return 0.0f;
    const double p = std::max(0.0, std::min(1.0, percentile));
    const double position = double(n - 1) * p;
    const int lower = int(std::floor(position));
    const int upper = int(std::ceil(position));
    const double weight = position - double(lower);
    int cum = 0, loVal = 0, hiVal = 0;
    bool haveLo = false;
    for (int v = 0; v < 256; ++v) {
        cum += hist[v];
        if (!haveLo && cum > lower) {
            loVal = v;
            haveLo = true;
        }
        if (cum > upper) {
            hiVal = v;
            break;
        }
    }
    return float(double(loVal) * (1.0 - weight) + double(hiVal) * weight);
}

int extractCore(VCVisualWorkspace *ws, const uint8_t *prevGrayPtr, const uint8_t *rgba,
                int width, int height, float *outFeatures73) {
    const int n = width * height;
    const double dn = double(n);
    const double diagonal = ws->diagonal;

    cv::Mat input(height, width, CV_8UC4, const_cast<uint8_t *>(rgba));
    cv::cvtColor(input, ws->gray, cv::COLOR_RGBA2GRAY);
    cv::Canny(ws->gray, ws->edges, 60, 140);
    cv::Laplacian(ws->gray, ws->laplacian, CV_32F);
    cv::Sobel(ws->gray, ws->gx, CV_32F, 1, 0, 3);
    cv::Sobel(ws->gray, ws->gy, CV_32F, 0, 1, 3);

    double shift[3] = {0.0, 0.0, 0.0};
    if (prevGrayPtr != nullptr) {
        cv::Mat prevMat(height, width, CV_8UC1, const_cast<uint8_t *>(prevGrayPtr));
        prevMat.convertTo(ws->first32f, CV_32F);
        ws->gray.convertTo(ws->second32f, CV_32F);
        try {
            cv::Point2d point = cv::phaseCorrelate(ws->first32f, ws->second32f, cv::noArray(), &shift[2]);
            shift[0] = point.x;
            shift[1] = point.y;
        } catch (const cv::Exception &) {
            shift[0] = shift[1] = shift[2] = 0.0;
        }
        cv::calcOpticalFlowFarneback(prevMat, ws->gray, ws->flow, 0.5, 2, 13, 2, 5, 1.1, 0);
    }

    const uint8_t *grayPtr = ws->gray.ptr<uint8_t>();
    const uint8_t *edgesPtr = ws->edges.ptr<uint8_t>();
    const float *lapPtr = ws->laplacian.ptr<float>();
    const float *gxPtr = ws->gx.ptr<float>();
    const float *gyPtr = ws->gy.ptr<float>();
    const int *sdivTable = opencvHsvSdivTable();

    int grayHist[256] = {}, satHist[256] = {}, diffHist[256] = {};
    int64_t lumaCellSum[9] = {}, lumaCellSumSq[9] = {}, diffCellSum[9] = {};
    int edgeCount = 0, lowTexture = 0;
    double lapSum = 0.0;

    for (int gr = 0; gr < 3; ++gr) {
        const int y0 = ws->rowBounds[gr], y1 = ws->rowBounds[gr + 1];
        for (int y = y0; y < y1; ++y) {
            const int rowBase = y * width;
            for (int gc = 0; gc < 3; ++gc) {
                const int cell = gr * 3 + gc;
                const int x0 = ws->colBounds[gc], x1 = ws->colBounds[gc + 1];
                int64_t cLumaSum = 0, cLumaSumSq = 0, cDiffSum = 0;
                for (int x = x0; x < x1; ++x) {
                    const int i = rowBase + x;
                    const int g = grayPtr[i];
                    ++grayHist[g];
                    cLumaSum += g;
                    cLumaSumSq += int64_t(g) * g;

                    const uint8_t *p = rgba + size_t(i) * 4;
                    const int r = p[0], grn = p[1], b = p[2];
                    const int vmax = std::max(r, std::max(grn, b));
                    const int vmin = std::min(r, std::min(grn, b));
                    ++satHist[((vmax - vmin) * sdivTable[vmax] + 2048) >> 12];

                    if (edgesPtr[i] > 0) ++edgeCount;
                    lapSum += double(lapPtr[i]);

                    const double gxVal = double(gxPtr[i]);
                    const double gyVal = double(gyPtr[i]);
                    const double agx = std::abs(gxVal), agy = std::abs(gyVal);
                    if (agx < 8.0 && agy < 8.0 && (agx + agy < 7.99 || std::hypot(gxVal, gyVal) < 8.0)) {
                        ++lowTexture;
                    }

                    if (prevGrayPtr != nullptr) {
                        const int d = std::abs(g - int(prevGrayPtr[i]));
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

    if (prevGrayPtr == nullptr) diffHist[0] = n;

    const double lapMean = lapSum / dn;
    double lapVarSum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double delta = double(lapPtr[i]) - lapMean;
        lapVarSum += delta * delta;
    }
    const double lapStd = std::sqrt(lapVarSum / dn);
    const double lapVariance = lapStd * lapStd;

    double lumaTotal = 0.0, satTotal = 0.0, diffTotal = 0.0;
    int darkCount = 0, brightCount = 0, activeDiffCount = 0;
    for (int v = 0; v < 256; ++v) {
        lumaTotal += double(v) * grayHist[v];
        satTotal += double(v) * satHist[v];
        diffTotal += double(v) * diffHist[v];
        if (v <= 12) darkCount += grayHist[v];
        if (v >= 243) brightCount += grayHist[v];
        if (v >= 18) activeDiffCount += diffHist[v];
    }
    const double lumaMean = lumaTotal / dn;
    const double satMean = satTotal / dn;
    const double diffMean = diffTotal / dn;

    double lumaVarSum = 0.0, satVarSum = 0.0, diffVarSum = 0.0;
    for (int v = 0; v < 256; ++v) {
        if (grayHist[v] != 0) {
            const double d = double(v) - lumaMean;
            lumaVarSum += (d * d) * grayHist[v];
        }
        if (satHist[v] != 0) {
            const double d = double(v) - satMean;
            satVarSum += (d * d) * satHist[v];
        }
        if (diffHist[v] != 0) {
            const double d = double(v) - diffMean;
            diffVarSum += (d * d) * diffHist[v];
        }
    }
    const double lumaStd = std::sqrt(lumaVarSum / dn);
    const double satStd = std::sqrt(satVarSum / dn);
    const double diffStd = std::sqrt(diffVarSum / dn);
    const float diffP90 = quantileFromHist256(diffHist, n, 0.9);

    int occludedCells = 0;
    for (int cell = 0; cell < 9; ++cell) {
        const int cnt = ws->cellCount[cell];
        const double cellMean = cnt == 0 ? 0.0 : double(lumaCellSum[cell]) / double(cnt);
        if (cellMean <= 16.0 || cellMean >= 239.0) {
            const int64_t exactNum = int64_t(cnt) * lumaCellSumSq[cell]
                                   - lumaCellSum[cell] * lumaCellSum[cell];
            const double cellVar = cnt == 0 ? 0.0
                : std::max(0.0, double(exactNum) / (double(cnt) * double(cnt)));
            if (std::sqrt(cellVar) <= 8.0) ++occludedCells;
        }
    }

    const double focus = lapVariance / (lapVariance + 100.0);
    const double dark = double(darkCount) / dn;
    const double bright = double(brightCount) / dn;
    const double lowTex = double(lowTexture) / dn;
    const double occlusion = double(occludedCells) / 9.0;
    const double visibility = std::sqrt(std::max(0.0,
        focus * std::max(0.0, 1.0 - std::min(1.0, dark + bright)) * std::min(1.0, lumaStd / 255.0 / 0.12)))
        * (1.0 - occlusion);
    const double shiftMagnitude = std::hypot(shift[0], shift[1]) / diagonal;
    const double shiftResponse = std::max(0.0, std::min(1.0, shift[2]));

    float out[73] = {};
    out[0] = float(lumaMean / 255.0);
    out[1] = float(lumaStd / 255.0);
    out[2] = float(satMean / 255.0);
    out[3] = float(satStd / 255.0);
    out[4] = float(double(edgeCount) / dn);
    out[5] = float(std::min(lapVariance / 2000.0, 5.0));
    for (int cell = 0; cell < 9; ++cell) {
        const float cellMean = ws->cellCount[cell] == 0 ? 0.0f
            : float(double(lumaCellSum[cell]) / double(ws->cellCount[cell]));
        out[6 + cell] = float(double(cellMean) * (1.0 / 255.0));
    }
    out[15] = float(diffMean / 255.0);
    out[16] = float(diffStd / 255.0);
    out[17] = diffP90 / 255.0f;
    out[18] = float(double(activeDiffCount) / dn);
    for (int cell = 0; cell < 9; ++cell) {
        const float cellMean = ws->cellCount[cell] == 0 ? 0.0f
            : float(double(diffCellSum[cell]) / double(ws->cellCount[cell]));
        out[19 + cell] = float(double(cellMean) * (1.0 / 255.0));
    }

    out[28] = float(focus);
    out[29] = float(1.0 - focus);
    out[30] = float(dark);
    out[31] = float(bright);
    out[32] = float(lowTex);
    out[33] = float(occlusion);
    out[34] = float(visibility);
    out[35] = float(shift[0] / double(width));
    out[36] = float(shift[1] / double(height));
    out[37] = float(shiftMagnitude);
    out[38] = float(shiftResponse);

    if (prevGrayPtr == nullptr) {
        out[58] = 0.5f;
        out[59] = 0.5f;
    } else {
        const float *flowPtr = ws->flow.ptr<float>();
        float *xPtr = ws->scratchX.data();
        float *yPtr = ws->scratchY.data();
        float *magPtr = ws->scratchMag.data();
        double *xWeights = ws->xWeights.data();
        double *yWeights = ws->yWeights.data();

        double magSum = 0.0;
        int activeFlow = 0;
        double flowCellSum[9] = {};

        for (int gr = 0; gr < 3; ++gr) {
            const int y0 = ws->rowBounds[gr], y1 = ws->rowBounds[gr + 1];
            for (int y = y0; y < y1; ++y) {
                const int rowBase = y * width;
                for (int gc = 0; gc < 3; ++gc) {
                    const int cell = gr * 3 + gc;
                    const int x0 = ws->colBounds[gc], x1 = ws->colBounds[gc + 1];
                    double cMagSum = 0.0;
                    for (int x = x0; x < x1; ++x) {
                        const int i = rowBase + x;
                        const float fx = flowPtr[i * 2];
                        const float fy = flowPtr[i * 2 + 1];
                        if (!std::isfinite(fx) || !std::isfinite(fy)) return -1;
                        xPtr[i] = fx;
                        yPtr[i] = fy;
                        const float m = float(std::hypot(double(fx), double(fy)));
                        magPtr[i] = m;
                        if (m >= 1.0f) ++activeFlow;
                        const double dm = double(m);
                        cMagSum += dm;
                        magSum += dm;
                    }
                    flowCellSum[cell] += cMagSum;
                }
            }
        }

        const float medianX = quantileInPlace(xPtr, n, 0.5);
        const float medianY = quantileInPlace(yPtr, n, 0.5);
        const float magP90 = quantileInPlace(magPtr, n, 0.9);

        out[39] = float((magSum / dn) / diagonal);
        out[40] = float(double(magP90) / diagonal);
        out[41] = float(double(activeFlow) / dn);
        out[42] = medianX / float(width);
        out[43] = medianY / float(height);
        for (int cell = 0; cell < 9; ++cell) {
            const float cellMean = ws->cellCount[cell] == 0 ? 0.0f
                : float(flowCellSum[cell] / double(ws->cellCount[cell]));
            out[44 + cell] = float(double(cellMean) * (1.0 / diagonal));
        }

        std::fill_n(xWeights, width, 0.0);
        std::fill_n(yWeights, height, 0.0);

        int activeResidual = 0;
        double vectorX = 0.0, vectorY = 0.0, activeMagnitude = 0.0;
        double resSum = 0.0, geoTotal = 0.0;
        double resCellSum[9] = {};

        for (int gr = 0; gr < 3; ++gr) {
            const int y0 = ws->rowBounds[gr], y1 = ws->rowBounds[gr + 1];
            for (int y = y0; y < y1; ++y) {
                const int rowBase = y * width;
                double rowWeight = 0.0;
                for (int gc = 0; gc < 3; ++gc) {
                    const int cell = gr * 3 + gc;
                    const int x0 = ws->colBounds[gc], x1 = ws->colBounds[gc + 1];
                    double cResSum = 0.0;
                    for (int x = x0; x < x1; ++x) {
                        const int i = rowBase + x;
                        const double rx = double(flowPtr[i * 2] - medianX);
                        const double ry = double(flowPtr[i * 2 + 1] - medianY);
                        const float res = float(std::hypot(rx, ry));
                        magPtr[i] = res;
                        const double dres = double(res);
                        cResSum += dres;
                        resSum += dres;
                        if (res >= 0.5f) {
                            xWeights[x] += dres;
                            rowWeight += dres;
                            geoTotal += dres;
                            if (res >= 1.0f) {
                                ++activeResidual;
                                vectorX += rx;
                                vectorY += ry;
                                activeMagnitude += dres;
                            }
                        }
                    }
                    resCellSum[cell] += cResSum;
                }
                yWeights[y] = rowWeight;
            }
        }

        const float resP90 = quantileInPlace(magPtr, n, 0.9);

        float residualGrid[9];
        double gridTotal = 0.0;
        int activeZones = 0;
        for (int cell = 0; cell < 9; ++cell) {
            residualGrid[cell] = ws->cellCount[cell] == 0 ? 0.0f
                : float(resCellSum[cell] / double(ws->cellCount[cell]));
            gridTotal += double(residualGrid[cell]);
            if (residualGrid[cell] >= 0.75f) ++activeZones;
        }

        double entropy = 0.0;
        if (gridTotal > 1e-9) {
            for (int cell = 0; cell < 9; ++cell) {
                const double p = double(residualGrid[cell]) / gridTotal;
                if (p > 0.0) entropy -= p * std::log(p);
            }
            entropy /= std::log(9.0);
        }

        double centroidX = 0.5, centroidY = 0.5, spreadX = 0.0, spreadY = 0.0;
        if (geoTotal > 1e-9) {
            double cx = 0.0, cy = 0.0;
            for (int x = 0; x < width; ++x) cx += xWeights[x] * ((double(x) + 0.5) / double(width));
            for (int y = 0; y < height; ++y) cy += yWeights[y] * ((double(y) + 0.5) / double(height));
            centroidX = cx / geoTotal;
            centroidY = cy / geoTotal;
            double vx = 0.0, vy = 0.0;
            for (int x = 0; x < width; ++x) {
                const double d = (double(x) + 0.5) / double(width) - centroidX;
                vx += xWeights[x] * (d * d);
            }
            for (int y = 0; y < height; ++y) {
                const double d = (double(y) + 0.5) / double(height) - centroidY;
                vy += yWeights[y] * (d * d);
            }
            spreadX = std::sqrt(vx / geoTotal);
            spreadY = std::sqrt(vy / geoTotal);
        }

        const double coherence = activeResidual > 0
            ? std::hypot(vectorX / double(activeResidual), vectorY / double(activeResidual))
              / std::max(activeMagnitude / double(activeResidual), 1e-6)
            : 0.0;
        const double residualMean = (resSum / dn) / diagonal;
        const double cameraGate = std::max(0.0, 1.0 - std::min(1.0, shiftMagnitude / 0.03));

        out[53] = float(residualMean);
        out[54] = float(double(resP90) / diagonal);
        out[55] = float(double(activeResidual) / dn);
        out[56] = float(double(activeZones) / 9.0);
        out[57] = float(entropy);
        out[58] = float(centroidX);
        out[59] = float(centroidY);
        out[60] = float(spreadX);
        out[61] = float(spreadY);
        out[62] = float(coherence);
        out[63] = float(residualMean * visibility * cameraGate);
        for (int cell = 0; cell < 9; ++cell) {
            out[64 + cell] = float(double(residualGrid[cell]) * (1.0 / diagonal));
        }
    }

    for (int i = 0; i < 73; ++i) {
        if (!std::isfinite(out[i])) return -1;
    }
    std::memcpy(outFeatures73, out, sizeof(out));
    return 0;
}
} // namespace

int vc_filters(const uint8_t *rgba, const uint8_t *previous, int width, int height,
               uint8_t *gray, uint8_t *hsv, uint8_t *edges,
               float *laplacian, float *gradientX, float *gradientY, float *flow,
               double *shift) {
    try {
        cv::Mat input(height, width, CV_8UC4, const_cast<uint8_t *>(rgba));
        cv::Mat g(height, width, CV_8U, gray), rgb, h(height, width, CV_8UC3, hsv);
        cv::Mat e(height, width, CV_8U, edges), l(height, width, CV_32F, laplacian);
        cv::Mat gx(height, width, CV_32F, gradientX), gy(height, width, CV_32F, gradientY);
        cv::cvtColor(input, g, cv::COLOR_RGBA2GRAY);
        cv::cvtColor(input, rgb, cv::COLOR_RGBA2RGB);
        cv::cvtColor(rgb, h, cv::COLOR_RGB2HSV);
        cv::Canny(g, e, 60, 140);
        cv::Laplacian(g, l, CV_32F);
        cv::Sobel(g, gx, CV_32F, 1, 0, 3);
        cv::Sobel(g, gy, CV_32F, 0, 1, 3);
        if (previous) {
            cv::Mat p(height, width, CV_8U, const_cast<uint8_t *>(previous));
            cv::Mat first, second;
            p.convertTo(first, CV_32F); g.convertTo(second, CV_32F);
            try {
                cv::Point2d point = cv::phaseCorrelate(first, second, cv::noArray(), shift + 2);
                shift[0] = point.x; shift[1] = point.y;
            } catch (const cv::Exception &) { shift[0] = shift[1] = shift[2] = 0; }
            cv::Mat f(height, width, CV_32FC2, flow);
            cv::calcOpticalFlowFarneback(p, g, f, 0.5, 2, 13, 2, 5, 1.1, 0);
        }
        return 0;
    } catch (const cv::Exception &) { return -1; }
}

void *vc_visual_workspace_create(int width, int height) {
    if (width <= 0 || height <= 0 || int64_t(width) * height > std::numeric_limits<int>::max() / 4) {
        return nullptr;
    }
    try {
        auto *ws = new VCVisualWorkspace();
        ws->configure(width, height);
        return ws;
    } catch (...) {
        return nullptr;
    }
}

void vc_visual_workspace_destroy(void *ws) {
    delete static_cast<VCVisualWorkspace *>(ws);
}

void vc_visual_workspace_reset(void *ws) {
    if (auto *typed = static_cast<VCVisualWorkspace *>(ws)) {
        typed->hasPrev = false;
    }
}

int vc_visual_extract(void *ws, const uint8_t *rgba, int width, int height,
                      uint8_t *outGrayOrNull, float *outFeatures73) {
    if (!ws || !rgba || !outFeatures73 || width <= 0 || height <= 0
        || int64_t(width) * height > std::numeric_limits<int>::max() / 4) {
        return -1;
    }
    try {
        auto *typed = static_cast<VCVisualWorkspace *>(ws);
        typed->configure(width, height);
        const uint8_t *prevPtr = typed->hasPrev ? typed->prevGray.ptr<uint8_t>() : nullptr;
        const int status = extractCore(typed, prevPtr, rgba, width, height, outFeatures73);
        if (status != 0) return status;
        if (outGrayOrNull != nullptr) {
            std::memcpy(outGrayOrNull, typed->gray.ptr<uint8_t>(), size_t(width) * size_t(height));
        }
        cv::swap(typed->prevGray, typed->gray);
        typed->hasPrev = true;
        return 0;
    } catch (...) {
        return -1;
    }
}

int vc_visual_extract_pair(void *ws, const uint8_t *prevGrayOrNull, const uint8_t *rgba,
                           int width, int height, uint8_t *outGrayOrNull,
                           float *outFeatures73) {
    if (!ws || !rgba || !outFeatures73 || width <= 0 || height <= 0
        || int64_t(width) * height > std::numeric_limits<int>::max() / 4) {
        return -1;
    }
    try {
        auto *typed = static_cast<VCVisualWorkspace *>(ws);
        typed->configure(width, height);
        const int status = extractCore(typed, prevGrayOrNull, rgba, width, height, outFeatures73);
        if (status != 0) return status;
        if (outGrayOrNull != nullptr) {
            std::memcpy(outGrayOrNull, typed->gray.ptr<uint8_t>(), size_t(width) * size_t(height));
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
