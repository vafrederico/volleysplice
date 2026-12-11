#include "ServingSideBridge.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

// Disable FMA contraction so ARM64 matches Swift/Android IEEE-754 reductions bit-for-bit.
#pragma STDC FP_CONTRACT OFF

namespace {
constexpr int W = 192;
constexpr int H = 108;
constexpr int N = W * H;
constexpr int COURT_BAND = 35; // max(1, round(108 * 0.32f))
constexpr int COURT_ZONE_SIZE = W * COURT_BAND;
constexpr int GRID_ROWS = 4;
constexpr int GRID_COLS = 6;
constexpr int AFFINE_STRIDE = 4; // max(1, min(192, 108) / 24)
constexpr int AFFINE_SAMPLE_ROWS = (H + AFFINE_STRIDE - 1) / AFFINE_STRIDE; // 27
constexpr int AFFINE_SAMPLE_COLS = (W + AFFINE_STRIDE - 1) / AFFINE_STRIDE; // 48
constexpr int AFFINE_SAMPLES = AFFINE_SAMPLE_ROWS * AFFINE_SAMPLE_COLS;     // 1296

struct ServingTables {
    std::array<double, W> normX{};
    std::array<double, H> normY{};
    double courtDiagonal = 0.0;
    double flightDiagonal = 0.0;
    double logSize = 1.0;
    double smallThreshold = 4.0;

    ServingTables() {
        for (int x = 0; x < W; ++x) normX[x] = static_cast<double>(x) / static_cast<double>(W - 1);
        for (int y = 0; y < H; ++y) normY[y] = static_cast<double>(y) / static_cast<double>(H - 1);
        courtDiagonal = std::hypot(static_cast<double>(COURT_BAND), static_cast<double>(W));
        flightDiagonal = std::hypot(static_cast<double>(H), static_cast<double>(W));
        logSize = std::max(std::log(static_cast<double>(N)), 1.0);
        smallThreshold = std::max(4.0, static_cast<double>(N) * 0.0025);
    }
};

const ServingTables &tables() {
    static const ServingTables instance;
    return instance;
}

double quantileInPlace(double *values, int count, double probability) {
    if (count <= 0) return 0.0;
    if (count == 1) return values[0];
    const double p = std::max(0.0, std::min(1.0, probability));
    const double position = static_cast<double>(count - 1) * p;
    const int lower = static_cast<int>(std::floor(position));
    const int upper = static_cast<int>(std::ceil(position));
    std::nth_element(values, values + lower, values + count);
    const double lowerVal = values[lower];
    if (lower == upper) return lowerVal;
    const double upperVal = *std::min_element(values + lower + 1, values + count);
    const double fraction = position - static_cast<double>(lower);
    return lowerVal * (1.0 - fraction) + upperVal * fraction;
}

std::array<double, 3> solve3(const double matrix[9], const double vector[3]) {
    double work[3][4] = {
        {matrix[0], matrix[1], matrix[2], vector[0]},
        {matrix[3], matrix[4], matrix[5], vector[1]},
        {matrix[6], matrix[7], matrix[8], vector[2]},
    };
    for (int column = 0; column < 3; ++column) {
        int pivot = column;
        for (int row = column + 1; row < 3; ++row) {
            if (std::abs(work[row][column]) > std::abs(work[pivot][column])) pivot = row;
        }
        if (pivot != column) {
            for (int i = 0; i < 4; ++i) std::swap(work[column][i], work[pivot][i]);
        }
        if (std::abs(work[column][column]) < 1e-12) return {0.0, 0.0, 0.0};
        for (int row = column + 1; row < 3; ++row) {
            const double factor = work[row][column] / work[column][column];
            for (int i = column; i < 4; ++i) work[row][i] -= factor * work[column][i];
        }
    }
    std::array<double, 3> result{0.0, 0.0, 0.0};
    for (int row = 2; row >= 0; --row) {
        double value = work[row][3];
        for (int column = row + 1; column < 3; ++column) value -= work[row][column] * result[column];
        result[row] = value / work[row][row];
    }
    return result;
}

void affineCoefficients(const float *flowPtr, const uint8_t *retained, double coeffX[3], double coeffY[3]) {
    const auto &t = tables();
    double m00 = 0.0, m01 = 0.0, m02 = 0.0, m11 = 0.0, m12 = 0.0, m22 = 0.0;
    double tx[3] = {0.0, 0.0, 0.0};
    double ty[3] = {0.0, 0.0, 0.0};
    int sampleIndex = 0;
    for (int y = 0; y < H; y += AFFINE_STRIDE) {
        const double dy = t.normY[y];
        const int rowOffset = y * W;
        for (int x = 0; x < W; x += AFFINE_STRIDE) {
            const bool include = (retained == nullptr) || (retained[sampleIndex] != 0);
            ++sampleIndex;
            if (!include) continue;
            const double dx = t.normX[x];
            const int offset = (rowOffset + x) * 2;
            const double fx = static_cast<double>(flowPtr[offset]);
            const double fy = static_cast<double>(flowPtr[offset + 1]);
            tx[0] += dx * fx;
            tx[1] += dy * fx;
            tx[2] += fx;
            ty[0] += dx * fy;
            ty[1] += dy * fy;
            ty[2] += fy;
            m00 += dx * dx;
            m01 += dx * dy;
            m02 += dx;
            m11 += dy * dy;
            m12 += dy;
            m22 += 1.0;
        }
    }
    const double matrix[9] = {m00, m01, m02, m01, m11, m12, m02, m12, m22};
    const auto rx = solve3(matrix, tx);
    const auto ry = solve3(matrix, ty);
    for (int i = 0; i < 3; ++i) {
        coeffX[i] = rx[i];
        coeffY[i] = ry[i];
    }
}

struct VCServingWorkspace {
    cv::Mat flowMat;
    cv::Mat binaryMat;
    cv::Mat openedMat;
    cv::Mat morphKernel;

    std::array<double, N> xScratch{};
    std::array<double, N> yScratch{};
    std::array<double, N * 2> residual{};
    std::array<double, N> magnitude{};
    std::array<double, N> quantileScratch{};
    std::array<uint8_t, COURT_ZONE_SIZE> localActive{};
    std::array<double, COURT_ZONE_SIZE> localMagnitude{};

    std::array<double, N> fx{};
    std::array<double, N> fy{};
    std::array<double, N> energy{};
    std::array<uint8_t, N> active{};
    std::array<double, AFFINE_SAMPLES> sampleResiduals{};
    std::array<double, AFFINE_SAMPLES> sampleResidualsScratch{};
    std::array<uint8_t, AFFINE_SAMPLES> retained{};

    std::array<int, N> ccLabels{};
    std::array<int, N> ccQueue{};
    std::vector<int> ccAreas;
    std::vector<double> ccCentroidX;
    std::vector<double> ccCentroidY;
    std::vector<uint8_t> ccIsSmall;

    VCServingWorkspace()
        : flowMat(H, W, CV_32FC2),
          binaryMat(H, W, CV_8UC1),
          openedMat(H, W, CV_8UC1),
          morphKernel(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3))) {
        ccAreas.reserve(256);
        ccCentroidX.reserve(256);
        ccCentroidY.reserve(256);
        ccIsSmall.reserve(256);
    }

    int connectedComponents(const uint8_t *activeMask, int width, int height) {
        const int count = width * height;
        std::fill_n(ccLabels.data(), count, -1);
        ccAreas.clear();
        ccCentroidX.clear();
        ccCentroidY.clear();
        for (int origin = 0; origin < count; ++origin) {
            if (activeMask[origin] == 0 || ccLabels[origin] != -1) continue;
            const int label = static_cast<int>(ccAreas.size());
            int head = 0;
            int tail = 0;
            int64_t sumX = 0;
            int64_t sumY = 0;
            ccQueue[tail++] = origin;
            ccLabels[origin] = label;
            while (head < tail) {
                const int idx = ccQueue[head++];
                const int y = idx / width;
                const int x = idx - y * width;
                sumX += x;
                sumY += y;
                const int ny0 = y > 0 ? y - 1 : 0;
                const int ny1 = y + 1 < height ? y + 1 : height - 1;
                const int nx0 = x > 0 ? x - 1 : 0;
                const int nx1 = x + 1 < width ? x + 1 : width - 1;
                for (int ny = ny0; ny <= ny1; ++ny) {
                    const int row = ny * width;
                    for (int nx = nx0; nx <= nx1; ++nx) {
                        if (nx == x && ny == y) continue;
                        const int next = row + nx;
                        if (activeMask[next] != 0 && ccLabels[next] == -1) {
                            ccLabels[next] = label;
                            ccQueue[tail++] = next;
                        }
                    }
                }
            }
            ccAreas.push_back(tail);
            ccCentroidX.push_back(static_cast<double>(sumX) / static_cast<double>(tail));
            ccCentroidY.push_back(static_cast<double>(sumY) / static_cast<double>(tail));
        }
        return static_cast<int>(ccAreas.size());
    }

    void courtZone(int y0, int y1, double out[9]) {
        const int localHeight = y1 - y0;
        const int count = W * localHeight;
        const uint8_t *openedPtr = openedMat.ptr<uint8_t>();
        int activePixels = 0;
        double sumFx = 0.0;
        double sumFy = 0.0;
        double magTotal = 0.0;
        for (int y = y0; y < y1; ++y) {
            const int srcRow = y * W;
            const int dstRow = (y - y0) * W;
            for (int x = 0; x < W; ++x) {
                const int source = srcRow + x;
                const int target = dstRow + x;
                const double mag = magnitude[source];
                localMagnitude[target] = mag;
                magTotal += mag;
                if (openedPtr[source] != 0) {
                    localActive[target] = 1;
                    ++activePixels;
                    sumFx += residual[source * 2];
                    sumFy += residual[source * 2 + 1];
                } else {
                    localActive[target] = 0;
                }
            }
        }
        const int componentCount = connectedComponents(localActive.data(), W, localHeight);
        int largest = 0;
        double cx = 0.0;
        double cy = 0.0;
        const double widthDenom = static_cast<double>(std::max(W - 1, 1));
        const double heightDenom = static_cast<double>(std::max(localHeight - 1, 1));
        for (int i = 0; i < componentCount; ++i) {
            if (ccAreas[i] > largest) {
                largest = ccAreas[i];
                cx = ccCentroidX[i] / widthDenom;
                cy = ccCentroidY[i] / heightDenom;
            }
        }
        const double diagonal = (localHeight == COURT_BAND)
            ? tables().courtDiagonal
            : std::hypot(static_cast<double>(localHeight), static_cast<double>(W));
        const double n = static_cast<double>(count);
        out[0] = magTotal / n / diagonal;
        out[1] = quantileInPlace(localMagnitude.data(), count, 0.9) / diagonal;
        out[2] = static_cast<double>(activePixels) / n;
        out[3] = static_cast<double>(largest) / n;
        out[4] = static_cast<double>(componentCount) / std::max(n / 1000.0, 1.0);
        out[5] = cx;
        out[6] = cy;
        out[7] = activePixels == 0 ? 0.0 : sumFx / static_cast<double>(activePixels) / static_cast<double>(W);
        out[8] = activePixels == 0 ? 0.0 : sumFy / static_cast<double>(activePixels) / static_cast<double>(localHeight);
    }

    int extractCourtFlow(const uint8_t * const *frames8, double *out82) {
        static constexpr int pairStarts[3] = {0, 2, 5};
        static constexpr int pairCounts[3] = {2, 3, 2};
        static constexpr int pairBefore[7] = {0, 1, 2, 3, 4, 5, 6};
        static constexpr int pairAfter[7] = {1, 2, 3, 4, 5, 6, 7};

        double phases[3][2][9] = {};
        double zoneScratch[9] = {};

        for (int phase = 0; phase < 3; ++phase) {
            const int start = pairStarts[phase];
            const int count = pairCounts[phase];
            for (int p = 0; p < count; ++p) {
                const int idx = start + p;
                cv::Mat a(H, W, CV_8UC1, const_cast<uint8_t *>(frames8[pairBefore[idx]]));
                cv::Mat b(H, W, CV_8UC1, const_cast<uint8_t *>(frames8[pairAfter[idx]]));
                cv::calcOpticalFlowFarneback(a, b, flowMat, 0.5, 2, 13, 2, 5, 1.1, 0);

                const float *flowPtr = flowMat.ptr<float>();
                for (int i = 0; i < N; ++i) {
                    xScratch[i] = static_cast<double>(flowPtr[i * 2]);
                    yScratch[i] = static_cast<double>(flowPtr[i * 2 + 1]);
                }
                const double medianX = static_cast<double>(static_cast<float>(quantileInPlace(xScratch.data(), N, 0.5)));
                const double medianY = static_cast<double>(static_cast<float>(quantileInPlace(yScratch.data(), N, 0.5)));
                uint8_t *binaryPtr = binaryMat.ptr<uint8_t>();
                for (int i = 0; i < N; ++i) {
                    const float rx = static_cast<float>(static_cast<double>(flowPtr[i * 2]) - medianX);
                    const float ry = static_cast<float>(static_cast<double>(flowPtr[i * 2 + 1]) - medianY);
                    residual[i * 2] = static_cast<double>(rx);
                    residual[i * 2 + 1] = static_cast<double>(ry);
                    const double mag = static_cast<double>(static_cast<float>(
                        std::hypot(static_cast<double>(rx), static_cast<double>(ry))));
                    magnitude[i] = mag;
                    binaryPtr[i] = (mag >= 1.0) ? 255 : 0;
                }
                cv::morphologyEx(binaryMat, openedMat, cv::MORPH_OPEN, morphKernel);

                courtZone(H - COURT_BAND, H, zoneScratch);
                for (int i = 0; i < 9; ++i) phases[phase][0][i] += zoneScratch[i];
                courtZone(0, COURT_BAND, zoneScratch);
                for (int i = 0; i < 9; ++i) phases[phase][1][i] += zoneScratch[i];
            }
            const double denom = static_cast<double>(count);
            for (int i = 0; i < 9; ++i) {
                phases[phase][0][i] /= denom;
                phases[phase][1][i] /= denom;
            }
        }

        int cursor = 0;
        for (int phase = 0; phase < 3; ++phase) {
            for (int i = 0; i < 9; ++i) out82[cursor++] = phases[phase][0][i];
            for (int i = 0; i < 9; ++i) out82[cursor++] = phases[phase][1][i];
            for (int i = 0; i < 5; ++i) out82[cursor++] = phases[phase][0][i] - phases[phase][1][i];
        }
        for (int zone = 0; zone < 2; ++zone) {
            const double *pre = phases[0][zone];
            const double *contact = phases[1][zone];
            const double *post = phases[2][zone];
            out82[cursor++] = contact[0] - pre[0];
            out82[cursor++] = contact[2] - pre[2];
            out82[cursor++] = contact[3] - pre[3];
            out82[cursor++] = post[0] - contact[0];
            out82[cursor++] = post[2] - contact[2];
        }
        static constexpr int deltaIndices[3] = {0, 2, 3};
        for (int i : deltaIndices) {
            out82[cursor++] = (phases[1][0][i] - phases[0][0][i]) - (phases[1][1][i] - phases[0][1][i]);
        }
        if (cursor != 82) return -1;
        for (int i = 0; i < 82; ++i) {
            if (!std::isfinite(out82[i])) return -1;
        }
        return 0;
    }

    void summarizeFlightPair(double grid[24], double rows[4], double stats[15]) {
        const auto &t = tables();
        const float *flowPtr = flowMat.ptr<float>();

        double coeffX[3] = {0.0, 0.0, 0.0};
        double coeffY[3] = {0.0, 0.0, 0.0};
        affineCoefficients(flowPtr, nullptr, coeffX, coeffY);

        int sampleCount = 0;
        for (int y = 0; y < H; y += AFFINE_STRIDE) {
            const double dy = t.normY[y];
            const double yTermX = dy * coeffX[1];
            const double yTermY = dy * coeffY[1];
            const int rowOffset = y * W;
            for (int x = 0; x < W; x += AFFINE_STRIDE) {
                const double dx = t.normX[x];
                const int offset = (rowOffset + x) * 2;
                const double predX = (dx * coeffX[0] + yTermX) + coeffX[2];
                const double predY = (dx * coeffY[0] + yTermY) + coeffY[2];
                const double res = std::hypot(
                    static_cast<double>(flowPtr[offset]) - predX,
                    static_cast<double>(flowPtr[offset + 1]) - predY);
                sampleResiduals[sampleCount] = res;
                sampleResidualsScratch[sampleCount] = res;
                ++sampleCount;
            }
        }
        const double cutoff = quantileInPlace(sampleResidualsScratch.data(), sampleCount, 0.75);
        int retainedCount = 0;
        for (int i = 0; i < sampleCount; ++i) {
            if (sampleResiduals[i] <= cutoff) {
                retained[i] = 1;
                ++retainedCount;
            } else {
                retained[i] = 0;
            }
        }
        if (retainedCount >= 6) {
            affineCoefficients(flowPtr, retained.data(), coeffX, coeffY);
        }

        const double diagonal = t.flightDiagonal;
        const float wf = static_cast<float>(W);
        const float hf = static_cast<float>(H);
        for (int y = 0; y < H; ++y) {
            const double dy = t.normY[y];
            const double yTermX = dy * coeffX[1];
            const double yTermY = dy * coeffY[1];
            const int rowOffset = y * W;
            for (int x = 0; x < W; ++x) {
                const int i = rowOffset + x;
                const double dx = t.normX[x];
                const float px = static_cast<float>((dx * coeffX[0] + yTermX) + coeffX[2]);
                const float py = static_cast<float>((dx * coeffY[0] + yTermY) + coeffY[2]);
                const float rx = static_cast<float>(static_cast<double>(flowPtr[i * 2]) - static_cast<double>(px));
                const float ry = static_cast<float>(static_cast<double>(flowPtr[i * 2 + 1]) - static_cast<double>(py));
                fx[i] = static_cast<double>(rx / wf);
                fy[i] = static_cast<double>(ry / hf);
                const double mag = static_cast<double>(static_cast<float>(
                    std::hypot(static_cast<double>(rx), static_cast<double>(ry)) / diagonal));
                magnitude[i] = mag;
                quantileScratch[i] = mag;
            }
        }

        const double threshold = std::max(7.5e-4, quantileInPlace(quantileScratch.data(), N, 0.9));
        double total = 0.0;
        for (int i = 0; i < N; ++i) {
            const double e = static_cast<double>(static_cast<float>(std::max(magnitude[i] - threshold, 0.0)));
            energy[i] = e;
            total += e;
            active[i] = (e > 0.0) ? 1 : 0;
        }

        double cx = 0.5;
        double cy = 0.5;
        double sx = 0.0;
        double sy = 0.0;
        double entropy = 0.0;
        if (total > 0.0) {
            cx = 0.0;
            cy = 0.0;
            for (int y = 0; y < H; ++y) {
                const double ny = t.normY[y];
                const int rowBase = y * W;
                for (int x = 0; x < W; ++x) {
                    const double e = energy[rowBase + x];
                    if (e <= 0.0) continue;
                    cx += t.normX[x] * e;
                    cy += ny * e;
                }
            }
            cx /= total;
            cy /= total;
            double vx = 0.0;
            double vy = 0.0;
            for (int y = 0; y < H; ++y) {
                const double dyVal = t.normY[y] - cy;
                const double dy2 = dyVal * dyVal;
                const int rowBase = y * W;
                for (int x = 0; x < W; ++x) {
                    const double e = energy[rowBase + x];
                    if (e <= 0.0) continue;
                    const double dxVal = t.normX[x] - cx;
                    vx += (dxVal * dxVal) * e;
                    vy += dy2 * e;
                    const double p = e / total;
                    entropy -= p * std::log(p);
                }
            }
            sx = std::sqrt(std::max(0.0, vx / total));
            sy = std::sqrt(std::max(0.0, vy / total));
            entropy /= t.logSize;
        }

        for (int row = 0; row < GRID_ROWS; ++row) {
            const int y0 = row * H / GRID_ROWS;
            const int y1 = (row + 1) * H / GRID_ROWS;
            double rowTotal = 0.0;
            for (int col = 0; col < GRID_COLS; ++col) {
                const int x0 = col * W / GRID_COLS;
                const int x1 = (col + 1) * W / GRID_COLS;
                double cellTotal = 0.0;
                for (int y = y0; y < y1; ++y) {
                    const int rowBase = y * W;
                    for (int x = x0; x < x1; ++x) cellTotal += energy[rowBase + x];
                }
                grid[row * GRID_COLS + col] = total > 0.0 ? cellTotal / total : 0.0;
                rowTotal += cellTotal;
            }
            if (rowTotal > 0.0) {
                double rowFlow = 0.0;
                for (int y = y0; y < y1; ++y) {
                    const int rowBase = y * W;
                    for (int x = 0; x < W; ++x) {
                        const int i = rowBase + x;
                        const double e = energy[i];
                        if (e <= 0.0) continue;
                        rowFlow += fy[i] * e;
                    }
                }
                rows[row] = rowFlow / rowTotal;
            } else {
                rows[row] = 0.0;
            }
        }

        const int componentCount = connectedComponents(active.data(), W, H);
        int largest = 0;
        if (static_cast<int>(ccIsSmall.size()) < componentCount) ccIsSmall.resize(componentCount);
        for (int label = 0; label < componentCount; ++label) {
            const int area = ccAreas[label];
            if (area > largest) largest = area;
            ccIsSmall[label] = (static_cast<double>(area) <= t.smallThreshold) ? 1 : 0;
        }

        int activeCount = 0;
        double bottom = 0.0;
        double top = 0.0;
        double smallTotal = 0.0;
        double smallY = 0.0;
        double smallFlowY = 0.0;
        double weightedFx = 0.0;
        double weightedFy = 0.0;
        double weightedDiv = 0.0;
        const int halfHeight = H / 2;
        const double wd = static_cast<double>(W);
        const double hd = static_cast<double>(H);

        for (int y = 0; y < H; ++y) {
            const double ny = t.normY[y];
            const int rowBase = y * W;
            const bool isBottom = (y >= halfHeight);
            for (int x = 0; x < W; ++x) {
                const int i = rowBase + x;
                const double e = energy[i];
                if (e <= 0.0) continue;
                ++activeCount;
                if (isBottom) bottom += e;
                else top += e;
                const int label = ccLabels[i];
                if (label >= 0 && ccIsSmall[label] != 0) {
                    smallTotal += e;
                    smallY += ny * e;
                    smallFlowY += fy[i] * e;
                }
                weightedFx += fx[i] * e;
                weightedFy += fy[i] * e;
                const double dxGrad = (x == 0) ? (fx[i + 1] - fx[i])
                    : (x == W - 1) ? (fx[i] - fx[i - 1])
                    : (fx[i + 1] - fx[i - 1]) / 2.0;
                const double dyGrad = (y == 0) ? (fy[i + W] - fy[i])
                    : (y == H - 1) ? (fy[i] - fy[i - W])
                    : (fy[i + W] - fy[i - W]) / 2.0;
                const double div = static_cast<double>(static_cast<float>(dxGrad * wd + dyGrad * hd));
                weightedDiv += div * e;
            }
        }

        const double nd = static_cast<double>(N);
        stats[0] = total / nd;
        stats[1] = static_cast<double>(activeCount) / nd;
        stats[2] = cx;
        stats[3] = cy;
        stats[4] = sx;
        stats[5] = sy;
        stats[6] = entropy;
        stats[7] = static_cast<double>(largest) / nd;
        stats[8] = total > 0.0 ? weightedFx / total : 0.0;
        stats[9] = total > 0.0 ? weightedFy / total : 0.0;
        stats[10] = total > 0.0 ? weightedDiv / total : 0.0;
        stats[11] = total > 0.0 ? (bottom - top) / total : 0.0;
        stats[12] = total > 0.0 ? smallTotal / total : 0.0;
        stats[13] = smallTotal > 0.0 ? smallY / smallTotal : 0.0;
        stats[14] = smallTotal > 0.0 ? smallFlowY / smallTotal : 0.0;
    }

    int extractFlight(const uint8_t * const *frames9, double *out155) {
        double pairGrids[8][24] = {};
        double pairRows[8][4] = {};
        double pairStats[8][15] = {};

        for (int i = 0; i < 8; ++i) {
            cv::Mat a(H, W, CV_8UC1, const_cast<uint8_t *>(frames9[i]));
            cv::Mat b(H, W, CV_8UC1, const_cast<uint8_t *>(frames9[i + 1]));
            cv::calcOpticalFlowFarneback(a, b, flowMat, 0.5, 3, 15, 3, 5, 1.1, 0);
            summarizeFlightPair(pairGrids[i], pairRows[i], pairStats[i]);
        }

        static constexpr int phaseStarts[3] = {0, 3, 6};
        static constexpr int phaseCounts[3] = {3, 3, 2};
        static constexpr int trajectoryIndices[9] = {3, 5, 6, 9, 10, 11, 12, 13, 14};

        double phaseGrids[3][24] = {};
        double phaseRows[3][4] = {};
        double phaseStats[3][15] = {};
        int cursor = 0;

        for (int phase = 0; phase < 3; ++phase) {
            const int start = phaseStarts[phase];
            const int count = phaseCounts[phase];
            for (int offset = 0; offset < count; ++offset) {
                const int idx = start + offset;
                for (int i = 0; i < 24; ++i) phaseGrids[phase][i] += pairGrids[idx][i];
                for (int i = 0; i < 4; ++i) phaseRows[phase][i] += pairRows[idx][i];
                for (int i = 0; i < 15; ++i) phaseStats[phase][i] += pairStats[idx][i];
            }
            const double denom = static_cast<double>(count);
            for (int i = 0; i < 24; ++i) {
                phaseGrids[phase][i] /= denom;
                out155[cursor++] = phaseGrids[phase][i];
            }
            for (int i = 0; i < 4; ++i) {
                phaseRows[phase][i] /= denom;
                out155[cursor++] = phaseRows[phase][i];
            }
            for (int i = 0; i < 15; ++i) {
                phaseStats[phase][i] /= denom;
                out155[cursor++] = phaseStats[phase][i];
            }
        }

        for (int t = 0; t < 2; ++t) {
            const double *beforeStats = phaseStats[t];
            const double *afterStats = phaseStats[t + 1];
            for (int index : trajectoryIndices) {
                out155[cursor++] = afterStats[index] - beforeStats[index];
            }
            const double *beforeGrid = phaseGrids[t];
            const double *afterGrid = phaseGrids[t + 1];
            for (int row = 0; row < GRID_ROWS; ++row) {
                double oldSum = 0.0;
                double newSum = 0.0;
                const int rowOffset = row * GRID_COLS;
                for (int col = 0; col < GRID_COLS; ++col) {
                    oldSum += beforeGrid[rowOffset + col];
                    newSum += afterGrid[rowOffset + col];
                }
                out155[cursor++] = newSum - oldSum;
            }
        }

        if (cursor != 155) return -1;
        for (int i = 0; i < 155; ++i) {
            if (!std::isfinite(out155[i])) return -1;
        }
        return 0;
    }
};
} // namespace

int vc_serving_gray(const uint8_t *rgba, uint8_t *gray) {
    if (!rgba || !gray) return -1;
    try {
        cv::Mat source(H, W, CV_8UC4, const_cast<uint8_t *>(rgba));
        cv::Mat output(H, W, CV_8UC1, gray);
        cv::cvtColor(source, output, cv::COLOR_RGBA2GRAY);
        return 0;
    } catch (const cv::Exception &) { return -1; }
}

int vc_serving_flow(const uint8_t *before, const uint8_t *after, int flight, float *flow) {
    if (!before || !after || !flow) return -1;
    try {
        cv::Mat a(H, W, CV_8UC1, const_cast<uint8_t *>(before));
        cv::Mat b(H, W, CV_8UC1, const_cast<uint8_t *>(after));
        cv::Mat output(H, W, CV_32FC2, flow);
        cv::calcOpticalFlowFarneback(a, b, output, 0.5, flight ? 3 : 2,
                                     flight ? 15 : 13, flight ? 3 : 2, 5, 1.1, 0);
        return 0;
    } catch (const cv::Exception &) { return -1; }
}

int vc_serving_open(const uint8_t *active, uint8_t *opened) {
    if (!active || !opened) return -1;
    try {
        cv::Mat source(H, W, CV_8UC1, const_cast<uint8_t *>(active)), binary;
        cv::compare(source, 0, binary, cv::CMP_NE);
        cv::Mat output(H, W, CV_8UC1, opened);
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(binary, output, cv::MORPH_OPEN, kernel);
        for (int i = 0; i < N; ++i) opened[i] = opened[i] ? 1 : 0;
        return 0;
    } catch (const cv::Exception &) { return -1; }
}

void *vc_serving_workspace_create(void) {
    try {
        return new (std::nothrow) VCServingWorkspace();
    } catch (const cv::Exception &) { return nullptr; }
}

void vc_serving_workspace_destroy(void *ws) {
    delete static_cast<VCServingWorkspace *>(ws);
}

int vc_serving_extract_court_flow(void *ws, const uint8_t * const *frames8, double *out82) {
    if (!ws || !frames8 || !out82) return -1;
    for (int i = 0; i < 8; ++i) {
        if (!frames8[i]) return -1;
    }
    try {
        return static_cast<VCServingWorkspace *>(ws)->extractCourtFlow(frames8, out82);
    } catch (const cv::Exception &) { return -1; }
}

int vc_serving_extract_flight(void *ws, const uint8_t * const *frames9, double *out155) {
    if (!ws || !frames9 || !out155) return -1;
    for (int i = 0; i < 9; ++i) {
        if (!frames9[i]) return -1;
    }
    try {
        return static_cast<VCServingWorkspace *>(ws)->extractFlight(frames9, out155);
    } catch (const cv::Exception &) { return -1; }
}
