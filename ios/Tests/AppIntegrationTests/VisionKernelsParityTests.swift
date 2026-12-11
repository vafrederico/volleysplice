import Foundation
import XCTest
@testable import VolleySplice

/// Numerical parity tests for the optimized NV12 area/letterbox/neural-prepare kernels
/// and the native C++ OpenCV visual feature workspace.
final class VisionKernelsParityTests: XCTestCase {
    // MARK: - Synthetic NV12 Generator & Reference Implementations

    private struct SyntheticNV12 {
        let width: Int
        let height: Int
        let yStride: Int
        let uvStride: Int
        let y: [UInt8]
        let uv: [UInt8]
    }

    private func makeNV12(width: Int, height: Int, yPad: Int = 16, uvPad: Int = 16, seed: UInt32 = 1) -> SyntheticNV12 {
        let yStride = width + yPad
        let uvWidth = ((width + 1) / 2) * 2
        let uvHeight = (height + 1) / 2
        let uvStride = uvWidth + uvPad
        var y = [UInt8](repeating: 0xAA, count: height * yStride)
        var uv = [UInt8](repeating: 0x55, count: uvHeight * uvStride)
        let s = Int(seed)
        for row in 0..<height {
            let base = row * yStride
            for x in 0..<width {
                let v = (row * 67 + x * 29 + (row ^ x) * 13 + s * 37) & 0xFF
                y[base + x] = UInt8(v)
            }
        }
        for row in 0..<uvHeight {
            let base = row * uvStride
            for x in 0..<(uvWidth / 2) {
                let uVal = (32 + row * 19 + x * 31 + s * 17) & 0xFF
                let vVal = (224 - row * 23 - x * 11 + s * 41) & 0xFF
                uv[base + x * 2] = UInt8(uVal)
                uv[base + x * 2 + 1] = UInt8(vVal)
            }
        }
        return SyntheticNV12(width: width, height: height, yStride: yStride, uvStride: uvStride, y: y, uv: uv)
    }

    private struct ReferenceColor {
        let luma: [Int]
        let redV: [Int]
        let greenU: [Int]
        let greenV: [Int]
        let blueU: [Int]

        init(matrix: Int, full: Bool) {
            let params: [(Double, Double)] = [
                (0.299, 0.114),
                (0.2126, 0.0722),
                (0.2627, 0.0593)
            ]
            let (kr, kb) = params[matrix]
            let kg = 1.0 - kr - kb
            let ys = full ? 1.0 : 255.0 / 219.0
            let cs = full ? 1.0 : 255.0 / 224.0
            func fixed(_ v: Double) -> Int { Int(floor(v * 65536.0 + 0.5)) }
            var l = [Int](repeating: 0, count: 256)
            var rv = [Int](repeating: 0, count: 256)
            var gu = [Int](repeating: 0, count: 256)
            var gv = [Int](repeating: 0, count: 256)
            var bu = [Int](repeating: 0, count: 256)
            for i in 0..<256 {
                let c = Double(i - 128) * cs
                l[i] = fixed(Double(i - (full ? 0 : 16)) * ys)
                rv[i] = fixed(2.0 * (1.0 - kr) * c)
                bu[i] = fixed(2.0 * (1.0 - kb) * c)
                gu[i] = fixed(-2.0 * kb * (1.0 - kb) / kg * c)
                gv[i] = fixed(-2.0 * kr * (1.0 - kr) / kg * c)
            }
            luma = l; redV = rv; greenU = gu; greenV = gv; blueU = bu
        }

        @inline(__always)
        func rgb(_ y: Int, _ u: Int, _ v: Int) -> (Int, Int, Int) {
            @inline(__always)
            func clampByte(_ n: Int) -> Int {
                let shifted = (n + 32768) >> 16
                return shifted < 0 ? 0 : (shifted > 255 ? 255 : shifted)
            }
            let ly = luma[y]
            return (
                clampByte(ly + redV[v]),
                clampByte(ly + greenU[u] + greenV[v]),
                clampByte(ly + blueU[u])
            )
        }
    }

    private func referenceSpans(source: Int, target: Int) -> [(first: Int, weights: [Double])] {
        let scale = Double(source) / Double(target)
        var result: [(Int, [Double])] = []
        result.reserveCapacity(target)
        for i in 0..<target {
            let start = Double(i) * scale
            let end = min(Double(source), Double(i + 1) * scale)
            let first = Int(floor(start))
            let last = Int(ceil(end))
            var weights: [Double] = []
            weights.reserveCapacity(max(0, last - first))
            if first < last {
                for x in first..<last {
                    weights.append(max(0.0, min(end, Double(x + 1)) - max(start, Double(x))))
                }
            }
            result.append((first, weights))
        }
        return result
    }

    private func referenceNV12Area(nv12: SyntheticNV12, left: Int, top: Int, w: Int, h: Int,
                                   rotation: Int, matrix: Int, full: Bool, roi: [Double],
                                   ow: Int, oh: Int) -> [UInt8] {
        let transpose = rotation == 90 || rotation == 270
        let dw = transpose ? h : w
        let dh = transpose ? w : h
        let x0 = min(dw - 1, max(0, Int((roi[0] * Double(dw)).rounded(.toNearestOrEven))))
        let y0 = min(dh - 1, max(0, Int((roi[1] * Double(dh)).rounded(.toNearestOrEven))))
        let cw = min(dw, max(x0 + 1, Int(((roi[0] + roi[2]) * Double(dw)).rounded(.toNearestOrEven)))) - x0
        let ch = min(dh, max(y0 + 1, Int(((roi[1] + roi[3]) * Double(dh)).rounded(.toNearestOrEven)))) - y0
        let sw = transpose ? ch : cw
        let sh = transpose ? cw : ch
        let rw = transpose ? oh : ow
        let rh = transpose ? ow : oh
        let sx0 = rotation == 90 ? y0 : rotation == 180 ? w - x0 - cw : rotation == 270 ? w - y0 - ch : x0
        let sy0 = rotation == 90 ? h - x0 - cw : rotation == 180 ? h - y0 - ch : rotation == 270 ? x0 : y0

        let color = ReferenceColor(matrix: matrix, full: full)
        let columns = referenceSpans(source: sw, target: rw)
        let rows = referenceSpans(source: sh, target: rh)
        let denominator = (Double(sw) / Double(rw)) * (Double(sh) / Double(rh))
        var rgba = [UInt8](repeating: 0, count: ow * oh * 4)

        nv12.y.withUnsafeBufferPointer { yBuf in
            nv12.uv.withUnsafeBufferPointer { uvBuf in
                for row in 0..<rh {
                    let bSpan = rows[row]
                    for col in 0..<rw {
                        let aSpan = columns[col]
                        var sumR = 0.0, sumG = 0.0, sumB = 0.0
                        for iy in 0..<bSpan.weights.count {
                            let sy = top + sy0 + bSpan.first + iy
                            let wy = bSpan.weights[iy]
                            let yRow = sy * nv12.yStride
                            let uvRow = (sy / 2) * nv12.uvStride
                            for ix in 0..<aSpan.weights.count {
                                let sx = left + sx0 + aSpan.first + ix
                                let uvOff = uvRow + (sx / 2) * 2
                                let (r, g, b) = color.rgb(Int(yBuf[yRow + sx]), Int(uvBuf[uvOff]), Int(uvBuf[uvOff + 1]))
                                let weight = wy * aSpan.weights[ix]
                                sumR += Double(r) * weight
                                sumG += Double(g) * weight
                                sumB += Double(b) * weight
                            }
                        }
                        let dx = rotation == 90 ? ow - 1 - row : rotation == 180 ? ow - 1 - col : rotation == 270 ? row : col
                        let dy = rotation == 90 ? col : rotation == 180 ? oh - 1 - row : rotation == 270 ? oh - 1 - col : row
                        let offset = (dy * ow + dx) * 4
                        rgba[offset] = UInt8(min(255, max(0, Int((sumR / denominator).rounded(.toNearestOrEven)))))
                        rgba[offset + 1] = UInt8(min(255, max(0, Int((sumG / denominator).rounded(.toNearestOrEven)))))
                        rgba[offset + 2] = UInt8(min(255, max(0, Int((sumB / denominator).rounded(.toNearestOrEven)))))
                        rgba[offset + 3] = 255
                    }
                }
            }
        }
        return rgba
    }

    private func referenceNV12Letterbox(nv12: SyntheticNV12, left: Int, top: Int, w: Int, h: Int,
                                        rotation: Int, matrix: Int, full: Bool,
                                        geometry: NeuralImageGeometry, size: Int) -> [Float] {
        let color = ReferenceColor(matrix: matrix, full: full)
        func sample(_ ox: Int, _ oy: Int) -> (Int, Int, Int) {
            var sx = ox, sy = oy
            if rotation == 90 { sx = oy; sy = h - 1 - ox }
            else if rotation == 180 { sx = w - 1 - ox; sy = h - 1 - oy }
            else if rotation == 270 { sx = w - 1 - oy; sy = ox }
            sx += left; sy += top
            let uvOff = (sy / 2) * nv12.uvStride + (sx / 2) * 2
            return color.rgb(Int(nv12.y[sy * nv12.yStride + sx]), Int(nv12.uv[uvOff]), Int(nv12.uv[uvOff + 1]))
        }
        var rgb = [Float](repeating: 0, count: size * size * 3)
        let x0 = geometry.x, y0 = geometry.y, cw = geometry.cropWidth, ch = geometry.cropHeight
        let rw = geometry.resizedWidth, rh = geometry.resizedHeight, padX = geometry.left, padY = geometry.top
        for row in 0..<rh {
            for x in 0..<rw {
                let sx = min(Double(cw - 1), max(0.0, (Double(x) + 0.5) * Double(cw) / Double(rw) - 0.5))
                let sy = min(Double(ch - 1), max(0.0, (Double(row) + 0.5) * Double(ch) / Double(rh) - 0.5))
                let ix = Int(sx), iy = Int(sy)
                let dx = Float(sx - Double(ix)), dy = Float(sy - Double(iy))
                let a = sample(x0 + ix, y0 + iy)
                let b = sample(x0 + min(cw - 1, ix + 1), y0 + iy)
                let c = sample(x0 + ix, y0 + min(ch - 1, iy + 1))
                let d = sample(x0 + min(cw - 1, ix + 1), y0 + min(ch - 1, iy + 1))
                let omx = Float(1) - dx
                let omy = Float(1) - dy
                let dst = ((row + padY) * size + (x + padX)) * 3
                let rVal = (((Float(a.0) * omx) * omy + (Float(b.0) * dx) * omy) + (Float(c.0) * omx) * dy) + (Float(d.0) * dx) * dy
                let gVal = (((Float(a.1) * omx) * omy + (Float(b.1) * dx) * omy) + (Float(c.1) * omx) * dy) + (Float(d.1) * dx) * dy
                let bVal = (((Float(a.2) * omx) * omy + (Float(b.2) * dx) * omy) + (Float(c.2) * omx) * dy) + (Float(d.2) * dx) * dy
                rgb[dst] = min(255.0, max(0.0, rVal))
                rgb[dst + 1] = min(255.0, max(0.0, gVal))
                rgb[dst + 2] = min(255.0, max(0.0, bVal))
            }
        }
        return rgb
    }

    // MARK: - Reference Swift Visual Feature Extractor (Original vc_filters Logic)

    private final class ReferenceVisualFeatureExtractor {
        private var previous: [UInt8]?
        private let w = 192, h = 108
        private var diagonal: Double { hypot(Double(w), Double(h)) }

        func extract(_ rgba: [UInt8]) throws -> (features: [Float], gray: [UInt8]) {
            let n = w * h
            let filtered = NativeVisionKernels.filters(rgba: rgba, previous: previous, width: w, height: h)
            guard filtered.status == 0 else { throw AnalysisError.invalid("Reference vc_filters failed") }
            let gray = filtered.gray, hsv = filtered.hsv, edges = filtered.edges
            let laplacian = filtered.laplacian, gx = filtered.gradientX, gy = filtered.gradientY
            let flow = filtered.flow, shift = filtered.shift
            let pixels = gray.map(Float.init), saturation = (0..<n).map { Float(hsv[$0 * 3 + 1]) }
            let lumaMean = mean(pixels), lumaStd = std(pixels), lapVariance = pow(std(laplacian), 2)
            var values: [Float] = []
            func add(_ numbers: Double...) { values += numbers.map(Float.init) }
            func scaled(_ numbers: [Float], _ scale: Double) { values += numbers.map { Float(Double($0) * scale) } }
            add(lumaMean / 255, lumaStd / 255, mean(saturation) / 255, std(saturation) / 255,
                Double(edges.filter { $0 > 0 }.count) / Double(n), min(lapVariance / 2000, 5))
            scaled(grid(pixels), 1 / 255)
            let diff = (0..<n).map { i -> Float in previous.map { Float(abs(Int(gray[i]) - Int($0[i]))) } ?? 0 }
            add(mean(diff) / 255, std(diff) / 255, Double(FeatureMath.quantile(diff, 0.9) / 255),
                Double(diff.filter { $0 >= 18 }.count) / Double(n))
            scaled(grid(diff), 1 / 255)
            let focus = lapVariance / (lapVariance + 100)
            let dark = Double(pixels.filter { $0 <= 12 }.count) / Double(n)
            let bright = Double(pixels.filter { $0 >= 243 }.count) / Double(n)
            let lowTexture = Double((0..<n).filter { hypot(Double(gx[$0]), Double(gy[$0])) < 8 }.count) / Double(n)
            var occluded = 0
            for row in 0..<3 {
                for column in 0..<3 {
                    let cell = rect(pixels, row: row, column: column), m = mean(cell)
                    if (m <= 16 || m >= 239) && std(cell) <= 8 { occluded += 1 }
                }
            }
            let occlusion = Double(occluded) / 9
            let visibility = sqrt(max(0, focus * max(0, 1 - min(1, dark + bright)) * min(1, lumaStd / 255 / 0.12))) * (1 - occlusion)
            let shiftMagnitude = hypot(shift[0], shift[1]) / diagonal
            add(focus, 1 - focus, dark, bright, lowTexture, occlusion, visibility,
                shift[0] / Double(w), shift[1] / Double(h), shiftMagnitude, max(0, min(1, shift[2])))
            let flowX = (0..<n).map { flow[$0 * 2] }, flowY = (0..<n).map { flow[$0 * 2 + 1] }
            let magnitude = (0..<n).map { Float(hypot(Double(flowX[$0]), Double(flowY[$0]))) }
            let medianX = FeatureMath.quantile(flowX, 0.5), medianY = FeatureMath.quantile(flowY, 0.5)
            add(mean(magnitude) / diagonal, Double(FeatureMath.quantile(magnitude, 0.9)) / diagonal,
                Double(magnitude.filter { $0 >= 1 }.count) / Double(n), Double(medianX / Float(w)), Double(medianY / Float(h)))
            scaled(grid(magnitude), 1 / diagonal)
            var residual = [Float](repeating: 0, count: n), active = 0
            var vectorX = 0.0, vectorY = 0.0, activeMagnitude = 0.0
            for i in 0..<n {
                let x = Double(flowX[i] - medianX), y = Double(flowY[i] - medianY)
                residual[i] = Float(hypot(x, y))
                if residual[i] >= 1 { active += 1; vectorX += x; vectorY += y; activeMagnitude += Double(residual[i]) }
            }
            let residualGrid = grid(residual), total = residualGrid.reduce(0.0) { $0 + Double($1) }
            var entropy = 0.0
            if total > 1e-9 {
                for value in residualGrid {
                    let p = Double(value) / total
                    if p > 0 { entropy -= p * log(p) }
                }
                entropy /= log(9)
            }
            let geo = geometry(residual)
            let coherence = active > 0 ? hypot(vectorX / Double(active), vectorY / Double(active)) / max(activeMagnitude / Double(active), 1e-6) : 0
            let residualMean = mean(residual) / diagonal
            add(residualMean, Double(FeatureMath.quantile(residual, 0.9)) / diagonal,
                Double(active) / Double(n), Double(residualGrid.filter { $0 >= 0.75 }.count) / 9, entropy,
                geo[0], geo[1], geo[2], geo[3], coherence,
                residualMean * visibility * max(0, 1 - min(1, shiftMagnitude / 0.03)))
            scaled(residualGrid, 1 / diagonal)
            previous = gray
            return (values, gray)
        }

        private func mean(_ xs: [Float]) -> Double { xs.isEmpty ? 0 : xs.reduce(0.0) { $0 + Double($1) } / Double(xs.count) }
        private func std(_ xs: [Float]) -> Double {
            let m = mean(xs)
            return xs.isEmpty ? 0 : sqrt(xs.reduce(0.0) { $0 + pow(Double($1) - m, 2) } / Double(xs.count))
        }
        private func rect(_ xs: [Float], row: Int, column: Int) -> [Float] {
            let top = Int((Float(row * h) / 3).rounded()), bottom = Int((Float((row + 1) * h) / 3).rounded())
            let left = Int((Float(column * w) / 3).rounded()), right = Int((Float((column + 1) * w) / 3).rounded())
            return (top..<bottom).flatMap { Array(xs[($0 * w + left)..<($0 * w + right)]) }
        }
        private func grid(_ xs: [Float]) -> [Float] {
            (0..<9).map { Float(mean(rect(xs, row: $0 / 3, column: $0 % 3))) }
        }
        private func geometry(_ magnitude: [Float]) -> [Double] {
            var xWeights = [Double](repeating: 0, count: w), yWeights = [Double](repeating: 0, count: h), total = 0.0
            for y in 0..<h {
                for x in 0..<w {
                    let v = Double(magnitude[y * w + x])
                    if v < 0.5 { continue }
                    xWeights[x] += v; yWeights[y] += v; total += v
                }
            }
            if total <= 1e-9 { return [0.5, 0.5, 0, 0] }
            var cx = 0.0, cy = 0.0, vx = 0.0, vy = 0.0
            for x in 0..<w { cx += xWeights[x] * ((Double(x) + 0.5) / Double(w)) }
            for y in 0..<h { cy += yWeights[y] * ((Double(y) + 0.5) / Double(h)) }
            cx /= total; cy /= total
            for x in 0..<w { vx += xWeights[x] * pow((Double(x) + 0.5) / Double(w) - cx, 2) }
            for y in 0..<h { vy += yWeights[y] * pow((Double(y) + 0.5) / Double(h) - cy, 2) }
            return [cx, cy, sqrt(vx / total), sqrt(vy / total)]
        }
    }

    // MARK: - Deliverable 3a: vc_nv12_area Bit-Exact Parity

    func testNV12AreaIntegerAndFractionalFullHDBitExactAcrossRotations() {
        let nv12 = makeNV12(width: 1920, height: 1080, yPad: 32, uvPad: 32, seed: 7)
        let fullRoi = [0.0, 0.0, 1.0, 1.0]
        let cropRoi = [0.03, 0.12, 0.94, 0.86]

        for (idx, rotation) in [0, 90, 180, 270].enumerated() {
            let matrix = idx % 3
            let fullRange = (idx % 2) == 1
            let isTranspose = rotation == 90 || rotation == 270

            // Exact integer 10x10 scale (1920x1080 -> 192x108 in landscape, 108x192 in rotated portrait).
            let intW = isTranspose ? 108 : 192
            let intH = isTranspose ? 192 : 108
            let intOut = NativeVisionKernels.nv12Area(
                y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                sourceLeft: 0, sourceTop: 0, sourceWidth: 1920, sourceHeight: 1080,
                rotation: rotation, matrix: matrix, fullRange: fullRange, roi: fullRoi,
                outputWidth: intW, outputHeight: intH)
            XCTAssertEqual(intOut.status, 0)
            let intRef = referenceNV12Area(
                nv12: nv12, left: 0, top: 0, w: 1920, h: 1080,
                rotation: rotation, matrix: matrix, full: fullRange, roi: fullRoi,
                ow: intW, oh: intH)
            XCTAssertEqual(intOut.rgba, intRef, "Integer FullHD mismatch rot=\(rotation) mat=\(matrix) full=\(fullRange)")

            // Fractional scale 1920x1080 -> 256x144 (both full frame and cropped ROI).
            let fracOut = NativeVisionKernels.nv12Area(
                y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                sourceLeft: 0, sourceTop: 0, sourceWidth: 1920, sourceHeight: 1080,
                rotation: rotation, matrix: matrix, fullRange: fullRange, roi: cropRoi,
                outputWidth: 256, outputHeight: 144)
            XCTAssertEqual(fracOut.status, 0)
            let fracRef = referenceNV12Area(
                nv12: nv12, left: 0, top: 0, w: 1920, h: 1080,
                rotation: rotation, matrix: matrix, full: fullRange, roi: cropRoi,
                ow: 256, oh: 144)
            XCTAssertEqual(fracOut.rgba, fracRef, "Fractional FullHD ROI mismatch rot=\(rotation) mat=\(matrix) full=\(fullRange)")
        }
    }

    func testNV12AreaExhaustiveMatricesRangesCleanAperturesAndOddParities() {
        // Test odd/even clean apertures, odd/even integer scales (3x3, 4x5, 1x1), and fractional ROIs
        // across all 4 rotations x 3 color matrices x 2 ranges.
        let nv12 = makeNV12(width: 96, height: 72, yPad: 14, uvPad: 10, seed: 19)
        struct CaseConfig {
            let left: Int, top: Int, w: Int, h: Int
            let roi: [Double]
            let ow: Int, oh: Int
        }
        let cases: [CaseConfig] = [
            // Odd clean aperture + odd integer scale (3x3)
            CaseConfig(left: 5, top: 3, w: 72, h: 54, roi: [0, 0, 1, 1], ow: 24, oh: 18),
            // Even clean aperture + 1:1 integer scale
            CaseConfig(left: 4, top: 6, w: 32, h: 24, roi: [0, 0, 1, 1], ow: 32, oh: 24),
            // Odd clean aperture + fractional cropped ROI
            CaseConfig(left: 7, top: 5, w: 80, h: 60, roi: [0.07, 0.11, 0.81, 0.77], ow: 19, oh: 13),
            // Upscaling fractional path
            CaseConfig(left: 3, top: 1, w: 16, h: 12, roi: [0.1, 0.15, 0.75, 0.7], ow: 25, oh: 17)
        ]

        for rotation in [0, 90, 180, 270] {
            for matrix in 0...2 {
                for fullRange in [false, true] {
                    for (ci, cfg) in cases.enumerated() {
                        let out = NativeVisionKernels.nv12Area(
                            y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                            sourceLeft: cfg.left, sourceTop: cfg.top, sourceWidth: cfg.w, sourceHeight: cfg.h,
                            rotation: rotation, matrix: matrix, fullRange: fullRange, roi: cfg.roi,
                            outputWidth: cfg.ow, outputHeight: cfg.oh)
                        XCTAssertEqual(out.status, 0)
                        let ref = referenceNV12Area(
                            nv12: nv12, left: cfg.left, top: cfg.top, w: cfg.w, h: cfg.h,
                            rotation: rotation, matrix: matrix, full: fullRange, roi: cfg.roi,
                            ow: cfg.ow, oh: cfg.oh)
                        XCTAssertEqual(out.rgba, ref,
                                       "Mismatch case=\(ci) rot=\(rotation) mat=\(matrix) full=\(fullRange)")
                    }
                }
            }
        }
    }

    // MARK: - Deliverable 3b: vc_nv12_area_gray and vc_nv12_area_bgr Bit-Exact Parity

    func testNV12AreaGrayAndBGRMatchRGBAPathBitForBit() {
        let nv12 = makeNV12(width: 1920, height: 1080, yPad: 16, uvPad: 16, seed: 31)
        let rois: [[Double]] = [
            [0.0, 0.0, 1.0, 1.0],
            [0.03, 0.12, 0.94, 0.86]
        ]

        for (idx, rotation) in [0, 90, 180, 270].enumerated() {
            let matrix = idx % 3
            let fullRange = (idx % 2) == 0
            let left = idx == 0 ? 0 : 7
            let top = idx == 0 ? 0 : 5
            let srcW = 1920 - left * 2
            let srcH = 1080 - top * 2

            for roi in rois {
                // 192x108: compare vc_nv12_area_gray directly against vc_nv12_area + vc_serving_gray
                let rgba192 = NativeVisionKernels.nv12Area(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange, roi: roi,
                    outputWidth: 192, outputHeight: 108)
                XCTAssertEqual(rgba192.status, 0)

                let grayDirect = NativeVisionKernels.nv12AreaGray(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange, roi: roi,
                    outputWidth: 192, outputHeight: 108)
                XCTAssertEqual(grayDirect.status, 0)

                let servingGray = NativeVisionKernels.servingGray(rgba: rgba192.rgba)
                XCTAssertEqual(servingGray.status, 0)
                XCTAssertEqual(grayDirect.gray, servingGray.gray,
                               "vc_nv12_area_gray mismatch vs vc_serving_gray rot=\(rotation) roi=\(roi)")

                // 256x144: compare vc_nv12_area_bgr against vc_nv12_area RGBA->BGR
                // and vc_nv12_area_gray against OpenCV COLOR_RGBA2GRAY via vc_filters.
                let rgba256 = NativeVisionKernels.nv12Area(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange, roi: roi,
                    outputWidth: 256, outputHeight: 144)
                XCTAssertEqual(rgba256.status, 0)

                let bgrDirect = NativeVisionKernels.nv12AreaBGR(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange, roi: roi,
                    outputWidth: 256, outputHeight: 144)
                XCTAssertEqual(bgrDirect.status, 0)

                var expectedBGR = [UInt8](repeating: 0, count: 256 * 144 * 3)
                for p in 0..<(256 * 144) {
                    expectedBGR[p * 3] = rgba256.rgba[p * 4 + 2]
                    expectedBGR[p * 3 + 1] = rgba256.rgba[p * 4 + 1]
                    expectedBGR[p * 3 + 2] = rgba256.rgba[p * 4]
                }
                XCTAssertEqual(bgrDirect.bgr, expectedBGR,
                               "vc_nv12_area_bgr mismatch rot=\(rotation) roi=\(roi)")

                let gray256 = NativeVisionKernels.nv12AreaGray(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange, roi: roi,
                    outputWidth: 256, outputHeight: 144)
                XCTAssertEqual(gray256.status, 0)
                let opencvGray256 = NativeVisionKernels.filters(rgba: rgba256.rgba, previous: nil, width: 256, height: 144)
                XCTAssertEqual(opencvGray256.status, 0)
                XCTAssertEqual(gray256.gray, opencvGray256.gray,
                               "vc_nv12_area_gray 256x144 mismatch rot=\(rotation) roi=\(roi)")
            }
        }
    }

    // MARK: - Deliverable 3c: vc_nv12_letterbox & vc_nv12_neural_prepare Bit-Exact Parity

    func testNV12LetterboxAndNeuralPrepareMatchContractBitForBit() throws {
        let nv12 = makeNV12(width: 640, height: 360, yPad: 24, uvPad: 16, seed: 43)
        let rois: [[Double]] = [
            [0.0, 0.0, 1.0, 1.0],
            [0.03, 0.12, 0.94, 0.86],
            [0.15, 0.08, 0.55, 0.82]
        ]

        for (rIdx, rotation) in [0, 90, 180, 270].enumerated() {
            let matrix = rIdx % 3
            let fullRange = (rIdx % 2) == 1
            let left = rIdx * 3
            let top = rIdx * 2 + (rIdx % 2)
            let srcW = 640 - left - 8
            let srcH = 360 - top - 6

            for roi in rois {
                let geom = try NeuralRallyContract.geometry(width: srcW, height: srcH, rotation: rotation, roi: roi)
                let g8: [Int32] = [
                    Int32(geom.x), Int32(geom.y), Int32(geom.cropWidth), Int32(geom.cropHeight),
                    Int32(geom.resizedWidth), Int32(geom.resizedHeight), Int32(geom.left), Int32(geom.top)
                ]

                let letterbox = NativeVisionKernels.nv12Letterbox(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange,
                    geometry: g8, size: NeuralRallyContract.inputSize)
                XCTAssertEqual(letterbox.status, 0)

                // Verify optimized letterbox matches scalar reference bit-for-bit.
                let refLetterbox = referenceNV12Letterbox(
                    nv12: nv12, left: left, top: top, w: srcW, h: srcH,
                    rotation: rotation, matrix: matrix, full: fullRange,
                    geometry: geom, size: NeuralRallyContract.inputSize)
                XCTAssertEqual(letterbox.rgb.map(\.bitPattern), refLetterbox.map(\.bitPattern),
                               "vc_nv12_letterbox bit mismatch rot=\(rotation) roi=\(roi)")

                // Verify fused vc_nv12_neural_prepare matches letterbox -> normalizedCHW -> quality bit-for-bit.
                let expectedCHW = try NeuralRallyContract.normalizedCHW(rgb: letterbox.rgb)
                let expectedQuality = try NeuralRallyContract.quality(chw: expectedCHW, geometry: geom)

                let prepared = NativeVisionKernels.nv12NeuralPrepare(
                    y: nv12.y, yStride: nv12.yStride, uv: nv12.uv, uvStride: nv12.uvStride,
                    sourceLeft: left, sourceTop: top, sourceWidth: srcW, sourceHeight: srcH,
                    rotation: rotation, matrix: matrix, fullRange: fullRange,
                    geometry: g8, size: NeuralRallyContract.inputSize)
                XCTAssertEqual(prepared.status, 0)
                XCTAssertEqual(prepared.chw.map(\.bitPattern), expectedCHW.map(\.bitPattern),
                               "vc_nv12_neural_prepare CHW bit mismatch rot=\(rotation) roi=\(roi)")
                XCTAssertEqual(prepared.quality.map(\.bitPattern), expectedQuality.map(\.bitPattern),
                               "vc_nv12_neural_prepare quality bit mismatch rot=\(rotation) roi=\(roi)")
            }
        }
    }

    func testNV12NeuralPrepareSaturatedFullHDBitExact() throws {
        // Saturated white Full HD triggers bilinear 255.000015 clamping edge case.
        let y = [UInt8](repeating: 255, count: 1920 * 1080)
        let uv = [UInt8](repeating: 128, count: 1920 * 540)
        let geom = try NeuralRallyContract.geometry(width: 1920, height: 1080, rotation: 0, roi: [0, 0, 1, 1])
        let g8: [Int32] = [
            Int32(geom.x), Int32(geom.y), Int32(geom.cropWidth), Int32(geom.cropHeight),
            Int32(geom.resizedWidth), Int32(geom.resizedHeight), Int32(geom.left), Int32(geom.top)
        ]
        let letterbox = NativeVisionKernels.nv12Letterbox(
            y: y, yStride: 1920, uv: uv, uvStride: 1920,
            sourceLeft: 0, sourceTop: 0, sourceWidth: 1920, sourceHeight: 1080,
            rotation: 0, matrix: 0, fullRange: true, geometry: g8, size: 224)
        XCTAssertEqual(letterbox.status, 0)
        XCTAssertEqual(letterbox.rgb.max(), 255.0)

        let expectedCHW = try NeuralRallyContract.normalizedCHW(rgb: letterbox.rgb)
        let expectedQuality = try NeuralRallyContract.quality(chw: expectedCHW, geometry: geom)

        let prepared = NativeVisionKernels.nv12NeuralPrepare(
            y: y, yStride: 1920, uv: uv, uvStride: 1920,
            sourceLeft: 0, sourceTop: 0, sourceWidth: 1920, sourceHeight: 1080,
            rotation: 0, matrix: 0, fullRange: true, geometry: g8, size: 224)
        XCTAssertEqual(prepared.status, 0)
        XCTAssertEqual(prepared.chw.map(\.bitPattern), expectedCHW.map(\.bitPattern))
        XCTAssertEqual(prepared.quality.map(\.bitPattern), expectedQuality.map(\.bitPattern))
    }

    // MARK: - Deliverable 3d: VisualFeatureExtractor & VCVisualWorkspace Parity

    private func makeTexturedRGBA(width: Int = 192, height: Int = 108, shiftX: Int = 0, shiftY: Int = 0,
                                  localBlobX: Int = 60, localBlobY: Int = 40) -> [UInt8] {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let sx = x - shiftX
                let sy = y - shiftY
                // Textured background with court-like lines and varied color saturation.
                let wave = Int(64.0 + 48.0 * sin(Double(sx) * 0.14) * cos(Double(sy) * 0.17))
                let gridLine = ((sx % 19 == 0) || (sy % 17 == 0)) ? 85 : 0
                var r = min(255, max(0, wave + gridLine + ((sx * 3) & 63)))
                var g = min(255, max(0, 40 + ((sy * 5 + sx * 2) & 127) + (gridLine / 2)))
                var b = min(255, max(0, 210 - ((sx * 2 + sy * 3) & 127)))

                // Distinct moving local object to create non-uniform residual flow & geometry.
                let dx = x - localBlobX
                let dy = y - localBlobY
                if dx * dx + dy * dy <= 14 * 14 {
                    r = min(255, 230 - abs(dx) * 3)
                    g = min(255, 50 + abs(dy) * 5)
                    b = 30
                }

                let o = (y * width + x) * 4
                rgba[o] = UInt8(r)
                rgba[o + 1] = UInt8(g)
                rgba[o + 2] = UInt8(b)
                rgba[o + 3] = 255
            }
        }
        return rgba
    }

    private func makeOccludedRGBA(width: Int = 192, height: Int = 108) -> [UInt8] {
        // Top-left cell very dark (luma ~ 4, low std), bottom-right cell very bright (luma ~ 250, low std),
        // remaining cells textured so partial occlusion (2/9) and visibility are exercised.
        var rgba = makeTexturedRGBA(width: width, height: height, shiftX: 2, shiftY: -1, localBlobX: 96, localBlobY: 54)
        for y in 0..<36 {
            for x in 0..<64 {
                let o = (y * width + x) * 4
                let v = UInt8((x + y) % 5)
                rgba[o] = v; rgba[o + 1] = v; rgba[o + 2] = v; rgba[o + 3] = 255
            }
        }
        for y in 72..<108 {
            for x in 128..<192 {
                let o = (y * width + x) * 4
                let v = UInt8(248 + ((x + y) % 6))
                rgba[o] = v; rgba[o + 1] = v; rgba[o + 2] = v; rgba[o + 3] = 255
            }
        }
        return rgba
    }

    private func makeRGBSaturationStressRGBA(width: Int = 192, height: Int = 108) -> [UInt8] {
        // Pack diverse RGB triplets covering all vmax (0..255) and chroma spreads to stress sdivTable.
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            let vmax = i % 256
            let vmin = (i / 256) % (vmax + 1)
            let vmid = vmin + ((i * 37) % max(1, vmax - vmin + 1))
            let perm = i % 6
            let r, g, b: Int
            switch perm {
            case 0: (r, g, b) = (vmax, vmid, vmin)
            case 1: (r, g, b) = (vmid, vmax, vmin)
            case 2: (r, g, b) = (vmin, vmax, vmid)
            case 3: (r, g, b) = (vmin, vmid, vmax)
            case 4: (r, g, b) = (vmid, vmin, vmax)
            default: (r, g, b) = (vmax, vmin, vmid)
            }
            let o = i * 4
            rgba[o] = UInt8(r)
            rgba[o + 1] = UInt8(g)
            rgba[o + 2] = UInt8(b)
            rgba[o + 3] = 255
        }
        return rgba
    }

    private func assertFeaturesMatch(_ actual: [Float], _ expected: [Float], tolerance: Float = 1e-6, context: String) {
        XCTAssertEqual(actual.count, 73, context)
        XCTAssertEqual(expected.count, 73, context)
        for i in 0..<73 {
            XCTAssertTrue(actual[i].isFinite, "\(context) channel \(i) not finite")
            XCTAssertEqual(actual[i], expected[i], accuracy: tolerance,
                           "\(context) channel \(i) mismatch: actual=\(actual[i]) expected=\(expected[i])")
        }
    }

    func testVisualFeatureExtractorMatchesSwiftReferenceAcrossAllScenarios() throws {
        let frames: [(name: String, rgba: [UInt8])] = [
            ("frame0-initial", makeTexturedRGBA(shiftX: 0, shiftY: 0, localBlobX: 50, localBlobY: 40)),
            ("frame1-motion", makeTexturedRGBA(shiftX: 3, shiftY: -2, localBlobX: 72, localBlobY: 48)),
            ("frame2-high-motion", makeTexturedRGBA(shiftX: 9, shiftY: 5, localBlobX: 118, localBlobY: 66)),
            ("frame3-occluded", makeOccludedRGBA()),
            ("frame4-rgb-hsv-stress", makeRGBSaturationStressRGBA())
        ]

        let reference = ReferenceVisualFeatureExtractor()
        let sequential = VisualFeatureExtractor()
        let sequentialWithGray = VisualFeatureExtractor()
        let pairWorkspace = VisualFeatureExtractor()

        var previousGray: [UInt8]? = nil
        for frame in frames {
            let refResult = try reference.extract(frame.rgba)
            let seqFeatures = try sequential.extract(frame.rgba)
            let seqWithGray = try sequentialWithGray.extractWithGray(frame.rgba)
            let pairInstance = try pairWorkspace.extractPair(previousGray: previousGray, rgba: frame.rgba)
            let pairStatic = try VisualFeatureExtractor.extractPair(previousGray: previousGray, rgba: frame.rgba)

            assertFeaturesMatch(seqFeatures, refResult.features, context: "sequential \(frame.name)")
            assertFeaturesMatch(seqWithGray.features, refResult.features, context: "extractWithGray \(frame.name)")
            assertFeaturesMatch(pairInstance.features, refResult.features, context: "pairInstance \(frame.name)")
            assertFeaturesMatch(pairStatic.features, refResult.features, context: "pairStatic \(frame.name)")

            // All native variants must be bit-identical to each other and match OpenCV gray bytes exactly.
            XCTAssertEqual(seqFeatures.map(\.bitPattern), seqWithGray.features.map(\.bitPattern), frame.name)
            XCTAssertEqual(seqFeatures.map(\.bitPattern), pairInstance.features.map(\.bitPattern), frame.name)
            XCTAssertEqual(seqFeatures.map(\.bitPattern), pairStatic.features.map(\.bitPattern), frame.name)
            XCTAssertEqual(seqWithGray.gray, refResult.gray, "gray bytes mismatch \(frame.name)")
            XCTAssertEqual(pairInstance.gray, refResult.gray, "pair gray bytes mismatch \(frame.name)")
            XCTAssertEqual(pairStatic.gray, refResult.gray, "static pair gray bytes mismatch \(frame.name)")

            previousGray = seqWithGray.gray
        }

        // Verify occluded frame actually exercised occlusion > 0.
        let occludedRef = ReferenceVisualFeatureExtractor()
        let occludedOut = try occludedRef.extract(frames[3].rgba)
        XCTAssertGreaterThan(occludedOut.features[33], 0.0, "Expected non-zero occlusion fraction")

        // Verify reset() restores frame-0 behavior and stateless extractPair does NOT clobber workspace state.
        sequentialWithGray.reset()
        let afterReset = try sequentialWithGray.extractWithGray(frames[0].rgba)
        let freshFrame0 = try VisualFeatureExtractor.extractPair(previousGray: nil, rgba: frames[0].rgba)
        XCTAssertEqual(afterReset.features.map(\.bitPattern), freshFrame0.features.map(\.bitPattern))

        // Calling stateless extractPair with nil previousGray must not erase sequentialWithGray's stored frame 0!
        _ = try sequentialWithGray.extractPair(previousGray: nil, rgba: frames[4].rgba)
        let afterStatelessPair = try sequentialWithGray.extract(frames[1].rgba)
        let expectedFrame1 = try VisualFeatureExtractor.extractPair(previousGray: afterReset.gray, rgba: frames[1].rgba)
        XCTAssertEqual(afterStatelessPair.map(\.bitPattern), expectedFrame1.features.map(\.bitPattern),
                       "extractPair must not mutate workspace sequential prevGray")
    }
}
