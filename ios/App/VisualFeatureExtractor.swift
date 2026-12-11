import Foundation

/// Android's 73-channel schema and reductions, backed by the same OpenCV 4.12 primitives
/// inside a reusable native C++ workspace.
final class VisualFeatureExtractor {
    static let width = 192
    static let height = 108
    static let featureCount = 73

    private let w = VisualFeatureExtractor.width
    private let h = VisualFeatureExtractor.height
    private let workspace: UnsafeMutableRawPointer?

    init() {
        workspace = vc_visual_workspace_create(Int32(VisualFeatureExtractor.width), Int32(VisualFeatureExtractor.height))
    }

    deinit {
        if let workspace {
            vc_visual_workspace_destroy(workspace)
        }
    }

    func reset() {
        if let workspace {
            vc_visual_workspace_reset(workspace)
        }
    }

    func extract(_ rgba: [UInt8]) throws -> [Float] {
        let n = w * h
        guard rgba.count == n * 4 else { throw AnalysisError.invalid("Expected 192×108 RGBA") }
        guard let workspace else { throw AnalysisError.invalid("OpenCV visual workspace unavailable") }
        var values = [Float](repeating: 0, count: Self.featureCount)
        let status = vc_visual_extract(workspace, rgba, Int32(w), Int32(h), nil, &values)
        guard status == 0 else { throw AnalysisError.invalid("OpenCV visual extraction failed") }
        guard values.count == Self.featureCount, values.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Visual signature or values invalid")
        }
        return values
    }

    func extractWithGray(_ rgba: [UInt8]) throws -> (features: [Float], gray: [UInt8]) {
        let n = w * h
        guard rgba.count == n * 4 else { throw AnalysisError.invalid("Expected 192×108 RGBA") }
        guard let workspace else { throw AnalysisError.invalid("OpenCV visual workspace unavailable") }
        var values = [Float](repeating: 0, count: Self.featureCount)
        var gray = [UInt8](repeating: 0, count: n)
        let status = vc_visual_extract(workspace, rgba, Int32(w), Int32(h), &gray, &values)
        guard status == 0 else { throw AnalysisError.invalid("OpenCV visual extraction failed") }
        guard values.count == Self.featureCount, values.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Visual signature or values invalid")
        }
        return (values, gray)
    }

    /// Stateless pair extraction reusing this instance's workspace buffers without
    /// modifying its sequential previous-frame state.
    func extractPair(previousGray: [UInt8]?, rgba: [UInt8]) throws -> (features: [Float], gray: [UInt8]) {
        let n = w * h
        guard rgba.count == n * 4 else { throw AnalysisError.invalid("Expected 192×108 RGBA") }
        guard let workspace else { throw AnalysisError.invalid("OpenCV visual workspace unavailable") }
        var values = [Float](repeating: 0, count: Self.featureCount)
        var gray = [UInt8](repeating: 0, count: n)
        let status: Int32
        if let previousGray {
            guard previousGray.count == n else { throw AnalysisError.invalid("Expected 192×108 previous gray") }
            status = previousGray.withUnsafeBufferPointer { prev in
                vc_visual_extract_pair(workspace, prev.baseAddress, rgba, Int32(w), Int32(h), &gray, &values)
            }
        } else {
            status = vc_visual_extract_pair(workspace, nil, rgba, Int32(w), Int32(h), &gray, &values)
        }
        guard status == 0 else { throw AnalysisError.invalid("OpenCV visual extraction failed") }
        guard values.count == Self.featureCount, values.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Visual signature or values invalid")
        }
        return (values, gray)
    }

    static func extractPair(previousGray: [UInt8]?, rgba: [UInt8]) throws -> (features: [Float], gray: [UInt8]) {
        let extractor = VisualFeatureExtractor()
        return try extractor.extractPair(previousGray: previousGray, rgba: rgba)
    }
}

/// Internal Swift wrappers over the C vision bridges so hosted test targets (which
/// import VolleySplice without repeating the bridging header) can test them directly.
enum NativeVisionKernels {
    static func nv12Area(y: [UInt8], yStride: Int, uv: [UInt8], uvStride: Int,
                         sourceLeft: Int, sourceTop: Int, sourceWidth: Int, sourceHeight: Int,
                         rotation: Int, matrix: Int, fullRange: Bool, roi: [Double],
                         outputWidth: Int, outputHeight: Int) -> (status: Int32, rgba: [UInt8]) {
        var rgba = [UInt8](repeating: 0, count: max(0, outputWidth) * max(0, outputHeight) * 4)
        let status = vc_nv12_area(y, Int32(yStride), uv, Int32(uvStride),
                                  Int32(sourceLeft), Int32(sourceTop), Int32(sourceWidth), Int32(sourceHeight),
                                  Int32(rotation), Int32(matrix), fullRange ? 1 : 0, roi,
                                  Int32(outputWidth), Int32(outputHeight), &rgba)
        return (status, rgba)
    }

    static func nv12AreaGray(y: [UInt8], yStride: Int, uv: [UInt8], uvStride: Int,
                             sourceLeft: Int, sourceTop: Int, sourceWidth: Int, sourceHeight: Int,
                             rotation: Int, matrix: Int, fullRange: Bool, roi: [Double],
                             outputWidth: Int, outputHeight: Int) -> (status: Int32, gray: [UInt8]) {
        var gray = [UInt8](repeating: 0, count: max(0, outputWidth) * max(0, outputHeight))
        let status = vc_nv12_area_gray(y, Int32(yStride), uv, Int32(uvStride),
                                       Int32(sourceLeft), Int32(sourceTop), Int32(sourceWidth), Int32(sourceHeight),
                                       Int32(rotation), Int32(matrix), fullRange ? 1 : 0, roi,
                                       Int32(outputWidth), Int32(outputHeight), &gray)
        return (status, gray)
    }

    static func nv12AreaBGR(y: [UInt8], yStride: Int, uv: [UInt8], uvStride: Int,
                            sourceLeft: Int, sourceTop: Int, sourceWidth: Int, sourceHeight: Int,
                            rotation: Int, matrix: Int, fullRange: Bool, roi: [Double],
                            outputWidth: Int, outputHeight: Int) -> (status: Int32, bgr: [UInt8]) {
        var bgr = [UInt8](repeating: 0, count: max(0, outputWidth) * max(0, outputHeight) * 3)
        let status = vc_nv12_area_bgr(y, Int32(yStride), uv, Int32(uvStride),
                                      Int32(sourceLeft), Int32(sourceTop), Int32(sourceWidth), Int32(sourceHeight),
                                      Int32(rotation), Int32(matrix), fullRange ? 1 : 0, roi,
                                      Int32(outputWidth), Int32(outputHeight), &bgr)
        return (status, bgr)
    }

    static func nv12Letterbox(y: [UInt8], yStride: Int, uv: [UInt8], uvStride: Int,
                              sourceLeft: Int, sourceTop: Int, sourceWidth: Int, sourceHeight: Int,
                              rotation: Int, matrix: Int, fullRange: Bool,
                              geometry: [Int32], size: Int) -> (status: Int32, rgb: [Float]) {
        var rgb = [Float](repeating: 0, count: max(0, size) * max(0, size) * 3)
        let status = vc_nv12_letterbox(y, Int32(yStride), uv, Int32(uvStride),
                                       Int32(sourceLeft), Int32(sourceTop), Int32(sourceWidth), Int32(sourceHeight),
                                       Int32(rotation), Int32(matrix), fullRange ? 1 : 0,
                                       geometry, Int32(size), &rgb)
        return (status, rgb)
    }

    static func nv12NeuralPrepare(y: [UInt8], yStride: Int, uv: [UInt8], uvStride: Int,
                                  sourceLeft: Int, sourceTop: Int, sourceWidth: Int, sourceHeight: Int,
                                  rotation: Int, matrix: Int, fullRange: Bool,
                                  geometry: [Int32], size: Int) -> (status: Int32, chw: [Float], quality: [Float]) {
        var chw = [Float](repeating: 0, count: max(0, size) * max(0, size) * 3)
        var quality = [Float](repeating: 0, count: 6)
        let status = vc_nv12_neural_prepare(y, Int32(yStride), uv, Int32(uvStride),
                                            Int32(sourceLeft), Int32(sourceTop), Int32(sourceWidth), Int32(sourceHeight),
                                            Int32(rotation), Int32(matrix), fullRange ? 1 : 0,
                                            geometry, Int32(size), &chw, &quality)
        return (status, chw, quality)
    }

    static func servingGray(rgba: [UInt8]) -> (status: Int32, gray: [UInt8]) {
        var gray = [UInt8](repeating: 0, count: 192 * 108)
        let status = vc_serving_gray(rgba, &gray)
        return (status, gray)
    }

    static func filters(rgba: [UInt8], previous: [UInt8]?, width: Int, height: Int)
        -> (status: Int32, gray: [UInt8], hsv: [UInt8], edges: [UInt8],
            laplacian: [Float], gradientX: [Float], gradientY: [Float],
            flow: [Float], shift: [Double]) {
        let n = max(0, width) * max(0, height)
        var gray = [UInt8](repeating: 0, count: n)
        var hsv = [UInt8](repeating: 0, count: n * 3)
        var edges = [UInt8](repeating: 0, count: n)
        var laplacian = [Float](repeating: 0, count: n)
        var gx = [Float](repeating: 0, count: n)
        var gy = [Float](repeating: 0, count: n)
        var flow = [Float](repeating: 0, count: n * 2)
        var shift = [Double](repeating: 0, count: 3)
        let status: Int32
        if let previous {
            status = previous.withUnsafeBufferPointer { prev in
                vc_filters(rgba, prev.baseAddress, Int32(width), Int32(height),
                           &gray, &hsv, &edges, &laplacian, &gx, &gy, &flow, &shift)
            }
        } else {
            status = vc_filters(rgba, nil, Int32(width), Int32(height),
                                &gray, &hsv, &edges, &laplacian, &gx, &gy, &flow, &shift)
        }
        return (status, gray, hsv, edges, laplacian, gx, gy, flow, shift)
    }
}
