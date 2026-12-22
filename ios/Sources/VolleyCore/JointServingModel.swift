import Foundation

/// Two calibrated player-and-ball classifiers. Each one ranks every start in the recording.
public enum JointServingModel {
    public static let modelID = "serving-side-joint-v1"
    public static let modelFingerprint = "262ec12c495dbb41e811f0fc7f668e9c74447bacbf4f754387d25728fe4dd141"
    public static let featureVersion = "serving-side-player-ball-2hz-10hz-v1"
    public static let rawColumns = JointFormation.width + 2 * JointTrajectory.width
    static let primaryCutoff = 0.8525897879388634
    static let fallbackCutoff = 0.8713402639200895
    private static let modelColumns = 2 * (JointFormation.width + JointTrajectory.width)

    public struct Prediction: Sendable {
        public let rawFeatures: [Double]
        public let near: [Double]
        public let accepted: [Bool]
    }

    public static func predict(
        people: [PlayerSwitch.Person], sampleCount: Int, gridStart: Double,
        starts: [Double], peaks: [Int: [Float]], start: Double, end: Double,
        primary: Data, fallback: Data, cancelled: () -> Bool = { false }
    ) throws -> Prediction {
        if cancelled() { throw CancellationError() }
        guard !starts.isEmpty else { return Prediction(rawFeatures: [], near: [], accepted: []) }
        let formation = try JointFormation.rows(people, starts: starts, sampleCount: sampleCount,
                                                gridStart: gridStart, start: start, end: end, cancelled: cancelled)
        var raw = [Double]()
        raw.reserveCapacity(starts.count * rawColumns)
        for (i, anchor) in starts.enumerated() {
            if cancelled() { throw CancellationError() }
            raw.append(contentsOf: formation[i])
            for window in [JointTrajectory.primary, .fallback] {
                raw.append(contentsOf: try window.row(anchor: anchor, peaks: peaks, start: start, end: end))
            }
        }
        return try score(raw: raw, primary: primary, fallback: fallback, cancelled: cancelled)
    }

    private struct Head {
        let intercept: Double
        let mean: [Double], scale: [Double], weights: [Double]

        init(_ data: Data) throws {
            let width = JointServingModel.modelColumns
            let count = 1 + 3 * width
            guard data.count == count * 8 else { throw AnalysisError.invalid("Invalid joint serving model size") }
            let parameters: [Double] = data.withUnsafeBytes { bytes in
                (0..<count).map { i in
                    let bits = bytes.loadUnaligned(fromByteOffset: i * 8, as: UInt64.self)
                    return Double(bitPattern: UInt64(bigEndian: bits))
                }
            }
            intercept = parameters[0]
            mean = Array(parameters[1...width])
            scale = Array(parameters[(width + 1)...(width * 2)])
            weights = Array(parameters[(2 * width + 1)...])
            guard parameters.allSatisfy(\.isFinite), scale.allSatisfy({ $0 > 0 }) else {
                throw AnalysisError.invalid("Invalid joint serving model parameters")
            }
        }

        private func term(_ column: Int, _ value: Double) -> Double {
            min(4, max(-4, (value - mean[column]) / scale[column])) * weights[column]
        }

        func predict(_ raw: [Double], ballOffset: Int, cancelled: () -> Bool) throws -> [Double] {
            let stride = JointServingModel.rawColumns
            var sums = [Double](repeating: intercept, count: raw.count / stride)
            var sorted = [Double](repeating: 0, count: sums.count)
            func addBlock(_ rawOffset: Int, _ modelOffset: Int, _ width: Int) throws {
                for k in 0..<width {
                    if cancelled() { throw CancellationError() }
                    let column = modelOffset + k, first = rawOffset + k
                    for i in sorted.indices { sorted[i] = raw[i * stride + first] }
                    sorted.sort()
                    for i in sums.indices {
                        let value = raw[i * stride + first]
                        let rank = JointServingModel.midrank(sorted, value)
                        sums[i] += term(column, value) + term(column + width, rank)
                    }
                }
            }
            try addBlock(0, 0, JointFormation.width)
            try addBlock(ballOffset, 2 * JointFormation.width, JointTrajectory.width)
            return sums.map { 1 / (1 + exp(-$0)) }
        }
    }

    /// Centered rank is (one-based midrank − 0.5) / N − 0.5, including ties and singleton rows.
    static func midrank(_ sorted: [Double], _ value: Double) -> Double {
        var low = 0, high = sorted.count
        while low < high {
            let mid = (low + high) / 2
            if sorted[mid] < value { low = mid + 1 } else { high = mid }
        }
        let first = low
        high = sorted.count
        while low < high {
            let mid = (low + high) / 2
            if sorted[mid] <= value { low = mid + 1 } else { high = mid }
        }
        return Double(first + low) * 0.5 / Double(sorted.count) - 0.5
    }

    static func score(raw: [Double], primary: Data, fallback: Data,
                      cancelled: () -> Bool = { false }) throws -> Prediction {
        guard raw.count % rawColumns == 0, raw.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Invalid joint serving feature matrix")
        }
        let a = try Head(primary).predict(raw, ballOffset: JointFormation.width, cancelled: cancelled)
        let b = try Head(fallback).predict(raw, ballOffset: JointFormation.width + JointTrajectory.width, cancelled: cancelled)
        return combine(raw: raw, primary: a, fallback: b)
    }

    static func combine(raw: [Double], primary: [Double], fallback: [Double]) -> Prediction {
        var near = primary
        var accepted = [Bool](repeating: false, count: primary.count)
        for i in primary.indices {
            let a = primary[i], b = fallback[i]
            if max(a, 1 - a) >= primaryCutoff {
                accepted[i] = true
            } else if max(b, 1 - b) >= fallbackCutoff {
                accepted[i] = true
                near[i] = b
            }
        }
        return Prediction(rawFeatures: raw, near: near, accepted: accepted)
    }
}
