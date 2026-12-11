import Foundation

/// SIDE-SWITCH-UNION34-V1's 22 visual columns. Uses a reusable per-worker C++ workspace
/// for court remap/alignment/color conversion, 7-frame sorting-network median/motion,
/// single-pass 5-region histograms, and bounded player proposal palettes.
enum SideSwitchFeatureExtractor {
    static let width = 256, height = 144
    private static let size = width * height
    static var defaultWorkerCount: Int { min(4, max(1, ProcessInfo.processInfo.activeProcessorCount)) }

    struct CourtGeometry: Codable, Equatable { var netYRatio: Double, confidence: Double }

    private final class BatchState: @unchecked Sendable {
        private let lock = NSLock()
        private var nextIndex = 0
        private var error: Error?
        private let count: Int
        init(count: Int) { self.count = count }
        func claimNext() -> Int? {
            lock.lock()
            defer { lock.unlock() }
            if error != nil || nextIndex >= count { return nil }
            let current = nextIndex
            nextIndex += 1
            return current
        }
        func recordError(_ newError: Error) {
            lock.lock()
            defer { lock.unlock() }
            if error == nil { error = newError }
        }
        var firstError: Error? {
            lock.lock()
            defer { lock.unlock() }
            return error
        }
    }

    private final class ProgressGate: @unchecked Sendable {
        private let lock = NSLock()
        private var completed = 0
        private let total: Int
        init(total: Int) { self.total = total }
        func advance(_ report: (Double, String) -> Void) {
            lock.lock()
            completed += 1
            let done = completed
            report(Double(done) / Double(total), "Comparing team sides · \(done)/\(total)")
            lock.unlock()
        }
    }

    /// Per-worker reusable native workspace. Not thread-safe; own one instance per worker thread.
    final class Workspace {
        private let handle: UnsafeMutableRawPointer

        init() throws {
            guard let ptr = vc_switch_workspace_create() else {
                throw AnalysisError.invalid("Side-switch workspace allocation failed")
            }
            handle = ptr
        }

        deinit {
            vc_switch_workspace_destroy(handle)
        }

        func netLine(_ frame: [UInt8]) throws -> (Double, Double)? {
            guard frame.count == SideSwitchFeatureExtractor.size * 3 else {
                throw AnalysisError.invalid("Invalid side-switch calibration frame")
            }
            var pair = [Double](repeating: 0, count: 2)
            let status = frame.withUnsafeBufferPointer { buffer in
                vc_switch_net_line_ws(handle, buffer.baseAddress, &pair)
            }
            if status < 0 { throw AnalysisError.invalid("Side-switch Hough calibration failed") }
            return status > 0 ? (pair[0], pair[1]) : nil
        }

        func extract(beforeFrames: [[UInt8]], afterFrames: [[UInt8]], geometry: CourtGeometry) throws -> [Double] {
            var output = [Double](repeating: 0, count: 22)
            try output.withUnsafeMutableBufferPointer { buffer in
                try extractInto(beforeFrames: beforeFrames, afterFrames: afterFrames,
                                geometry: geometry, destination: buffer.baseAddress!)
            }
            guard output.count == 22, output.allSatisfy(\.isFinite) else {
                throw AnalysisError.invalid("Side-switch visual feature contract failed")
            }
            return output
        }

        fileprivate func extractInto(
            beforeFrames: [[UInt8]],
            afterFrames: [[UInt8]],
            geometry: CourtGeometry,
            destination: UnsafeMutablePointer<Double>
        ) throws {
            let expectedBytes = SideSwitchFeatureExtractor.size * 3
            guard beforeFrames.count == 7, afterFrames.count == 7,
                  beforeFrames.allSatisfy({ $0.count == expectedBytes }),
                  afterFrames.allSatisfy({ $0.count == expectedBytes }),
                  geometry.netYRatio.isFinite else {
                throw AnalysisError.invalid("Side-switch requires seven 256x144 BGR frames per window")
            }
            try Task.checkCancellation()
            var beforePtrs = [UnsafePointer<UInt8>?](repeating: nil, count: 7)
            var afterPtrs = [UnsafePointer<UInt8>?](repeating: nil, count: 7)
            let status: Int32 = SideSwitchFeatureExtractor.withFramePointers(beforeFrames, index: 0, pointers: &beforePtrs) { bBase in
                SideSwitchFeatureExtractor.withFramePointers(afterFrames, index: 0, pointers: &afterPtrs) { aBase in
                    vc_switch_extract_ws(handle, bBase, aBase, geometry.netYRatio, destination)
                }
            }
            guard status == 0 else {
                throw AnalysisError.invalid("Side-switch visual feature contract failed")
            }
        }
    }

    private static func withFramePointers<R>(
        _ frames: [[UInt8]],
        index: Int,
        pointers: inout [UnsafePointer<UInt8>?],
        body: (UnsafePointer<UnsafePointer<UInt8>?>?) throws -> R
    ) rethrows -> R {
        if index == frames.count {
            return try pointers.withUnsafeBufferPointer { try body($0.baseAddress) }
        }
        return try frames[index].withUnsafeBufferPointer { buffer in
            pointers[index] = buffer.baseAddress
            return try withFramePointers(frames, index: index + 1, pointers: &pointers, body: body)
        }
    }

    static func visualFeatures(plan: SideSwitchInference.FramePlan, duration: Double, bgrByTime: [Double: [UInt8]],
                               progress: (Double, String) -> Void = { _, _ in }) throws -> [Double] {
        try visualFeatures(plan: plan, duration: duration, bgrByTime: bgrByTime,
                           workerCount: defaultWorkerCount, progress: progress)
    }

    static func visualFeatures(plan: SideSwitchInference.FramePlan, duration: Double, bgrByTime: [Double: [UInt8]],
                               workerCount: Int,
                               progress: (Double, String) -> Void = { _, _ in }) throws -> [Double] {
        if plan.candidates.isEmpty { return [] }
        try Task.checkCancellation()

        func frame(_ time: Double) throws -> [UInt8] {
            let clamped = min(max(time, 0), max(duration - 0.01, 0))
            guard let value = bgrByTime[clamped], value.count == size * 3 else {
                throw AnalysisError.invalid("Missing 256x144 side-switch BGR frame at \(clamped)")
            }
            return value
        }

        let calibrationFrames = try plan.calibrationTimes.map(frame)
        let geometry = try estimateCourtGeometry(calibrationFrames, workerCount: workerCount)

        var candidateFrames: [(before: [[UInt8]], after: [[UInt8]])] = []
        candidateFrames.reserveCapacity(plan.candidates.count)
        for candidate in plan.candidates {
            let times = SideSwitchInference.candidateSampleTimes(candidate)
            let before = try times.prefix(7).map(frame)
            let after = try times.suffix(7).map(frame)
            candidateFrames.append((before: before, after: after))
        }

        var result = [Double](repeating: 0, count: plan.candidates.count * 22)
        let workers = min(max(1, workerCount), plan.candidates.count)

        if workers == 1 {
            let workspace = try Workspace()
            try result.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return }
                for index in candidateFrames.indices {
                    try Task.checkCancellation()
                    try workspace.extractInto(
                        beforeFrames: candidateFrames[index].before,
                        afterFrames: candidateFrames[index].after,
                        geometry: geometry,
                        destination: base.advanced(by: index * 22)
                    )
                    progress(Double(index + 1) / Double(plan.candidates.count),
                             "Comparing team sides · \(index + 1)/\(plan.candidates.count)")
                }
            }
            guard result.count == plan.candidates.count * 22, result.allSatisfy(\.isFinite) else {
                throw AnalysisError.invalid("Side-switch visual feature contract failed")
            }
            return result
        }

        let state = BatchState(count: plan.candidates.count)
        let progressGate = ProgressGate(total: plan.candidates.count)
        result.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            DispatchQueue.concurrentPerform(iterations: workers) { _ in
                let workspace: Workspace
                do {
                    workspace = try Workspace()
                } catch {
                    state.recordError(error)
                    return
                }
                while let index = state.claimNext() {
                    if Task.isCancelled {
                        state.recordError(CancellationError())
                        return
                    }
                    do {
                        try workspace.extractInto(
                            beforeFrames: candidateFrames[index].before,
                            afterFrames: candidateFrames[index].after,
                            geometry: geometry,
                            destination: base.advanced(by: index * 22)
                        )
                        if Task.isCancelled {
                            state.recordError(CancellationError())
                            return
                        }
                        progressGate.advance(progress)
                    } catch {
                        state.recordError(error)
                        return
                    }
                }
            }
        }
        if let error = state.firstError { throw error }
        try Task.checkCancellation()
        guard result.count == plan.candidates.count * 22, result.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Side-switch visual feature contract failed")
        }
        return result
    }

    static func evaluate(input: SideSwitchAnalysisInput, plan: SideSwitchInference.FramePlan, duration: Double,
                         bgrByTime: [Double: [UInt8]], runner: SideSwitchInference,
                         progress: (Double, String) -> Void = { _, _ in }) throws -> SideSwitchOutput {
        let visual = try visualFeatures(plan: plan, duration: duration, bgrByTime: bgrByTime, progress: progress)
        return try runner.evaluate(input: input, plan: plan, visualFeatures: visual)
    }

    static func estimateCourtGeometry(_ frames: [[UInt8]]) throws -> CourtGeometry {
        try estimateCourtGeometry(frames, workerCount: defaultWorkerCount)
    }

    static func estimateCourtGeometry(_ frames: [[UInt8]], workerCount: Int) throws -> CourtGeometry {
        try Task.checkCancellation()
        for frame in frames {
            guard frame.count == size * 3 else {
                throw AnalysisError.invalid("Invalid side-switch calibration frame")
            }
        }
        if frames.isEmpty { return CourtGeometry(netYRatio: 0.5, confidence: 0) }

        var perFrame = [(Double, Double)?](repeating: nil, count: frames.count)
        let workers = min(max(1, workerCount), frames.count)

        if workers == 1 {
            let workspace = try Workspace()
            for index in frames.indices {
                try Task.checkCancellation()
                perFrame[index] = try workspace.netLine(frames[index])
            }
        } else {
            let state = BatchState(count: frames.count)
            perFrame.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return }
                DispatchQueue.concurrentPerform(iterations: workers) { _ in
                    let workspace: Workspace
                    do {
                        workspace = try Workspace()
                    } catch {
                        state.recordError(error)
                        return
                    }
                    while let index = state.claimNext() {
                        if Task.isCancelled {
                            state.recordError(CancellationError())
                            return
                        }
                        do {
                            base[index] = try workspace.netLine(frames[index])
                        } catch {
                            state.recordError(error)
                            return
                        }
                    }
                }
            }
            if let error = state.firstError { throw error }
            try Task.checkCancellation()
        }

        let candidates = perFrame.compactMap { $0 }
        if candidates.isEmpty { return CourtGeometry(netYRatio: 0.5, confidence: 0) }
        let positions = candidates.map { $0.0 }
        var center = quantile(positions, 0.5)
        let initialCenter = center, deviations = positions.map { abs($0 - initialCenter) }
        let cutoff = max(0.035, quantile(deviations, 0.5) * 2.5)
        var weighted = 0.0, weight = 0.0
        for i in candidates.indices where deviations[i] <= cutoff {
            weighted += candidates[i].0 * candidates[i].1
            weight += candidates[i].1
        }
        if weight > 0 { center = weighted / weight }
        let median = quantile(positions, 0.5), dispersion = quantile(positions.map { abs($0 - median) }, 0.5)
        return CourtGeometry(
            netYRatio: min(max(center, 0.25), 0.68),
            confidence: min(max(Double(candidates.count) / Double(frames.count) * max(0, 1 - dispersion / 0.1), 0), 1)
        )
    }

    static func extract(beforeFrames: [[UInt8]], afterFrames: [[UInt8]], geometry: CourtGeometry) throws -> [Double] {
        let workspace = try Workspace()
        return try workspace.extract(beforeFrames: beforeFrames, afterFrames: afterFrames, geometry: geometry)
    }

    static func primitiveNetLine(_ frame: [UInt8]) throws -> (Double, Double)? {
        guard frame.count == size * 3 else {
            throw AnalysisError.invalid("Invalid side-switch calibration frame")
        }
        var pair = [Double](repeating: 0, count: 2)
        let status = vc_switch_net_line(frame, &pair)
        if status < 0 { throw AnalysisError.invalid("Side-switch Hough calibration failed") }
        return status > 0 ? (pair[0], pair[1]) : nil
    }

    static func primitivePrepare(
        _ frames: [[UInt8]],
        netYRatio: Double
    ) throws -> (gray: [[UInt8]], hsv: [[UInt8]], maxShift: Double, minResponse: Double) {
        guard frames.count == 7, frames.allSatisfy({ $0.count == size * 3 }), netYRatio.isFinite else {
            throw AnalysisError.invalid("Side-switch requires seven 256x144 BGR frames per window")
        }
        let packed = frames.flatMap { $0 }
        var gray = [UInt8](repeating: 0, count: 7 * size)
        var hsv = [UInt8](repeating: 0, count: 7 * size * 3)
        var quality = [0.0, 0.0]
        guard vc_switch_prepare(packed, netYRatio, &gray, &hsv, &quality) == 0 else {
            throw AnalysisError.invalid("Side-switch OpenCV preparation failed")
        }
        let grays: [[UInt8]] = (0..<7).map { frame in
            let start = frame * size
            return Array(gray[start..<(start + size)])
        }
        let hsvs: [[UInt8]] = (0..<7).map { frame in
            let start = frame * size * 3
            return Array(hsv[start..<(start + size * 3)])
        }
        return (grays, hsvs, quality[0], quality[1])
    }

    private static func quantile(_ values: [Double], _ p: Double) -> Double {
        if values.isEmpty { return 0 }
        let sorted = values.sorted(), position = Double(values.count - 1) * min(max(p, 0), 1)
        let lower = Int(floor(position)), upper = Int(ceil(position))
        if lower == upper { return sorted[lower] }
        return sorted[lower] * (Double(upper) - position) + sorted[upper] * (position - Double(lower))
    }

    static func validateStaticFixture() throws {
        let frame = [UInt8](repeating: 73, count: size * 3), frames = [[UInt8]](repeating: frame, count: 7)
        let geometry = try estimateCourtGeometry(frames)
        guard geometry.netYRatio == 0.5, geometry.confidence == 0 else { throw AnalysisError.invalid("Static court fallback mismatch") }
        let features = try extract(beforeFrames: frames, afterFrames: frames, geometry: geometry)
        // Alignment response is an OpenCV result, not a fabricated constant. All appearance/proposal differences are zero.
        guard features.enumerated().allSatisfy({ $0.offset == 4 || $0.offset == 5 || abs($0.element) < 1e-12 }) else {
            throw AnalysisError.invalid("Static side-switch visual fixture mismatch")
        }
    }
}
