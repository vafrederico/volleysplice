import Foundation

/// Android SERVSIDE237-FLIGHT: 82 court-flow and 155 fixed-flight raw Float64 values.
/// Uses a reusable per-worker C++ OpenCV + reduction workspace that preserves exact
/// Float/Double quantization points, affine fitting, and 8-connected BFS order.
enum ServingSideFeatureExtractor {
    static let width = 192, height = 108
    private static let size = width * height
    static var defaultWorkerCount: Int { min(4, max(1, ProcessInfo.processInfo.activeProcessorCount)) }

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
            report(Double(done) / Double(total), "Serving side \(done)/\(total)")
            lock.unlock()
        }
    }

    /// Per-worker reusable native workspace. Not thread-safe; own one instance per worker thread.
    final class Workspace {
        private let handle: UnsafeMutableRawPointer

        init() throws {
            guard let ptr = vc_serving_workspace_create() else {
                throw AnalysisError.invalid("Serving-side workspace allocation failed")
            }
            handle = ptr
        }

        deinit {
            vc_serving_workspace_destroy(handle)
        }

        func courtFlow(_ frames: [[UInt8]]) throws -> [Double] {
            var output = [Double](repeating: 0, count: 82)
            try output.withUnsafeMutableBufferPointer { buffer in
                try courtFlowInto(frames, destination: buffer.baseAddress!)
            }
            return try ServingSideFeatureExtractor.finite(output, expected: 82)
        }

        func flight(_ frames: [[UInt8]]) throws -> [Double] {
            var output = [Double](repeating: 0, count: 155)
            try output.withUnsafeMutableBufferPointer { buffer in
                try flightInto(frames, destination: buffer.baseAddress!)
            }
            return try ServingSideFeatureExtractor.finite(output, expected: 155)
        }

        func extract(courtGray: [[UInt8]], flightGray: [[UInt8]]) throws -> [Double] {
            var output = [Double](repeating: 0, count: ServingSideInference.columns)
            try output.withUnsafeMutableBufferPointer { buffer in
                try extractInto(courtGray: courtGray, flightGray: flightGray, destination: buffer.baseAddress!)
            }
            return try ServingSideFeatureExtractor.finite(output, expected: ServingSideInference.columns)
        }

        fileprivate func courtFlowInto(_ frames: [[UInt8]], destination: UnsafeMutablePointer<Double>) throws {
            guard frames.count == 8 else {
                throw AnalysisError.invalid("Court-flow requires eight ordered grayscale frames")
            }
            for frame in frames {
                guard frame.count == ServingSideFeatureExtractor.size else {
                    throw AnalysisError.invalid("Serving-side gray frame must be 192x108")
                }
            }
            try Task.checkCancellation()
            var pointers = [UnsafePointer<UInt8>?](repeating: nil, count: 8)
            let status: Int32 = ServingSideFeatureExtractor.withFramePointers(frames, index: 0, pointers: &pointers) { base in
                vc_serving_extract_court_flow(handle, base, destination)
            }
            guard status == 0 else {
                throw AnalysisError.invalid("Serving-side court-flow extraction failed")
            }
        }

        fileprivate func flightInto(_ frames: [[UInt8]], destination: UnsafeMutablePointer<Double>) throws {
            guard frames.count == 9 else {
                throw AnalysisError.invalid("Flight requires nine ordered grayscale frames")
            }
            for frame in frames {
                guard frame.count == ServingSideFeatureExtractor.size else {
                    throw AnalysisError.invalid("Serving-side gray frame must be 192x108")
                }
            }
            try Task.checkCancellation()
            var pointers = [UnsafePointer<UInt8>?](repeating: nil, count: 9)
            let status: Int32 = ServingSideFeatureExtractor.withFramePointers(frames, index: 0, pointers: &pointers) { base in
                vc_serving_extract_flight(handle, base, destination)
            }
            guard status == 0 else {
                throw AnalysisError.invalid("Serving-side flight extraction failed")
            }
        }

        fileprivate func extractInto(courtGray: [[UInt8]], flightGray: [[UInt8]], destination: UnsafeMutablePointer<Double>) throws {
            try courtFlowInto(courtGray, destination: destination)
            try flightInto(flightGray, destination: destination.advanced(by: 82))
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

    static func grayscale(_ rgba: [UInt8]) throws -> [UInt8] {
        guard rgba.count == size * 4 else { throw AnalysisError.invalid("Serving-side RGBA frame must be 192x108") }
        var gray = [UInt8](repeating: 0, count: size)
        guard vc_serving_gray(rgba, &gray) == 0 else { throw AnalysisError.invalid("Serving-side grayscale conversion failed") }
        return gray
    }

    static func primitiveFlow(_ before: [UInt8], _ after: [UInt8], flight: Bool) throws -> [Double] {
        guard before.count == size, after.count == size else {
            throw AnalysisError.invalid("Serving-side gray frame must be 192x108")
        }
        var output = [Float](repeating: 0, count: size * 2)
        guard vc_serving_flow(before, after, flight ? 1 : 0, &output) == 0 else {
            throw AnalysisError.invalid("Serving-side Farneback failed")
        }
        return output.map(Double.init)
    }

    static func primitiveOpen(_ active: [UInt8]) throws -> [UInt8] {
        guard active.count == size else {
            throw AnalysisError.invalid("Serving-side mask must be 192x108")
        }
        var opened = [UInt8](repeating: 0, count: size)
        guard vc_serving_open(active, &opened) == 0 else {
            throw AnalysisError.invalid("Serving-side morphology failed")
        }
        return opened
    }

    static func extract(courtRGBA: [[UInt8]], flightRGBA: [[UInt8]]) throws -> [Double] {
        try extract(courtGray: courtRGBA.map(grayscale), flightGray: flightRGBA.map(grayscale))
    }

    static func extract(candidate: ServingSideInference.CandidateInterval, duration: Double,
                        rgbaByTime: [Double: [UInt8]]) throws -> [Double] {
        var grayByTime: [Double: [UInt8]] = [:]
        for offset in ServingSideInference.courtFlowOffsets + ServingSideInference.flightOffsets {
            let time = ServingSideInference.clampedTimestamp(anchor: candidate.start, offset: offset, duration: duration)
            if grayByTime[time] == nil {
                guard let frame = rgbaByTime[time] else { throw AnalysisError.invalid("Missing serving-side target frame at \(time)") }
                grayByTime[time] = try grayscale(frame)
            }
        }
        return try extract(candidate: candidate, duration: duration, grayByTime: grayByTime)
    }

    static func extract(candidate: ServingSideInference.CandidateInterval, duration: Double,
                        grayByTime: [Double: [UInt8]]) throws -> [Double] {
        let (court, flight) = try resolveCandidateFrames(candidate: candidate, duration: duration, grayByTime: grayByTime)
        return try extract(courtGray: court, flightGray: flight)
    }

    static func extract(courtGray: [[UInt8]], flightGray: [[UInt8]]) throws -> [Double] {
        let workspace = try Workspace()
        return try workspace.extract(courtGray: courtGray, flightGray: flightGray)
    }

    static func courtFlow(_ frames: [[UInt8]]) throws -> [Double] {
        let workspace = try Workspace()
        return try workspace.courtFlow(frames)
    }

    static func flight(_ frames: [[UInt8]]) throws -> [Double] {
        let workspace = try Workspace()
        return try workspace.flight(frames)
    }

    static func extractBatch(
        candidates: [ServingSideInference.CandidateInterval],
        duration: Double,
        grayByTime: [Double: [UInt8]],
        progress: (Double, String) -> Void = { _, _ in }
    ) throws -> [Double] {
        try extractBatch(candidates: candidates, duration: duration, grayByTime: grayByTime,
                         workerCount: defaultWorkerCount, progress: progress)
    }

    static func extractBatch(
        candidates: [ServingSideInference.CandidateInterval],
        duration: Double,
        grayByTime: [Double: [UInt8]],
        workerCount: Int,
        progress: (Double, String) -> Void = { _, _ in }
    ) throws -> [Double] {
        if candidates.isEmpty { return [] }
        try Task.checkCancellation()

        var prepared: [(court: [[UInt8]], flight: [[UInt8]])] = []
        prepared.reserveCapacity(candidates.count)
        for candidate in candidates {
            prepared.append(try resolveCandidateFrames(candidate: candidate, duration: duration, grayByTime: grayByTime))
        }

        let columns = ServingSideInference.columns
        var result = [Double](repeating: 0, count: candidates.count * columns)
        let workers = min(max(1, workerCount), candidates.count)

        if workers == 1 {
            let workspace = try Workspace()
            try result.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return }
                for index in prepared.indices {
                    try Task.checkCancellation()
                    try workspace.extractInto(
                        courtGray: prepared[index].court,
                        flightGray: prepared[index].flight,
                        destination: base.advanced(by: index * columns)
                    )
                    progress(Double(index + 1) / Double(prepared.count), "Serving side \(index + 1)/\(prepared.count)")
                }
            }
            return try finite(result, expected: candidates.count * columns)
        }

        let state = BatchState(count: candidates.count)
        let progressGate = ProgressGate(total: candidates.count)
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
                            courtGray: prepared[index].court,
                            flightGray: prepared[index].flight,
                            destination: base.advanced(by: index * columns)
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
        return try finite(result, expected: candidates.count * columns)
    }

    private static func resolveCandidateFrames(
        candidate: ServingSideInference.CandidateInterval,
        duration: Double,
        grayByTime: [Double: [UInt8]]
    ) throws -> (court: [[UInt8]], flight: [[UInt8]]) {
        func frames(_ offsets: [Double]) throws -> [[UInt8]] {
            var resolved: [[UInt8]] = []
            resolved.reserveCapacity(offsets.count)
            for offset in offsets {
                let time = ServingSideInference.clampedTimestamp(anchor: candidate.start, offset: offset, duration: duration)
                guard let frame = grayByTime[time] else {
                    throw AnalysisError.invalid("Missing serving-side target frame at \(time)")
                }
                guard frame.count == size else {
                    throw AnalysisError.invalid("Serving-side gray frame must be 192x108")
                }
                resolved.append(frame)
            }
            return resolved
        }
        return (try frames(ServingSideInference.courtFlowOffsets), try frames(ServingSideInference.flightOffsets))
    }

    private static func finite(_ values: [Double], expected: Int) throws -> [Double] {
        guard values.count == expected, values.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Serving-side feature signature or finite-value check failed")
        }
        return values
    }

    /// Same frozen static-gray fixture as Android's instrumented visual test, suitable for the iPad diagnostics action.
    static func validateStaticGrayFixture() throws {
        let frame = [UInt8](repeating: 73, count: size)
        let values = try extract(courtGray: [[UInt8]](repeating: frame, count: 8), flightGray: [[UInt8]](repeating: frame, count: 9))
        var expected = [Double](repeating: 0, count: 237)
        for phase in 0..<3 { expected[82 + phase * 43 + 30] = 0.5; expected[82 + phase * 43 + 31] = 0.5 }
        guard zip(values, expected).allSatisfy({ abs($0 - $1) <= 1e-12 }) else {
            throw AnalysisError.invalid("Serving-side static-gray fixture differs from Android")
        }
    }
}
