import AVFoundation
import CryptoKit
import Foundation
import OnnxRuntimeBindings

struct JointAssets: Decodable {
    let files: [String: NeuralRallyAsset]
    let playerDetector: NeuralRallyAsset
    private static let root = Bundle.main.resourceURL!.appendingPathComponent("serving-models/joint-v1")

    static func load() throws -> JointAssets {
        let data = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
        let fingerprint = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        guard fingerprint == JointServingModel.modelFingerprint else {
            throw AnalysisError.invalid("Unrecognized serving model")
        }
        return try JSONDecoder().decode(Self.self, from: data)
    }

    func url(_ name: String) throws -> URL {
        if name == "ballHead" {
            let asset = NeuralRallyAsset(name: "ball-head.onnx",
                sha256: "0316ce0dc213dcb21e2cad6819840aaa48ab8d5d340a579b3bb776a9514cbf8b", sizeBytes: 138215)
            return try NeuralRallyRuntime.verifyAsset(Self.root, asset)
        }
        guard let asset = name == "player" ? playerDetector : files[name] else {
            throw AnalysisError.invalid("Missing serving asset")
        }
        return try NeuralRallyRuntime.verifyAsset(Self.root, asset)
    }

    func session(_ name: String) throws -> ORTSession {
        try ORTSession(env: NeuralRallyRuntime.sharedEnvironment(), modelPath: url(name).path,
                       sessionOptions: NeuralRallyRuntime.makeSessionOptions(intraOpNumThreads: 1))
    }
}

/// One serial consumer per detector, with a bounded producer queue. Only compact
/// BGR images survive the decoder callback, never full-resolution pixel buffers.
private final class DetectionQueue: @unchecked Sendable {
    private let queue = DispatchQueue(label: "VolleySplice.detector", qos: .userInitiated)
    private let slots: DispatchSemaphore
    private var failure: Error?

    init(depth: Int = 6) {
        slots = DispatchSemaphore(value: depth)
    }

    func submit(_ job: @escaping @Sendable () throws -> Void) {
        slots.wait()
        queue.async { [self] in
            defer { slots.signal() }
            guard failure == nil else { return }
            do { try autoreleasepool(invoking: job) }
            catch { failure = error }
        }
    }

    func reset(_ clear: () -> Void) {
        queue.sync { failure = nil; clear() }
    }

    func finish<T>(_ result: () throws -> T) throws -> T {
        try queue.sync {
            if let failure { throw failure }
            return try result()
        }
    }
}

/// All mutable state belongs to the detector queue. Three parallel GOP decoders
/// may deliver neighboring half-second frames in either order.
final class PlayerVideo: @unchecked Sendable {
    private let worker = DetectionQueue()
    private let rotation: Int
    private let appearance: Bool
    private let session: ORTSession
    private let storage: NSMutableData
    private let tensor: ORTValue
    let assets: JointAssets
    let times: [Double]
    let gridStart: Double
    private var pending = [Int: [UInt8]]()
    private var rows: [[PlayerSwitch.Person]?]

    static func supports(media: MediaDescription, roi: AnalysisRegion, switches: Bool) -> Bool {
        let transposed = media.rotation == 90 || media.rotation == 270
        let w = transposed ? media.height : media.width, h = transposed ? media.width : media.height
        return roi == .fullFrame && w >= 224 && h >= 126 && w * 9 == h * 16 && (switches || media.rotation == 0)
    }

    static func make(media: MediaDescription, roi: AnalysisRegion, start: Double, end: Double, switches: Bool) -> PlayerVideo? {
        guard supports(media: media, roi: roi, switches: switches) else { return nil }
        return try? PlayerVideo(rotation: media.rotation, start: start, end: end, appearance: switches)
    }

    private init(rotation: Int, start: Double, end: Double, appearance: Bool) throws {
        self.rotation = rotation
        self.appearance = appearance
        gridStart = floor(start * 2) / 2
        times = try VideoFrameSelection.targets(start: gridStart, end: end, fps: 2)
        rows = Array(repeating: nil, count: times.count)
        assets = try JointAssets.load()
        session = try assets.session("player")
        storage = NSMutableData(length: 6 * 96 * 224 * MemoryLayout<Float>.stride)!
        tensor = try ORTValue(tensorData: storage, elementType: .float, shape: [1, 6, 96, 224])
    }

    func reset() {
        worker.reset {
            pending.removeAll()
            rows = Array(repeating: nil, count: times.count)
        }
    }

    func accept(_ index: Int, _ buffer: CVPixelBuffer) {
        guard let image = try? MediaDecoder.withNV12(buffer, { y, ys, uv, uvs, rect, matrix, full in
            var bgr = [UInt8](repeating: 0, count: 224 * 96 * 3)
            guard vc_player_crop(y, ys, uv, uvs, Int32(rect.minX), Int32(rect.minY), Int32(rect.width), Int32(rect.height),
                                 Int32(rotation), matrix, full, &bgr) == 0 else {
                throw AnalysisError.invalid("Unsupported player image")
            }
            return bgr
        }) else { return } // Missing samples make finish fail over to legacy scoring.
        worker.submit { [self] in
            guard rows.indices.contains(index), rows[index] == nil, pending[index] == nil else {
                throw AnalysisError.invalid("Duplicate player image")
            }
            pending[index] = image
            for i in index...min(index + 1, rows.count - 1) where rows[i] == nil {
                guard let current = pending[i], let previous = pending[max(0, i - 1)] else { continue }
                vc_player_pack(current, previous, storage.mutableBytes.assumingMemoryBound(to: Float.self))
                let result = try session.run(withInputs: ["image": tensor], outputNames: ["boxes"], runOptions: nil)
                let boxes = try NeuralRallyRuntime.output(result["boxes"], shape: [1, 5, 24, 56])
                func patch(_ l: Int, _ t: Int, _ r: Int, _ b: Int) throws -> [UInt8] {
                    var bytes = [UInt8](repeating: 0, count: 16 * 32 * 3)
                    guard vc_player_patch(current, Int32(l), Int32(t), Int32(r), Int32(b), &bytes) == 0 else {
                        throw AnalysisError.invalid("Invalid player region")
                    }
                    return bytes
                }
                rows[i] = try PlayerDetector.decode(time: times[i], output: boxes, patch: appearance ? patch : nil)
            }
            for i in max(0, index - 1)...min(index + 1, rows.count - 1)
                where rows[i] != nil && (i == rows.count - 1 || rows[i + 1] != nil) {
                pending[i] = nil
            }
            guard pending.count <= 32 else { throw AnalysisError.invalid("Player sampling discontinuity") }
        }
    }

    func finish() throws -> [PlayerSwitch.Person] {
        try worker.finish {
            guard pending.isEmpty, rows.allSatisfy({ $0 != nil }) else { throw AnalysisError.invalid("Missing player frames") }
            return rows.compactMap { $0 }.flatMap { $0 }
        }
    }
}

/// The decoder advances the triplet in presentation order. Each worker has a
/// private tensor and output map, sharing only the immutable CPU graph.
final class ServingBallVideo {
    private static let length = 512 * 288 * 3
    private let workers: [Worker]
    private var submitted = 0
    private(set) var enqueueSeconds = 0.0
    private(set) var inferenceWorkerSeconds = 0.0
    private var previous: (Int, [UInt8])?
    private var earlier: (Int, [UInt8])?

    private final class Worker: @unchecked Sendable {
        let queue = DetectionQueue(depth: 4)
        let session: ORTSession
        let storage: NSMutableData
        let tensor: ORTValue
        var peaks = [Int: [Float]]()
        var inferenceSeconds = 0.0

        init(session: ORTSession) throws {
            self.session = session
            storage = NSMutableData(length: 6 * 512 * 288 * MemoryLayout<Float>.stride)!
            tensor = try ORTValue(tensorData: storage, elementType: .float, shape: [1, 6, 288, 512])
        }

        func enqueue(_ center: Int, _ images: [[UInt8]]) {
            queue.submit { [self] in
                ServingBallVideo.pack(images[0], images[1], images[2], into: storage)
                let began = Date()
                let output = try session.run(withInputs: ["features": tensor], outputNames: ["peaks"], runOptions: nil)
                inferenceSeconds += Date().timeIntervalSince(began)
                let points = try NeuralRallyRuntime.output(output["peaks"], shape: [1, 12, 3])
                guard (0...1).contains(points[2]) else { throw AnalysisError.invalid("Invalid ball confidence") }
                peaks[center] = points
            }
        }
    }

    static func pack(_ previous: [UInt8], _ current: [UInt8], _ next: [UInt8], into data: NSMutableData) {
        precondition(previous.count == length && current.count == length && next.count == length)
        precondition(data.length == 6 * 512 * 288 * MemoryLayout<Float>.stride)
        vc_ball_pack(previous, current, next, data.mutableBytes.assumingMemoryBound(to: Float.self))
    }

    init(assets: JointAssets) throws {
        let session = try assets.session("ballHead")
        let count = min(3, max(1, ProcessInfo.processInfo.activeProcessorCount - 1))
        workers = try (0..<count).map { _ in try Worker(session: session) }
    }

    static func ticks(_ anchors: [Double], start: Double, end: Double) -> [Int] {
        var ticks = Set<Int>()
        for anchor in anchors {
            let center = Int((anchor * 10).rounded(.toNearestOrEven))
            for i in center - 6...center + 21 where Double(i) / 10 >= start && Double(i) / 10 < end {
                ticks.insert(i)
            }
        }
        return ticks.sorted()
    }

    func reset() {
        for worker in workers { worker.queue.reset { worker.peaks.removeAll() } }
        submitted = 0
        previous = nil
        earlier = nil
    }

    func accept(_ tick: Int, _ pts: Double, _ buffer: CVPixelBuffer) throws {
        guard abs((pts * 1_000_000).rounded() - Double(tick) * 100_000) <= 60_000 else {
            throw AnalysisError.invalid("Missing ball frame")
        }
        let image = try MediaDecoder.withNV12(buffer) { y, ys, uv, uvs, rect, matrix, full in
            var bgr = [UInt8](repeating: 0, count: Self.length)
            guard vc_ball_crop(y, ys, uv, uvs, Int32(rect.minX), Int32(rect.minY), Int32(rect.width),
                               Int32(rect.height), matrix, full, &bgr) == 0 else {
                throw AnalysisError.invalid("Unsupported ball image")
            }
            return bgr
        }
        defer { earlier = previous; previous = (tick, image) }
        guard let a = earlier, let b = previous, tick == a.0 + 2, tick == b.0 + 1 else { return }
        let began = Date()
        workers[submitted % workers.count].enqueue(b.0, [a.1, b.1, image])
        enqueueSeconds += Date().timeIntervalSince(began)
        submitted += 1
    }

    func finish(ticks: [Int]) throws -> [Int: [Float]] {
        var peaks = [Int: [Float]]()
        inferenceWorkerSeconds = 0
        for worker in workers {
            let (completed, elapsed) = try worker.queue.finish { (worker.peaks, worker.inferenceSeconds) }
            inferenceWorkerSeconds += elapsed
            peaks.merge(completed, uniquingKeysWith: { first, _ in first })
        }
        let expected = ticks.indices.filter { $0 >= 2 && ticks[$0] == ticks[$0 - 2] + 2 }.count
        guard !peaks.isEmpty, peaks.count == expected else { throw AnalysisError.invalid("Incomplete ball detection") }
        return peaks
    }
}
