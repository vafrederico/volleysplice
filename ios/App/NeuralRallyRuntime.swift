import Foundation
import CryptoKit
import OnnxRuntimeBindings

/// One matched, frozen model per analysis. FP32 CPU is the initial native path;
/// hardware provider qualification is deliberately separate from simulator timing.
final class NeuralRallyRuntime {
    static let preprocessingVersion = "ios-nv12-linear224-nearest2hz-fp32-v2"
    static let defaultEncoderIntraOpThreads = min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
    static let defaultStandaloneIntraOpThreads = min(4, max(2, ProcessInfo.processInfo.activeProcessorCount))

    private struct Cache: Codable {
        var identity: String
        var times: [Double]
        var tokens: Data
        var quality: [Float]
    }

    private struct VerifiedAssetKey: Hashable {
        let path: String
        let sizeBytes: Int
        let modifiedTime: TimeInterval
        let expectedSha256: String
    }

    private final class SharedORTEnv {
        private let lock = NSLock()
        private var env: ORTEnv?

        func get() throws -> ORTEnv {
            lock.lock()
            defer { lock.unlock() }
            if let env { return env }
            let created = try ORTEnv(loggingLevel: .warning)
            env = created
            return created
        }
    }

    private final class VerifiedAssetCache {
        private let lock = NSLock()
        private var verifiedKeys: Set<VerifiedAssetKey> = []

        func contains(_ key: VerifiedAssetKey) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            return verifiedKeys.contains(key)
        }

        func insert(_ key: VerifiedAssetKey) {
            lock.lock()
            defer { lock.unlock() }
            verifiedKeys.insert(key)
        }
    }

    /// Reusable encoder session with pre-allocated input/output ORT tensors and
    /// cached regional pool weights for a constant image geometry.
    private final class EncoderWorker {
        private static let imageFloatCount = 3 * 224 * 224
        private static let poolFloatCount = 4 * 7 * 7
        private static let tokenFloatCount = NeuralRallyContract.tokenDimension

        private let session: ORTSession
        private let imageData: NSMutableData
        private let poolData: NSMutableData
        private let outputData: NSMutableData
        private let inputs: [String: ORTValue]
        private let outputs: [String: ORTValue]
        private let outputTensor: ORTValue
        private var cachedGeometry: NeuralImageGeometry?
        private var outputShapeVerified = false

        init(environment: ORTEnv, modelPath: String, intraOpNumThreads: Int) throws {
            let options = try NeuralRallyRuntime.makeSessionOptions(intraOpNumThreads: intraOpNumThreads)
            session = try ORTSession(env: environment, modelPath: modelPath, sessionOptions: options)
            guard let img = NSMutableData(length: Self.imageFloatCount * MemoryLayout<Float>.stride),
                  let pool = NSMutableData(length: Self.poolFloatCount * MemoryLayout<Float>.stride),
                  let out = NSMutableData(length: Self.tokenFloatCount * MemoryLayout<Float>.stride) else {
                throw AnalysisError.invalid("Unable to allocate neural encoder buffers")
            }
            imageData = img
            poolData = pool
            outputData = out
            let imageTensor = try ORTValue(tensorData: imageData, elementType: .float, shape: [1, 3, 224, 224])
            let poolTensor = try ORTValue(tensorData: poolData, elementType: .float, shape: [1, 4, 7, 7])
            outputTensor = try ORTValue(tensorData: outputData, elementType: .float, shape: [1, 4, 960])
            inputs = ["image": imageTensor, "pool_weights": poolTensor]
            outputs = ["tokens": outputTensor]
        }

        func run(chw: [Float], geometry: NeuralImageGeometry, writingTokensTo destination: UnsafeMutablePointer<Float>) throws {
            guard chw.count == Self.imageFloatCount else {
                throw AnalysisError.invalid("Neural RGB tensor shape or values differ")
            }
            NeuralRallyRuntime.copyFloatsToBuffer(chw, offset: 0, count: Self.imageFloatCount, destination: imageData.mutableBytes)
            if cachedGeometry != geometry {
                let pool = try NeuralRallyContract.regionalPoolWeights(box: geometry.box)
                guard pool.count == Self.poolFloatCount else {
                    throw AnalysisError.invalid("Invalid regional pool weights shape")
                }
                NeuralRallyRuntime.copyFloatsToBuffer(pool, offset: 0, count: Self.poolFloatCount, destination: poolData.mutableBytes)
                cachedGeometry = geometry
            }
            try session.run(withInputs: inputs, outputs: outputs, runOptions: nil)
            if !outputShapeVerified {
                guard try outputTensor.tensorTypeAndShapeInfo().shape.map(\.intValue) == [1, 4, 960] else {
                    throw AnalysisError.invalid("Neural model output shape changed")
                }
                outputShapeVerified = true
            }
            guard NeuralRallyRuntime.copyFloatsFromBuffer(outputData.bytes, count: Self.tokenFloatCount, to: destination) else {
                throw AnalysisError.invalid("Non-finite neural model output")
            }
        }
    }

    /// Bounded multi-worker async encoder with direct indexed writes so output
    /// bytes are strictly independent of submission or completion order.
    private final class AsyncEncodingState {
        private struct Job {
            let index: Int
            let chw: [Float]
            let quality: [Float]
            let geometry: NeuralImageGeometry
        }

        private let queueCapacity = 8
        private let condition = NSCondition()
        private let group = DispatchGroup()
        private let expectedTimes: [Double]
        private let expectedCount: Int
        private let tokensBuffer: UnsafeMutableBufferPointer<Float>
        private let qualityBuffer: UnsafeMutableBufferPointer<Float>
        private var enqueued: [Bool]
        private var written: [Bool]
        private var queue: [Job?]
        private var queueHead = 0
        private var queueCount = 0
        private var closing = false
        private var cancelled = false
        private var failure: Error?
        private var completed = 0
        private var maxLoadSeconds = 0.0
        private var totalInferenceSeconds = 0.0
        private var drained = false

        var completedFramesCount: Int {
            condition.lock()
            defer { condition.unlock() }
            return completed
        }

        init(expectedTimes: [Double], workerCount: Int, environment: ORTEnv, root: URL, encoderAsset: NeuralRallyAsset) {
            self.expectedTimes = expectedTimes
            let count = expectedTimes.count
            expectedCount = count
            let tokenCapacity = count * NeuralRallyContract.tokenDimension
            let qualityCapacity = count * 6
            if tokenCapacity > 0 {
                tokensBuffer = .allocate(capacity: tokenCapacity)
                tokensBuffer.initialize(repeating: 0)
            } else {
                tokensBuffer = UnsafeMutableBufferPointer(start: nil, count: 0)
            }
            if qualityCapacity > 0 {
                qualityBuffer = .allocate(capacity: qualityCapacity)
                qualityBuffer.initialize(repeating: 0)
            } else {
                qualityBuffer = UnsafeMutableBufferPointer(start: nil, count: 0)
            }
            enqueued = [Bool](repeating: false, count: count)
            written = [Bool](repeating: false, count: count)
            queue = [Job?](repeating: nil, count: queueCapacity)

            let workers = max(1, min(2, workerCount))
            let workerQueue = DispatchQueue.global(qos: .userInitiated)
            for _ in 0..<workers {
                group.enter()
                workerQueue.async { [self] in
                    defer { self.group.leave() }
                    self.workerLoop(environment: environment, root: root, encoderAsset: encoderAsset)
                }
            }
        }

        deinit {
            cancelAndWait()
            if let base = tokensBuffer.baseAddress {
                base.deinitialize(count: tokensBuffer.count)
                base.deallocate()
            }
            if let base = qualityBuffer.baseAddress {
                base.deinitialize(count: qualityBuffer.count)
                base.deallocate()
            }
        }

        func enqueue(index: Int, target: Double, presentation: Double, chw: [Float],
                     quality rowQuality: [Float], geometry: NeuralImageGeometry) throws {
            try Task.checkCancellation()
            guard index >= 0, index < expectedCount, abs(target - expectedTimes[index]) < 1e-8 else {
                throw AnalysisError.invalid("Neural image samples arrived out of order")
            }
            guard chw.count == 3 * 224 * 224 else {
                throw AnalysisError.invalid("Neural RGB tensor shape or values differ")
            }
            guard rowQuality.count == 6 else {
                throw AnalysisError.invalid("Invalid neural image quality vector")
            }
            var adjustedQuality = rowQuality
            // MediaCodec's contract records integer-microsecond presentation times.
            adjustedQuality[5] = Float((presentation * 1_000_000).rounded() / 1_000_000 - target)
            guard adjustedQuality.allSatisfy(\.isFinite) else {
                throw AnalysisError.invalid("Non-finite neural image quality values")
            }

            condition.lock()
            defer { condition.unlock() }
            while queueCount >= queueCapacity && failure == nil && !closing && !cancelled {
                if Task.isCancelled {
                    cancelled = true
                    condition.broadcast()
                    throw CancellationError()
                }
                _ = condition.wait(until: Date(timeIntervalSinceNow: 0.02))
            }
            if let failure { throw failure }
            if cancelled || Task.isCancelled {
                cancelled = true
                condition.broadcast()
                throw CancellationError()
            }
            guard !closing else {
                throw AnalysisError.invalid("Cannot enqueue neural frames after async encoder began finishing")
            }
            guard !enqueued[index] else {
                throw AnalysisError.invalid("Duplicate neural image sample index")
            }
            enqueued[index] = true
            let tail = (queueHead + queueCount) % queueCapacity
            queue[tail] = Job(index: index, chw: chw, quality: adjustedQuality, geometry: geometry)
            queueCount += 1
            condition.signal()
        }

        func cancelAndWait() {
            condition.lock()
            let alreadyDrained = drained
            cancelled = true
            closing = true
            condition.broadcast()
            condition.unlock()
            if !alreadyDrained {
                group.wait()
                condition.lock()
                drained = true
                clearQueueLocked()
                condition.unlock()
            }
        }

        func waitAndCollect() throws -> (tokens: [Float], quality: [Float], loadSeconds: Double, inferenceSeconds: Double) {
            condition.lock()
            closing = true
            condition.broadcast()
            condition.unlock()

            while group.wait(timeout: .now() + .milliseconds(20)) == .timedOut {
                if Task.isCancelled {
                    cancelAndWait()
                    throw CancellationError()
                }
            }

            condition.lock()
            drained = true
            let recordedFailure = failure
            let wasCancelled = cancelled
            let finishedCount = completed
            let allWritten = written.allSatisfy { $0 }
            let loadSec = maxLoadSeconds
            let inferSec = totalInferenceSeconds
            clearQueueLocked()
            condition.unlock()

            if let recordedFailure { throw recordedFailure }
            if wasCancelled || Task.isCancelled { throw CancellationError() }
            guard finishedCount == expectedCount, allWritten else {
                throw AnalysisError.invalid("Video did not produce all required neural image features")
            }

            let tokensArray = copyArray(from: tokensBuffer)
            let qualityArray = copyArray(from: qualityBuffer)
            return (tokensArray, qualityArray, loadSec, inferSec)
        }

        private func clearQueueLocked() {
            for i in 0..<queueCapacity { queue[i] = nil }
            queueHead = 0
            queueCount = 0
        }

        private func copyArray(from buffer: UnsafeMutableBufferPointer<Float>) -> [Float] {
            let count = buffer.count
            guard count > 0, let srcBase = buffer.baseAddress else { return [] }
            return Array(unsafeUninitializedCapacity: count) { dst, initializedCount in
                if let dstBase = dst.baseAddress {
                    _ = memcpy(dstBase, srcBase, count * MemoryLayout<Float>.stride)
                }
                initializedCount = count
            }
        }

        private func recordFailure(_ error: Error) {
            condition.lock()
            if failure == nil { failure = error }
            condition.broadcast()
            condition.unlock()
        }

        private func workerLoop(environment: ORTEnv, root: URL, encoderAsset: NeuralRallyAsset) {
            do {
                condition.lock()
                let stopEarly = cancelled || failure != nil || (queueCount == 0 && closing)
                condition.unlock()
                if stopEarly { return }

                let loadStart = Date()
                let verifiedURL = try NeuralRallyRuntime.verifyAsset(root, encoderAsset)
                let worker = try EncoderWorker(environment: environment, modelPath: verifiedURL.path,
                                               intraOpNumThreads: NeuralRallyRuntime.defaultEncoderIntraOpThreads)
                let loadElapsed = Date().timeIntervalSince(loadStart)
                condition.lock()
                if loadElapsed > maxLoadSeconds { maxLoadSeconds = loadElapsed }
                condition.unlock()

                while true {
                    condition.lock()
                    while queueCount == 0 && !closing && !cancelled && failure == nil {
                        condition.wait()
                    }
                    if cancelled || failure != nil || (queueCount == 0 && closing) {
                        condition.unlock()
                        break
                    }
                    let job = queue[queueHead]!
                    queue[queueHead] = nil
                    queueHead = (queueHead + 1) % queueCapacity
                    queueCount -= 1
                    condition.broadcast()
                    condition.unlock()

                    try autoreleasepool {
                        let inferredAt = Date()
                        guard let tokenBase = tokensBuffer.baseAddress, let qualityBase = qualityBuffer.baseAddress else {
                            throw AnalysisError.invalid("Neural output storage was not initialized")
                        }
                        let tokenDst = tokenBase.advanced(by: job.index * NeuralRallyContract.tokenDimension)
                        try worker.run(chw: job.chw, geometry: job.geometry, writingTokensTo: tokenDst)
                        let qualityDst = qualityBase.advanced(by: job.index * 6)
                        for q in 0..<6 { qualityDst[q] = job.quality[q] }
                        let inferElapsed = Date().timeIntervalSince(inferredAt)

                        condition.lock()
                        written[job.index] = true
                        completed += 1
                        totalInferenceSeconds += inferElapsed
                        condition.unlock()
                    }
                }
            } catch {
                recordFailure(error)
            }
        }
    }

    private static let sharedEnvStore = SharedORTEnv()
    private static let assetCache = VerifiedAssetCache()
    private static let assetVerifyLock = NSLock()

    let model: RallyModel
    let bundle: NeuralRallyBundle
    let config: NeuralPipelineConfig
    let expectedTimes: [Double]
    private let root: URL, cacheURL: URL, identity: String
    private let environment: ORTEnv
    private var syncWorker: EncoderWorker?
    private var syncTokenScratch: [Float] = []
    private var asyncState: AsyncEncodingState?
    private var tokens: [Float] = [], quality: [Float] = [], times: [Double] = []
    private(set) var cacheHit = false
    private var persisted = false
    private(set) var stageSeconds: [String: Double] = [:]
    var ready: Bool { times == expectedTimes && tokens.count == times.count * 3840 }
    var completedFrames: Int { asyncState?.completedFramesCount ?? times.count }
    var servingEmbeddings: (times: [Double], tokens: [Float]) { (times, tokens) }

    init(model: RallyModel, media: MediaDescription, roi: AnalysisRegion, start: Double, end: Double,
         sourceIdentity: String, cacheFolder: URL, assets: URL? = nil, servingTimes: [Double]? = nil) throws {
        self.model = model
        guard model.isNeural, let assets = assets ?? Bundle.main.resourceURL?.appendingPathComponent("rally-models") else {
            throw AnalysisError.invalid("Selected rally model is unavailable")
        }
        let manifest = try NeuralRallyManifest(data: Data(contentsOf: assets.appendingPathComponent("manifest.json")))
        bundle = try manifest.bundle(for: model)
        root = assets.appendingPathComponent(bundle.directory)
        config = try NeuralPipelineConfig(data: Self.verified(root, bundle.files.pipeline), model: model, bundle: bundle)
        expectedTimes = try servingTimes ?? NeuralRallyContract.embeddingTimes(duration: media.duration, start: start, end: end)
        identity = Self.hash(Data((sourceIdentity + Self.preprocessingVersion + bundle.files.encoder.sha256).utf8)
            + (servingTimes == nil ? Data() : try JSONEncoder().encode(servingTimes)))
        cacheURL = cacheFolder.appendingPathComponent(identity + "-embeddings.plist")
        environment = try Self.sharedEnvironment()
        if let bytes = try? Data(contentsOf: cacheURL), let saved = try? PropertyListDecoder().decode(Cache.self, from: bytes),
           saved.identity == identity, saved.times == expectedTimes,
           saved.tokens.count == expectedTimes.count * 3840 * 4,
           saved.quality.count == expectedTimes.count * 6, saved.quality.allSatisfy(\.isFinite) {
            let decoded = Self.floats(saved.tokens)
            if decoded.allSatisfy(\.isFinite) {
                times = saved.times; tokens = decoded; quality = saved.quality; cacheHit = true
            }
        }
    }

    deinit {
        asyncState?.cancelAndWait()
    }

    private static func hash(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

    static func sharedEnvironment() throws -> ORTEnv {
        try sharedEnvStore.get()
    }

    static func makeSessionOptions(intraOpNumThreads: Int) throws -> ORTSessionOptions {
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(Int32(max(1, intraOpNumThreads)))
        try options.setGraphOptimizationLevel(.all)
        try options.addConfigEntry(withKey: "session.intra_op.allow_spinning", value: "0")
        try options.addConfigEntry(withKey: "session.inter_op.allow_spinning", value: "0")
        return options
    }

    static func verifyAsset(_ root: URL, _ asset: NeuralRallyAsset) throws -> URL {
        let fileURL = root.appendingPathComponent(asset.name).standardizedFileURL.resolvingSymlinksInPath()
        let attributes = try FileManager.default.attributesOfItem(atPath: fileURL.path)
        let fileSize = (attributes[.size] as? NSNumber)?.intValue
        let modifiedTime = (attributes[.modificationDate] as? Date)?.timeIntervalSinceReferenceDate
        guard fileSize == asset.sizeBytes else {
            throw AnalysisError.invalid("Selected rally model failed its integrity check")
        }
        let key: VerifiedAssetKey?
        if let fileSize, let modifiedTime {
            key = VerifiedAssetKey(path: fileURL.path, sizeBytes: fileSize, modifiedTime: modifiedTime, expectedSha256: asset.sha256)
        } else {
            key = nil
        }
        if let key, assetCache.contains(key) { return fileURL }

        assetVerifyLock.lock()
        defer { assetVerifyLock.unlock() }
        if let key, assetCache.contains(key) { return fileURL }
        let bytes = try Data(contentsOf: fileURL, options: .mappedIfSafe)
        guard bytes.count == asset.sizeBytes, hash(bytes) == asset.sha256 else {
            throw AnalysisError.invalid("Selected rally model failed its integrity check")
        }
        if let key { assetCache.insert(key) }
        return fileURL
    }

    static func verified(_ root: URL, _ asset: NeuralRallyAsset) throws -> Data {
        let fileURL = try verifyAsset(root, asset)
        let bytes = try Data(contentsOf: fileURL, options: .mappedIfSafe)
        guard bytes.count == asset.sizeBytes else {
            throw AnalysisError.invalid("Selected rally model failed its integrity check")
        }
        return bytes
    }

    private func session(_ asset: NeuralRallyAsset, intraOpNumThreads: Int) throws -> ORTSession {
        let verifiedURL = try Self.verifyAsset(root, asset)
        let options = try Self.makeSessionOptions(intraOpNumThreads: intraOpNumThreads)
        return try ORTSession(env: environment, modelPath: verifiedURL.path, sessionOptions: options)
    }

    static func tensor(_ values: [Float], _ shape: [Int]) throws -> ORTValue {
        let bytes: NSMutableData
        if values.isEmpty {
            bytes = NSMutableData()
        } else {
            bytes = values.withUnsafeBytes { NSMutableData(bytes: $0.baseAddress!, length: $0.count) }
        }
        return try ORTValue(tensorData: bytes, elementType: .float, shape: shape.map(NSNumber.init(value:)))
    }

    static func copyFloatsToBuffer(_ values: [Float], offset: Int, count: Int, destination: UnsafeMutableRawPointer) {
        guard count > 0 else { return }
        values.withUnsafeBufferPointer { ptr in
            if let base = ptr.baseAddress {
                _ = memcpy(destination, base.advanced(by: offset), count * MemoryLayout<Float>.stride)
            }
        }
    }

    static func copyFloatsFromBuffer(_ source: UnsafeRawPointer, count: Int, to destination: UnsafeMutablePointer<Float>) -> Bool {
        guard count > 0 else { return true }
        #if _endian(little)
        _ = memcpy(destination, source, count * MemoryLayout<Float>.stride)
        #else
        let bytes = UnsafeRawBufferPointer(start: source, count: count * MemoryLayout<Float>.stride)
        for i in 0..<count {
            destination[i] = Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)))
        }
        #endif
        for i in 0..<count {
            if !destination[i].isFinite { return false }
        }
        return true
    }

    static func floats(_ data: Data) -> [Float] {
        let count = data.count / MemoryLayout<Float>.stride
        guard count > 0 else { return [] }
        #if _endian(little)
        return Array(unsafeUninitializedCapacity: count) { dst, initializedCount in
            data.withUnsafeBytes { src in
                if let srcBase = src.baseAddress, let dstBase = dst.baseAddress {
                    _ = memcpy(dstBase, srcBase, count * MemoryLayout<Float>.stride)
                }
            }
            initializedCount = count
        }
        #else
        return data.withUnsafeBytes { bytes in
            (0..<count).map { Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
        #endif
    }

    static func output(_ value: ORTValue?, shape: [Int]) throws -> [Float] {
        guard let value, try value.tensorTypeAndShapeInfo().shape.map(\.intValue) == shape else {
            throw AnalysisError.invalid("Neural model output shape changed")
        }
        let values = floats(try value.tensorData() as Data)
        let allFinite = values.withUnsafeBufferPointer { ptr -> Bool in
            for i in 0..<ptr.count {
                if !ptr[i].isFinite { return false }
            }
            return true
        }
        guard allFinite else { throw AnalysisError.invalid("Non-finite neural model output") }
        return values
    }

    /// Starts bounded async encoding with 1..2 independent encoder workers that write
    /// tokens directly by index so output bytes are deterministic across decode order.
    func beginAsyncEncoding(workerCount: Int = 2) {
        if ready || asyncState != nil { return }
        syncWorker = nil
        syncTokenScratch.removeAll(keepingCapacity: false)
        times.removeAll(keepingCapacity: false)
        tokens.removeAll(keepingCapacity: false)
        quality.removeAll(keepingCapacity: false)
        asyncState = AsyncEncodingState(expectedTimes: expectedTimes, workerCount: workerCount,
                                        environment: environment, root: root, encoderAsset: bundle.files.encoder)
    }

    func enqueuePrepared(index: Int, target: Double, presentation: Double, chw: [Float],
                         quality rowQuality: [Float], geometry: NeuralImageGeometry) throws {
        guard let state = asyncState else {
            throw AnalysisError.invalid("Async neural encoder has not been started")
        }
        try state.enqueue(index: index, target: target, presentation: presentation,
                          chw: chw, quality: rowQuality, geometry: geometry)
    }

    func cancelAsyncEncoding() {
        asyncState?.cancelAndWait()
        asyncState = nil
    }

    func waitForAsyncEncoding() throws {
        guard let state = asyncState else { return }
        defer { asyncState = nil }
        let collected = try state.waitAndCollect()
        times = expectedTimes
        tokens = collected.tokens
        quality = collected.quality
        stageSeconds["encoderLoad"] = collected.loadSeconds
        stageSeconds["encoderInference", default: 0] += collected.inferenceSeconds
    }

    func encode(target: Double, presentation: Double, rgb: [Float], geometry: NeuralImageGeometry) throws {
        try Task.checkCancellation()
        guard asyncState == nil else {
            throw AnalysisError.invalid("Cannot mix synchronous and asynchronous neural encoding")
        }
        guard times.count < expectedTimes.count, abs(target - expectedTimes[times.count]) < 1e-8 else {
            throw AnalysisError.invalid("Neural image samples arrived out of order")
        }
        if syncWorker == nil {
            let began = Date()
            let verifiedURL = try Self.verifyAsset(root, bundle.files.encoder)
            syncWorker = try EncoderWorker(environment: environment, modelPath: verifiedURL.path,
                                           intraOpNumThreads: Self.defaultEncoderIntraOpThreads)
            stageSeconds["encoderLoad"] = Date().timeIntervalSince(began)
            if times.isEmpty {
                times.reserveCapacity(expectedTimes.count)
                tokens.reserveCapacity(expectedTimes.count * NeuralRallyContract.tokenDimension)
                quality.reserveCapacity(expectedTimes.count * 6)
            }
            if syncTokenScratch.count != NeuralRallyContract.tokenDimension {
                syncTokenScratch = [Float](repeating: 0, count: NeuralRallyContract.tokenDimension)
            }
        }
        try autoreleasepool {
            var began = Date()
            let chw = try NeuralRallyContract.normalizedCHW(rgb: rgb)
            var rowQuality = try NeuralRallyContract.quality(chw: chw, geometry: geometry)
            // MediaCodec's contract records integer-microsecond presentation times.
            rowQuality[5] = Float((presentation * 1_000_000).rounded() / 1_000_000 - target)
            stageSeconds["imagePreparation", default: 0] += Date().timeIntervalSince(began)
            began = Date()
            try syncTokenScratch.withUnsafeMutableBufferPointer { dst in
                try syncWorker!.run(chw: chw, geometry: geometry, writingTokensTo: dst.baseAddress!)
            }
            stageSeconds["encoderInference", default: 0] += Date().timeIntervalSince(began)
            times.append(target)
            tokens.append(contentsOf: syncTokenScratch)
            quality.append(contentsOf: rowQuality)
        }
    }

    func finishEmbeddings() throws {
        if asyncState != nil { try waitForAsyncEncoding() }
        guard ready else { throw AnalysisError.invalid("Video did not produce all required neural image features") }
        syncWorker = nil
        syncTokenScratch.removeAll(keepingCapacity: false)
        if !cacheHit && !persisted {
            let bytes = tokens.withUnsafeBytes { Data($0) }
            let writer = PropertyListEncoder(); writer.outputFormat = .binary
            try writer.encode(Cache(identity: identity, times: times, tokens: bytes, quality: quality)).write(to: cacheURL, options: .atomic)
            persisted = true
        }
    }

    func run(times avTimes: [Double], contextual: [Float], start: Double, end: Double,
             progress: (Double, String) -> Void) throws -> (intervals: [Interval], scores: NeuralRallyScores) {
        try finishEmbeddings()
        let began = Date(), temporal = try session(bundle.files.temporal, intraOpNumThreads: Self.defaultStandaloneIntraOpThreads)
        var probabilities = [Float](repeating: 0, count: avTimes.count * 4)
        let chunks = try NeuralRallyContract.chunkPlan(rows: avTimes.count)
        var cachedChunkRows = -1
        var featureData: NSMutableData?
        var logitsData: NSMutableData?
        var temporalInputs: [String: ORTValue] = [:]
        var temporalOutputs: [String: ORTValue] = [:]
        var logitsTensor: ORTValue?
        var logitsScratch: [Float] = []

        for (index, chunk) in chunks.enumerated() {
            try Task.checkCancellation()
            try autoreleasepool {
                let rowCount = chunk.input.count
                let values = try NeuralRallyContract.fuse(times: avTimes, contextual: contextual, embeddingTimes: times,
                    tokens: tokens, quality: quality, config: config, rows: chunk.input)
                if rowCount != cachedChunkRows {
                    guard let fData = NSMutableData(length: rowCount * NeuralRallyContract.fusedDimension * MemoryLayout<Float>.stride),
                          let lData = NSMutableData(length: rowCount * 4 * MemoryLayout<Float>.stride) else {
                        throw AnalysisError.invalid("Unable to allocate neural temporal buffers")
                    }
                    let fTensor = try ORTValue(tensorData: fData, elementType: .float,
                                               shape: [1, NSNumber(value: rowCount), NSNumber(value: NeuralRallyContract.fusedDimension)])
                    let lTensor = try ORTValue(tensorData: lData, elementType: .float,
                                               shape: [1, NSNumber(value: rowCount), 4])
                    featureData = fData
                    logitsData = lData
                    logitsTensor = lTensor
                    temporalInputs = ["features": fTensor]
                    temporalOutputs = ["logits": lTensor]
                    logitsScratch = [Float](repeating: 0, count: rowCount * 4)
                    cachedChunkRows = rowCount
                }
                Self.copyFloatsToBuffer(values, offset: 0, count: values.count, destination: featureData!.mutableBytes)
                try temporal.run(withInputs: temporalInputs, outputs: temporalOutputs, runOptions: nil)
                guard try logitsTensor!.tensorTypeAndShapeInfo().shape.map(\.intValue) == [1, rowCount, 4] else {
                    throw AnalysisError.invalid("Neural model output shape changed")
                }
                let logitsFinite = logitsScratch.withUnsafeMutableBufferPointer { dst -> Bool in
                    Self.copyFloatsFromBuffer(logitsData!.bytes, count: rowCount * 4, to: dst.baseAddress!)
                }
                guard logitsFinite else { throw AnalysisError.invalid("Non-finite neural model output") }
                let lower = chunk.input.lowerBound
                logitsScratch.withUnsafeBufferPointer { srcPtr in
                    probabilities.withUnsafeMutableBufferPointer { dstPtr in
                        let src = srcPtr.baseAddress!
                        let dst = dstPtr.baseAddress!
                        for row in chunk.core {
                            let srcOffset = (row - lower) * 4
                            let dstOffset = row * 4
                            for column in 0..<4 {
                                dst[dstOffset + column] = Float(1 / (1 + exp(-Double(src[srcOffset + column]))))
                            }
                        }
                    }
                }
            }
            progress(Double(index + 1) / Double(chunks.count), "Finding rallies \(index + 1)/\(chunks.count)")
        }
        stageSeconds["temporalInference"] = Date().timeIntervalSince(began)
        let ranges = try NeuralRallyContract.decode(times: avTimes, probabilities: probabilities, duration: end, decoder: config.decoder).compactMap { value -> Interval? in
            let left = max(start, value.start), right = min(end, value.end)
            return right > left ? Interval(start: left, end: right, confidence: value.confidence, agreement: "neural") : nil
        }
        return (ranges, try NeuralRallyScores(modelId: model.modelId, times: avTimes, probabilities: probabilities))
    }
}
