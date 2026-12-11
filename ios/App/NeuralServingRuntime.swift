import Foundation
import OnnxRuntimeBindings

enum NeuralServingRuntime {
    private static let batchSize = 16
    private static let windowFloatsPerRow = 13 * 3843
    private static let featureFloatsPerRow = 249
    private static let logitFloatsPerRow = 6

    private static func session(_ bundle: NeuralServingBundle, resources: URL, environment: ORTEnv) throws -> ORTSession {
        let root = resources.appendingPathComponent("serving-models").appendingPathComponent(bundle.directory)
        let verifiedURL = try NeuralRallyRuntime.verifyAsset(root, bundle.file)
        let options = try NeuralRallyRuntime.makeSessionOptions(intraOpNumThreads: NeuralRallyRuntime.defaultStandaloneIntraOpThreads)
        return try ORTSession(env: environment, modelPath: verifiedURL.path, sessionOptions: options)
    }

    private static func infer(_ session: ORTSession, windows: [Float], features: [Float], rows: Int) throws -> [Float] {
        let outputs = try session.run(withInputs: [
            "windows": NeuralRallyRuntime.tensor(windows, [rows, 13, 3843]),
            "features": NeuralRallyRuntime.tensor(features, [rows, 249])
        ], outputNames: ["logits"], runOptions: nil)
        return try NeuralRallyRuntime.output(outputs["logits"], shape: [rows, 3, 2])
    }

    #if DEBUG
    static func checkGolden() throws {
        struct Golden: Decodable {
            struct Variant: Decodable { let modelId: String, logits: [Float] }
            let rows: Int, variants: [String: Variant]
        }
        let resources = Bundle.main.resourceURL!
        let golden = try JSONDecoder().decode(Golden.self, from: Data(contentsOf: resources.appendingPathComponent("neural-serving-golden.json")))
        let catalog = try NeuralServingManifest(data: Data(contentsOf: resources.appendingPathComponent("serving-models/manifest.json")))
        let environment = try NeuralRallyRuntime.sharedEnvironment()
        var windows = (0..<(golden.rows * 13 * 3843)).map { Float($0 % 101 - 50) / 100 }
        for row in 0..<golden.rows { for frame in 0..<13 {
            let base = (row * 13 + frame) * 3843
            windows[base + 3840] = 1; windows[base + 3841] = Float(frame - 6) / 6; windows[base + 3842] = 0
        } }
        let features = (0..<(golden.rows * 249)).map { Float($0 % 19 - 9) / 9 }
        for (key, bundle) in catalog.variants {
            let expected = golden.variants[key]!
            let actual = try infer(session(bundle, resources: resources, environment: environment), windows: windows, features: features, rows: golden.rows)
            guard expected.modelId == bundle.id, zip(actual, expected.logits).allSatisfy({ abs($0 - $1) < 0.00001 }) else {
                throw AnalysisError.invalid("Neural serving logits differ from the independent ONNX golden")
            }
        }
    }
    #endif

    static func evaluate(_ specialist: ServingSideOutput, model: RallyModel, url: URL, media: MediaDescription,
                         roi: AnalysisRegion, cacheFolder: URL, rallyRuntime: NeuralRallyRuntime? = nil,
                         progress: @Sendable (Double, String) -> Void) async throws -> ServingSideOutput {
        guard model.isNeural, let resources = Bundle.main.resourceURL else { throw AnalysisError.invalid("Missing neural serving-side resources") }
        let rallyAssets = resources.appendingPathComponent("rally-models")
        let rally = try NeuralRallyManifest(data: Data(contentsOf: rallyAssets.appendingPathComponent("manifest.json"))).bundle(for: model)
        let assets = resources.appendingPathComponent("serving-models")
        let bundle = try NeuralServingManifest(data: Data(contentsOf: assets.appendingPathComponent("manifest.json"))).bundle(for: rally)
        var result = specialist
        result.modelId = bundle.id; result.modelFingerprint = bundle.fingerprint
        guard !result.candidates.isEmpty else { return result }
        let needed = try NeuralServingContract.embeddingTimes(anchors: result.candidates.map(\.anchor), duration: media.duration)
        var embedding = rallyRuntime?.servingEmbeddings
        if rallyRuntime?.model != model || !Set(needed).isSubset(of: Set(embedding?.times ?? [])) {
            // Deferred scoring and clipped games need samples outside the rally window.
            // Use the exact same encoder/preprocessing with a sparse source-wide grid.
            let source = try ProjectArchive.sampledFingerprint(url: url)
            let geometry = String(decoding: try JSONEncoder().encode([roi.x, roi.y, roi.width, roi.height, media.duration, Double(media.rotation)]), as: UTF8.self)
            let runtime = try NeuralRallyRuntime(model: model, media: media, roi: roi, start: 0, end: media.duration,
                sourceIdentity: source + geometry + "serving-v1", cacheFolder: cacheFolder, servingTimes: needed)
            if !runtime.ready {
                try await MediaDecoder.embeddings(url: url, media: media, roi: roi, start: 0, end: media.duration, requestedTimes: needed,
                    progress: { progress($0 * 0.8, $1) }, embeddingFrame: { target, pts, rgb, geometry in
                        guard abs(pts - target) <= 0.25 + 1e-9 else { throw AnalysisError.invalid("Serving-side image timing is too sparse") }
                        try runtime.encode(target: target, presentation: pts, rgb: rgb, geometry: geometry)
                    })
            }
            try runtime.finishEmbeddings(); embedding = runtime.servingEmbeddings
        }
        guard let embedding else { throw AnalysisError.invalid("Missing serving-side image features") }
        let environment = try NeuralRallyRuntime.sharedEnvironment()
        let servingSession = try Self.session(bundle, resources: resources, environment: environment)
        let features = try NeuralServingContract.features(raw: result.rawFeatures, rows: result.candidates.count)
        let floatStride = MemoryLayout<Float>.stride
        let rowWindowBytes = windowFloatsPerRow * floatStride
        var cachedRows = -1
        var windowsData: NSMutableData?
        var featuresData: NSMutableData?
        var logitsData: NSMutableData?
        var batchInputs: [String: ORTValue] = [:]
        var batchOutputs: [String: ORTValue] = [:]
        var logitsTensor: ORTValue?
        var logitsScratch: [Float] = []
        var rowLogits = [Float](repeating: 0, count: logitFloatsPerRow)

        for start in stride(from: 0, to: result.candidates.count, by: batchSize) {
            try Task.checkCancellation()
            try autoreleasepool {
                let count = min(batchSize, result.candidates.count - start)
                if count != cachedRows {
                    guard let wData = NSMutableData(length: count * rowWindowBytes),
                          let fData = NSMutableData(length: count * featureFloatsPerRow * floatStride),
                          let lData = NSMutableData(length: count * logitFloatsPerRow * floatStride) else {
                        throw AnalysisError.invalid("Unable to allocate neural serving buffers")
                    }
                    let countNumber = NSNumber(value: count)
                    let wTensor = try ORTValue(tensorData: wData, elementType: .float, shape: [countNumber, 13, 3843])
                    let fTensor = try ORTValue(tensorData: fData, elementType: .float, shape: [countNumber, 249])
                    let lTensor = try ORTValue(tensorData: lData, elementType: .float, shape: [countNumber, 3, 2])
                    windowsData = wData
                    featuresData = fData
                    logitsData = lData
                    logitsTensor = lTensor
                    batchInputs = ["windows": wTensor, "features": fTensor]
                    batchOutputs = ["logits": lTensor]
                    logitsScratch = [Float](repeating: 0, count: count * logitFloatsPerRow)
                    cachedRows = count
                }
                let windowsBase = windowsData!.mutableBytes
                for row in 0..<count {
                    let window = try NeuralServingContract.window(times: embedding.times, tokens: embedding.tokens,
                        anchor: result.candidates[start + row].anchor, duration: media.duration)
                    guard window.count == windowFloatsPerRow else {
                        throw AnalysisError.invalid("Unexpected serving-side image window shape")
                    }
                    NeuralRallyRuntime.copyFloatsToBuffer(window, offset: 0, count: windowFloatsPerRow,
                                                          destination: windowsBase.advanced(by: row * rowWindowBytes))
                }
                NeuralRallyRuntime.copyFloatsToBuffer(features, offset: start * featureFloatsPerRow,
                                                      count: count * featureFloatsPerRow,
                                                      destination: featuresData!.mutableBytes)
                try servingSession.run(withInputs: batchInputs, outputs: batchOutputs, runOptions: nil)
                guard try logitsTensor!.tensorTypeAndShapeInfo().shape.map(\.intValue) == [count, 3, 2] else {
                    throw AnalysisError.invalid("Neural model output shape changed")
                }
                let logitsFinite = logitsScratch.withUnsafeMutableBufferPointer { dst -> Bool in
                    NeuralRallyRuntime.copyFloatsFromBuffer(logitsData!.bytes, count: count * logitFloatsPerRow, to: dst.baseAddress!)
                }
                guard logitsFinite else { throw AnalysisError.invalid("Non-finite neural model output") }
                for row in 0..<count {
                    let base = row * logitFloatsPerRow
                    for j in 0..<logitFloatsPerRow { rowLogits[j] = logitsScratch[base + j] }
                    result.candidates[start + row] = try NeuralServingContract.apply(
                        NeuralServingContract.decision(logits: rowLogits, bundle: bundle), to: result.candidates[start + row])
                }
            }
            progress(0.8 + 0.2 * Double(min(start + batchSize, result.candidates.count)) / Double(result.candidates.count), "Checking serve sides")
        }
        return result
    }
}
