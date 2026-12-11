import CryptoKit
import Foundation
import XCTest
@testable import VolleyCore

final class CorePerfParityTests: XCTestCase {
    private struct GoldenMetadata: Decodable, Sendable {
        let rows: Int
        let columns: Int
        let timesBytes: Int
        let duration: Double
        let names: [String]
    }

    private var fixtures: URL {
        if let path = ProcessInfo.processInfo.environment["VOLLEY_FIXTURES"] {
            return URL(fileURLWithPath: path)
        }
        return URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")
    }

    private func fixtureURL(_ name: String) -> URL {
        fixtures.appendingPathComponent(name)
    }

    private func fixtureData(_ name: String) throws -> Data {
        try Data(contentsOf: fixtureURL(name))
    }

    private func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
    }

    private func floatHash(_ values: [Float]) -> String {
        var bytes = Data(capacity: values.count * 4)
        for value in values { appendLittleEndian(value.bitPattern, to: &bytes) }
        return sha256Hex(bytes)
    }

    private func intervalHash(_ values: [Interval]) -> String {
        var bytes = Data(capacity: values.count * 20)
        for value in values {
            appendLittleEndian(value.start.bitPattern, to: &bytes)
            appendLittleEndian(value.end.bitPattern, to: &bytes)
            appendLittleEndian(value.confidence.bitPattern, to: &bytes)
        }
        return sha256Hex(bytes)
    }

    private func serveHash(_ values: [Serve]) -> String {
        var bytes = Data(capacity: values.count * 12)
        for value in values {
            appendLittleEndian(value.time.bitPattern, to: &bytes)
            appendLittleEndian(value.confidence.bitPattern, to: &bytes)
        }
        return sha256Hex(bytes)
    }

    private func assertBitExact(_ actual: [Float], _ expected: [Float], _ label: String = "",
                                file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.count, expected.count, label, file: file, line: line)
        for i in 0..<min(actual.count, expected.count) {
            if actual[i].bitPattern != expected[i].bitPattern {
                XCTFail("\(label) mismatch at index \(i): actual=\(actual[i]) (\(actual[i].bitPattern)) expected=\(expected[i]) (\(expected[i].bitPattern))",
                        file: file, line: line)
                return
            }
        }
    }

    // MARK: - Reference scalar implementations

    private static func referenceRollingPercentile(_ values: [Float], window: Int, percentile: Double) -> [Float] {
        var sorted: [Float] = []
        var output = [Float](repeating: 0, count: values.count)
        for i in values.indices {
            func insertion(_ value: Float) -> Int {
                var left = 0, right = sorted.count
                while left < right {
                    let mid = (left + right) / 2
                    if sorted[mid] < value { left = mid + 1 } else { right = mid }
                }
                return left
            }
            sorted.insert(values[i], at: insertion(values[i]))
            if i >= window { sorted.remove(at: insertion(values[i - window])) }
            let position = Double(sorted.count - 1) * percentile
            let lower = Int(floor(position)), upper = Int(ceil(position))
            let fraction = position - Double(lower)
            output[i] = Float(Double(sorted[lower]) * (1 - fraction) + Double(sorted[upper]) * fraction)
        }
        return output
    }

    private static func referenceRadix2FFTMagnitudes(_ input: [Float]) -> [Float] {
        let size = input.count
        let levels = size.trailingZeroBitCount
        let cosines = (0..<size / 2).map { cos(2 * Double.pi * Double($0) / Double(size)) }
        let sines = (0..<size / 2).map { sin(2 * Double.pi * Double($0) / Double(size)) }
        var real = [Double](repeating: 0, count: size)
        var imaginary = [Double](repeating: 0, count: size)
        for i in 0..<size {
            var reversed = 0, bits = i
            for _ in 0..<levels { reversed = (reversed << 1) | (bits & 1); bits >>= 1 }
            real[reversed] = Double(input[i])
        }
        var block = 2
        while block <= size {
            let half = block >> 1
            let tableStep = size / block
            for start in stride(from: 0, to: size, by: block) {
                for j in 0..<half {
                    let table = j * tableStep, even = start + j, odd = even + half
                    let oddReal = real[odd] * cosines[table] + imaginary[odd] * sines[table]
                    let oddImaginary = -real[odd] * sines[table] + imaginary[odd] * cosines[table]
                    real[odd] = real[even] - oddReal
                    imaginary[odd] = imaginary[even] - oddImaginary
                    real[even] += oddReal
                    imaginary[even] += oddImaginary
                }
            }
            block <<= 1
        }
        return (0...size / 2).map { Float(hypot(real[$0], imaginary[$0])) }
    }

    private static func referenceRanks(_ values: [Float], rows: Int, columns: Int) -> [Float] {
        if rows == 0 { return [] }
        if rows == 1 { return [Float](repeating: 0.5, count: columns) }
        var output = [Float](repeating: 0, count: values.count)
        for column in 0..<columns {
            let order = (0..<rows).sorted { values[$0 * columns + column] < values[$1 * columns + column] }
            var start = 0
            while start < rows {
                var end = start + 1
                while end < rows && values[order[end] * columns + column] == values[order[start] * columns + column] {
                    end += 1
                }
                let rank = Float(Double(start + end - 1) / 2 / Double(rows - 1))
                for i in start..<end { output[order[i] * columns + column] = rank }
                start = end
            }
        }
        return output
    }

    private static func referenceQuantile(_ values: [Float], _ percentile: Double) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let position = Double(values.count - 1) * max(0, min(1, percentile))
        let lower = Int(position.rounded(.down))
        let upper = Int(position.rounded(.up))
        let weight = position - Double(lower)
        return Float(Double(sorted[lower]) * (1 - weight) + Double(sorted[upper]) * weight)
    }

    private static func referenceContextualize(times: [Double], base: [Float], names: [String]) -> [Float] {
        let columns = names.count
        let width = columns * FeatureMath.contextOffsets.count
        var ranked = referenceRanks(base, rows: times.count, columns: columns)
        for column in names.indices where FeatureMath.absolute.contains(names[column]) {
            for row in times.indices { ranked[row * columns + column] = base[row * columns + column] }
        }
        var output = [Float](repeating: 0, count: times.count * width)
        for (block, offset) in FeatureMath.contextOffsets.enumerated() {
            for row in times.indices {
                let source = FeatureMath.nearest(times, times[row] + Double(offset))
                for column in 0..<columns {
                    output[row * width + block * columns + column] = ranked[source * columns + column]
                }
            }
        }
        return output
    }

    private static func referenceRollingMean(_ values: [Float], window: Int, future: Bool) -> [Float] {
        var cumulative = [Double](repeating: 0, count: values.count + 1)
        for i in values.indices { cumulative[i + 1] = cumulative[i] + Double(values[i]) }
        return values.indices.map { i in
            let start = future ? i : max(0, i - max(1, window) + 1)
            let end = future ? min(values.count, i + max(1, window)) : i + 1
            return Float((cumulative[end] - cumulative[start]) / Double(end - start))
        }
    }

    private static func referenceTemporalFeatures(visual: [Float], rows: Int) -> [Float] {
        func column(_ name: String) -> [Float] {
            let index = FeatureSchema.frame.firstIndex(of: name)!
            return (0..<rows).map { visual[$0 * 73 + index] }
        }
        let motion = column("player_motion_mean"), zones = column("player_motion_active_zone_fraction")
        let past = referenceRollingMean(motion, window: 4, future: false)
        let future = referenceRollingMean(motion, window: 2, future: true)
        let pastZones = referenceRollingMean(zones, window: 4, future: false)
        let futureZones = referenceRollingMean(zones, window: 2, future: true)
        let changes = ["player_motion_centroid_x", "player_motion_centroid_y", "player_motion_spread_x", "player_motion_spread_y"].map { name in
            let values = column(name)
            return zip(referenceRollingMean(values, window: 4, future: true),
                       referenceRollingMean(values, window: 4, future: false)).map(-)
        }
        var result: [Float] = []
        for row in 0..<rows {
            let collapse = max(past[row] - future[row], 0)
            let squares = changes.reduce(0.0) { $0 + Double($1[row] * $1[row]) }
            result += [
                max(future[row] - past[row], 0),
                collapse,
                collapse * max(pastZones[row] - futureZones[row], 0),
                Float(sqrt(squares)) * min(1, (past[row] + future[row]) / 0.015)
            ]
        }
        return result
    }

    // MARK: - AudioFeatureExtractor & Radix2FFT & rollingPercentile tests

    func testAudioStreamingChunkSizesPrimingGapsOverlapsAndPoolingOrder() throws {
        let rate = 48_000
        let totalSamples = rate * 3 + 1234 // > 145k samples to exercise multiple sourceBuffer compactions
        let signal: [Float] = (0..<totalSamples).map { i in
            let t = Double(i) / Double(rate)
            let carrier = 0.45 * sin(2 * Double.pi * 520 * t) + 0.25 * cos(2 * Double.pi * 2100 * t)
            let transient = (i % 12_000 < 300) ? 0.28 * sin(2 * Double.pi * 4300 * t) : 0.0
            return Float(max(-0.99, min(0.99, carrier + transient)))
        }

        func feedSegment(_ extractor: AudioFeatureExtractor, range: Range<Int>, timeOffset: Double, chunkSizes: [Int]) throws {
            var offset = range.lowerBound
            var step = 0
            while offset < range.upperBound {
                let count = min(chunkSizes[step % chunkSizes.count], range.upperBound - offset)
                let slice = Array(signal[offset..<(offset + count)])
                let timestamp = Double(offset) / Double(rate) + timeOffset
                try extractor.push(slice, timestampSeconds: timestamp, sampleRate: rate)
                offset += count
                step += 1
            }
        }

        func feed(_ extractor: AudioFeatureExtractor, chunkSizes: [Int]) throws {
            // Segment 1: negative priming (-0.025s = -1200 frames at 48 kHz).
            try feedSegment(extractor, range: 0..<48_000, timeOffset: -0.025, chunkSizes: chunkSizes)
            // Partial overlap (500 overlapped samples + 4000 fresh samples).
            try extractor.push(Array(signal[47_500..<52_000]),
                               timestampSeconds: Double(47_500) / Double(rate) - 0.025,
                               sampleRate: rate)
            // Segment 2: contiguous continuation.
            try feedSegment(extractor, range: 52_000..<72_000, timeOffset: -0.025, chunkSizes: chunkSizes)
            // Full duplicate overlap (completely trimmed).
            try extractor.push(Array(signal[68_000..<70_000]),
                               timestampSeconds: Double(68_000) / Double(rate) - 0.025,
                               sampleRate: rate)
            // Segment 3: explicit +0.075s (3600-sample) silence gap at exact sample 72,000.
            try feedSegment(extractor, range: 72_000..<totalSamples, timeOffset: -0.025 + 0.075, chunkSizes: chunkSizes)
        }

        let bigChunks = AudioFeatureExtractor()
        try feed(bigChunks, chunkSizes: [8192])

        let smallChunks = AudioFeatureExtractor()
        try feed(smallChunks, chunkSizes: [137, 513, 257, 1024, 61, 4099])

        let monotonicTimes = stride(from: 0.0, through: 3.1, by: 0.25).map { $0 }
        let bigResult = try bigChunks.finishAndPool(monotonicTimes)
        let smallResult = try smallChunks.finishAndPool(monotonicTimes)

        XCTAssertEqual(smallChunks.resampledOutputSamples, bigChunks.resampledOutputSamples)
        XCTAssertEqual(smallChunks.audioFeatureFrameCount, bigChunks.audioFeatureFrameCount)
        assertBitExact(smallResult, bigResult, "Streaming chunk-size invariance")

        // Verify empty analysisTimes returns empty cleanly (no range trap).
        XCTAssertEqual(try smallChunks.finishAndPool([]), [])

        // Verify non-monotonic pooling matches monotonic two-pointer pooling bit-for-bit.
        let reversedTimes = Array(monotonicTimes.reversed())
        let reversedResult = try smallChunks.finishAndPool(reversedTimes)
        let columns = AudioFeatureExtractor.featureNames.count
        for row in monotonicTimes.indices {
            let expectedSlice = Array(smallResult[(row * columns)..<((row + 1) * columns)])
            let reversedRow = monotonicTimes.count - 1 - row
            let actualSlice = Array(reversedResult[(reversedRow * columns)..<((reversedRow + 1) * columns)])
            assertBitExact(actualSlice, expectedSlice, "Non-monotonic pooling row \(row)")
        }
    }

    func testRadix2FFTReusableBuffersMatchReferenceAcrossFrames() {
        let fft = Radix2FFT(size: 1024)
        var reusableOutput = [Float](repeating: -1, count: 513)
        for frame in 0..<8 {
            let input: [Float] = (0..<1024).map { i in
                if frame == 0 { return i == 0 ? 1 : 0 }
                if frame == 1 { return 0 }
                let angle = Double(i * (frame + 3)) * 0.071
                return Float(sin(angle) * 0.6 + cos(angle * 3.1) * 0.35)
            }
            let expected = Self.referenceRadix2FFTMagnitudes(input)
            fft.magnitudes(input, into: &reusableOutput)
            assertBitExact(reusableOutput, expected, "Radix2FFT reusable frame \(frame)")
            assertBitExact(fft.magnitudes(input), expected, "Radix2FFT allocating frame \(frame)")
        }
    }

    func testRollingPercentileEdgeCasesAreBitExact() {
        let cases: [(String, [Float], Int, Double)] = [
            ("empty", [], 10, 0.2),
            ("single", [4.25], 10, 0.2),
            ("window1", [5, 1, 1, 9, -3, 2, 2, 0], 1, 0.2),
            ("window2_ties", [3, 3, 1, 1, 5, 5, 2, 2, 2], 2, 0.5),
            ("constant", [Float](repeating: 0.125, count: 250), 200, 0.2),
            ("ascending", (0..<300).map { Float($0) * 0.1 }, 50, 0.2),
            ("descending", (0..<300).map { Float(300 - $0) * 0.1 }, 50, 0.8),
            ("heavy_ties_and_extremes", (0..<500).map { i in
                let bucket = (i * 37 + 11) % 13
                return bucket < 6 ? 0.0 : Float(bucket - 5) / 7.0
            }, 200, 0.2),
            ("percentile_0", (0..<120).map { Float(($0 * 53) % 97 - 48) / 16 }, 25, 0.0),
            ("percentile_1", (0..<120).map { Float(($0 * 53) % 97 - 48) / 16 }, 25, 1.0),
            ("pseudo_random", (0..<600).map { i in
                Float(((i * 1103515245 + 12345) & 0x7FFF) - 16384) / 4096.0
            }, 200, 0.2),
        ]
        for (name, values, window, percentile) in cases {
            let actual = AudioFeatureExtractor.rollingPercentile(values, window: window, percentile: percentile)
            let expected = Self.referenceRollingPercentile(values, window: window, percentile: percentile)
            assertBitExact(actual, expected, "rollingPercentile(\(name))")
        }
    }

    // MARK: - FeatureMath & TemporalFeatures parity tests

    func testFeatureMathRanksParityAcrossSizesAndTies() throws {
        XCTAssertEqual(try FeatureMath.ranks([], rows: 0, columns: 3), [])
        XCTAssertEqual(try FeatureMath.ranks([42, -7, 0], rows: 1, columns: 3), [0.5, 0.5, 0.5])

        for rows in [2, 5, 24, 25, 64, 300] {
            for columns in [1, 7, 104] {
                if rows == 300 && columns == 7 { continue }
                let values: [Float] = (0..<(rows * columns)).map { idx in
                    let col = idx % columns
                    let row = idx / columns
                    switch col % 5 {
                    case 0: return 1.0 // all ties
                    case 1: return Float(row) // already sorted
                    case 2: return Float(rows - row) // reverse sorted
                    case 3: return Float((row * 17 + col * 31) % 7) // heavy ties
                    default: return Float(((row * 73 + col * 19) % 251) - 125) / 37.0
                    }
                }
                let actual = try FeatureMath.ranks(values, rows: rows, columns: columns)
                let expected = Self.referenceRanks(values, rows: rows, columns: columns)
                assertBitExact(actual, expected, "ranks(\(rows)x\(columns))")
            }
        }
    }

    func testFeatureMathQuantileQuickSelectBitExact() {
        let arrays: [(String, [Float])] = [
            ("empty", []),
            ("one", [3.5]),
            ("two", [9.0, -2.0]),
            ("three_ties", [4.0, 4.0, 4.0]),
            ("heavy_zeros", (0..<1000).map { $0 % 10 == 0 ? Float($0) / 100.0 : 0.0 }),
            ("sorted", (0..<513).map { Float($0) * 0.25 }),
            ("reverse", (0..<513).map { Float(513 - $0) * 0.25 }),
            ("unsorted_large", (0..<2500).map { i in
                Float(((i * 48271 + 97) % 1009) - 504) / 33.0
            }),
        ]
        let percentiles = [-0.25, 0.0, 0.01, 0.2, 0.5, 0.85, 0.9, 0.99, 1.0, 1.5]
        for (name, values) in arrays {
            let copy = values
            for p in percentiles {
                let actual = FeatureMath.quantile(values, p)
                let expected = Self.referenceQuantile(values, p)
                XCTAssertEqual(actual.bitPattern, expected.bitPattern, "quantile(\(name), \(p))")
            }
            assertBitExact(values, copy, "quantile must not mutate input (\(name))")
        }
    }

    func testFeatureMathContextualizeRollingMeanAndTemporalFeaturesParity() throws {
        // Single-row contextualize with absolute and ranked columns.
        let singleBase: [Float] = [10.0, 0.75, -3.0, 0.2]
        let singleNames = ["motion", "focus_quality", "audio_rms", "audio_available"]
        let singleActual = try FeatureMath.contextualize(times: [1.5], base: singleBase, names: singleNames)
        let singleExpected = Self.referenceContextualize(times: [1.5], base: singleBase, names: singleNames)
        assertBitExact(singleActual, singleExpected, "contextualize single row")

        // Full 104-column matrix with irregular strictly-increasing timestamps.
        let rows = 200
        let columns = FeatureSchema.base.count
        var times = [Double](repeating: 0, count: rows)
        var t = 0.0
        for row in 0..<rows {
            times[row] = t
            t += (row % 11 == 0) ? 0.65 : ((row % 5 == 0) ? 0.125 : 0.25)
        }
        let base: [Float] = (0..<(rows * columns)).map { idx in
            let row = idx / columns
            let col = idx % columns
            return Float(((row * 41 + col * 29) % 199) - 99) / 50.0
        }
        let actualContext = try FeatureMath.contextualize(times: times, base: base, names: FeatureSchema.base)
        let expectedContext = Self.referenceContextualize(times: times, base: base, names: FeatureSchema.base)
        assertBitExact(actualContext, expectedContext, "contextualize 200x104")

        // Rolling mean edge cases and both directions.
        let series: [Float] = (0..<120).map { Float(($0 * 23) % 41 - 20) / 10.0 }
        for window in [1, 2, 4, 20, 40, 200] {
            for future in [false, true] {
                assertBitExact(FeatureMath.rollingMean(series, window: window, future: future),
                               Self.referenceRollingMean(series, window: window, future: future),
                               "rollingMean(w=\(window), future=\(future))")
            }
        }
        XCTAssertEqual(FeatureMath.rollingMean([], window: 4, future: false), [])
        XCTAssertEqual(FeatureMath.rollingMean([], window: 4, future: true), [])

        // TemporalFeatures parity across empty, 1, 5, and 200 rows.
        for rowCount in [0, 1, 5, 200] {
            let visual: [Float] = (0..<(rowCount * 73)).map { idx in
                let r = idx / 73
                let c = idx % 73
                return Float(((r * 19 + c * 13) % 101)) / 2500.0
            }
            let actualTemporal = try TemporalFeatures.generate(visual: visual, rows: rowCount)
            let expectedTemporal = Self.referenceTemporalFeatures(visual: visual, rows: rowCount)
            assertBitExact(actualTemporal, expectedTemporal, "TemporalFeatures(\(rowCount))")
        }
    }

    // MARK: - ModelRunner & SuppressionModelRunner single-pass decode & cache tests

    func testModelRunnerAndSuppressionCachedLoadersAndGoldenParity() async throws {
        let metadata = try JSONDecoder().decode(GoldenMetadata.self, from: fixtureData("golden.json"))
        let binary = try fixtureData("base.bin")
        let times: [Double] = binary.withUnsafeBytes { bytes in
            (0..<metadata.rows).map {
                Double(bitPattern: UInt64(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self)))
            }
        }
        let base: [Float] = binary.withUnsafeBytes { bytes in
            (0..<(metadata.rows * metadata.columns)).map {
                Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: metadata.timesBytes + $0 * 4, as: UInt32.self)))
            }
        }
        let contextual = try FeatureMath.contextualize(times: times, base: base, names: metadata.names)
        XCTAssertEqual(floatHash(contextual), "17e9efebfe5a8d76f9c254197d0fc0b6474fffb4931133f5088c4640e87d894f")

        let allURL = fixtureURL("model-1ca43e38eefc.json")
        let allSha = "d2c2c11e8fed8b6c6ad77d244b613e81d5bab101939a8f57be5166b45ebca78f"
        let allData = try Data(contentsOf: allURL)

        // Fail closed on wrong SHA-256.
        XCTAssertThrowsError(try ModelRunner.cached(url: allURL, expectedSha256: String(repeating: "0", count: 64)))

        // Single-pass decode vs URL cache vs data cache + concurrent cache access.
        let direct = try ModelRunner(data: allData).run(times: times, contextual: contextual, duration: metadata.duration)
        let fromURL = try ModelRunner.cached(url: allURL, expectedSha256: allSha)
            .run(times: times, contextual: contextual, duration: metadata.duration)
        let fromDataCache = try ModelRunner.cached(data: allData, cacheKey: "test-model-all-\(allSha)")
            .run(times: times, contextual: contextual, duration: metadata.duration)
        let evidenceOnly = try ModelRunner.cached(url: allURL, expectedSha256: allSha)
            .runEvidence(times: times, contextual: contextual, duration: metadata.duration)

        assertBitExact(fromURL.rallyProbabilities, direct.rallyProbabilities, "ModelRunner cached URL rally")
        assertBitExact(fromDataCache.rallyProbabilities, direct.rallyProbabilities, "ModelRunner cached data rally")
        assertBitExact(evidenceOnly.rallyProbabilities, direct.rallyProbabilities, "ModelRunner evidence rally")
        assertBitExact(evidenceOnly.serveProbabilities, direct.serveProbabilities, "ModelRunner evidence serve")
        assertBitExact(evidenceOnly.deadStateProbabilities, direct.deadStateProbabilities, "ModelRunner evidence dead")
        XCTAssertEqual(evidenceOnly.serveDetections, direct.serveDetections)
        XCTAssertTrue(evidenceOnly.intervals.isEmpty)

        XCTAssertEqual(floatHash(fromURL.rallyProbabilities), "6da53296d24fd84de1678ef283d80207467894feb5f15d8123532a07fe739626")
        XCTAssertEqual(floatHash(fromURL.serveProbabilities), "49b0f0ef35ac342e5ab84970ef527071570a43f91514f17bc25b279c66c8019d")
        XCTAssertEqual(floatHash(fromURL.deadStateProbabilities), "4d68cd779ddaf2e002d2feec09f9fac059cf60334709f33b293fab58a5ce3594")
        XCTAssertEqual(intervalHash(fromURL.intervals), "a0a198cf0fb7c7240eff90c164d23326c1ca5fc48d94aedb34efb9d66ab60224")
        XCTAssertEqual(serveHash(fromURL.serveDetections), "1f670436a2a8071cc91b53cc0db72d1be42f920718f3966bec7739382d6304b7")

        // Verify URL cache invalidates and fails closed if the underlying file changes.
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("core-perf-cache-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let tempModelURL = tempDir.appendingPathComponent("model.json")
        try allData.write(to: tempModelURL)
        _ = try ModelRunner.cached(url: tempModelURL, expectedSha256: allSha)
        try Data("{\"corrupted\":true}".utf8).write(to: tempModelURL)
        XCTAssertThrowsError(try ModelRunner.cached(url: tempModelURL, expectedSha256: allSha))

        // SuppressionModelRunner cached loader + golden consistency + fail-closed invalidation.
        let suppressionURL = fixtureURL("suppression-overlap-exclusion-retrained.json")
        let suppressionData = try Data(contentsOf: suppressionURL)
        XCTAssertThrowsError(try SuppressionModelRunner.cached(url: suppressionURL, expectedSha256: String(repeating: "f", count: 64)))

        let suppressionFromURL = try SuppressionModelRunner.cached(url: suppressionURL)
            .run(times: times, contextual: contextual, duration: metadata.duration)
        let suppressionFromData = try SuppressionModelRunner.cached(data: suppressionData, cacheKey: "test-suppression-\(SuppressionModelRunner.assetSha256)")
            .run(times: times, contextual: contextual, duration: metadata.duration)

        assertBitExact(suppressionFromURL.probabilities, suppressionFromData.probabilities, "Suppression cached parity")
        XCTAssertEqual(suppressionFromURL.decodedIntervals, suppressionFromData.decodedIntervals)
        XCTAssertEqual(floatHash(suppressionFromURL.probabilities), "e1505b23794bc17d655da41d985661394bb0d7ef38104ea563c7c7762b97d4d7")
        XCTAssertEqual(intervalHash(suppressionFromURL.decodedIntervals), "3a6027428389b5c1624473d9c27b75c7d13254be60ca094c3248134b63e77563")

        let tempSuppressionURL = tempDir.appendingPathComponent("suppression.json")
        try suppressionData.write(to: tempSuppressionURL)
        _ = try SuppressionModelRunner.cached(url: tempSuppressionURL)
        try Data("{}".utf8).write(to: tempSuppressionURL)
        XCTAssertThrowsError(try SuppressionModelRunner.cached(url: tempSuppressionURL))

        // Concurrent cache access across tasks under Swift 6 concurrency.
        let duration = metadata.duration
        let concurrentHashes = try await withThrowingTaskGroup(of: (String, String).self) { group in
            for _ in 0..<4 {
                group.addTask {
                    let runner = try ModelRunner.cached(url: allURL, expectedSha256: allSha)
                    let supp = try SuppressionModelRunner.cached(url: suppressionURL)
                    let modelOut = try runner.run(times: times, contextual: contextual, duration: duration)
                    let suppOut = try supp.run(times: times, contextual: contextual, duration: duration)
                    var modelBytes = Data(capacity: modelOut.rallyProbabilities.count * 4)
                    for v in modelOut.rallyProbabilities {
                        var bits = v.bitPattern.littleEndian
                        withUnsafeBytes(of: &bits) { modelBytes.append(contentsOf: $0) }
                    }
                    var suppBytes = Data(capacity: suppOut.probabilities.count * 4)
                    for v in suppOut.probabilities {
                        var bits = v.bitPattern.littleEndian
                        withUnsafeBytes(of: &bits) { suppBytes.append(contentsOf: $0) }
                    }
                    let mHash = SHA256.hash(data: modelBytes).map { String(format: "%02x", $0) }.joined()
                    let sHash = SHA256.hash(data: suppBytes).map { String(format: "%02x", $0) }.joined()
                    return (mHash, sHash)
                }
            }
            var collected: [(String, String)] = []
            for try await pair in group { collected.append(pair) }
            return collected
        }
        XCTAssertEqual(concurrentHashes.count, 4)
        for (mHash, sHash) in concurrentHashes {
            XCTAssertEqual(mHash, "6da53296d24fd84de1678ef283d80207467894feb5f15d8123532a07fe739626")
            XCTAssertEqual(sHash, "e1505b23794bc17d655da41d985661394bb0d7ef38104ea563c7c7762b97d4d7")
        }
    }
}
