import Foundation

/// Streaming mono PCM DSP matching Android's AudioFeatureExtractor. Feed source
/// presentation timestamps (including negative priming), then pool once decoding ends.
/// This mutable extractor belongs to one decoding task and is not thread safe.
public final class AudioFeatureExtractor {
    public static let targetSampleRate = 16_000
    public static let featureNames = [
        "audio_available", "audio_rms", "audio_peak", "audio_peak_to_rms",
        "audio_noise_floor", "audio_snr", "audio_spectral_flux", "audio_rms_novelty",
        "audio_onset_strength", "audio_contact_like_transient", "audio_onset_cadence",
        "audio_cadence_collapse", "audio_seconds_since_transient",
        "audio_noise_removed_broadband", "audio_noise_normalized_flux",
        "audio_band_80_250_snr", "audio_band_80_250_snr_flux",
        "audio_band_250_500_snr", "audio_band_250_500_snr_flux",
        "audio_band_500_1000_snr", "audio_band_500_1000_snr_flux",
        "audio_band_1000_2000_snr", "audio_band_1000_2000_snr_flux",
        "audio_band_2000_4000_snr", "audio_band_2000_4000_snr_flux",
        "audio_band_4000_7800_snr", "audio_band_4000_7800_snr_flux"
    ]
    private static let frameSamples = 800
    private static let frameSeconds = 0.05
    private static let fftSize = 1024
    private static let spectrumBins = fftSize / 2 + 1
    private static let sourceCompactThreshold = 4096
    private static let bandBounds = [(80, 250), (250, 500), (500, 1000),
                                     (1000, 2000), (2000, 4000), (4000, 7800)]
    private static let isMeanPooled: [Bool] = {
        var table = [Bool](repeating: false, count: featureNames.count)
        for index in [1, 4, 5, 10, 11, 12] { table[index] = true }
        return table
    }()
    private let fft = Radix2FFT(size: AudioFeatureExtractor.fftSize)
    private let window: [Float]
    private let bandRanges: [Range<Int>]
    private var rms: [Float] = [], peak: [Float] = [], spectralFlux: [Float] = []
    private var bandPower = [[Float]](repeating: [], count: 6)
    private var fftInput = [Float](repeating: 0, count: AudioFeatureExtractor.fftSize)
    private var currentSpectrum = [Float](repeating: 0, count: AudioFeatureExtractor.spectrumBins)
    private var previousSpectrum = [Float](repeating: 0, count: AudioFeatureExtractor.spectrumBins)
    private var hasPreviousSpectrum = false
    private var sourceRate = 0
    private var nextSourceFrame: Int64 = 0
    private var sourceBuffer: [Float] = []
    private var sourceHead = 0
    private var sourcePosition = 0.0
    private var outputFrame = [Float](repeating: 0, count: AudioFeatureExtractor.frameSamples)
    private var outputFrameLength = 0
    private var finished = false
    public private(set) var resampledOutputSamples: Int64 = 0
    public private(set) var performanceMilliseconds: [String: Double] = [:]
    public var audioFeatureFrameCount: Int { rms.count }

    public init() {
        window = (0..<Self.frameSamples).map {
            Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(Self.frameSamples - 1)))
        }
        bandRanges = Self.bandBounds.map { lower, upper in
            let bins = (0...Self.fftSize / 2).filter { bin in
                let frequency = Double(bin * Self.targetSampleRate) / Double(Self.fftSize)
                return frequency >= Double(lower) && frequency < Double(upper)
            }
            guard let first = bins.first, let last = bins.last else { return 0..<0 }
            return first..<(last + 1)
        }
        sourceBuffer.reserveCapacity(Self.sourceCompactThreshold)
        rms.reserveCapacity(256)
        peak.reserveCapacity(256)
        spectralFlux.reserveCapacity(256)
        for band in bandPower.indices { bandPower[band].reserveCapacity(256) }
    }

    public func push(_ mono: [Float], timestampSeconds: Double, sampleRate: Int) throws {
        guard !finished else { throw AnalysisError.invalid("Cannot push PCM after finishing audio") }
        guard sampleRate > 0, sampleRate <= 768_000, timestampSeconds.isFinite,
              abs(timestampSeconds) < Double(Int64.max / Int64(sampleRate)) - 1 else {
            throw AnalysisError.invalid("Expected normalized finite PCM, a valid timestamp and sample rate")
        }
        let validSamples = mono.withUnsafeBufferPointer { buffer -> Bool in
            for i in 0..<buffer.count {
                let sample = buffer[i]
                if !(sample.isFinite && abs(sample) <= 1) { return false }
            }
            return true
        }
        guard validSamples else {
            throw AnalysisError.invalid("Expected normalized finite PCM, a valid timestamp and sample rate")
        }
        guard sourceRate == 0 || sourceRate == sampleRate else {
            throw AnalysisError.invalid("Audio sample rate changed within the source track")
        }
        let started = Date.timeIntervalSinceReferenceDate
        defer { record("timeline_and_resample", started) }
        sourceRate = sampleRate
        // Java Math.round is floor(x + 0.5), including negative half ties.
        let startFrame = Int64(floor(timestampSeconds * Double(sampleRate) + 0.5))
        let primingFrames = Int(min(Int64(mono.count), max(0, -startFrame)))
        let presentedFrames = mono.count - primingFrames
        if presentedFrames == 0 { return }
        let presentedStart = startFrame + Int64(primingFrames)
        let gapFrames = max(0, presentedStart - nextSourceFrame)
        let overlapFrames = Int(min(Int64(presentedFrames), max(0, nextSourceFrame - presentedStart)))
        let trimFrames = primingFrames + overlapFrames
        if gapFrames > 0 { appendSilence(gapFrames) }
        if trimFrames < mono.count { appendSource(mono[trimFrames...]) }
        nextSourceFrame = max(nextSourceFrame, presentedStart + Int64(presentedFrames))
    }

    /// Returns row-major raw audio features in `featureNames` order. Pooling uses
    /// inclusive +/- 0.125-second windows at the caller's 4 Hz video timestamps.
    public func finishAndPool(_ analysisTimes: [Double], progress: (Double, String) -> Void = { _, _ in }) throws -> [Float] {
        guard analysisTimes.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw AnalysisError.invalid("Invalid audio pooling timestamps")
        }
        let started = Date.timeIntervalSinceReferenceDate
        defer { record("finish_and_pool", started) }
        progress(0.82, "Flushing resampler + final FFT frames")
        if !finished {
            let remaining = sourceBuffer.count - sourceHead
            if remaining > 0 {
                let step = Double(sourceRate) / Double(Self.targetSampleRate)
                while sourcePosition < Double(remaining) {
                    // Android flush intentionally uses the final source sample
                    // without the interpolation/quantization of regular output.
                    pushOutput(sourceBuffer[sourceHead + min(remaining - 1, Int(floor(sourcePosition)))])
                    sourcePosition += step
                }
            }
            if outputFrameLength > 0 {
                for i in outputFrameLength..<Self.frameSamples { outputFrame[i] = 0 }
                processFrame()
                outputFrameLength = 0
            }
            sourceBuffer.removeAll()
            sourceHead = 0
            finished = true
        }
        let columns = Self.featureNames.count
        let rowCount = analysisTimes.count
        var output = [Float](repeating: 0, count: rowCount * columns)
        if rms.isEmpty {
            progress(0.99, "No decoded audio frames to pool")
            return output
        }
        progress(0.88, "Computing audio ranks + rolling noise floors")
        let reductionStarted = Date.timeIntervalSinceReferenceDate
        let sources = try frameFeatureSources()
        record("whole_recording_audio_reductions", reductionStarted)
        let audioCount = rms.count
        let audioTimes = (0..<audioCount).map { (Double($0) + 0.5) * Self.frameSeconds }
        progress(0.95, "Pooling audio features to 4 Hz video timestamps")
        let poolingStarted = Date.timeIntervalSinceReferenceDate
        var leftBounds = [Int](repeating: 0, count: rowCount)
        var rightBounds = [Int](repeating: 0, count: rowCount)
        var monotonic = true
        if rowCount > 1 {
            for row in 1..<rowCount where analysisTimes[row] < analysisTimes[row - 1] {
                monotonic = false
                break
            }
        }
        analysisTimes.withUnsafeBufferPointer { timesPtr in
            audioTimes.withUnsafeBufferPointer { audioPtr in
                leftBounds.withUnsafeMutableBufferPointer { leftPtr in
                    rightBounds.withUnsafeMutableBufferPointer { rightPtr in
                        if monotonic {
                            var scanLeft = 0
                            var scanRight = 0
                            for row in 0..<rowCount {
                                let target = timesPtr[row]
                                let lowerTarget = target - 0.125
                                while scanLeft < audioCount && audioPtr[scanLeft] < lowerTarget { scanLeft += 1 }
                                let upperTarget = target + 0.125
                                while scanRight < audioCount && audioPtr[scanRight] <= upperTarget { scanRight += 1 }
                                var left = scanLeft
                                var right = scanRight
                                if right <= left {
                                    let position = floor((target / Self.frameSeconds - 0.5) + 0.5)
                                    left = Int(min(Double(audioCount - 1), max(0, position)))
                                    right = left + 1
                                }
                                leftPtr[row] = left
                                rightPtr[row] = right
                            }
                        } else {
                            for row in 0..<rowCount {
                                let target = timesPtr[row]
                                var left = Self.bound(audioPtr, target - 0.125, upper: false)
                                var right = Self.bound(audioPtr, target + 0.125, upper: true)
                                if right <= left {
                                    let position = floor((target / Self.frameSeconds - 0.5) + 0.5)
                                    left = Int(min(Double(audioCount - 1), max(0, position)))
                                    right = left + 1
                                }
                                leftPtr[row] = left
                                rightPtr[row] = right
                            }
                        }
                    }
                }
            }
        }
        output.withUnsafeMutableBufferPointer { outPtr in
            leftBounds.withUnsafeBufferPointer { leftPtr in
                rightBounds.withUnsafeBufferPointer { rightPtr in
                    for row in 0..<rowCount {
                        outPtr[row * columns] = 1
                    }
                    for column in 1..<columns {
                        let meanPool = Self.isMeanPooled[column]
                        sources[column].withUnsafeBufferPointer { srcPtr in
                            if meanPool {
                                for row in 0..<rowCount {
                                    let left = leftPtr[row], right = rightPtr[row]
                                    var sum = 0.0
                                    for i in left..<right { sum += Double(srcPtr[i]) }
                                    outPtr[row * columns + column] = Float(sum / Double(right - left))
                                }
                            } else {
                                for row in 0..<rowCount {
                                    let left = leftPtr[row], right = rightPtr[row]
                                    var maximum = -Float.greatestFiniteMagnitude
                                    for i in left..<right { maximum = max(maximum, srcPtr[i]) }
                                    outPtr[row * columns + column] = maximum
                                }
                            }
                        }
                    }
                }
            }
        }
        record("pool_to_analysis_timestamps", poolingStarted)
        progress(0.99, "Audio DSP complete; preparing feature cache")
        return output
    }

    private func appendSource(_ mono: ArraySlice<Float>) {
        if sourceHead == sourceBuffer.count {
            sourceBuffer.removeAll(keepingCapacity: true)
            sourceHead = 0
        }
        sourceBuffer.append(contentsOf: mono)
        drainSource()
    }

    private func drainSource() {
        let sourceCount = sourceBuffer.count - sourceHead
        let step = Double(sourceRate) / Double(Self.targetSampleRate)
        while sourcePosition + 1 < Double(sourceCount) {
            let lowerFloor = floor(sourcePosition)
            let lower = Int(lowerFloor), fraction = sourcePosition - lowerFloor
            let index = sourceHead + lower
            let value = Double(sourceBuffer[index]) * (1 - fraction) + Double(sourceBuffer[index + 1]) * fraction
            let quantized = floor(value * 32768 + 0.5)
            pushOutput(Float(max(-32768, min(32767, quantized))) / 32768)
            sourcePosition += step
        }
        let consumed = min(sourceCount, Int(floor(sourcePosition)))
        if consumed > 0 {
            sourceHead += consumed
            sourcePosition -= Double(consumed)
            if sourceHead == sourceBuffer.count {
                sourceBuffer.removeAll(keepingCapacity: true)
                sourceHead = 0
            } else if sourceHead >= Self.sourceCompactThreshold && sourceHead * 2 >= sourceBuffer.count {
                sourceBuffer.removeFirst(sourceHead)
                sourceHead = 0
            }
        }
    }

    private func appendSilence(_ frameCount: Int64) {
        let blockSize = Int(min(frameCount, Int64(max(1, sourceRate))))
        var remaining = frameCount
        while remaining > 0 {
            let length = Int(min(remaining, Int64(blockSize)))
            if sourceHead == sourceBuffer.count {
                sourceBuffer.removeAll(keepingCapacity: true)
                sourceHead = 0
            }
            sourceBuffer.append(contentsOf: repeatElement(Float(0), count: length))
            drainSource()
            remaining -= Int64(length)
        }
    }

    private func pushOutput(_ value: Float) {
        resampledOutputSamples += 1
        outputFrame[outputFrameLength] = value
        outputFrameLength += 1
        if outputFrameLength == Self.frameSamples {
            processFrame()
            outputFrameLength = 0
        }
    }

    private func processFrame() {
        let started = Date.timeIntervalSinceReferenceDate
        defer { record("fft_and_frame_features", started) }
        var squareTotal = 0.0, maximum: Float = 0
        outputFrame.withUnsafeBufferPointer { framePtr in
            window.withUnsafeBufferPointer { windowPtr in
                fftInput.withUnsafeMutableBufferPointer { inputPtr in
                    for i in 0..<Self.frameSamples {
                        let value = framePtr[i]
                        squareTotal += Double(value * value)
                        maximum = max(maximum, abs(value))
                        inputPtr[i] = value * windowPtr[i]
                    }
                }
            }
        }
        rms.append(Float(sqrt(squareTotal / Double(Self.frameSamples))))
        peak.append(maximum)
        fft.magnitudes(fftInput, into: &currentSpectrum)
        let bins = Self.spectrumBins
        var spectrumTotal = 0.0
        var fluxSquares = 0.0
        currentSpectrum.withUnsafeMutableBufferPointer { specPtr in
            for bin in 0..<bins { spectrumTotal += Double(specPtr[bin]) }
            for band in 0..<bandRanges.count {
                var power = 0.0
                for bin in bandRanges[band] {
                    let magnitude = specPtr[bin]
                    power += Double(magnitude * magnitude)
                }
                bandPower[band].append(Float(power))
            }
            let divisor = max(spectrumTotal, 1e-8)
            for bin in 0..<bins { specPtr[bin] = Float(Double(specPtr[bin]) / divisor) }
            if hasPreviousSpectrum {
                previousSpectrum.withUnsafeBufferPointer { prevPtr in
                    for bin in 0..<bins {
                        let difference = Double(max(specPtr[bin] - prevPtr[bin], 0))
                        fluxSquares += difference * difference
                    }
                }
            }
        }
        spectralFlux.append(Float(sqrt(fluxSquares)))
        swap(&currentSpectrum, &previousSpectrum)
        hasPreviousSpectrum = true
    }

    private func frameFeatureSources() throws -> [[Float]] {
        let count = rms.count
        var novelty = [Float](repeating: 0, count: count)
        for i in 1..<count { novelty[i] = max(rms[i] - rms[i - 1], 0) }
        let peakRank = try FeatureMath.ranks(peak, rows: count, columns: 1)
        let noveltyRank = try FeatureMath.ranks(novelty, rows: count, columns: 1)
        let fluxRank = try FeatureMath.ranks(spectralFlux, rows: count, columns: 1)
        var onset = [Float](repeating: 0, count: count), contact = onset
        for i in 0..<count {
            onset[i] = 0.45 * fluxRank[i] + 0.35 * noveltyRank[i] + 0.2 * peakRank[i]
            contact[i] = onset[i] * Float(sqrt(Double(peakRank[i])))
        }
        let strongThreshold = max(Float(0.72), FeatureMath.quantile(contact, 0.85))
        let cadence = FeatureMath.rollingMean(contact, window: 40, future: false)
        let futureCadence = FeatureMath.rollingMean(contact, window: 20, future: true)
        var collapse = [Float](repeating: 0, count: count)
        var elapsed = [Float](repeating: 10, count: count)
        var lastTime: Double?
        for i in 0..<count {
            collapse[i] = max(cadence[i] - futureCadence[i], 0)
            let timestamp = (Double(i) + 0.5) * Self.frameSeconds
            if contact[i] >= strongThreshold && Double(peakRank[i]) >= 0.6 {
                lastTime = timestamp
                elapsed[i] = 0
            } else if let lastTime { elapsed[i] = Float(min(10, timestamp - lastTime)) }
        }
        let noiseFloor = Self.rollingPercentile(rms, window: 200, percentile: 0.2)
        var snr = [Float](repeating: 0, count: count), peakToRMS = snr
        for i in 0..<count {
            snr[i] = Float(log1p(Double(max(rms[i] - noiseFloor[i], 0)) / (Double(noiseFloor[i]) + 1e-4)))
            peakToRMS[i] = min(30, max(0, peak[i] / (rms[i] + Float(1e-5))))
        }
        var sources = [[Float]](repeating: [], count: Self.featureNames.count)
        sources[1] = rms; sources[2] = peak; sources[3] = peakToRMS
        sources[4] = noiseFloor; sources[5] = snr; sources[6] = spectralFlux
        sources[7] = novelty; sources[8] = onset; sources[9] = contact
        sources[10] = cadence; sources[11] = collapse; sources[12] = elapsed
        var numerator = [Float](repeating: 0, count: count), denominator = numerator, fluxSquares = numerator
        for band in bandPower.indices {
            let power = bandPower[band]
            let floor = Self.rollingPercentile(power, window: 200, percentile: 0.2)
            var bandSNR = [Float](repeating: 0, count: count), bandFlux = bandSNR
            for i in 0..<count {
                let excess = max(power[i] - floor[i], 0)
                bandSNR[i] = Float(log1p(Double(excess) / (Double(floor[i]) + 1e-8)))
                bandFlux[i] = max(bandSNR[i] - bandSNR[max(0, i - 1)], 0)
                numerator[i] += excess
                denominator[i] += floor[i]
                fluxSquares[i] += bandFlux[i] * bandFlux[i]
            }
            sources[15 + 2 * band] = bandSNR
            sources[16 + 2 * band] = bandFlux
        }
        var broadband = [Float](repeating: 0, count: count)
        var normalizedFlux = [Float](repeating: 0, count: count)
        for i in 0..<count {
            broadband[i] = Float(log1p(Double(numerator[i]) / (Double(denominator[i]) + 1e-8)))
            normalizedFlux[i] = Float(sqrt(Double(fluxSquares[i])))
        }
        sources[13] = broadband
        sources[14] = normalizedFlux
        return sources
    }

    /// Linear percentile interpolation, including integral positions. Returning
    /// zero at those positions creates false broadband/flux spikes at startup.
    static func rollingPercentile(_ values: [Float], window: Int, percentile: Double) -> [Float] {
        let count = values.count
        guard count > 0 else { return [] }
        precondition(window > 0, "Rolling percentile window must be positive")
        let capacity = min(count, window)
        var sorted = [Float](repeating: 0, count: capacity)
        var output = [Float](repeating: 0, count: count)
        let floatStride = MemoryLayout<Float>.stride
        values.withUnsafeBufferPointer { valuesPtr in
            sorted.withUnsafeMutableBufferPointer { sortedPtr in
                output.withUnsafeMutableBufferPointer { outPtr in
                    let base = sortedPtr.baseAddress!
                    var size = 0
                    @inline(__always)
                    func lowerBound(_ value: Float, from start: Int, to end: Int) -> Int {
                        var left = start, right = end
                        while left < right {
                            let mid = (left + right) &>> 1
                            if base[mid] < value { left = mid + 1 } else { right = mid }
                        }
                        return left
                    }
                    for i in 0..<count {
                        let newValue = valuesPtr[i]
                        if i < window {
                            let insertion = lowerBound(newValue, from: 0, to: size)
                            if size > insertion {
                                _ = memmove(base.advanced(by: insertion + 1),
                                            base.advanced(by: insertion),
                                            (size - insertion) * floatStride)
                            }
                            base[insertion] = newValue
                            size += 1
                        } else {
                            let oldValue = valuesPtr[i - window]
                            if newValue != oldValue {
                                let removal = lowerBound(oldValue, from: 0, to: size)
                                if newValue < oldValue {
                                    let insertion = lowerBound(newValue, from: 0, to: removal)
                                    if removal > insertion {
                                        _ = memmove(base.advanced(by: insertion + 1),
                                                    base.advanced(by: insertion),
                                                    (removal - insertion) * floatStride)
                                    }
                                    base[insertion] = newValue
                                } else {
                                    let insertion = lowerBound(newValue, from: removal + 1, to: size)
                                    let target = insertion - 1
                                    if target > removal {
                                        _ = memmove(base.advanced(by: removal),
                                                    base.advanced(by: removal + 1),
                                                    (target - removal) * floatStride)
                                    }
                                    base[target] = newValue
                                }
                            }
                        }
                        let position = Double(size - 1) * percentile
                        let lower = Int(floor(position)), upper = Int(ceil(position))
                        let fraction = position - Double(lower)
                        outPtr[i] = Float(Double(base[lower]) * (1 - fraction)
                                          + Double(base[upper]) * fraction)
                    }
                }
            }
        }
        return output
    }

    private static func bound(_ values: UnsafeBufferPointer<Double>, _ target: Double, upper: Bool) -> Int {
        var left = 0, right = values.count
        while left < right {
            let mid = (left + right) &>> 1
            if upper ? values[mid] <= target : values[mid] < target { left = mid + 1 } else { right = mid }
        }
        return left
    }

    private func record(_ name: String, _ started: Double) {
        performanceMilliseconds[name, default: 0] += (Date.timeIntervalSinceReferenceDate - started) * 1000
    }
}

/// Float input/output with Double butterfly intermediates, as on Android.
final class Radix2FFT {
    let size: Int
    private let bitReversed: [Int]
    private let cosines: [Double], sines: [Double]
    private var real: [Double], imaginary: [Double]

    init(size: Int) {
        precondition(size > 0 && size.nonzeroBitCount == 1, "FFT size must be a power of two")
        self.size = size
        let levels = size.trailingZeroBitCount
        var reversedTable = [Int](repeating: 0, count: size)
        for i in 0..<size {
            var reversed = 0, bits = i
            for _ in 0..<levels { reversed = (reversed << 1) | (bits & 1); bits >>= 1 }
            reversedTable[i] = reversed
        }
        bitReversed = reversedTable
        cosines = (0..<size / 2).map { cos(2 * Double.pi * Double($0) / Double(size)) }
        sines = (0..<size / 2).map { sin(2 * Double.pi * Double($0) / Double(size)) }
        real = [Double](repeating: 0, count: size)
        imaginary = [Double](repeating: 0, count: size)
    }

    func magnitudes(_ input: [Float]) -> [Float] {
        var output = [Float](repeating: 0, count: size / 2 + 1)
        magnitudes(input, into: &output)
        return output
    }

    func magnitudes(_ input: [Float], into output: inout [Float]) {
        precondition(input.count == size, "FFT input size mismatch")
        precondition(output.count == size / 2 + 1, "FFT output size mismatch")
        let n = size
        input.withUnsafeBufferPointer { inputPtr in
            bitReversed.withUnsafeBufferPointer { revPtr in
                cosines.withUnsafeBufferPointer { cosPtr in
                    sines.withUnsafeBufferPointer { sinPtr in
                        real.withUnsafeMutableBufferPointer { realPtr in
                            imaginary.withUnsafeMutableBufferPointer { imagPtr in
                                output.withUnsafeMutableBufferPointer { outPtr in
                                    for i in 0..<n {
                                        realPtr[revPtr[i]] = Double(inputPtr[i])
                                        imagPtr[i] = 0
                                    }
                                    var block = 2
                                    while block <= n {
                                        let half = block >> 1
                                        let tableStep = n / block
                                        var start = 0
                                        while start < n {
                                            for j in 0..<half {
                                                let table = j * tableStep
                                                let even = start + j
                                                let odd = even + half
                                                let c = cosPtr[table], s = sinPtr[table]
                                                let rOdd = realPtr[odd], iOdd = imagPtr[odd]
                                                let oddReal = rOdd * c + iOdd * s
                                                let oddImaginary = -rOdd * s + iOdd * c
                                                let rEven = realPtr[even], iEven = imagPtr[even]
                                                realPtr[odd] = rEven - oddReal
                                                imagPtr[odd] = iEven - oddImaginary
                                                realPtr[even] = rEven + oddReal
                                                imagPtr[even] = iEven + oddImaginary
                                            }
                                            start += block
                                        }
                                        block <<= 1
                                    }
                                    let bins = n / 2 + 1
                                    for i in 0..<bins {
                                        outPtr[i] = Float(hypot(realPtr[i], imagPtr[i]))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
