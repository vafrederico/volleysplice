import Foundation

public enum AnalysisError: Error, CustomStringConvertible {
    case invalid(String)
    public var description: String { switch self { case .invalid(let message): return message } }
}

public enum FeatureMath {
    public static let absolute: Set<String> = ["audio_available", "focus_quality", "blur_probability",
        "occlusion_fraction", "visibility_quality", "camera_shift_response"]
    public static let contextOffsets = [-2, -1, 0, 1, 2]

    public static func validate(times: [Double], values: [Float], columns: Int) throws {
        let rows = times.count
        guard columns > 0, rows > 0, values.count / columns == rows, values.count % columns == 0 else {
            throw AnalysisError.invalid("Expected a finite matrix with strictly increasing source timestamps")
        }
        let timesValid = times.withUnsafeBufferPointer { ptr -> Bool in
            var previous = ptr[0]
            if !previous.isFinite || previous < 0 { return false }
            if rows > 1 {
                for i in 1..<rows {
                    let current = ptr[i]
                    if !current.isFinite || current < 0 || !(previous < current) { return false }
                    previous = current
                }
            }
            return true
        }
        guard timesValid else {
            throw AnalysisError.invalid("Expected a finite matrix with strictly increasing source timestamps")
        }
        let valuesValid = values.withUnsafeBufferPointer { ptr -> Bool in
            for i in 0..<ptr.count {
                if !ptr[i].isFinite { return false }
            }
            return true
        }
        guard valuesValid else {
            throw AnalysisError.invalid("Expected a finite matrix with strictly increasing source timestamps")
        }
    }

    public static func ranks(_ values: [Float], rows: Int, columns: Int) throws -> [Float] {
        guard rows >= 0, columns > 0, values.count / columns == rows, values.count % columns == 0 else {
            throw AnalysisError.invalid("Invalid percentile matrix")
        }
        let allFinite = values.withUnsafeBufferPointer { ptr -> Bool in
            for i in 0..<ptr.count {
                if !ptr[i].isFinite { return false }
            }
            return true
        }
        guard allFinite else {
            throw AnalysisError.invalid("Invalid percentile matrix")
        }
        return ranksUnvalidated(values, rows: rows, columns: columns, absoluteMask: nil)
    }

    private static func ranksUnvalidated(_ values: [Float], rows: Int, columns: Int, absoluteMask: [Bool]?) -> [Float] {
        if rows == 0 { return [] }
        if rows == 1 {
            var single = [Float](repeating: 0.5, count: columns)
            if let absoluteMask {
                for column in 0..<columns where absoluteMask[column] {
                    single[column] = values[column]
                }
            }
            return single
        }
        var output = [Float](repeating: 0, count: values.count)
        var order = [Int](repeating: 0, count: rows)
        var scratch = [Int](repeating: 0, count: rows)
        var colValues = [Float](repeating: 0, count: rows)
        let denominator = Double(rows - 1)
        values.withUnsafeBufferPointer { valPtr in
            output.withUnsafeMutableBufferPointer { outPtr in
                order.withUnsafeMutableBufferPointer { orderPtr in
                    scratch.withUnsafeMutableBufferPointer { scratchPtr in
                        colValues.withUnsafeMutableBufferPointer { colPtr in
                            let valBase = valPtr.baseAddress!
                            let outBase = outPtr.baseAddress!
                            let orderBase = orderPtr.baseAddress!
                            let scratchBase = scratchPtr.baseAddress!
                            let colBase = colPtr.baseAddress!
                            for column in 0..<columns {
                                if let absoluteMask, absoluteMask[column] {
                                    var index = column
                                    for _ in 0..<rows {
                                        outBase[index] = valBase[index]
                                        index += columns
                                    }
                                    continue
                                }
                                var index = column
                                for row in 0..<rows {
                                    orderBase[row] = row
                                    colBase[row] = valBase[index]
                                    index += columns
                                }
                                mergeSortIndices(orderBase, scratchBase, colBase, left: 0, right: rows)
                                var start = 0
                                while start < rows {
                                    let anchor = colBase[orderBase[start]]
                                    var end = start + 1
                                    while end < rows && colBase[orderBase[end]] == anchor { end += 1 }
                                    let rank = Float(Double(start + end - 1) / 2 / denominator)
                                    for i in start..<end {
                                        outBase[orderBase[i] * columns + column] = rank
                                    }
                                    start = end
                                }
                            }
                        }
                    }
                }
            }
        }
        return output
    }

    private static func mergeSortIndices(
        _ order: UnsafeMutablePointer<Int>,
        _ scratch: UnsafeMutablePointer<Int>,
        _ values: UnsafePointer<Float>,
        left: Int,
        right: Int
    ) {
        let length = right - left
        if length <= 24 {
            if length <= 1 { return }
            for i in (left + 1)..<right {
                let key = order[i]
                let keyValue = values[key]
                var j = i - 1
                while j >= left && values[order[j]] > keyValue {
                    order[j + 1] = order[j]
                    j -= 1
                }
                order[j + 1] = key
            }
            return
        }
        let mid = (left + right) &>> 1
        mergeSortIndices(order, scratch, values, left: left, right: mid)
        mergeSortIndices(order, scratch, values, left: mid, right: right)
        if values[order[mid - 1]] <= values[order[mid]] { return }
        _ = memcpy(scratch.advanced(by: left), order.advanced(by: left), length * MemoryLayout<Int>.stride)
        var i = left
        var j = mid
        var out = left
        while i < mid && j < right {
            if values[scratch[i]] <= values[scratch[j]] {
                order[out] = scratch[i]
                i += 1
            } else {
                order[out] = scratch[j]
                j += 1
            }
            out += 1
        }
        if i < mid {
            _ = memcpy(order.advanced(by: out), scratch.advanced(by: i), (mid - i) * MemoryLayout<Int>.stride)
        } else if j < right {
            _ = memcpy(order.advanced(by: out), scratch.advanced(by: j), (right - j) * MemoryLayout<Int>.stride)
        }
    }

    public static func nearest(_ times: [Double], _ target: Double) -> Int {
        var lower = 0, upper = times.count
        while lower < upper {
            let mid = (lower + upper) &>> 1
            if times[mid] < target { lower = mid + 1 } else { upper = mid }
        }
        let right = min(times.count - 1, lower), left = max(0, right - 1)
        return abs(times[left] - target) <= abs(times[right] - target) ? left : right
    }

    public static func contextualize(times: [Double], base: [Float], names: [String]) throws -> [Float] {
        try validate(times: times, values: base, columns: names.count)
        let rows = times.count, columns = names.count, width = columns * contextOffsets.count
        let absoluteMask = names.map { absolute.contains($0) }
        let ranked = ranksUnvalidated(base, rows: rows, columns: columns, absoluteMask: absoluteMask)
        var output = [Float](repeating: 0, count: rows * width)
        let rowBytes = columns * MemoryLayout<Float>.stride
        times.withUnsafeBufferPointer { timesPtr in
            ranked.withUnsafeBufferPointer { rankedPtr in
                output.withUnsafeMutableBufferPointer { outPtr in
                    let timesBase = timesPtr.baseAddress!
                    let rankedBase = rankedPtr.baseAddress!
                    let outBase = outPtr.baseAddress!
                    let firstTime = timesBase[0]
                    let lastTime = timesBase[rows - 1]
                    for (block, offset) in contextOffsets.enumerated() {
                        let offsetDouble = Double(offset)
                        let blockColumnOffset = block * columns
                        var right = 0
                        for row in 0..<rows {
                            let target = timesBase[row] + offsetDouble
                            let source: Int
                            if target <= firstTime {
                                source = 0
                            } else if target >= lastTime {
                                source = rows - 1
                            } else {
                                while right < rows && timesBase[right] < target { right += 1 }
                                let clampedRight = min(rows - 1, right)
                                let left = max(0, clampedRight - 1)
                                source = abs(timesBase[left] - target) <= abs(timesBase[clampedRight] - target)
                                    ? left : clampedRight
                            }
                            _ = memcpy(outBase.advanced(by: row * width + blockColumnOffset),
                                       rankedBase.advanced(by: source * columns),
                                       rowBytes)
                        }
                    }
                }
            }
        }
        return output
    }

    public static func rollingMean(_ values: [Float], window: Int, future: Bool) -> [Float] {
        let count = values.count
        guard count > 0 else { return [] }
        let effectiveWindow = max(1, window)
        var cumulative = [Double](repeating: 0, count: count + 1)
        var result = [Float](repeating: 0, count: count)
        values.withUnsafeBufferPointer { valPtr in
            cumulative.withUnsafeMutableBufferPointer { cumPtr in
                var running = 0.0
                for i in 0..<count {
                    running += Double(valPtr[i])
                    cumPtr[i + 1] = running
                }
                result.withUnsafeMutableBufferPointer { outPtr in
                    if future {
                        for i in 0..<count {
                            let end = min(count, i + effectiveWindow)
                            outPtr[i] = Float((cumPtr[end] - cumPtr[i]) / Double(end - i))
                        }
                    } else {
                        for i in 0..<count {
                            let start = max(0, i - effectiveWindow + 1)
                            outPtr[i] = Float((cumPtr[i + 1] - cumPtr[start]) / Double(i + 1 - start))
                        }
                    }
                }
            }
        }
        return result
    }

    public static func quantile(_ values: [Float], _ percentile: Double) -> Float {
        let count = values.count
        guard count > 0 else { return 0 }
        let position = Double(count - 1) * max(0, min(1, percentile))
        let lower = Int(position.rounded(.down))
        let upper = Int(position.rounded(.up))
        let weight = position - Double(lower)
        var work = values
        return work.withUnsafeMutableBufferPointer { buffer in
            let ptr = buffer.baseAddress!
            quickSelect(ptr, left: 0, right: count - 1, target: lower)
            let lowerValue = ptr[lower]
            var upperValue = lowerValue
            if upper > lower {
                upperValue = ptr[lower + 1]
                var i = lower + 2
                while i < count {
                    if ptr[i] < upperValue { upperValue = ptr[i] }
                    i += 1
                }
            }
            return Float(Double(lowerValue) * (1 - weight) + Double(upperValue) * weight)
        }
    }

    private static func quickSelect(_ ptr: UnsafeMutablePointer<Float>, left initialLeft: Int, right initialRight: Int, target: Int) {
        var left = initialLeft
        var right = initialRight
        while left < right {
            let mid = (left + right) &>> 1
            if ptr[mid] < ptr[left] { let t = ptr[left]; ptr[left] = ptr[mid]; ptr[mid] = t }
            if ptr[right] < ptr[left] { let t = ptr[left]; ptr[left] = ptr[right]; ptr[right] = t }
            if ptr[right] < ptr[mid] { let t = ptr[mid]; ptr[mid] = ptr[right]; ptr[right] = t }
            let pivot = ptr[mid]
            var lt = left
            var i = left
            var gt = right
            while i <= gt {
                let v = ptr[i]
                if v < pivot {
                    ptr[i] = ptr[lt]
                    ptr[lt] = v
                    lt += 1
                    i += 1
                } else if v > pivot {
                    ptr[i] = ptr[gt]
                    ptr[gt] = v
                    gt -= 1
                } else {
                    i += 1
                }
            }
            if target < lt {
                right = lt - 1
            } else if target > gt {
                left = gt + 1
            } else {
                return
            }
        }
    }
}
