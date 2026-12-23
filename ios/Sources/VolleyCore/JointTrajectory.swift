import Foundation

/// Two trajectory windows sampled on the same 10 Hz ball grid.
enum JointTrajectory: Int {
    case primary = 0
    case fallback = 5

    static let width = 91
    private static let first = -5
    private static let last = 15
    private static let states = 5 // Missing observation plus the strongest four peaks.
    private static let origin = 11 // The first pooling phase starts at tick -11.
    private static let phaseEdges = [-11, -4, 1, 6, 11, 16, 22]
    private static let depths = [-0.09, -0.05, 0.0, 0.05, 0.09]
    private static let centers = [5, 2, 9]

    private struct Peak {
        let x: Double, y: Double, confidence: Double
        static let missing = Peak(x: 0, y: 0, confidence: 0)
    }

    private static func sq(_ x: Double) -> Double { x * x }
    private static func norm(_ x: Double, _ y: Double) -> Double { sqrt(x * x + y * y) }

    func row(anchor: Double, peaks: [Int: [Float]], start: Double, end: Double) throws -> [Double] {
        guard abs(anchor) <= Double(Int32.max) else { throw AnalysisError.invalid("Invalid ball anchor") }
        let centerTick = Int((anchor * 10).rounded(.toNearestOrEven)) + rawValue
        var missing = [Double](repeating: 0, count: Self.width)
        missing[0] = 1
        // Require triplet context and the contiguous interval surrounding the closest legal anchor.
        var lo = Self.first, hi = Self.last
        while lo <= hi && Double(centerTick + lo - 1) / 10 < start { lo += 1 }
        while lo <= hi && Double(centerTick + hi + 1) / 10 >= end { hi -= 1 }
        if lo > hi { return missing }
        let center = max(lo, min(hi, 0))
        guard peaks[centerTick + center] != nil else { return missing }
        for i in stride(from: center - 1, through: lo, by: -1) where peaks[centerTick + i] == nil {
            lo = i + 1
            break
        }
        for i in stride(from: center + 1, through: hi, by: 1) where peaks[centerTick + i] == nil {
            hi = i - 1
            break
        }
        // The first two observations are padding for the second-order tracker.
        var observations = [Peak](repeating: .missing, count: (Self.last - Self.first + 3) * Self.states)
        for i in lo...hi {
            guard let points = peaks[centerTick + i], points.count == 36 else {
                throw AnalysisError.invalid("Unexpected ball detector output")
            }
            for j in 0..<(Self.states - 1) {
                let x = Double(points[3 * j]), y = Double(points[3 * j + 1]), confidence = Double(points[3 * j + 2])
                guard (0...960).contains(x), (0...540).contains(y), (0...1).contains(confidence) else {
                    throw AnalysisError.invalid("Invalid ball detector peak")
                }
                observations[(i - Self.first + 2) * Self.states + j + 1] = Peak(x: x, y: y, confidence: confidence)
            }
        }
        let path = Self.track(observations)
        guard path[(Self.origin - 4)..<(Self.origin + 16)].filter({ $0.confidence > 0 }).count >= 3 else {
            return missing
        }
        let edges = Self.phaseEdges
        let phases = (0..<(edges.count - 1)).map { Self.phase(path, edges[$0], edges[$0 + 1]) }
        let early = Self.phase(path, -2, 5), late = Self.phase(path, 6, 13), flight = Self.phase(path, 0, 12)
        let arcs = Self.arcs(path, lo, hi)
        var out: [Double] = [
            0, arcs[0][1], arcs[0][2], flight[4], flight[5], early[6] - late[6],
            early[7] - late[7], late[1] - early[1], late[2] - early[2], early[3] - late[3],
            early[4] + late[4], phases[2][2] - phases[4][2],
        ]
        out.reserveCapacity(Self.width)
        for phase in phases { out.append(contentsOf: phase) }
        // The compact prefix already contains the first arc's depth and trend.
        for (i, arc) in arcs.enumerated() {
            for j in arc.indices where i != 0 || !(1...2).contains(j) { out.append(arc[j]) }
        }
        return out.map { Double(Float($0)) }
    }

    /// Viterbi path over pairs of peaks. Penalize large steps and abrupt changes in velocity.
    private static func track(_ observations: [Peak]) -> [Peak] {
        let count = last - first + 1
        let slots = states * states
        var trace = [Int](repeating: 0, count: count * slots)
        var scores = [Double](repeating: -.infinity, count: slots)
        var next = scores
        scores[0] = 0
        for i in 0..<count {
            for s in next.indices { next[s] = -.infinity }
            for j in 0..<states {
                let b = observations[(i + 1) * states + j]
                for k in 0..<states {
                    let c = observations[(i + 2) * states + k]
                    if k != 0 && c.confidence < 0.09 { continue }
                    let dx = c.x - b.x, dy = c.y - b.y
                    let cost: Double
                    if k == 0 { cost = 0 }
                    else if j == 0 { cost = 0.25 }
                    else {
                        let speed = norm(dx, dy)
                        if speed >= 162 { continue }
                        cost = 0.0009 * speed
                    }
                    let gain = (k == 0 ? 0 : c.confidence - 0.22) - cost
                    let slot = j * states + k
                    for h in 0..<states {
                        let previous = scores[h * states + j]
                        if !previous.isFinite { continue }
                        var bend = 0.0
                        if h != 0 && j != 0 && k != 0 {
                            let a = observations[i * states + h]
                            let change = norm(dx - (b.x - a.x), dy - (b.y - a.y))
                            bend = min(0.65, 0.013 * max(0, change - 12))
                        }
                        let value = previous + (gain - bend)
                        if value > next[slot] {
                            next[slot] = value
                            trace[i * slots + slot] = h
                        }
                    }
                }
            }
            swap(&scores, &next)
        }
        var state = 0
        for i in scores.indices where scores[i] > scores[state] { state = i }
        var path = [Peak](repeating: .missing, count: origin + phaseEdges[phaseEdges.count - 1])
        for i in (0..<count).reversed() {
            path[origin + first + i] = observations[(i + 2) * states + state % states]
            state = states * trace[i * slots + state] + state / states
        }
        for i in (origin + first)...(origin + last) {
            if path[i - 1].confidence == 0 && path[i + 1].confidence == 0 { path[i] = .missing }
        }
        return path
    }

    /// Coverage, confidence, height, lateral distance, four velocities and weighted height.
    private static func phase(_ path: [Peak], _ from: Int, _ to: Int) -> [Double] {
        var row = [Double](repeating: 0, count: 9)
        var total = 0.0, pairs = 0.0
        for i in (origin + from)..<(origin + to) {
            let p = path[i]
            if p.confidence == 0 { continue }
            let weight = sq(p.confidence)
            let height = (270 - p.y) / 180
            let lateral = abs(p.x - 480) / 240
            total += weight
            row[0] += 1
            row[1] += p.confidence
            row[2] += weight * height
            row[3] += weight * lateral
            if i == origin + from { continue }
            let a = path[i - 1]
            let pair = a.confidence * p.confidence
            pairs += pair
            row[4] -= pair * (p.y - a.y)
            row[5] -= pair * (lateral - abs(a.x - 480) / 240)
        }
        if total == 0 { return row }
        let length = Double(to - from)
        row[1] /= row[0]
        row[0] /= length
        row[8] = row[2] / length
        row[2] /= total
        row[3] /= total
        pairs = max(1e-8, pairs)
        row[4] = row[4] / pairs / 40
        row[5] = row[5] / pairs * 6
        // Match the reference fused dot product to avoid moving nearly tied speeds between ranks.
        for i in (origin + from + 1)..<(origin + to) {
            let p = path[i], a = path[i - 1]
            let pair = a.confidence * p.confidence / pairs
            row[6] = row[6].addingProduct(pair, norm(p.x - a.x, p.y - a.y))
            row[7] = row[7].addingProduct(pair, abs(p.x - a.x))
        }
        row[6] /= 40
        row[7] /= 40
        return row
    }

    /// Eliminate the shared columns of the horizontal and vertical ridge regressions,
    /// using u = t / (1 + depth * t) and features [1, u] and [1, u, u*t].
    private static func solve(_ path: [Peak], _ center: Int, _ depth: Double, _ weights: [Double],
                              _ x: inout [Double], _ y: inout [Double]) {
        var a = 1e-5, b = 0.0, c = 0.0, d = 1e-5, e = 0.0, f = 1e-5
        var sx = 0.0, sux = 0.0, sy = 0.0, suy = 0.0, svy = 0.0
        for j in weights.indices {
            let p = path[center + j - 5]
            let t = Double(j - 5)
            let u = t / (1 + depth * t)
            let v = u * t, w = weights[j]
            a += w
            b += w * u
            c += w * v
            d += w * u * u
            e += w * u * v
            f += w * v * v
            sx += w * (p.x - 480)
            sux += w * u * (p.x - 480)
            sy += w * (p.y - 270)
            suy += w * u * (p.y - 270)
            svy += w * v * (p.y - 270)
        }
        let aa = d - b * b / a, bb = e - b * c / a, cc = f - c * c / a
        let first = suy - b * sy / a, second = svy - c * sy / a
        x[1] = (sux - b * sx / a) / aa
        x[0] = (sx - b * x[1]) / a
        y[2] = (second - bb * first / aa) / (cc - bb * bb / aa)
        y[1] = (first - bb * y[2]) / aa
        y[0] = (sy - b * y[1] - c * y[2]) / a
    }

    private static func horizontal(_ path: [Peak], _ first: Int) -> Double {
        var value = 0.0, sum = 0.0
        for i in first..<(first + 5) {
            let pair = path[i].confidence * path[i + 1].confidence
            sum += pair
            value += pair * abs(path[i + 1].x - path[i].x)
        }
        return value / max(1e-6, sum)
    }

    /// Robust one-second fits at five depths, pooled around three possible flight times.
    private static func arcs(_ path: [Peak], _ lo: Int, _ hi: Int) -> [[Double]] {
        var result = [[Double]](repeating: [Double](repeating: 0, count: 9), count: centers.count)
        var normalization = [Double](repeating: 0, count: centers.count)
        var weights = [Double](repeating: 0, count: 11)
        var losses = [Double](repeating: 0, count: depths.count)
        var x = [0.0, 0.0], y = [0.0, 0.0, 0.0]
        for center in 1...11 {
            let importance: [Double] = centers.indices.map { j in
                let sigma = j == 0 ? 4.5 : 2.4
                let value = exp(-0.5 * sq(Double(center - centers[j]) / sigma))
                normalization[j] += value
                return value
            }
            if center - 5 < lo || center + 5 > hi { continue }
            let mid = center + origin
            let span = path[(mid - 5)...(mid + 5)]
            if span.filter({ $0.confidence > 0 }).count < 6 { continue }
            let confidence = span.reduce(0.0) { $0 + $1.confidence } / 11
            let denominator = max(1e-6, span.reduce(0.0) { $0 + sq($1.confidence) })
            var values = [Double](repeating: 0, count: 8)
            for (m, depth) in depths.enumerated() {
                for j in weights.indices { weights[j] = sq(path[mid + j - 5].confidence) }
                // Reweight the residuals once to suppress false detections.
                var loss = 0.0
                for pass in 0..<2 {
                    solve(path, mid, depth, weights, &x, &y)
                    for j in weights.indices {
                        let p = path[mid + j - 5]
                        let t = Double(j - 5)
                        let u = t / (1 + depth * t)
                        let dx = x[0] + x[1] * u - (p.x - 480)
                        let dy = y[0] + y[1] * u + y[2] * (u * t) - (p.y - 270)
                        let error = sq(dx) + sq(dy)
                        if pass == 0 { weights[j] = sq(p.confidence) / (1 + error / 110) }
                        else { loss += sq(p.confidence) * min(error, 400) }
                    }
                }
                let acceleration = 2 * (y[2] - depth * y[1])
                losses[m] = loss / denominator + 5 * sq(max(0, 1 - acceleration)) + sq(max(0, acceleration - 13))
                if depth == 0 {
                    values[3] = -y[1] / 35
                    values[4] = abs(x[1]) / 35
                    values[5] = min(3, max(-2, acceleration / 6))
                    let sign = x[0] > 0 ? 1.0 : x[0] < 0 ? -1.0 : 0.0
                    values[6] = -sign * x[1] / 35
                }
            }
            let best = losses.min() ?? 0
            var sum = 0.0
            for m in depths.indices {
                let likelihood = exp((best - losses[m]) / 13)
                values[0] += likelihood * (depths[m] / 0.09)
                sum += likelihood
            }
            values[0] /= sum
            values[1] = tanh((losses[0] - losses[losses.count - 1]) / 45)
            values[2] = (horizontal(path, mid - 5) - horizontal(path, mid)) / 25
            values[7] = exp(-best / 75)
            for j in result.indices {
                let weight = values[7] * confidence * importance[j]
                result[j][0] += weight
                for v in values.indices { result[j][v + 1] += weight * values[v] }
            }
        }
        for j in result.indices {
            let denominator = max(0.05, result[j][0])
            for v in 1...8 { result[j][v] /= denominator }
            result[j][0] /= normalization[j]
        }
        return result
    }
}
