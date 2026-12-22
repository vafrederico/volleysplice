import Foundation

/// Player formation around each serve on the shared two-sample-per-second grid.
enum JointFormation {
    private static let frame = 36
    static let width = 8 * frame
    private static let edges = [-6, -2, 1, 4, 7]

    static func rows(_ players: [PlayerSwitch.Person], starts: [Double], sampleCount: Int,
                     gridStart: Double, start: Double, end: Double,
                     cancelled: () -> Bool = { false }) throws -> [[Double]] {
        guard sampleCount >= 0, sampleCount < Int(Int32.max), gridStart.isFinite, start.isFinite,
              end.isFinite, start <= end, abs(start - gridStart) <= Double(Int32.max),
              abs(end - gridStart) <= Double(Int32.max) else {
            throw AnalysisError.invalid("Invalid player sampling window")
        }
        // Motion input requires both the current and preceding sample inside the window.
        let first = max(0, Int(ceil((start - gridStart) * 2))) + 1
        let limit = min(sampleCount, Int(ceil((end - gridStart) * 2)))
        var offsets = [Int](repeating: 0, count: sampleCount + 1)
        var previous = -1
        for person in players {
            let tick = floor((person.time - gridStart) * 2 + 0.5)
            guard person.right > person.left, person.bottom > person.top, (0...1).contains(person.confidence),
                  tick >= 0, tick < Double(sampleCount), tick >= Double(previous) else {
                throw AnalysisError.invalid("Invalid or unordered player boxes")
            }
            previous = Int(tick)
            offsets[previous + 1] += 1
        }
        for i in 0..<sampleCount { offsets[i + 1] += offsets[i] }
        var frames = [[Double]?](repeating: nil, count: sampleCount)
        var result = [[Double]]()
        result.reserveCapacity(starts.count)
        for anchor in starts {
            if cancelled() { throw CancellationError() }
            guard abs(anchor - gridStart) <= Double(Int32.max) else { throw AnalysisError.invalid("Invalid serving anchor") }
            let origin = Int(ceil((anchor - gridStart) * 2 - 0.5))
            var row = [Double](repeating: 0, count: width)
            for phase in 0..<4 {
                let base = phase * frame
                let lo = max(first, origin + edges[phase]), hi = min(limit, origin + edges[phase + 1])
                if lo >= hi { continue }
                for tick in lo..<hi {
                    let values: [Double]
                    if let saved = frames[tick] {
                        values = saved
                    } else {
                        values = formation(players[offsets[tick]..<offsets[tick + 1]])
                        frames[tick] = values
                    }
                    for k in 0..<frame { row[base + k] += values[k] }
                }
                // Empty ticks count toward a phase mean.
                for k in 0..<frame { row[base + k] /= Double(hi - lo) }
            }
            for k in 0..<frame {
                row[4 * frame + k] = row[frame + k] - row[k]
                row[5 * frame + k] = row[2 * frame + k] - row[frame + k]
                row[6 * frame + k] = row[3 * frame + k] - row[2 * frame + k]
                row[7 * frame + k] = row[2 * frame + k] - row[k]
            }
            // Training cached the phase means and contrasts separately as float32.
            result.append(row.map { Double(Float($0)) })
        }
        return result
    }

    private struct Location {
        let x: Double, y: Double, height: Double, span: Double
        let near: Double, center: Double, confidence: Double
    }

    private static func formation(_ players: ArraySlice<PlayerSwitch.Person>) -> [Double] {
        var out = [Double](repeating: 0, count: frame)
        if players.isEmpty { return out }
        let count = Double(players.count), scale = 224.0 / 960.0
        var locations = [Location]()
        locations.reserveCapacity(players.count)
        var ySum = 0.0, minX = Double.infinity, maxX = -Double.infinity
        out[0] = count
        out[3] = .infinity
        out[5] = .infinity
        out[7] = .infinity
        for p in players {
            let x = ((p.left + p.right) * 0.5 * scale - 112) / 96
            let y = (p.bottom * scale - 30) / 96
            let h = (p.bottom - p.top) * scale / 96
            let span = min(2, max(0, (p.right - p.left) / (p.bottom - p.top)))
            let depth = 0.64 * y + 0.36 * h
            let near = 1 / (1 + exp(-(depth - 0.49) * 20))
            locations.append(Location(x: x, y: y, height: h, span: span,
                                      near: near, center: exp(-4 * x * x), confidence: p.confidence))
            ySum += y
            minX = min(minX, x)
            maxX = max(maxX, x)
            out[1] += p.confidence
            out[2] = max(out[2], y)
            out[3] = min(out[3], y)
            out[4] = max(out[4], h)
            out[5] = min(out[5], h)
            out[6] = max(out[6], depth)
            out[7] = min(out[7], depth)
            out[9] += abs(x)
            out[11] += span
        }
        out[8] = maxX - minX
        out[9] /= count
        out[11] /= count
        for p in locations {
            let d = p.y - ySum / count
            out[10] += d * d
        }
        out[10] = sqrt(out[10] / count)
        // Spatial moments, softly weighted by near/far membership.
        var weights = [Double](repeating: 0, count: locations.count)
        for b in [12, 24] {
            for (j, p) in locations.enumerated() {
                let w = (b == 12 ? p.near : 1 - p.near) * p.confidence
                weights[j] = w
                out[b] += w
                out[b + 1] += w * p.center
                out[b + 10] = max(out[b + 10], w * p.y)
                out[b + 11] = max(out[b + 11], w * p.height)
            }
            let divisor = max(0.5, out[b])
            var meanX = 0.0
            for (j, p) in locations.enumerated() {
                let m = weights[j] / divisor
                meanX += m * p.x
                out[b + 2] += m * p.y
                out[b + 3] += m * p.height
                out[b + 4] += m * abs(p.x)
                out[b + 5] += m * p.span
                out[b + 6] += m * p.y * p.center
                out[b + 7] += m * p.y * abs(p.x)
            }
            for (j, p) in locations.enumerated() {
                let m = weights[j] / divisor
                out[b + 8] += m * abs(p.y - out[b + 2])
                out[b + 9] += m * abs(p.x - meanX)
            }
        }
        return out
    }
}
