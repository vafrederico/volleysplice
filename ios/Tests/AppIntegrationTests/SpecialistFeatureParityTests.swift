import Foundation
import XCTest
@testable import VolleySplice

/// Numerical parity and multi-threaded determinism tests for the workspace-backed
/// serving-side and side-switch specialist extractors and inference optimizations.
final class SpecialistFeatureParityTests: XCTestCase {

    // MARK: - Inline Reference Implementations (pre-optimization scalar Swift)

    private enum ServingSideReference {
        static let width = 192
        static let height = 108
        static let size = width * height

        private struct Components { var labels: [Int], areas: [Int], centroidX: [Double], centroidY: [Double] }
        private struct Motion { let energy: [Double], flowX: [Double], flowY: [Double], divergence: [Double] }
        private struct PairSummary { let grid: [Double], rows: [Double], statistics: [Double] }

        static func extract(courtGray: [[UInt8]], flightGray: [[UInt8]]) throws -> [Double] {
            try courtFlow(courtGray) + flight(flightGray)
        }

        static func courtFlow(_ frames: [[UInt8]]) throws -> [Double] {
            let phasePairs = [[(0, 1), (1, 2)], [(2, 3), (3, 4), (4, 5)], [(5, 6), (6, 7)]]
            let band = max(1, Int((Float(height) * 0.32).rounded()))
            var phases: [[[Double]]] = []
            for pairs in phasePairs {
                var near: [[Double]] = [], far: [[Double]] = []
                for (before, after) in pairs {
                    let flow = try ServingSideFeatureExtractor.primitiveFlow(frames[before], frames[after], flight: false)
                    let xs = (0..<size).map { flow[$0 * 2] }, ys = (0..<size).map { flow[$0 * 2 + 1] }
                    let medianX = Double(Float(quantile(xs, 0.5))), medianY = Double(Float(quantile(ys, 0.5)))
                    var residual = [Double](repeating: 0, count: size * 2), magnitude = [Double](repeating: 0, count: size)
                    var active = [UInt8](repeating: 0, count: size)
                    for i in 0..<size {
                        let x = Float(flow[i * 2] - medianX), y = Float(flow[i * 2 + 1] - medianY)
                        residual[i * 2] = Double(x); residual[i * 2 + 1] = Double(y)
                        magnitude[i] = Double(Float(hypot(Double(x), Double(y))))
                        active[i] = magnitude[i] >= 1 ? 1 : 0
                    }
                    let opened = try ServingSideFeatureExtractor.primitiveOpen(active)
                    near.append(courtZone(residual, magnitude, opened, y0: height - band, y1: height))
                    far.append(courtZone(residual, magnitude, opened, y0: 0, y1: band))
                }
                phases.append([meanVectors(near), meanVectors(far)])
            }
            var result: [Double] = []
            for phase in 0..<3 {
                result += phases[phase][0]; result += phases[phase][1]
                for i in 0..<5 { result.append(phases[phase][0][i] - phases[phase][1][i]) }
            }
            for zone in 0..<2 {
                let pre = phases[0][zone], contact = phases[1][zone], post = phases[2][zone]
                for i in [0, 2, 3] { result.append(contact[i] - pre[i]) }
                for i in [0, 2] { result.append(post[i] - contact[i]) }
            }
            for i in [0, 2, 3] { result.append((phases[1][0][i] - phases[0][0][i]) - (phases[1][1][i] - phases[0][1][i])) }
            return result
        }

        static func flight(_ frames: [[UInt8]]) throws -> [Double] {
            var pairs: [PairSummary] = []
            for i in 0..<8 {
                pairs.append(summarizeFlight(try flightMotion(frames[i], frames[i + 1])))
            }
            var phases: [PairSummary] = [], result: [Double] = []
            for indices in [[0, 1, 2], [3, 4, 5], [6, 7]] {
                let phase = PairSummary(
                    grid: meanVectors(indices.map { pairs[$0].grid }),
                    rows: meanVectors(indices.map { pairs[$0].rows }),
                    statistics: meanVectors(indices.map { pairs[$0].statistics })
                )
                phases.append(phase); result += phase.grid; result += phase.rows; result += phase.statistics
            }
            for (before, after) in [(0, 1), (1, 2)] {
                for i in [3, 5, 6, 9, 10, 11, 12, 13, 14] { result.append(phases[after].statistics[i] - phases[before].statistics[i]) }
                for row in 0..<4 {
                    var old = 0.0, new = 0.0
                    for column in 0..<6 { old += phases[before].grid[row * 6 + column]; new += phases[after].grid[row * 6 + column] }
                    result.append(new - old)
                }
            }
            return result
        }

        private static func courtZone(_ residual: [Double], _ magnitude: [Double], _ opened: [UInt8], y0: Int, y1: Int) -> [Double] {
            let localHeight = y1 - y0, count = width * localHeight
            var localActive = [UInt8](repeating: 0, count: count), localMagnitude = [Double](repeating: 0, count: count)
            var activePixels = 0, fx = 0.0, fy = 0.0
            for y in y0..<y1 { for x in 0..<width {
                let source = y * width + x, target = (y - y0) * width + x
                localMagnitude[target] = magnitude[source]
                if opened[source] != 0 {
                    localActive[target] = 1; activePixels += 1; fx += residual[source * 2]; fy += residual[source * 2 + 1]
                }
            } }
            let comps = components(localActive, width: width, height: localHeight)
            var largest = 0, cx = 0.0, cy = 0.0
            for i in comps.areas.indices where comps.areas[i] > largest {
                largest = comps.areas[i]; cx = comps.centroidX[i] / Double(max(width - 1, 1))
                cy = comps.centroidY[i] / Double(max(localHeight - 1, 1))
            }
            let diagonal = hypot(Double(localHeight), Double(width)), n = Double(count)
            return [localMagnitude.reduce(0, +) / n / diagonal, quantile(localMagnitude, 0.9) / diagonal,
                    Double(activePixels) / n, Double(largest) / n, Double(comps.areas.count) / max(n / 1000, 1), cx, cy,
                    activePixels == 0 ? 0 : fx / Double(activePixels) / Double(width),
                    activePixels == 0 ? 0 : fy / Double(activePixels) / Double(localHeight)]
        }

        private static func flightMotion(_ before: [UInt8], _ after: [UInt8]) throws -> Motion {
            let flow = try ServingSideFeatureExtractor.primitiveFlow(before, after, flight: true)
            var coefficients = affineCoefficients(flow)
            let stride = max(1, min(width, height) / 24)
            var sampleResiduals: [Double] = []
            for y in Swift.stride(from: 0, to: height, by: stride) { for x in Swift.stride(from: 0, to: width, by: stride) {
                let dx = Double(x) / Double(width - 1), dy = Double(y) / Double(height - 1), offset = (y * width + x) * 2
                let predictedX = dx * coefficients[0][0] + dy * coefficients[0][1] + coefficients[0][2]
                let predictedY = dx * coefficients[1][0] + dy * coefficients[1][1] + coefficients[1][2]
                sampleResiduals.append(hypot(flow[offset] - predictedX, flow[offset + 1] - predictedY))
            } }
            let cutoff = quantile(sampleResiduals, 0.75), retained = sampleResiduals.map { $0 <= cutoff }
            if retained.filter({ $0 }).count >= 6 { coefficients = affineCoefficients(flow, retained: retained) }
            var fx = [Double](repeating: 0, count: size), fy = fx, magnitude = fx
            let diagonal = hypot(Double(height), Double(width))
            for y in 0..<height { for x in 0..<width {
                let i = y * width + x, dx = Double(x) / Double(width - 1), dy = Double(y) / Double(height - 1)
                let px = Float(dx * coefficients[0][0] + dy * coefficients[0][1] + coefficients[0][2])
                let py = Float(dx * coefficients[1][0] + dy * coefficients[1][1] + coefficients[1][2])
                let rx = Float(flow[i * 2] - Double(px)), ry = Float(flow[i * 2 + 1] - Double(py))
                fx[i] = Double(rx / Float(width)); fy[i] = Double(ry / Float(height))
                magnitude[i] = Double(Float(hypot(Double(rx), Double(ry)) / diagonal))
            } }
            let threshold = max(7.5e-4, quantile(magnitude, 0.9))
            let energy = magnitude.map { Double(Float(max($0 - threshold, 0))) }
            var divergence = [Double](repeating: 0, count: size)
            for y in 0..<height { for x in 0..<width {
                let i = y * width + x
                let dx = x == 0 ? fx[i + 1] - fx[i] : x == width - 1 ? fx[i] - fx[i - 1] : (fx[i + 1] - fx[i - 1]) / 2
                let dy = y == 0 ? fy[i + width] - fy[i] : y == height - 1 ? fy[i] - fy[i - width] : (fy[i + width] - fy[i - width]) / 2
                divergence[i] = Double(Float(dx * Double(width) + dy * Double(height)))
            } }
            return Motion(energy: energy, flowX: fx, flowY: fy, divergence: divergence)
        }

        private static func summarizeFlight(_ motion: Motion) -> PairSummary {
            let total = motion.energy.reduce(0, +)
            var cx = 0.5, cy = 0.5, sx = 0.0, sy = 0.0, entropy = 0.0
            if total > 0 {
                cx = 0; cy = 0
                for y in 0..<height { for x in 0..<width {
                    let e = motion.energy[y * width + x]
                    cx += Double(x) / Double(width - 1) * e; cy += Double(y) / Double(height - 1) * e
                } }
                cx /= total; cy /= total
                var vx = 0.0, vy = 0.0
                for y in 0..<height { for x in 0..<width {
                    let e = motion.energy[y * width + x]
                    vx += pow(Double(x) / Double(width - 1) - cx, 2) * e
                    vy += pow(Double(y) / Double(height - 1) - cy, 2) * e
                    if e > 0 { let p = e / total; entropy -= p * log(p) }
                } }
                sx = sqrt(max(0, vx / total)); sy = sqrt(max(0, vy / total)); entropy /= max(log(Double(size)), 1)
            }
            var grid = [Double](repeating: 0, count: 24), rows = [Double](repeating: 0, count: 4)
            for row in 0..<4 {
                let y0 = row * height / 4, y1 = (row + 1) * height / 4
                var rowTotal = 0.0, rowFlow = 0.0
                for column in 0..<6 {
                    let x0 = column * width / 6, x1 = (column + 1) * width / 6
                    var cellTotal = 0.0
                    for y in y0..<y1 { for x in x0..<x1 { cellTotal += motion.energy[y * width + x] } }
                    grid[row * 6 + column] = total > 0 ? cellTotal / total : 0; rowTotal += cellTotal
                }
                if rowTotal > 0 {
                    for y in y0..<y1 { for x in 0..<width { let i = y * width + x; rowFlow += motion.flowY[i] * motion.energy[i] } }
                    rows[row] = rowFlow / rowTotal
                }
            }
            let active: [UInt8] = motion.energy.map { $0 > 0 ? 1 : 0 }
            let comps = components(active, width: width, height: height)
            let largest = comps.areas.max() ?? 0, smallThreshold = max(4, Double(size) * 0.0025)
            let smallLabels = Set(comps.areas.indices.filter { Double(comps.areas[$0]) <= smallThreshold })
            var activeCount = 0, bottom = 0.0, top = 0.0, smallTotal = 0.0, smallY = 0.0, smallFlowY = 0.0
            for y in 0..<height { for x in 0..<width {
                let i = y * width + x, e = motion.energy[i]
                if e > 0 { activeCount += 1 }
                if y >= height / 2 { bottom += e } else { top += e }
                if e > 0 && smallLabels.contains(comps.labels[i]) {
                    smallTotal += e; smallY += Double(y) / Double(height - 1) * e; smallFlowY += motion.flowY[i] * e
                }
            } }
            let statistics = [total / Double(size), Double(activeCount) / Double(size), cx, cy, sx, sy, entropy, Double(largest) / Double(size),
                weightedMean(motion.flowX, motion.energy, total), weightedMean(motion.flowY, motion.energy, total),
                weightedMean(motion.divergence, motion.energy, total), total > 0 ? (bottom - top) / total : 0,
                total > 0 ? smallTotal / total : 0, smallTotal > 0 ? smallY / smallTotal : 0, smallTotal > 0 ? smallFlowY / smallTotal : 0]
            return PairSummary(grid: grid, rows: rows, statistics: statistics)
        }

        private static func affineCoefficients(_ flow: [Double], retained: [Bool]? = nil) -> [[Double]] {
            let stride = max(1, min(width, height) / 24)
            var matrix = [Double](repeating: 0, count: 9), targetX = [Double](repeating: 0, count: 3), targetY = targetX
            var sampleIndex = 0
            for y in Swift.stride(from: 0, to: height, by: stride) { for x in Swift.stride(from: 0, to: width, by: stride) {
                let include = retained == nil || retained![sampleIndex]; sampleIndex += 1
                if !include { continue }
                let design = [Double(x) / Double(width - 1), Double(y) / Double(height - 1), 1], offset = (y * width + x) * 2
                for row in 0..<3 {
                    targetX[row] += design[row] * flow[offset]; targetY[row] += design[row] * flow[offset + 1]
                    for column in 0..<3 { matrix[row * 3 + column] += design[row] * design[column] }
                }
            } }
            return [solve3(matrix, targetX), solve3(matrix, targetY)]
        }

        private static func solve3(_ matrix: [Double], _ vector: [Double]) -> [Double] {
            var work = [[matrix[0], matrix[1], matrix[2], vector[0]],
                        [matrix[3], matrix[4], matrix[5], vector[1]],
                        [matrix[6], matrix[7], matrix[8], vector[2]]]
            for column in 0..<3 {
                var pivot = column
                for row in (column + 1)..<3 where abs(work[row][column]) > abs(work[pivot][column]) { pivot = row }
                work.swapAt(column, pivot)
                if abs(work[column][column]) < 1e-12 { return [0, 0, 0] }
                for row in (column + 1)..<3 {
                    let factor = work[row][column] / work[column][column]
                    for i in column..<4 { work[row][i] -= factor * work[column][i] }
                }
            }
            var result = [Double](repeating: 0, count: 3)
            for row in stride(from: 2, through: 0, by: -1) {
                var value = work[row][3]
                for column in (row + 1)..<3 { value -= work[row][column] * result[column] }
                result[row] = value / work[row][row]
            }
            return result
        }

        private static func components(_ active: [UInt8], width: Int, height: Int) -> Components {
            var labels = [Int](repeating: -1, count: active.count), queue = [Int](repeating: 0, count: active.count)
            var areas: [Int] = [], cx: [Double] = [], cy: [Double] = []
            for origin in active.indices {
                if active[origin] == 0 || labels[origin] != -1 { continue }
                let label = areas.count
                var head = 0, tail = 1, sumX = 0, sumY = 0
                queue[0] = origin; labels[origin] = label
                while head < tail {
                    let i = queue[head]; head += 1
                    let y = i / width, x = i % width
                    sumX += x; sumY += y
                    for dy in -1...1 {
                        let nextY = y + dy; if nextY < 0 || nextY >= height { continue }
                        for dx in -1...1 {
                            if dx == 0 && dy == 0 { continue }
                            let nextX = x + dx; if nextX < 0 || nextX >= width { continue }
                            let next = nextY * width + nextX
                            if active[next] != 0 && labels[next] == -1 { labels[next] = label; queue[tail] = next; tail += 1 }
                        }
                    }
                }
                areas.append(tail); cx.append(Double(sumX) / Double(tail)); cy.append(Double(sumY) / Double(tail))
            }
            return Components(labels: labels, areas: areas, centroidX: cx, centroidY: cy)
        }

        private static func weightedMean(_ values: [Double], _ weights: [Double], _ total: Double) -> Double {
            if total <= 0 { return 0 }
            var sum = 0.0; for i in values.indices { sum += values[i] * weights[i] }; return sum / total
        }

        private static func quantile(_ values: [Double], _ probability: Double) -> Double {
            if values.isEmpty { return 0 }
            let sorted = values.sorted(), position = Double(values.count - 1) * max(0, min(1, probability))
            let lower = Int(floor(position)), upper = Int(ceil(position)), fraction = position - Double(lower)
            return sorted[lower] * (1 - fraction) + sorted[upper] * fraction
        }

        private static func meanVectors(_ values: [[Double]]) -> [Double] {
            guard let first = values.first else { return [] }
            var result = [Double](repeating: 0, count: first.count)
            for value in values { for i in result.indices { result[i] += value[i] } }
            for i in result.indices { result[i] /= Double(values.count) }
            return result
        }
    }

    private enum SideSwitchReference {
        static let width = 256
        static let height = 144
        static let size = width * height

        private struct Prepared { let gray: [[UInt8]], hsv: [[UInt8]], median: [Double], motion: [Double], maximumShift: Double, minimumResponse: Double }
        private struct Palette { let values: [Double], instability: Double }
        private struct Broad { let near: Palette, far: Palette, tightNear: Palette, tightFar: Palette, global: Palette, maximumShift: Double, minimumResponse: Double }
        private struct Player { let near: [Double], far: [Double], global: [Double], instability: Double, coverage: Double, count: Double, nearSupport: Double, farSupport: Double }
        private struct Box { let x: Int, y: Int, width: Int, height: Int, area: Int }
        private struct Weighted { let palette: [Double], weight: Double }

        static func estimateCourtGeometry(_ frames: [[UInt8]]) throws -> SideSwitchFeatureExtractor.CourtGeometry {
            var candidates: [(Double, Double)] = []
            for frame in frames {
                if let pair = try SideSwitchFeatureExtractor.primitiveNetLine(frame) {
                    candidates.append(pair)
                }
            }
            if candidates.isEmpty { return .init(netYRatio: 0.5, confidence: 0) }
            let positions = candidates.map { $0.0 }
            var center = quantile(positions, 0.5)
            let initialCenter = center, deviations = positions.map { abs($0 - initialCenter) }
            let cutoff = max(0.035, quantile(deviations, 0.5) * 2.5)
            var weighted = 0.0, weight = 0.0
            for i in candidates.indices where deviations[i] <= cutoff { weighted += candidates[i].0 * candidates[i].1; weight += candidates[i].1 }
            if weight > 0 { center = weighted / weight }
            let median = quantile(positions, 0.5), dispersion = quantile(positions.map { abs($0 - median) }, 0.5)
            return .init(
                netYRatio: min(max(center, 0.25), 0.68),
                confidence: min(max(Double(candidates.count) / Double(frames.count) * max(0, 1 - dispersion / 0.1), 0), 1)
            )
        }

        static func extract(beforeFrames: [[UInt8]], afterFrames: [[UInt8]], geometry: SideSwitchFeatureExtractor.CourtGeometry) throws -> [Double] {
            let before = try prepare(beforeFrames, geometry), after = try prepare(afterFrames, geometry)
            let bb = broad(before), ab = broad(after), bp = players(before), ap = players(after)
            let broadSame = assignment(bb.near.values, bb.far.values, ab.near.values, ab.far.values)
            let tightSame = assignment(bb.tightNear.values, bb.tightFar.values, ab.tightNear.values, ab.tightFar.values)
            let same = (hellinger(bp.near, ap.near) + hellinger(bp.far, ap.far)) / 2
            let swapped = (hellinger(bp.near, ap.far) + hellinger(bp.far, ap.near)) / 2
            let beforeSeparation = hellinger(bp.near, bp.far), afterSeparation = hellinger(ap.near, ap.far)
            return [broadSame.0, tightSame.0, (broadSame.1 + tightSame.1) / 2, hellinger(bb.global.values, ab.global.values),
                max(bb.maximumShift, ab.maximumShift), min(bb.minimumResponse, ab.minimumResponse), same, swapped, same - swapped,
                -cosine(subtract(bp.near, bp.far), subtract(ap.near, ap.far)), min(beforeSeparation, afterSeparation), abs(beforeSeparation - afterSeparation),
                bp.instability, ap.instability, hellinger(bp.global, ap.global), min(bp.coverage, ap.coverage), abs(bp.coverage - ap.coverage),
                min(bp.count, ap.count), abs(bp.count - ap.count), min(bp.nearSupport, ap.nearSupport), min(bp.farSupport, ap.farSupport),
                abs(abs(bp.nearSupport - bp.farSupport) - abs(ap.nearSupport - ap.farSupport))]
        }

        private static func prepare(_ frames: [[UInt8]], _ geometry: SideSwitchFeatureExtractor.CourtGeometry) throws -> Prepared {
            let prepared = try SideSwitchFeatureExtractor.primitivePrepare(frames, netYRatio: geometry.netYRatio)
            var median = [Double](repeating: 0, count: size), motion = median
            for pixel in 0..<size {
                let values = (0..<7).map { Double(prepared.gray[$0][pixel]) }.sorted()
                median[pixel] = values[3]; motion[pixel] = (values[6] - values[0]) / 255
            }
            return Prepared(gray: prepared.gray, hsv: prepared.hsv, median: median, motion: motion,
                            maximumShift: prepared.maxShift, minimumResponse: prepared.minResponse)
        }

        private static func broad(_ prepared: Prepared) -> Broad {
            Broad(near: pooledRegion(prepared, 0.44, 0.98), far: pooledRegion(prepared, 0.15, 0.6),
                  tightNear: pooledRegion(prepared, 0.56, 0.91), tightFar: pooledRegion(prepared, 0.27, 0.53),
                  global: pooledRegion(prepared, 0.08, 0.98), maximumShift: prepared.maximumShift, minimumResponse: prepared.minimumResponse)
        }

        private static func rounded(_ value: Float) -> Int { Int(floor(Double(value) + 0.5)) }

        private static func pooledRegion(_ prepared: Prepared, _ topRatio: Double, _ bottomRatio: Double) -> Palette {
            let top = rounded(Float(height) * Float(topRatio)), bottom = rounded(Float(height) * Float(bottomRatio))
            let left = rounded(Float(width) * 0.06), right = rounded(Float(width) * 0.94)
            var palettes: [[Double]] = []
            for frame in prepared.gray.indices {
                var weights = [Double](repeating: 0, count: size)
                for pixel in 0..<size {
                    weights[pixel] = max(abs(Double(prepared.gray[frame][pixel]) - prepared.median[pixel]) / 255 - 2 / 255.0, 0)
                        + 0.2 * max(prepared.motion[pixel] - 5 / 255.0, 0)
                }
                palettes.append(weightedPalette(prepared.hsv[frame], weights, left: left, top: top, right: right, bottom: bottom, uniformWhenEmpty: false))
            }
            let palette = normalizedAverage(palettes)
            return Palette(values: palette, instability: quantile(palettes.map { hellinger($0, palette) }, 0.5))
        }

        private static func weightedPalette(_ hsv: [UInt8], _ weights: [Double], left: Int, top: Int, right: Int, bottom: Int, uniformWhenEmpty: Bool) -> [Double] {
            var bins = [Double](repeating: 0, count: 52), total = 0.0
            for y in top..<bottom { for x in left..<right {
                let pixel = y * width + x, weight = weights[pixel]
                if weight <= 0 { continue }
                let offset = pixel * 3, hue = min(11, Int(hsv[offset]) / 15), saturation = min(3, Int(hsv[offset + 1]) / 64), value = min(3, Int(hsv[offset + 2]) / 64)
                bins[hue * 4 + saturation] += weight; bins[48 + value] += weight; total += weight * 2
            } }
            if total < 1e-8 {
                if uniformWhenEmpty { return [Double](repeating: 1 / 52.0, count: 52) }
                return weightedPalette(hsv, [Double](repeating: 1, count: weights.count), left: left, top: top, right: right, bottom: bottom, uniformWhenEmpty: true)
            }
            return bins.map { $0 / total }
        }

        private static func normalizedAverage(_ palettes: [[Double]], weights: [Double]? = nil) -> [Double] {
            guard let first = palettes.first else { return [Double](repeating: 1 / 52.0, count: 52) }
            var output = [Double](repeating: 0, count: first.count), weightTotal = 0.0
            for row in palettes.indices {
                let weight = weights?[row] ?? 1; weightTotal += weight
                for i in output.indices { output[i] += palettes[row][i] * weight }
            }
            var total = 0.0
            for i in output.indices { output[i] /= max(weightTotal, 1e-12); total += output[i] }
            return output.map { $0 / max(total, 1e-12) }
        }

        private static func pooledWeighted(_ values: [Weighted]) -> Palette {
            if values.isEmpty { return Palette(values: [Double](repeating: 1 / 52.0, count: 52), instability: 0) }
            let palette = normalizedAverage(values.map(\.palette), weights: values.map(\.weight))
            return Palette(values: palette, instability: quantile(values.map { hellinger($0.palette, palette) }, 0.5))
        }

        private static func players(_ prepared: Prepared) -> Player {
            var near: [Weighted] = [], far: [Weighted] = [], global: [Weighted] = []
            var coverages: [Double] = [], counts: [Double] = [], nearSupport = 0.0, farSupport = 0.0
            for frame in prepared.gray.indices {
                let gray = prepared.gray[frame], hsv = prepared.hsv[frame]
                let difference = (0..<size).map { abs(Double(gray[$0]) - prepared.median[$0]) / 255 }
                let boxes = proposalBoxes(difference)
                var covered = [UInt8](repeating: 0, count: size)
                counts.append(Double(boxes.count))
                for box in boxes {
                    var weights = [Double](repeating: 0, count: size), support = 0.0
                    for y in box.y..<(box.y + box.height) { for x in box.x..<(box.x + box.width) {
                        let p = y * width + x; covered[p] = 1
                        let saturation = Double(hsv[p * 3 + 1]) / 255
                        weights[p] = difference[p] + 0.15 * prepared.motion[p] + 0.01 * saturation; support += weights[p]
                    } }
                    support = max(support, 1e-8)
                    let palette = weightedPalette(hsv, weights, left: box.x, top: box.y, right: box.x + box.width, bottom: box.y + box.height, uniformWhenEmpty: true)
                    let footY = Double(box.y + box.height) / Double(height), nearProbability = 1 / (1 + exp(-(footY - 0.63) / 0.06)), farProbability = 1 - nearProbability
                    if nearProbability >= 0.08 { let weight = support * nearProbability; near.append(.init(palette: palette, weight: weight)); nearSupport += weight }
                    if farProbability >= 0.08 { let weight = support * farProbability; far.append(.init(palette: palette, weight: weight)); farSupport += weight }
                    global.append(.init(palette: palette, weight: support))
                }
                coverages.append(Double(covered.reduce(0) { $0 + Int($1) }) / Double(size))
            }
            let np = pooledWeighted(near), fp = pooledWeighted(far), gp = pooledWeighted(global), total = max(nearSupport + farSupport, 1e-12)
            return Player(near: np.values, far: fp.values, global: gp.values, instability: (np.instability + fp.instability) / 2,
                          coverage: mean(coverages), count: mean(counts), nearSupport: nearSupport / total, farSupport: farSupport / total)
        }

        private static func proposalBoxes(_ difference: [Double]) -> [Box] {
            let numeric = difference.map { min(max(floor($0 * 255), 0), 255) }, threshold = max(12, floor(quantile(numeric, 0.94)))
            let mask: [UInt8] = numeric.map { $0 >= threshold ? 1 : 0 }
            var candidates: [(Box, Double, Int)] = []
            for box in components(closeMask(mask)) {
                let bottom = box.y + box.height, aspect = Double(box.height) / Double(max(box.width, 1))
                if box.area < 10 || Double(box.area) > Double(size) * 0.035 || box.width < 2 || box.height < 4 ||
                    Double(box.width) > Double(width) * 0.18 || Double(box.height) > Double(height) * 0.48 || aspect < 0.45 || aspect > 5.5 ||
                    Double(bottom) < Double(height) * 0.35 || Double(box.y) > Double(height) * 0.95 { continue }
                let px = max(1, rounded(Float(box.width) * 0.18)), py = max(1, rounded(Float(box.height) * 0.1))
                let x = max(0, box.x - px), y = max(0, box.y - py), right = min(width, box.x + box.width + px), lower = min(height, bottom + py)
                let expanded = Box(x: x, y: y, width: right - x, height: lower - y, area: box.area)
                let score = Double(box.area) * pow(0.5 + Double(lower) / Double(height), 2) * min(aspect, 2.5)
                candidates.append((expanded, score, candidates.count))
            }
            candidates.sort { $0.1 == $1.1 ? $0.2 < $1.2 : $0.1 > $1.1 }
            var selected: [Box] = []
            for candidate in candidates {
                if selected.allSatisfy({ iou(candidate.0, $0) < 0.35 }) { selected.append(candidate.0) }
                if selected.count == 6 { break }
            }
            return selected
        }

        private static func closeMask(_ mask: [UInt8]) -> [UInt8] {
            let offsets = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
            var dilated = [UInt8](repeating: 0, count: size), eroded = dilated
            for y in 0..<height { for x in 0..<width {
                for (dx, dy) in offsets {
                    let nx = x + dx, ny = y + dy
                    if nx >= 0 && nx < width && ny >= 0 && ny < height && mask[ny * width + nx] > 0 { dilated[y * width + x] = 1; break }
                }
            } }
            for y in 0..<height { for x in 0..<width {
                var all = true
                for (dx, dy) in offsets {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || nx >= width || ny < 0 || ny >= height || dilated[ny * width + nx] == 0 { all = false; break }
                }
                eroded[y * width + x] = all ? 1 : 0
            } }
            return eroded
        }

        private static func components(_ mask: [UInt8]) -> [Box] {
            var seen = [Bool](repeating: false, count: size), queue = [Int](repeating: 0, count: size), result: [Box] = []
            for origin in 0..<size {
                if mask[origin] == 0 || seen[origin] { continue }
                var head = 0, tail = 1, minX = width, maxX = 0, minY = height, maxY = 0
                queue[0] = origin; seen[origin] = true
                while head < tail {
                    let pixel = queue[head]; head += 1
                    let y = pixel / width, x = pixel % width
                    minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
                    for dy in -1...1 { for dx in -1...1 {
                        if dx == 0 && dy == 0 { continue }
                        let nx = x + dx, ny = y + dy
                        if nx < 0 || nx >= width || ny < 0 || ny >= height { continue }
                        let next = ny * width + nx
                        if mask[next] != 0 && !seen[next] { seen[next] = true; queue[tail] = next; tail += 1 }
                    } }
                }
                result.append(.init(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1, area: tail))
            }
            return result
        }

        private static func iou(_ a: Box, _ b: Box) -> Double {
            let w = max(0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x)), h = max(0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
            let intersection = w * h, union = a.width * a.height + b.width * b.height - intersection
            return union == 0 ? 0 : Double(intersection) / Double(union)
        }

        private static func assignment(_ bn: [Double], _ bf: [Double], _ an: [Double], _ af: [Double]) -> (Double, Double) {
            let same = (hellinger(bn, an) + hellinger(bf, af)) / 2, swapped = (hellinger(bn, af) + hellinger(bf, an)) / 2
            return (same, same - swapped)
        }

        private static func subtract(_ a: [Double], _ b: [Double]) -> [Double] { a.indices.map { a[$0] - b[$0] } }

        private static func hellinger(_ a: [Double], _ b: [Double]) -> Double {
            var total = 0.0
            for i in a.indices { total += pow(sqrt(max(a[i], 0)) - sqrt(max(b[i], 0)), 2) }
            return sqrt(total) / sqrt(2)
        }

        private static func cosine(_ a: [Double], _ b: [Double]) -> Double {
            var dot = 0.0, an = 0.0, bn = 0.0
            for i in a.indices { dot += a[i] * b[i]; an += a[i] * a[i]; bn += b[i] * b[i] }
            let denominator = sqrt(an * bn); return denominator > 1e-12 ? dot / denominator : 0
        }

        private static func quantile(_ values: [Double], _ p: Double) -> Double {
            if values.isEmpty { return 0 }
            let sorted = values.sorted(), position = Double(values.count - 1) * min(max(p, 0), 1)
            let lower = Int(floor(position)), upper = Int(ceil(position))
            if lower == upper { return sorted[lower] }
            return sorted[lower] * (Double(upper) - position) + sorted[upper] * (position - Double(lower))
        }

        private static func mean(_ values: [Double]) -> Double { values.isEmpty ? 0 : values.reduce(0, +) / Double(values.count) }
    }

    // MARK: - Synthetic Frame Generators

    private func syntheticGrayFrame(step: Int, seed: Int) -> [UInt8] {
        let w = ServingSideFeatureExtractor.width
        let h = ServingSideFeatureExtractor.height
        var frame = [UInt8](repeating: 0, count: w * h)
        let panX = Double(step) * 0.45
        let panY = Double(step) * 0.25
        let nearX = 48.0 + Double(step * 4 + seed * 3)
        let nearY = 86.0 - Double(step) * 1.2
        let farX = 136.0 - Double(step * 3 + seed * 2)
        let farY = 18.0 + Double(step) * 0.8
        let ballX = 62.0 + Double(step * 7)
        let ballY = 68.0 - Double(step * 4)

        for y in 0..<h {
            for x in 0..<w {
                let sx = Double(x) - panX
                let sy = Double(y) - panY
                var value = 90.0
                    + 28.0 * sin(sx * 0.14 + Double(seed) * 0.3)
                    + 24.0 * cos(sy * 0.17 - Double(seed) * 0.2)
                    + 12.0 * sin((sx + sy) * 0.21)
                if abs(Double(x) - nearX) <= 8 && abs(Double(y) - nearY) <= 10 { value = 225.0 }
                if abs(Double(x) - farX) <= 7 && abs(Double(y) - farY) <= 7 { value = 25.0 }
                let dxBall = Double(x) - ballX, dyBall = Double(y) - ballY
                if dxBall * dxBall + dyBall * dyBall <= 9.0 { value = 248.0 }
                frame[y * w + x] = UInt8(max(0, min(255, Int(value.rounded()))))
            }
        }
        return frame
    }

    private func syntheticSideSwitchBGR(
        step: Int,
        seed: Int,
        swappedSides: Bool,
        netLineY: Int? = nil
    ) -> [UInt8] {
        let w = SideSwitchFeatureExtractor.width
        let h = SideSwitchFeatureExtractor.height
        var frame = [UInt8](repeating: 0, count: w * h * 3)
        let shiftX = (step % 3) - 1
        let shiftY = ((step + seed) % 2)
        // High luminance contrast vs mid-tone court background so player proposals always fire on both sides.
        let nearJersey: (UInt8, UInt8, UInt8) = swappedSides ? (210, 25, 25) : (20, 245, 245)
        let farJersey: (UInt8, UInt8, UInt8) = swappedSides ? (20, 245, 245) : (210, 25, 25)

        let p1x = 56 + step * 13 + (seed % 3) * 3
        let p1y = 92 + (step % 3) * 2
        let p2x = 188 - step * 12 + (seed % 2) * 3
        let p2y = 96 - (step % 2) * 3
        let p3x = 70 + step * 11 + (seed % 3) * 2
        let p3y = 54 + (step % 2) * 2
        let p4x = 184 - step * 10
        let p4y = 58 - (step % 3)

        for y in 0..<h {
            for x in 0..<w {
                let sx = Double(x + shiftX)
                let sy = Double(y + shiftY)
                let wave = 18.0 * sin(sx * 0.09 + Double(seed) * 0.4) + 16.0 * cos(sy * 0.11 - Double(seed) * 0.3)
                var b = UInt8(max(0, min(255, Int((92.0 + wave).rounded()))))
                var g = UInt8(max(0, min(255, Int((122.0 + wave * 0.8).rounded()))))
                var r = UInt8(max(0, min(255, Int((108.0 - wave * 0.6).rounded()))))

                if (x >= p1x && x < p1x + 11 && y >= p1y && y < p1y + 22)
                    || (x >= p2x && x < p2x + 10 && y >= p2y && y < p2y + 20) {
                    (b, g, r) = nearJersey
                }
                if (x >= p3x && x < p3x + 9 && y >= p3y && y < p3y + 18)
                    || (x >= p4x && x < p4x + 9 && y >= p4y && y < p4y + 18) {
                    (b, g, r) = farJersey
                }
                if let netLineY, abs(y - netLineY) <= 1, x >= 18 && x < w - 18 {
                    (b, g, r) = (250, 250, 250)
                }
                let offset = (y * w + x) * 3
                frame[offset] = b
                frame[offset + 1] = g
                frame[offset + 2] = r
            }
        }
        return frame
    }

    private func syntheticNetLineFrame(lineY: Int?) -> [UInt8] {
        let w = SideSwitchFeatureExtractor.width
        let h = SideSwitchFeatureExtractor.height
        var frame = [UInt8](repeating: 40, count: w * h * 3)
        guard let lineY else { return frame }
        for y in max(0, lineY - 1)...min(h - 1, lineY + 1) {
            for x in 20..<(w - 20) {
                let offset = (y * w + x) * 3
                frame[offset] = 245
                frame[offset + 1] = 245
                frame[offset + 2] = 245
            }
        }
        return frame
    }

    // MARK: - Tests

    func testStaticGrayAndSideSwitchFixturesMatchReference() throws {
        let grayFrame = [UInt8](repeating: 73, count: ServingSideFeatureExtractor.width * ServingSideFeatureExtractor.height)
        let courtFrames = [[UInt8]](repeating: grayFrame, count: 8)
        let flightFrames = [[UInt8]](repeating: grayFrame, count: 9)

        let expectedServing = try ServingSideReference.extract(courtGray: courtFrames, flightGray: flightFrames)
        let actualServing = try ServingSideFeatureExtractor.extract(courtGray: courtFrames, flightGray: flightFrames)
        XCTAssertEqual(actualServing.count, 237)
        for i in 0..<237 {
            XCTAssertEqual(actualServing[i], expectedServing[i], accuracy: 1e-12, "Static serving feature \(i)")
        }
        XCTAssertNoThrow(try ServingSideFeatureExtractor.validateStaticGrayFixture())

        let bgrFrame = [UInt8](repeating: 73, count: SideSwitchFeatureExtractor.width * SideSwitchFeatureExtractor.height * 3)
        let bgrFrames = [[UInt8]](repeating: bgrFrame, count: 7)
        let geometry = try SideSwitchFeatureExtractor.estimateCourtGeometry(bgrFrames)
        XCTAssertEqual(geometry, SideSwitchFeatureExtractor.CourtGeometry(netYRatio: 0.5, confidence: 0))
        let expectedSwitch = try SideSwitchReference.extract(beforeFrames: bgrFrames, afterFrames: bgrFrames, geometry: geometry)
        let actualSwitch = try SideSwitchFeatureExtractor.extract(beforeFrames: bgrFrames, afterFrames: bgrFrames, geometry: geometry)
        XCTAssertEqual(actualSwitch.count, 22)
        for i in 0..<22 {
            XCTAssertEqual(actualSwitch[i], expectedSwitch[i], accuracy: 1e-12, "Static side-switch feature \(i)")
        }
        XCTAssertNoThrow(try SideSwitchFeatureExtractor.validateStaticFixture())
    }

    func testServingSideWorkspaceMatchesReferenceOnMovingSyntheticFrames() throws {
        let workspace = try ServingSideFeatureExtractor.Workspace()
        for seed in [1, 4] {
            let courtFrames = (0..<8).map { syntheticGrayFrame(step: $0, seed: seed) }
            let flightFrames = (0..<9).map { syntheticGrayFrame(step: $0 + 2, seed: seed + 10) }

            let refCourt = try ServingSideReference.courtFlow(courtFrames)
            let optCourt = try workspace.courtFlow(courtFrames)
            XCTAssertEqual(optCourt.count, 82)
            for i in 0..<82 {
                XCTAssertEqual(optCourt[i], refCourt[i], accuracy: 1e-12, "Seed \(seed) court feature \(i)")
            }

            let refFlight = try ServingSideReference.flight(flightFrames)
            let optFlight = try workspace.flight(flightFrames)
            XCTAssertEqual(optFlight.count, 155)
            for i in 0..<155 {
                XCTAssertEqual(optFlight[i], refFlight[i], accuracy: 1e-12, "Seed \(seed) flight feature \(i)")
            }

            let combined = try workspace.extract(courtGray: courtFrames, flightGray: flightFrames)
            XCTAssertEqual(combined, optCourt + optFlight)
            // Verify non-trivial motion was actually generated so reductions were exercised.
            XCTAssertGreaterThan(optCourt[0], 0)
            XCTAssertGreaterThan(optFlight[28], 0)
        }
    }

    func testServingSideExtractBatchParallelMatchesSingleThreadAndReference() throws {
        let duration = 45.0
        let candidates = (0..<6).map { index in
            ServingSideInference.CandidateInterval(
                id: String(format: "R%03d", index + 1),
                start: Double(index * 6 + 3),
                end: Double(index * 6 + 7),
                agreement: ProductionEnsemble.bothModels
            )
        }
        let requested = try ServingSideInference.requestedTimestamps(candidates: candidates, duration: duration)
        var grayByTime: [Double: [UInt8]] = [:]
        for (i, time) in requested.enumerated() {
            grayByTime[time] = syntheticGrayFrame(step: i % 11, seed: i / 11 + 2)
        }

        var singleFractions: [Double] = []
        let single = try ServingSideFeatureExtractor.extractBatch(
            candidates: candidates, duration: duration, grayByTime: grayByTime, workerCount: 1
        ) { fraction, _ in singleFractions.append(fraction) }

        var parallelFractions: [Double] = []
        let parallel = try ServingSideFeatureExtractor.extractBatch(
            candidates: candidates, duration: duration, grayByTime: grayByTime, workerCount: 4
        ) { fraction, _ in parallelFractions.append(fraction) }

        XCTAssertEqual(single.count, candidates.count * 237)
        XCTAssertEqual(parallel, single)
        XCTAssertEqual(parallelFractions.count, candidates.count)
        XCTAssertEqual(parallelFractions, singleFractions)
        for i in 1..<parallelFractions.count {
            XCTAssertGreaterThan(parallelFractions[i], parallelFractions[i - 1])
        }
        XCTAssertEqual(parallelFractions.last ?? 0, 1.0, accuracy: 1e-12)

        for (index, candidate) in candidates.enumerated() {
            let expected = try ServingSideFeatureExtractor.extract(candidate: candidate, duration: duration, grayByTime: grayByTime)
            let slice = Array(parallel[(index * 237)..<((index + 1) * 237)])
            XCTAssertEqual(slice, expected)
        }
    }

    func testSideSwitchWorkspaceMatchesReferenceAcrossNetYRatios() throws {
        let workspace = try SideSwitchFeatureExtractor.Workspace()
        let beforeFrames = (0..<7).map { syntheticSideSwitchBGR(step: $0, seed: 1, swappedSides: false) }
        let afterFrames = (0..<7).map { syntheticSideSwitchBGR(step: $0, seed: 2, swappedSides: true) }

        // Reuse the same workspace across changing netYRatio values to exercise mapY rebuild and cache hit.
        for ratio in [0.38, 0.62, 0.38] {
            let geometry = SideSwitchFeatureExtractor.CourtGeometry(netYRatio: ratio, confidence: 0.9)
            let ref = try SideSwitchReference.extract(beforeFrames: beforeFrames, afterFrames: afterFrames, geometry: geometry)
            let actual = try workspace.extract(beforeFrames: beforeFrames, afterFrames: afterFrames, geometry: geometry)
            XCTAssertEqual(actual.count, 22)
            for i in 0..<22 {
                XCTAssertEqual(actual[i], ref[i], accuracy: 1e-12, "netYRatio=\(ratio) feature \(i)")
            }
            // Confirm player proposals were found so player palette & box paths were exercised.
            XCTAssertGreaterThan(actual[17], 0)
        }

        // Also test near-zero motion frames to verify uniform-weight fallback in broad palettes.
        let lowMotionFrame = syntheticSideSwitchBGR(step: 0, seed: 5, swappedSides: false)
        let constant7 = [[UInt8]](repeating: lowMotionFrame, count: 7)
        let geometry = SideSwitchFeatureExtractor.CourtGeometry(netYRatio: 0.46, confidence: 0.5)
        let refConst = try SideSwitchReference.extract(beforeFrames: constant7, afterFrames: constant7, geometry: geometry)
        let actConst = try workspace.extract(beforeFrames: constant7, afterFrames: constant7, geometry: geometry)
        for i in 0..<22 {
            XCTAssertEqual(actConst[i], refConst[i], accuracy: 1e-12, "Constant-frame fallback feature \(i)")
        }
    }

    func testEstimateCourtGeometryHorizontalLinesEmptyAndParallelParity() throws {
        let emptyResult = try SideSwitchFeatureExtractor.estimateCourtGeometry([])
        XCTAssertEqual(emptyResult, SideSwitchFeatureExtractor.CourtGeometry(netYRatio: 0.5, confidence: 0))

        let blankFrames = [[UInt8]](repeating: syntheticNetLineFrame(lineY: nil), count: 6)
        let blankResult = try SideSwitchFeatureExtractor.estimateCourtGeometry(blankFrames, workerCount: 4)
        XCTAssertEqual(blankResult, SideSwitchFeatureExtractor.CourtGeometry(netYRatio: 0.5, confidence: 0))

        let lineFrames: [[UInt8]] = [
            syntheticNetLineFrame(lineY: 66),
            syntheticNetLineFrame(lineY: nil),
            syntheticNetLineFrame(lineY: 67),
            syntheticNetLineFrame(lineY: 65),
            syntheticNetLineFrame(lineY: 42), // outlier rejected by MAD cutoff
            syntheticNetLineFrame(lineY: 66),
            syntheticNetLineFrame(lineY: nil),
            syntheticNetLineFrame(lineY: 66),
            syntheticNetLineFrame(lineY: 67),
            syntheticNetLineFrame(lineY: 65)
        ]
        let ref = try SideSwitchReference.estimateCourtGeometry(lineFrames)
        let single = try SideSwitchFeatureExtractor.estimateCourtGeometry(lineFrames, workerCount: 1)
        let parallel = try SideSwitchFeatureExtractor.estimateCourtGeometry(lineFrames, workerCount: 4)

        XCTAssertGreaterThan(ref.confidence, 0.4)
        XCTAssertEqual(ref.netYRatio, 66.0 / 144.0, accuracy: 0.03)
        XCTAssertEqual(single, parallel)
        XCTAssertEqual(parallel.netYRatio, ref.netYRatio, accuracy: 1e-12)
        XCTAssertEqual(parallel.confidence, ref.confidence, accuracy: 1e-12)
    }

    func testSideSwitchVisualFeaturesParallelMatchesSingleThreadAndReference() throws {
        let duration = 60.0
        let candidates = (0..<5).map { idx -> SideSwitchCandidateProposal in
            let base = Double(idx * 10 + 1)
            return SideSwitchCandidateProposal(
                id: "switch:boundary:R00\(idx + 1):R00\(idx + 2)",
                kind: .adjacentRallyBoundary,
                gapStart: base + 4,
                gapEnd: base + 6,
                transitionTime: base + 5,
                generatorScore: 0,
                sourceRangeIds: [String(format: "R%03d", idx + 1), String(format: "R%03d", idx + 2)],
                beforeStart: base,
                beforeEnd: base + 4,
                afterStart: base + 6,
                afterEnd: base + 10
            )
        }
        let calibrationTimes = (0..<8).map { Double($0) * 1.5 + 0.5 }
        let allTimes = Array(Set(calibrationTimes + candidates.flatMap(SideSwitchInference.candidateSampleTimes)))
            .map { min(max($0, 0), max(duration - 0.01, 0)) }
            .sorted()
        let plan = SideSwitchInference.FramePlan(
            candidates: candidates,
            requestedTimes: allTimes,
            calibrationTimes: calibrationTimes
        )
        var bgrByTime: [Double: [UInt8]] = [:]
        for (i, time) in allTimes.enumerated() {
            bgrByTime[time] = syntheticSideSwitchBGR(
                step: i % 7,
                seed: i / 7 + 1,
                swappedSides: time >= 25.0,
                netLineY: 64
            )
        }

        var singleFractions: [Double] = []
        let single = try SideSwitchFeatureExtractor.visualFeatures(
            plan: plan, duration: duration, bgrByTime: bgrByTime, workerCount: 1
        ) { fraction, _ in singleFractions.append(fraction) }

        var parallelFractions: [Double] = []
        let parallel = try SideSwitchFeatureExtractor.visualFeatures(
            plan: plan, duration: duration, bgrByTime: bgrByTime, workerCount: 4
        ) { fraction, _ in parallelFractions.append(fraction) }

        XCTAssertEqual(single.count, candidates.count * 22)
        XCTAssertEqual(parallel, single)
        XCTAssertEqual(parallelFractions, singleFractions)
        for i in 1..<parallelFractions.count {
            XCTAssertGreaterThan(parallelFractions[i], parallelFractions[i - 1])
        }
        XCTAssertEqual(parallelFractions.last ?? 0, 1.0, accuracy: 1e-12)

        let refGeometry = try SideSwitchReference.estimateCourtGeometry(calibrationTimes.map { bgrByTime[$0]! })
        for (index, candidate) in candidates.enumerated() {
            let times = SideSwitchInference.candidateSampleTimes(candidate).map { min(max($0, 0), max(duration - 0.01, 0)) }
            let before = times.prefix(7).map { bgrByTime[$0]! }
            let after = times.suffix(7).map { bgrByTime[$0]! }
            let ref = try SideSwitchReference.extract(beforeFrames: before, afterFrames: after, geometry: refGeometry)
            let actual = Array(parallel[(index * 22)..<((index + 1) * 22)])
            for i in 0..<22 {
                XCTAssertEqual(actual[i], ref[i], accuracy: 1e-12, "Candidate \(index) feature \(i)")
            }
        }
    }

    func testInferenceOptimizationsAndCachedLoaders() throws {
        // 1. ServingSideInference tiedPercentileRanks parity
        let rows = 15, cols = 12
        let matrix: [Double] = (0..<(rows * cols)).map { idx in
            let r = idx / cols, c = idx % cols
            return Double(((r * 7 + c * 3) % 5)) + Double(r % 2) * 1e-10
        }
        let fastRanks = try ServingSideInference.tiedPercentileRanks(matrix, rows: rows, columns: cols)
        var naiveRanks = [Double](repeating: 0, count: matrix.count)
        for col in 0..<cols {
            let order = (0..<rows).sorted { a, b in
                let va = matrix[a * cols + col], vb = matrix[b * cols + col]
                return va == vb ? a < b : va < vb
            }
            var start = 0
            while start < rows {
                var end = start + 1
                while end < rows && matrix[order[end] * cols + col] == matrix[order[start] * cols + col] { end += 1 }
                let rank = (Double(start + end - 1) / 2) / Double(rows - 1)
                for p in start..<end { naiveRanks[order[p] * cols + col] = rank }
                start = end
            }
        }
        XCTAssertEqual(fastRanks, naiveRanks)

        // 2. ServingSideInference serveHeadEvidence sorted (binary search) + unsorted fallback
        let sortedOutput = ProductionServeOutput(
            modelId: "model-1ca43e38eefc",
            times: [0.5, 1.0, 2.0, 2.0, 3.0, 6.0, 8.0, 12.0],
            probabilities: [0.1, 0.86, 0.4, 0.91, 0.91, 0.2, 0.88, 0.95],
            detections: [.init(time: 2.2, confidence: 0.9), .init(time: 8.1, confidence: 0.92)]
        )
        for anchor in [0.0, 0.5, 2.0, 4.5, 7.0, 10.0, 15.0] {
            let actual = try ServingSideInference.serveHeadEvidence(sortedOutput, anchor: anchor)
            var nearest = 0, nearestDist = Double.infinity, selected: [Int] = []
            for i in sortedOutput.times.indices {
                let d = abs(sortedOutput.times[i] - anchor)
                if d < nearestDist { nearestDist = d; nearest = i }
                if d <= 1.0 + 1e-9 { selected.append(i) }
            }
            if selected.isEmpty { selected.append(nearest) }
            var peak = selected[0]
            for i in selected.dropFirst() where sortedOutput.probabilities[i] > sortedOutput.probabilities[peak] { peak = i }
            XCTAssertEqual(actual.peakTime, sortedOutput.times[peak], "Anchor \(anchor)")
            XCTAssertEqual(actual.peakProbability, Double(sortedOutput.probabilities[peak]), "Anchor \(anchor)")
        }
        let unsortedOutput = ProductionServeOutput(modelId: "unsorted", times: [5.0, 1.0, 3.0], probabilities: [0.9, 0.2, 0.85])
        let unsortedEvidence = try ServingSideInference.serveHeadEvidence(unsortedOutput, anchor: 3.5)
        XCTAssertEqual(unsortedEvidence.peakTime, 3.0)

        // 3. Cached asset loaders (fail-closed + identical predictions)
        let servingURL = try XCTUnwrap(Bundle.main.url(forResource: "serving-side-85bc3325fbd4", withExtension: "json"))
        let servingData = try Data(contentsOf: servingURL)
        let servingDirect = try ServingSideInference(data: servingData)
        let servingCachedData = try ServingSideInference.cached(data: servingData)
        let servingCachedURL = try ServingSideInference.cached(url: servingURL)
        let neutral237 = [Double](repeating: 0.5, count: 237)
        XCTAssertEqual(try servingCachedData.nearProbability(ranked: neutral237), try servingDirect.nearProbability(ranked: neutral237))
        XCTAssertEqual(try servingCachedURL.nearProbability(ranked: neutral237), try servingDirect.nearProbability(ranked: neutral237))
        XCTAssertThrowsError(try ServingSideInference.cached(data: Data("{}".utf8)))

        let switchURL = try XCTUnwrap(Bundle.main.url(forResource: "side-switch-c2570481c30d", withExtension: "json"))
        let switchData = try Data(contentsOf: switchURL)
        let switchDirect = try SideSwitchInference(data: switchData)
        let switchCachedData = try SideSwitchInference.cached(data: switchData)
        let switchCachedURL = try SideSwitchInference.cached(url: switchURL)
        let sample34 = [Double](repeating: 0.5, count: 34)
        XCTAssertEqual(try switchCachedData.predict(features: sample34), try switchDirect.predict(features: sample34))
        XCTAssertEqual(try switchCachedURL.predict(features: sample34), try switchDirect.predict(features: sample34))
        XCTAssertThrowsError(try SideSwitchInference.cached(data: Data("{}".utf8)))

        // 4. SideSwitchInference precomputed StateContext evaluate vs per-candidate stateFeatures
        let times = (0...100).map { Double($0) * 0.5 }
        var rallyA = [Float](repeating: 0.25, count: times.count)
        var rallyB = [Float](repeating: 0.35, count: times.count)
        var deadA = [Float](repeating: 0.4, count: times.count)
        var deadB = [Float](repeating: 0.45, count: times.count)
        for i in times.indices {
            if times[i] >= 2 && times[i] < 14 { rallyA[i] = 0.85; rallyB[i] = 0.78 }
            if times[i] >= 20 && times[i] < 32 { rallyA[i] = 0.72; rallyB[i] = 0.91 }
            if times[i] >= 36 && times[i] < 46 { rallyA[i] = 0.88; rallyB[i] = 0.65 }
        }
        deadA[16] = 0.99 // internal dead-state peak inside [2, 14] at t = 8.0
        deadB[50] = 0.95
        let ranges = [
            Interval(start: 2, end: 14, confidence: 0.9, agreement: ProductionEnsemble.bothModels),
            Interval(start: 20, end: 32, confidence: 0.9, agreement: ProductionEnsemble.bothModels),
            Interval(start: 36, end: 46, confidence: 0.9, agreement: ProductionEnsemble.bothModels)
        ]
        let switchInput = SideSwitchAnalysisInput(
            intervals: ranges,
            allLabelsV2Components: ranges,
            previousProductionComponents: [ranges[0], ranges[2]],
            allLabelsV2State: .init(modelId: "model-1ca43e38eefc", times: times, rallyProbabilities: rallyA, deadStateProbabilities: deadA),
            previousProductionState: .init(modelId: "model-9c92b8e9333f", times: times, rallyProbabilities: rallyB, deadStateProbabilities: deadB)
        )
        let switchPlan = try switchDirect.framePlan(input: switchInput, duration: 50)
        XCTAssertGreaterThanOrEqual(switchPlan.candidates.count, 3)
        let visual = (0..<(switchPlan.candidates.count * 22)).map { Double($0 % 17) * 0.05 }
        let evaluated = try switchDirect.evaluate(input: switchInput, plan: switchPlan, visualFeatures: visual)
        XCTAssertEqual(evaluated.rows, switchPlan.candidates.count)
        for (row, candidate) in switchPlan.candidates.enumerated() {
            let expectedState = try SideSwitchInference.stateFeatures(candidate: candidate, input: switchInput)
            let actualState = Array(evaluated.features[(row * 34 + 22)..<(row * 34 + 32)])
            XCTAssertEqual(actualState, expectedState, "Row \(row) state features")
        }
    }
}
