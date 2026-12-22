import Foundation

/// Compare anonymous player appearances across rally gaps on the game's 2 Hz clock.
public enum PlayerSwitch {
    public static let columns = 8
    public static let threshold = 0.35
    public static let modelID = "side-switch-player-appearance-v1/tiny-fp32"
    public static let modelFingerprint = "sha256:c66565fe6f036c6dbc1047d22bcd30e4820fcb15859e09b4ab595637159cd895"
    public static let featureVersion = "SIDE-SWITCH-PLAYER8-V1"
    public static let candidateContract = "player-appearance-gaps-v1"

    public struct Gap: Sendable {
        public let leftIndex: Int
        public let probability: Double
        public let features: [Double]
        public var selected: Bool { probability >= PlayerSwitch.threshold }
    }

    /// Coordinates are in 960 × 540 reference space. No descriptor is saved with the project.
    public struct Person: Sendable {
        public let time: Double, top: Double, bottom: Double, confidence: Double
        public let descriptor: [Float]
        public let left: Double, right: Double

        public init(time: Double, top: Double, bottom: Double, confidence: Double,
                    descriptor: [Float] = [], left: Double = 0, right: Double = 0) {
            self.time = time
            self.top = top
            self.bottom = bottom
            self.confidence = confidence
            self.descriptor = descriptor
            self.left = left
            self.right = right
        }
    }

    private static let regions = [5, 11, 16, 23]
    private static let regionWeight: [Float] = [0.34, 0.26, 0.26, 0.14].map { Float($0).squareRoot() }
    // OpenCV's byte HSV conversion uses 12-bit fixed point reciprocals.
    private static let satScale = (0..<256).map { i in
        i == 0 ? 0 : Int((255.0 * 4096 / Double(i)).rounded(.toNearestOrEven))
    }
    private static let hueScale = (0..<256).map { i in
        i == 0 ? 0 : Int((180.0 * 4096 / Double(6 * i)).rounded(.toNearestOrEven))
    }
    private static let rootCounts = (0...210).map { Float(sqrt(Double($0) / 210)) }

    public static func describe(_ bgr: [UInt8]) throws -> [Float] {
        guard bgr.count == 16 * 32 * 3 else { throw AnalysisError.invalid("Invalid player patch size") }
        var hist = [Float](repeating: 0, count: 128)
        var above = [Int](repeating: 0, count: 10)
        for (region, start) in regions.enumerated() {
            let offset = region * 32
            for row in 0..<7 {
                var p = ((start + row) * 16 + 3) * 3
                var left = 0
                for x in 0..<10 {
                    let b = Int(bgr[p]), g = Int(bgr[p + 1]), r = Int(bgr[p + 2])
                    p += 3
                    let v = max(r, g, b), d = v - min(r, g, b)
                    let s = (d * satScale[v] + 2048) >> 12
                    let color: Int
                    if s < 57 || v < 54 {
                        color = v / 43
                    } else {
                        let raw = v == r ? g - b : v == g ? b - r + 2 * d : r - g + 4 * d
                        let hue = (raw * hueScale[d] + 2048) >> 12
                        color = 6 + (hue + 187) % 180 / 15
                    }
                    let gray = (3735 * b + 19235 * g + 9798 * r + 16384) >> 15
                    let dx = x == 0 ? 0 : abs(gray - left)
                    let dy = row == 0 ? 0 : abs(gray - above[x])
                    above[x] = gray
                    left = gray
                    let weight = Float(min(x + 1, 10 - x))
                    hist[offset + color] += weight
                    hist[offset + 18 + v / 32] += weight
                    hist[offset + 26 + min((dx + dy) / 18, 5)] += weight
                }
            }
            for k in 0..<32 {
                let scale: Float = k < 18 ? 0.78 : k < 26 ? 0.55 : 0.30
                hist[offset + k] = scale * rootCounts[Int(hist[offset + k])] * regionWeight[region]
            }
        }
        return hist
    }

    private static func dot(_ a: [Float], _ b: [Float]) -> Float {
        // Keep the accumulation order fixed to reproduce the CPU classifier.
        var sum: Float = 0
        for i in 0..<128 { sum += a[i] * b[i] }
        return sum
    }

    private static func normalized(_ person: Person) throws -> [Float] {
        let d = person.descriptor
        guard d.count == 128 else { throw AnalysisError.invalid("Missing player descriptor") }
        let norm = max(1e-6, dot(d, d).squareRoot())
        return d.map { $0 / norm }
    }

    private static func percentile(_ sorted: [Double], _ q: Double) -> Double {
        let pos = q * Double(sorted.count - 1), i = Int(pos)
        return sorted[i] + (pos - Double(i)) * (sorted[min(i + 1, sorted.count - 1)] - sorted[i])
    }

    private struct Profile {
        let team: [Double]
        let members: [[Float]]
    }

    private static func profiles(_ people: [Person], _ rallies: [(Double, Double)],
                                 _ cancelled: () -> Bool) throws -> [Profile?] {
        let depth: [Double] = try people.indices.map { i in
            let person = people[i]
            guard person.time.isFinite, i == 0 || people[i - 1].time <= person.time,
                  person.bottom.isFinite, person.top.isFinite, (0...1).contains(person.confidence) else {
                throw AnalysisError.invalid("Player observations must be valid and in timestamp order")
            }
            return Double(Float(person.bottom) - 0.36 * Float(person.top))
        }
        let sorted = depth.sorted()
        let low = percentile(sorted, 0.30), high = percentile(sorted, 0.70)
        let spread = max(38, high - low)
        let weights: [Double] = people.indices.map { i in
            let near = min(1, max(0, 0.5 + (depth[i] - (low + high) / 2) / spread))
            let confidence = Float(people[i].confidence)
            return near * Double(confidence * confidence)
        }
        // A uniform gallery gives every rally the same reference appearances.
        let count = min(256, people.count)
        let step = Double(people.count - 1) / Double(max(1, count - 1))
        let gallery = try (0..<count).map { i in
            try normalized(people[i == count - 1 ? people.count - 1 : Int(Double(i) * step)])
        }
        var first = 0, last = 0
        var profiles = [Profile?]()
        for (index, range) in rallies.enumerated() {
            if cancelled() { throw CancellationError() }
            let (start, end) = range
            guard start.isFinite, end.isFinite, start < end,
                  index == 0 || (rallies[index - 1].0 <= start && rallies[index - 1].1 <= end) else {
                throw AnalysisError.invalid("Expected ordered rally windows")
            }
            // Include three seconds of context on each side of a rally.
            while first < people.count && people[first].time < start - 3 { first += 1 }
            while last < people.count && people[last].time <= end + 3 { last += 1 }
            let total = weights[first..<last].reduce(0, +)
            if total < 0.25 {
                profiles.append(nil)
                continue
            }
            var team = [Double](repeating: 0, count: count)
            var members = [[Float]]()
            for i in first..<last where weights[i] > 0 {
                if cancelled() { throw CancellationError() }
                let person = try normalized(people[i])
                if weights[i] > 0.12 { members.append(person) }
                for j in gallery.indices {
                    let similarity = exp(8 * (dot(person, gallery[j]) - 1))
                    team[j] += weights[i] * Double(similarity)
                }
            }
            var norm2 = 0.0
            for j in team.indices {
                team[j] /= total
                norm2 += team[j] * team[j]
            }
            let norm = max(1e-6, sqrt(norm2))
            for j in team.indices { team[j] /= norm }
            profiles.append(Profile(team: team, members: members))
        }
        return profiles
    }

    private static func best(_ person: [Float], _ group: [Profile]) -> Float {
        var best: Float = 0
        for rally in group.dropFirst() {
            for other in rally.members { best = max(best, dot(person, other)) }
        }
        return best
    }

    private static func support(_ own: [Profile], _ other: [Profile],
                                _ cancelled: () -> Bool) throws -> (margin: Double, wins: Double) {
        var margin = 0.0, wins = 0.0
        for person in own[0].members {
            if cancelled() { throw CancellationError() }
            let difference = best(person, own) - best(person, other)
            margin += Double(difference)
            if difference > 0.02 { wins += 1 }
        }
        let count = Double(own[0].members.count)
        return (margin / count, wins / count)
    }

    private static func meanWithoutEndpoint(_ rows: [Profile]) -> [Double] {
        var mean = [Double](repeating: 0, count: rows[0].team.count)
        for row in rows.dropFirst() {
            for j in mean.indices { mean[j] += row.team[j] }
        }
        for j in mean.indices { mean[j] /= Double(rows.count - 1) }
        return mean
    }

    private static func contrast(_ before: [Profile], _ after: [Profile],
                                 _ cancelled: () -> Bool) throws -> [Double] {
        // Hold out the two neighboring rallies when estimating the change, then test them.
        let a = meanWithoutEndpoint(before), b = meanWithoutEndpoint(after)
        var distance = 0.0, agreement = 0.0, adjacent2 = 0.0
        for j in a.indices {
            let direction = a[j] - b[j]
            let adjacent = before[0].team[j] - after[0].team[j]
            distance += direction * direction
            agreement += direction * adjacent
            adjacent2 += adjacent * adjacent
        }
        var noise = 0.0, endpoint = Double.infinity, weakest = Double.infinity
        for side in 0...1 {
            let rows = side == 0 ? before : after
            let own = side == 0 ? a : b
            let other = side == 0 ? b : a
            var sq = 0.0
            for (i, profile) in rows.enumerated() {
                var projection = 0.0
                for j in profile.team.indices {
                    let diff = profile.team[j] - own[j]
                    sq += diff * diff
                    projection += (profile.team[j] - (a[j] + b[j]) / 2) * (own[j] - other[j])
                }
                if i == 0 { endpoint = min(endpoint, projection) }
                weakest = min(weakest, projection)
            }
            noise += sq / Double(rows.count) / 2
        }
        let scale = distance + noise + 1e-4
        var values = [
            distance / scale, agreement / scale, 2 * endpoint / scale, 2 * weakest / scale,
            agreement / sqrt((distance + 1e-5) * (adjacent2 + 1e-5)), sqrt(distance), 0.0, 0.0,
        ]
        if !before[0].members.isEmpty, !after[0].members.isEmpty,
           before.dropFirst().contains(where: { !$0.members.isEmpty }),
           after.dropFirst().contains(where: { !$0.members.isEmpty }) {
            let x = try support(before, after, cancelled)
            let y = try support(after, before, cancelled)
            values[6] = (x.margin + y.margin) / 2
            values[7] = min(x.wins, y.wins)
        }
        return values
    }

    // Frozen logistic classifier in contrast() order. The six team comparisons are
    // separation, adjacent contrast, weaker endpoint, weakest rally, direction agreement
    // and team distance, followed by player match margin and weaker player support.
    private static let bias = -4.166990219062486
    private static let impute = [
        0.6542751549191079, 0.040876145852492496, -0.3707526284038594, -0.44314767095335617,
        0.1616837739193842, 0.23609982536433616, 0.0019693011417984962, 0.04395604395604396,
    ]
    private static let mean = [
        0.6238129329862603, 0.11166872579966318, -0.3150869032212021, -0.4185324561215343,
        0.1464312276046237, 0.2851889350883032, 0.0072176817547097835, 0.10872152855076925,
    ]
    private static let scale = [
        0.20944482339961595, 0.35797529330110334, 0.49262421018633323, 0.4143613802469383,
        0.4823655764506155, 0.20113510542385052, 0.01746354210712138, 0.18898768883119793,
    ]
    private static let weights = [
        0.22033433972342292, 0.19608316497159115, 0.26553067251651286, 0.32332683212161695,
        0.19094182148510452, 0.28818229524670563, 0.6855636365909694, 0.7079833330388434,
    ]

    /// At least two observed rallies must support each side of an eligible gap.
    public static func score(people: [Person], ranges: [(Double, Double)],
                             cancelled: () -> Bool = { false }) throws -> [Gap] {
        if cancelled() { throw CancellationError() }
        guard !people.isEmpty, ranges.count >= 4 else { return [] }
        let teams = try profiles(people, ranges, cancelled)
        var result = [Gap]()
        for i in 2..<(ranges.count - 1) {
            if cancelled() { throw CancellationError() }
            guard ranges[i - 1].1 < ranges[i].0, teams[i - 1] != nil, teams[i] != nil else { continue }
            let before = teams[max(0, i - 4)..<i].reversed().compactMap { $0 }
            let after = teams[i..<min(teams.count, i + 4)].compactMap { $0 }
            guard before.count >= 2, after.count >= 2 else { continue }
            var values = try contrast(before, after, cancelled)
            var logit = bias
            for j in values.indices {
                if !values[j].isFinite { values[j] = impute[j] }
                logit += ((values[j] - mean[j]) / scale[j]) * weights[j]
            }
            let probability = 1 / (1 + exp(-min(30, max(-30, logit))))
            result.append(Gap(leftIndex: i - 1, probability: probability, features: values))
        }
        return result
    }
}
