import Foundation

/// Decode the five stride-four planes from the 224 × 96 detector crop.
public enum PlayerDetector {
    private static let width = 224
    private static let height = 96
    private static let scale = 960.0 / Double(width)
    private static let grid = width * height / 16
    private static let cutoff = Float(log(0.38 / (1.0 - 0.38)))

    private struct Box {
        let left: Double, top: Double, right: Double, bottom: Double, confidence: Double

        func overlaps(_ other: Box) -> Bool {
            let dx = min(right, other.right) - max(left, other.left)
            let dy = min(bottom, other.bottom) - max(top, other.top)
            if dx <= 0 || dy <= 0 { return false }
            let intersection = dx * dy
            let areas = (right - left) * (bottom - top) + (other.right - other.left) * (other.bottom - other.top)
            return intersection > 0.4 * (areas - intersection)
        }
    }

    /// For switch analysis the callback receives integer crop bounds [left, right) × [top, bottom)
    /// and returns a 16 × 32 BGR patch after linear and area resizing. Serving only needs boxes.
    public static func decode(
        time: Double, output: [Float], patch: ((Int, Int, Int, Int) throws -> [UInt8])? = nil
    ) throws -> [PlayerSwitch.Person] {
        guard time.isFinite, output.count == 5 * grid else {
            throw AnalysisError.invalid("Unexpected player detector output")
        }
        var proposals = [Box]()
        for i in 0..<grid where output[i].isFinite && output[i] > cutoff {
            let cx = (Double(i % 56) + 0.5 + Double(output[grid + i])) * 4
            let cy = (Double(i / 56) + 0.5 + Double(output[2 * grid + i])) * 4
            let dx = Double(output[3 * grid + i]) * 6
            let dy = Double(output[4 * grid + i]) * 15
            guard cx.isFinite, cy.isFinite, dx.isFinite, dy.isFinite else { continue }
            let l = max(0, cx - dx), r = min(Double(width), cx + dx)
            let t = max(0, cy - dy), b = min(Double(height), cy + dy)
            guard (r - l) * scale > 10, (b - t) * scale > 45,
                  abs((l + r) * 0.5 * scale - 480) < 415 else { continue }
            let probability = 1 / (1 + exp(-Double(output[i])))
            proposals.append(Box(left: l, top: t, right: r, bottom: b, confidence: sqrt(probability)))
        }
        proposals.sort { $0.confidence > $1.confidence }
        var accepted = [Box]()
        for box in proposals {
            if !accepted.contains(where: { $0.overlaps(box) }) { accepted.append(box) }
            if accepted.count == 20 { break }
        }
        return try accepted.map { box in
            var descriptor = [Float]()
            if let patch {
                let pixels = try patch(Int(box.left), Int(box.top), Int(box.right), Int(box.bottom))
                descriptor = try PlayerSwitch.describe(pixels)
            }
            return PlayerSwitch.Person(time: time, top: (box.top + 30) * scale, bottom: (box.bottom + 30) * scale,
                                       confidence: box.confidence, descriptor: descriptor,
                                       left: box.left * scale, right: box.right * scale)
        }
    }
}
