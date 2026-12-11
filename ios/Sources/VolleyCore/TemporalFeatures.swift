import Foundation

public enum TemporalFeatures {
    private static let visualColumns = 73
    private static let motionIndex = FeatureSchema.frame.firstIndex(of: "player_motion_mean")!
    private static let zonesIndex = FeatureSchema.frame.firstIndex(of: "player_motion_active_zone_fraction")!
    private static let centroidXIndex = FeatureSchema.frame.firstIndex(of: "player_motion_centroid_x")!
    private static let centroidYIndex = FeatureSchema.frame.firstIndex(of: "player_motion_centroid_y")!
    private static let spreadXIndex = FeatureSchema.frame.firstIndex(of: "player_motion_spread_x")!
    private static let spreadYIndex = FeatureSchema.frame.firstIndex(of: "player_motion_spread_y")!

    public static func generate(visual: [Float], rows: Int) throws -> [Float] {
        guard rows >= 0, visual.count == rows * visualColumns else {
            throw AnalysisError.invalid("Visual matrix shape mismatch")
        }
        if rows == 0 { return [] }
        var motion = [Float](repeating: 0, count: rows)
        var zones = [Float](repeating: 0, count: rows)
        var centroidX = [Float](repeating: 0, count: rows)
        var centroidY = [Float](repeating: 0, count: rows)
        var spreadX = [Float](repeating: 0, count: rows)
        var spreadY = [Float](repeating: 0, count: rows)
        visual.withUnsafeBufferPointer { src in
            motion.withUnsafeMutableBufferPointer { mPtr in
                zones.withUnsafeMutableBufferPointer { zPtr in
                    centroidX.withUnsafeMutableBufferPointer { cxPtr in
                        centroidY.withUnsafeMutableBufferPointer { cyPtr in
                            spreadX.withUnsafeMutableBufferPointer { sxPtr in
                                spreadY.withUnsafeMutableBufferPointer { syPtr in
                                    var base = 0
                                    for row in 0..<rows {
                                        mPtr[row] = src[base + motionIndex]
                                        zPtr[row] = src[base + zonesIndex]
                                        cxPtr[row] = src[base + centroidXIndex]
                                        cyPtr[row] = src[base + centroidYIndex]
                                        sxPtr[row] = src[base + spreadXIndex]
                                        syPtr[row] = src[base + spreadYIndex]
                                        base += visualColumns
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let past = FeatureMath.rollingMean(motion, window: 4, future: false)
        let future = FeatureMath.rollingMean(motion, window: 2, future: true)
        let pastZones = FeatureMath.rollingMean(zones, window: 4, future: false)
        let futureZones = FeatureMath.rollingMean(zones, window: 2, future: true)
        let cxFuture = FeatureMath.rollingMean(centroidX, window: 4, future: true)
        let cxPast = FeatureMath.rollingMean(centroidX, window: 4, future: false)
        let cyFuture = FeatureMath.rollingMean(centroidY, window: 4, future: true)
        let cyPast = FeatureMath.rollingMean(centroidY, window: 4, future: false)
        let sxFuture = FeatureMath.rollingMean(spreadX, window: 4, future: true)
        let sxPast = FeatureMath.rollingMean(spreadX, window: 4, future: false)
        let syFuture = FeatureMath.rollingMean(spreadY, window: 4, future: true)
        let syPast = FeatureMath.rollingMean(spreadY, window: 4, future: false)
        var result = [Float](repeating: 0, count: rows * 4)
        result.withUnsafeMutableBufferPointer { outPtr in
            for row in 0..<rows {
                let pastMotion = past[row]
                let futureMotion = future[row]
                let collapse = max(pastMotion - futureMotion, 0)
                let dx = cxFuture[row] - cxPast[row]
                let dy = cyFuture[row] - cyPast[row]
                let dsx = sxFuture[row] - sxPast[row]
                let dsy = syFuture[row] - syPast[row]
                var squares = 0.0
                squares += Double(dx * dx)
                squares += Double(dy * dy)
                squares += Double(dsx * dsx)
                squares += Double(dsy * dsy)
                let offset = row * 4
                outPtr[offset] = max(futureMotion - pastMotion, 0)
                outPtr[offset + 1] = collapse
                outPtr[offset + 2] = collapse * max(pastZones[row] - futureZones[row], 0)
                outPtr[offset + 3] = Float(sqrt(squares)) * min(1, (pastMotion + futureMotion) / 0.015)
            }
        }
        return result
    }
}
