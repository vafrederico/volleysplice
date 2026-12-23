import Foundation

/// Preserve independent serve gates and the original editor IDs for both specialists.
public enum JointScoreInference {
    public static func serving(
        candidates: [ServingSideInference.CandidateInterval], prediction: JointServingModel.Prediction,
        allLabelsV2: ProductionServeOutput, previousProduction: ProductionServeOutput
    ) throws -> ServingSideOutput {
        guard prediction.near.count == candidates.count, prediction.accepted.count == candidates.count,
              prediction.rawFeatures.count == candidates.count * JointServingModel.rawColumns,
              prediction.rawFeatures.allSatisfy(\.isFinite) else {
            throw AnalysisError.invalid("Joint serving predictions do not match the intervals")
        }
        let gated = try ServingSideInference.gated(candidates: candidates, allLabelsV2: allLabelsV2,
                                                  previousProduction: previousProduction) { prediction.near[$0] }
        let verdicts = gated.enumerated().map { i, candidate in
            let p = prediction.near[i]
            let decision = NeuralServingContract.Decision(nearProbability: p, side: p >= 0.5 ? .near : .far,
                                                          accepted: prediction.accepted[i])
            return NeuralServingContract.apply(decision, to: candidate)
        }
        var output = ServingSideOutput(candidates: verdicts, rawFeatures: prediction.rawFeatures)
        output.modelId = JointServingModel.modelID
        output.modelFingerprint = JointServingModel.modelFingerprint
        output.featureVersion = JointServingModel.featureVersion
        output.columns = JointServingModel.rawColumns
        return output
    }

    /// Insufficient evidence returns nil. A scored game without switches keeps all its gap rows.
    public static func switches(
        people: [PlayerSwitch.Person], ranges: [Interval], ids: [String]? = nil,
        cancelled: () -> Bool = { false }
    ) throws -> SideSwitchOutput? {
        if let ids {
            guard ids.count == ranges.count, ids.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }),
                  Set(ids).count == ids.count else { throw AnalysisError.invalid("Invalid switch rally IDs") }
        }
        let order = ranges.indices.sorted { ranges[$0].start < ranges[$1].start }
        let intervals = order.map { (ranges[$0].start, ranges[$0].end) }
        guard intervals.allSatisfy({ $0.0.isFinite && $0.1.isFinite && $0.0 < $0.1 }),
              zip(intervals, intervals.dropFirst()).allSatisfy({ $0.1 <= $1.0 }) else {
            throw AnalysisError.invalid("Invalid switch rally intervals")
        }
        let gaps = try PlayerSwitch.score(people: people, ranges: intervals, cancelled: cancelled)
        guard !gaps.isEmpty else { return nil }
        func id(_ i: Int) -> String { ids?[order[i]] ?? String(format: "R%03d", i + 1) }
        var predictions = [SideSwitchPrediction]()
        var features = [Double]()
        features.reserveCapacity(gaps.count * PlayerSwitch.columns)
        for gap in gaps {
            features.append(contentsOf: gap.features)
            if !gap.selected { continue }
            let i = gap.leftIndex
            let left = id(i), right = id(i + 1)
            predictions.append(SideSwitchPrediction(
                id: "switch:boundary:\(left):\(right)", timestamp: (intervals[i].1 + intervals[i + 1].0) / 2,
                probability: gap.probability, kind: .adjacentRallyBoundary, sourceRangeIds: [left, right]
            ))
        }
        var output = SideSwitchOutput(candidates: predictions, features: features)
        output.modelId = PlayerSwitch.modelID
        output.modelFingerprint = PlayerSwitch.modelFingerprint
        output.featureVersion = PlayerSwitch.featureVersion
        output.candidateContract = PlayerSwitch.candidateContract
        output.rows = gaps.count
        output.columns = PlayerSwitch.columns
        return output
    }
}
