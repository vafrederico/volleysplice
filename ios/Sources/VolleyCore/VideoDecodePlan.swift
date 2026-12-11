import Foundation

/// Pure, deterministic video decode planning for main analysis (4 Hz visual + 2 Hz neural)
/// and specialist segments (serving-side + side-switch).
public enum VideoDecodePlan {
    public static let defaultMaxChunks = 3
    public static let defaultMinParallelTotalPackets = 240
    public static let defaultMinChunkPackets = 100
    public static let defaultMinParallelTargets = 8

    public enum PacketAction: Equatable, Sendable {
        case decodeAndOutput
        case decodeOnlyReference
        case skipDisposableNonReference
    }

    /// Pure decision rule for feeding an encoded MP4 sample into `VTDecompressionSession`.
    /// Never skips a materialized frame, a sync frame, or any frame not proven disposable.
    public static func classifyPacketAction(
        isMaterialized: Bool,
        isSync: Bool,
        isDisposableNonReference: Bool
    ) -> PacketAction {
        if isMaterialized { return .decodeAndOutput }
        if !isSync && isDisposableNonReference { return .skipDisposableNonReference }
        return .decodeOnlyReference
    }

    public struct Chunk: Equatable, Sendable {
        public let chunkIndex: Int
        public let startSampleIndex: Int
        public let endSampleIndexExclusive: Int
        public let targetRange: Range<Int>
        public let materializedSampleIndices: Set<Int>

        public init(
            chunkIndex: Int,
            startSampleIndex: Int,
            endSampleIndexExclusive: Int,
            targetRange: Range<Int>,
            materializedSampleIndices: Set<Int>
        ) {
            self.chunkIndex = chunkIndex
            self.startSampleIndex = startSampleIndex
            self.endSampleIndexExclusive = endSampleIndexExclusive
            self.targetRange = targetRange
            self.materializedSampleIndices = materializedSampleIndices
        }
    }

    public struct MainVideoPlan: Equatable, Sendable {
        public let targets: [Double]
        public let targetSampleIndices: [Int]
        public let targetPresentationTimes: [Double]
        public let materializedSampleIndices: Set<Int>
        public let startSampleIndex: Int
        public let endSampleIndexExclusive: Int
        public let chunks: [Chunk]

        public init(
            targets: [Double],
            targetSampleIndices: [Int],
            targetPresentationTimes: [Double],
            materializedSampleIndices: Set<Int>,
            startSampleIndex: Int,
            endSampleIndexExclusive: Int,
            chunks: [Chunk]
        ) {
            self.targets = targets
            self.targetSampleIndices = targetSampleIndices
            self.targetPresentationTimes = targetPresentationTimes
            self.materializedSampleIndices = materializedSampleIndices
            self.startSampleIndex = startSampleIndex
            self.endSampleIndexExclusive = endSampleIndexExclusive
            self.chunks = chunks
        }
    }

    public struct SpecialistSegmentPlan: Equatable, Sendable {
        public let segmentIndex: Int
        public let targets: [Double]
        public let targetRange: Range<Int>
        public let targetSampleIndices: [Int]
        public let targetPresentationTimes: [Double]
        public let seekSyncIndex: Int
        public let endSampleIndexExclusive: Int
        public let materializedSampleIndices: Set<Int>

        public init(
            segmentIndex: Int,
            targets: [Double],
            targetRange: Range<Int>,
            targetSampleIndices: [Int],
            targetPresentationTimes: [Double],
            seekSyncIndex: Int,
            endSampleIndexExclusive: Int,
            materializedSampleIndices: Set<Int>
        ) {
            self.segmentIndex = segmentIndex
            self.targets = targets
            self.targetRange = targetRange
            self.targetSampleIndices = targetSampleIndices
            self.targetPresentationTimes = targetPresentationTimes
            self.seekSyncIndex = seekSyncIndex
            self.endSampleIndexExclusive = endSampleIndexExclusive
            self.materializedSampleIndices = materializedSampleIndices
        }
    }

    /// Plans exact target-to-sample mapping, tight partial-window decode bounds, and optional
    /// parallel closed-GOP chunks matching `MediaDecoder.frames` and `VideoFrameSelection`.
    public static func planMainVideo(
        ptsSeconds: [Double],
        syncIndices: [Int],
        cleanCutIndices: [Int],
        targets: [Double],
        end: Double,
        maxChunks: Int = defaultMaxChunks,
        minParallelTotalPackets: Int = defaultMinParallelTotalPackets,
        minChunkPackets: Int = defaultMinChunkPackets,
        minParallelTargets: Int = defaultMinParallelTargets,
        isIdr: (Int) -> Bool
    ) throws -> MainVideoPlan {
        guard end.isFinite,
              ptsSeconds.allSatisfy(\.isFinite),
              targets.allSatisfy(\.isFinite),
              zip(targets, targets.dropFirst()).allSatisfy({ $0.0 <= $0.1 }) else {
            throw AnalysisError.invalid("Video timestamps must be finite and sorted")
        }
        if targets.isEmpty {
            return MainVideoPlan(
                targets: [],
                targetSampleIndices: [],
                targetPresentationTimes: [],
                materializedSampleIndices: [],
                startSampleIndex: 0,
                endSampleIndexExclusive: 0,
                chunks: []
            )
        }

        // Build presentation-ordered unique frames with `pts < end`; first image wins duplicate PTS.
        var ordered: [(sampleIndex: Int, pts: Double)] = []
        ordered.reserveCapacity(ptsSeconds.count)
        for i in 0..<ptsSeconds.count {
            let pts = ptsSeconds[i]
            if pts < end {
                ordered.append((sampleIndex: i, pts: pts))
            }
        }
        guard !ordered.isEmpty else {
            throw AnalysisError.invalid("No video samples in game window")
        }
        ordered.sort { lhs, rhs in
            if lhs.pts != rhs.pts { return lhs.pts < rhs.pts }
            return lhs.sampleIndex < rhs.sampleIndex
        }

        var uniqueFrames: [(sampleIndex: Int, pts: Double)] = []
        uniqueFrames.reserveCapacity(ordered.count)
        for frame in ordered {
            if let last = uniqueFrames.last, last.pts == frame.pts {
                continue // First image wins duplicate PTS (matches MediaDecoder.frames).
            }
            uniqueFrames.append(frame)
        }

        // Exact MediaDecoder.frames target selection loop using VideoFrameSelection.prefersEarlier.
        var targetSampleIndices = [Int](repeating: 0, count: targets.count)
        var targetPresentationTimes = [Double](repeating: 0, count: targets.count)
        var row = 0
        var previous: (sampleIndex: Int, pts: Double)?
        for frame in uniqueFrames {
            while row < targets.count && targets[row] <= frame.pts {
                let chosen: (sampleIndex: Int, pts: Double)
                if let previous, VideoFrameSelection.prefersEarlier(
                    target: targets[row],
                    earlier: previous.pts,
                    later: frame.pts
                ) {
                    chosen = previous
                } else {
                    chosen = frame
                }
                targetSampleIndices[row] = chosen.sampleIndex
                targetPresentationTimes[row] = chosen.pts
                row += 1
            }
            previous = frame
            if row == targets.count { break }
        }
        if let previous {
            while row < targets.count {
                targetSampleIndices[row] = previous.sampleIndex
                targetPresentationTimes[row] = previous.pts
                row += 1
            }
        }
        guard row == targets.count else {
            throw AnalysisError.invalid("No video samples in game window")
        }

        let materialized = Set(targetSampleIndices)
        guard let minMatIdx = materialized.min(),
              let maxMatIdx = materialized.max() else {
            throw AnalysisError.invalid("No video samples in game window")
        }
        let endSampleIndexExclusive = maxMatIdx + 1
        let minMaterializedPts = targetPresentationTimes[0]

        var idrCache: [Int: Bool] = [:]
        func cachedIdr(_ index: Int) -> Bool {
            if let cached = idrCache[index] { return cached }
            let result = isIdr(index)
            idrCache[index] = result
            return result
        }

        // Advance startSampleIndex only onto a verified closed-GOP IDR cut covering the first
        // materialized sample (including any prior bracketing sample already selected above).
        var startSampleIndex = 0
        let sortedCleanCuts = normalizedSortedIndices(cleanCutIndices, limit: ptsSeconds.count)
        if !sortedCleanCuts.isEmpty && minMaterializedPts > uniqueFrames[0].pts {
            for cut in sortedCleanCuts.reversed() {
                if cut <= 0 || cut > minMatIdx || cut >= endSampleIndexExclusive { continue }
                if ptsSeconds[cut] <= minMaterializedPts && cachedIdr(cut) {
                    startSampleIndex = cut
                    break
                }
            }
        } else if sortedCleanCuts.isEmpty && !syncIndices.isEmpty {
            // Even without clean closed-GOP cuts, keep startSampleIndex = 0 (fail closed for open-GOP).
            startSampleIndex = 0
        }

        let chunks = splitIntoClosedGopChunks(
            startSampleIndex: startSampleIndex,
            endSampleIndexExclusive: endSampleIndexExclusive,
            ptsSeconds: ptsSeconds,
            sortedCleanCuts: sortedCleanCuts,
            targetSampleIndices: targetSampleIndices,
            targetPresentationTimes: targetPresentationTimes,
            allMaterialized: materialized,
            maxChunks: maxChunks,
            minParallelTotalPackets: minParallelTotalPackets,
            minChunkPackets: minChunkPackets,
            minParallelTargets: minParallelTargets,
            cachedIdr: cachedIdr
        )

        return MainVideoPlan(
            targets: targets,
            targetSampleIndices: targetSampleIndices,
            targetPresentationTimes: targetPresentationTimes,
            materializedSampleIndices: materialized,
            startSampleIndex: startSampleIndex,
            endSampleIndexExclusive: endSampleIndexExclusive,
            chunks: chunks
        )
    }

    /// Groups specialist requests by `maxGapSeconds` and plans exact seek/end bounds and
    /// materialized sample indices per segment matching `SpecialistFrameSelection` and
    /// `SpecialistFrameReader`.
    ///
    /// Returns `nil` (fail-closed) if any segment cannot be completely satisfied by `ptsSeconds`.
    public static func planSpecialistSegments(
        ptsSeconds: [Double],
        syncIndices: [Int],
        targets: [Double],
        duration: Double,
        maxGapSeconds: Double = 5.0,
        isIdr: ((Int) -> Bool)? = nil
    ) throws -> [SpecialistSegmentPlan]? {
        guard maxGapSeconds.isFinite, maxGapSeconds > 0 else {
            throw SpecialistFrameSelection.Failure.invalidTargets
        }
        // Validate targets strictly through the shared SpecialistFrameSelection contract.
        _ = try SpecialistFrameSelection(targets: targets, duration: duration)
        if targets.isEmpty { return [] }
        guard !ptsSeconds.isEmpty, ptsSeconds.allSatisfy(\.isFinite) else { return nil }

        // Group targets using the exact SpecialistFrameDecoder gap rule (<= maxGapSeconds).
        var groupRanges: [Range<Int>] = []
        var groupStart = 0
        for i in 1..<targets.count {
            if targets[i] - targets[i - 1] > maxGapSeconds {
                groupRanges.append(groupStart..<i)
                groupStart = i
            }
        }
        groupRanges.append(groupStart..<targets.count)

        // Presentation-ordered samples within [0, duration); preserve decode order on equal PTS.
        var ordered: [(sampleIndex: Int, pts: Double)] = []
        ordered.reserveCapacity(ptsSeconds.count)
        for i in 0..<ptsSeconds.count {
            let pts = ptsSeconds[i]
            if pts < duration {
                ordered.append((sampleIndex: i, pts: pts))
            }
        }
        guard !ordered.isEmpty else { return nil }
        ordered.sort { lhs, rhs in
            if lhs.pts != rhs.pts { return lhs.pts < rhs.pts }
            return lhs.sampleIndex < rhs.sampleIndex
        }

        let sortedSyncs = normalizedSortedIndices(syncIndices, limit: ptsSeconds.count)
        var plans: [SpecialistSegmentPlan] = []
        plans.reserveCapacity(groupRanges.count)

        for (segIdx, range) in groupRanges.enumerated() {
            let groupTargets = Array(targets[range])
            var selection = try SpecialistFrameSelection(targets: groupTargets, duration: duration)
            let readStart = selection.readStart

            // Binary search first presentation-ordered frame with pts >= readStart.
            var lo = 0
            var hi = ordered.count
            while lo < hi {
                let mid = (lo + hi) >> 1
                if ordered[mid].pts < readStart {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }

            var segSampleIndices = [Int](repeating: -1, count: groupTargets.count)
            var segPts = [Double](repeating: .nan, count: groupTargets.count)
            var terminal: (sampleIndex: Int, pts: Double)?

            for pos in lo..<ordered.count {
                if selection.isComplete { break }
                let frame = ordered[pos]
                if frame.pts >= duration - 1 {
                    terminal = frame
                }
                if let matched = selection.accept(presentationTime: frame.pts) {
                    for r in matched {
                        segSampleIndices[r] = frame.sampleIndex
                        segPts[r] = frame.pts
                    }
                }
            }

            if !selection.isComplete,
               let terminal,
               let matched = selection.finish(completed: true) {
                for r in matched {
                    segSampleIndices[r] = terminal.sampleIndex
                    segPts[r] = terminal.pts
                }
            }

            guard selection.isComplete else {
                return nil
            }

            let materialized = Set(segSampleIndices)
            guard let minMatIdx = materialized.min(),
                  let maxMatIdx = materialized.max(),
                  let minMatPts = segPts.min() else {
                return nil
            }

            // Pick latest sync sample at or before minMatIdx whose PTS <= minMatPts.
            // Requiring pts[sync] <= minMatPts automatically steps back before any open-GOP
            // CRA whose leading frames have PTS < pts[CRA]; when `isIdr` is supplied, also
            // require a verified closed-GOP IDR (or sample 0) so VideoToolbox never encounters
            // an unreferenced RASL frame after seeking.
            var seekSyncIndex = 0
            for sync in sortedSyncs.reversed() {
                if sync > minMatIdx { continue }
                if ptsSeconds[sync] > minMatPts { continue }
                if let isIdr, sync > 0, !isIdr(sync) { continue }
                seekSyncIndex = sync
                break
            }

            plans.append(SpecialistSegmentPlan(
                segmentIndex: segIdx,
                targets: groupTargets,
                targetRange: range,
                targetSampleIndices: segSampleIndices,
                targetPresentationTimes: segPts,
                seekSyncIndex: seekSyncIndex,
                endSampleIndexExclusive: maxMatIdx + 1,
                materializedSampleIndices: materialized
            ))
        }

        return plans
    }

    // MARK: - Helpers

    private static func splitIntoClosedGopChunks(
        startSampleIndex: Int,
        endSampleIndexExclusive: Int,
        ptsSeconds: [Double],
        sortedCleanCuts: [Int],
        targetSampleIndices: [Int],
        targetPresentationTimes: [Double],
        allMaterialized: Set<Int>,
        maxChunks: Int,
        minParallelTotalPackets: Int,
        minChunkPackets: Int,
        minParallelTargets: Int,
        cachedIdr: (Int) -> Bool
    ) -> [Chunk] {
        let single = [Chunk(
            chunkIndex: 0,
            startSampleIndex: startSampleIndex,
            endSampleIndexExclusive: endSampleIndexExclusive,
            targetRange: 0..<targetSampleIndices.count,
            materializedSampleIndices: allMaterialized
        )]
        let cappedMax = min(max(1, maxChunks), 4)
        let totalPackets = endSampleIndexExclusive - startSampleIndex
        let effectiveMinChunk = max(1, minChunkPackets)
        guard cappedMax >= 2,
              !sortedCleanCuts.isEmpty,
              totalPackets >= max(minParallelTotalPackets, 2 * effectiveMinChunk),
              targetSampleIndices.count >= minParallelTargets else {
            return single
        }

        let candidates = sortedCleanCuts.filter {
            $0 >= startSampleIndex + effectiveMinChunk
                && $0 <= endSampleIndexExclusive - effectiveMinChunk
        }
        guard !candidates.isEmpty else { return single }

        for k in stride(from: cappedMax, through: 2, by: -1) {
            var chosenCuts = [Int](repeating: 0, count: k - 1)
            var prevCut = startSampleIndex
            var cutsFound = true

            for m in 1..<k {
                let targetPkt = startSampleIndex + (totalPackets * m) / k
                let minAllowed = prevCut + effectiveMinChunk
                let maxAllowed = endSampleIndexExclusive - (k - m) * effectiveMinChunk
                let valid = candidates
                    .filter { $0 >= minAllowed && $0 <= maxAllowed }
                    .sorted { lhs, rhs in
                        let dl = abs(lhs - targetPkt)
                        let dr = abs(rhs - targetPkt)
                        return dl != dr ? dl < dr : lhs < rhs
                    }
                var picked: Int?
                for c in valid where cachedIdr(c) {
                    picked = c
                    break
                }
                guard let chosen = picked else {
                    cutsFound = false
                    break
                }
                chosenCuts[m - 1] = chosen
                prevCut = chosen
            }
            if !cutsFound { continue }

            var cutPts = [Double](repeating: 0, count: k - 1)
            var strictlyIncreasingPts = true
            for m in 0..<(k - 1) {
                cutPts[m] = ptsSeconds[chosenCuts[m]]
                if m > 0 && cutPts[m] <= cutPts[m - 1] {
                    strictlyIncreasingPts = false
                    break
                }
            }
            if !strictlyIncreasingPts { continue }

            var chunks: [Chunk] = []
            chunks.reserveCapacity(k)
            var rowCursor = 0
            var validPartition = true

            for c in 0..<k {
                let pktStart = c == 0 ? startSampleIndex : chosenCuts[c - 1]
                let rawPktEnd = c == k - 1 ? endSampleIndexExclusive : chosenCuts[c]
                let rowStart = rowCursor
                var rowEnd = rowCursor
                if c == k - 1 {
                    rowEnd = targetSampleIndices.count
                } else {
                    while rowEnd < targetSampleIndices.count && targetPresentationTimes[rowEnd] < cutPts[c] {
                        rowEnd += 1
                    }
                }
                guard rowEnd > rowStart else {
                    validPartition = false
                    break
                }
                let chunkMaterialized = Set(targetSampleIndices[rowStart..<rowEnd])
                guard let chunkMinIdx = chunkMaterialized.min(),
                      let chunkMaxIdx = chunkMaterialized.max(),
                      chunkMinIdx >= pktStart,
                      chunkMaxIdx < rawPktEnd else {
                    validPartition = false
                    break
                }
                let trimmedPktEnd = min(rawPktEnd, max(pktStart + 1, chunkMaxIdx + 1))
                chunks.append(Chunk(
                    chunkIndex: c,
                    startSampleIndex: pktStart,
                    endSampleIndexExclusive: trimmedPktEnd,
                    targetRange: rowStart..<rowEnd,
                    materializedSampleIndices: chunkMaterialized
                ))
                rowCursor = rowEnd
            }

            if validPartition && rowCursor == targetSampleIndices.count {
                return chunks
            }
        }

        return single
    }

    private static func normalizedSortedIndices(_ indices: [Int], limit: Int) -> [Int] {
        guard limit > 0, !indices.isEmpty else { return [] }
        if indices.allSatisfy({ $0 >= 0 && $0 < limit })
            && zip(indices, indices.dropFirst()).allSatisfy({ $0.0 < $0.1 }) {
            return indices
        }
        var unique: [Int] = []
        unique.reserveCapacity(indices.count)
        for idx in indices.sorted() where idx >= 0 && idx < limit && unique.last != idx {
            unique.append(idx)
        }
        return unique
    }
}
