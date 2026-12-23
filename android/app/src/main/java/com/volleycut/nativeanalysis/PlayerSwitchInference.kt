package com.volleycut.nativeanalysis

internal const val PLAYER_SWITCH_MODEL_ID = "side-switch-player-appearance-v1/tiny-fp32"
// SHA-256 of the detector graph followed by the frozen classifier parameters.
internal const val PLAYER_SWITCH_MODEL_FINGERPRINT =
    "sha256:c66565fe6f036c6dbc1047d22bcd30e4820fcb15859e09b4ab595637159cd895"
internal const val PLAYER_SWITCH_FEATURE_VERSION = "SIDE-SWITCH-PLAYER8-V1"
internal const val PLAYER_SWITCH_CANDIDATE_CONTRACT = "player-appearance-gaps-v1"

internal object PlayerSwitchInference {
    fun supports(media: AnalysisTypes.MediaInfo, roi: AnalysisTypes.Roi): Boolean =
        roi.x() == 0.0 && roi.y() == 0.0 && roi.width() == 1.0 && roi.height() == 1.0 &&
            PlayerPixels.supports(media.width(), media.height(), media.rotation())

    // A null result means there was insufficient evidence. Zero selected candidates
    // with nonempty evidence is a genuine "no switch" result and must be preserved.
    fun evaluate(
        people: List<PlayerSwitch.Person>,
        input: SideSwitchAnalysisInput,
        cancelled: () -> Boolean,
    ): SideSwitchOutput? {
        val ids = input.rangeIds
        require(ids == null || (ids.size == input.intervals.size &&
            ids.all(String::isNotBlank) && ids.distinct().size == ids.size))
        val order = input.intervals.indices.sortedBy { input.intervals[it].start() }
        val ranges = order.map { input.intervals[it].let { r -> r.start() to r.end() } }
        require(ranges.all { (start, end) -> start.isFinite() && end.isFinite() && start < end })
        require(ranges.zipWithNext().all { (a, b) -> a.second <= b.first })
        val gaps = PlayerSwitch.score(people, ranges, cancelled)
        if (gaps.isEmpty()) return null
        val features = DoubleArray(gaps.size * PlayerSwitch.COLUMNS)
        fun id(i: Int) = ids?.get(order[i]) ?: "R${(i + 1).toString().padStart(3, '0')}"
        val switches = gaps.mapIndexedNotNull { row, gap ->
            gap.features.copyInto(features, row * PlayerSwitch.COLUMNS)
            if (!gap.selected) return@mapIndexedNotNull null
            val i = gap.leftIndex
            val left = id(i)
            val right = id(i + 1)
            SideSwitchPrediction(
                id = "switch:boundary:$left:$right",
                timestamp = (ranges[i].second + ranges[i + 1].first) / 2,
                probability = gap.probability,
                kind = SideSwitchCandidateKind.ADJACENT_RALLY_BOUNDARY,
                sourceRangeIds = listOf(left, right),
            )
        }
        return SideSwitchOutput(
            modelId = PLAYER_SWITCH_MODEL_ID,
            modelFingerprint = PLAYER_SWITCH_MODEL_FINGERPRINT,
            featureVersion = PLAYER_SWITCH_FEATURE_VERSION,
            candidateContract = PLAYER_SWITCH_CANDIDATE_CONTRACT,
            rows = gaps.size,
            columns = PlayerSwitch.COLUMNS,
            features = features,
            candidates = switches,
        )
    }
}
