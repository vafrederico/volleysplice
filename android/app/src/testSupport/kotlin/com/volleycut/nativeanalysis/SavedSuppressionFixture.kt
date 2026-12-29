package com.volleycut.nativeanalysis

/** Historical archive with one saved suggestion from the all-labels component. */
internal fun savedSuppression(probabilities: FloatArray, event: AnalysisTypes.Interval, sourceId: String) =
    AnalysisTypes.SuppressionAnalysis(
        FeatureSchema.SUPPRESSION_MODEL_ID, FeatureSchema.SUPPRESSION_ARTIFACT_SHA256,
        FeatureSchema.SUPPRESSION_WEIGHTS_SHA256, FeatureSchema.SUPPRESSION_DECODER_VERSION,
        probabilities, listOf(event), listOf(AnalysisTypes.SuppressionSuggestion(
            "S-saved", "S-saved-1", secondsToMs(event.start()), secondsToMs(event.end()),
            event.confidence(), listOf(sourceId), listOf("conservative", "balanced", "aggressive"),
        )),
    )
