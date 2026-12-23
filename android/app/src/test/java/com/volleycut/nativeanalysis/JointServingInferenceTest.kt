package com.volleycut.nativeanalysis

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.FutureTask

class JointServingInferenceTest {
    @Test
    fun gapFramesStillWaitForAllReadersBeforeReusingAnInputSlot() {
        val pending = ServingBallVideo.PendingTriplets()
        val reads = mutableListOf<Int>()
        for (i in 18..27) {
            pending.add(i, object : FutureTask<Unit>({ Unit }) {
                override fun get() { reads.add(i) }
            })
        }
        pending.beforeWrite(28)
        assertEquals(listOf(18), reads)
        // No inference jobs were posted during the gap.
        pending.beforeWrite(29)
        pending.beforeWrite(30)
        assertEquals(listOf(18, 19, 20), reads)
        pending.finish()
        assertEquals((18..27).toList(), reads)
    }

    @Test
    fun selectedFramesStayInsideTrimEvenWhenAnOutsideFrameIsCloser() {
        val pts = longArrayOf(9_995_000L, 10_020_000L, 10_070_000L, 10_105_000L)
        assertArrayEquals(
            longArrayOf(10_020_000L, 10_070_000L),
            ServingBallVideo.selectFrames(pts, intArrayOf(100, 101), AnalysisTypes.AnalysisWindow(10.0, 10.105)),
        )
    }

    @Test
    fun onlyUnrotatedFullCourtUsesJointModel() {
        val full = AnalysisTypes.Roi.fullFrame()
        fun media(w: Int, h: Int, rotation: Int = 0) =
            AnalysisTypes.MediaInfo(30.0, w, h, rotation, "video/avc", "audio/mp4a-latm")
        assertTrue(JointServingInference.supports(media(3840, 2160), full))
        assertFalse(JointServingInference.supports(media(960, 540, 180), full))
        assertFalse(JointServingInference.supports(media(960, 720), full))
        assertFalse(JointServingInference.supports(media(160, 90), full))
        assertFalse(JointServingInference.supports(media(960, 540), AnalysisTypes.Roi(.1, .1, .8, .8, "Crop")))
    }

    @Test
    fun ticksIncludeTripletContextOnlyOnceAndRespectTrim() {
        assertArrayEquals(
            (14..41).toList().toIntArray(),
            ServingBallVideo.ticks(doubleArrayOf(2.0), AnalysisTypes.AnalysisWindow.full(30.0)),
        )
        assertArrayEquals(
            (16..34).toList().toIntArray(),
            ServingBallVideo.ticks(doubleArrayOf(2.0, 2.2), AnalysisTypes.AnalysisWindow(1.51, 3.5)),
        )
    }

    @Test
    fun originalServeGateAndReviewReasonsSurviveTheNewDecision() {
        val plan = ServingSideInference.framePlan(
            listOf(1.0, 4.0, 7.0).map { AnalysisTypes.Interval(it, it + 2, .95f, "neural") },
            10.0, listOf("a", "b", "c"),
        )
        fun head(id: String) = AnalysisTypes.ProductionServeOutput(
            id, doubleArrayOf(1.0, 4.0, 7.0), floatArrayOf(.1f, .99f, .99f), emptyList(),
        )
        val heads = AnalysisTypes.ProductionServeOutputs(
            head(FeatureSchema.ALL_LABELS_V2_MODEL_ID), head(FeatureSchema.PREVIOUS_PRODUCTION_MODEL_ID),
        )
        val output = JointServingInference.verdicts(
            plan, heads, JointServingModel.Prediction(
                DoubleArray(3 * JointServingModel.RAW_COLUMNS), doubleArrayOf(.99, .49, .04),
                booleanArrayOf(true, false, true),
            ),
        )
        assertTrue(output.hasValidContract())
        assertEquals(JOINT_SERVING_MODEL_ID, output.modelId)
        assertEquals(listOf("a", "b", "c"), output.candidates.map { it.id })
        assertEquals(listOf(ServingSideReviewReason.NEURAL_RALLY_RECOVERY), output.candidates[0].reviewReasons)
        assertEquals(listOf(ServingSideReviewReason.SIDE_SCORE), output.candidates[1].reviewReasons)
        assertEquals(ServingSide.FAR, output.candidates[1].side)
        assertEquals(ServingSideVerdict.FAR, output.candidates[2].verdict)
    }
}
