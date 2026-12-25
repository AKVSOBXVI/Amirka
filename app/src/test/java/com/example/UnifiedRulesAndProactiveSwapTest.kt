package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.ActiveBlurLayer
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialAppearanceAnalyzer
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialStructureCues
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.ai.PredictiveLayerABCoordinator
import com.aistudio.ghaddalbasar.khfpzm.ai.SensitiveContentDetector
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.ai.LiteRtGenderClassifier
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.shared.BufferedBlurRegion
import com.example.shared.FaceLayerSlot
import com.example.shared.NormRect
import com.example.shared.PerFaceDoubleBufferManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class UnifiedRulesAndProactiveSwapTest {

    @Test
    fun `normalizeTwoClassOutput preserves male index 0 and female index 1 without inversion`() {
        assertEquals(0, LiteRtGenderClassifier.MALE_OUTPUT_INDEX)
        assertEquals(1, LiteRtGenderClassifier.FEMALE_OUTPUT_INDEX)

        // Already-normalized probabilities (male = 0.85, female = 0.15)
        val maleProbs = LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(0.85f, 0.15f))
        assertNotNull(maleProbs)
        assertEquals(0.85f, maleProbs!!.first, 0.001f)
        assertEquals(0.15f, maleProbs.second, 0.001f)
        assertEquals(1.0f, maleProbs.first + maleProbs.second, 0.001f)

        // Already-normalized probabilities (male = 0.12, female = 0.88)
        val femaleProbs = LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(0.12f, 0.88f))
        assertNotNull(femaleProbs)
        assertEquals(0.12f, femaleProbs!!.first, 0.001f)
        assertEquals(0.88f, femaleProbs.second, 0.001f)
        assertEquals(1.0f, femaleProbs.first + femaleProbs.second, 0.001f)

        // Unnormalized logits favoring female (index 1 > index 0)
        val femaleLogits = LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(-1.5f, 2.5f))
        assertNotNull(femaleLogits)
        assertTrue(femaleLogits!!.second > 0.95f)
        assertTrue(femaleLogits.first < 0.05f)
        assertEquals(1.0f, femaleLogits.first + femaleLogits.second, 0.001f)

        // Unnormalized logits favoring male (index 0 > index 1)
        val maleLogits = LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(3.0f, -1.0f))
        assertNotNull(maleLogits)
        assertTrue(maleLogits!!.first > 0.95f)
        assertTrue(maleLogits.second < 0.05f)
        assertEquals(1.0f, maleLogits.first + maleLogits.second, 0.001f)

        // Invalid arrays safely return null
        assertNull(LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(0.5f)))
        assertNull(LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(Float.NaN, 0.5f)))
        assertNull(LiteRtGenderClassifier.normalizeTwoClassOutput(floatArrayOf(0.5f, Float.POSITIVE_INFINITY)))
    }

    @Test
    fun `matchesSelectedFilter and resolveDecisionReason strictly block wrong gender beard and unknown`() {
        // WOMEN_ONLY: allow clean female, block male, block confirmed beard, block UNKNOWN
        assertTrue(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.FEMALE, PersonFilter.WOMEN_ONLY, beardMustacheScore = 0.10f))
        assertFalse(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.FEMALE, PersonFilter.WOMEN_ONLY, beardMustacheScore = FocusedGenderBlurEngine.BEARD_BLOCK_FEMALE_THRESHOLD))
        assertFalse(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.MALE, PersonFilter.WOMEN_ONLY, beardMustacheScore = 0.0f))
        assertFalse(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.UNKNOWN, PersonFilter.WOMEN_ONLY, beardMustacheScore = 0.0f))

        // MEN_ONLY: allow male, block female, block UNKNOWN
        assertTrue(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.MALE, PersonFilter.MEN_ONLY, beardMustacheScore = 0.0f))
        assertFalse(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.FEMALE, PersonFilter.MEN_ONLY, beardMustacheScore = 0.0f))
        assertFalse(FocusedGenderBlurEngine.matchesSelectedFilter(DetectedGender.UNKNOWN, PersonFilter.MEN_ONLY, beardMustacheScore = 0.0f))

        // Explicit decision reasons
        assertEquals(
            "OVERRIDE_LINGERIE_BODY",
            FocusedGenderBlurEngine.resolveDecisionReason(true, true, DetectedGender.FEMALE, PersonFilter.MEN_ONLY, 0f, "female_ensemble_match")
        )
        assertEquals(
            "EXCLUDED_CONFIRMED_BEARD",
            FocusedGenderBlurEngine.resolveDecisionReason(false, true, DetectedGender.FEMALE, PersonFilter.WOMEN_ONLY, 0.65f, "female_ensemble_match")
        )
        assertEquals(
            "EXCLUDED_MALE_IN_WOMEN_ONLY",
            FocusedGenderBlurEngine.resolveDecisionReason(false, true, DetectedGender.MALE, PersonFilter.WOMEN_ONLY, 0f, "male_ensemble_match")
        )
        assertEquals(
            "EXCLUDED_FEMALE_IN_MEN_ONLY",
            FocusedGenderBlurEngine.resolveDecisionReason(false, true, DetectedGender.FEMALE, PersonFilter.MEN_ONLY, 0f, "female_ensemble_match")
        )
        assertTrue(
            FocusedGenderBlurEngine.resolveDecisionReason(false, false, DetectedGender.UNKNOWN, PersonFilter.WOMEN_ONLY, 0f, "ambiguous_unknown")
                .startsWith("EXCLUDED_UNKNOWN:")
        )
    }

    @Test
    fun `OVERRIDE_LINGERIE_BODY bypasses MEN_ONLY with dense body mode and 60-minute session lock`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val lingerie = DetectedFaceRegion(
            trackingId = 707,
            bounds = RectF(0.32f, 0.14f, 0.54f, 0.36f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.90f,
            isRevealingBodyOverride = true
        )
        val plainWoman = DetectedFaceRegion(
            trackingId = 708,
            bounds = RectF(0.65f, 0.14f, 0.85f, 0.36f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.92f,
            isRevealingBodyOverride = false
        )
        val out = engine.refineAndFilterMasks(
            regions = listOf(lingerie, plainWoman),
            personFilter = PersonFilter.MEN_ONLY,
            blurTarget = BlurTarget.EYES_ONLY,
            nowMs = 2_000L
        )
        assertEquals(1, out.size)
        val mask = out.first()
        assertEquals(707, mask.trackingId)
        assertTrue(mask.isOverrideLingerieBody)
        assertEquals(BlurMode.BODY, mask.blurMode)
        assertEquals(1.0f, mask.requiredBlurIntensity, 0.001f)
        assertEquals("OVERRIDE_LINGERIE_BODY", mask.decisionReason)
        assertTrue(engine.isTrackOverrideLocked(707, 2_000L + 3_599_000L))
        assertFalse(engine.isTrackOverrideLocked(707, 2_000L + 3_600_001L))
    }

    @Test
    fun `static image freezes coordinates with zero velocity and moving face tracks tightly with same TrackID`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val staticFace = DetectedFaceRegion(
            trackingId = 55,
            bounds = RectF(0.30f, 0.20f, 0.50f, 0.45f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.91f
        )
        val f1 = engine.refineAndFilterMasks(
            regions = listOf(staticFace),
            personFilter = PersonFilter.WOMEN_ONLY,
            blurTarget = BlurTarget.FULL_FACE,
            nowMs = 1_000L,
            isStaticFrame = true
        )
        val f2 = engine.refineAndFilterMasks(
            regions = listOf(staticFace),
            personFilter = PersonFilter.WOMEN_ONLY,
            blurTarget = BlurTarget.FULL_FACE,
            nowMs = 1_066L,
            isStaticFrame = true
        )
        assertEquals(1, f1.size)
        assertEquals(1, f2.size)
        assertTrue(f2.first().isStaticFrozen)
        assertEquals(0f, f2.first().velocityX, 0.0001f)
        assertEquals(0f, f2.first().velocityY, 0.0001f)
        assertEquals(f1.first().targetNormBounds.left, f2.first().targetNormBounds.left, 0.0001f)
        assertEquals(f1.first().targetNormBounds.top, f2.first().targetNormBounds.top, 0.0001f)
        assertEquals(f1.first().targetNormBounds.right, f2.first().targetNormBounds.right, 0.0001f)
        assertEquals(f1.first().targetNormBounds.bottom, f2.first().targetNormBounds.bottom, 0.0001f)

        // Now move the same face -> TrackID stays 55 and mask follows right immediately.
        val movedFace = staticFace.copy(bounds = RectF(0.42f, 0.24f, 0.62f, 0.49f))
        val f3 = engine.refineAndFilterMasks(
            regions = listOf(movedFace),
            personFilter = PersonFilter.WOMEN_ONLY,
            blurTarget = BlurTarget.FULL_FACE,
            nowMs = 1_132L,
            isStaticFrame = false
        )
        assertEquals(1, f3.size)
        assertEquals(55, f3.first().trackingId)
        assertFalse(f3.first().isStaticFrozen)
        assertTrue(f3.first().targetNormBounds.centerX() > f2.first().targetNormBounds.centerX())
        assertTrue(f3.first().targetNormBounds.centerY() > f2.first().targetNormBounds.centerY())
    }

    @Test
    fun `proactiveStepAll promotes LAYER_B with exact equal bounds on delay or confidence drop then returns smoothly to LAYER_A`() {
        val mgr = PerFaceDoubleBufferManager<String>()
        val bounds = NormRect(0.22f, 0.18f, 0.44f, 0.46f)
        val tid = 101

        // Put track on LAYER_A (first updateFace lands on LAYER_B, second updateFace lands on LAYER_A).
        val init1 = mgr.updateFace(tid, BufferedBlurRegion(tid, bounds), payload = "v1", updatedAtMs = 1_000L)
        val init2 = if (init1.activeSlot == FaceLayerSlot.LAYER_A) {
            init1
        } else {
            mgr.updateFace(tid, BufferedBlurRegion(tid, bounds), payload = "v2", updatedAtMs = 1_016L)
        }
        assertEquals(FaceLayerSlot.LAYER_A, init2.activeSlot)
        val pair = mgr.pairFor(tid)!!

        // Healthy tick mirrors exact equal bounds into LAYER_B without swapping or spinning VSync.
        val healthy = mgr.proactiveStepAll(
            nowMs = 1_050L,
            confidenceByTrackId = mapOf(tid to 0.92f),
            maxFrameDelayMs = PerFaceDoubleBufferManager.DEFAULT_PROACTIVE_DELAY_MS
        )
        assertTrue(healthy.isEmpty())
        assertEquals(FaceLayerSlot.LAYER_A, pair.currentActiveSlot())
        assertTrue(pair.layersShareExactBounds())
        assertFalse(mgr.hasAnyPendingReady())

        // Confidence drop proactively promotes LAYER_B with EXACT identical NormRect bounds.
        val promotedByConf = mgr.proactiveStepAll(
            nowMs = 1_080L,
            confidenceByTrackId = mapOf(tid to 0.50f),
            maxFrameDelayMs = PerFaceDoubleBufferManager.DEFAULT_PROACTIVE_DELAY_MS
        )
        assertEquals(1, promotedByConf.size)
        assertEquals(FaceLayerSlot.LAYER_B, pair.currentActiveSlot())
        assertTrue(pair.layersShareExactBounds())
        assertEquals(bounds, pair.layerSnapshot(FaceLayerSlot.LAYER_A).region?.bounds)
        assertEquals(bounds, pair.layerSnapshot(FaceLayerSlot.LAYER_B).region?.bounds)
        assertEquals(1, mgr.activeLayersSnapshot().size)
        assertFalse(mgr.hasAnyPendingReady())

        // Recovering for STABILITY_RETURN_TO_A_FRAMES - 1 healthy frames keeps LAYER_B covering.
        assertTrue(mgr.proactiveStepAll(1_110L, mapOf(tid to 0.91f)).isEmpty())
        assertEquals(FaceLayerSlot.LAYER_B, pair.currentActiveSlot())
        assertTrue(mgr.proactiveStepAll(1_140L, mapOf(tid to 0.92f)).isEmpty())
        assertEquals(FaceLayerSlot.LAYER_B, pair.currentActiveSlot())

        // 3rd consecutive healthy frame smoothly returns to LAYER_A with exact equal bounds.
        val returned = mgr.proactiveStepAll(1_170L, mapOf(tid to 0.93f))
        assertEquals(1, returned.size)
        assertEquals(FaceLayerSlot.LAYER_A, pair.currentActiveSlot())
        assertTrue(pair.layersShareExactBounds())
        assertEquals(bounds, pair.layerSnapshot(FaceLayerSlot.LAYER_A).region?.bounds)
        assertEquals(bounds, pair.layerSnapshot(FaceLayerSlot.LAYER_B).region?.bounds)

        // Frame delay (>= 160ms) with high confidence also proactively promotes LAYER_B with exact equal bounds.
        val promotedByDelay = mgr.proactiveStepAll(
            nowMs = 1_360L,
            confidenceByTrackId = mapOf(tid to 0.93f),
            maxFrameDelayMs = 160L
        )
        assertEquals(1, promotedByDelay.size)
        assertEquals(FaceLayerSlot.LAYER_B, pair.currentActiveSlot())
        assertTrue(pair.layersShareExactBounds())
        assertFalse(mgr.auditSnapshot().first().bothLayersActiveAnomaly)

        // Stabilize back to LAYER_A, then verify frame-budget pressure (<= 4ms) proactively promotes LAYER_B.
        assertTrue(mgr.proactiveStepAll(1_380L, mapOf(tid to 0.93f)).isEmpty())
        assertTrue(mgr.proactiveStepAll(1_400L, mapOf(tid to 0.93f)).isEmpty())
        assertEquals(1, mgr.proactiveStepAll(1_420L, mapOf(tid to 0.93f)).size)
        assertEquals(FaceLayerSlot.LAYER_A, pair.currentActiveSlot())

        val promotedByBudget = mgr.proactiveStepAll(
            nowMs = 1_430L,
            confidenceByTrackId = mapOf(tid to 0.93f),
            maxFrameDelayMs = 160L,
            frameBudgetRemainingMs = 2L
        )
        assertEquals(1, promotedByBudget.size)
        assertEquals(FaceLayerSlot.LAYER_B, pair.currentActiveSlot())
        assertTrue(pair.layersShareExactBounds())
    }

    @Test
    fun `facial hair threshold 0_30 and model orientation inversion guard strictly protect WOMEN_ONLY`() {
        assertEquals(0.30f, FocusedGenderBlurEngine.BEARD_BLOCK_FEMALE_THRESHOLD, 0.0001f)
        assertEquals(0.30f, FacialAppearanceAnalyzer.VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD, 0.0001f)

        // Beard score right at 0.30f must strictly exclude from WOMEN_ONLY.
        assertFalse(
            FocusedGenderBlurEngine.matchesSelectedFilter(
                DetectedGender.FEMALE,
                PersonFilter.WOMEN_ONLY,
                beardMustacheScore = 0.30f
            )
        )
        assertTrue(
            FocusedGenderBlurEngine.matchesSelectedFilter(
                DetectedGender.FEMALE,
                PersonFilter.WOMEN_ONLY,
                beardMustacheScore = 0.29f
            )
        )

        // Orientation check flags conflict when femaleProb is high alongside strong beard + male cues.
        val beardConflict = FacialAppearanceAnalyzer.checkModelOutputOrientation(
            maleProb = 0.15f,
            femaleProb = 0.85f,
            verifiedFacialHairScore = 0.60f,
            femaleCueCount = 0,
            maleCueCount = 3
        )
        assertTrue(beardConflict.inversionSuspected)
        assertTrue(beardConflict.probabilitySumValid)

        // Orientation check flags conflict when maleProb is high alongside strong female cues + zero beard.
        val femaleConflict = FacialAppearanceAnalyzer.checkModelOutputOrientation(
            maleProb = 0.88f,
            femaleProb = 0.12f,
            verifiedFacialHairScore = 0.0f,
            femaleCueCount = 4,
            maleCueCount = 0
        )
        assertTrue(femaleConflict.inversionSuspected)

        // Consistent male output passes cleanly.
        val validMale = FacialAppearanceAnalyzer.checkModelOutputOrientation(
            maleProb = 0.88f,
            femaleProb = 0.12f,
            verifiedFacialHairScore = 0.55f,
            femaleCueCount = 0,
            maleCueCount = 3
        )
        assertFalse(validMale.inversionSuspected)
        assertTrue(validMale.probabilitySumValid)

        // Analyzer itself refuses FEMALE on beard >= 0.30f and flags orientation conflict.
        val maleCues = FacialStructureCues(
            faceAspectRatio = 1.25f,
            jawToFaceWidthRatio = 0.90f,
            chinSharpnessRatio = 0.55f,
            browToEyeSpacingRatio = 0.060f,
            landmarksAvailable = true,
            browArchRatio = 0.04f,
            browRidgeProminenceHint = 0.70f,
            cheekFullnessRatio = 1.08f,
            noseToFaceRatio = 0.30f,
            shoulderToHipRatio = 1.28f
        )
        val report = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.85f,
            hasModelScore = true,
            structureCues = maleCues,
            facialHairScore = 0.55f
        )
        assertFalse(report.shouldBlurForFilter(PersonFilter.WOMEN_ONLY, blurUnknownFallback = true))
        assertTrue(report.orientationCheck?.inversionSuspected == true)
    }

    @Test
    fun `PredictiveLayerABCoordinator keeps identical layer bounds and requires 3 stable frames to return to LAYER_A`() {
        val coord = PredictiveLayerABCoordinator(
            staleThresholdMs = 45L,
            handoffLeadMs = 12L,
            holdTimeoutMs = 900L,
            stableFramesToReturnToA = 3
        )
        val bounds = RectF(0.20f, 0.15f, 0.45f, 0.50f)

        val healthy1 = coord.step("7", bounds, confidence = 0.92f, nowMs = 1_000L, frameBudgetRemainingMs = 14L, isOverrideLingerieBody = false)!!
        assertEquals(ActiveBlurLayer.LAYER_A, healthy1.frontLayer)
        assertEquals(healthy1.unifiedBounds, healthy1.layerABounds)
        assertEquals(healthy1.unifiedBounds, healthy1.layerBBounds)

        // Low frame budget proactively raises LAYER_B with exact same width/height/bounds.
        val budgetDrop = coord.step("7", bounds, confidence = 0.92f, nowMs = 1_016L, frameBudgetRemainingMs = 4L, isOverrideLingerieBody = false)!!
        assertEquals(ActiveBlurLayer.LAYER_B, budgetDrop.frontLayer)
        assertEquals(budgetDrop.layerABounds, budgetDrop.layerBBounds)
        assertEquals(bounds.width(), budgetDrop.layerBBounds.width(), 0.0001f)
        assertEquals(bounds.height(), budgetDrop.layerBBounds.height(), 0.0001f)

        // First 2 healthy recovery frames stay on LAYER_B.
        assertEquals(ActiveBlurLayer.LAYER_B, coord.step("7", bounds, 0.92f, 1_032L, 14L, false)!!.frontLayer)
        assertEquals(ActiveBlurLayer.LAYER_B, coord.step("7", bounds, 0.92f, 1_048L, 14L, false)!!.frontLayer)
        // 3rd consecutive healthy frame returns smoothly to LAYER_A with identical bounds.
        val backToA = coord.step("7", bounds, 0.92f, 1_064L, 14L, false)!!
        assertEquals(ActiveBlurLayer.LAYER_A, backToA.frontLayer)
        assertEquals(backToA.layerABounds, backToA.layerBBounds)
    }

    @Test
    fun `SensitiveContentDetector clamps override bounds to unit frame and rejects non-finite geometry`() {
        val outOfRange = SensitiveContentDetector.fuseSignals(
            labelTriggered = true,
            nsfwModelScore = null,
            skinSupportRatio = 0.2f,
            skinTextureStdDev = 2f,
            hasValidBodyGeometry = SensitiveContentDetector.hasValidTorsoGeometry(
                faceNormBounds = RectF(0.30f, 0.10f, 0.50f, 0.30f),
                bodyNormBounds = RectF(-0.10f, 0.05f, 1.25f, 1.15f)
            ),
            bodyNormBounds = RectF(-0.10f, 0.05f, 1.25f, 1.15f)
        )
        assertTrue(outOfRange.isSensitive)
        assertEquals(BlurMode.BODY, outOfRange.overrideBlurMode)
        assertEquals(1.0f, outOfRange.requiredBlurIntensity, 0.0001f)
        assertEquals(0f, outOfRange.sensitiveNormBounds!!.left, 0.0001f)
        assertEquals(1f, outOfRange.sensitiveNormBounds!!.right, 0.0001f)
        assertEquals(1f, outOfRange.sensitiveNormBounds!!.bottom, 0.0001f)

        assertFalse(
            SensitiveContentDetector.hasValidTorsoGeometry(
                faceNormBounds = RectF(0.30f, 0.10f, 0.50f, 0.30f),
                bodyNormBounds = RectF(Float.NaN, 0.10f, 0.60f, 0.80f)
            )
        )
    }
}
