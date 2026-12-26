package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.ActiveBlurLayer
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialAppearanceAnalyzer
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialStructureCues
import com.aistudio.ghaddalbasar.khfpzm.ai.FemaleAppearanceAuditor
import com.aistudio.ghaddalbasar.khfpzm.ai.FemaleVoiceCue
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.ai.IndependentGenderFilterResolver
import com.aistudio.ghaddalbasar.khfpzm.ai.MaleAppearanceAuditor
import com.aistudio.ghaddalbasar.khfpzm.ai.SingleLayerBlurCoordinator
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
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
class AntiRandomBlurAndSingleLayerTest {

    @Test
    fun `SingleLayerBlurCoordinator emits LAYER_A only and rejects invalid trackId or bounds`() {
        val coordinator = SingleLayerBlurCoordinator(holdTimeoutMs = 220L)
        val valid = RectF(0.20f, 0.20f, 0.45f, 0.55f)

        assertNull(coordinator.step("", valid, nowMs = 1_000L))
        assertNull(coordinator.step("   ", valid, nowMs = 1_000L))
        assertNull(coordinator.step("-1", valid, nowMs = 1_000L))
        assertNull(coordinator.step("10", RectF(Float.NaN, 0.1f, 0.5f, 0.5f), nowMs = 1_000L))
        assertNull(coordinator.step("10", RectF(0.4f, 0.2f, 0.4f, 0.5f), nowMs = 1_000L))
        assertNull(coordinator.step("10", RectF(0.5f, 0.5f, 0.2f, 0.2f), nowMs = 1_000L))

        val frame = coordinator.step("10", valid, nowMs = 1_000L)
        assertNotNull(frame)
        assertEquals(ActiveBlurLayer.LAYER_A, frame!!.activeLayer)
        assertEquals(1f, frame.layerAAlpha, 0.0001f)
        assertFalse(frame.isPredictedHold)
    }

    @Test
    fun `SingleLayerBlurCoordinator freezes inside deadzone predicts briefly then clears even on override`() {
        val coordinator = SingleLayerBlurCoordinator(holdTimeoutMs = 200L)
        val start = RectF(0.20f, 0.20f, 0.40f, 0.50f)
        val jitter = RectF(0.202f, 0.201f, 0.402f, 0.501f)

        val f1 = coordinator.step("5", start, nowMs = 1_000L, isOverrideLingerieBody = true)!!
        val f2 = coordinator.step("5", jitter, nowMs = 1_016L, isOverrideLingerieBody = true)!!
        assertTrue(f2.isStaticFrozen)
        assertEquals(0f, f2.velocityX, 0.0001f)
        assertEquals(0f, f2.velocityY, 0.0001f)
        assertEquals(f1.unifiedBounds, f2.unifiedBounds)

        // Real motion updates bounds and velocity.
        val moved = RectF(0.26f, 0.22f, 0.46f, 0.52f)
        val f3 = coordinator.step("5", moved, nowMs = 1_048L, isOverrideLingerieBody = true)!!
        assertFalse(f3.isStaticFrozen)
        assertTrue(f3.velocityX > 0f)

        // Transient 1-2 frame miss holds with bounded velocity prediction strictly within holdTimeoutMs.
        val held = coordinator.step("5", null, nowMs = 1_080L, isOverrideLingerieBody = true)
        assertNotNull(held)
        assertTrue(held!!.isPredictedHold)
        assertEquals(ActiveBlurLayer.LAYER_A, held.activeLayer)
        assertTrue(held.unifiedBounds.centerX() >= f3.unifiedBounds.centerX())

        // After holdTimeoutMs expires, state is cleared and returns null even for OVERRIDE_LINGERIE_BODY.
        assertNull(coordinator.step("5", null, nowMs = 1_260L, isOverrideLingerieBody = true))
        // Subsequent miss stays null (zero ghost mask in empty space).
        assertNull(coordinator.step("5", null, nowMs = 1_280L, isOverrideLingerieBody = true))
    }

    @Test
    fun `FocusedGenderBlurEngine never emits masks without real TrackID and valid finite bounds`() {
        val engine = FocusedGenderBlurEngine()
        val invalidRegions = listOf(
            DetectedFaceRegion(
                trackingId = null,
                bounds = RectF(0.20f, 0.20f, 0.50f, 0.60f),
                femaleConfidence = 0.95f,
                isRevealingBodyOverride = true
            ),
            DetectedFaceRegion(
                trackingId = -3,
                bounds = RectF(0.20f, 0.20f, 0.50f, 0.60f),
                femaleConfidence = 0.95f,
                isRevealingBodyOverride = true
            ),
            DetectedFaceRegion(
                trackingId = 7,
                bounds = RectF(Float.NaN, 0.20f, 0.50f, 0.60f),
                femaleConfidence = 0.95f,
                isRevealingBodyOverride = true
            ),
            DetectedFaceRegion(
                trackingId = 8,
                bounds = RectF(0.30f, 0.30f, 0.30f, 0.60f),
                femaleConfidence = 0.95f,
                isRevealingBodyOverride = true
            )
        )

        assertTrue(
            engine.refineAndFilterMasks(
                regions = invalidRegions,
                personFilter = PersonFilter.WOMEN_ONLY,
                nowMs = 5_000L
            ).isEmpty()
        )
        assertTrue(
            engine.refineAndFilterMasks(
                regions = invalidRegions,
                personFilter = PersonFilter.WOMEN_AND_MEN,
                nowMs = 5_000L
            ).isEmpty()
        )
    }

    @Test
    fun `FemaleAppearanceAuditor enforces facialHairScore limit 0_08f and applies long hair and voice only to female path`() {
        val femaleCues = FacialStructureCues(
            faceAspectRatio = 1.25f,
            jawToFaceWidthRatio = 0.72f,
            chinSharpnessRatio = 0.32f,
            browToEyeSpacingRatio = 0.115f,
            landmarksAvailable = true,
            browArchRatio = 0.12f,
            browRidgeProminenceHint = 0.30f,
            cheekFullnessRatio = 1.28f,
            noseToFaceRatio = 0.20f,
            longHairScore = 0.75f,
            longHairHint = true
        )

        val cleanAtLimit = FemaleAppearanceAuditor.audit(
            cues = femaleCues,
            facialHairScore = 0.08f,
            modelFemaleProbability = 0.62f,
            femaleVoiceScore = 0.85f
        )
        assertTrue(cleanAtLimit.isMatch)
        assertFalse(cleanAtLimit.hasDenseFacialHair)
        assertTrue(cleanAtLimit.matchedCues.contains("long_hair"))
        assertTrue(cleanAtLimit.femaleVoiceApplied)
        assertTrue(cleanAtLimit.matchedCues.contains("female_voice"))

        val overLimit = FemaleAppearanceAuditor.audit(
            cues = femaleCues,
            facialHairScore = 0.09f,
            modelFemaleProbability = 0.95f,
            femaleVoiceScore = 0.99f
        )
        assertFalse(overLimit.isMatch)
        assertTrue(overLimit.hasDenseFacialHair)

        // Independent MaleAppearanceAuditor has no femaleVoice parameter and ignores long hair.
        val maleNoVoice = MaleAppearanceAuditor.audit(
            cues = femaleCues,
            facialHairScore = 0.0f,
            modelMaleProbability = 0.40f
        )
        assertFalse(maleNoVoice.isMatch)
        assertFalse(maleNoVoice.matchedCues.contains("long_hair"))
        assertFalse(maleNoVoice.matchedCues.contains("female_voice"))
    }

    @Test
    fun `analyze runs orientation guard before finalizing and never default-blurs neutral tie`() {
        val maleCues = FacialStructureCues(
            faceAspectRatio = 1.25f,
            jawToFaceWidthRatio = 0.90f,
            chinSharpnessRatio = 0.54f,
            browToEyeSpacingRatio = 0.058f,
            landmarksAvailable = true,
            browArchRatio = 0.04f,
            browRidgeProminenceHint = 0.68f,
            cheekFullnessRatio = 1.06f,
            noseToFaceRatio = 0.29f,
            shoulderToHipRatio = 1.26f
        )

        // Inverted model output: claims 92% female despite confirmed beard + male structure cues.
        val invertedReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.92f,
            hasModelScore = true,
            structureCues = maleCues,
            facialHairScore = 0.62f
        )
        assertNotNull(invertedReport.orientationCheck)
        assertTrue(invertedReport.orientationCheck!!.inversionSuspected)
        assertEquals(DetectedGender.MALE, invertedReport.predictedGender)
        assertFalse(invertedReport.shouldBlurForFilter(PersonFilter.WOMEN_ONLY))

        // Neutral tie must never default-blur in any filter mode.
        val neutralCues = FacialStructureCues(
            faceAspectRatio = null,
            jawToFaceWidthRatio = null,
            chinSharpnessRatio = null,
            browToEyeSpacingRatio = null,
            landmarksAvailable = false
        )
        val neutralReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.50f,
            hasModelScore = true,
            structureCues = neutralCues,
            facialHairScore = 0.0f
        )
        assertEquals(DetectedGender.UNKNOWN, neutralReport.predictedGender)
        assertFalse(neutralReport.shouldBlurForFilter(PersonFilter.WOMEN_ONLY))
        assertFalse(neutralReport.shouldBlurForFilter(PersonFilter.MEN_ONLY))
        assertFalse(neutralReport.shouldBlurForFilter(PersonFilter.WOMEN_AND_MEN))

        val neutralFemale = FemaleAppearanceAuditor.audit(neutralCues, facialHairScore = 0.0f, modelFemaleProbability = 0.50f)
        val neutralMale = MaleAppearanceAuditor.audit(neutralCues, facialHairScore = 0.0f, modelMaleProbability = 0.50f)
        assertFalse(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                personFilter = PersonFilter.WOMEN_AND_MEN,
                femaleAudit = neutralFemale,
                maleAudit = neutralMale,
                isOverrideLingerieBody = false
            )
        )
        // Even OVERRIDE_LINGERIE_BODY must never emit when there is no valid real target.
        assertFalse(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                personFilter = PersonFilter.WOMEN_ONLY,
                femaleAudit = neutralFemale,
                maleAudit = neutralMale,
                isOverrideLingerieBody = true,
                hasValidRealTarget = false
            )
        )
    }

    @Test
    fun `SingleLayerBlurCoordinator snaps velocity immediately on 100 Hz back-and-forth reversals`() {
        val coordinator = SingleLayerBlurCoordinator(holdTimeoutMs = 220L)
        val p0 = RectF(0.20f, 0.20f, 0.40f, 0.50f)
        val pRight = RectF(0.26f, 0.20f, 0.46f, 0.50f)
        val pLeft = RectF(0.20f, 0.20f, 0.40f, 0.50f)

        assertEquals(100, SingleLayerBlurCoordinator.TARGET_SYNC_HZ)
        assertEquals(10L, SingleLayerBlurCoordinator.SYNC_INTERVAL_MS)

        coordinator.step("12", p0, nowMs = 1_000L)
        val movingRight = coordinator.step("12", pRight, nowMs = 1_010L)!!
        assertTrue(movingRight.velocityX > 0f)

        val reversedLeft = coordinator.step("12", pLeft, nowMs = 1_020L)!!
        assertTrue(reversedLeft.velocityX < 0f)
        assertEquals(pLeft.left, reversedLeft.unifiedBounds.left, 0.0001f)
    }

    @Test
    fun `MaleAppearanceAuditor ignores weak lighting shadows and confirms non-shadow beard`() {
        val neutralCues = FacialStructureCues(
            faceAspectRatio = 1.25f,
            jawToFaceWidthRatio = null,
            chinSharpnessRatio = null,
            browToEyeSpacingRatio = null,
            landmarksAvailable = false
        )

        val shadowOnly = MaleAppearanceAuditor.audit(
            cues = neutralCues,
            facialHairScore = 0.28f,
            modelMaleProbability = 0.50f,
            shadowLikely = true
        )
        assertFalse(shadowOnly.hasFacialHairCue)
        assertFalse(shadowOnly.isMatch)

        val confirmedDenseBeard = MaleAppearanceAuditor.audit(
            cues = neutralCues,
            facialHairScore = 0.65f,
            modelMaleProbability = 0.50f,
            shadowLikely = true
        )
        assertTrue(confirmedDenseBeard.hasFacialHairCue)
        assertTrue(confirmedDenseBeard.isMatch)
    }

    @Test
    fun `FemaleVoiceCue works across close and far distances only in female path with no extra gates`() {
        val neutralCues = FacialStructureCues(
            faceAspectRatio = 1.25f,
            jawToFaceWidthRatio = 0.75f,
            chinSharpnessRatio = 0.36f,
            browToEyeSpacingRatio = 0.11f,
            landmarksAvailable = true,
            browArchRatio = 0.10f,
            cheekFullnessRatio = 1.22f
        )
        val activeVoice = FemaleVoiceCue(
            isActive = true,
            femaleVoiceProbability = 0.88f,
            pitchHz = 225f,
            sourceLabel = "mic_female"
        )

        val directAudit = FemaleAppearanceAuditor.audit(
            cues = neutralCues,
            facialHairScore = 0.0f,
            modelFemaleProbability = 0.50f,
            femaleVoiceCue = activeVoice
        )
        assertTrue(directAudit.isMatch)
        assertTrue(directAudit.femaleVoiceApplied)
        assertTrue(directAudit.matchedCues.contains("female_voice"))

        // Close and far distances with heavy yaw / low sharpness / juvenile score still classify directly.
        val farReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.50f,
            hasModelScore = true,
            structureCues = neutralCues,
            facialHairScore = 0.0f,
            sharpnessScore = 1.0f,
            lightingSkewed = true,
            faceNormWidth = 0.012f,
            yawDeg = 55f,
            childScore = 0.90f,
            femaleVoiceCue = activeVoice
        )
        assertEquals(DetectedGender.FEMALE, farReport.predictedGender)
        assertTrue(farReport.distanceRangeSupported)
        assertTrue(farReport.shouldBlurForFilter(PersonFilter.WOMEN_ONLY))

        val closeReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.50f,
            hasModelScore = true,
            structureCues = neutralCues,
            facialHairScore = 0.0f,
            faceNormWidth = 0.85f,
            femaleVoiceCue = activeVoice
        )
        assertEquals(DetectedGender.FEMALE, closeReport.predictedGender)
        assertTrue(closeReport.distanceRangeSupported)
    }

    @Test
    fun `FocusedGenderBlurEngine classifies in 1 frame enforces 60m lock and OVERRIDE_LINGERIE_BODY bypasses MEN_ONLY`() {
        assertEquals(1, ActiveBlurLayer.entries.size)
        assertEquals(ActiveBlurLayer.LAYER_A, ActiveBlurLayer.entries.first())
        assertEquals(3_600_000L, FocusedGenderBlurEngine.SESSION_LOCK_RETENTION_MS)

        val engine = FocusedGenderBlurEngine()
        val now = 10_000L
        val femaleOverride = DetectedFaceRegion(
            trackingId = 42,
            bounds = RectF(0.25f, 0.15f, 0.50f, 0.45f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.90f,
            beardMustacheScore = 0.0f,
            isRevealingBodyOverride = true
        )
        val regularFemale = DetectedFaceRegion(
            trackingId = 43,
            bounds = RectF(0.55f, 0.15f, 0.80f, 0.45f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.90f,
            beardMustacheScore = 0.0f,
            isRevealingBodyOverride = false
        )

        val menOnlyMasks = engine.refineAndFilterMasks(
            regions = listOf(femaleOverride, regularFemale),
            personFilter = PersonFilter.MEN_ONLY,
            nowMs = now
        )
        assertEquals(1, menOnlyMasks.size)
        val overrideMask = menOnlyMasks.first()
        assertEquals(42, overrideMask.trackingId)
        assertTrue(overrideMask.isOverrideLingerieBody)
        assertEquals(BlurMode.BODY, overrideMask.blurMode)
        assertEquals(1.0f, overrideMask.requiredBlurIntensity, 0.0001f)
        assertTrue(overrideMask.isSessionLocked)
        assertEquals(1, overrideMask.observationCount)

        // Remains locked within the 60-minute session window.
        assertTrue(engine.isTrackOverrideLocked(42, nowMs = now + 3_599_000L))
        assertFalse(engine.isTrackOverrideLocked(42, nowMs = now + 3_601_000L))
    }
}
