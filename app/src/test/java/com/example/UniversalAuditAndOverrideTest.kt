package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFeatureInput
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.DetectedSex
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.ai.AnimalExclusionFilter
import com.example.ai.SubjectLabelScore
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class UniversalAuditAndOverrideTest {

    @Test
    fun womenOnlyBlursWomanAndExcludesMan() {
        val womanDecision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "w1",
                faceBox = RectF(0.2f, 0.2f, 0.4f, 0.5f),
                bodyBox = RectF(0.15f, 0.2f, 0.45f, 0.9f),
                beardMustacheScore = 0.04f,
                maleVisualScore = 0.12f,
                femaleVisualScore = 0.88f,
                skinSmoothnessScore = 0.72f
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.FEMALE, womanDecision.sex)
        assertTrue(womanDecision.forceBlur)

        val manDecision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "m1",
                faceBox = RectF(0.55f, 0.2f, 0.75f, 0.5f),
                bodyBox = RectF(0.5f, 0.2f, 0.8f, 0.9f),
                beardMustacheScore = 0.65f,
                maleVisualScore = 0.86f,
                femaleVisualScore = 0.14f,
                skinSmoothnessScore = 0.30f
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.MALE, manDecision.sex)
        assertFalse(manDecision.forceBlur)
    }

    @Test
    fun menOnlyBlursManAndExcludesWoman() {
        val manDecision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "m2",
                faceBox = RectF(0.2f, 0.2f, 0.4f, 0.5f),
                bodyBox = RectF(0.15f, 0.2f, 0.45f, 0.9f),
                beardMustacheScore = 0.62f,
                maleVisualScore = 0.85f,
                femaleVisualScore = 0.15f
            ),
            selectedGender = TargetGender.MEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.MALE, manDecision.sex)
        assertTrue(manDecision.forceBlur)

        val womanDecision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "w2",
                faceBox = RectF(0.55f, 0.2f, 0.75f, 0.5f),
                bodyBox = RectF(0.5f, 0.2f, 0.8f, 0.9f),
                beardMustacheScore = 0.03f,
                maleVisualScore = 0.10f,
                femaleVisualScore = 0.90f,
                skinSmoothnessScore = 0.74f
            ),
            selectedGender = TargetGender.MEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.FEMALE, womanDecision.sex)
        assertFalse(womanDecision.forceBlur)
    }

    @Test
    fun menOnlyStillBlursRevealingWomanInBodyMode() {
        val decision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "w_rev",
                faceBox = RectF(0.3f, 0.15f, 0.48f, 0.35f),
                bodyBox = RectF(0.22f, 0.15f, 0.56f, 0.92f),
                beardMustacheScore = 0.02f,
                maleVisualScore = 0.12f,
                femaleVisualScore = 0.88f,
                isRevealingClothing = true,
                secondaryMaleAudio = true
            ),
            selectedGender = TargetGender.MEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertTrue(decision.isFemaleLingerieOverride)
        assertTrue(decision.forceBlur)
        assertEquals(BlurMode.BODY, decision.effectiveMode)
        assertEquals(DetectedSex.FEMALE, decision.sex)
        assertEquals(RectF(0.22f, 0.15f, 0.56f, 0.92f), decision.blurBox)
    }

    @Test
    fun womenOnlyStillBlursRevealingOrNudeManInBodyModeAndPreservesMaleLabel() {
        val decision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "m_rev",
                faceBox = RectF(0.3f, 0.15f, 0.48f, 0.35f),
                bodyBox = RectF(0.20f, 0.15f, 0.58f, 0.92f),
                beardMustacheScore = 0.78f,
                maleVisualScore = 0.92f,
                femaleVisualScore = 0.08f,
                isRevealingClothing = true,
                secondaryFemaleAudio = true
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertTrue(decision.isFemaleLingerieOverride)
        assertTrue(decision.forceBlur)
        assertEquals(BlurMode.BODY, decision.effectiveMode)
        assertEquals(DetectedSex.MALE, decision.sex)

        val engine = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val locks = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "m_rev",
                    bounds = RectF(0.3f, 0.15f, 0.48f, 0.35f),
                    faceScore = 1f,
                    femaleVisualScore = 0.08f,
                    maleVisualScore = 0.92f,
                    beardMustacheScore = 0.78f,
                    timestampMs = 1000L,
                    bodyBox = RectF(0.20f, 0.15f, 0.58f, 0.92f),
                    isRevealingClothing = true
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1000L
        )
        assertEquals(1, locks.size)
        assertEquals(BlurMode.BODY, locks.first().effectiveMode)
        assertEquals(TargetGender.MEN, locks.first().gender)
        assertTrue(locks.first().isFemaleLingerieOverride)

        // Remains locked well past short gracePeriodMs (60-minute override retention).
        val heldLater = engine.evaluate(emptyList(), TargetGender.WOMEN, nowMs = 10_000L)
        assertEquals(1, heldLater.size)
        val expiredAfterHour = engine.evaluate(
            emptyList(),
            TargetGender.WOMEN,
            nowMs = 1000L + UnifiedAuditEngine.LOCK_RETENTION_MS + 1L
        )
        assertTrue(expiredAfterHour.isEmpty())
    }

    @Test
    fun allFilterBlursBothMenAndWomenAndPreservesOverrideGender() {
        val woman = DetectedFaceRegion(
            trackingId = 1,
            bounds = RectF(10f, 10f, 100f, 100f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.90f
        )
        val man = DetectedFaceRegion(
            trackingId = 2,
            bounds = RectF(120f, 10f, 220f, 100f),
            gender = DetectedGender.MALE,
            femaleConfidence = 0.10f
        )
        val revealingMan = DetectedFaceRegion(
            trackingId = 3,
            bounds = RectF(240f, 10f, 360f, 260f),
            gender = DetectedGender.MALE,
            femaleConfidence = 0.08f,
            isFullBodyFallback = true,
            isRevealingBodyOverride = true
        )

        val allSelected = StrictPersonFilterEngine.filterRegions(
            regions = listOf(woman, man),
            personFilter = PersonFilter.WOMEN_AND_MEN
        )
        assertEquals(2, allSelected.acceptedRegions.size)
        assertTrue(allSelected.rejectedBounds.isEmpty())

        val womenOnlyWithRevealingMan = StrictPersonFilterEngine.filterRegions(
            regions = listOf(woman, man, revealingMan),
            personFilter = PersonFilter.WOMEN_ONLY
        )
        assertEquals(2, womenOnlyWithRevealingMan.acceptedRegions.size)
        val keptOverride = womenOnlyWithRevealingMan.acceptedRegions.firstOrNull { it.trackingId == 3 }
        assertNotNull(keptOverride)
        assertEquals(DetectedGender.MALE, keptOverride?.gender)
        assertTrue(keptOverride?.isRevealingBodyOverride == true)
    }

    @Test
    fun bodyShapeAloneDoesNotClassifyGenderAndUncertainFallsBackToPreBlur() {
        val decision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "neutral_body_only",
                faceBox = null,
                bodyBox = RectF(0.25f, 0.15f, 0.60f, 0.90f),
                beardMustacheScore = 0f,
                maleVisualScore = 0.50f,
                femaleVisualScore = 0.50f,
                bodyFemaleHint = 1.0f,
                shoulderToHipRatio = 0.72f,
                skinSmoothnessScore = 0.50f
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.UNCERTAIN, decision.sex)
        assertTrue(decision.forceBlur)
        assertTrue(decision.isInstantPreBlur)
        assertEquals(BlurMode.BODY, decision.effectiveMode)
    }

    @Test
    fun movingTargetMaintainsContinuousTrackIdAndVelocity() {
        val engine = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val frame1 = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "person_42",
                    bounds = RectF(0.10f, 0.20f, 0.25f, 0.45f),
                    faceScore = 1f,
                    femaleVisualScore = 0.85f,
                    maleVisualScore = 0.15f,
                    timestampMs = 1000L
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1000L
        )
        val frame2 = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "person_42",
                    bounds = RectF(0.20f, 0.20f, 0.35f, 0.45f),
                    faceScore = 1f,
                    femaleVisualScore = 0.86f,
                    maleVisualScore = 0.14f,
                    timestampMs = 1100L
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1100L
        )
        assertEquals("person_42", frame1.single().trackId)
        assertEquals("person_42", frame2.single().trackId)
        assertTrue(frame2.single().velocityX > 0f)
        assertTrue(frame2.single().bounds.left > frame1.single().bounds.left)
    }

    @Test
    fun revealingLabelsCoverBothMaleAndFemaleUnderwearAndNudity() {
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Lingerie", 0.72f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Bikini", 0.68f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Briefs", 0.64f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Boxers", 0.61f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Underwear", 0.75f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Topless", 0.65f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Shirtless", 0.60f))))
        assertTrue(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Nude", 0.70f))))
        assertFalse(AnimalExclusionFilter.isRevealingAttireLabels(listOf(SubjectLabelScore("Shirt", 0.90f), SubjectLabelScore("Jeans", 0.85f))))
    }
}
