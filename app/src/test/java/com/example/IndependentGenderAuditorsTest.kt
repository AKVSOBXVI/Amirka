package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialStructureCues
import com.aistudio.ghaddalbasar.khfpzm.ai.FemaleAppearanceAuditor
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.ai.IndependentGenderFilterResolver
import com.aistudio.ghaddalbasar.khfpzm.ai.MaleAppearanceAuditor
import com.aistudio.ghaddalbasar.khfpzm.ai.MaskShapeMode
import com.aistudio.ghaddalbasar.khfpzm.ai.PredictiveLayerABCoordinator
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class IndependentGenderAuditorsTest {

    // Anonymous geometric proportions matching the attached female reference image (including defined elevated brows).
    private fun femaleRefCues() = FacialStructureCues(
        faceAspectRatio = 1.32f,
        jawToFaceWidthRatio = 0.72f,
        chinSharpnessRatio = 0.34f,
        browToEyeSpacingRatio = 0.112f,
        landmarksAvailable = true,
        browArchRatio = 0.105f,
        browThicknessRatio = 0.060f, // Defined/full brows still match when elevated/arched!
        browRidgeProminenceHint = 0.28f,
        cheekFullnessRatio = 1.28f,
        noseToFaceRatio = 0.20f,
        shoulderToHipRatio = 1.02f,
        waistToHipRatio = 0.74f
    )

    // Male Reference 1: full dense beard/mustache, straight low brows, wider jaw/chin, larger nose.
    private fun maleRefBeardedCues() = FacialStructureCues(
        faceAspectRatio = 1.26f,
        jawToFaceWidthRatio = 0.90f,
        chinSharpnessRatio = 0.54f,
        browToEyeSpacingRatio = 0.062f,
        landmarksAvailable = true,
        browArchRatio = 0.045f,
        browRidgeProminenceHint = 0.68f,
        cheekFullnessRatio = 1.08f,
        noseToFaceRatio = 0.29f,
        shoulderToHipRatio = 1.26f
    )

    // Male Reference 2: distinct mustache + light chin stubble, straight horizontal brows, broader jaw/chin.
    private fun maleRefMustacheStubbleCues() = FacialStructureCues(
        faceAspectRatio = 1.29f,
        jawToFaceWidthRatio = 0.86f,
        chinSharpnessRatio = 0.50f,
        browToEyeSpacingRatio = 0.068f,
        landmarksAvailable = true,
        browArchRatio = 0.055f,
        browRidgeProminenceHint = 0.58f,
        cheekFullnessRatio = 1.11f,
        noseToFaceRatio = 0.27f
    )

    @Test
    fun `FemaleAppearanceAuditor independently matches female reference including defined elevated brows`() {
        val result = FemaleAppearanceAuditor.audit(
            cues = femaleRefCues(),
            facialHairScore = 0.0f,
            modelFemaleProbability = 0.46f
        )
        assertTrue(result.isMatch)
        assertTrue(result.femaleScore >= FemaleAppearanceAuditor.REFERENCE_PROFILE.matchThreshold)
        assertTrue("elevated_arched_brow" in result.matchedCues)
        assertTrue("soft_narrow_jaw" in result.matchedCues)
        assertTrue("delicate_chin" in result.matchedCues)
        assertFalse(result.hasDenseFacialHair)

        // Independent female audit rejects dense confirmed facial hair.
        val rejectedHair = FemaleAppearanceAuditor.audit(
            cues = femaleRefCues(),
            facialHairScore = 0.35f,
            modelFemaleProbability = 0.72f
        )
        assertFalse(rejectedHair.isMatch)
        assertTrue(rejectedHair.hasDenseFacialHair)
    }

    @Test
    fun `MaleAppearanceAuditor independently matches both bearded and mustache-stubble male references and blocks WOMEN_ONLY`() {
        // Reference 1: full dense beard
        val maleBearded = MaleAppearanceAuditor.audit(
            cues = maleRefBeardedCues(),
            facialHairScore = 0.68f,
            modelMaleProbability = 0.20f // Even if raw model were inverted!
        )
        assertTrue(maleBearded.isMatch)
        assertTrue(maleBearded.hasFacialHairCue)
        val femaleCheckOnBearded = FemaleAppearanceAuditor.audit(
            cues = maleRefBeardedCues(),
            facialHairScore = 0.68f,
            modelFemaleProbability = 0.80f
        )
        assertFalse(femaleCheckOnBearded.isMatch)
        assertFalse(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                PersonFilter.WOMEN_ONLY,
                femaleCheckOnBearded,
                maleBearded,
                isOverrideLingerieBody = false
            )
        )
        assertTrue(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                PersonFilter.MEN_ONLY,
                femaleCheckOnBearded,
                maleBearded,
                isOverrideLingerieBody = false
            )
        )

        // Reference 2: mustache + light chin stubble (score = 0.24f)
        val maleMustache = MaleAppearanceAuditor.audit(
            cues = maleRefMustacheStubbleCues(),
            facialHairScore = 0.24f,
            modelMaleProbability = 0.42f
        )
        assertTrue(maleMustache.isMatch)
        assertTrue(maleMustache.hasFacialHairCue)
        val femaleCheckOnMustache = FemaleAppearanceAuditor.audit(
            cues = maleRefMustacheStubbleCues(),
            facialHairScore = 0.24f,
            modelFemaleProbability = 0.58f
        )
        assertFalse(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                PersonFilter.WOMEN_ONLY,
                femaleCheckOnMustache,
                maleMustache,
                isOverrideLingerieBody = false
            )
        )
        assertTrue(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                PersonFilter.MEN_ONLY,
                femaleCheckOnMustache,
                maleMustache,
                isOverrideLingerieBody = false
            )
        )

        // Clean-shaven man with male reference structural geometry stays unblurred in WOMEN_ONLY.
        val cleanMale = MaleAppearanceAuditor.audit(
            cues = maleRefBeardedCues(),
            facialHairScore = 0.0f,
            modelMaleProbability = 0.40f
        )
        assertTrue(cleanMale.isMatch)
        val femaleCheckOnCleanMale = FemaleAppearanceAuditor.audit(
            cues = maleRefBeardedCues(),
            facialHairScore = 0.0f,
            modelFemaleProbability = 0.60f
        )
        assertFalse(
            IndependentGenderFilterResolver.shouldEmitForFilter(
                PersonFilter.WOMEN_ONLY,
                femaleCheckOnCleanMale,
                cleanMale,
                isOverrideLingerieBody = false
            )
        )
    }

    @Test
    fun `OVERRIDE_LINGERIE_BODY overrides MEN_ONLY with full body 1_0f blur and layers A-B stay equal bounds`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false
        )
        val femaleRegion = DetectedFaceRegion(
            trackingId = 501,
            bounds = RectF(0.25f, 0.18f, 0.45f, 0.42f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.88f,
            beardMustacheScore = 0.0f
        )
        // Under MEN_ONLY, normal clothed woman is NOT blurred.
        assertTrue(engine.refineAndFilterMasks(listOf(femaleRegion), PersonFilter.MEN_ONLY, nowMs = 1_000L).isEmpty())

        // Same woman with revealing/lingerie override under MEN_ONLY MUST blur full body at 1.0f immediately!
        val revealingRegion = femaleRegion.copy(isRevealingBodyOverride = true)
        val masks = engine.refineAndFilterMasks(listOf(revealingRegion), PersonFilter.MEN_ONLY, nowMs = 1_030L)
        assertEquals(1, masks.size)
        val m = masks.first()
        assertTrue(m.isOverrideLingerieBody)
        assertEquals(BlurMode.BODY, m.blurMode)
        assertEquals(1.0f, m.requiredBlurIntensity, 0.0001f)
        assertEquals(MaskShapeMode.SOFT_FEATHERED_BODY, m.maskShapeMode)
        assertTrue(m.isSessionLocked)

        // Static freeze keeps zero velocity; equal-bounds A/B coordinator preserves exact RectF.
        val frozen = engine.refineAndFilterMasks(listOf(revealingRegion), PersonFilter.MEN_ONLY, nowMs = 1_060L, isStaticFrame = true)
        assertTrue(frozen.first().isStaticFrozen)
        assertEquals(0f, frozen.first().velocityX, 0.0001f)
        assertEquals(0f, frozen.first().velocityY, 0.0001f)

        val coord = PredictiveLayerABCoordinator()
        val ab = coord.step("501", frozen.first().targetNormBounds, 0.95f, 1_060L, 4L, isOverrideLingerieBody = true)!!
        assertEquals(ab.unifiedBounds, ab.layerABounds)
        assertEquals(ab.unifiedBounds, ab.layerBBounds)
    }
}
