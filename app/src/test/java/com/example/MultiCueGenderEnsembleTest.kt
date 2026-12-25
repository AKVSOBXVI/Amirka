package com.example

import com.aistudio.ghaddalbasar.khfpzm.ai.FacialAppearanceAnalyzer
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialStructureCues
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.example.domain.model.DetectedGender
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class MultiCueGenderEnsembleTest {

    private fun femaleEnsembleCues() = FacialStructureCues(
        faceAspectRatio = 1.32f,
        jawToFaceWidthRatio = 0.70f,
        chinSharpnessRatio = 0.31f,
        browToEyeSpacingRatio = 0.115f,
        landmarksAvailable = true,
        browArchRatio = 0.14f,
        browThicknessRatio = 0.038f,
        browRidgeProminenceHint = 0.25f,
        cheekFullnessRatio = 1.36f,
        noseToFaceRatio = 0.21f,
        shoulderToHipRatio = 0.98f,
        waistToHipRatio = 0.72f
    )

    private fun maleEnsembleCues() = FacialStructureCues(
        faceAspectRatio = 1.24f,
        jawToFaceWidthRatio = 0.91f,
        chinSharpnessRatio = 0.56f,
        browToEyeSpacingRatio = 0.058f,
        landmarksAvailable = true,
        browArchRatio = 0.04f,
        browThicknessRatio = 0.070f,
        browRidgeProminenceHint = 0.74f,
        cheekFullnessRatio = 1.05f,
        noseToFaceRatio = 0.32f,
        shoulderToHipRatio = 1.34f,
        waistToHipRatio = 0.91f
    )

    private fun neutralCues() = FacialStructureCues(
        faceAspectRatio = 1.28f,
        jawToFaceWidthRatio = 0.80f,
        chinSharpnessRatio = 0.43f,
        browToEyeSpacingRatio = 0.084f,
        landmarksAvailable = true
    )

    @Test
    fun `co-occurring female and male ensembles push probabilities cleanly in expected directions`() {
        val femEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(
            cues = femaleEnsembleCues(),
            facialHairScore = 0.05f
        )
        assertTrue(femEval.coOccurrenceConfirmed)
        assertTrue(femEval.femaleCueCount >= 4)
        assertTrue(femEval.netProbabilityDelta > 0.06f)

        val femReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.58f,
            hasModelScore = true,
            structureCues = femaleEnsembleCues(),
            facialHairScore = 0.05f
        )
        assertEquals(DetectedGender.FEMALE, femReport.predictedGender)
        assertTrue(femReport.femaleProbability > 0.65f)

        val maleEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(
            cues = maleEnsembleCues(),
            facialHairScore = 0.62f
        )
        assertTrue(maleEval.coOccurrenceConfirmed)
        assertTrue(maleEval.maleCueCount >= 4)
        assertTrue(maleEval.netProbabilityDelta < -0.14f)

        val maleReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.44f,
            hasModelScore = true,
            structureCues = maleEnsembleCues(),
            facialHairScore = 0.62f
        )
        assertEquals(DetectedGender.MALE, maleReport.predictedGender)
        assertTrue(maleReport.maleProbability > 0.72f)
    }

    @Test
    fun `single trait contributes directly and clean-shaven neutral face adds zero female bias`() {
        val singleBodyOnly = neutralCues().copy(shoulderToHipRatio = 0.98f)
        val singleEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(
            cues = singleBodyOnly,
            facialHairScore = 0f
        )
        assertTrue(singleEval.coOccurrenceConfirmed)
        assertTrue(singleEval.netProbabilityDelta > 0f)

        val cleanShavenNeutral = FacialAppearanceAnalyzer.evaluateEnsembleCues(
            cues = neutralCues(),
            facialHairScore = 0f
        )
        assertEquals(0f, cleanShavenNeutral.netProbabilityDelta, 0.0001f)
    }

    @Test
    fun `lighting and shadow flags do not suppress facial hair or shape cues`() {
        val shadowed = FacialAppearanceAnalyzer.evaluateEnsembleCues(
            cues = maleEnsembleCues(),
            facialHairScore = 0.78f,
            lightingSkewed = true,
            shadowLikely = true
        )
        val clean = FacialAppearanceAnalyzer.evaluateEnsembleCues(
            cues = maleEnsembleCues(),
            facialHairScore = 0.78f,
            lightingSkewed = false,
            shadowLikely = false
        )
        assertEquals(clean.verifiedFacialHairScore, shadowed.verifiedFacialHairScore, 0.0001f)
        assertEquals(clean.netProbabilityDelta, shadowed.netProbabilityDelta, 0.0001f)
    }

    @Test
    fun `side angles do not damp ensemble weight or block female vs male decision`() {
        val frontal = FacialAppearanceAnalyzer.evaluateEnsembleCues(femaleEnsembleCues(), facialHairScore = 0f, yawDeg = 0f)
        val angled = FacialAppearanceAnalyzer.evaluateEnsembleCues(femaleEnsembleCues(), facialHairScore = 0f, yawDeg = 32f)
        assertEquals(frontal.netProbabilityDelta, angled.netProbabilityDelta, 0.0001f)

        val extremeReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.85f,
            hasModelScore = true,
            structureCues = femaleEnsembleCues(),
            facialHairScore = 0f,
            yawDeg = 42f
        )
        assertEquals(DetectedGender.FEMALE, extremeReport.predictedGender)
        assertFalse(extremeReport.isUncertain)
    }

    @Test
    fun `child score does not damp ensemble EMA alpha or block female vs male decision`() {
        val adultEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(femaleEnsembleCues(), facialHairScore = 0f, childScore = 0f)
        val childEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(femaleEnsembleCues(), facialHairScore = 0f, childScore = 0.85f)
        assertFalse(childEval.isJuvenileCautious)
        assertEquals(adultEval.netProbabilityDelta, childEval.netProbabilityDelta, 0.0001f)

        val childReport = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.72f,
            hasModelScore = true,
            structureCues = femaleEnsembleCues(),
            facialHairScore = 0f,
            childScore = 0.85f
        )
        assertFalse(childReport.isJuvenileCautious)
        assertEquals(DetectedGender.FEMALE, childReport.predictedGender)

        val adultAlpha = FocusedGenderBlurEngine.resolveAdaptiveEmaAlpha(0.38f, 0.16f, 0f, false, isJuvenile = false)
        val childAlpha = FocusedGenderBlurEngine.resolveAdaptiveEmaAlpha(0.38f, 0.16f, 0f, false, isJuvenile = true)
        assertEquals(adultAlpha, childAlpha, 0.0001f)

        val engine = FocusedGenderBlurEngine(context = null, genderClassifier = null, ownsClassifier = false)
        val juvenileVote = engine.updateTrackGender(
            trackingId = 55,
            rawFemaleProb = 0.70f,
            beardMustacheScore = 0f,
            childScore = 0.85f,
            nowMs = 1_000L
        )
        assertTrue(juvenileVote.isConfirmed)
        assertEquals(DetectedGender.FEMALE, juvenileVote.gender)
    }
}
