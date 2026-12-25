package com.example

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialAppearanceAnalyzer
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialStructureCues
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.ai.MaskShapeMode
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.ai.InputNormalizationMode
import com.example.ai.LiteRtGenderClassifier
import com.example.domain.model.BlurTarget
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
class GenderPipelineCalibrationTest {

    @Test
    fun `temperature scaling and unified RGB normalization work accurately for 0_1 and -1_1`() {
        // Channel normalization 0..1 and -1..1
        assertEquals(0f, LiteRtGenderClassifier.normalizeChannel(0, InputNormalizationMode.ZERO_TO_ONE), 0.0001f)
        assertEquals(1f, LiteRtGenderClassifier.normalizeChannel(255, InputNormalizationMode.ZERO_TO_ONE), 0.0001f)
        assertEquals(-1f, LiteRtGenderClassifier.normalizeChannel(0, InputNormalizationMode.MINUS_ONE_TO_ONE), 0.0001f)
        assertEquals(1f, LiteRtGenderClassifier.normalizeChannel(255, InputNormalizationMode.MINUS_ONE_TO_ONE), 0.0001f)

        // Logits [male=0.0, female=2.0] with T=1 vs T=2 (softens) vs T=0.5 (sharpens)
        val t1 = LiteRtGenderClassifier.applyTemperatureScaling(floatArrayOf(0f, 2f), temperature = 1.0f)!!
        val t2 = LiteRtGenderClassifier.applyTemperatureScaling(floatArrayOf(0f, 2f), temperature = 2.0f)!!
        val t05 = LiteRtGenderClassifier.applyTemperatureScaling(floatArrayOf(0f, 2f), temperature = 0.5f)!!
        assertEquals(1f, t1.first + t1.second, 0.0001f)
        assertEquals(1f, t2.first + t2.second, 0.0001f)
        assertEquals(1f, t05.first + t05.second, 0.0001f)
        assertTrue(t2.second < t1.second)
        assertTrue(t05.second > t1.second)

        // Reject invalid temperatures and malformed inputs
        assertNull(LiteRtGenderClassifier.applyTemperatureScaling(floatArrayOf(0f, 1f), temperature = 0f))
        assertNull(LiteRtGenderClassifier.applyTemperatureScaling(floatArrayOf(0f, Float.NaN), temperature = 1f))

        // Calibration JSON parsing (112x112 -1..1 RGB)
        val validJson = """
            {
              "inputSize": 112,
              "channelOrder": "RGB",
              "normalization": "minus_one_to_one",
              "temperature": 1.35,
              "maleIndex": 0,
              "femaleIndex": 1,
              "femaleDecisionThreshold": 0.61
            }
        """.trimIndent()
        val cal = LiteRtGenderClassifier.parseCalibrationJson(validJson)
        assertNotNull(cal)
        assertEquals(112, cal!!.inputSize)
        assertEquals(InputNormalizationMode.MINUS_ONE_TO_ONE, cal.normalization)
        assertEquals(1.35f, cal.temperature, 0.001f)
        assertEquals(0, cal.maleIndex)
        assertEquals(1, cal.femaleIndex)
        assertEquals(0.61f, cal.femaleDecisionThreshold, 0.001f)

        // Non-RGB or unsupported size rejected
        assertNull(LiteRtGenderClassifier.parseCalibrationJson("""{"channelOrder":"BGR","inputSize":112}"""))
        assertNull(LiteRtGenderClassifier.parseCalibrationJson("""{"channelOrder":"RGB","inputSize":99}"""))
        assertNull(LiteRtGenderClassifier.parseCalibrationJson("""not json"""))
    }

    @Test
    fun `MALE_PROFILE blocks WOMEN_ONLY except OVERRIDE_LINGERIE_BODY and FEMALE_PROFILE confirms WOMEN_ONLY`() {
        val maleProfileCues = FacialStructureCues(
            faceAspectRatio = 1.24f,
            jawToFaceWidthRatio = 0.90f,
            chinSharpnessRatio = 0.55f,
            browToEyeSpacingRatio = 0.060f,
            landmarksAvailable = true,
            browArchRatio = 0.04f,
            browRidgeProminenceHint = 0.72f,
            cheekFullnessRatio = 1.07f,
            noseToFaceRatio = 0.30f,
            shoulderToHipRatio = 1.28f
        )
        val maleEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(maleProfileCues, facialHairScore = 0.35f)
        assertTrue(maleEval.maleProfileMatched)
        assertFalse(maleEval.femaleProfileMatched)
        assertEquals(FacialAppearanceAnalyzer.MALE_PROFILE.name, maleEval.profileMatch)

        val femaleProfileCues = FacialStructureCues(
            faceAspectRatio = 1.32f,
            jawToFaceWidthRatio = 0.70f,
            chinSharpnessRatio = 0.32f,
            browToEyeSpacingRatio = 0.115f,
            landmarksAvailable = true,
            browArchRatio = 0.14f,
            browThicknessRatio = 0.036f,
            browRidgeProminenceHint = 0.25f,
            cheekFullnessRatio = 1.30f,
            noseToFaceRatio = 0.19f,
            shoulderToHipRatio = 0.98f,
            waistToHipRatio = 0.72f
        )
        val femaleEval = FacialAppearanceAnalyzer.evaluateEnsembleCues(femaleProfileCues, facialHairScore = 0.02f)
        assertTrue(femaleEval.femaleProfileMatched)
        assertFalse(femaleEval.maleProfileMatched)
        assertEquals(FacialAppearanceAnalyzer.FEMALE_PROFILE.name, femaleEval.profileMatch)

        // Under WOMEN_ONLY, engine strictly blocks a MALE_PROFILE face with beard >= 0.30f
        // even if femaleConfidence is temporarily high, unless OVERRIDE_LINGERIE_BODY is active.
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val beardedMaleRegion = DetectedFaceRegion(
            trackingId = 801,
            bounds = RectF(0.20f, 0.20f, 0.40f, 0.45f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.74f,
            beardMustacheScore = 0.35f
        )
        assertTrue(engine.refineAndFilterMasks(listOf(beardedMaleRegion), PersonFilter.WOMEN_ONLY).isEmpty())

        val overrideRegion = beardedMaleRegion.copy(trackingId = 802, isRevealingBodyOverride = true)
        val overrideMasks = engine.refineAndFilterMasks(listOf(overrideRegion), PersonFilter.WOMEN_ONLY)
        assertEquals(1, overrideMasks.size)
        assertEquals(BlurMode.BODY, overrideMasks.first().blurMode)
        assertEquals(1.0f, overrideMasks.first().requiredBlurIntensity, 0.0001f)
        assertEquals(MaskShapeMode.SOFT_FEATHERED_BODY, overrideMasks.first().maskShapeMode)
    }

    @Test
    fun `fixed crop margin alignment, soft feathered mask mode, and bounded temporary-miss prediction`() {
        assertEquals(1.24f, FocusedGenderBlurEngine.FIXED_CROP_MARGIN_FACTOR, 0.0001f)

        val src = Bitmap.createBitmap(240, 240, Bitmap.Config.ARGB_8888)
        val crop = FocusedGenderBlurEngine.alignFaceCrop(
            source = src,
            boundsPx = RectF(70f, 60f, 170f, 180f),
            rollDeg = 12f,
            yawDeg = 8f
        )
        assertNotNull(crop)
        assertEquals(crop!!.width, crop.height)
        crop.recycle()
        src.recycle()

        // Contour with >= 6 points selects SOFT_FEATHERED_CONTOUR; fewer selects SOFT_FEATHERED_OVAL; BODY selects SOFT_FEATHERED_BODY.
        val contour = List(8) { i -> PointF(0.30f + i * 0.01f, 0.25f + (i % 3) * 0.02f) }
        assertEquals(MaskShapeMode.SOFT_FEATHERED_CONTOUR, FocusedGenderBlurEngine.resolveMaskShapeMode(BlurMode.FACE, contour))
        assertEquals(MaskShapeMode.SOFT_FEATHERED_OVAL, FocusedGenderBlurEngine.resolveMaskShapeMode(BlurMode.FACE, emptyList()))
        assertEquals(MaskShapeMode.SOFT_FEATHERED_BODY, FocusedGenderBlurEngine.resolveMaskShapeMode(BlurMode.BODY, contour))

        // Static frozen track returns EXACT bounds with zero drift during temporary miss.
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val stationary = DetectedFaceRegion(
            trackingId = 90,
            bounds = RectF(0.25f, 0.20f, 0.45f, 0.45f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.90f
        )
        val s1 = engine.refineAndFilterMasks(listOf(stationary), PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_000L, isStaticFrame = true)
        val s2 = engine.refineAndFilterMasks(listOf(stationary), PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_050L, isStaticFrame = true)
        assertEquals(1, s1.size)
        assertTrue(s2.first().isStaticFrozen)
        assertEquals(0f, s2.first().velocityX, 0.0001f)
        assertEquals(0f, s2.first().velocityY, 0.0001f)
        val frozenPredicted = engine.predictBoundsForTemporaryMiss(90, nowMs = 1_120L)!!
        assertEquals(s2.first().fullFaceNormBounds, frozenPredicted)

        // Moving track extrapolates bounded (vx, vy) capped to MAX_TEMP_MISS_SHIFT_NORM.
        val movingEngine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val moving1 = DetectedFaceRegion(91, RectF(0.20f, 0.20f, 0.40f, 0.45f), gender = DetectedGender.FEMALE, femaleConfidence = 0.90f)
        val moving2 = moving1.copy(bounds = RectF(0.26f, 0.20f, 0.46f, 0.45f))
        movingEngine.refineAndFilterMasks(listOf(moving1), PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_000L)
        val m2 = movingEngine.refineAndFilterMasks(listOf(moving2), PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_050L)
        assertFalse(m2.first().isStaticFrozen)
        assertTrue(m2.first().velocityX > 0f)
        val predictedMove = movingEngine.predictBoundsForTemporaryMiss(91, nowMs = 1_110L, maxPredictMs = 120L)!!
        val shiftX = predictedMove.left - m2.first().fullFaceNormBounds.left
        assertTrue(shiftX > 0f)
        assertTrue(shiftX <= FocusedGenderBlurEngine.MAX_TEMP_MISS_SHIFT_NORM + 0.0001f)
    }
}
