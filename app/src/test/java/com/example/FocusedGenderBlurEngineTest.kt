package com.example

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PointF
import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurTarget
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class FocusedGenderBlurEngineTest {

    @Test
    fun `normalizeBoundsOnce avoids double division for close and distant faces`() {
        val closePx = RectF(108f, 192f, 648f, 1152f)
        val closeNorm = FocusedGenderBlurEngine.normalizeBoundsOnce(closePx, 1080, 1920)
        assertEquals(0.10f, closeNorm.left, 0.001f)
        assertEquals(0.10f, closeNorm.top, 0.001f)
        assertEquals(0.60f, closeNorm.right, 0.001f)
        assertEquals(0.60f, closeNorm.bottom, 0.001f)

        // Calling normalizeRegionIfNeeded with isAlreadyNormalized = true must NOT divide again!
        val guarded = FocusedGenderBlurEngine.normalizeRegionIfNeeded(
            rect = closeNorm,
            isAlreadyNormalized = true,
            sourceWidthPx = 1080,
            sourceHeightPx = 1920
        )
        assertEquals(0.10f, guarded.left, 0.001f)
        assertEquals(0.60f, guarded.right, 0.001f)

        // Distant small face stays accurately scaled.
        val distantPx = RectF(500f, 300f, 554f, 376f)
        val distantNorm = FocusedGenderBlurEngine.normalizeBoundsOnce(distantPx, 1080, 1920)
        assertEquals(0.05f, distantNorm.width(), 0.002f)
        assertEquals(0.0396f, distantNorm.height(), 0.002f)
    }

    @Test
    fun `pose alignment computes roll angle and produces upright square crop for tilted and yawed face`() {
        val roll = FocusedGenderBlurEngine.resolveEyeRollAngleDeg(
            leftEye = PointF(100f, 100f),
            rightEye = PointF(200f, 120f),
            fallbackEulerZ = 0f
        )
        assertTrue("Expected positive tilt angle around +11.3 deg, got $roll", roll in 10f..13f)

        val fallbackRoll = FocusedGenderBlurEngine.resolveEyeRollAngleDeg(null, null, -14.5f)
        assertEquals(-14.5f, fallbackRoll, 0.001f)

        val source = Bitmap.createBitmap(400, 400, Bitmap.Config.ARGB_8888)
        source.eraseColor(Color.LTGRAY)
        val crop = FocusedGenderBlurEngine.alignFaceCrop(
            source = source,
            boundsPx = RectF(120f, 110f, 260f, 270f),
            rollDeg = roll,
            yawDeg = 28f
        )
        assertNotNull(crop)
        assertEquals(crop!!.width, crop.height)
        assertTrue(crop.width >= 32)
        crop.recycle()
        source.recycle()
    }

    @Test
    fun `facial features mask stays tightly inside full face bounds`() {
        val faceBounds = RectF(0.20f, 0.20f, 0.60f, 0.70f)
        val inner = FocusedGenderBlurEngine.extractFacialFeaturesMask(
            faceNormBounds = faceBounds,
            contour = emptyList(),
            leftEye = PointF(0.32f, 0.36f),
            rightEye = PointF(0.48f, 0.36f)
        )
        assertTrue(inner.left > faceBounds.left)
        assertTrue(inner.right < faceBounds.right)
        assertTrue(inner.top >= faceBounds.top)
        assertTrue(inner.bottom < faceBounds.bottom)
        assertTrue(inner.width() < faceBounds.width())
        assertTrue(inner.height() < faceBounds.height())
    }

    @Test
    fun `EMA stability and anti-flip hysteresis prevent single-frame reversal while respecting beard cue`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 2,
            flipConfirmFrames = 3
        )

        // Frame 1 & 2: consistent female classification -> confirmed FEMALE.
        val f1 = engine.updateTrackGender(trackingId = 10, rawFemaleProb = 0.70f, beardMustacheScore = 0f, nowMs = 1_000L)
        assertFalse(f1.isConfirmed)
        val f2 = engine.updateTrackGender(trackingId = 10, rawFemaleProb = 0.72f, beardMustacheScore = 0f, nowMs = 1_030L)
        assertTrue(f2.isConfirmed)
        assertEquals(DetectedGender.FEMALE, f2.gender)

        // Single noisy male frame MUST be blocked by anti-flip hysteresis!
        val noisy = engine.updateTrackGender(trackingId = 10, rawFemaleProb = 0.22f, beardMustacheScore = 0f, nowMs = 1_060L)
        assertTrue(noisy.flipBlockedByHysteresis)
        assertEquals(DetectedGender.FEMALE, noisy.gender)

        // Clean-shaven man (beard = 0f) still confirms cleanly as MALE via visual probability.
        val m1 = engine.updateTrackGender(trackingId = 20, rawFemaleProb = 0.16f, beardMustacheScore = 0f, nowMs = 1_000L)
        assertTrue(m1.isConfirmed)
        assertEquals(DetectedGender.MALE, m1.gender)

        // Bearded male stays MALE even on borderline female flicker.
        val bm = engine.updateTrackGender(trackingId = 30, rawFemaleProb = 0.58f, beardMustacheScore = 0.55f, nowMs = 1_000L)
        assertTrue(bm.isConfirmed)
        assertEquals(DetectedGender.MALE, bm.gender)
        val bmFlicker = engine.updateTrackGender(trackingId = 30, rawFemaleProb = 0.70f, beardMustacheScore = 0.55f, nowMs = 1_030L)
        assertEquals(DetectedGender.MALE, bmFlicker.gender)
        assertTrue(bmFlicker.flipBlockedByHysteresis)
    }

    @Test
    fun `refineAndFilterMasks emits strictly matching gender masks for WOMEN_ONLY and MEN_ONLY`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val regions = listOf(
            DetectedFaceRegion(
                trackingId = 1,
                bounds = RectF(0.10f, 0.20f, 0.30f, 0.45f),
                leftEyeCenter = PointF(0.16f, 0.28f),
                rightEyeCenter = PointF(0.24f, 0.28f),
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.85f,
                beardMustacheScore = 0f
            ),
            DetectedFaceRegion(
                trackingId = 2,
                bounds = RectF(0.55f, 0.20f, 0.75f, 0.45f),
                leftEyeCenter = PointF(0.61f, 0.28f),
                rightEyeCenter = PointF(0.69f, 0.28f),
                gender = DetectedGender.MALE,
                femaleConfidence = 0.14f,
                beardMustacheScore = 0.50f
            ),
            DetectedFaceRegion(
                trackingId = 3,
                bounds = RectF(0.35f, 0.55f, 0.50f, 0.75f),
                gender = DetectedGender.UNKNOWN,
                femaleConfidence = 0.50f,
                beardMustacheScore = 0f
            )
        )

        val womenMasks = engine.refineAndFilterMasks(regions, PersonFilter.WOMEN_ONLY, BlurTarget.EYES_ONLY, nowMs = 2_000L)
        assertEquals(listOf(1), womenMasks.map { it.trackingId })
        assertEquals(DetectedGender.FEMALE, womenMasks.first().gender)
        assertTrue(womenMasks.first().targetNormBounds.width() < womenMasks.first().fullFaceNormBounds.width())

        val menMasks = engine.refineAndFilterMasks(regions, PersonFilter.MEN_ONLY, BlurTarget.FULL_FACE, nowMs = 2_030L)
        assertEquals(listOf(2), menMasks.map { it.trackingId })
        assertEquals(DetectedGender.MALE, menMasks.first().gender)
        assertEquals(menMasks.first().fullFaceNormBounds.width(), menMasks.first().targetNormBounds.width(), 0.001f)
    }

    @Test
    fun `track expiry clears short-lived local state without 60-minute lock`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 2,
            trackExpiryMs = 5_000L
        )
        engine.updateTrackGender(trackingId = 99, rawFemaleProb = 0.85f, beardMustacheScore = 0f, nowMs = 1_000L)
        // After trackExpiryMs elapses, state expires cleanly (no 60-minute lock inside FocusedGenderBlurEngine).
        val afterExpiry = engine.refineAndFilterMasks(
            regions = listOf(
                DetectedFaceRegion(
                    trackingId = 99,
                    bounds = RectF(0.20f, 0.20f, 0.40f, 0.45f),
                    gender = DetectedGender.UNKNOWN,
                    femaleConfidence = 0.62f,
                    beardMustacheScore = 0f
                )
            ),
            personFilter = PersonFilter.WOMEN_ONLY,
            nowMs = 10_000L
        )
        assertTrue("Expired track should start fresh and require confirmation", afterExpiry.isEmpty())
    }
}
