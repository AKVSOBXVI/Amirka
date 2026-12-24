package com.example

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PointF
import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.ai.BlurRenderer
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.DetectionMaskResult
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

        val guarded = FocusedGenderBlurEngine.normalizeRegionIfNeeded(
            rect = closeNorm,
            isAlreadyNormalized = true,
            sourceWidthPx = 1080,
            sourceHeightPx = 1920
        )
        assertEquals(0.10f, guarded.left, 0.001f)
        assertEquals(0.60f, guarded.right, 0.001f)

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

        val f1 = engine.updateTrackGender(trackingId = 10, rawFemaleProb = 0.70f, beardMustacheScore = 0f, nowMs = 1_000L)
        assertFalse(f1.isConfirmed)
        val f2 = engine.updateTrackGender(trackingId = 10, rawFemaleProb = 0.72f, beardMustacheScore = 0f, nowMs = 1_030L)
        assertTrue(f2.isConfirmed)
        assertEquals(DetectedGender.FEMALE, f2.gender)

        val noisy = engine.updateTrackGender(trackingId = 10, rawFemaleProb = 0.22f, beardMustacheScore = 0f, nowMs = 1_060L)
        assertTrue(noisy.flipBlockedByHysteresis)
        assertEquals(DetectedGender.FEMALE, noisy.gender)

        val m1 = engine.updateTrackGender(trackingId = 20, rawFemaleProb = 0.16f, beardMustacheScore = 0f, nowMs = 1_000L)
        assertTrue(m1.isConfirmed)
        assertEquals(DetectedGender.MALE, m1.gender)

        val bm = engine.updateTrackGender(trackingId = 30, rawFemaleProb = 0.58f, beardMustacheScore = 0.55f, nowMs = 1_000L)
        assertTrue(bm.isConfirmed)
        assertEquals(DetectedGender.MALE, bm.gender)
        val bmFlicker = engine.updateTrackGender(trackingId = 30, rawFemaleProb = 0.70f, beardMustacheScore = 0.55f, nowMs = 1_030L)
        assertEquals(DetectedGender.MALE, bmFlicker.gender)
        assertTrue(bmFlicker.flipBlockedByHysteresis)
    }

    @Test
    fun `refineAndFilterMasks supports WOMEN_ONLY MEN_ONLY and WOMEN_AND_MEN`() {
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
        assertEquals(BlurMode.EYES, womenMasks.first().blurMode)
        assertTrue(womenMasks.first().targetNormBounds.width() < womenMasks.first().fullFaceNormBounds.width())

        val menMasks = engine.refineAndFilterMasks(regions, PersonFilter.MEN_ONLY, BlurTarget.FULL_FACE, nowMs = 2_030L)
        assertEquals(listOf(2), menMasks.map { it.trackingId })
        assertEquals(BlurMode.FACE, menMasks.first().blurMode)

        val allMasks = engine.refineAndFilterMasks(regions, PersonFilter.WOMEN_AND_MEN, BlurTarget.FULL_FACE, nowMs = 2_060L)
        assertEquals(setOf(1, 2), allMasks.map { it.trackingId }.toSet())
    }

    @Test
    fun `OVERRIDE_LINGERIE_BODY forces BlurMode BODY and 1_0 heavy blur even in MEN_ONLY and survives 60-minute lock`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 2
        )
        val t0 = 10_000L
        val revealingWoman = DetectedFaceRegion(
            trackingId = 77,
            bounds = RectF(0.35f, 0.10f, 0.55f, 0.30f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.91f,
            beardMustacheScore = 0f,
            isRevealingBodyOverride = true
        )

        // Even under MEN_ONLY + EYES_ONLY, revealing woman is forced to FULL BODY with intensity 1.0f immediately!
        val first = engine.refineAndFilterMasks(
            regions = listOf(revealingWoman),
            personFilter = PersonFilter.MEN_ONLY,
            blurTarget = BlurTarget.EYES_ONLY,
            nowMs = t0
        )
        assertEquals(1, first.size)
        val mask = first.first()
        assertTrue(mask.isOverrideLingerieBody)
        assertEquals(BlurMode.BODY, mask.blurMode)
        assertEquals(FocusedGenderBlurEngine.OVERRIDE_HEAVY_BLUR_INTENSITY, mask.requiredBlurIntensity, 0.001f)
        assertTrue("Body mask must expand far beyond face bounds", mask.targetNormBounds.height() > mask.fullFaceNormBounds.height() * 2.0f)
        assertTrue(mask.isSessionLocked)
        assertTrue(engine.isTrackOverrideLocked(77, t0))

        // 59 minutes later, even if detector drops flag and changes ID slightly overlapping, lock + TrackID + BODY override remain!
        val t59Min = t0 + 59L * 60L * 1_000L
        val reappeared = DetectedFaceRegion(
            trackingId = 205, // new detector ID
            bounds = RectF(0.36f, 0.11f, 0.56f, 0.31f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.88f,
            beardMustacheScore = 0f,
            isRevealingBodyOverride = false
        )
        val persisted = engine.refineAndFilterMasks(
            regions = listOf(reappeared),
            personFilter = PersonFilter.MEN_ONLY,
            blurTarget = BlurTarget.EYES_ONLY,
            nowMs = t59Min
        )
        assertEquals(1, persisted.size)
        assertEquals("Original TrackID must be preserved via spatial re-association", 77, persisted.first().trackingId)
        assertTrue("OVERRIDE_LINGERIE_BODY must remain latched inside 60-min lock", persisted.first().isOverrideLingerieBody)
        assertEquals(BlurMode.BODY, persisted.first().blurMode)
        assertEquals(1.0f, persisted.first().requiredBlurIntensity, 0.001f)

        // Past 60 minutes without sightings -> session lock expires cleanly.
        val t61Min = t59Min + FocusedGenderBlurEngine.SESSION_LOCK_RETENTION_MS + 1_000L
        assertFalse(engine.isTrackOverrideLocked(77, t61Min))
        assertEquals(0L, engine.getLockRemainingMs(77, t61Min))
    }

    @Test
    fun `static image freezes mask with zero jitter while moving subject updates position and velocity`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val frame1 = engine.refineAndFilterMasks(
            regions = listOf(
                DetectedFaceRegion(
                    trackingId = 55,
                    bounds = RectF(0.20f, 0.20f, 0.40f, 0.40f),
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.90f
                )
            ),
            personFilter = PersonFilter.WOMEN_ONLY,
            nowMs = 1_000L
        ).first()

        // Tiny sub-deadzone jitter on a still photo -> mask stays frozen verbatim with zero velocity.
        val frame2Jitter = engine.refineAndFilterMasks(
            regions = listOf(
                DetectedFaceRegion(
                    trackingId = 55,
                    bounds = RectF(0.203f, 0.202f, 0.403f, 0.402f),
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.90f
                )
            ),
            personFilter = PersonFilter.WOMEN_ONLY,
            nowMs = 1_033L
        ).first()
        assertTrue(frame2Jitter.isStaticFrozen)
        assertEquals(frame1.targetNormBounds.left, frame2Jitter.targetNormBounds.left, 0.0001f)
        assertEquals(frame1.targetNormBounds.top, frame2Jitter.targetNormBounds.top, 0.0001f)
        assertEquals(0f, frame2Jitter.velocityX, 0.0001f)

        // Real movement -> mask smoothly tracks right with positive velocity and same TrackID.
        val frame3Moved = engine.refineAndFilterMasks(
            regions = listOf(
                DetectedFaceRegion(
                    trackingId = 55,
                    bounds = RectF(0.32f, 0.22f, 0.52f, 0.42f),
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.90f
                )
            ),
            personFilter = PersonFilter.WOMEN_ONLY,
            nowMs = 1_100L
        ).first()
        assertFalse(frame3Moved.isStaticFrozen)
        assertEquals(55, frame3Moved.trackingId)
        assertTrue(frame3Moved.targetNormBounds.left > frame1.targetNormBounds.left + 0.08f)
        assertTrue(frame3Moved.velocityX > 0.2f)
    }

    @Test
    fun `direct torso pixel exposure detects textured skin torso and ignores flat solid wall`() {
        val w = 200
        val h = 400
        val facePx = RectF(65f, 30f, 135f, 100f)
        val bodyPx = RectF(20f, 20f, 180f, 380f)

        // Textured realistic warm skin torso (simulates shading across body).
        val skinBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val shade = ((x * 3 + y * 2) % 36) - 18
                val r = (222 + shade).coerceIn(0, 255)
                val g = (172 + shade).coerceIn(0, 255)
                val b = (138 + shade).coerceIn(0, 255)
                skinBmp.setPixel(x, y, Color.rgb(r, g, b))
            }
        }
        val skinResult = FocusedGenderBlurEngine.estimateTorsoSkinExposure(skinBmp, facePx, bodyPx)
        assertTrue("Expected high skin ratio, got ${skinResult.skinExposureRatio}", skinResult.skinExposureRatio > 0.85f)
        assertTrue("Expected revealing flag for textured exposed skin torso", skinResult.isRevealingByPixels)
        skinBmp.recycle()

        // Completely flat solid beige wall (stdDev == 0) must NOT false-trigger!
        val flatBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        flatBmp.eraseColor(Color.rgb(220, 174, 140))
        val flatResult = FocusedGenderBlurEngine.estimateTorsoSkinExposure(flatBmp, facePx, bodyPx)
        assertFalse("Flat solid wall must not false-trigger revealing override", flatResult.isRevealingByPixels)
        flatBmp.recycle()
    }

    @Test
    fun `BlurRenderer forces maximum 1_0 blur intensity for OVERRIDE_LINGERIE_BODY even with low manual slider`() {
        val dummyBmp = Bitmap.createBitmap(200, 300, Bitmap.Config.ARGB_8888)
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(RectF(20f, 20f, 160f, 260f)),
            personCoveragePercent = 40,
            detectedFacesCount = 1,
            processingTimeMs = 5L,
            faceRegions = listOf(
                DetectedFaceRegion(
                    trackingId = 9,
                    bounds = RectF(20f, 20f, 160f, 260f),
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.92f,
                    isFullBodyFallback = true,
                    isRevealingBodyOverride = true
                )
            )
        )
        val intensity = BlurRenderer.resolveEffectiveBlurIntensity(
            source = dummyBmp,
            detection = detection,
            target = BlurTarget.FULL_FACE,
            baseIntensity = 0.30f,
            aiAutoStrengthEnabled = false
        )
        assertEquals(1.0f, intensity, 0.001f)
        dummyBmp.recycle()
    }

    @Test
    fun `default session lock retention equals exactly 60 minutes`() {
        assertEquals(3_600_000L, FocusedGenderBlurEngine.SESSION_LOCK_RETENTION_MS)
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        engine.updateTrackGender(trackingId = 42, rawFemaleProb = 0.88f, beardMustacheScore = 0f, nowMs = 5_000L)
        assertEquals(FocusedGenderBlurEngine.SESSION_LOCK_RETENTION_MS, engine.getLockRemainingMs(42, 5_000L))
        assertTrue(engine.getActiveLockedTrackIds(5_000L + 59L * 60L * 1_000L).contains(42))
        assertFalse(engine.getActiveLockedTrackIds(5_000L + 60L * 60L * 1_000L + 1L).contains(42))
    }
}
