package com.example

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.Rect
import android.graphics.RectF
import androidx.test.core.app.ApplicationProvider
import com.example.ai.AnimalExclusionFilter
import com.example.ai.BlurRenderer
import com.example.ai.FaceMaskShape
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.GenderPrediction
import com.example.ai.HaloMotionTracker
import com.example.ai.PersonDetectorEngine
import com.example.ai.PersonMotionTracker
import com.example.ai.SceneChangeType
import com.example.ai.SubjectLabelScore
import com.example.ai.TrackedGenderState
import com.example.ai.TrackedPersonRegion
import com.example.data.ProtectedAppsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.service.ShieldOverlayRenderer
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class PersonTrackingAndBlurTest {

    @Test
    fun motionTrackerTracksMovingPersonAndPredictsLeadBounds() {
        val tracker = PersonMotionTracker(maxMissedFrames = 2, holdGracePeriodMs = 520L)

        val frame1 = tracker.update(listOf(RectF(0.20f, 0.20f, 0.40f, 0.70f)), nowElapsedMs = 1000L)
        assertEquals(1, frame1.size)
        val initialId = frame1.first().trackId

        // Person moves right by +0.10
        val frame2 = tracker.update(listOf(RectF(0.30f, 0.20f, 0.50f, 0.70f)), nowElapsedMs = 1120L)
        assertEquals(1, frame2.size)
        assertEquals(initialId, frame2.first().trackId)
        assertTrue(frame2.first().velocityX > 0f)
        val predicted = frame2.first().predictedBounds()
        assertTrue(predicted.right > 0.50f)
        // Expanded 18% pad keeps left edge padded as well
        assertTrue(predicted.left < 0.30f)

        // Brief occlusion/miss within holdGracePeriodMs should keep track alive
        val frame3 = tracker.update(emptyList(), nowElapsedMs = 1520L)
        assertEquals(1, frame3.size)
        assertEquals(initialId, frame3.first().trackId)
    }

    @Test
    fun motionTrackerHoldsRegionFor520msGracePeriodEvenAfterSingleFrameDrop() {
        val tracker = PersonMotionTracker(maxMissedFrames = 1, holdGracePeriodMs = 520L)
        val seen = tracker.update(listOf(RectF(0.30f, 0.25f, 0.60f, 0.75f)), nowElapsedMs = 2000L)
        assertEquals(1, seen.size)

        // Two missed detections inside 520ms window (< 2520ms) remain locked via hold grace period
        val miss1 = tracker.update(emptyList(), nowElapsedMs = 2150L)
        assertEquals(1, miss1.size)

        val miss2 = tracker.update(emptyList(), nowElapsedMs = 2400L)
        assertEquals(1, miss2.size)

        // Once both maxMissedFrames AND 520ms grace period expire, track is cleanly dropped
        val expired = tracker.update(emptyList(), nowElapsedMs = 2600L)
        assertEquals(0, expired.size)
    }

    @Test
    fun motionTrackerContinuouslyFollowsFastMovingWomanAcrossScreenWithoutDropping() {
        val tracker = PersonMotionTracker(maxMissedFrames = 10, holdGracePeriodMs = 1000L)
        val start = tracker.update(listOf(RectF(0.10f, 0.20f, 0.30f, 0.65f)), nowElapsedMs = 1000L)
        val trackId = start.first().trackId

        // Rapid lateral movement across the frame + brief sideways drop (250ms) + reappearance
        val step1 = tracker.update(listOf(RectF(0.32f, 0.22f, 0.52f, 0.67f)), nowElapsedMs = 1095L)
        assertEquals(trackId, step1.first().trackId)

        val briefMiss1 = tracker.update(emptyList(), nowElapsedMs = 1190L)
        assertEquals(1, briefMiss1.size)
        assertEquals(trackId, briefMiss1.first().trackId)

        val briefMiss2 = tracker.update(emptyList(), nowElapsedMs = 1380L)
        assertEquals(1, briefMiss2.size)
        assertEquals(trackId, briefMiss2.first().trackId)

        val step2 = tracker.update(listOf(RectF(0.56f, 0.24f, 0.76f, 0.69f)), nowElapsedMs = 1475L)
        assertEquals(1, step2.size)
        assertEquals(trackId, step2.first().trackId)
        assertEquals(0.56f, step2.first().bounds.left, 0.001f)
    }

    @Test
    fun motionTrackerDefaultHoldsSingleFaceAcrossFullOneSecondDrop() {
        val tracker = PersonMotionTracker()
        val seen = tracker.update(listOf(RectF(0.35f, 0.25f, 0.65f, 0.65f)), nowElapsedMs = 5000L)
        assertEquals(1, seen.size)
        val id = seen.first().trackId

        // Temporary drops up to 950ms must keep the single face continuously locked
        val heldAt500ms = tracker.update(emptyList(), nowElapsedMs = 5500L)
        assertEquals(1, heldAt500ms.size)
        assertEquals(id, heldAt500ms.first().trackId)

        val heldAt950ms = tracker.update(emptyList(), nowElapsedMs = 5950L)
        assertEquals(1, heldAt950ms.size)
        assertEquals(id, heldAt950ms.first().trackId)
    }

    @Test
    fun shieldOverlayRendererProducesFeatheredOvalWithZeroSquareCorners() {
        val w = 200
        val h = 200
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val blurredBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(40, 120, 95))
        }
        val rect = RectF(40f, 40f, 160f, 160f)

        ShieldOverlayRenderer.drawBlurredRegion(
            canvas = canvas,
            rect = rect,
            viewW = w.toFloat(),
            viewH = h.toFloat(),
            blurredBmp = blurredBmp,
            baseColor = Color.rgb(18, 28, 30),
            centerAlpha = 236,
            bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
            maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
            },
            fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG),
            srcRect = Rect(),
            gradMatrix = Matrix()
        )

        // Center of oval must be fully opaque blur
        val centerAlpha = Color.alpha(output.getPixel(100, 100))
        assertTrue("Center blur should be opaque, alpha=$centerAlpha", centerAlpha >= 245)

        // All 4 corners inside rect MUST be 100% transparent (no square corner artifacts!)
        assertEquals(0, Color.alpha(output.getPixel(41, 41)))
        assertEquals(0, Color.alpha(output.getPixel(159, 41)))
        assertEquals(0, Color.alpha(output.getPixel(41, 159)))
        assertEquals(0, Color.alpha(output.getPixel(159, 159)))
        // Outer rect mid-edges must also be transparent
        assertEquals(0, Color.alpha(output.getPixel(40, 100)))
        assertEquals(0, Color.alpha(output.getPixel(160, 100)))
    }

    @Test
    fun shieldOverlayRendererHorizontalEyeStripHasSoftFeatheredEdgesAndZeroSquareCorners() {
        val w = 200
        val h = 200
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val blurredBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(40, 120, 95))
        }
        val rect = RectF(40f, 80f, 160f, 116f)

        ShieldOverlayRenderer.drawBlurredRegion(
            canvas = canvas,
            rect = rect,
            viewW = w.toFloat(),
            viewH = h.toFloat(),
            blurredBmp = blurredBmp,
            baseColor = Color.rgb(18, 28, 30),
            centerAlpha = 236,
            bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
            maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
            },
            fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG),
            srcRect = Rect(),
            gradMatrix = Matrix(),
            isHorizontalBand = true,
            angleDeg = 12f
        )

        // Center of the horizontal eye strip (eye bridge + pupils) must be opaque blur
        val centerAlpha = Color.alpha(output.getPixel(100, 98))
        assertTrue("Center horizontal strip should be opaque, alpha=$centerAlpha", centerAlpha >= 245)

        // Outer corners and perimeter outside the feathered band must remain completely transparent
        assertEquals(0, Color.alpha(output.getPixel(35, 72)))
        assertEquals(0, Color.alpha(output.getPixel(165, 72)))
        assertEquals(0, Color.alpha(output.getPixel(35, 124)))
        assertEquals(0, Color.alpha(output.getPixel(165, 124)))
    }

    @Test
    fun motionTrackerFollowsRapidLeftRightHorizontalMovementWithoutDropping() {
        val tracker = PersonMotionTracker()

        // Start left -> fast move right -> brief sideways miss -> reverse back left
        val f1 = tracker.update(listOf(RectF(0.12f, 0.34f, 0.30f, 0.44f)), nowElapsedMs = 1000L)
        assertEquals(1, f1.size)
        val trackId = f1.first().trackId

        val f2 = tracker.update(listOf(RectF(0.38f, 0.34f, 0.56f, 0.44f)), nowElapsedMs = 1050L)
        assertEquals(1, f2.size)
        assertEquals(trackId, f2.first().trackId)
        assertTrue("Moving right should produce positive velocityX", f2.first().velocityX > 0f)
        assertEquals(0.38f, f2.first().bounds.left, 0.001f)

        // Brief sideways head turn miss (within default 1200ms hold)
        val miss = tracker.update(emptyList(), nowElapsedMs = 1250L)
        assertEquals(1, miss.size)
        assertEquals(trackId, miss.first().trackId)

        // Person reverses back left
        val f3 = tracker.update(listOf(RectF(0.20f, 0.35f, 0.38f, 0.45f)), nowElapsedMs = 1320L)
        assertEquals(1, f3.size)
        assertEquals(trackId, f3.first().trackId)
        assertEquals(0, f3.first().framesMissed)
        assertEquals(0.20f, f3.first().bounds.left, 0.001f)
    }

    @Test
    fun frameSceneAnalyzerOutsideRegionsIgnoresBlurMaskAndDetectsExteriorCuts() {
        val analyzer = FrameSceneAnalyzer(staticThreshold = 1.3f, sceneCutThreshold = 34.0f)
        val base = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(120, 120, 120))
        }
        val maskRegions = listOf(RectF(0.30f, 0.30f, 0.70f, 0.70f))

        // First call seeds outside signature
        assertEquals(SceneChangeType.MOTION, analyzer.analyzeOutsideRegions(base, maskRegions))
        // Identical frame stays STATIC
        assertEquals(SceneChangeType.STATIC, analyzer.analyzeOutsideRegions(base, maskRegions))

        // Change strictly INSIDE the masked region -> background outside remains STATIC
        val insideOnlyChange = base.copy(Bitmap.Config.ARGB_8888, true)
        Canvas(insideOnlyChange).drawRect(46f, 46f, 82f, 82f, Paint().apply { color = Color.BLACK })
        assertEquals(SceneChangeType.STATIC, analyzer.analyzeOutsideRegions(insideOnlyChange, maskRegions))

        // Sudden brightness cut outside the mask triggers SCENE_CUT immediately
        val exteriorCut = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(245, 245, 245))
        }
        assertEquals(SceneChangeType.SCENE_CUT, analyzer.analyzeOutsideRegions(exteriorCut, maskRegions))
    }

    @Test
    fun heavyGaussianBlurRadiusScalesUpTo120PxAndObscuresHighContrastFeatures() {
        assertEquals(28f, BlurRenderer.computeBlurRadiusPx(0.25f), 0.1f)
        assertEquals(120f, BlurRenderer.computeBlurRadiusPx(1.0f), 0.1f)
        assertTrue(BlurRenderer.computeBlurRadiusPx(0.8f) > BlurRenderer.computeBlurRadiusPx(0.4f))

        val width = 180
        val height = 180
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        canvas.drawColor(Color.rgb(235, 200, 175))
        // Draw crisp dark eyes/features inside face box [45..135, 35..145]
        canvas.drawCircle(72f, 75f, 8f, Paint().apply { color = Color.BLACK })
        canvas.drawCircle(108f, 75f, 8f, Paint().apply { color = Color.BLACK })
        canvas.drawRect(75f, 110f, 105f, 118f, Paint().apply { color = Color.rgb(120, 20, 20) })

        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(RectF(45f, 35f, 135f, 145f)),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 4L
        )

        val output = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 1.0f
        )

        // High contrast between dark pupil and adjacent bright cheek must be heavily crushed
        val blurredEye = output.getPixel(72, 75)
        val blurredCheek = output.getPixel(72, 92)
        val lumaDiff = kotlin.math.abs(Color.red(blurredEye) - Color.red(blurredCheek))
        assertTrue("Expected heavy Gaussian blur to crush eye contrast, diff=$lumaDiff", lumaDiff < 35)
    }

    @Test
    fun eyesOnlyBlurMasksEyesSoftlyWhileKeepingChinAndBackgroundClear() {
        val width = 160
        val height = 160
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        canvas.drawColor(Color.rgb(25, 130, 75))
        // Face color inside [40..120, 30..130]
        canvas.drawRect(40f, 30f, 120f, 130f, Paint().apply { color = Color.rgb(220, 180, 150) })

        val faceRegion = DetectedFaceRegion(
            trackingId = 7,
            bounds = RectF(40f, 30f, 120f, 130f),
            leftEyeCenter = PointF(64f, 64f),
            rightEyeCenter = PointF(96f, 64f),
            eyeWidth = 18f,
            eyeHeight = 10f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.92f
        )

        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 6L,
            faceRegions = listOf(faceRegion)
        )

        val output = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.FROSTED_SOLID,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.95f
        )

        // Eye centers and bridge between both eyes must form one continuous horizontal strip
        assertNotEquals(Color.rgb(220, 180, 150), output.getPixel(64, 64))
        assertNotEquals(Color.rgb(220, 180, 150), output.getPixel(80, 64))
        assertNotEquals(Color.rgb(220, 180, 150), output.getPixel(96, 64))
        // Lower chin/mouth area of the same face must stay completely clear
        assertEquals(Color.rgb(220, 180, 150), output.getPixel(80, 118))
        // Background untouched
        assertEquals(Color.rgb(25, 130, 75), output.getPixel(10, 10))
    }

    @Test
    fun fullFaceContourBlurFollowsNaturalOvalWithoutSquareCorners() {
        val width = 160
        val height = 160
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        canvas.drawColor(Color.rgb(210, 220, 230))

        // Oval face contour centered at (80, 80) with rx=30, ry=42
        val contour = (0 until 18).map { idx ->
            val angle = (2.0 * Math.PI * idx) / 18.0
            PointF(
                (80.0 + 30.0 * kotlin.math.cos(angle)).toFloat(),
                (80.0 + 42.0 * kotlin.math.sin(angle)).toFloat()
            )
        }
        val faceRegion = DetectedFaceRegion(
            trackingId = 3,
            bounds = RectF(50f, 38f, 110f, 122f),
            faceContour = contour,
            gender = DetectedGender.MALE,
            femaleConfidence = 0.1f
        )

        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 5L,
            faceRegions = listOf(faceRegion)
        )

        val output = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.FROSTED_SOLID,
            target = BlurTarget.FULL_FACE,
            intensity = 0.95f
        )

        // Center of face must be blurred
        assertNotEquals(Color.rgb(210, 220, 230), output.getPixel(80, 80))
        // Far outer corners well outside oval must remain untouched (no square/box blur)
        assertEquals(Color.rgb(210, 220, 230), output.getPixel(15, 15))
        assertEquals(Color.rgb(210, 220, 230), output.getPixel(145, 145))
    }

    @Test
    fun personFilterSelectsOnlyTargetedGender() {
        val woman = DetectedFaceRegion(1, RectF(0f, 0f, 50f, 50f), gender = DetectedGender.FEMALE, femaleConfidence = 0.94f)
        val man = DetectedFaceRegion(2, RectF(60f, 0f, 110f, 50f), gender = DetectedGender.MALE, femaleConfidence = 0.08f)
        val both = listOf(woman, man)

        val womenOnly = PersonDetectorEngine.filterFacesByPersonFilter(both, PersonFilter.WOMEN_ONLY)
        assertEquals(1, womenOnly.size)
        assertEquals(1, womenOnly.first().trackingId)

        val menOnly = PersonDetectorEngine.filterFacesByPersonFilter(both, PersonFilter.MEN_ONLY)
        assertEquals(1, menOnly.size)
        assertEquals(2, menOnly.first().trackingId)

        val womenAndMen = PersonDetectorEngine.filterFacesByPersonFilter(both, PersonFilter.WOMEN_AND_MEN)
        assertEquals(2, womenAndMen.size)
    }

    @Test
    fun genderClassificationHysteresisPreventsFlickeringBetweenMenAndWomen() {
        val frame1 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.84f, hasModelScore = true)
        )
        assertEquals(DetectedGender.FEMALE, frame1.latchedGender)

        // Momentary borderline angled frame (0.49f) must NOT flip latched FEMALE to MALE or UNKNOWN
        val frame2 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = frame1,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.49f, hasModelScore = true)
        )
        assertEquals(DetectedGender.FEMALE, frame2.latchedGender)

        // Failed single crop must preserve the previous track gender lock
        val frame3 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = frame2,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.50f, hasModelScore = false)
        )
        assertEquals(DetectedGender.FEMALE, frame3.latchedGender)

        // Borderline UNKNOWN face even with subtle 0.48f or 0.53f leaning must NEVER leak into WOMEN_ONLY or MEN_ONLY
        val subtleUncertainMaleLeaning = DetectedFaceRegion(10, RectF(0f, 0f, 40f, 40f), gender = DetectedGender.UNKNOWN, femaleConfidence = 0.48f)
        val subtleUncertainFemaleLeaning = DetectedFaceRegion(11, RectF(50f, 0f, 90f, 40f), gender = DetectedGender.UNKNOWN, femaleConfidence = 0.53f)
        assertFalse(PersonDetectorEngine.shouldBlurRegion(subtleUncertainMaleLeaning, PersonFilter.WOMEN_ONLY))
        assertFalse(PersonDetectorEngine.shouldBlurRegion(subtleUncertainMaleLeaning, PersonFilter.MEN_ONLY))
        assertFalse(PersonDetectorEngine.shouldBlurRegion(subtleUncertainFemaleLeaning, PersonFilter.WOMEN_ONLY))
        assertFalse(PersonDetectorEngine.shouldBlurRegion(subtleUncertainFemaleLeaning, PersonFilter.MEN_ONLY))

        // Confirmed MALE blurs strictly in MEN_ONLY and never in WOMEN_ONLY
        val confirmedMan = DetectedFaceRegion(12, RectF(0f, 0f, 40f, 40f), gender = DetectedGender.MALE, femaleConfidence = 0.14f)
        assertFalse(PersonDetectorEngine.shouldBlurRegion(confirmedMan, PersonFilter.WOMEN_ONLY))
        assertTrue(PersonDetectorEngine.shouldBlurRegion(confirmedMan, PersonFilter.MEN_ONLY))
    }

    @Test
    fun animalExclusionFilterRejectsAnimalsAndPetsWhilePreservingHumans() {
        assertTrue(
            AnimalExclusionFilter.isAnimalOrNonHumanLabels(
                listOf(SubjectLabelScore("Dog", 0.88f), SubjectLabelScore("Pet", 0.81f), SubjectLabelScore("Mammal", 0.72f))
            )
        )
        assertTrue(
            AnimalExclusionFilter.isAnimalOrNonHumanLabels(
                listOf(SubjectLabelScore("Cat", 0.79f), SubjectLabelScore("Animal", 0.70f))
            )
        )
        assertTrue(
            AnimalExclusionFilter.isAnimalOrNonHumanLabels(
                listOf(SubjectLabelScore("Wildlife", 0.65f), SubjectLabelScore("Mammal", 0.61f))
            )
        )

        // Humans wearing coats/fashion or with "cat"-containing non-animal context must NEVER be rejected
        assertFalse(
            AnimalExclusionFilter.isAnimalOrNonHumanLabels(
                listOf(SubjectLabelScore("Person", 0.91f), SubjectLabelScore("Face", 0.85f), SubjectLabelScore("Clothing", 0.76f))
            )
        )
        assertFalse(
            AnimalExclusionFilter.isAnimalOrNonHumanLabels(
                listOf(SubjectLabelScore("Education", 0.82f), SubjectLabelScore("Smile", 0.74f))
            )
        )
    }

    @Test
    fun sharedTargetExtractorProducesHorizontalEyeStripAndRespectsEmptyAnimalClearedFrames() {
        val emptyDetection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = emptyList(),
            personCoveragePercent = 0,
            detectedFacesCount = 0,
            processingTimeMs = 5L
        )
        val none = PersonMotionTracker.extractTargetBounds(
            result = emptyDetection,
            target = BlurTarget.FULL_PERSON,
            frameWidth = 480,
            frameHeight = 320,
            allowSilhouetteFallback = true
        )
        assertTrue(none.normalizedBounds.isEmpty())

        val faceRegion = DetectedFaceRegion(
            trackingId = 9,
            bounds = RectF(180f, 80f, 280f, 180f),
            leftEyeCenter = PointF(208f, 118f),
            rightEyeCenter = PointF(252f, 122f),
            eyeWidth = 22f,
            eyeHeight = 12f,
            headEulerAngleZ = 4f,
            headEulerAngleY = 24f
        )
        val eyeResult = PersonMotionTracker.extractTargetBounds(
            result = DetectionMaskResult(
                maskBitmap = null,
                faceBounds = listOf(faceRegion.bounds),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 4L,
                faceRegions = listOf(faceRegion)
            ),
            target = BlurTarget.EYES_ONLY,
            frameWidth = 480,
            frameHeight = 320,
            allowSilhouetteFallback = false
        )
        assertEquals(1, eyeResult.normalizedBounds.size)
        assertEquals(1, eyeResult.eyeAnglesDeg.size)
        assertTrue("Eye strip should be wider than tall", eyeResult.normalizedBounds[0].width() > eyeResult.normalizedBounds[0].height())
        assertTrue("Eye angle should follow slight inter-eye tilt", eyeResult.eyeAnglesDeg[0] > 0f)
    }

    @Test
    fun blurRendererOnlyBlursDetectedRegionAndPreservesBackground() {
        val width = 120
        val height = 120
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        canvas.drawColor(Color.rgb(20, 140, 60))
        val paint = Paint().apply { color = Color.rgb(220, 30, 30) }
        canvas.drawRect(60f, 40f, 90f, 80f, paint)

        val mask = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val maskCanvas = Canvas(mask)
        val maskPaint = Paint().apply { color = Color.WHITE }
        maskCanvas.drawRect(60f, 40f, 90f, 80f, maskPaint)

        val detection = DetectionMaskResult(
            maskBitmap = mask,
            faceBounds = emptyList(),
            personCoveragePercent = 10,
            detectedFacesCount = 0,
            processingTimeMs = 5L
        )

        val output = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.FROSTED_SOLID,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.9f
        )

        assertEquals(Color.rgb(20, 140, 60), output.getPixel(10, 10))
        assertNotEquals(Color.rgb(220, 30, 30), output.getPixel(75, 60))
    }

    @Test
    fun selectiveOverlayLeavesBackgroundCompletelyTransparent() {
        val width = 100
        val height = 100
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(120, 160, 200))
        }
        val mask = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        Canvas(mask).drawRect(30f, 30f, 70f, 70f, Paint().apply { color = Color.WHITE })

        val detection = DetectionMaskResult(
            maskBitmap = mask,
            faceBounds = emptyList(),
            personCoveragePercent = 16,
            detectedFacesCount = 0,
            processingTimeMs = 4L
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.8f
        )

        assertNotNull(overlay)
        assertEquals(Color.TRANSPARENT, overlay!!.getPixel(5, 5))
        assertNotEquals(Color.TRANSPARENT, overlay.getPixel(50, 50))
    }

    @Test
    fun sceneAnalyzerDetectsStaticFramesMotionAndReelCuts() {
        val analyzer = FrameSceneAnalyzer(staticThreshold = 3.5f, sceneCutThreshold = 25.0f)

        val darkClip = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(15, 15, 15))
        }
        assertEquals(SceneChangeType.SCENE_CUT, analyzer.analyze(darkClip))
        assertEquals(SceneChangeType.STATIC, analyzer.analyze(darkClip))

        // Subtle movement within same clip
        val subtleMotion = darkClip.copy(Bitmap.Config.ARGB_8888, true)
        Canvas(subtleMotion).drawRect(10f, 10f, 30f, 30f, Paint().apply { color = Color.rgb(80, 80, 80) })
        assertEquals(SceneChangeType.MOTION, analyzer.analyze(subtleMotion))

        // Swipe to bright next TikTok/Reel clip
        val brightNextClip = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(240, 240, 240))
        }
        assertEquals(SceneChangeType.SCENE_CUT, analyzer.analyze(brightNextClip))
    }

    @Test
    fun sceneAnalyzerDetectsLocalizedNewSubjectEntryEvenOnStaticBackground() {
        val analyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 25.0f)
        val background = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(210, 210, 210))
        }
        assertEquals(SceneChangeType.SCENE_CUT, analyzer.analyze(background))
        assertEquals(SceneChangeType.STATIC, analyzer.analyze(background))

        // A small face/person enters in just ~6% of the frame while 94% stays static
        val personEntersCorner = background.copy(Bitmap.Config.ARGB_8888, true)
        Canvas(personEntersCorner).drawRect(4f, 4f, 18f, 20f, Paint().apply { color = Color.rgb(30, 30, 30) })
        assertEquals(SceneChangeType.MOTION, analyzer.analyze(personEntersCorner))
    }

    @Test
    fun motionTrackerRendersNewEntrantOnFirstFrameWithoutDraggingOldTrack() {
        val tracker = PersonMotionTracker(maxMissedFrames = 4, holdGracePeriodMs = 520L)
        val personA = RectF(0.05f, 0.20f, 0.25f, 0.70f)
        val frame1 = tracker.update(listOf(personA), nowElapsedMs = 1000L)
        assertEquals(1, frame1.size)

        // Person A leaves and a new person B enters far on the right on the very next frame
        val personB = RectF(0.72f, 0.22f, 0.90f, 0.72f)
        val frame2 = tracker.update(listOf(personB), nowElapsedMs = 1040L)
        val newTrack = frame2.firstOrNull { it.bounds.centerX() > 0.6f }
        assertNotNull(newTrack)
        // Must snap directly to Person B's exact coordinates on frame 1 (no EMA drag toward Person A)
        assertEquals(personB.left, newTrack!!.bounds.left, 0.001f)
        assertEquals(personB.right, newTrack.bounds.right, 0.001f)
    }

    @Test
    fun protectedAppsRepositoryListsAllTargetPlatformsHonestly() = runTest {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val repo = ProtectedAppsRepository(context)
        val apps = repo.loadApps(AppSettings.DEFAULT_PROTECTED_IDS)

        val ids = apps.map { it.id }.toSet()
        assertTrue(ids.containsAll(listOf("tiktok", "instagram", "youtube", "telegram", "facebook", "snapchat", "whatsapp", "x")))
        // In test sandbox none of these third-party apps are installed, so isInstalled must honestly be false
        assertFalse(apps.first { it.id == "tiktok" }.isInstalled)
    }

    @Test
    fun haloMotionTrackerFollowsLeftRightMovementWhenInnerFaceCoreIsOccluded() {
        val w = 240
        val h = 160
        fun drawSubjectFrame(centerX: Float, occludeEyes: Boolean): Bitmap {
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(bmp)
            // Bright background so dark hair/shoulders halo has strong contrast
            canvas.drawColor(Color.rgb(225, 225, 225))
            // Dark shoulders + hair outline around face
            canvas.drawOval(centerX - 38f, 34f, centerX + 38f, 114f, Paint().apply { color = Color.rgb(35, 28, 25) })
            // Skin-toned lower face / jaw (unblurred below eye strip)
            canvas.drawOval(centerX - 24f, 48f, centerX + 24f, 102f, Paint().apply { color = Color.rgb(215, 175, 145) })
            // Dark chin/mouth line
            canvas.drawRect(centerX - 10f, 84f, centerX + 10f, 90f, Paint().apply { color = Color.rgb(90, 45, 45) })
            if (occludeEyes) {
                // Opaque blur overlay covering the eye strip so ML Kit could be occluded
                canvas.drawRect(centerX - 26f, 52f, centerX + 26f, 70f, Paint().apply { color = Color.rgb(18, 28, 30) })
            }
            return bmp
        }

        val halo = HaloMotionTracker(maxBlindFollowMs = 2000L)
        val initialBox = RectF((100f - 26f) / w, 52f / h, (100f + 26f) / w, 70f / h)
        val initialTrack = TrackedPersonRegion(
            trackId = 1,
            bounds = initialBox,
            velocityX = 0f,
            velocityY = 0f,
            framesMissed = 0,
            lastSeenElapsedMs = 1000L
        )

        val seedFrame = drawSubjectFrame(centerX = 100f, occludeEyes = true)
        halo.updateSignatures(
            bitmap = seedFrame,
            tracks = listOf(initialTrack),
            occludedRegions = listOf(initialBox),
            target = BlurTarget.EYES_ONLY
        )

        // Person moves right +16px while blur overlay remains visible over the eyes
        val movedRightFrame = drawSubjectFrame(centerX = 116f, occludeEyes = true)
        val followedRight = halo.trackViaHalo(
            bitmap = movedRightFrame,
            occludedRegions = listOf(initialBox),
            target = BlurTarget.EYES_ONLY,
            nowElapsedMs = 1150L
        )
        assertEquals(1, followedRight.size)
        val expectedRightCx = 116f / w
        assertTrue(
            "Expected halo to follow right shift to ~$expectedRightCx, got ${followedRight[0].centerX()}",
            kotlin.math.abs(followedRight[0].centerX() - expectedRightCx) < 0.045f
        )

        // Person reverses left -20px (to x=96) while blur overlay stays visible
        val movedLeftFrame = drawSubjectFrame(centerX = 96f, occludeEyes = true)
        val followedLeft = halo.trackViaHalo(
            bitmap = movedLeftFrame,
            occludedRegions = followedRight,
            target = BlurTarget.EYES_ONLY,
            nowElapsedMs = 1300L
        )
        assertEquals(1, followedLeft.size)
        val expectedLeftCx = 96f / w
        assertTrue(
            "Expected halo to follow left reversal to ~$expectedLeftCx, got ${followedLeft[0].centerX()}",
            kotlin.math.abs(followedLeft[0].centerX() - expectedLeftCx) < 0.055f
        )

        // After maxBlindFollowMs expires without ML Kit confirmation, blind follow stops cleanly
        val expired = halo.trackViaHalo(
            bitmap = movedLeftFrame,
            occludedRegions = followedLeft,
            target = BlurTarget.EYES_ONLY,
            nowElapsedMs = 3500L
        )
        assertTrue(expired.isEmpty())
    }

    @Test
    fun motionTrackerHoldAndRefreshKeepBlurVisibleUntil1100msGraceExpires() {
        val tracker = PersonMotionTracker(maxMissedFrames = 4, holdGracePeriodMs = 1100L)
        val initial = tracker.update(listOf(RectF(0.30f, 0.35f, 0.55f, 0.45f)), nowElapsedMs = 10_000L)
        assertEquals(1, initial.size)

        // Static scene after 900ms refreshes Hold so stationary person never drops out
        val refreshed = tracker.refreshHold(nowElapsedMs = 10_900L)
        assertEquals(1, refreshed.size)

        // Once misses begin after 10_900ms, track remains solid through 11_950ms (1050ms < 1100ms)
        val heldAt600ms = tracker.update(emptyList(), nowElapsedMs = 11_500L)
        assertEquals(1, heldAt600ms.size)
        val heldAt1050ms = tracker.update(emptyList(), nowElapsedMs = 11_950L)
        assertEquals(1, heldAt1050ms.size)

        // Only after >= 1100ms AND > 4 missed frames does the overlay hide
        tracker.update(emptyList(), nowElapsedMs = 11_980L)
        tracker.update(emptyList(), nowElapsedMs = 11_990L)
        val expiredAfterGrace = tracker.update(emptyList(), nowElapsedMs = 12_050L)
        assertEquals(0, expiredAfterGrace.size)
    }

    @Test
    fun genderAdaptiveHysteresisRespondsImmediatelyAndResistsNoise() {
        // First-frame decisive separation at >= 0.63 / <= 0.37 when dual-scale views agree
        val femaleInstant = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.65f, hasModelScore = true, viewsConsistent = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.FEMALE, femaleInstant.latchedGender)
        assertEquals(1, femaleInstant.confirmedFrames)

        val maleInstant = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.35f, hasModelScore = true, viewsConsistent = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.MALE, maleInstant.latchedGender)
        assertEquals(1, maleInstant.confirmedFrames)

        // Weak/ambiguous frames (0.53f or 0.56f) and contradictory cross-scale views (viewsConsistent = false at 0.64f)
        // must remain UNKNOWN so uncertain faces NEVER leak into WOMEN_ONLY or MEN_ONLY
        val borderlineSingle = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.53f, hasModelScore = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.UNKNOWN, borderlineSingle.latchedGender)

        val contradictoryViews = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.64f, hasModelScore = true, viewsConsistent = false),
            nowMs = 100L
        )
        assertEquals(DetectedGender.UNKNOWN, contradictoryViews.latchedGender)

        // Two consistent strong-moderate female-leaning frames (0.60f -> 0.61f) promote cleanly to FEMALE
        val promo1 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.60f, hasModelScore = true, viewsConsistent = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.UNKNOWN, promo1.latchedGender)
        val promo2 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = promo1,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.61f, hasModelScore = true, viewsConsistent = true),
            nowMs = 130L
        )
        assertEquals(DetectedGender.FEMALE, promo2.latchedGender)

        // Strong latched FEMALE resists multiple noisy borderline (0.42f) frames without flickering
        val strongFemale = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.90f, hasModelScore = true),
            nowMs = 200L
        )
        val afterNoise = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = strongFemale,
            prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.42f, hasModelScore = true),
            nowMs = 240L
        )
        assertEquals(DetectedGender.FEMALE, afterNoise.latchedGender)

        // Strict majority-vote hysteresis: a single noisy opposite frame (0.05f male) must NOT flip a latched woman
        val singleOppositeDip = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = afterNoise,
            prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.05f, hasModelScore = true),
            nowMs = 280L
        )
        assertEquals(DetectedGender.FEMALE, singleOppositeDip.latchedGender)

        // Sustained opposite majority-vote readings (6+ consistent male frames) flip cleanly after resisting noise
        var flipState = singleOppositeDip
        for (i in 0 until 6) {
            flipState = PersonDetectorEngine.resolveGenderWithHysteresis(
                prevState = flipState,
                prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.05f, hasModelScore = true),
                nowMs = 320L + i * 40L
            )
        }
        assertEquals(DetectedGender.MALE, flipState.latchedGender)
    }

    @Test
    fun mlKitAccelerationStoreInitializationCreatesMissingFileWithoutOverwritingExistingData() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val accelDir = java.io.File(context.filesDir, "com.google.mlkit.acceleration")
        val analyticsFile = java.io.File(accelDir, "com.google.perception.acceleration_analytics_storage_v2")
        accelDir.deleteRecursively()
        assertFalse(analyticsFile.exists())

        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(context)
        assertTrue(accelDir.isDirectory)
        assertTrue(analyticsFile.isFile)

        // Existing saved analytics bytes must never be overwritten
        val payload = byteArrayOf(0x08, 0x01, 0x10, 0x02)
        analyticsFile.writeBytes(payload)
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(context)
        assertTrue(analyticsFile.readBytes().contentEquals(payload))
    }

    @Test
    fun inanimateObjectsAndAnimalsAreStrictlyRejectedWhileHumansPass() {
        // House, room, walls, furniture, and vehicles must be strictly rejected
        assertTrue(
            AnimalExclusionFilter.isNonHumanOrInanimateLabels(
                listOf(SubjectLabelScore("Room", 0.82f), SubjectLabelScore("Furniture", 0.78f), SubjectLabelScore("Wall", 0.71f))
            )
        )
        assertTrue(
            AnimalExclusionFilter.isNonHumanOrInanimateLabels(
                listOf(SubjectLabelScore("House", 0.79f), SubjectLabelScore("Sofa", 0.68f))
            )
        )
        assertTrue(
            AnimalExclusionFilter.isNonHumanOrInanimateLabels(
                listOf(SubjectLabelScore("Car", 0.86f), SubjectLabelScore("Vehicle", 0.82f))
            )
        )
        // Even an unlisted object on a faceless segmentation blob with zero human evidence must be rejected
        assertTrue(
            AnimalExclusionFilter.isNonHumanOrInanimateLabels(
                labels = listOf(SubjectLabelScore("Bookshelf", 0.74f), SubjectLabelScore("Wood", 0.65f)),
                isSegmentationBlobWithoutFace = true
            )
        )
        // A real person standing in front of a wall must remain preserved
        assertFalse(
            AnimalExclusionFilter.isNonHumanOrInanimateLabels(
                labels = listOf(SubjectLabelScore("Person", 0.90f), SubjectLabelScore("Face", 0.84f), SubjectLabelScore("Wall", 0.45f)),
                isSegmentationBlobWithoutFace = false
            )
        )
    }

    @Test
    fun neutralOrUncertainGenderNeverLeaksIntoWomenOnlyOrMenOnly() {
        val neutralUnknown = DetectedFaceRegion(
            trackingId = 99,
            bounds = RectF(10f, 10f, 90f, 90f),
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.50f
        )
        assertFalse(PersonDetectorEngine.shouldBlurRegion(neutralUnknown, PersonFilter.WOMEN_ONLY))
        assertFalse(PersonDetectorEngine.shouldBlurRegion(neutralUnknown, PersonFilter.MEN_ONLY))
        assertTrue(PersonDetectorEngine.shouldBlurRegion(neutralUnknown, PersonFilter.WOMEN_AND_MEN))

        val clearWoman = DetectedFaceRegion(100, RectF(10f, 10f, 90f, 90f), gender = DetectedGender.FEMALE, femaleConfidence = 0.89f)
        val clearMan = DetectedFaceRegion(101, RectF(110f, 10f, 190f, 90f), gender = DetectedGender.MALE, femaleConfidence = 0.12f)
        assertTrue(PersonDetectorEngine.shouldBlurRegion(clearWoman, PersonFilter.WOMEN_ONLY))
        assertFalse(PersonDetectorEngine.shouldBlurRegion(clearWoman, PersonFilter.MEN_ONLY))
        assertFalse(PersonDetectorEngine.shouldBlurRegion(clearMan, PersonFilter.WOMEN_ONLY))
        assertTrue(PersonDetectorEngine.shouldBlurRegion(clearMan, PersonFilter.MEN_ONLY))
    }

    @Test
    fun genderMajorityVoteAndPoseWeightingPreventFlipDuringSideProfileTurn() {
        var state = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.91f, hasModelScore = true),
            nowMs = 100L,
            headYawDeg = 4f
        )
        state = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = state,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.88f, hasModelScore = true),
            nowMs = 140L,
            headYawDeg = 6f
        )
        state = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = state,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.87f, hasModelScore = true),
            nowMs = 180L,
            headYawDeg = 5f
        )
        assertEquals(DetectedGender.FEMALE, state.latchedGender)
        assertEquals(3, state.confirmedFrames)

        // Two steep profile frames (yaw = 34 deg) misreading weakly toward male must NOT flip majority-locked female
        val turn1 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = state,
            prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.36f, hasModelScore = true),
            nowMs = 220L,
            headYawDeg = 34f
        )
        assertEquals(DetectedGender.FEMALE, turn1.latchedGender)

        val turn2 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = turn1,
            prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.39f, hasModelScore = true),
            nowMs = 260L,
            headYawDeg = 36f
        )
        assertEquals(DetectedGender.FEMALE, turn2.latchedGender)
        assertTrue("Frontal majority votes should preserve high female confidence", turn2.emaFemaleConf >= 0.65f)
    }

    @Test
    fun motionTrackerAndHaloImmediatelyEvictHeldTracksOverlappingRejectedGenderFace() {
        val tracker = PersonMotionTracker(maxMissedFrames = 8, holdGracePeriodMs = 1100L)
        val leftWoman = RectF(0.10f, 0.25f, 0.28f, 0.50f)
        val centerSubject = RectF(0.55f, 0.25f, 0.73f, 0.50f)

        val seeded = tracker.update(listOf(leftWoman, centerSubject), nowElapsedMs = 1000L)
        assertEquals(2, seeded.size)

        // Next frame: leftWoman is protected by active match; centerSubject turns out to be a MAN (rejected!)
        tracker.evictTracksOverlapping(
            rejectedNormalizedBounds = listOf(centerSubject),
            protectedNormalizedBounds = listOf(leftWoman)
        )

        val remaining = tracker.currentTracks()
        assertEquals(1, remaining.size)
        assertTrue("Protected woman track on left must stay active", remaining[0].bounds.centerX() < 0.35f)
    }

    @Test
    fun auxiliaryGenderBiasSupportsBeardAndHijabWhileIgnoringGenericHairOrSmile() {
        val beardBias = AnimalExclusionFilter.computeAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.90f), SubjectLabelScore("Beard", 0.78f))
        )
        assertTrue("Facial hair cue must bias strongly negative (male), got $beardBias", beardBias <= -0.15f)

        val hijabBias = AnimalExclusionFilter.computeAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.88f), SubjectLabelScore("Hijab", 0.80f))
        )
        assertTrue("Hijab cue must bias positive (female), got $hijabBias", hijabBias >= 0.10f)

        val genericBias = AnimalExclusionFilter.computeAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.95f), SubjectLabelScore("Hair", 0.85f), SubjectLabelScore("Smile", 0.79f))
        )
        assertEquals(0f, genericBias, 0.001f)
    }

    @Test
    fun bodyAuxiliaryBiasDetectsFemaleAttireAndHijabWhileIgnoringGenericClothing() {
        val hijabDressBias = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.92f), SubjectLabelScore("Abaya", 0.82f), SubjectLabelScore("Dress", 0.78f))
        )
        assertTrue("Female attire/abaya must bias strongly positive, got $hijabDressBias", hijabDressBias >= 0.14f)

        val suitTieBias = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.90f), SubjectLabelScore("Suit", 0.84f), SubjectLabelScore("Necktie", 0.79f))
        )
        assertTrue("Male suit/tie must bias strongly negative, got $suitTieBias", suitTieBias <= -0.14f)

        val genericClothing = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.95f), SubjectLabelScore("Clothing", 0.88f), SubjectLabelScore("Outerwear", 0.80f))
        )
        assertEquals(0f, genericClothing, 0.001f)
    }

    @Test
    fun shieldOverlayElongatedPillOvalHasZeroOuterFrameLeakAndZeroCorners() {
        val w = 220
        val h = 240
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val blurredBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(30, 110, 90))
        }
        // Vertical elongated face/head region [70..150, 40..200] (80x160)
        val rect = RectF(70f, 40f, 150f, 200f)

        ShieldOverlayRenderer.drawBlurredRegion(
            canvas = canvas,
            rect = rect,
            viewW = w.toFloat(),
            viewH = h.toFloat(),
            blurredBmp = blurredBmp,
            baseColor = Color.rgb(18, 28, 30),
            centerAlpha = 240,
            bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
            maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
            },
            fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG),
            srcRect = Rect(),
            gradMatrix = Matrix(),
            isHorizontalBand = false,
            angleDeg = 0f
        )

        // Core center and upper/lower body of elongated pill-oval must be solidly covered
        assertTrue(Color.alpha(output.getPixel(110, 120)) >= 245)
        assertTrue(Color.alpha(output.getPixel(110, 80)) >= 245)
        assertTrue(Color.alpha(output.getPixel(110, 160)) >= 245)

        // Outer ring/padding zone outside rect MUST remain 100% transparent (no square frame halo)
        assertEquals(0, Color.alpha(output.getPixel(60, 120)))
        assertEquals(0, Color.alpha(output.getPixel(160, 120)))
        assertEquals(0, Color.alpha(output.getPixel(110, 30)))
        assertEquals(0, Color.alpha(output.getPixel(110, 210)))
        // All 4 rect corners MUST be 100% transparent
        assertEquals(0, Color.alpha(output.getPixel(71, 41)))
        assertEquals(0, Color.alpha(output.getPixel(149, 41)))
        assertEquals(0, Color.alpha(output.getPixel(71, 199)))
        assertEquals(0, Color.alpha(output.getPixel(149, 199)))
    }

    @Test
    fun blurRendererFullPersonBlursBodyBlobAsCleanRoundedRectangle() {
        val w = 180
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(215, 220, 225))
        }
        val mask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(mask).drawRect(60f, 40f, 120f, 200f, Paint().apply { color = Color.WHITE })

        val detection = DetectionMaskResult(
            maskBitmap = mask,
            faceBounds = emptyList(),
            personCoveragePercent = 22,
            detectedFacesCount = 0,
            processingTimeMs = 5L
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.92f
        )

        assertNotNull(overlay)
        // Core body center and straight side zones inside rounded rectangle must be solidly covered
        assertTrue(Color.alpha(overlay!!.getPixel(90, 120)) >= 240)
        assertTrue(Color.alpha(overlay.getPixel(90, 75)) >= 240)
        assertTrue(Color.alpha(overlay.getPixel(90, 165)) >= 240)
        // Outer corners and surrounding background remain transparent (zero square corner bleed)
        assertEquals(0, Color.alpha(overlay.getPixel(15, 15)))
        assertEquals(0, Color.alpha(overlay.getPixel(165, 225)))
    }

    @Test
    fun motionTrackerMaintainsLockThroughDistanceShrinkAndSuddenShift() {
        val tracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1100L)
        val nearSubject = RectF(0.25f, 0.20f, 0.55f, 0.70f)
        val f1 = tracker.update(listOf(nearSubject), nowElapsedMs = 1000L)
        assertEquals(1, f1.size)
        val id = f1.first().trackId

        // Subject rapidly moves further away (shrinks sharply) and shifts right suddenly
        val distantShiftedSubject = RectF(0.46f, 0.28f, 0.60f, 0.52f)
        val f2 = tracker.update(listOf(distantShiftedSubject), nowElapsedMs = 1080L)
        assertEquals(1, f2.size)
        assertEquals("Shrinking + sudden shift must stay locked to same trackId", id, f2.first().trackId)
        assertEquals(distantShiftedSubject.left, f2.first().bounds.left, 0.002f)
    }

    @Test
    fun exactStrictBoundaries062And038RespondOnFirstFrameWithoutDelayOrLeak() {
        val exactWoman = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.62f, hasModelScore = true, viewsConsistent = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.FEMALE, exactWoman.latchedGender)
        assertEquals(1, exactWoman.confirmedFrames)

        val exactMan = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.38f, hasModelScore = true, viewsConsistent = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.MALE, exactMan.latchedGender)
        assertEquals(1, exactMan.confirmedFrames)

        val justBelowWoman = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = GenderPrediction(DetectedGender.UNKNOWN, femaleConfidence = 0.61f, hasModelScore = true, viewsConsistent = true),
            nowMs = 100L
        )
        assertEquals(DetectedGender.UNKNOWN, justBelowWoman.latchedGender)
    }

    @Test
    fun blurRendererIgnoresRecycledMaskBitmapSafelyWithoutCrashing() {
        val source = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        val recycledMask = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        recycledMask.recycle()

        val detection = DetectionMaskResult(
            maskBitmap = recycledMask,
            faceBounds = emptyList(),
            personCoveragePercent = 25,
            detectedFacesCount = 0,
            processingTimeMs = 3L
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.85f
        )
        assertEquals(null, overlay)
    }

    @Test
    fun blurStrengthLevel1To10AndPrimaryStylesMapCleanly() {
        assertEquals(
            listOf(BlurStyle.GAUSSIAN, BlurStyle.PIXELATE, BlurStyle.SOLID_BLACK, BlurStyle.SOLID_GRAY),
            BlurStyle.primaryStyles
        )
        for (level in 1..10) {
            val intensity = AppSettings.levelToIntensity(level)
            assertTrue(intensity in 0.25f..1.0f)
            assertEquals(level, AppSettings.intensityToLevel(intensity))
            val settings = AppSettings(blurIntensity = intensity)
            assertEquals(level, settings.blurStrengthLevel)
        }
        assertEquals(1, AppSettings.intensityToLevel(0.10f))
        assertEquals(10, AppSettings.intensityToLevel(1.50f))
    }

    @Test
    fun solidBlackSolidGrayAndGrayscaleRenderAccuratelyWithoutLeakingOutsideTarget() {
        val w = 160
        val h = 160
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            // Vivid colored scene so grayscale vs color and solid covers are clearly measurable
            eraseColor(Color.rgb(220, 60, 40))
        }
        val faceRect = RectF(40f, 40f, 120f, 120f)
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRect),
            personCoveragePercent = 25,
            detectedFacesCount = 1,
            processingTimeMs = 4L
        )

        val solidBlackOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.SOLID_BLACK,
            target = BlurTarget.FULL_FACE,
            intensity = 1.0f
        )
        assertNotNull(solidBlackOverlay)
        val blackCenter = solidBlackOverlay!!.getPixel(80, 80)
        assertTrue(Color.alpha(blackCenter) >= 245)
        assertTrue(Color.red(blackCenter) < 25 && Color.green(blackCenter) < 25 && Color.blue(blackCenter) < 25)
        assertEquals(0, Color.alpha(solidBlackOverlay.getPixel(5, 5)))

        val solidGrayOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.SOLID_GRAY,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f
        )
        assertNotNull(solidGrayOverlay)
        val grayCenter = solidGrayOverlay!!.getPixel(80, 80)
        assertTrue(Color.alpha(grayCenter) >= 235)
        assertTrue(
            kotlin.math.abs(Color.red(grayCenter) - Color.green(grayCenter)) <= 12 &&
                kotlin.math.abs(Color.green(grayCenter) - Color.blue(grayCenter)) <= 12
        )

        val grayscalePixelated = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.PIXELATE,
            target = BlurTarget.FULL_FACE,
            intensity = 0.85f,
            grayscale = true
        )
        val grayTargetPx = grayscalePixelated.getPixel(80, 80)
        assertEquals(Color.red(grayTargetPx), Color.green(grayTargetPx))
        assertEquals(Color.green(grayTargetPx), Color.blue(grayTargetPx))
        // Untouched background corner keeps original vivid red tint
        val outerPx = grayscalePixelated.getPixel(8, 8)
        assertTrue(Color.red(outerPx) > Color.blue(outerPx) + 100)
    }

    @Test
    fun streamDownscalingRescalesProperlyAndSafetyPaddingWithMin200msHoldWorks() {
        val (fullW, fullH) = PersonDetectorEngine.computeInferenceDimensions(1920, 1080, PowerProfile.BALANCED, streamMode = false)
        assertEquals(1920, fullW)
        assertEquals(1080, fullH)

        val (hpW, hpH) = PersonDetectorEngine.computeInferenceDimensions(1920, 1080, PowerProfile.HIGH_PRECISION, streamMode = true)
        assertEquals(720, hpW)
        assertEquals(405, hpH)

        val (balW, balH) = PersonDetectorEngine.computeInferenceDimensions(1920, 1080, PowerProfile.BALANCED, streamMode = true)
        assertEquals(540, balW)
        assertEquals(304, balH)

        val (batW, batH) = PersonDetectorEngine.computeInferenceDimensions(1920, 1080, PowerProfile.BATTERY_SAVER, streamMode = true)
        assertEquals(420, batW)
        assertEquals(236, batH)

        assertTrue(PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO >= 0.15f)
        assertTrue(PersonMotionTracker.MIN_ANTI_FLICKER_HOLD_MS >= 200L)

        // Even if initialized with a tiny grace period, SharedMotionTracker clamps hold >= 200ms
        val tracker = PersonMotionTracker(maxMissedFrames = 4, holdGracePeriodMs = 50L)
        val seeded = tracker.update(listOf(RectF(0.30f, 0.30f, 0.50f, 0.60f)), nowElapsedMs = 1000L)
        assertEquals(1, seeded.size)
        val padded = seeded.first().predictedBounds(
            leadScale = 0.76f,
            padRatio = PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO
        )
        // Base width = 0.20 -> at least 0.15 * 0.20 = 0.03 padding on each side
        assertTrue(padded.left <= 0.271f)
        assertTrue(padded.right >= 0.529f)

        // Transient miss at +150ms (< 200ms) must keep holding cleanly without flicker
        val held = tracker.update(emptyList(), nowElapsedMs = 1150L)
        assertEquals(1, held.size)
    }

    @Test
    fun shieldOverlayRendererReusesScratchAcrossFramesWithoutArtifacts() {
        val w = 200
        val h = 220
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val scratch = ShieldOverlayRenderer.OverlayRenderScratch()
        val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        }
        val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val srcRect = Rect()
        val gradMatrix = Matrix()

        for (step in 0 until 3) {
            output.eraseColor(Color.TRANSPARENT)
            val rect = RectF(60f + step * 4f, 40f, 140f + step * 4f, 180f)
            ShieldOverlayRenderer.drawBlurredRegion(
                canvas = canvas,
                rect = rect,
                viewW = w.toFloat(),
                viewH = h.toFloat(),
                blurredBmp = null,
                baseColor = Color.rgb(12, 14, 16),
                centerAlpha = 250,
                bitmapPaint = bitmapPaint,
                maskDstInPaint = maskDstInPaint,
                fallbackPaint = fallbackPaint,
                srcRect = srcRect,
                gradMatrix = gradMatrix,
                isHorizontalBand = false,
                angleDeg = 0f,
                scratch = scratch
            )
            val cx = rect.centerX().toInt()
            val cy = rect.centerY().toInt()
            assertTrue(Color.alpha(output.getPixel(cx, cy)) >= 245)
            assertEquals(0, Color.alpha(output.getPixel(rect.left.toInt() + 1, rect.top.toInt() + 1)))
        }
    }

    @Test
    fun strictMotionTrackerExpiresStaleBoxAt320msAndPrunesExpiredTracksImmediately() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.DEFAULT_ABSENCE_CONFIRM_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.DEFAULT_STALE_BOX_TTL_MS,
            strictExpirationTtlMs = PersonMotionTracker.DEFAULT_STALE_BOX_TTL_MS
        )
        val initial = tracker.update(listOf(RectF(0.25f, 0.25f, 0.55f, 0.70f)), nowElapsedMs = 1000L)
        assertEquals(1, initial.size)

        // Within 200ms anti-flicker window keeps track alive (prevents rapid flicker)
        val heldBriefly = tracker.update(emptyList(), nowElapsedMs = 1150L)
        assertEquals(1, heldBriefly.size)

        // Once TTL (320ms) expires, overlay track disappears immediately (never gets stuck)
        val expiredAtTtl = tracker.update(emptyList(), nowElapsedMs = 1320L)
        assertEquals(0, expiredAtTtl.size)

        // pruneExpiredTracks also evicts stale boxes even on smart-skip checks
        tracker.update(listOf(RectF(0.30f, 0.30f, 0.55f, 0.65f)), nowElapsedMs = 2000L)
        assertEquals(1, tracker.pruneExpiredTracks(nowElapsedMs = 2150L).size)
        assertEquals(0, tracker.pruneExpiredTracks(nowElapsedMs = 2325L).size)
    }

    @Test
    fun streamTargetConsensusRejectsBorderlineAndSingleFrameMaleLeaks() {
        val candidateFace = DetectedFaceRegion(
            trackingId = 42,
            bounds = RectF(100f, 100f, 220f, 240f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.66f
        )
        // Single moderate frame (0.66f) must NOT blur in WOMEN_ONLY stream mode
        val singleFrameBorderline = TrackedGenderState(
            emaFemaleConf = 0.66f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 1,
            recentVotes = listOf(DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = candidateFace,
                genderState = singleFrameBorderline,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )

        // Multiple borderline frames below decoupled female floor (0.56f) must remain rejected
        val multiFrameBelowFloor = TrackedGenderState(
            emaFemaleConf = 0.55f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 3,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = candidateFace.copy(femaleConfidence = 0.55f),
                genderState = multiFrameBelowFloor,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )

        // Conflicting male vote breaks consensus in WOMEN_ONLY
        val conflictedVotes = TrackedGenderState(
            emaFemaleConf = 0.72f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 2,
            recentVotes = listOf(DetectedGender.MALE, DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = candidateFace.copy(femaleConfidence = 0.72f),
                genderState = conflictedVotes,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )

        // Consistent multi-frame female >= 0.70f accepts cleanly
        val confirmedFemale = TrackedGenderState(
            emaFemaleConf = 0.78f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 2,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = candidateFace.copy(femaleConfidence = 0.78f),
                genderState = confirmedFemale,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )

        // Clean-shaven male cues ("Man" / "Male" without beard) bias strongly negative
        val cleanShavenManBias = AnimalExclusionFilter.computeAuxiliaryGenderBias(
            listOf(SubjectLabelScore("Person", 0.90f), SubjectLabelScore("Man", 0.74f), SubjectLabelScore("Male", 0.68f))
        )
        assertTrue("Expected negative male bias >= 0.12 for clean-shaven man, got $cleanShavenManBias", cleanShavenManBias <= -0.12f)
    }

    @Test
    fun facialDetailAnalyzerDetectsStubbleTextureHarshLightingAndBlurriness() {
        val size = 128

        // 1. Sharp evenly lit face with smooth forehead/cheeks & textured darker chin/jaw stubble
        val stubblePixels = IntArray(size * size)
        for (y in 0 until size) {
            for (x in 0 until size) {
                val baseVal = when {
                    y in 78..112 && x in 40..87 -> {
                        // High-frequency stubble micro-contrast + darker chin
                        if (((x + y) % 2) == 0) 128 else 72
                    }
                    y in 28..99 && x in 28..99 -> {
                        // Mild realistic skin gradient so global sharpness passes
                        if ((x % 4) == 0) 182 else 196
                    }
                    else -> 195
                }
                stubblePixels[y * size + x] = Color.rgb(baseVal, baseVal, baseVal)
            }
        }
        val stubbleReport = com.example.ai.FacialDetailAnalyzer.analyze128x128Pixels(stubblePixels)
        assertTrue("Sharp stubble face should pass detailQualityOk", stubbleReport.detailQualityOk)
        assertFalse("Evenly lit face should not be lightingSkewed", stubbleReport.lightingSkewed)
        assertTrue("Lower jaw/chin micro-contrast should raise male cue score, got ${stubbleReport.lowerFaceMaleCueScore}", stubbleReport.lowerFaceMaleCueScore > 0.20f)
        assertTrue("Male stubble cue should apply negative female detailBias, got ${stubbleReport.detailBias}", stubbleReport.detailBias < -0.02f)

        // 2. Extreme bilateral cheek lighting asymmetry (left shadow vs right bright light)
        val harshShadowPixels = IntArray(size * size) { idx ->
            val x = idx % size
            val v = if (x < 64) 40 else 220
            Color.rgb(v, v, v)
        }
        val shadowReport = com.example.ai.FacialDetailAnalyzer.analyze128x128Pixels(harshShadowPixels)
        assertTrue(shadowReport.lightingSkewed)
        assertFalse(shadowReport.detailQualityOk)

        // 3. Uniform blurry crop with near-zero edge gradients
        val blurryPixels = IntArray(size * size) { Color.rgb(140, 130, 125) }
        val blurryReport = com.example.ai.FacialDetailAnalyzer.analyze128x128Pixels(blurryPixels)
        assertFalse(blurryReport.detailQualityOk)
    }

    @Test
    fun humanPrecisionConsensusAndImmediateClearSettingsBehaveStrictly() {
        val defaultHuman = AppSettings()
        assertEquals(com.example.domain.model.AiObservationLevel.HUMAN_PRECISION, defaultHuman.aiObservationLevel)
        assertEquals(0.75f, defaultHuman.confidenceThreshold, 0.001f)
        assertTrue(defaultHuman.immediateClearOnAbsence)
        assertEquals(1, defaultHuman.effectiveAbsenceConfirmFrames)
        assertEquals(200L, defaultHuman.effectiveStaleBoxTtlMs)

        val delayedClear = defaultHuman.copy(immediateClearOnAbsence = false)
        assertEquals(2, delayedClear.effectiveAbsenceConfirmFrames)
        assertEquals(260L, delayedClear.effectiveStaleBoxTtlMs)

        val face = DetectedFaceRegion(
            trackingId = 77,
            bounds = RectF(100f, 100f, 220f, 240f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.88f
        )

        // Under HUMAN_PRECISION (slider = 0.78 -> effective min = 0.81), 2 frames must NOT accept
        val twoFrames = TrackedGenderState(
            emaFemaleConf = 0.88f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 2,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = face,
                genderState = twoFrames,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )

        // Mixed vote inside 3 frames must NOT accept in HUMAN_PRECISION
        val mixedThree = TrackedGenderState(
            emaFemaleConf = 0.86f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 3,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.MALE, DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = face,
                genderState = mixedThree,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )

        // Confidence below decoupled acceptance floor (0.67f < 0.68f) must NOT accept in HUMAN_PRECISION
        val belowThreshold = TrackedGenderState(
            emaFemaleConf = 0.62f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 3,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = face.copy(femaleConfidence = 0.62f),
                genderState = belowThreshold,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )

        // Unanimous 3 frames above boosted threshold (0.85 >= 0.81) accepts cleanly
        val unanimousStrong = TrackedGenderState(
            emaFemaleConf = 0.85f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 3,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = face.copy(femaleConfidence = 0.85f),
                genderState = unanimousStrong,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )

        // FAST_RESPONSE accepts on 1 frame cleanly when confidence satisfies lowered threshold (0.75 - 0.04 = 0.71)
        val singleFast = TrackedGenderState(
            emaFemaleConf = 0.73f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 1,
            recentVotes = listOf(DetectedGender.FEMALE)
        )
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = face.copy(femaleConfidence = 0.73f),
                genderState = singleFast,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.FAST_RESPONSE,
                confidenceThreshold = 0.75f
            )
        )
    }

    @Test
    fun immediateClearMotionTrackerDropsExitedSubjectInSingleFrameWhileKeepingActiveSubject() {
        val settings = AppSettings(immediateClearOnAbsence = true)
        val tracker = PersonMotionTracker(
            maxMissedFrames = settings.effectiveAbsenceConfirmFrames,
            holdGracePeriodMs = settings.effectiveStaleBoxTtlMs,
            strictExpirationTtlMs = settings.effectiveStaleBoxTtlMs
        )
        val leftWoman = RectF(0.12f, 0.18f, 0.32f, 0.72f)
        val rightWoman = RectF(0.62f, 0.18f, 0.82f, 0.72f)
        val frame1 = tracker.update(listOf(leftWoman, rightWoman), nowElapsedMs = 3000L)
        assertEquals(2, frame1.size)

        // Left woman moves quickly right while right woman leaves screen -> right woman clears immediately at +16ms
        val movedLeftWoman = RectF(0.24f, 0.18f, 0.44f, 0.72f)
        val frame2 = tracker.update(listOf(movedLeftWoman), nowElapsedMs = 3016L)
        assertEquals(1, frame2.size)
        assertEquals(0.24f, frame2.first().bounds.left, 0.001f)
        assertTrue(frame2.first().velocityX > 0.05f)
    }

    @Test
    fun tightFaceContourBlurCoversFacialFeaturesOnlyWithoutBleedingOntoHairNeckOrHijab() {
        val width = 240
        val height = 240
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val bgColor = Color.rgb(30, 60, 90)
        val hijabColor = Color.rgb(18, 92, 68)
        val neckColor = Color.rgb(212, 168, 140)
        val faceColor = Color.rgb(228, 188, 160)

        canvas.drawColor(bgColor)
        canvas.drawRect(60f, 24f, 180f, 144f, Paint().apply { color = hijabColor })
        canvas.drawRect(102f, 146f, 138f, 196f, Paint().apply { color = neckColor })
        canvas.drawOval(RectF(86f, 56f, 154f, 144f), Paint().apply { color = faceColor })

        val contour = (0 until 24).map { idx ->
            val angle = (2.0 * Math.PI * idx) / 24.0
            PointF(
                (120.0 + 34.0 * kotlin.math.cos(angle)).toFloat(),
                (100.0 + 44.0 * kotlin.math.sin(angle)).toFloat()
            )
        }
        val faceRegion = DetectedFaceRegion(
            trackingId = 11,
            bounds = RectF(86f, 56f, 154f, 144f),
            faceContour = contour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.94f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 5L,
            faceRegions = listOf(faceRegion)
        )

        val output = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.SOLID_BLACK,
            target = BlurTarget.FULL_FACE,
            intensity = 0.95f
        )

        // Core facial features (eyes, nose, mouth, cheeks) must be blurred
        assertNotEquals(faceColor, output.getPixel(108, 86))
        assertNotEquals(faceColor, output.getPixel(120, 102))
        assertNotEquals(faceColor, output.getPixel(120, 120))
        assertNotEquals(faceColor, output.getPixel(104, 106))

        // Hair/hijab above forehead, side hijab edges, neck below chin, and background must remain completely clear
        assertEquals(hijabColor, output.getPixel(120, 48))
        assertEquals(hijabColor, output.getPixel(76, 100))
        assertEquals(hijabColor, output.getPixel(164, 100))
        assertEquals(neckColor, output.getPixel(120, 152))
        assertEquals(bgColor, output.getPixel(20, 20))
    }

    @Test
    fun limbRegionExtractorBuildsSeparateHandArmAndLegFootRegionsWithLikelihoodGating() {
        val pose = com.example.ai.ExtractedPoseSnapshot(
            leftShoulder = com.example.ai.LimbPoint(100f, 120f, 0.95f),
            leftElbow = com.example.ai.LimbPoint(76f, 165f, 0.92f),
            leftWrist = com.example.ai.LimbPoint(58f, 210f, 0.90f),
            leftIndex = com.example.ai.LimbPoint(50f, 226f, 0.85f),
            rightShoulder = com.example.ai.LimbPoint(160f, 120f, 0.95f),
            rightElbow = com.example.ai.LimbPoint(185f, 165f, 0.20f),
            rightWrist = com.example.ai.LimbPoint(200f, 210f, 0.15f),
            leftHip = com.example.ai.LimbPoint(110f, 230f, 0.93f),
            leftKnee = com.example.ai.LimbPoint(105f, 305f, 0.91f),
            leftAnkle = com.example.ai.LimbPoint(102f, 380f, 0.89f),
            leftFootIndex = com.example.ai.LimbPoint(94f, 396f, 0.84f)
        )

        val handsOnly = com.example.ai.LimbRegionExtractor.extractLimbRegions(
            pose = pose,
            frameWidth = 300f,
            frameHeight = 450f,
            referenceScalePx = 42f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.93f,
            includeHandsArms = true,
            includeLegsFeet = false
        )
        assertTrue(handsOnly.isNotEmpty())
        assertTrue(handsOnly.all { it.category == com.example.domain.model.LimbCategory.HAND_ARM })
        assertTrue(handsOnly.all { it.gender == DetectedGender.FEMALE })
        assertTrue(handsOnly.none { it.centerX > 150f })

        val legsOnly = com.example.ai.LimbRegionExtractor.extractLimbRegions(
            pose = pose,
            frameWidth = 300f,
            frameHeight = 450f,
            referenceScalePx = 42f,
            gender = DetectedGender.MALE,
            femaleConfidence = 0.08f,
            includeHandsArms = false,
            includeLegsFeet = true
        )
        assertTrue(legsOnly.isNotEmpty())
        assertTrue(legsOnly.all { it.category == com.example.domain.model.LimbCategory.LEG_FOOT })
        assertTrue(legsOnly.all { it.gender == DetectedGender.MALE })
    }

    @Test
    fun filteredLimbBlurMasksOnlyTargetedGenderLimbsAndLeavesOppositeGenderClear() {
        val width = 260
        val height = 260
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val bgColor = Color.rgb(40, 50, 60)
        val womanColor = Color.rgb(215, 165, 145)
        val manColor = Color.rgb(185, 140, 115)

        canvas.drawColor(bgColor)
        canvas.drawRect(45f, 35f, 85f, 80f, Paint().apply { color = womanColor })
        canvas.drawRect(35f, 115f, 75f, 145f, Paint().apply { color = womanColor })
        canvas.drawRect(50f, 175f, 80f, 235f, Paint().apply { color = womanColor })
        canvas.drawRect(175f, 35f, 215f, 80f, Paint().apply { color = manColor })
        canvas.drawRect(170f, 115f, 210f, 145f, Paint().apply { color = manColor })
        canvas.drawRect(180f, 175f, 210f, 235f, Paint().apply { color = manColor })

        val womanFace = DetectedFaceRegion(1, RectF(45f, 35f, 85f, 80f), gender = DetectedGender.FEMALE, femaleConfidence = 0.93f)
        val manFace = DetectedFaceRegion(2, RectF(175f, 35f, 215f, 80f), gender = DetectedGender.MALE, femaleConfidence = 0.07f)

        val womanArm = com.example.domain.model.LimbBlurRegion(55f, 130f, 22f, 14f, 0f, com.example.domain.model.LimbCategory.HAND_ARM, DetectedGender.FEMALE, 0.93f)
        val womanLeg = com.example.domain.model.LimbBlurRegion(65f, 205f, 30f, 15f, 90f, com.example.domain.model.LimbCategory.LEG_FOOT, DetectedGender.FEMALE, 0.93f)
        val manArm = com.example.domain.model.LimbBlurRegion(190f, 130f, 22f, 14f, 0f, com.example.domain.model.LimbCategory.HAND_ARM, DetectedGender.MALE, 0.07f)
        val manLeg = com.example.domain.model.LimbBlurRegion(195f, 205f, 30f, 15f, 90f, com.example.domain.model.LimbCategory.LEG_FOOT, DetectedGender.MALE, 0.07f)

        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(womanFace.bounds, manFace.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 2,
            processingTimeMs = 8L,
            faceRegions = listOf(womanFace, manFace),
            limbRegions = listOf(womanArm, womanLeg, manArm, manLeg)
        )

        val womenOnlyOutput = BlurRenderer.renderFilteredBitmap(
            source = source,
            detection = detection,
            personFilter = PersonFilter.WOMEN_ONLY,
            style = BlurStyle.SOLID_BLACK,
            target = BlurTarget.FULL_FACE,
            intensity = 0.95f
        )
        assertNotEquals(womanColor, womenOnlyOutput.getPixel(65, 58))
        assertNotEquals(womanColor, womenOnlyOutput.getPixel(55, 130))
        assertNotEquals(womanColor, womenOnlyOutput.getPixel(65, 205))
        assertEquals(manColor, womenOnlyOutput.getPixel(195, 58))
        assertEquals(manColor, womenOnlyOutput.getPixel(190, 130))
        assertEquals(manColor, womenOnlyOutput.getPixel(195, 205))

        val menOnlyOutput = BlurRenderer.renderFilteredBitmap(
            source = source,
            detection = detection,
            personFilter = PersonFilter.MEN_ONLY,
            style = BlurStyle.SOLID_BLACK,
            target = BlurTarget.FULL_FACE,
            intensity = 0.95f
        )
        assertNotEquals(manColor, menOnlyOutput.getPixel(195, 58))
        assertNotEquals(manColor, menOnlyOutput.getPixel(190, 130))
        assertNotEquals(manColor, menOnlyOutput.getPixel(195, 205))
        assertEquals(womanColor, menOnlyOutput.getPixel(65, 58))
        assertEquals(womanColor, menOnlyOutput.getPixel(55, 130))
        assertEquals(womanColor, menOnlyOutput.getPixel(65, 205))
    }

    @Test
    fun appSettingsDefaultsEnableImageLimbBlurInImageMode() {
        val defaults = AppSettings()
        assertTrue(defaults.blurImageHands)
        assertTrue(defaults.blurImageLegs)
    }

    @Test
    fun mediaModeFacialFeaturesReferenceGaussianBlurRespondsToIntensityAndGrayscale() {
        val width = 240
        val height = 240
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val bgColor = Color.rgb(30, 80, 140)
        val hijabColor = Color.rgb(18, 92, 68)
        val neckColor = Color.rgb(212, 168, 140)
        val faceSkinColor = Color.rgb(228, 175, 130)

        canvas.drawColor(bgColor)
        canvas.drawRect(60f, 24f, 180f, 148f, Paint().apply { color = hijabColor })
        canvas.drawRect(102f, 149f, 138f, 198f, Paint().apply { color = neckColor })
        canvas.drawOval(RectF(86f, 56f, 154f, 144f), Paint().apply { color = faceSkinColor })
        // Crisp dark eyes and lips inside facialFeaturesBounds
        canvas.drawCircle(108f, 84f, 6f, Paint().apply { color = Color.rgb(15, 15, 20) })
        canvas.drawCircle(132f, 84f, 6f, Paint().apply { color = Color.rgb(15, 15, 20) })
        canvas.drawRect(110f, 114f, 130f, 121f, Paint().apply { color = Color.rgb(170, 45, 55) })

        val contour = (0 until 24).map { idx ->
            val angle = (2.0 * Math.PI * idx) / 24.0
            PointF(
                (120.0 + 34.0 * kotlin.math.cos(angle)).toFloat(),
                (100.0 + 44.0 * kotlin.math.sin(angle)).toFloat()
            )
        }
        val faceRegion = DetectedFaceRegion(
            trackingId = 21,
            bounds = RectF(86f, 56f, 154f, 144f),
            faceContour = contour,
            facialFeaturesBounds = RectF(96f, 72f, 144f, 126f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.95f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 5L,
            faceRegions = listOf(faceRegion)
        )

        val lowBlur = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.35f,
            grayscale = false,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true
        )
        val highBlur = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.95f,
            grayscale = false,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true
        )
        val grayBlur = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            grayscale = true,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true
        )

        // Eyes and lips must be obscured
        assertNotEquals(Color.rgb(15, 15, 20), highBlur.getPixel(108, 84))
        assertNotEquals(Color.rgb(170, 45, 55), highBlur.getPixel(120, 117))

        // Higher intensity slider reduces sharp eye-vs-cheek luma contrast further than low intensity
        val lowContrastDiff = kotlin.math.abs(Color.red(lowBlur.getPixel(108, 84)) - Color.red(lowBlur.getPixel(108, 98)))
        val highContrastDiff = kotlin.math.abs(Color.red(highBlur.getPixel(108, 84)) - Color.red(highBlur.getPixel(108, 98)))
        assertTrue(
            "Expected higher blur intensity to smooth contrast (low=$lowContrastDiff, high=$highContrastDiff)",
            highContrastDiff <= lowContrastDiff
        )

        // Grayscale toggle produces neutral monochrome pixels inside facial features
        val grayCenter = grayBlur.getPixel(120, 100)
        assertTrue(kotlin.math.abs(Color.red(grayCenter) - Color.green(grayCenter)) <= 3)
        assertTrue(kotlin.math.abs(Color.green(grayCenter) - Color.blue(grayCenter)) <= 3)

        // Hair/hijab, neck below chin, and background outside facial features stay completely untouched
        assertEquals(hijabColor, highBlur.getPixel(120, 46))
        assertEquals(hijabColor, highBlur.getPixel(74, 100))
        assertEquals(hijabColor, highBlur.getPixel(166, 100))
        assertEquals(neckColor, highBlur.getPixel(120, 156))
        assertEquals(bgColor, highBlur.getPixel(20, 20))
    }

    @Test
    @Suppress("DEPRECATION")
    fun cameraPermissionIsDeclaredInManifestForLivePreview() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val packageInfo = context.packageManager.getPackageInfo(
            context.packageName,
            android.content.pm.PackageManager.GET_PERMISSIONS
        )
        val declared = packageInfo.requestedPermissions?.toSet().orEmpty()
        assertTrue(declared.contains(android.Manifest.permission.CAMERA))
    }

    @Test
    fun faceContourPathMaskingFollowsCurvedJawlineAndChinWhileLeavingBoxCornersHairNeckAndClothesClear() {
        val width = 260
        val height = 280
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val bgColor = Color.rgb(32, 68, 118)
        val clothesColor = Color.rgb(42, 48, 96)
        val neckColor = Color.rgb(212, 168, 140)
        val hairColor = Color.rgb(28, 22, 20)
        val skinColor = Color.rgb(232, 184, 152)

        canvas.drawColor(bgColor)
        // Shoulders & clothes
        canvas.drawRect(45f, 202f, 215f, 272f, Paint().apply { color = clothesColor })
        // Neck below chin
        canvas.drawRect(112f, 174f, 148f, 216f, Paint().apply { color = neckColor })
        // Hair framing the temples & forehead
        canvas.drawOval(RectF(58f, 34f, 202f, 186f), Paint().apply { color = hairColor })

        // Realistic tapered human face contour: forehead arch -> cheekbones -> tapered jaw -> chin tip
        val faceContour = listOf(
            PointF(130f, 60f),   // forehead top center
            PointF(152f, 64f),   // right forehead arch
            PointF(168f, 78f),   // right temple
            PointF(178f, 102f),  // right upper cheekbone
            PointF(176f, 126f),  // right cheek
            PointF(166f, 148f),  // right jaw angle
            PointF(152f, 166f),  // right jawline taper
            PointF(138f, 178f),  // right chin taper
            PointF(130f, 180f),  // chin tip
            PointF(122f, 178f),  // left chin taper
            PointF(108f, 166f),  // left jawline taper
            PointF(94f, 148f),   // left jaw angle
            PointF(84f, 126f),   // left cheek
            PointF(82f, 102f),   // left upper cheekbone
            PointF(92f, 78f),    // left temple
            PointF(108f, 64f)    // left forehead arch
        )
        val facePath = android.graphics.Path()
        BlurRenderer.buildSmoothClosedContourPath(faceContour, 130f, 120f, 1.0f, 1.0f, facePath)
        canvas.drawPath(facePath, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = skinColor })
        // Crisp facial features inside the contour
        canvas.drawCircle(108f, 100f, 6f, Paint().apply { color = Color.rgb(18, 18, 22) })
        canvas.drawCircle(152f, 100f, 6f, Paint().apply { color = Color.rgb(18, 18, 22) })
        canvas.drawRect(114f, 142f, 146f, 150f, Paint().apply { color = Color.rgb(168, 46, 56) })

        val bounds = RectF(82f, 60f, 178f, 180f)
        val region = DetectedFaceRegion(
            trackingId = 31,
            bounds = bounds,
            faceContour = faceContour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 4L,
            faceRegions = listOf(region)
        )

        val output = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f,
            tightFacialFeaturesOnly = false,
            referenceGaussianStyle = true
        )

        // Core features and chin inside contour must be blurred
        assertNotEquals(Color.rgb(18, 18, 22), output.getPixel(108, 100))
        assertNotEquals(Color.rgb(18, 18, 22), output.getPixel(152, 100))
        assertNotEquals(Color.rgb(168, 46, 56), output.getPixel(130, 146))
        assertNotEquals(skinColor, output.getPixel(130, 118))

        // Corners INSIDE bounds RectF(82..178, 60..180) that sit OUTSIDE the tapered face contour must NOT be blurred
        assertEquals(source.getPixel(86, 168), output.getPixel(86, 168))
        assertEquals(source.getPixel(174, 168), output.getPixel(174, 168))
        assertEquals(source.getPixel(85, 65), output.getPixel(85, 65))
        assertEquals(source.getPixel(175, 65), output.getPixel(175, 65))

        // Hair above forehead, neck below chin, clothes/shoulders, and background must remain completely clear
        assertEquals(hairColor, output.getPixel(130, 48))
        assertEquals(neckColor, output.getPixel(130, 192))
        assertEquals(clothesColor, output.getPixel(130, 235))
        assertEquals(bgColor, output.getPixel(20, 20))

        // Selective overlay verifies soft inward feathering gradient from core to contour edge
        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f
        )!!
        val coreAlpha = Color.alpha(overlay.getPixel(130, 118))
        val edgeFeatherAlpha = Color.alpha(overlay.getPixel(171, 118))
        val outsideJawCornerAlpha = Color.alpha(overlay.getPixel(86, 168))
        assertTrue("Expected opaque core inside face contour, alpha=$coreAlpha", coreAlpha >= 230)
        assertTrue(
            "Expected soft feathering near cheek contour edge (0 < alpha < coreAlpha), got edge=$edgeFeatherAlpha core=$coreAlpha",
            edgeFeatherAlpha in 1 until coreAlpha
        )
        assertEquals(0, outsideJawCornerAlpha)
    }

    @Test
    fun shieldOverlayRendererFollowsCurvedFaceContourWithoutBleedingIntoBoundingBoxCorners() {
        val w = 260
        val h = 260
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val blurredBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(210, 175, 145))
        }
        val taperedContour = listOf(
            PointF(130f, 60f),
            PointF(152f, 64f),
            PointF(168f, 78f),
            PointF(178f, 102f),
            PointF(176f, 126f),
            PointF(166f, 148f),
            PointF(152f, 166f),
            PointF(138f, 178f),
            PointF(130f, 180f),
            PointF(122f, 178f),
            PointF(108f, 166f),
            PointF(94f, 148f),
            PointF(84f, 126f),
            PointF(82f, 102f),
            PointF(92f, 78f),
            PointF(108f, 64f)
        )

        ShieldOverlayRenderer.drawBlurredRegion(
            canvas = canvas,
            rect = RectF(82f, 60f, 178f, 180f),
            viewW = w.toFloat(),
            viewH = h.toFloat(),
            blurredBmp = blurredBmp,
            baseColor = Color.rgb(18, 28, 30),
            centerAlpha = 240,
            bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
            maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
            },
            fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG),
            srcRect = Rect(),
            gradMatrix = Matrix(),
            isHorizontalBand = false,
            angleDeg = 0f,
            contourPoints = taperedContour
        )

        assertTrue(Color.alpha(output.getPixel(130, 118)) >= 240)
        assertTrue(Color.alpha(output.getPixel(130, 148)) >= 240)
        // Soft feathered edge near cheek perimeter is intermediate
        val edgeAlpha = Color.alpha(output.getPixel(171, 118))
        assertTrue("Expected soft feathering at cheek contour edge, got $edgeAlpha", edgeAlpha in 10..240)
        // Bounding-box corners outside the tapered contour remain 100% transparent
        assertEquals(0, Color.alpha(output.getPixel(86, 168)))
        assertEquals(0, Color.alpha(output.getPixel(174, 168)))
        assertEquals(0, Color.alpha(output.getPixel(85, 65)))
        assertEquals(0, Color.alpha(output.getPixel(175, 65)))
    }

    @Test
    fun fullFaceSoftContourBlurCoversForeheadCheeksAndChinBroadlyWithoutNarrowCrop() {
        val width = 260
        val height = 280
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val bgColor = Color.rgb(30, 62, 110)
        val hairColor = Color.rgb(25, 20, 18)
        val neckColor = Color.rgb(212, 168, 140)
        val skinColor = Color.rgb(232, 184, 152)

        canvas.drawColor(bgColor)
        canvas.drawRect(112f, 174f, 148f, 220f, Paint().apply { color = neckColor })
        canvas.drawOval(RectF(56f, 32f, 204f, 188f), Paint().apply { color = hairColor })

        val faceContour = listOf(
            PointF(130f, 60f),
            PointF(152f, 64f),
            PointF(168f, 78f),
            PointF(178f, 102f),
            PointF(176f, 126f),
            PointF(166f, 148f),
            PointF(152f, 166f),
            PointF(138f, 178f),
            PointF(130f, 180f),
            PointF(122f, 178f),
            PointF(108f, 166f),
            PointF(94f, 148f),
            PointF(84f, 126f),
            PointF(82f, 102f),
            PointF(92f, 78f),
            PointF(108f, 64f)
        )
        val facePath = android.graphics.Path()
        BlurRenderer.buildSmoothClosedContourPath(faceContour, 130f, 120f, 1.0f, 1.0f, facePath)
        canvas.drawPath(facePath, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = skinColor })

        val regionWithContour = DetectedFaceRegion(
            trackingId = 41,
            bounds = RectF(82f, 60f, 178f, 180f),
            faceContour = faceContour,
            facialFeaturesBounds = RectF(104f, 88f, 156f, 142f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val contourDetection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(regionWithContour.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 4L,
            faceRegions = listOf(regionWithContour)
        )

        val contourOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = contourDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f,
            tightFacialFeaturesOnly = false,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.PERIPHERAL_FACE_SOFT
        )!!

        // Forehead, outer cheek (~78% radius), and chin receive strong full-face coverage rather than narrow center-only blur
        assertTrue(Color.alpha(contourOverlay.getPixel(130, 76)) >= 210)
        assertTrue(Color.alpha(contourOverlay.getPixel(94, 118)) >= 210)
        assertTrue(Color.alpha(contourOverlay.getPixel(166, 118)) >= 210)
        assertTrue(Color.alpha(contourOverlay.getPixel(130, 164)) >= 210)
        // Hair, neck, and box corners remain untouched
        assertEquals(0, Color.alpha(contourOverlay.getPixel(130, 46)))
        assertEquals(0, Color.alpha(contourOverlay.getPixel(130, 194)))
        assertEquals(0, Color.alpha(contourOverlay.getPixel(86, 168)))

        // Fallback without ML Kit contour still covers full face bounds (not shrunk to facialFeaturesBounds)
        val fallbackRegion = regionWithContour.copy(faceContour = emptyList())
        val fallbackOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = contourDetection.copy(faceRegions = listOf(fallbackRegion)),
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f,
            tightFacialFeaturesOnly = false,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.PERIPHERAL_FACE_SOFT
        )!!
        assertTrue(Color.alpha(fallbackOverlay.getPixel(130, 76)) >= 200)
        assertTrue(Color.alpha(fallbackOverlay.getPixel(130, 164)) >= 200)
    }

    @Test
    fun cameraGaussianBlurPreservesNaturalColorAndExpandsWithSmoothFadeToZero() {
        val width = 480
        val height = 640
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        // Cool gray-blue room background
        canvas.drawColor(Color.rgb(90, 96, 108))
        // Warm illuminated face inside cool background (e.g. bright peach forehead, rosy cheek)
        val faceBounds = RectF(150f, 180f, 330f, 410f)
        val warmForehead = Color.rgb(240, 188, 148)
        val rosyCheek = Color.rgb(225, 132, 118)
        canvas.drawOval(faceBounds, Paint().apply { color = warmForehead })
        canvas.drawCircle(240f, 325f, 45f, Paint().apply { color = rosyCheek })

        val contour = BlurRenderer.buildAnatomicalFaceContourPoints(faceBounds)
        val faceRegion = DetectedFaceRegion(
            trackingId = 77,
            bounds = faceBounds,
            faceContour = contour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceBounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 4L,
            faceRegions = listOf(faceRegion)
        )

        val cameraOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.85f,
            grayscale = false,
            tightFacialFeaturesOnly = false,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.PERIPHERAL_FACE_SOFT
        )!!

        // 1. Center overlay preserves warm skin hue (R noticeably higher than B) instead of turning into a flat gray mass
        val centerPixel = cameraOverlay.getPixel(240, 295)
        assertTrue(Color.alpha(centerPixel) >= 245)
        assertTrue(
            "Expected natural warm skin tone in camera Gaussian blur, got R=${Color.red(centerPixel)} B=${Color.blue(centerPixel)}",
            Color.red(centerPixel) - Color.blue(centerPixel) >= 35
        )
        // Also retains smooth local variation between bright forehead and rosy cheek rather than 1 flat pixel color
        val foreheadPixel = cameraOverlay.getPixel(240, 230)
        val cheekPixel = cameraOverlay.getPixel(240, 325)
        assertTrue(
            kotlin.math.abs(Color.green(foreheadPixel) - Color.green(cheekPixel)) >= 6
        )

        // 2. Expanded coverage reaches past raw contour edge (1.03x raw width) smoothly, fading out gently to 0 near 1.15x
        val expandedZonePixel = cameraOverlay.getPixel(333, 295) // just outside raw bounds right=330
        assertTrue(
            "Expected expanded blur coverage slightly beyond raw contour edge, got alpha=${Color.alpha(expandedZonePixel)}",
            Color.alpha(expandedZonePixel) in 1..200
        )

        // 3. Grayscale toggle turns the exact same overlay monochrome without altering coverage
        val grayCameraOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.85f,
            grayscale = true,
            tightFacialFeaturesOnly = false,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.PERIPHERAL_FACE_SOFT
        )!!
        val grayCenter = grayCameraOverlay.getPixel(240, 295)
        assertTrue(kotlin.math.abs(Color.red(grayCenter) - Color.green(grayCenter)) <= 2)
        assertTrue(kotlin.math.abs(Color.green(grayCenter) - Color.blue(grayCenter)) <= 2)
    }

    @Test
    fun pickedImageAndVideoFacialFeaturesOnlyKeepsHairAndEarsClear() {
        val width = 320
        val height = 360
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        canvas.drawColor(Color.rgb(230, 232, 236))

        // Hair cap above forehead (y: 44..94) and ears on left/right (x: 78..94 and 226..242)
        val hairPaint = Paint().apply { color = Color.rgb(38, 28, 22) }
        val earPaint = Paint().apply { color = Color.rgb(218, 174, 146) }
        val skinPaint = Paint().apply { color = Color.rgb(232, 188, 158) }
        canvas.drawOval(RectF(86f, 44f, 234f, 150f), hairPaint)
        canvas.drawOval(RectF(78f, 130f, 98f, 178f), earPaint)
        canvas.drawOval(RectF(222f, 130f, 242f, 178f), earPaint)
        canvas.drawOval(RectF(96f, 86f, 224f, 246f), skinPaint)

        val faceBounds = RectF(96f, 86f, 224f, 246f)
        val facialFeaturesBounds = RectF(118f, 128f, 202f, 206f)
        val contour = BlurRenderer.buildAnatomicalFaceContourPoints(faceBounds)
        val region = DetectedFaceRegion(
            trackingId = 91,
            bounds = faceBounds,
            faceContour = contour,
            facialFeaturesBounds = facialFeaturesBounds,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.97f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceBounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 3L,
            faceRegions = listOf(region)
        )

        val tightOverlay = BlurRenderer.renderFilteredOverlayOnly(
            source = source,
            detection = detection,
            personFilter = PersonFilter.WOMEN_ONLY,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.88f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!

        // Central facial features (eyes/nose/mouth) are firmly blurred
        assertTrue(Color.alpha(tightOverlay.getPixel(160, 166)) >= 210)
        // Hair above forehead and ears on both sides remain completely unblurred
        assertEquals(0, Color.alpha(tightOverlay.getPixel(160, 68)))
        assertEquals(0, Color.alpha(tightOverlay.getPixel(88, 154)))
        assertEquals(0, Color.alpha(tightOverlay.getPixel(232, 154)))

        // Fallback without landmark bounds also leaves hair & ears clear
        val fallbackDetection = detection.copy(
            faceRegions = listOf(region.copy(facialFeaturesBounds = null))
        )
        val fallbackTightOverlay = BlurRenderer.renderFilteredOverlayOnly(
            source = source,
            detection = fallbackDetection,
            personFilter = PersonFilter.WOMEN_ONLY,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.88f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        assertTrue(Color.alpha(fallbackTightOverlay.getPixel(160, 166)) >= 190)
        assertEquals(0, Color.alpha(fallbackTightOverlay.getPixel(160, 68)))
        assertEquals(0, Color.alpha(fallbackTightOverlay.getPixel(88, 154)))
        assertEquals(0, Color.alpha(fallbackTightOverlay.getPixel(232, 154)))
    }

    @Test
    fun activeShieldSquareBoxMaskCoversMatchedPersonAsSquareAndLeavesOthersClear() {
        val width = 320
        val height = 320
        val outBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(outBitmap)

        val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        }
        val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val srcRect = Rect()
        val gradMatrix = Matrix()
        val scratch = ShieldOverlayRenderer.OverlayRenderScratch()

        // Rect slightly taller than wide (96x116) -> squared to ~116x116 around center (160, 160)
        val targetRect = RectF(112f, 102f, 208f, 218f)
        ShieldOverlayRenderer.drawBlurredRegion(
            canvas = canvas,
            rect = targetRect,
            viewW = width.toFloat(),
            viewH = height.toFloat(),
            blurredBmp = null,
            baseColor = Color.rgb(20, 28, 32),
            centerAlpha = 240,
            bitmapPaint = bitmapPaint,
            maskDstInPaint = maskDstInPaint,
            fallbackPaint = fallbackPaint,
            srcRect = srcRect,
            gradMatrix = gradMatrix,
            isHorizontalBand = false,
            scratch = scratch,
            useSquareBoxMask = true
        )

        // Square corners near inner bounds (radius ~58px -> box [102..218]) must be filled, unlike an oval/circle
        assertTrue(Color.alpha(outBitmap.getPixel(160, 160)) >= 230)
        assertTrue(Color.alpha(outBitmap.getPixel(110, 110)) >= 220)
        assertTrue(Color.alpha(outBitmap.getPixel(210, 210)) >= 220)
        // Pixels outside the square remain transparent
        assertEquals(0, Color.alpha(outBitmap.getPixel(85, 160)))
        assertEquals(0, Color.alpha(outBitmap.getPixel(160, 85)))

        // Also verify BlurRenderer SQUARE_BOX + StrictPersonFilter masks matched woman & excludes man
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        Canvas(source).drawColor(Color.rgb(215, 185, 165))
        val womanRect = RectF(40f, 80f, 130f, 184f)
        val manRect = RectF(190f, 80f, 280f, 184f)
        val browserDetection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(womanRect, manRect),
            personCoveragePercent = 0,
            detectedFacesCount = 2,
            processingTimeMs = 2L,
            faceRegions = listOf(
                DetectedFaceRegion(
                    trackingId = 1,
                    bounds = womanRect,
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.96f
                ),
                DetectedFaceRegion(
                    trackingId = 2,
                    bounds = manRect,
                    gender = DetectedGender.MALE,
                    femaleConfidence = 0.03f
                )
            )
        )
        val browserOverlay = BlurRenderer.renderFilteredOverlayOnly(
            source = source,
            detection = browserDetection,
            personFilter = PersonFilter.WOMEN_ONLY,
            style = BlurStyle.SOLID_BLACK,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f,
            faceMaskShape = FaceMaskShape.SQUARE_BOX
        )!!
        assertTrue(Color.alpha(browserOverlay.getPixel(85, 132)) >= 220)
        // Corner inside woman's squared box is covered while man's region stays completely clear
        assertTrue(Color.alpha(browserOverlay.getPixel(48, 92)) >= 140)
        assertEquals(0, Color.alpha(browserOverlay.getPixel(235, 132)))
    }

    @Test
    fun detectLandmarksFirstBuildsConvexFeatureContourExcludingHairEarsAndNeckAndBlursDirectly() {
        val width = 320
        val height = 380
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val bgColor = Color.rgb(42, 54, 72)
        val hairColor = Color.rgb(28, 22, 18)
        val earColor = Color.rgb(212, 166, 138)
        val neckColor = Color.rgb(210, 164, 136)
        val faceColor = Color.rgb(232, 186, 154)

        canvas.drawColor(bgColor)
        canvas.drawRect(136f, 250f, 184f, 320f, Paint().apply { color = neckColor })
        canvas.drawOval(RectF(80f, 44f, 240f, 172f), Paint().apply { color = hairColor })
        canvas.drawOval(RectF(74f, 146f, 94f, 198f), Paint().apply { color = earColor })
        canvas.drawOval(RectF(226f, 146f, 246f, 198f), Paint().apply { color = earColor })

        val faceBounds = RectF(94f, 88f, 226f, 254f)
        val outerContour = BlurRenderer.buildAnatomicalFaceContourPoints(faceBounds)
        val facePath = android.graphics.Path()
        BlurRenderer.buildSmoothClosedContourPath(outerContour, faceBounds.centerX(), faceBounds.centerY(), 1f, 1f, facePath)
        canvas.drawPath(facePath, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = faceColor })

        // Distinct inner facial landmarks: eyebrows, eyes, nose, cheeks, lips
        canvas.drawRect(118f, 130f, 146f, 135f, Paint().apply { color = Color.rgb(25, 20, 18) })
        canvas.drawRect(174f, 130f, 202f, 135f, Paint().apply { color = Color.rgb(25, 20, 18) })
        canvas.drawCircle(132f, 148f, 6f, Paint().apply { color = Color.rgb(18, 18, 22) })
        canvas.drawCircle(188f, 148f, 6f, Paint().apply { color = Color.rgb(18, 18, 22) })
        canvas.drawRect(154f, 152f, 166f, 182f, Paint().apply { color = Color.rgb(198, 148, 120) })
        canvas.drawRect(138f, 200f, 182f, 212f, Paint().apply { color = Color.rgb(168, 52, 62) })

        val detectedFeaturePoints = listOf(
            PointF(118f, 130f), PointF(132f, 128f), PointF(146f, 132f), // left eyebrow
            PointF(174f, 132f), PointF(188f, 128f), PointF(202f, 130f), // right eyebrow
            PointF(122f, 148f), PointF(142f, 148f),                       // left eye
            PointF(178f, 148f), PointF(198f, 148f),                       // right eye
            PointF(160f, 150f), PointF(152f, 180f), PointF(168f, 180f),   // nose
            PointF(124f, 178f), PointF(196f, 178f),                       // cheeks
            PointF(138f, 204f), PointF(160f, 212f), PointF(182f, 204f)    // mouth
        )

        val envelope = PersonDetectorEngine.buildFacialFeaturesEnvelope(
            faceBounds = faceBounds,
            faceContour = outerContour,
            featurePoints = detectedFeaturePoints
        )
        assertNotNull(envelope.bounds)
        assertTrue(envelope.contour.size >= 6)

        val region = DetectedFaceRegion(
            trackingId = 101,
            bounds = faceBounds,
            faceContour = outerContour,
            leftEyeCenter = PointF(132f, 148f),
            rightEyeCenter = PointF(188f, 148f),
            facialFeaturesBounds = envelope.bounds,
            facialFeaturesContour = envelope.contour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceBounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 4L,
            faceRegions = listOf(region)
        )

        val blurred = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f,
            grayscale = false,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )

        // Eyes, nose, and mouth landmarks are obscured cleanly
        assertNotEquals(Color.rgb(18, 18, 22), blurred.getPixel(132, 148))
        assertNotEquals(Color.rgb(18, 18, 22), blurred.getPixel(188, 148))
        assertNotEquals(Color.rgb(168, 52, 62), blurred.getPixel(160, 206))

        // Hair above forehead, ears on both sides, neck below chin, and background remain completely untouched
        assertEquals(hairColor, blurred.getPixel(160, 68))
        assertEquals(earColor, blurred.getPixel(84, 172))
        assertEquals(earColor, blurred.getPixel(236, 172))
        assertEquals(neckColor, blurred.getPixel(160, 280))
        assertEquals(bgColor, blurred.getPixel(20, 20))
    }

    @Test
    fun distantSmallFaceInferenceDimensionsUpscaleWhenFacialFeaturesOnlyEnabled() {
        // Modest 640x480 photo in facialFeaturesOnly mode upscales smoothly to detect small/distant faces
        val (upW, upH) = PersonDetectorEngine.computeInferenceDimensions(
            srcW = 640,
            srcH = 480,
            powerProfile = PowerProfile.HIGH_PRECISION,
            streamMode = false,
            facialFeaturesOnly = true
        )
        assertTrue("Expected upscaled width > 640 for distant faces, got $upW", upW > 900)
        assertTrue("Expected aspect ratio preserved, got ${upW}x$upH", kotlin.math.abs((upW.toFloat() / upH.toFloat()) - (640f / 480f)) < 0.03f)

        // Streamed video in facialFeaturesOnly mode retains higher resolution cap (up to 960px on HIGH_PRECISION)
        val (vidW, vidH) = PersonDetectorEngine.computeInferenceDimensions(
            srcW = 1280,
            srcH = 720,
            powerProfile = PowerProfile.HIGH_PRECISION,
            streamMode = true,
            facialFeaturesOnly = true
        )
        assertEquals(960, vidW)
        assertEquals(540, vidH)

        // Tiny distant face (28x34px inside 960x640 frame) still builds landmark envelope & blurs facial features
        val distantFaceBounds = RectF(460f, 180f, 488f, 214f)
        val distantFeaturePts = listOf(
            PointF(466f, 190f), PointF(471f, 189f),
            PointF(477f, 189f), PointF(482f, 190f),
            PointF(468f, 194f), PointF(480f, 194f),
            PointF(474f, 200f), PointF(470f, 206f), PointF(478f, 206f)
        )
        val envelope = PersonDetectorEngine.buildFacialFeaturesEnvelope(
            faceBounds = distantFaceBounds,
            faceContour = emptyList(),
            featurePoints = distantFeaturePts
        )
        assertNotNull(envelope.bounds)
        assertTrue(envelope.contour.size >= 6)

        val scene = Bitmap.createBitmap(960, 640, Bitmap.Config.ARGB_8888)
        Canvas(scene).apply {
            drawColor(Color.rgb(60, 82, 98))
            drawRect(distantFaceBounds, Paint().apply { color = Color.rgb(228, 182, 152) })
            drawCircle(470f, 194f, 2.5f, Paint().apply { color = Color.rgb(20, 20, 24) })
            drawCircle(478f, 194f, 2.5f, Paint().apply { color = Color.rgb(20, 20, 24) })
        }
        val distantOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = scene,
            detection = DetectionMaskResult(
                maskBitmap = null,
                faceBounds = listOf(distantFaceBounds),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 2L,
                faceRegions = listOf(
                    DetectedFaceRegion(
                        trackingId = 303,
                        bounds = distantFaceBounds,
                        leftEyeCenter = PointF(470f, 194f),
                        rightEyeCenter = PointF(478f, 194f),
                        facialFeaturesBounds = envelope.bounds,
                        facialFeaturesContour = envelope.contour,
                        gender = DetectedGender.FEMALE,
                        femaleConfidence = 0.95f
                    )
                )
            ),
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            grayscale = true,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        val distantCenter = distantOverlay.getPixel(474, 197)
        assertTrue(Color.alpha(distantCenter) >= 210)
        assertTrue(kotlin.math.abs(Color.red(distantCenter) - Color.green(distantCenter)) <= 3)
        // Nearby background outside distant face stays transparent
        assertEquals(0, Color.alpha(distantOverlay.getPixel(430, 197)))
    }

    @Test
    fun tiltedFaceContourAndTrackedAnglesRotateBlurAlongHeadRollRightAndLeft() {
        val width = 320
        val height = 360
        val faceBounds = RectF(90f, 90f, 230f, 260f)
        val cx = faceBounds.centerX()
        val cy = faceBounds.centerY()

        fun rotatePt(x: Float, y: Float, angleDeg: Float): PointF {
            val rad = Math.toRadians(angleDeg.toDouble())
            val cosA = kotlin.math.cos(rad).toFloat()
            val sinA = kotlin.math.sin(rad).toFloat()
            val dx = x - cx
            val dy = y - cy
            return PointF(cx + dx * cosA - dy * sinA, cy + dx * sinA + dy * cosA)
        }

        // Right-tilted (+30 deg clockwise) eye centers and facial landmarks
        val rightTiltFeatures = listOf(
            rotatePt(126f, 134f, 30f), rotatePt(194f, 134f, 30f),
            rotatePt(136f, 152f, 30f), rotatePt(184f, 152f, 30f),
            rotatePt(160f, 174f, 30f),
            rotatePt(140f, 206f, 30f), rotatePt(180f, 206f, 30f)
        )
        val rightEnvelope = PersonDetectorEngine.buildFacialFeaturesEnvelope(
            faceBounds = faceBounds,
            faceContour = emptyList(),
            featurePoints = rightTiltFeatures,
            headEulerAngleZ = 30f
        )
        assertNotNull(rightEnvelope.bounds)
        assertTrue(rightEnvelope.contour.size >= 8)

        val screenLeftEyeRightTilt = rotatePt(136f, 152f, 30f)
        val screenRightEyeRightTilt = rotatePt(184f, 152f, 30f)
        val rightRegion = DetectedFaceRegion(
            trackingId = 401,
            bounds = faceBounds,
            leftEyeCenter = screenRightEyeRightTilt,
            rightEyeCenter = screenLeftEyeRightTilt,
            headEulerAngleZ = 30f,
            facialFeaturesBounds = rightEnvelope.bounds,
            facialFeaturesContour = rightEnvelope.contour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detectionRight = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceBounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 3L,
            faceRegions = listOf(rightRegion)
        )
        val extractedRight = PersonMotionTracker.extractTargetBounds(
            result = detectionRight,
            target = BlurTarget.FULL_FACE,
            frameWidth = width,
            frameHeight = height,
            allowSilhouetteFallback = false
        )
        assertEquals(1, extractedRight.eyeAnglesDeg.size)
        assertEquals(30f, extractedRight.eyeAnglesDeg[0], 0.5f)

        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(225, 182, 154))
        }
        val rightTiltOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detectionRight,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        assertTrue(Color.alpha(rightTiltOverlay.getPixel(screenLeftEyeRightTilt.x.toInt(), screenLeftEyeRightTilt.y.toInt())) >= 180)
        assertTrue(Color.alpha(rightTiltOverlay.getPixel(screenRightEyeRightTilt.x.toInt(), screenRightEyeRightTilt.y.toInt())) >= 180)
        assertEquals(0, Color.alpha(rightTiltOverlay.getPixel(160, 42)))

        // Tracked fallback EYES_ONLY strip with explicit +35 deg clockwise vs -35 deg counter-clockwise tilt
        val trackedRegion = listOf(RectF(0.28f, 0.36f, 0.72f, 0.50f))
        val emptyDetection = DetectionMaskResult(null, emptyList(), 0, 0, 1L)
        val matchedAnglesPos = PersonMotionTracker.matchAnglesToPredictedBounds(
            predictedBounds = trackedRegion,
            detectedBounds = trackedRegion,
            detectedAnglesDeg = listOf(35f)
        )
        assertEquals(35f, matchedAnglesPos[0], 0.01f)

        val overlayPos = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = emptyDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.90f,
            trackedNormalizedRegions = trackedRegion,
            trackedAnglesDeg = matchedAnglesPos,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        val overlayNeg = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = emptyDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.90f,
            trackedNormalizedRegions = trackedRegion,
            trackedAnglesDeg = listOf(-35f),
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!

        // At +35 deg clockwise, right-lower side (201, 184) is inside tilted strip while right-upper (201, 126) stays clear;
        // at -35 deg counter-clockwise, the opposite diagonal (201, 126) is blurred while (201, 184) stays clear
        assertTrue(Color.alpha(overlayPos.getPixel(201, 184)) > Color.alpha(overlayPos.getPixel(201, 126)) + 100)
        assertTrue(Color.alpha(overlayNeg.getPixel(201, 126)) > Color.alpha(overlayNeg.getPixel(201, 184)) + 100)
    }

    @Test
    fun mlKitAccelerationStoreReady_createsDirectoryAndAnalyticsFileEvenIfBlockedByRegularFile() {
        val context = org.robolectric.RuntimeEnvironment.getApplication()
        val filesDir = context.filesDir
        val accelDir = java.io.File(filesDir, "com.google.mlkit.acceleration")
        accelDir.deleteRecursively()
        // Create a blocking regular file at the directory path first
        assertTrue(accelDir.createNewFile())
        assertTrue(accelDir.isFile)

        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(context)

        assertTrue(accelDir.exists())
        assertTrue(accelDir.isDirectory)
        val analyticsFile = java.io.File(accelDir, "com.google.perception.acceleration_analytics_storage_v2")
        assertTrue(analyticsFile.exists())
        assertTrue(analyticsFile.isFile)
    }

    @Test
    fun temporalPersistence_holdsThroughAntiFlickerAndHandOcclusion_andClearsOnSceneCutOrDeparture() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = 18,
            holdGracePeriodMs = PersonMotionTracker.OCCLUSION_PERSISTENCE_GRACE_MS,
            strictExpirationTtlMs = null
        )
        val targetRect = RectF(0.25f, 0.20f, 0.55f, 0.72f)

        // Frame 1: Initial detection
        val res1 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(targetRect),
            nowElapsedMs = 1000L
        )
        assertEquals(1, res1.tracks.size)
        assertFalse(res1.heldByAntiFlicker)
        assertFalse(res1.heldByOcclusion)

        // Frame 2 (+150ms): Blink / minor head turn (no occlusion flag) -> anti-flicker hold (320ms window)
        val resAntiFlicker = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1150L,
            foregroundOcclusionConfirmed = false
        )
        assertEquals(1, resAntiFlicker.tracks.size)
        assertTrue(resAntiFlicker.heldByAntiFlicker)

        // Frame 3 (+380ms): Hand/fingers block the face, foreground occlusion confirmed -> stays blurred (550ms window)
        val resOcclusion = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1380L,
            foregroundOcclusionConfirmed = true
        )
        assertEquals(1, resOcclusion.tracks.size)
        assertTrue(resOcclusion.heldByOcclusion)

        // Frame 4 (+570ms): Exceeds 550ms occlusion window -> drops cleanly
        val resExpired = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1570L,
            foregroundOcclusionConfirmed = true
        )
        assertTrue(resExpired.tracks.isEmpty())

        // Re-lock and verify immediate clearing on background departure & scene cut
        tracker.updateWithPersistence(listOf(targetRect), nowElapsedMs = 2000L)
        val resDeparture = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 2050L,
            foregroundOcclusionConfirmed = false,
            backgroundDepartureConfirmed = true
        )
        assertTrue(resDeparture.tracks.isEmpty())
        assertTrue(resDeparture.clearedBySceneCutOrDeparture)

        tracker.updateWithPersistence(listOf(targetRect), nowElapsedMs = 3000L)
        val resSceneCut = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(targetRect),
            nowElapsedMs = 3030L,
            sceneCut = true
        )
        assertEquals(1, resSceneCut.tracks.size)
        assertTrue(resSceneCut.clearedBySceneCutOrDeparture)
    }

    @Test
    fun facelessBodyAttireRules_supportWomenBodyCuesAndSymmetricMenBodyCuesWithoutBlurringAnimals() {
        val womanCardiganLabels = listOf(
            com.example.shared.SharedSubjectLabel("Person", 0.90f),
            com.example.shared.SharedSubjectLabel("Cardigan", 0.84f),
            com.example.shared.SharedSubjectLabel("Female", 0.80f)
        )
        assertFalse(com.example.shared.SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(womanCardiganLabels, true))
        val womanBias = com.example.shared.SharedSpeciesFilterRules.computeBodyAuxiliaryGenderBias(womanCardiganLabels)
        assertTrue("Expected positive female body bias, got $womanBias", womanBias >= 0.12f)

        val manBlazerLabels = listOf(
            com.example.shared.SharedSubjectLabel("Person", 0.90f),
            com.example.shared.SharedSubjectLabel("Blazer", 0.86f),
            com.example.shared.SharedSubjectLabel("Menswear", 0.82f)
        )
        assertFalse(com.example.shared.SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(manBlazerLabels, true))
        val manBias = com.example.shared.SharedSpeciesFilterRules.computeBodyAuxiliaryGenderBias(manBlazerLabels)
        assertTrue("Expected negative male body bias, got $manBias", manBias <= -0.12f)

        val catLabels = listOf(
            com.example.shared.SharedSubjectLabel("Cat", 0.92f),
            com.example.shared.SharedSubjectLabel("Pet", 0.88f)
        )
        assertTrue(com.example.shared.SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(catLabels, true))
    }

    @Test
    fun fullBodyFallbackWomanCoversEntireBodyOnlyInFullPersonAndRespectsStrictModeRouting() {
        val w = 240
        val h = 360
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(210, 185, 165))
        }
        val bodyRect = RectF(60f, 36f, 180f, 324f)
        val fallbackRegion = DetectedFaceRegion(
            trackingId = null,
            bounds = bodyRect,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.86f,
            isFullBodyFallback = true
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(bodyRect),
            personCoveragePercent = 35,
            detectedFacesCount = 1,
            processingTimeMs = 4L,
            faceRegions = listOf(fallbackRegion)
        )

        // Strict EYES_ONLY must reject full-body fallback completely
        val extractedEyes = PersonMotionTracker.extractTargetBounds(
            result = detection,
            target = BlurTarget.EYES_ONLY,
            frameWidth = w,
            frameHeight = h,
            allowSilhouetteFallback = true
        )
        assertTrue("EYES_ONLY must not emit full-body fallback", extractedEyes.normalizedBounds.isEmpty())

        // FULL_PERSON covers entire body from head to toe
        val extractedBody = PersonMotionTracker.extractTargetBounds(
            result = detection,
            target = BlurTarget.FULL_PERSON,
            frameWidth = w,
            frameHeight = h,
            allowSilhouetteFallback = true
        )
        assertEquals(1, extractedBody.normalizedBounds.size)
        val normBody = extractedBody.normalizedBounds[0]
        assertTrue("Expected full body height >= 0.75 in FULL_PERSON, got ${normBody.height()}", normBody.height() >= 0.75f)

        val bodyOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.90f
        )!!
        assertTrue(Color.alpha(bodyOverlay.getPixel(120, 95)) >= 210)
        assertTrue(Color.alpha(bodyOverlay.getPixel(120, 260)) >= 210)
        assertEquals(0, Color.alpha(bodyOverlay.getPixel(15, 180)))

        // FULL_FACE clamps strictly to upper head only
        val faceOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f
        )!!
        assertTrue(Color.alpha(faceOverlay.getPixel(120, 80)) >= 180)
        assertEquals(0, Color.alpha(faceOverlay.getPixel(120, 260)))
    }

    @Test
    fun expandedFemaleAttireTokensBiasPositiveWhileNeutralLabelsStayZero() {
        val shawlPurseBias = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(
                SubjectLabelScore("Person", 0.92f),
                SubjectLabelScore("Shawl", 0.84f),
                SubjectLabelScore("Purse", 0.78f)
            )
        )
        assertTrue("Shawl + purse should bias positively toward female body, got $shawlPurseBias", shawlPurseBias >= 0.12f)

        val neutralClothingBias = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(
                SubjectLabelScore("Person", 0.95f),
                SubjectLabelScore("Clothing", 0.90f),
                SubjectLabelScore("Hair", 0.86f)
            )
        )
        assertEquals(0f, neutralClothingBias, 0.001f)
    }

    @Test
    fun steadyTrackerHoldsThroughBlinkAndReacquiresCleanlyWithoutFlicker() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = 18,
            holdGracePeriodMs = PersonMotionTracker.OCCLUSION_PERSISTENCE_GRACE_MS,
            strictExpirationTtlMs = null
        )
        val box1 = RectF(0.30f, 0.22f, 0.54f, 0.56f)
        val init = tracker.updateWithPersistence(listOf(box1), nowElapsedMs = 100L)
        assertEquals(1, init.tracks.size)
        val trackId = init.tracks[0].trackId

        // 240ms miss (blink / quick angle shift, stationary background) stays locked to same trackId
        val blinkHold = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 340L,
            foregroundOcclusionConfirmed = false,
            backgroundDepartureConfirmed = false,
            antiFlickerGraceMs = 280L
        )
        assertEquals(1, blinkHold.tracks.size)
        assertEquals(trackId, blinkHold.tracks[0].trackId)
        assertTrue(blinkHold.heldByAntiFlicker)

        // Face re-appears slightly shifted -> keeps same trackId smoothly
        val reacquired = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.32f, 0.23f, 0.56f, 0.57f)),
            nowElapsedMs = 380L
        )
        assertEquals(1, reacquired.tracks.size)
        assertEquals(trackId, reacquired.tracks[0].trackId)
        assertEquals(0, reacquired.tracks[0].framesMissed)
    }

    @Test
    fun cleanCorruptedWebViewSeedFiles_deletesEmptyOrUnsignedSeedsAndPreservesValidSignedSeed() {
        val context = org.robolectric.RuntimeEnvironment.getApplication()
        val dataRoot = context.filesDir.parentFile!!
        val webViewDir = java.io.File(dataRoot, "app_webview")
        webViewDir.deleteRecursively()
        assertTrue(webViewDir.mkdirs())

        val emptySeed = java.io.File(webViewDir, "variations_seed")
        assertTrue(emptySeed.createNewFile())
        // Unsigned seed: field 2 (country = "US") without field 1 (signature)
        val unsignedSeed = java.io.File(webViewDir, "variations_seed_new")
        unsignedSeed.writeBytes(byteArrayOf(0x12, 0x02, 'U'.code.toByte(), 'S'.code.toByte()))
        val stamp = java.io.File(webViewDir, "variations_seed_stamp")
        stamp.writeText("12345")

        val gpuCacheDir = java.io.File(webViewDir, "Default/GPUCache")
        val dawnCacheDir = java.io.File(webViewDir, "Default/DawnCache")
        val cookiesFile = java.io.File(webViewDir, "Default/Cookies")
        assertTrue(gpuCacheDir.mkdirs())
        assertTrue(dawnCacheDir.mkdirs())
        java.io.File(gpuCacheDir, "index").writeText("corrupt")
        java.io.File(dawnCacheDir, "shader").writeText("corrupt")
        cookiesFile.writeText("keep-me")

        GhaddAlBasarApplication.cleanCorruptedWebViewSeedFiles(context)

        assertFalse("Empty variations_seed must be removed", emptySeed.exists())
        assertFalse("Unsigned variations_seed_new must be removed", unsignedSeed.exists())
        assertFalse("Stamp must be cleared when corrupt seeds are removed", stamp.exists())
        assertFalse("Transient GPUCache must be cleaned", gpuCacheDir.exists())
        assertFalse("Transient DawnCache must be cleaned", dawnCacheDir.exists())
        assertTrue("User Cookies must be preserved", cookiesFile.exists())

        // Valid signed seed: field 1 (signature = "sig") + field 2 (country = "US")
        emptySeed.writeBytes(
            byteArrayOf(
                0x0A, 0x03, 's'.code.toByte(), 'i'.code.toByte(), 'g'.code.toByte(),
                0x12, 0x02, 'U'.code.toByte(), 'S'.code.toByte()
            )
        )
        GhaddAlBasarApplication.cleanCorruptedWebViewSeedFiles(context)
        assertTrue("Valid signed seed must be preserved", emptySeed.exists())
    }

    @Test
    fun aiDynamicBlurStrength_adaptsToTargetSizeAndDetail_andRespectsManualOverride() {
        assertTrue("AI auto blur strength must be enabled by default", AppSettings().aiAutoBlurStrength)

        val closeUpHighDetail = BlurRenderer.computeAiTargetStrengthFromMetrics(
            widthRatio = 0.45f,
            heightRatio = 0.52f,
            areaRatio = 0.23f,
            detailScore = 0.90f,
            target = BlurTarget.FULL_FACE
        )
        val distantLowDetail = BlurRenderer.computeAiTargetStrengthFromMetrics(
            widthRatio = 0.08f,
            heightRatio = 0.10f,
            areaRatio = 0.008f,
            detailScore = 0.15f,
            target = BlurTarget.FULL_FACE
        )
        assertTrue(
            "Close-up sharp portrait ($closeUpHighDetail) should receive stronger Gaussian blur than distant low-detail face ($distantLowDetail)",
            closeUpHighDetail > distantLowDetail + 0.10f
        )
        assertTrue(closeUpHighDetail in 0.85f..0.96f)
        assertTrue(distantLowDetail in 0.64f..0.78f)

        val src = Bitmap.createBitmap(240, 240, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(src)
        canvas.drawColor(Color.rgb(210, 195, 185))
        // Draw high-contrast sharp facial details inside a close-up region
        val p = android.graphics.Paint().apply { color = Color.rgb(25, 22, 20) }
        for (y in 40 until 200 step 4) {
            canvas.drawRect(40f, y.toFloat(), 200f, (y + 2).toFloat(), p)
        }
        val closeUpRect = RectF(35f, 35f, 205f, 205f)
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(closeUpRect),
            personCoveragePercent = 50,
            detectedFacesCount = 1,
            processingTimeMs = 1L,
            faceRegions = listOf(
                DetectedFaceRegion(
                    trackingId = 1,
                    bounds = closeUpRect,
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.95f
                )
            )
        )

        val autoResolved = BlurRenderer.resolveEffectiveBlurIntensity(
            source = src,
            detection = detection,
            target = BlurTarget.FULL_FACE,
            baseIntensity = 0.30f,
            aiAutoStrengthEnabled = true
        )
        assertTrue(
            "AI auto strength ($autoResolved) must dynamically scale up for large high-detail face even when base slider is low",
            autoResolved >= 0.84f
        )

        val manualResolved = BlurRenderer.resolveEffectiveBlurIntensity(
            source = src,
            detection = detection,
            target = BlurTarget.FULL_FACE,
            baseIntensity = 0.35f,
            aiAutoStrengthEnabled = false
        )
        assertEquals(
            "Manual user override must be preserved verbatim",
            0.35f,
            manualResolved,
            0.001f
        )
    }

    @Test
    fun facialFeaturesTightCoversFullCheeksBrowsMouthAndChinWithoutSideGapsWhileKeepingHairEarsNeckClear() {
        val width = 320
        val height = 360
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(228, 184, 154))
        }
        val faceBounds = RectF(80f, 80f, 240f, 280f) // w=160, h=200, cx=160, cy=180
        val outerContour = BlurRenderer.buildAnatomicalFaceContourPoints(faceBounds)

        // Realistic ML Kit inner landmarks (note: cheek landmarks are cheek centers, not side edges)
        val featurePoints = listOf(
            PointF(116f, 138f), PointF(132f, 134f), PointF(148f, 138f), // left eyebrow
            PointF(172f, 138f), PointF(188f, 134f), PointF(204f, 138f), // right eyebrow
            PointF(122f, 156f), PointF(144f, 156f),                       // left eye
            PointF(176f, 156f), PointF(198f, 156f),                       // right eye
            PointF(160f, 158f), PointF(150f, 194f), PointF(170f, 194f),   // nose
            PointF(124f, 192f), PointF(196f, 192f),                       // cheek centers
            PointF(134f, 224f), PointF(160f, 232f), PointF(186f, 224f)    // mouth
        )

        val envelope = PersonDetectorEngine.buildFacialFeaturesEnvelope(
            faceBounds = faceBounds,
            faceContour = outerContour,
            featurePoints = featurePoints
        )
        assertNotNull(envelope.bounds)
        assertTrue(envelope.contour.size >= 12)

        val region = DetectedFaceRegion(
            trackingId = 501,
            bounds = faceBounds,
            faceContour = outerContour,
            leftEyeCenter = PointF(133f, 156f),
            rightEyeCenter = PointF(187f, 156f),
            facialFeaturesBounds = envelope.bounds,
            facialFeaturesContour = envelope.contour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceBounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(region)
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!

        // Full cheek-to-cheek & brow-to-chin coverage with zero side/interior gaps
        assertTrue("Left outer cheek must be solidly blurred", Color.alpha(overlay.getPixel(104, 188)) >= 230)
        assertTrue("Right outer cheek must be solidly blurred", Color.alpha(overlay.getPixel(216, 188)) >= 230)
        assertTrue("Left eyebrow/temple side must be solidly blurred", Color.alpha(overlay.getPixel(114, 138)) >= 230)
        assertTrue("Right eyebrow/temple side must be solidly blurred", Color.alpha(overlay.getPixel(206, 138)) >= 230)
        assertTrue("Left mouth corner/lower cheek must be solidly blurred", Color.alpha(overlay.getPixel(126, 224)) >= 230)
        assertTrue("Right mouth corner/lower cheek must be solidly blurred", Color.alpha(overlay.getPixel(194, 224)) >= 230)
        assertTrue("Chin must be solidly blurred", Color.alpha(overlay.getPixel(160, 256)) >= 230)

        // Hair above forehead, ears outside cheeks, and neck below chin remain completely untouched
        assertEquals(0, Color.alpha(overlay.getPixel(160, 62)))
        assertEquals(0, Color.alpha(overlay.getPixel(68, 178)))
        assertEquals(0, Color.alpha(overlay.getPixel(252, 178)))
        assertEquals(0, Color.alpha(overlay.getPixel(160, 298)))
    }

    @Test
    fun facialFeaturesFallbacks_faceContourBoundsAndVideoTracking_coverCheeksAndChinWithoutCenterCollapse() {
        val width = 320
        val height = 360
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(224, 182, 152))
        }
        val faceBounds = RectF(80f, 80f, 240f, 280f)
        val outerContour = BlurRenderer.buildAnatomicalFaceContourPoints(faceBounds)

        // 1. faceContour-only fallback (no facialFeaturesContour / facialFeaturesBounds)
        val contourOnlyDetection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceBounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(
                DetectedFaceRegion(
                    trackingId = 502,
                    bounds = faceBounds,
                    faceContour = outerContour,
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.96f
                )
            )
        )
        val contourFallbackOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = contourOnlyDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        assertTrue(Color.alpha(contourFallbackOverlay.getPixel(108, 186)) >= 210)
        assertTrue(Color.alpha(contourFallbackOverlay.getPixel(212, 186)) >= 210)
        assertTrue(Color.alpha(contourFallbackOverlay.getPixel(160, 246)) >= 210)
        assertEquals(0, Color.alpha(contourFallbackOverlay.getPixel(160, 62)))
        assertEquals(0, Color.alpha(contourFallbackOverlay.getPixel(68, 178)))
        assertEquals(0, Color.alpha(contourFallbackOverlay.getPixel(252, 178)))

        // 2. bounds-only fallback (distant/fast face without contours)
        val boundsOnlyDetection = contourOnlyDetection.copy(
            faceRegions = listOf(contourOnlyDetection.faceRegions[0].copy(faceContour = emptyList()))
        )
        val boundsFallbackOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = boundsOnlyDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        assertTrue(Color.alpha(boundsFallbackOverlay.getPixel(106, 186)) >= 210)
        assertTrue(Color.alpha(boundsFallbackOverlay.getPixel(214, 186)) >= 210)
        assertTrue(Color.alpha(boundsFallbackOverlay.getPixel(160, 250)) >= 210)
        assertEquals(0, Color.alpha(boundsFallbackOverlay.getPixel(160, 62)))

        // 3. trackedNormalizedRegions video tracking fallback under FACIAL_FEATURES_TIGHT
        val trackedOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = DetectionMaskResult(null, emptyList(), 0, 0, 1L),
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            trackedNormalizedRegions = listOf(RectF(80f / width, 80f / height, 240f / width, 280f / height)),
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        assertTrue(Color.alpha(trackedOverlay.getPixel(108, 188)) >= 210)
        assertTrue(Color.alpha(trackedOverlay.getPixel(212, 188)) >= 210)
        assertTrue(Color.alpha(trackedOverlay.getPixel(160, 248)) >= 210)
        assertEquals(0, Color.alpha(trackedOverlay.getPixel(160, 62)))
    }

    @Test
    fun tiltedAndYawedFacialEnvelope_coversVisibleCheekAndMouthCornersAlongRollAngle() {
        val width = 320
        val height = 360
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(225, 180, 150))
        }
        val faceBounds = RectF(80f, 80f, 240f, 280f)
        val cx = faceBounds.centerX()
        val cy = faceBounds.centerY()
        val angleDeg = 25f
        fun rotatePt(x: Float, y: Float): PointF {
            val rad = Math.toRadians(angleDeg.toDouble())
            val cosA = kotlin.math.cos(rad).toFloat()
            val sinA = kotlin.math.sin(rad).toFloat()
            val dx = x - cx
            val dy = y - cy
            return PointF(cx + dx * cosA - dy * sinA, cy + dx * sinA + dy * cosA)
        }

        val outerContour = BlurRenderer.buildAnatomicalFaceContourPoints(faceBounds, headEulerAngleZ = angleDeg)
        val yawedFeatures = listOf(
            rotatePt(126f, 138f), rotatePt(194f, 138f),
            rotatePt(132f, 156f), rotatePt(188f, 156f),
            rotatePt(170f, 184f), // shifted nose on 3/4 yaw
            rotatePt(144f, 222f), rotatePt(190f, 222f)
        )
        val envelope = PersonDetectorEngine.buildFacialFeaturesEnvelope(
            faceBounds = faceBounds,
            faceContour = outerContour,
            featurePoints = yawedFeatures,
            headEulerAngleZ = angleDeg,
            headEulerAngleY = 24f
        )
        val region = DetectedFaceRegion(
            trackingId = 503,
            bounds = faceBounds,
            faceContour = outerContour,
            leftEyeCenter = rotatePt(132f, 156f),
            rightEyeCenter = rotatePt(188f, 156f),
            headEulerAngleZ = angleDeg,
            headEulerAngleY = 24f,
            facialFeaturesBounds = envelope.bounds,
            facialFeaturesContour = envelope.contour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = DetectionMaskResult(null, listOf(faceBounds), 0, 1, 2L, listOf(region)),
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            tightFacialFeaturesOnly = true,
            referenceGaussianStyle = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!

        val rotatedLeftCheek = rotatePt(106f, 188f)
        val rotatedRightCheek = rotatePt(214f, 188f)
        val rotatedChin = rotatePt(160f, 252f)
        val rotatedHairTop = rotatePt(160f, 52f)
        assertTrue(Color.alpha(overlay.getPixel(rotatedLeftCheek.x.toInt(), rotatedLeftCheek.y.toInt())) >= 220)
        assertTrue(Color.alpha(overlay.getPixel(rotatedRightCheek.x.toInt(), rotatedRightCheek.y.toInt())) >= 220)
        assertTrue(Color.alpha(overlay.getPixel(rotatedChin.x.toInt(), rotatedChin.y.toInt())) >= 220)
        assertEquals(0, Color.alpha(overlay.getPixel(rotatedHairTop.x.toInt(), rotatedHairTop.y.toInt())))
    }

    @Test
    fun frameSceneAnalyzer_lightingChangeDoesNotTriggerFalseSceneCut_whileHardCutStillResets() {
        val analyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 26.0f)
        val width = 160
        val height = 120

        fun buildTexturedFrame(brightnessOffset: Int, invertPattern: Boolean = false): Bitmap {
            val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(bmp)
            val paint = Paint()
            for (row in 0 until 6) {
                for (col in 0 until 8) {
                    val base = if (((row + col) % 2 == 0) xor invertPattern) 55 else 155
                    val v = (base + brightnessOffset).coerceIn(0, 255)
                    paint.color = Color.rgb(v, (v + 10).coerceAtMost(255), (v - 8).coerceAtLeast(0))
                    canvas.drawRect(
                        col * 20f,
                        row * 20f,
                        (col + 1) * 20f,
                        (row + 1) * 20f,
                        paint
                    )
                }
            }
            return bmp
        }

        val baseFrame = buildTexturedFrame(brightnessOffset = 0)
        val initialDiff = analyzer.analyzeContextualDiff(baseFrame, emptyList())
        assertEquals(SceneChangeType.SCENE_CUT, initialDiff.changeType)

        // Significant exposure/lighting shift (+34 luma) with same underlying scene structure
        val brightenedFrame = buildTexturedFrame(brightnessOffset = 34)
        val lightingDiff = analyzer.analyzeContextualDiff(brightenedFrame, emptyList())
        assertNotEquals(
            "Global brightness shift should not trigger false SCENE_CUT",
            SceneChangeType.SCENE_CUT,
            lightingDiff.changeType
        )

        // True hard cut (completely inverted structure + high diff) must trigger SCENE_CUT immediately
        val hardCutFrame = buildTexturedFrame(brightnessOffset = 10, invertPattern = true)
        val cutDiff = analyzer.analyzeContextualDiff(hardCutFrame, emptyList())
        assertEquals(SceneChangeType.SCENE_CUT, cutDiff.changeType)
    }

    @Test
    fun videoTrackFaceCache_glidesContourAcrossFastMotionAndMissedFrames_withPersistentTrackId() {
        val width = 320
        val height = 240
        val tracker = PersonMotionTracker(
            maxMissedFrames = 24,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        val cache = com.example.ai.VideoTrackFaceCache()
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(215, 175, 145))
        }

        fun makeFace(cxNorm: Float): Pair<DetectionMaskResult, RectF> {
            val wPx = 64f
            val hPx = 80f
            val left = cxNorm * width - wPx * 0.5f
            val top = 120f - hPx * 0.5f
            val bounds = RectF(left, top, left + wPx, top + hPx)
            val contour = BlurRenderer.buildAnatomicalFaceContourPoints(bounds)
            val region = DetectedFaceRegion(
                trackingId = 77,
                bounds = bounds,
                faceContour = contour,
                facialFeaturesBounds = bounds,
                facialFeaturesContour = contour,
                headEulerAngleZ = 8f,
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.95f
            )
            val det = DetectionMaskResult(
                maskBitmap = null,
                faceBounds = listOf(bounds),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 4L,
                faceRegions = listOf(region)
            )
            val norm = RectF(
                bounds.left / width,
                bounds.top / height,
                bounds.right / width,
                bounds.bottom / height
            )
            return det to norm
        }

        var trackId = -1
        var lastCx = 0.25f
        for (step in 0..4) {
            val cx = 0.25f + step * 0.07f
            lastCx = cx
            val (det, norm) = makeFace(cx)
            val persistence = tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(norm),
                nowElapsedMs = 1000L + step * 50L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS
            )
            assertEquals(1, persistence.tracks.size)
            if (trackId == -1) {
                trackId = persistence.tracks[0].trackId
            } else {
                assertEquals("Track ID should stay locked during fast lateral movement", trackId, persistence.tracks[0].trackId)
            }
            val predicted = persistence.tracks.map { it.predictedBounds(leadScale = 0.82f, padRatio = 0.16f) }
            val stabilized = cache.stabilizeDetectionForTracks(
                rawDetection = det,
                rawExtractedBounds = listOf(norm),
                tracked = persistence.tracks,
                predictedBounds = predicted,
                predictedAngles = listOf(8f),
                frameWidth = width,
                frameHeight = height,
                leadScale = 0.82f
            )
            assertEquals(1, stabilized.detection.faceRegions.size)
        }

        // Simulate 2 missed motion-blurred / hand-occluded frames (+180ms & +380ms)
        val emptyDet = DetectionMaskResult(null, emptyList(), 0, 0, 2L)
        val missed1 = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1380L,
            foregroundOcclusionConfirmed = false,
            antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
            occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS
        )
        assertEquals(1, missed1.tracks.size)
        assertTrue(missed1.heldByAntiFlicker)
        assertTrue("Track should coast forward along velocity", missed1.tracks[0].bounds.centerX() > lastCx)

        val predMissed = missed1.tracks.map { it.predictedBounds(leadScale = 0.82f, padRatio = 0.16f) }
        val stabilizedMissed = cache.stabilizeDetectionForTracks(
            rawDetection = emptyDet,
            rawExtractedBounds = emptyList(),
            tracked = missed1.tracks,
            predictedBounds = predMissed,
            predictedAngles = listOf(8f),
            frameWidth = width,
            frameHeight = height,
            leadScale = 0.82f
        )
        assertEquals("Cached facial contour must glide forward instead of dropping", 1, stabilizedMissed.detection.faceRegions.size)
        assertTrue(stabilizedMissed.detection.faceRegions[0].facialFeaturesContour.isNotEmpty())

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = stabilizedMissed.detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            trackedNormalizedRegions = stabilizedMissed.fallbackTrackedNorms,
            trackedAnglesDeg = stabilizedMissed.fallbackTrackedAngles,
            tightFacialFeaturesOnly = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!
        val coastedPxX = stabilizedMissed.detection.faceRegions[0].bounds.centerX().toInt().coerceIn(0, width - 1)
        val coastedPxY = stabilizedMissed.detection.faceRegions[0].bounds.centerY().toInt().coerceIn(0, height - 1)
        assertTrue(Color.alpha(overlay.getPixel(coastedPxX, coastedPxY)) >= 220)

        // Genuine departure/scene cut clears immediately
        val cleared = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1450L,
            sceneCut = true
        )
        assertTrue(cleared.clearedBySceneCutOrDeparture)
        assertTrue(cleared.tracks.isEmpty())
    }

    @Test
    fun blurRenderer_rendersCoastingTrackedTargetAlongsideDetectedPerson() {
        val width = 340
        val height = 220
        val source = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(200, 170, 150))
        }
        val leftFace = RectF(30f, 50f, 110f, 150f)
        val leftContour = BlurRenderer.buildAnatomicalFaceContourPoints(leftFace)
        val leftRegion = DetectedFaceRegion(
            trackingId = 1,
            bounds = leftFace,
            faceContour = leftContour,
            facialFeaturesBounds = leftFace,
            facialFeaturesContour = leftContour,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(leftFace),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 3L,
            faceRegions = listOf(leftRegion)
        )
        val leftTrackedNorm = RectF(30f / width, 50f / height, 110f / width, 150f / height)
        val rightCoastingNorm = RectF(220f / width, 50f / height, 300f / width, 150f / height)

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f,
            trackedNormalizedRegions = listOf(leftTrackedNorm, rightCoastingNorm),
            tightFacialFeaturesOnly = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!

        // Both the freshly detected person (left) and coasting tracked person (right) must be blurred
        assertTrue(Color.alpha(overlay.getPixel(70, 100)) >= 210)
        assertTrue(Color.alpha(overlay.getPixel(260, 100)) >= 210)
        // Background gap between them remains unblurred
        assertEquals(0, Color.alpha(overlay.getPixel(165, 100)))
    }

    @Test
    fun videoTrackingGrace_exceeds1000ms_glidesSmoothlyWithTiltAndClearsAfterTimeoutOrEdgeExit() {
        assertTrue(PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS >= 1500L)
        assertTrue(PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS > 1000L)
        assertTrue(PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS > 1000L)
        assertTrue(PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES >= 60)

        val width = 360
        val height = 240
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        val cache = com.example.ai.VideoTrackFaceCache()

        fun buildFrame(cxNorm: Float, angleDeg: Float): Pair<DetectionMaskResult, RectF> {
            val wPx = 68f
            val hPx = 86f
            val left = cxNorm * width - wPx * 0.5f
            val top = 120f - hPx * 0.5f
            val bounds = RectF(left, top, left + wPx, top + hPx)
            val contour = BlurRenderer.buildAnatomicalFaceContourPoints(bounds, headEulerAngleZ = angleDeg)
            val region = DetectedFaceRegion(
                trackingId = 91,
                bounds = bounds,
                faceContour = contour,
                facialFeaturesBounds = bounds,
                facialFeaturesContour = contour,
                headEulerAngleZ = angleDeg,
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.94f
            )
            val det = DetectionMaskResult(
                maskBitmap = null,
                faceBounds = listOf(bounds),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 4L,
                faceRegions = listOf(region)
            )
            val norm = RectF(
                bounds.left / width,
                bounds.top / height,
                bounds.right / width,
                bounds.bottom / height
            )
            return det to norm
        }

        var lockedId = -1
        for (i in 0..4) {
            val (det, norm) = buildFrame(0.22f + i * 0.025f, angleDeg = 14f)
            val stepRes = tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(norm),
                nowElapsedMs = 1000L + i * 33L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
            assertEquals(1, stepRes.tracks.size)
            if (lockedId == -1) lockedId = stepRes.tracks[0].trackId
            val predicted = stepRes.tracks.map { it.predictedBounds(leadScale = 0.82f, padRatio = 0.16f) }
            cache.stabilizeDetectionForTracks(
                rawDetection = det,
                rawExtractedBounds = listOf(norm),
                tracked = stepRes.tracks,
                predictedBounds = predicted,
                predictedAngles = listOf(14f),
                frameWidth = width,
                frameHeight = height,
                leadScale = 0.82f
            )
        }

        // Simulate 42 consecutive missed frames (~1400ms > 1000ms) at ~33ms/frame
        val emptyDet = DetectionMaskResult(null, emptyList(), 0, 0, 2L)
        val lastSeenMs = 1000L + 4 * 33L
        var lastCoastedX = 0f
        for (missedIdx in 1..42) {
            val tMs = lastSeenMs + missedIdx * 33L
            val missedRes = tracker.updateWithPersistence(
                detectedNormalizedBounds = emptyList(),
                nowElapsedMs = tMs,
                foregroundOcclusionConfirmed = false,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
            assertEquals("Track must remain alive past 1000ms (t=${tMs - lastSeenMs}ms)", 1, missedRes.tracks.size)
            assertEquals(lockedId, missedRes.tracks[0].trackId)
            assertTrue(missedRes.heldByAntiFlicker)
            lastCoastedX = missedRes.tracks[0].bounds.centerX()

            val pred = missedRes.tracks.map { it.predictedBounds(leadScale = 0.82f, padRatio = 0.16f) }
            val stabilized = cache.stabilizeDetectionForTracks(
                rawDetection = emptyDet,
                rawExtractedBounds = emptyList(),
                tracked = missedRes.tracks,
                predictedBounds = pred,
                predictedAngles = listOf(18f),
                frameWidth = width,
                frameHeight = height,
                leadScale = 0.82f
            )
            assertEquals(1, stabilized.detection.faceRegions.size)
            assertTrue(stabilized.detection.faceRegions[0].facialFeaturesContour.isNotEmpty())
        }
        assertTrue("Coasting must carry target noticeably right over >1s miss", lastCoastedX > 0.34f)

        // Once absence exceeds VIDEO_MIN_HOLD_GRACE_MS (1500ms+), track clears cleanly
        val expiredRes = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = lastSeenMs + PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS + 40L,
            foregroundOcclusionConfirmed = false,
            antiFlickerGraceMs = PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS,
            occlusionGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
            maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
        )
        assertTrue("Track must expire cleanly after exceeding >1500ms grace", expiredRes.tracks.isEmpty())

        // Verify walking off the right frame edge clears without sticking at edge
        val edgeTracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        for (i in 0..3) {
            val leftN = 0.72f + i * 0.06f
            edgeTracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(RectF(leftN, 0.30f, (leftN + 0.14f).coerceAtMost(0.99f), 0.65f)),
                nowElapsedMs = 2000L + i * 50L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
        }
        var edgeExited = false
        for (m in 1..15) {
            val res = edgeTracker.updateWithPersistence(
                detectedNormalizedBounds = emptyList(),
                nowElapsedMs = 2150L + m * 50L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
            if (res.tracks.isEmpty()) {
                edgeExited = true
                break
            }
        }
        assertTrue("Target moving off the frame edge should drop without phantom edge sticking", edgeExited)
    }

    @Test
    fun expandedStillPhotoAttireTokensMatchWomenAndMenWhileNeutralStayZero() {
        val makeupKaftanBias = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(
                SubjectLabelScore("Person", 0.90f),
                SubjectLabelScore("Kaftan", 0.80f),
                SubjectLabelScore("Jilbab", 0.78f),
                SubjectLabelScore("Necklace", 0.72f)
            )
        )
        assertTrue("Kaftan + jilbab + necklace must bias positive (female), got $makeupKaftanBias", makeupKaftanBias >= 0.14f)

        val makeupFaceBias = AnimalExclusionFilter.computeAuxiliaryGenderBias(
            listOf(
                SubjectLabelScore("Person", 0.92f),
                SubjectLabelScore("Makeup", 0.82f),
                SubjectLabelScore("Eyeliner", 0.75f)
            )
        )
        assertTrue("Makeup/eyeliner cue must bias positive (female), got $makeupFaceBias", makeupFaceBias >= 0.12f)

        val masculineBias = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(
                SubjectLabelScore("Person", 0.91f),
                SubjectLabelScore("Masculine", 0.84f),
                SubjectLabelScore("Suit", 0.82f)
            )
        )
        assertTrue("Masculine + suit cue must bias negative (male), got $masculineBias", masculineBias <= -0.14f)

        val neutralOnly = AnimalExclusionFilter.computeBodyAuxiliaryGenderBias(
            listOf(
                SubjectLabelScore("Person", 0.96f),
                SubjectLabelScore("Clothing", 0.91f),
                SubjectLabelScore("Hair", 0.85f),
                SubjectLabelScore("Outerwear", 0.80f)
            )
        )
        assertEquals(0f, neutralOnly, 0.001f)
    }

    @Test
    fun facialFeaturesTightContourFallbackCoversLeftAndRightCheeksWithoutSideGaps() {
        val w = 220
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(210, 175, 155))
        }
        val bounds = RectF(60f, 50f, 160f, 180f)
        val faceContourOnly = BlurRenderer.buildAnatomicalFaceContourPoints(bounds, headEulerAngleZ = 8f)
        val region = DetectedFaceRegion(
            trackingId = 44,
            bounds = bounds,
            faceContour = faceContourOnly,
            facialFeaturesBounds = null,
            facialFeaturesContour = emptyList(),
            headEulerAngleZ = 8f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.95f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 3L,
            faceRegions = listOf(region)
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.92f,
            tightFacialFeaturesOnly = true,
            faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT
        )!!

        // Left & right cheek points inside bounds [60..160] (at 22% and 78% of face width) must stay strongly blurred
        val leftCheekX = (bounds.left + bounds.width() * 0.22f).toInt()
        val rightCheekX = (bounds.left + bounds.width() * 0.78f).toInt()
        val cheekY = (bounds.top + bounds.height() * 0.56f).toInt()
        assertTrue("Left cheek should not leave a side gap (alpha=${Color.alpha(overlay.getPixel(leftCheekX, cheekY))})",
            Color.alpha(overlay.getPixel(leftCheekX, cheekY)) >= 210)
        assertTrue("Right cheek should not leave a side gap (alpha=${Color.alpha(overlay.getPixel(rightCheekX, cheekY))})",
            Color.alpha(overlay.getPixel(rightCheekX, cheekY)) >= 210)
        // Outer corners far outside face stay unblurred
        assertEquals(0, Color.alpha(overlay.getPixel(12, 12)))
    }

    @Test
    fun videoAndLiveCameraAntiFlickerGraceSupports1800msSmoothCoasting() {
        assertTrue("Expected VIDEO_ANTI_FLICKER_GRACE_MS >= 1800ms", PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS >= 1800L)
        assertTrue("Expected VIDEO_OCCLUSION_GRACE_MS >= 1950ms", PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS >= 1950L)

        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        for (i in 0..3) {
            tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(RectF(0.25f + i * 0.03f, 0.25f, 0.45f + i * 0.03f, 0.65f)),
                nowElapsedMs = 1000L + i * 33L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
        }
        val lastSeen = 1099L
        // Remain active cleanly at +1750ms across 52 consecutive missed frames
        var lastTrackCount = 0
        for (m in 1..52) {
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = emptyList(),
                nowElapsedMs = lastSeen + m * 33L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
            lastTrackCount = res.tracks.size
            assertEquals("Should still hold coasting mask at ${(m * 33L)}ms", 1, lastTrackCount)
        }
        assertEquals(1, lastTrackCount)

        // Clears once past VIDEO_ANTI_FLICKER_GRACE_MS
        val expired = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = lastSeen + PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS + 30L,
            antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
            occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
        )
        assertTrue(expired.tracks.isEmpty())
    }

    @Test
    fun kalmanEmaAlpha035DampsJitterAndHoldsFull1800msAt60Fps() {
        assertEquals(0.35f, PersonMotionTracker.KALMAN_EMA_ALPHA, 0.001f)
        assertTrue(PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES >= 120)

        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
            strictExpirationTtlMs = null
        )

        // Feed steady motion + small 1-frame detector jitter at 60fps (16ms steps)
        for (i in 0..5) {
            val jitter = if (i == 5) 0.012f else 0f
            tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(RectF(0.20f + i * 0.015f, 0.30f + jitter, 0.40f + i * 0.015f, 0.50f + jitter)),
                nowElapsedMs = 1000L + i * 16L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
        }
        val current = tracker.currentTracks().first()
        // EMA alpha=0.35f absorbs single-frame Y jitter rather than jumping the full +0.012f
        assertTrue("Expected EMA damping to keep top near 0.30f, got ${current.bounds.top}",
            current.bounds.top < 0.308f)

        val lastSeen = 1000L + 5 * 16L
        // 109 consecutive missed frames at 60fps = 1744ms < 1800ms must stay continuously alive
        for (m in 1..109) {
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = emptyList(),
                nowElapsedMs = lastSeen + m * 16L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
            assertEquals("Expected track to survive at 60fps frame #$m (${m * 16}ms)", 1, res.tracks.size)
        }

        // Clears once past 1800ms timeout
        val expired = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = lastSeen + PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS + 25L,
            antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
            occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
        )
        assertTrue(expired.tracks.isEmpty())
    }

    @Test
    fun eyeBarHorizontalSmudgeExtendsBeyondTemplesAndLabelsMatchGhaddAlBasar() {
        assertEquals("تمويه الأعين", BlurTarget.EYES_ONLY.titleAr)

        val w = 220
        val h = 200
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        canvas.drawColor(Color.rgb(225, 185, 160)) // bright skin tone
        // Draw sharp bright eye highlights + dark iris stripes to verify horizontal smear blending
        val darkEyePaint = Paint().apply { color = Color.rgb(30, 30, 30) }
        val templeEdgeBg = Paint().apply { color = Color.rgb(40, 140, 90) }
        canvas.drawRect(0f, 0f, 55f, h.toFloat(), templeEdgeBg)
        canvas.drawRect(165f, 0f, w.toFloat(), h.toFloat(), templeEdgeBg)
        canvas.drawCircle(88f, 84f, 6f, darkEyePaint)
        canvas.drawCircle(132f, 84f, 6f, darkEyePaint)

        val faceRegion = DetectedFaceRegion(
            trackingId = 77,
            bounds = RectF(60f, 40f, 160f, 160f),
            leftEyeCenter = PointF(88f, 84f),
            rightEyeCenter = PointF(132f, 84f),
            eyeHeight = 10f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 3L,
            faceRegions = listOf(faceRegion)
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.90f
        )!!

        // Slightly outside left (60 -> 57) and right (160 -> 163) temples must be strongly covered by the horizontal bar
        assertTrue(Color.alpha(overlay.getPixel(57, 84)) >= 140)
        assertTrue(Color.alpha(overlay.getPixel(110, 84)) >= 230)
        assertTrue(Color.alpha(overlay.getPixel(163, 84)) >= 140)
        // Chin and far background remain clear
        assertEquals(0, Color.alpha(overlay.getPixel(110, 145)))
        assertEquals(0, Color.alpha(overlay.getPixel(12, 12)))

        // Also check dual ML Kit directories (filesDir and noBackupFilesDir)
        val context = org.robolectric.RuntimeEnvironment.getApplication()
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(context)
        val accelNoBackup = java.io.File(context.noBackupFilesDir, "com.google.mlkit.acceleration/com.google.perception.acceleration_analytics_storage_v2")
        assertTrue(accelNoBackup.exists() && accelNoBackup.isFile)
    }

    @Test
    fun ultraFast2000HzTracking_smoothlyInterpolatesSubMillisecondAndHolds1800ms() {
        assertEquals(2000, PersonMotionTracker.SCAN_RATE_HZ)
        assertEquals(1L, PersonMotionTracker.SCAN_INTERVAL_MS)
        assertEquals(500_000L, PersonMotionTracker.SCAN_INTERVAL_NANOS)
        assertEquals(0.5f, PersonMotionTracker.TARGET_SUBFRAME_STEP_MS, 0.0001f)
        assertEquals(2000, PersonMotionTracker.TARGET_FPS)
        assertEquals(1800L, PersonMotionTracker.PERSISTENCE_MS)
        assertTrue(PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS >= 1800L)
        assertTrue(PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS >= 1800L)
        assertTrue(PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES >= 3600)
        assertEquals(2000, com.example.service.ScreenShieldService.SCAN_RATE_HZ)
        assertEquals(2000, com.example.service.ScreenShieldService.TARGET_FPS)
        assertEquals(1800L, com.example.service.ScreenShieldService.PERSISTENCE_MS)
        assertEquals(2000, com.example.ui.GhaddViewModel.SCAN_RATE_HZ)
        assertEquals(2000, com.example.ui.GhaddViewModel.TARGET_FPS)
        assertEquals(1800L, com.example.ui.GhaddViewModel.PERSISTENCE_MS)
        assertEquals(2000, com.example.ai.VideoProcessor.SCAN_RATE_HZ)
        assertEquals(2000, com.example.ai.VideoProcessor.TARGET_FPS)
        assertEquals(1800L, com.example.ai.VideoProcessor.PERSISTENCE_MS)

        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )

        // Feed scans every 20ms moving rightward smoothly
        for (i in 0..4) {
            val left = 0.15f + i * 0.04f
            tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(RectF(left, 0.30f, left + 0.18f, 0.55f)),
                nowElapsedMs = 1000L + i * 20L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
        }
        val anchorMs = 1080L
        val anchorNanos = anchorMs * 1_000_000L
        // Sample at 2000 Hz (0.5ms = 500_000ns steps) across anchorNanos..anchorNanos+5ms
        val subCenters = (0..10).map { stepHalfMs ->
            val tNanos = anchorNanos + stepHalfMs * PersonMotionTracker.SCAN_INTERVAL_NANOS
            tracker.interpolateAtNanos(nowElapsedNanos = tNanos, leadScale = 0.72f, padRatio = 0.14f)
                .first().centerX()
        }
        for (idx in 1 until subCenters.size) {
            assertTrue(
                "2000 Hz sub-millisecond step $idx (${subCenters[idx]}) should advance smoothly past ${subCenters[idx - 1]}",
                subCenters[idx] > subCenters[idx - 1]
            )
        }
        val delta = tracker.subframeDeltaSinceNanos(
            anchorElapsedMs = anchorMs,
            nowElapsedNanos = anchorNanos + 12_000_000L
        )
        assertTrue("Expected positive rightward subframe delta at 2000 Hz, got ${delta.first}", delta.first > 0.003f)
    }

    @Test
    fun webViewSimpleCacheDirectoriesAreRepairedForChromiumSimpleBackend() {
        val context = org.robolectric.RuntimeEnvironment.getApplication()
        val cacheRoot = context.cacheDir
        val codeCacheDir = java.io.File(cacheRoot, "WebView/Default/HTTP Cache/Code Cache")
        codeCacheDir.mkdirs()
        // Simulate a stale/corrupt file blocking the Simple Cache js directory
        val jsEntry = java.io.File(codeCacheDir, "js")
        if (jsEntry.exists()) jsEntry.deleteRecursively()
        jsEntry.writeText("corrupt-file-blocking-dir")
        assertTrue(jsEntry.isFile)

        GhaddAlBasarApplication.cleanCorruptedWebViewSeedFiles(context)

        val repairedJsDir = java.io.File(codeCacheDir, "js")
        val repairedWasmDir = java.io.File(codeCacheDir, "wasm")
        val repairedHttpCacheDir = java.io.File(cacheRoot, "WebView/Default/HTTP Cache/Cache")
        assertTrue("WebView SimpleCache js dir must be repaired as directory", repairedJsDir.isDirectory && repairedJsDir.canRead() && repairedJsDir.canWrite())
        assertTrue("WebView SimpleCache wasm dir must be repaired as directory", repairedWasmDir.isDirectory && repairedWasmDir.canRead() && repairedWasmDir.canWrite())
        assertTrue("WebView SimpleCache Cache dir must be repaired as directory", repairedHttpCacheDir.isDirectory && repairedHttpCacheDir.canRead() && repairedHttpCacheDir.canWrite())
    }

    @Test
    fun eyeBarTrueBlurSpansRightOuterCornerToLeftOuterCornerWithNaturalToneAndTilt() {
        val w = 260
        val h = 200
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        // Warm skin backdrop (strong red > blue spread proves true blur preserves real colors, not flat gray!)
        canvas.drawColor(Color.rgb(228, 174, 140))
        val darkIrisPaint = Paint().apply { color = Color.rgb(22, 20, 20) }
        // Draw tilted eyes (+15 deg) from right outer corner (88, 74) to left outer corner (172, 96)
        canvas.drawCircle(104f, 78f, 6f, darkIrisPaint)
        canvas.drawCircle(156f, 92f, 6f, darkIrisPaint)

        val faceRegion = DetectedFaceRegion(
            trackingId = 99,
            bounds = RectF(80f, 35f, 180f, 165f),
            leftEyeCenter = PointF(156f, 92f),
            rightEyeCenter = PointF(104f, 78f),
            rightEyeOuterCorner = PointF(88f, 74f),
            leftEyeOuterCorner = PointF(172f, 96f),
            eyeWidth = 28f,
            eyeHeight = 11f,
            headEulerAngleZ = 15f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(faceRegion)
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.90f
        )!!

        // Right eye outer corner (88, 74), midpoint bridge (130, 85), and left eye outer corner (172, 96) are solidly blurred
        val rightCornerAlpha = Color.alpha(overlay.getPixel(88, 74))
        val centerAlpha = Color.alpha(overlay.getPixel(130, 85))
        val leftCornerAlpha = Color.alpha(overlay.getPixel(172, 96))
        val outerTailAlpha = Color.alpha(overlay.getPixel(196, 102))

        assertTrue("Right eye outer corner must be covered (alpha=$rightCornerAlpha)", rightCornerAlpha >= 200)
        assertTrue("Eye bridge center must be opaque blur (alpha=$centerAlpha)", centerAlpha >= 235)
        assertTrue("Left eye outer corner must be covered (alpha=$leftCornerAlpha)", leftCornerAlpha >= 200)
        assertTrue("Outer wing must fade smoothly beyond left corner ($leftCornerAlpha -> $outerTailAlpha)",
            outerTailAlpha in 10 until leftCornerAlpha)
        // Chin and far corners stay untouched
        assertEquals(0, Color.alpha(overlay.getPixel(130, 150)))
        assertEquals(0, Color.alpha(overlay.getPixel(12, 12)))

        // Verify true optical blur preserves warm natural tones rather than overwriting with flat gray!
        val centerPx = overlay.getPixel(130, 85)
        val rMinusB = Color.red(centerPx) - Color.blue(centerPx)
        assertTrue("Expected real blurred warm skin tone (R-B=$rMinusB), not flat gray", rMinusB >= 25)
    }

    @Test
    fun fastMovingVideoTargetStaysCenteredWithoutEmaLagOrFalsePanReset() {
        val width = 360
        val height = 240
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        val cache = com.example.ai.VideoTrackFaceCache()

        fun makeDetected(cxNorm: Float): Pair<DetectionMaskResult, RectF> {
            val wPx = 60f
            val hPx = 78f
            val left = cxNorm * width - wPx * 0.5f
            val top = 120f - hPx * 0.5f
            val bounds = RectF(left, top, left + wPx, top + hPx)
            val contour = BlurRenderer.buildAnatomicalFaceContourPoints(bounds)
            val region = DetectedFaceRegion(
                trackingId = 101,
                bounds = bounds,
                faceContour = contour,
                facialFeaturesBounds = bounds,
                facialFeaturesContour = contour,
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.95f
            )
            val det = DetectionMaskResult(
                maskBitmap = null,
                faceBounds = listOf(bounds),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 3L,
                faceRegions = listOf(region)
            )
            val norm = RectF(
                bounds.left / width,
                bounds.top / height,
                bounds.right / width,
                bounds.bottom / height
            )
            return det to norm
        }

        // Fast rightward sprint across frames (+0.10 per step)
        var lockedTrackId = -1
        for (step in 0..3) {
            val cx = 0.20f + step * 0.10f
            val (det, norm) = makeDetected(cx)
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(norm),
                nowElapsedMs = 1000L + step * 33L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS
            )
            assertEquals(1, res.tracks.size)
            if (lockedTrackId == -1) lockedTrackId = res.tracks[0].trackId
            assertEquals(lockedTrackId, res.tracks[0].trackId)

            val predicted = res.tracks.map { it.predictedBounds(leadScale = 0.82f, padRatio = 0.16f) }
            val stabilized = cache.stabilizeDetectionForTracks(
                rawDetection = det,
                rawExtractedBounds = listOf(norm),
                tracked = res.tracks,
                predictedBounds = predicted,
                predictedAngles = listOf(0f),
                frameWidth = width,
                frameHeight = height,
                leadScale = 0.82f
            )
            val renderedCx = stabilized.detection.faceRegions.first().bounds.centerX() / width
            // Must never trail behind true detected face center!
            assertTrue(
                "Rendered face mask ($renderedCx) must stay centered on or slightly ahead of fast-moving target ($cx)",
                renderedCx >= cx - 0.004f
            )
        }

        // Contextual pan simulation (~68% of background shifted by 16 luma < 0.78 * threshold) must stay MOTION, not SCENE_CUT
        val sceneDetector = com.example.shared.SharedSceneChangeDetector(staticThreshold = 1.6f, sceneCutThreshold = 34.0f)
        val g = 12
        val n = g * g
        val sigA = com.example.shared.SharedContextualSignature(g, IntArray(n) { 110 }, IntArray(n) { 0 }, IntArray(n) { 0 })
        val sigPan = com.example.shared.SharedContextualSignature(
            g,
            IntArray(n) { idx -> if (idx % g < 8) 126 else 110 },
            IntArray(n) { 0 },
            IntArray(n) { 0 }
        )
        sceneDetector.analyzeContextualDiff(sigA, emptyList())
        val panResult = sceneDetector.analyzeContextualDiff(sigPan, emptyList())
        assertNotEquals(com.example.shared.SharedSceneChange.SCENE_CUT, panResult.changeType)

        // True scene cut clears track immediately
        val cutClear = tracker.updateWithPersistence(emptyList(), nowElapsedMs = 1200L, sceneCut = true)
        assertTrue(cutClear.tracks.isEmpty())
    }

    @Test
    fun continuous2000HzChasing_maintainsForwardVelocityAnd1800msHoldWithoutDiscontinuity() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )

        // Feed diagonal motion (right + down)
        for (i in 0..4) {
            val cx = 0.18f + i * 0.045f
            val cy = 0.25f + i * 0.025f
            tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(RectF(cx - 0.08f, cy - 0.10f, cx + 0.08f, cy + 0.10f)),
                nowElapsedMs = 2000L + i * 25L,
                antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
            )
        }

        val activeTrack = tracker.currentTracks().first()
        assertTrue("Expected positive velocityPerSecX > 0.5f, got ${activeTrack.velocityPerSecX}", activeTrack.velocityPerSecX > 0.5f)
        assertTrue("Expected positive velocityPerSecY > 0.25f, got ${activeTrack.velocityPerSecY}", activeTrack.velocityPerSecY > 0.25f)

        // Sample continuously across windowMs boundary (2100ms + 0ms..120ms) at 5ms steps:
        // must advance monotonically without backward snap when transitioning from smoothstep to coasting!
        var prevX = -1f
        var prevY = -1f
        for (dtMs in 0L..120L step 5L) {
            val r = tracker.interpolateAtNanos(nowElapsedNanos = (2100L + dtMs) * 1_000_000L, leadScale = 0.82f, padRatio = 0.15f).first()
            if (prevX >= 0f) {
                assertTrue("Mask snapped backward horizontally at +${dtMs}ms ($prevX -> ${r.centerX()})", r.centerX() >= prevX - 0.0001f)
                assertTrue("Mask snapped backward vertically at +${dtMs}ms ($prevY -> ${r.centerY()})", r.centerY() >= prevY - 0.0001f)
            }
            prevX = r.centerX()
            prevY = r.centerY()
        }

        // Missed frames during scroll hold cleanly for 1700ms (< PERSISTENCE_MS = 1800ms)
        val missedRes = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 3700L,
            foregroundOcclusionConfirmed = false,
            sceneCut = false,
            backgroundDepartureConfirmed = false,
            antiFlickerGraceMs = PersonMotionTracker.PERSISTENCE_MS,
            occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
        )
        assertEquals("Track must remain alive inside 1800ms PERSISTENCE_MS window", 1, missedRes.tracks.size)
        assertTrue(missedRes.heldByAntiFlicker)
    }

    @Test
    fun eyeOnlyBlur_keepsSoftLuminousGlowStrictlyInsideEyeStripWithoutLeakingToRestOfFace() {
        val w = 260
        val h = 220
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val skinColor = Color.rgb(195, 148, 118)
        canvas.drawColor(skinColor)
        // Dark iris circles across both eyes
        val darkEye = Paint().apply { color = Color.rgb(24, 22, 22) }
        canvas.drawCircle(104f, 92f, 7f, darkEye)
        canvas.drawCircle(156f, 92f, 7f, darkEye)

        val faceRegion = DetectedFaceRegion(
            trackingId = 202,
            bounds = RectF(80f, 36f, 180f, 186f),
            leftEyeCenter = PointF(156f, 92f),
            rightEyeCenter = PointF(104f, 92f),
            rightEyeOuterCorner = PointF(88f, 92f),
            leftEyeOuterCorner = PointF(172f, 92f),
            eyeWidth = 28f,
            eyeHeight = 12f,
            headEulerAngleZ = 0f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.97f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(faceRegion)
        )

        val fullBlurred = BlurRenderer.renderBlurredBitmap(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.92f
        )

        // Eye bridge/center must gain soft luminous frosted light (red > source skin red & warm R-B >= 25)
        val blurredBridgePx = fullBlurred.getPixel(130, 92)
        val bridgeLuma = (Color.red(blurredBridgePx) * 299 + Color.green(blurredBridgePx) * 587 + Color.blue(blurredBridgePx) * 114) / 1000
        val skinLuma = (Color.red(skinColor) * 299 + Color.green(skinColor) * 587 + Color.blue(skinColor) * 114) / 1000
        assertTrue(
            "Eye band center must carry soft luminous frosted lift ($bridgeLuma > $skinLuma)",
            bridgeLuma > skinLuma + 8
        )
        assertTrue(
            "Localized glow must preserve warm natural tone (R-B >= 25)",
            Color.red(blurredBridgePx) - Color.blue(blurredBridgePx) >= 25
        )

        // Forehead, lower cheeks, chin, and corners outside the eye strip must be 100% untouched (zero glow leak)
        val untouchedPoints = listOf(130 to 48, 130 to 165, 92 to 145, 168 to 145, 14 to 14)
        for ((px, py) in untouchedPoints) {
            assertEquals("No glow or blur leak allowed outside eye band at ($px, $py)", skinColor, fullBlurred.getPixel(px, py))
        }

        // Overlay-only bitmap also keeps outside face/background strictly transparent (alpha == 0)
        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.92f
        )!!
        assertTrue(Color.alpha(overlay.getPixel(130, 92)) >= 235)
        for ((px, py) in untouchedPoints) {
            assertEquals("Overlay alpha must be 0 outside eye strip at ($px, $py)", 0, Color.alpha(overlay.getPixel(px, py)))
        }
    }

    @Test
    fun shieldOverlayRenderer_eyeHorizontalBandGlowStaysStrictlyInsideFeatheredStrip() {
        val w = 240
        val h = 180
        val blurredSource = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(185, 142, 114))
        }
        val outBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(outBmp)
        val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.DST_IN)
        }
        val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val srcRect = android.graphics.Rect(0, 0, w, h)
        val bandRect = RectF(60f, 68f, 180f, 102f)

        com.example.service.ShieldOverlayRenderer.drawBlurredRegion(
            canvas = canvas,
            rect = bandRect,
            viewW = w.toFloat(),
            viewH = h.toFloat(),
            blurredBmp = blurredSource,
            baseColor = Color.rgb(185, 142, 114),
            centerAlpha = 250,
            bitmapPaint = bitmapPaint,
            maskDstInPaint = maskDstInPaint,
            fallbackPaint = fallbackPaint,
            srcRect = srcRect,
            gradMatrix = android.graphics.Matrix(),
            isHorizontalBand = true,
            angleDeg = 8f
        )

        val centerPx = outBmp.getPixel(120, 85)
        val centerAlpha = Color.alpha(centerPx)
        assertTrue("Center of Shield eye band should be richly opaque (alpha=$centerAlpha)", centerAlpha >= 210)
        // Soft frosted luminous highlight raises red/green slightly over base (185,142,114)
        assertTrue("Shield eye band should integrate soft frosted light (red=${Color.red(centerPx)})", Color.red(centerPx) > 192)
        // Far forehead and chin stay strictly alpha == 0 (no light spill!)
        assertEquals(0, Color.alpha(outBmp.getPixel(120, 28)))
        assertEquals(0, Color.alpha(outBmp.getPixel(120, 148)))
        assertEquals(0, Color.alpha(outBmp.getPixel(16, 85)))
    }

    @Test
    fun distantSmallTargetSensitivityThresholdsDimensionsAndChasingWorkTogether() {
        assertTrue(PersonDetectorEngine.MIN_DETECTION_SCALE <= 0.005f)
        assertTrue(PersonDetectorEngine.MIN_TARGET_SIZE <= 0.005f)
        assertTrue(PersonDetectorEngine.MIN_FACE_CROP_SIZE_PX <= 6f)
        assertTrue(PersonDetectorEngine.MIN_RECT_CROP_PX <= 8)

        // Elevated high-detail stream caps in facialFeaturesOnly mode for BALANCED & BATTERY_SAVER
        val (balW, balH) = PersonDetectorEngine.computeInferenceDimensions(
            srcW = 1920,
            srcH = 1080,
            powerProfile = PowerProfile.BALANCED,
            streamMode = true,
            facialFeaturesOnly = true
        )
        assertEquals(880, balW)
        assertEquals(495, balH)

        val (batW, batH) = PersonDetectorEngine.computeInferenceDimensions(
            srcW = 1920,
            srcH = 1080,
            powerProfile = PowerProfile.BATTERY_SAVER,
            streamMode = true,
            facialFeaturesOnly = true
        )
        assertEquals(720, batW)
        assertEquals(405, batH)

        // Still-photo facialFeaturesOnly upscales small 640x480 input up to 1440px on HIGH_PRECISION
        val (stillHpW, stillHpH) = PersonDetectorEngine.computeInferenceDimensions(
            srcW = 640,
            srcH = 480,
            powerProfile = PowerProfile.HIGH_PRECISION,
            streamMode = false,
            facialFeaturesOnly = true
        )
        assertEquals(1440, stillHpW)
        assertEquals(1080, stillHpH)

        // Narrow distant person silhouette (5px wide x 14px tall in 192x144 mask) is retained (192/64=3, 144/48=3)
        val mask = Bitmap.createBitmap(192, 144, Bitmap.Config.ARGB_8888)
        Canvas(mask).drawRect(88f, 40f, 93f, 54f, Paint().apply { color = Color.WHITE })
        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(maskBitmap = mask, padRatio = 0.08f)
        assertEquals("Narrow distant silhouette must be extracted", 1, blobs.size)

        // Distant tilted eyes (dx = 3px > 2f) extract tilted eye band accurately
        val distantRegion = DetectedFaceRegion(
            trackingId = 303,
            bounds = RectF(200f, 120f, 212f, 136f),
            leftEyeCenter = PointF(207.5f, 126.5f),
            rightEyeCenter = PointF(204.5f, 125.0f),
            rightEyeOuterCorner = PointF(203.0f, 124.5f),
            leftEyeOuterCorner = PointF(209.0f, 127.0f),
            eyeWidth = 3f,
            eyeHeight = 1.5f,
            headEulerAngleZ = 0f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.94f
        )
        val distantExtraction = PersonMotionTracker.extractTargetBounds(
            result = DetectionMaskResult(
                maskBitmap = null,
                faceBounds = listOf(distantRegion.bounds),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 1L,
                faceRegions = listOf(distantRegion)
            ),
            target = BlurTarget.EYES_ONLY,
            frameWidth = 400,
            frameHeight = 400,
            allowSilhouetteFallback = false
        )
        assertEquals(1, distantExtraction.normalizedBounds.size)
        assertTrue(
            "Expected non-zero tilt angle for distant eyes, got ${distantExtraction.eyeAnglesDeg.first()}",
            distantExtraction.eyeAnglesDeg.first() > 12f
        )

        // VideoTrackFaceCache follows slowly walking small/distant face without reverse jitter pull
        val cache = com.example.ai.VideoTrackFaceCache()
        val tracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1800L)
        val step1Raw = DetectedFaceRegion(
            trackingId = 404,
            bounds = RectF(200f, 180f, 238f, 224f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.95f
        )
        val norm1 = RectF(0.200f, 0.300f, 0.238f, 0.373f)
        val tr1 = tracker.update(listOf(norm1), nowElapsedMs = 1000L)
        cache.stabilizeDetectionForTracks(
            rawDetection = DetectionMaskResult(null, listOf(step1Raw.bounds), 0, 1, 1L, listOf(step1Raw)),
            rawExtractedBounds = listOf(norm1),
            tracked = tr1,
            predictedBounds = listOf(norm1),
            predictedAngles = listOf(0f),
            frameWidth = 1000,
            frameHeight = 600,
            leadScale = 0.65f
        )

        val step2Raw = step1Raw.copy(bounds = RectF(206f, 180f, 244f, 224f))
        val norm2 = RectF(0.206f, 0.300f, 0.244f, 0.373f)
        val tr2 = tracker.update(listOf(norm2), nowElapsedMs = 1030L)
        val stabilized2 = cache.stabilizeDetectionForTracks(
            rawDetection = DetectionMaskResult(null, listOf(step2Raw.bounds), 0, 1, 1L, listOf(step2Raw)),
            rawExtractedBounds = listOf(norm2),
            tracked = tr2,
            predictedBounds = listOf(norm2),
            predictedAngles = listOf(0f),
            frameWidth = 1000,
            frameHeight = 600,
            leadScale = 0.65f
        )
        val alignedCenterX = stabilized2.detection.faceRegions.first().bounds.centerX()
        assertTrue(
            "Slowly moving distant face must chase forward cleanly without backward pull ($alignedCenterX >= ${step2Raw.bounds.centerX() - 0.1f})",
            alignedCenterX >= step2Raw.bounds.centerX() - 0.1f
        )
    }

    @Test
    fun menOnlyAndWomenOnlyMaintainContinuousLockAcrossSixSecondsUntilSceneCut() {
        // MEN_ONLY: confirm lock over 6+ seconds (0ms -> 6800ms) despite momentary noisy/tilted frames
        var manState: com.example.ai.TrackedGenderState? = null
        for (step in 0 until 6) {
            manState = PersonDetectorEngine.resolveGenderWithHysteresis(
                prevState = manState,
                prediction = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.12f, hasModelScore = true),
                nowMs = step * 100L,
                headYawDeg = 4f
            )
        }
        assertEquals(DetectedGender.MALE, manState!!.latchedGender)
        assertTrue(manState.confirmedFrames >= 5)

        // Inject noisy/ambiguous/single opposing frame after second 5 without resetting
        for (sec in 1..6) {
            val noisyConf = if (sec == 5) 0.88f else 0.48f
            val noisyPred = GenderPrediction(
                gender = if (sec == 5) DetectedGender.FEMALE else DetectedGender.UNKNOWN,
                femaleConfidence = noisyConf,
                hasModelScore = true,
                viewsConsistent = sec != 5
            )
            manState = PersonDetectorEngine.resolveGenderWithHysteresis(
                prevState = manState,
                prediction = noisyPred,
                nowMs = 600L + sec * 1000L,
                headYawDeg = if (sec == 5) 22f else 10f
            )
            assertEquals(
                "MEN_ONLY must stay latched at ${sec}s across noisy frames",
                DetectedGender.MALE,
                manState.latchedGender
            )
            val region = DetectedFaceRegion(
                trackingId = 901,
                bounds = RectF(100f, 80f, 180f, 180f),
                gender = manState.latchedGender,
                femaleConfidence = manState.emaFemaleConf
            )
            assertTrue(
                "Locked man at ${sec}s must remain accepted under HUMAN_PRECISION",
                PersonDetectorEngine.shouldAcceptStreamTarget(
                    region = region,
                    genderState = manState,
                    personFilter = PersonFilter.MEN_ONLY,
                    observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION
                )
            )
        }

        // WOMEN_ONLY: exact symmetric continuous lock across 6+ seconds
        var womanState: com.example.ai.TrackedGenderState? = null
        for (step in 0 until 6) {
            womanState = PersonDetectorEngine.resolveGenderWithHysteresis(
                prevState = womanState,
                prediction = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.89f, hasModelScore = true),
                nowMs = step * 100L,
                headYawDeg = 2f
            )
        }
        assertEquals(DetectedGender.FEMALE, womanState!!.latchedGender)
        for (sec in 1..6) {
            val noisyPred = GenderPrediction(
                gender = if (sec == 5) DetectedGender.MALE else DetectedGender.UNKNOWN,
                femaleConfidence = if (sec == 5) 0.14f else 0.51f,
                hasModelScore = true,
                viewsConsistent = sec != 5
            )
            womanState = PersonDetectorEngine.resolveGenderWithHysteresis(
                prevState = womanState,
                prediction = noisyPred,
                nowMs = 600L + sec * 1000L,
                headYawDeg = 12f
            )
            assertEquals(
                "WOMEN_ONLY must stay latched at ${sec}s without mid-video drop",
                DetectedGender.FEMALE,
                womanState.latchedGender
            )
            val region = DetectedFaceRegion(
                trackingId = 902,
                bounds = RectF(100f, 80f, 180f, 180f),
                gender = womanState.latchedGender,
                femaleConfidence = womanState.emaFemaleConf
            )
            assertTrue(
                "Locked woman at ${sec}s must remain accepted under HUMAN_PRECISION",
                PersonDetectorEngine.shouldAcceptStreamTarget(
                    region = region,
                    genderState = womanState,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION
                )
            )
        }
    }

    @Test
    fun tightAiLandmarkEyesOnlyBlurConfinesToEyeStripWithoutBleedToForeheadOrCheeks() {
        val w = 240
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(224, 178, 150))
        }
        // Face box: (60, 40) to (180, 190) -> w=120, h=150; eyes centered around y=96
        val faceRegion = DetectedFaceRegion(
            trackingId = 711,
            bounds = RectF(60f, 40f, 180f, 190f),
            leftEyeCenter = PointF(96f, 96f),
            rightEyeCenter = PointF(144f, 96f),
            rightEyeOuterCorner = PointF(84f, 96f),
            leftEyeOuterCorner = PointF(156f, 96f),
            eyeWidth = 22f,
            eyeHeight = 10f,
            headEulerAngleZ = 0f,
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 0,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(faceRegion)
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.90f
        )!!

        // Eyes & outer corners covered solidly
        assertTrue(Color.alpha(overlay.getPixel(84, 96)) >= 200)
        assertTrue(Color.alpha(overlay.getPixel(120, 96)) >= 235)
        assertTrue(Color.alpha(overlay.getPixel(156, 96)) >= 200)
        // Upper forehead (y=58) and mid/lower cheeks & nose bottom (y=130) must stay completely clear
        assertEquals(0, Color.alpha(overlay.getPixel(120, 58)))
        assertEquals(0, Color.alpha(overlay.getPixel(120, 130)))
        assertEquals(0, Color.alpha(overlay.getPixel(15, 96)))
        assertEquals(0, Color.alpha(overlay.getPixel(225, 96)))
    }

    @Test
    fun personMotionTrackerSubframeTransformTracksMotionAndScaleFromCaptureAnchor() {
        val tracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1800L)
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.20f, 0.25f, 0.30f, 0.45f)),
            nowElapsedMs = 2000L,
            nowElapsedNanos = 2_000_000_000L
        )
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.24f, 0.25f, 0.35f, 0.48f)),
            nowElapsedMs = 2030L,
            nowElapsedNanos = 2_030_000_000L
        )

        val t70 = tracker.subframeTransformFromAnchorNanos(
            anchorElapsedNanos = 2_030_000_000L,
            nowElapsedNanos = 2_100_000_000L
        )
        val t95 = tracker.subframeTransformFromAnchorNanos(
            anchorElapsedNanos = 2_030_000_000L,
            nowElapsedNanos = 2_125_000_000L
        )
        assertTrue("Expected positive horizontal latency compensation, got ${t70.dxNorm}", t70.dxNorm > 0.04f)
        assertTrue("Expected scaleX >= 1.0 when approaching, got ${t70.scaleX}", t70.scaleX >= 1.0f)
        assertTrue("Expected continuous monotonic chasing at 95ms", t95.dxNorm > t70.dxNorm)
        assertTrue("Pivot must lie inside normalized frame [0..1]", t70.pivotXNorm in 0f..1f && t70.pivotYNorm in 0f..1f)
    }

    @Test
    fun createVideoCaptureFileUsesAppCacheDirectoryNotPublicGallery() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cacheVideo = com.example.ai.MediaStorageHelper.createVideoCaptureFile(context)
        assertTrue("Capture temp video must stay inside app cacheDir", cacheVideo.absolutePath.startsWith(context.cacheDir.absolutePath))
        assertTrue("Capture temp video must have .mp4 extension", cacheVideo.name.endsWith(".mp4"))
        cacheVideo.delete()
    }

    @Test
    fun fullPersonModeAlwaysUnifiesFaceAndBodyMaskAndPreservesBodyCoasting() {
        val w = 240
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(210, 170, 145))
        }
        // Segmentation mask covers torso/legs (105..225) while dropping the head region (35..95)
        val bodyMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(bodyMask).drawRect(82f, 105f, 158f, 225f, Paint().apply { color = Color.WHITE })

        val faceRegion = DetectedFaceRegion(
            trackingId = 55,
            bounds = RectF(95f, 35f, 145f, 95f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val rawDetection = DetectionMaskResult(
            maskBitmap = bodyMask,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 20,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(faceRegion)
        )

        // 1. Unified extraction merges upper-body face + torso blob into 1 single unified box
        val extracted = PersonMotionTracker.extractTargetBounds(
            result = rawDetection,
            target = BlurTarget.FULL_PERSON,
            frameWidth = w,
            frameHeight = h,
            allowSilhouetteFallback = true
        )
        assertEquals("Face + body should unify into 1 tracked target", 1, extracted.normalizedBounds.size)
        val unified = extracted.normalizedBounds.first()
        assertTrue("Unified box must include top of face (${unified.top} <= 0.16f)", unified.top <= 0.16f)
        assertTrue("Unified box must include lower body (${unified.bottom} >= 0.90f)", unified.bottom >= 0.90f)

        // 2. BlurRenderer FULL_PERSON blurs BOTH face AND torso simultaneously without leaving face exposed
        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = rawDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.90f
        )!!
        assertTrue("Face center must remain blurred in FULL_PERSON even when mask omits head", Color.alpha(overlay.getPixel(120, 65)) >= 210)
        assertTrue("Torso center must remain blurred in FULL_PERSON", Color.alpha(overlay.getPixel(120, 160)) >= 210)
        assertEquals("Background must stay transparent", 0, Color.alpha(overlay.getPixel(20, 20)))

        // 3. Coasting when maskBitmap temporarily drops (null) preserves unified full-body height
        val cache = com.example.ai.VideoTrackFaceCache()
        val tracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1800L)
        val tr1 = tracker.update(extracted.normalizedBounds, nowElapsedMs = 1000L)
        cache.stabilizeDetectionForTracks(
            rawDetection = rawDetection,
            rawExtractedBounds = extracted.normalizedBounds,
            tracked = tr1,
            predictedBounds = extracted.normalizedBounds,
            predictedAngles = listOf(0f),
            frameWidth = w,
            frameHeight = h,
            leadScale = 0.82f,
            blurTarget = BlurTarget.FULL_PERSON
        )

        val missedMaskDetection = rawDetection.copy(maskBitmap = null, personCoveragePercent = 0)
        val tr2 = tracker.update(emptyList(), nowElapsedMs = 1033L)
        val coasted = cache.stabilizeDetectionForTracks(
            rawDetection = missedMaskDetection,
            rawExtractedBounds = emptyList(),
            tracked = tr2,
            predictedBounds = tr2.map { it.predictedBounds(leadScale = 0.82f) },
            predictedAngles = listOf(0f),
            frameWidth = w,
            frameHeight = h,
            leadScale = 0.82f,
            blurTarget = BlurTarget.FULL_PERSON
        )
        assertTrue(
            "FULL_PERSON coasting without maskBitmap must retain full-body fallback rect",
            coasted.fallbackTrackedNorms.any { it.height() >= 0.70f }
        )
    }

    @Test
    fun pooledBlurRendererAndCachedShieldShadersStayConsistentAcrossConsecutiveFrames() {
        val scratch = com.example.service.ShieldOverlayRenderer.OverlayRenderScratch()
        val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.DST_IN)
        }
        val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val srcRect = android.graphics.Rect()
        val gradMatrix = android.graphics.Matrix()

        // Repeated sliding ShieldOverlayRenderer calls sharing scratch (exercises cached shaders)
        for (step in 0..3) {
            val w = 240
            val h = 180
            val blurredSource = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                eraseColor(Color.rgb(185, 142, 114))
            }
            val outBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(outBmp)
            val dx = step * 12f
            val bandRect = RectF(40f + dx, 68f, 160f + dx, 102f)

            com.example.service.ShieldOverlayRenderer.drawBlurredRegion(
                canvas = canvas,
                rect = bandRect,
                viewW = w.toFloat(),
                viewH = h.toFloat(),
                blurredBmp = blurredSource,
                baseColor = Color.rgb(185, 142, 114),
                centerAlpha = 250,
                bitmapPaint = bitmapPaint,
                maskDstInPaint = maskDstInPaint,
                fallbackPaint = fallbackPaint,
                srcRect = srcRect,
                gradMatrix = gradMatrix,
                isHorizontalBand = true,
                angleDeg = 4f,
                scratch = scratch
            )
            val cx = bandRect.centerX().toInt()
            val cy = bandRect.centerY().toInt()
            assertTrue("Step $step eye band center must stay opaque", Color.alpha(outBmp.getPixel(cx, cy)) >= 210)
            assertEquals("Step $step forehead must stay transparent", 0, Color.alpha(outBmp.getPixel(cx, 20)))
            blurredSource.recycle()
            outBmp.recycle()
        }

        // Consecutive multi-size BlurRenderer passes exercise RenderBufferPool resizing cleanly
        val sizes = listOf(220 to 180, 280 to 210, 220 to 180)
        for ((w, h) in sizes) {
            val src = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                eraseColor(Color.rgb(200, 160, 136))
            }
            val face = DetectedFaceRegion(
                trackingId = 99,
                bounds = RectF(w * 0.25f, h * 0.20f, w * 0.75f, h * 0.80f),
                rightEyeOuterCorner = PointF(w * 0.34f, h * 0.42f),
                leftEyeOuterCorner = PointF(w * 0.66f, h * 0.42f),
                eyeHeight = 10f,
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.95f
            )
            val det = DetectionMaskResult(null, listOf(face.bounds), 0, 1, 1L, listOf(face))
            val ov = BlurRenderer.renderSelectiveOverlayOnly(
                source = src,
                detection = det,
                style = BlurStyle.GAUSSIAN,
                target = BlurTarget.EYES_ONLY,
                intensity = 0.90f
            )!!
            assertTrue("Pooled EYES_ONLY overlay center must be covered", Color.alpha(ov.getPixel(w / 2, (h * 0.42f).toInt())) >= 220)
            assertEquals("Pooled EYES_ONLY corner must be transparent", 0, Color.alpha(ov.getPixel(8, 8)))
            src.recycle()
            ov.recycle()
        }
    }

    @Test
    fun shouldSuppressLowQualityLockRetainsConfidentMediumDistanceScores() {
        val mediumDistantNoisyFemale = GenderPrediction(
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.78f,
            hasModelScore = true,
            viewsConsistent = true,
            detailQualityOk = false,
            lightingSkewed = true
        )
        assertFalse(
            "Strong medium-distance female prediction must not be stalled to UNKNOWN by lighting/detail noise",
            PersonDetectorEngine.shouldSuppressLowQualityLock(
                streamMode = true,
                aiObservationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                personFilter = PersonFilter.WOMEN_ONLY,
                landmarksCoherent = true,
                rawPrediction = mediumDistantNoisyFemale,
                calibratedConf = 0.78f
            )
        )

        val mediumDistantNoisyMale = GenderPrediction(
            gender = DetectedGender.MALE,
            femaleConfidence = 0.22f,
            hasModelScore = true,
            viewsConsistent = true,
            detailQualityOk = false,
            lightingSkewed = true
        )
        assertFalse(
            "Strong medium-distance male prediction must not be stalled to UNKNOWN by lighting/detail noise",
            PersonDetectorEngine.shouldSuppressLowQualityLock(
                streamMode = true,
                aiObservationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                personFilter = PersonFilter.MEN_ONLY,
                landmarksCoherent = true,
                rawPrediction = mediumDistantNoisyMale,
                calibratedConf = 0.22f
            )
        )

        val ambiguousNoisy = mediumDistantNoisyFemale.copy(
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.56f
        )
        assertTrue(
            "Geniunely ambiguous noisy score should still be suppressed in HUMAN_PRECISION",
            PersonDetectorEngine.shouldSuppressLowQualityLock(
                streamMode = true,
                aiObservationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                personFilter = PersonFilter.WOMEN_ONLY,
                landmarksCoherent = true,
                rawPrediction = ambiguousNoisy,
                calibratedConf = 0.56f
            )
        )
    }

    @Test
    fun provisionalStreamTargetMatchStartsImmediateMaskWithoutOppositeConfusion() {
        val earlyFemaleState = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.68f,
            latchedGender = DetectedGender.UNKNOWN,
            hasReliableScore = true,
            confirmedFrames = 0,
            lastClassifiedAtMs = 1000L,
            recentVotes = listOf(DetectedGender.UNKNOWN)
        )
        assertTrue(
            "WOMEN_ONLY should trigger immediate provisional mask on early female signal before full lock",
            PersonDetectorEngine.isProvisionalStreamTargetMatch(
                genderState = earlyFemaleState,
                resolvedGender = DetectedGender.UNKNOWN,
                personFilter = PersonFilter.WOMEN_ONLY,
                minFemConf = 0.78f,
                maxFemForMale = 0.22f,
                confirmedOppositeGender = false
            )
        )
        assertFalse(
            "WOMEN_ONLY must never trigger provisional mask when male votes exist",
            PersonDetectorEngine.isProvisionalStreamTargetMatch(
                genderState = earlyFemaleState.copy(recentVotes = listOf(DetectedGender.MALE)),
                resolvedGender = DetectedGender.UNKNOWN,
                personFilter = PersonFilter.WOMEN_ONLY,
                minFemConf = 0.78f,
                maxFemForMale = 0.22f,
                confirmedOppositeGender = false
            )
        )

        val earlyMaleState = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.31f,
            latchedGender = DetectedGender.UNKNOWN,
            hasReliableScore = true,
            confirmedFrames = 0,
            lastClassifiedAtMs = 1000L,
            recentVotes = listOf(DetectedGender.UNKNOWN)
        )
        assertTrue(
            "MEN_ONLY should trigger immediate provisional mask on early male signal before full lock",
            PersonDetectorEngine.isProvisionalStreamTargetMatch(
                genderState = earlyMaleState,
                resolvedGender = DetectedGender.UNKNOWN,
                personFilter = PersonFilter.MEN_ONLY,
                minFemConf = 0.78f,
                maxFemForMale = 0.22f,
                confirmedOppositeGender = false
            )
        )
        assertFalse(
            "MEN_ONLY must never trigger provisional mask if opposite gender is confirmed",
            PersonDetectorEngine.isProvisionalStreamTargetMatch(
                genderState = earlyMaleState,
                resolvedGender = DetectedGender.FEMALE,
                personFilter = PersonFilter.MEN_ONLY,
                minFemConf = 0.78f,
                maxFemForMale = 0.22f,
                confirmedOppositeGender = true
            )
        )
    }

    @Test
    fun dropOldestConflatedChannelRetainsOnlyLatestFrameAndRecyclesSupersededBitmaps() {
        val frame1 = Bitmap.createBitmap(16, 16, Bitmap.Config.ARGB_8888)
        val frame2 = Bitmap.createBitmap(16, 16, Bitmap.Config.ARGB_8888)
        val frame3 = Bitmap.createBitmap(16, 16, Bitmap.Config.ARGB_8888)

        val channel = kotlinx.coroutines.channels.Channel<Bitmap>(
            capacity = kotlinx.coroutines.channels.Channel.CONFLATED,
            onUndeliveredElement = { dropped ->
                if (!dropped.isRecycled) dropped.recycle()
            }
        )

        assertTrue(channel.trySend(frame1).isSuccess)
        assertTrue(channel.trySend(frame2).isSuccess)
        assertTrue(channel.trySend(frame3).isSuccess)

        assertTrue("Stale frame1 must be dropped & recycled", frame1.isRecycled)
        assertTrue("Stale frame2 must be dropped & recycled", frame2.isRecycled)
        assertFalse("Latest frame3 must remain unrecycled for processing", frame3.isRecycled)

        val delivered = channel.tryReceive().getOrNull()
        assertEquals("Worker must receive strictly the newest frame3", frame3, delivered)
        assertTrue("Channel must hold at most capacity 1", channel.tryReceive().getOrNull() == null)
        channel.close()
        if (!frame3.isRecycled) frame3.recycle()
    }

    @Test
    fun hardTargetLockPreservesLockedTrackIdThroughBystanderCrossingAndAcceleration() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )

        // Frame 1: primary subject locked at x=[0.20, 0.30]
        val f1 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.20f, 0.25f, 0.30f, 0.45f)),
            nowElapsedMs = 1000L
        )
        assertEquals(1, f1.tracks.size)
        val lockedId = f1.tracks.first().trackId
        assertEquals(lockedId, tracker.lockedTrackId())
        assertTrue(f1.tracks.first().isLocked)

        // Frame 2..4: primary target accelerates right while a second bystander walks in at x=[0.65, 0.75]
        val res2 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(
                RectF(0.65f, 0.25f, 0.75f, 0.45f), // bystander listed first in raw array!
                RectF(0.23f, 0.25f, 0.33f, 0.45f)
            ),
            nowElapsedMs = 1030L
        )
        assertEquals("Locked track must stay prioritized at index 0", lockedId, res2.tracks.first().trackId)
        assertTrue(res2.tracks.first().isLocked)
        assertFalse(res2.tracks[1].isLocked)

        val res3 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(
                RectF(0.63f, 0.25f, 0.73f, 0.45f),
                RectF(0.29f, 0.25f, 0.39f, 0.45f)
            ),
            nowElapsedMs = 1060L
        )
        val lockedTrack = res3.tracks.first()
        assertEquals("Accelerating target must retain identical lockedTrackId", lockedId, lockedTrack.trackId)
        assertTrue("Expected positive velocityX, got ${lockedTrack.velocityPerSecX}", lockedTrack.velocityPerSecX > 0.5f)
        assertTrue("Expected positive accelerationX, got ${lockedTrack.accelPerSecX}", lockedTrack.accelPerSecX > 0.5f)

        // Brief occlusion across 900ms (inside PERSISTENCE_MS=1800ms) keeps lockedId alive & coasting
        val occluded = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1900L,
            foregroundOcclusionConfirmed = true,
            antiFlickerGraceMs = PersonMotionTracker.PERSISTENCE_MS,
            occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS
        )
        assertEquals(1, occluded.tracks.count { it.trackId == lockedId && it.isLocked })
    }

    @Test
    fun adaptiveEmaSuppressesStationaryJitterAndSnapsDuringFastMotion() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )

        // Anchor stationary subject
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.40f, 0.30f, 0.50f, 0.50f)),
            nowElapsedMs = 2000L
        )

        // Stationary micro-jitter (+0.002f over 40ms -> 0.05/sec) should be heavily damped (< 35% of jitter)
        val microJitter = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.402f, 0.30f, 0.502f, 0.50f)),
            nowElapsedMs = 2040L
        ).tracks.first()
        val jitterShift = microJitter.bounds.left - 0.40f
        assertTrue("Stationary jitter should be heavily damped (<0.0008f), got $jitterShift", jitterShift < 0.0008f)

        // Sudden rapid jump (+0.08f over 20ms -> 4.0/sec) should respond almost immediately (>88% of displacement)
        val fastJump = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(RectF(0.482f, 0.30f, 0.582f, 0.50f)),
            nowElapsedMs = 2060L
        ).tracks.first()
        val catchupRatio = (fastJump.bounds.left - microJitter.bounds.left) / (0.482f - microJitter.bounds.left)
        assertTrue("Fast motion must switch to low-damping immediate catchup (>=0.88), got $catchupRatio", catchupRatio >= 0.88f)
    }

    @Test
    fun strictFullFaceModeBlursOnlyFaceAndNeverFallsOntoLowerBody() {
        val w = 240
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(218, 178, 152))
        }
        // Lower-body-only segmentation mask that omits the head completely
        val lowerBodyMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(lowerBodyMask).drawRect(80f, 118f, 160f, 232f, Paint().apply { color = Color.WHITE })

        val faceRegion = DetectedFaceRegion(
            trackingId = 901,
            bounds = RectF(92f, 34f, 148f, 94f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.96f
        )
        val detection = DetectionMaskResult(
            maskBitmap = lowerBodyMask,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 22,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(faceRegion)
        )

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f
        )!!
        assertTrue("Face center must be blurred in FULL_FACE", Color.alpha(overlay.getPixel(120, 64)) >= 210)
        assertEquals("Lower torso must stay completely clear in FULL_FACE", 0, Color.alpha(overlay.getPixel(120, 175)))
        assertEquals("Legs must stay completely clear in FULL_FACE", 0, Color.alpha(overlay.getPixel(120, 218)))

        // Even if a full-body fallback region leaks in, FULL_FACE must clamp to upper head only
        val fallbackRegion = DetectedFaceRegion(
            trackingId = null,
            bounds = RectF(80f, 30f, 160f, 230f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.92f,
            isFullBodyFallback = true
        )
        val fallbackDetection = DetectionMaskResult(
            maskBitmap = lowerBodyMask,
            faceBounds = listOf(fallbackRegion.bounds),
            personCoveragePercent = 24,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(fallbackRegion)
        )
        val extracted = PersonMotionTracker.extractTargetBounds(
            result = fallbackDetection,
            target = BlurTarget.FULL_FACE,
            frameWidth = w,
            frameHeight = h,
            allowSilhouetteFallback = true
        )
        assertEquals(1, extracted.normalizedBounds.size)
        assertTrue(
            "FULL_FACE fallback must stay on upper head (bottom <= 0.48), got ${extracted.normalizedBounds.first().bottom}",
            extracted.normalizedBounds.first().bottom <= 0.48f
        )
        val fallbackOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = fallbackDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.90f
        )!!
        assertTrue("Upper head must be blurred on FULL_FACE fallback", Color.alpha(fallbackOverlay.getPixel(120, 62)) >= 180)
        assertEquals("Lower body must stay clear on FULL_FACE fallback", 0, Color.alpha(fallbackOverlay.getPixel(120, 195)))
    }

    @Test
    fun strictFullPersonAndPersonsAndFacesBridgeFaceNeckAndLowerBodyIntoOneConnectedMass() {
        val w = 240
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(210, 174, 148))
        }
        // Segmentation mask omits the head AND leaves a neck gap (y=88..118)
        val torsoMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(torsoMask).drawRect(82f, 118f, 158f, 228f, Paint().apply { color = Color.WHITE })

        val faceRegion = DetectedFaceRegion(
            trackingId = 902,
            bounds = RectF(96f, 28f, 144f, 84f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.95f
        )
        val detection = DetectionMaskResult(
            maskBitmap = torsoMask,
            faceBounds = listOf(faceRegion.bounds),
            personCoveragePercent = 20,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(faceRegion)
        )

        for (bodyTarget in listOf(BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES)) {
            val extracted = PersonMotionTracker.extractTargetBounds(
                result = detection,
                target = bodyTarget,
                frameWidth = w,
                frameHeight = h,
                allowSilhouetteFallback = true
            )
            assertEquals("$bodyTarget must unify face + body into 1 region", 1, extracted.normalizedBounds.size)
            val box = extracted.normalizedBounds.first()
            assertTrue("$bodyTarget must include head top (${box.top})", box.top <= 0.14f)
            assertTrue("$bodyTarget must include lower body (${box.bottom})", box.bottom >= 0.92f)

            val overlay = BlurRenderer.renderSelectiveOverlayOnly(
                source = source,
                detection = detection,
                style = BlurStyle.GAUSSIAN,
                target = bodyTarget,
                intensity = 0.90f
            )!!
            assertTrue("$bodyTarget must blur face", Color.alpha(overlay.getPixel(120, 56)) >= 200)
            assertTrue("$bodyTarget must bridge neck gap cleanly", Color.alpha(overlay.getPixel(120, 102)) >= 180)
            assertTrue("$bodyTarget must blur lower torso", Color.alpha(overlay.getPixel(120, 180)) >= 200)
            assertEquals("$bodyTarget must keep background clear", 0, Color.alpha(overlay.getPixel(20, 20)))
        }
    }

    @Test
    fun strictEyesOnlyModeIgnoresFullBodyFallbackAndBodyMasks() {
        val w = 240
        val h = 240
        val source = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(220, 180, 154))
        }
        val bodyMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(bodyMask).drawRect(82f, 35f, 158f, 228f, Paint().apply { color = Color.WHITE })

        val bodyFallback = DetectedFaceRegion(
            trackingId = null,
            bounds = RectF(82f, 35f, 158f, 228f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.90f,
            isFullBodyFallback = true
        )
        val detection = DetectionMaskResult(
            maskBitmap = bodyMask,
            faceBounds = listOf(bodyFallback.bounds),
            personCoveragePercent = 25,
            detectedFacesCount = 1,
            processingTimeMs = 2L,
            faceRegions = listOf(bodyFallback)
        )

        val extracted = PersonMotionTracker.extractTargetBounds(
            result = detection,
            target = BlurTarget.EYES_ONLY,
            frameWidth = w,
            frameHeight = h,
            allowSilhouetteFallback = true
        )
        assertTrue("EYES_ONLY must reject full-body fallback regions", extracted.normalizedBounds.isEmpty())

        val overlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = source,
            detection = detection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.EYES_ONLY,
            intensity = 0.90f,
            trackedNormalizedRegions = listOf(RectF(0.34f, 0.14f, 0.66f, 0.95f))
        )!!
        assertEquals("EYES_ONLY must never blur forehead/body from fallback rect", 0, Color.alpha(overlay.getPixel(120, 60)))
        assertEquals("EYES_ONLY must never blur torso from fallback rect", 0, Color.alpha(overlay.getPixel(120, 160)))
    }

    @Test
    fun lockedFaceMatchStateAndLateralHaloChaseStaySynchronized() {
        val tracker = PersonMotionTracker(
            maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
            holdGracePeriodMs = PersonMotionTracker.PERSISTENCE_MS,
            strictExpirationTtlMs = null
        )
        val startFace = RectF(0.32f, 0.24f, 0.46f, 0.44f)
        val firstUpdate = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(startFace),
            nowElapsedMs = 3000L
        )
        val locked = firstUpdate.tracks.first()
        assertTrue(locked.isLocked)
        assertTrue(locked.isEligibleMatch)
        assertEquals(com.example.domain.model.TrackMatchState.MATCHED_LOCKED, locked.matchState)

        // Rapid horizontal shift right (+0.07f in 25ms) keeps locked ID and MATCHED_LOCKED state
        val movedFace = RectF(0.39f, 0.24f, 0.53f, 0.44f)
        val secondUpdate = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(movedFace),
            nowElapsedMs = 3025L
        )
        val chased = secondUpdate.tracks.first()
        assertEquals(locked.trackId, chased.trackId)
        assertEquals(com.example.domain.model.TrackMatchState.MATCHED_LOCKED, chased.matchState)
        assertTrue(chased.isEligibleMatch)
        assertTrue("Expected positive horizontal velocity chasing right, got ${chased.velocityPerSecX}", chased.velocityPerSecX > 1.0f)

        // HaloMotionTracker tracks FULL_FACE lateral shift across frames when detector misses
        val w = 200
        val h = 200
        fun makeFaceScene(centerX: Float): Bitmap {
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val c = Canvas(bmp)
            c.drawColor(Color.rgb(30, 34, 42))
            val paint = Paint()
            // Bright flanking hair/ear halo outside the masked face box
            paint.color = Color.rgb(235, 215, 190)
            c.drawRect(centerX - 30f, 44f, centerX + 30f, 108f, paint)
            // Darker collar anchor below chin
            paint.color = Color.rgb(200, 90, 90)
            c.drawRect(centerX - 24f, 108f, centerX + 24f, 132f, paint)
            return bmp
        }

        val halo = com.example.ai.HaloMotionTracker()
        val f1 = makeFaceScene(80f)
        val f2 = makeFaceScene(92f) // shifted right +0.06 normalized
        val faceNorm = RectF(0.33f, 0.26f, 0.47f, 0.48f) // centered at 80px (0.40)
        val t1 = tracker.updateWithPersistence(listOf(faceNorm), nowElapsedMs = 3100L).tracks
        halo.updateSignatures(f1, t1, listOf(faceNorm), BlurTarget.FULL_FACE)
        val followed = halo.trackViaHalo(f2, listOf(faceNorm), BlurTarget.FULL_FACE, nowElapsedMs = 3133L)
        assertEquals(1, followed.size)
        assertTrue(
            "Expected FULL_FACE halo to follow rightward motion (> 0.42), got ${followed.first().centerX()}",
            followed.first().centerX() > 0.42f
        )
        f1.recycle()
        f2.recycle()
    }

    @Test
    fun fastTriageLocksUnifiedIdentityWithinOneSecondAndSkipsReinterrogation() {
        assertEquals(1000L, PersonDetectorEngine.FAST_TRIAGE_WINDOW_MS)
        assertEquals(45L, PersonDetectorEngine.FAST_TRIAGE_POLL_MS)

        // Frame 1: clear female score at t=1000ms
        val pred = com.example.ai.GenderPrediction(
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.88f,
            hasModelScore = true,
            viewsConsistent = true
        )
        val s1 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = null,
            prediction = pred,
            nowMs = 1000L
        )
        assertEquals(1000L, s1.firstSeenAtMs)
        assertEquals(
            45L,
            PersonDetectorEngine.resolveFastTriageRefreshIntervalMs(
                streamMode = true,
                aiObservationLevel = com.example.domain.model.AiObservationLevel.BALANCED_AUDIT,
                genderState = s1,
                nowMs = 1045L
            )
        )
        assertFalse(
            PersonDetectorEngine.shouldSkipReinterrogationForLockedIdentity(
                streamMode = true,
                personFilter = PersonFilter.WOMEN_ONLY,
                cachedHuman = true,
                genderState = s1,
                hasVerifiedLockUnderOverlay = false,
                minLockedFrames = 2
            )
        )

        // Frame 2 (45ms later -> total 45ms, well under 1000ms): locks unified identity & skips re-interrogation
        val s2 = PersonDetectorEngine.resolveGenderWithHysteresis(
            prevState = s1,
            prediction = pred,
            nowMs = 1045L
        )
        assertEquals(1000L, s2.firstSeenAtMs)
        assertTrue(s2.isIdentityLocked)
        assertTrue(
            PersonDetectorEngine.shouldSkipReinterrogationForLockedIdentity(
                streamMode = true,
                personFilter = PersonFilter.WOMEN_ONLY,
                cachedHuman = true,
                genderState = s2,
                hasVerifiedLockUnderOverlay = true,
                minLockedFrames = 2
            )
        )
        // After 1000ms triage window, unconfirmed tracks revert to normal poll cadence
        val slowUnconfirmed = s1.copy(isIdentityLocked = false)
        assertEquals(
            115L,
            PersonDetectorEngine.resolveFastTriageRefreshIntervalMs(
                streamMode = true,
                aiObservationLevel = com.example.domain.model.AiObservationLevel.BALANCED_AUDIT,
                genderState = slowUnconfirmed,
                nowMs = 2200L
            )
        )
    }

    @Test
    fun reacquisitionSweepArmsOnSceneResetAndScalesCompactFrameResults() {
        assertEquals(1000L, PersonDetectorEngine.REACQUISITION_WINDOW_MS)
        assertEquals(288, PersonDetectorEngine.REACQUISITION_MAX_SIDE_PX)

        val engine = PersonDetectorEngine(context = null)
        // Fresh engine with zero deadline must not report an active sweep even at t=0
        assertFalse(engine.isReacquisitionSweepActive(nowMs = 0L))

        // Arming sweep at t=2000ms keeps it active strictly inside the 1000ms window
        engine.triggerReacquisitionSweep(nowMs = 2000L)
        assertTrue(engine.isReacquisitionSweepActive(nowMs = 2000L))
        assertTrue(engine.isReacquisitionSweepActive(nowMs = 2999L))
        assertTrue(engine.isReacquisitionSweepActive(nowMs = 3000L))
        assertFalse(engine.isReacquisitionSweepActive(nowMs = 3001L))

        // Clearing sweep immediately disarms it once a target is locked
        engine.clearReacquisitionSweep()
        assertFalse(engine.isReacquisitionSweepActive(nowMs = 2500L))

        // resetTrackingState() automatically arms the <= 1000ms re-acquisition sweep
        engine.resetTrackingState()
        assertTrue(engine.isReacquisitionSweepActive())
        engine.clearReacquisitionSweep()

        // Rescaling a compact 576x324 detection back to 1152x648 doubles all bounds and eye points
        val compactFace = RectF(100f, 50f, 200f, 170f)
        val compactResult = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(compactFace),
            personCoveragePercent = 18,
            detectedFacesCount = 1,
            processingTimeMs = 12L,
            faceRegions = listOf(
                DetectedFaceRegion(
                    trackingId = 42,
                    bounds = compactFace,
                    leftEyeCenter = PointF(130f, 95f),
                    rightEyeCenter = PointF(170f, 95f),
                    eyeWidth = 22f,
                    eyeHeight = 10f,
                    facialFeaturesBounds = RectF(112f, 80f, 188f, 150f),
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.88f,
                    matchState = com.example.domain.model.TrackMatchState.MATCHED_LOCKED,
                    isEligibleMatch = true
                )
            ),
            rejectedFaceBounds = listOf(RectF(300f, 60f, 360f, 130f)),
            limbRegions = listOf(
                com.example.domain.model.LimbBlurRegion(
                    centerX = 150f,
                    centerY = 220f,
                    halfLength = 40f,
                    halfThickness = 15f,
                    angleDeg = 0f,
                    category = com.example.domain.model.LimbCategory.HAND_ARM,
                    gender = DetectedGender.FEMALE,
                    femaleConfidence = 0.88f
                )
            )
        )
        val scaled = PersonDetectorEngine.scaleDetectionResultToDimensions(
            result = compactResult,
            sourceWidth = 576,
            sourceHeight = 324,
            targetWidth = 1152,
            targetHeight = 648
        )
        val scaledFace = scaled.faceBounds.single()
        assertEquals(200f, scaledFace.left, 0.01f)
        assertEquals(100f, scaledFace.top, 0.01f)
        assertEquals(400f, scaledFace.right, 0.01f)
        assertEquals(340f, scaledFace.bottom, 0.01f)

        val scaledRegion = scaled.faceRegions.single()
        assertEquals(260f, scaledRegion.leftEyeCenter!!.x, 0.01f)
        assertEquals(190f, scaledRegion.leftEyeCenter!!.y, 0.01f)
        assertEquals(340f, scaledRegion.rightEyeCenter!!.x, 0.01f)
        assertEquals(44f, scaledRegion.eyeWidth, 0.01f)
        assertEquals(20f, scaledRegion.eyeHeight, 0.01f)
        assertEquals(224f, scaledRegion.facialFeaturesBounds!!.left, 0.01f)
        assertEquals(600f, scaled.rejectedFaceBounds.single().left, 0.01f)
        assertEquals(300f, scaled.limbRegions.single().centerX, 0.01f)
        assertEquals(440f, scaled.limbRegions.single().centerY, 0.01f)
        assertEquals(80f, scaled.limbRegions.single().halfLength, 0.01f)
        assertEquals(30f, scaled.limbRegions.single().halfThickness, 0.01f)
        assertEquals(com.example.domain.model.TrackMatchState.MATCHED_LOCKED, scaledRegion.matchState)
        assertTrue(scaledRegion.isEligibleMatch)
    }

    @Test
    fun strictEligibilityGateAndCompactScanCapsEnforceZeroLeak() {
        assertTrue(PersonDetectorEngine.FAST_SCAN_MAX_SIDE_PX in 240..320)
        assertTrue(PersonDetectorEngine.REACQUISITION_MAX_SIDE_PX in 240..320)
        assertEquals(320, PersonDetectorEngine.FAST_SCAN_MAX_SIDE_PX)
        assertEquals(288, PersonDetectorEngine.REACQUISITION_MAX_SIDE_PX)
        assertEquals(1000L, PersonDetectorEngine.REACQUISITION_WINDOW_MS)

        val locked = DetectedFaceRegion(
            trackingId = 1,
            bounds = RectF(40f, 30f, 110f, 120f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.91f,
            matchState = com.example.domain.model.TrackMatchState.MATCHED_LOCKED,
            isEligibleMatch = true
        )
        val pending = DetectedFaceRegion(
            trackingId = 2,
            bounds = RectF(130f, 30f, 200f, 120f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.65f,
            matchState = com.example.domain.model.TrackMatchState.PENDING_TRIAGE,
            isEligibleMatch = true
        )
        val excluded = DetectedFaceRegion(
            trackingId = 3,
            bounds = RectF(210f, 30f, 280f, 120f),
            gender = DetectedGender.MALE,
            femaleConfidence = 0.12f,
            matchState = com.example.domain.model.TrackMatchState.EXCLUDED,
            isEligibleMatch = false
        )
        assertTrue(locked.isLockedEligible)
        assertFalse(pending.isLockedEligible)
        assertFalse(excluded.isLockedEligible)

        val kept = com.example.domain.model.StrictPersonFilterEngine.filterStrictlyLockedEligible(listOf(locked, pending, excluded))
        assertEquals(1, kept.size)
        assertEquals(1, kept.single().trackingId)

        // Zero-Leak in BlurRenderer: unverified faces + raw silhouette mask with no locked track produce null overlay
        val src = Bitmap.createBitmap(320, 240, Bitmap.Config.ARGB_8888)
        val rawMask = Bitmap.createBitmap(320, 240, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.WHITE)
        }
        val unverifiedDetection = DetectionMaskResult(
            maskBitmap = rawMask,
            faceBounds = listOf(pending.bounds),
            personCoveragePercent = 40,
            detectedFacesCount = 1,
            processingTimeMs = 8L,
            faceRegions = listOf(pending, excluded)
        )
        val leakedOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = src,
            detection = unverifiedDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_PERSON,
            intensity = 0.8f,
            strictLockedEligibleOnly = true
        )
        org.junit.Assert.assertNull("Zero-Leak gate must never draw blur for non-locked/ineligible subjects", leakedOverlay)

        // Locked eligible face DOES render an overlay immediately
        val lockedDetection = unverifiedDetection.copy(
            faceRegions = listOf(locked),
            faceBounds = listOf(locked.bounds)
        )
        val validOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = src,
            detection = lockedDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.8f,
            strictLockedEligibleOnly = true
        )
        assertNotNull("Locked eligible subject must receive blur overlay", validOverlay)
        validOverlay?.recycle()
        rawMask.recycle()
        src.recycle()
    }

    @Test
    fun strictMajorityVoteHysteresisPreventsLockedWomanFromFlickeringOrUnblurring() {
        val engine = PersonDetectorEngine(context = null)
        assertEquals(null, engine.getLockedFaceBox())
        assertEquals(null, engine.getLockedUnifiedTrackId())

        val womanPred = GenderPrediction(DetectedGender.FEMALE, femaleConfidence = 0.88f, hasModelScore = true)
        var state = PersonDetectorEngine.resolveGenderWithHysteresis(null, womanPred, nowMs = 1000L)
        state = PersonDetectorEngine.resolveGenderWithHysteresis(state, womanPred, nowMs = 1045L)
        state = PersonDetectorEngine.resolveGenderWithHysteresis(state, womanPred, nowMs = 1090L)
        assertEquals(DetectedGender.FEMALE, state.latchedGender)
        assertTrue(state.isIdentityLocked)

        val lockedRegion = DetectedFaceRegion(
            trackingId = 77,
            bounds = RectF(60f, 40f, 150f, 160f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = state.emaFemaleConf,
            matchState = com.example.domain.model.TrackMatchState.MATCHED_LOCKED,
            isEligibleMatch = true
        )
        // Transient blurry / low-confidence / opposite readings must NOT unblur a locked woman
        val noisyReadings = listOf(0.42f, 0.35f, 0.25f, 0.15f)
        for ((idx, conf) in noisyReadings.withIndex()) {
            state = PersonDetectorEngine.resolveGenderWithHysteresis(
                prevState = state,
                prediction = GenderPrediction(
                    gender = if (conf < 0.41f) DetectedGender.MALE else DetectedGender.UNKNOWN,
                    femaleConfidence = conf,
                    hasModelScore = true
                ),
                nowMs = 1135L + idx * 45L
            )
            assertEquals("Locked woman must stay FEMALE after noisy frame $conf", DetectedGender.FEMALE, state.latchedGender)
            assertTrue("Identity lock must hold after transient dip $conf", state.isIdentityLocked)
            assertTrue(
                "Locked woman must stay accepted and blurred after noisy frame $conf",
                PersonDetectorEngine.shouldAcceptStreamTarget(
                    region = lockedRegion.copy(femaleConfidence = state.emaFemaleConf),
                    genderState = state,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION
                )
            )
        }

        // An unrelated MALE subject under WOMEN_ONLY remains strictly rejected (Zero-Leak)
        val manPred = GenderPrediction(DetectedGender.MALE, femaleConfidence = 0.12f, hasModelScore = true)
        var manState = PersonDetectorEngine.resolveGenderWithHysteresis(null, manPred, nowMs = 2000L)
        manState = PersonDetectorEngine.resolveGenderWithHysteresis(manState, manPred, nowMs = 2045L)
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = DetectedFaceRegion(
                    trackingId = 88,
                    bounds = RectF(180f, 40f, 260f, 150f),
                    gender = DetectedGender.MALE,
                    femaleConfidence = manState.emaFemaleConf
                ),
                genderState = manState,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.BALANCED_AUDIT
            )
        )

        // Scene/video reset clears lockedFaceBox & unifiedTrackId and arms <= 1000ms sweep
        engine.resetTrackingState()
        assertEquals(null, engine.getLockedFaceBox())
        assertEquals(null, engine.getLockedUnifiedTrackId())
        assertTrue(engine.isReacquisitionSweepActive())
    }

    @Test
    fun motionTrackerFlushesVelocityOnDirectionReversalAndDampsMicroJitter() {
        val tracker = com.example.shared.SharedMotionTracker()
        val startMs = 1000L
        // Establish steady rightward velocity with realistic per-frame displacement
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.20f, 0.25f, 0.36f, 0.45f)),
            nowElapsedMs = startMs
        )
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.25f, 0.25f, 0.41f, 0.45f)),
            nowElapsedMs = startMs + 50L
        )
        val movingRight = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.30f, 0.25f, 0.46f, 0.45f)),
            nowElapsedMs = startMs + 100L
        ).tracks
        assertTrue("Expected positive rightward velocity (got ${movingRight.first().velocityPerSecX})", movingRight.first().velocityPerSecX > 0.5f)

        // Reverse direction immediately leftward (back-and-forth turn)
        val reversedLeft = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.24f, 0.25f, 0.40f, 0.45f)),
            nowElapsedMs = startMs + 150L
        ).tracks
        assertTrue(
            "Direction reversal must immediately drop stale rightward velocity with zero overshoot (got ${reversedLeft.first().velocityPerSecX})",
            reversedLeft.first().velocityPerSecX < 0f
        )

        // Micro-jitter at rest should stay strongly damped for visual stability
        val settleTracker = com.example.shared.SharedMotionTracker()
        settleTracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.40f, 0.30f, 0.56f, 0.50f)),
            nowElapsedMs = 2000L
        )
        val jittered = settleTracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.404f, 0.302f, 0.564f, 0.502f)),
            nowElapsedMs = 2050L
        ).tracks
        val shift = kotlin.math.abs(jittered.first().bounds.left - 0.40f)
        assertTrue("Stationary micro-jitter must be heavily damped (shift=$shift)", shift < 0.0015f)
    }

    @Test
    fun trackingLockIndicatorRespectsSettingAndEnforcesZeroLeak() {
        assertFalse("showTrackingIndicator must default to false for clean blur without green lines", com.example.domain.model.AppSettings().showTrackingIndicator)

        val width = 200
        val height = 200
        val cleanBmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val cleanCanvas = android.graphics.Canvas(cleanBmp)
        // Non-eligible target: must draw ZERO pixels
        BlurRenderer.drawTrackingLockIndicator(
            canvas = cleanCanvas,
            rect = RectF(40f, 40f, 160f, 160f),
            angleDeg = 0f,
            isLockedEligible = false,
            showBadge = true
        )
        val cleanPixels = IntArray(width * height)
        cleanBmp.getPixels(cleanPixels, 0, width, 0, 0, width, height)
        assertTrue(
            "Zero-Leak: drawTrackingLockIndicator must draw zero pixels for non-eligible subjects",
            cleanPixels.all { it == 0 }
        )

        // Locked eligible target: must draw visible emerald indicator pixels
        BlurRenderer.drawTrackingLockIndicator(
            canvas = cleanCanvas,
            rect = RectF(40f, 40f, 160f, 160f),
            angleDeg = 12f,
            isLockedEligible = true,
            showBadge = true
        )
        val drawnPixels = IntArray(width * height)
        cleanBmp.getPixels(drawnPixels, 0, width, 0, 0, width, height)
        assertTrue(
            "Locked eligible target must render visible tracking lock indicator pixels",
            drawnPixels.any { it != 0 }
        )

        // Full selective overlay with strictLockedEligibleOnly + showTrackingIndicator returns null for non-eligible
        val src = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        src.eraseColor(android.graphics.Color.rgb(120, 140, 160))
        val nonEligibleDetection = DetectionMaskResult(
            maskBitmap = null,
            faceBounds = listOf(RectF(40f, 40f, 160f, 160f)),
            personCoveragePercent = 30,
            detectedFacesCount = 1,
            processingTimeMs = 4L,
            faceRegions = listOf(
                DetectedFaceRegion(
                    trackingId = 9,
                    bounds = RectF(40f, 40f, 160f, 160f),
                    gender = DetectedGender.MALE,
                    femaleConfidence = 0.08f,
                    matchState = com.example.domain.model.TrackMatchState.EXCLUDED,
                    isEligibleMatch = false
                )
            )
        )
        val leakedOverlay = BlurRenderer.renderSelectiveOverlayOnly(
            source = src,
            detection = nonEligibleDetection,
            style = BlurStyle.GAUSSIAN,
            target = BlurTarget.FULL_FACE,
            intensity = 0.8f,
            strictLockedEligibleOnly = true,
            showTrackingIndicator = true
        )
        org.junit.Assert.assertNull(
            "Zero-Leak: renderSelectiveOverlayOnly must return null with zero indicator pixels for non-eligible subject",
            leakedOverlay
        )

        src.recycle()
        cleanBmp.recycle()
    }

    @Test
    fun stationaryFaceDeadbandFreezesMaskWithZeroSelfOscillation() {
        val tracker = com.example.shared.SharedMotionTracker()
        val anchor = com.example.shared.NormRect(0.35f, 0.25f, 0.55f, 0.50f)
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(anchor),
            nowElapsedMs = 1000L
        )
        // Simulate subtle ML micro-jitter inside deadband (< 0.0085f)
        val afterJitter = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(com.example.shared.NormRect(0.354f, 0.253f, 0.554f, 0.503f)),
            nowElapsedMs = 1040L
        ).tracks.first()
        assertEquals("Stationary face must stay frozen at anchor left", anchor.left, afterJitter.bounds.left, 0.0001f)
        assertEquals("Stationary face must zero X velocity", 0f, afterJitter.velocityPerSecX, 0.0001f)
        assertEquals("Stationary face must zero Y velocity", 0f, afterJitter.velocityPerSecY, 0.0001f)
        assertEquals("Stationary face must zero X accel", 0f, afterJitter.accelPerSecX, 0.0001f)
        assertEquals("Stationary face must zero Y accel", 0f, afterJitter.accelPerSecY, 0.0001f)

        // Even 500ms later, interpolation & subframe transform must NOT drift or swing
        val laterBounds = afterJitter.interpolateBoundsAtNanos((1040L + 500L) * 1_000_000L)
        assertEquals(anchor.left, laterBounds.left, 0.0001f)
        assertEquals(anchor.top, laterBounds.top, 0.0001f)
        val delta = tracker.subframeTransformSinceNanos(1040L * 1_000_000L, 1540L * 1_000_000L)
        assertEquals(0f, delta.dxNorm, 0.0001f)
        assertEquals(0f, delta.dyNorm, 0.0001f)
    }

    @Test
    fun groupPhotoModesEnforceStrictZeroLeakAndCarveOutRejectedPerson() {
        val w = 240
        val h = 240
        val src = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        src.eraseColor(android.graphics.Color.rgb(180, 150, 130))

        // Shared person segmentation mask covering BOTH left (matched woman) & right (rejected man)
        val sharedMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val mCanvas = android.graphics.Canvas(sharedMask)
        val mPaint = android.graphics.Paint().apply { color = android.graphics.Color.WHITE }
        mCanvas.drawRect(15f, 30f, 100f, 230f, mPaint)   // left person (matched woman)
        mCanvas.drawRect(140f, 30f, 225f, 230f, mPaint)  // right person (rejected man)

        val matchedWoman = DetectedFaceRegion(
            trackingId = 10,
            bounds = RectF(35f, 35f, 80f, 95f),
            leftEyeCenter = PointF(65f, 58f),
            rightEyeCenter = PointF(49f, 58f),
            leftEyeOuterCorner = PointF(71f, 58f),
            rightEyeOuterCorner = PointF(43f, 58f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.92f,
            matchState = com.example.domain.model.TrackMatchState.MATCHED_LOCKED,
            isEligibleMatch = true
        )
        val rejectedManBounds = RectF(160f, 35f, 205f, 95f)
        val groupDetection = DetectionMaskResult(
            maskBitmap = sharedMask,
            faceBounds = listOf(matchedWoman.bounds),
            personCoveragePercent = 50,
            detectedFacesCount = 2,
            processingTimeMs = 5L,
            faceRegions = listOf(matchedWoman),
            rejectedFaceBounds = listOf(rejectedManBounds)
        )

        for (mode in listOf(BlurTarget.FULL_FACE, BlurTarget.FULL_PERSON, BlurTarget.EYES_ONLY)) {
            val overlay = BlurRenderer.renderSelectiveOverlayOnly(
                source = src,
                detection = groupDetection,
                style = BlurStyle.GAUSSIAN,
                target = mode,
                intensity = 0.85f,
                strictLockedEligibleOnly = true,
                showTrackingIndicator = false
            )
            assertNotNull("Matched woman must be blurred in mode $mode", overlay)
            val bmp = overlay!!
            // Zero-Leak: check rejected man face & body center pixels have ZERO alpha
            val rejFaceAlpha = android.graphics.Color.alpha(bmp.getPixel(182, 65))
            val rejBodyAlpha = android.graphics.Color.alpha(bmp.getPixel(182, 165))
            assertEquals("Zero-Leak violation on rejected man face in $mode", 0, rejFaceAlpha)
            assertEquals("Zero-Leak violation on rejected man body in $mode", 0, rejBodyAlpha)

            // Matched woman face/eyes MUST have visible blur
            val accFaceAlpha = android.graphics.Color.alpha(bmp.getPixel(57, 58))
            assertTrue("Matched woman must receive blur in $mode (alpha=$accFaceAlpha)", accFaceAlpha > 0)

            // In FULL_FACE and EYES_ONLY, matched woman's lower body must NOT be blurred
            if (mode == BlurTarget.FULL_FACE || mode == BlurTarget.EYES_ONLY) {
                val accBodyAlpha = android.graphics.Color.alpha(bmp.getPixel(57, 180))
                assertEquals("Mode $mode must NEVER blur lower body (alpha=$accBodyAlpha)", 0, accBodyAlpha)
            }
            bmp.recycle()
        }

        sharedMask.recycle()
        src.recycle()
    }

    @Test
    fun inAppVideoRecorderValidatesFramesCompositesOverlayAndRejectsBlackClips() {
        val w = 64
        val h = 64
        val blackPixels = IntArray(w * h) { android.graphics.Color.BLACK }
        assertFalse(
            "All-black frame must be rejected as non-visible",
            com.example.ai.InAppVideoRecorder.hasVisibleFrameContent(blackPixels, w, h)
        )

        val camBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        camBmp.eraseColor(android.graphics.Color.rgb(60, 140, 200))
        val overlayBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        overlayBmp.eraseColor(android.graphics.Color.TRANSPARENT)
        val oCanvas = android.graphics.Canvas(overlayBmp)
        oCanvas.drawRect(
            16f,
            16f,
            48f,
            48f,
            android.graphics.Paint().apply { color = android.graphics.Color.rgb(240, 40, 40) }
        )

        val merged = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        com.example.ai.InAppVideoRecorder.compositeCameraAndOverlay(merged, camBmp, overlayBmp)
        val mergedPixels = IntArray(w * h)
        merged.getPixels(mergedPixels, 0, w, 0, 0, w, h)
        assertTrue(
            "Merged camera + overlay frame must contain visible content",
            com.example.ai.InAppVideoRecorder.hasVisibleFrameContent(mergedPixels, w, h)
        )

        // Verify YUV420 planar conversion produces valid limited-range non-black luminance
        val yPlane = ByteArray(w * h)
        val uPlane = ByteArray((w / 2) * (h / 2))
        val vPlane = ByteArray((w / 2) * (h / 2))
        com.example.ai.InAppVideoRecorder.argbToYuv420Planar(mergedPixels, w, h, yPlane, uPlane, vPlane)
        val sampleY = yPlane[0].toInt() and 0xFF
        assertTrue("Expected bright camera luminance in Y plane (got $sampleY)", sampleY > 50)

        // Validate recording guard rejects 0 frames, 0 visible frames, unstarted muxer, and tiny files
        assertFalse(com.example.ai.InAppVideoRecorder.validateRecordedStats(muxerStarted = true, encodedFrames = 0, visibleFrames = 0, fileSizeBytes = 50_000L))
        assertFalse(com.example.ai.InAppVideoRecorder.validateRecordedStats(muxerStarted = true, encodedFrames = 10, visibleFrames = 0, fileSizeBytes = 50_000L))
        assertFalse(com.example.ai.InAppVideoRecorder.validateRecordedStats(muxerStarted = false, encodedFrames = 10, visibleFrames = 10, fileSizeBytes = 50_000L))
        assertFalse(com.example.ai.InAppVideoRecorder.validateRecordedStats(muxerStarted = true, encodedFrames = 10, visibleFrames = 10, fileSizeBytes = 200L))
        assertTrue(com.example.ai.InAppVideoRecorder.validateRecordedStats(muxerStarted = true, encodedFrames = 10, visibleFrames = 8, fileSizeBytes = 50_000L))

        camBmp.recycle()
        overlayBmp.recycle()
        merged.recycle()
    }

    @Test
    fun audioVisualVoiceAnalyzerClassifiesMaleFemaleChildAndRejectsSilence() {
        val sampleRate = 16000
        fun synthSine(freqHz: Float, amp: Float = 0.45f, len: Int = 720): ShortArray {
            return ShortArray(len) { i ->
                val v = kotlin.math.sin(2.0 * kotlin.math.PI * freqHz * i / sampleRate) * amp * Short.MAX_VALUE
                v.toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            }
        }

        val silence = ShortArray(720) { 0 }
        val maleAnalyzer = com.example.ai.VoiceGenderAnalyzer(minConsistentFrames = 3)
        val silenceHint = maleAnalyzer.analyzePcm16(silence, sampleRateHz = sampleRate, timestampMs = 100L)
        assertFalse(silenceHint.isSpeechActive)
        assertEquals(com.example.ai.AudioGenderHintType.UNKNOWN, silenceHint.type)

        var maleHint = com.example.ai.AudioGenderHint.NONE
        val maleWave = synthSine(120f)
        repeat(4) { idx ->
            maleHint = maleAnalyzer.analyzePcm16(maleWave, sampleRateHz = sampleRate, timestampMs = 200L + idx * 45L)
        }
        assertEquals(com.example.ai.AudioGenderHintType.LIKELY_MALE, maleHint.type)
        assertTrue(maleHint.confidence >= 0.55f)

        val femaleAnalyzer = com.example.ai.VoiceGenderAnalyzer(minConsistentFrames = 3)
        var femaleHint = com.example.ai.AudioGenderHint.NONE
        val femaleWave = synthSine(220f)
        repeat(4) { idx ->
            femaleHint = femaleAnalyzer.analyzePcm16(femaleWave, sampleRateHz = sampleRate, timestampMs = 200L + idx * 45L)
        }
        assertEquals(com.example.ai.AudioGenderHintType.LIKELY_FEMALE, femaleHint.type)
        assertTrue(femaleHint.confidence >= 0.55f)

        val childAnalyzer = com.example.ai.VoiceGenderAnalyzer(minConsistentFrames = 3)
        var childHint = com.example.ai.AudioGenderHint.NONE
        val childWave = synthSine(310f)
        repeat(4) { idx ->
            childHint = childAnalyzer.analyzePcm16(childWave, sampleRateHz = sampleRate, timestampMs = 200L + idx * 45L)
        }
        assertEquals(com.example.ai.AudioGenderHintType.LIKELY_CHILD, childHint.type)
    }

    @Test
    fun audioVisualFusionBoostsMatchingAndBlocksOppositeAndChild() {
        val femaleVoice = com.example.ai.AudioGenderHint(
            type = com.example.ai.AudioGenderHintType.LIKELY_FEMALE,
            f0Hz = 225f,
            confidence = 0.85f,
            isSpeechActive = true,
            timestampMs = 1000L
        )
        // Matching woman gets boosted & identity-locked
        val boostWoman = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.68f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = femaleVoice,
            nowMs = 1100L
        )
        assertTrue(boostWoman.audioConfirmedMatch)
        assertTrue(boostWoman.shouldForceIdentityLock)
        assertTrue(boostWoman.boostedFemaleConf > 0.78f && boostWoman.boostedFemaleConf <= 0.81f)

        // Zero-Leak: female voice in background must NEVER turn a clearly male face into a match
        val maleFaceWithFemaleVoice = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.18f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = femaleVoice,
            nowMs = 1100L
        )
        assertFalse(maleFaceWithFemaleVoice.audioConfirmedMatch)
        assertFalse(maleFaceWithFemaleVoice.shouldForceIdentityLock)
        assertEquals(0.18f, maleFaceWithFemaleVoice.boostedFemaleConf, 0.001f)

        // High-pitched child voice NEVER cancels blur on a visually adult woman
        val childVoice = com.example.ai.AudioGenderHint(
            type = com.example.ai.AudioGenderHintType.LIKELY_CHILD,
            f0Hz = 315f,
            confidence = 0.80f,
            isSpeechActive = true,
            timestampMs = 1000L
        )
        val adultWithChildVoiceInBg = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.84f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = childVoice,
            nowMs = 1100L,
            isLikelyJuvenile = false
        )
        assertFalse(adultWithChildVoiceInBg.suppressChildAmbiguity)
        assertEquals(0.84f, adultWithChildVoiceInBg.boostedFemaleConf, 0.001f)

        // Silent video / still image (no audio): visual score stays completely intact
        val silentAdultWoman = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.82f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = com.example.ai.AudioGenderHint.NONE,
            nowMs = 1100L,
            isLikelyJuvenile = false
        )
        assertFalse(silentAdultWoman.suppressChildAmbiguity)
        assertEquals(0.82f, silentAdultWoman.boostedFemaleConf, 0.001f)

        // Borderline male/ambiguous face must NEVER be flipped by female voice
        val borderlineWithFemaleVoice = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.52f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = femaleVoice,
            nowMs = 1100L,
            isLikelyJuvenile = false
        )
        assertFalse(borderlineWithFemaleVoice.audioConfirmedMatch)
        assertEquals(0.52f, borderlineWithFemaleVoice.boostedFemaleConf, 0.001f)

        // Single-speaker conflict: strong male voice dampens borderline face (0.63) under WOMEN_ONLY
        val maleVoice = com.example.ai.AudioGenderHint(
            type = com.example.ai.AudioGenderHintType.LIKELY_MALE,
            f0Hz = 120f,
            confidence = 0.86f,
            isSpeechActive = true,
            timestampMs = 1000L
        )
        val singleSpeakerConflict = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.63f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = maleVoice,
            nowMs = 1100L,
            isLikelyJuvenile = false,
            frameHumanCount = 1
        )
        // Vision-First, Audio-Non-Veto: man speaking MUST NEVER dampen or drop a girl under WOMEN_ONLY
        assertFalse(singleSpeakerConflict.audioConflictDampened)
        assertEquals(0.63f, singleSpeakerConflict.boostedFemaleConf, 0.001f)
        assertFalse(singleSpeakerConflict.audioConfirmedMatch)

        // Multi-person scene safety: man speaking must NEVER dampen a matching woman in the same frame
        val multiPersonSafe = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.63f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = maleVoice,
            nowMs = 1100L,
            isLikelyJuvenile = false,
            frameHumanCount = 2
        )
        assertFalse(multiPersonSafe.audioConflictDampened)
        assertEquals(0.63f, multiPersonSafe.boostedFemaleConf, 0.001f)

        // Visually juvenile ambiguous boy (< 0.56f) stays suppressed (Zero-Leak) regardless of voice
        val youngBoy = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.48f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = childVoice,
            nowMs = 1100L,
            isLikelyJuvenile = true
        )
        assertFalse(youngBoy.audioConfirmedMatch)
        assertTrue(youngBoy.suppressChildAmbiguity)
        assertFalse(youngBoy.shouldForceIdentityLock)
    }

    @Test
    fun smoothMonotonicPtsClampsJitterAndStalls() {
        assertEquals(0L, com.example.ai.InAppVideoRecorder.smoothMonotonicPtsUs(-1L, 0L))
        // Duplicate / backwards timestamp advances cleanly by 33.3ms
        assertEquals(33_333L, com.example.ai.InAppVideoRecorder.smoothMonotonicPtsUs(0L, 0L))
        assertEquals(66_666L, com.example.ai.InAppVideoRecorder.smoothMonotonicPtsUs(33_333L, 10_000L))
        // Burst frame delta (< 16.6ms) clamped to 16.6ms
        assertEquals(116_667L, com.example.ai.InAppVideoRecorder.smoothMonotonicPtsUs(100_000L, 104_000L))
        // Large stall gap (> 66.6ms) smoothed to 33.3ms to avoid playback stutter
        assertEquals(133_333L, com.example.ai.InAppVideoRecorder.smoothMonotonicPtsUs(100_000L, 650_000L))
        // Normal 33ms delta preserved faithfully
        assertEquals(133_000L, com.example.ai.InAppVideoRecorder.smoothMonotonicPtsUs(100_000L, 133_000L))
    }

    @Test
    fun fullFaceBoundsCoverageRejectsHalfFaceContour() {
        val fullFace = RectF(100f, 100f, 300f, 340f)
        // Half-face contour (only left half detected) MUST be rejected so BlurRenderer falls back to full bounds
        val leftHalfOnly = RectF(100f, 110f, 200f, 330f)
        assertFalse(BlurRenderer.isFullFaceBoundsCoverage(leftHalfOnly, fullFace))

        // Off-center narrow contour MUST be rejected
        val offCenterNarrow = RectF(165f, 110f, 300f, 330f)
        assertFalse(BlurRenderer.isFullFaceBoundsCoverage(offCenterNarrow, fullFace))

        // Symmetric full-face contour MUST be accepted
        val symmetricFull = RectF(112f, 114f, 288f, 330f)
        assertTrue(BlurRenderer.isFullFaceBoundsCoverage(symmetricFull, fullFace))
    }

    @Test
    fun safeZeroLeakCarveRectsNeverSlicesMatchedFaceInHalf() {
        val matchedWoman = RectF(100f, 100f, 260f, 300f)

        // 1. Overlapping duplicate detection shifted slightly right MUST produce ZERO carve rects
        val overlappingDuplicate = RectF(170f, 105f, 320f, 295f)
        val noCut = BlurRenderer.computeSafeZeroLeakCarveRects(
            rejectedBounds = listOf(overlappingDuplicate),
            matchedBounds = listOf(matchedWoman),
            canvasWidth = 640f,
            canvasHeight = 480f,
            isBodyMode = false
        )
        assertTrue("Overlapping duplicate must never carve into matched face", noCut.isEmpty())

        // 2. Adjacent distinct rejected man next to matched woman: carve rect MUST stay strictly right of woman's full box + margin
        val adjacentMan = RectF(285f, 100f, 440f, 300f)
        val safeCarves = BlurRenderer.computeSafeZeroLeakCarveRects(
            rejectedBounds = listOf(adjacentMan),
            matchedBounds = listOf(matchedWoman),
            canvasWidth = 640f,
            canvasHeight = 480f,
            isBodyMode = false
        )
        assertEquals(1, safeCarves.size)
        assertTrue(
            "Carve rect left (${safeCarves[0].left}) must stay strictly outside matched woman's right (${matchedWoman.right})",
            safeCarves[0].left >= matchedWoman.right
        )
    }

    @Test
    fun lockedTargetPersistsWhenAudioStopsOrGoesSilent() {
        val womanRegion = DetectedFaceRegion(
            trackingId = 91,
            bounds = RectF(120f, 80f, 280f, 290f),
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.58f
        )
        // Confirmed & locked on frame 1 via audio-visual match, then audio goes silent on frame 2
        val lockedState = TrackedGenderState(
            emaFemaleConf = 0.78f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 1,
            lastClassifiedAtMs = 1000L,
            recentVotes = listOf(DetectedGender.FEMALE),
            isIdentityLocked = true,
            audioConfirmedMatch = true
        )
        assertTrue(
            "Audio-confirmed/locked target must stay blurred even after audio goes silent",
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = womanRegion,
                genderState = lockedState,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION
            )
        )
    }

    @Test
    fun juvenileFaceExclusionEnforcesZeroLeakUnderStrictFilters() {
        val juvenileRegion = DetectedFaceRegion(
            trackingId = 77,
            bounds = RectF(100f, 100f, 200f, 220f),
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.48f
        )
        val juvenileState = TrackedGenderState(
            emaFemaleConf = 0.48f,
            latchedGender = DetectedGender.UNKNOWN,
            hasReliableScore = true,
            confirmedFrames = 3,
            lastClassifiedAtMs = 500L,
            recentVotes = listOf(DetectedGender.UNKNOWN, DetectedGender.UNKNOWN, DetectedGender.UNKNOWN),
            isIdentityLocked = false,
            isLikelyJuvenile = true
        )
        assertTrue(PersonDetectorEngine.isLikelyChildOrAmbiguousMatch(juvenileState, PersonFilter.WOMEN_ONLY))
        assertFalse(
            "Ambiguous young boy/child (< 0.56f without SessionLock) must stay unblurred (Zero-Leak) under WOMEN_ONLY",
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = juvenileRegion,
                genderState = juvenileState,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )
        // Female-First: matched woman (>= 0.56f) or locked woman is NEVER blocked as a child
        val matchedSmoothWoman = juvenileState.copy(
            emaFemaleConf = 0.72f,
            latchedGender = DetectedGender.FEMALE,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertFalse(PersonDetectorEngine.isLikelyChildOrAmbiguousMatch(matchedSmoothWoman, PersonFilter.WOMEN_ONLY))
        val lockedWomanWithChildFlicker = juvenileState.copy(
            emaFemaleConf = 0.50f,
            latchedGender = DetectedGender.FEMALE,
            isIdentityLocked = true,
            isLikelyJuvenile = true
        )
        assertFalse(PersonDetectorEngine.isLikelyChildOrAmbiguousMatch(lockedWomanWithChildFlicker, PersonFilter.WOMEN_ONLY))

        val adultWomanState = juvenileState.copy(
            emaFemaleConf = 0.84f,
            latchedGender = DetectedGender.FEMALE,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE, DetectedGender.FEMALE),
            isLikelyJuvenile = false,
            isIdentityLocked = true
        )
        val adultWomanRegion = juvenileRegion.copy(gender = DetectedGender.FEMALE, femaleConfidence = 0.84f)
        assertTrue(
            "Confirmed adult woman must remain accepted & locked under WOMEN_ONLY",
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = adultWomanRegion,
                genderState = adultWomanState,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )
    }

    @Test
    fun videoPlaybackHealthGuardRecoversOnceBeforeError() {
        assertEquals(
            com.example.ai.VideoPlaybackHealthAction.OK,
            com.example.ai.VideoPlaybackHealthGuard.evaluate(
                firstFrameRendered = true,
                elapsedWaitingMs = 5000L,
                consecutiveBlackFrames = 0,
                hasRetried = false,
                playerError = null
            )
        )
        assertEquals(
            com.example.ai.VideoPlaybackHealthAction.RETRY,
            com.example.ai.VideoPlaybackHealthGuard.evaluate(
                firstFrameRendered = false,
                elapsedWaitingMs = 2000L,
                consecutiveBlackFrames = 0,
                hasRetried = false,
                playerError = null
            )
        )
        assertEquals(
            com.example.ai.VideoPlaybackHealthAction.RETRY,
            com.example.ai.VideoPlaybackHealthGuard.evaluate(
                firstFrameRendered = true,
                elapsedWaitingMs = 500L,
                consecutiveBlackFrames = 4,
                hasRetried = false,
                playerError = null
            )
        )
        assertEquals(
            com.example.ai.VideoPlaybackHealthAction.ERROR,
            com.example.ai.VideoPlaybackHealthGuard.evaluate(
                firstFrameRendered = false,
                elapsedWaitingMs = 2200L,
                consecutiveBlackFrames = 4,
                hasRetried = true,
                playerError = null
            )
        )
        assertEquals(
            com.example.ai.VideoPlaybackHealthAction.ERROR,
            com.example.ai.VideoPlaybackHealthGuard.evaluate(
                firstFrameRendered = false,
                elapsedWaitingMs = 100L,
                consecutiveBlackFrames = 0,
                hasRetried = true,
                playerError = "DECODER_INIT_FAILED"
            )
        )
    }

    @Test
    fun recordedFileHandoffProtectionAndSourceDiagnostics() {
        // Handed-off recordings MUST NEVER be deleted by abortAndRelease()/onDispose
        assertFalse(com.example.ai.InAppVideoRecorder.canDeleteOnAbort(handedOff = true))
        assertTrue(com.example.ai.InAppVideoRecorder.canDeleteOnAbort(handedOff = false))

        // Source diagnostic catches empty URI, missing file, unreadable file, 0-byte, and truncated file
        assertEquals(
            "URI فارغ",
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource(null, true, true, 50_000L)
        )
        assertEquals(
            "ملف غير موجود",
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource("file:///cache/v.mp4", false, true, 0L)
        )
        assertEquals(
            "صلاحيات قراءة غير متاحة",
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource("file:///cache/v.mp4", true, false, 50_000L)
        )
        assertEquals(
            "حجم الملف صفر بايت",
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource("file:///cache/v.mp4", true, true, 0L)
        )
        assertTrue(
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource("file:///cache/v.mp4", true, true, 512L) != null
        )
        assertEquals(
            null,
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource("file:///cache/v.mp4", true, true, 50_000L)
        )
        assertEquals(
            null,
            com.example.ai.InAppVideoRecorder.diagnoseLocalVideoSource("content://media/video/1", true, true, 0L)
        )
    }

    @Test
    fun visionFirstAudioNeverVetoesOppositeInWomenOrMenMode() {
        val femaleVoice = com.example.ai.AudioGenderHint(
            type = com.example.ai.AudioGenderHintType.LIKELY_FEMALE,
            f0Hz = 225f,
            confidence = 0.92f,
            isSpeechActive = true,
            timestampMs = 1000L
        )
        val maleVoice = com.example.ai.AudioGenderHint(
            type = com.example.ai.AudioGenderHintType.LIKELY_MALE,
            f0Hz = 115f,
            confidence = 0.92f,
            isSpeechActive = true,
            timestampMs = 1000L
        )
        val womanWithMaleVoice = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.68f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = maleVoice,
            nowMs = 1100L,
            isLikelyJuvenile = false,
            frameHumanCount = 1
        )
        assertFalse(womanWithMaleVoice.audioConflictDampened)
        assertEquals(0.68f, womanWithMaleVoice.boostedFemaleConf, 0.001f)
        assertEquals(0f, womanWithMaleVoice.appliedBoostDelta, 0.001f)

        val manWithFemaleVoice = com.example.ai.AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.34f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.MEN_ONLY,
            audioHint = femaleVoice,
            nowMs = 1100L,
            isLikelyJuvenile = false,
            frameHumanCount = 1
        )
        assertFalse(manWithFemaleVoice.audioConflictDampened)
        assertEquals(0.34f, manWithFemaleVoice.boostedFemaleConf, 0.001f)
        assertEquals(0f, manWithFemaleVoice.appliedBoostDelta, 0.001f)
    }

    @Test
    fun lockedOrAudioConfirmedTargetSkipsReinterrogationWithout3to5sDrop() {
        val lockedSingleFrame = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.86f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 1,
            lastClassifiedAtMs = 1000L,
            recentVotes = listOf(DetectedGender.FEMALE),
            firstSeenAtMs = 1000L,
            isIdentityLocked = true,
            audioConfirmedMatch = false
        )
        assertTrue(
            PersonDetectorEngine.shouldSkipReinterrogationForLockedIdentity(
                streamMode = true,
                personFilter = PersonFilter.WOMEN_ONLY,
                cachedHuman = true,
                genderState = lockedSingleFrame,
                hasVerifiedLockUnderOverlay = false,
                minLockedFrames = 3
            )
        )
        val audioConfirmedSingleFrame = lockedSingleFrame.copy(
            isIdentityLocked = false,
            audioConfirmedMatch = true
        )
        assertTrue(
            PersonDetectorEngine.shouldSkipReinterrogationForLockedIdentity(
                streamMode = true,
                personFilter = PersonFilter.WOMEN_ONLY,
                cachedHuman = true,
                genderState = audioConfirmedSingleFrame,
                hasVerifiedLockUnderOverlay = false,
                minLockedFrames = 3
            )
        )
    }

    @Test
    fun zeroLagMotionTrackerSnapsFastAndClampsStationaryDeadband() {
        val tracker = com.example.shared.SharedMotionTracker()
        val start = com.example.shared.NormRect(0.20f, 0.25f, 0.40f, 0.55f)
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(start),
            nowElapsedMs = 1000L,
            nowElapsedNanos = 1_000_000_000L
        )
        // Tiny sub-deadband jitter must stay frozen rock-solid with zero velocity
        val jitter = com.example.shared.NormRect(0.203f, 0.252f, 0.403f, 0.552f)
        val afterJitter = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(jitter),
            nowElapsedMs = 1016L,
            nowElapsedNanos = 1_016_000_000L
        ).tracks.first()
        assertEquals(start.left, afterJitter.bounds.left, 0.0001f)
        assertEquals(0f, afterJitter.velocityPerSecX, 0.0001f)

        // Rapid lateral shift must track near-instantly (high-alpha, minimal lag)
        val moved = com.example.shared.NormRect(0.32f, 0.25f, 0.52f, 0.55f)
        val afterMove = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(moved),
            nowElapsedMs = 1040L,
            nowElapsedNanos = 1_040_000_000L
        ).tracks.first()
        assertTrue(
            "Expected zero-lag fast response close to 0.32f, got ${afterMove.bounds.left}",
            afterMove.bounds.left >= 0.31f
        )
    }

    @Test
    fun asymmetricPrecisionMakesWomenModeStricterAndLongerLockedThanMenMode() {
        val women = com.example.shared.SharedStrictFilterEngine.resolveAsymmetricAuditProfile(
            com.example.shared.SharedPersonFilter.WOMEN_ONLY
        )
        val men = com.example.shared.SharedStrictFilterEngine.resolveAsymmetricAuditProfile(
            com.example.shared.SharedPersonFilter.MEN_ONLY
        )
        assertTrue(women.oppositeVotesToUnlock > men.oppositeVotesToUnlock)
        assertTrue(women.stabilizerOppositeToFlip > men.stabilizerOppositeToFlip)
        assertTrue(women.sessionLockMaxIdleMs > men.sessionLockMaxIdleMs)
        assertTrue(women.audioMatchMinVisualConf > 0.50f)

        // Female-First decoupled juvenile Zero-Leak in WOMEN_ONLY (ambiguous juvenile 0.48f rejected, matched woman 0.81f accepted)
        val juvenileAmbiguous = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.48f,
            latchedGender = DetectedGender.UNKNOWN,
            hasReliableScore = true,
            confirmedFrames = 3,
            isLikelyJuvenile = true
        )
        assertTrue(PersonDetectorEngine.isLikelyChildOrAmbiguousMatch(juvenileAmbiguous, PersonFilter.WOMEN_ONLY))
        val matchedSmoothFem = juvenileAmbiguous.copy(emaFemaleConf = 0.81f, latchedGender = DetectedGender.FEMALE)
        assertFalse(PersonDetectorEngine.isLikelyChildOrAmbiguousMatch(matchedSmoothFem, PersonFilter.WOMEN_ONLY))

        // Minute-long SessionLock: woman stays locked across >60s & resists 6 transient opposite noise votes
        val lockedWoman = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.85f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 12,
            lastClassifiedAtMs = 65_000L,
            recentVotes = listOf(
                DetectedGender.FEMALE,
                DetectedGender.MALE, DetectedGender.MALE, DetectedGender.MALE,
                DetectedGender.MALE, DetectedGender.MALE, DetectedGender.MALE
            ),
            firstSeenAtMs = 1_000L,
            isIdentityLocked = true,
            audioConfirmedMatch = true
        )
        val womanRegion = DetectedFaceRegion(
            trackingId = 42,
            bounds = RectF(120f, 90f, 260f, 270f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.85f
        )
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = womanRegion,
                genderState = lockedWoman,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION
            )
        )
        assertTrue(
            PersonDetectorEngine.shouldSkipReinterrogationForLockedIdentity(
                streamMode = true,
                personFilter = PersonFilter.WOMEN_ONLY,
                cachedHuman = true,
                genderState = lockedWoman,
                hasVerifiedLockUnderOverlay = true,
                minLockedFrames = 3
            )
        )
    }

    @Test
    fun scopedAudioConfirmationMemoryBindsStrictlyToConfirmedTargetOnly() {
        val memory = com.example.ai.ScopedAudioConfirmationMemory(maxIdleMs = 120_000L)
        // Bind female voice confirmation strictly to Target A (trackId = 10, left side)
        memory.bindMatch(
            trackId = 10,
            gender = DetectedGender.FEMALE,
            normLeft = 0.10f,
            normTop = 0.20f,
            normRight = 0.28f,
            normBottom = 0.50f,
            nowMs = 1_000L
        )
        // Target A remains confirmed even 70 seconds later during audio silence/change
        assertTrue(
            memory.isConfirmedForTarget(
                trackId = 10,
                normLeft = 0.12f,
                normTop = 0.21f,
                normRight = 0.30f,
                normBottom = 0.51f,
                expectedGender = DetectedGender.FEMALE,
                nowMs = 71_000L
            )
        )
        // Bystander B (trackId = 20, right side) MUST NOT inherit Target A's scoped voice boost
        assertFalse(
            memory.isConfirmedForTarget(
                trackId = 20,
                normLeft = 0.65f,
                normTop = 0.20f,
                normRight = 0.85f,
                normBottom = 0.50f,
                expectedGender = DetectedGender.FEMALE,
                nowMs = 71_000L
            )
        )
        // Verify millisecond cadence & core constants remain intact
        assertEquals(2000, PersonMotionTracker.SCAN_RATE_HZ)
        assertEquals(2000, PersonMotionTracker.TARGET_FPS)
        assertEquals(1800L, PersonMotionTracker.PERSISTENCE_MS)
        assertEquals(1L, PersonMotionTracker.SCAN_INTERVAL_MS)
    }

    @Test
    fun womenOnlyDecoupledGateAcceptsDimAngledWomanAndBlocksMenAndChildren() {
        val angledRegion = DetectedFaceRegion(
            trackingId = 301,
            bounds = RectF(100f, 80f, 220f, 240f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.68f,
            headEulerAngleY = 26f
        )
        // Dim/angled real woman with clean female consensus -> ACCEPTED under HUMAN_PRECISION
        val dimAngledWoman = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.68f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 3,
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.FEMALE, DetectedGender.FEMALE)
        )
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion,
                genderState = dimAngledWoman,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )
        // Silent woman confirmed by scoped audio memory -> ACCEPTED
        val scopedAudioWoman = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.58f,
            latchedGender = DetectedGender.FEMALE,
            hasReliableScore = true,
            confirmedFrames = 1,
            recentVotes = listOf(DetectedGender.FEMALE),
            audioConfirmedMatch = true
        )
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion.copy(femaleConfidence = 0.58f),
                genderState = scopedAudioWoman,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )
        // Men, ambiguous borderline, mixed-vote targets, and juvenile boys -> STRICTLY REJECTED (Zero-Leak)
        val maleState = com.example.ai.TrackedGenderState(
            emaFemaleConf = 0.34f,
            latchedGender = DetectedGender.MALE,
            hasReliableScore = true,
            confirmedFrames = 3,
            recentVotes = listOf(DetectedGender.MALE, DetectedGender.MALE, DetectedGender.MALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion.copy(gender = DetectedGender.MALE, femaleConfidence = 0.34f),
                genderState = maleState,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )
        val mixedVotesState = dimAngledWoman.copy(
            recentVotes = listOf(DetectedGender.FEMALE, DetectedGender.MALE, DetectedGender.FEMALE)
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion,
                genderState = mixedVotesState,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )
        val ambiguous52 = dimAngledWoman.copy(emaFemaleConf = 0.52f)
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion.copy(femaleConfidence = 0.52f),
                genderState = ambiguous52,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )
        val juvenileBoy = dimAngledWoman.copy(
            emaFemaleConf = 0.48f,
            latchedGender = DetectedGender.UNKNOWN,
            recentVotes = listOf(DetectedGender.UNKNOWN, DetectedGender.UNKNOWN, DetectedGender.UNKNOWN),
            isLikelyJuvenile = true
        )
        assertFalse(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion.copy(gender = DetectedGender.UNKNOWN, femaleConfidence = 0.48f),
                genderState = juvenileBoy,
                personFilter = PersonFilter.WOMEN_ONLY
            )
        )
        // Smooth-skinned adult woman (0.68f, isLikelyJuvenile=true) MUST STILL be accepted (Female-First Before Child-Reject)
        val smoothAdultWoman = dimAngledWoman.copy(emaFemaleConf = 0.68f, isLikelyJuvenile = true)
        assertTrue(
            PersonDetectorEngine.shouldAcceptStreamTarget(
                region = angledRegion.copy(femaleConfidence = 0.68f),
                genderState = smoothAdultWoman,
                personFilter = PersonFilter.WOMEN_ONLY,
                observationLevel = com.example.domain.model.AiObservationLevel.HUMAN_PRECISION,
                confidenceThreshold = 0.78f
            )
        )
    }

    @Test
    fun allMatchedMultiFaceGroupSceneTracksAndLocksAllMatchedWomenWithoutCap() {
        val tracker = PersonMotionTracker()
        val audioMemory = com.example.ai.ScopedAudioConfirmationMemory(maxIdleMs = 120_000L)
        // 20 distinct women in a crowded frame — NO 3-face or 16-track cap may drop any of them
        val groupRects = (0 until 20).map { idx ->
            val col = idx % 5
            val row = idx / 5
            val left = col * 0.19f + 0.01f
            val top = row * 0.24f + 0.01f
            RectF(left, top, left + 0.15f, top + 0.19f)
        }
        val firstUpdate = tracker.updateWithPersistence(
            detectedNormalizedBounds = groupRects,
            nowElapsedMs = 1_000L,
            nowElapsedNanos = 1_000_000_000L
        )
        assertEquals(20, firstUpdate.tracks.size)
        assertTrue(firstUpdate.tracks.all { it.isEligibleMatch })

        // Scoped audio memory independently holds all 20 matched women without evicting earlier targets
        firstUpdate.tracks.forEachIndexed { idx, track ->
            val r = groupRects[idx]
            audioMemory.bindMatch(
                trackId = track.trackId,
                gender = DetectedGender.FEMALE,
                normLeft = r.left,
                normTop = r.top,
                normRight = r.right,
                normBottom = r.bottom,
                nowMs = 1_000L
            )
        }
        firstUpdate.tracks.forEachIndexed { idx, track ->
            val r = groupRects[idx]
            assertTrue(
                "Target ${track.trackId} at index $idx must stay confirmed in group audio memory",
                audioMemory.isConfirmedForTarget(
                    trackId = track.trackId,
                    normLeft = r.left,
                    normTop = r.top,
                    normRight = r.right,
                    normBottom = r.bottom,
                    expectedGender = DetectedGender.FEMALE,
                    nowMs = 65_000L
                )
            )
        }

        // Minute-long presence: 19 women stay, 1 exits (> PERSISTENCE_MS = 1800ms) -> 19 remain locked
        val remainingRects = groupRects.drop(1)
        val afterExit = tracker.updateWithPersistence(
            detectedNormalizedBounds = remainingRects,
            nowElapsedMs = 65_000L,
            nowElapsedNanos = 65_000_000_000L
        )
        assertEquals(19, afterExit.tracks.size)
    }

    @Test
    fun unifiedAuditEngineFemaleFirstBeforeChildRejectAndUnlimitedGroupLocks() {
        val engine = com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine(
            gracePeriodMs = 2600L,
            motionAlpha = 0.88f,
            lookaheadSec = 0.032f
        )
        // 1. Smooth-skinned adult woman (0.68f, childScore=0.94f) -> ACCEPTED (Female-First)
        val womanSignal = com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal(
            trackId = "w1",
            bounds = RectF(0.10f, 0.15f, 0.28f, 0.45f),
            faceScore = 0.95f,
            femaleVisualScore = 0.68f,
            maleVisualScore = 0.20f,
            beardMustacheScore = 0.02f,
            childScore = 0.94f,
            timestampMs = 1_000L
        )
        // 2. Ambiguous boy (0.42f, childScore=0.94f) -> STRICTLY REJECTED
        val boySignal = com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal(
            trackId = "b1",
            bounds = RectF(0.35f, 0.20f, 0.48f, 0.40f),
            faceScore = 0.90f,
            femaleVisualScore = 0.42f,
            maleVisualScore = 0.45f,
            childScore = 0.94f,
            timestampMs = 1_000L
        )
        // 3. Moving bearded man with male voice -> STRICTLY REJECTED and returned in vetoedTrackIds
        val manSignal = com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal(
            trackId = "m1",
            bounds = RectF(0.60f, 0.12f, 0.80f, 0.46f),
            faceScore = 0.96f,
            femaleVisualScore = 0.28f,
            maleVisualScore = 0.78f,
            beardMustacheScore = 0.42f,
            childScore = 0.05f,
            voiceMaleScore = 0.66f,
            timestampMs = 1_000L
        )

        val initialAudit = engine.evaluate(
            candidates = listOf(womanSignal, boySignal, manSignal),
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 1_000L
        )
        assertEquals(listOf("w1"), initialAudit.activeTargets.map { it.trackId })
        assertTrue("m1" in initialAudit.vetoedTrackIds)

        // 4. Active SessionLock on w1 survives >60s with strong visual female even with male voiceover & childScore flicker
        val heldAfterMinute = engine.evaluate(
            candidates = listOf(
                womanSignal.copy(
                    bounds = RectF(0.20f, 0.15f, 0.38f, 0.45f),
                    femaleVisualScore = 0.78f,
                    maleVisualScore = 0.15f,
                    childScore = 0.98f,
                    voiceMaleScore = 0.95f,
                    timestampMs = 65_000L
                )
            ),
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 65_000L
        )
        assertEquals(listOf("w1"), heldAfterMinute.activeTargets.map { it.trackId })
        assertTrue(heldAfterMinute.vetoedTrackIds.isEmpty())
        assertTrue(engine.hasActiveLock("w1"))

        // 4b. Immediate veto: if a locked track reveals beard/mustache (>=0.40) & male voice, it is EVICTED and in vetoedTrackIds immediately!
        val afterBeardVeto = engine.evaluate(
            candidates = listOf(
                womanSignal.copy(
                    femaleVisualScore = 0.30f,
                    maleVisualScore = 0.75f,
                    beardMustacheScore = 0.41f,
                    voiceMaleScore = 0.88f,
                    timestampMs = 65_050L
                )
            ),
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 65_050L
        )
        assertTrue(afterBeardVeto.activeTargets.isEmpty())
        assertTrue("w1" in afterBeardVeto.vetoedTrackIds)
        assertFalse(engine.hasActiveLock("w1"))

        // 4c. Millisecond predictAt advances target along positive velocity
        engine.evaluate(
            candidates = listOf(womanSignal.copy(bounds = RectF(0.10f, 0.10f, 0.25f, 0.30f), timestampMs = 1_000L)),
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 1_000L
        )
        engine.evaluate(
            candidates = listOf(womanSignal.copy(bounds = RectF(0.14f, 0.10f, 0.29f, 0.30f), timestampMs = 1_050L)),
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 1_050L
        )
        val atNow = engine.predictAt(1_050L).first().bounds.left
        val predictedAhead = engine.predictAt(1_090L).first().bounds.left
        assertTrue("Expected predictAt to advance rightward ($predictedAhead > $atNow)", predictedAhead > atNow)

        // 5. Unlimited multi-face group scene: 12 women locked simultaneously with no cap
        engine.clear()
        val group = (0 until 12).map { idx ->
            com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal(
                trackId = "gw_$idx",
                bounds = RectF((idx % 4) * 0.22f, (idx / 4) * 0.30f, (idx % 4) * 0.22f + 0.18f, (idx / 4) * 0.30f + 0.24f),
                faceScore = 0.92f,
                femaleVisualScore = 0.72f,
                maleVisualScore = 0.18f,
                beardMustacheScore = 0.02f,
                childScore = 0.90f,
                timestampMs = 2_000L
            )
        }
        val groupLocks = engine.evaluate(
            candidates = group,
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 2_000L
        )
        assertEquals(12, groupLocks.activeTargets.size)
        assertTrue(groupLocks.vetoedTrackIds.isEmpty())

        // 6. Grace period: missing target drops only after gracePeriodMs (2600ms) and appears in vetoedTrackIds
        val stillHeld = engine.evaluate(
            candidates = group.drop(1).map { it.copy(timestampMs = 4_000L) },
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 4_000L
        )
        assertEquals(12, stillHeld.activeTargets.size)
        val afterGrace = engine.evaluate(
            candidates = group.drop(1).map { it.copy(timestampMs = 4_700L) },
            selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
            nowMs = 4_700L
        )
        assertEquals(11, afterGrace.activeTargets.size)
        assertTrue("gw_0" in afterGrace.vetoedTrackIds)
        assertFalse(engine.hasActiveLock("gw_0"))
    }
}




