package com.example

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import androidx.test.core.app.ApplicationProvider
import com.example.ai.BlurRenderer
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.PersonDetectorEngine
import com.example.ai.PersonMotionTracker
import com.example.ai.SceneChangeType
import com.example.data.ProtectedAppsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.PersonFilter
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
        val tracker = PersonMotionTracker(maxMissedFrames = 2)

        val frame1 = tracker.update(listOf(RectF(0.20f, 0.20f, 0.40f, 0.70f)))
        assertEquals(1, frame1.size)
        val initialId = frame1.first().trackId

        // Person moves right by +0.10
        val frame2 = tracker.update(listOf(RectF(0.30f, 0.20f, 0.50f, 0.70f)))
        assertEquals(1, frame2.size)
        assertEquals(initialId, frame2.first().trackId)
        assertTrue(frame2.first().velocityX > 0f)
        assertTrue(frame2.first().predictedBounds().right > 0.50f)

        // Brief occlusion/miss for 1 frame should still maintain predicted track
        val frame3 = tracker.update(emptyList())
        assertEquals(1, frame3.size)
        assertEquals(initialId, frame3.first().trackId)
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

        // Eye centers must be blurred/covered
        assertNotEquals(Color.rgb(220, 180, 150), output.getPixel(64, 64))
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
    fun protectedAppsRepositoryListsAllTargetPlatformsHonestly() = runTest {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val repo = ProtectedAppsRepository(context)
        val apps = repo.loadApps(AppSettings.DEFAULT_PROTECTED_IDS)

        val ids = apps.map { it.id }.toSet()
        assertTrue(ids.containsAll(listOf("tiktok", "instagram", "youtube", "telegram", "facebook", "snapchat", "whatsapp", "x")))
        // In test sandbox none of these third-party apps are installed, so isInstalled must honestly be false
        assertFalse(apps.first { it.id == "tiktok" }.isInstalled)
    }
}
