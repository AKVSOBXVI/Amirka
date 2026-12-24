package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFeatureInput
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.DetectedSex
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
import com.example.shared.BufferedBlurRegion
import com.example.shared.DoubleBufferedBlurOverlay
import com.example.shared.NormRect
import com.example.shared.SharedMotionTracker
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
class DoubleBufferAndDistantWomenTest {

    @Test
    fun closeUpWomanIsImmediatelyDetectedAndBlurred() {
        val decision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "close_w",
                faceBox = RectF(0.26f, 0.14f, 0.72f, 0.62f),
                bodyBox = RectF(0.10f, 0.14f, 0.90f, 0.98f),
                beardMustacheScore = 0.02f,
                maleVisualScore = 0.14f,
                femaleVisualScore = 0.86f,
                skinSmoothnessScore = 0.74f
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.FEMALE, decision.sex)
        assertTrue(decision.forceBlur)
    }

    @Test
    fun distantSmallWomanReceivesSafeBlurFallbackUnderWomenOnlyAndWomenAndMen() {
        val distantWoman = DetectedFaceRegion(
            trackingId = 12,
            bounds = RectF(0.45f, 0.22f, 0.52f, 0.30f),
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.50f,
            beardMustacheScore = 0.04f
        )
        val filteredAll = StrictPersonFilterEngine.filterRegions(
            regions = listOf(distantWoman),
            personFilter = PersonFilter.WOMEN_AND_MEN,
            blurUnknownFallback = true
        )
        assertEquals(1, filteredAll.acceptedRegions.size)

        val filteredWomenFallback = StrictPersonFilterEngine.filterRegions(
            regions = listOf(distantWoman),
            personFilter = PersonFilter.WOMEN_ONLY,
            blurUnknownFallback = true
        )
        assertEquals(1, filteredWomenFallback.acceptedRegions.size)

        val distantDecision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "dist_w",
                faceBox = RectF(0.45f, 0.22f, 0.52f, 0.30f),
                bodyBox = RectF(0.42f, 0.22f, 0.55f, 0.60f),
                beardMustacheScore = 0.03f,
                maleVisualScore = 0.49f,
                femaleVisualScore = 0.51f,
                skinSmoothnessScore = 0.50f
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertTrue("Distant ambiguous woman must never be left unblurred", distantDecision.forceBlur)
        assertTrue(distantDecision.isInstantPreBlur)
    }

    @Test
    fun fastMovingWomanKeepsTrackIdAndZeroUnblurredFrames() {
        val tracker = SharedMotionTracker(maxMissedFrames = 3600, holdGracePeriodMs = 1800L)
        var x = 0.05f
        var nowMs = 1_000L
        var trackId = -1
        repeat(40) { frame ->
            x = (x + 0.02f).coerceAtMost(0.82f)
            val dets = if (frame == 15) emptyList() else listOf(NormRect(x, 0.26f, (x + 0.14f).coerceAtMost(0.98f), 0.48f))
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = dets,
                nowElapsedMs = nowMs,
                antiFlickerGraceMs = 1800L,
                occlusionGraceMs = 1800L
            )
            assertEquals("Zero unblurred frames allowed at frame=$frame", 1, res.tracks.size)
            val t = res.tracks.single()
            if (trackId < 0) trackId = t.trackId
            assertEquals(trackId, t.trackId)
            nowMs += 16L
        }
    }

    @Test
    fun womanChangingHeadAngleKeepsLockedGenderAndBlurContinuity() {
        val stabilizer = TemporalGenderStabilizer(historySize = 5)
        val yaws = listOf(0f, 18f, 35f, 52f, 40f, 12f, -28f, -50f, -15f, 0f)
        for (yaw in yaws) {
            val rawGender = if (kotlin.math.abs(yaw) >= 45f) DetectedGender.UNKNOWN else DetectedGender.FEMALE
            val conf = if (kotlin.math.abs(yaw) >= 45f) 0.49f else 0.87f
            val stabilized = stabilizer.stabilize(
                DetectedFaceRegion(
                    trackingId = 90,
                    bounds = RectF(0.35f, 0.20f, 0.52f, 0.44f),
                    gender = rawGender,
                    femaleConfidence = conf,
                    headEulerAngleY = yaw
                ),
                indexFallback = 0
            )
            assertEquals("Gender must stay FEMALE at yaw=$yaw", DetectedGender.FEMALE, stabilized.gender)
        }
    }

    @Test
    fun multipleWomenAtDifferentDistancesStayIndependentlyTrackedAndBlurred() {
        val engine = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val locks = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "w_close",
                    bounds = RectF(0.06f, 0.16f, 0.36f, 0.54f),
                    faceScore = 1f,
                    femaleVisualScore = 0.89f,
                    maleVisualScore = 0.11f,
                    timestampMs = 1_000L
                ),
                CandidateSignal(
                    trackId = "w_medium",
                    bounds = RectF(0.42f, 0.22f, 0.56f, 0.42f),
                    faceScore = 1f,
                    femaleVisualScore = 0.82f,
                    maleVisualScore = 0.18f,
                    timestampMs = 1_000L
                ),
                CandidateSignal(
                    trackId = "w_distant",
                    bounds = RectF(0.76f, 0.26f, 0.83f, 0.36f),
                    faceScore = 0.9f,
                    femaleVisualScore = 0.78f,
                    maleVisualScore = 0.22f,
                    timestampMs = 1_000L
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1_000L
        )
        assertEquals(setOf("w_close", "w_medium", "w_distant"), locks.map { it.trackId }.toSet())
    }

    @Test
    fun manAndWomanInSameSceneBlursWomanAndExcludesClearMan() {
        val clearWoman = DetectedFaceRegion(
            trackingId = 1,
            bounds = RectF(0.10f, 0.20f, 0.28f, 0.44f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.88f,
            beardMustacheScore = 0.02f
        )
        val distantAmbigWoman = DetectedFaceRegion(
            trackingId = 2,
            bounds = RectF(0.72f, 0.24f, 0.79f, 0.33f),
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.52f,
            beardMustacheScore = 0.03f
        )
        val clearMan = DetectedFaceRegion(
            trackingId = 3,
            bounds = RectF(0.40f, 0.20f, 0.58f, 0.44f),
            gender = DetectedGender.MALE,
            femaleConfidence = 0.12f,
            beardMustacheScore = 0.72f
        )

        val result = StrictPersonFilterEngine.filterRegions(
            regions = listOf(clearWoman, distantAmbigWoman, clearMan),
            personFilter = PersonFilter.WOMEN_ONLY,
            blurUnknownFallback = true
        )
        val keptIds = result.acceptedRegions.mapNotNull { it.trackingId }.toSet()
        assertEquals(setOf(1, 2), keptIds)
        assertFalse(keptIds.contains(3))
        assertEquals(1, result.rejectedBounds.size)
    }

    @Test
    fun doubleBufferingKeepsFrontVisibleDuringStagingAndGuaranteesZeroUnblurredSwapFrames() {
        val db = DoubleBufferedBlurOverlay<String>()
        val firstRegion = listOf(
            BufferedBlurRegion(
                trackId = 10,
                bounds = NormRect(0.20f, 0.20f, 0.40f, 0.45f)
            )
        )
        val initSwap = db.stageAndSwap(
            regions = firstRegion,
            payload = "blur_layer_0",
            isHorizontalBand = false,
            styleName = "GAUSSIAN",
            intensity = 0.8f,
            grayscale = false,
            showTrackingIndicator = false,
            updatedAtMs = 1_000L
        )
        assertTrue(initSwap.swapped)
        assertNull(initSwap.evictedPayload)
        assertEquals("blur_layer_0", db.currentFront().payload)

        // Stage an INCOMPLETE back buffer -> Front MUST stay untouched!
        db.stageBackBuffer(
            regions = listOf(
                BufferedBlurRegion(trackId = 10, bounds = NormRect(0.25f, 0.20f, 0.45f, 0.45f))
            ),
            payload = "blur_layer_in_progress",
            isHorizontalBand = false,
            styleName = "GAUSSIAN",
            intensity = 0.8f,
            grayscale = false,
            showTrackingIndicator = false,
            updatedAtMs = 1_016L,
            ready = false
        )
        val blockedSwap = db.commitSwap(allowClear = false)
        assertFalse(blockedSwap.swapped)
        assertTrue(blockedSwap.preservedFrontDuringUpdate)
        assertEquals("blur_layer_0", db.currentFront().payload)

        // Unconfirmed empty back buffer MUST NOT wipe active Front blur!
        val emptyBlocked = db.stageAndSwap(
            regions = emptyList(),
            payload = null,
            isHorizontalBand = false,
            styleName = "GAUSSIAN",
            intensity = 0.8f,
            grayscale = false,
            showTrackingIndicator = false,
            updatedAtMs = 1_032L,
            allowClear = false
        )
        assertFalse(emptyBlocked.swapped)
        assertTrue(db.currentFront().hasActiveBlur)
        assertEquals("blur_layer_0", db.currentFront().payload)

        // Rapid 60-swap sequence: zero unblurred frames, old payloads evicted strictly AFTER swap,
        // and no stale region accumulation at old positions.
        var unblurredFrames = 0
        var lastPayload = db.currentFront().payload
        for (i in 1..60) {
            val left = (0.10f + i * 0.01f).coerceAtMost(0.75f)
            val newPayload = "blur_layer_$i"
            val swap = db.stageAndSwap(
                regions = listOf(
                    BufferedBlurRegion(
                        trackId = 10,
                        bounds = NormRect(left, 0.20f, left + 0.18f, 0.45f)
                    )
                ),
                payload = newPayload,
                isHorizontalBand = false,
                styleName = "GAUSSIAN",
                intensity = 0.8f,
                grayscale = false,
                showTrackingIndicator = false,
                updatedAtMs = 1_050L + i * 16L
            )
            assertTrue(swap.swapped)
            assertEquals(lastPayload, swap.evictedPayload)
            assertEquals(newPayload, db.currentFront().payload)
            assertEquals("Stale regions must not accumulate", 1, db.currentFront().regions.size)
            assertEquals(10, db.currentFront().regions.single().trackId)
            if (!db.currentFront().hasActiveBlur || db.currentFront().payload == null) {
                unblurredFrames++
            }
            lastPayload = newPayload
        }
        assertEquals(0, unblurredFrames)

        // Explicit confirmed clear returns final active payload cleanly for recycling.
        val cleared = db.clearBoth()
        assertEquals(listOf("blur_layer_60"), cleared)
        assertFalse(db.currentFront().hasActiveBlur)
        assertNull(db.currentFront().payload)
        assertNotNull(db.swapCount())
    }
}
