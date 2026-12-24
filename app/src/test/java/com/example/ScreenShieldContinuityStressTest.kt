package com.example

import android.graphics.RectF
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.TemporalGenderStabilizer
import com.example.shared.AdaptiveResolutionController
import com.example.shared.DevicePerformanceTier
import com.example.shared.NormRect
import com.example.shared.SharedMotionTracker
import com.example.shared.ShieldPipelineTelemetry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ScreenShieldContinuityStressTest {

    @Test
    fun fastMotionAndDirectionReversalKeepStableTrackIdAndZeroInterruptions() {
        val tracker = SharedMotionTracker(
            maxMissedFrames = 3600,
            holdGracePeriodMs = 1800L
        )
        val telemetry = ShieldPipelineTelemetry()
        var nowMs = 1_000L
        var x = 0.08f
        var dir = 1f
        var firstId = -1
        var blurDrops = 0

        repeat(90) { frame ->
            if (frame == 45) dir = -1f
            x = (x + dir * 0.018f).coerceIn(0.05f, 0.78f)
            val rect = NormRect(x, 0.24f, (x + 0.16f).coerceAtMost(0.98f), 0.50f)
            val startNs = System.nanoTime()
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(rect),
                nowElapsedMs = nowMs,
                antiFlickerGraceMs = 1800L,
                occlusionGraceMs = 1800L
            )
            val latencyMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
            telemetry.onFrameCaptured()
            telemetry.onFrameProcessed(
                latencyMs = latencyMs,
                nowMs = nowMs,
                hasActiveBlur = res.tracks.isNotEmpty(),
                mlMaxSidePx = 320
            )
            if (res.tracks.isEmpty()) {
                blurDrops++
            } else {
                val t = res.tracks.single()
                if (firstId < 0) firstId = t.trackId
                assertEquals("Track ID must stay constant during fast motion/reversal at frame=$frame", firstId, t.trackId)
                assertTrue("Mask center must follow target at frame=$frame", abs(t.bounds.centerX - rect.centerX) < 0.08f)
            }
            nowMs += 16L
        }

        val metrics = telemetry.snapshot()
        assertEquals(0, blurDrops)
        assertEquals(0L, metrics.blurInterruptions)
        assertTrue(metrics.processedFrames == 90L)
        assertTrue(metrics.effectiveFps > 30f)
    }

    @Test
    fun headTurnAndSingleFrameFaceDropsPreserveGenderAndBlurContinuity() {
        val stabilizer = TemporalGenderStabilizer(historySize = 5)
        val tracker = SharedMotionTracker(
            maxMissedFrames = 3600,
            holdGracePeriodMs = 1800L
        )

        val yawAngles = listOf(0f, 12f, 28f, 45f, 55f, 38f, 18f, 0f, -20f, -45f, -55f, -15f, 0f)
        var lockedId = -1
        var nowMs = 2_000L
        var dropFrames = 0

        for ((idx, yaw) in yawAngles.withIndex()) {
            // Simulate noisy borderline flip when head is turned sharply sideways.
            val rawGender = if (abs(yaw) >= 45f) DetectedGender.UNKNOWN else DetectedGender.FEMALE
            val rawConf = if (abs(yaw) >= 45f) 0.50f else 0.86f
            val stabilized = stabilizer.stabilize(
                DetectedFaceRegion(
                    trackingId = 77,
                    bounds = RectF(0.32f, 0.22f, 0.50f, 0.48f),
                    gender = rawGender,
                    femaleConfidence = rawConf,
                    headEulerAngleY = yaw
                ),
                indexFallback = 0
            )
            assertEquals("Stabilizer must hold FEMALE across head turn yaw=$yaw", DetectedGender.FEMALE, stabilized.gender)

            // Every 4th frame simulates a single missed face detection while turned.
            val dets = if (idx % 4 == 2) emptyList() else listOf(NormRect(0.32f, 0.22f, 0.50f, 0.48f))
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = dets,
                nowElapsedMs = nowMs,
                antiFlickerGraceMs = 1800L,
                occlusionGraceMs = 1800L
            )
            if (res.tracks.isEmpty()) {
                dropFrames++
            } else {
                val track = res.tracks.single()
                if (lockedId < 0) lockedId = track.trackId
                assertEquals(lockedId, track.trackId)
            }
            nowMs += 33L
        }

        assertEquals(0, dropFrames)
    }

    @Test
    fun approachingAndRecedingSubjectMaintainsIdAndClampedBounds() {
        val tracker = SharedMotionTracker(
            maxMissedFrames = 3600,
            holdGracePeriodMs = 1800L
        )
        val widths = listOf(0.10f, 0.14f, 0.19f, 0.26f, 0.34f, 0.42f, 0.35f, 0.27f, 0.19f, 0.13f, 0.10f)
        var lockedId = -1
        var nowMs = 3_000L

        for (w in widths) {
            val h = (w * 1.35f).coerceAtMost(0.86f)
            val cx = 0.50f
            val cy = 0.45f
            val rect = NormRect(
                left = (cx - w * 0.5f).coerceIn(0f, 1f),
                top = (cy - h * 0.5f).coerceIn(0f, 1f),
                right = (cx + w * 0.5f).coerceIn(0f, 1f),
                bottom = (cy + h * 0.5f).coerceIn(0f, 1f)
            )
            val res = tracker.updateWithPersistence(
                detectedNormalizedBounds = listOf(rect),
                nowElapsedMs = nowMs,
                antiFlickerGraceMs = 1800L,
                occlusionGraceMs = 1800L
            )
            val t = res.tracks.single()
            if (lockedId < 0) lockedId = t.trackId
            assertEquals("Track ID must hold while approaching/receding w=$w", lockedId, t.trackId)
            assertTrue(t.bounds.left in 0f..1f)
            assertTrue(t.bounds.top in 0f..1f)
            assertTrue(t.bounds.right in 0f..1f)
            assertTrue(t.bounds.bottom in 0f..1f)
            nowMs += 40L
        }
    }

    @Test
    fun occlusionBehindObjectHoldsThenReacquiresOriginalTrackId() {
        val tracker = SharedMotionTracker(
            maxMissedFrames = 3600,
            holdGracePeriodMs = 1800L
        )
        val start = NormRect(0.36f, 0.20f, 0.54f, 0.46f)
        val initial = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(start),
            nowElapsedMs = 1_000L,
            antiFlickerGraceMs = 600L,
            occlusionGraceMs = 900L
        )
        val originalId = initial.tracks.single().trackId

        // Brief occlusion (400ms): held continuously without dropping.
        val occluded = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1_400L,
            foregroundOcclusionConfirmed = true,
            antiFlickerGraceMs = 600L,
            occlusionGraceMs = 900L
        )
        assertEquals(1, occluded.tracks.size)
        assertTrue(occluded.heldByOcclusion)
        assertEquals(originalId, occluded.tracks.single().trackId)

        // Longer occlusion (> 900ms): expires temporarily, enters recentlyExpiredTracks.
        val expired = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 2_200L,
            foregroundOcclusionConfirmed = false,
            antiFlickerGraceMs = 600L,
            occlusionGraceMs = 900L
        )
        assertTrue(expired.tracks.isEmpty())

        // Reappears within 5s re-acquisition window -> reclaims original Track ID.
        val reappeared = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.39f, 0.21f, 0.57f, 0.47f)),
            nowElapsedMs = 3_100L,
            antiFlickerGraceMs = 600L,
            occlusionGraceMs = 900L
        )
        assertEquals(1, reappeared.tracks.size)
        assertEquals(originalId, reappeared.tracks.single().trackId)
    }

    @Test
    fun adaptiveResolutionControllerScalesByDeviceTierAndMeasuredLatency() {
        assertEquals(DevicePerformanceTier.LOW, AdaptiveResolutionController.resolveDeviceTier(true, 256, 8))
        assertEquals(DevicePerformanceTier.LOW, AdaptiveResolutionController.resolveDeviceTier(false, 128, 8))
        assertEquals(DevicePerformanceTier.BALANCED, AdaptiveResolutionController.resolveDeviceTier(false, 256, 8))
        assertEquals(DevicePerformanceTier.HIGH, AdaptiveResolutionController.resolveDeviceTier(false, 512, 8))

        val highCtrl = AdaptiveResolutionController(DevicePerformanceTier.HIGH, batterySaverActive = false)
        val initialPlan = highCtrl.currentPlan()
        assertEquals(352, initialPlan.mlInputMaxSidePx)
        assertEquals(960, initialPlan.captureMaxSidePx)

        // Sustained high latency steps resolution DOWN to prevent stutter.
        var t = 1_000L
        var plan = initialPlan
        repeat(8) {
            plan = highCtrl.recordInferenceLatency(latencyMs = 90L, nowMs = t)
            t += 700L
        }
        assertTrue("Expected downscale under load, got ${plan.mlInputMaxSidePx}", plan.mlInputMaxSidePx < initialPlan.mlInputMaxSidePx)
        assertTrue(plan.mlInputMaxSidePx >= 240)

        // Sustained fast GPU/NPU latency steps resolution back UP for sharper boundaries.
        val lowPoint = plan.mlInputMaxSidePx
        repeat(16) {
            plan = highCtrl.recordInferenceLatency(latencyMs = 12L, nowMs = t)
            t += 700L
        }
        assertTrue("Expected upscale when fast, got ${plan.mlInputMaxSidePx} from $lowPoint", plan.mlInputMaxSidePx > lowPoint)
        assertTrue(plan.mlInputMaxSidePx <= 384)

        val batterySaver = AdaptiveResolutionController(DevicePerformanceTier.HIGH, batterySaverActive = true).currentPlan()
        assertTrue(batterySaver.mlInputMaxSidePx <= 288)
        assertTrue(batterySaver.captureMaxSidePx <= 720)
    }

    @Test
    fun telemetryMeasuresFpsLatencyStaleDropsAndInterruptions() {
        val telemetry = ShieldPipelineTelemetry()
        var nowMs = 0L
        repeat(120) { i ->
            telemetry.onFrameCaptured()
            if (i % 5 == 0) telemetry.onStaleFrameDropped()
            val simulatedLatency = when {
                i % 20 == 0 -> 48L
                i % 3 == 0 -> 18L
                else -> 12L
            }
            val active = !(i in 60..61) // simulate 1 brief unintentional interruption
            telemetry.onFrameProcessed(
                latencyMs = simulatedLatency,
                nowMs = nowMs,
                hasActiveBlur = active,
                mlMaxSidePx = 320
            )
            nowMs += 16L
        }
        val m = telemetry.snapshot()
        assertEquals(120L, m.capturedFrames)
        assertEquals(120L, m.processedFrames)
        assertEquals(24L, m.droppedStaleFrames)
        assertEquals(1L, m.blurInterruptions)
        assertTrue(m.emaLatencyMs > 10f && m.emaLatencyMs < 40f)
        assertTrue(m.p95LatencyMs >= 18f)
        assertEquals(48L, m.peakLatencyMs)
        assertTrue(m.effectiveFps in 50f..70f)
        println(
            "SHIELD_STRESS_BENCHMARK fps=${"%.1f".format(m.effectiveFps)} " +
                "emaMs=${"%.1f".format(m.emaLatencyMs)} p95Ms=${"%.1f".format(m.p95LatencyMs)} " +
                "peakMs=${m.peakLatencyMs} staleDropped=${m.droppedStaleFrames} " +
                "interruptions=${m.blurInterruptions}"
        )
    }
}
