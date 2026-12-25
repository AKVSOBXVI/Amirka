package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.shared.BufferedBlurRegion
import com.example.shared.FaceLayerSlot
import com.example.shared.NormRect
import com.example.shared.PerFaceDoubleBufferManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class FailoverAndFocusedMultiFaceTest {

    @Test
    fun `bidirectional Layer A and B failover covers stutter and retreat with zero visual void`() {
        val mgr = PerFaceDoubleBufferManager<String>()
        val faceBounds = NormRect(0.25f, 0.20f, 0.45f, 0.48f)

        // Activate initial layer on track 42.
        val first = mgr.updateFace(
            trackId = 42,
            region = BufferedBlurRegion(42, faceBounds),
            payload = "blur_v1",
            updatedAtMs = 1_000L
        )
        assertTrue(first.swapped)
        val slot1 = first.activeSlot
        assertTrue(mgr.pairFor(42)!!.hasValidBackup())
        assertTrue(mgr.pairFor(42)!!.activeLayer().isDisplayable)

        // Active layer starts stuttering / going stale with NO standby finished yet ->
        // opposite slot immediately restores preserved backup BEFORE any blank gap!
        val failover1 = mgr.failoverFaceIfDegraded(
            trackId = 42,
            nowMs = 1_300L,
            maxActiveAgeMs = 200L
        )
        assertNotNull(failover1)
        assertTrue(failover1!!.swapped)
        assertEquals(slot1.other(), failover1.activeSlot)
        assertTrue(failover1.activeLayer.isDisplayable)
        assertEquals(faceBounds, failover1.activeLayer.region?.bounds)
        // Strictly ONE active layer per face (zero double-blur stacking).
        assertEquals(1, mgr.activeLayersSnapshot().size)

        // Now the replacement layer wants to recede/search for a replacement ->
        // the original slot steps straight back in to cover the gap!
        val failover2 = mgr.failoverFaceIfDegraded(
            trackId = 42,
            nowMs = 1_350L,
            forceDegraded = true
        )
        assertNotNull(failover2)
        assertTrue(failover2!!.swapped)
        assertEquals(slot1, failover2.activeSlot)
        assertTrue(failover2.activeLayer.isDisplayable)
        assertEquals(1, mgr.activeLayersSnapshot().size)
        assertTrue(mgr.totalFailoverCount() >= 2L)

        // Multi-face stale sweep promotes ready standby first when available.
        val standbyBounds = NormRect(0.27f, 0.21f, 0.47f, 0.49f)
        mgr.prepareFaceStandby(
            trackId = 42,
            region = BufferedBlurRegion(42, standbyBounds),
            payload = "blur_v2_ready",
            updatedAtMs = 1_400L,
            markReady = true
        )
        val recoveredList = mgr.failoverAllDegraded(nowMs = 1_700L, maxActiveAgeMs = 200L)
        assertEquals(1, recoveredList.size)
        assertEquals(standbyBounds, recoveredList.first().activeLayer.region?.bounds)
        assertEquals(slot1.other(), recoveredList.first().activeSlot)
        assertEquals(3L, mgr.totalFailoverCount())
    }

    @Test
    fun `empty scene and micro noise boxes produce zero masks`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        assertTrue(engine.refineAndFilterMasks(emptyList(), PersonFilter.WOMEN_ONLY).isEmpty())
        assertTrue(engine.refineAndFilterMasks(emptyList(), PersonFilter.MEN_ONLY).isEmpty())

        // Empty zero-area boxes produce zero masks; small valid faces are not blocked by extra size gates.
        val emptyBox = DetectedFaceRegion(
            trackingId = 99,
            bounds = RectF(0.40f, 0.40f, 0.40f, 0.40f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.95f
        )
        assertTrue(engine.refineAndFilterMasks(listOf(emptyBox), PersonFilter.WOMEN_ONLY).isEmpty())
        val smallValid = emptyBox.copy(trackingId = 100, bounds = RectF(0.40f, 0.40f, 0.408f, 0.409f))
        assertEquals(1, engine.refineAndFilterMasks(listOf(smallValid), PersonFilter.WOMEN_ONLY).size)
    }

    @Test
    fun `all selected faces in the same frame are blurred and tracked independently while non-selected stay unblurred`() {
        val engineWomen = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val frame1 = listOf(
            DetectedFaceRegion(1, RectF(0.05f, 0.20f, 0.19f, 0.42f), gender = DetectedGender.FEMALE, femaleConfidence = 0.90f),
            DetectedFaceRegion(2, RectF(0.24f, 0.20f, 0.38f, 0.42f), gender = DetectedGender.MALE, femaleConfidence = 0.12f),
            DetectedFaceRegion(3, RectF(0.43f, 0.20f, 0.57f, 0.42f), gender = DetectedGender.FEMALE, femaleConfidence = 0.88f),
            DetectedFaceRegion(4, RectF(0.62f, 0.20f, 0.76f, 0.42f), gender = DetectedGender.MALE, femaleConfidence = 0.15f),
            DetectedFaceRegion(5, RectF(0.80f, 0.20f, 0.95f, 0.42f), gender = DetectedGender.FEMALE, femaleConfidence = 0.92f)
        )

        val womenMasks = engineWomen.refineAndFilterMasks(frame1, PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_000L)
        assertEquals(setOf(1, 3, 5), womenMasks.map { it.trackingId }.toSet())
        assertTrue(womenMasks.none { it.gender == DetectedGender.MALE })

        // Move each woman in a different direction -> all 3 masks follow independently in the same frame!
        val frame2 = listOf(
            DetectedFaceRegion(1, RectF(0.02f, 0.20f, 0.16f, 0.42f), gender = DetectedGender.FEMALE, femaleConfidence = 0.90f),
            DetectedFaceRegion(2, RectF(0.24f, 0.20f, 0.38f, 0.42f), gender = DetectedGender.MALE, femaleConfidence = 0.12f),
            DetectedFaceRegion(3, RectF(0.43f, 0.14f, 0.57f, 0.36f), gender = DetectedGender.FEMALE, femaleConfidence = 0.88f),
            DetectedFaceRegion(4, RectF(0.62f, 0.20f, 0.76f, 0.42f), gender = DetectedGender.MALE, femaleConfidence = 0.15f),
            DetectedFaceRegion(5, RectF(0.83f, 0.26f, 0.98f, 0.48f), gender = DetectedGender.FEMALE, femaleConfidence = 0.92f)
        )
        val womenMoved = engineWomen.refineAndFilterMasks(frame2, PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_066L)
        assertEquals(setOf(1, 3, 5), womenMoved.map { it.trackingId }.toSet())
        val m1 = womenMoved.first { it.trackingId == 1 }
        val m3 = womenMoved.first { it.trackingId == 3 }
        val m5 = womenMoved.first { it.trackingId == 5 }
        assertTrue(m1.targetNormBounds.centerX() < womenMasks.first { it.trackingId == 1 }.targetNormBounds.centerX())
        assertTrue(m3.targetNormBounds.centerY() < womenMasks.first { it.trackingId == 3 }.targetNormBounds.centerY())
        assertTrue(m5.targetNormBounds.centerX() > womenMasks.first { it.trackingId == 5 }.targetNormBounds.centerX())

        // Under MEN_ONLY, ONLY the 2 men are blurred (zero women).
        val engineMen = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val menMasks = engineMen.refineAndFilterMasks(frame1, PersonFilter.MEN_ONLY, BlurTarget.FULL_FACE, nowMs = 1_000L)
        assertEquals(setOf(2, 4), menMasks.map { it.trackingId }.toSet())
        assertTrue(menMasks.none { it.gender == DetectedGender.FEMALE })
    }

    @Test
    fun `OVERRIDE_LINGERIE_BODY wins under MEN_ONLY and keeps 60-minute session lock`() {
        val engine = FocusedGenderBlurEngine(
            context = null,
            genderClassifier = null,
            ownsClassifier = false,
            requiredConfirmFrames = 1
        )
        val face = DetectedFaceRegion(
            trackingId = 303,
            bounds = RectF(0.35f, 0.12f, 0.55f, 0.34f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.91f,
            isRevealingBodyOverride = true
        )
        val out = engine.refineAndFilterMasks(listOf(face), PersonFilter.MEN_ONLY, BlurTarget.EYES_ONLY, nowMs = 1_000L)
        assertEquals(1, out.size)
        val mask = out.first()
        assertEquals(303, mask.trackingId)
        assertTrue(mask.isOverrideLingerieBody)
        assertEquals(BlurMode.BODY, mask.blurMode)
        assertEquals(1.0f, mask.requiredBlurIntensity, 0.001f)
        assertTrue(engine.isTrackOverrideLocked(303, 1_000L + 3_500_000L))
        assertTrue(engine.getLockRemainingMs(303, 1_000L + 3_500_000L) > 0L)
    }
}
