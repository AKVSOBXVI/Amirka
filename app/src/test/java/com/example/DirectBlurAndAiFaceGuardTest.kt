package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.ActiveBlurLayer
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.ai.SingleLayerBlurCoordinator
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuard
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardAction
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardSnapshot
import com.aistudio.ghaddalbasar.khfpzm.guard.FaceGuardObservation
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.shared.AdaptiveResolutionController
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
class DirectBlurAndAiFaceGuardTest {

    @Test
    fun `selected face is blurred and non-selected face is never blurred`() {
        val engine = FocusedGenderBlurEngine()
        val woman = DetectedFaceRegion(
            trackingId = 1,
            bounds = RectF(0.10f, 0.20f, 0.30f, 0.50f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.92f,
            beardMustacheScore = 0.0f
        )
        val man = DetectedFaceRegion(
            trackingId = 2,
            bounds = RectF(0.55f, 0.20f, 0.78f, 0.52f),
            gender = DetectedGender.MALE,
            femaleConfidence = 0.08f,
            beardMustacheScore = 0.45f
        )

        val womenOnly = engine.refineAndFilterMasks(listOf(woman, man), PersonFilter.WOMEN_ONLY, nowMs = 1_000L)
        assertEquals(listOf(1), womenOnly.map { it.trackingId })

        val menOnly = engine.refineAndFilterMasks(listOf(woman, man), PersonFilter.MEN_ONLY, nowMs = 1_020L)
        assertEquals(listOf(2), menOnly.map { it.trackingId })

        val everyone = engine.refineAndFilterMasks(listOf(woman, man), PersonFilter.WOMEN_AND_MEN, nowMs = 1_040L)
        assertEquals(setOf(1, 2), everyone.map { it.trackingId }.toSet())
    }

    @Test
    fun `single layer tracks movement left right static freeze approaching and receding`() {
        val coordinator = SingleLayerBlurCoordinator(holdTimeoutMs = 220L)
        assertEquals(1, ActiveBlurLayer.entries.size)
        assertEquals(ActiveBlurLayer.LAYER_A, ActiveBlurLayer.entries.first())

        val start = RectF(0.40f, 0.30f, 0.56f, 0.54f)
        val f0 = coordinator.step("1", start, nowMs = 1_000L)!!
        assertEquals(ActiveBlurLayer.LAYER_A, f0.activeLayer)

        // Move right
        val right = RectF(0.52f, 0.30f, 0.68f, 0.54f)
        val fRight = coordinator.step("1", right, nowMs = 1_020L)!!
        assertTrue(fRight.velocityX > 0f)
        assertTrue(fRight.unifiedBounds.centerX() > f0.unifiedBounds.centerX())

        // Move left (immediate reversal snap)
        val left = RectF(0.32f, 0.30f, 0.48f, 0.54f)
        val fLeft = coordinator.step("1", left, nowMs = 1_040L)!!
        assertTrue(fLeft.velocityX < 0f)
        assertEquals(left.left, fLeft.unifiedBounds.left, 0.001f)

        // Stop (static dead-zone freeze)
        val microJitter = RectF(0.321f, 0.301f, 0.481f, 0.541f)
        val fFrozen = coordinator.step("1", microJitter, nowMs = 1_060L)!!
        assertTrue(fFrozen.isStaticFrozen)
        assertEquals(0f, fFrozen.velocityX, 0.0001f)
        assertEquals(0f, fFrozen.velocityY, 0.0001f)
        assertEquals(fLeft.unifiedBounds, fFrozen.unifiedBounds)

        // Approach (grows larger)
        val closer = RectF(0.24f, 0.18f, 0.56f, 0.66f)
        val fCloser = coordinator.step("1", closer, nowMs = 1_080L)!!
        assertTrue(fCloser.unifiedBounds.width() > fFrozen.unifiedBounds.width())
        assertTrue(fCloser.unifiedBounds.height() > fFrozen.unifiedBounds.height())

        // Move away (shrinks smaller)
        val farther = RectF(0.36f, 0.34f, 0.44f, 0.46f)
        val fFarther = coordinator.step("1", farther, nowMs = 1_100L)!!
        assertTrue(fFarther.unifiedBounds.width() < fCloser.unifiedBounds.width())
    }

    @Test
    fun `temporary disappearance holds blur without gap then resumes or cleans up stale mask`() {
        val coordinator = SingleLayerBlurCoordinator(holdTimeoutMs = 200L)
        val b0 = RectF(0.30f, 0.25f, 0.46f, 0.49f)
        coordinator.step("9", b0, nowMs = 2_000L)

        // Missing briefly -> kept continuously
        val held = coordinator.step("9", null, nowMs = 2_080L)
        assertNotNull(held)
        assertTrue(held!!.isPredictedHold)

        // Returns -> resumes immediately at new position
        val bReturn = RectF(0.34f, 0.26f, 0.50f, 0.50f)
        val resumed = coordinator.step("9", bReturn, nowMs = 2_120L)
        assertNotNull(resumed)
        assertFalse(resumed!!.isPredictedHold)

        // Gone past holdTimeoutMs -> cleaned up (no stale artifacts)
        assertNull(coordinator.step("9", null, nowMs = 2_350L))
    }

    @Test
    fun `multiple simultaneous faces and distant small face track independently on single layers`() {
        val engine = FocusedGenderBlurEngine()
        val faces = (0 until 6).map { i ->
            val left = 0.05f + i * 0.14f
            DetectedFaceRegion(
                trackingId = 100 + i,
                bounds = RectF(left, 0.20f, left + 0.10f, 0.36f),
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.90f,
                beardMustacheScore = 0.0f
            )
        } + DetectedFaceRegion(
            trackingId = 200,
            // Distant small face
            bounds = RectF(0.90f, 0.05f, 0.93f, 0.09f),
            gender = DetectedGender.FEMALE,
            femaleConfidence = 0.88f,
            beardMustacheScore = 0.0f
        )

        val masks = engine.refineAndFilterMasks(faces, PersonFilter.WOMEN_ONLY, nowMs = 3_000L)
        assertEquals(7, masks.size)
        assertEquals(faces.map { it.trackingId }.toSet(), masks.map { it.trackingId }.toSet())
    }

    @Test
    fun `sensitive content overrides both MEN_ONLY and WOMEN_ONLY filters with full BODY blur`() {
        val engine = FocusedGenderBlurEngine()
        val sensitiveTarget = DetectedFaceRegion(
            trackingId = 77,
            bounds = RectF(0.30f, 0.15f, 0.50f, 0.42f),
            gender = DetectedGender.UNKNOWN,
            femaleConfidence = 0.50f,
            isRevealingBodyOverride = true
        )

        val menResult = engine.refineAndFilterMasks(listOf(sensitiveTarget), PersonFilter.MEN_ONLY, nowMs = 4_000L)
        assertEquals(1, menResult.size)
        assertEquals(BlurMode.BODY, menResult.first().blurMode)
        assertEquals(1.0f, menResult.first().requiredBlurIntensity, 0.0001f)

        val womenResult = engine.refineAndFilterMasks(listOf(sensitiveTarget), PersonFilter.WOMEN_ONLY, nowMs = 4_020L)
        assertEquals(1, womenResult.size)
        assertEquals(BlurMode.BODY, womenResult.first().blurMode)
        assertEquals(1.0f, womenResult.first().requiredBlurIntensity, 0.0001f)
    }

    @Test
    fun `AiFaceGuard detects missing blur non-selected blur drift resize cross-jump temporary delay and verifies repair`() {
        val guard = AiFaceGuard(holdGraceMs = 200L)
        val woman = FaceGuardObservation(1, RectF(0.10f, 0.20f, 0.28f, 0.48f), DetectedGender.FEMALE, 0.92f)
        val man = FaceGuardObservation(2, RectF(0.60f, 0.20f, 0.78f, 0.48f), DetectedGender.MALE, 0.92f, beardMustacheScore = 0.4f)
        val sensitive = FaceGuardObservation(3, RectF(0.35f, 0.20f, 0.50f, 0.44f), DetectedGender.MALE, 0.90f, isRevealingOverride = true)

        // Frame 1: woman missing blur, man wrongly blurred, sensitive override missing blur
        val issues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_000L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = listOf(woman, man, sensitive),
                activeTrackIds = listOf(2),
                activeBounds = mapOf(2 to man.normBounds)
            )
        )
        assertTrue(issues.any { it.trackId == 1 && it.action == AiFaceGuardAction.REBLUR_SELECTED_FACE })
        assertTrue(issues.any { it.trackId == 2 && it.action == AiFaceGuardAction.REMOVE_NON_SELECTED_MASK })
        assertTrue(issues.any { it.trackId == 3 && it.action == AiFaceGuardAction.REBLUR_SELECTED_FACE })

        // Re-verify after repair -> clean!
        val repaired = guard.verifyAfterRepair(
            AiFaceGuardSnapshot(
                timestampMs = 5_010L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = listOf(woman, man, sensitive),
                activeTrackIds = listOf(1, 3),
                activeBounds = mapOf(1 to woman.normBounds, 3 to sensitive.normBounds)
            )
        )
        assertTrue(repaired.isClean)

        // Cross-face jump detection (woman's mask placed over man)
        val jumpIssues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_020L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = listOf(woman, man),
                activeTrackIds = listOf(1),
                activeBounds = mapOf(1 to man.normBounds)
            )
        )
        assertTrue(jumpIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.REASSIGN_TRACK_MASK })

        // Position drift and scale mismatch detection
        val driftIssues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_030L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = listOf(woman),
                activeTrackIds = listOf(1),
                activeBounds = mapOf(1 to RectF(0.20f, 0.20f, 0.38f, 0.48f))
            )
        )
        assertTrue(driftIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.UPDATE_MASK_POSITION })

        val scaleIssues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_040L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = listOf(woman),
                activeTrackIds = listOf(1),
                activeBounds = mapOf(1 to RectF(0.14f, 0.27f, 0.24f, 0.41f))
            )
        )
        assertTrue(scaleIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.RESIZE_MASK_TO_FACE })

        // Temporary disappearance -> HOLD + TRIGGER_REACQUISITION
        val holdIssues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_100L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = emptyList(),
                activeTrackIds = listOf(1),
                activeBounds = mapOf(1 to woman.normBounds)
            )
        )
        assertTrue(holdIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.HOLD_ACTIVE_LAYER })
        assertTrue(holdIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.TRIGGER_REACQUISITION })

        // After holdGraceMs expires -> stale mask removed
        val expireIssues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_350L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = emptyList(),
                activeTrackIds = listOf(1),
                activeBounds = mapOf(1 to woman.normBounds)
            )
        )
        assertTrue(expireIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.REMOVE_NON_SELECTED_MASK })

        // Static frame -> FREEZE_STATIC_MASK
        val freezeIssues = guard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = 5_400L,
                personFilter = PersonFilter.WOMEN_ONLY,
                observations = listOf(woman),
                activeTrackIds = listOf(1),
                activeBounds = mapOf(1 to woman.normBounds),
                isStaticFrame = true
            )
        )
        assertTrue(freezeIssues.any { it.trackId == 1 && it.action == AiFaceGuardAction.FREEZE_STATIC_MASK })
    }

    @Test
    fun `AdaptiveResolutionController scales down when slow and scales back up when fast`() {
        val ctrl = AdaptiveResolutionController(baseWidth = 960, minWidth = 360)
        assertTrue(ctrl.recommendWidth(lastInferenceMs = 95L) < 960)
        val reduced = ctrl.recommendWidth(lastInferenceMs = 110L)
        assertTrue(reduced >= 360)
        assertTrue(ctrl.recommendWidth(lastInferenceMs = 18L) > reduced)
    }
}
