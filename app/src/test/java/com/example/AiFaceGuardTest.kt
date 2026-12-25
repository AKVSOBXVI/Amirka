package com.example

import android.graphics.Bitmap
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpot
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpotter
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuard
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardAction
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardDefect
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardSnapshot
import com.aistudio.ghaddalbasar.khfpzm.guard.FaceGuardObservation
import com.aistudio.ghaddalbasar.khfpzm.guard.FaceGuardSelectionState
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.shared.BufferedBlurRegion
import com.example.shared.FaceLayerPhase
import com.example.shared.FaceLayerSlot
import com.example.shared.NormRect
import com.example.shared.PerFaceBufferHealthSnapshot
import com.example.shared.PerFaceDoubleBufferManager
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class AiFaceGuardTest {

    private fun emptySpotter() = object : IndependentFaceSpotter {
        override suspend fun spotFaces(frameBitmap: Bitmap): List<IndependentFaceSpot> = emptyList()
    }

    @Test
    fun `selected face is blurred and verified while non-selected face receives zero blur`() = runTest {
        val guard = AiFaceGuard(independentSpotter = emptySpotter(), ownsSpotter = false)
        try {
            val woman = NormRect(0.10f, 0.20f, 0.30f, 0.45f)
            val man = NormRect(0.65f, 0.20f, 0.85f, 0.45f)

            // Both uncovered -> ONLY woman (SELECTED) triggers REBLUR_SELECTED_FACE; man (NON_SELECTED) untouched.
            val res1 = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(
                        FaceGuardObservation(11, woman, DetectedGender.FEMALE, isSelectedByPipeline = true),
                        FaceGuardObservation(22, man, DetectedGender.MALE, isSelectedByPipeline = false)
                    ),
                    activeMasksByTrackId = emptyMap(),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertFalse(res1.isHealthy)
            assertEquals(1, res1.commands.count { it.action == AiFaceGuardAction.REBLUR_SELECTED_FACE })
            assertEquals(11, res1.commands.first { it.action == AiFaceGuardAction.REBLUR_SELECTED_FACE }.trackId)
            assertEquals(
                FaceGuardSelectionState.SELECTED,
                res1.guardedFaces.first { it.guardTrackId == 11 }.selectionState
            )
            assertEquals(
                FaceGuardSelectionState.NON_SELECTED,
                res1.guardedFaces.first { it.guardTrackId == 22 }.selectionState
            )

            // Apply blur ONLY to woman -> healthy AND previous issue verified fixed!
            val res2 = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_120L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(
                        FaceGuardObservation(11, woman, DetectedGender.FEMALE, isSelectedByPipeline = true),
                        FaceGuardObservation(22, man, DetectedGender.MALE, isSelectedByPipeline = false)
                    ),
                    activeMasksByTrackId = mapOf(11 to woman),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(res2.isHealthy)
            assertTrue(res2.verifiedFixedIssueKeys.contains("guard_unblurred_11"))
            assertEquals(1L, guard.telemetry().verifiedFixes)
        } finally {
            guard.close()
        }
    }

    @Test
    fun `stray blur on non-selected face is removed but overlapping selected mask is protected`() = runTest {
        val guard = AiFaceGuard(independentSpotter = emptySpotter(), ownsSpotter = false)
        try {
            val woman = NormRect(0.10f, 0.20f, 0.30f, 0.45f)
            val man = NormRect(0.65f, 0.20f, 0.85f, 0.45f)

            val strayResult = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(
                        FaceGuardObservation(1, woman, DetectedGender.FEMALE, isSelectedByPipeline = true),
                        FaceGuardObservation(2, man, DetectedGender.MALE, isSelectedByPipeline = false)
                    ),
                    activeMasksByTrackId = mapOf(1 to woman, 2 to man),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(strayResult.issues.any { it.defect == AiFaceGuardDefect.NON_SELECTED_FACE_BLURRED })
            val removeCmd = strayResult.commands.first { it.action == AiFaceGuardAction.REMOVE_NON_SELECTED_MASK }
            assertEquals(2, removeCmd.trackId)
            assertTrue(strayResult.commands.none { it.trackId == 1 && it.action == AiFaceGuardAction.REMOVE_NON_SELECTED_MASK })

            // Safety overlap check: when a single mask covers both close faces, NEVER remove it!
            val wideMask = NormRect(0.28f, 0.20f, 0.56f, 0.45f)
            val closeWoman = NormRect(0.30f, 0.22f, 0.44f, 0.43f)
            val closeMan = NormRect(0.42f, 0.22f, 0.54f, 0.43f)
            val overlapResult = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_200L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(
                        FaceGuardObservation(1, closeWoman, DetectedGender.FEMALE, isSelectedByPipeline = true),
                        FaceGuardObservation(2, closeMan, DetectedGender.MALE, isSelectedByPipeline = false)
                    ),
                    activeMasksByTrackId = mapOf(1 to wideMask),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(overlapResult.commands.none { it.action == AiFaceGuardAction.REMOVE_NON_SELECTED_MASK })
        } finally {
            guard.close()
        }
    }

    @Test
    fun `detects movement drift distance scale mismatch and static mask jitter`() = runTest {
        val guard = AiFaceGuard(independentSpotter = emptySpotter(), ownsSpotter = false)
        try {
            val baseFace = NormRect(0.30f, 0.25f, 0.46f, 0.45f)
            // Initial healthy baseline.
            val r0 = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(FaceGuardObservation(5, baseFace, DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(5 to baseFace),
                    bufferHealth = listOf(
                        PerFaceBufferHealthSnapshot(
                            trackId = 5,
                            activeSlot = FaceLayerSlot.LAYER_A,
                            activePhase = FaceLayerPhase.ACTIVE,
                            standbyPhase = FaceLayerPhase.EMPTY,
                            activeDisplayable = true,
                            standbyReady = false,
                            bothLayersActiveAnomaly = false,
                            activeBounds = baseFace,
                            standbyBounds = null,
                            activeUpdatedAtMs = 1_000L,
                            standbyUpdatedAtMs = 0L,
                            lastSeenMs = 1_000L,
                            swapCount = 1L,
                            missedUpdates = 0
                        )
                    ),
                    isStaticScene = true
                )
            )
            assertTrue(r0.isHealthy)

            // 1. Static jitter check -> emits FREEZE_STATIC_MASK.
            val jitteredMask = NormRect(0.33f, 0.25f, 0.49f, 0.45f)
            val rJitter = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_260L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(FaceGuardObservation(5, baseFace, DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(5 to jitteredMask),
                    bufferHealth = listOf(
                        PerFaceBufferHealthSnapshot(
                            trackId = 5,
                            activeSlot = FaceLayerSlot.LAYER_A,
                            activePhase = FaceLayerPhase.ACTIVE,
                            standbyPhase = FaceLayerPhase.EMPTY,
                            activeDisplayable = true,
                            standbyReady = false,
                            bothLayersActiveAnomaly = false,
                            activeBounds = jitteredMask,
                            standbyBounds = null,
                            activeUpdatedAtMs = 1_260L,
                            standbyUpdatedAtMs = 0L,
                            lastSeenMs = 1_260L,
                            swapCount = 2L,
                            missedUpdates = 0
                        )
                    ),
                    isStaticScene = true
                )
            )
            assertTrue(rJitter.issues.any { it.defect == AiFaceGuardDefect.STATIC_MASK_JITTER })
            assertTrue(rJitter.commands.any { it.action == AiFaceGuardAction.FREEZE_STATIC_MASK })

            // 2. Zoomed closer (much bigger face, same center) -> emits RESIZE_MASK_TO_FACE.
            val zoomedFace = NormRect(0.22f, 0.15f, 0.54f, 0.55f)
            val rZoom = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_400L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(FaceGuardObservation(5, zoomedFace, DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(5 to zoomedFace.let { NormRect(0.30f, 0.25f, 0.46f, 0.45f) }),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(rZoom.issues.any { it.defect == AiFaceGuardDefect.MASK_POSITION_DRIFT || it.defect == AiFaceGuardDefect.MASK_SCALE_MISMATCH })

            // Same center, much smaller face (moved farther away) with overly large mask -> explicit MASK_SCALE_MISMATCH!
            val farFace = NormRect(0.34f, 0.30f, 0.42f, 0.40f)
            val oldLargeMask = NormRect(0.26f, 0.20f, 0.50f, 0.50f)
            val rFar = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_600L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(FaceGuardObservation(5, farFace, DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(5 to oldLargeMask),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(rFar.issues.any { it.defect == AiFaceGuardDefect.MASK_SCALE_MISMATCH })
            assertTrue(rFar.commands.any { it.action == AiFaceGuardAction.RESIZE_MASK_TO_FACE })
        } finally {
            guard.close()
        }
    }

    @Test
    fun `holds selected face on temporary miss and restores exact guardTrackId upon return`() = runTest {
        val guard = AiFaceGuard(independentSpotter = emptySpotter(), ownsSpotter = false)
        try {
            val face = NormRect(0.20f, 0.20f, 0.38f, 0.44f)
            guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(FaceGuardObservation(77, face, DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(77 to face),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )

            // Temporary miss -> HELD with HOLD_ACTIVE_LAYER + TRIGGER_REACQUISITION!
            val missed = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_300L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = emptyList(),
                    activeMasksByTrackId = mapOf(77 to face),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(missed.commands.any { it.action == AiFaceGuardAction.HOLD_ACTIVE_LAYER })
            assertTrue(missed.commands.any { it.action == AiFaceGuardAction.TRIGGER_REACQUISITION })
            assertEquals(1, guard.telemetry().heldDuringMissCount)

            // Face returns with brand new raw ID 999 near same location -> restores guardTrackId 77!
            val returned = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_650L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(FaceGuardObservation(999, NormRect(0.22f, 0.21f, 0.40f, 0.45f), DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(77 to face),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertEquals(1, returned.guardedFaces.size)
            assertEquals(77, returned.guardedFaces.first().guardTrackId)
            assertEquals(FaceGuardSelectionState.SELECTED, returned.guardedFaces.first().selectionState)
            assertEquals(1L, guard.telemetry().reacquiredCount)
        } finally {
            guard.close()
        }
    }

    @Test
    fun `prevents cross-face track jump and keeps Layer A B safe during swaps`() = runTest {
        val guard = AiFaceGuard(independentSpotter = emptySpotter(), ownsSpotter = false)
        try {
            val leftFace = NormRect(0.10f, 0.20f, 0.26f, 0.42f)
            val rightFace = NormRect(0.68f, 0.20f, 0.84f, 0.42f)

            guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_AND_MEN,
                    blurUnknownFallback = true,
                    observations = listOf(
                        FaceGuardObservation(10, leftFace, DetectedGender.FEMALE, isSelectedByPipeline = true),
                        FaceGuardObservation(20, rightFace, DetectedGender.MALE, isSelectedByPipeline = true)
                    ),
                    activeMasksByTrackId = mapOf(10 to leftFace, 20 to rightFace),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )

            // Raw ID 10 suddenly jumps right onto face 20's position -> blocked!
            val jumped = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_080L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_AND_MEN,
                    blurUnknownFallback = true,
                    observations = listOf(
                        FaceGuardObservation(10, NormRect(0.69f, 0.20f, 0.85f, 0.42f), DetectedGender.FEMALE, isSelectedByPipeline = true)
                    ),
                    activeMasksByTrackId = mapOf(10 to leftFace, 20 to rightFace),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertTrue(jumped.issues.any { it.defect == AiFaceGuardDefect.CROSS_FACE_TRACK_JUMP })
            assertTrue(jumped.commands.any { it.action == AiFaceGuardAction.REASSIGN_TRACK_MASK })
            assertEquals(1L, guard.telemetry().crossFaceJumpsPrevented)

            // Double-buffer check: stalled READY standby -> FORCE_SAFE_AB_SWAP; PREPARING -> HOLD_ACTIVE_LAYER.
            val mgr = PerFaceDoubleBufferManager<String>()
            mgr.updateFace(10, BufferedBlurRegion(10, leftFace), "a", updatedAtMs = 1_000L)
            mgr.prepareFaceStandby(10, BufferedBlurRegion(10, leftFace), "b", updatedAtMs = 1_000L, markReady = true)
            val stalled = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_500L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_AND_MEN,
                    blurUnknownFallback = true,
                    observations = listOf(FaceGuardObservation(10, leftFace, DetectedGender.FEMALE, isSelectedByPipeline = true)),
                    activeMasksByTrackId = mapOf(10 to leftFace),
                    bufferHealth = mgr.auditSnapshot(),
                    isStaticScene = false
                )
            )
            assertTrue(stalled.issues.any { it.defect == AiFaceGuardDefect.LAYER_AB_SWAP_STALLED })
            assertTrue(stalled.commands.any { it.action == AiFaceGuardAction.FORCE_SAFE_AB_SWAP && it.requireStandbyReadyBeforeSwap })
        } finally {
            guard.close()
        }
    }

    @Test
    fun `empty scene stays unblurred override stays selected under MEN_ONLY and adaptive intervals tune battery`() = runTest {
        assertEquals(AiFaceGuard.STATIC_GUARD_INTERVAL_MS, AiFaceGuard.resolveAdaptiveIntervalMs(true, false))
        assertEquals(AiFaceGuard.MOVING_GUARD_INTERVAL_MS, AiFaceGuard.resolveAdaptiveIntervalMs(false, false))
        assertEquals(AiFaceGuard.REPAIR_VERIFY_INTERVAL_MS, AiFaceGuard.resolveAdaptiveIntervalMs(true, true))

        val guard = AiFaceGuard(independentSpotter = emptySpotter(), ownsSpotter = false)
        try {
            val empty = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.WOMEN_ONLY,
                    blurUnknownFallback = false,
                    observations = emptyList(),
                    activeMasksByTrackId = emptyMap(),
                    bufferHealth = emptyList(),
                    isStaticScene = true
                )
            )
            assertTrue(empty.isHealthy)
            assertTrue(empty.commands.isEmpty())

            // Supreme safety override stays SELECTED even when user selects MEN_ONLY.
            val body = NormRect(0.25f, 0.15f, 0.65f, 0.90f)
            val overrideRes = guard.auditSnapshot(
                AiFaceGuardSnapshot(
                    timestampMs = 1_200L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    personFilter = PersonFilter.MEN_ONLY,
                    blurUnknownFallback = false,
                    observations = listOf(
                        FaceGuardObservation(
                            rawTrackId = 44,
                            normBounds = body,
                            gender = DetectedGender.FEMALE,
                            isSelectedByPipeline = false,
                            isOverrideLingerieBody = true
                        )
                    ),
                    activeMasksByTrackId = emptyMap(),
                    bufferHealth = emptyList(),
                    isStaticScene = false
                )
            )
            assertEquals(
                FaceGuardSelectionState.SELECTED,
                overrideRes.guardedFaces.first { it.guardTrackId == 44 }.selectionState
            )
            assertTrue(overrideRes.commands.any { it.action == AiFaceGuardAction.REBLUR_SELECTED_FACE })
        } finally {
            guard.close()
        }
    }
}
