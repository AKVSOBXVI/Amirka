package com.example

import android.graphics.Bitmap
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFrameSnapshot
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditIssueType
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditRepairAction
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurQualityAuditAgent
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpot
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpotter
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
class BlurQualityAuditAgentTest {

    private class FakeSpotter(var faces: List<IndependentFaceSpot> = emptyList()) : IndependentFaceSpotter {
        override suspend fun spotFaces(frameBitmap: Bitmap): List<IndependentFaceSpot> = faces
    }

    private fun healthyBuffer(
        trackId: Int,
        bounds: NormRect,
        updatedAtMs: Long,
        activeSlot: FaceLayerSlot = FaceLayerSlot.LAYER_A,
        standbyPhase: FaceLayerPhase = FaceLayerPhase.EMPTY,
        standbyReady: Boolean = false,
        standbyUpdatedAtMs: Long = updatedAtMs,
        activeDisplayable: Boolean = true,
        bothActive: Boolean = false
    ) = PerFaceBufferHealthSnapshot(
        trackId = trackId,
        activeSlot = activeSlot,
        activePhase = if (activeDisplayable) FaceLayerPhase.ACTIVE else FaceLayerPhase.EMPTY,
        standbyPhase = standbyPhase,
        activeDisplayable = activeDisplayable,
        standbyReady = standbyReady,
        bothLayersActiveAnomaly = bothActive,
        activeBounds = bounds,
        standbyBounds = if (standbyPhase != FaceLayerPhase.EMPTY) bounds else null,
        activeUpdatedAtMs = updatedAtMs,
        standbyUpdatedAtMs = standbyUpdatedAtMs,
        lastSeenMs = updatedAtMs,
        swapCount = 1L,
        missedUpdates = 0
    )

    @Test
    fun `detects uncovered target face issues emergency reblur and verifies fix on next cycle`() = runTest {
        val spotter = FakeSpotter(
            faces = listOf(IndependentFaceSpot(spotId = 10, normBounds = NormRect(0.20f, 0.20f, 0.40f, 0.45f)))
        )
        val agent = BlurQualityAuditAgent(independentSpotter = spotter, ownsSpotter = false)
        val bmp = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        try {
            // Frame 1: face exposed (no mask at all) under ALL mode.
            val bad = agent.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = bmp,
                    ownsBitmap = false,
                    activeMasks = emptyList(),
                    activeTrackIds = emptyList(),
                    primaryDetectorFoundCount = 0,
                    bufferHealth = emptyList(),
                    isStaticScene = false,
                    strictFilterAllTargetsMode = true
                )
            )
            assertFalse(bad.isHealthy)
            assertTrue(bad.issues.any { it.type == AuditIssueType.UNBLURRED_TARGET_FACE })
            val cmd = bad.repairCommands.first { it.action == AuditRepairAction.REBLUR_UNCOVERED_FACE }
            assertEquals(NormRect(0.20f, 0.20f, 0.40f, 0.45f), cmd.targetBounds)
            assertTrue(bad.pendingVerificationCount >= 1)

            // Frame 2: mask applied covering the face -> post-repair re-verification marks it FIXED!
            val fixed = agent.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_060L,
                    frameBitmap = bmp,
                    ownsBitmap = false,
                    activeMasks = listOf(NormRect(0.18f, 0.18f, 0.42f, 0.47f)),
                    activeTrackIds = listOf(10),
                    primaryDetectorFoundCount = 1,
                    bufferHealth = listOf(healthyBuffer(10, NormRect(0.18f, 0.18f, 0.42f, 0.47f), 1_060L)),
                    isStaticScene = false,
                    strictFilterAllTargetsMode = true
                )
            )
            assertTrue(fixed.isHealthy)
            assertTrue(fixed.verifiedFixedIssueKeys.contains(cmd.issueKey))
            assertEquals(0, fixed.pendingVerificationCount)
            assertEquals(1L, agent.telemetry().totalVerifiedFixes)
        } finally {
            bmp.recycle()
            agent.close()
        }
    }

    @Test
    fun `multiple moving stopping and temporarily missing faces trigger exact targeted repairs`() = runTest {
        val face1Moved = NormRect(0.32f, 0.20f, 0.48f, 0.40f)
        val face1StaleMask = NormRect(0.22f, 0.20f, 0.38f, 0.40f) // partially overlapping, drifted behind moving face 1!
        val face2Stopped = NormRect(0.60f, 0.25f, 0.78f, 0.48f)
        val face3OccludedBounds = NormRect(0.42f, 0.58f, 0.58f, 0.78f)

        val spotter = FakeSpotter(
            faces = listOf(
                IndependentFaceSpot(1, face1Moved),
                IndependentFaceSpot(2, face2Stopped)
            )
        )
        val agent = BlurQualityAuditAgent(independentSpotter = spotter, ownsSpotter = false)
        val bmp = Bitmap.createBitmap(120, 120, Bitmap.Config.ARGB_8888)
        try {
            // Establish initial memory for face 2 (stopped) and face 3 (temporarily occluded).
            val initial = agent.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = bmp,
                    ownsBitmap = false,
                    activeMasks = listOf(face1StaleMask, face2Stopped, face3OccludedBounds),
                    activeTrackIds = listOf(1, 2, 3),
                    primaryDetectorFoundCount = 3,
                    bufferHealth = listOf(
                        healthyBuffer(1, face1StaleMask, 1_000L),
                        healthyBuffer(2, face2Stopped, 1_000L),
                        healthyBuffer(3, face3OccludedBounds, 1_000L)
                    ),
                    isStaticScene = false,
                    strictFilterAllTargetsMode = true
                )
            )
            // Face 1 already drifted -> FORCE_UPDATE_MASK_POSITION while keeping active layer!
            assertTrue(initial.issues.any { it.type == AuditIssueType.MASK_POSITION_DRIFT && it.trackId == 1 })
            val driftCmd = initial.repairCommands.first { it.action == AuditRepairAction.FORCE_UPDATE_MASK_POSITION }
            assertTrue(driftCmd.preserveCurrentActiveLayer)
            assertTrue(driftCmd.requireStandbyReadyBeforeSwap)

            // Now face 2's mask jitters slightly on a static scene -> FREEZE_STATIC_MASK.
            val jitteredFace2 = NormRect(0.63f, 0.25f, 0.81f, 0.48f)
            val jitterCheck = agent.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_120L,
                    frameBitmap = bmp,
                    ownsBitmap = false,
                    activeMasks = listOf(face1Moved, jitteredFace2, face3OccludedBounds),
                    activeTrackIds = listOf(1, 2, 3),
                    primaryDetectorFoundCount = 3,
                    bufferHealth = listOf(
                        healthyBuffer(1, face1Moved, 1_120L),
                        healthyBuffer(2, jitteredFace2, 1_120L),
                        healthyBuffer(3, face3OccludedBounds, 1_120L)
                    ),
                    isStaticScene = true,
                    strictFilterAllTargetsMode = true
                )
            )
            assertTrue(jitterCheck.issues.any { it.type == AuditIssueType.MASK_STATIC_JITTER && it.trackId == 2 })
            assertTrue(jitterCheck.repairCommands.any { it.action == AuditRepairAction.FREEZE_STATIC_MASK && it.trackId == 2 })
            assertTrue("Face 1 drift should verify as fixed once recentered", jitterCheck.verifiedFixedIssueKeys.contains(driftCmd.issueKey))

            // Face 3 temporarily disappears from primary detector (returns 0), but held buffers + spotter exist!
            val detectorFail = agent.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_250L,
                    frameBitmap = bmp,
                    ownsBitmap = false,
                    activeMasks = listOf(face1Moved, face2Stopped, face3OccludedBounds),
                    activeTrackIds = listOf(1, 2, 3),
                    primaryDetectorFoundCount = 0,
                    bufferHealth = listOf(
                        healthyBuffer(1, face1Moved, 1_250L),
                        healthyBuffer(2, face2Stopped, 1_250L),
                        healthyBuffer(3, face3OccludedBounds, 1_250L)
                    ),
                    isStaticScene = false,
                    strictFilterAllTargetsMode = true
                )
            )
            assertTrue(detectorFail.issues.any { it.type == AuditIssueType.DETECTOR_FAILURE_HOLD })
            assertTrue(detectorFail.repairCommands.any { it.action == AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE })
            assertTrue(detectorFail.repairCommands.any { it.action == AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION })
            // Highest-priority continuity command must come first!
            assertEquals(AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE, detectorFail.repairCommands.first().action)
        } finally {
            bmp.recycle()
            agent.close()
        }
    }

    @Test
    fun `monitors Layer A and B swap stalls delayed preparation missing active layer and dual-active anomaly`() = runTest {
        val spotter = FakeSpotter(emptyList())
        val agent = BlurQualityAuditAgent(
            independentSpotter = spotter,
            ownsSpotter = false,
            maxStandbyStallMs = 150L,
            maxBlurUpdateDelayMs = 300L
        )
        val b = NormRect(0.2f, 0.2f, 0.4f, 0.4f)
        try {
            val res = agent.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 2_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    activeMasks = listOf(b),
                    activeTrackIds = listOf(1, 2, 3, 4),
                    primaryDetectorFoundCount = 4,
                    bufferHealth = listOf(
                        // Track 1: standby READY stalled for 250ms -> FORCE_SAFE_LAYER_SWAP
                        healthyBuffer(1, b, updatedAtMs = 1_900L, standbyPhase = FaceLayerPhase.READY, standbyReady = true, standbyUpdatedAtMs = 1_750L),
                        // Track 2: standby PREPARING stuck for 400ms -> HOLD_ACTIVE_LAYER_DO_NOT_HIDE (never hide old layer!)
                        healthyBuffer(2, b, updatedAtMs = 1_900L, standbyPhase = FaceLayerPhase.PREPARING, standbyReady = false, standbyUpdatedAtMs = 1_600L),
                        // Track 3: active layer disappeared/non-displayable -> BLUR_INTERRUPTED_OR_MISSING -> REBLUR
                        healthyBuffer(3, b, updatedAtMs = 1_950L, activeDisplayable = false),
                        // Track 4: both A and B ACTIVE simultaneously -> DUAL_ACTIVE_LAYERS_ANOMALY
                        healthyBuffer(4, b, updatedAtMs = 1_950L, bothActive = true)
                    ),
                    isStaticScene = false
                )
            )
            assertTrue(res.issues.any { it.type == AuditIssueType.LAYER_SWAP_STALLED && it.trackId == 1 })
            assertTrue(res.repairCommands.any { it.action == AuditRepairAction.FORCE_SAFE_LAYER_SWAP && it.trackId == 1 && it.requireStandbyReadyBeforeSwap })

            assertTrue(res.issues.any { it.type == AuditIssueType.BLUR_UPDATE_DELAYED && it.trackId == 2 })
            assertTrue(res.repairCommands.any { it.action == AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE && it.trackId == 2 && it.preserveCurrentActiveLayer })

            assertTrue(res.issues.any { it.type == AuditIssueType.BLUR_INTERRUPTED_OR_MISSING && it.trackId == 3 })
            assertTrue(res.repairCommands.any { it.action == AuditRepairAction.REBLUR_UNCOVERED_FACE && it.trackId == 3 })

            assertTrue(res.issues.any { it.type == AuditIssueType.DUAL_ACTIVE_LAYERS_ANOMALY && it.trackId == 4 })
        } finally {
            agent.close()
        }
    }

    @Test
    fun `PerFaceDoubleBufferManager auditSnapshot exposes lock-free Layer A and B state for multiple faces`() {
        val manager = PerFaceDoubleBufferManager<String>()
        for (tid in 1..4) {
            val r = NormRect(tid * 0.15f, 0.2f, tid * 0.15f + 0.12f, 0.45f)
            manager.updateFace(
                trackId = tid,
                region = BufferedBlurRegion(trackId = tid, bounds = r),
                payload = "bmp_$tid",
                updatedAtMs = 1_000L
            )
        }
        // Prepare standby for face 2 only without swapping yet.
        manager.prepareFaceStandby(
            trackId = 2,
            region = BufferedBlurRegion(trackId = 2, bounds = NormRect(0.32f, 0.2f, 0.44f, 0.45f)),
            payload = "bmp_2_next",
            updatedAtMs = 1_020L,
            markReady = true
        )

        val snapshot = manager.auditSnapshot()
        assertEquals(4, snapshot.size)
        val face2 = snapshot.first { it.trackId == 2 }
        assertTrue(face2.activeDisplayable)
        assertTrue(face2.standbyReady)
        assertEquals(FaceLayerPhase.READY, face2.standbyPhase)
        assertFalse(face2.bothLayersActiveAnomaly)
    }

    @Test
    fun `adaptive cadence throttles static scenes and speeds up during pending repairs`() {
        val staticMs = BlurQualityAuditAgent.resolveAdaptiveIntervalMs(isStaticScene = true, hasPendingRepairs = false)
        val movingMs = BlurQualityAuditAgent.resolveAdaptiveIntervalMs(isStaticScene = false, hasPendingRepairs = false)
        val repairMs = BlurQualityAuditAgent.resolveAdaptiveIntervalMs(isStaticScene = true, hasPendingRepairs = true)

        assertTrue("Expected static interval > moving interval", staticMs > movingMs)
        assertTrue("Expected repair verification interval < moving interval", repairMs < movingMs)
    }
}
