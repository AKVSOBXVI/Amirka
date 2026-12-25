package com.example

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.FacialAppearanceAnalyzer
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.ai.SensitiveContentDetector
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFrameSnapshot
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditIssueType
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditRepairAction
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurQualityAuditAgent
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpot
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpotter
import com.example.ai.SubjectLabelScore
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.shared.BufferedBlurRegion
import com.example.shared.FaceLayerSlot
import com.example.shared.NormRect
import com.example.shared.PerFaceDoubleBufferManager
import kotlinx.coroutines.test.runTest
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
class IntegratedAiProtectionSuiteTest {

    @Test
    fun `scenario 1 - target person appears disappears temporarily and resumes same TrackID`() {
        val engine = FocusedGenderBlurEngine(context = null, genderClassifier = null, ownsClassifier = false, requiredConfirmFrames = 1)
        val initial = engine.refineAndFilterMasks(
            regions = listOf(DetectedFaceRegion(101, RectF(0.20f, 0.20f, 0.38f, 0.44f), gender = DetectedGender.FEMALE, femaleConfidence = 0.88f)),
            personFilter = PersonFilter.WOMEN_ONLY,
            nowMs = 1_000L
        )
        assertEquals(listOf(101), initial.map { it.trackingId })

        // Disappears for 2 seconds -> held in 60-min session lock.
        assertTrue(engine.getActiveLockedTrackIds(3_000L).contains(101))

        // Returns with new raw ID near same spot -> resumes exact TrackID 101!
        val resumed = engine.refineAndFilterMasks(
            regions = listOf(DetectedFaceRegion(999, RectF(0.22f, 0.21f, 0.40f, 0.45f), gender = DetectedGender.FEMALE, femaleConfidence = 0.86f)),
            personFilter = PersonFilter.WOMEN_ONLY,
            nowMs = 3_200L
        )
        assertEquals(1, resumed.size)
        assertEquals(101, resumed.first().trackingId)
    }

    @Test
    fun `scenario 2 - stationary mask freezes and moving person tracks direction and distance scale`() {
        val engine = FocusedGenderBlurEngine(context = null, genderClassifier = null, ownsClassifier = false, requiredConfirmFrames = 1)
        val base = engine.refineAndFilterMasks(
            listOf(DetectedFaceRegion(1, RectF(0.30f, 0.25f, 0.45f, 0.45f), gender = DetectedGender.FEMALE, femaleConfidence = 0.90f)),
            PersonFilter.WOMEN_ONLY,
            nowMs = 1_000L
        ).first()

        // Stopped with micro jitter -> frozen verbatim.
        val stopped = engine.refineAndFilterMasks(
            listOf(DetectedFaceRegion(1, RectF(0.302f, 0.252f, 0.452f, 0.452f), gender = DetectedGender.FEMALE, femaleConfidence = 0.90f)),
            PersonFilter.WOMEN_ONLY,
            nowMs = 1_033L
        ).first()
        assertTrue(stopped.isStaticFrozen)
        assertEquals(base.targetNormBounds.left, stopped.targetNormBounds.left, 0.0001f)

        // Moves right AND gets closer (bigger box) -> size & position track immediately.
        val movedCloser = engine.refineAndFilterMasks(
            listOf(DetectedFaceRegion(1, RectF(0.45f, 0.18f, 0.72f, 0.56f), gender = DetectedGender.FEMALE, femaleConfidence = 0.90f)),
            PersonFilter.WOMEN_ONLY,
            nowMs = 1_120L
        ).first()
        assertFalse(movedCloser.isStaticFrozen)
        assertTrue(movedCloser.targetNormBounds.centerX() > base.targetNormBounds.centerX() + 0.10f)
        assertTrue(movedCloser.targetNormBounds.width() > base.targetNormBounds.width() * 1.4f)
    }

    @Test
    fun `scenario 3 - multiple persons get independent TrackIDs and independent Layer A and B pairs`() {
        val bufferMgr = PerFaceDoubleBufferManager<String>()
        val ids = listOf(11, 22, 33, 44)
        for ((i, id) in ids.withIndex()) {
            val l = 0.08f + i * 0.22f
            bufferMgr.updateFace(
                trackId = id,
                region = BufferedBlurRegion(trackId = id, bounds = NormRect(l, 0.20f, l + 0.16f, 0.45f)),
                payload = "layer_$id",
                updatedAtMs = 1_000L
            )
        }
        assertEquals(4, bufferMgr.pairCount())
        assertEquals(8, bufferMgr.totalAllocatedLayers())

        // Initial updateFace swaps empty LAYER_A -> active LAYER_B for all tracks.
        val initialSlot = bufferMgr.pairFor(22)!!.currentActiveSlot()
        assertEquals(initialSlot, bufferMgr.pairFor(11)!!.currentActiveSlot())
        assertEquals(initialSlot, bufferMgr.pairFor(33)!!.currentActiveSlot())
        assertEquals(initialSlot, bufferMgr.pairFor(44)!!.currentActiveSlot())

        // Swap ONLY track 22 -> track 22 flips to the opposite slot while others stay untouched.
        bufferMgr.updateFace(
            trackId = 22,
            region = BufferedBlurRegion(trackId = 22, bounds = NormRect(0.31f, 0.20f, 0.47f, 0.45f)),
            payload = "layer_22_b",
            updatedAtMs = 1_033L
        )
        assertEquals(initialSlot.other(), bufferMgr.pairFor(22)!!.currentActiveSlot())
        assertEquals(initialSlot, bufferMgr.pairFor(11)!!.currentActiveSlot())
        assertEquals(initialSlot, bufferMgr.pairFor(33)!!.currentActiveSlot())
        assertEquals(initialSlot, bufferMgr.pairFor(44)!!.currentActiveSlot())
    }

    @Test
    fun `scenario 4 and 5 - sensitive content overrides MEN_ONLY and WOMEN_ONLY but skin color ALONE never triggers`() = runTest {
        val face = RectF(0.35f, 0.10f, 0.55f, 0.30f)
        val body = FocusedGenderBlurEngine.estimateBodyNormBoundsFromFace(face)

        // Skin color + texture ALONE (no semantic label, no NSFW model score) MUST return false!
        val skinOnly = SensitiveContentDetector.fuseSignals(
            labelTriggered = false,
            nsfwModelScore = null,
            skinSupportRatio = 0.92f,
            skinTextureStdDev = 18.0f,
            hasValidBodyGeometry = true,
            bodyNormBounds = body
        )
        assertFalse("Skin color alone must NEVER trigger sensitive blur", skinOnly.isSensitive)
        assertNull(skinOnly.sensitiveNormBounds)

        // Borderline NSFW model score WITH skin exposure + geometry -> corroborated positive!
        val corroborated = SensitiveContentDetector.fuseSignals(
            labelTriggered = false,
            nsfwModelScore = 0.58f,
            skinSupportRatio = 0.72f,
            skinTextureStdDev = 12.0f,
            hasValidBodyGeometry = true,
            bodyNormBounds = body
        )
        assertTrue(corroborated.isSensitive)
        assertNotNull(corroborated.sensitiveNormBounds)

        // Semantic label under MEN_ONLY AND WOMEN_ONLY -> ALWAYS blurs full body at 1.0f!
        val bmp = Bitmap.createBitmap(120, 240, Bitmap.Config.ARGB_8888)
        val detector = SensitiveContentDetector(context = null, speciesFilter = null)
        try {
            val assessed = detector.evaluateBodyCrop(
                frameBitmap = bmp,
                faceNormBounds = face,
                bodyNormBounds = body,
                semanticLabelsOverride = listOf(SubjectLabelScore("lingerie", 0.84f))
            )
            assertTrue(assessed.isSensitive)

            val engine = FocusedGenderBlurEngine(context = null, genderClassifier = null, ownsClassifier = false)
            val region = DetectedFaceRegion(
                trackingId = 501,
                bounds = face,
                gender = DetectedGender.FEMALE,
                femaleConfidence = 0.90f,
                isRevealingBodyOverride = assessed.isSensitive
            )
            val inMenOnly = engine.refineAndFilterMasks(listOf(region), PersonFilter.MEN_ONLY, BlurTarget.EYES_ONLY, nowMs = 5_000L)
            assertEquals(1, inMenOnly.size)
            assertEquals(BlurMode.BODY, inMenOnly.first().blurMode)
            assertEquals(1.0f, inMenOnly.first().requiredBlurIntensity, 0.001f)

            val inWomenOnly = engine.refineAndFilterMasks(listOf(region), PersonFilter.WOMEN_ONLY, BlurTarget.FULL_FACE, nowMs = 5_040L)
            assertEquals(1, inWomenOnly.size)
            assertEquals(BlurMode.BODY, inWomenOnly.first().blurMode)
            assertEquals(1.0f, inWomenOnly.first().requiredBlurIntensity, 0.001f)
        } finally {
            bmp.recycle()
            detector.close()
        }
    }

    @Test
    fun `scenario 6 - empty scene with no persons leaves screen unblurred`() = runTest {
        val engine = FocusedGenderBlurEngine(context = null, genderClassifier = null, ownsClassifier = false)
        assertTrue(engine.refineAndFilterMasks(emptyList(), PersonFilter.WOMEN_AND_MEN).isEmpty())

        val auditor = BlurQualityAuditAgent(
            independentSpotter = object : IndependentFaceSpotter {
                override suspend fun spotFaces(frameBitmap: Bitmap): List<IndependentFaceSpot> = emptyList()
            },
            ownsSpotter = false
        )
        try {
            val res = auditor.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_000L,
                    frameBitmap = null,
                    ownsBitmap = false,
                    activeMasks = emptyList(),
                    activeTrackIds = emptyList(),
                    primaryDetectorFoundCount = 0,
                    bufferHealth = emptyList(),
                    isStaticScene = true,
                    strictFilterAllTargetsMode = true
                )
            )
            assertTrue(res.isHealthy)
            assertTrue(res.repairCommands.isEmpty())
        } finally {
            auditor.close()
        }
    }

    @Test
    fun `scenario 7 and 8 - Layer A B never expose face during swap and auditor catches weak detection miss`() = runTest {
        val mgr = PerFaceDoubleBufferManager<String>()
        val r = NormRect(0.20f, 0.20f, 0.40f, 0.45f)
        mgr.updateFace(7, BufferedBlurRegion(7, r), "frame_a", updatedAtMs = 1_000L)
        val initialActiveSlot = mgr.pairFor(7)!!.currentActiveSlot()
        mgr.prepareFaceStandby(7, BufferedBlurRegion(7, r), "frame_b", updatedAtMs = 1_020L, markReady = false)
        // While standby is PREPARING, the active layer remains strictly displayable and unchanged.
        assertTrue(mgr.pairFor(7)!!.activeLayer().isDisplayable)
        assertEquals(initialActiveSlot, mgr.pairFor(7)!!.currentActiveSlot())

        val spotter = object : IndependentFaceSpotter {
            override suspend fun spotFaces(frameBitmap: Bitmap): List<IndependentFaceSpot> =
                listOf(IndependentFaceSpot(7, r))
        }
        val auditor = BlurQualityAuditAgent(independentSpotter = spotter, ownsSpotter = false)
        val bmp = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        try {
            val res = auditor.auditSnapshot(
                AuditFrameSnapshot(
                    timestampMs = 1_100L,
                    frameBitmap = bmp,
                    ownsBitmap = false,
                    activeMasks = listOf(r),
                    activeTrackIds = listOf(7),
                    primaryDetectorFoundCount = 0, // primary detector missed face temporarily!
                    bufferHealth = mgr.auditSnapshot(),
                    isStaticScene = false,
                    strictFilterAllTargetsMode = true
                )
            )
            assertTrue(res.issues.any { it.type == AuditIssueType.DETECTOR_FAILURE_HOLD })
            assertTrue(res.repairCommands.any { it.action == AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE })
            assertTrue(res.repairCommands.any { it.action == AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION })
        } finally {
            bmp.recycle()
            auditor.close()
        }
    }

    @Test
    fun `FacialAppearanceAnalyzer exposes confidence refuses uncertain low-quality faces and respects diversity`() {
        val neutralCues = FacialAppearanceAnalyzer.extractStructureCues(
            faceBounds = RectF(0.20f, 0.20f, 0.40f, 0.45f),
            faceContour = emptyList(),
            leftEye = PointF(0.26f, 0.29f),
            rightEye = PointF(0.34f, 0.29f)
        )

        // Blurry/too-distant face MUST return UNKNOWN with isUncertain = true and apply fallback policy.
        val distant = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.72f,
            hasModelScore = true,
            structureCues = neutralCues,
            facialHairScore = 0f,
            sharpnessScore = 2.0f,
            faceNormWidth = 0.04f
        )
        assertTrue(distant.isUncertain)
        assertEquals(DetectedGender.UNKNOWN, distant.predictedGender)
        assertTrue(distant.confidence < 0.50f)
        assertFalse(distant.shouldBlurForFilter(PersonFilter.WOMEN_ONLY, blurUnknownFallback = true))
        assertFalse(distant.shouldBlurForFilter(PersonFilter.WOMEN_ONLY, blurUnknownFallback = false))
        assertFalse(distant.shouldBlurForFilter(PersonFilter.MEN_ONLY, blurUnknownFallback = true))

        // Clean-shaven man (beard = 0f) still classifies MALE without female bias.
        val cleanShavenMale = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.22f,
            hasModelScore = true,
            structureCues = neutralCues,
            facialHairScore = 0f,
            sharpnessScore = 15f,
            faceNormWidth = 0.20f
        )
        assertEquals(DetectedGender.MALE, cleanShavenMale.predictedGender)
        assertFalse(cleanShavenMale.isUncertain)
        assertEquals(FacialAppearanceAnalyzer.MODEL_ASSET_LABEL, cleanShavenMale.modelSourceLabel)

        // Shadow on jaw suppresses facial-hair penalty completely.
        val shadowed = FacialAppearanceAnalyzer.analyze(
            modelFemaleProbability = 0.68f,
            hasModelScore = true,
            structureCues = neutralCues,
            facialHairScore = 0.65f,
            shadowLikely = true,
            sharpnessScore = 14f,
            faceNormWidth = 0.20f
        )
        assertEquals(0f, shadowed.facialHairScore, 0.001f)
        assertEquals(DetectedGender.FEMALE, shadowed.predictedGender)
    }
}
