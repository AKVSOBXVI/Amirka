package com.example

import com.example.shared.NormPoint
import com.example.shared.NormRect
import com.example.shared.PlatformFeatureMatrix
import com.example.shared.SharedBlurGeometryPlanner
import com.example.shared.SharedFaceCandidate
import com.example.shared.SharedGender
import com.example.shared.SharedGenderHysteresis
import com.example.shared.SharedMotionTracker
import com.example.shared.SharedPersonFilter
import com.example.shared.SharedSceneChange
import com.example.shared.SharedSceneChangeDetector
import com.example.shared.SharedSpeciesFilterRules
import com.example.shared.SharedStrictFilterEngine
import com.example.shared.SharedSubjectLabel
import com.example.shared.SharedTemporalGenderStabilizer
import com.example.shared.TargetDevicePlatform
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SharedCrossPlatformCoreTest {

    @Test
    fun platformCapabilityMatrixReflectsAppleSandboxBoundariesHonestly() {
        val android = PlatformFeatureMatrix.forPlatform(TargetDevicePlatform.ANDROID)
        val iphone = PlatformFeatureMatrix.forPlatform(TargetDevicePlatform.IPHONE)
        val ipad = PlatformFeatureMatrix.forPlatform(TargetDevicePlatform.IPAD)

        assertTrue(android.supportsSystemWideScreenOverlay)

        // iOS & iPadOS support local photos, video, Share Extension, and in-app browser,
        // but Apple strictly disallows floating overlays above other apps.
        assertFalse(iphone.supportsSystemWideScreenOverlay)
        assertFalse(ipad.supportsSystemWideScreenOverlay)
        assertTrue(iphone.supportsPhotoLibraryBlur)
        assertTrue(iphone.supportsVideoFileBlur)
        assertTrue(iphone.supportsInAppProtectedBrowser)
        assertTrue(iphone.supportsShareExtension)
        assertFalse(iphone.supportsAdaptiveSplitLayout)

        assertTrue(ipad.supportsPhotoLibraryBlur)
        assertTrue(ipad.supportsVideoFileBlur)
        assertTrue(ipad.supportsInAppProtectedBrowser)
        assertTrue(ipad.supportsShareExtension)
        assertTrue(ipad.supportsAdaptiveSplitLayout)

        assertTrue(iphone.overlayRestrictionReasonAr.contains("درع الشاشة"))
        assertTrue(ipad.overlayRestrictionReasonAr.contains("درع الشاشة"))
        assertEquals(3, iphone.supportedAlternativesAr.size)
        assertEquals(3, ipad.supportedAlternativesAr.size)
        assertTrue(iphone.supportedAlternativesAr.any { it.contains("إضافة المشاركة") })
        assertTrue(iphone.supportedAlternativesAr.any { it.contains("المتصفح المدمج") })
        assertTrue(ipad.supportedAlternativesAr.any { it.contains("Split View") })
    }

    @Test
    fun sharedStrictFilterPreventsCrossGenderLeakAndAmbiguousBlur() {
        val woman = SharedFaceCandidate(1, NormRect(0.1f, 0.1f, 0.3f, 0.4f), gender = SharedGender.FEMALE, femaleConfidence = 0.89f)
        val man = SharedFaceCandidate(2, NormRect(0.4f, 0.1f, 0.6f, 0.4f), gender = SharedGender.MALE, femaleConfidence = 0.12f)
        val borderline = SharedFaceCandidate(3, NormRect(0.7f, 0.1f, 0.9f, 0.4f), gender = SharedGender.UNKNOWN, femaleConfidence = 0.51f)

        val womenOnly = SharedStrictFilterEngine.filterRegions(listOf(woman, man, borderline), SharedPersonFilter.WOMEN_ONLY)
        assertEquals(1, womenOnly.acceptedRegions.size)
        assertEquals(1, womenOnly.acceptedRegions.first().trackingId)
        assertEquals(2, womenOnly.rejectedBounds.size)

        val menOnly = SharedStrictFilterEngine.filterRegions(listOf(woman, man, borderline), SharedPersonFilter.MEN_ONLY)
        assertEquals(1, menOnly.acceptedRegions.size)
        assertEquals(2, menOnly.acceptedRegions.first().trackingId)
        assertEquals(2, menOnly.rejectedBounds.size)
    }

    @Test
    fun sharedSpeciesFilterExcludesAnimalsAndInanimateObjectsAcrossPlatforms() {
        assertTrue(
            SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(
                listOf(SharedSubjectLabel("Dog", 0.88f), SharedSubjectLabel("Pet", 0.80f))
            )
        )
        assertTrue(
            SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(
                listOf(SharedSubjectLabel("Sofa", 0.78f), SharedSubjectLabel("Room", 0.84f))
            )
        )
        assertTrue(
            SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(
                labels = listOf(SharedSubjectLabel("Wall", 0.60f)),
                isSegmentationBlobWithoutFace = true
            )
        )
        assertFalse(
            SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(
                listOf(SharedSubjectLabel("Person", 0.92f), SharedSubjectLabel("Face", 0.87f))
            )
        )

        val hijabBias = SharedSpeciesFilterRules.computeBodyAuxiliaryGenderBias(
            listOf(SharedSubjectLabel("Person", 0.92f), SharedSubjectLabel("Hijab", 0.84f), SharedSubjectLabel("Dress", 0.76f))
        )
        assertTrue(hijabBias >= 0.14f)
    }

    @Test
    fun sharedHysteresisAndStabilizerPreventFlickerOnSteepProfileTurns() {
        val s1 = SharedGenderHysteresis.resolveGenderWithHysteresis(
            prevState = null,
            femaleConfidence = 0.91f,
            hasModelScore = true,
            viewsConsistent = true,
            nowMs = 100L,
            headYawDeg = 4f
        )
        assertEquals(SharedGender.FEMALE, s1.latchedGender)

        val s2 = SharedGenderHysteresis.resolveGenderWithHysteresis(
            prevState = s1,
            femaleConfidence = 0.37f,
            hasModelScore = true,
            viewsConsistent = true,
            nowMs = 140L,
            headYawDeg = 35f
        )
        assertEquals(SharedGender.FEMALE, s2.latchedGender)

        val exactFemale = SharedGenderHysteresis.resolveGenderWithHysteresis(
            prevState = null,
            femaleConfidence = 0.62f,
            hasModelScore = true,
            viewsConsistent = true,
            nowMs = 100L
        )
        assertEquals(SharedGender.FEMALE, exactFemale.latchedGender)

        val exactMale = SharedGenderHysteresis.resolveGenderWithHysteresis(
            prevState = null,
            femaleConfidence = 0.38f,
            hasModelScore = true,
            viewsConsistent = true,
            nowMs = 100L
        )
        assertEquals(SharedGender.MALE, exactMale.latchedGender)

        val stabilizer = SharedTemporalGenderStabilizer(historySize = 5)
        stabilizer.stabilize(SharedFaceCandidate(9, NormRect(0.2f, 0.2f, 0.4f, 0.5f), gender = SharedGender.MALE, femaleConfidence = 0.12f), 0)
        stabilizer.stabilize(SharedFaceCandidate(9, NormRect(0.2f, 0.2f, 0.4f, 0.5f), gender = SharedGender.MALE, femaleConfidence = 0.15f), 0)
        val noisyThird = stabilizer.stabilize(SharedFaceCandidate(9, NormRect(0.2f, 0.2f, 0.4f, 0.5f), gender = SharedGender.UNKNOWN, femaleConfidence = 0.49f), 0)
        assertEquals(SharedGender.MALE, noisyThird.gender)
    }

    @Test
    fun sharedMotionTrackerHandlesDistanceShrinkSuddenShiftAndRejectionEviction() {
        val tracker = SharedMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1100L)
        val initial = tracker.update(listOf(NormRect(0.20f, 0.20f, 0.50f, 0.70f)), nowElapsedMs = 1000L)
        assertEquals(1, initial.size)
        val trackId = initial.first().trackId

        // Distance shrink + rapid right shift stays locked without dropping
        val shrunkShifted = tracker.update(listOf(NormRect(0.45f, 0.28f, 0.60f, 0.52f)), nowElapsedMs = 1080L)
        assertEquals(1, shrunkShifted.size)
        assertEquals(trackId, shrunkShifted.first().trackId)

        // Rejected gender region is immediately evicted while protected track remains
        val protectedRect = NormRect(0.10f, 0.20f, 0.24f, 0.48f)
        val rejectedRect = NormRect(0.45f, 0.28f, 0.60f, 0.52f)
        tracker.update(listOf(protectedRect, rejectedRect), nowElapsedMs = 1160L)
        tracker.evictTracksOverlapping(
            rejectedNormalizedBounds = listOf(rejectedRect),
            protectedNormalizedBounds = listOf(protectedRect)
        )
        assertEquals(1, tracker.currentTracks().size)
        assertTrue(tracker.currentTracks().first().bounds.centerX < 0.30f)
    }

    @Test
    fun sharedSceneDetectorAndRoundedBlurPlannerMatchSpecs() {
        val scene = SharedSceneChangeDetector(staticThreshold = 2.0f, sceneCutThreshold = 25.0f)
        val dark = IntArray(64) { 20 }
        val bright = IntArray(64) { 235 }
        assertEquals(SharedSceneChange.SCENE_CUT, scene.analyzeLuma8x8(dark))
        assertEquals(SharedSceneChange.STATIC, scene.analyzeLuma8x8(dark))
        assertEquals(SharedSceneChange.SCENE_CUT, scene.analyzeLuma8x8(bright))

        val spec = SharedBlurGeometryPlanner.computeRoundedMaskSpec(NormRect(40f, 40f, 160f, 200f))
        assertTrue(spec.cornerRadius > 0f && spec.featherWidth > 0f && spec.featherWidth < spec.cornerRadius)

        val (eyeBand, angle) = SharedBlurGeometryPlanner.computeNormalizedEyeBand(
            face = SharedFaceCandidate(
                trackingId = 1,
                bounds = NormRect(100f, 100f, 200f, 220f),
                leftEye = NormPoint(130f, 145f),
                rightEye = NormPoint(170f, 150f),
                eyeHeight = 10f
            ),
            frameWidth = 400f,
            frameHeight = 400f
        )
        assertTrue(eyeBand.width > eyeBand.height)
        assertTrue(angle > 0f)

        // Structural cut across >72% of cells triggers SCENE_CUT even when average brightness is unchanged
        val checkerA = IntArray(64) { i -> if (((i / 8) + (i % 8)) % 2 == 0) 90 else 150 }
        val checkerB = IntArray(64) { i -> if (((i / 8) + (i % 8)) % 2 == 0) 150 else 90 }
        assertEquals(SharedSceneChange.SCENE_CUT, scene.analyzeLuma8x8(checkerA))
        assertEquals(SharedSceneChange.STATIC, scene.analyzeLuma8x8(checkerA))
        assertEquals(SharedSceneChange.SCENE_CUT, scene.analyzeLuma8x8(checkerB))
    }

    @Test
    fun contextualSceneDiffDetectsChromaCutsNewEntriesAndRegionChanges() {
        val detector = SharedSceneChangeDetector(staticThreshold = 3.5f, sceneCutThreshold = 26.0f)
        val g = 12
        val total = g * g

        fun makeSig(lumaVal: Int, rgVal: Int, byVal: Int) = com.example.shared.SharedContextualSignature(
            gridSize = g,
            luma = IntArray(total) { lumaVal },
            chromaRG = IntArray(total) { rgVal },
            chromaBY = IntArray(total) { byVal }
        )

        val trackedLeft = NormRect(0.10f, 0.20f, 0.35f, 0.60f)
        val base = makeSig(128, -20, 10)

        val first = detector.analyzeContextualDiff(base, listOf(trackedLeft))
        assertEquals(SharedSceneChange.SCENE_CUT, first.changeType)
        assertTrue(first.newEntryDetected)

        val second = detector.analyzeContextualDiff(base, listOf(trackedLeft))
        assertEquals(SharedSceneChange.STATIC, second.changeType)
        assertFalse(second.newEntryDetected)
        assertEquals(listOf(false), second.regionVisualChanges)

        // Localized new entry in upper-right corner (outside trackedLeft) triggers MOTION + newEntryDetected
        val withNewEntry = base.copy()
        for (r in 1..3) {
            for (c in 8..10) {
                withNewEntry.luma[r * g + c] = 220
            }
        }
        val entryResult = detector.analyzeContextualDiff(withNewEntry, listOf(trackedLeft))
        assertEquals(SharedSceneChange.MOTION, entryResult.changeType)
        assertTrue(entryResult.newEntryDetected)
        assertFalse(entryResult.regionVisualChanges.first())

        // Visual disappearance/change inside trackedLeft marks regionVisualChanges[0] = true
        val regionChanged = withNewEntry.copy()
        for (r in 3..6) {
            for (c in 1..3) {
                regionChanged.luma[r * g + c] = 20
            }
        }
        val regionResult = detector.analyzeContextualDiff(regionChanged, listOf(trackedLeft))
        assertTrue(regionResult.regionVisualChanges.first())

        // Chroma-only scene cut (identical luma, flipped chromaRG) triggers SCENE_CUT
        val chromaCut = makeSig(128, 85, -35)
        val chromaCutResult = detector.analyzeContextualDiff(chromaCut, emptyList())
        assertEquals(SharedSceneChange.SCENE_CUT, chromaCutResult.changeType)
        assertTrue(chromaCutResult.meanChromaDiff >= 25f)
    }

    @Test
    fun strictFilterEngineResolvesObservationLevelThresholdsAccurately() {
        val (humanMinFem, humanMaxMale) = SharedStrictFilterEngine.resolveThresholds(
            personFilter = SharedPersonFilter.WOMEN_ONLY,
            observationLevel = com.example.shared.SharedObservationLevel.HUMAN_PRECISION,
            confidenceThreshold = 0.75f
        )
        assertEquals(0.78f, humanMinFem, 0.001f)
        assertEquals(0.22f, humanMaxMale, 0.001f)

        val (balancedMinFem, balancedMaxMale) = SharedStrictFilterEngine.resolveThresholds(
            personFilter = SharedPersonFilter.WOMEN_ONLY,
            observationLevel = com.example.shared.SharedObservationLevel.BALANCED_AUDIT,
            confidenceThreshold = 0.75f
        )
        assertEquals(0.75f, balancedMinFem, 0.001f)
        assertEquals(0.25f, balancedMaxMale, 0.001f)

        val (fastMinFem, fastMaxMale) = SharedStrictFilterEngine.resolveThresholds(
            personFilter = SharedPersonFilter.MEN_ONLY,
            observationLevel = com.example.shared.SharedObservationLevel.FAST_RESPONSE,
            confidenceThreshold = 0.75f
        )
        assertEquals(0.71f, fastMinFem, 0.001f)
        assertEquals(0.29f, fastMaxMale, 0.001f)

        val (bothMinFem, bothMaxMale) = SharedStrictFilterEngine.resolveThresholds(
            personFilter = SharedPersonFilter.WOMEN_AND_MEN,
            observationLevel = com.example.shared.SharedObservationLevel.HUMAN_PRECISION,
            confidenceThreshold = 0.85f
        )
        assertEquals(SharedStrictFilterEngine.DEFAULT_MIN_FEMALE_CONFIDENCE, bothMinFem, 0.001f)
        assertEquals(SharedStrictFilterEngine.DEFAULT_MAX_FEMALE_FOR_MALE, bothMaxMale, 0.001f)
    }

    @Test
    fun sharedMotionTrackerSnapsOnDirectionReversalAndClearsExitedPersonImmediately() {
        val immediateTracker = SharedMotionTracker(
            maxMissedFrames = 1,
            holdGracePeriodMs = 200L,
            strictExpirationTtlMs = 200L
        )
        val personA = NormRect(0.10f, 0.20f, 0.28f, 0.70f)
        val personB = NormRect(0.60f, 0.20f, 0.78f, 0.70f)

        val seeded = immediateTracker.update(listOf(personA, personB), nowElapsedMs = 1000L)
        assertEquals(2, seeded.size)

        // Person A moves right then abruptly reverses left -> velocityX snaps negative without EMA drag
        val movedRight = immediateTracker.update(
            listOf(NormRect(0.20f, 0.20f, 0.38f, 0.70f), personB),
            nowElapsedMs = 1020L
        )
        val trackARight = movedRight.first { it.bounds.centerX < 0.45f }
        assertTrue(trackARight.velocityX > 0.05f)

        // Woman B disappears while Woman A reverses left: B must vanish on THAT exact frame (no 200ms ghost box!)
        val reversedAndBExited = immediateTracker.update(
            listOf(NormRect(0.12f, 0.20f, 0.30f, 0.70f)),
            nowElapsedMs = 1040L
        )
        assertEquals(1, reversedAndBExited.size)
        assertEquals(trackARight.trackId, reversedAndBExited.first().trackId)
        assertTrue("Expected immediate negative velocityX on reversal, got ${reversedAndBExited.first().velocityX}", reversedAndBExited.first().velocityX < -0.05f)
        assertEquals(0.12f, reversedAndBExited.first().bounds.left, 0.001f)
    }

    @Test
    fun sharedMotionTrackerChasesSmallDistantTargetMonotonicallyWithoutStalling() {
        val tracker = SharedMotionTracker(
            maxMissedFrames = 14,
            holdGracePeriodMs = 1800L,
            strictExpirationTtlMs = 1800L
        )
        // Distant small target (width = 0.038f, height = 0.055f) shifting monotonically right by 0.012f per 24ms
        val t0 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.200f, 0.300f, 0.238f, 0.355f)),
            nowElapsedMs = 1000L
        ).tracks.first()

        val t1 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.212f, 0.300f, 0.250f, 0.355f)),
            nowElapsedMs = 1024L
        ).tracks.first()

        val t2 = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.224f, 0.300f, 0.262f, 0.355f)),
            nowElapsedMs = 1048L
        ).tracks.first()

        assertEquals(t0.trackId, t1.trackId)
        assertEquals(t0.trackId, t2.trackId)
        assertTrue(
            "Expected scale-relative chasing gain >= 0.78 on small target, got ${t1.bounds.left}",
            t1.bounds.left >= 0.200f + 0.012f * 0.75f
        )
        assertTrue("Expected monotonic chasing right (${t2.bounds.left} > ${t1.bounds.left})", t2.bounds.left > t1.bounds.left + 0.008f)
        assertTrue("Expected positive velocityPerSecX while chasing distant target, got ${t2.velocityPerSecX}", t2.velocityPerSecX > 0.1f)
    }

    @Test
    fun contextualSceneDiffDetectsSingleCellSmallDistantEntryAndTiltedDistantEyes() {
        val detector = SharedSceneChangeDetector(staticThreshold = 3.5f, sceneCutThreshold = 26.0f)
        val g = 12
        val total = g * g
        val base = com.example.shared.SharedContextualSignature(
            gridSize = g,
            luma = IntArray(total) { 128 },
            chromaRG = IntArray(total) { 0 },
            chromaBY = IntArray(total) { 0 }
        )
        detector.analyzeContextualDiff(base, emptyList())

        // Single distant entry cell (delta = 26 >= 18) triggers MOTION + newEntryDetected
        val singleEntry = base.copy()
        singleEntry.luma[2 * g + 9] = 154
        val res = detector.analyzeContextualDiff(singleEntry, emptyList())
        assertEquals(SharedSceneChange.MOTION, res.changeType)
        assertTrue("Single high-delta cell should flag distant new entry", res.newEntryDetected)

        // Distant tilted eyes (dx = 3px > 2f) still resolve non-zero tilt angle
        val (_, tiltAngle) = SharedBlurGeometryPlanner.computeNormalizedEyeBand(
            face = SharedFaceCandidate(
                trackingId = 7,
                bounds = NormRect(100f, 100f, 112f, 116f),
                leftEye = NormPoint(104f, 105f),
                rightEye = NormPoint(107f, 106.5f),
                eyeHeight = 2f
            ),
            frameWidth = 400f,
            frameHeight = 400f
        )
        assertTrue("Distant tilted eye dx=3px must preserve tilt angle > 10deg, got $tiltAngle", tiltAngle > 10f)
    }

    @Test
    fun temporalGenderStabilizerAndDeepHysteresisHoldTargetUntilStrongFlip() {
        val stabilizer = SharedTemporalGenderStabilizer(historySize = 5)
        val manBounds = NormRect(0.3f, 0.2f, 0.5f, 0.5f)
        // Confirm male over 3 frames
        repeat(3) {
            val out = stabilizer.stabilize(
                SharedFaceCandidate(12, manBounds, gender = SharedGender.MALE, femaleConfidence = 0.14f),
                0
            )
            assertEquals(SharedGender.MALE, out.gender)
        }
        // 3 intermittent UNKNOWN / single noisy opposing frames must NOT break lock
        val noisySeq = listOf(SharedGender.UNKNOWN, SharedGender.FEMALE, SharedGender.UNKNOWN)
        for (g in noisySeq) {
            val out = stabilizer.stabilize(
                SharedFaceCandidate(12, manBounds, gender = g, femaleConfidence = if (g == SharedGender.FEMALE) 0.78f else 0.5f),
                0
            )
            assertEquals("Stabilizer lock must hold MALE across transient noise ($g)", SharedGender.MALE, out.gender)
        }

        // Deeply locked hysteresis (confirmedFrames >= 4) resists single opposing strong outlier
        var state = com.example.shared.SharedGenderTrackState(
            emaFemaleConf = 0.14f,
            latchedGender = SharedGender.MALE,
            hasReliableScore = true,
            confirmedFrames = 5,
            lastClassifiedAtMs = 5000L,
            recentVotes = listOf(SharedGender.MALE, SharedGender.MALE, SharedGender.MALE, SharedGender.MALE, SharedGender.MALE)
        )
        state = SharedGenderHysteresis.resolveGenderWithHysteresis(
            prevState = state,
            femaleConfidence = 0.90f,
            hasModelScore = true,
            viewsConsistent = true,
            nowMs = 5500L,
            headYawDeg = 5f
        )
        assertEquals(SharedGender.MALE, state.latchedGender)
    }

    @Test
    fun sharedMotionTrackerSubframeTransformCompensatesInferenceLatencyWithoutSnapBack() {
        val tracker = SharedMotionTracker(
            maxMissedFrames = 14,
            holdGracePeriodMs = 1800L,
            strictExpirationTtlMs = 1800L
        )
        // Frame 1 captured at t = 1000ms
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.20f, 0.25f, 0.30f, 0.45f)),
            nowElapsedMs = 1000L,
            nowElapsedNanos = 1_000_000_000L
        )
        // Frame 2 captured at t = 1030ms (moving right +0.035 and growing closer in width/height)
        tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.23f, 0.25f, 0.34f, 0.47f)),
            nowElapsedMs = 1030L,
            nowElapsedNanos = 1_030_000_000L
        )

        // Overlay renders at t = 1100ms, anchored strictly to capture time T_capture = 1030ms (70ms latency)
        val atDisplay0 = tracker.subframeTransformSinceNanos(
            anchorElapsedNanos = 1_030_000_000L,
            nowElapsedNanos = 1_100_000_000L
        )
        assertTrue("Expected positive latency-compensated dxNorm at 70ms, got ${atDisplay0.dxNorm}", atDisplay0.dxNorm > 0.03f)
        assertTrue("Expected positive zoom scaleX > 1.0, got ${atDisplay0.scaleX}", atDisplay0.scaleX > 1.0f)

        // Subsequent VSync frames at 1120ms and 1140ms advance monotonically with zero snap-back
        val atDisplay1 = tracker.subframeTransformSinceNanos(
            anchorElapsedNanos = 1_030_000_000L,
            nowElapsedNanos = 1_120_000_000L
        )
        val atDisplay2 = tracker.subframeTransformSinceNanos(
            anchorElapsedNanos = 1_030_000_000L,
            nowElapsedNanos = 1_140_000_000L
        )
        assertTrue("Monotonic forward chase expected (${atDisplay1.dxNorm} > ${atDisplay0.dxNorm})", atDisplay1.dxNorm > atDisplay0.dxNorm)
        assertTrue("Monotonic forward chase expected (${atDisplay2.dxNorm} > ${atDisplay1.dxNorm})", atDisplay2.dxNorm > atDisplay1.dxNorm)
    }

    @Test
    fun temporalGenderStabilizerMaintainsIdentityAcrossContinuousMovementWithoutTrackingId() {
        val stabilizer = SharedTemporalGenderStabilizer(historySize = 5)
        // Confirm FEMALE across steps 0..4 while moving continuously >25% of frame width without trackingId
        for (step in 0..4) {
            val left = 0.10f + step * 0.03f
            val out = stabilizer.stabilize(
                SharedFaceCandidate(
                    trackingId = null,
                    bounds = NormRect(left, 0.20f, left + 0.12f, 0.42f),
                    gender = SharedGender.FEMALE,
                    femaleConfidence = 0.91f
                ),
                indexFallback = 0
            )
            assertEquals(SharedGender.FEMALE, out.gender)
        }
        // Steps 5..8 continue moving past multiple spatial bucket boundaries with transient UNKNOWN/noisy frame
        for (step in 5..8) {
            val left = 0.10f + step * 0.03f
            val rawGender = if (step == 6) SharedGender.MALE else SharedGender.UNKNOWN
            val rawConf = if (step == 6) 0.22f else 0.50f
            val out = stabilizer.stabilize(
                SharedFaceCandidate(
                    trackingId = null,
                    bounds = NormRect(left, 0.20f, left + 0.12f, 0.42f),
                    gender = rawGender,
                    femaleConfidence = rawConf
                ),
                indexFallback = 0
            )
            assertEquals(
                "Null-trackingId person moving smoothly across frame must keep FEMALE lock at step $step",
                SharedGender.FEMALE,
                out.gender
            )
        }
    }

    @Test
    fun contextualSceneDiffDoesNotTriggerFalseSceneCutOnGentleExposureOrCameraPan() {
        val detector = SharedSceneChangeDetector(staticThreshold = 3.5f, sceneCutThreshold = 26.0f)
        val g = 12
        val total = g * g
        val base = com.example.shared.SharedContextualSignature(
            gridSize = g,
            luma = IntArray(total) { 128 },
            chromaRG = IntArray(total) { 10 },
            chromaBY = IntArray(total) { -6 }
        )
        detector.analyzeContextualDiff(base, emptyList())

        // Mild global exposure/white-balance drift (< 1.25 * 26 = 32.5) must NOT trigger SCENE_CUT
        val wbShift = com.example.shared.SharedContextualSignature(
            gridSize = g,
            luma = IntArray(total) { 134 },
            chromaRG = IntArray(total) { 29 },
            chromaBY = IntArray(total) { 12 }
        )
        val diff = detector.analyzeContextualDiff(wbShift, emptyList())
        assertTrue(
            "Gentle exposure/white-balance shift must not wipe tracks with SCENE_CUT, got ${diff.changeType}",
            diff.changeType != SharedSceneChange.SCENE_CUT
        )
    }
}

