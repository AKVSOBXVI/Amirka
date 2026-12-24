package com.example

import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFeatureInput
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.DetectedSex
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.ai.AudioGenderHint
import com.example.ai.AudioGenderHintType
import com.example.ai.AudioVisualFusionEngine
import com.example.domain.model.PersonFilter
import com.example.shared.NormRect
import com.example.shared.SharedMotionTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class TrackingAndAudioContinuityTest {

    @Test
    fun stationaryTargetRemainsContinuouslyLockedAcross10s60sAnd120s() {
        val engine = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val startMs = 1_000L
        val targetBox = RectF(0.28f, 0.20f, 0.48f, 0.48f)

        var lockedSince = -1L
        var elapsed = 0L
        while (elapsed <= 120_000L) {
            val now = startMs + elapsed
            val locks = engine.evaluate(
                candidates = listOf(
                    CandidateSignal(
                        trackId = "stationary_w",
                        bounds = RectF(targetBox),
                        faceScore = 1f,
                        femaleVisualScore = 0.86f,
                        maleVisualScore = 0.14f,
                        timestampMs = now
                    )
                ),
                selectedGender = TargetGender.WOMEN,
                nowMs = now
            )
            assertEquals("Expected continuous lock at ${elapsed}ms", 1, locks.size)
            val lock = locks.single()
            assertEquals("stationary_w", lock.trackId)
            if (lockedSince < 0L) lockedSince = lock.lockedSinceMs
            assertEquals(lockedSince, lock.lockedSinceMs)
            elapsed += 1_000L
        }
    }

    @Test
    fun movingTargetMaintainsTrackIdAndClampedPredictions() {
        val engine = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val frame1 = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "mover_1",
                    bounds = RectF(0.75f, 0.22f, 0.94f, 0.46f),
                    faceScore = 1f,
                    femaleVisualScore = 0.88f,
                    maleVisualScore = 0.12f,
                    timestampMs = 1_000L
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1_000L
        )
        val frame2 = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "mover_1",
                    bounds = RectF(0.84f, 0.22f, 1.00f, 0.46f),
                    faceScore = 1f,
                    femaleVisualScore = 0.87f,
                    maleVisualScore = 0.13f,
                    timestampMs = 1_080L
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1_080L
        )
        assertEquals("mover_1", frame1.single().trackId)
        assertEquals("mover_1", frame2.single().trackId)
        assertTrue(frame2.single().velocityX > 0f)

        val predicted = engine.predictAt(nowMs = 1_160L).single().bounds
        assertTrue(predicted.left in 0f..1f)
        assertTrue(predicted.top in 0f..1f)
        assertTrue(predicted.right in 0f..1f)
        assertTrue(predicted.bottom in 0f..1f)
    }

    @Test
    fun briefDisappearanceAndReappearanceReassociatesTrackIdInMotionTrackerAndAuditEngine() {
        val tracker = SharedMotionTracker()
        val initial = NormRect(0.30f, 0.20f, 0.50f, 0.48f)
        val firstRes = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(initial),
            nowElapsedMs = 1_000L,
            antiFlickerGraceMs = 300L,
            occlusionGraceMs = 300L
        )
        val originalId = firstRes.tracks.single().trackId

        // Expire temporary hold (> 300ms) so the track moves into recentlyExpiredTracks.
        val expiredRes = tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 1_600L,
            antiFlickerGraceMs = 300L,
            occlusionGraceMs = 300L
        )
        assertTrue(expiredRes.tracks.isEmpty())

        // Reappear nearby within 5s -> must reclaim originalId.
        val returnedRes = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.33f, 0.21f, 0.53f, 0.49f)),
            nowElapsedMs = 2_400L,
            antiFlickerGraceMs = 300L,
            occlusionGraceMs = 300L
        )
        assertEquals(1, returnedRes.tracks.size)
        assertEquals(originalId, returnedRes.tracks.single().trackId)
        assertTrue(returnedRes.tracks.single().isLocked)

        // Evicted track IDs must NOT be reclaimed.
        tracker.evictTracksByIds(setOf(originalId))
        val afterEviction = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.33f, 0.21f, 0.53f, 0.49f)),
            nowElapsedMs = 2_500L,
            antiFlickerGraceMs = 300L,
            occlusionGraceMs = 300L
        )
        assertNotEquals(originalId, afterEviction.tracks.single().trackId)

        // Evicting via overlap also clears recentlyExpiredTracks.
        val secondId = afterEviction.tracks.single().trackId
        tracker.updateWithPersistence(
            detectedNormalizedBounds = emptyList(),
            nowElapsedMs = 3_200L,
            antiFlickerGraceMs = 300L,
            occlusionGraceMs = 300L
        )
        tracker.evictTracksOverlapping(listOf(NormRect(0.32f, 0.20f, 0.54f, 0.50f)))
        val afterOverlapEvict = tracker.updateWithPersistence(
            detectedNormalizedBounds = listOf(NormRect(0.33f, 0.21f, 0.53f, 0.49f)),
            nowElapsedMs = 3_400L,
            antiFlickerGraceMs = 300L,
            occlusionGraceMs = 300L
        )
        assertNotEquals(secondId, afterOverlapEvict.tracks.single().trackId)

        // UnifiedAuditEngine re-associates new detector ID onto missed lock and preserves metadata.
        val audit = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val initialLocks = audit.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "ml_100",
                    bounds = RectF(0.25f, 0.18f, 0.45f, 0.45f),
                    faceScore = 1f,
                    femaleVisualScore = 0.90f,
                    maleVisualScore = 0.10f,
                    timestampMs = 5_000L,
                    bodyBox = RectF(0.20f, 0.18f, 0.50f, 0.90f),
                    isRevealingClothing = true
                )
            ),
            selectedGender = TargetGender.MEN,
            nowMs = 5_000L
        )
        assertEquals(1, initialLocks.size)
        val lockStart = initialLocks.single().lockedSinceMs

        // Temporarily absent.
        val held = audit.evaluate(emptyList(), TargetGender.MEN, nowMs = 6_200L)
        assertEquals(1, held.size)

        // Returns with a brand new detector ID near predicted position.
        val reacquired = audit.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "ml_205",
                    bounds = RectF(0.27f, 0.19f, 0.47f, 0.46f),
                    faceScore = 1f,
                    femaleVisualScore = 0.89f,
                    maleVisualScore = 0.11f,
                    timestampMs = 6_800L,
                    bodyBox = RectF(0.22f, 0.19f, 0.52f, 0.91f),
                    isRevealingClothing = false
                )
            ),
            selectedGender = TargetGender.MEN,
            nowMs = 6_800L
        )
        assertEquals(1, reacquired.size)
        assertEquals("ml_205", reacquired.single().trackId)
        assertEquals(lockStart, reacquired.single().lockedSinceMs)
        assertTrue(reacquired.single().isFemaleLingerieOverride)
        assertEquals(BlurMode.BODY, reacquired.single().effectiveMode)
    }

    @Test
    fun multiPersonSceneKeepsIndependentTrackIdsAndExcludesBystander() {
        val engine = UnifiedAuditEngine(gracePeriodMs = 2600L)
        val locks = engine.evaluate(
            candidates = listOf(
                CandidateSignal(
                    trackId = "woman_a",
                    bounds = RectF(0.08f, 0.20f, 0.24f, 0.46f),
                    faceScore = 1f,
                    femaleVisualScore = 0.88f,
                    maleVisualScore = 0.12f,
                    timestampMs = 1_000L
                ),
                CandidateSignal(
                    trackId = "man_bystander",
                    bounds = RectF(0.42f, 0.20f, 0.58f, 0.46f),
                    faceScore = 1f,
                    femaleVisualScore = 0.10f,
                    maleVisualScore = 0.90f,
                    beardMustacheScore = 0.70f,
                    timestampMs = 1_000L
                ),
                CandidateSignal(
                    trackId = "woman_b",
                    bounds = RectF(0.74f, 0.22f, 0.90f, 0.48f),
                    faceScore = 1f,
                    femaleVisualScore = 0.84f,
                    maleVisualScore = 0.16f,
                    timestampMs = 1_000L
                )
            ),
            selectedGender = TargetGender.WOMEN,
            nowMs = 1_000L
        )
        val ids = locks.map { it.trackId }.toSet()
        assertEquals(setOf("woman_a", "woman_b"), ids)
        assertFalse(ids.contains("man_bystander"))
    }

    @Test
    fun conflictingOrSilentAudioNeverCancelsVisualBlurAndBoostIsLowWeight() {
        val maleVoice = AudioGenderHint(
            type = AudioGenderHintType.LIKELY_MALE,
            f0Hz = 115f,
            confidence = 0.95f,
            isSpeechActive = true,
            timestampMs = 2_000L
        )
        val femaleVoice = AudioGenderHint(
            type = AudioGenderHintType.LIKELY_FEMALE,
            f0Hz = 225f,
            confidence = 0.95f,
            isSpeechActive = true,
            timestampMs = 2_000L
        )

        // Male voice on visual woman under WOMEN_ONLY must not reduce score or dampen.
        val womanVsMaleVoice = AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.78f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = maleVoice,
            nowMs = 2_000L
        )
        assertEquals(0.78f, womanVsMaleVoice.boostedFemaleConf, 0.0001f)
        assertFalse(womanVsMaleVoice.audioConflictDampened)
        assertEquals(0f, womanVsMaleVoice.appliedBoostDelta, 0.0001f)

        // Female voice on visual man under MEN_ONLY must not increase female score or dampen.
        val manVsFemaleVoice = AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.22f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.MEN_ONLY,
            audioHint = femaleVoice,
            nowMs = 2_000L
        )
        assertEquals(0.22f, manVsFemaleVoice.boostedFemaleConf, 0.0001f)
        assertFalse(manVsFemaleVoice.audioConflictDampened)
        assertEquals(0f, manVsFemaleVoice.appliedBoostDelta, 0.0001f)

        // Silent / unknown audio leaves visual score unchanged.
        val silent = AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.74f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = AudioGenderHint.NONE,
            nowMs = 2_000L
        )
        assertEquals(0.74f, silent.boostedFemaleConf, 0.0001f)

        // Matching voice provides strictly low-weight boost <= MAX_AUDIO_BOOST (0.08f).
        val matchingBoost = AudioVisualFusionEngine.fuse(
            visualFemaleConf = 0.65f,
            hasVisualModelScore = true,
            isHuman = true,
            personFilter = PersonFilter.WOMEN_ONLY,
            audioHint = femaleVoice,
            nowMs = 2_000L
        )
        assertTrue(matchingBoost.audioConfirmedMatch)
        assertTrue(matchingBoost.appliedBoostDelta > 0f)
        assertTrue(matchingBoost.appliedBoostDelta <= AudioVisualFusionEngine.MAX_AUDIO_BOOST + 0.0001f)
    }

    @Test
    fun revealingOverrideIgnoresFilterAndOpposingAudioAndUncertainTriggersPreBlur() {
        val revealingOverride = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "override_any",
                faceBox = RectF(0.30f, 0.15f, 0.48f, 0.35f),
                bodyBox = RectF(0.20f, 0.15f, 0.58f, 0.92f),
                beardMustacheScore = 0.03f,
                maleVisualScore = 0.15f,
                femaleVisualScore = 0.85f,
                isRevealingClothing = true,
                secondaryMaleAudio = true
            ),
            selectedGender = TargetGender.MEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertTrue(revealingOverride.isFemaleLingerieOverride)
        assertTrue(revealingOverride.forceBlur)
        assertEquals(BlurMode.BODY, revealingOverride.effectiveMode)

        val uncertain = UnifiedAuditEngine.evaluateFeatureAudit(
            input = AuditFeatureInput(
                trackId = "ambig_1",
                faceBox = RectF(0.35f, 0.20f, 0.52f, 0.42f),
                bodyBox = RectF(0.28f, 0.20f, 0.60f, 0.90f),
                beardMustacheScore = 0.05f,
                maleVisualScore = 0.49f,
                femaleVisualScore = 0.51f,
                skinSmoothnessScore = 0.50f
            ),
            selectedGender = TargetGender.WOMEN,
            selectedMode = BlurMode.FACE,
            hasExistingLock = false
        )
        assertEquals(DetectedSex.UNCERTAIN, uncertain.sex)
        assertTrue(uncertain.forceBlur)
        assertTrue(uncertain.isInstantPreBlur)
    }
}
