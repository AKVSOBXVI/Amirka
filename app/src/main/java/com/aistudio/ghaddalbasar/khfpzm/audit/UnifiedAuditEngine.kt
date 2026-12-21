package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.RectF
import android.util.Log
import kotlin.math.max
import kotlin.math.min

enum class TargetGender { WOMEN, MEN }
enum class BlurMode { FACE, BODY, EYES }

data class CandidateSignal(
    val trackId: String,
    val bounds: RectF,
    val faceScore: Float,
    val femaleVisualScore: Float,
    val maleVisualScore: Float,
    val beardMustacheScore: Float = 0f,
    val childScore: Float = 0f,
    val voiceFemaleScore: Float? = null,
    val voiceMaleScore: Float? = null,
    val timestampMs: Long
)

data class LockedTarget(
    val trackId: String,
    val gender: TargetGender,
    val bounds: RectF,
    val velocityX: Float,
    val velocityY: Float,
    val lockedSinceMs: Long,
    val lastSeenMs: Long,
    val audioBoosted: Boolean
)

data class AuditOutput(
    val activeTargets: List<LockedTarget>,
    val vetoedTrackIds: Set<String>
)

/**
 * محرك تدقيق وربط صارم بالملي ثانية:
 * - فيتو فوري يزيل الهدف المخالف من locks ومن vetoedTrackIds ليحذفه الـ Renderer فوراً.
 * - قفل مستمر طوال وجود الهدف المطابق دون إسقاط دوري.
 * - تنبؤ حركي بالملي ثانية لتقليل تأخر العين.
 */
class UnifiedAuditEngine(
    private val gracePeriodMs: Long = 2600L,
    private val motionAlpha: Float = 0.88f,
    private val lookaheadSec: Float = 0.032f
) {
    private val locks = LinkedHashMap<String, LockedTarget>()
    private var lastLogSignature: String? = null

    @Synchronized
    fun evaluate(
        candidates: List<CandidateSignal>,
        selectedGender: TargetGender,
        nowMs: Long
    ): AuditOutput {
        val seenIds = HashSet<String>(candidates.size)
        val vetoedNow = LinkedHashSet<String>()

        for (signal in candidates) {
            seenIds.add(signal.trackId)

            val voiceFemale = signal.voiceFemaleScore ?: 0f
            val voiceMale = signal.voiceMaleScore ?: 0f

            val isOppositeVeto = isOppositeGenderVetoed(
                selectedGender = selectedGender,
                femaleVisualScore = signal.femaleVisualScore,
                maleVisualScore = signal.maleVisualScore,
                beardMustacheScore = signal.beardMustacheScore,
                voiceFemaleScore = voiceFemale,
                voiceMaleScore = voiceMale
            )

            if (isOppositeVeto) {
                locks.remove(signal.trackId)
                vetoedNow.add(signal.trackId)
                logDecisionIfChanged(
                    id = signal.trackId,
                    veto = true,
                    female = signal.femaleVisualScore,
                    beard = signal.beardMustacheScore,
                    voiceM = voiceMale,
                    activeCount = locks.size
                )
                continue
            }

            val existing = locks[signal.trackId]
            val audioCue = when (selectedGender) {
                TargetGender.WOMEN -> voiceFemale >= 0.58f && voiceMale < 0.50f
                TargetGender.MEN -> voiceMale >= 0.58f && voiceFemale < 0.50f
            }

            val targetScore = when (selectedGender) {
                TargetGender.WOMEN -> signal.femaleVisualScore + if (audioCue) 0.10f else 0f
                TargetGender.MEN -> signal.maleVisualScore + if (audioCue) 0.10f else 0f
            }

            val acceptThreshold = acceptThresholdFor(selectedGender)

            val childBlock = isHardChildBlocked(
                childExclusionScore = signal.childScore,
                targetAcceptanceScore = targetScore,
                selectedGender = selectedGender,
                hasActiveSessionLock = existing != null
            )

            val passesGate = !childBlock &&
                (targetScore >= acceptThreshold || (existing != null && targetScore >= acceptThreshold - 0.14f))

            if (!passesGate) {
                existing?.let {
                    locks.remove(signal.trackId)
                    vetoedNow.add(signal.trackId)
                }
                continue
            }

            val prevBounds = existing?.bounds ?: signal.bounds
            val dtSec = max(0.001f, (nowMs - (existing?.lastSeenMs ?: nowMs)) / 1000f)
            val vx = ((signal.bounds.centerX() - prevBounds.centerX()) / dtSec) * 0.75f + (existing?.velocityX ?: 0f) * 0.25f
            val vy = ((signal.bounds.centerY() - prevBounds.centerY()) / dtSec) * 0.75f + (existing?.velocityY ?: 0f) * 0.25f

            val predicted = RectF(
                signal.bounds.left + vx * lookaheadSec,
                signal.bounds.top + vy * lookaheadSec,
                signal.bounds.right + vx * lookaheadSec,
                signal.bounds.bottom + vy * lookaheadSec
            )

            val smoothed = RectF(
                lerp(prevBounds.left, predicted.left, motionAlpha),
                lerp(prevBounds.top, predicted.top, motionAlpha),
                lerp(prevBounds.right, predicted.right, motionAlpha),
                lerp(prevBounds.bottom, predicted.bottom, motionAlpha)
            )

            locks[signal.trackId] = LockedTarget(
                trackId = signal.trackId,
                gender = selectedGender,
                bounds = smoothed,
                velocityX = vx,
                velocityY = vy,
                lockedSinceMs = existing?.lockedSinceMs ?: nowMs,
                lastSeenMs = nowMs,
                audioBoosted = (existing?.audioBoosted == true) || audioCue
            )

            logDecisionIfChanged(
                id = signal.trackId,
                veto = false,
                female = signal.femaleVisualScore,
                beard = signal.beardMustacheScore,
                voiceM = voiceMale,
                activeCount = locks.size
            )
        }

        val iterator = locks.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val target = entry.value
            if (!seenIds.contains(target.trackId) && (nowMs - target.lastSeenMs) > gracePeriodMs) {
                vetoedNow.add(target.trackId)
                iterator.remove()
            }
        }

        return AuditOutput(
            activeTargets = locks.values.toList(),
            vetoedTrackIds = vetoedNow
        )
    }

    @Synchronized
    fun evaluateAndPredict(
        candidates: List<CandidateSignal>,
        selectedGender: TargetGender,
        nowMs: Long
    ): AuditOutput {
        val output = evaluate(candidates, selectedGender, nowMs)
        return output.copy(activeTargets = predictAt(nowMs))
    }

    @Synchronized
    fun predictAt(nowMs: Long): List<LockedTarget> {
        return locks.values.map { target ->
            val dtSec = max(0f, (nowMs - target.lastSeenMs) / 1000f)
            val step = min(dtSec, 0.08f)
            val nextBounds = RectF(
                target.bounds.left + target.velocityX * step,
                target.bounds.top + target.velocityY * step,
                target.bounds.right + target.velocityX * step,
                target.bounds.bottom + target.velocityY * step
            )
            target.copy(bounds = nextBounds)
        }
    }

    @Synchronized
    fun predictBoundsAt(nowMs: Long): List<LockedTarget> = predictAt(nowMs)

    @Synchronized
    fun hasActiveLock(trackId: String): Boolean = locks.containsKey(trackId)

    @Synchronized
    fun vetoTrack(trackId: String) {
        locks.remove(trackId)
    }

    @Synchronized
    fun evictTrack(trackId: String) {
        vetoTrack(trackId)
    }

    @Synchronized
    fun clear() = locks.clear()

    private fun logDecisionIfChanged(
        id: String,
        veto: Boolean,
        female: Float,
        beard: Float,
        voiceM: Float,
        activeCount: Int
    ) {
        val sig = "$id|$veto|${(female * 10).toInt()}|${(beard * 10).toInt()}|${(voiceM * 10).toInt()}|$activeCount"
        if (sig != lastLogSignature) {
            lastLogSignature = sig
            Log.d(
                "GhaddAudit",
                "id=$id veto=$veto f=${"%.2f".format(female)} b=${"%.2f".format(beard)} vm=${"%.2f".format(voiceM)} n=$activeCount"
            )
        }
    }

    private fun lerp(start: Float, end: Float, alpha: Float): Float {
        val a = max(0f, min(1f, alpha))
        return start + (end - start) * a
    }

    companion object {
        const val CHILD_HARD_REJECT_SCORE = 0.88f
        const val CHILD_BYPASS_MARGIN = 0.24f
        const val WOMEN_ACCEPT_THRESHOLD = 0.42f
        const val MEN_ACCEPT_THRESHOLD = 0.54f
        const val BEARD_MUSTACHE_VETO_SCORE = 0.40f

        fun acceptThresholdFor(selectedGender: TargetGender): Float = when (selectedGender) {
            TargetGender.WOMEN -> WOMEN_ACCEPT_THRESHOLD
            TargetGender.MEN -> MEN_ACCEPT_THRESHOLD
        }

        fun isOppositeGenderVetoed(
            selectedGender: TargetGender,
            femaleVisualScore: Float,
            maleVisualScore: Float,
            beardMustacheScore: Float = 0f,
            voiceFemaleScore: Float = 0f,
            voiceMaleScore: Float = 0f
        ): Boolean = when (selectedGender) {
            TargetGender.WOMEN -> {
                val maleVisual = maleVisualScore >= 0.58f
                val facialHair = beardMustacheScore >= BEARD_MUSTACHE_VETO_SCORE
                val maleVoice = voiceMaleScore >= 0.62f && femaleVisualScore < 0.70f
                (maleVisual || facialHair || maleVoice) && femaleVisualScore < 0.76f
            }
            TargetGender.MEN -> {
                val femaleVisual = femaleVisualScore >= 0.62f
                val femaleVoice = voiceFemaleScore >= 0.68f && maleVisualScore < 0.70f
                (femaleVisual || femaleVoice) && maleVisualScore < 0.76f
            }
        }

        fun isHardChildBlocked(
            childExclusionScore: Float,
            targetAcceptanceScore: Float,
            selectedGender: TargetGender,
            hasActiveSessionLock: Boolean
        ): Boolean {
            if (hasActiveSessionLock) return false
            val acceptThreshold = acceptThresholdFor(selectedGender)
            return childExclusionScore >= CHILD_HARD_REJECT_SCORE &&
                targetAcceptanceScore < (acceptThreshold + CHILD_BYPASS_MARGIN)
        }
    }
}
