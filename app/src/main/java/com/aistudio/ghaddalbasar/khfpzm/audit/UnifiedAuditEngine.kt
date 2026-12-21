package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.RectF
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

/**
 * محرك تدقيق صارم ومستمر بالملي ثانية:
 * - فيتو فوري ضد الفئة المعاكسة (بما في ذلك اللحية/الشوارب والصوت الذكوري في وضع النساء).
 * - قفل مستمر بدون تقطيع طالما الهدف يطابق الفئة ويظهر في المشهد.
 * - تنبؤ حركي بالملي ثانية لتقليل تأخر العين.
 */
class UnifiedAuditEngine(
    private val gracePeriodMs: Long = 2600L,
    private val motionAlpha: Float = 0.86f,
    private val lookaheadSec: Float = 0.035f
) {
    private val locks = LinkedHashMap<String, LockedTarget>()

    @Synchronized
    fun evaluate(
        candidates: List<CandidateSignal>,
        selectedGender: TargetGender,
        nowMs: Long
    ): List<LockedTarget> {
        val seenIds = HashSet<String>(candidates.size)

        for (signal in candidates) {
            seenIds.add(signal.trackId)

            val existing = locks[signal.trackId]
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
                continue
            }

            val audioCue = when (selectedGender) {
                TargetGender.WOMEN -> voiceFemale >= 0.58f && voiceMale < 0.50f
                TargetGender.MEN -> voiceMale >= 0.58f && voiceFemale < 0.50f
            }

            val targetScore = when (selectedGender) {
                TargetGender.WOMEN -> signal.femaleVisualScore + if (audioCue) 0.10f else 0f
                TargetGender.MEN -> signal.maleVisualScore + if (audioCue) 0.10f else 0f
            }

            val acceptThreshold = acceptThresholdFor(selectedGender)

            val isChildBlocked = isHardChildBlocked(
                childExclusionScore = signal.childScore,
                targetAcceptanceScore = targetScore,
                selectedGender = selectedGender,
                hasActiveSessionLock = existing != null
            )

            val passesGate = !isChildBlocked &&
                (targetScore >= acceptThreshold || (existing != null && targetScore >= acceptThreshold - 0.14f))
            if (!passesGate) {
                continue
            }

            val prevBounds = existing?.bounds ?: signal.bounds
            val dtSec = max(0.001f, (nowMs - (existing?.lastSeenMs ?: nowMs)) / 1000f)
            val vx = ((signal.bounds.centerX() - prevBounds.centerX()) / dtSec) * 0.7f + (existing?.velocityX ?: 0f) * 0.3f
            val vy = ((signal.bounds.centerY() - prevBounds.centerY()) / dtSec) * 0.7f + (existing?.velocityY ?: 0f) * 0.3f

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
        }

        // إزالة الأهداف التي غابت فعلياً بعد فترة سماح قصيرة فقط
        val iterator = locks.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val target = entry.value
            if (!seenIds.contains(target.trackId) && (nowMs - target.lastSeenMs) > gracePeriodMs) {
                iterator.remove()
            }
        }

        return locks.values.toList()
    }

    @Synchronized
    fun predictBoundsAt(nowMs: Long): List<LockedTarget> {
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
    fun hasActiveLock(trackId: String): Boolean = locks.containsKey(trackId)

    @Synchronized
    fun evictTrack(trackId: String) {
        locks.remove(trackId)
    }

    @Synchronized
    fun clear() = locks.clear()

    private fun lerp(start: Float, end: Float, alpha: Float): Float {
        val a = max(0f, min(1f, alpha))
        return start + (end - start) * a
    }

    companion object {
        const val CHILD_HARD_REJECT_SCORE = 0.88f
        const val CHILD_BYPASS_MARGIN = 0.24f
        const val WOMEN_ACCEPT_THRESHOLD = 0.42f
        const val MEN_ACCEPT_THRESHOLD = 0.54f
        const val BEARD_MUSTACHE_VETO_SCORE = 0.45f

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
                val maleBodyOrFace = maleVisualScore >= 0.62f
                val facialHair = beardMustacheScore >= BEARD_MUSTACHE_VETO_SCORE
                val maleVoice = voiceMaleScore >= 0.68f && femaleVisualScore < 0.65f
                (maleBodyOrFace || facialHair || maleVoice) && femaleVisualScore < 0.72f
            }
            TargetGender.MEN -> {
                val femaleDominant = femaleVisualScore >= 0.65f
                val femaleVoice = voiceFemaleScore >= 0.72f && maleVisualScore < 0.65f
                (femaleDominant || femaleVoice) && maleVisualScore < 0.72f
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
