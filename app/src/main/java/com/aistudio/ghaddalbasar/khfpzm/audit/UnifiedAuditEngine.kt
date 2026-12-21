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
    val childScore: Float,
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
 * عقد التدقيق الموحّد:
 * - قرار غير متناظر يفضّل ثبات المرأة ولا يسمح لفلتر الأطفال بإسقاط هدف مؤكد.
 * - الصوت إشارة داعمة فقط (لا يملك صلاحية الفيتو أو الإيقاف).
 * - لا يوجد سقف لعدد الأهداف المطابقة في نفس الإطار.
 */
class UnifiedAuditEngine(
    private val persistenceMs: Long = 1800L,
    private val motionAlpha: Float = 0.72f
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
            val audioCue = when (selectedGender) {
                TargetGender.WOMEN -> (signal.voiceFemaleScore ?: 0f) >= 0.55f
                TargetGender.MEN -> (signal.voiceMaleScore ?: 0f) >= 0.55f
            }
            val targetScore = when (selectedGender) {
                TargetGender.WOMEN -> signal.femaleVisualScore + if (audioCue) 0.12f else 0f
                TargetGender.MEN -> signal.maleVisualScore + if (audioCue) 0.12f else 0f
            }
            val oppositeScore = when (selectedGender) {
                TargetGender.WOMEN -> signal.maleVisualScore
                TargetGender.MEN -> signal.femaleVisualScore
            }

            // عتبات غير متناظرة: قبول أوسع للمرأة، واستبعاد أشد للمخالف
            val acceptThreshold = acceptThresholdFor(selectedGender)

            // استبعاد الطفل لا يُطبَّق إذا كان الهدف يملك قفل جلسة نشطاً أو إشارة واضحة للفئة المطلوبة
            val hardChildBlock = isHardChildBlocked(
                childExclusionScore = signal.childScore,
                targetAcceptanceScore = targetScore,
                selectedGender = selectedGender,
                hasActiveSessionLock = existing != null
            )
            val isOppositeGender = oppositeScore >= 0.82f && targetScore < acceptThreshold && existing == null
            val isEligible = (existing != null) || (!hardChildBlock && !isOppositeGender && targetScore >= acceptThreshold)

            if (isEligible) {
                val prevBounds = existing?.bounds ?: signal.bounds
                val dtSec = max(0.001f, (nowMs - (existing?.lastSeenMs ?: nowMs)) / 1000f)
                val vx = (signal.bounds.centerX() - prevBounds.centerX()) / dtSec
                val vy = (signal.bounds.centerY() - prevBounds.centerY()) / dtSec
                val smoothed = RectF(
                    lerp(prevBounds.left, signal.bounds.left, motionAlpha),
                    lerp(prevBounds.top, signal.bounds.top, motionAlpha),
                    lerp(prevBounds.right, signal.bounds.right, motionAlpha),
                    lerp(prevBounds.bottom, signal.bounds.bottom, motionAlpha)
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
        }

        // إبقاء القفل فقط ضمن فترة Grace القصيرة عند الغياب الفعلي، دون سقف زمني يقطع الدقيقة
        val iterator = locks.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val target = entry.value
            if (!seenIds.contains(target.trackId) && (nowMs - target.lastSeenMs) > persistenceMs) {
                iterator.remove()
            }
        }

        return locks.values.toList()
    }

    @Synchronized
    fun hasActiveLock(trackId: String): Boolean = locks.containsKey(trackId)

    @Synchronized
    fun clear() = locks.clear()

    private fun lerp(start: Float, end: Float, alpha: Float): Float {
        val a = max(0f, min(1f, alpha))
        return start + (end - start) * a
    }

    companion object {
        const val CHILD_HARD_REJECT_SCORE = 0.88f
        const val CHILD_BYPASS_MARGIN = 0.22f
        const val WOMEN_ACCEPT_THRESHOLD = 0.34f
        const val MEN_ACCEPT_THRESHOLD = 0.48f

        fun acceptThresholdFor(selectedGender: TargetGender): Float = when (selectedGender) {
            TargetGender.WOMEN -> WOMEN_ACCEPT_THRESHOLD
            TargetGender.MEN -> MEN_ACCEPT_THRESHOLD
        }

        /**
         * Female-First Before Child-Reject:
         * - Never applies child/uncertainty rejection if the target holds an active SessionLock.
         * - Decouples [childExclusionScore] from [targetAcceptanceScore] with asymmetric thresholds:
         *   for WOMEN, any target score >= 0.56f (0.34f + 0.22f) bypasses child rejection.
         */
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
