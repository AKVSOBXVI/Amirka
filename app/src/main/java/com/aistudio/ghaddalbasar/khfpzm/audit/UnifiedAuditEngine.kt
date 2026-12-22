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
 * محرك تدقيق صارم وقفل جلسة دائم بدون سجلات تشخيصية أو تعارض مع الـ Renderer:
 * - يستبعد الفئة المعاكسة (اللحية/الشوارب أو الصوت الذكوري الموثّق مع ملامح غير أنثوية) عند الدخول للقفل.
 * - يمنع فلتر الأطفال من إسقاط امرأة مطابقة أو هدف مقفول (Female-First).
 * - يُبقي القفل دائماً طوال وجود الهدف دون أي مؤقت إسقاط دوري، ولا يحذفه إلا بعد غياب فعلي يتجاوز gracePeriodMs.
 */
class UnifiedAuditEngine(
    private val gracePeriodMs: Long = 2600L,
    private val motionAlpha: Float = 0.88f,
    private val lookaheadSec: Float = 0.032f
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

            // Strict Zero-Leak entry gate for unlocked candidates:
            // never blocks an already-locked woman due to transient lighting, angle, or background voiceover.
            if (existing == null) {
                val blockedAsOpposite = isOppositeEntryBlocked(
                    selectedGender = selectedGender,
                    femaleVisualScore = signal.femaleVisualScore,
                    maleVisualScore = signal.maleVisualScore,
                    beardMustacheScore = signal.beardMustacheScore,
                    voiceFemaleScore = voiceFemale,
                    voiceMaleScore = voiceMale
                )
                if (blockedAsOpposite) continue
            }

            val isBorderlineVisual = when (selectedGender) {
                TargetGender.WOMEN -> signal.femaleVisualScore in 0.34f..0.63f
                TargetGender.MEN -> signal.maleVisualScore in 0.44f..0.63f
            }
            val audioCue = isBorderlineVisual && when (selectedGender) {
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

            val passesGate = !childBlock && (existing != null || targetScore >= acceptThreshold)
            if (!passesGate) continue

            val prevBounds = existing?.bounds ?: signal.bounds
            val centerDx = kotlin.math.abs(signal.bounds.centerX() - prevBounds.centerX())
            val centerDy = kotlin.math.abs(signal.bounds.centerY() - prevBounds.centerY())
            val widthDelta = kotlin.math.abs(signal.bounds.width() - prevBounds.width())
            val heightDelta = kotlin.math.abs(signal.bounds.height() - prevBounds.height())
            val isStationary = existing != null &&
                centerDx < STATIONARY_CENTER_DELTA &&
                centerDy < STATIONARY_CENTER_DELTA &&
                widthDelta < STATIONARY_SIZE_DELTA &&
                heightDelta < STATIONARY_SIZE_DELTA

            val nextBounds: RectF
            val vx: Float
            val vy: Float
            if (isStationary) {
                nextBounds = RectF(prevBounds)
                vx = 0f
                vy = 0f
            } else {
                val dtSec = max(0.001f, (nowMs - (existing?.lastSeenMs ?: nowMs)) / 1000f)
                val rawVx = (signal.bounds.centerX() - prevBounds.centerX()) / dtSec
                val rawVy = (signal.bounds.centerY() - prevBounds.centerY()) / dtSec
                val prevVx = existing?.velocityX ?: 0f
                val prevVy = existing?.velocityY ?: 0f
                vx = if (prevVx * rawVx < 0f) rawVx else rawVx * 0.78f + prevVx * 0.22f
                vy = if (prevVy * rawVy < 0f) rawVy else rawVy * 0.78f + prevVy * 0.22f

                val predicted = RectF(
                    signal.bounds.left + vx * lookaheadSec,
                    signal.bounds.top + vy * lookaheadSec,
                    signal.bounds.right + vx * lookaheadSec,
                    signal.bounds.bottom + vy * lookaheadSec
                )

                nextBounds = RectF(
                    lerp(prevBounds.left, predicted.left, motionAlpha),
                    lerp(prevBounds.top, predicted.top, motionAlpha),
                    lerp(prevBounds.right, predicted.right, motionAlpha),
                    lerp(prevBounds.bottom, predicted.bottom, motionAlpha)
                )
            }

            locks[signal.trackId] = LockedTarget(
                trackId = signal.trackId,
                gender = selectedGender,
                bounds = nextBounds,
                velocityX = vx,
                velocityY = vy,
                lockedSinceMs = existing?.lockedSinceMs ?: nowMs,
                lastSeenMs = nowMs,
                audioBoosted = (existing?.audioBoosted == true) || audioCue
            )
        }

        val iterator = locks.entries.iterator()
        while (iterator.hasNext()) {
            val target = iterator.next().value
            if (!seenIds.contains(target.trackId) && (nowMs - target.lastSeenMs) > gracePeriodMs) {
                iterator.remove()
            }
        }

        return locks.values.toList()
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
        const val BEARD_MUSTACHE_ENTRY_BLOCK = 0.40f
        const val STATIONARY_CENTER_DELTA = 0.004f
        const val STATIONARY_SIZE_DELTA = 0.006f

        fun acceptThresholdFor(selectedGender: TargetGender): Float = when (selectedGender) {
            TargetGender.WOMEN -> WOMEN_ACCEPT_THRESHOLD
            TargetGender.MEN -> MEN_ACCEPT_THRESHOLD
        }

        fun isOppositeEntryBlocked(
            selectedGender: TargetGender,
            femaleVisualScore: Float,
            maleVisualScore: Float,
            beardMustacheScore: Float = 0f,
            voiceFemaleScore: Float = 0f,
            voiceMaleScore: Float = 0f
        ): Boolean = when (selectedGender) {
            TargetGender.WOMEN -> {
                val maleVisual = maleVisualScore >= 0.62f && femaleVisualScore < 0.70f
                val facialHair = beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK && femaleVisualScore < 0.78f
                // Secondary audio only assists borderline visual scores; never drops a clear visual woman (>= 0.64f).
                val beardAndVoice = beardMustacheScore >= 0.30f && voiceMaleScore >= 0.62f && femaleVisualScore < 0.64f
                maleVisual || facialHair || beardAndVoice
            }
            TargetGender.MEN -> {
                val femaleVisual = femaleVisualScore >= 0.65f && maleVisualScore < 0.70f
                // Secondary audio only assists borderline visual scores; never drops a clear visual man (>= 0.60f).
                val femaleVisualAndVoice = femaleVisualScore >= 0.56f && voiceFemaleScore >= 0.65f && maleVisualScore < 0.60f
                femaleVisual || femaleVisualAndVoice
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
