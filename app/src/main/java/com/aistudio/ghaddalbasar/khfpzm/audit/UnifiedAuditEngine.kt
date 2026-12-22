package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.RectF
import kotlin.math.abs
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
    val timestampMs: Long,
    val bodyBox: RectF? = null,
    val isRevealingClothing: Boolean = false
)

data class LockedTarget(
    val trackId: String,
    val gender: TargetGender,
    val bounds: RectF,
    val velocityX: Float,
    val velocityY: Float,
    val lockedSinceMs: Long,
    val lastSeenMs: Long,
    val audioBoosted: Boolean,
    val effectiveMode: BlurMode = BlurMode.FACE,
    val isFemaleLingerieOverride: Boolean = false
)

/**
 * محرك التدقيق الموحّد الأساسي لتطبيق غض البصر:
 * - يستبعد الفئة المعاكسة (اللحية/الشوارب أو الصوت الذكوري الموثّق مع ملامح غير أنثوية) عند الدخول للقفل.
 * - يمنع فلتر الأطفال من إسقاط امرأة مطابقة أو هدف مقفول (Female-First).
 * - قاعدة إلزامية: حتى في وضع الرجال (MEN)، إذا ظهرت امرأة بملابس داخلية أو كاشفة يُصعَّد التمويه فوراً إلى كامل الجسم (BODY).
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

            val isRevealingOverride = isFemaleRevealingOverride(
                isRevealingClothing = signal.isRevealingClothing,
                beardMustacheScore = signal.beardMustacheScore,
                femaleVisualScore = signal.femaleVisualScore,
                maleVisualScore = signal.maleVisualScore,
                hasBodyCoverage = signal.bodyBox != null || signal.bounds.height() > 0f,
                hasFace = signal.faceScore > 0.2f
            )

            // Mandatory rule: even when selectedGender == MEN, a revealing/lingerie female locks immediately in BODY mode.
            if (!isRevealingOverride && existing == null) {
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
            val audioCue = !isRevealingOverride && isBorderlineVisual && when (selectedGender) {
                TargetGender.WOMEN -> voiceFemale >= 0.58f && voiceMale < 0.50f
                TargetGender.MEN -> voiceMale >= 0.58f && voiceFemale < 0.50f
            }

            val targetScore = when {
                isRevealingOverride -> max(signal.femaleVisualScore, 0.95f)
                selectedGender == TargetGender.WOMEN -> signal.femaleVisualScore + if (audioCue) 0.10f else 0f
                else -> signal.maleVisualScore + if (audioCue) 0.10f else 0f
            }

            val acceptThreshold = acceptThresholdFor(selectedGender)
            val childBlock = !isRevealingOverride && isHardChildBlocked(
                childExclusionScore = signal.childScore,
                targetAcceptanceScore = targetScore,
                selectedGender = selectedGender,
                hasActiveSessionLock = existing != null
            )

            val passesGate = isRevealingOverride || (!childBlock && (existing != null || targetScore >= acceptThreshold))
            if (!passesGate) continue

            val effectiveBounds = if (isRevealingOverride) signal.bodyBox ?: signal.bounds else signal.bounds
            val prevBounds = existing?.bounds ?: effectiveBounds
            val centerDx = abs(effectiveBounds.centerX() - prevBounds.centerX())
            val centerDy = abs(effectiveBounds.centerY() - prevBounds.centerY())
            val widthDelta = abs(effectiveBounds.width() - prevBounds.width())
            val heightDelta = abs(effectiveBounds.height() - prevBounds.height())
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
                val rawVx = (effectiveBounds.centerX() - prevBounds.centerX()) / dtSec
                val rawVy = (effectiveBounds.centerY() - prevBounds.centerY()) / dtSec
                val prevVx = existing?.velocityX ?: 0f
                val prevVy = existing?.velocityY ?: 0f
                vx = if (prevVx * rawVx < 0f) rawVx else rawVx * 0.78f + prevVx * 0.22f
                vy = if (prevVy * rawVy < 0f) rawVy else rawVy * 0.78f + prevVy * 0.22f

                val predicted = RectF(
                    effectiveBounds.left + vx * lookaheadSec,
                    effectiveBounds.top + vy * lookaheadSec,
                    effectiveBounds.right + vx * lookaheadSec,
                    effectiveBounds.bottom + vy * lookaheadSec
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
                gender = if (isRevealingOverride) TargetGender.WOMEN else selectedGender,
                bounds = nextBounds,
                velocityX = vx,
                velocityY = vy,
                lockedSinceMs = existing?.lockedSinceMs ?: nowMs,
                lastSeenMs = nowMs,
                audioBoosted = (existing?.audioBoosted == true) || audioCue,
                effectiveMode = if (isRevealingOverride) BlurMode.BODY else (existing?.effectiveMode ?: BlurMode.FACE),
                isFemaleLingerieOverride = isRevealingOverride || (existing?.isFemaleLingerieOverride == true)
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

        /**
         * Mandatory override rule: even when MEN is selected, a woman in lingerie or revealing
         * attire escalates immediately to full BODY blur (never triggered for clear bearded males).
         */
        fun isFemaleRevealingOverride(
            isRevealingClothing: Boolean,
            beardMustacheScore: Float,
            femaleVisualScore: Float,
            maleVisualScore: Float,
            hasBodyCoverage: Boolean = true,
            hasFace: Boolean = true
        ): Boolean {
            if (!isRevealingClothing || !hasBodyCoverage) return false
            if (beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK) return false
            val liftedFemale = max(femaleVisualScore.coerceIn(0f, 1f), 0.72f)
            return maleVisualScore < 0.50f && (liftedFemale >= 0.45f || !hasFace)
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
