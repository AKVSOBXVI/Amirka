package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.PointF
import android.graphics.RectF
import android.util.Log
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class TargetGender { WOMEN, MEN }
enum class BlurMode { FACE, BODY, EYES }
enum class DetectedSex { FEMALE, MALE, UNCERTAIN }

/**
 * المرحلة 1 — المعالجة المسبقة ومحاذاة الوجه (Pre-processing & Alignment):
 * عزل إحداثيات الهدف وحساب زاوية الميلان ومقياس المسافة بين العينين لتقليل أثر الزوايا المائلة.
 */
data class FaceAlignmentSpec(
    val rollAngleDeg: Float,
    val interOcularDistancePx: Float,
    val isolatedFaceCenter: PointF?,
    val isUprightReliable: Boolean,
    val alignmentQuality: Float
)

/**
 * المرحلة 2 — المعالم الهندسية للوجه (Facial Landmarks):
 * قياسات نسبية خفيفة من نقاط ML Kit (المسافة بين العينين، فتحة العين/الحاجب، عرض الوجنتين مقابل خط الفك،
 * تدرج الذقن، وتناسب الوجه).
 */
data class FacialLandmarkFeatures(
    val interOcularRatio: Float,
    val eyeOpeningRatio: Float,
    val browClearanceRatio: Float,
    val jawToCheekRatio: Float,
    val chinTaperRatio: Float,
    val noseToChinRatio: Float,
    val faceAspectRatio: Float,
    val jawlineMaleHint: Float,
    val landmarkFemaleHint: Float,
    val hasRichContour: Boolean
)

/**
 * المرحلة 3 — استخراج الميزات العميقة (Deep Feature Extraction):
 * بصمة رقمية موحّدة (متجه مطبّع بطول L2) تدمج مخرجات LiteRT المحلية وملمس اللحية/الإضاءة
 * والمعالم الهندسية، مع مراعاة الإضاءة المنخفضة، النظارات، تغيّر التعابير، والعمر.
 */
data class DeepFeatureSignature(
    val vector: FloatArray,
    val normalizedVector: FloatArray,
    val fusedFemaleScore: Float,
    val fusedMaleScore: Float,
    val visualReliability: Float,
    val robustnessFactor: Float
)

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

data class AuditFeatureInput(
    val trackId: String,
    val faceBox: RectF?,
    val bodyBox: RectF?,
    val beardMustacheScore: Float = 0f,
    val maleVisualScore: Float,
    val femaleVisualScore: Float,
    val jawlineMaleHint: Float = 0f,
    val bodyFemaleHint: Float = 0f,
    val secondaryMaleAudio: Boolean = false,
    val secondaryFemaleAudio: Boolean = false,
    val isRevealingClothing: Boolean = false,
    val faceContour: List<PointF> = emptyList(),
    val leftEyeCenter: PointF? = null,
    val rightEyeCenter: PointF? = null,
    val noseTip: PointF? = null,
    val mouthCenter: PointF? = null,
    val eyeWidth: Float = 0f,
    val eyeHeight: Float = 0f,
    val headEulerAngleZ: Float = 0f,
    val headEulerAngleY: Float = 0f,
    val lightingAsymmetry: Float = 0f,
    val isLowLight: Boolean = false,
    val hasGlassesHint: Boolean = false,
    val isExpressionShifted: Boolean = false,
    val ageMaturityHint: Float = 0.5f,
    val skinSmoothnessScore: Float = 0.5f,
    val browProminenceMaleHint: Float = 0f,
    val bodyMaleHint: Float = 0f,
    val shoulderToHipRatio: Float? = null,
    val hasExposedLimbs: Boolean = false
)

data class AuditFeatureDecision(
    val sex: DetectedSex,
    val confidence: Float,
    val femaleProbability: Float,
    val maleProbability: Float,
    val isFemaleLingerieOverride: Boolean,
    val forceBlur: Boolean,
    val isInstantPreBlur: Boolean,
    val effectiveMode: BlurMode,
    val blurBox: RectF?,
    val reason: String,
    val alignment: FaceAlignmentSpec,
    val landmarks: FacialLandmarkFeatures,
    val signature: DeepFeatureSignature
)

/**
 * محرك التدقيق الموحّد لتطبيق غض البصر (معتمد حصرياً على إشارات ML Kit / LiteRT المحلية):
 * 1) المعالجة المسبقة والمحاذاة (Pre-processing & Alignment).
 * 2) تحديد المعالم الهندسية للوجه (Facial Landmarks).
 * 3) استخراج الميزات العميقة كمتجه مطبّع (Deep Feature Extraction).
 * 4) التصنيف واتخاذ القرار مع Pre-Blur فوري عند عدم الحسم.
 *
 * قاعدة إلزامية لا تُستثنى:
 * - حتى إذا كان الوضع المختار "رجال" (MEN)، عند رصد امرأة بملابس داخلية أو كاشفة يُصعَّد التمويه فوراً إلى كامل الجسم (BODY).
 * - الملامح البصرية لها الأولوية الكاملة دائماً، والصوت إشارة ثانوية مساندة فقط.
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
            var existing = locks[signal.trackId]
            if (existing == null) {
                val reacquiredKey = findReassociableLockKey(
                    signal = signal,
                    selectedGender = selectedGender,
                    nowMs = nowMs,
                    excludeIds = seenIds
                )
                if (reacquiredKey != null) {
                    existing = locks.remove(reacquiredKey)
                    logAudit(
                        "UnifiedAuditEngine",
                        "TRACK_REASSOCIATED oldTrackId=$reacquiredKey newTrackId=${signal.trackId} override=${existing?.isFemaleLingerieOverride == true}"
                    )
                }
            }
            val voiceFemale = signal.voiceFemaleScore ?: 0f
            val voiceMale = signal.voiceMaleScore ?: 0f

            val wasLingerieOverride = existing?.isFemaleLingerieOverride == true
            val isRevealingOverride = wasLingerieOverride || isRevealingOrNudeOverride(
                isRevealingClothing = signal.isRevealingClothing,
                hasBodyCoverage = signal.bodyBox != null || signal.bounds.height() > 0f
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
            val isStronglyAmbiguous = when (selectedGender) {
                TargetGender.WOMEN -> signal.femaleVisualScore in 0.38f..0.52f && signal.beardMustacheScore < 0.20f
                TargetGender.MEN -> signal.maleVisualScore in 0.44f..0.55f && signal.femaleVisualScore < 0.52f
            }
            val audioWeight = if (isStronglyAmbiguous) MAX_AUDIO_WEIGHT_AMBIGUOUS else MAX_AUDIO_WEIGHT_BALANCED
            val audioCue = !isRevealingOverride && existing == null && isBorderlineVisual && when (selectedGender) {
                TargetGender.WOMEN -> voiceFemale >= 0.58f && voiceMale < 0.50f
                TargetGender.MEN -> voiceMale >= 0.58f && voiceFemale < 0.50f && signal.femaleVisualScore < 0.44f
            }
            val cappedAudioBonus = if (audioCue) {
                (MAX_AUDIO_SCORE_DELTA * (audioWeight / MAX_AUDIO_WEIGHT_AMBIGUOUS)).coerceIn(0f, MAX_AUDIO_SCORE_DELTA)
            } else {
                0f
            }

            val targetScore = when {
                isRevealingOverride -> max(max(signal.femaleVisualScore, signal.maleVisualScore), 0.95f)
                selectedGender == TargetGender.WOMEN -> signal.femaleVisualScore + cappedAudioBonus
                else -> signal.maleVisualScore + cappedAudioBonus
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
                val rawVx = ((effectiveBounds.centerX() - prevBounds.centerX()) / dtSec).coerceIn(-2.5f, 2.5f)
                val rawVy = ((effectiveBounds.centerY() - prevBounds.centerY()) / dtSec).coerceIn(-2.5f, 2.5f)
                val prevVx = existing?.velocityX ?: 0f
                val prevVy = existing?.velocityY ?: 0f
                vx = (if (prevVx * rawVx < 0f) rawVx else rawVx * 0.78f + prevVx * 0.22f).coerceIn(-2.5f, 2.5f)
                vy = (if (prevVy * rawVy < 0f) rawVy else rawVy * 0.78f + prevVy * 0.22f).coerceIn(-2.5f, 2.5f)

                val maxCenterDelta = max(centerDx, centerDy)
                val maxSizeDelta = max(widthDelta, heightDelta)
                // Adaptive smoothing: dampens micro-jitter when nearly still, snaps sharply on fast motion.
                val adaptiveAlpha = when {
                    maxCenterDelta >= 0.035f || maxSizeDelta >= 0.050f -> max(motionAlpha, 0.94f)
                    maxCenterDelta < 0.012f && maxSizeDelta < 0.018f -> (motionAlpha * 0.74f).coerceIn(0.48f, 0.74f)
                    else -> motionAlpha
                }
                val adaptiveLookahead = if (maxCenterDelta < 0.010f) lookaheadSec * 0.5f else lookaheadSec

                val predictedLeft = effectiveBounds.left + vx * adaptiveLookahead
                val predictedTop = effectiveBounds.top + vy * adaptiveLookahead
                val predictedRight = effectiveBounds.right + vx * adaptiveLookahead
                val predictedBottom = effectiveBounds.bottom + vy * adaptiveLookahead
                val isNormalizedSpace = effectiveBounds.right <= 2f && effectiveBounds.bottom <= 2f
                val predicted = if (isNormalizedSpace) {
                    RectF(
                        predictedLeft.coerceIn(0f, 1f),
                        predictedTop.coerceIn(0f, 1f),
                        predictedRight.coerceIn(0f, 1f),
                        predictedBottom.coerceIn(0f, 1f)
                    )
                } else {
                    RectF(predictedLeft, predictedTop, predictedRight, predictedBottom)
                }

                nextBounds = RectF(
                    lerp(prevBounds.left, predicted.left, adaptiveAlpha),
                    lerp(prevBounds.top, predicted.top, adaptiveAlpha),
                    lerp(prevBounds.right, predicted.right, adaptiveAlpha),
                    lerp(prevBounds.bottom, predicted.bottom, adaptiveAlpha)
                )
            }

            val resolvedLockGender = if (isRevealingOverride) {
                when {
                    signal.beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK || signal.maleVisualScore >= 0.65f -> TargetGender.MEN
                    signal.femaleVisualScore >= 0.62f -> TargetGender.WOMEN
                    else -> existing?.gender ?: selectedGender
                }
            } else {
                selectedGender
            }
            locks[signal.trackId] = LockedTarget(
                trackId = signal.trackId,
                gender = resolvedLockGender,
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
            val maxIdleMs = if (target.isFemaleLingerieOverride) {
                max(gracePeriodMs, LOCK_RETENTION_MS)
            } else {
                gracePeriodMs
            }
            if (!seenIds.contains(target.trackId) && (nowMs - target.lastSeenMs) > maxIdleMs) {
                logAudit(
                    "UnifiedAuditEngine",
                    "HOLD_EXPIRED trackId=${target.trackId} selectedCategory=$selectedGender ageMs=${nowMs - target.lastSeenMs}"
                )
                iterator.remove()
            }
        }

        return locks.values.toList()
    }

    private fun findReassociableLockKey(
        signal: CandidateSignal,
        selectedGender: TargetGender,
        nowMs: Long,
        excludeIds: Set<String>
    ): String? {
        var bestKey: String? = null
        var bestDist = Double.MAX_VALUE
        for ((key, target) in locks) {
            if (key in excludeIds) continue
            val ageMs = (nowMs - target.lastSeenMs).coerceAtLeast(0L)
            val maxReassocMs = if (target.isFemaleLingerieOverride) {
                max(REASSOCIATION_WINDOW_MS, LOCK_RETENTION_MS)
            } else {
                REASSOCIATION_WINDOW_MS
            }
            if (ageMs > maxReassocMs) continue
            if (!target.isFemaleLingerieOverride && target.gender != selectedGender) continue
            val sigBounds = if (target.isFemaleLingerieOverride && signal.bodyBox != null) {
                signal.bodyBox
            } else {
                signal.bounds
            }
            val sigArea = max(1e-5f, sigBounds.width() * sigBounds.height())
            val dtSec = min(ageMs / 1000f, 0.35f)
            val predCx = target.bounds.centerX() + target.velocityX * dtSec
            val predCy = target.bounds.centerY() + target.velocityY * dtSec
            val dist = hypot(
                (sigBounds.centerX() - predCx).toDouble(),
                (sigBounds.centerY() - predCy).toDouble()
            )
            val targetArea = max(1e-5f, target.bounds.width() * target.bounds.height())
            val areaRatio = sigArea / targetArea
            val maxReach = max(0.16, max(target.bounds.width(), sigBounds.width()).toDouble() * 1.35)
            val faceInsideBodyOverride = target.isFemaleLingerieOverride &&
                signal.bodyBox == null &&
                target.bounds.contains(signal.bounds.centerX(), signal.bounds.centerY())
            if ((faceInsideBodyOverride || (dist <= maxReach && areaRatio in 0.35f..2.85f)) && dist < bestDist) {
                bestDist = dist
                bestKey = key
            }
        }
        return bestKey
    }

    @Synchronized
    fun predictAt(nowMs: Long): List<LockedTarget> {
        return locks.values.map { target ->
            val dtSec = max(0f, (nowMs - target.lastSeenMs) / 1000f)
            val step = min(dtSec, 0.08f)
            val left = target.bounds.left + target.velocityX * step
            val top = target.bounds.top + target.velocityY * step
            val right = target.bounds.right + target.velocityX * step
            val bottom = target.bounds.bottom + target.velocityY * step
            val isNorm = target.bounds.right <= 2f && target.bounds.bottom <= 2f
            val nextBounds = if (isNorm) {
                RectF(
                    left.coerceIn(0f, 1f),
                    top.coerceIn(0f, 1f),
                    right.coerceIn(0f, 1f),
                    bottom.coerceIn(0f, 1f)
                )
            } else {
                RectF(left, top, right, bottom)
            }
            target.copy(bounds = nextBounds)
        }
    }

    @Synchronized
    fun predictBoundsAt(nowMs: Long): List<LockedTarget> = predictAt(nowMs)

    @Synchronized
    fun hasActiveLock(trackId: String): Boolean = locks.containsKey(trackId)

    @Synchronized
    fun getLockedTarget(trackId: String): LockedTarget? = locks[trackId]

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
        const val WOMEN_ACCEPT_THRESHOLD = 0.40f
        const val MEN_ACCEPT_THRESHOLD = 0.52f
        const val BEARD_MUSTACHE_ENTRY_BLOCK = 0.40f
        const val MAX_AUDIO_WEIGHT_BALANCED = 0.25f
        const val MAX_AUDIO_WEIGHT_AMBIGUOUS = 0.50f
        const val MAX_AUDIO_SCORE_DELTA = 0.06f
        const val LOCK_RETENTION_MS = 3_600_000L
        const val REASSOCIATION_WINDOW_MS = 5_000L
        const val STATIONARY_CENTER_DELTA = 0.004f
        const val STATIONARY_SIZE_DELTA = 0.006f

        private const val STRONG_MALE_THRESHOLD = 0.68f
        private const val STRONG_FEMALE_THRESHOLD = 0.60f

        internal fun logAudit(tag: String, message: String) {
            runCatching { Log.d(tag, message) }
        }

        private fun formatConf(value: Float): String = ((value * 100f).toInt() / 100f).toString()

        fun acceptThresholdFor(selectedGender: TargetGender): Float = when (selectedGender) {
            TargetGender.WOMEN -> WOMEN_ACCEPT_THRESHOLD
            TargetGender.MEN -> MEN_ACCEPT_THRESHOLD
        }

        /**
         * المرحلة 1 — المعالجة المسبقة ومحاذاة الوجه (Pre-processing & Alignment).
         */
        fun computeAlignmentSpec(
            faceBox: RectF?,
            leftEye: PointF?,
            rightEye: PointF?,
            noseTip: PointF?,
            mouthCenter: PointF?,
            headEulerAngleZ: Float,
            headEulerAngleY: Float
        ): FaceAlignmentSpec {
            val eyeDx = if (leftEye != null && rightEye != null) rightEye.x - leftEye.x else 0f
            val eyeDy = if (leftEye != null && rightEye != null) rightEye.y - leftEye.y else 0f
            val eyeSpan = if (leftEye != null && rightEye != null) {
                hypot(eyeDx.toDouble(), eyeDy.toDouble()).toFloat()
            } else {
                0f
            }

            val isNormalized = faceBox != null && faceBox.right <= 2f && faceBox.bottom <= 2f
            val minReliableWidth = if (isNormalized) 0.04f else 18f
            val eyeRollStrongSpan = if (isNormalized) 0.02f else 6f
            val eyeRollWeakSpan = if (isNormalized) 0.01f else 3f
            val iodMinSpan = if (isNormalized) 0.008f else 2f
            val rollDeg = when {
                eyeSpan >= eyeRollStrongSpan -> {
                    val eyeRoll = Math.toDegrees(atan2(eyeDy.toDouble(), eyeDx.toDouble())).toFloat()
                    (eyeRoll * 0.82f + headEulerAngleZ * 0.18f).coerceIn(-60f, 60f)
                }
                eyeSpan >= eyeRollWeakSpan -> {
                    val eyeRoll = Math.toDegrees(atan2(eyeDy.toDouble(), eyeDx.toDouble())).toFloat()
                    (eyeRoll * 0.50f + headEulerAngleZ * 0.50f).coerceIn(-60f, 60f)
                }
                else -> headEulerAngleZ.coerceIn(-60f, 60f)
            }

            val iod = if (eyeSpan >= iodMinSpan) {
                eyeSpan
            } else {
                (faceBox?.width() ?: 0f) * 0.38f
            }

            val center = when {
                noseTip != null -> PointF(noseTip.x, noseTip.y)
                leftEye != null && rightEye != null && mouthCenter != null -> PointF(
                    (leftEye.x + rightEye.x + mouthCenter.x) / 3f,
                    (leftEye.y + rightEye.y + mouthCenter.y) / 3f
                )
                faceBox != null -> PointF(faceBox.centerX(), faceBox.centerY())
                else -> null
            }

            val uprightOrderBonus = if (leftEye != null && rightEye != null && mouthCenter != null) {
                val eyeMidY = (leftEye.y + rightEye.y) * 0.5f
                if (mouthCenter.y > eyeMidY) 0.10f else -0.20f
            } else {
                0f
            }

            val noseSymmetryPenalty = if (leftEye != null && rightEye != null && noseTip != null && iod > (if (isNormalized) 0.01f else 4f)) {
                val eyeMidX = (leftEye.x + rightEye.x) * 0.5f
                (abs(noseTip.x - eyeMidX) / iod * 0.18f).coerceIn(0f, 0.16f)
            } else {
                0f
            }

            val yawPenalty = (abs(headEulerAngleY) / 72f).coerceIn(0f, 0.50f)
            val rollPenalty = (abs(rollDeg) / 78f).coerceIn(0f, 0.32f)
            val quality = (1f - yawPenalty - rollPenalty - noseSymmetryPenalty + uprightOrderBonus).coerceIn(0.18f, 1f)

            return FaceAlignmentSpec(
                rollAngleDeg = rollDeg,
                interOcularDistancePx = iod,
                isolatedFaceCenter = center,
                isUprightReliable = quality >= 0.45f && (faceBox?.width() ?: 0f) >= minReliableWidth,
                alignmentQuality = quality
            )
        }

        /**
         * المرحلة 2 — المعالم الهندسية للوجه (Facial Landmarks).
         */
        fun extractGeometricLandmarkFeatures(
            faceBox: RectF?,
            faceContour: List<PointF>,
            alignment: FaceAlignmentSpec,
            noseTip: PointF?,
            mouthCenter: PointF?,
            eyeWidth: Float,
            eyeHeight: Float
        ): FacialLandmarkFeatures {
            val isNormalized = faceBox != null && faceBox.right <= 2f && faceBox.bottom <= 2f
            val eps = if (isNormalized) 1e-4f else 1f
            val minEyeWidth = if (isNormalized) 1e-3f else 1f
            val w = (faceBox?.width() ?: 0f).coerceAtLeast(eps)
            val h = (faceBox?.height() ?: 0f).coerceAtLeast(eps)
            val interOcularRatio = (alignment.interOcularDistancePx / w).coerceIn(0f, 1f)
            val eyeOpeningRatio = if (eyeWidth > minEyeWidth) (eyeHeight / eyeWidth).coerceIn(0f, 1f) else 0.34f
            val browClearanceRatio = (eyeHeight / h).coerceIn(0f, 0.45f)
            val faceAspectRatio = (h / w).coerceIn(0.6f, 2.0f)

            val noseToChinRatio = if (noseTip != null && faceBox != null) {
                ((faceBox.bottom - noseTip.y) / h).coerceIn(0.15f, 0.65f)
            } else if (mouthCenter != null && faceBox != null) {
                ((faceBox.bottom - mouthCenter.y) / h * 1.6f).coerceIn(0.15f, 0.65f)
            } else {
                0.38f
            }

            var jawToCheek = 0.78f
            var chinTaper = 0.72f
            var hasRichContour = false
            if (faceContour.size >= 12 && faceBox != null) {
                hasRichContour = true
                val top = faceBox.top
                val cheekBand = faceContour.filter { it.y in (top + h * 0.32f)..(top + h * 0.62f) }
                val jawBand = faceContour.filter { it.y in (top + h * 0.70f)..(top + h * 0.90f) }
                val chinBand = faceContour.filter { it.y in (top + h * 0.88f)..(top + h * 1.02f) }

                val cheekWidth = if (cheekBand.size >= 2) {
                    (cheekBand.maxOf { it.x } - cheekBand.minOf { it.x }).coerceAtLeast(eps)
                } else {
                    w
                }
                val jawWidth = if (jawBand.size >= 2) {
                    (jawBand.maxOf { it.x } - jawBand.minOf { it.x }).coerceAtLeast(eps)
                } else {
                    w * 0.76f
                }
                val chinWidth = if (chinBand.size >= 2) {
                    (chinBand.maxOf { it.x } - chinBand.minOf { it.x }).coerceAtLeast(eps)
                } else {
                    jawWidth * 0.55f
                }

                jawToCheek = (jawWidth / cheekWidth).coerceIn(0.50f, 1.05f)
                chinTaper = (chinWidth / jawWidth).coerceIn(0.25f, 1.0f)
            }

            val jawMaleHint = if (hasRichContour && jawToCheek >= 0.83f) {
                (((jawToCheek - 0.81f) * 2.35f) +
                    (if (chinTaper >= 0.60f) 0.08f else 0f) +
                    (if (noseToChinRatio >= 0.42f) 0.05f else 0f) +
                    (if (browClearanceRatio in 0.01f..0.065f) 0.04f else 0f)).coerceIn(0f, 0.42f)
            } else if (noseToChinRatio >= 0.44f && browClearanceRatio in 0.01f..0.06f && alignment.isUprightReliable) {
                0.08f
            } else {
                0f
            }

            val femaleHint = if (hasRichContour && jawToCheek <= 0.74f) {
                (((0.76f - jawToCheek) * 2.15f) +
                    (if (eyeOpeningRatio >= 0.35f) 0.08f else 0f) +
                    (if (browClearanceRatio >= 0.085f) 0.06f else 0f) +
                    (if (interOcularRatio >= 0.38f) 0.05f else 0f) +
                    (if (chinTaper <= 0.50f) 0.07f else 0f)).coerceIn(0f, 0.42f)
            } else if (alignment.isUprightReliable) {
                ((if (eyeOpeningRatio >= 0.39f) 0.07f else 0f) +
                    (if (browClearanceRatio >= 0.095f) 0.05f else 0f) +
                    (if (interOcularRatio >= 0.40f) 0.04f else 0f)).coerceIn(0f, 0.18f)
            } else {
                0f
            }

            return FacialLandmarkFeatures(
                interOcularRatio = interOcularRatio,
                eyeOpeningRatio = eyeOpeningRatio,
                browClearanceRatio = browClearanceRatio,
                jawToCheekRatio = jawToCheek,
                chinTaperRatio = chinTaper,
                noseToChinRatio = noseToChinRatio,
                faceAspectRatio = faceAspectRatio,
                jawlineMaleHint = jawMaleHint,
                landmarkFemaleHint = femaleHint,
                hasRichContour = hasRichContour
            )
        }

        /**
         * المرحلة 3 — استخراج الميزات العميقة (Deep Feature Extraction):
         * بناء متجه/بصمة ملامح رقمية مطبّعة (L2-normalized) من LiteRT / ML Kit دون أي تبعيات خارجية.
         */
        fun extractFeatureSignature(
            input: AuditFeatureInput,
            alignment: FaceAlignmentSpec,
            landmarks: FacialLandmarkFeatures
        ): DeepFeatureSignature {
            val lightingPenalty = (input.lightingAsymmetry * 0.24f).coerceIn(0f, 0.18f) +
                if (input.isLowLight) 0.07f else 0f
            val occlusionPenalty = (if (input.hasGlassesHint) 0.05f else 0f) +
                (if (input.isExpressionShifted) 0.04f else 0f)
            val ageStability = if (input.ageMaturityHint in 0.22f..0.88f) 1.0f else 0.92f
            val robustnessFactor = (1f - lightingPenalty - occlusionPenalty).coerceIn(0.55f, 1f) * ageStability
            val visualReliability = (alignment.alignmentQuality * robustnessFactor).coerceIn(0.28f, 1f)

            // When glasses/low-light affect eye crops, rely slightly more on contour/jaw/brow geometry.
            val eyeNoiseDamp = if (input.hasGlassesHint || input.isLowLight) 0.85f else 1.0f
            val landmarkFemaleWeighted = landmarks.landmarkFemaleHint * visualReliability * eyeNoiseDamp
            val combinedJawMale = max(input.jawlineMaleHint.coerceIn(0f, 1f), landmarks.jawlineMaleHint)

            // Skin-tone-agnostic smoothness: normalized luminance gradient only (fair, wheat, and dark skin equal).
            // Absence of beard/mustache paired with smooth facial features acts as a PRIMARY female cue.
            val clampedSmoothness = input.skinSmoothnessScore.coerceIn(0f, 1f)
            val isCleanShavenSmooth = input.beardMustacheScore <= 0.16f && clampedSmoothness >= 0.54f
            val cleanFacePrimaryBonus = if (isCleanShavenSmooth && input.maleVisualScore < 0.68f && combinedJawMale < 0.28f) {
                (0.06f + ((clampedSmoothness - 0.54f).coerceAtLeast(0f) * 0.24f)).coerceIn(0.06f, 0.16f) * visualReliability
            } else {
                0f
            }
            val smoothFemaleHint = if (input.beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK && clampedSmoothness >= 0.58f) {
                (((clampedSmoothness - 0.56f) * 0.24f).coerceIn(0f, 0.10f) * visualReliability) + cleanFacePrimaryBonus
            } else {
                cleanFacePrimaryBonus
            }
            val roughMaleHint = if (input.beardMustacheScore > 0.16f && clampedSmoothness <= 0.38f) {
                ((0.40f - clampedSmoothness) * 0.18f).coerceIn(0f, 0.08f) * visualReliability
            } else {
                0f
            }

            // Body silhouette proportions (shoulder-to-hip ratio when body/pose crop is available).
            val shr = input.shoulderToHipRatio
            val silhouetteFemaleHint = when {
                shr != null && shr in 0.55f..1.08f -> ((1.10f - shr) * 0.24f).coerceIn(0f, 0.10f)
                else -> 0f
            }
            val silhouetteMaleHint = when {
                shr != null && shr >= 1.22f -> ((shr - 1.20f) * 0.22f).coerceIn(0f, 0.10f)
                else -> 0f
            }
            val isNeutralBaseFace = input.femaleVisualScore in 0.46f..0.54f && input.maleVisualScore in 0.46f..0.54f
            val bodyHintScale = if (isNeutralBaseFace) 0.35f else 1.0f
            val totalBodyFemaleHint = ((input.bodyFemaleHint.coerceIn(0f, 1f) + silhouetteFemaleHint) * bodyHintScale).coerceIn(0f, if (isNeutralBaseFace) 0.18f else 1f)
            val totalBodyMaleHint = ((input.bodyMaleHint.coerceIn(0f, 1f) + silhouetteMaleHint) * bodyHintScale).coerceIn(0f, if (isNeutralBaseFace) 0.18f else 1f)
            val browMaleWeighted = input.browProminenceMaleHint.coerceIn(0f, 0.35f) * visualReliability

            // Secondary audio is strictly capped (0.25 balanced, 0.50 max in ambiguous cases only)
            // and NEVER flips a visual female/clean-shaven face or overrides revealing/nudity BODY rules.
            val isAmbiguousForAudio = input.isLowLight ||
                input.hasGlassesHint ||
                alignment.alignmentQuality < 0.72f ||
                abs(input.headEulerAngleY) >= 20f ||
                input.femaleVisualScore in 0.36f..0.58f ||
                input.maleVisualScore in 0.36f..0.58f
            val isBalancedBorderline = input.femaleVisualScore in 0.32f..0.64f || input.maleVisualScore in 0.32f..0.64f
            val audioWeightCap = when {
                input.isRevealingClothing -> 0f
                isAmbiguousForAudio -> MAX_AUDIO_WEIGHT_AMBIGUOUS
                isBalancedBorderline -> MAX_AUDIO_WEIGHT_BALANCED
                else -> 0f
            }
            val allowMaleAudioCue = input.secondaryMaleAudio &&
                audioWeightCap > 0f &&
                !input.isRevealingClothing &&
                input.beardMustacheScore > 0.16f

            val femaleScore = computeFemaleFeatureScore(
                baseFemaleScore = input.femaleVisualScore,
                beardMustacheScore = input.beardMustacheScore,
                bodyFemaleHint = totalBodyFemaleHint,
                landmarkFemaleHint = landmarkFemaleWeighted,
                skinSmoothFemaleHint = smoothFemaleHint,
                secondaryFemaleAudio = input.secondaryFemaleAudio && !input.isRevealingClothing && audioWeightCap > 0f,
                audioWeightCap = audioWeightCap,
                rawMaleVisual = input.maleVisualScore,
                isRevealingClothing = input.isRevealingClothing
            )
            val maleScore = computeMaleFeatureScore(
                baseMaleScore = input.maleVisualScore,
                beardMustacheScore = input.beardMustacheScore,
                jawlineMaleHint = combinedJawMale * visualReliability,
                browMaleHint = browMaleWeighted + roughMaleHint,
                bodyMaleHint = totalBodyMaleHint,
                secondaryMaleAudio = allowMaleAudioCue,
                audioWeightCap = audioWeightCap,
                rawFemaleVisual = input.femaleVisualScore
            )

            val normalizedShr = ((shr ?: 1.12f) / 2f).coerceIn(0f, 1f)
            val rawVec = floatArrayOf(
                input.femaleVisualScore.coerceIn(0f, 1f),
                input.maleVisualScore.coerceIn(0f, 1f),
                input.beardMustacheScore.coerceIn(0f, 1f),
                landmarks.jawToCheekRatio,
                landmarks.chinTaperRatio,
                landmarks.interOcularRatio,
                landmarks.eyeOpeningRatio * eyeNoiseDamp,
                landmarks.browClearanceRatio,
                landmarks.noseToChinRatio,
                landmarks.faceAspectRatio,
                totalBodyFemaleHint,
                totalBodyMaleHint,
                combinedJawMale,
                landmarkFemaleWeighted,
                clampedSmoothness,
                input.browProminenceMaleHint.coerceIn(0f, 1f),
                normalizedShr,
                alignment.alignmentQuality,
                visualReliability,
                robustnessFactor
            )
            var sumSq = 0.0
            for (v in rawVec) sumSq += (v * v)
            val norm = sqrt(sumSq).toFloat().coerceAtLeast(1e-5f)
            val normVec = FloatArray(rawVec.size) { i -> rawVec[i] / norm }

            return DeepFeatureSignature(
                vector = rawVec,
                normalizedVector = normVec,
                fusedFemaleScore = femaleScore,
                fusedMaleScore = maleScore,
                visualReliability = visualReliability,
                robustnessFactor = robustnessFactor
            )
        }

        /**
         * المرحلة 4 — التصنيف واتخاذ القرار (Classification & Decision):
         * - يحسب احتمالية واضحة (MALE / FEMALE / UNCERTAIN) مع أولوية كاملة للملامح البصرية على الصوت.
         * - يفعّل Pre-Blur فورياً عند عدم الحسم لمنع أي وميض قبل أن تلاحظ العين.
         * - يفرض تصعيد كامل الجسم (BODY) للمرأة بملابس داخلية أو كاشفة حتى في وضع الرجال (MEN).
         */
        fun evaluateFeatureAudit(
            input: AuditFeatureInput,
            selectedGender: TargetGender,
            selectedMode: BlurMode,
            hasExistingLock: Boolean
        ): AuditFeatureDecision {
            val alignment = computeAlignmentSpec(
                faceBox = input.faceBox,
                leftEye = input.leftEyeCenter,
                rightEye = input.rightEyeCenter,
                noseTip = input.noseTip,
                mouthCenter = input.mouthCenter,
                headEulerAngleZ = input.headEulerAngleZ,
                headEulerAngleY = input.headEulerAngleY
            )
            val landmarks = extractGeometricLandmarkFeatures(
                faceBox = input.faceBox,
                faceContour = input.faceContour,
                alignment = alignment,
                noseTip = input.noseTip,
                mouthCenter = input.mouthCenter,
                eyeWidth = input.eyeWidth,
                eyeHeight = input.eyeHeight
            )
            val signature = extractFeatureSignature(input, alignment, landmarks)
            val femaleSignals = signature.fusedFemaleScore
            val maleSignals = signature.fusedMaleScore
            val totalProb = (femaleSignals + maleSignals).coerceAtLeast(1e-4f)
            val femaleProb = (femaleSignals / totalProb).coerceIn(0f, 1f)
            val maleProb = (maleSignals / totalProb).coerceIn(0f, 1f)

            // القاعدة العليا الإلزامية (تتجاوز اختيار المستخدم تماماً للرجل والمرأة معاً):
            // أي شخص عارٍ أو بملابس داخلية/كاشفة يُموّه فوراً كجسم كامل (BODY) بغض النظر عن الجنس أو الصوت أو الفلتر.
            if (isRevealingOrNudeOverride(
                    isRevealingClothing = input.isRevealingClothing,
                    hasBodyCoverage = input.bodyBox != null || input.faceBox != null
                )
            ) {
                val overrideSex = when {
                    input.beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK || input.maleVisualScore >= 0.65f -> DetectedSex.MALE
                    input.femaleVisualScore >= 0.62f -> DetectedSex.FEMALE
                    else -> DetectedSex.UNCERTAIN
                }
                val conf = max(max(femaleSignals, maleSignals), 0.96f)
                logAudit(
                    "UnifiedAuditEngine",
                    "OVERRIDE_LINGERIE_BODY trackId=${input.trackId} selectedCategory=$selectedGender label=$overrideSex confidence=${formatConf(conf)} mode=BODY"
                )
                return AuditFeatureDecision(
                    sex = overrideSex,
                    confidence = conf,
                    femaleProbability = if (overrideSex == DetectedSex.FEMALE) max(femaleProb, 0.96f) else femaleProb,
                    maleProbability = if (overrideSex == DetectedSex.MALE) max(maleProb, 0.96f) else maleProb,
                    isFemaleLingerieOverride = true,
                    forceBlur = true,
                    isInstantPreBlur = true,
                    effectiveMode = BlurMode.BODY,
                    blurBox = input.bodyBox ?: input.faceBox,
                    reason = "UNIVERSAL_REVEALING_BODY_OVERRIDE",
                    alignment = alignment,
                    landmarks = landmarks,
                    signature = signature
                )
            }

            val hasExplicitBeard = input.beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK
            val isHardAngleOrLowQuality = !alignment.isUprightReliable || abs(input.headEulerAngleY) >= 30f
            val cleanFemaleMargin = if (isHardAngleOrLowQuality) 0.08f else 0.04f
            val clearCleanFemaleMatch = selectedGender == TargetGender.WOMEN &&
                !hasExplicitBeard &&
                input.beardMustacheScore < 0.30f &&
                femaleSignals >= (if (isHardAngleOrLowQuality) 0.54f else 0.50f) &&
                femaleSignals > maleSignals + cleanFemaleMargin
            val detectedSex = when {
                hasExplicitBeard && maleSignals >= 0.58f && input.femaleVisualScore < 0.78f -> DetectedSex.MALE
                clearCleanFemaleMatch -> DetectedSex.FEMALE
                maleSignals - femaleSignals >= (if (isHardAngleOrLowQuality) 0.19f else 0.15f) &&
                    maleSignals >= STRONG_MALE_THRESHOLD &&
                    (input.beardMustacheScore >= 0.18f || femaleSignals < 0.44f) -> DetectedSex.MALE
                femaleSignals - maleSignals >= (if (isHardAngleOrLowQuality) 0.14f else 0.11f) &&
                    femaleSignals >= STRONG_FEMALE_THRESHOLD -> DetectedSex.FEMALE
                else -> DetectedSex.UNCERTAIN
            }

            // Pre-Blur فوري عند عدم الحسم لمنع أي وميض قبل أن تلاحظ العين.
            if (detectedSex == DetectedSex.UNCERTAIN) {
                val shouldPreBlur = true
                val effectiveMode = if (input.faceBox == null && input.bodyBox != null) {
                    BlurMode.BODY
                } else {
                    selectedMode
                }
                val conf = max(femaleSignals, maleSignals)
                logAudit(
                    "UnifiedAuditEngine",
                    "PROVISIONAL_PRE_BLUR trackId=${input.trackId} selectedCategory=$selectedGender label=UNCERTAIN confidence=${formatConf(conf)} mode=$effectiveMode"
                )
                return AuditFeatureDecision(
                    sex = DetectedSex.UNCERTAIN,
                    confidence = conf,
                    femaleProbability = femaleProb,
                    maleProbability = maleProb,
                    isFemaleLingerieOverride = false,
                    forceBlur = shouldPreBlur,
                    isInstantPreBlur = shouldPreBlur,
                    effectiveMode = effectiveMode,
                    blurBox = resolveBlurBox(effectiveMode, input.faceBox, input.bodyBox),
                    reason = if (hasExistingLock) "INSTANT_PRE_BLUR_HOLD" else "INSTANT_PRE_BLUR_UNCERTAIN",
                    alignment = alignment,
                    landmarks = landmarks,
                    signature = signature
                )
            }

            val matchesSelection = when (selectedGender) {
                TargetGender.WOMEN -> detectedSex == DetectedSex.FEMALE
                TargetGender.MEN -> detectedSex == DetectedSex.MALE
            }

            val effectiveMode = when {
                input.isRevealingClothing -> BlurMode.BODY
                selectedMode == BlurMode.FACE && input.faceBox == null && input.bodyBox != null -> BlurMode.BODY
                else -> selectedMode
            }
            val conf = if (detectedSex == DetectedSex.FEMALE) femaleSignals else maleSignals
            logAudit(
                "UnifiedAuditEngine",
                "DECISION trackId=${input.trackId} selectedCategory=$selectedGender label=$detectedSex confidence=${formatConf(conf)} forceBlur=$matchesSelection mode=$effectiveMode"
            )

            return AuditFeatureDecision(
                sex = detectedSex,
                confidence = conf,
                femaleProbability = femaleProb,
                maleProbability = maleProb,
                isFemaleLingerieOverride = false,
                forceBlur = matchesSelection,
                isInstantPreBlur = false,
                effectiveMode = effectiveMode,
                blurBox = if (matchesSelection) resolveBlurBox(effectiveMode, input.faceBox, input.bodyBox) else null,
                reason = if (matchesSelection) "CATEGORY_MATCH" else "CATEGORY_EXCLUDED",
                alignment = alignment,
                landmarks = landmarks,
                signature = signature
            )
        }

        private fun computeFemaleFeatureScore(
            baseFemaleScore: Float,
            beardMustacheScore: Float,
            bodyFemaleHint: Float,
            landmarkFemaleHint: Float,
            skinSmoothFemaleHint: Float = 0f,
            secondaryFemaleAudio: Boolean = false,
            audioWeightCap: Float = 0f,
            rawMaleVisual: Float = 0f,
            isRevealingClothing: Boolean
        ): Float {
            var score = baseFemaleScore.coerceIn(0f, 1f)
            if (beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK) {
                val boostTotal = (bodyFemaleHint.coerceAtLeast(0f) * 0.14f) +
                    (landmarkFemaleHint.coerceAtLeast(0f) * 0.18f) +
                    skinSmoothFemaleHint.coerceAtLeast(0f)
                if (boostTotal > 0f) {
                    // Residual scaling avoids hard saturation at 1.0f on close-ups while preserving separation.
                    score = (score + (1f - score) * boostTotal.coerceAtMost(0.65f)).coerceIn(0f, 1f)
                }
                // سقف صارم لمساهمة الصوت (0.25 عند التوازن / 0.50 في الغموض كحد أقصى) بدون قلب قرار بصري واضح.
                if (secondaryFemaleAudio && audioWeightCap > 0f && rawMaleVisual < 0.55f) {
                    val delta = (MAX_AUDIO_SCORE_DELTA * (audioWeightCap.coerceIn(0f, MAX_AUDIO_WEIGHT_AMBIGUOUS) / MAX_AUDIO_WEIGHT_AMBIGUOUS))
                        .coerceIn(0f, MAX_AUDIO_SCORE_DELTA)
                    score = (score + delta).coerceIn(0f, 1f)
                }
            } else {
                score *= 0.15f
            }
            if (isRevealingClothing && beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK && rawMaleVisual < 0.65f) {
                score = max(score, 0.72f)
            }
            return score.coerceIn(0f, 1f)
        }

        private fun computeMaleFeatureScore(
            baseMaleScore: Float,
            beardMustacheScore: Float,
            jawlineMaleHint: Float,
            browMaleHint: Float = 0f,
            bodyMaleHint: Float = 0f,
            secondaryMaleAudio: Boolean,
            audioWeightCap: Float = 0f,
            rawFemaleVisual: Float
        ): Float {
            var score = baseMaleScore.coerceIn(0f, 1f)
            val maleBoostTotal = (jawlineMaleHint.coerceAtLeast(0f) * 0.16f) +
                browMaleHint.coerceAtLeast(0f) +
                (bodyMaleHint.coerceAtLeast(0f) * 0.10f)
            if (maleBoostTotal > 0f) {
                score = (score + (1f - score) * maleBoostTotal.coerceAtMost(0.55f)).coerceIn(0f, 1f)
            }
            if (beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK) {
                score = max(score, 0.92f)
            }
            // سقف صارم لمساهمة الصوت الذكوري؛ لا يملك صلاحية إسقاط امرأة أو وجه أملس بصرياً.
            if (secondaryMaleAudio && beardMustacheScore > 0.16f && audioWeightCap > 0f && rawFemaleVisual < 0.48f) {
                val delta = (MAX_AUDIO_SCORE_DELTA * (audioWeightCap.coerceIn(0f, MAX_AUDIO_WEIGHT_AMBIGUOUS) / MAX_AUDIO_WEIGHT_AMBIGUOUS))
                    .coerceIn(0f, MAX_AUDIO_SCORE_DELTA)
                score = (score + delta).coerceIn(0f, 1f)
            }
            return score.coerceIn(0f, 1f)
        }

        /**
         * القاعدة العليا الإلزامية: أي شخص عارٍ أو يرتدي ملابس داخلية/كاشفة (رجلاً كان أو امرأة)
         * يُموّه فوراً كجسم كامل (BODY) بغض النظر عن اختيار المستخدم (رجال/نساء/الجميع) أو الصوت أو اللحية.
         */
        fun isRevealingOrNudeOverride(
            isRevealingClothing: Boolean,
            hasBodyCoverage: Boolean = true
        ): Boolean = isRevealingClothing && hasBodyCoverage

        fun isFemaleRevealingOverride(
            isRevealingClothing: Boolean,
            beardMustacheScore: Float,
            femaleVisualScore: Float,
            maleVisualScore: Float,
            hasBodyCoverage: Boolean = true,
            hasFace: Boolean = true
        ): Boolean = isRevealingOrNudeOverride(
            isRevealingClothing = isRevealingClothing,
            hasBodyCoverage = hasBodyCoverage
        )

        private fun resolveBlurBox(
            effectiveMode: BlurMode,
            faceBox: RectF?,
            bodyBox: RectF?
        ): RectF? = when (effectiveMode) {
            BlurMode.BODY -> bodyBox ?: faceBox
            BlurMode.FACE, BlurMode.EYES -> faceBox ?: bodyBox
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
                val beardAndVoice = beardMustacheScore >= 0.38f && voiceMaleScore >= 0.68f && femaleVisualScore < 0.50f
                maleVisual || facialHair || beardAndVoice
            }
            TargetGender.MEN -> {
                val femaleVisual = femaleVisualScore >= 0.65f && maleVisualScore < 0.70f
                val femaleVisualAndVoice = femaleVisualScore >= 0.56f && voiceFemaleScore >= 0.68f && maleVisualScore < 0.58f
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
