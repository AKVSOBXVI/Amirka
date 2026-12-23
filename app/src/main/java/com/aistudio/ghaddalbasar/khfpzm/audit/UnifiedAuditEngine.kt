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

data class FaceAlignmentSpec(
    val rollAngleDeg: Float,
    val interOcularDistancePx: Float,
    val isolatedFaceCenter: PointF?,
    val isUprightReliable: Boolean,
    val alignmentQuality: Float
)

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

            val wasLingerieOverride = existing?.isFemaleLingerieOverride == true
            val isRevealingOverride = wasLingerieOverride || isFemaleRevealingOverride(
                isRevealingClothing = signal.isRevealingClothing,
                beardMustacheScore = signal.beardMustacheScore,
                femaleVisualScore = signal.femaleVisualScore,
                maleVisualScore = signal.maleVisualScore,
                hasBodyCoverage = signal.bodyBox != null || signal.bounds.height() > 0f || signal.isRevealingClothing,
                hasFace = signal.faceScore > 0.2f
            )

            if (!isRevealingOverride && existing == null) {
                val blockedAsOpposite = isOppositeEntryBlocked(
                    selectedGender = selectedGender,
                    femaleVisualScore = signal.femaleVisualScore,
                    maleVisualScore = signal.maleVisualScore,
                    beardMustacheScore = signal.beardMustacheScore,
                    voiceFemaleScore = voiceFemale,
                    voiceMaleScore = voiceMale
                )
                if (blockedAsOpposite) {
                    if (selectedGender == TargetGender.WOMEN) {
                        logAudit(
                            "UnifiedAuditEngine",
                            "DROP_CLOSE_WOMEN trackId=${signal.trackId} area=${signal.bounds.width() * signal.bounds.height()} " +
                                "female=${formatConf(signal.femaleVisualScore)} male=${formatConf(signal.maleVisualScore)} " +
                                "beard=${formatConf(signal.beardMustacheScore)} reason=OPPOSITE_ENTRY_BLOCKED"
                        )
                    }
                    continue
                }
            }

            val isCloseTarget = max(signal.bounds.width(), signal.bounds.height()) >= 0.28f
            val cleanNoBeardBoost = if (
                selectedGender == TargetGender.WOMEN &&
                signal.beardMustacheScore < 0.20f &&
                signal.maleVisualScore < 0.72f
            ) {
                if (isCloseTarget) 0.14f else 0.08f
            } else {
                0f
            }

            val effectiveFemaleScore = if (signal.beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK && signal.femaleVisualScore < 0.78f) {
                signal.femaleVisualScore * 0.25f
            } else {
                (signal.femaleVisualScore + cleanNoBeardBoost).coerceIn(0f, 1f)
            }

            val isBorderlineVisual = when (selectedGender) {
                TargetGender.WOMEN -> effectiveFemaleScore in 0.30f..0.68f
                TargetGender.MEN -> signal.maleVisualScore in 0.44f..0.63f
            }
            val isStronglyAmbiguous = when (selectedGender) {
                TargetGender.WOMEN -> effectiveFemaleScore in 0.34f..0.56f && signal.beardMustacheScore < 0.20f
                TargetGender.MEN -> signal.maleVisualScore in 0.44f..0.55f && signal.femaleVisualScore < 0.52f
            }
            val audioWeight = if (isStronglyAmbiguous) MAX_AUDIO_WEIGHT_AMBIGUOUS else MAX_AUDIO_WEIGHT_BALANCED
            val audioCue = !isRevealingOverride && existing == null && isBorderlineVisual && when (selectedGender) {
                TargetGender.WOMEN -> voiceFemale >= 0.58f && voiceMale < 0.55f
                TargetGender.MEN -> voiceMale >= 0.58f && voiceFemale < 0.50f && signal.femaleVisualScore < 0.44f
            }
            val cappedAudioBonus = if (audioCue) {
                (MAX_AUDIO_SCORE_DELTA * (audioWeight / MAX_AUDIO_WEIGHT_AMBIGUOUS)).coerceIn(0f, MAX_AUDIO_SCORE_DELTA)
            } else {
                0f
            }

            val targetScore = when {
                isRevealingOverride -> max(effectiveFemaleScore, 0.95f)
                selectedGender == TargetGender.WOMEN -> effectiveFemaleScore + cappedAudioBonus
                else -> signal.maleVisualScore + cappedAudioBonus
            }

            val acceptThreshold = acceptThresholdFor(selectedGender)
            val childBlock = !isRevealingOverride && isHardChildBlocked(
                childExclusionScore = signal.childScore,
                targetAcceptanceScore = targetScore,
                selectedGender = selectedGender,
                hasActiveSessionLock = existing != null
            )

            val closeWomenPreBlur = selectedGender == TargetGender.WOMEN &&
                isCloseTarget &&
                signal.beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK &&
                signal.maleVisualScore < 0.78f

            val passesGate = isRevealingOverride ||
                closeWomenPreBlur ||
                (!childBlock && (existing != null || targetScore >= acceptThreshold))

            if (!passesGate) {
                if (selectedGender == TargetGender.WOMEN) {
                    logAudit(
                        "UnifiedAuditEngine",
                        "DROP_CLOSE_WOMEN trackId=${signal.trackId} area=${signal.bounds.width() * signal.bounds.height()} " +
                            "score=${formatConf(targetScore)} threshold=${formatConf(acceptThreshold)} childBlock=$childBlock"
                    )
                }
                continue
            }

            val effectiveBounds = if (isRevealingOverride) {
                signal.bodyBox ?: expandToBodyBounds(signal.bounds)
            } else {
                signal.bounds
            }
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
                logAudit(
                    "UnifiedAuditEngine",
                    "HOLD_EXPIRED trackId=${target.trackId} selectedCategory=$selectedGender ageMs=${nowMs - target.lastSeenMs}"
                )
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
        const val WOMEN_ACCEPT_THRESHOLD = 0.36f
        const val MEN_ACCEPT_THRESHOLD = 0.52f
        const val BEARD_MUSTACHE_ENTRY_BLOCK = 0.40f
        const val MAX_AUDIO_WEIGHT_BALANCED = 0.25f
        const val MAX_AUDIO_WEIGHT_AMBIGUOUS = 0.50f
        const val MAX_AUDIO_SCORE_DELTA = 0.06f
        const val STATIONARY_CENTER_DELTA = 0.004f
        const val STATIONARY_SIZE_DELTA = 0.006f

        private const val STRONG_MALE_THRESHOLD = 0.68f
        private const val STRONG_FEMALE_THRESHOLD = 0.56f

        internal fun logAudit(tag: String, message: String) {
            runCatching { Log.d(tag, message) }
        }

        private fun formatConf(value: Float): String = ((value * 100f).toInt() / 100f).toString()

        fun acceptThresholdFor(selectedGender: TargetGender): Float = when (selectedGender) {
            TargetGender.WOMEN -> WOMEN_ACCEPT_THRESHOLD
            TargetGender.MEN -> MEN_ACCEPT_THRESHOLD
        }

        fun expandToBodyBounds(source: RectF): RectF {
            val isNormalized = source.right <= 2f && source.bottom <= 2f
            val width = max(source.width(), if (isNormalized) 0.16f else 64f)
            val height = max(source.height(), if (isNormalized) 0.24f else 96f)
            val expanded = RectF(
                source.centerX() - width * 1.15f,
                source.top - height * 0.25f,
                source.centerX() + width * 1.15f,
                source.top + height * 3.8f
            )
            return if (isNormalized) {
                RectF(
                    expanded.left.coerceIn(0f, 1f),
                    expanded.top.coerceIn(0f, 1f),
                    expanded.right.coerceIn(0f, 1f),
                    expanded.bottom.coerceIn(0f, 1f)
                )
            } else {
                expanded
            }
        }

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

            val rollDeg = when {
                eyeSpan >= 6f -> {
                    val eyeRoll = Math.toDegrees(atan2(eyeDy.toDouble(), eyeDx.toDouble())).toFloat()
                    (eyeRoll * 0.82f + headEulerAngleZ * 0.18f).coerceIn(-60f, 60f)
                }
                eyeSpan >= 3f -> {
                    val eyeRoll = Math.toDegrees(atan2(eyeDy.toDouble(), eyeDx.toDouble())).toFloat()
                    (eyeRoll * 0.50f + headEulerAngleZ * 0.50f).coerceIn(-60f, 60f)
                }
                else -> headEulerAngleZ.coerceIn(-60f, 60f)
            }

            val iod = if (eyeSpan >= 2f) eyeSpan else (faceBox?.width() ?: 0f) * 0.38f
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

            val noseSymmetryPenalty = if (leftEye != null && rightEye != null && noseTip != null && iod > 4f) {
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
                isUprightReliable = quality >= 0.45f && (faceBox?.width() ?: 0f) >= 18f,
                alignmentQuality = quality
            )
        }

        fun extractGeometricLandmarkFeatures(
            faceBox: RectF?,
            faceContour: List<PointF>,
            alignment: FaceAlignmentSpec,
            noseTip: PointF?,
            mouthCenter: PointF?,
            eyeWidth: Float,
            eyeHeight: Float
        ): FacialLandmarkFeatures {
            val w = (faceBox?.width() ?: 0f).coerceAtLeast(1f)
            val h = (faceBox?.height() ?: 0f).coerceAtLeast(1f)
            val interOcularRatio = (alignment.interOcularDistancePx / w).coerceIn(0f, 1f)
            val eyeOpeningRatio = if (eyeWidth > 1f) (eyeHeight / eyeWidth).coerceIn(0f, 1f) else 0.34f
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

                val cheekWidth = if (cheekBand.size >= 2) (cheekBand.maxOf { it.x } - cheekBand.minOf { it.x }).coerceAtLeast(1f) else w
                val jawWidth = if (jawBand.size >= 2) (jawBand.maxOf { it.x } - jawBand.minOf { it.x }).coerceAtLeast(1f) else w * 0.76f
                val chinWidth = if (chinBand.size >= 2) (chinBand.maxOf { it.x } - chinBand.minOf { it.x }).coerceAtLeast(1f) else jawWidth * 0.55f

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

            val eyeNoiseDamp = if (input.hasGlassesHint || input.isLowLight) 0.85f else 1.0f
            val landmarkFemaleWeighted = landmarks.landmarkFemaleHint * visualReliability * eyeNoiseDamp
            val combinedJawMale = max(input.jawlineMaleHint.coerceIn(0f, 1f), landmarks.jawlineMaleHint)

            val clampedSmoothness = input.skinSmoothnessScore.coerceIn(0f, 1f)
            val isCleanShavenSmooth = input.beardMustacheScore <= 0.16f && clampedSmoothness >= 0.54f
            val cleanFacePrimaryBonus = if (isCleanShavenSmooth && input.maleVisualScore < 0.74f && combinedJawMale < 0.30f) {
                (0.08f + ((clampedSmoothness - 0.54f).coerceAtLeast(0f) * 0.24f)).coerceIn(0.08f, 0.18f) * visualReliability
            } else {
                0f
            }
            val smoothFemaleHint = if (input.beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK && clampedSmoothness >= 0.58f) {
                (((clampedSmoothness - 0.56f) * 0.24f).coerceIn(0f, 0.10f) * visualReliability) + cleanFacePrimaryBonus
            } else {
                cleanFacePrimaryBonus
            }
            val roughMaleHint = if (clampedSmoothness <= 0.38f) {
                ((0.40f - clampedSmoothness) * 0.18f).coerceIn(0f, 0.08f) * visualReliability
            } else {
                0f
            }

            val shr = input.shoulderToHipRatio
            val silhouetteFemaleHint = when {
                shr != null && shr in 0.55f..1.08f -> ((1.10f - shr) * 0.24f).coerceIn(0f, 0.10f)
                else -> 0f
            }
            val silhouetteMaleHint = when {
                shr != null && shr >= 1.22f -> ((shr - 1.20f) * 0.22f).coerceIn(0f, 0.10f)
                else -> 0f
            }
            val totalBodyFemaleHint = (input.bodyFemaleHint.coerceIn(0f, 1f) + silhouetteFemaleHint).coerceIn(0f, 1f)
            val totalBodyMaleHint = (input.bodyMaleHint.coerceIn(0f, 1f) + silhouetteMaleHint).coerceIn(0f, 1f)
            val browMaleWeighted = input.browProminenceMaleHint.coerceIn(0f, 0.35f) * visualReliability

            val isAmbiguousForAudio = input.isLowLight ||
                input.hasGlassesHint ||
                alignment.alignmentQuality < 0.72f ||
                abs(input.headEulerAngleY) >= 20f ||
                input.femaleVisualScore in 0.36f..0.58f ||
                input.maleVisualScore in 0.36f..0.58f
            val isBalancedBorderline = input.femaleVisualScore in 0.32f..0.64f || input.maleVisualScore in 0.32f..0.64f
            val audioWeightCap = when {
                isAmbiguousForAudio -> MAX_AUDIO_WEIGHT_AMBIGUOUS
                isBalancedBorderline -> MAX_AUDIO_WEIGHT_BALANCED
                else -> 0f
            }
            val allowMaleAudioCue = input.secondaryMaleAudio &&
                audioWeightCap > 0f &&
                !input.isRevealingClothing &&
                !(input.beardMustacheScore <= 0.16f && input.femaleVisualScore >= 0.44f)

            val femaleScore = computeFemaleFeatureScore(
                baseFemaleScore = input.femaleVisualScore,
                beardMustacheScore = input.beardMustacheScore,
                bodyFemaleHint = totalBodyFemaleHint,
                landmarkFemaleHint = landmarkFemaleWeighted,
                skinSmoothFemaleHint = smoothFemaleHint,
                secondaryFemaleAudio = input.secondaryFemaleAudio && audioWeightCap > 0f,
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

            if (isFemaleRevealingOverride(
                    isRevealingClothing = input.isRevealingClothing,
                    beardMustacheScore = input.beardMustacheScore,
                    femaleVisualScore = input.femaleVisualScore,
                    maleVisualScore = input.maleVisualScore,
                    hasBodyCoverage = input.bodyBox != null || input.isRevealingClothing,
                    hasFace = input.faceBox != null
                )
            ) {
                val conf = max(femaleSignals, 0.96f)
                val bodyRect = input.bodyBox ?: input.faceBox?.let(::expandToBodyBounds)
                logAudit(
                    "UnifiedAuditEngine",
                    "OVERRIDE_LINGERIE_BODY trackId=${input.trackId} selectedCategory=$selectedGender label=FEMALE confidence=${formatConf(conf)} mode=BODY"
                )
                return AuditFeatureDecision(
                    sex = DetectedSex.FEMALE,
                    confidence = conf,
                    femaleProbability = max(femaleProb, 0.96f),
                    maleProbability = min(maleProb, 0.04f),
                    isFemaleLingerieOverride = true,
                    forceBlur = true,
                    isInstantPreBlur = true,
                    effectiveMode = BlurMode.BODY,
                    blurBox = bodyRect,
                    reason = "FEMALE_LINGERIE_OVERRIDE",
                    alignment = alignment,
                    landmarks = landmarks,
                    signature = signature
                )
            }

            val hasExplicitBeard = input.beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK
            val clearCleanFemaleMatch = selectedGender == TargetGender.WOMEN &&
                !hasExplicitBeard &&
                input.beardMustacheScore < 0.30f &&
                femaleSignals >= 0.46f &&
                femaleSignals > maleSignals + 0.02f
            val detectedSex = when {
                hasExplicitBeard && maleSignals >= 0.58f && input.femaleVisualScore < 0.78f -> DetectedSex.MALE
                clearCleanFemaleMatch -> DetectedSex.FEMALE
                maleSignals - femaleSignals >= 0.16f && maleSignals >= STRONG_MALE_THRESHOLD -> DetectedSex.MALE
                femaleSignals - maleSignals >= 0.09f && femaleSignals >= STRONG_FEMALE_THRESHOLD -> DetectedSex.FEMALE
                else -> DetectedSex.UNCERTAIN
            }

            if (detectedSex == DetectedSex.UNCERTAIN) {
                val effectiveMode = if (input.faceBox == null && input.bodyBox != null) BlurMode.BODY else selectedMode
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
                    forceBlur = true,
                    isInstantPreBlur = true,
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
                input.isRevealingClothing && detectedSex == DetectedSex.FEMALE -> BlurMode.BODY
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
                if (bodyFemaleHint > 0f) score = max(score, (score + bodyFemaleHint * 0.14f).coerceIn(0f, 1f))
                if (landmarkFemaleHint > 0f) score = (score + landmarkFemaleHint * 0.18f).coerceIn(0f, 1f)
                if (skinSmoothFemaleHint > 0f) score = (score + skinSmoothFemaleHint).coerceIn(0f, 1f)
                if (secondaryFemaleAudio && audioWeightCap > 0f && rawMaleVisual < 0.58f) {
                    val delta = (MAX_AUDIO_SCORE_DELTA * (audioWeightCap.coerceIn(0f, MAX_AUDIO_WEIGHT_AMBIGUOUS) / MAX_AUDIO_WEIGHT_AMBIGUOUS))
                        .coerceIn(0f, MAX_AUDIO_SCORE_DELTA)
                    score = (score + delta).coerceIn(0f, 1f)
                }
            } else {
                score *= 0.15f
            }
            if (isRevealingClothing && beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK) {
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
            if (jawlineMaleHint > 0f) score = (score + jawlineMaleHint * 0.16f).coerceIn(0f, 1f)
            if (browMaleHint > 0f) score = (score + browMaleHint).coerceIn(0f, 1f)
            if (bodyMaleHint > 0f) score = (score + bodyMaleHint * 0.10f).coerceIn(0f, 1f)
            if (beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK) score = max(score, 0.92f)
            if (secondaryMaleAudio && audioWeightCap > 0f && rawFemaleVisual < 0.48f) {
                val delta = (MAX_AUDIO_SCORE_DELTA * (audioWeightCap.coerceIn(0f, MAX_AUDIO_WEIGHT_AMBIGUOUS) / MAX_AUDIO_WEIGHT_AMBIGUOUS))
                    .coerceIn(0f, MAX_AUDIO_SCORE_DELTA)
                score = (score + delta).coerceIn(0f, 1f)
            }
            return score.coerceIn(0f, 1f)
        }

        fun isFemaleRevealingOverride(
            isRevealingClothing: Boolean,
            beardMustacheScore: Float,
            femaleVisualScore: Float,
            maleVisualScore: Float,
            hasBodyCoverage: Boolean = true,
            hasFace: Boolean = true
        ): Boolean {
            val effectiveCoverage = hasBodyCoverage || isRevealingClothing
            if (!isRevealingClothing || !effectiveCoverage) return false
            if (beardMustacheScore >= 0.75f) return false
            val liftedFemale = max(femaleVisualScore.coerceIn(0f, 1f), 0.75f)
            return maleVisualScore.coerceIn(0f, 1f) < 0.78f && (liftedFemale >= 0.35f || !hasFace)
        }

        private fun resolveBlurBox(
            effectiveMode: BlurMode,
            faceBox: RectF?,
            bodyBox: RectF?
        ): RectF? = when (effectiveMode) {
            BlurMode.BODY -> bodyBox ?: faceBox?.let(::expandToBodyBounds)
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
                val strongMaleWithoutFemale = maleVisualScore >= 0.74f && femaleVisualScore < 0.58f
                val facialHair = beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK && femaleVisualScore < 0.78f
                val beardAndVoice = beardMustacheScore >= 0.38f && voiceMaleScore >= 0.68f && femaleVisualScore < 0.50f
                strongMaleWithoutFemale || facialHair || beardAndVoice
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

object FourStageAuditPipeline {

    data class PipelineConfig(
        val selectedGender: TargetGender,
        val selectedMode: BlurMode,
        val hasExistingLock: Boolean = false,
        val audioWeightCap: Float = UnifiedAuditEngine.MAX_AUDIO_WEIGHT_BALANCED,
        val femaleEmbeddingThreshold: Float = 0.56f,
        val maleEmbeddingThreshold: Float = 0.62f
    )

    data class PipelineResult(
        val decision: AuditFeatureDecision,
        val femaleSimilarity: Float,
        val maleSimilarity: Float,
        val robustnessScore: Float
    )

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        val n = minOf(a.size, b.size)
        if (n == 0) return 0f
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in 0 until n) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        val denom = sqrt(normA) * sqrt(normB)
        return if (denom > 1e-6) (dot / denom).toFloat().coerceIn(-1f, 1f) else 0f
    }

    private val femalePrototype = floatArrayOf(
        0.85f, 0.15f, 0.05f, 0.70f, 0.45f, 0.42f, 0.42f, 0.12f, 0.34f, 1.15f,
        0.75f, 0.15f, 0.10f, 0.32f, 0.78f, 0.08f, 0.52f, 0.90f, 0.88f, 0.92f
    )

    private val malePrototype = floatArrayOf(
        0.18f, 0.86f, 0.65f, 0.88f, 0.78f, 0.36f, 0.30f, 0.05f, 0.46f, 1.22f,
        0.15f, 0.78f, 0.35f, 0.08f, 0.36f, 0.28f, 0.62f, 0.90f, 0.88f, 0.92f
    )

    fun run(
        input: AuditFeatureInput,
        config: PipelineConfig,
        browDensityHint: Float = 0.5f,
        externalEmbedding: FloatArray? = null
    ): PipelineResult {
        val baseDecision = UnifiedAuditEngine.evaluateFeatureAudit(
            input = input,
            selectedGender = config.selectedGender,
            selectedMode = config.selectedMode,
            hasExistingLock = config.hasExistingLock
        )

        val vectorToCompare = externalEmbedding ?: baseDecision.signature.normalizedVector
        val femaleSim = ((cosineSimilarity(vectorToCompare, femalePrototype) + 1f) * 0.5f).coerceIn(0f, 1f)
        val maleSim = ((cosineSimilarity(vectorToCompare, malePrototype) + 1f) * 0.5f).coerceIn(0f, 1f)

        val conditionPenalty =
            (if (input.isLowLight) 0.08f else 0f) +
                (if (input.hasGlassesHint) 0.06f else 0f) +
                (if (input.isExpressionShifted) 0.05f else 0f) +
                (abs(input.ageMaturityHint - 0.5f) * 0.10f)
        val robustness = (baseDecision.signature.robustnessFactor - conditionPenalty).coerceIn(0.35f, 1f)

        if (baseDecision.isFemaleLingerieOverride) {
            val forcedBodyBox = input.bodyBox ?: input.faceBox?.let(UnifiedAuditEngine::expandToBodyBounds)
            return PipelineResult(
                decision = baseDecision.copy(
                    forceBlur = true,
                    isInstantPreBlur = true,
                    effectiveMode = BlurMode.BODY,
                    blurBox = forcedBodyBox
                ),
                femaleSimilarity = max(femaleSim, 0.95f),
                maleSimilarity = minOf(maleSim, 0.10f),
                robustnessScore = robustness
            )
        }

        val cappedAudio = config.audioWeightCap.coerceIn(0f, UnifiedAuditEngine.MAX_AUDIO_WEIGHT_AMBIGUOUS)
        val browFemaleAdjustment = ((0.5f - browDensityHint.coerceIn(0f, 1f)) * 0.08f)
        val adjustedFemaleProb = (
            baseDecision.femaleProbability * 0.65f +
                femaleSim * 0.35f +
                browFemaleAdjustment +
                if (input.secondaryFemaleAudio) cappedAudio * 0.05f else 0f
            ).coerceIn(0f, 1f)

        val adjustedMaleProb = (
            baseDecision.maleProbability * 0.65f +
                maleSim * 0.35f -
                browFemaleAdjustment +
                if (input.secondaryMaleAudio && input.beardMustacheScore >= 0.25f) cappedAudio * 0.04f else 0f
            ).coerceIn(0f, 1f)

        val refinedSex = when {
            input.beardMustacheScore >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK &&
                adjustedMaleProb >= config.maleEmbeddingThreshold -> DetectedSex.MALE
            adjustedFemaleProb - adjustedMaleProb >= 0.08f &&
                adjustedFemaleProb >= config.femaleEmbeddingThreshold -> DetectedSex.FEMALE
            adjustedMaleProb - adjustedFemaleProb >= 0.12f &&
                adjustedMaleProb >= config.maleEmbeddingThreshold -> DetectedSex.MALE
            else -> DetectedSex.UNCERTAIN
        }

        val refinedDecision = if (refinedSex == DetectedSex.UNCERTAIN) {
            val box = resolveBox(config.selectedMode, input.faceBox, input.bodyBox)
            baseDecision.copy(
                sex = DetectedSex.UNCERTAIN,
                forceBlur = true,
                isInstantPreBlur = true,
                blurBox = box,
                reason = "PIPELINE_PRE_BLUR_UNCERTAIN"
            )
        } else {
            val matches = when (config.selectedGender) {
                TargetGender.WOMEN -> refinedSex == DetectedSex.FEMALE
                TargetGender.MEN -> refinedSex == DetectedSex.MALE
            }
            val mode = if (input.isRevealingClothing && refinedSex == DetectedSex.FEMALE) {
                BlurMode.BODY
            } else {
                config.selectedMode
            }
            baseDecision.copy(
                sex = refinedSex,
                confidence = if (refinedSex == DetectedSex.FEMALE) adjustedFemaleProb else adjustedMaleProb,
                femaleProbability = adjustedFemaleProb,
                maleProbability = adjustedMaleProb,
                forceBlur = matches,
                isInstantPreBlur = false,
                effectiveMode = mode,
                blurBox = if (matches) resolveBox(mode, input.faceBox, input.bodyBox) else null,
                reason = if (matches) "PIPELINE_MATCH" else "PIPELINE_EXCLUDED"
            )
        }

        return PipelineResult(
            decision = refinedDecision,
            femaleSimilarity = femaleSim,
            maleSimilarity = maleSim,
            robustnessScore = robustness
        )
    }

    private fun resolveBox(mode: BlurMode, faceBox: RectF?, bodyBox: RectF?): RectF? = when (mode) {
        BlurMode.BODY -> bodyBox ?: faceBox?.let(UnifiedAuditEngine::expandToBodyBounds)
        BlurMode.FACE, BlurMode.EYES -> faceBox ?: bodyBox
    }
}
