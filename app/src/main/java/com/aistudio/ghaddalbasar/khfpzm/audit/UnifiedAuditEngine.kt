package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.PointF
import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

enum class TargetGender { WOMEN, MEN }
enum class BlurMode { FACE, BODY, EYES }
enum class DetectedSex { FEMALE, MALE, UNCERTAIN }

/**
 * Stage 1 (Pre-processing): Upright alignment metrics derived from ML Kit eyes & center landmarks.
 */
data class FaceAlignmentSpec(
    val rollAngleDeg: Float,
    val interOcularDistancePx: Float,
    val isUprightReliable: Boolean,
    val alignmentQuality: Float
)

/**
 * Stage 2 (Facial Landmarks): Lightweight geometric ratios from ML Kit face contour and eye points
 * covering inter-ocular spacing, cheekbone-to-jawline width/sharpness, chin taper, and face aspect.
 */
data class FacialLandmarkFeatures(
    val interOcularRatio: Float,
    val eyeOpeningRatio: Float,
    val jawToCheekRatio: Float,
    val faceAspectRatio: Float,
    val jawlineMaleHint: Float,
    val landmarkFemaleHint: Float,
    val hasRichContour: Boolean
)

/**
 * Stage 3 (Feature Extraction): Compact normalized multi-cue vector fusing LiteRT probabilities,
 * beard/stubble texture, alignment reliability, and facial landmark geometry.
 */
data class DeepFeatureSignature(
    val vector: FloatArray,
    val fusedFemaleScore: Float,
    val fusedMaleScore: Float,
    val visualReliability: Float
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
    val eyeWidth: Float = 0f,
    val eyeHeight: Float = 0f,
    val headEulerAngleZ: Float = 0f,
    val headEulerAngleY: Float = 0f,
    val lightingAsymmetry: Float = 0f
)

data class AuditFeatureDecision(
    val sex: DetectedSex,
    val confidence: Float,
    val isFemaleLingerieOverride: Boolean,
    val forceBlur: Boolean,
    val isInstantPreBlur: Boolean,
    val effectiveMode: BlurMode,
    val blurBox: RectF?,
    val reason: String,
    val alignment: FaceAlignmentSpec? = null,
    val landmarks: FacialLandmarkFeatures? = null,
    val signature: DeepFeatureSignature? = null
)

/**
 * محرك التدقيق الموحد لتطبيق غض البصر (معتمد حصرياً على إشارات ML Kit / LiteRT المحلية):
 * - ينفذ 4 مراحل خفيفة وسريعة:
 *   1) المعالجة المسبقة ومحاذاة الوجه (Pre-processing & Alignment).
 *   2) تحديد المعالم الهندسية (Facial Landmarks: العينان، الحاجبان، الوجنتان، الفك، الذقن).
 *   3) استخراج بصمة ميزات رقمية خفيفة (Feature Extraction Vector).
 *   4) التصنيف واتخاذ القرار مع أولوية كاملة للصورة على الصوت كإشارة ثانوية فقط.
 * - Pre-Blur فوري للحالات غير المحسومة لمنع أي وميض قبل أن تلاحظ العين.
 * - قاعدة لا تُستثنى: حتى في وضع الرجال (MEN)، إذا ظهرت امرأة بملابس داخلية أو كاشفة يُصعَّد التمويه فوراً إلى كامل الجسم (BODY).
 * - قفل جلسة دائم طوال وجود الهدف دون أي مؤقت إسقاط دوري، ولا يُحذف إلا بعد غياب فعلي يتجاوز gracePeriodMs.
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

            val femaleVisualForOverride = computeFemaleFeatureScore(
                baseFemaleScore = signal.femaleVisualScore,
                beardMustacheScore = signal.beardMustacheScore,
                bodyFemaleHint = 0f,
                landmarkFemaleHint = 0f,
                isRevealingClothing = signal.isRevealingClothing
            )
            val maleVisualForOverride = computeMaleFeatureScore(
                baseMaleScore = signal.maleVisualScore,
                beardMustacheScore = signal.beardMustacheScore,
                jawlineMaleHint = 0f,
                secondaryMaleAudio = voiceMale >= 0.58f,
                rawFemaleVisual = signal.femaleVisualScore
            )
            val isRevealingOverride = isFemaleRevealingOverride(
                beardMustacheScore = signal.beardMustacheScore,
                isRevealingClothing = signal.isRevealingClothing,
                hasBodyCoverage = signal.bodyBox != null || signal.bounds.height() > 0f,
                hasFace = signal.faceScore > 0.2f,
                femaleScore = femaleVisualForOverride,
                maleScore = maleVisualForOverride
            )

            // Mandatory rule: even when selectedGender == MEN, a female in revealing/lingerie attire
            // bypasses opposite-gender & child exclusion and immediately locks with BODY blur.
            if (!isRevealingOverride) {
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
                isRevealingOverride -> max(femaleVisualForOverride, 0.95f)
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

        private const val STRONG_MALE_THRESHOLD = 0.72f
        private const val STRONG_FEMALE_THRESHOLD = 0.65f

        fun acceptThresholdFor(selectedGender: TargetGender): Float = when (selectedGender) {
            TargetGender.WOMEN -> WOMEN_ACCEPT_THRESHOLD
            TargetGender.MEN -> MEN_ACCEPT_THRESHOLD
        }

        /**
         * Stage 1 — Pre-processing & Alignment: computes upright roll angle and inter-ocular scale
         * from ML Kit eye positions so tilted/angled faces normalize reliably.
         */
        fun computeAlignmentSpec(
            faceBox: RectF?,
            leftEye: PointF?,
            rightEye: PointF?,
            headEulerAngleZ: Float,
            headEulerAngleY: Float
        ): FaceAlignmentSpec {
            val rollDeg = if (leftEye != null && rightEye != null) {
                val dx = rightEye.x - leftEye.x
                val dy = rightEye.y - leftEye.y
                if (abs(dx) > 1f || abs(dy) > 1f) {
                    Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat().coerceIn(-60f, 60f)
                } else {
                    headEulerAngleZ.coerceIn(-60f, 60f)
                }
            } else {
                headEulerAngleZ.coerceIn(-60f, 60f)
            }
            val iod = if (leftEye != null && rightEye != null) {
                hypot((rightEye.x - leftEye.x).toDouble(), (rightEye.y - leftEye.y).toDouble()).toFloat()
            } else {
                (faceBox?.width() ?: 0f) * 0.38f
            }
            val yawPenalty = (abs(headEulerAngleY) / 70f).coerceIn(0f, 0.55f)
            val rollPenalty = (abs(rollDeg) / 75f).coerceIn(0f, 0.35f)
            val quality = (1f - yawPenalty - rollPenalty).coerceIn(0.15f, 1f)
            return FaceAlignmentSpec(
                rollAngleDeg = rollDeg,
                interOcularDistancePx = iod,
                isUprightReliable = quality >= 0.52f && (faceBox?.width() ?: 0f) >= 24f,
                alignmentQuality = quality
            )
        }

        /**
         * Stage 2 — Facial Landmarks: computes cheekbone-to-jawline ratio, eye spacing ratio,
         * and gentle geometric male/female cues from ML Kit contours & eye points.
         */
        fun extractGeometricLandmarkFeatures(
            faceBox: RectF?,
            faceContour: List<PointF>,
            alignment: FaceAlignmentSpec,
            eyeWidth: Float,
            eyeHeight: Float
        ): FacialLandmarkFeatures {
            val w = (faceBox?.width() ?: 0f).coerceAtLeast(1f)
            val h = (faceBox?.height() ?: 0f).coerceAtLeast(1f)
            val interOcularRatio = (alignment.interOcularDistancePx / w).coerceIn(0f, 1f)
            val eyeOpeningRatio = if (eyeWidth > 1f) (eyeHeight / eyeWidth).coerceIn(0f, 1f) else 0.34f
            val faceAspectRatio = (h / w).coerceIn(0.6f, 2.0f)

            var jawToCheek = 0.78f
            var hasRichContour = false
            if (faceContour.size >= 12 && faceBox != null) {
                hasRichContour = true
                val topBound = faceBox.top
                val midLowY = topBound + h * 0.50f
                val cheekBand = faceContour.filter { it.y in (topBound + h * 0.32f)..(topBound + h * 0.62f) }
                val jawBand = faceContour.filter { it.y in (topBound + h * 0.70f)..(topBound + h * 0.94f) }
                val cheekWidth = if (cheekBand.size >= 2) {
                    (cheekBand.maxOf { it.x } - cheekBand.minOf { it.x }).coerceAtLeast(1f)
                } else {
                    w
                }
                val jawWidth = if (jawBand.size >= 2) {
                    (jawBand.maxOf { it.x } - jawBand.minOf { it.x }).coerceAtLeast(1f)
                } else {
                    w * 0.76f
                }
                // Check chin taper below mid-lower band as additional geometric cue
                val lowerPts = faceContour.count { it.y >= midLowY }
                if (lowerPts >= 4) {
                    jawToCheek = (jawWidth / cheekWidth).coerceIn(0.50f, 1.05f)
                }
            }

            // Conservative geometric bias: broader/squarer jaw nudges slightly male;
            // softer/tapered jaw with wider eye opening nudges slightly female.
            val jawMaleHint = if (hasRichContour && jawToCheek >= 0.84f) {
                ((jawToCheek - 0.82f) * 2.2f).coerceIn(0f, 0.35f)
            } else {
                0f
            }
            val femaleHint = if (hasRichContour && jawToCheek <= 0.72f) {
                ((0.74f - jawToCheek) * 1.9f + if (eyeOpeningRatio >= 0.36f) 0.08f else 0f).coerceIn(0f, 0.35f)
            } else if (eyeOpeningRatio >= 0.40f && alignment.isUprightReliable) {
                0.08f
            } else {
                0f
            }

            return FacialLandmarkFeatures(
                interOcularRatio = interOcularRatio,
                eyeOpeningRatio = eyeOpeningRatio,
                jawToCheekRatio = jawToCheek,
                faceAspectRatio = faceAspectRatio,
                jawlineMaleHint = jawMaleHint,
                landmarkFemaleHint = femaleHint,
                hasRichContour = hasRichContour
            )
        }

        /**
         * Stage 3 — Feature Extraction: builds a compact normalized feature signature vector
         * combining LiteRT scores, beard/stubble cues, landmark ratios, and lighting reliability.
         */
        fun extractFeatureSignature(
            input: AuditFeatureInput,
            alignment: FaceAlignmentSpec,
            landmarks: FacialLandmarkFeatures
        ): DeepFeatureSignature {
            val lightingPenalty = (input.lightingAsymmetry * 0.35f).coerceIn(0f, 0.25f)
            val visualReliability = (alignment.alignmentQuality * (1f - lightingPenalty)).coerceIn(0.20f, 1f)
            val combinedJawMale = max(input.jawlineMaleHint.coerceIn(0f, 1f), landmarks.jawlineMaleHint)

            val femaleScore = computeFemaleFeatureScore(
                baseFemaleScore = input.femaleVisualScore,
                beardMustacheScore = input.beardMustacheScore,
                bodyFemaleHint = input.bodyFemaleHint,
                landmarkFemaleHint = landmarks.landmarkFemaleHint * visualReliability,
                isRevealingClothing = input.isRevealingClothing
            )
            val maleScore = computeMaleFeatureScore(
                baseMaleScore = input.maleVisualScore,
                beardMustacheScore = input.beardMustacheScore,
                jawlineMaleHint = combinedJawMale * visualReliability,
                secondaryMaleAudio = input.secondaryMaleAudio,
                rawFemaleVisual = input.femaleVisualScore
            )

            val vector = floatArrayOf(
                input.femaleVisualScore.coerceIn(0f, 1f),
                input.maleVisualScore.coerceIn(0f, 1f),
                input.beardMustacheScore.coerceIn(0f, 1f),
                landmarks.jawToCheekRatio,
                landmarks.interOcularRatio,
                landmarks.eyeOpeningRatio,
                landmarks.faceAspectRatio,
                visualReliability
            )
            return DeepFeatureSignature(
                vector = vector,
                fusedFemaleScore = femaleScore,
                fusedMaleScore = maleScore,
                visualReliability = visualReliability
            )
        }

        /**
         * Stage 4 — Classification & Decision: executes all 4 stages with full visual priority over
         * secondary audio, instant Pre-Blur for uncertain targets, and mandatory BODY escalation for
         * revealing/lingerie females even when selectedGender == MEN.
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
                headEulerAngleZ = input.headEulerAngleZ,
                headEulerAngleY = input.headEulerAngleY
            )
            val landmarks = extractGeometricLandmarkFeatures(
                faceBox = input.faceBox,
                faceContour = input.faceContour,
                alignment = alignment,
                eyeWidth = input.eyeWidth,
                eyeHeight = input.eyeHeight
            )
            val signature = extractFeatureSignature(input, alignment, landmarks)
            val femaleSignals = signature.fusedFemaleScore
            val maleSignals = signature.fusedMaleScore

            // Mandatory rule: even when selectedGender == MEN, a revealing/lingerie female immediately escalates to BODY.
            if (isFemaleRevealingOverride(
                    beardMustacheScore = input.beardMustacheScore,
                    isRevealingClothing = input.isRevealingClothing,
                    hasBodyCoverage = input.bodyBox != null,
                    hasFace = input.faceBox != null,
                    femaleScore = femaleSignals,
                    maleScore = maleSignals
                )
            ) {
                return AuditFeatureDecision(
                    sex = DetectedSex.FEMALE,
                    confidence = max(femaleSignals, 0.95f),
                    isFemaleLingerieOverride = true,
                    forceBlur = true,
                    isInstantPreBlur = true,
                    effectiveMode = BlurMode.BODY,
                    blurBox = input.bodyBox ?: input.faceBox,
                    reason = "FEMALE_LINGERIE_OVERRIDE",
                    alignment = alignment,
                    landmarks = landmarks,
                    signature = signature
                )
            }

            // Full priority to visual features (face, jaw, beard/mustache, body structure).
            val hasExplicitBeard = input.beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK
            val detectedSex = when {
                hasExplicitBeard && maleSignals >= 0.60f && input.femaleVisualScore < 0.78f -> DetectedSex.MALE
                maleSignals - femaleSignals >= 0.18f && maleSignals >= STRONG_MALE_THRESHOLD -> DetectedSex.MALE
                femaleSignals - maleSignals >= 0.14f && femaleSignals >= STRONG_FEMALE_THRESHOLD -> DetectedSex.FEMALE
                else -> DetectedSex.UNCERTAIN
            }

            // Instant Pre-Blur for uncertain/unverified detections to prevent any visible flash.
            if (detectedSex == DetectedSex.UNCERTAIN) {
                val shouldPreBlur = selectedGender == TargetGender.WOMEN || !hasExistingLock
                val effectiveMode = if (input.faceBox == null && input.bodyBox != null) {
                    BlurMode.BODY
                } else {
                    selectedMode
                }
                val blurBox = if (shouldPreBlur) {
                    resolveBlurBox(effectiveMode, input.faceBox, input.bodyBox)
                } else {
                    null
                }
                return AuditFeatureDecision(
                    sex = DetectedSex.UNCERTAIN,
                    confidence = max(femaleSignals, maleSignals),
                    isFemaleLingerieOverride = false,
                    forceBlur = shouldPreBlur,
                    isInstantPreBlur = shouldPreBlur,
                    effectiveMode = effectiveMode,
                    blurBox = blurBox,
                    reason = "INSTANT_PRE_BLUR_UNCERTAIN",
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

            return AuditFeatureDecision(
                sex = detectedSex,
                confidence = if (detectedSex == DetectedSex.FEMALE) femaleSignals else maleSignals,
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
            isRevealingClothing: Boolean
        ): Float {
            var score = baseFemaleScore.coerceIn(0f, 1f)
            if (beardMustacheScore < BEARD_MUSTACHE_ENTRY_BLOCK) {
                if (bodyFemaleHint > 0f) {
                    score = max(score, (score + bodyFemaleHint * 0.14f).coerceIn(0f, 1f))
                }
                if (landmarkFemaleHint > 0f) {
                    score = (score + landmarkFemaleHint * 0.18f).coerceIn(0f, 1f)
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
            secondaryMaleAudio: Boolean,
            rawFemaleVisual: Float
        ): Float {
            var score = baseMaleScore.coerceIn(0f, 1f)
            if (jawlineMaleHint > 0f) {
                score = (score + jawlineMaleHint * 0.16f).coerceIn(0f, 1f)
            }
            if (beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK) {
                score = max(score, 0.92f)
            }
            // Audio is strictly secondary: only nudges ambiguous/borderline visuals, never overrides a clear woman.
            if (secondaryMaleAudio && rawFemaleVisual < 0.55f) {
                score = (score + 0.08f).coerceIn(0f, 1f)
            }
            return score.coerceIn(0f, 1f)
        }

        private fun isFemaleRevealingOverride(
            beardMustacheScore: Float,
            isRevealingClothing: Boolean,
            hasBodyCoverage: Boolean,
            hasFace: Boolean,
            femaleScore: Float,
            maleScore: Float
        ): Boolean {
            if (beardMustacheScore >= BEARD_MUSTACHE_ENTRY_BLOCK) return false
            if (!isRevealingClothing) return false
            if (!hasBodyCoverage) return false
            return maleScore < 0.50f && (femaleScore >= 0.45f || !hasFace)
        }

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
