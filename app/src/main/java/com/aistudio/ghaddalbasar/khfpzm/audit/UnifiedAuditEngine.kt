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

            val acceptThreshold = acceptThresholdFor(
