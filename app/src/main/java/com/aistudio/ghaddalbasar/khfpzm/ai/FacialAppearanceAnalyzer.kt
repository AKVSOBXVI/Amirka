package com.aistudio.ghaddalbasar.khfpzm.ai

import android.graphics.PointF
import android.graphics.RectF
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import kotlin.math.abs
import kotlin.math.max

/**
 * Probabilistic structural facial & body-proportion cues extracted from ML Kit landmarks,
 * contours, and optional pose measurements.
 */
data class FacialStructureCues(
    val faceAspectRatio: Float?,
    val jawToFaceWidthRatio: Float?,
    val chinSharpnessRatio: Float?,
    val browToEyeSpacingRatio: Float?,
    val landmarksAvailable: Boolean,
    val browArchRatio: Float? = null,
    val browThicknessRatio: Float? = null,
    val browRidgeProminenceHint: Float? = null,
    val cheekFullnessRatio: Float? = null,
    val noseToFaceRatio: Float? = null,
    val shoulderToHipRatio: Float? = null,
    val waistToHipRatio: Float? = null
)

data class EnsembleCueEvaluation(
    val femaleCueCount: Int,
    val maleCueCount: Int,
    val femaleWeightSum: Float,
    val maleWeightSum: Float,
    val netProbabilityDelta: Float,
    val verifiedFacialHairScore: Float,
    val isJuvenileCautious: Boolean,
    val coOccurrenceConfirmed: Boolean,
    val maleProfileMatched: Boolean = false,
    val femaleProfileMatched: Boolean = false,
    val profileMatch: String = "NEUTRAL_PROFILE"
)

data class MaleStructuralProfile(
    val name: String = "MALE_PROFILE",
    val jawMinWidthRatio: Float = 0.86f,
    val chinMinBroadnessRatio: Float = 0.50f,
    val browMaxEyeSpacingRatio: Float = 0.068f,
    val browMaxArchRatio: Float = 0.06f,
    val browRidgeMinProminence: Float = 0.58f,
    val cheekMaxFullnessRatio: Float = 1.11f,
    val noseMinFaceRatio: Float = 0.27f,
    val shoulderToHipMinRatio: Float = 1.22f,
    val verifiedFacialHairMinScore: Float = 0.22f,
    val verifiedFacialHairHardBlockScore: Float = 0.30f,
    val minCoOccurringCues: Int = 2
)

data class FemaleStructuralProfile(
    val name: String = "FEMALE_PROFILE",
    val jawMaxWidthRatio: Float = 0.75f,
    val chinMaxSharpnessRatio: Float = 0.36f,
    val browMinEyeSpacingRatio: Float = 0.100f,
    val browMinArchRatio: Float = 0.11f,
    val browMaxThicknessRatio: Float = 0.045f,
    val browRidgeMaxProminence: Float = 0.45f,
    val cheekMinFullnessRatio: Float = 1.22f,
    val noseMaxFaceRatio: Float = 0.21f,
    val shoulderToHipMaxRatio: Float = 1.06f,
    val waistToHipMaxRatio: Float = 0.78f,
    val absentFacialHairMaxScore: Float = 0.14f,
    val minCoOccurringCues: Int = 2
)

data class ModelOutputOrientationCheck(
    val maleProbability: Float,
    val femaleProbability: Float,
    val probabilitySumValid: Boolean,
    val inversionSuspected: Boolean,
    val warningReason: String
)

data class FacialAppearanceReport(
    val predictedGender: DetectedGender,
    val femaleProbability: Float,
    val maleProbability: Float,
    val confidence: Float,
    val isUncertain: Boolean,
    val uncertaintyReasons: List<String>,
    val structureCues: FacialStructureCues,
    val facialHairScore: Float,
    val shadowLikely: Boolean,
    val modelScoreAvailable: Boolean,
    val modelSourceLabel: String,
    val femaleCueCount: Int = 0,
    val maleCueCount: Int = 0,
    val isJuvenileCautious: Boolean = false,
    val ensembleAdjustment: Float = 0f,
    val decisionReason: String = "ensemble_undetermined",
    val orientationCheck: ModelOutputOrientationCheck? = null,
    val profileMatch: String = "NEUTRAL_PROFILE",
    val maleProfileMatched: Boolean = false,
    val femaleProfileMatched: Boolean = false
) {
    /**
     * Strict filter policy:
     * - `WOMEN_ONLY`: NEVER blurs `MALE`, verified facial hair (`>= 0.30f`), or `UNKNOWN`
     *   (ignores `blurUnknownFallback = true` by mandate).
     * - `MEN_ONLY`: NEVER blurs `FEMALE` or `UNKNOWN` (`OVERRIDE_LINGERIE_BODY` bypasses at call site).
     * - `WOMEN_AND_MEN`: blurs all detected subjects.
     */
    fun shouldBlurForFilter(
        personFilter: PersonFilter,
        blurUnknownFallback: Boolean = false
    ): Boolean = when (personFilter) {
        PersonFilter.WOMEN_AND_MEN -> true
        PersonFilter.WOMEN_ONLY ->
            predictedGender == DetectedGender.FEMALE &&
                facialHairScore < FacialAppearanceAnalyzer.VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD
        PersonFilter.MEN_ONLY ->
            predictedGender == DetectedGender.MALE
    }
}

enum class ActiveBlurLayer {
    LAYER_A,
    LAYER_B
}

data class DualLayerFrame(
    val trackId: String,
    val unifiedBounds: RectF,
    val layerAAlpha: Float,
    val layerBAlpha: Float,
    val frontLayer: ActiveBlurLayer,
    val isOverrideLingerieBody: Boolean = false,
    val layerABounds: RectF = RectF(unifiedBounds),
    val layerBBounds: RectF = RectF(unifiedBounds)
)

/**
 * Predictive A/B layer coordinator using identical unified bounds (exact same width, height, and RectF)
 * for both Layer A and Layer B so Layer B rises proactively before any stutter, confidence drop, or
 * frame-budget overrun and smoothly hands back to Layer A only after [stableFramesToReturnToA] healthy frames.
 */
class PredictiveLayerABCoordinator(
    private val staleThresholdMs: Long = 45L,
    private val handoffLeadMs: Long = 12L,
    private val holdTimeoutMs: Long = 900L,
    private val stableFramesToReturnToA: Int = 3
) {
    private val lastBounds = RectF()
    private var hasInitializedBounds = false
    private var lastGoodTimestampMs = 0L
    private var lastConfidence = 1f
    private var frontLayer = ActiveBlurLayer.LAYER_A
    private var consecutiveStableFrames = 0

    fun step(
        trackId: String,
        detectedBounds: RectF?,
        confidence: Float,
        nowMs: Long,
        frameBudgetRemainingMs: Long,
        isOverrideLingerieBody: Boolean
    ): DualLayerFrame? {
        val freshBounds = detectedBounds
        val validRect = freshBounds != null &&
            !freshBounds.isEmpty &&
            freshBounds.left.isFinite() &&
            freshBounds.top.isFinite() &&
            freshBounds.right.isFinite() &&
            freshBounds.bottom.isFinite()
        val hasFreshTarget = validRect && confidence >= 0.35f
        val confidenceDropDelta = (lastConfidence - confidence).coerceAtLeast(0f)

        if (hasFreshTarget) {
            lastBounds.set(
                freshBounds!!.left.coerceIn(0f, 1f),
                freshBounds.top.coerceIn(0f, 1f),
                freshBounds.right.coerceIn(0f, 1f),
                freshBounds.bottom.coerceIn(0f, 1f)
            )
            hasInitializedBounds = true
            lastGoodTimestampMs = nowMs
            lastConfidence = confidence.coerceIn(0f, 1f)
        } else {
            if (!hasInitializedBounds) return null
            val expired = (nowMs - lastGoodTimestampMs) > holdTimeoutMs
            if (expired && !isOverrideLingerieBody) return null
        }

        val ageMs = (nowMs - lastGoodTimestampMs).coerceAtLeast(0L)
        val aboutToStall = !hasFreshTarget ||
            ageMs >= (staleThresholdMs - handoffLeadMs).coerceAtLeast(0L) ||
            frameBudgetRemainingMs <= handoffLeadMs ||
            lastConfidence < 0.60f ||
            confidenceDropDelta >= 0.15f

        frontLayer = if (aboutToStall) {
            consecutiveStableFrames = 0
            ActiveBlurLayer.LAYER_B
        } else if (frontLayer == ActiveBlurLayer.LAYER_B) {
            consecutiveStableFrames++
            if (consecutiveStableFrames >= stableFramesToReturnToA) {
                consecutiveStableFrames = 0
                ActiveBlurLayer.LAYER_A
            } else {
                ActiveBlurLayer.LAYER_B
            }
        } else {
            consecutiveStableFrames = 0
            ActiveBlurLayer.LAYER_A
        }

        val unified = RectF(lastBounds)
        return if (frontLayer == ActiveBlurLayer.LAYER_B) {
            DualLayerFrame(
                trackId = trackId,
                unifiedBounds = unified,
                layerAAlpha = if (hasFreshTarget) 0.35f else 0f,
                layerBAlpha = 1f,
                frontLayer = ActiveBlurLayer.LAYER_B,
                isOverrideLingerieBody = isOverrideLingerieBody,
                layerABounds = RectF(unified),
                layerBBounds = RectF(unified)
            )
        } else {
            DualLayerFrame(
                trackId = trackId,
                unifiedBounds = unified,
                layerAAlpha = 1f,
                layerBAlpha = 0.25f,
                frontLayer = ActiveBlurLayer.LAYER_A,
                isOverrideLingerieBody = isOverrideLingerieBody,
                layerABounds = RectF(unified),
                layerBBounds = RectF(unified)
            )
        }
    }

    fun reset() {
        lastBounds.setEmpty()
        hasInitializedBounds = false
        lastGoodTimestampMs = 0L
        lastConfidence = 1f
        frontLayer = ActiveBlurLayer.LAYER_A
        consecutiveStableFrames = 0
    }
}

object FacialAppearanceAnalyzer {

    val MALE_PROFILE = MaleStructuralProfile()
    val FEMALE_PROFILE = FemaleStructuralProfile()

    const val MODEL_ASSET_LABEL = "litert:model_gender_q.tflite"
    const val MIN_SHARPNESS_FOR_DECISION = 3.5f
    const val MIN_NORM_FACE_WIDTH_FOR_CERTAINTY = 0.050f
    const val MAX_YAW_DEG_FOR_DECISION = 38f
    const val SHARP_YAW_DAMP_DEG = 28f
    const val JUVENILE_CAUTION_SCORE = 0.55f
    const val DECISIVE_FEMALE_THRESHOLD = 0.62f
    const val DECISIVE_MALE_THRESHOLD = 0.40f
    const val VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD = 0.30f
    const val MAX_STRUCTURE_WEIGHT_ADJUSTMENT = 0.20f
    const val MAX_FACIAL_HAIR_ADJUSTMENT = 0.24f

    /**
     * Checks whether raw 2-class probabilities from `model_gender_q.tflite`
     * (`index 0 = male`, `index 1 = female`) stay normalized and consistent with
     * verified facial hair and co-occurring structural cues (detecting potential index inversion
     * without blindly flipping predictions on single-frame noise).
     */
    fun checkModelOutputOrientation(
        maleProb: Float,
        femaleProb: Float,
        verifiedFacialHairScore: Float,
        femaleCueCount: Int,
        maleCueCount: Int
    ): ModelOutputOrientationCheck {
        val finite = maleProb.isFinite() && femaleProb.isFinite()
        val inRange = finite && maleProb in 0f..1f && femaleProb in 0f..1f
        val sumValid = inRange && abs((maleProb + femaleProb) - 1f) <= 0.02f
        val beardMaleConflict = femaleProb >= 0.72f &&
            verifiedFacialHairScore >= 0.45f &&
            maleCueCount >= 2
        val femaleEnsembleConflict = maleProb >= 0.72f &&
            verifiedFacialHairScore < 0.12f &&
            femaleCueCount >= 3
        val warning = when {
            !sumValid -> "invalid_probability_sum"
            beardMaleConflict -> "suspected_inversion_female_prob_vs_verified_beard_and_male_cues"
            femaleEnsembleConflict -> "suspected_inversion_male_prob_vs_female_ensemble"
            else -> "ok"
        }
        return ModelOutputOrientationCheck(
            maleProbability = if (finite) maleProb.coerceIn(0f, 1f) else 0.5f,
            femaleProbability = if (finite) femaleProb.coerceIn(0f, 1f) else 0.5f,
            probabilitySumValid = sumValid,
            inversionSuspected = !sumValid || beardMaleConflict || femaleEnsembleConflict,
            warningReason = warning
        )
    }

    fun extractStructureCues(
        faceBounds: RectF,
        faceContour: List<PointF>,
        leftEye: PointF?,
        rightEye: PointF?,
        leftEyebrowCenter: PointF? = null,
        rightEyebrowCenter: PointF? = null,
        leftEyebrowTopContour: List<PointF> = emptyList(),
        rightEyebrowTopContour: List<PointF> = emptyList(),
        leftEyebrowBottomContour: List<PointF> = emptyList(),
        rightEyebrowBottomContour: List<PointF> = emptyList(),
        noseBottomContour: List<PointF> = emptyList(),
        shoulderToHipRatio: Float? = null,
        waistToHipRatio: Float? = null,
        browRidgeProminenceHint: Float? = null
    ): FacialStructureCues {
        val fw = faceBounds.width()
        val fh = faceBounds.height()
        if (fw <= 1e-4f || fh <= 1e-4f) {
            return FacialStructureCues(null, null, null, null, false)
        }
        val aspect = (fh / fw).coerceIn(0.6f, 2.2f)

        val jawRatio: Float?
        val chinSharpness: Float?
        val cheekFullness: Float?
        if (faceContour.size >= 10) {
            val midTopY = faceBounds.top + fh * 0.38f
            val midBotY = faceBounds.top + fh * 0.62f
            val jawTopY = faceBounds.top + fh * 0.72f
            val jawBotY = faceBounds.top + fh * 0.90f
            val chinTopY = faceBounds.top + fh * 0.90f

            val midSpan = spanX(faceContour.filter { it.y in midTopY..midBotY }) ?: fw
            val jawSpan = spanX(faceContour.filter { it.y in jawTopY..jawBotY })
            val chinSpan = spanX(faceContour.filter { it.y >= chinTopY })

            jawRatio = jawSpan?.let { (it / midSpan.coerceAtLeast(1e-4f)).coerceIn(0.3f, 1.3f) }
            chinSharpness = chinSpan?.let { (it / midSpan.coerceAtLeast(1e-4f)).coerceIn(0.1f, 1.1f) }
            cheekFullness = jawSpan?.let {
                (midSpan / it.coerceAtLeast(1e-4f)).coerceIn(0.8f, 1.8f)
            }
        } else {
            jawRatio = null
            chinSharpness = null
            cheekFullness = null
        }

        val browSpacing = if (leftEye != null && leftEyebrowCenter != null) {
            val leftGap = abs(leftEye.y - leftEyebrowCenter.y) / fh
            val rightGap = if (rightEye != null && rightEyebrowCenter != null) {
                abs(rightEye.y - rightEyebrowCenter.y) / fh
            } else {
                leftGap
            }
            ((leftGap + rightGap) * 0.5f).coerceIn(0.01f, 0.30f)
        } else {
            null
        }

        val browArch = averageOptional(
            computeBrowArch(leftEyebrowTopContour),
            computeBrowArch(rightEyebrowTopContour)
        )
        val browThickness = averageOptional(
            computeBrowThickness(leftEyebrowTopContour, leftEyebrowBottomContour, fh),
            computeBrowThickness(rightEyebrowTopContour, rightEyebrowBottomContour, fh)
        )
        val noseToFace = spanX(noseBottomContour)?.let { (it / fw).coerceIn(0.08f, 0.65f) }

        return FacialStructureCues(
            faceAspectRatio = aspect,
            jawToFaceWidthRatio = jawRatio,
            chinSharpnessRatio = chinSharpness,
            browToEyeSpacingRatio = browSpacing,
            landmarksAvailable = (
                jawRatio != null ||
                    browSpacing != null ||
                    browArch != null ||
                    noseToFace != null ||
                    (leftEye != null && rightEye != null)
                ),
            browArchRatio = browArch,
            browThicknessRatio = browThickness,
            browRidgeProminenceHint = browRidgeProminenceHint?.coerceIn(0f, 1f),
            cheekFullnessRatio = cheekFullness,
            noseToFaceRatio = noseToFace,
            shoulderToHipRatio = shoulderToHipRatio?.coerceIn(0.55f, 2.2f),
            waistToHipRatio = waistToHipRatio?.coerceIn(0.45f, 1.5f)
        )
    }

    fun evaluateEnsembleCues(
        cues: FacialStructureCues,
        facialHairScore: Float,
        lightingSkewed: Boolean = false,
        shadowLikely: Boolean = false,
        yawDeg: Float = 0f,
        childScore: Float = 0f
    ): EnsembleCueEvaluation {
        val harshLight = lightingSkewed || shadowLikely
        val sharpAngle = abs(yawDeg) >= SHARP_YAW_DAMP_DEG
        val isJuvenile = childScore >= JUVENILE_CAUTION_SCORE

        val verifiedHair = if (harshLight) 0f else facialHairScore.coerceIn(0f, 1f)
        val lightDamp = if (harshLight) 0.25f else 1.0f
        val angleDamp = if (sharpAngle) 0.40f else 1.0f

        var femaleCount = 0
        var maleCount = 0
        var femaleSum = 0f
        var maleSum = 0f

        val jaw = cues.jawToFaceWidthRatio
        val chin = cues.chinSharpnessRatio
        val femaleJaw = (jaw != null && jaw <= FEMALE_PROFILE.jawMaxWidthRatio) ||
            (chin != null && chin <= FEMALE_PROFILE.chinMaxSharpnessRatio)
        val maleJaw = (jaw != null && jaw >= MALE_PROFILE.jawMinWidthRatio) ||
            (chin != null && chin >= MALE_PROFILE.chinMinBroadnessRatio)
        if (femaleJaw && !maleJaw) {
            femaleCount++
            var w = 0f
            if (jaw != null && jaw <= FEMALE_PROFILE.jawMaxWidthRatio) w += 0.032f
            if (chin != null && chin <= FEMALE_PROFILE.chinMaxSharpnessRatio) w += 0.024f
            femaleSum += w * angleDamp
        } else if (maleJaw && !femaleJaw) {
            maleCount++
            var w = 0f
            if (jaw != null && jaw >= MALE_PROFILE.jawMinWidthRatio) w += 0.032f
            if (chin != null && chin >= MALE_PROFILE.chinMinBroadnessRatio) w += 0.024f
            maleSum += w * angleDamp
        }

        val browSpacing = cues.browToEyeSpacingRatio
        val browArch = cues.browArchRatio
        val browThick = cues.browThicknessRatio
        val browRidge = cues.browRidgeProminenceHint
        val femaleBrowMatch = (
            (browSpacing != null && browSpacing >= FEMALE_PROFILE.browMinEyeSpacingRatio) ||
                (browArch != null && browArch >= FEMALE_PROFILE.browMinArchRatio) ||
                (browThick != null && browThick <= FEMALE_PROFILE.browMaxThicknessRatio)
            ) && (browRidge == null || browRidge < FEMALE_PROFILE.browRidgeMaxProminence)
        val maleBrowMatch = (
            (browSpacing != null && browSpacing <= MALE_PROFILE.browMaxEyeSpacingRatio) ||
                (browArch != null && browArch <= MALE_PROFILE.browMaxArchRatio) ||
                (browRidge != null && browRidge >= MALE_PROFILE.browRidgeMinProminence && !harshLight)
            )
        if (femaleBrowMatch && !maleBrowMatch) {
            femaleCount++
            femaleSum += 0.045f * angleDamp * lightDamp
        } else if (maleBrowMatch && !femaleBrowMatch) {
            maleCount++
            maleSum += 0.045f * angleDamp * lightDamp
        }

        val cheekFullness = cues.cheekFullnessRatio
        if (cheekFullness != null && cheekFullness >= FEMALE_PROFILE.cheekMinFullnessRatio) {
            femaleCount++
            femaleSum += 0.040f * angleDamp
        } else if (cheekFullness != null && cheekFullness <= MALE_PROFILE.cheekMaxFullnessRatio) {
            maleCount++
            maleSum += 0.036f * angleDamp
        }

        val noseToFace = cues.noseToFaceRatio
        if (noseToFace != null && noseToFace >= MALE_PROFILE.noseMinFaceRatio) {
            maleCount++
            maleSum += 0.040f * angleDamp
        } else if (noseToFace != null && noseToFace <= FEMALE_PROFILE.noseMaxFaceRatio) {
            femaleCount++
            femaleSum += 0.032f * angleDamp
        }

        val shr = cues.shoulderToHipRatio
        val wth = cues.waistToHipRatio
        val femaleBody = (shr != null && shr <= FEMALE_PROFILE.shoulderToHipMaxRatio) ||
            (wth != null && wth <= FEMALE_PROFILE.waistToHipMaxRatio)
        val maleBody = shr != null && shr >= MALE_PROFILE.shoulderToHipMinRatio
        if (femaleBody && !maleBody) {
            femaleCount++
            var w = 0f
            if (shr != null && shr <= FEMALE_PROFILE.shoulderToHipMaxRatio) w += 0.034f
            if (wth != null && wth <= FEMALE_PROFILE.waistToHipMaxRatio) w += 0.022f
            femaleSum += w
        } else if (maleBody && !femaleBody) {
            maleCount++
            maleSum += 0.052f
        }

        val preHairFemaleCount = femaleCount
        val hairWeight = if (verifiedHair >= MALE_PROFILE.verifiedFacialHairMinScore) {
            maleCount++
            (verifiedHair * MAX_FACIAL_HAIR_ADJUSTMENT).coerceIn(0f, MAX_FACIAL_HAIR_ADJUSTMENT)
        } else {
            if (verifiedHair < FEMALE_PROFILE.absentFacialHairMaxScore &&
                preHairFemaleCount >= FEMALE_PROFILE.minCoOccurringCues &&
                maleCount == 0
            ) {
                femaleCount++
                femaleSum += 0.022f
            }
            0f
        }

        val femaleEffective = when {
            preHairFemaleCount >= FEMALE_PROFILE.minCoOccurringCues -> femaleSum.coerceAtMost(MAX_STRUCTURE_WEIGHT_ADJUSTMENT)
            femaleCount == 1 -> femaleSum * 0.20f
            else -> 0f
        }
        val maleStructureEffective = when {
            maleCount >= MALE_PROFILE.minCoOccurringCues -> maleSum.coerceAtMost(MAX_STRUCTURE_WEIGHT_ADJUSTMENT)
            maleCount == 1 -> maleSum * 0.20f
            else -> 0f
        }
        val maleEffective = (maleStructureEffective + hairWeight)
            .coerceAtMost(MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FACIAL_HAIR_ADJUSTMENT)

        var netDelta = femaleEffective - maleEffective
        if (isJuvenile) {
            netDelta *= 0.15f
        }
        netDelta = netDelta.coerceIn(
            -(MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FACIAL_HAIR_ADJUSTMENT),
            MAX_STRUCTURE_WEIGHT_ADJUSTMENT
        )

        val maleProfileMatched = !isJuvenile && (
            verifiedHair >= MALE_PROFILE.verifiedFacialHairHardBlockScore ||
                (maleCount >= MALE_PROFILE.minCoOccurringCues && maleCount > preHairFemaleCount)
            )
        val femaleProfileMatched = !isJuvenile &&
            !maleProfileMatched &&
            verifiedHair < MALE_PROFILE.verifiedFacialHairHardBlockScore &&
            preHairFemaleCount >= FEMALE_PROFILE.minCoOccurringCues &&
            femaleCount > maleCount

        val profileLabel = when {
            maleProfileMatched -> MALE_PROFILE.name
            femaleProfileMatched -> FEMALE_PROFILE.name
            else -> "NEUTRAL_PROFILE"
        }

        return EnsembleCueEvaluation(
            femaleCueCount = femaleCount,
            maleCueCount = maleCount,
            femaleWeightSum = femaleSum,
            maleWeightSum = maleSum + hairWeight,
            netProbabilityDelta = netDelta,
            verifiedFacialHairScore = verifiedHair,
            isJuvenileCautious = isJuvenile,
            coOccurrenceConfirmed = preHairFemaleCount >= FEMALE_PROFILE.minCoOccurringCues ||
                maleCount >= MALE_PROFILE.minCoOccurringCues,
            maleProfileMatched = maleProfileMatched,
            femaleProfileMatched = femaleProfileMatched,
            profileMatch = profileLabel
        )
    }

    fun analyze(
        modelFemaleProbability: Float?,
        hasModelScore: Boolean,
        structureCues: FacialStructureCues,
        facialHairScore: Float,
        sharpnessScore: Float = 12f,
        lightingSkewed: Boolean = false,
        shadowLikely: Boolean = false,
        faceNormWidth: Float = 0.16f,
        yawDeg: Float = 0f,
        childScore: Float = 0f
    ): FacialAppearanceReport {
        val reasons = ArrayList<String>(6)
        val ensemble = evaluateEnsembleCues(
            cues = structureCues,
            facialHairScore = facialHairScore,
            lightingSkewed = lightingSkewed,
            shadowLikely = shadowLikely,
            yawDeg = yawDeg,
            childScore = childScore
        )
        val clampedHair = ensemble.verifiedFacialHairScore

        if (!hasModelScore || modelFemaleProbability == null) reasons.add("model_score_unavailable")
        if (sharpnessScore < MIN_SHARPNESS_FOR_DECISION) reasons.add("image_blurry_or_low_detail")
        if (faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY) reasons.add("face_too_distant_or_small")
        if (abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION) reasons.add("extreme_head_yaw")
        if (lightingSkewed || shadowLikely) reasons.add("skewed_lighting")
        if (ensemble.isJuvenileCautious) reasons.add("juvenile_caution")

        val baseFemale = if (hasModelScore && modelFemaleProbability != null) {
            modelFemaleProbability.coerceIn(0f, 1f)
        } else {
            0.5f
        }
        val baseMale = (1f - baseFemale).coerceIn(0f, 1f)
        val orientationCheck = if (hasModelScore && modelFemaleProbability != null) {
            checkModelOutputOrientation(
                maleProb = baseMale,
                femaleProb = baseFemale,
                verifiedFacialHairScore = clampedHair,
                femaleCueCount = ensemble.femaleCueCount,
                maleCueCount = ensemble.maleCueCount
            )
        } else {
            null
        }
        if (orientationCheck?.inversionSuspected == true) {
            reasons.add(orientationCheck.warningReason)
        }

        val probFemale = (baseFemale + ensemble.netProbabilityDelta).coerceIn(0f, 1f)
        val probMale = (1f - probFemale).coerceIn(0f, 1f)
        val rawConfidence = max(probFemale, probMale)

        var qualityFactor = 1f
        if (sharpnessScore < MIN_SHARPNESS_FOR_DECISION) qualityFactor *= 0.65f
        if (faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY) qualityFactor *= 0.72f
        if (abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION) qualityFactor *= 0.72f
        else if (abs(yawDeg) >= SHARP_YAW_DAMP_DEG) qualityFactor *= 0.86f
        if (lightingSkewed || shadowLikely) qualityFactor *= 0.85f
        if (ensemble.isJuvenileCautious) qualityFactor *= 0.55f
        if (orientationCheck?.inversionSuspected == true) qualityFactor *= 0.60f
        val calibratedConfidence = (rawConfidence * qualityFactor).coerceIn(0f, 1f)

        val (predicted, reason) = when {
            !hasModelScore || modelFemaleProbability == null -> DetectedGender.UNKNOWN to "model_unavailable_unknown"
            ensemble.isJuvenileCautious && rawConfidence < 0.90f -> DetectedGender.UNKNOWN to "juvenile_caution_unknown"
            abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION -> DetectedGender.UNKNOWN to "extreme_yaw_unknown"
            sharpnessScore < MIN_SHARPNESS_FOR_DECISION -> DetectedGender.UNKNOWN to "blurry_unknown"
            faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY -> DetectedGender.UNKNOWN to "distant_unknown"
            orientationCheck?.inversionSuspected == true -> {
                if (clampedHair >= VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD && ensemble.maleCueCount >= 2) {
                    DetectedGender.MALE to "male_orientation_conflict_guard"
                } else {
                    DetectedGender.UNKNOWN to "model_orientation_conflict_unknown"
                }
            }
            probFemale >= DECISIVE_FEMALE_THRESHOLD && clampedHair < VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD ->
                DetectedGender.FEMALE to "female_ensemble_match"
            probFemale <= DECISIVE_MALE_THRESHOLD -> DetectedGender.MALE to "male_ensemble_match"
            clampedHair >= VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD && probFemale < 0.72f && ensemble.maleCueCount >= 2 ->
                DetectedGender.MALE to "male_verified_facial_hair"
            else -> {
                reasons.add("ambiguous_probability")
                DetectedGender.UNKNOWN to "ambiguous_unknown"
            }
        }

        return FacialAppearanceReport(
            predictedGender = predicted,
            femaleProbability = probFemale,
            maleProbability = probMale,
            confidence = calibratedConfidence,
            isUncertain = predicted == DetectedGender.UNKNOWN,
            uncertaintyReasons = reasons,
            structureCues = structureCues,
            facialHairScore = clampedHair,
            shadowLikely = shadowLikely,
            modelScoreAvailable = hasModelScore,
            modelSourceLabel = if (hasModelScore) MODEL_ASSET_LABEL else "unavailable",
            femaleCueCount = ensemble.femaleCueCount,
            maleCueCount = ensemble.maleCueCount,
            isJuvenileCautious = ensemble.isJuvenileCautious,
            ensembleAdjustment = ensemble.netProbabilityDelta,
            decisionReason = reason,
            orientationCheck = orientationCheck,
            profileMatch = ensemble.profileMatch,
            maleProfileMatched = ensemble.maleProfileMatched,
            femaleProfileMatched = ensemble.femaleProfileMatched
        )
    }

    private fun computeBrowArch(topContour: List<PointF>): Float? {
        if (topContour.size < 3) return null
        val span = spanX(topContour) ?: return null
        val start = topContour.first()
        val end = topContour.last()
        val baselineY = (start.y + end.y) * 0.5f
        val peakRise = topContour.maxOf { (baselineY - it.y).coerceAtLeast(0f) }
        return (peakRise / span).coerceIn(0f, 0.5f)
    }

    private fun computeBrowThickness(
        topContour: List<PointF>,
        bottomContour: List<PointF>,
        faceHeight: Float
    ): Float? {
        if (topContour.isEmpty() || bottomContour.isEmpty() || faceHeight <= 1e-4f) return null
        val topAvgY = topContour.map { it.y }.average().toFloat()
        val botAvgY = bottomContour.map { it.y }.average().toFloat()
        return (abs(botAvgY - topAvgY) / faceHeight).coerceIn(0f, 0.15f)
    }

    private fun averageOptional(a: Float?, b: Float?): Float? = when {
        a != null && b != null -> (a + b) * 0.5f
        a != null -> a
        else -> b
    }

    private fun spanX(points: List<PointF>): Float? {
        if (points.size < 2) return null
        val minX = points.minOf { it.x }
        val maxX = points.maxOf { it.x }
        val span = maxX - minX
        return if (span > 1e-4f) span else null
    }
}
