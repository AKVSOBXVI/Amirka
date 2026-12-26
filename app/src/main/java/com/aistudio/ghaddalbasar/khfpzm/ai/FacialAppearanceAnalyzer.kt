package com.aistudio.ghaddalbasar.khfpzm.ai

import android.graphics.PointF
import android.graphics.RectF
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import kotlin.math.abs
import kotlin.math.max

/**
 * Probabilistic structural facial & body-proportion cues extracted from ML Kit landmarks,
 * contours, optional pose measurements, hair length, and female-only voice cues.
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
    val waistToHipRatio: Float? = null,
    val longHairScore: Float? = null,
    val hasLongHair: Boolean = false,
    val longHairHint: Boolean? = null
)

data class FemaleVoiceCue(
    val isActive: Boolean = false,
    val femaleVoiceProbability: Float = 0f,
    val pitchHz: Float? = null,
    val sourceLabel: String = "none"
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
    val profileMatch: String = "NEUTRAL_PROFILE",
    val femaleVoiceApplied: Boolean = false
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
    val jawMaxWidthRatio: Float = 0.78f,
    val chinMaxSharpnessRatio: Float = 0.40f,
    val browMinEyeSpacingRatio: Float = 0.095f,
    val browMinArchRatio: Float = 0.09f,
    val browMaxThicknessRatio: Float = 0.055f,
    val browRidgeMaxProminence: Float = 0.48f,
    val cheekMinFullnessRatio: Float = 1.18f,
    val noseMaxFaceRatio: Float = 0.24f,
    val shoulderToHipMaxRatio: Float = 1.08f,
    val waistToHipMaxRatio: Float = 0.80f,
    val absentFacialHairMaxScore: Float = 0.08f,
    val longHairMinScore: Float = 0.45f,
    val requireNoMustacheOrBeard: Boolean = true,
    val requireLongHair: Boolean = true,
    val voiceAssistEnabled: Boolean = true,
    val minDistanceFaceWidthRatio: Float = 0.02f,
    val maxCloseFaceWidthRatio: Float = 0.98f,
    val minCoOccurringCues: Int = 1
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
    val femaleProfileMatched: Boolean = false,
    val femaleAudit: FemaleAuditResult? = null,
    val maleAudit: MaleAuditResult? = null,
    val voiceCue: FemaleVoiceCue = FemaleVoiceCue(),
    val distanceRangeSupported: Boolean = true
) {
    fun shouldBlurForFilter(
        personFilter: PersonFilter,
        blurUnknownFallback: Boolean = false
    ): Boolean {
        if (orientationCheck?.inversionSuspected == true) return false
        return when (personFilter) {
            PersonFilter.WOMEN_AND_MEN -> predictedGender != DetectedGender.UNKNOWN
            PersonFilter.WOMEN_ONLY -> {
                val noFacialHair = facialHairScore <= FacialAppearanceAnalyzer.FEMALE_PROFILE.absentFacialHairMaxScore
                predictedGender == DetectedGender.FEMALE && noFacialHair
            }
            PersonFilter.MEN_ONLY -> predictedGender == DetectedGender.MALE
        }
    }

    fun shouldBlurIndependently(
        personFilter: PersonFilter,
        isOverrideLingerieBody: Boolean = false
    ): Boolean {
        val fAudit = femaleAudit
        val mAudit = maleAudit
        return if (fAudit != null && mAudit != null) {
            IndependentGenderFilterResolver.shouldEmitForFilter(
                personFilter = personFilter,
                femaleAudit = fAudit,
                maleAudit = mAudit,
                isOverrideLingerieBody = isOverrideLingerieBody,
                hasValidRealTarget = true,
                orientationInversionSuspected = orientationCheck?.inversionSuspected == true
            )
        } else {
            isOverrideLingerieBody || shouldBlurForFilter(personFilter)
        }
    }
}

enum class ActiveBlurLayer {
    LAYER_A,
    LAYER_B
}

data class LayerABFrame(
    val trackId: String,
    val unifiedBounds: RectF,
    val layerABounds: RectF,
    val layerBBounds: RectF,
    val frontLayer: ActiveBlurLayer,
    val layerAAlpha: Float,
    val layerBAlpha: Float,
    val isOverrideLingerieBody: Boolean = false,
    val isPredictedHold: Boolean = false
)

/**
 * Legacy equal-bounds Layer A/B coordinator retained for compatibility with existing A/B tests.
 * Always rejects invalid/negative TrackIDs and clears state after [holdTimeoutMs] expires
 * (zero phantom masks in empty space, even for OVERRIDE_LINGERIE_BODY).
 * Live single-layer rendering uses [SingleLayerBlurCoordinator] (`LAYER_A` only).
 */
class PredictiveLayerABCoordinator(
    private val staleThresholdMs: Long = 45L,
    private val handoffLeadMs: Long = 12L,
    private val holdTimeoutMs: Long = 900L,
    private val stableFramesToReturnToA: Int = 3,
    private val lowConfidenceThreshold: Float = 0.60f
) {
    private val unifiedBounds = RectF()
    private var hasTarget = false
    private var lastTrackId = ""
    private var lastGoodTimestampMs = 0L
    private var frontLayer = ActiveBlurLayer.LAYER_A
    private var consecutiveHealthyFrames = 0
    private var lastOverride = false

    fun step(
        trackId: String,
        detectedBounds: RectF?,
        confidence: Float,
        nowMs: Long,
        frameBudgetRemainingMs: Long = 16L,
        isOverrideLingerieBody: Boolean = false
    ): LayerABFrame? {
        if (!SingleLayerBlurCoordinator.isRealTrackId(trackId)) {
            return null
        }

        val validFresh = detectedBounds != null && SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(detectedBounds)
        if (validFresh) {
            val clamped = RectF(
                detectedBounds.left.coerceIn(0f, 1f),
                detectedBounds.top.coerceIn(0f, 1f),
                detectedBounds.right.coerceIn(0f, 1f),
                detectedBounds.bottom.coerceIn(0f, 1f)
            )
            val isNewTrack = !hasTarget || lastTrackId != trackId
            val frameGapMs = if (isNewTrack) 0L else (nowMs - lastGoodTimestampMs).coerceAtLeast(0L)
            unifiedBounds.set(clamped)
            hasTarget = true
            lastTrackId = trackId
            lastGoodTimestampMs = nowMs
            lastOverride = isOverrideLingerieBody

            val proactiveSwapNeeded = !isNewTrack && (
                confidence < lowConfidenceThreshold ||
                    frameBudgetRemainingMs <= handoffLeadMs ||
                    frameGapMs >= staleThresholdMs
                )
            if (proactiveSwapNeeded) {
                frontLayer = ActiveBlurLayer.LAYER_B
                consecutiveHealthyFrames = 0
            } else if (frontLayer == ActiveBlurLayer.LAYER_B) {
                consecutiveHealthyFrames++
                if (consecutiveHealthyFrames >= stableFramesToReturnToA.coerceAtLeast(1)) {
                    frontLayer = ActiveBlurLayer.LAYER_A
                    consecutiveHealthyFrames = 0
                }
            }

            return LayerABFrame(
                trackId = trackId,
                unifiedBounds = RectF(unifiedBounds),
                layerABounds = RectF(unifiedBounds),
                layerBBounds = RectF(unifiedBounds),
                frontLayer = frontLayer,
                layerAAlpha = if (frontLayer == ActiveBlurLayer.LAYER_A) 1f else 0f,
                layerBAlpha = if (frontLayer == ActiveBlurLayer.LAYER_B) 1f else 0f,
                isOverrideLingerieBody = lastOverride,
                isPredictedHold = false
            )
        }

        if (!hasTarget || lastTrackId != trackId) {
            return null
        }
        val elapsedMs = (nowMs - lastGoodTimestampMs).coerceAtLeast(0L)
        if (elapsedMs > holdTimeoutMs.coerceAtLeast(0L)) {
            reset()
            return null
        }

        frontLayer = ActiveBlurLayer.LAYER_B
        consecutiveHealthyFrames = 0
        return LayerABFrame(
            trackId = trackId,
            unifiedBounds = RectF(unifiedBounds),
            layerABounds = RectF(unifiedBounds),
            layerBBounds = RectF(unifiedBounds),
            frontLayer = frontLayer,
            layerAAlpha = 0f,
            layerBAlpha = 1f,
            isOverrideLingerieBody = lastOverride,
            isPredictedHold = true
        )
    }

    fun reset() {
        unifiedBounds.setEmpty()
        hasTarget = false
        lastTrackId = ""
        lastGoodTimestampMs = 0L
        frontLayer = ActiveBlurLayer.LAYER_A
        consecutiveHealthyFrames = 0
        lastOverride = false
    }
}

object FacialAppearanceAnalyzer {

    val MALE_PROFILE = MaleStructuralProfile()
    val FEMALE_PROFILE = FemaleStructuralProfile()

    const val MODEL_ASSET_LABEL = "litert:model_gender_q.tflite"
    const val MIN_SHARPNESS_FOR_DECISION = 3.5f
    const val MIN_NORM_FACE_WIDTH_FOR_CERTAINTY = 0.020f
    const val MAX_YAW_DEG_FOR_DECISION = 45f
    const val SHARP_YAW_DAMP_DEG = 28f
    const val JUVENILE_CAUTION_SCORE = 0.55f
    const val DECISIVE_FEMALE_THRESHOLD = 0.62f
    const val DECISIVE_MALE_THRESHOLD = 0.40f
    const val VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD = 0.30f
    const val MAX_STRUCTURE_WEIGHT_ADJUSTMENT = 0.22f
    const val MAX_FACIAL_HAIR_ADJUSTMENT = 0.28f
    const val MAX_FEMALE_VOICE_ADJUSTMENT = 0.14f
    private const val MIN_GENDER_MARGIN = 0.012f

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
        browRidgeProminenceHint: Float? = null,
        longHairScore: Float? = null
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
        val hairScore = longHairScore?.coerceIn(0f, 1f)
        val hasLongHair = (hairScore ?: 0f) >= FEMALE_PROFILE.longHairMinScore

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
            waistToHipRatio = waistToHipRatio?.coerceIn(0.45f, 1.5f),
            longHairScore = hairScore,
            hasLongHair = hasLongHair,
            longHairHint = if (hairScore != null) hasLongHair else null
        )
    }

    fun evaluateEnsembleCues(
        cues: FacialStructureCues,
        facialHairScore: Float,
        lightingSkewed: Boolean = false,
        shadowLikely: Boolean = false,
        yawDeg: Float = 0f,
        childScore: Float = 0f,
        femaleVoiceCue: FemaleVoiceCue = FemaleVoiceCue()
    ): EnsembleCueEvaluation {
        val facialHair = facialHairScore.coerceIn(0f, 1f)
        val hasNoMustacheOrBeard = facialHair <= FEMALE_PROFILE.absentFacialHairMaxScore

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
            if (jaw != null && jaw <= FEMALE_PROFILE.jawMaxWidthRatio) femaleSum += 0.045f
            if (chin != null && chin <= FEMALE_PROFILE.chinMaxSharpnessRatio) femaleSum += 0.030f
        } else if (maleJaw && !femaleJaw) {
            maleCount++
            if (jaw != null && jaw >= MALE_PROFILE.jawMinWidthRatio) maleSum += 0.040f
            if (chin != null && chin >= MALE_PROFILE.chinMinBroadnessRatio) maleSum += 0.030f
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
                (browRidge != null && browRidge >= MALE_PROFILE.browRidgeMinProminence)
            )
        if (femaleBrowMatch && !maleBrowMatch) {
            femaleCount++
            femaleSum += 0.050f
        } else if (maleBrowMatch && !femaleBrowMatch) {
            maleCount++
            maleSum += 0.050f
        }

        val cheekFullness = cues.cheekFullnessRatio
        if (cheekFullness != null && cheekFullness >= FEMALE_PROFILE.cheekMinFullnessRatio) {
            femaleCount++
            femaleSum += 0.045f
        } else if (cheekFullness != null && cheekFullness <= MALE_PROFILE.cheekMaxFullnessRatio) {
            maleCount++
            maleSum += 0.040f
        }

        val noseToFace = cues.noseToFaceRatio
        if (noseToFace != null && noseToFace >= MALE_PROFILE.noseMinFaceRatio) {
            maleCount++
            maleSum += 0.040f
        } else if (noseToFace != null && noseToFace <= FEMALE_PROFILE.noseMaxFaceRatio) {
            femaleCount++
            femaleSum += 0.035f
        }

        val shr = cues.shoulderToHipRatio
        val wth = cues.waistToHipRatio
        val femaleBody = (shr != null && shr <= FEMALE_PROFILE.shoulderToHipMaxRatio) ||
            (wth != null && wth <= FEMALE_PROFILE.waistToHipMaxRatio)
        val maleBody = shr != null && shr >= MALE_PROFILE.shoulderToHipMinRatio
        if (femaleBody && !maleBody) {
            femaleCount++
            if (shr != null && shr <= FEMALE_PROFILE.shoulderToHipMaxRatio) femaleSum += 0.040f
            if (wth != null && wth <= FEMALE_PROFILE.waistToHipMaxRatio) femaleSum += 0.025f
        } else if (maleBody && !femaleBody) {
            maleCount++
            maleSum += 0.055f
        }

        val longHair = cues.longHairScore
        val longHairMatched = cues.hasLongHair ||
            (cues.longHairHint == true) ||
            (longHair != null && longHair >= FEMALE_PROFILE.longHairMinScore)
        if (longHairMatched && hasNoMustacheOrBeard) {
            femaleCount++
            femaleSum += 0.055f
        }

        val voiceApplied = FEMALE_PROFILE.voiceAssistEnabled &&
            femaleVoiceCue.isActive &&
            hasNoMustacheOrBeard
        val voiceBoost = if (voiceApplied) {
            femaleCount++
            (femaleVoiceCue.femaleVoiceProbability.coerceIn(0f, 1f) * MAX_FEMALE_VOICE_ADJUSTMENT)
        } else {
            0f
        }

        val hairWeight = if (facialHair >= MALE_PROFILE.verifiedFacialHairMinScore) {
            maleCount++
            (facialHair * MAX_FACIAL_HAIR_ADJUSTMENT).coerceIn(0f, MAX_FACIAL_HAIR_ADJUSTMENT)
        } else {
            0f
        }

        val totalFemaleWeight = (femaleSum + voiceBoost).coerceAtMost(
            MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FEMALE_VOICE_ADJUSTMENT
        )
        val totalMaleWeight = (maleSum + hairWeight)
            .coerceAtMost(MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FACIAL_HAIR_ADJUSTMENT)

        val netDelta = (totalFemaleWeight - totalMaleWeight).coerceIn(
            -(MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FACIAL_HAIR_ADJUSTMENT),
            MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FEMALE_VOICE_ADJUSTMENT
        )

        val maleProfileMatched = maleCount > 0 && (
            totalMaleWeight > totalFemaleWeight ||
                (totalMaleWeight == totalFemaleWeight && maleCount > femaleCount)
            )
        val femaleProfileMatched = hasNoMustacheOrBeard && femaleCount > 0 && (
            totalFemaleWeight > totalMaleWeight ||
                (totalFemaleWeight == totalMaleWeight && femaleCount > maleCount)
            )

        val profileLabel = when {
            maleProfileMatched -> MALE_PROFILE.name
            femaleProfileMatched -> FEMALE_PROFILE.name
            else -> "NEUTRAL_PROFILE"
        }

        return EnsembleCueEvaluation(
            femaleCueCount = femaleCount,
            maleCueCount = maleCount,
            femaleWeightSum = totalFemaleWeight,
            maleWeightSum = totalMaleWeight,
            netProbabilityDelta = netDelta,
            verifiedFacialHairScore = facialHair,
            isJuvenileCautious = false,
            coOccurrenceConfirmed = maleCount > 0 || femaleCount > 0,
            maleProfileMatched = maleProfileMatched,
            femaleProfileMatched = femaleProfileMatched,
            profileMatch = profileLabel,
            femaleVoiceApplied = voiceApplied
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
        childScore: Float = 0f,
        femaleVoiceCue: FemaleVoiceCue = FemaleVoiceCue(),
        femaleVoiceScore: Float? = null
    ): FacialAppearanceReport {
        val resolvedVoiceCue = if (!femaleVoiceCue.isActive && femaleVoiceScore != null && femaleVoiceScore.isFinite()) {
            val clamped = femaleVoiceScore.coerceIn(0f, 1f)
            FemaleVoiceCue(
                isActive = clamped >= FemaleAppearanceAuditor.REFERENCE_PROFILE.femaleVoiceMinScore,
                femaleVoiceProbability = clamped,
                sourceLabel = "female_voice_score"
            )
        } else {
            femaleVoiceCue
        }
        val resolvedVoiceScore = femaleVoiceScore?.takeIf { it.isFinite() }?.coerceIn(0f, 1f)
            ?: resolvedVoiceCue.takeIf { it.isActive }?.femaleVoiceProbability?.coerceIn(0f, 1f)

        val hasValidModel = hasModelScore && modelFemaleProbability != null && modelFemaleProbability.isFinite()
        val modelFemArg = if (hasValidModel) modelFemaleProbability.coerceIn(0f, 1f) else null
        val modelMaleArg = modelFemArg?.let { (1f - it).coerceIn(0f, 1f) }
        // Female voice signal applies STRICTLY inside the female audit path ONLY.
        val femaleAudit = FemaleAppearanceAuditor.audit(
            cues = structureCues,
            facialHairScore = facialHairScore,
            modelFemaleProbability = modelFemArg,
            femaleVoiceScore = resolvedVoiceScore
        )
        val maleAudit = MaleAppearanceAuditor.audit(
            cues = structureCues,
            facialHairScore = facialHairScore,
            modelMaleProbability = modelMaleArg,
            shadowLikely = shadowLikely
        )

        val ensemble = evaluateEnsembleCues(
            cues = structureCues,
            facialHairScore = facialHairScore,
            femaleVoiceCue = resolvedVoiceCue
        )
        val hair = ensemble.verifiedFacialHairScore
        val noMustacheOrBeard = hair <= FEMALE_PROFILE.absentFacialHairMaxScore

        // Mandatory pre-decision orientation check for model_gender_q.tflite [index 0 = male, index 1 = female].
        val orientationCheck = if (hasValidModel) {
            checkModelOutputOrientation(
                maleProb = modelMaleArg ?: 0.5f,
                femaleProb = modelFemArg ?: 0.5f,
                verifiedFacialHairScore = hair,
                femaleCueCount = ensemble.femaleCueCount,
                maleCueCount = ensemble.maleCueCount
            )
        } else {
            null
        }

        val baseFemale = modelFemArg ?: 0.5f
        val probFemale = (baseFemale + ensemble.netProbabilityDelta).coerceIn(0f, 1f)
        val probMale = (1f - probFemale).coerceIn(0f, 1f)
        val rawConfidence = max(probFemale, probMale)
        val margin = abs(probFemale - probMale)

        val inSupportedDistance = faceNormWidth in FEMALE_PROFILE.minDistanceFaceWidthRatio..FEMALE_PROFILE.maxCloseFaceWidthRatio

        val (predicted, reason) = when {
            orientationCheck?.inversionSuspected == true -> {
                if (!noMustacheOrBeard || maleAudit.hasFacialHairCue) {
                    DetectedGender.MALE to "male_orientation_conflict_guard"
                } else {
                    DetectedGender.UNKNOWN to "model_orientation_conflict_unknown"
                }
            }
            !noMustacheOrBeard && (hair >= MALE_PROFILE.verifiedFacialHairHardBlockScore || maleAudit.hasFacialHairCue || probMale >= probFemale) ->
                DetectedGender.MALE to "facial_hair_blocks_female"
            margin >= MIN_GENDER_MARGIN && probFemale > probMale && noMustacheOrBeard ->
                DetectedGender.FEMALE to if (ensemble.femaleVoiceApplied) "female_shape_and_voice" else "female_shape_match"
            margin >= MIN_GENDER_MARGIN && probMale > probFemale ->
                DetectedGender.MALE to if (hasValidModel) "male_shape_match" else "male_shape_cues_only"
            femaleAudit.isMatch && !maleAudit.isMatch && noMustacheOrBeard ->
                DetectedGender.FEMALE to femaleAudit.decisionReason
            maleAudit.isMatch && !femaleAudit.isMatch ->
                DetectedGender.MALE to maleAudit.decisionReason
            ensemble.femaleVoiceApplied && noMustacheOrBeard && maleAudit.matchedCueCount == 0 ->
                DetectedGender.FEMALE to "female_voice_assist_match"
            else -> DetectedGender.UNKNOWN to "neutral_shape_tie"
        }

        val reasons = buildList {
            if (orientationCheck?.inversionSuspected == true) add(orientationCheck.warningReason)
            if (predicted == DetectedGender.UNKNOWN) add("neutral_shape_tie")
        }

        return FacialAppearanceReport(
            predictedGender = predicted,
            femaleProbability = probFemale,
            maleProbability = probMale,
            confidence = rawConfidence,
            isUncertain = predicted == DetectedGender.UNKNOWN,
            uncertaintyReasons = reasons,
            structureCues = structureCues,
            facialHairScore = hair,
            shadowLikely = false,
            modelScoreAvailable = hasValidModel,
            modelSourceLabel = if (hasValidModel) MODEL_ASSET_LABEL else "shape_cues",
            femaleCueCount = ensemble.femaleCueCount,
            maleCueCount = ensemble.maleCueCount,
            isJuvenileCautious = false,
            ensembleAdjustment = ensemble.netProbabilityDelta,
            decisionReason = reason,
            orientationCheck = orientationCheck,
            profileMatch = ensemble.profileMatch,
            maleProfileMatched = ensemble.maleProfileMatched,
            femaleProfileMatched = ensemble.femaleProfileMatched,
            femaleAudit = femaleAudit,
            maleAudit = maleAudit,
            voiceCue = femaleVoiceCue,
            distanceRangeSupported = inSupportedDistance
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
