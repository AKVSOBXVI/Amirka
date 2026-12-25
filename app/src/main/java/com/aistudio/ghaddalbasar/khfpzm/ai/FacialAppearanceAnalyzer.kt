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
 *
 * CRITICAL: NO single trait in this structure is ever decisive on its own.
 * [FacialAppearanceAnalyzer] combines co-occurring proportional cues with strict per-cue caps,
 * child caution, sharp-angle damping, and side-shadow suppression.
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

/**
 * Result of scoring the co-occurring female vs male proportional ensemble.
 */
data class EnsembleCueEvaluation(
    val femaleCueCount: Int,
    val maleCueCount: Int,
    val femaleWeightSum: Float,
    val maleWeightSum: Float,
    val netProbabilityDelta: Float,
    val verifiedFacialHairScore: Float,
    val isJuvenileCautious: Boolean,
    val coOccurrenceConfirmed: Boolean
)

/**
 * Honest probabilistic result from [FacialAppearanceAnalyzer].
 */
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
    val ensembleAdjustment: Float = 0f
) {
    fun shouldBlurForFilter(
        personFilter: PersonFilter,
        blurUnknownFallback: Boolean
    ): Boolean = when (personFilter) {
        PersonFilter.WOMEN_AND_MEN -> true
        PersonFilter.WOMEN_ONLY -> when (predictedGender) {
            DetectedGender.FEMALE -> true
            DetectedGender.MALE -> false
            DetectedGender.UNKNOWN -> blurUnknownFallback
        }
        PersonFilter.MEN_ONLY -> when (predictedGender) {
            DetectedGender.MALE -> true
            DetectedGender.FEMALE -> false
            DetectedGender.UNKNOWN -> blurUnknownFallback
        }
    }
}

/**
 * On-device probabilistic multi-cue facial & body appearance analyzer.
 *
 * Principles:
 * - Combines the trained quantized LiteRT model (`assets/model_gender_q.tflite`) with
 *   a **co-occurring ensemble** of normalized facial and optional body proportions.
 * - Female-leaning ensemble requires co-occurrence of narrower/curved jaw & chin,
 *   higher/thinner/more arched eyebrows with lighter brow ridge, fuller upper cheeks,
 *   absence of dense facial hair (never decisive alone), and optional narrower shoulders / defined waist.
 * - Male-leaning ensemble requires co-occurrence of wider/squarer jaw & chin,
 *   closer/straighter eyebrows with stronger brow ridge, relatively larger nose/bone frame,
 *   non-shadow verified beard/mustache (excluding side lighting), and optional broader shoulders/chest.
 * - Cautious on children/juveniles, sharp side angles, and harsh/skewed lighting.
 */
object FacialAppearanceAnalyzer {

    const val MODEL_ASSET_LABEL = "litert:model_gender_q.tflite"
    const val MIN_SHARPNESS_FOR_DECISION = 3.5f
    const val MIN_NORM_FACE_WIDTH_FOR_CERTAINTY = 0.055f
    const val MAX_YAW_DEG_FOR_DECISION = 36f
    const val SHARP_YAW_DAMP_DEG = 28f
    const val JUVENILE_CAUTION_SCORE = 0.55f
    const val DECISIVE_FEMALE_THRESHOLD = 0.62f
    const val DECISIVE_MALE_THRESHOLD = 0.38f
    const val MAX_STRUCTURE_WEIGHT_ADJUSTMENT = 0.11f
    const val MAX_FACIAL_HAIR_ADJUSTMENT = 0.14f

    /**
     * Scale-invariant structural ratios extracted from normalized or pixel landmarks & contours.
     */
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

    /**
     * Evaluates the combined proportional cue ensemble so NO single trait can flip classification.
     * Enforces side-lighting shadow exclusion, sharp-angle damping, and juvenile caution.
     */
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

        // Explicitly exclude side-lighting shadows from facial hair cue!
        val verifiedHair = if (harshLight) 0f else facialHairScore.coerceIn(0f, 1f)
        val lightDamp = if (harshLight) 0.30f else 1.0f
        val angleDamp = if (sharpAngle) 0.35f else 1.0f

        var femaleCount = 0
        var maleCount = 0
        var femaleSum = 0f
        var maleSum = 0f

        // 1. Jaw & chin proportions (narrower/curved vs wider/straighter/squarer)
        val jaw = cues.jawToFaceWidthRatio
        val chin = cues.chinSharpnessRatio
        if ((jaw != null && jaw <= 0.75f) || (chin != null && chin <= 0.36f)) {
            femaleCount++
            var w = 0f
            if (jaw != null && jaw <= 0.75f) w += 0.020f
            if (chin != null && chin <= 0.36f) w += 0.015f
            femaleSum += w * angleDamp
        } else if ((jaw != null && jaw >= 0.86f) || (chin != null && chin >= 0.50f)) {
            maleCount++
            var w = 0f
            if (jaw != null && jaw >= 0.86f) w += 0.020f
            if (chin != null && chin >= 0.50f) w += 0.015f
            maleSum += w * angleDamp
        }

        // 2. Eyebrows + brow-ridge prominence
        val browSpacing = cues.browToEyeSpacingRatio
        val browArch = cues.browArchRatio
        val browThick = cues.browThicknessRatio
        val browRidge = cues.browRidgeProminenceHint
        val femaleBrowMatch = (
            (browSpacing != null && browSpacing >= 0.100f) ||
                (browArch != null && browArch >= 0.11f) ||
                (browThick != null && browThick <= 0.045f)
            ) && (browRidge == null || browRidge < 0.45f)
        val maleBrowMatch = (
            (browSpacing != null && browSpacing <= 0.068f) ||
                (browArch != null && browArch <= 0.06f) ||
                (browRidge != null && browRidge >= 0.58f)
            )
        if (femaleBrowMatch && !maleBrowMatch) {
            femaleCount++
            femaleSum += 0.030f * angleDamp * lightDamp
        } else if (maleBrowMatch) {
            maleCount++
            maleSum += 0.030f * angleDamp * lightDamp
        }

        // 3. Upper cheek fullness vs jaw taper (female) vs larger nose/bone frame (male)
        val cheekFullness = cues.cheekFullnessRatio
        if (cheekFullness != null && cheekFullness >= 1.24f) {
            femaleCount++
            femaleSum += 0.025f * angleDamp
        }
        val noseToFace = cues.noseToFaceRatio
        if (noseToFace != null && noseToFace >= 0.28f) {
            maleCount++
            maleSum += 0.025f * angleDamp
        }

        // 4. Body proportions (shoulder-to-hip & waist definition — optional, never decisive alone!)
        val shr = cues.shoulderToHipRatio
        val wth = cues.waistToHipRatio
        if ((shr != null && shr <= 1.06f) || (wth != null && wth <= 0.78f)) {
            femaleCount++
            var w = 0f
            if (shr != null && shr <= 1.06f) w += 0.018f
            if (wth != null && wth <= 0.78f) w += 0.012f
            femaleSum += w
        } else if (shr != null && shr >= 1.22f) {
            maleCount++
            maleSum += 0.030f
        }

        // 5. Facial hair (verified NOT shadow).
        // Absence of dense facial hair ONLY contributes as a small supporting female cue when >= 2
        // OTHER independent female cues already co-occur (zero female bias on clean-shaven men!).
        val preHairFemaleCount = femaleCount
        if (verifiedHair >= 0.24f) {
            maleCount++
            maleSum += (verifiedHair * MAX_FACIAL_HAIR_ADJUSTMENT).coerceIn(0f, MAX_FACIAL_HAIR_ADJUSTMENT)
        } else if (verifiedHair < 0.16f && preHairFemaleCount >= 2 && maleCount == 0) {
            femaleCount++
            femaleSum += 0.015f
        }

        // Strict co-occurrence gate: require >= 2 agreeing cues before applying full ensemble weight!
        val femaleEffective = when {
            preHairFemaleCount >= 2 -> femaleSum.coerceAtMost(MAX_STRUCTURE_WEIGHT_ADJUSTMENT)
            femaleCount == 1 -> femaleSum * 0.20f
            else -> 0f
        }
        val maleNonHairCap = MAX_STRUCTURE_WEIGHT_ADJUSTMENT + MAX_FACIAL_HAIR_ADJUSTMENT
        val maleEffective = when {
            maleCount >= 2 -> maleSum.coerceAtMost(maleNonHairCap)
            verifiedHair >= 0.34f -> maleSum.coerceAtMost(MAX_FACIAL_HAIR_ADJUSTMENT)
            maleCount == 1 -> maleSum * 0.20f
            else -> 0f
        }

        var netDelta = femaleEffective - maleEffective
        // Juvenile caution: drastically damp gendered structural/body deltas on children.
        if (isJuvenile) {
            netDelta *= 0.15f
        }
        netDelta = netDelta.coerceIn(-maleNonHairCap, MAX_STRUCTURE_WEIGHT_ADJUSTMENT)

        return EnsembleCueEvaluation(
            femaleCueCount = femaleCount,
            maleCueCount = maleCount,
            femaleWeightSum = femaleSum,
            maleWeightSum = maleSum,
            netProbabilityDelta = netDelta,
            verifiedFacialHairScore = verifiedHair,
            isJuvenileCautious = isJuvenile,
            coOccurrenceConfirmed = preHairFemaleCount >= 2 || maleCount >= 2
        )
    }

    /**
     * Fuses the trained LiteRT model probability with the co-occurring multi-cue ensemble
     * while enforcing caution on children, sharp side angles, harsh lighting, and tiny/blurry faces.
     */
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

        if (!hasModelScore || modelFemaleProbability == null) {
            reasons.add("model_score_unavailable")
        }
        if (sharpnessScore < MIN_SHARPNESS_FOR_DECISION) {
            reasons.add("image_blurry_or_low_detail")
        }
        if (faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY) {
            reasons.add("face_too_distant_or_small")
        }
        if (abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION) {
            reasons.add("extreme_head_yaw")
        }
        if (lightingSkewed || shadowLikely) {
            reasons.add("skewed_lighting")
        }
        if (ensemble.isJuvenileCautious) {
            reasons.add("juvenile_caution")
        }

        // Start from real trained model probability (neutral 0.50 if unavailable — zero bias).
        val baseFemale = if (hasModelScore && modelFemaleProbability != null) {
            modelFemaleProbability.coerceIn(0f, 1f)
        } else {
            0.5f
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
        val calibratedConfidence = (rawConfidence * qualityFactor).coerceIn(0f, 1f)

        val qualityTooLow = !hasModelScore ||
            sharpnessScore < MIN_SHARPNESS_FOR_DECISION ||
            faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY ||
            abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION ||
            (ensemble.isJuvenileCautious && rawConfidence < 0.90f)

        val predicted = when {
            qualityTooLow -> DetectedGender.UNKNOWN
            probFemale >= DECISIVE_FEMALE_THRESHOLD && clampedHair < 0.42f -> DetectedGender.FEMALE
            probFemale <= DECISIVE_MALE_THRESHOLD -> DetectedGender.MALE
            clampedHair >= 0.48f && probFemale < 0.72f && ensemble.maleCueCount >= 2 -> DetectedGender.MALE
            else -> {
                reasons.add("ambiguous_probability")
                DetectedGender.UNKNOWN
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
            ensembleAdjustment = ensemble.netProbabilityDelta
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
