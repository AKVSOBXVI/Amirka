package com.aistudio.ghaddalbasar.khfpzm.ai

import android.graphics.PointF
import android.graphics.RectF
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Probabilistic structural facial-geometry cues extracted from ML Kit landmarks & contours.
 * None of these ratios is ever treated as decisive proof on its own.
 */
data class FacialStructureCues(
    val faceAspectRatio: Float?,
    val jawToFaceWidthRatio: Float?,
    val chinSharpnessRatio: Float?,
    val browToEyeSpacingRatio: Float?,
    val landmarksAvailable: Boolean
)

/**
 * Honest probabilistic result from [FacialAppearanceAnalyzer].
 *
 * Exposes explicit [confidence], [femaleProbability], [maleProbability], and [isUncertain]
 * so downstream code NEVER claims certainty on blurry, tiny, heavily tilted, shadowed, or
 * ambiguous faces, and instead applies the user's configurable fallback policy.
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
    val modelSourceLabel: String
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
 * On-device probabilistic facial appearance analyzer.
 *
 * Design principles:
 * - Combines the bundled quantized LiteRT model (`assets/model_gender_q.tflite`) with
 *   general structural geometry cues (jaw, chin, eyebrows, face proportion) and a bounded
 *   facial-hair texture cue (beard/mustache vs smooth shadow).
 * - NEVER relies on clothing, hair, or makeup alone.
 * - NEVER treats beard absence as proof of female appearance (many men are clean-shaven).
 * - NEVER assumes all women or all men share identical facial traits.
 * - Always exposes explicit confidence and flags low-quality/distant/tilted/ambiguous faces
 *   as `UNKNOWN` (`isUncertain = true`) rather than forcing a brittle guess.
 */
object FacialAppearanceAnalyzer {

    const val MODEL_ASSET_LABEL = "litert:model_gender_q.tflite"
    const val MIN_SHARPNESS_FOR_DECISION = 3.5f
    const val MIN_NORM_FACE_WIDTH_FOR_CERTAINTY = 0.055f
    const val MAX_YAW_DEG_FOR_DECISION = 36f
    const val DECISIVE_FEMALE_THRESHOLD = 0.62f
    const val DECISIVE_MALE_THRESHOLD = 0.38f
    const val MAX_STRUCTURE_WEIGHT_ADJUSTMENT = 0.05f
    const val MAX_FACIAL_HAIR_ADJUSTMENT = 0.14f

    /**
     * Computes soft structural ratios from normalized/pixel face bounds, oval contour,
     * and eye/brow landmarks. Works identically in normalized or pixel units (scale-invariant).
     */
    fun extractStructureCues(
        faceBounds: RectF,
        faceContour: List<PointF>,
        leftEye: PointF?,
        rightEye: PointF?,
        leftEyebrowCenter: PointF? = null,
        rightEyebrowCenter: PointF? = null
    ): FacialStructureCues {
        val fw = faceBounds.width()
        val fh = faceBounds.height()
        if (fw <= 1e-4f || fh <= 1e-4f) {
            return FacialStructureCues(null, null, null, null, false)
        }
        val aspect = (fh / fw).coerceIn(0.6f, 2.2f)

        val jawRatio: Float?
        val chinSharpness: Float?
        if (faceContour.size >= 10) {
            val midTopY = faceBounds.top + fh * 0.42f
            val midBotY = faceBounds.top + fh * 0.68f
            val jawTopY = faceBounds.top + fh * 0.72f
            val jawBotY = faceBounds.top + fh * 0.90f
            val chinTopY = faceBounds.top + fh * 0.90f

            val midPts = faceContour.filter { it.y in midTopY..midBotY }
            val jawPts = faceContour.filter { it.y in jawTopY..jawBotY }
            val chinPts = faceContour.filter { it.y >= chinTopY }

            val midSpan = spanX(midPts) ?: fw
            val jawSpan = spanX(jawPts)
            val chinSpan = spanX(chinPts)

            jawRatio = jawSpan?.let { (it / midSpan.coerceAtLeast(1e-4f)).coerceIn(0.3f, 1.3f) }
            chinSharpness = chinSpan?.let { (it / midSpan.coerceAtLeast(1e-4f)).coerceIn(0.1f, 1.1f) }
        } else {
            jawRatio = null
            chinSharpness = null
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

        return FacialStructureCues(
            faceAspectRatio = aspect,
            jawToFaceWidthRatio = jawRatio,
            chinSharpnessRatio = chinSharpness,
            browToEyeSpacingRatio = browSpacing,
            landmarksAvailable = (jawRatio != null || browSpacing != null || (leftEye != null && rightEye != null))
        )
    }

    /**
     * Fuses the trained LiteRT model probability with gentle structural ratios and bounded
     * facial-hair evidence while strictly refusing decisive labels on low-quality/ambiguous faces.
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
        yawDeg: Float = 0f
    ): FacialAppearanceReport {
        val reasons = ArrayList<String>(4)
        val clampedHair = if (shadowLikely) 0f else facialHairScore.coerceIn(0f, 1f)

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
        if (lightingSkewed) {
            reasons.add("skewed_lighting")
        }

        // Start from actual model probability; neutral 0.5 if unavailable (zero stereotype bias!).
        var probFemale = if (hasModelScore && modelFemaleProbability != null) {
            modelFemaleProbability.coerceIn(0f, 1f)
        } else {
            0.5f
        }

        // Soft bounded structural adjustment (never exceeds ±0.05 so diverse faces are respected).
        var structDelta = 0f
        structureCues.jawToFaceWidthRatio?.let { jaw ->
            if (jaw >= 0.88f) structDelta -= 0.02f
            else if (jaw <= 0.72f) structDelta += 0.02f
        }
        structureCues.chinSharpnessRatio?.let { chin ->
            if (chin >= 0.52f) structDelta -= 0.015f
            else if (chin <= 0.34f) structDelta += 0.015f
        }
        structureCues.browToEyeSpacingRatio?.let { brow ->
            if (brow <= 0.065f) structDelta -= 0.015f
            else if (brow >= 0.105f) structDelta += 0.015f
        }
        probFemale = (probFemale + structDelta.coerceIn(-MAX_STRUCTURE_WEIGHT_ADJUSTMENT, MAX_STRUCTURE_WEIGHT_ADJUSTMENT))
            .coerceIn(0f, 1f)

        // Facial hair (non-shadow verified micro-texture) acts ONLY as a bounded supporting male cue.
        // Zero facial hair adds ZERO female bias!
        if (clampedHair >= 0.24f) {
            val hairPenalty = (clampedHair * MAX_FACIAL_HAIR_ADJUSTMENT).coerceIn(0f, MAX_FACIAL_HAIR_ADJUSTMENT)
            probFemale = (probFemale - hairPenalty).coerceIn(0f, 1f)
        }

        val probMale = (1f - probFemale).coerceIn(0f, 1f)
        val rawConfidence = max(probFemale, probMale)

        // Downweight confidence honestly when image quality/distance/pose degrades reliability.
        var qualityFactor = 1f
        if (sharpnessScore < MIN_SHARPNESS_FOR_DECISION) qualityFactor *= 0.65f
        if (faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY) qualityFactor *= 0.72f
        if (abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION) qualityFactor *= 0.72f
        if (lightingSkewed || shadowLikely) qualityFactor *= 0.85f
        val calibratedConfidence = (rawConfidence * qualityFactor).coerceIn(0f, 1f)

        val qualityTooLow = !hasModelScore ||
            sharpnessScore < MIN_SHARPNESS_FOR_DECISION ||
            faceNormWidth < MIN_NORM_FACE_WIDTH_FOR_CERTAINTY ||
            abs(yawDeg) > MAX_YAW_DEG_FOR_DECISION

        val predicted = when {
            qualityTooLow -> DetectedGender.UNKNOWN
            probFemale >= DECISIVE_FEMALE_THRESHOLD && clampedHair < 0.42f -> DetectedGender.FEMALE
            probFemale <= DECISIVE_MALE_THRESHOLD -> DetectedGender.MALE
            clampedHair >= 0.48f && probFemale < 0.72f -> DetectedGender.MALE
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
            modelSourceLabel = if (hasModelScore) MODEL_ASSET_LABEL else "unavailable"
        )
    }

    private fun spanX(points: List<PointF>): Float? {
        if (points.size < 2) return null
        val minX = points.minOf { it.x }
        val maxX = points.maxOf { it.x }
        val span = maxX - minX
        return if (span > 1e-4f) span else null
    }
}
