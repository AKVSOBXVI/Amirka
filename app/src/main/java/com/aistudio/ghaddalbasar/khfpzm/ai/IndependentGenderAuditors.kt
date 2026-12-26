package com.aistudio.ghaddalbasar.khfpzm.ai

import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter

/**
 * Anonymous structural geometry profile calibrated from the user-provided female reference image:
 * - Soft, tapering oval jawline & delicate narrower chin
 * - Elevated, clearly arched/defined eyebrows above the eyelids (bold/defined brows permitted when elevated/arched)
 * - Fuller upper cheeks relative to lower jaw
 * - Compact nose width relative to face width
 * - Optional long hair cue
 * - Optional narrower shoulder-to-hip / defined waist proportions
 * - Mandatory absence of beard and mustache (`facialHairScore <= 0.08f`)
 *
 * Contains NO personal image bytes, handles, or text from the screenshot.
 */
data class FemaleReferenceProfile(
    val name: String = "FEMALE_REFERENCE_PROFILE",
    val jawMaxWidthRatio: Float = 0.78f,
    val chinMaxSharpnessRatio: Float = 0.40f,
    val browMinEyeSpacingRatio: Float = 0.095f,
    val browMinArchRatio: Float = 0.08f,
    val browRidgeMaxProminence: Float = 0.48f,
    val cheekMinFullnessRatio: Float = 1.18f,
    val noseMaxFaceRatio: Float = 0.24f,
    val shoulderToHipMaxRatio: Float = 1.08f,
    val waistToHipMaxRatio: Float = 0.80f,
    val longHairMinScore: Float = 0.55f,
    val femaleVoiceMinScore: Float = 0.55f,
    val maxFacialHairScore: Float = 0.08f,
    val matchThreshold: Float = 0.50f
)

data class FemaleAuditResult(
    val isMatch: Boolean,
    val femaleScore: Float,
    val referenceCueScore: Float,
    val matchedCueCount: Int,
    val matchedCues: List<String>,
    val hasDenseFacialHair: Boolean,
    val profileName: String,
    val decisionReason: String,
    val femaleVoiceApplied: Boolean = false
)

data class MaleAuditResult(
    val isMatch: Boolean,
    val maleScore: Float,
    val structuralCueScore: Float,
    val matchedCueCount: Int,
    val matchedCues: List<String>,
    val hasFacialHairCue: Boolean,
    val profileName: String,
    val decisionReason: String
)

/**
 * Completely independent female-appearance auditor.
 * NEVER reads, invokes, or depends on [MaleAppearanceAuditor].
 * - Enforces mandatory absence of beard/mustache (`facialHairScore <= 0.08f`).
 * - Incorporates optional long-hair cue and optional female voice signal STRICTLY inside the female path
 *   (never passed to or used by [MaleAppearanceAuditor]).
 */
object FemaleAppearanceAuditor {

    val REFERENCE_PROFILE = FemaleReferenceProfile()

    private const val MAX_CUE_BOOST = 0.30f
    private const val MAX_VOICE_BOOST = 0.14f
    private const val DENSE_HAIR_PENALTY_WEIGHT = 0.45f
    private const val MAX_DENSE_HAIR_PENALTY = 0.40f

    fun audit(
        cues: FacialStructureCues,
        facialHairScore: Float,
        modelFemaleProbability: Float? = null,
        femaleVoiceScore: Float? = null
    ): FemaleAuditResult {
        val hair = facialHairScore.coerceIn(0f, 1f)
        val exceedsCleanFaceLimit = hair > REFERENCE_PROFILE.maxFacialHairScore
        val matched = ArrayList<String>(9)
        var cueBoost = 0f

        val jaw = cues.jawToFaceWidthRatio
        if (jaw != null && jaw <= REFERENCE_PROFILE.jawMaxWidthRatio) {
            matched.add("soft_narrow_jaw")
            cueBoost += 0.055f
        }
        val chin = cues.chinSharpnessRatio
        if (chin != null && chin <= REFERENCE_PROFILE.chinMaxSharpnessRatio) {
            matched.add("delicate_chin")
            cueBoost += 0.045f
        }

        // Reference female face has clearly elevated/defined eyebrows (arch OR elevation, no penalty for defined thickness).
        val browSpacing = cues.browToEyeSpacingRatio
        val browArch = cues.browArchRatio
        val browRidge = cues.browRidgeProminenceHint
        val elevatedOrArchedBrow =
            (browSpacing != null && browSpacing >= REFERENCE_PROFILE.browMinEyeSpacingRatio) ||
                (browArch != null && browArch >= REFERENCE_PROFILE.browMinArchRatio)
        val softForehead = browRidge == null || browRidge <= REFERENCE_PROFILE.browRidgeMaxProminence
        if (elevatedOrArchedBrow && softForehead) {
            matched.add("elevated_arched_brow")
            cueBoost += 0.065f
        }

        val cheeks = cues.cheekFullnessRatio
        if (cheeks != null && cheeks >= REFERENCE_PROFILE.cheekMinFullnessRatio) {
            matched.add("full_upper_cheeks")
            cueBoost += 0.045f
        }

        val nose = cues.noseToFaceRatio
        if (nose != null && nose <= REFERENCE_PROFILE.noseMaxFaceRatio) {
            matched.add("compact_nose")
            cueBoost += 0.030f
        }

        val hasLongHair = cues.hasLongHair ||
            (cues.longHairHint == true) ||
            (cues.longHairScore != null && cues.longHairScore >= REFERENCE_PROFILE.longHairMinScore)
        if (hasLongHair) {
            matched.add("long_hair")
            cueBoost += 0.055f
        }

        val shr = cues.shoulderToHipRatio
        val wth = cues.waistToHipRatio
        if ((shr != null && shr <= REFERENCE_PROFILE.shoulderToHipMaxRatio) ||
            (wth != null && wth <= REFERENCE_PROFILE.waistToHipMaxRatio)
        ) {
            matched.add("female_body_ratio")
            cueBoost += 0.045f
        }

        // Female voice signal applies STRICTLY inside the female audit path ONLY.
        val validVoice = femaleVoiceScore?.takeIf { it.isFinite() }?.coerceIn(0f, 1f)
        val voiceApplied = validVoice != null && validVoice >= REFERENCE_PROFILE.femaleVoiceMinScore
        val voiceBoost = if (voiceApplied) {
            matched.add("female_voice")
            (validVoice!! * MAX_VOICE_BOOST).coerceIn(0.04f, MAX_VOICE_BOOST)
        } else {
            0f
        }

        val clampedBoost = (cueBoost.coerceAtMost(MAX_CUE_BOOST) + voiceBoost)
            .coerceAtMost(MAX_CUE_BOOST + MAX_VOICE_BOOST)
        val hairPenalty = if (exceedsCleanFaceLimit) {
            (hair * DENSE_HAIR_PENALTY_WEIGHT).coerceIn(0.10f, MAX_DENSE_HAIR_PENALTY)
        } else {
            0f
        }

        val baseProb = if (modelFemaleProbability != null && modelFemaleProbability.isFinite()) {
            modelFemaleProbability.coerceIn(0f, 1f)
        } else {
            0.50f
        }
        val finalScore = (baseProb + clampedBoost - hairPenalty).coerceIn(0f, 1f)

        // Mandatory rule: facialHairScore MUST be <= 0.08f, AND strictly above 0.50f (never blur neutral ties).
        val isMatch = !exceedsCleanFaceLimit && when {
            modelFemaleProbability != null && modelFemaleProbability.isFinite() ->
                finalScore > REFERENCE_PROFILE.matchThreshold
            else ->
                matched.isNotEmpty() && finalScore > REFERENCE_PROFILE.matchThreshold
        }

        val reason = when {
            exceedsCleanFaceLimit -> "female_audit_rejected_facial_hair_gt_0_08"
            isMatch && matched.isNotEmpty() -> "female_reference_match:${matched.joinToString("+")}"
            isMatch -> "female_model_match"
            else -> "female_audit_no_match"
        }

        return FemaleAuditResult(
            isMatch = isMatch,
            femaleScore = finalScore,
            referenceCueScore = clampedBoost,
            matchedCueCount = matched.size,
            matchedCues = matched,
            hasDenseFacialHair = exceedsCleanFaceLimit,
            profileName = REFERENCE_PROFILE.name,
            decisionReason = reason,
            femaleVoiceApplied = voiceApplied
        )
    }
}

/**
 * Anonymous structural geometry profile calibrated from both user-provided male reference images:
 * - Reference 1: full dense beard & mustache, straighter low-set brows, wider/longer nose, broader lower face
 * - Reference 2: distinct mustache with light chin stubble, straight horizontal brows closer to eyes, broader jaw/chin
 *
 * Contains NO personal image bytes, handles, or text from the screenshots.
 */
data class MaleReferenceProfile(
    val name: String = "MALE_REFERENCE_PROFILE",
    val jawMinWidthRatio: Float = 0.84f,
    val chinMinBroadnessRatio: Float = 0.48f,
    val browMaxEyeSpacingRatio: Float = 0.075f,
    val browMaxArchRatio: Float = 0.070f,
    val browRidgeMinProminence: Float = 0.54f,
    val cheekMaxFullnessRatio: Float = 1.13f,
    val noseMinFaceRatio: Float = 0.25f,
    val shoulderToHipMinRatio: Float = 1.20f,
    val mustacheOrStubbleMinScore: Float = 0.20f,
    val confirmedFacialHairHardScore: Float = 0.25f,
    val matchThreshold: Float = 0.50f
)

/**
 * Completely independent male-appearance auditor.
 * NEVER reads, invokes, or depends on [FemaleAppearanceAuditor].
 * NEVER consumes female voice signals or long-hair female cues.
 */
object MaleAppearanceAuditor {

    val REFERENCE_PROFILE = MaleReferenceProfile()

    private const val MAX_CUE_BOOST = 0.26f
    private const val MAX_HAIR_BOOST = 0.28f

    fun audit(
        cues: FacialStructureCues,
        facialHairScore: Float,
        modelMaleProbability: Float? = null
    ): MaleAuditResult {
        val hair = facialHairScore.coerceIn(0f, 1f)
        val hasMustacheOrStubble = hair >= REFERENCE_PROFILE.mustacheOrStubbleMinScore
        val hasConfirmedFacialHair = hair >= REFERENCE_PROFILE.confirmedFacialHairHardScore
        val matched = ArrayList<String>(7)
        var cueBoost = 0f

        val jaw = cues.jawToFaceWidthRatio
        if (jaw != null && jaw >= REFERENCE_PROFILE.jawMinWidthRatio) {
            matched.add("wide_straight_jaw")
            cueBoost += 0.055f
        }
        val chin = cues.chinSharpnessRatio
        if (chin != null && chin >= REFERENCE_PROFILE.chinMinBroadnessRatio) {
            matched.add("broad_chin")
            cueBoost += 0.045f
        }

        val browSpacing = cues.browToEyeSpacingRatio
        val browArch = cues.browArchRatio
        val browRidge = cues.browRidgeProminenceHint
        if ((browSpacing != null && browSpacing <= REFERENCE_PROFILE.browMaxEyeSpacingRatio) ||
            (browArch != null && browArch <= REFERENCE_PROFILE.browMaxArchRatio) ||
            (browRidge != null && browRidge >= REFERENCE_PROFILE.browRidgeMinProminence)
        ) {
            matched.add("low_straight_brow_or_ridge")
            cueBoost += 0.055f
        }

        val cheeks = cues.cheekFullnessRatio
        if (cheeks != null && cheeks <= REFERENCE_PROFILE.cheekMaxFullnessRatio) {
            matched.add("flatter_cheeks")
            cueBoost += 0.040f
        }

        val nose = cues.noseToFaceRatio
        if (nose != null && nose >= REFERENCE_PROFILE.noseMinFaceRatio) {
            matched.add("larger_nose_ratio")
            cueBoost += 0.045f
        }

        val shr = cues.shoulderToHipRatio
        if (shr != null && shr >= REFERENCE_PROFILE.shoulderToHipMinRatio) {
            matched.add("broad_shoulders")
            cueBoost += 0.055f
        }

        // Covers BOTH full dense beard (Reference 1) AND mustache / chin stubble (Reference 2).
        val hairBoost = if (hasMustacheOrStubble) {
            matched.add(if (hasConfirmedFacialHair) "confirmed_beard_or_mustache" else "mustache_or_stubble")
            (hair * 0.42f).coerceIn(0.08f, MAX_HAIR_BOOST)
        } else {
            0f
        }

        val totalBoost = (cueBoost.coerceAtMost(MAX_CUE_BOOST) + hairBoost)
            .coerceAtMost(MAX_CUE_BOOST + MAX_HAIR_BOOST)
        val baseProb = if (modelMaleProbability != null && modelMaleProbability.isFinite()) {
            modelMaleProbability.coerceIn(0f, 1f)
        } else {
            0.50f
        }
        val finalScore = (baseProb + totalBoost).coerceIn(0f, 1f)

        val isMatch = hasConfirmedFacialHair || when {
            modelMaleProbability != null && modelMaleProbability.isFinite() ->
                finalScore > REFERENCE_PROFILE.matchThreshold
            else ->
                matched.isNotEmpty() && finalScore > REFERENCE_PROFILE.matchThreshold
        }

        val reason = when {
            hasConfirmedFacialHair -> "male_reference_confirmed_facial_hair"
            isMatch && matched.isNotEmpty() -> "male_reference_match:${matched.joinToString("+")}"
            isMatch -> "male_model_match"
            else -> "male_audit_no_match"
        }

        return MaleAuditResult(
            isMatch = isMatch,
            maleScore = finalScore,
            structuralCueScore = totalBoost,
            matchedCueCount = matched.size,
            matchedCues = matched,
            hasFacialHairCue = hasMustacheOrStubble,
            profileName = REFERENCE_PROFILE.name,
            decisionReason = reason
        )
    }
}

/**
 * Resolves blur eligibility strictly using the independent auditors:
 * - `OVERRIDE_LINGERIE_BODY`: ALWAYS true ONLY when [hasValidRealTarget] is true.
 * - `WOMEN_ONLY`: governed by [FemaleAppearanceAuditor] (`facialHairScore <= 0.08f`), NEVER blurs
 *   any confirmed facial hair, `MALE` match, `orientationInversion`, or `neutral_shape_tie`.
 * - `MEN_ONLY`: governed solely by [MaleAppearanceAuditor] (`maleAudit.isMatch`).
 * - `WOMEN_AND_MEN`: true only when either independent auditor matches (never default-blurs `neutral_shape_tie`).
 */
object IndependentGenderFilterResolver {

    fun shouldEmitForFilter(
        personFilter: PersonFilter,
        femaleAudit: FemaleAuditResult,
        maleAudit: MaleAuditResult,
        isOverrideLingerieBody: Boolean,
        hasValidRealTarget: Boolean = true,
        orientationInversionSuspected: Boolean = false
    ): Boolean {
        if (!hasValidRealTarget) return false
        if (isOverrideLingerieBody) return true
        return when (personFilter) {
            PersonFilter.WOMEN_ONLY ->
                !orientationInversionSuspected &&
                    femaleAudit.isMatch &&
                    !femaleAudit.hasDenseFacialHair &&
                    !maleAudit.hasFacialHairCue &&
                    !(maleAudit.isMatch && maleAudit.maleScore >= femaleAudit.femaleScore)
            PersonFilter.MEN_ONLY -> maleAudit.isMatch && !orientationInversionSuspected
            PersonFilter.WOMEN_AND_MEN ->
                !orientationInversionSuspected && (femaleAudit.isMatch || maleAudit.isMatch)
        }
    }

    fun resolveGenderLabel(
        personFilter: PersonFilter,
        femaleAudit: FemaleAuditResult,
        maleAudit: MaleAuditResult,
        orientationInversionSuspected: Boolean = false
    ): DetectedGender = when (personFilter) {
        PersonFilter.WOMEN_ONLY ->
            if (shouldEmitForFilter(PersonFilter.WOMEN_ONLY, femaleAudit, maleAudit, false, true, orientationInversionSuspected)) {
                DetectedGender.FEMALE
            } else if (maleAudit.isMatch || maleAudit.hasFacialHairCue) {
                DetectedGender.MALE
            } else {
                DetectedGender.UNKNOWN
            }
        PersonFilter.MEN_ONLY ->
            if (maleAudit.isMatch && !orientationInversionSuspected) DetectedGender.MALE else DetectedGender.UNKNOWN
        PersonFilter.WOMEN_AND_MEN -> when {
            orientationInversionSuspected -> DetectedGender.UNKNOWN
            maleAudit.hasFacialHairCue || femaleAudit.hasDenseFacialHair -> DetectedGender.MALE
            femaleAudit.isMatch && !maleAudit.isMatch -> DetectedGender.FEMALE
            maleAudit.isMatch && !femaleAudit.isMatch -> DetectedGender.MALE
            femaleAudit.femaleScore > maleAudit.maleScore && femaleAudit.isMatch -> DetectedGender.FEMALE
            maleAudit.maleScore > femaleAudit.femaleScore && maleAudit.isMatch -> DetectedGender.MALE
            else -> DetectedGender.UNKNOWN
        }
    }
}
