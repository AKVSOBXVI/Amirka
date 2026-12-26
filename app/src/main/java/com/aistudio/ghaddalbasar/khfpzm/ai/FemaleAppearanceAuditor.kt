package com.aistudio.ghaddalbasar.khfpzm.ai

/**
 * Anonymous structural geometry profile for female appearance auditing ONLY:
 * - Softer, narrower/tapering oval jawline and delicate chin
 * - Higher, more arched eyebrows with lighter brow ridge prominence
 * - Fuller upper cheeks relative to lower jaw
 * - Compact nose width relative to face width
 * - Optional long hair cue when present
 * - Optional narrower shoulder-to-hip / defined waist proportions
 * - Mandatory strict absence of beard and mustache (`facialHairScore <= 0.08f`)
 * - Optional female-only voice cue integration for both close and far distances
 *
 * Strictly isolated from [MaleAppearanceAuditor].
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
    val longHairMinScore: Float = 0.45f,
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

/**
 * Dedicated, completely independent female-appearance auditor.
 * NEVER reads, invokes, or shares logic with [MaleAppearanceAuditor].
 * - Enforces mandatory strict absence of mustache/beard (`facialHairScore <= 0.08f`).
 * - Incorporates optional long-hair cue and optional female-only voice cue at both
 *   close and far distances without ever leaking into male auditing.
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
        femaleVoiceScore: Float? = null,
        femaleVoiceCue: FemaleVoiceCue? = null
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

        // Female-only voice cue integration (works across both close and far distances; never leaks to male auditor).
        val rawVoice = femaleVoiceScore?.takeIf { it.isFinite() }
            ?: femaleVoiceCue?.takeIf { it.isActive && it.femaleVoiceProbability.isFinite() }?.femaleVoiceProbability
        val validVoice = rawVoice?.coerceIn(0f, 1f)
        val voiceApplied = validVoice != null && validVoice >= REFERENCE_PROFILE.femaleVoiceMinScore
        val voiceBoost = if (voiceApplied) {
            matched.add("female_voice")
            (validVoice * MAX_VOICE_BOOST).coerceIn(0.04f, MAX_VOICE_BOOST)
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
