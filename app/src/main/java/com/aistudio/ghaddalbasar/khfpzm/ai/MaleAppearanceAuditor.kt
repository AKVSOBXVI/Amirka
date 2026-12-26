package com.aistudio.ghaddalbasar.khfpzm.ai

/**
 * Anonymous structural geometry profile for male appearance auditing ONLY:
 * - Wider or straighter jaw and broader chin
 * - Brows closer to eyes with less arch and more prominent brow ridge
 * - Flatter upper cheeks relative to lower face
 * - Larger nose ratio and broader shoulders when available
 * - Confirmed non-shadow beard, mustache, or stubble
 *
 * Female voice cues and female hair cues are COMPLETELY DISABLED and absent here.
 * Strictly isolated from [FemaleAppearanceAuditor].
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
 * Dedicated, completely independent male-appearance auditor.
 * NEVER reads, invokes, or shares logic with [FemaleAppearanceAuditor].
 * Female voice cues are COMPLETELY DISABLED in this auditor.
 */
object MaleAppearanceAuditor {

    val REFERENCE_PROFILE = MaleReferenceProfile()

    private const val MAX_CUE_BOOST = 0.26f
    private const val MAX_HAIR_BOOST = 0.28f
    private const val NON_SHADOW_OVERRIDE_DENSITY = 0.55f

    fun audit(
        cues: FacialStructureCues,
        facialHairScore: Float,
        modelMaleProbability: Float? = null,
        shadowLikely: Boolean = false
    ): MaleAuditResult {
        val rawHair = facialHairScore.coerceIn(0f, 1f)
        // Exclude weak lighting shadows from counting as confirmed beard/mustache.
        val effectiveHair = if (shadowLikely && rawHair < NON_SHADOW_OVERRIDE_DENSITY) 0f else rawHair
        val hasMustacheOrStubble = effectiveHair >= REFERENCE_PROFILE.mustacheOrStubbleMinScore
        val hasConfirmedFacialHair = effectiveHair >= REFERENCE_PROFILE.confirmedFacialHairHardScore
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

        val hairBoost = if (hasMustacheOrStubble) {
            matched.add(if (hasConfirmedFacialHair) "confirmed_beard_or_mustache" else "mustache_or_stubble")
            (effectiveHair * 0.42f).coerceIn(0.08f, MAX_HAIR_BOOST)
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
