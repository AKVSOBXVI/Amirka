package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.RectF

enum class AuditorBlurMode {
    FACE,
    BODY,
    EYES
}

enum class AuditorCategory {
    WOMEN,
    MEN
}

enum class FeatureSex {
    FEMALE,
    MALE,
    UNCERTAIN
}

data class AuditorTarget(
    val trackId: String,
    val faceBox: RectF?,
    val bodyBox: RectF?,
    val hasBeardOrMustache: Boolean,
    val maleVisualScore: Float,
    val femaleVisualScore: Float,
    val secondaryMaleAudio: Boolean,
    val isRevealingClothing: Boolean
)

data class FeatureAuditReport(
    val sex: FeatureSex,
    val confidence: Float,
    val isFemaleLingerieOverride: Boolean,
    val forceBlur: Boolean,
    val effectiveMode: AuditorBlurMode,
    val reason: String
)

data class FastAuditDecision(
    val trackId: String,
    val report: FeatureAuditReport,
    val blurBox: RectF?,
    val isInstantPreBlur: Boolean
)

object FastGenderLingerieAuditor {

    private const val STRONG_MALE_THRESHOLD = 0.72f
    private const val STRONG_FEMALE_THRESHOLD = 0.65f

    fun auditTarget(
        target: AuditorTarget,
        selectedCategory: AuditorCategory,
        selectedMode: AuditorBlurMode,
        hasExistingLock: Boolean
    ): FeatureAuditReport {
        val femaleSignals = computeFemaleSignalScore(target)
        val maleSignals = computeMaleSignalScore(target)

        if (isFemaleInLingerie(target, femaleSignals, maleSignals)) {
            return FeatureAuditReport(
                sex = FeatureSex.FEMALE,
                confidence = maxOf(femaleSignals, 0.95f),
                isFemaleLingerieOverride = true,
                forceBlur = true,
                effectiveMode = AuditorBlurMode.BODY,
                reason = "FEMALE_LINGERIE_OVERRIDE"
            )
        }

        val detectedSex = when {
            target.hasBeardOrMustache && maleSignals >= 0.60f -> FeatureSex.MALE
            maleSignals - femaleSignals >= 0.18f && maleSignals >= STRONG_MALE_THRESHOLD -> FeatureSex.MALE
            femaleSignals - maleSignals >= 0.14f && femaleSignals >= STRONG_FEMALE_THRESHOLD -> FeatureSex.FEMALE
            else -> FeatureSex.UNCERTAIN
        }

        if (detectedSex == FeatureSex.UNCERTAIN) {
            val shouldPreBlur = selectedCategory == AuditorCategory.WOMEN || !hasExistingLock
            return FeatureAuditReport(
                sex = FeatureSex.UNCERTAIN,
                confidence = maxOf(femaleSignals, maleSignals),
                isFemaleLingerieOverride = false,
                forceBlur = shouldPreBlur,
                effectiveMode = if (target.faceBox == null && target.bodyBox != null) {
                    AuditorBlurMode.BODY
                } else {
                    selectedMode
                },
                reason = "INSTANT_PRE_BLUR_UNCERTAIN"
            )
        }

        val matchesSelection = when (selectedCategory) {
            AuditorCategory.WOMEN -> detectedSex == FeatureSex.FEMALE
            AuditorCategory.MEN -> detectedSex == FeatureSex.MALE
        }

        val effectiveMode = when {
            target.isRevealingClothing && detectedSex == FeatureSex.FEMALE -> AuditorBlurMode.BODY
            selectedMode == AuditorBlurMode.FACE && target.faceBox == null && target.bodyBox != null -> {
                AuditorBlurMode.BODY
            }
            else -> selectedMode
        }

        return FeatureAuditReport(
            sex = detectedSex,
            confidence = if (detectedSex == FeatureSex.FEMALE) femaleSignals else maleSignals,
            isFemaleLingerieOverride = false,
            forceBlur = matchesSelection,
            effectiveMode = effectiveMode,
            reason = if (matchesSelection) "CATEGORY_MATCH" else "CATEGORY_EXCLUDED"
        )
    }

    fun evaluateBatch(
        targets: List<AuditorTarget>,
        selectedCategory: AuditorCategory,
        selectedMode: AuditorBlurMode,
        lockedTrackIds: Set<String>
    ): List<FastAuditDecision> {
        return targets.map { target ->
            val report = auditTarget(
                target = target,
                selectedCategory = selectedCategory,
                selectedMode = selectedMode,
                hasExistingLock = target.trackId in lockedTrackIds
            )
            val box = if (report.forceBlur) {
                when (report.effectiveMode) {
                    AuditorBlurMode.BODY -> target.bodyBox ?: target.faceBox
                    AuditorBlurMode.FACE, AuditorBlurMode.EYES -> target.faceBox ?: target.bodyBox
                }
            } else {
                null
            }
            FastAuditDecision(
                trackId = target.trackId,
                report = report,
                blurBox = box,
                isInstantPreBlur = report.isFemaleLingerieOverride || report.reason == "INSTANT_PRE_BLUR_UNCERTAIN"
            )
        }
    }

    private fun computeFemaleSignalScore(target: AuditorTarget): Float {
        var score = target.femaleVisualScore.coerceIn(0f, 1f)
        if (target.hasBeardOrMustache) {
            score *= 0.15f
        }
        if (target.isRevealingClothing && !target.hasBeardOrMustache) {
            score = maxOf(score, 0.72f)
        }
        return score.coerceIn(0f, 1f)
    }

    private fun computeMaleSignalScore(target: AuditorTarget): Float {
        var score = target.maleVisualScore.coerceIn(0f, 1f)
        if (target.hasBeardOrMustache) {
            score = maxOf(score, 0.92f)
        }
        if (target.secondaryMaleAudio && target.femaleVisualScore < 0.55f) {
            score = maxOf(score, score + 0.08f)
        }
        return score.coerceIn(0f, 1f)
    }

    private fun isFemaleInLingerie(
        target: AuditorTarget,
        femaleScore: Float,
        maleScore: Float
    ): Boolean {
        if (target.hasBeardOrMustache) return false
        if (!target.isRevealingClothing) return false
        val hasBodyCoverage = target.bodyBox != null
        val notClearlyMale = maleScore < 0.50f && (femaleScore >= 0.45f || target.faceBox == null)
        return hasBodyCoverage && notClearlyMale
    }
}
