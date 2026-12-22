package com.aistudio.ghaddalbasar.khfpzm

import android.graphics.RectF

enum class FeatureSex {
    FEMALE,
    MALE,
    UNCERTAIN
}

data class FeatureAuditReport(
    val sex: FeatureSex,
    val confidence: Float,
    val isFemaleLingerieOverride: Boolean,
    val forceBlur: Boolean,
    val effectiveMode: BlurMode,
    val reason: String
)

data class FastAuditDecision(
    val trackId: String,
    val report: FeatureAuditReport,
    val blurBox: RectF?,
    val isInstantPreBlur: Boolean
)

/**
 * مدقق سريع للملامح والملابس الداخلية:
 * - يفرّق بين ملامح المرأة والرجل بصرياً (اللحية/الشارب/خط الفك مقابل الملامح الأنثوية).
 * - يفرض التمويه الكامل على المرأة بملابس داخلية حتى لو كان الوضع المختار MEN.
 * - يطلق قناعاً استباقياً فورياً عند الحالات غير المحسومة لمنع وميض العين.
 */
object FastGenderLingerieAuditor {

    private const val STRONG_MALE_THRESHOLD = 0.72f
    private const val STRONG_FEMALE_THRESHOLD = 0.65f

    fun auditTarget(
        target: DetectedTarget,
        selectedCategory: TargetCategory,
        selectedMode: BlurMode,
        hasExistingLock: Boolean
    ): FeatureAuditReport {
        val femaleSignals = computeFemaleSignalScore(target)
        val maleSignals = computeMaleSignalScore(target)

        // قاعدة إلزامية: إذا ظهرت امرأة بملابس داخلية يُموّه عليها حتى لو كان الوضع المختار "رجال"
        val isFemaleLingerie = isFemaleInLingerie(target, femaleSignals, maleSignals)
        if (isFemaleLingerie) {
            return FeatureAuditReport(
                sex = FeatureSex.FEMALE,
                confidence = maxOf(femaleSignals, 0.95f),
                isFemaleLingerieOverride = true,
                forceBlur = true,
                effectiveMode = BlurMode.BODY,
                reason = "FEMALE_LINGERIE_OVERRIDE"
            )
        }

        val detectedSex = when {
            target.hasBeardOrMustache && maleSignals >= 0.60f -> FeatureSex.MALE
            maleSignals - femaleSignals >= 0.18f && maleSignals >= STRONG_MALE_THRESHOLD -> FeatureSex.MALE
            femaleSignals - maleSignals >= 0.14f && femaleSignals >= STRONG_FEMALE_THRESHOLD -> FeatureSex.FEMALE
            else -> FeatureSex.UNCERTAIN
        }

        // في حالة عدم الحسم الفوري، نُفعّل تمويهاً استباقياً إذا لم يكن هناك قفل سابق أو كان الوضع نساء
        if (detectedSex == FeatureSex.UNCERTAIN) {
            val shouldPreBlur = selectedCategory == TargetCategory.WOMEN || !hasExistingLock
            return FeatureAuditReport(
                sex = FeatureSex.UNCERTAIN,
                confidence = maxOf(femaleSignals, maleSignals),
                isFemaleLingerieOverride = false,
                forceBlur = shouldPreBlur,
                effectiveMode = if (target.faceBox == null && target.bodyBox != null) BlurMode.BODY else selectedMode,
                reason = "INSTANT_PRE_BLUR_UNCERTAIN"
            )
        }

        val matchesSelection = when (selectedCategory) {
            TargetCategory.WOMEN -> detectedSex == FeatureSex.FEMALE
            TargetCategory.MEN -> detectedSex == FeatureSex.MALE
        }

        val effectiveMode = when {
            target.isRevealingClothing && detectedSex == FeatureSex.FEMALE -> BlurMode.BODY
            selectedMode == BlurMode.FACE && target.faceBox == null && target.bodyBox != null -> BlurMode.BODY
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
        targets: List<DetectedTarget>,
        selectedCategory: TargetCategory,
        selectedMode: BlurMode,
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
                    BlurMode.BODY -> target.bodyBox ?: target.faceBox
                    BlurMode.FACE, BlurMode.EYES -> target.faceBox ?: target.bodyBox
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

    private fun computeFemaleSignalScore(target: DetectedTarget): Float {
        var score = target.femaleVisualScore.coerceIn(0f, 1f)
        if (target.hasBeardOrMustache) {
            score *= 0.15f
        }
        if (target.isRevealingClothing && !target.hasBeardOrMustache) {
            score = maxOf(score, 0.72f)
        }
        return score.coerceIn(0f, 1f)
    }

    private fun computeMaleSignalScore(target: DetectedTarget): Float {
        var score = target.maleVisualScore.coerceIn(0f, 1f)
        if (target.hasBeardOrMustache) {
            score = maxOf(score, 0.92f)
        }
        // الصوت الذكوري إشارة ثانوية فقط ولا يرفع درجة الذكورة فوق ملامح أنثوية واضحة
        if (target.secondaryMaleAudio && target.femaleVisualScore < 0.55f) {
            score = maxOf(score, score + 0.08f)
        }
        return score.coerceIn(0f, 1f)
    }

    private fun isFemaleInLingerie(
        target: DetectedTarget,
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
