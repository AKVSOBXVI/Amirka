package com.aistudio.ghaddalbasar.khfpzm.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.example.ai.SubjectSpeciesFilter

data class SensitiveContentAssessment(
    val isSensitive: Boolean,
    val overrideBlurMode: BlurMode?,
    val requiredBlurIntensity: Float,
    val sensitiveNormBounds: RectF?,
    val triggeredReasons: List<String> = emptyList()
)

class LiteRtOptionalNsfwClassifier(
    private val context: Context? = null
) {
    fun close() {}
}

class SensitiveContentDetector(
    private val context: Context? = null,
    private val speciesFilter: SubjectSpeciesFilter? = null,
    private val ownsSpeciesFilter: Boolean = false,
    private val nsfwClassifier: LiteRtOptionalNsfwClassifier? = null,
    private val ownsNsfwClassifier: Boolean = false
) {
    fun evaluateBodyCrop(
        frameBitmap: Bitmap?,
        faceNormBounds: RectF,
        bodyNormBounds: RectF,
        explicitFlagFromPrimary: Boolean
    ): SensitiveContentAssessment {
        val valid = hasValidTorsoGeometry(faceNormBounds, bodyNormBounds)
        return fuseSignals(
            labelTriggered = explicitFlagFromPrimary,
            nsfwModelScore = null,
            skinSupportRatio = 0f,
            skinTextureStdDev = 0f,
            hasValidBodyGeometry = valid,
            bodyNormBounds = bodyNormBounds
        )
    }

    fun close() {
        if (ownsSpeciesFilter) runCatching { speciesFilter?.close() }
        if (ownsNsfwClassifier) runCatching { nsfwClassifier?.close() }
    }

    companion object {
        fun hasValidTorsoGeometry(faceNormBounds: RectF, bodyNormBounds: RectF): Boolean {
            if (!SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(faceNormBounds)) return false
            if (!SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(bodyNormBounds)) return false
            return true
        }

        fun fuseSignals(
            labelTriggered: Boolean,
            nsfwModelScore: Float?,
            skinSupportRatio: Float,
            skinTextureStdDev: Float,
            hasValidBodyGeometry: Boolean,
            bodyNormBounds: RectF
        ): SensitiveContentAssessment {
            val nsfwHit = nsfwModelScore != null && nsfwModelScore.isFinite() && nsfwModelScore >= 0.72f
            val sensitive = (labelTriggered || nsfwHit) && hasValidBodyGeometry
            val clamped = if (hasValidBodyGeometry) {
                val l = bodyNormBounds.left.coerceIn(0f, 1f)
                val t = bodyNormBounds.top.coerceIn(0f, 1f)
                val r = bodyNormBounds.right.coerceIn(l, 1f)
                val b = bodyNormBounds.bottom.coerceIn(t, 1f)
                RectF(l, t, r, b)
            } else {
                null
            }
            val reasons = buildList {
                if (labelTriggered) add("label_revealing_override")
                if (nsfwHit) add("nsfw_model_override")
            }
            return SensitiveContentAssessment(
                isSensitive = sensitive,
                overrideBlurMode = if (sensitive) BlurMode.BODY else null,
                requiredBlurIntensity = if (sensitive) 1.0f else 0f,
                sensitiveNormBounds = clamped,
                triggeredReasons = reasons
            )
        }
    }
}
