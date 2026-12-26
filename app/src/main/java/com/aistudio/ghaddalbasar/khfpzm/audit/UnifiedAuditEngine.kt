package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.RectF
import android.util.Log
import com.example.domain.model.PersonFilter

enum class BlurMode {
    EYES,
    FACE,
    BODY
}

enum class TargetGender {
    FEMALE,
    MALE,
    UNKNOWN
}

data class CandidateSignal(
    val trackId: Int,
    val normBounds: RectF,
    val gender: TargetGender = TargetGender.UNKNOWN,
    val confidence: Float = 0.5f,
    val isRevealingOverride: Boolean = false
)

object UnifiedAuditEngine {
    const val LOCK_RETENTION_MS: Long = 3_600_000L
    const val OVERRIDE_INTENSITY: Float = 1.0f

    fun logAudit(tag: String, message: String) {
        runCatching { Log.d(tag, message) }
    }

    fun shouldBlurForFilter(
        gender: TargetGender,
        filter: PersonFilter,
        isRevealingOverride: Boolean = false
    ): Boolean {
        if (isRevealingOverride) return true
        return when (filter) {
            PersonFilter.WOMEN_ONLY -> gender == TargetGender.FEMALE
            PersonFilter.MEN_ONLY -> gender == TargetGender.MALE
            PersonFilter.WOMEN_AND_MEN -> gender != TargetGender.UNKNOWN
        }
    }
}
