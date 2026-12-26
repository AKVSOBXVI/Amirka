package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurMask
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter

data class ProcessedFrameResult(
    val masks: List<FocusedBlurMask>,
    val blurNormRects: List<RectF>,
    val detectedCount: Int,
    val blurredCount: Int,
    val hasOverride: Boolean
)

/**
 * Coordinates local ML Kit face detection, LiteRT gender classification,
 * independent Female/Male appearance auditors, and FocusedGenderBlurEngine.
 */
class PersonDetectorEngine(context: Context) {
    private val appContext = context.applicationContext
    private val speciesFilter = SubjectSpeciesFilter()
    val focusedGenderBlurEngine = FocusedGenderBlurEngine(
        context = appContext,
        genderClassifier = LiteRtGenderClassifier(appContext),
        subjectSpeciesFilter = speciesFilter
    )

    suspend fun detectMasks(
        bitmap: Bitmap,
        personFilter: PersonFilter,
        blurTarget: BlurTarget = BlurTarget.FULL_FACE,
        isStaticFrame: Boolean = false,
        nowMs: Long = SystemClock.elapsedRealtime()
    ): ProcessedFrameResult {
        val focusedTarget = when (blurTarget) {
            BlurTarget.EYES_ONLY -> com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurTarget.FACIAL_FEATURES
            BlurTarget.FULL_FACE -> com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurTarget.FULL_FACE
            BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurTarget.FULL_BODY
        }
        val masks = focusedGenderBlurEngine.detectAndFilter(
            bitmap = bitmap,
            personFilter = personFilter,
            blurTarget = focusedTarget,
            nowMs = nowMs,
            isStaticFrame = isStaticFrame
        )
        return ProcessedFrameResult(
            masks = masks,
            blurNormRects = masks.map { it.targetNormBounds },
            detectedCount = masks.size,
            blurredCount = masks.size,
            hasOverride = masks.any { it.isOverrideLingerieBody }
        )
    }

    fun resetTrackingState() {
        focusedGenderBlurEngine.reset()
    }

    fun close() {
        runCatching { focusedGenderBlurEngine.close() }
        runCatching { speciesFilter.close() }
    }
}
