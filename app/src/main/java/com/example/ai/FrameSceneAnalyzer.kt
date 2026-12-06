package com.example.ai

import android.graphics.Bitmap
import android.graphics.RectF
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.FilteredFaceSelection
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
import kotlin.math.abs

enum class SceneChangeType {
    STATIC,
    MOTION,
    SCENE_CUT
}

/**
 * Ultra-lightweight 8x8 perceptual luminance analyzer (< 0.2ms per frame) used to:
 * 1) Skip redundant ML Kit inference on static frames (battery & CPU savings).
 * 2) Detect rapid clip transitions (TikTok / Reels / Shorts swipes) so previous clip blur
 *    is immediately cleared and a fresh analysis starts on the new clip.
 */
class FrameSceneAnalyzer(
    private val staticThreshold: Float = 3.5f,
    private val sceneCutThreshold: Float = 26.0f
) {
    private var previousSignature: IntArray? = null
    private var previousOutsideSignature: IntArray? = null

    fun reset() {
        previousSignature = null
        previousOutsideSignature = null
    }

    fun analyze(bitmap: Bitmap): SceneChangeType {
        val signature = computeSignature(bitmap)
        val prev = previousSignature
        previousSignature = signature

        if (prev == null) return SceneChangeType.SCENE_CUT

        var totalDiff = 0
        var maxCellDiff = 0
        for (i in 0 until 64) {
            val diff = abs(signature[i] - prev[i])
            totalDiff += diff
            if (diff > maxCellDiff) {
                maxCellDiff = diff
            }
        }
        val meanDiff = totalDiff / 64f

        return when {
            meanDiff >= sceneCutThreshold -> SceneChangeType.SCENE_CUT
            // Even if global mean change is small, a localized subject entering 1-2 blocks must trigger MOTION immediately
            meanDiff < staticThreshold && maxCellDiff < 8 -> SceneChangeType.STATIC
            else -> SceneChangeType.MOTION
        }
    }

    /**
     * Evaluates scene/motion changes strictly outside [maskedNormalizedRegions] so an active
     * Screen Shield overlay can remain visible without triggering false motion/self-occlusion diffs.
     */
    fun analyzeOutsideRegions(
        bitmap: Bitmap,
        maskedNormalizedRegions: List<RectF>
    ): SceneChangeType {
        val signature = computeSignature(bitmap)
        val prev = previousOutsideSignature
        previousOutsideSignature = signature

        if (prev == null) return SceneChangeType.MOTION

        var totalDiff = 0
        var maxCellDiff = 0
        var activeCells = 0
        val cellPad = 0.04f

        for (row in 0 until 8) {
            val cy = (row + 0.5f) / 8f
            for (col in 0 until 8) {
                val cx = (col + 0.5f) / 8f
                val isInsideBlur = maskedNormalizedRegions.any { r ->
                    cx >= (r.left - cellPad) && cx <= (r.right + cellPad) &&
                        cy >= (r.top - cellPad) && cy <= (r.bottom + cellPad)
                }
                if (!isInsideBlur) {
                    val idx = row * 8 + col
                    val diff = abs(signature[idx] - prev[idx])
                    totalDiff += diff
                    if (diff > maxCellDiff) maxCellDiff = diff
                    activeCells++
                }
            }
        }

        if (activeCells == 0) {
            // Fallback to whole frame if masked area fills virtually the entire screen
            for (i in 0 until 64) {
                val diff = abs(signature[i] - prev[i])
                totalDiff += diff
                if (diff > maxCellDiff) maxCellDiff = diff
            }
            activeCells = 64
        }

        val meanDiff = totalDiff.toFloat() / activeCells.toFloat()
        return when {
            meanDiff >= sceneCutThreshold -> SceneChangeType.SCENE_CUT
            meanDiff < staticThreshold && maxCellDiff < 6 -> SceneChangeType.STATIC
            else -> SceneChangeType.MOTION
        }
    }

    /**
     * يدمج فحص تغيّر المشهد مع التثبيت الزمني والفلترة الصارمة حسب اختيار المستخدم.
     * عند تغيّر المقطع (SCENE_CUT) يُفرّغ سجل التثبيت حتى لا يلتصق التمويه من المقطع السابق.
     */
    fun analyzeAndFilterRegions(
        bitmap: Bitmap,
        rawRegions: List<DetectedFaceRegion>,
        personFilter: PersonFilter,
        stabilizer: TemporalGenderStabilizer,
        maskedNormalizedRegions: List<RectF>? = null,
        minFemaleConfidence: Float = 0.62f,
        maxFemaleConfidenceForMale: Float = 0.38f
    ): Pair<SceneChangeType, FilteredFaceSelection> {
        val sceneChange = if (maskedNormalizedRegions != null) {
            analyzeOutsideRegions(bitmap, maskedNormalizedRegions)
        } else {
            analyze(bitmap)
        }

        if (sceneChange == SceneChangeType.SCENE_CUT) {
            stabilizer.clear()
        }

        val stabilizedRegions = rawRegions.mapIndexed { index, region ->
            val stabilized = stabilizer.stabilize(region, index)
            if (stabilized.gender != region.gender && stabilized.gender != com.example.domain.model.DetectedGender.UNKNOWN) {
                when (stabilized.gender) {
                    com.example.domain.model.DetectedGender.FEMALE ->
                        stabilized.copy(femaleConfidence = maxOf(stabilized.femaleConfidence, minFemaleConfidence))
                    com.example.domain.model.DetectedGender.MALE ->
                        stabilized.copy(femaleConfidence = minOf(stabilized.femaleConfidence, maxFemaleConfidenceForMale))
                    com.example.domain.model.DetectedGender.UNKNOWN -> stabilized
                }
            } else {
                stabilized
            }
        }

        val filtered = StrictPersonFilterEngine.filterRegions(
            regions = stabilizedRegions,
            personFilter = personFilter,
            minFemaleConfidence = minFemaleConfidence,
            maxFemaleConfidenceForMale = maxFemaleConfidenceForMale
        )

        return sceneChange to filtered
    }

    private fun computeSignature(bitmap: Bitmap): IntArray {
        val small = Bitmap.createScaledBitmap(bitmap, 8, 8, false)
        val pixels = IntArray(64)
        small.getPixels(pixels, 0, 8, 0, 0, 8, 8)
        if (small !== bitmap) small.recycle()

        val luma = IntArray(64)
        for (i in 0 until 64) {
            val c = pixels[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            luma[i] = (r * 30 + g * 59 + b * 11) / 100
        }
        return luma
    }
}
