package com.example.ai

import android.graphics.Bitmap
import android.graphics.RectF
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.FilteredFaceSelection
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
import com.example.domain.model.toNormRect
import com.example.shared.SharedContextualSignature
import com.example.shared.SharedSceneChange
import com.example.shared.SharedSceneChangeDetector

enum class SceneChangeType {
    STATIC,
    MOTION,
    SCENE_CUT
}

data class SceneDiffAnalysis(
    val changeType: SceneChangeType,
    val meanLumaDiff: Float,
    val meanChromaDiff: Float,
    val backgroundScrollDelta: Float,
    val newEntryDetected: Boolean,
    val regionVisualChanges: List<Boolean> = emptyList()
)

/**
 * Ultra-lightweight perceptual luminance & chrominance contextual scene analyzer (< 0.25ms per frame):
 * 1) Compares each frame with its predecessor to identify what actually changed (new entry,
 *    target disappearance, background scroll, or scene cut) instead of treating frames in isolation.
 * 2) Skips redundant inference only when neither background nor target regions show meaningful delta.
 * 3) Clears stale overlays immediately when targets leave or scenes switch.
 */
class FrameSceneAnalyzer(
    staticThreshold: Float = 3.5f,
    sceneCutThreshold: Float = 26.0f
) {
    private val sharedDetector = SharedSceneChangeDetector(
        staticThreshold = staticThreshold,
        sceneCutThreshold = sceneCutThreshold
    )

    fun reset() {
        sharedDetector.reset()
    }

    fun analyze(bitmap: Bitmap): SceneChangeType {
        val signature = computeSignature(bitmap)
        return sharedDetector.analyzeLuma8x8(signature).toSceneChangeType()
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
        val normMasks = maskedNormalizedRegions.map { it.toNormRect() }
        return sharedDetector.analyzeLuma8x8OutsideRegions(signature, normMasks).toSceneChangeType()
    }

    /**
     * Performs full 12x12 contextual luminance+chroma comparison against the previous frame,
     * evaluating background scroll, localized new subject entries, and per-region visual changes.
     */
    fun analyzeContextualDiff(
        bitmap: Bitmap,
        trackedNormalizedRegions: List<RectF>,
        maskedOverlayRegions: List<RectF> = emptyList()
    ): SceneDiffAnalysis {
        val sig = computeContextualSignature(bitmap)
        val res = sharedDetector.analyzeContextualDiff(
            current = sig,
            trackedRegions = trackedNormalizedRegions.map { it.toNormRect() },
            maskedOverlayRegions = maskedOverlayRegions.map { it.toNormRect() }
        )
        return SceneDiffAnalysis(
            changeType = res.changeType.toSceneChangeType(),
            meanLumaDiff = res.meanLumaDiff,
            meanChromaDiff = res.meanChromaDiff,
            backgroundScrollDelta = res.backgroundScrollDelta,
            newEntryDetected = res.newEntryDetected,
            regionVisualChanges = res.regionVisualChanges
        )
    }

    private fun SharedSceneChange.toSceneChangeType(): SceneChangeType = when (this) {
        SharedSceneChange.STATIC -> SceneChangeType.STATIC
        SharedSceneChange.MOTION -> SceneChangeType.MOTION
        SharedSceneChange.SCENE_CUT -> SceneChangeType.SCENE_CUT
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

    private val threadLocalLuma = ThreadLocal.withInitial { IntArray(64) }

    private fun computeSignature(bitmap: Bitmap): IntArray {
        val w = bitmap.width
        val h = bitmap.height
        val luma = threadLocalLuma.get() ?: IntArray(64)
        if (w <= 0 || h <= 0) {
            luma.fill(0)
            return luma
        }

        var idx = 0
        for (row in 0 until 8) {
            val y = ((h * (row * 2 + 1)) / 16).coerceIn(0, h - 1)
            for (col in 0 until 8) {
                val x = ((w * (col * 2 + 1)) / 16).coerceIn(0, w - 1)
                val c = bitmap.getPixel(x, y)
                val r = (c ushr 16) and 0xFF
                val g = (c ushr 8) and 0xFF
                val b = c and 0xFF
                luma[idx++] = (r * 30 + g * 59 + b * 11) / 100
            }
        }
        return luma
    }

    private fun computeContextualSignature(bitmap: Bitmap): SharedContextualSignature {
        val g = 12
        val total = g * g
        val luma = IntArray(total)
        val chromaRG = IntArray(total)
        val chromaBY = IntArray(total)
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) {
            return SharedContextualSignature(g, luma, chromaRG, chromaBY)
        }
        var idx = 0
        for (row in 0 until g) {
            val y = ((h * (row * 2 + 1)) / (g * 2)).coerceIn(0, h - 1)
            for (col in 0 until g) {
                val x = ((w * (col * 2 + 1)) / (g * 2)).coerceIn(0, w - 1)
                val c = bitmap.getPixel(x, y)
                val r = (c ushr 16) and 0xFF
                val gr = (c ushr 8) and 0xFF
                val b = c and 0xFF
                luma[idx] = (r * 30 + gr * 59 + b * 11) / 100
                chromaRG[idx] = r - gr
                chromaBY[idx] = b - ((r + gr) shr 1)
                idx++
            }
        }
        return SharedContextualSignature(g, luma, chromaRG, chromaBY)
    }
}
