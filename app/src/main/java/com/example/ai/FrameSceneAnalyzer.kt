package com.example.ai

import android.graphics.Bitmap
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

    fun reset() {
        previousSignature = null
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
