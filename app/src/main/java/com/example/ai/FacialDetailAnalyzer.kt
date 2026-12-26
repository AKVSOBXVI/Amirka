package com.example.ai

import android.graphics.Color
import kotlin.math.abs
import kotlin.math.max

data class FacialDetailReport(
    val lowerFaceMaleCueScore: Float,
    val lightingSkewed: Boolean,
    val shadowLikely: Boolean
)

/**
 * Samples lower-face (mustache/chin/jaw) darkness & texture relative to cheek luminance
 * to detect facial hair while distinguishing weak uneven lighting shadows.
 */
object FacialDetailAnalyzer {
    fun analyze128x128Pixels(pixels: IntArray): FacialDetailReport {
        if (pixels.size < 128 * 128) {
            return FacialDetailReport(0f, lightingSkewed = false, shadowLikely = false)
        }

        var leftCheekSum = 0.0
        var leftCheekCount = 0
        var rightCheekSum = 0.0
        var rightCheekCount = 0
        var lowerSum = 0.0
        var lowerDarkCount = 0
        var lowerTextureSum = 0.0
        var lowerCount = 0

        for (y in 46 until 72) {
            val rowOffset = y * 128
            for (x in 22 until 50) {
                leftCheekSum += luma(pixels[rowOffset + x])
                leftCheekCount++
            }
            for (x in 78 until 106) {
                rightCheekSum += luma(pixels[rowOffset + x])
                rightCheekCount++
            }
        }
        val leftCheekAvg = if (leftCheekCount > 0) leftCheekSum / leftCheekCount else 128.0
        val rightCheekAvg = if (rightCheekCount > 0) rightCheekSum / rightCheekCount else 128.0
        val cheekAvg = ((leftCheekAvg + rightCheekAvg) * 0.5).coerceAtLeast(18.0)
        val lightingDiff = abs(leftCheekAvg - rightCheekAvg)
        val lightingSkewed = lightingDiff > 34.0

        for (y in 76 until 118) {
            val rowOffset = y * 128
            for (x in 34 until 94) {
                val cur = luma(pixels[rowOffset + x])
                val prev = luma(pixels[rowOffset + x - 1])
                lowerSum += cur
                lowerTextureSum += abs(cur - prev)
                if (cur < cheekAvg * 0.68) lowerDarkCount++
                lowerCount++
            }
        }

        val lowerAvg = if (lowerCount > 0) lowerSum / lowerCount else cheekAvg
        val darkRatio = if (lowerCount > 0) lowerDarkCount.toDouble() / lowerCount else 0.0
        val avgTexture = if (lowerCount > 0) lowerTextureSum / lowerCount else 0.0

        val contrastDrop = ((cheekAvg - lowerAvg) / cheekAvg).coerceIn(0.0, 1.0)
        val rawHairScore = (darkRatio * 0.55 + contrastDrop * 0.35 + (avgTexture / 28.0).coerceAtMost(1.0) * 0.15)
            .toFloat()
            .coerceIn(0f, 1f)

        val shadowLikely = (lightingSkewed || (contrastDrop > 0.18 && avgTexture < 7.5)) && rawHairScore < 0.55f
        val effectiveHair = if (shadowLikely && rawHairScore < 0.25f) 0f else rawHairScore

        return FacialDetailReport(
            lowerFaceMaleCueScore = effectiveHair,
            lightingSkewed = lightingSkewed,
            shadowLikely = shadowLikely
        )
    }

    private fun luma(pixel: Int): Double {
        val r = Color.red(pixel)
        val g = Color.green(pixel)
        val b = Color.blue(pixel)
        return max(0.0, 0.299 * r + 0.587 * g + 0.114 * b)
    }
}
