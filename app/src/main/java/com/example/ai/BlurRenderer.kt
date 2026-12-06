package com.example.ai

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ComposeShader
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.PorterDuff
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object BlurRenderer {

    fun computeBlurRadiusPx(intensity: Float): Float {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        return 28f + norm * 92f
    }

    fun createStyledBackgroundLayer(
        source: Bitmap,
        style: BlurStyle,
        intensity: Float
    ): Bitmap {
        val safeSource = if (source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, false)
        }
        val layer = when (style) {
            BlurStyle.GAUSSIAN -> createHeavyGaussianBlur(safeSource, intensity)
            BlurStyle.PIXELATE -> createPixelatedBitmap(safeSource, intensity)
            BlurStyle.FROSTED_SOLID -> createFrostedShieldLayer(safeSource.width, safeSource.height, intensity)
        }
        if (safeSource !== source) safeSource.recycle()
        return layer
    }

    private fun hasRenderableTargets(
        detection: DetectionMaskResult,
        trackedNormalizedRegions: List<RectF>
    ): Boolean {
        return detection.faceRegions.isNotEmpty() ||
            detection.faceBounds.isNotEmpty() ||
            trackedNormalizedRegions.isNotEmpty()
    }

    /**
     * يفلتر النتائج بصرامة حسب PersonFilter ثم يرسم التمويه على العناصر المطابقة فقط.
     */
    fun renderFilteredBitmap(
        source: Bitmap,
        detection: DetectionMaskResult,
        personFilter: PersonFilter,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList()
    ): Bitmap {
        val selection = StrictPersonFilterEngine.filterRegions(
            regions = detection.faceRegions,
            personFilter = personFilter
        )
        val filteredDetection = detection.copy(
            faceRegions = selection.acceptedRegions,
            faceBounds = if (detection.faceRegions.isNotEmpty()) {
                selection.acceptedBounds
            } else {
                detection.faceBounds
            },
            detectedFacesCount = selection.acceptedRegions.size,
            rejectedFaceBounds = (detection.rejectedFaceBounds + selection.rejectedBounds).distinct()
        )
        return renderBlurredBitmap(
            source = source,
            detection = filteredDetection,
            style = style,
            target = target,
            intensity = intensity,
            trackedNormalizedRegions = trackedNormalizedRegions
        )
    }

    /**
     * يفلتر النتائج بصرامة حسب PersonFilter ثم يولّد طبقة تمويه شفافة للعناصر المطابقة فقط.
     */
    fun renderFilteredOverlayOnly(
        source: Bitmap,
        detection: DetectionMaskResult,
        personFilter: PersonFilter,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList(),
        precomputedStyledLayer: Bitmap? = null
    ): Bitmap? {
        val selection = StrictPersonFilterEngine.filterRegions(
            regions = detection.faceRegions,
            personFilter = personFilter
        )
        val filteredDetection = detection.copy(
            faceRegions = selection.acceptedRegions,
            faceBounds = if (detection.faceRegions.isNotEmpty()) {
                selection.acceptedBounds
            } else {
                detection.faceBounds
            },
            detectedFacesCount = selection.acceptedRegions.size,
            rejectedFaceBounds = (detection.rejectedFaceBounds + selection.rejectedBounds).distinct()
        )
        return renderSelectiveOverlayOnly(
            source = source,
            detection = filteredDetection,
            style = style,
            target = target,
            intensity = intensity,
            trackedNormalizedRegions = trackedNormalizedRegions,
            precomputedStyledLayer = precomputedStyledLayer
        )
    }

    /**
     * Renders smooth, box-free selective blur ONLY over targeted eye/face/person regions
     * with radial feathering and natural face contours while preserving the rest of the image.
     */
    fun renderBlurredBitmap(
        source: Bitmap,
        detection: DetectionMaskResult,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList()
    ): Bitmap {
        val safeSource = if (source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, false)
        }

        val hasAnyRegion = hasRenderableTargets(detection, trackedNormalizedRegions)
        if (!hasAnyRegion) {
            val cleanCopy = safeSource.copy(Bitmap.Config.ARGB_8888, false)
            if (safeSource !== source) safeSource.recycle()
            return cleanCopy
        }

        val width = safeSource.width
        val height = safeSource.height

        // 1. Build heavy blurred/shielded layer
        val styledLayer = createStyledBackgroundLayer(safeSource, style, intensity)

        // 2. Build combined smooth feathered alpha mask (no rectangles or hard frames)
        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions
        )

        // 3. Deterministic pixel-level alpha blend
        val pixelCount = width * height
        val srcPixels = IntArray(pixelCount)
        val styledPixels = IntArray(pixelCount)
        val maskPixels = IntArray(pixelCount)

        safeSource.getPixels(srcPixels, 0, width, 0, 0, width, height)
        styledLayer.getPixels(styledPixels, 0, width, 0, 0, width, height)
        combinedMask.getPixels(maskPixels, 0, width, 0, 0, width, height)

        for (i in 0 until pixelCount) {
            val maskAlpha = (maskPixels[i] ushr 24) and 0xFF
            if (maskAlpha == 0) continue

            val styledColor = styledPixels[i]
            val styledAlpha = (styledColor ushr 24) and 0xFF
            val effectiveAlpha = (maskAlpha * styledAlpha) / 255
            if (effectiveAlpha <= 0) continue

            if (effectiveAlpha >= 255) {
                srcPixels[i] = styledColor
            } else {
                val srcColor = srcPixels[i]
                val invAlpha = 255 - effectiveAlpha
                val r = (((srcColor ushr 16) and 0xFF) * invAlpha + ((styledColor ushr 16) and 0xFF) * effectiveAlpha) / 255
                val g = (((srcColor ushr 8) and 0xFF) * invAlpha + ((styledColor ushr 8) and 0xFF) * effectiveAlpha) / 255
                val b = ((srcColor and 0xFF) * invAlpha + (styledColor and 0xFF) * effectiveAlpha) / 255
                val a = (srcColor ushr 24) and 0xFF
                srcPixels[i] = (a shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        result.setPixels(srcPixels, 0, width, 0, 0, width, height)

        styledLayer.recycle()
        combinedMask.recycle()
        if (safeSource !== source) safeSource.recycle()

        return result
    }

    /**
     * Renders an ARGB_8888 overlay bitmap whose background is 100% transparent and whose
     * detected eye/face/person regions have soft feathered heavy blur/frosting (never rectangular boxes).
     */
    fun renderSelectiveOverlayOnly(
        source: Bitmap,
        detection: DetectionMaskResult,
        style: BlurStyle,
        target: BlurTarget,
