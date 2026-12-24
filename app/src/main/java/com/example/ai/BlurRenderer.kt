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
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Rect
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
import kotlin.math.sqrt

import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter

enum class FaceMaskShape {
    /**
     * وضع قص/اختيار صورة أو رفع فيديو: تمويه ملامح الوجه فقط بنعومة مع ترك الشعر والأذنين واضحين.
     */
    FACIAL_FEATURES_TIGHT,

    /**
     * وضع التقاط صورة أو فيديو بالكاميرا: تمويه محيطي ضبابي ناعم يغطي الوجه وتدرجاته.
     */
    PERIPHERAL_FACE_SOFT,

    /**
     * المسار الطبيعي القياسي لمنحنيات الوجه.
     */
    STANDARD_CONTOUR,

    /**
     * وضع تشغيل الدرع والتمرير: تغطية على شكل مربع على الشخص المحدد.
     */
    SQUARE_BOX
}

object BlurRenderer {

    private data class EyeBarSpec(
        val cx: Float,
        val cy: Float,
        val coreHalfW: Float,
        val outerHalfW: Float,
        val halfH: Float,
        val angleDeg: Float
    )

    private class FeatheredDrawScratch {
        val clipPath = Path()
        val outerPath = Path()
        val innerPath = Path()
        val deepPath = Path()
        val roundRect = RectF()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val srcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC)
        }
        val dstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        }
        val srcAtopPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_ATOP)
        }
        val eyeHorizStops = FloatArray(12)
        val eyeHorizColors = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(16, 255, 255, 255),
            Color.argb(58, 255, 255, 255),
            Color.argb(126, 255, 255, 255),
            Color.argb(196, 255, 255, 255),
            Color.WHITE,
            Color.WHITE,
            Color.argb(196, 255, 255, 255),
            Color.argb(126, 255, 255, 255),
            Color.argb(58, 255, 255, 255),
            Color.argb(16, 255, 255, 255),
            Color.TRANSPARENT
        )
        val eyeVertColors = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(62, 255, 255, 255),
            Color.argb(182, 255, 255, 255),
            Color.WHITE,
            Color.WHITE,
            Color.argb(182, 255, 255, 255),
            Color.argb(62, 255, 255, 255),
            Color.TRANSPARENT
        )
        val eyeVertStops = floatArrayOf(0f, 0.08f, 0.16f, 0.27f, 0.73f, 0.84f, 0.92f, 1f)
        val eyeGlowHorizStops = FloatArray(7)
        val eyeGlowHorizColors = IntArray(7)
        val eyeGlowVertMaskColors = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(90, 255, 255, 255),
            Color.WHITE,
            Color.WHITE,
            Color.argb(90, 255, 255, 255),
            Color.TRANSPARENT
        )
        val eyeGlowVertMaskStops = floatArrayOf(0f, 0.16f, 0.34f, 0.66f, 0.84f, 1f)
        val edgeColorsInward = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(118, 255, 255, 255),
            Color.argb(228, 255, 255, 255),
            Color.WHITE
        )
        val edgeStopsInward = FloatArray(4)
        val edgeColorsOutward = intArrayOf(
            Color.WHITE,
            Color.argb(228, 255, 255, 255),
            Color.argb(118, 255, 255, 255),
            Color.TRANSPARENT
        )
        val edgeStopsOutward = FloatArray(4)
        val cornerColors = intArrayOf(
            Color.WHITE,
            Color.WHITE,
            Color.argb(228, 255, 255, 255),
            Color.argb(118, 255, 255, 255),
            Color.TRANSPARENT
        )
        val cornerStops = FloatArray(5)
    }

    private class RenderBufferPool {
        val featherScratch = FeatheredDrawScratch()
        var srcPixels = IntArray(0)
        var styledPixels = IntArray(0)
        var maskPixels = IntArray(0)
        var eyePixels = IntArray(0)
        var eyeBlurredPixels = IntArray(0)
        var grayPixels = IntArray(0)

        var stackPix = IntArray(0)
        var stackR = IntArray(0)
        var stackG = IntArray(0)
        var stackB = IntArray(0)
        var stackVmin = IntArray(0)
        var stackDv = IntArray(0)
        var lastStackDivSum = -1
        var stackMatrix = Array(41) { IntArray(3) }

        var maskScratchBitmap: Bitmap? = null
        var maskScratchCanvas: Canvas? = null
        var stage1WorkBitmap: Bitmap? = null
        var stage1WorkCanvas: Canvas? = null
        var smallWorkBitmap: Bitmap? = null
        var smallWorkCanvas: Canvas? = null
        var eyeWorkBitmap: Bitmap? = null
        var eyeWorkCanvas: Canvas? = null

        val workScalePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC)
        }
        val workSrcRect = Rect()
        val workDstRect = Rect()
        val maskBlobRects = ArrayList<RectF>(6)

        private fun ensureInt(arr: IntArray, size: Int): IntArray =
            if (arr.size >= size) arr else IntArray(size)

        fun acquireSrcPixels(size: Int): IntArray {
            srcPixels = ensureInt(srcPixels, size)
            return srcPixels
        }

        fun acquireStyledPixels(size: Int): IntArray {
            styledPixels = ensureInt(styledPixels, size)
            return styledPixels
        }

        fun acquireMaskPixels(size: Int): IntArray {
            maskPixels = ensureInt(maskPixels, size)
            return maskPixels
        }

        fun acquireEyePixels(size: Int): IntArray {
            eyePixels = ensureInt(eyePixels, size)
            return eyePixels
        }

        fun acquireEyeBlurredPixels(size: Int): IntArray {
            eyeBlurredPixels = ensureInt(eyeBlurredPixels, size)
            return eyeBlurredPixels
        }

        fun acquireGrayPixels(size: Int): IntArray {
            grayPixels = ensureInt(grayPixels, size)
            return grayPixels
        }

        fun acquireStackPix(size: Int): IntArray {
            stackPix = ensureInt(stackPix, size)
            return stackPix
        }

        fun acquireStackR(size: Int): IntArray {
            stackR = ensureInt(stackR, size)
            return stackR
        }

        fun acquireStackG(size: Int): IntArray {
            stackG = ensureInt(stackG, size)
            return stackG
        }

        fun acquireStackB(size: Int): IntArray {
            stackB = ensureInt(stackB, size)
            return stackB
        }

        fun acquireStackVmin(size: Int): IntArray {
            stackVmin = ensureInt(stackVmin, size)
            return stackVmin
        }

        fun acquireStackDv(divsum: Int): IntArray {
            val needed = 256 * divsum
            val resized = stackDv.size < needed
            if (resized) {
                stackDv = IntArray(needed)
            }
            if (resized || lastStackDivSum != divsum) {
                var i = 0
                while (i < needed) {
                    stackDv[i] = i / divsum
                    i++
                }
                lastStackDivSum = divsum
            }
            return stackDv
        }

        fun acquireStackMatrix(div: Int): Array<IntArray> {
            if (stackMatrix.size < div) {
                stackMatrix = Array(div) { IntArray(3) }
            }
            return stackMatrix
        }

        fun obtainMaskBitmapAndCanvas(width: Int, height: Int): Pair<Bitmap, Canvas> {
            var bmp = maskScratchBitmap
            var canvas = maskScratchCanvas
            if (bmp == null || bmp.isRecycled || bmp.width != width || bmp.height != height) {
                if (bmp != null && !bmp.isRecycled) bmp.recycle()
                bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                canvas = Canvas(bmp)
                maskScratchBitmap = bmp
                maskScratchCanvas = canvas
            } else {
                bmp.eraseColor(Color.TRANSPARENT)
                if (canvas == null) {
                    canvas = Canvas(bmp)
                    maskScratchCanvas = canvas
                }
            }
            return bmp to canvas
        }

        fun obtainStage1Scaled(source: Bitmap, width: Int, height: Int): Bitmap {
            var bmp = stage1WorkBitmap
            var canvas = stage1WorkCanvas
            if (bmp == null || bmp.isRecycled || bmp.width != width || bmp.height != height) {
                if (bmp != null && !bmp.isRecycled) bmp.recycle()
                bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                canvas = Canvas(bmp)
                stage1WorkBitmap = bmp
                stage1WorkCanvas = canvas
            } else if (canvas == null) {
                canvas = Canvas(bmp)
                stage1WorkCanvas = canvas
            }
            workSrcRect.set(0, 0, source.width, source.height)
            workDstRect.set(0, 0, width, height)
            canvas.drawBitmap(source, workSrcRect, workDstRect, workScalePaint)
            return bmp
        }

        fun obtainSmallScaled(source: Bitmap, width: Int, height: Int): Bitmap {
            var bmp = smallWorkBitmap
            var canvas = smallWorkCanvas
            if (bmp == null || bmp.isRecycled || bmp.width != width || bmp.height != height) {
                if (bmp != null && !bmp.isRecycled) bmp.recycle()
                bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                canvas = Canvas(bmp)
                smallWorkBitmap = bmp
                smallWorkCanvas = canvas
            } else if (canvas == null) {
                canvas = Canvas(bmp)
                smallWorkCanvas = canvas
            }
            workSrcRect.set(0, 0, source.width, source.height)
            workDstRect.set(0, 0, width, height)
            canvas.drawBitmap(source, workSrcRect, workDstRect, workScalePaint)
            return bmp
        }

        fun obtainEyeWorkScaled(source: Bitmap, width: Int, height: Int): Bitmap {
            var bmp = eyeWorkBitmap
            var canvas = eyeWorkCanvas
            if (bmp == null || bmp.isRecycled || bmp.width != width || bmp.height != height) {
                if (bmp != null && !bmp.isRecycled) bmp.recycle()
                bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                canvas = Canvas(bmp)
                eyeWorkBitmap = bmp
                eyeWorkCanvas = canvas
            } else if (canvas == null) {
                canvas = Canvas(bmp)
                eyeWorkCanvas = canvas
            }
            workSrcRect.set(0, 0, source.width, source.height)
            workDstRect.set(0, 0, width, height)
            canvas.drawBitmap(source, workSrcRect, workDstRect, workScalePaint)
            return bmp
        }
    }

    private val bufferPoolThreadLocal = ThreadLocal.withInitial { RenderBufferPool() }

    private fun acquirePool(): RenderBufferPool = bufferPoolThreadLocal.get()!!

    fun computeBlurRadiusPx(intensity: Float): Float {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        return 28f + norm * 92f
    }

    /**
     * Pure-math solver computing optimal Gaussian obscurity strength from target size ratios,
     * local detail/contrast score, and blur target mode so both close-up high-detail portraits
     * and distant smaller faces match the reference smooth Gaussian look cleanly.
     */
    fun computeAiTargetStrengthFromMetrics(
        widthRatio: Float,
        heightRatio: Float,
        areaRatio: Float,
        detailScore: Float,
        target: BlurTarget,
        isFullBodyFallback: Boolean = false
    ): Float {
        val clampedW = widthRatio.coerceIn(0f, 1f)
        val clampedH = heightRatio.coerceIn(0f, 1f)
        val clampedArea = areaRatio.coerceIn(0f, 1f)
        val clampedDetail = detailScore.coerceIn(0f, 1f)

        val scaleMetric = (max(clampedW, clampedH * 0.82f) * 0.65f + sqrt(clampedArea) * 0.35f)
            .coerceIn(0f, 1f)

        // Larger / closer faces contain finer eye/skin structure and need deeper Gaussian smoothing.
        val sizeContribution = when {
            scaleMetric >= 0.38f -> 0.84f + ((scaleMetric - 0.38f) / 0.62f).coerceIn(0f, 1f) * 0.06f
            scaleMetric >= 0.14f -> 0.76f + ((scaleMetric - 0.14f) / 0.24f).coerceIn(0f, 1f) * 0.08f
            else -> 0.68f + (scaleMetric / 0.14f).coerceIn(0f, 1f) * 0.08f
        }

        val detailBoost = (clampedDetail - 0.35f) * 0.11f
        val targetBias = when {
            isFullBodyFallback -> -0.02f
            target == BlurTarget.EYES_ONLY -> 0.04f
            target == BlurTarget.FULL_PERSON -> -0.02f
            else -> 0.015f
        }

        return (sizeContribution + detailBoost + targetBias).coerceIn(0.64f, 0.96f)
    }

    /**
     * Fast 10x10 local luminance edge/contrast estimator inside a target face or body region.
     * Returns normalized [0..1] detail score (0 = soft/flat, 1 = crisp high-contrast features).
     */
    fun computeRegionDetailScore(source: Bitmap, regionRect: RectF): Float {
        if (source.isRecycled || source.width < 8 || source.height < 8) return 0.5f
        val w = source.width
        val h = source.height
        val x0 = regionRect.left.roundToInt().coerceIn(0, w - 2)
        val y0 = regionRect.top.roundToInt().coerceIn(0, h - 2)
        val x1 = regionRect.right.roundToInt().coerceIn(x0 + 2, w)
        val y1 = regionRect.bottom.roundToInt().coerceIn(y0 + 2, h)
        val rw = (x1 - x0).coerceAtLeast(2)
        val rh = (y1 - y0).coerceAtLeast(2)

        val steps = 10
        val stepX = max(1f, rw / steps.toFloat())
        val stepY = max(1f, rh / steps.toFloat())
        var gradSum = 0f
        var lumSum = 0f
        var lumSqSum = 0f
        var count = 0

        for (gy in 0 until steps) {
            val py = (y0 + (gy + 0.5f) * stepY).roundToInt().coerceIn(0, h - 2)
            for (gx in 0 until steps) {
                val px = (x0 + (gx + 0.5f) * stepX).roundToInt().coerceIn(0, w - 2)
                val c = source.getPixel(px, py)
                val cx = source.getPixel(px + 1, py)
                val cy = source.getPixel(px, py + 1)

                val l = (((c ushr 16) and 0xFF) * 30 + ((c ushr 8) and 0xFF) * 59 + (c and 0xFF) * 11) / 100f
                val lx = (((cx ushr 16) and 0xFF) * 30 + ((cx ushr 8) and 0xFF) * 59 + (cx and 0xFF) * 11) / 100f
                val ly = (((cy ushr 16) and 0xFF) * 30 + ((cy ushr 8) and 0xFF) * 59 + (cy and 0xFF) * 11) / 100f

                gradSum += (abs(lx - l) + abs(ly - l)) * 0.5f
                lumSum += l
                lumSqSum += l * l
                count++
            }
        }
        if (count == 0) return 0.5f
        val meanGrad = gradSum / count
        val meanLum = lumSum / count
        val variance = (lumSqSum / count - meanLum * meanLum).coerceAtLeast(0f)
        val stdDev = sqrt(variance)

        val edgeNorm = (meanGrad / 28f).coerceIn(0f, 1f)
        val contrastNorm = (stdDev / 72f).coerceIn(0f, 1f)
        return (edgeNorm * 0.62f + contrastNorm * 0.38f).coerceIn(0f, 1f)
    }

    /**
     * Computes the effective blur intensity for the current frame/image:
     * - When [aiAutoStrengthEnabled] is false, preserves [baseIntensity] (manual user override).
     * - When [aiAutoStrengthEnabled] is true, adapts strength dynamically to target size and detail.
     */
    fun resolveEffectiveBlurIntensity(
        source: Bitmap,
        detection: DetectionMaskResult?,
        target: BlurTarget,
        baseIntensity: Float,
        aiAutoStrengthEnabled: Boolean,
        trackedNormalizedRegions: List<RectF> = emptyList()
    ): Float {
        if (detection?.faceRegions?.any { it.isRevealingBodyOverride } == true) {
            return 1.0f
        }
        val clampedBase = baseIntensity.coerceIn(0.25f, 1.0f)
        if (!aiAutoStrengthEnabled) return clampedBase
        if (source.isRecycled || source.width <= 0 || source.height <= 0) {
            return clampedBase.coerceIn(0.68f, 0.92f)
        }

        val fw = source.width.toFloat()
        val fh = source.height.toFloat()
        val frameArea = (fw * fh).coerceAtLeast(1f)

        data class CandidateRect(val rect: RectF, val isFullBodyFallback: Boolean)

        val candidates = ArrayList<CandidateRect>()
        if (detection != null) {
            if (detection.faceRegions.isNotEmpty()) {
                detection.faceRegions.forEach { r ->
                    candidates.add(CandidateRect(r.bounds, r.isFullBodyFallback))
                }
            } else if (detection.faceBounds.isNotEmpty()) {
                detection.faceBounds.forEach { b ->
                    candidates.add(CandidateRect(b, false))
                }
            }
        }
        if (candidates.isEmpty() && trackedNormalizedRegions.isNotEmpty()) {
            trackedNormalizedRegions.forEach { nr ->
                candidates.add(
                    CandidateRect(
                        rect = RectF(nr.left * fw, nr.top * fh, nr.right * fw, nr.bottom * fh),
                        isFullBodyFallback = nr.height() >= nr.width() * 1.85f
                    )
                )
            }
        }
        if (candidates.isEmpty() && detection != null && detection.limbRegions.isNotEmpty()) {
            detection.limbRegions.forEach { limb ->
                candidates.add(CandidateRect(limb.boundingRect(), true))
            }
        }

        if (candidates.isEmpty()) {
            val cov = (detection?.personCoveragePercent ?: 0).coerceIn(0, 100)
            if (cov >= 2) {
                val frac = (cov / 100f).coerceIn(0f, 1f)
                return computeAiTargetStrengthFromMetrics(
                    widthRatio = sqrt(frac),
                    heightRatio = sqrt(frac),
                    areaRatio = frac,
                    detailScore = 0.5f,
                    target = target,
                    isFullBodyFallback = true
                )
            }
            return clampedBase.coerceIn(0.68f, 0.90f)
        }

        var strongestRequired = 0.68f
        for (cand in candidates) {
            val r = cand.rect
            val rw = r.width().coerceAtLeast(1f)
            val rh = r.height().coerceAtLeast(1f)
            val detail = computeRegionDetailScore(source, r)
            val candidateStrength = computeAiTargetStrengthFromMetrics(
                widthRatio = rw / fw,
                heightRatio = rh / fh,
                areaRatio = (rw * rh) / frameArea,
                detailScore = detail,
                target = target,
                isFullBodyFallback = cand.isFullBodyFallback
            )
            if (candidateStrength > strongestRequired) {
                strongestRequired = candidateStrength
            }
        }
        return strongestRequired.coerceIn(0.64f, 0.96f)
    }

    fun createStyledBackgroundLayer(
        source: Bitmap,
        style: BlurStyle,
        intensity: Float,
        grayscale: Boolean = false,
        referenceGaussianStyle: Boolean = true,
        target: BlurTarget = BlurTarget.FULL_FACE
    ): Bitmap {
        val safeSource = if (source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, false)
        }
        val layer = when {
            target == BlurTarget.EYES_ONLY && style == BlurStyle.GAUSSIAN ->
                createEyeBarSmudgeLayer(safeSource, intensity, grayscale)
            style == BlurStyle.GAUSSIAN ->
                createHeavyGaussianBlur(safeSource, intensity, grayscale, referenceGaussianStyle)
            style == BlurStyle.PIXELATE ->
                createPixelatedBitmap(safeSource, intensity, grayscale)
            style == BlurStyle.SOLID_BLACK ->
                createSolidBlackLayer(safeSource.width, safeSource.height, intensity)
            style == BlurStyle.SOLID_GRAY ->
                createSolidGrayLayer(safeSource.width, safeSource.height, intensity)
            else ->
                createFrostedShieldLayer(safeSource.width, safeSource.height, intensity)
        }
        if (safeSource !== source) safeSource.recycle()
        return layer
    }

    private fun hasRenderableTargets(
        detection: DetectionMaskResult,
        trackedNormalizedRegions: List<RectF>,
        strictLockedEligibleOnly: Boolean = false
    ): Boolean {
        if (strictLockedEligibleOnly) {
            return detection.faceRegions.any { it.isLockedEligible } ||
                trackedNormalizedRegions.isNotEmpty()
        }
        return detection.faceRegions.isNotEmpty() ||
            detection.faceBounds.isNotEmpty() ||
            detection.limbRegions.isNotEmpty() ||
            trackedNormalizedRegions.isNotEmpty() ||
            (detection.maskBitmap != null &&
                !detection.maskBitmap.isRecycled &&
                detection.personCoveragePercent >= 2 &&
                detection.rejectedFaceBounds.isEmpty())
    }

    fun renderFilteredBitmap(
        source: Bitmap,
        detection: DetectionMaskResult,
        personFilter: PersonFilter,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList(),
        grayscale: Boolean = false,
        tightFacialFeaturesOnly: Boolean = false,
        referenceGaussianStyle: Boolean = true,
        faceMaskShape: FaceMaskShape = if (tightFacialFeaturesOnly) {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        } else {
            FaceMaskShape.STANDARD_CONTOUR
        },
        trackedAnglesDeg: List<Float> = emptyList(),
        aiAutoBlurStrength: Boolean = false
    ): Bitmap {
        val selection = StrictPersonFilterEngine.filterRegions(
            regions = detection.faceRegions,
            personFilter = personFilter
        )
        val filteredLimbs = StrictPersonFilterEngine.filterLimbRegions(
            limbs = detection.limbRegions,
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
            rejectedFaceBounds = (detection.rejectedFaceBounds + selection.rejectedBounds).distinct(),
            limbRegions = filteredLimbs
        )
        return renderBlurredBitmap(
            source = source,
            detection = filteredDetection,
            style = style,
            target = target,
            intensity = intensity,
            trackedNormalizedRegions = trackedNormalizedRegions,
            grayscale = grayscale,
            tightFacialFeaturesOnly = tightFacialFeaturesOnly,
            referenceGaussianStyle = referenceGaussianStyle,
            faceMaskShape = faceMaskShape,
            trackedAnglesDeg = trackedAnglesDeg,
            aiAutoBlurStrength = aiAutoBlurStrength
        )
    }

    fun renderFilteredOverlayOnly(
        source: Bitmap,
        detection: DetectionMaskResult,
        personFilter: PersonFilter,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList(),
        precomputedStyledLayer: Bitmap? = null,
        grayscale: Boolean = false,
        tightFacialFeaturesOnly: Boolean = false,
        referenceGaussianStyle: Boolean = true,
        faceMaskShape: FaceMaskShape = if (tightFacialFeaturesOnly) {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        } else {
            FaceMaskShape.STANDARD_CONTOUR
        },
        trackedAnglesDeg: List<Float> = emptyList(),
        aiAutoBlurStrength: Boolean = false
    ): Bitmap? {
        val selection = StrictPersonFilterEngine.filterRegions(
            regions = detection.faceRegions,
            personFilter = personFilter
        )
        val filteredLimbs = StrictPersonFilterEngine.filterLimbRegions(
            limbs = detection.limbRegions,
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
            rejectedFaceBounds = (detection.rejectedFaceBounds + selection.rejectedBounds).distinct(),
            limbRegions = filteredLimbs
        )
        return renderSelectiveOverlayOnly(
            source = source,
            detection = filteredDetection,
            style = style,
            target = target,
            intensity = intensity,
            trackedNormalizedRegions = trackedNormalizedRegions,
            precomputedStyledLayer = precomputedStyledLayer,
            grayscale = grayscale,
            tightFacialFeaturesOnly = tightFacialFeaturesOnly,
            referenceGaussianStyle = referenceGaussianStyle,
            faceMaskShape = faceMaskShape,
            trackedAnglesDeg = trackedAnglesDeg,
            aiAutoBlurStrength = aiAutoBlurStrength
        )
    }

    fun renderBlurredBitmap(
        source: Bitmap,
        detection: DetectionMaskResult,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList(),
        grayscale: Boolean = false,
        tightFacialFeaturesOnly: Boolean = false,
        referenceGaussianStyle: Boolean = true,
        faceMaskShape: FaceMaskShape = if (tightFacialFeaturesOnly) {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        } else {
            FaceMaskShape.STANDARD_CONTOUR
        },
        trackedAnglesDeg: List<Float> = emptyList(),
        aiAutoBlurStrength: Boolean = false,
        strictLockedEligibleOnly: Boolean = false,
        showTrackingIndicator: Boolean = false
    ): Bitmap {
        val safeSource = if (source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, false)
        }

        val hasAnyRegion = hasRenderableTargets(detection, trackedNormalizedRegions, strictLockedEligibleOnly)
        if (!hasAnyRegion) {
            val cleanCopy = safeSource.copy(Bitmap.Config.ARGB_8888, false)
            if (safeSource !== source) safeSource.recycle()
            return cleanCopy
        }

        val width = safeSource.width
        val height = safeSource.height
        val effectiveIntensity = resolveEffectiveBlurIntensity(
            source = safeSource,
            detection = detection,
            target = target,
            baseIntensity = intensity,
            aiAutoStrengthEnabled = aiAutoBlurStrength,
            trackedNormalizedRegions = trackedNormalizedRegions
        )

        val styledLayer = createStyledBackgroundLayer(
            source = safeSource,
            style = style,
            intensity = effectiveIntensity,
            grayscale = grayscale,
            referenceGaussianStyle = referenceGaussianStyle,
            target = target
        )
        val pool = acquirePool()
        val eyeBarSpecs = if (target == BlurTarget.EYES_ONLY) mutableListOf<EyeBarSpec>() else null
        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions,
            tightFacialFeaturesOnly = tightFacialFeaturesOnly,
            faceMaskShape = faceMaskShape,
            trackedAnglesDeg = trackedAnglesDeg,
            outEyeBars = eyeBarSpecs,
            pool = pool,
            strictLockedEligibleOnly = strictLockedEligibleOnly
        )

        val pixelCount = width * height
        val srcPixels = pool.acquireSrcPixels(pixelCount)
        val styledPixels = pool.acquireStyledPixels(pixelCount)
        val maskPixels = pool.acquireMaskPixels(pixelCount)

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

        if (!eyeBarSpecs.isNullOrEmpty() && style == BlurStyle.GAUSSIAN) {
            val resultCanvas = Canvas(result)
            val glowScratch = pool.featherScratch
            for (spec in eyeBarSpecs) {
                drawEyeBandLuminousGlow(
                    canvas = resultCanvas,
                    spec = spec,
                    intensity = effectiveIntensity,
                    grayscale = grayscale,
                    preserveDstAlphaOnly = false,
                    scratch = glowScratch
                )
            }
        }

        if (showTrackingIndicator) {
            drawTrackingLockIndicatorsForDetection(
                canvas = Canvas(result),
                width = width,
                height = height,
                detection = detection,
                target = target,
                eyeBarSpecs = eyeBarSpecs,
                strictLockedEligibleOnly = strictLockedEligibleOnly
            )
        }

        styledLayer.recycle()
        if (safeSource !== source) safeSource.recycle()

        return result
    }

    fun renderSelectiveOverlayOnly(
        source: Bitmap,
        detection: DetectionMaskResult,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList(),
        precomputedStyledLayer: Bitmap? = null,
        grayscale: Boolean = false,
        tightFacialFeaturesOnly: Boolean = false,
        referenceGaussianStyle: Boolean = true,
        faceMaskShape: FaceMaskShape = if (tightFacialFeaturesOnly) {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        } else {
            FaceMaskShape.STANDARD_CONTOUR
        },
        trackedAnglesDeg: List<Float> = emptyList(),
        aiAutoBlurStrength: Boolean = false,
        strictLockedEligibleOnly: Boolean = false,
        showTrackingIndicator: Boolean = false
    ): Bitmap? {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return null
        val hasAnyRegion = hasRenderableTargets(detection, trackedNormalizedRegions, strictLockedEligibleOnly)
        if (!hasAnyRegion) return null

        val width = source.width
        val height = source.height
        val effectiveIntensity = resolveEffectiveBlurIntensity(
            source = source,
            detection = detection,
            target = target,
            baseIntensity = intensity,
            aiAutoStrengthEnabled = aiAutoBlurStrength,
            trackedNormalizedRegions = trackedNormalizedRegions
        )

        val ownStyledLayer = precomputedStyledLayer == null
        val styledLayer = precomputedStyledLayer ?: createStyledBackgroundLayer(
            source = source,
            style = style,
            intensity = effectiveIntensity,
            grayscale = grayscale,
            referenceGaussianStyle = referenceGaussianStyle,
            target = target
        )

        val pool = acquirePool()
        val eyeBarSpecs = if (target == BlurTarget.EYES_ONLY) mutableListOf<EyeBarSpec>() else null
        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions,
            tightFacialFeaturesOnly = tightFacialFeaturesOnly,
            faceMaskShape = faceMaskShape,
            trackedAnglesDeg = trackedAnglesDeg,
            outEyeBars = eyeBarSpecs,
            pool = pool,
            strictLockedEligibleOnly = strictLockedEligibleOnly
        )

        val pixelCount = width * height
        val styledPixels = pool.acquireStyledPixels(pixelCount)
        val maskPixels = pool.acquireMaskPixels(pixelCount)
        styledLayer.getPixels(styledPixels, 0, width, 0, 0, width, height)
        combinedMask.getPixels(maskPixels, 0, width, 0, 0, width, height)

        for (i in 0 until pixelCount) {
            val maskAlpha = (maskPixels[i] ushr 24) and 0xFF
            if (maskAlpha == 0) {
                styledPixels[i] = Color.TRANSPARENT
            } else {
                val styledColor = styledPixels[i]
                val styledAlpha = (styledColor ushr 24) and 0xFF
                val outAlpha = (maskAlpha * styledAlpha) / 255
                styledPixels[i] = (outAlpha shl 24) or (styledColor and 0x00FFFFFF)
            }
        }

        val overlay = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        overlay.setPixels(styledPixels, 0, width, 0, 0, width, height)

        if (!eyeBarSpecs.isNullOrEmpty() && style == BlurStyle.GAUSSIAN) {
            val overlayCanvas = Canvas(overlay)
            val glowScratch = pool.featherScratch
            for (spec in eyeBarSpecs) {
                drawEyeBandLuminousGlow(
                    canvas = overlayCanvas,
                    spec = spec,
                    intensity = effectiveIntensity,
                    grayscale = grayscale,
                    preserveDstAlphaOnly = true,
                    scratch = glowScratch
                )
            }
        }

        if (showTrackingIndicator) {
            drawTrackingLockIndicatorsForDetection(
                canvas = Canvas(overlay),
                width = width,
                height = height,
                detection = detection,
                target = target,
                eyeBarSpecs = eyeBarSpecs,
                strictLockedEligibleOnly = strictLockedEligibleOnly
            )
        }

        if (ownStyledLayer) styledLayer.recycle()

        return overlay
    }

    private fun buildSoftAlphaMask(
        width: Int,
        height: Int,
        detection: DetectionMaskResult,
        target: BlurTarget,
        trackedNormalizedRegions: List<RectF>,
        tightFacialFeaturesOnly: Boolean = false,
        faceMaskShape: FaceMaskShape = if (tightFacialFeaturesOnly) {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        } else {
            FaceMaskShape.STANDARD_CONTOUR
        },
        trackedAnglesDeg: List<Float> = emptyList(),
        outEyeBars: MutableList<EyeBarSpec>? = null,
        pool: RenderBufferPool = acquirePool(),
        strictLockedEligibleOnly: Boolean = false
    ): Bitmap {
        val (combinedMask, maskCanvas) = pool.obtainMaskBitmapAndCanvas(width, height)
        val scratch = pool.featherScratch
        val maskPaint = scratch.maskPaint
        val renderedMaskBlobs = pool.maskBlobRects
        renderedMaskBlobs.clear()

        val regionsToRender: List<DetectedFaceRegion> = if (strictLockedEligibleOnly) {
            detection.faceRegions.filter { it.isLockedEligible }
        } else if (detection.faceRegions.isNotEmpty()) {
            detection.faceRegions
        } else {
            detection.faceBounds.map { DetectedFaceRegion(trackingId = null, bounds = it) }
        }

        val maskBmp = detection.maskBitmap?.takeUnless { it.isRecycled }
        val isBodyMode = target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES
        val rejectedBounds = detection.rejectedFaceBounds
        val isMixedGroupScene = rejectedBounds.isNotEmpty() || strictLockedEligibleOnly
        val includePersonMask = isBodyMode &&
            (regionsToRender.isNotEmpty() ||
                (!isMixedGroupScene && detection.personCoveragePercent >= 2))

        fun isCloserToRejected(pixelRect: RectF): Boolean {
            if (rejectedBounds.isEmpty()) return false
            val cx = pixelRect.centerX()
            val pixelArea = (pixelRect.width() * pixelRect.height()).coerceAtLeast(1f)
            var minRejDist = Float.MAX_VALUE
            var maxRejOverlap = 0f
            for (rej in rejectedBounds) {
                val dist = abs(cx - rej.centerX())
                if (dist < minRejDist) minRejDist = dist
                val interL = max(rej.left, pixelRect.left)
                val interT = max(rej.top, pixelRect.top)
                val interR = min(rej.right, pixelRect.right)
                val interB = min(rej.bottom, pixelRect.bottom)
                if (interR > interL && interB > interT) {
                    val interArea = (interR - interL) * (interB - interT)
                    val rejArea = (rej.width() * rej.height()).coerceAtLeast(1f)
                    val ratio = interArea / min(rejArea, pixelArea)
                    if (ratio > maxRejOverlap) maxRejOverlap = ratio
                }
            }
            if (regionsToRender.isEmpty()) return true
            var minAccDist = Float.MAX_VALUE
            var maxAccOverlap = 0f
            for (acc in regionsToRender) {
                val ab = acc.bounds
                val dist = abs(cx - ab.centerX())
                if (dist < minAccDist) minAccDist = dist
                val interL = max(ab.left, pixelRect.left)
                val interT = max(ab.top, pixelRect.top)
                val interR = min(ab.right, pixelRect.right)
                val interB = min(ab.bottom, pixelRect.bottom)
                if (interR > interL && interB > interT) {
                    val interArea = (interR - interL) * (interB - interT)
                    val accArea = (ab.width() * ab.height()).coerceAtLeast(1f)
                    val ratio = interArea / min(accArea, pixelArea)
                    if (ratio > maxAccOverlap) maxAccOverlap = ratio
                }
            }
            // Never discard a mask region that clearly belongs to a matched person
            if (maxAccOverlap >= 0.25f && maxAccOverlap >= maxRejOverlap * 0.85f) return false
            return maxRejOverlap >= 0.20f && minRejDist <= minAccDist * 1.15f
        }

        if (includePersonMask && maskBmp != null) {
            if (!isMixedGroupScene) {
                // Single-class scene (zero rejected subjects): safe to paint full segmentation silhouette
                maskCanvas.drawBitmap(
                    maskBmp,
                    null,
                    RectF(0f, 0f, width.toFloat(), height.toFloat()),
                    maskPaint
                )
            }
            val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(maskBmp, padRatio = 0.08f)
            if (blobs.isNotEmpty()) {
                for (normBlob in blobs) {
                    val pixelBlob = RectF(
                        (normBlob.left * width).coerceIn(0f, width.toFloat()),
                        (normBlob.top * height).coerceIn(0f, height.toFloat()),
                        (normBlob.right * width).coerceIn(0f, width.toFloat()),
                        (normBlob.bottom * height).coerceIn(0f, height.toFloat())
                    )
                    // Strict Group-Photo Zero-Leak: in mixed scenes, only include blobs matching a selected person
                    if (isMixedGroupScene) {
                        val matchesSelectedPerson = regionsToRender.any { region ->
                            val fr = region.bounds
                            val reachX = max(fr.width() * 1.25f, width * 0.07f)
                            val horizMatch = fr.centerX() in (pixelBlob.left - reachX)..(pixelBlob.right + reachX)
                            val vertMatch = fr.centerY() <= pixelBlob.bottom + fr.height() * 0.4f &&
                                fr.bottom >= pixelBlob.top - fr.height() * 1.5f
                            horizMatch && vertMatch
                        }
                        if (!matchesSelectedPerson || isCloserToRejected(pixelBlob)) continue
                    }
                    renderedMaskBlobs.add(pixelBlob)
                    if (faceMaskShape == FaceMaskShape.SQUARE_BOX) {
                        drawSquareBoxMask(maskCanvas, pixelBlob, scratch)
                    } else {
                        drawFeatheredRoundedRect(
                            canvas = maskCanvas,
                            cx = pixelBlob.centerX(),
                            cy = pixelBlob.centerY(),
                            halfW = pixelBlob.width() * 0.50f,
                            halfH = pixelBlob.height() * 0.50f,
                            scratch = scratch,
                            featherRatio = 0.12f,
                            cornerRatio = 0.24f
                        )
                    }
                }
            }
        }

        when (target) {
            BlurTarget.EYES_ONLY -> {
                // Strict EYES_ONLY routing: AI eye landmarks strip only; escalate only revealing body overrides.
                for (region in regionsToRender) {
                    if (region.isRevealingBodyOverride) {
                        drawFeatheredRoundedRect(
                            canvas = maskCanvas,
                            cx = region.bounds.centerX(),
                            cy = region.bounds.centerY(),
                            halfW = region.bounds.width() * 0.50f,
                            halfH = region.bounds.height() * 0.50f,
                            scratch = scratch,
                            featherRatio = 0.14f,
                            cornerRatio = 0.24f
                        )
                    } else if (!region.isFullBodyFallback) {
                        drawEyesOnlyMask(maskCanvas, region, scratch, outEyeBars)
                    }
                }
            }
            BlurTarget.FULL_FACE -> {
                // Strict FULL_FACE routing: face box only; escalate only revealing body overrides.
                for (region in regionsToRender) {
                    if (region.isRevealingBodyOverride) {
                        if (faceMaskShape == FaceMaskShape.SQUARE_BOX) {
                            drawSquareBoxMask(maskCanvas, region.bounds, scratch)
                        } else {
                            drawFeatheredRoundedRect(
                                canvas = maskCanvas,
                                cx = region.bounds.centerX(),
                                cy = region.bounds.centerY(),
                                halfW = region.bounds.width() * 0.50f,
                                halfH = region.bounds.height() * 0.50f,
                                scratch = scratch,
                                featherRatio = 0.14f,
                                cornerRatio = 0.24f
                            )
                        }
                    } else if (region.isFullBodyFallback) {
                        val headRect = PersonMotionTracker.deriveHeadBoxFromBody(region.bounds)
                        if (faceMaskShape == FaceMaskShape.SQUARE_BOX) {
                            drawSquareBoxMask(maskCanvas, headRect, scratch)
                        } else {
                            drawFeatheredRoundedRect(
                                canvas = maskCanvas,
                                cx = headRect.centerX(),
                                cy = headRect.centerY(),
                                halfW = headRect.width() * 0.50f,
                                halfH = headRect.height() * 0.50f,
                                scratch = scratch,
                                featherRatio = 0.14f,
                                cornerRatio = 0.30f
                            )
                        }
                    } else {
                        drawFaceMaskForShape(maskCanvas, region, scratch, faceMaskShape)
                    }
                }
            }
            BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> {
                // Unified connected face + neck + body protection: never leave head exposed or split from lower body.
                for (region in regionsToRender) {
                    if (region.isFullBodyFallback) {
                        if (maskBmp == null || renderedMaskBlobs.isEmpty()) {
                            if (faceMaskShape == FaceMaskShape.SQUARE_BOX) {
                                drawSquareBoxMask(maskCanvas, region.bounds, scratch)
                            } else {
                                drawFeatheredRoundedRect(
                                    canvas = maskCanvas,
                                    cx = region.bounds.centerX(),
                                    cy = region.bounds.centerY(),
                                    halfW = region.bounds.width() * 0.50f,
                                    halfH = region.bounds.height() * 0.50f,
                                    scratch = scratch,
                                    featherRatio = 0.14f,
                                    cornerRatio = 0.30f
                                )
                            }
                        }
                    } else {
                        drawFaceMaskForShape(maskCanvas, region, scratch, faceMaskShape)
                        // Bridge any neck/shoulder gap down to matching segmentation blobs so the mask is one connected mass.
                        val faceRect = region.bounds
                        val reachX = max(faceRect.width() * 1.15f, width * 0.08f)
                        val reachAboveY = max(faceRect.height() * 1.90f, height * 0.22f)
                        val reachBelowY = max(faceRect.height() * 0.40f, height * 0.06f)
                        for (blob in renderedMaskBlobs) {
                            val horizMatch = faceRect.centerX() in (blob.left - reachX)..(blob.right + reachX)
                            val vertMatch = faceRect.centerY() in (blob.top - reachAboveY)..(blob.bottom + reachBelowY)
                            if (horizMatch && vertMatch && blob.top > faceRect.bottom - faceRect.height() * 0.35f) {
                                val bridgeTop = (faceRect.top + faceRect.height() * 0.25f).coerceIn(0f, height.toFloat())
                                val bridgeBottom = min(blob.bottom, blob.top + max(faceRect.height() * 1.4f, blob.height() * 0.42f))
                                    .coerceIn(bridgeTop + 4f, height.toFloat())
                                val bridgeLeft = min(faceRect.left - faceRect.width() * 0.16f, blob.left)
                                    .coerceIn(0f, width.toFloat())
                                val bridgeRight = max(faceRect.right + faceRect.width() * 0.16f, blob.right)
                                    .coerceIn(bridgeLeft + 4f, width.toFloat())
                                if (faceMaskShape == FaceMaskShape.SQUARE_BOX) {
                                    drawSquareBoxMask(
                                        maskCanvas,
                                        RectF(bridgeLeft, bridgeTop, bridgeRight, bridgeBottom),
                                        scratch
                                    )
                                } else {
                                    drawFeatheredRoundedRect(
                                        canvas = maskCanvas,
                                        cx = (bridgeLeft + bridgeRight) * 0.5f,
                                        cy = (bridgeTop + bridgeBottom) * 0.5f,
                                        halfW = (bridgeRight - bridgeLeft) * 0.50f,
                                        halfH = (bridgeBottom - bridgeTop) * 0.50f,
                                        scratch = scratch,
                                        featherRatio = 0.14f,
                                        cornerRatio = 0.26f
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        if (target != BlurTarget.EYES_ONLY && detection.limbRegions.isNotEmpty()) {
            for (limb in detection.limbRegions) {
                if (isCloserToRejected(limb.boundingRect())) continue
                drawFeatheredRoundedRect(
                    canvas = maskCanvas,
                    cx = limb.centerX,
                    cy = limb.centerY,
                    halfW = limb.halfLength,
                    halfH = limb.halfThickness,
                    angleDeg = limb.angleDeg,
                    scratch = scratch,
                    featherRatio = 0.16f
                )
            }
        }

        val fullPersonMaskRendered = includePersonMask && maskBmp != null && detection.personCoveragePercent >= 2 && !isMixedGroupScene
        if (trackedNormalizedRegions.isNotEmpty() && !(strictLockedEligibleOnly && regionsToRender.isEmpty())) {
            for ((idx, normRect) in trackedNormalizedRegions.withIndex()) {
                val angleDeg = trackedAnglesDeg.getOrElse(idx) { 0f }.coerceIn(-55f, 55f)
                val pixelRect = RectF(
                    (normRect.left * width).coerceIn(0f, width.toFloat()),
                    (normRect.top * height).coerceIn(0f, height.toFloat()),
                    (normRect.right * width).coerceIn(0f, width.toFloat()),
                    (normRect.bottom * height).coerceIn(0f, height.toFloat())
                )
                if (isCloserToRejected(pixelRect)) continue
                val pixelArea = (pixelRect.width() * pixelRect.height()).coerceAtLeast(1f)
                val coveredByFaceRegion = regionsToRender.any { region ->
                    val interL = max(region.bounds.left, pixelRect.left)
                    val interT = max(region.bounds.top, pixelRect.top)
                    val interR = min(region.bounds.right, pixelRect.right)
                    val interB = min(region.bounds.bottom, pixelRect.bottom)
                    val interW = max(0f, interR - interL)
                    val interH = max(0f, interB - interT)
                    val interArea = interW * interH
                    val regionArea = (region.bounds.width() * region.bounds.height()).coerceAtLeast(1f)
                    interArea / min(regionArea, pixelArea) >= 0.25f
                }
                val coveredByLimb = detection.limbRegions.any { limb ->
                    val lb = limb.boundingRect()
                    val interL = max(lb.left, pixelRect.left)
                    val interT = max(lb.top, pixelRect.top)
                    val interR = min(lb.right, pixelRect.right)
                    val interB = min(lb.bottom, pixelRect.bottom)
                    val interArea = max(0f, interR - interL) * max(0f, interB - interT)
                    interArea / pixelArea >= 0.25f
                }
                val coveredByMaskBlob = fullPersonMaskRendered && (
                    renderedMaskBlobs.isEmpty() || renderedMaskBlobs.any { blob ->
                        val interL = max(blob.left, pixelRect.left)
                        val interT = max(blob.top, pixelRect.top)
                        val interR = min(blob.right, pixelRect.right)
                        val interB = min(blob.bottom, pixelRect.bottom)
                        val interArea = max(0f, interR - interL) * max(0f, interB - interT)
                        val blobArea = (blob.width() * blob.height()).coerceAtLeast(1f)
                        interArea / min(blobArea, pixelArea) >= 0.25f
                    }
                )
                if (coveredByFaceRegion || coveredByLimb || coveredByMaskBlob) continue
                if (target == BlurTarget.EYES_ONLY) {
                    if (pixelRect.height() >= pixelRect.width() * 1.85f) {
                        // Strict EYES_ONLY routing: never render a full/lower body rectangle.
                        continue
                    } else if (pixelRect.width() >= pixelRect.height() * 1.15f) {
                        val coreHw = (pixelRect.width() * 0.48f).coerceAtLeast(8f)
                        val outerHw = max(coreHw * 1.20f, coreHw + 5f)
                        val bandHh = (pixelRect.height() * 0.44f).coerceAtLeast(4f)
                        drawHorizontalFeatheredEyeBarMask(
                            canvas = maskCanvas,
                            cx = pixelRect.centerX(),
                            cy = pixelRect.centerY(),
                            coreHalfW = coreHw,
                            outerHalfW = outerHw,
                            halfH = bandHh,
                            angleDeg = angleDeg,
                            scratch = scratch,
                            outEyeBars = outEyeBars
                        )
                    } else {
                        drawProportionalEyePairMask(
                            canvas = maskCanvas,
                            bounds = pixelRect,
                            angleDeg = angleDeg,
                            scratch = scratch,
                            outEyeBars = outEyeBars
                        )
                    }
                } else {
                    val effectivePixelRect = if (target == BlurTarget.FULL_FACE &&
                        pixelRect.height() >= pixelRect.width() * 1.85f
                    ) {
                        PersonMotionTracker.deriveHeadBoxFromBody(pixelRect)
                    } else {
                        pixelRect
                    }
                    when (faceMaskShape) {
                        FaceMaskShape.SQUARE_BOX -> drawSquareBoxMask(maskCanvas, effectivePixelRect, scratch)
                        FaceMaskShape.FACIAL_FEATURES_TIGHT -> {
                            val insetRect = RectF(
                                effectivePixelRect.left + effectivePixelRect.width() * 0.02f,
                                effectivePixelRect.top + effectivePixelRect.height() * 0.04f,
                                effectivePixelRect.right - effectivePixelRect.width() * 0.02f,
                                effectivePixelRect.bottom - effectivePixelRect.height() * 0.01f
                            )
                            val targetRect = if (insetRect.width() >= 8f && insetRect.height() >= 8f) insetRect else effectivePixelRect
                            val anatomical = buildAnatomicalFaceContourPoints(targetRect, headEulerAngleZ = angleDeg)
                            drawFeatheredFaceContourPath(
                                canvas = maskCanvas,
                                contour = anatomical,
                                cx = targetRect.centerX(),
                                cy = targetRect.centerY(),
                                contourW = targetRect.width(),
                                contourH = targetRect.height(),
                                outerScale = 1.04f,
                                featherRatio = 0.14f,
                                solidCoreFloor = 0.87f,
                                scratch = scratch
                            )
                        }
                        FaceMaskShape.PERIPHERAL_FACE_SOFT -> {
                            val anatomical = buildAnatomicalFaceContourPoints(effectivePixelRect, headEulerAngleZ = angleDeg)
                            drawFeatheredFaceContourPath(
                                canvas = maskCanvas,
                                contour = anatomical,
                                cx = effectivePixelRect.centerX(),
                                cy = effectivePixelRect.centerY(),
                                contourW = effectivePixelRect.width(),
                                contourH = effectivePixelRect.height(),
                                outerScale = 1.12f,
                                featherRatio = 0.20f,
                                scratch = scratch
                            )
                        }
                        FaceMaskShape.STANDARD_CONTOUR -> {
                            val anatomical = buildAnatomicalFaceContourPoints(effectivePixelRect, headEulerAngleZ = angleDeg)
                            drawFeatheredFaceContourPath(
                                canvas = maskCanvas,
                                contour = anatomical,
                                cx = effectivePixelRect.centerX(),
                                cy = effectivePixelRect.centerY(),
                                contourW = effectivePixelRect.width(),
                                contourH = effectivePixelRect.height(),
                                outerScale = 0.98f,
                                scratch = scratch
                            )
                        }
                    }
                }
            }
        }

        // Safe Zero-Leak carve-out: ONLY clear genuinely separate unmatched/rejected subjects.
        // Never slice through a matched face/body with a hard vertical edge or duplicate overlap!
        val safeCarveRects = computeSafeZeroLeakCarveRects(
            rejectedBounds = rejectedBounds,
            matchedBounds = regionsToRender.map { it.bounds },
            canvasWidth = width.toFloat(),
            canvasHeight = height.toFloat(),
            isBodyMode = isBodyMode
        )
        if (safeCarveRects.isNotEmpty()) {
            val clearPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
                xfermode = PorterDuffXfermode(PorterDuff.Mode.CLEAR)
            }
            for (carve in safeCarveRects) {
                val featherPx = (min(carve.width(), carve.height()) * 0.14f).coerceIn(3f, 18f)
                clearPaint.maskFilter = BlurMaskFilter(featherPx, BlurMaskFilter.Blur.NORMAL)
                maskCanvas.drawRoundRect(carve, featherPx, featherPx, clearPaint)
            }
            clearPaint.maskFilter = null
        }

        return combinedMask
    }

    private fun drawEyesOnlyMask(
        canvas: Canvas,
        region: DetectedFaceRegion,
        scratch: FeatheredDrawScratch,
        outEyeBars: MutableList<EyeBarSpec>? = null
    ) {
        val outerR = region.rightEyeOuterCorner
        val outerL = region.leftEyeOuterCorner
        val leftEye = region.leftEyeCenter
        val rightEye = region.rightEyeCenter
        val yawScale = 1f + (abs(region.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)
        if (outerR != null && outerL != null) {
            val screenLeft = if (outerR.x <= outerL.x) outerR else outerL
            val screenRight = if (outerR.x <= outerL.x) outerL else outerR
            val dx = screenRight.x - screenLeft.x
            val dy = screenRight.y - screenLeft.y
            val midX = (screenLeft.x + screenRight.x) * 0.5f
            val midY = (screenLeft.y + screenRight.y) * 0.5f
            val spanDist = sqrt(dx * dx + dy * dy)
                .coerceAtLeast(region.bounds.width() * 0.42f)
            val coreHalfW = (max(spanDist * 0.54f, region.bounds.width() * 0.48f) * yawScale).coerceAtLeast(8f)
            val outerHalfW = max(coreHalfW * 1.24f, coreHalfW + spanDist * 0.28f).coerceAtLeast(coreHalfW + 5f)
            val halfH = max(spanDist * 0.135f, max(region.eyeHeight * 1.18f, region.bounds.height() * 0.095f))
                .coerceAtLeast(3.5f)
            val eyeAngleDeg = if (abs(dx) > 2f) {
                Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                    .coerceIn(-55f, 55f)
            } else {
                region.headEulerAngleZ.coerceIn(-55f, 55f)
            }
            val rad = Math.toRadians(eyeAngleDeg.toDouble())
            val upOffset = halfH * 0.04f
            val shiftedCx = midX + (kotlin.math.sin(rad) * upOffset).toFloat()
            val shiftedCy = midY - (kotlin.math.cos(rad) * upOffset).toFloat()

            drawHorizontalFeatheredEyeBarMask(
                canvas = canvas,
                cx = shiftedCx,
                cy = shiftedCy,
                coreHalfW = coreHalfW,
                outerHalfW = outerHalfW,
                halfH = halfH,
                angleDeg = eyeAngleDeg,
                scratch = scratch,
                outEyeBars = outEyeBars
            )
        } else if (leftEye != null && rightEye != null) {
            val screenLeft = if (leftEye.x <= rightEye.x) leftEye else rightEye
            val screenRight = if (leftEye.x <= rightEye.x) rightEye else leftEye
            val dx = screenRight.x - screenLeft.x
            val dy = screenRight.y - screenLeft.y
            val midX = (screenLeft.x + screenRight.x) * 0.5f
            val midY = (screenLeft.y + screenRight.y) * 0.5f
            val eyeDist = sqrt(dx * dx + dy * dy)
                .coerceAtLeast(region.bounds.width() * 0.34f)
            val coreHalfW = (max(eyeDist * 1.16f, region.bounds.width() * 0.50f) * yawScale).coerceAtLeast(8f)
            val outerHalfW = max(coreHalfW * 1.28f, coreHalfW + eyeDist * 0.28f).coerceAtLeast(coreHalfW + 5f)
            val halfH = max(eyeDist * 0.24f, max(region.eyeHeight * 1.18f, region.bounds.height() * 0.095f))
                .coerceAtLeast(3.5f)
            val eyeAngleDeg = if (abs(dx) > 2f) {
                Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                    .coerceIn(-55f, 55f)
            } else {
                region.headEulerAngleZ.coerceIn(-55f, 55f)
            }
            val rad = Math.toRadians(eyeAngleDeg.toDouble())
            val upOffset = halfH * 0.05f
            val shiftedCx = midX + (kotlin.math.sin(rad) * upOffset).toFloat()
            val shiftedCy = midY - (kotlin.math.cos(rad) * upOffset).toFloat()

            drawHorizontalFeatheredEyeBarMask(
                canvas = canvas,
                cx = shiftedCx,
                cy = shiftedCy,
                coreHalfW = coreHalfW,
                outerHalfW = outerHalfW,
                halfH = halfH,
                angleDeg = eyeAngleDeg,
                scratch = scratch,
                outEyeBars = outEyeBars
            )
        } else if (leftEye != null || rightEye != null) {
            val visibleEye = leftEye ?: rightEye!!
            val coreHalfW = (region.bounds.width() * 0.44f * yawScale).coerceAtLeast(7f)
            val outerHalfW = max(coreHalfW * 1.22f, coreHalfW + 5f)
            val halfH = max(region.eyeHeight * 1.15f, region.bounds.height() * 0.095f).coerceAtLeast(3.5f)
            val shift = if (leftEye != null) region.bounds.width() * 0.14f else -region.bounds.width() * 0.14f
            val centerX = (visibleEye.x + shift).coerceIn(region.bounds.left, region.bounds.right)
            drawHorizontalFeatheredEyeBarMask(
                canvas = canvas,
                cx = centerX,
                cy = visibleEye.y - halfH * 0.05f,
                coreHalfW = coreHalfW,
                outerHalfW = outerHalfW,
                halfH = halfH,
                angleDeg = region.headEulerAngleZ.coerceIn(-55f, 55f),
                scratch = scratch,
                outEyeBars = outEyeBars
            )
        } else {
            drawProportionalEyePairMask(canvas, region.bounds, region.headEulerAngleZ, yawScale, scratch, outEyeBars)
        }
    }

    private fun drawProportionalEyePairMask(
        canvas: Canvas,
        bounds: RectF,
        angleDeg: Float,
        yawScale: Float = 1f,
        scratch: FeatheredDrawScratch,
        outEyeBars: MutableList<EyeBarSpec>? = null
    ) {
        val w = bounds.width().coerceAtLeast(12f)
        val h = bounds.height().coerceAtLeast(10f)
        val eyeY = bounds.top + h * 0.38f
        val coreHalfW = (w * 0.46f * yawScale).coerceAtLeast(7f)
        val outerHalfW = max(coreHalfW * 1.20f, coreHalfW + 5f)
        val halfH = (h * 0.095f).coerceAtLeast(3.5f)
        drawHorizontalFeatheredEyeBarMask(
            canvas = canvas,
            cx = bounds.centerX(),
            cy = eyeY,
            coreHalfW = coreHalfW,
            outerHalfW = outerHalfW,
            halfH = halfH,
            angleDeg = angleDeg.coerceIn(-55f, 55f),
            scratch = scratch,
            outEyeBars = outEyeBars
        )
    }

    /**
     * Draws an extended horizontal feather/smudge eye-bar mask centered at ([cx], [cy]) rotated by [angleDeg]:
     * solid across both eyes & inner temples ([coreHalfW]), tapering horizontally along extended
     * smudge wings out to [outerHalfW] with silky vertical feathering and zero harsh borders.
     */
    private fun drawHorizontalFeatheredEyeBarMask(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        coreHalfW: Float,
        outerHalfW: Float,
        halfH: Float,
        angleDeg: Float = 0f,
        scratch: FeatheredDrawScratch = FeatheredDrawScratch(),
        outEyeBars: MutableList<EyeBarSpec>? = null
    ) {
        val safeCoreHw = coreHalfW.coerceAtLeast(6f)
        val safeOuterHw = outerHalfW.coerceAtLeast(safeCoreHw + 4f)
        val safeHh = halfH.coerceAtLeast(3.5f)
        outEyeBars?.add(
            EyeBarSpec(
                cx = cx,
                cy = cy,
                coreHalfW = safeCoreHw,
                outerHalfW = safeOuterHw,
                halfH = safeHh,
                angleDeg = angleDeg
            )
        )
        val r = (safeCoreHw / safeOuterHw).coerceIn(0.45f, 0.85f)
        val solidFrac = (r * 0.78f).coerceIn(0.28f, r - 0.04f)
        val wingSpan = (1f - r).coerceAtLeast(0.12f)

        val hStops = scratch.eyeHorizStops
        hStops[0] = 0f
        hStops[1] = (0.5f - 0.5f * (r + wingSpan * 0.82f)).coerceIn(0.01f, 0.45f)
        hStops[2] = (0.5f - 0.5f * (r + wingSpan * 0.55f)).coerceIn(hStops[1] + 0.005f, 0.46f)
        hStops[3] = (0.5f - 0.5f * (r + wingSpan * 0.26f)).coerceIn(hStops[2] + 0.005f, 0.47f)
        hStops[4] = (0.5f - 0.5f * r).coerceIn(hStops[3] + 0.005f, 0.48f)
        hStops[5] = (0.5f - 0.5f * solidFrac).coerceIn(hStops[4] + 0.005f, 0.495f)
        hStops[6] = 1f - hStops[5]
        hStops[7] = 1f - hStops[4]
        hStops[8] = 1f - hStops[3]
        hStops[9] = 1f - hStops[2]
        hStops[10] = 1f - hStops[1]
        hStops[11] = 1f

        val hColors = scratch.eyeHorizColors
        val vColors = scratch.eyeVertColors
        val vStops = scratch.eyeVertStops

        canvas.save()
        canvas.translate(cx, cy)
        if (angleDeg != 0f) {
            canvas.rotate(angleDeg)
        }
        val layerSave = canvas.saveLayer(-safeOuterHw - 1f, -safeHh - 1f, safeOuterHw + 1f, safeHh + 1f, null)
        try {
            scratch.srcPaint.shader = LinearGradient(
                -safeOuterHw, 0f, safeOuterHw, 0f,
                hColors, hStops, Shader.TileMode.CLAMP
            )
            canvas.drawRect(-safeOuterHw, -safeHh, safeOuterHw, safeHh, scratch.srcPaint)

            scratch.dstInPaint.shader = LinearGradient(
                0f, -safeHh, 0f, safeHh,
                vColors, vStops, Shader.TileMode.CLAMP
            )
            canvas.drawRect(-safeOuterHw, -safeHh, safeOuterHw, safeHh, scratch.dstInPaint)

            scratch.srcPaint.shader = null
            scratch.dstInPaint.shader = null
        } finally {
            canvas.restoreToCount(layerSave)
        }
        canvas.restore()
    }

    /**
     * Composites a localized horizontal luminous light streak strictly inside the eye-bar strip
     * ("الضوء في هذا التمويه فقط للأعيون"): blends soft horizontal frosted luminescence along the
     * central eye corridor, tapering to zero at the outer wings and vertical edges without leaking
     * onto the cheeks, chin, body, or background, while preserving warm natural skin tones.
     */
    private fun drawEyeBandLuminousGlow(
        canvas: Canvas,
        spec: EyeBarSpec,
        intensity: Float,
        grayscale: Boolean,
        preserveDstAlphaOnly: Boolean,
        scratch: FeatheredDrawScratch
    ) {
        val outerHw = spec.outerHalfW
        val halfH = spec.halfH
        if (outerHw <= 2f || halfH <= 1f) return

        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val peakAlpha = (54f + norm * 32f).roundToInt().coerceIn(54, 86)
        val midAlpha = (peakAlpha * 0.62f).roundToInt()
        val wingAlpha = (peakAlpha * 0.18f).roundToInt()

        val glowRgbR = if (grayscale) 244 else 255
        val glowRgbG = if (grayscale) 246 else 248
        val glowRgbB = if (grayscale) 249 else 234

        val coreFrac = (spec.coreHalfW / outerHw).coerceIn(0.45f, 0.85f)
        val leftWingMid = (0.5f - 0.5f * (coreFrac + (1f - coreFrac) * 0.55f)).coerceIn(0.04f, 0.42f)
        val leftCoreEdge = (0.5f - 0.5f * coreFrac * 0.82f).coerceIn(leftWingMid + 0.02f, 0.46f)
        val hGlowStops = scratch.eyeGlowHorizStops
        hGlowStops[0] = 0f
        hGlowStops[1] = leftWingMid
        hGlowStops[2] = leftCoreEdge
        hGlowStops[3] = 0.5f
        hGlowStops[4] = 1f - leftCoreEdge
        hGlowStops[5] = 1f - leftWingMid
        hGlowStops[6] = 1f

        val hGlowColors = scratch.eyeGlowHorizColors
        hGlowColors[0] = Color.argb(0, glowRgbR, glowRgbG, glowRgbB)
        hGlowColors[1] = Color.argb(wingAlpha, glowRgbR, glowRgbG, glowRgbB)
        hGlowColors[2] = Color.argb(midAlpha, glowRgbR, glowRgbG, glowRgbB)
        hGlowColors[3] = Color.argb(peakAlpha, glowRgbR, glowRgbG, glowRgbB)
        hGlowColors[4] = hGlowColors[2]
        hGlowColors[5] = hGlowColors[1]
        hGlowColors[6] = hGlowColors[0]

        val vGlowMaskColors = scratch.eyeGlowVertMaskColors
        val vGlowMaskStops = scratch.eyeGlowVertMaskStops

        canvas.save()
        canvas.translate(spec.cx, spec.cy)
        if (spec.angleDeg != 0f) {
            canvas.rotate(spec.angleDeg)
        }

        if (preserveDstAlphaOnly) {
            val hShader = LinearGradient(-outerHw, 0f, outerHw, 0f, hGlowColors, hGlowStops, Shader.TileMode.CLAMP)
            val vShader = LinearGradient(0f, -halfH, 0f, halfH, vGlowMaskColors, vGlowMaskStops, Shader.TileMode.CLAMP)
            scratch.srcAtopPaint.shader = ComposeShader(hShader, vShader, PorterDuff.Mode.MULTIPLY)
            canvas.drawRect(-outerHw, -halfH, outerHw, halfH, scratch.srcAtopPaint)
            scratch.srcAtopPaint.shader = null
        } else {
            val layerSave = canvas.saveLayer(-outerHw - 1f, -halfH - 1f, outerHw + 1f, halfH + 1f, null)
            try {
                scratch.srcPaint.shader = LinearGradient(
                    -outerHw, 0f, outerHw, 0f,
                    hGlowColors, hGlowStops, Shader.TileMode.CLAMP
                )
                canvas.drawRect(-outerHw, -halfH, outerHw, halfH, scratch.srcPaint)

                scratch.dstInPaint.shader = LinearGradient(
                    0f, -halfH, 0f, halfH,
                    vGlowMaskColors, vGlowMaskStops, Shader.TileMode.CLAMP
                )
                canvas.drawRect(-outerHw, -halfH, outerHw, halfH, scratch.dstInPaint)
                scratch.srcPaint.shader = null
                scratch.dstInPaint.shader = null
            } finally {
                canvas.restoreToCount(layerSave)
            }
        }
        canvas.restore()
    }

    private fun drawFaceMaskForShape(
        canvas: Canvas,
        region: DetectedFaceRegion,
        scratch: FeatheredDrawScratch,
        faceMaskShape: FaceMaskShape
    ) {
        when (faceMaskShape) {
            FaceMaskShape.SQUARE_BOX -> {
                drawSquareBoxMask(canvas, region.bounds, scratch)
            }
            FaceMaskShape.FACIAL_FEATURES_TIGHT -> {
                val featuresContour = region.facialFeaturesContour
                if (featuresContour.size >= 8) {
                    var minX = Float.MAX_VALUE
                    var maxX = -Float.MAX_VALUE
                    var minY = Float.MAX_VALUE
                    var maxY = -Float.MAX_VALUE
                    for (pt in featuresContour) {
                        if (pt.x < minX) minX = pt.x
                        if (pt.x > maxX) maxX = pt.x
                        if (pt.y < minY) minY = pt.y
                        if (pt.y > maxY) maxY = pt.y
                    }
                    val subRect = RectF(minX, minY, maxX, maxY)
                    if (isFullFaceBoundsCoverage(subRect, region.bounds)) {
                        val cw = (maxX - minX).coerceAtLeast(region.bounds.width() * 0.72f)
                        val ch = (maxY - minY).coerceAtLeast(region.bounds.height() * 0.68f)
                        val cx = (minX + maxX) * 0.5f
                        val cy = (minY + maxY) * 0.5f
                        drawFeatheredFaceContourPath(
                            canvas = canvas,
                            contour = featuresContour,
                            cx = cx,
                            cy = cy,
                            contourW = cw,
                            contourH = ch,
                            outerScale = 1.07f,
                            featherRatio = 0.14f,
                            solidCoreFloor = 0.90f,
                            scratch = scratch
                        )
                        return
                    }
                }
                val featuresRect = region.facialFeaturesBounds
                if (featuresRect != null &&
                    featuresRect.width() >= 6f &&
                    featuresRect.height() >= 6f &&
                    isFullFaceBoundsCoverage(featuresRect, region.bounds)
                ) {
                    val anatomical = buildAnatomicalFaceContourPoints(
                        bounds = featuresRect,
                        headEulerAngleZ = region.headEulerAngleZ
                    )
                    drawFeatheredFaceContourPath(
                        canvas = canvas,
                        contour = anatomical,
                        cx = featuresRect.centerX(),
                        cy = featuresRect.centerY(),
                        contourW = featuresRect.width(),
                        contourH = featuresRect.height(),
                        outerScale = 1.05f,
                        featherRatio = 0.14f,
                        solidCoreFloor = 0.90f,
                        scratch = scratch
                    )
                    return
                }
                val contour = region.faceContour
                if (contour.size >= 10) {
                    var minX = Float.MAX_VALUE
                    var maxX = -Float.MAX_VALUE
                    var minY = Float.MAX_VALUE
                    var maxY = -Float.MAX_VALUE
                    for (pt in contour) {
                        if (pt.x < minX) minX = pt.x
                        if (pt.x > maxX) maxX = pt.x
                        if (pt.y < minY) minY = pt.y
                        if (pt.y > maxY) maxY = pt.y
                    }
                    val subRect = RectF(minX, minY, maxX, maxY)
                    if (isFullFaceBoundsCoverage(subRect, region.bounds)) {
                        val cw = (maxX - minX).coerceAtLeast(region.bounds.width() * 0.72f)
                        val ch = (maxY - minY).coerceAtLeast(region.bounds.height() * 0.72f)
                        val cx = (minX + maxX) * 0.5f
                        val cy = (minY + maxY) * 0.5f + ch * 0.025f
                        drawFeatheredFaceContourPath(
                            canvas = canvas,
                            contour = contour,
                            cx = cx,
                            cy = cy,
                            contourW = cw,
                            contourH = ch,
                            outerScale = 1.03f,
                            featherRatio = 0.14f,
                            solidCoreFloor = 0.90f,
                            scratch = scratch
                        )
                        return
                    }
                }
                val b = region.bounds
                val insetRect = RectF(
                    b.left + b.width() * 0.015f,
                    b.top + b.height() * 0.04f,
                    b.right - b.width() * 0.015f,
                    b.bottom - b.height() * 0.01f
                )
                val targetRect = if (insetRect.width() >= 8f && insetRect.height() >= 8f) insetRect else b
                val anatomical = buildAnatomicalFaceContourPoints(
                    bounds = targetRect,
                    headEulerAngleZ = region.headEulerAngleZ
                )
                drawFeatheredFaceContourPath(
                    canvas = canvas,
                    contour = anatomical,
                    cx = targetRect.centerX(),
                    cy = targetRect.centerY(),
                    contourW = targetRect.width(),
                    contourH = targetRect.height(),
                    outerScale = 1.04f,
                    featherRatio = 0.14f,
                    solidCoreFloor = 0.90f,
                    scratch = scratch
                )
            }
            FaceMaskShape.PERIPHERAL_FACE_SOFT, FaceMaskShape.STANDARD_CONTOUR -> {
                val isPeripheral = faceMaskShape == FaceMaskShape.PERIPHERAL_FACE_SOFT
                val contour = region.faceContour
                if (contour.size >= 10) {
                    var minX = Float.MAX_VALUE
                    var maxX = -Float.MAX_VALUE
                    var minY = Float.MAX_VALUE
                    var maxY = -Float.MAX_VALUE
                    for (pt in contour) {
                        if (pt.x < minX) minX = pt.x
                        if (pt.x > maxX) maxX = pt.x
                        if (pt.y < minY) minY = pt.y
                        if (pt.y > maxY) maxY = pt.y
                    }
                    val subRect = RectF(minX, minY, maxX, maxY)
                    if (isFullFaceBoundsCoverage(subRect, region.bounds)) {
                        val cw = (maxX - minX).coerceAtLeast(region.bounds.width() * 0.72f)
                        val ch = (maxY - minY).coerceAtLeast(region.bounds.height() * 0.76f)
                        val cx = (minX + maxX) * 0.5f
                        val cy = (minY + maxY) * 0.5f
                        drawFeatheredFaceContourPath(
                            canvas = canvas,
                            contour = contour,
                            cx = cx,
                            cy = cy,
                            contourW = cw,
                            contourH = ch,
                            outerScale = if (isPeripheral) 1.15f else 1.04f,
                            featherRatio = if (isPeripheral) 0.20f else 0.21f,
                            scratch = scratch
                        )
                        return
                    }
                }
                val fallbackRect = region.bounds
                val anatomical = buildAnatomicalFaceContourPoints(
                    bounds = fallbackRect,
                    headEulerAngleZ = region.headEulerAngleZ
                )
                drawFeatheredFaceContourPath(
                    canvas = canvas,
                    contour = anatomical,
                    cx = fallbackRect.centerX(),
                    cy = fallbackRect.centerY(),
                    contourW = fallbackRect.width(),
                    contourH = fallbackRect.height(),
                    outerScale = if (isPeripheral) 1.12f else 1.00f,
                    featherRatio = if (isPeripheral) 0.20f else 0.21f,
                    scratch = scratch
                )
            }
        }
    }

    private fun drawSquareBoxMask(
        canvas: Canvas,
        bounds: RectF,
        scratch: FeatheredDrawScratch
    ) {
        val w = bounds.width().coerceAtLeast(8f)
        val h = bounds.height().coerceAtLeast(8f)
        val makeSquare = h <= w * 1.48f
        val hw = if (makeSquare) max(w, h) * 0.5f else w * 0.5f
        val hh = if (makeSquare) max(w, h) * 0.5f else h * 0.5f
        drawFeatheredRoundedRect(
            canvas = canvas,
            cx = bounds.centerX(),
            cy = bounds.centerY(),
            halfW = hw,
            halfH = hh,
            angleDeg = 0f,
            scratch = scratch,
            featherRatio = 0.08f,
            cornerRatio = 0.10f
        )
    }

    private fun drawFeatheredFaceContourPath(
        canvas: Canvas,
        contour: List<PointF>,
        cx: Float,
        cy: Float,
        contourW: Float,
        contourH: Float,
        outerScale: Float,
        scratch: FeatheredDrawScratch,
        featherRatio: Float = 0.21f,
        solidCoreFloor: Float = 0.78f
    ) {
        if (contour.size < 6) return
        val effW = (contourW * outerScale).coerceAtLeast(6f)
        val effH = (contourH * outerScale).coerceAtLeast(6f)
        val minorRadius = (min(effW, effH) * 0.5f).coerceAtLeast(3f)
        val featherPx = (minorRadius * featherRatio).coerceIn(3f, 50f)
        val minInner = (solidCoreFloor + 0.04f).coerceAtMost(0.96f)
        val innerScaleFactor = ((minorRadius - featherPx * 0.75f) / minorRadius).coerceIn(minInner, 0.96f)
        val deepMax = (innerScaleFactor * 0.96f).coerceAtMost(0.94f)
        val deepMin = (solidCoreFloor * 0.95f).coerceAtMost(deepMax)
        val deepScaleFactor = ((minorRadius - featherPx * 1.15f) / minorRadius).coerceIn(deepMin, deepMax)

        buildSmoothClosedContourPath(
            points = contour,
            centerX = cx,
            centerY = cy,
            scaleX = outerScale,
            scaleY = outerScale,
            outPath = scratch.outerPath
        )
        buildSmoothClosedContourPath(
            points = contour,
            centerX = cx,
            centerY = cy,
            scaleX = outerScale * innerScaleFactor,
            scaleY = outerScale * innerScaleFactor,
            outPath = scratch.innerPath
        )
        buildSmoothClosedContourPath(
            points = contour,
            centerX = cx,
            centerY = cy,
            scaleX = outerScale * deepScaleFactor,
            scaleY = outerScale * deepScaleFactor,
            outPath = scratch.deepPath
        )

        val paint = scratch.paint
        paint.shader = null
        paint.color = Color.WHITE

        canvas.save()
        canvas.clipPath(scratch.outerPath)
        if (featherPx >= 2.5f) {
            paint.maskFilter = BlurMaskFilter(featherPx, BlurMaskFilter.Blur.NORMAL)
            canvas.drawPath(scratch.innerPath, paint)
            val coreSoftPx = (featherPx * 0.32f).coerceIn(1.2f, 5.5f)
            paint.maskFilter = BlurMaskFilter(coreSoftPx, BlurMaskFilter.Blur.NORMAL)
            canvas.drawPath(scratch.deepPath, paint)
            paint.maskFilter = null
        } else {
            paint.maskFilter = null
            canvas.drawPath(scratch.outerPath, paint)
        }
        canvas.restore()
    }

    /**
     * Verifies that a sub-contour or facial-features rect covers the full face bounding box
     * symmetrically (prevents half-face clipping when ML Kit only detects landmarks on one side).
     */
    fun isFullFaceBoundsCoverage(subRect: RectF, fullBounds: RectF): Boolean {
        val fullW = fullBounds.width()
        val fullH = fullBounds.height()
        if (fullW <= 1f || fullH <= 1f) return false
        val coversWidth = subRect.width() >= fullW * 0.72f
        val coversHeight = subRect.height() >= fullH * 0.68f
        val centerDx = abs(subRect.centerX() - fullBounds.centerX())
        val centerDy = abs(subRect.centerY() - fullBounds.centerY())
        return coversWidth && coversHeight && centerDx <= fullW * 0.18f && centerDy <= fullH * 0.20f
    }

    /**
     * Computes safe Zero-Leak carve rectangles for rejected subjects that NEVER overlap or slice
     * vertically into any matched face/body bounding box.
     */
    fun computeSafeZeroLeakCarveRects(
        rejectedBounds: List<RectF>,
        matchedBounds: List<RectF>,
        canvasWidth: Float,
        canvasHeight: Float,
        isBodyMode: Boolean
    ): List<RectF> {
        if (rejectedBounds.isEmpty() || canvasWidth <= 1f || canvasHeight <= 1f) return emptyList()
        val out = ArrayList<RectF>(rejectedBounds.size)
        for (rej in rejectedBounds) {
            val rejArea = (rej.width() * rej.height()).coerceAtLeast(1f)
            // Skip duplicate/overlapping detections belonging to a matched subject (prevents half-face cut!)
            val duplicatesMatchedSubject = matchedBounds.any { acc ->
                val interL = max(rej.left, acc.left)
                val interT = max(rej.top, acc.top)
                val interR = min(rej.right, acc.right)
                val interB = min(rej.bottom, acc.bottom)
                val interArea = if (interR > interL && interB > interT) {
                    (interR - interL) * (interB - interT)
                } else {
                    0f
                }
                val accArea = (acc.width() * acc.height()).coerceAtLeast(1f)
                val overlapRatio = interArea / min(rejArea, accArea)
                overlapRatio >= 0.20f ||
                    acc.contains(rej.centerX(), rej.centerY()) ||
                    rej.contains(acc.centerX(), acc.centerY())
            }
            if (duplicatesMatchedSubject) continue

            var carveL = (rej.left - rej.width() * 0.06f).coerceIn(0f, canvasWidth)
            var carveR = (rej.right + rej.width() * 0.06f).coerceIn(carveL, canvasWidth)
            val carveT = (rej.top - rej.height() * 0.06f).coerceIn(0f, canvasHeight)
            val carveB = if (isBodyMode) {
                canvasHeight
            } else {
                (rej.bottom + rej.height() * 0.06f).coerceIn(carveT, canvasHeight)
            }
            if (isBodyMode) {
                val colPad = max(rej.width() * 0.28f, canvasWidth * 0.015f)
                carveL = (rej.left - colPad).coerceIn(0f, canvasWidth)
                carveR = (rej.right + colPad).coerceIn(carveL, canvasWidth)
            }

            // Strictly protect every matched subject's FULL bounding box + safe margin
            for (acc in matchedBounds) {
                val sameRow = acc.bottom >= carveT - rej.height() * 0.35f &&
                    acc.top <= carveB + rej.height() * 0.35f
                if (!sameRow && !isBodyMode) continue
                val protectPad = acc.width() * 0.08f
                val accLeft = acc.left - protectPad
                val accRight = acc.right + protectPad
                if (acc.centerX() < rej.centerX()) {
                    carveL = max(carveL, accRight)
                } else if (acc.centerX() > rej.centerX()) {
                    carveR = min(carveR, accLeft)
                }
            }
            if (carveR > carveL + 4f && carveB > carveT + 4f) {
                out.add(RectF(carveL, carveT, carveR, carveB))
            }
        }
        return out
    }

    /**
     * Builds a C1-continuous closed quadratic Bezier spline tracing the exact contour points
     * scaled smoothly around (centerX, centerY).
     */
    fun buildSmoothClosedContourPath(
        points: List<PointF>,
        centerX: Float,
        centerY: Float,
        scaleX: Float,
        scaleY: Float = scaleX,
        outPath: Path
    ) {
        outPath.reset()
        val n = points.size
        if (n < 3) return
        val last = points[n - 1]
        val first = points[0]
        val lastX = centerX + (last.x - centerX) * scaleX
        val lastY = centerY + (last.y - centerY) * scaleY
        val firstX = centerX + (first.x - centerX) * scaleX
        val firstY = centerY + (first.y - centerY) * scaleY
        outPath.moveTo((lastX + firstX) * 0.5f, (lastY + firstY) * 0.5f)

        for (i in 0 until n) {
            val curr = points[i]
            val next = points[(i + 1) % n]
            val cxPt = centerX + (curr.x - centerX) * scaleX
            val cyPt = centerY + (curr.y - centerY) * scaleY
            val nxPt = centerX + (next.x - centerX) * scaleX
            val nyPt = centerY + (next.y - centerY) * scaleY
            outPath.quadTo(cxPt, cyPt, (cxPt + nxPt) * 0.5f, (cyPt + nyPt) * 0.5f)
        }
        outPath.close()
    }

    /**
     * Constructs an anatomical face contour (arched forehead -> cheekbones -> tapered jawline -> curved chin)
     * when ML Kit contour points are unavailable on distant or fast-tracked frames.
     */
    fun buildAnatomicalFaceContourPoints(
        bounds: RectF,
        headEulerAngleZ: Float = 0f
    ): List<PointF> {
        val cx = bounds.centerX()
        val cy = bounds.centerY()
        val hw = (bounds.width() * 0.48f).coerceAtLeast(4f)
        val hh = (bounds.height() * 0.48f).coerceAtLeast(5f)
        // Ordered clockwise from forehead top center -> right cheek -> chin -> left cheek
        val normOffsets = arrayOf(
            0.00f to -1.00f,  // forehead top center
            0.46f to -0.92f,  // right forehead arch
            0.80f to -0.68f,  // right temple
            0.96f to -0.30f,  // right upper cheekbone
            0.98f to 0.08f,   // right mid cheek
            0.86f to 0.44f,   // right jaw angle
            0.60f to 0.76f,   // right lower jawline
            0.28f to 0.96f,   // right chin taper
            0.00f to 1.00f,   // chin tip
            -0.28f to 0.96f,  // left chin taper
            -0.60f to 0.76f,  // left lower jawline
            -0.86f to 0.44f,  // left jaw angle
            -0.98f to 0.08f,  // left mid cheek
            -0.96f to -0.30f, // left upper cheekbone
            -0.80f to -0.68f, // left temple
            -0.46f to -0.92f  // left forehead arch
        )
        val rad = Math.toRadians(headEulerAngleZ.toDouble())
        val cosA = kotlin.math.cos(rad).toFloat()
        val sinA = kotlin.math.sin(rad).toFloat()
        return normOffsets.map { (ox, oy) ->
            val lx = ox * hw
            val ly = oy * hh
            if (headEulerAngleZ == 0f) {
                PointF(cx + lx, cy + ly)
            } else {
                PointF(cx + lx * cosA - ly * sinA, cy + lx * sinA + ly * cosA)
            }
        }
    }

    /**
     * Renders a single smooth, C1-continuous feathered rounded rectangle with dense core coverage
     * and zero sharp square corners or outer ring bleed.
     */
    private fun drawFeatheredRoundedRect(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        halfW: Float,
        halfH: Float,
        angleDeg: Float = 0f,
        scratch: FeatheredDrawScratch = FeatheredDrawScratch(),
        featherRatio: Float = 0.20f,
        cornerRatio: Float = 0.44f
    ) {
        val safeHw = halfW.coerceAtLeast(4f)
        val safeHh = halfH.coerceAtLeast(4f)
        val minor = min(safeHw, safeHh)
        val cr = (minor * cornerRatio.coerceIn(0.06f, 0.85f)).coerceAtLeast(2f)
        val feather = (minor * featherRatio.coerceIn(0.06f, 0.30f)).coerceAtMost(cr * 0.82f).coerceAtLeast(1f)
        val innerW = (safeHw - cr).coerceAtLeast(0f)
        val innerH = (safeHh - cr).coerceAtLeast(0f)

        val solidRatio = ((cr - feather) / cr).coerceIn(0.15f, 0.88f)
        val mid1 = solidRatio + (1f - solidRatio) * 0.45f
        val mid2 = solidRatio + (1f - solidRatio) * 0.78f

        scratch.clipPath.reset()
        scratch.roundRect.set(-safeHw, -safeHh, safeHw, safeHh)
        scratch.clipPath.addRoundRect(scratch.roundRect, cr, cr, Path.Direction.CW)

        val paint = scratch.paint
        paint.shader = null

        canvas.save()
        canvas.translate(cx, cy)
        if (angleDeg != 0f) {
            canvas.rotate(angleDeg)
        }
        canvas.clipPath(scratch.clipPath)

        // 1. Solid core
        if (innerW > 0.2f && innerH > 0.2f) {
            paint.shader = null
            paint.color = Color.WHITE
            canvas.drawRect(-innerW, -innerH, innerW, innerH, paint)
        }

        val edgeColorsInward = scratch.edgeColorsInward
        val edgeStopsInward = scratch.edgeStopsInward
        edgeStopsInward[0] = 0f
        edgeStopsInward[1] = 1f - mid2
        edgeStopsInward[2] = 1f - mid1
        edgeStopsInward[3] = 1f - solidRatio

        val edgeColorsOutward = scratch.edgeColorsOutward
        val edgeStopsOutward = scratch.edgeStopsOutward
        edgeStopsOutward[0] = solidRatio
        edgeStopsOutward[1] = mid1
        edgeStopsOutward[2] = mid2
        edgeStopsOutward[3] = 1f

        // 2. Straight feathered edges
        if (innerW > 0.2f) {
            paint.shader = LinearGradient(0f, -safeHh, 0f, -innerH, edgeColorsInward, edgeStopsInward, Shader.TileMode.CLAMP)
            canvas.drawRect(-innerW, -safeHh, innerW, -innerH, paint)

            paint.shader = LinearGradient(0f, innerH, 0f, safeHh, edgeColorsOutward, edgeStopsOutward, Shader.TileMode.CLAMP)
            canvas.drawRect(-innerW, innerH, innerW, safeHh, paint)
        }
        if (innerH > 0.2f) {
            paint.shader = LinearGradient(-safeHw, 0f, -innerW, 0f, edgeColorsInward, edgeStopsInward, Shader.TileMode.CLAMP)
            canvas.drawRect(-safeHw, -innerH, -innerW, innerH, paint)

            paint.shader = LinearGradient(innerW, 0f, safeHw, 0f, edgeColorsOutward, edgeStopsOutward, Shader.TileMode.CLAMP)
            canvas.drawRect(innerW, -innerH, safeHw, innerH, paint)
        }

        // 3. Four C1-matched rounded corners
        val cornerColors = scratch.cornerColors
        val cornerStops = scratch.cornerStops
        cornerStops[0] = 0f
        cornerStops[1] = solidRatio
        cornerStops[2] = mid1
        cornerStops[3] = mid2
        cornerStops[4] = 1f

        paint.shader = RadialGradient(-innerW, -innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
        canvas.drawRect(-safeHw, -safeHh, -innerW, -innerH, paint)

        paint.shader = RadialGradient(innerW, -innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
        canvas.drawRect(innerW, -safeHh, safeHw, -innerH, paint)

        paint.shader = RadialGradient(-innerW, innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
        canvas.drawRect(-safeHw, innerH, -innerW, safeHh, paint)

        paint.shader = RadialGradient(innerW, innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
        canvas.drawRect(innerW, innerH, safeHw, safeHh, paint)

        canvas.restore()
    }

    private fun applyGrayscaleInPlace(bitmap: Bitmap, pool: RenderBufferPool = acquirePool()) {
        val w = bitmap.width
        val h = bitmap.height
        val count = w * h
        if (w <= 0 || h <= 0) return
        val pixels = pool.acquireGrayPixels(count)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        for (i in 0 until count) {
            val c = pixels[i]
            val a = (c ushr 24) and 0xFF
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            val lum = ((r * 30 + g * 59 + b * 11) / 100).coerceIn(0, 255)
            pixels[i] = (a shl 24) or (lum shl 16) or (lum shl 8) or lum
        }
        bitmap.setPixels(pixels, 0, w, 0, 0, w, h)
    }

    private fun createHeavyGaussianBlur(
        source: Bitmap,
        intensity: Float,
        grayscale: Boolean = false,
        referenceGaussianStyle: Boolean = true
    ): Bitmap {
        val pool = acquirePool()
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val srcW = source.width.coerceAtLeast(1)
        val srcH = source.height.coerceAtLeast(1)
        val finalSmall = createBlurredWorkingBitmap(
            source = source,
            intensity = intensity,
            grayscale = grayscale,
            referenceGaussianStyle = referenceGaussianStyle,
            pool = pool
        )

        val upscaled = if (finalSmall.width == srcW && finalSmall.height == srcH) {
            finalSmall.copy(Bitmap.Config.ARGB_8888, true)
        } else {
            Bitmap.createScaledBitmap(finalSmall, srcW, srcH, true)
        }

        val mutableResult = if (upscaled.isMutable) upscaled else upscaled.copy(Bitmap.Config.ARGB_8888, true).also {
            upscaled.recycle()
        }
        if (!referenceGaussianStyle) {
            val veilAlpha = (20f + norm * 52f).roundToInt().coerceIn(20, 72)
            val veilCanvas = Canvas(mutableResult)
            if (grayscale) {
                veilCanvas.drawColor(Color.argb(veilAlpha, 34, 34, 34))
            } else {
                veilCanvas.drawColor(Color.argb(veilAlpha, 22, 30, 34))
            }
        }
        return mutableResult
    }

    private fun createBlurredWorkingBitmap(
        source: Bitmap,
        intensity: Float,
        grayscale: Boolean,
        referenceGaussianStyle: Boolean,
        pool: RenderBufferPool = acquirePool()
    ): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val srcW = source.width.coerceAtLeast(1)
        val srcH = source.height.coerceAtLeast(1)
        val baseMinor = min(srcW, srcH).toFloat()

        val downscaleFactor = if (referenceGaussianStyle) {
            (0.42f - norm * 0.22f).coerceIn(0.20f, 0.42f)
        } else {
            (0.34f - norm * 0.16f).coerceIn(0.18f, 0.34f)
        }
        val minWorkingDim = min(min(srcW, srcH), 56).toFloat()
        val maxWorkingCap = if (referenceGaussianStyle) {
            (180f - norm * 46f).coerceIn(minWorkingDim, 180f)
        } else {
            180f
        }
        val targetMinor = (baseMinor * downscaleFactor).coerceIn(minWorkingDim, maxWorkingCap)
        val workRatio = (targetMinor / baseMinor).coerceIn(0.05f, 1.0f)

        val smallW = max(min(srcW, 56), (srcW * workRatio).roundToInt()).coerceAtMost(srcW)
        val smallH = max(min(srcH, 56), (srcH * workRatio).roundToInt()).coerceAtMost(srcH)

        val stage1 = if (max(srcW, srcH) > 280 && workRatio < 0.50f) {
            val midW = max(smallW, (srcW * 0.55f).roundToInt())
            val midH = max(smallH, (srcH * 0.55f).roundToInt())
            pool.obtainStage1Scaled(source, midW, midH)
        } else {
            source
        }

        val small = pool.obtainSmallScaled(stage1, smallW, smallH)

        val smallMinor = min(smallW, smallH).toFloat()
        val radiusFraction = if (referenceGaussianStyle) {
            0.036f + norm * 0.064f
        } else {
            0.048f + norm * 0.072f
        }
        val passRadius = (smallMinor * radiusFraction).roundToInt().coerceIn(2, 20)

        stackBlurInPlace(small, passRadius, pool)
        stackBlurInPlace(small, max(2, (passRadius * 0.75f).roundToInt()), pool)
        if (norm >= 0.40f) {
            stackBlurInPlace(small, max(2, (passRadius * 0.55f).roundToInt()), pool)
        }

        if (grayscale) {
            applyGrayscaleInPlace(small, pool)
        }
        return small
    }

    /**
     * Renders a true optical Gaussian + Directional Horizontal Motion Blur layer for eye blurring:
     * runs the 9-tap directional smear at compact working resolution before bilinear upscaling so
     * real-time eye tracking stays zero-stutter while preserving warm natural skin tones.
     */
    private fun createEyeBarSmudgeLayer(
        source: Bitmap,
        intensity: Float,
        grayscale: Boolean = false
    ): Bitmap {
        val pool = acquirePool()
        val srcW = source.width.coerceAtLeast(1)
        val srcH = source.height.coerceAtLeast(1)
        val clampedIntensity = intensity.coerceAtLeast(0.84f)
        val norm = ((clampedIntensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)

        val smallWork = createBlurredWorkingBitmap(
            source = source,
            intensity = clampedIntensity,
            grayscale = grayscale,
            referenceGaussianStyle = true,
            pool = pool
        )
        val workTargetW = if (max(srcW, srcH) <= 260) srcW else max(smallWork.width, min(srcW, (srcW * 0.45f).roundToInt()))
        val workTargetH = if (max(srcW, srcH) <= 260) srcH else max(smallWork.height, min(srcH, (srcH * 0.45f).roundToInt()))
        val work = if (smallWork.width == workTargetW && smallWork.height == workTargetH) {
            smallWork
        } else {
            pool.obtainEyeWorkScaled(smallWork, workTargetW, workTargetH)
        }

        val w = work.width.coerceAtLeast(1)
        val h = work.height.coerceAtLeast(1)
        val count = w * h
        val pixels = pool.acquireEyePixels(count)
        work.getPixels(pixels, 0, w, 0, 0, w, h)
        val blurred = pool.acquireEyeBlurredPixels(count)
        val maxStepPx = (w * (0.028f + norm * 0.032f)).roundToInt().coerceIn(3, 28)
        val step1 = (maxStepPx * 0.25f).roundToInt().coerceAtLeast(1)
        val step2 = (maxStepPx * 0.50f).roundToInt().coerceAtLeast(step1 + 1)
        val step3 = (maxStepPx * 0.75f).roundToInt().coerceAtLeast(step2 + 1)
        val step4 = maxStepPx

        for (y in 0 until h) {
            val rowOffset = y * w
            val rowAbove = ((y - 1).coerceAtLeast(0)) * w
            val rowBelow = ((y + 1).coerceAtMost(h - 1)) * w
            for (x in 0 until w) {
                val c0 = pixels[rowOffset + x]
                val xm1 = pixels[rowOffset + (x - step1).coerceAtLeast(0)]
                val xp1 = pixels[rowOffset + (x + step1).coerceAtMost(w - 1)]
                val xm2 = pixels[rowOffset + (x - step2).coerceAtLeast(0)]
                val xp2 = pixels[rowOffset + (x + step2).coerceAtMost(w - 1)]
                val xm3 = pixels[rowOffset + (x - step3).coerceAtLeast(0)]
                val xp3 = pixels[rowOffset + (x + step3).coerceAtMost(w - 1)]
                val xm4 = pixels[rowOffset + (x - step4).coerceAtLeast(0)]
                val xp4 = pixels[rowOffset + (x + step4).coerceAtMost(w - 1)]
                val yu = pixels[rowAbove + x]
                val yd = pixels[rowBelow + x]

                val r = (((c0 ushr 16) and 0xFF) * 18 +
                    ((xm1 ushr 16) and 0xFF) * 14 + ((xp1 ushr 16) and 0xFF) * 14 +
                    ((xm2 ushr 16) and 0xFF) * 11 + ((xp2 ushr 16) and 0xFF) * 11 +
                    ((xm3 ushr 16) and 0xFF) * 7 + ((xp3 ushr 16) and 0xFF) * 7 +
                    ((xm4 ushr 16) and 0xFF) * 4 + ((xp4 ushr 16) and 0xFF) * 4 +
                    ((yu ushr 16) and 0xFF) * 5 + ((yd ushr 16) and 0xFF) * 5) / 100
                val g = (((c0 ushr 8) and 0xFF) * 18 +
                    ((xm1 ushr 8) and 0xFF) * 14 + ((xp1 ushr 8) and 0xFF) * 14 +
                    ((xm2 ushr 8) and 0xFF) * 11 + ((xp2 ushr 8) and 0xFF) * 11 +
                    ((xm3 ushr 8) and 0xFF) * 7 + ((xp3 ushr 8) and 0xFF) * 7 +
                    ((xm4 ushr 8) and 0xFF) * 4 + ((xp4 ushr 8) and 0xFF) * 4 +
                    ((yu ushr 8) and 0xFF) * 5 + ((yd ushr 8) and 0xFF) * 5) / 100
                val b = ((c0 and 0xFF) * 18 +
                    (xm1 and 0xFF) * 14 + (xp1 and 0xFF) * 14 +
                    (xm2 and 0xFF) * 11 + (xp2 and 0xFF) * 11 +
                    (xm3 and 0xFF) * 7 + (xp3 and 0xFF) * 7 +
                    (xm4 and 0xFF) * 4 + (xp4 and 0xFF) * 4 +
                    (yu and 0xFF) * 5 + (yd and 0xFF) * 5) / 100

                blurred[rowOffset + x] = (0xFF shl 24) or
                    (r.coerceIn(0, 255) shl 16) or
                    (g.coerceIn(0, 255) shl 8) or
                    b.coerceIn(0, 255)
            }
        }
        work.setPixels(blurred, 0, w, 0, 0, w, h)
        if (w == srcW && h == srcH) {
            return work.copy(Bitmap.Config.ARGB_8888, true)
        }
        return Bitmap.createScaledBitmap(work, srcW, srcH, true)
    }

    private fun createPixelatedBitmap(source: Bitmap, intensity: Float, grayscale: Boolean = false): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val blockDivisor = (12f + norm * 38f).roundToInt().coerceIn(12, 50)
        val smallW = max(6, source.width / blockDivisor)
        val smallH = max(6, source.height / blockDivisor)
        val tiny = Bitmap.createScaledBitmap(source, smallW, smallH, true)
        val preparedTiny = if (grayscale) {
            val mut = if (tiny.isMutable) tiny else tiny.copy(Bitmap.Config.ARGB_8888, true).also { tiny.recycle() }
            applyGrayscaleInPlace(mut)
            mut
        } else {
            tiny
        }
        val pixelated = Bitmap.createScaledBitmap(preparedTiny, source.width, source.height, false)
        if (pixelated !== preparedTiny) {
            preparedTiny.recycle()
        }
        return pixelated
    }

    private fun createSolidBlackLayer(width: Int, height: Int, intensity: Float): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val alpha = (232f + norm * 23f).roundToInt().coerceIn(232, 255)
        val layer = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        Canvas(layer).drawColor(Color.argb(alpha, 8, 10, 12))
        return layer
    }

    private fun createSolidGrayLayer(width: Int, height: Int, intensity: Float): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val alpha = (224f + norm * 31f).roundToInt().coerceIn(224, 255)
        val layer = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        Canvas(layer).drawColor(Color.argb(alpha, 108, 114, 120))
        return layer
    }

    private fun createFrostedShieldLayer(width: Int, height: Int, intensity: Float): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val alpha = (218f + norm * 37f).roundToInt().coerceIn(218, 255)
        val layer = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(layer)
        canvas.drawColor(Color.argb(alpha, 24, 32, 36))
        return layer
    }

    private fun stackBlurInPlace(bitmap: Bitmap, radius: Int, pool: RenderBufferPool) {
        if (radius < 1 || bitmap.width < 1 || bitmap.height < 1 || !bitmap.isMutable) return
        val w = bitmap.width
        val h = bitmap.height
        val wh = w * h
        val pix = pool.acquireStackPix(wh)
        bitmap.getPixels(pix, 0, w, 0, 0, w, h)

        val wm = w - 1
        val hm = h - 1
        val div = radius + radius + 1

        val r = pool.acquireStackR(wh)
        val g = pool.acquireStackG(wh)
        val b = pool.acquireStackB(wh)
        var rsum: Int
        var gsum: Int
        var bsum: Int
        var x: Int
        var y: Int
        var i: Int
        var p: Int
        var yp: Int
        var yi: Int
        var yw: Int
        val vmin = pool.acquireStackVmin(max(w, h))

        var divsum = (div + 1) shr 1
        divsum *= divsum
        val dv = pool.acquireStackDv(divsum)

        yi = 0
        yw = 0

        val stack = pool.acquireStackMatrix(div)
        var stackpointer: Int
        var stackstart: Int
        var sir: IntArray
        var rbs: Int
        val r1 = radius + 1
        var routsum: Int
        var goutsum: Int
        var boutsum: Int
        var rinsum: Int
        var ginsum: Int
        var binsum: Int

        y = 0
        while (y < h) {
            bsum = 0
            gsum = 0
            rsum = 0
            boutsum = 0
            goutsum = 0
            routsum = 0
            binsum = 0
            ginsum = 0
            rinsum = 0
            i = -radius
            while (i <= radius) {
                p = pix[yi + min(wm, max(i, 0))]
                sir = stack[i + radius]
                sir[0] = (p and 0xff0000) shr 16
                sir[1] = (p and 0x00ff00) shr 8
                sir[2] = p and 0x0000ff
                rbs = r1 - abs(i)
                rsum += sir[0] * rbs
                gsum += sir[1] * rbs
                bsum += sir[2] * rbs
                if (i > 0) {
                    rinsum += sir[0]
                    ginsum += sir[1]
                    binsum += sir[2]
                } else {
                    routsum += sir[0]
                    goutsum += sir[1]
                    boutsum += sir[2]
                }
                i++
            }
            stackpointer = radius

            x = 0
            while (x < w) {
                r[yi] = dv[rsum]
                g[yi] = dv[gsum]
                b[yi] = dv[bsum]

                rsum -= routsum
                gsum -= goutsum
                bsum -= boutsum

                stackstart = stackpointer - radius + div
                sir = stack[stackstart % div]

                routsum -= sir[0]
                goutsum -= sir[1]
                boutsum -= sir[2]

                if (y == 0) {
                    vmin[x] = min(x + radius + 1, wm)
                }
                p = pix[yw + vmin[x]]

                sir[0] = (p and 0xff0000) shr 16
                sir[1] = (p and 0x00ff00) shr 8
                sir[2] = p and 0x0000ff

                rinsum += sir[0]
                ginsum += sir[1]
                binsum += sir[2]

                rsum += rinsum
                gsum += ginsum
                bsum += binsum

                stackpointer = (stackpointer + 1) % div
                sir = stack[stackpointer % div]

                routsum += sir[0]
                goutsum += sir[1]
                boutsum += sir[2]

                rinsum -= sir[0]
                ginsum -= sir[1]
                binsum -= sir[2]

                yi++
                x++
            }
            yw += w
            y++
        }

        x = 0
        while (x < w) {
            bsum = 0
            gsum = 0
            rsum = 0
            boutsum = 0
            goutsum = 0
            routsum = 0
            binsum = 0
            ginsum = 0
            rinsum = 0
            yp = -radius * w
            i = -radius
            while (i <= radius) {
                yi = max(0, yp) + x
                sir = stack[i + radius]
                sir[0] = r[yi]
                sir[1] = g[yi]
                sir[2] = b[yi]
                rbs = r1 - abs(i)
                rsum += r[yi] * rbs
                gsum += g[yi] * rbs
                bsum += b[yi] * rbs
                if (i > 0) {
                    rinsum += sir[0]
                    ginsum += sir[1]
                    binsum += sir[2]
                } else {
                    routsum += sir[0]
                    goutsum += sir[1]
                    boutsum += sir[2]
                }
                if (i < hm) {
                    yp += w
                }
                i++
            }
            yi = x
            stackpointer = radius
            y = 0
            while (y < h) {
                pix[yi] = (-0x1000000 and pix[yi]) or (dv[rsum] shl 16) or (dv[gsum] shl 8) or dv[bsum]
                rsum -= routsum
                gsum -= goutsum
                bsum -= boutsum

                stackstart = stackpointer - radius + div
                sir = stack[stackstart % div]

                routsum -= sir[0]
                goutsum -= sir[1]
                boutsum -= sir[2]

                if (x == 0) {
                    vmin[y] = min(y + r1, hm) * w
                }
                p = x + vmin[y]

                sir[0] = r[p]
                sir[1] = g[p]
                sir[2] = b[p]

                rinsum += sir[0]
                ginsum += sir[1]
                binsum += sir[2]

                rsum += rinsum
                gsum += ginsum
                bsum += binsum

                stackpointer = (stackpointer + 1) % div
                sir = stack[stackpointer]

                routsum += sir[0]
                goutsum += sir[1]
                boutsum += sir[2]

                rinsum -= sir[0]
                ginsum -= sir[1]
                binsum -= sir[2]

                yi += w
                y++
            }
            x++
        }

        bitmap.setPixels(pix, 0, w, 0, 0, w, h)
    }

    private fun drawTrackingLockIndicatorsForDetection(
        canvas: Canvas,
        width: Int,
        height: Int,
        detection: DetectionMaskResult,
        target: BlurTarget,
        eyeBarSpecs: List<EyeBarSpec>?,
        strictLockedEligibleOnly: Boolean
    ) {
        val eligibleRegions = if (strictLockedEligibleOnly) {
            StrictPersonFilterEngine.filterStrictlyLockedEligible(detection.faceRegions)
        } else {
            detection.faceRegions.filter { it.isLockedEligible }
        }
        // Strict Zero-Leak: never draw lock brackets or badges unless locked eligible target exists
        if (eligibleRegions.isEmpty()) return

        if (target == BlurTarget.EYES_ONLY && !eyeBarSpecs.isNullOrEmpty()) {
            for (spec in eyeBarSpecs) {
                val eyeRect = RectF(
                    spec.cx - spec.coreHalfW,
                    spec.cy - spec.halfH,
                    spec.cx + spec.coreHalfW,
                    spec.cy + spec.halfH
                )
                drawTrackingLockIndicator(
                    canvas = canvas,
                    rect = eyeRect,
                    angleDeg = spec.angleDeg,
                    isLockedEligible = true,
                    showBadge = false
                )
            }
            return
        }

        val wF = width.toFloat()
        val hF = height.toFloat()
        val pxRect = RectF()
        for (region in eligibleRegions) {
            if (!region.isLockedEligible) continue
            pxRect.set(
                region.bounds.left.coerceIn(0f, wF),
                region.bounds.top.coerceIn(0f, hF),
                region.bounds.right.coerceIn(0f, wF),
                region.bounds.bottom.coerceIn(0f, hF)
            )
            val rot = if (target == BlurTarget.FULL_FACE || target == BlurTarget.EYES_ONLY) {
                region.headEulerAngleZ
            } else {
                0f
            }
            drawTrackingLockIndicator(
                canvas = canvas,
                rect = pxRect,
                angleDeg = rot,
                isLockedEligible = region.isLockedEligible,
                showBadge = target != BlurTarget.EYES_ONLY && pxRect.width() >= 68f
            )
        }
    }

    /**
     * Draws a light, sleek emerald tracking lock bracket ring and compact Arabic status pill
     * strictly for locked eligible targets. Zero-Leak: returns immediately if !isLockedEligible.
     */
    fun drawTrackingLockIndicator(
        canvas: Canvas,
        rect: RectF,
        angleDeg: Float,
        isLockedEligible: Boolean,
        showBadge: Boolean = true,
        label: String = "قفل ذكي"
    ) {
        if (!isLockedEligible || rect.width() < 8f || rect.height() < 8f) return

        val w = rect.width()
        val h = rect.height()
        val minDim = min(w, h)
        val strokeW = (minDim * 0.024f).coerceIn(1.8f, 4.0f)
        val cornerLen = (minDim * 0.22f).coerceIn(8f, 26f)
        val inset = strokeW * 0.8f
        val left = rect.left + inset
        val top = rect.top + inset
        val right = rect.right - inset
        val bottom = rect.bottom - inset
        if (right <= left || bottom <= top) return

        val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            strokeWidth = strokeW + 2.0f
            color = Color.argb(115, 5, 46, 43)
        }
        val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            strokeWidth = strokeW
            color = Color.argb(225, 52, 211, 153)
        }

        val cx = rect.centerX()
        val cy = rect.centerY()
        val bracketPath = Path().apply {
            // Top-left
            moveTo(left, top + cornerLen)
            lineTo(left, top)
            lineTo(left + cornerLen, top)
            // Top-right
            moveTo(right - cornerLen, top)
            lineTo(right, top)
            lineTo(right, top + cornerLen)
            // Bottom-right
            moveTo(right, bottom - cornerLen)
            lineTo(right, bottom)
            lineTo(right - cornerLen, bottom)
            // Bottom-left
            moveTo(left + cornerLen, bottom)
            lineTo(left, bottom)
            lineTo(left, bottom - cornerLen)
        }

        canvas.save()
        if (abs(angleDeg) > 0.25f) {
            canvas.rotate(angleDeg, cx, cy)
        }
        canvas.drawPath(bracketPath, haloPaint)
        canvas.drawPath(bracketPath, bracketPaint)
        canvas.restore()

        if (!showBadge || w < 48f) return

        val textSize = (minDim * 0.115f).coerceIn(11f, 18f)
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(245, 236, 253, 245)
            this.textSize = textSize
            isFakeBoldText = true
            textAlign = Paint.Align.LEFT
        }
        val textWidth = textPaint.measureText(label)
        val padH = textSize * 0.62f
        val padV = textSize * 0.34f
        val dotRadius = textSize * 0.22f
        val dotGap = textSize * 0.38f
        val pillW = padH * 2f + dotRadius * 2f + dotGap + textWidth
        val pillH = textSize + padV * 2f

        val pillLeft = (cx - pillW * 0.5f).coerceIn(4f, (canvas.width - pillW - 4f).coerceAtLeast(4f))
        val preferredTop = rect.top - pillH - strokeW * 2.2f
        val pillTop = if (preferredTop >= 4f) {
            preferredTop
        } else {
            (rect.top + strokeW * 2.2f).coerceAtMost((canvas.height - pillH - 4f).coerceAtLeast(4f))
        }
        val pillRect = RectF(pillLeft, pillTop, pillLeft + pillW, pillTop + pillH)
        val pillRadius = pillH * 0.5f

        val pillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(205, 6, 78, 59)
        }
        val pillBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 1.4f
            color = Color.argb(210, 52, 211, 153)
        }
        val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(255, 52, 211, 153)
        }

        canvas.drawRoundRect(pillRect, pillRadius, pillRadius, pillBgPaint)
        canvas.drawRoundRect(pillRect, pillRadius, pillRadius, pillBorderPaint)
        val dotCx = pillLeft + padH + dotRadius
        val dotCy = pillRect.centerY()
        canvas.drawCircle(dotCx, dotCy, dotRadius, dotPaint)

        val fm = textPaint.fontMetrics
        val textBaseline = pillRect.centerY() - (fm.ascent + fm.descent) * 0.5f
        canvas.drawText(label, dotCx + dotRadius + dotGap, textBaseline, textPaint)
    }
}
