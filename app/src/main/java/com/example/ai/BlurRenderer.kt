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
import kotlin.math.sqrt

import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter

object BlurRenderer {

    private class FeatheredDrawScratch {
        val clipPath = Path()
        val outerPath = Path()
        val innerPath = Path()
        val deepPath = Path()
        val roundRect = RectF()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    }

    fun computeBlurRadiusPx(intensity: Float): Float {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        return 28f + norm * 92f
    }

    fun createStyledBackgroundLayer(
        source: Bitmap,
        style: BlurStyle,
        intensity: Float,
        grayscale: Boolean = false,
        referenceGaussianStyle: Boolean = true
    ): Bitmap {
        val safeSource = if (source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, false)
        }
        val layer = when (style) {
            BlurStyle.GAUSSIAN -> createHeavyGaussianBlur(safeSource, intensity, grayscale, referenceGaussianStyle)
            BlurStyle.PIXELATE -> createPixelatedBitmap(safeSource, intensity, grayscale)
            BlurStyle.SOLID_BLACK -> createSolidBlackLayer(safeSource.width, safeSource.height, intensity)
            BlurStyle.SOLID_GRAY -> createSolidGrayLayer(safeSource.width, safeSource.height, intensity)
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
        referenceGaussianStyle: Boolean = true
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
            referenceGaussianStyle = referenceGaussianStyle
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
        referenceGaussianStyle: Boolean = true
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
            referenceGaussianStyle = referenceGaussianStyle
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
        referenceGaussianStyle: Boolean = true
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

        val styledLayer = createStyledBackgroundLayer(safeSource, style, intensity, grayscale, referenceGaussianStyle)
        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions,
            tightFacialFeaturesOnly = tightFacialFeaturesOnly
        )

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
        referenceGaussianStyle: Boolean = true
    ): Bitmap? {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return null
        val hasAnyRegion = hasRenderableTargets(detection, trackedNormalizedRegions)
        if (!hasAnyRegion) return null

        val width = source.width
        val height = source.height

        val ownStyledLayer = precomputedStyledLayer == null
        val styledLayer = precomputedStyledLayer ?: createStyledBackgroundLayer(
            source = source,
            style = style,
            intensity = intensity,
            grayscale = grayscale,
            referenceGaussianStyle = referenceGaussianStyle
        )

        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions,
            tightFacialFeaturesOnly = tightFacialFeaturesOnly
        )

        val pixelCount = width * height
        val styledPixels = IntArray(pixelCount)
        val maskPixels = IntArray(pixelCount)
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

        if (ownStyledLayer) styledLayer.recycle()
        combinedMask.recycle()

        return overlay
    }

    private fun buildSoftAlphaMask(
        width: Int,
        height: Int,
        detection: DetectionMaskResult,
        target: BlurTarget,
        trackedNormalizedRegions: List<RectF>,
        tightFacialFeaturesOnly: Boolean = false
    ): Bitmap {
        val combinedMask = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val maskCanvas = Canvas(combinedMask)
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val scratch = FeatheredDrawScratch()

        val regionsToRender: List<DetectedFaceRegion> = if (detection.faceRegions.isNotEmpty()) {
            detection.faceRegions
        } else {
            detection.faceBounds.map { DetectedFaceRegion(trackingId = null, bounds = it) }
        }

        val maskBmp = detection.maskBitmap?.takeUnless { it.isRecycled }
        val includePersonMask = (target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES) &&
            (regionsToRender.isNotEmpty() ||
                (detection.personCoveragePercent >= 2 && detection.rejectedFaceBounds.isEmpty()))

        if (includePersonMask && maskBmp != null) {
            val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(maskBmp, padRatio = 0.05f)
            if (blobs.isNotEmpty()) {
                for (normBlob in blobs) {
                    val pixelBlob = RectF(
                        (normBlob.left * width).coerceIn(0f, width.toFloat()),
                        (normBlob.top * height).coerceIn(0f, height.toFloat()),
                        (normBlob.right * width).coerceIn(0f, width.toFloat()),
                        (normBlob.bottom * height).coerceIn(0f, height.toFloat())
                    )
                    drawFeatheredRoundedRect(
                        canvas = maskCanvas,
                        cx = pixelBlob.centerX(),
                        cy = pixelBlob.centerY(),
                        halfW = pixelBlob.width() * 0.50f,
                        halfH = pixelBlob.height() * 0.50f,
                        scratch = scratch
                    )
                }
            } else {
                maskCanvas.drawBitmap(
                    maskBmp,
                    null,
                    RectF(0f, 0f, width.toFloat(), height.toFloat()),
                    maskPaint
                )
            }
        }

        when (target) {
            BlurTarget.EYES_ONLY -> {
                for (region in regionsToRender) {
                    drawEyesOnlyMask(maskCanvas, region, scratch)
                }
            }
            BlurTarget.FULL_FACE, BlurTarget.PERSONS_AND_FACES -> {
                for (region in regionsToRender) {
                    drawNaturalFaceContourMask(maskCanvas, region, scratch, tightFacialFeaturesOnly)
                }
            }
            BlurTarget.FULL_PERSON -> {
                if (maskBmp == null) {
                    for (region in regionsToRender) {
                        drawNaturalFaceContourMask(maskCanvas, region, scratch, tightFacialFeaturesOnly)
                    }
                }
            }
        }

        if (detection.limbRegions.isNotEmpty()) {
            for (limb in detection.limbRegions) {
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

        if (trackedNormalizedRegions.isNotEmpty() &&
            regionsToRender.isEmpty() &&
            detection.limbRegions.isEmpty() &&
            (!includePersonMask || maskBmp == null || detection.personCoveragePercent < 2)
        ) {
            for (normRect in trackedNormalizedRegions) {
                val pixelRect = RectF(
                    (normRect.left * width).coerceIn(0f, width.toFloat()),
                    (normRect.top * height).coerceIn(0f, height.toFloat()),
                    (normRect.right * width).coerceIn(0f, width.toFloat()),
                    (normRect.bottom * height).coerceIn(0f, height.toFloat())
                )
                if (target == BlurTarget.EYES_ONLY) {
                    drawProportionalEyePairMask(maskCanvas, pixelRect, angleDeg = 0f, scratch = scratch)
                } else {
                    val anatomical = buildAnatomicalFaceContourPoints(pixelRect)
                    drawFeatheredFaceContourPath(
                        canvas = maskCanvas,
                        contour = anatomical,
                        cx = pixelRect.centerX(),
                        cy = pixelRect.centerY(),
                        contourW = pixelRect.width(),
                        contourH = pixelRect.height(),
                        outerScale = if (tightFacialFeaturesOnly) 0.88f else 0.94f,
                        scratch = scratch
                    )
                }
            }
        }

        return combinedMask
    }

    private fun drawEyesOnlyMask(canvas: Canvas, region: DetectedFaceRegion, scratch: FeatheredDrawScratch) {
        val leftEye = region.leftEyeCenter
        val rightEye = region.rightEyeCenter
        val yawScale = 1f + (abs(region.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)
        if (leftEye != null && rightEye != null) {
            val dx = rightEye.x - leftEye.x
            val dy = rightEye.y - leftEye.y
            val midX = (leftEye.x + rightEye.x) * 0.5f
            val midY = (leftEye.y + rightEye.y) * 0.5f
            val eyeDist = sqrt(dx * dx + dy * dy)
                .coerceAtLeast(region.bounds.width() * 0.34f)
            val halfW = (max(eyeDist * 1.05f, region.bounds.width() * 0.46f) * yawScale).coerceAtLeast(18f)
            val halfH = max(eyeDist * 0.38f, max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f))
                .coerceAtLeast(8f)
            val eyeAngleDeg = if (abs(dx) > 4f) {
                Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                    .coerceIn(-35f, 35f)
            } else {
                region.headEulerAngleZ
            }

            drawFeatheredRoundedRect(canvas, midX, midY, halfW, halfH, eyeAngleDeg, scratch)
        } else if (leftEye != null || rightEye != null) {
            val visibleEye = leftEye ?: rightEye!!
            val halfW = (region.bounds.width() * 0.46f * yawScale).coerceAtLeast(16f)
            val halfH = max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f).coerceAtLeast(8f)
            val shift = if (leftEye != null) region.bounds.width() * 0.14f else -region.bounds.width() * 0.14f
            val centerX = (visibleEye.x + shift).coerceIn(region.bounds.left, region.bounds.right)
            drawFeatheredRoundedRect(canvas, centerX, visibleEye.y, halfW, halfH, region.headEulerAngleZ, scratch)
        } else {
            drawProportionalEyePairMask(canvas, region.bounds, region.headEulerAngleZ, yawScale, scratch)
        }
    }

    private fun drawProportionalEyePairMask(
        canvas: Canvas,
        bounds: RectF,
        angleDeg: Float,
        yawScale: Float = 1f,
        scratch: FeatheredDrawScratch
    ) {
        val w = bounds.width().coerceAtLeast(16f)
        val h = bounds.height().coerceAtLeast(12f)
        val eyeY = bounds.top + h * 0.39f
        val halfW = (w * 0.46f * yawScale).coerceAtLeast(14f)
        val halfH = (h * 0.145f).coerceAtLeast(7f)
        drawFeatheredRoundedRect(canvas, bounds.centerX(), eyeY, halfW, halfH, angleDeg, scratch)
    }

    private fun drawNaturalFaceContourMask(
        canvas: Canvas,
        region: DetectedFaceRegion,
        scratch: FeatheredDrawScratch,
        tightFacialFeaturesOnly: Boolean = false
    ) {
        val contour = region.faceContour
        if (contour.size >= 6) {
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
            val cw = (maxX - minX).coerceAtLeast(region.bounds.width() * 0.72f)
            val ch = (maxY - minY).coerceAtLeast(region.bounds.height() * 0.76f)
            val cx = (minX + maxX) * 0.5f
            val cy = (minY + maxY) * 0.5f
            val outerScale = if (tightFacialFeaturesOnly) 0.955f else 0.975f
            drawFeatheredFaceContourPath(
                canvas = canvas,
                contour = contour,
                cx = cx,
                cy = cy,
                contourW = cw,
                contourH = ch,
                outerScale = outerScale,
                scratch = scratch
            )
            return
        }

        val fallbackRect = if (tightFacialFeaturesOnly &&
            region.facialFeaturesBounds != null &&
            region.facialFeaturesBounds.width() >= 6f &&
            region.facialFeaturesBounds.height() >= 6f
        ) {
            region.facialFeaturesBounds
        } else {
            region.bounds
        }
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
            outerScale = if (tightFacialFeaturesOnly) 0.93f else 0.96f,
            scratch = scratch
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
        scratch: FeatheredDrawScratch
    ) {
        if (contour.size < 6) return
        val effW = (contourW * outerScale).coerceAtLeast(6f)
        val effH = (contourH * outerScale).coerceAtLeast(6f)
        val minorRadius = (min(effW, effH) * 0.5f).coerceAtLeast(3f)
        val featherPx = (minorRadius * 0.24f).coerceIn(2.5f, 26f)
        val innerScaleFactor = ((minorRadius - featherPx) / minorRadius).coerceIn(0.62f, 0.85f)
        val deepScaleFactor = ((minorRadius - featherPx * 1.70f) / minorRadius).coerceIn(0.45f, innerScaleFactor * 0.90f)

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
            paint.maskFilter = null
            canvas.drawPath(scratch.deepPath, paint)
        } else {
            paint.maskFilter = null
            canvas.drawPath(scratch.outerPath, paint)
        }
        canvas.restore()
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
        val cr = (minor * cornerRatio.coerceIn(0.25f, 0.85f)).coerceAtLeast(2f)
        val feather = (minor * featherRatio.coerceIn(0.08f, 0.30f)).coerceAtMost(cr * 0.82f).coerceAtLeast(1f)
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

        val edgeColorsInward = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(118, 255, 255, 255),
            Color.argb(228, 255, 255, 255),
            Color.WHITE
        )
        val edgeStopsInward = floatArrayOf(0f, 1f - mid2, 1f - mid1, 1f - solidRatio)

        val edgeColorsOutward = intArrayOf(
            Color.WHITE,
            Color.argb(228, 255, 255, 255),
            Color.argb(118, 255, 255, 255),
            Color.TRANSPARENT
        )
        val edgeStopsOutward = floatArrayOf(solidRatio, mid1, mid2, 1f)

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
        val cornerColors = intArrayOf(
            Color.WHITE,
            Color.WHITE,
            Color.argb(228, 255, 255, 255),
            Color.argb(118, 255, 255, 255),
            Color.TRANSPARENT
        )
        val cornerStops = floatArrayOf(0f, solidRatio, mid1, mid2, 1f)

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

    private fun applyGrayscaleInPlace(bitmap: Bitmap) {
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        for (i in pixels.indices) {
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
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)

        val preScaleRatio = if (referenceGaussianStyle) 0.48f else 0.42f
        val preScaleW = max(24, (source.width * preScaleRatio).roundToInt())
        val preScaleH = max(24, (source.height * preScaleRatio).roundToInt())
        val stage1 = if (max(source.width, source.height) > 120) {
            Bitmap.createScaledBitmap(source, preScaleW, preScaleH, true)
        } else {
            source
        }

        val finalFactor = if (referenceGaussianStyle) {
            (0.23f - norm * 0.185f).coerceIn(0.045f, 0.23f)
        } else {
            (0.16f - norm * 0.115f).coerceIn(0.045f, 0.16f)
        }
        val smallW = max(12, (source.width * finalFactor).roundToInt())
        val smallH = max(12, (source.height * finalFactor).roundToInt())
        val small = Bitmap.createScaledBitmap(stage1, smallW, smallH, true)
        if (stage1 !== source && stage1 !== small) {
            stage1.recycle()
        }

        val passRadius = if (referenceGaussianStyle) {
            (5f + norm * 17f).roundToInt().coerceIn(5, 22)
        } else {
            (8f + norm * 14f).roundToInt().coerceIn(8, 22)
        }
        val pass1 = stackBlur(small, passRadius)
        if (pass1 !== small) small.recycle()
        val pass2 = stackBlur(pass1, max(4, passRadius - 2))
        if (pass2 !== pass1) pass1.recycle()
        val finalSmall = if (referenceGaussianStyle) {
            val pass3 = stackBlur(pass2, max(3, passRadius - 4))
            if (pass3 !== pass2) pass2.recycle()
            pass3
        } else {
            pass2
        }

        if (grayscale && finalSmall.isMutable) {
            applyGrayscaleInPlace(finalSmall)
        }

        val upscaled = Bitmap.createScaledBitmap(finalSmall, source.width, source.height, true)
        if (upscaled !== finalSmall) {
            finalSmall.recycle()
        }

        val mutableResult = if (upscaled.isMutable) upscaled else upscaled.copy(Bitmap.Config.ARGB_8888, true).also {
            upscaled.recycle()
        }
        if (referenceGaussianStyle) {
            // Subtle luminous frosted-glass veil matching smooth portrait reference blur without darkening skin tones
            val frostAlpha = (6f + norm * 14f).roundToInt().coerceIn(6, 20)
            Canvas(mutableResult).drawColor(Color.argb(frostAlpha, 245, 247, 250))
        } else {
            val veilAlpha = (28f + norm * 78f).roundToInt().coerceIn(28, 106)
            val veilCanvas = Canvas(mutableResult)
            if (grayscale) {
                veilCanvas.drawColor(Color.argb(veilAlpha, 34, 34, 34))
            } else {
                veilCanvas.drawColor(Color.argb(veilAlpha, 22, 30, 34))
            }
        }
        return mutableResult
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

    private fun stackBlur(sentBitmap: Bitmap, radius: Int): Bitmap {
        if (radius < 1 || sentBitmap.width < 1 || sentBitmap.height < 1) return sentBitmap
        val bitmap = sentBitmap.copy(Bitmap.Config.ARGB_8888, true)
        val w = bitmap.width
        val h = bitmap.height
        val pix = IntArray(w * h)
        bitmap.getPixels(pix, 0, w, 0, 0, w, h)

        val wm = w - 1
        val hm = h - 1
        val wh = w * h
        val div = radius + radius + 1

        val r = IntArray(wh)
        val g = IntArray(wh)
        val b = IntArray(wh)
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
        val vmin = IntArray(max(w, h))

        var divsum = (div + 1) shr 1
        divsum *= divsum
        val dv = IntArray(256 * divsum)
        i = 0
        while (i < 256 * divsum) {
            dv[i] = i / divsum
            i++
        }

        yi = 0
        yw = 0

        val stack = Array(div) { IntArray(3) }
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
        return bitmap
    }
}
