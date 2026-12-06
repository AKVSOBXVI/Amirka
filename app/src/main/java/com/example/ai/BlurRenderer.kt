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

        val styledLayer = createStyledBackgroundLayer(safeSource, style, intensity)
        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions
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
        precomputedStyledLayer: Bitmap? = null
    ): Bitmap? {
        val hasAnyRegion = hasRenderableTargets(detection, trackedNormalizedRegions)
        if (!hasAnyRegion) return null

        val width = source.width
        val height = source.height

        val ownStyledLayer = precomputedStyledLayer == null
        val styledLayer = precomputedStyledLayer ?: createStyledBackgroundLayer(source, style, intensity)

        val combinedMask = buildSoftAlphaMask(
            width = width,
            height = height,
            detection = detection,
            target = target,
            trackedNormalizedRegions = trackedNormalizedRegions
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
        trackedNormalizedRegions: List<RectF>
    ): Bitmap {
        val combinedMask = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val maskCanvas = Canvas(combinedMask)
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

        val regionsToRender: List<DetectedFaceRegion> = if (detection.faceRegions.isNotEmpty()) {
            detection.faceRegions
        } else {
            detection.faceBounds.map { DetectedFaceRegion(trackingId = null, bounds = it) }
        }

        val includePersonMask = (target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES) &&
            regionsToRender.isNotEmpty()

        if (includePersonMask && detection.maskBitmap != null) {
            val edgeX = max(3f, width * 0.018f)
            val edgeY = max(3f, height * 0.015f)
            val offsets = arrayOf(
                0f to 0f,
                -edgeX to 0f,
                edgeX to 0f,
                0f to -edgeY,
                0f to edgeY,
                -edgeX * 0.7f to -edgeY * 0.7f,
                edgeX * 0.7f to edgeY * 0.7f
            )
            for ((dx, dy) in offsets) {
                maskCanvas.drawBitmap(
                    detection.maskBitmap,
                    null,
                    RectF(dx, dy, width + dx, height + dy),
                    maskPaint
                )
            }
        }

        when (target) {
            BlurTarget.EYES_ONLY -> {
                for (region in regionsToRender) {
                    drawEyesOnlyMask(maskCanvas, region)
                }
            }
            BlurTarget.FULL_FACE, BlurTarget.PERSONS_AND_FACES -> {
                for (region in regionsToRender) {
                    drawNaturalFaceContourMask(maskCanvas, region)
                }
            }
            BlurTarget.FULL_PERSON -> {
                if (detection.maskBitmap == null) {
                    for (region in regionsToRender) {
                        drawNaturalFaceContourMask(maskCanvas, region)
                    }
                }
            }
        }

        if (trackedNormalizedRegions.isNotEmpty() &&
            regionsToRender.isEmpty() &&
            (!includePersonMask || detection.maskBitmap == null || detection.personCoveragePercent < 2)
        ) {
            for (normRect in trackedNormalizedRegions) {
                val pixelRect = RectF(
                    (normRect.left * width).coerceIn(0f, width.toFloat()),
                    (normRect.top * height).coerceIn(0f, height.toFloat()),
                    (normRect.right * width).coerceIn(0f, width.toFloat()),
                    (normRect.bottom * height).coerceIn(0f, height.toFloat())
                )
                if (target == BlurTarget.EYES_ONLY) {
                    drawProportionalEyePairMask(maskCanvas, pixelRect, angleDeg = 0f)
                } else {
                    drawFeatheredRadialOval(
                        canvas = maskCanvas,
                        cx = pixelRect.centerX(),
                        cy = pixelRect.centerY(),
                        rx = pixelRect.width() * 0.58f,
                        ry = pixelRect.height() * 0.60f
                    )
                }
            }
        }

        return combinedMask
    }

    private fun drawEyesOnlyMask(canvas: Canvas, region: DetectedFaceRegion) {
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

            drawFeatheredHorizontalStrip(canvas, midX, midY, halfW, halfH, eyeAngleDeg)
        } else if (leftEye != null || rightEye != null) {
            val visibleEye = leftEye ?: rightEye!!
            val halfW = (region.bounds.width() * 0.46f * yawScale).coerceAtLeast(16f)
            val halfH = max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f).coerceAtLeast(8f)
            val shift = if (leftEye != null) region.bounds.width() * 0.14f else -region.bounds.width() * 0.14f
            val centerX = (visibleEye.x + shift).coerceIn(region.bounds.left, region.bounds.right)
            drawFeatheredHorizontalStrip(canvas, centerX, visibleEye.y, halfW, halfH, region.headEulerAngleZ)
        } else {
            drawProportionalEyePairMask(canvas, region.bounds, region.headEulerAngleZ, yawScale)
        }
    }

    private fun drawProportionalEyePairMask(
        canvas: Canvas,
        bounds: RectF,
        angleDeg: Float,
        yawScale: Float = 1f
    ) {
        val w = bounds.width().coerceAtLeast(16f)
        val h = bounds.height().coerceAtLeast(12f)
        val eyeY = bounds.top + h * 0.39f
        val halfW = (w * 0.46f * yawScale).coerceAtLeast(14f)
        val halfH = (h * 0.145f).coerceAtLeast(7f)
        drawFeatheredHorizontalStrip(canvas, bounds.centerX(), eyeY, halfW, halfH, angleDeg)
    }

    private fun drawFeatheredHorizontalStrip(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        halfW: Float,
        halfH: Float,
        angleDeg: Float = 0f
    ) {
        val safeHw = halfW.coerceAtLeast(10f)
        val safeHh = halfH.coerceAtLeast(6f)
        val horizGrad = LinearGradient(
            -safeHw,
            0f,
            safeHw,
            0f,
            intArrayOf(
                Color.TRANSPARENT,
                Color.argb(185, 255, 255, 255),
                Color.WHITE,
                Color.WHITE,
                Color.argb(185, 255, 255, 255),
                Color.TRANSPARENT
            ),
            floatArrayOf(0.02f, 0.16f, 0.25f, 0.75f, 0.84f, 0.98f),
            Shader.TileMode.CLAMP
        )
        val vertGrad = LinearGradient(
            0f,
            -safeHh,
            0f,
            safeHh,
            intArrayOf(
                Color.TRANSPARENT,
                Color.argb(190, 255, 255, 255),
                Color.WHITE,
                Color.WHITE,
                Color.argb(190, 255, 255, 255),
                Color.TRANSPARENT
            ),
            floatArrayOf(0.03f, 0.22f, 0.34f, 0.66f, 0.78f, 0.97f),
            Shader.TileMode.CLAMP
        )
        val stripPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = ComposeShader(horizGrad, vertGrad, PorterDuff.Mode.MULTIPLY)
            style = Paint.Style.FILL
        }

        canvas.save()
        canvas.translate(cx, cy)
        if (angleDeg != 0f) {
            canvas.rotate(angleDeg)
        }
        canvas.drawRect(-safeHw, -safeHh, safeHw, safeHh, stripPaint)
        canvas.restore()
    }

    private fun drawNaturalFaceContourMask(canvas: Canvas, region: DetectedFaceRegion) {
        val contour = region.faceContour
        if (contour.size >= 6) {
            val cx = contour.map { it.x }.average().toFloat()
            val cy = contour.map { it.y }.average().toFloat() - region.bounds.height() * 0.04f
            val expanded = contour.map { pt ->
                PointF(
                    cx + (pt.x - cx) * 1.22f,
                    cy + (pt.y - cy) * 1.24f
                )
            }
            val path = Path()
            val count = expanded.size
            val firstMidX = (expanded[count - 1].x + expanded[0].x) * 0.5f
            val firstMidY = (expanded[count - 1].y + expanded[0].y) * 0.5f
            path.moveTo(firstMidX, firstMidY)
            for (i in 0 until count) {
                val curr = expanded[i]
                val next = expanded[(i + 1) % count]
                val midX = (curr.x + next.x) * 0.5f
                val midY = (curr.y + next.y) * 0.5f
                path.quadTo(curr.x, curr.y, midX, midY)
            }
            path.close()

            val featherPx = (max(region.bounds.width(), region.bounds.height()) * 0.16f).coerceIn(6f, 40f)
            val contourPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                style = Paint.Style.FILL
                maskFilter = BlurMaskFilter(featherPx, BlurMaskFilter.Blur.NORMAL)
            }
            canvas.drawPath(path, contourPaint)
        } else {
            val bounds = region.bounds
            drawFeatheredRadialOval(
                canvas = canvas,
                cx = bounds.centerX(),
                cy = bounds.centerY() - bounds.height() * 0.06f,
                rx = (bounds.width() * 0.64f).coerceAtLeast(10f),
                ry = (bounds.height() * 0.70f).coerceAtLeast(12f),
                angleDeg = region.headEulerAngleZ
            )
        }
    }

    private fun drawFeatheredRadialOval(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        rx: Float,
        ry: Float,
        angleDeg: Float = 0f
    ) {
        val safeRx = rx.coerceAtLeast(2f)
        val safeRy = ry.coerceAtLeast(2f)
        val gradient = RadialGradient(
            0f,
            0f,
            1f,
            intArrayOf(
                Color.WHITE,
                Color.argb(252, 255, 255, 255),
                Color.argb(215, 255, 255, 255),
                Color.argb(90, 255, 255, 255),
                Color.TRANSPARENT
            ),
            floatArrayOf(0f, 0.56f, 0.76f, 0.90f, 1f),
            Shader.TileMode.CLAMP
        )
        val matrix = Matrix().apply {
            postScale(safeRx, safeRy)
        }
        gradient.setLocalMatrix(matrix)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = gradient
            style = Paint.Style.FILL
        }

        canvas.save()
        canvas.translate(cx, cy)
        if (angleDeg != 0f) {
            canvas.rotate(angleDeg)
        }
        canvas.drawOval(-safeRx, -safeRy, safeRx, safeRy, paint)
        canvas.restore()
    }

    private fun createHeavyGaussianBlur(source: Bitmap, intensity: Float): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)

        val preScaleW = max(24, (source.width * 0.45f).roundToInt())
        val preScaleH = max(24, (source.height * 0.45f).roundToInt())
        val stage1 = if (max(source.width, source.height) > 120) {
            Bitmap.createScaledBitmap(source, preScaleW, preScaleH, true)
        } else {
            source
        }

        val finalFactor = (0.20f - norm * 0.145f).coerceIn(0.05f, 0.20f)
        val smallW = max(14, (source.width * finalFactor).roundToInt())
        val smallH = max(14, (source.height * finalFactor).roundToInt())
        val small = Bitmap.createScaledBitmap(stage1, smallW, smallH, true)
        if (stage1 !== source && stage1 !== small) {
            stage1.recycle()
        }

        val passRadius = (6f + norm * 12f).roundToInt().coerceIn(6, 18)
        val pass1 = stackBlur(small, passRadius)
        if (pass1 !== small) small.recycle()
        val pass2 = stackBlur(pass1, max(4, passRadius - 2))
        if (pass2 !== pass1) pass1.recycle()

        val upscaled = Bitmap.createScaledBitmap(pass2, source.width, source.height, true)
        if (upscaled !== pass2) {
            pass2.recycle()
        }

        val mutableResult = if (upscaled.isMutable) upscaled else upscaled.copy(Bitmap.Config.ARGB_8888, true).also {
            upscaled.recycle()
        }
        val veilAlpha = (16f + norm * 86f).roundToInt().coerceIn(16, 102)
        val veilCanvas = Canvas(mutableResult)
        veilCanvas.drawColor(Color.argb(veilAlpha, 14, 24, 22))
        return mutableResult
    }

    private fun createPixelatedBitmap(source: Bitmap, intensity: Float): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val blockDivisor = (12f + norm * 38f).roundToInt().coerceIn(12, 50)
        val smallW = max(6, source.width / blockDivisor)
        val smallH = max(6, source.height / blockDivisor)
        val tiny = Bitmap.createScaledBitmap(source, smallW, smallH, true)
        val pixelated = Bitmap.createScaledBitmap(tiny, source.width, source.height, false)
        if (pixelated !== tiny) {
            tiny.recycle()
        }
        return pixelated
    }

    private fun createFrostedShieldLayer(width: Int, height: Int, intensity: Float): Bitmap {
        val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val alpha = (210f + norm * 45f).roundToInt().coerceIn(210, 255)
        val layer = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(layer)
        canvas.drawColor(Color.argb(alpha, 15, 58, 52))
        return layer
    }

    private fun stackBlur(sentBitmap: Bitmap, radius: Int): Bitmap {
        if (radius < 1) return sentBitmap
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
