package com.example.ai

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectionMaskResult
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object BlurRenderer {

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

        val hasAnyRegion = detection.hasDetectedPeople || trackedNormalizedRegions.isNotEmpty()
        if (!hasAnyRegion) {
            return safeSource.copy(Bitmap.Config.ARGB_8888, false)
        }

        val width = safeSource.width
        val height = safeSource.height

        // 1. Build blurred/shielded layer
        val styledLayer = when (style) {
            BlurStyle.GAUSSIAN -> createFastGaussianBlur(safeSource, intensity)
            BlurStyle.PIXELATE -> createPixelatedBitmap(safeSource, intensity)
            BlurStyle.FROSTED_SOLID -> createFrostedShieldLayer(width, height, intensity)
        }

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
     * detected eye/face/person regions have soft feathered blur/frosting (never rectangular boxes).
     */
    fun renderSelectiveOverlayOnly(
        source: Bitmap,
        detection: DetectionMaskResult,
        style: BlurStyle,
        target: BlurTarget,
        intensity: Float,
        trackedNormalizedRegions: List<RectF> = emptyList()
    ): Bitmap? {
        val hasAnyRegion = detection.hasDetectedPeople || trackedNormalizedRegions.isNotEmpty()
        if (!hasAnyRegion) return null

        val safeSource = if (source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, false)
        }
        val width = safeSource.width
        val height = safeSource.height

        val styledLayer = when (style) {
            BlurStyle.GAUSSIAN -> createFastGaussianBlur(safeSource, intensity)
            BlurStyle.PIXELATE -> createPixelatedBitmap(safeSource, intensity)
            BlurStyle.FROSTED_SOLID -> createFrostedShieldLayer(width, height, intensity)
        }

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

        styledLayer.recycle()
        combinedMask.recycle()
        if (safeSource !== source) safeSource.recycle()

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

        val includePersonMask = target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES
        if (includePersonMask && detection.maskBitmap != null) {
            val edgeExpand = max(2f, width * 0.008f)
            val dest = RectF(0f, 0f, width.toFloat(), height.toFloat())
            maskCanvas.drawBitmap(detection.maskBitmap, null, dest, maskPaint)
            maskCanvas.drawBitmap(
                detection.maskBitmap,
                null,
                RectF(-edgeExpand, 0f, width - edgeExpand, height.toFloat()),
                maskPaint
            )
            maskCanvas.drawBitmap(
                detection.maskBitmap,
                null,
                RectF(edgeExpand, 0f, width + edgeExpand, height.toFloat()),
                maskPaint
            )
        }

        val regionsToRender: List<DetectedFaceRegion> = if (detection.faceRegions.isNotEmpty()) {
            detection.faceRegions
        } else {
            detection.faceBounds.map { DetectedFaceRegion(trackingId = null, bounds = it) }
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
            BlurTarget.FULL_PERSON -> Unit
        }

        // Fallback/coasting motion-tracked ovals (soft feathered gradient, NEVER rectangles)
        if (trackedNormalizedRegions.isNotEmpty() &&
            detection.maskBitmap == null &&
            regionsToRender.isEmpty()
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
                        rx = pixelRect.width() * 0.56f,
                        ry = pixelRect.height() * 0.58f
                    )
                }
            }
        }

        return combinedMask
    }

    private fun drawEyesOnlyMask(canvas: Canvas, region: DetectedFaceRegion) {
        val leftEye = region.leftEyeCenter
        val rightEye = region.rightEyeCenter
        if (leftEye != null && rightEye != null) {
            val dx = rightEye.x - leftEye.x
            val dy = rightEye.y - leftEye.y
            val eyeDist = kotlin.math.sqrt(dx * dx + dy * dy).coerceAtLeast(region.bounds.width() * 0.28f)
            val rx = max(eyeDist * 0.42f, region.eyeWidth * 1.15f).coerceAtLeast(10f)
            val ry = max(eyeDist * 0.25f, region.eyeHeight * 1.35f).coerceAtLeast(7f)

            drawFeatheredRadialOval(canvas, leftEye.x, leftEye.y, rx, ry, region.headEulerAngleZ)
            drawFeatheredRadialOval(canvas, rightEye.x, rightEye.y, rx, ry, region.headEulerAngleZ)
        } else {
            drawProportionalEyePairMask(canvas, region.bounds, region.headEulerAngleZ)
        }
    }

    private fun drawProportionalEyePairMask(canvas: Canvas, bounds: RectF, angleDeg: Float) {
        val w = bounds.width().coerceAtLeast(12f)
        val h = bounds.height().coerceAtLeast(12f)
        val eyeY = bounds.top + h * 0.39f
        val leftX = bounds.left + w * 0.33f
        val rightX = bounds.left + w * 0.67f
        val rx = (w * 0.23f).coerceAtLeast(8f)
        val ry = (h * 0.16f).coerceAtLeast(6f)
        drawFeatheredRadialOval(canvas, leftX, eyeY, rx, ry, angleDeg)
        drawFeatheredRadialOval(canvas, rightX, eyeY, rx, ry, angleDeg)
    }

    private fun drawNaturalFaceContourMask(canvas: Canvas, region: DetectedFaceRegion) {
        val contour = region.faceContour
        if (contour.size >= 6) {
            // Build closed smooth quadratic Bezier contour expanded slightly around centroid
            val cx = contour.map { it.x }.average().toFloat()
            val cy = contour.map { it.y }.average().toFloat()
            val expanded = contour.map { pt ->
                PointF(
                    cx + (pt.x - cx) * 1.14f,
                    cy + (pt.y - cy) * 1.14f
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

            val featherPx = (max(region.bounds.width(), region.bounds.height()) * 0.14f).coerceIn(6f, 36f)
            val contourPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                style = Paint.Style.FILL
                maskFilter = BlurMaskFilter(featherPx, BlurMaskFilter.Blur.NORMAL)
            }
            canvas.drawPath(path, contourPaint)
        } else {
            // Soft radial oval following natural head tilt (never a square/rectangle)
            val bounds = region.bounds
            drawFeatheredRadialOval(
                canvas = canvas,
                cx = bounds.centerX(),
                cy = bounds.centerY() - bounds.height() * 0.02f,
                rx = (bounds.width() * 0.58f).coerceAtLeast(10f),
                ry = (bounds.height() * 0.64f).coerceAtLeast(12f),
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
                Color.argb(245, 255, 255, 255),
                Color.argb(175, 255, 255, 255),
                Color.argb(65, 255, 255, 255),
                Color.TRANSPARENT
            ),
            floatArrayOf(0f, 0.48f, 0.72f, 0.88f, 1f),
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

    private fun createFastGaussianBlur(source: Bitmap, intensity: Float): Bitmap {
        val factor = (0.28f - (intensity.coerceIn(0.2f, 1f) * 0.18f)).coerceIn(0.08f, 0.28f)
        val smallW = max(16, (source.width * factor).roundToInt())
        val smallH = max(16, (source.height * factor).roundToInt())
        val small = Bitmap.createScaledBitmap(source, smallW, smallH, true)
        val radius = (5 + (intensity * 10f)).roundToInt().coerceIn(4, 16)
        val blurredSmall = stackBlur(small, radius)
        if (blurredSmall !== small) {
            small.recycle()
        }
        val upscaled = Bitmap.createScaledBitmap(blurredSmall, source.width, source.height, true)
        if (upscaled !== blurredSmall) {
            blurredSmall.recycle()
        }
        return upscaled
    }

    private fun createPixelatedBitmap(source: Bitmap, intensity: Float): Bitmap {
        val blockDivisor = (12f + intensity * 28f).roundToInt().coerceIn(10, 42)
        val smallW = max(8, source.width / blockDivisor)
        val smallH = max(8, source.height / blockDivisor)
        val tiny = Bitmap.createScaledBitmap(source, smallW, smallH, true)
        val pixelated = Bitmap.createScaledBitmap(tiny, source.width, source.height, false)
        if (pixelated !== tiny) {
            tiny.recycle()
        }
        return pixelated
    }

    private fun createFrostedShieldLayer(width: Int, height: Int, intensity: Float): Bitmap {
        val alpha = (210 + (intensity * 45f)).roundToInt().coerceIn(190, 255)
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
