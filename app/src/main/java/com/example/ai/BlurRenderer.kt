package com.example.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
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
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Renders soft feathered Gaussian blur (no harsh rectangular edges), pixelate,
 * or frosted solid masks over normalized target regions.
 */
object BlurRenderer {

    fun renderBlurredBitmap(
        source: Bitmap,
        normalizedRects: List<RectF>,
        style: BlurStyle = BlurStyle.GAUSSIAN,
        intensity: Float = 0.85f,
        grayscale: Boolean = false
    ): Bitmap {
        val result = source.copy(Bitmap.Config.ARGB_8888, true)
        if (normalizedRects.isEmpty()) return result
        val canvas = Canvas(result)
        val w = result.width.toFloat()
        val h = result.height.toFloat()
        val clampedIntensity = intensity.coerceIn(0.25f, 1.0f)

        for (norm in normalizedRects) {
            if (!norm.left.isFinite() || !norm.top.isFinite() || !norm.right.isFinite() || !norm.bottom.isFinite()) continue
            val rect = RectF(
                (norm.left * w).coerceIn(0f, w),
                (norm.top * h).coerceIn(0f, h),
                (norm.right * w).coerceIn(0f, w),
                (norm.bottom * h).coerceIn(0f, h)
            )
            if (rect.width() <= 2f || rect.height() <= 2f) continue
            drawFeatheredRegion(canvas, source, rect, style, clampedIntensity, grayscale)
        }
        return result
    }

    private fun drawFeatheredRegion(
        canvas: Canvas,
        source: Bitmap,
        rect: RectF,
        style: BlurStyle,
        intensity: Float,
        grayscale: Boolean
    ) {
        val padX = rect.width() * 0.14f
        val padY = rect.height() * 0.14f
        val expanded = RectF(
            (rect.left - padX).coerceIn(0f, source.width.toFloat()),
            (rect.top - padY).coerceIn(0f, source.height.toFloat()),
            (rect.right + padX).coerceIn(0f, source.width.toFloat()),
            (rect.bottom + padY).coerceIn(0f, source.height.toFloat())
        )
        val rw = expanded.width().roundToInt().coerceAtLeast(2)
        val rh = expanded.height().roundToInt().coerceAtLeast(2)
        val left = expanded.left.roundToInt().coerceIn(0, source.width - 1)
        val top = expanded.top.roundToInt().coerceIn(0, source.height - 1)
        val safeW = rw.coerceAtMost(source.width - left)
        val safeH = rh.coerceAtMost(source.height - top)
        if (safeW <= 1 || safeH <= 1) return

        val patch = when (style) {
            BlurStyle.GAUSSIAN -> {
                val factor = (6f + intensity * 14f).roundToInt().coerceIn(6, 22)
                val crop = Bitmap.createBitmap(source, left, top, safeW, safeH)
                val small = Bitmap.createScaledBitmap(crop, max(2, safeW / factor), max(2, safeH / factor), true)
                val blurred = Bitmap.createScaledBitmap(small, safeW, safeH, true)
                if (crop !== source && !crop.isRecycled) crop.recycle()
                if (small !== blurred && !small.isRecycled) small.recycle()
                blurred
            }
            BlurStyle.PIXELATE -> {
                val block = (8f + intensity * 16f).roundToInt().coerceIn(8, 26)
                val crop = Bitmap.createBitmap(source, left, top, safeW, safeH)
                val small = Bitmap.createScaledBitmap(crop, max(2, safeW / block), max(2, safeH / block), false)
                val pixelated = Bitmap.createScaledBitmap(small, safeW, safeH, false)
                if (crop !== source && !crop.isRecycled) crop.recycle()
                if (small !== pixelated && !small.isRecycled) small.recycle()
                pixelated
            }
            BlurStyle.FROSTED_SOLID, BlurStyle.SOLID_GRAY, BlurStyle.SOLID_BLACK -> {
                val bmp = Bitmap.createBitmap(safeW, safeH, Bitmap.Config.ARGB_8888)
                val c = Canvas(bmp)
                val color = when (style) {
                    BlurStyle.SOLID_BLACK -> Color.rgb(10, 12, 14)
                    BlurStyle.SOLID_GRAY -> Color.rgb(104, 112, 118)
                    else -> Color.rgb(22, 34, 38)
                }
                c.drawColor(color)
                bmp
            }
        }

        // Apply soft radial alpha feather mask so edges blend seamlessly with zero harsh box outline.
        val masked = Bitmap.createBitmap(safeW, safeH, Bitmap.Config.ARGB_8888)
        val mc = Canvas(masked)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        if (grayscale) {
            val cm = ColorMatrix().apply { setSaturation(0f) }
            paint.colorFilter = ColorMatrixColorFilter(cm)
        }
        mc.drawBitmap(patch, 0f, 0f, paint)
        val featherPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
            val radius = max(safeW, safeH) * 0.52f
            shader = RadialGradient(
                safeW * 0.5f,
                safeH * 0.5f,
                radius,
                intArrayOf(
                    Color.argb(255, 255, 255, 255),
                    Color.argb(245, 255, 255, 255),
                    Color.argb(140, 255, 255, 255),
                    Color.argb(0, 255, 255, 255)
                ),
                floatArrayOf(0f, 0.56f, 0.80f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        mc.drawRect(0f, 0f, safeW.toFloat(), safeH.toFloat(), featherPaint)
        canvas.drawBitmap(masked, Rect(0, 0, safeW, safeH), RectF(left.toFloat(), top.toFloat(), (left + safeW).toFloat(), (top + safeH).toFloat()), null)

        if (!patch.isRecycled) patch.recycle()
        if (!masked.isRecycled) masked.recycle()
    }

    fun buildSmoothClosedContourPath(
        points: List<PointF>,
        centerX: Float,
        centerY: Float,
        scaleX: Float,
        scaleY: Float,
        outPath: Path
    ) {
        outPath.reset()
        if (points.size < 3) return
        val first = points[0]
        outPath.moveTo(centerX + (first.x - centerX) * scaleX, centerY + (first.y - centerY) * scaleY)
        for (i in 1 until points.size) {
            val prev = points[i - 1]
            val cur = points[i]
            val px = centerX + (prev.x - centerX) * scaleX
            val py = centerY + (prev.y - centerY) * scaleY
            val cx = centerX + (cur.x - centerX) * scaleX
            val cy = centerY + (cur.y - centerY) * scaleY
            outPath.quadTo(px, py, (px + cx) * 0.5f, (py + cy) * 0.5f)
        }
        outPath.close()
    }

    fun drawTrackingLockIndicator(
        canvas: Canvas,
        rect: RectF,
        angleDeg: Float = 0f,
        isLockedEligible: Boolean = true,
        showBadge: Boolean = false
    ) {
        if (!showBadge || !isLockedEligible) return
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3f
            color = Color.argb(180, 16, 185, 129)
        }
        canvas.save()
        canvas.rotate(angleDeg, rect.centerX(), rect.centerY())
        val r = minOf(rect.width(), rect.height()) * 0.12f
        canvas.drawRoundRect(rect, r, r, paint)
        canvas.restore()
    }
}
