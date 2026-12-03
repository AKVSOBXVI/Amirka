package com.example.ai

import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class TrackedPersonRegion(
    val trackId: Int,
    val bounds: RectF,
    val velocityX: Float,
    val velocityY: Float,
    val framesMissed: Int = 0
) {
    fun predictedBounds(leadScale: Float = 0.65f, padRatio: Float = 0.10f): RectF {
        val padW = bounds.width() * padRatio
        val padH = bounds.height() * padRatio
        val shiftX = velocityX * leadScale
        val shiftY = velocityY * leadScale
        val left = min(bounds.left, bounds.left + shiftX) - padW
        val top = min(bounds.top, bounds.top + shiftY) - padH
        val right = max(bounds.right, bounds.right + shiftX) + padW
        val bottom = max(bounds.bottom, bounds.bottom + shiftY) + padH
        return RectF(
            left.coerceIn(0f, 1f),
            top.coerceIn(0f, 1f),
            right.coerceIn(0f, 1f),
            bottom.coerceIn(0f, 1f)
        )
    }
}

/**
 * Lightweight IoU + velocity-based tracker with Exponential Moving Average (EMA) anti-jitter
 * filtering so moving faces, eyes, and bodies stay smoothly covered without trembling or lag.
 */
class PersonMotionTracker(
    private val maxMissedFrames: Int = 3
) {
    private var nextTrackId = 1
    private val activeTracks = mutableListOf<TrackedPersonRegion>()

    fun reset() {
        activeTracks.clear()
        nextTrackId = 1
    }

    /**
     * Updates active tracks with newly detected normalized [0..1] bounding boxes.
     * Applies adaptive EMA smoothing (tight dampening for tiny jitter, fast snap for larger motion).
     */
    fun update(detectedNormalizedBounds: List<RectF>): List<TrackedPersonRegion> {
        val unmatchedDetections = detectedNormalizedBounds.toMutableList()
        val updatedTracks = mutableListOf<TrackedPersonRegion>()

        for (existing in activeTracks) {
            var bestIdx = -1
            var bestScore = 0.12f

            for (i in unmatchedDetections.indices) {
                val candidate = unmatchedDetections[i]
                val score = computeMatchScore(existing.bounds, candidate)
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }

            if (bestIdx >= 0) {
                val matched = unmatchedDetections.removeAt(bestIdx)
                val dx = matched.centerX() - existing.bounds.centerX()
                val dy = matched.centerY() - existing.bounds.centerY()
                val dw = abs(matched.width() - existing.bounds.width())
                val dh = abs(matched.height() - existing.bounds.height())
                val displacement = max(abs(dx), abs(dy)) + max(dw, dh) * 0.5f

                // Adaptive EMA alpha: suppress micro-jitter (< 1.5% frame), follow real motion quickly
                val alpha = when {
                    displacement < 0.012f -> 0.42f
                    displacement < 0.045f -> 0.72f
                    else -> 0.90f
                }

                val smoothedBounds = RectF(
                    existing.bounds.left + (matched.left - existing.bounds.left) * alpha,
                    existing.bounds.top + (matched.top - existing.bounds.top) * alpha,
                    existing.bounds.right + (matched.right - existing.bounds.right) * alpha,
                    existing.bounds.bottom + (matched.bottom - existing.bounds.bottom) * alpha
                )
                val smoothVx = existing.velocityX * 0.45f + dx * 0.55f
                val smoothVy = existing.velocityY * 0.45f + dy * 0.55f

                updatedTracks.add(
                    TrackedPersonRegion(
                        trackId = existing.trackId,
                        bounds = smoothedBounds,
                        velocityX = smoothVx.coerceIn(-0.18f, 0.18f),
                        velocityY = smoothVy.coerceIn(-0.18f, 0.18f),
                        framesMissed = 0
                    )
                )
            } else if (existing.framesMissed < maxMissedFrames) {
                // Coast briefly using last velocity to avoid sudden unblurred flashes during fast motion
                val coasted = RectF(
                    (existing.bounds.left + existing.velocityX).coerceIn(0f, 1f),
                    (existing.bounds.top + existing.velocityY).coerceIn(0f, 1f),
                    (existing.bounds.right + existing.velocityX).coerceIn(0f, 1f),
                    (existing.bounds.bottom + existing.velocityY).coerceIn(0f, 1f)
                )
                if (coasted.width() > 0.02f && coasted.height() > 0.02f) {
                    updatedTracks.add(
                        existing.copy(
                            bounds = coasted,
                            framesMissed = existing.framesMissed + 1
                        )
                    )
                }
            }
        }

        // Start new tracks for remaining unmatched detections
        for (newRect in unmatchedDetections) {
            updatedTracks.add(
                TrackedPersonRegion(
                    trackId = nextTrackId++,
                    bounds = newRect,
                    velocityX = 0f,
                    velocityY = 0f,
                    framesMissed = 0
                )
            )
        }

        activeTracks.clear()
        activeTracks.addAll(updatedTracks)
        return updatedTracks
    }

    private fun computeMatchScore(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val unionArea = (a.width() * a.height()) + (b.width() * b.height()) - interArea
        val iou = if (unionArea > 0f) interArea / unionArea else 0f

        val dx = a.centerX() - b.centerX()
        val dy = a.centerY() - b.centerY()
        val dist = kotlin.math.sqrt(dx * dx + dy * dy)
        val proximity = (1f - (dist / 0.35f)).coerceIn(0f, 1f)

        return iou * 0.7f + proximity * 0.3f
    }

    companion object {
        /**
         * Extracts separate normalized [0..1] person bounding regions from a segmentation alpha mask
         * by scanning vertical column activity so multiple people in a frame are tracked independently.
         */
        fun extractNormalizedPersonBlobs(maskBitmap: Bitmap?): List<RectF> {
            if (maskBitmap == null) return emptyList()
            val w = maskBitmap.width
            val h = maskBitmap.height
            if (w <= 0 || h <= 0) return emptyList()

            val pixels = IntArray(w * h)
            maskBitmap.getPixels(pixels, 0, w, 0, 0, w, h)

            val colActive = BooleanArray(w)
            val colMinY = IntArray(w) { h }
            val colMaxY = IntArray(w) { -1 }

            for (x in 0 until w step 2) {
                var activePixels = 0
                for (y in 0 until h step 2) {
                    val alpha = (pixels[y * w + x] ushr 24) and 0xFF
                    if (alpha > 80) {
                        activePixels++
                        if (y < colMinY[x]) colMinY[x] = y
                        if (y > colMaxY[x]) colMaxY[x] = y
                    }
                }
                if (activePixels >= 2) {
                    colActive[x] = true
                    if (x + 1 < w) {
                        colActive[x + 1] = true
                        colMinY[x + 1] = colMinY[x]
                        colMaxY[x + 1] = colMaxY[x]
                    }
                }
            }

            val blobs = mutableListOf<RectF>()
            var x = 0
            val gapTolerance = max(4, w / 28)
            while (x < w) {
                if (!colActive[x]) {
                    x++
                    continue
                }
                val startX = x
                var endX = x
                var minY = h
                var maxY = -1
                var gap = 0
                while (x < w) {
                    if (colActive[x]) {
                        endX = x
                        if (colMinY[x] < minY) minY = colMinY[x]
                        if (colMaxY[x] > maxY) maxY = colMaxY[x]
                        gap = 0
                    } else {
                        gap++
                        if (gap > gapTolerance) break
                    }
                    x++
                }
                val boxW = endX - startX
                val boxH = maxY - minY
                if (boxW >= max(4, w / 30) && boxH >= max(6, h / 20)) {
                    blobs.add(
                        RectF(
                            (startX.toFloat() / w).coerceIn(0f, 1f),
                            (minY.toFloat() / h).coerceIn(0f, 1f),
                            ((endX + 1).toFloat() / w).coerceIn(0f, 1f),
                            ((maxY + 1).toFloat() / h).coerceIn(0f, 1f)
                        )
                    )
                }
            }
            return blobs
        }
    }
}
