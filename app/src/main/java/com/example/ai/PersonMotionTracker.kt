package com.example.ai

import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectionMaskResult
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class TargetExtractionResult(
    val normalizedBounds: List<RectF>,
    val eyeAnglesDeg: List<Float>
)

data class TrackedPersonRegion(
    val trackId: Int,
    val bounds: RectF,
    val velocityX: Float,
    val velocityY: Float,
    val framesMissed: Int = 0,
    val lastSeenElapsedMs: Long = 0L
) {
    fun predictedBounds(leadScale: Float = 0.65f, padRatio: Float = 0.18f): RectF {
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
 * IoU + velocity-based tracker with Exponential Moving Average (EMA) anti-jitter filtering
 * and a configurable Hold / Grace Period (default 1200ms) so momentary missed detections in
 * fast-moving video never cause the blur overlay to vanish or flicker.
 */
class PersonMotionTracker(
    private val maxMissedFrames: Int = 14,
    private val holdGracePeriodMs: Long = 1200L
) {
    private var nextTrackId = 1
    private val activeTracks = mutableListOf<TrackedPersonRegion>()

    fun reset() {
        activeTracks.clear()
        nextTrackId = 1
    }

    fun currentTracks(): List<TrackedPersonRegion> = activeTracks.toList()

    /**
     * Immediately removes any held/missed track that overlaps a face explicitly rejected
     * by gender filtering so an opposite-gender person never inherits stale Hold blur.
     */
    fun evictTracksOverlapping(
        rejectedNormalizedBounds: List<RectF>,
        protectedNormalizedBounds: List<RectF> = emptyList()
    ) {
        if (rejectedNormalizedBounds.isEmpty() || activeTracks.isEmpty()) return
        activeTracks.removeAll { track ->
            val protectedByActiveMatch = protectedNormalizedBounds.any { matched ->
                computeMatchScore(track, matched) > 0.20f || RectF.intersects(track.bounds, matched)
            }
            if (protectedByActiveMatch) return@removeAll false
            rejectedNormalizedBounds.any { rej ->
                val padW = max(rej.width() * 0.45f, 0.06f)
                val padH = max(rej.height() * 0.55f, 0.08f)
                val expanded = RectF(
                    (rej.left - padW).coerceIn(0f, 1f),
                    (rej.top - padH).coerceIn(0f, 1f),
                    (rej.right + padW).coerceIn(0f, 1f),
                    (rej.bottom + padH).coerceIn(0f, 1f)
                )
                RectF.intersects(track.bounds, expanded) ||
                    hypot(
                        (track.bounds.centerX() - rej.centerX()).toDouble(),
                        (track.bounds.centerY() - rej.centerY()).toDouble()
                    ) < max(0.18, max(track.bounds.width(), rej.width()) * 1.1)
            }
        }
    }

    /**
     * Refreshes the hold grace timestamp when a frame is confirmed static/paused so
     * active blur tracks do not expire while the subject remains stationary on screen.
     */
    fun refreshHold(nowElapsedMs: Long = safeElapsedRealtime()): List<TrackedPersonRegion> {
        for (i in activeTracks.indices) {
            activeTracks[i] = activeTracks[i].copy(
                framesMissed = 0,
                lastSeenElapsedMs = nowElapsedMs
            )
        }
        return activeTracks.toList()
    }

    /**
     * Updates active tracks with newly detected normalized [0..1] bounding boxes.
     * Applies adaptive EMA smoothing and retains missed tracks within [holdGracePeriodMs]
     * or [maxMissedFrames] to keep blur continuous across transient detection drops.
     */
    fun update(
        detectedNormalizedBounds: List<RectF>,
        nowElapsedMs: Long = safeElapsedRealtime()
    ): List<TrackedPersonRegion> {
        val unmatchedDetections = detectedNormalizedBounds.toMutableList()
        val updatedTracks = mutableListOf<TrackedPersonRegion>()

        for (existing in activeTracks) {
            var bestIdx = -1
            var bestScore = 0.10f

            for (i in unmatchedDetections.indices) {
                val candidate = unmatchedDetections[i]
                val score = computeMatchScore(existing, candidate)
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

                // Only smooth micro-jitter (< 1.2%); snap directly on real left/right/vertical movement so 60fps overlay glides immediately
                val alpha = when {
                    existing.framesMissed > 0 || displacement >= 0.025f -> 1.0f
                    displacement < 0.012f -> 0.44f
                    else -> 0.92f
                }

                val smoothedBounds = if (alpha >= 0.99f) {
                    RectF(matched)
                } else {
                    RectF(
                        existing.bounds.left + (matched.left - existing.bounds.left) * alpha,
                        existing.bounds.top + (matched.top - existing.bounds.top) * alpha,
                        existing.bounds.right + (matched.right - existing.bounds.right) * alpha,
                        existing.bounds.bottom + (matched.bottom - existing.bounds.bottom) * alpha
                    )
                }
                val smoothVx = existing.velocityX * 0.30f + dx * 0.70f
                val smoothVy = existing.velocityY * 0.30f + dy * 0.70f

                updatedTracks.add(
                    TrackedPersonRegion(
                        trackId = existing.trackId,
                        bounds = smoothedBounds,
                        velocityX = smoothVx.coerceIn(-0.24f, 0.24f),
                        velocityY = smoothVy.coerceIn(-0.20f, 0.20f),
                        framesMissed = 0,
                        lastSeenElapsedMs = nowElapsedMs
                    )
                )
            } else {
                val elapsedSinceSeen = (nowElapsedMs - existing.lastSeenElapsedMs).coerceAtLeast(0L)
                val withinFrameBudget = existing.framesMissed < maxMissedFrames
                val withinTimeGrace = holdGracePeriodMs > 0L && elapsedSinceSeen < holdGracePeriodMs
                if (withinFrameBudget || withinTimeGrace) {
                    // Gently damp velocity while holding in last detected region so blur stays locked on target
                    val dampedVx = existing.velocityX * 0.50f
                    val dampedVy = existing.velocityY * 0.50f
                    val heldLeft = (existing.bounds.left + dampedVx).coerceIn(0f, 1f)
                    val heldTop = (existing.bounds.top + dampedVy).coerceIn(0f, 1f)
                    val heldRight = (existing.bounds.right + dampedVx).coerceIn(0f, 1f)
                    val heldBottom = (existing.bounds.bottom + dampedVy).coerceIn(0f, 1f)
                    val coasted = if (heldRight - heldLeft > 0.02f && heldBottom - heldTop > 0.02f) {
                        RectF(heldLeft, heldTop, heldRight, heldBottom)
                    } else {
                        existing.bounds
                    }
                    updatedTracks.add(
                        existing.copy(
                            bounds = coasted,
                            velocityX = dampedVx,
                            velocityY = dampedVy,
                            framesMissed = existing.framesMissed + 1
                        )
                    )
                }
            }
        }

        // Start new tracks for remaining unmatched detections immediately at full coordinates
        for (newRect in unmatchedDetections) {
            updatedTracks.add(
                TrackedPersonRegion(
                    trackId = nextTrackId++,
                    bounds = newRect,
                    velocityX = 0f,
                    velocityY = 0f,
                    framesMissed = 0,
                    lastSeenElapsedMs = nowElapsedMs
                )
            )
        }

        activeTracks.clear()
        activeTracks.addAll(updatedTracks)
        return updatedTracks
    }

    private fun computeMatchScore(existing: TrackedPersonRegion, b: RectF): Float {
        val a = existing.bounds
        val predCx = (a.centerX() + existing.velocityX).coerceIn(0f, 1f)
        val predCy = (a.centerY() + existing.velocityY).coerceIn(0f, 1f)

        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val unionArea = (a.width() * a.height()) + (b.width() * b.height()) - interArea
        val iou = if (unionArea > 0f) interArea / unionArea else 0f

        val dxPred = predCx - b.centerX()
        val dyPred = predCy - b.centerY()
        val distPred = kotlin.math.sqrt(dxPred * dxPred + dyPred * dyPred)
        val dxCurr = a.centerX() - b.centerX()
        val dyCurr = a.centerY() - b.centerY()
        val distCurr = kotlin.math.sqrt(dxCurr * dxCurr + dyCurr * dyCurr)
        // Use the closer of held vs velocity-predicted center so both smooth forward motion and sudden L/R reversals stay locked
        val dist = min(distPred, distCurr)
        // Keep wider match radius so thin eye strips & fast-moving faces stay locked continuously
        val maxDist = if (existing.framesMissed <= 3) 0.40f else 0.32f
        if (iou <= 0f && dist > maxDist) return 0f

        val proximity = (1f - (dist / (maxDist + 0.08f))).coerceIn(0f, 1f)
        val areaA = max(1e-5f, a.width() * a.height())
        val areaB = max(1e-5f, b.width() * b.height())
        val sizeRatio = min(areaA, areaB) / max(areaA, areaB)
        return if (iou > 0f) {
            iou * 0.48f + proximity * 0.44f + sizeRatio * 0.08f
        } else {
            proximity * 0.44f + sizeRatio * 0.06f
        }
    }

    companion object {
        private fun safeElapsedRealtime(): Long =
            try {
                SystemClock.elapsedRealtime()
            } catch (_: Throwable) {
                System.nanoTime() / 1_000_000L
            }

        /**
         * Extracts separate normalized [0..1] person bounding regions from a segmentation alpha mask
         * by scanning vertical column activity so multiple people in a frame are tracked independently,
         * with expanded 18% bounding margins so fast body/limb motion stays covered.
         */
        fun extractNormalizedPersonBlobs(maskBitmap: Bitmap?, padRatio: Float = 0.18f): List<RectF> {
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
                    if (alpha > 55) {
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
            val gapTolerance = max(5, w / 22)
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
                if (boxW >= max(3, w / 36) && boxH >= max(5, h / 24)) {
                    val leftN = startX.toFloat() / w
                    val topN = minY.toFloat() / h
                    val rightN = (endX + 1).toFloat() / w
                    val bottomN = (maxY + 1).toFloat() / h
                    val padW = (rightN - leftN) * padRatio
                    val padH = (bottomN - topN) * padRatio
                    blobs.add(
                        RectF(
                            (leftN - padW).coerceIn(0f, 1f),
                            (topN - padH).coerceIn(0f, 1f),
                            (rightN + padW).coerceIn(0f, 1f),
                            (bottomN + padH).coerceIn(0f, 1f)
                        )
                    )
                }
            }
            return blobs
        }

        /**
         * Extracts normalized [0..1] target regions (horizontal eye strip, padded face, or full person)
         * identically across live Screen Shield, live video preview, browser scan, and video export.
         */
        fun extractTargetBounds(
            result: DetectionMaskResult,
            target: BlurTarget,
            frameWidth: Int,
            frameHeight: Int,
            allowSilhouetteFallback: Boolean
        ): TargetExtractionResult {
            val w = frameWidth.coerceAtLeast(1).toFloat()
            val h = frameHeight.coerceAtLeast(1).toFloat()
            val normalizedDetections = mutableListOf<RectF>()
            val detectedAnglesDeg = mutableListOf<Float>()

            when (target) {
                BlurTarget.EYES_ONLY -> {
                    if (result.faceRegions.isNotEmpty()) {
                        for (region in result.faceRegions) {
                            val left = region.leftEyeCenter
                            val right = region.rightEyeCenter
                            val yawScale = 1f + (abs(region.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)
                            if (left != null && right != null) {
                                val dx = right.x - left.x
                                val dy = right.y - left.y
                                val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                                    .coerceAtLeast(region.bounds.width() * 0.34f)
                                val midX = (left.x + right.x) * 0.5f
                                val midY = (left.y + right.y) * 0.5f
                                val halfW = max(dist * 1.05f, region.bounds.width() * 0.46f) * yawScale
                                val halfH = max(
                                    dist * 0.38f,
                                    max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f)
                                )
                                val angle = if (abs(dx) > 4f) {
                                    Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                                        .coerceIn(-35f, 35f)
                                } else {
                                    region.headEulerAngleZ.coerceIn(-35f, 35f)
                                }
                                normalizedDetections.add(
                                    RectF(
                                        ((midX - halfW) / w).coerceIn(0f, 1f),
                                        ((midY - halfH) / h).coerceIn(0f, 1f),
                                        ((midX + halfW) / w).coerceIn(0f, 1f),
                                        ((midY + halfH) / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(angle)
                            } else if (left != null || right != null) {
                                val visibleEye = left ?: right!!
                                val halfW = region.bounds.width() * 0.46f * yawScale
                                val halfH = max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f)
                                val shift = if (left != null) region.bounds.width() * 0.14f else -region.bounds.width() * 0.14f
                                val midX = (visibleEye.x + shift).coerceIn(region.bounds.left, region.bounds.right)
                                normalizedDetections.add(
                                    RectF(
                                        ((midX - halfW) / w).coerceIn(0f, 1f),
                                        ((visibleEye.y - halfH) / h).coerceIn(0f, 1f),
                                        ((midX + halfW) / w).coerceIn(0f, 1f),
                                        ((visibleEye.y + halfH) / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-35f, 35f))
                            } else {
                                val b = region.bounds
                                val eyeY = b.top + b.height() * 0.39f
                                val halfW = b.width() * 0.46f * yawScale
                                val halfH = b.height() * 0.145f
                                normalizedDetections.add(
                                    RectF(
                                        ((b.centerX() - halfW) / w).coerceIn(0f, 1f),
                                        ((eyeY - halfH) / h).coerceIn(0f, 1f),
                                        ((b.centerX() + halfW) / w).coerceIn(0f, 1f),
                                        ((eyeY + halfH) / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-35f, 35f))
                            }
                        }
                    } else if (allowSilhouetteFallback && result.maskBitmap != null) {
                        val blobs = extractNormalizedPersonBlobs(maskBitmap = result.maskBitmap, padRatio = 0.08f)
                        for (blob in blobs) {
                            val isCloseUpOrBust = blob.height() <= blob.width() * 1.55f
                            val headHeight = if (isCloseUpOrBust) {
                                min(blob.height() * 0.78f, blob.width() * 1.25f)
                            } else {
                                min(blob.height() * 0.40f, blob.width() * 1.20f)
                            }
                            val eyeTop = (blob.top + headHeight * 0.22f).coerceIn(0f, 1f)
                            val eyeBottom = (blob.top + headHeight * 0.50f).coerceIn(eyeTop + 0.03f, 1f)
                            normalizedDetections.add(RectF(blob.left, eyeTop, blob.right, eyeBottom))
                            detectedAnglesDeg.add(0f)
                        }
                    }
                }

                BlurTarget.FULL_FACE -> {
                    if (result.faceBounds.isNotEmpty()) {
                        for (face in result.faceBounds) {
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            normalizedDetections.add(
                                RectF(
                                    ((face.left - padW) / w).coerceIn(0f, 1f),
                                    ((face.top - padTop) / h).coerceIn(0f, 1f),
                                    ((face.right + padW) / w).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / h).coerceIn(0f, 1f)
                                )
                            )
                            detectedAnglesDeg.add(0f)
                        }
                    } else if (allowSilhouetteFallback && result.maskBitmap != null) {
                        val blobs = extractNormalizedPersonBlobs(maskBitmap = result.maskBitmap, padRatio = 0.16f)
                        for (blob in blobs) {
                            val isCloseUpOrBust = blob.height() <= blob.width() * 1.55f
                            val headHeight = if (isCloseUpOrBust) {
                                min(blob.height() * 0.78f, blob.width() * 1.25f)
                            } else {
                                min(blob.height() * 0.40f, blob.width() * 1.20f)
                            }
                            normalizedDetections.add(
                                RectF(
                                    blob.left,
                                    blob.top,
                                    blob.right,
                                    (blob.top + headHeight).coerceIn(blob.top + 0.04f, blob.bottom)
                                )
                            )
                            detectedAnglesDeg.add(0f)
                        }
                    }
                }

                BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> {
                    if (result.maskBitmap != null) {
                        val blobs = extractNormalizedPersonBlobs(maskBitmap = result.maskBitmap, padRatio = 0.20f)
                        normalizedDetections.addAll(blobs)
                        repeat(blobs.size) { detectedAnglesDeg.add(0f) }
                    }
                    if (target == BlurTarget.PERSONS_AND_FACES || result.maskBitmap == null) {
                        for (face in result.faceBounds) {
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            normalizedDetections.add(
                                RectF(
                                    ((face.left - padW) / w).coerceIn(0f, 1f),
                                    ((face.top - padTop) / h).coerceIn(0f, 1f),
                                    ((face.right + padW) / w).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / h).coerceIn(0f, 1f)
                                )
                            )
                            detectedAnglesDeg.add(0f)
                        }
                    }
                }
            }

            return TargetExtractionResult(
                normalizedBounds = normalizedDetections,
                eyeAnglesDeg = detectedAnglesDeg
            )
        }
    }
}
