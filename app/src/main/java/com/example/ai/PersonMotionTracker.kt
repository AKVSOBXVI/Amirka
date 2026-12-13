package com.example.ai

import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.toNormRect
import com.example.domain.model.toRectF
import com.example.shared.SharedMotionTracker
import com.example.shared.SharedTrackedRegion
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
    maxMissedFrames: Int = 14,
    holdGracePeriodMs: Long = 1200L,
    strictExpirationTtlMs: Long? = null
) {
    private val sharedTracker = SharedMotionTracker(
        maxMissedFrames = maxMissedFrames,
        holdGracePeriodMs = holdGracePeriodMs,
        strictExpirationTtlMs = strictExpirationTtlMs,
        monotonicClockMs = ::safeElapsedRealtime
    )

    fun reset() {
        sharedTracker.reset()
    }

    fun currentTracks(): List<TrackedPersonRegion> =
        sharedTracker.currentTracks().map { it.toAndroid() }

    /**
     * Immediately removes any held/missed track that overlaps a face explicitly rejected
     * by gender filtering so an opposite-gender person never inherits stale Hold blur.
     */
    fun evictTracksOverlapping(
        rejectedNormalizedBounds: List<RectF>,
        protectedNormalizedBounds: List<RectF> = emptyList()
    ) {
        sharedTracker.evictTracksOverlapping(
            rejectedNormalizedBounds = rejectedNormalizedBounds.map { it.toNormRect() },
            protectedNormalizedBounds = protectedNormalizedBounds.map { it.toNormRect() }
        )
    }

    /**
     * Refreshes the hold grace timestamp when a frame is confirmed static/paused so
     * active blur tracks do not expire while the subject remains stationary on screen.
     */
    fun refreshHold(nowElapsedMs: Long = safeElapsedRealtime()): List<TrackedPersonRegion> =
        sharedTracker.refreshHold(nowElapsedMs).map { it.toAndroid() }

    fun pruneExpiredTracks(nowElapsedMs: Long = safeElapsedRealtime()): List<TrackedPersonRegion> =
        sharedTracker.pruneExpiredTracks(nowElapsedMs).map { it.toAndroid() }

    /**
     * Updates active tracks with newly detected normalized [0..1] bounding boxes.
     * Applies adaptive EMA smoothing and retains missed tracks within [holdGracePeriodMs]
     * or [maxMissedFrames] to keep blur continuous across transient detection drops.
     */
    fun update(
        detectedNormalizedBounds: List<RectF>,
        nowElapsedMs: Long = safeElapsedRealtime()
    ): List<TrackedPersonRegion> =
        sharedTracker.update(
            detectedNormalizedBounds = detectedNormalizedBounds.map { it.toNormRect() },
            nowElapsedMs = nowElapsedMs
        ).map { it.toAndroid() }

    data class TrackedPersistenceResult(
        val tracks: List<TrackedPersonRegion>,
        val heldByOcclusion: Boolean,
        val heldByAntiFlicker: Boolean,
        val clearedBySceneCutOrDeparture: Boolean
    )

    fun updateWithPersistence(
        detectedNormalizedBounds: List<RectF>,
        nowElapsedMs: Long = safeElapsedRealtime(),
        foregroundOcclusionConfirmed: Boolean = false,
        sceneCut: Boolean = false,
        backgroundDepartureConfirmed: Boolean = false,
        antiFlickerGraceMs: Long = ANTI_FLICKER_GRACE_MS,
        occlusionGraceMs: Long = OCCLUSION_PERSISTENCE_GRACE_MS,
        maxHoldMissedFrames: Int = 18
    ): TrackedPersistenceResult {
        val res = sharedTracker.updateWithPersistence(
            detectedNormalizedBounds = detectedNormalizedBounds.map { it.toNormRect() },
            nowElapsedMs = nowElapsedMs,
            foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
            sceneCut = sceneCut,
            backgroundDepartureConfirmed = backgroundDepartureConfirmed,
            antiFlickerGraceMs = antiFlickerGraceMs,
            occlusionGraceMs = occlusionGraceMs,
            maxHoldMissedFrames = maxHoldMissedFrames
        )
        return TrackedPersistenceResult(
            tracks = res.tracks.map { it.toAndroid() },
            heldByOcclusion = res.heldByOcclusion,
            heldByAntiFlicker = res.heldByAntiFlicker,
            clearedBySceneCutOrDeparture = res.clearedBySceneCutOrDeparture
        )
    }

    private fun SharedTrackedRegion.toAndroid(): TrackedPersonRegion = TrackedPersonRegion(
        trackId = trackId,
        bounds = bounds.toRectF(),
        velocityX = velocityX,
        velocityY = velocityY,
        framesMissed = framesMissed,
        lastSeenElapsedMs = lastSeenElapsedMs
    )

    companion object {
        const val DEFAULT_SAFETY_PADDING_RATIO = 0.15f
        const val MIN_ANTI_FLICKER_HOLD_MS = 200L
        const val ANTI_FLICKER_GRACE_MS = 320L
        const val OCCLUSION_PERSISTENCE_GRACE_MS = 550L
        const val DEFAULT_STALE_BOX_TTL_MS = 320L
        const val DEFAULT_ABSENCE_CONFIRM_FRAMES = 3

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
                            if (region.isFullBodyFallback) {
                                val b = region.bounds
                                normalizedDetections.add(
                                    RectF(
                                        (b.left / w).coerceIn(0f, 1f),
                                        (b.top / h).coerceIn(0f, 1f),
                                        (b.right / w).coerceIn(0f, 1f),
                                        (b.bottom / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(0f)
                                continue
                            }
                            val left = region.leftEyeCenter
                            val right = region.rightEyeCenter
                            val yawScale = 1f + (abs(region.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)
                            if (left != null && right != null) {
                                val screenLeft = if (left.x <= right.x) left else right
                                val screenRight = if (left.x <= right.x) right else left
                                val dx = screenRight.x - screenLeft.x
                                val dy = screenRight.y - screenLeft.y
                                val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                                    .coerceAtLeast(region.bounds.width() * 0.34f)
                                val midX = (screenLeft.x + screenRight.x) * 0.5f
                                val midY = (screenLeft.y + screenRight.y) * 0.5f
                                val halfW = max(dist * 1.05f, region.bounds.width() * 0.46f) * yawScale
                                val halfH = max(
                                    dist * 0.38f,
                                    max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f)
                                )
                                val angle = if (abs(dx) > 4f) {
                                    Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                                        .coerceIn(-55f, 55f)
                                } else {
                                    region.headEulerAngleZ.coerceIn(-55f, 55f)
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
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-55f, 55f))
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
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-55f, 55f))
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
                    if (result.faceRegions.isNotEmpty()) {
                        for (region in result.faceRegions) {
                            val face = region.bounds
                            if (region.isFullBodyFallback) {
                                normalizedDetections.add(
                                    RectF(
                                        (face.left / w).coerceIn(0f, 1f),
                                        (face.top / h).coerceIn(0f, 1f),
                                        (face.right / w).coerceIn(0f, 1f),
                                        (face.bottom / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(0f)
                                continue
                            }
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
                            detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-55f, 55f))
                        }
                    } else if (result.faceBounds.isNotEmpty()) {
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
                        if (result.faceRegions.isNotEmpty()) {
                            for (region in result.faceRegions) {
                                val face = region.bounds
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
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-55f, 55f))
                            }
                        } else {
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
            }

            return TargetExtractionResult(
                normalizedBounds = normalizedDetections,
                eyeAnglesDeg = detectedAnglesDeg
            )
        }

        fun matchAnglesToPredictedBounds(
            predictedBounds: List<RectF>,
            detectedBounds: List<RectF>,
            detectedAnglesDeg: List<Float>,
            previousPredictedBounds: List<RectF> = emptyList(),
            previousAnglesDeg: List<Float> = emptyList()
        ): List<Float> {
            if (predictedBounds.isEmpty()) return emptyList()
            return predictedBounds.mapIndexed { idx, pred ->
                val matchedDetected = if (detectedBounds.isNotEmpty() && detectedAnglesDeg.isNotEmpty()) {
                    var bestIdx = -1
                    var bestDistSq = Float.MAX_VALUE
                    val px = pred.centerX()
                    val py = pred.centerY()
                    val limit = max(max(pred.width(), pred.height()) * 1.1f, 0.25f)
                    val limitSq = limit * limit
                    detectedBounds.forEachIndexed { dIdx, det ->
                        val dx = det.centerX() - px
                        val dy = det.centerY() - py
                        val distSq = dx * dx + dy * dy
                        if (distSq <= limitSq && distSq < bestDistSq) {
                            bestDistSq = distSq
                            bestIdx = dIdx
                        }
                    }
                    if (bestIdx in detectedAnglesDeg.indices) detectedAnglesDeg[bestIdx] else null
                } else {
                    null
                }

                val matchedPrev = if (matchedDetected == null &&
                    previousPredictedBounds.isNotEmpty() &&
                    previousAnglesDeg.isNotEmpty()
                ) {
                    var bestIdx = -1
                    var bestDistSq = Float.MAX_VALUE
                    val px = pred.centerX()
                    val py = pred.centerY()
                    val limit = max(max(pred.width(), pred.height()) * 1.1f, 0.25f)
                    val limitSq = limit * limit
                    previousPredictedBounds.forEachIndexed { pIdx, prev ->
                        val dx = prev.centerX() - px
                        val dy = prev.centerY() - py
                        val distSq = dx * dx + dy * dy
                        if (distSq <= limitSq && distSq < bestDistSq) {
                            bestDistSq = distSq
                            bestIdx = pIdx
                        }
                    }
                    if (bestIdx in previousAnglesDeg.indices) {
                        previousAnglesDeg[bestIdx]
                    } else {
                        previousAnglesDeg.getOrNull(idx)
                    }
                } else {
                    null
                }

                (matchedDetected ?: matchedPrev ?: 0f).coerceIn(-55f, 55f)
            }
        }
    }
}
