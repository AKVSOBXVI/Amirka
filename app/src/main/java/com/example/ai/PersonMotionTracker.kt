package com.example.ai

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import android.os.SystemClock
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.TrackMatchState
import com.example.domain.model.toNormRect
import com.example.domain.model.toRectF
import com.example.shared.SharedMotionTracker
import com.example.shared.SharedSubframeMotionDelta
import com.example.shared.SharedTrackMatchState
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
    val lastSeenElapsedMs: Long = 0L,
    val velocityPerSecX: Float = 0f,
    val velocityPerSecY: Float = 0f,
    val accelPerSecX: Float = 0f,
    val accelPerSecY: Float = 0f,
    val isLocked: Boolean = false,
    val matchState: TrackMatchState = if (isLocked) TrackMatchState.MATCHED_LOCKED else TrackMatchState.PENDING_TRIAGE,
    val isEligibleMatch: Boolean = (matchState != TrackMatchState.EXCLUDED)
) {
    fun predictedBounds(leadScale: Float = 0.65f, padRatio: Float = 0.18f): RectF {
        val padW = bounds.width() * padRatio
        val padH = bounds.height() * padRatio
        val shiftX = (velocityX + accelPerSecX * 0.008f) * leadScale
        val shiftY = (velocityY + accelPerSecY * 0.008f) * leadScale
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
    private val trackerLock = Any()

    private val sharedTracker = SharedMotionTracker(
        maxMissedFrames = maxMissedFrames,
        holdGracePeriodMs = holdGracePeriodMs,
        strictExpirationTtlMs = strictExpirationTtlMs,
        monotonicClockMs = ::safeElapsedRealtime
    )

    fun reset() {
        synchronized(trackerLock) {
            sharedTracker.reset()
        }
    }

    fun lockedTrackId(): Int? =
        synchronized(trackerLock) {
            sharedTracker.getLockedTrackId()
        }

    fun currentTracks(): List<TrackedPersonRegion> =
        synchronized(trackerLock) {
            sharedTracker.currentTracks().map { it.toAndroid() }
        }

    /**
     * Sub-frame 2000 FPS interpolation query returning smoothly interpolated/extrapolated
     * target bounds at [nowElapsedMs] or [nowElapsedNanos] without stalling between ML detector scans.
     */
    fun interpolateAt(
        nowElapsedMs: Long = safeElapsedRealtime(),
        leadScale: Float = 0.76f,
        padRatio: Float = 0.14f
    ): List<RectF> = interpolateAtNanos(
        nowElapsedNanos = nowElapsedMs * 1_000_000L,
        leadScale = leadScale,
        padRatio = padRatio
    )

    fun interpolateAtNanos(
        nowElapsedNanos: Long = System.nanoTime(),
        leadScale: Float = 0.76f,
        padRatio: Float = 0.14f
    ): List<RectF> =
        synchronized(trackerLock) {
            sharedTracker.interpolateTracksAtNanos(nowElapsedNanos)
                .map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio).toRectF() }
        }

    fun interpolateTrackedRegionsAtNanos(
        nowElapsedNanos: Long = System.nanoTime(),
        leadScale: Float = 0.76f,
        padRatio: Float = 0.14f
    ): List<TrackedPersonRegion> =
        synchronized(trackerLock) {
            sharedTracker.interpolateTracksAtNanos(nowElapsedNanos)
                .map { region ->
                    region.copy(bounds = region.predictedBounds(leadScale = leadScale, padRatio = padRatio))
                        .toAndroid()
                }
        }

    /**
     * Computes average sub-frame normalized translation offset between [anchorElapsedMs]
     * (when the last blur bitmap was generated) and [nowElapsedMs] / [nowElapsedNanos] at 2000 FPS cadence.
     */
    fun subframeDeltaSince(
        anchorElapsedMs: Long,
        nowElapsedMs: Long = safeElapsedRealtime()
    ): Pair<Float, Float> = subframeDeltaSinceNanos(
        anchorElapsedMs = anchorElapsedMs,
        nowElapsedNanos = nowElapsedMs * 1_000_000L
    )

    fun subframeDeltaSinceNanos(
        anchorElapsedMs: Long,
        nowElapsedNanos: Long = System.nanoTime()
    ): Pair<Float, Float> = subframeDeltaFromAnchorNanos(
        anchorElapsedNanos = if (anchorElapsedMs > 0L) anchorElapsedMs * 1_000_000L else 0L,
        nowElapsedNanos = nowElapsedNanos
    )

    fun subframeDeltaFromAnchorNanos(
        anchorElapsedNanos: Long,
        nowElapsedNanos: Long = System.nanoTime()
    ): Pair<Float, Float> {
        val t = subframeTransformFromAnchorNanos(
            anchorElapsedNanos = anchorElapsedNanos,
            nowElapsedNanos = nowElapsedNanos
        )
        return t.dxNorm to t.dyNorm
    }

    fun subframeTransformFromAnchorNanos(
        anchorElapsedNanos: Long,
        nowElapsedNanos: Long = System.nanoTime()
    ): SharedSubframeMotionDelta = synchronized(trackerLock) {
        sharedTracker.subframeTransformSinceNanos(
            anchorElapsedNanos = anchorElapsedNanos,
            nowElapsedNanos = nowElapsedNanos,
            maxHoldMs = VIDEO_OCCLUSION_GRACE_MS
        )
    }

    /**
     * Immediately removes any held/missed track that overlaps a face explicitly rejected
     * by gender filtering so an opposite-gender person never inherits stale Hold blur.
     */
    fun evictTracksOverlapping(
        rejectedNormalizedBounds: List<RectF>,
        protectedNormalizedBounds: List<RectF> = emptyList()
    ) {
        synchronized(trackerLock) {
            sharedTracker.evictTracksOverlapping(
                rejectedNormalizedBounds = rejectedNormalizedBounds.map { it.toNormRect() },
                protectedNormalizedBounds = protectedNormalizedBounds.map { it.toNormRect() }
            )
        }
    }

    fun evictTracksByIds(trackIds: Set<Int>) {
        if (trackIds.isEmpty()) return
        synchronized(trackerLock) {
            sharedTracker.evictTracksByIds(trackIds)
        }
    }

    /**
     * Refreshes the hold grace timestamp when a frame is confirmed static/paused so
     * active blur tracks do not expire while the subject remains stationary on screen.
     */
    fun refreshHold(nowElapsedMs: Long = safeElapsedRealtime()): List<TrackedPersonRegion> =
        synchronized(trackerLock) {
            sharedTracker.refreshHold(nowElapsedMs).map { it.toAndroid() }
        }

    fun pruneExpiredTracks(nowElapsedMs: Long = safeElapsedRealtime()): List<TrackedPersonRegion> =
        synchronized(trackerLock) {
            sharedTracker.pruneExpiredTracks(nowElapsedMs).map { it.toAndroid() }
        }

    /**
     * Updates active tracks with newly detected normalized [0..1] bounding boxes.
     * Applies adaptive EMA smoothing and retains missed tracks within [holdGracePeriodMs]
     * or [maxMissedFrames] to keep blur continuous across transient detection drops.
     */
    fun update(
        detectedNormalizedBounds: List<RectF>,
        nowElapsedMs: Long = safeElapsedRealtime()
    ): List<TrackedPersonRegion> =
        synchronized(trackerLock) {
            sharedTracker.update(
                detectedNormalizedBounds = detectedNormalizedBounds.map { it.toNormRect() },
                nowElapsedMs = nowElapsedMs
            ).map { it.toAndroid() }
        }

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
        maxHoldMissedFrames: Int = 18,
        nowElapsedNanos: Long = nowElapsedMs * 1_000_000L
    ): TrackedPersistenceResult {
        val res = synchronized(trackerLock) {
            sharedTracker.updateWithPersistence(
                detectedNormalizedBounds = detectedNormalizedBounds.map { it.toNormRect() },
                nowElapsedMs = nowElapsedMs,
                foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
                sceneCut = sceneCut,
                backgroundDepartureConfirmed = backgroundDepartureConfirmed,
                antiFlickerGraceMs = antiFlickerGraceMs,
                occlusionGraceMs = occlusionGraceMs,
                maxHoldMissedFrames = maxHoldMissedFrames,
                nowElapsedNanos = nowElapsedNanos
            )
        }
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
        lastSeenElapsedMs = lastSeenElapsedMs,
        velocityPerSecX = velocityPerSecX,
        velocityPerSecY = velocityPerSecY,
        accelPerSecX = accelPerSecX,
        accelPerSecY = accelPerSecY,
        isLocked = isLocked,
        matchState = when (matchState) {
            SharedTrackMatchState.MATCHED_LOCKED -> TrackMatchState.MATCHED_LOCKED
            SharedTrackMatchState.PENDING_TRIAGE -> TrackMatchState.PENDING_TRIAGE
            SharedTrackMatchState.EXCLUDED -> TrackMatchState.EXCLUDED
        },
        isEligibleMatch = isEligibleMatch
    )

    companion object {
        /**
         * معدل القراءة والتتبع الفائق على الشاشة (قابل للتعديل بوضوح):
         * - [SCAN_RATE_HZ] = 2000: تحديث وتتبع الموقع 2000 مرة في الثانية (فاصل 0.5ms / 500,000ns).
         * - [TARGET_FPS] = 2000: معدل التحديث والاستيفاء الزمني المستهدف.
         * - [PERSISTENCE_MS] = 1800ms: مهلة احتفاظ تمنع سقوط القناع أثناء الحركة السريعة.
         */
        const val SCAN_RATE_HZ = SharedMotionTracker.SCAN_RATE_HZ
        const val TARGET_FPS = SharedMotionTracker.TARGET_FPS
        const val PERSISTENCE_MS = SharedMotionTracker.PERSISTENCE_MS
        const val SCAN_INTERVAL_MS = SharedMotionTracker.SCAN_INTERVAL_MS
        const val SCAN_INTERVAL_NANOS = SharedMotionTracker.SCAN_INTERVAL_NANOS
        const val TARGET_FRAME_INTERVAL_MS = SharedMotionTracker.TARGET_FRAME_INTERVAL_MS
        const val TARGET_SUBFRAME_STEP_MS = SharedMotionTracker.TARGET_SUBFRAME_STEP_MS
        const val TARGET_FRAME_INTERVAL_NANOS = SharedMotionTracker.TARGET_FRAME_INTERVAL_NANOS

        const val DEFAULT_SAFETY_PADDING_RATIO = 0.15f
        const val MIN_ANTI_FLICKER_HOLD_MS = 200L
        const val ANTI_FLICKER_GRACE_MS = 320L
        const val OCCLUSION_PERSISTENCE_GRACE_MS = 550L

        const val KALMAN_EMA_ALPHA = SharedMotionTracker.KALMAN_EMA_ALPHA

        /**
         * إعدادات مهلة الاحتفاظ بالتتبع في الفيديو والكاميرا والشاشة (لا تقل عن 1800ms):
         * - [VIDEO_MIN_HOLD_GRACE_MS] = 1800ms: الحد الأدنى للاحتفاظ بالهدف حتى مع الحركة السريعة.
         * - [VIDEO_ANTI_FLICKER_GRACE_MS] = 1800ms: مدة التتبع السلس أثناء الحركة السريعة وغباش الحركة.
         * - [VIDEO_OCCLUSION_GRACE_MS] = 1950ms: مدة التتبع عند مرور يد أو التفاف الرأس أو عائق جزئي.
         * - [VIDEO_MAX_HOLD_MISSED_FRAMES] = 3600: سقف الخطوات المفقودة حتى عند معدل 2000 Hz.
         */
        const val VIDEO_MIN_HOLD_GRACE_MS = PERSISTENCE_MS
        const val VIDEO_ANTI_FLICKER_GRACE_MS = SharedMotionTracker.TARGET_HOLD_TIMEOUT_MS
        const val VIDEO_OCCLUSION_GRACE_MS = 1950L
        const val VIDEO_MAX_HOLD_MISSED_FRAMES = SharedMotionTracker.TARGET_MAX_HOLD_MISSED_FRAMES

        const val DEFAULT_STALE_BOX_TTL_MS = 320L
        const val DEFAULT_ABSENCE_CONFIRM_FRAMES = 3

        fun safeElapsedRealtime(): Long =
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
                if (boxW >= max(2, w / 64) && boxH >= max(3, h / 48)) {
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
                            if (region.isRevealingBodyOverride) {
                                normalizedDetections.add(
                                    RectF(
                                        (region.bounds.left / w).coerceIn(0f, 1f),
                                        (region.bounds.top / h).coerceIn(0f, 1f),
                                        (region.bounds.right / w).coerceIn(0f, 1f),
                                        (region.bounds.bottom / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(0f)
                                continue
                            }
                            if (region.isFullBodyFallback) {
                                // Strict EYES_ONLY mode never emits a full/lower body rectangle.
                                continue
                            }
                            val outerR = region.rightEyeOuterCorner
                            val outerL = region.leftEyeOuterCorner
                            val left = region.leftEyeCenter
                            val right = region.rightEyeCenter
                            val yawScale = 1f + (abs(region.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)
                            if (outerR != null && outerL != null) {
                                val screenLeft = if (outerR.x <= outerL.x) outerR else outerL
                                val screenRight = if (outerR.x <= outerL.x) outerL else outerR
                                val dx = screenRight.x - screenLeft.x
                                val dy = screenRight.y - screenLeft.y
                                val spanDist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                                    .coerceAtLeast(region.bounds.width() * 0.42f)
                                val midX = (screenLeft.x + screenRight.x) * 0.5f
                                val midY = (screenLeft.y + screenRight.y) * 0.5f
                                val halfW = max(spanDist * 0.54f, region.bounds.width() * 0.48f) * yawScale
                                val halfH = max(
                                    spanDist * 0.135f,
                                    max(region.eyeHeight * 1.18f, region.bounds.height() * 0.095f)
                                )
                                val angle = if (abs(dx) > 2f) {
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
                            } else if (left != null && right != null) {
                                val screenLeft = if (left.x <= right.x) left else right
                                val screenRight = if (left.x <= right.x) right else left
                                val dx = screenRight.x - screenLeft.x
                                val dy = screenRight.y - screenLeft.y
                                val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                                    .coerceAtLeast(region.bounds.width() * 0.34f)
                                val midX = (screenLeft.x + screenRight.x) * 0.5f
                                val midY = (screenLeft.y + screenRight.y) * 0.5f
                                val halfW = max(dist * 1.16f, region.bounds.width() * 0.50f) * yawScale
                                val halfH = max(
                                    dist * 0.24f,
                                    max(region.eyeHeight * 1.18f, region.bounds.height() * 0.095f)
                                )
                                val angle = if (abs(dx) > 2f) {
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
                                val halfW = region.bounds.width() * 0.44f * yawScale
                                val halfH = max(region.eyeHeight * 1.15f, region.bounds.height() * 0.095f)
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
                                val eyeY = b.top + b.height() * 0.38f
                                val halfW = b.width() * 0.46f * yawScale
                                val halfH = b.height() * 0.095f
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
                    }
                }

                BlurTarget.FULL_FACE -> {
                    if (result.faceRegions.isNotEmpty()) {
                        for (region in result.faceRegions) {
                            if (region.isRevealingBodyOverride) {
                                normalizedDetections.add(
                                    RectF(
                                        (region.bounds.left / w).coerceIn(0f, 1f),
                                        (region.bounds.top / h).coerceIn(0f, 1f),
                                        (region.bounds.right / w).coerceIn(0f, 1f),
                                        (region.bounds.bottom / h).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(0f)
                                continue
                            }
                            val face = if (region.isFullBodyFallback) {
                                deriveHeadBoxFromBody(region.bounds)
                            } else {
                                region.bounds
                            }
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
                            val headBox = deriveHeadBoxFromBody(blob)
                            normalizedDetections.add(
                                RectF(
                                    headBox.left.coerceIn(0f, 1f),
                                    headBox.top.coerceIn(0f, 1f),
                                    headBox.right.coerceIn(0f, 1f),
                                    headBox.bottom.coerceIn(0f, 1f)
                                )
                            )
                            detectedAnglesDeg.add(0f)
                        }
                    }
                }

                BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> {
                    val blobs = if (result.maskBitmap != null) {
                        extractNormalizedPersonBlobs(maskBitmap = result.maskBitmap, padRatio = 0.20f)
                    } else {
                        emptyList()
                    }
                    val faceEntries = ArrayList<Pair<RectF, Float>>()
                    if (result.faceRegions.isNotEmpty()) {
                        for (region in result.faceRegions) {
                            val face = region.bounds
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            faceEntries.add(
                                RectF(
                                    ((face.left - padW) / w).coerceIn(0f, 1f),
                                    ((face.top - padTop) / h).coerceIn(0f, 1f),
                                    ((face.right + padW) / w).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / h).coerceIn(0f, 1f)
                                ) to region.headEulerAngleZ.coerceIn(-55f, 55f)
                            )
                        }
                    } else {
                        for (face in result.faceBounds) {
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            faceEntries.add(
                                RectF(
                                    ((face.left - padW) / w).coerceIn(0f, 1f),
                                    ((face.top - padTop) / h).coerceIn(0f, 1f),
                                    ((face.right + padW) / w).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / h).coerceIn(0f, 1f)
                                ) to 0f
                            )
                        }
                    }

                    val matchedFaceIndices = BooleanArray(faceEntries.size)
                    for (blob in blobs) {
                        val unified = RectF(blob)
                        var unifiedAngle = 0f
                        for (fIdx in faceEntries.indices) {
                            val (fRect, fAngle) = faceEntries[fIdx]
                            val padReachX = max(fRect.width() * 1.15f, 0.08f)
                            val aboveReachY = max(fRect.height() * 1.90f, 0.22f)
                            val belowReachY = max(fRect.height() * 0.40f, 0.06f)
                            val nearBlob = fRect.centerX() in (blob.left - padReachX)..(blob.right + padReachX) &&
                                fRect.centerY() in (blob.top - aboveReachY)..(blob.bottom + belowReachY)
                            if (RectF.intersects(blob, fRect) || nearBlob) {
                                unified.union(fRect)
                                unifiedAngle = fAngle
                                matchedFaceIndices[fIdx] = true
                            }
                        }
                        normalizedDetections.add(unified)
                        detectedAnglesDeg.add(unifiedAngle)
                    }

                    for (fIdx in faceEntries.indices) {
                        if (!matchedFaceIndices[fIdx]) {
                            normalizedDetections.add(faceEntries[fIdx].first)
                            detectedAnglesDeg.add(faceEntries[fIdx].second)
                        }
                    }
                }
            }

            return TargetExtractionResult(
                normalizedBounds = normalizedDetections,
                eyeAnglesDeg = detectedAnglesDeg
            )
        }

        internal fun deriveHeadBoxFromBody(body: RectF): RectF {
            val bw = body.width().coerceAtLeast(1e-4f)
            val bh = body.height().coerceAtLeast(1e-4f)
            val isCloseUpOrBust = bh <= bw * 1.55f
            val headHeight = if (isCloseUpOrBust) {
                min(bh * 0.72f, bw * 1.25f)
            } else {
                min(bh * 0.34f, bw * 1.15f)
            }
            val headWidthPad = if (isCloseUpOrBust) 0f else bw * 0.08f
            val left = body.left + headWidthPad
            val right = (body.right - headWidthPad).coerceAtLeast(left + bw * 0.4f)
            val bottom = (body.top + headHeight).coerceIn(body.top + min(bh, bh * 0.16f), body.bottom)
            return RectF(left, body.top, right, bottom)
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

                val matchedPrev = if (previousPredictedBounds.isNotEmpty() && previousAnglesDeg.isNotEmpty()) {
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

                val resolved = when {
                    matchedDetected != null && matchedPrev != null ->
                        matchedPrev * (1f - KALMAN_EMA_ALPHA) + matchedDetected * KALMAN_EMA_ALPHA
                    matchedDetected != null -> matchedDetected
                    matchedPrev != null -> matchedPrev
                    else -> 0f
                }
                resolved.coerceIn(-55f, 55f)
            }
        }
    }
}

/**
 * Maintains per-Track-ID facial contours and tilt angles across video frames so that:
 * 1) Detected frames snap smoothly onto the Kalman/EMA-smoothed, velocity-led track center.
 * 2) Missed/motion-blurred/partially-occluded frames carry forward the exact facial contour
 *    gliding along the track's momentum without shape popping or flicker.
 */
class VideoTrackFaceCache {
    private data class CachedTrackedFace(
        val region: DetectedFaceRegion,
        val rawNormBounds: RectF,
        val anchorNormCenterX: Float,
        val anchorNormCenterY: Float,
        val frameWidth: Int,
        val frameHeight: Int
    )

    data class StabilizedVideoFrame(
        val detection: DetectionMaskResult,
        val fallbackTrackedNorms: List<RectF>,
        val fallbackTrackedAngles: List<Float>
    )

    private val cachedByTrackId = mutableMapOf<Int, CachedTrackedFace>()
    private val smoothedAnglesByTrackId = mutableMapOf<Int, Float>()

    fun reset() {
        cachedByTrackId.clear()
        smoothedAnglesByTrackId.clear()
    }

    fun stabilizeDetectionForTracks(
        rawDetection: DetectionMaskResult,
        rawExtractedBounds: List<RectF>,
        tracked: List<TrackedPersonRegion>,
        predictedBounds: List<RectF>,
        predictedAngles: List<Float>,
        frameWidth: Int,
        frameHeight: Int,
        leadScale: Float,
        blurTarget: BlurTarget = BlurTarget.FULL_FACE
    ): StabilizedVideoFrame {
        if (tracked.isEmpty()) {
            cachedByTrackId.clear()
            smoothedAnglesByTrackId.clear()
            return StabilizedVideoFrame(
                detection = rawDetection,
                fallbackTrackedNorms = predictedBounds,
                fallbackTrackedAngles = predictedAngles
            )
        }

        val activeIds = tracked.map { it.trackId }.toSet()
        cachedByTrackId.keys.retainAll(activeIds)
        smoothedAnglesByTrackId.keys.retainAll(activeIds)

        val fw = frameWidth.coerceAtLeast(1).toFloat()
        val fh = frameHeight.coerceAtLeast(1).toFloat()
        val rawRegions = rawDetection.faceRegions
        val rawRegionNorms = rawRegions.mapIndexed { idx, r ->
            if (rawRegions.size == rawExtractedBounds.size) {
                rawExtractedBounds[idx]
            } else {
                RectF(
                    (r.bounds.left / fw).coerceIn(0f, 1f),
                    (r.bounds.top / fh).coerceIn(0f, 1f),
                    (r.bounds.right / fw).coerceIn(0f, 1f),
                    (r.bounds.bottom / fh).coerceIn(0f, 1f)
                )
            }
        }
        val usedRawIndices = BooleanArray(rawRegions.size)
        val resolvedRegions = ArrayList<DetectedFaceRegion>(tracked.size)
        val fallbackNorms = ArrayList<RectF>()
        val fallbackAngles = ArrayList<Float>()

        for (i in tracked.indices) {
            val track = tracked[i]
            val predRect = predictedBounds.getOrNull(i) ?: track.bounds
            val predAngle = predictedAngles.getOrElse(i) { 0f }

            val targetCenterX = (track.bounds.centerX() + track.velocityX * leadScale * 0.55f).coerceIn(0f, 1f)
            val targetCenterY = (track.bounds.centerY() + track.velocityY * leadScale * 0.55f).coerceIn(0f, 1f)

            // Match fresh detected face region only if track wasn't missed on this frame
            var bestRawIdx = -1
            if (track.framesMissed == 0 && rawRegions.isNotEmpty()) {
                var bestScore = 0.08f
                for (rIdx in rawRegions.indices) {
                    if (usedRawIndices[rIdx]) continue
                    val rn = rawRegionNorms[rIdx]
                    val score = normalizedMatchScore(track.bounds, rn)
                    if (score > bestScore) {
                        bestScore = score
                        bestRawIdx = rIdx
                    }
                }
            }

            if (bestRawIdx >= 0) {
                usedRawIndices[bestRawIdx] = true
                val rawRegion = rawRegions[bestRawIdx]
                val rawNorm = rawRegionNorms[bestRawIdx]
                val targetAngle = if (rawRegion.headEulerAngleZ != 0f) rawRegion.headEulerAngleZ else predAngle
                val prevAngle = smoothedAnglesByTrackId[track.trackId]
                val emaAngle = if (prevAngle == null) {
                    targetAngle
                } else {
                    (prevAngle * (1f - PersonMotionTracker.KALMAN_EMA_ALPHA) +
                        targetAngle * PersonMotionTracker.KALMAN_EMA_ALPHA).coerceIn(-55f, 55f)
                }
                smoothedAnglesByTrackId[track.trackId] = emaAngle

                // Keep freshly detected frames locked dead-center on the true face position (with subtle
                // forward lead during rapid motion, and tiny jitter damping only when nearly stationary)
                // so the mask never lags behind moving faces.
                val prevCached = cachedByTrackId[track.trackId]
                val speedNorm = hypot(track.velocityX.toDouble(), track.velocityY.toDouble()).toFloat()
                val jitterCeiling = min(0.003f, max(0.001f, rawNorm.width() * 0.04f))
                val jitterDx = if (prevCached != null &&
                    prevCached.frameWidth == frameWidth &&
                    prevCached.frameHeight == frameHeight &&
                    speedNorm < jitterCeiling
                ) {
                    val deltaRawX = rawNorm.centerX() - prevCached.rawNormBounds.centerX()
                    val deltaRawY = rawNorm.centerY() - prevCached.rawNormBounds.centerY()
                    if (hypot(deltaRawX.toDouble(), deltaRawY.toDouble()) < jitterCeiling) {
                        (-deltaRawX * 0.35f * fw) to (-deltaRawY * 0.35f * fh)
                    } else {
                        0f to 0f
                    }
                } else {
                    0f to 0f
                }
                val speedXAbs = abs(track.velocityX)
                val forwardLeadX = if (speedXAbs >= 0.006f) {
                    val accelKickX = (track.accelPerSecX * 0.0005f).coerceIn(-0.012f, 0.012f)
                    val gainX = if (speedXAbs >= 0.022f) 0.36f else 0.26f
                    (track.velocityX * leadScale * gainX + accelKickX).coerceIn(-0.055f, 0.055f) * fw
                } else {
                    0f
                }
                val forwardLeadY = if (speedNorm >= 0.008f) {
                    val accelKickY = (track.accelPerSecY * 0.0004f).coerceIn(-0.009f, 0.009f)
                    (track.velocityY * leadScale * 0.24f + accelKickY).coerceIn(-0.035f, 0.035f) * fh
                } else {
                    0f
                }
                val aligned = translateFaceRegion(
                    region = rawRegion,
                    dxPx = jitterDx.first + forwardLeadX,
                    dyPx = jitterDx.second + forwardLeadY,
                    frameW = fw,
                    frameH = fh,
                    overrideAngleDeg = emaAngle
                )
                resolvedRegions.add(aligned)
                cachedByTrackId[track.trackId] = CachedTrackedFace(
                    region = aligned,
                    rawNormBounds = RectF(rawNorm),
                    anchorNormCenterX = targetCenterX,
                    anchorNormCenterY = targetCenterY,
                    frameWidth = frameWidth,
                    frameHeight = frameHeight
                )
            } else {
                val cached = cachedByTrackId[track.trackId]
                val coastAngle = smoothedAnglesByTrackId[track.trackId] ?: predAngle
                if (cached != null) {
                    val scaledCached = if (cached.frameWidth == frameWidth && cached.frameHeight == frameHeight) {
                        cached.region
                    } else {
                        scaleFaceRegion(
                            region = cached.region,
                            scaleX = fw / cached.frameWidth.coerceAtLeast(1).toFloat(),
                            scaleY = fh / cached.frameHeight.coerceAtLeast(1).toFloat()
                        )
                    }
                    val dxPx = (targetCenterX - cached.anchorNormCenterX) * fw
                    val dyPx = (targetCenterY - cached.anchorNormCenterY) * fh
                    val coasted = translateFaceRegion(
                        region = scaledCached,
                        dxPx = dxPx,
                        dyPx = dyPx,
                        frameW = fw,
                        frameH = fh,
                        overrideAngleDeg = coastAngle
                    )
                    resolvedRegions.add(coasted)
                    val isBodyTarget = blurTarget == BlurTarget.FULL_PERSON ||
                        blurTarget == BlurTarget.PERSONS_AND_FACES
                    val coastNormH = (coasted.bounds.height() / fh).coerceAtLeast(1e-4f)
                    val coastNormW = (coasted.bounds.width() / fw).coerceAtLeast(1e-4f)
                    if (isBodyTarget &&
                        rawDetection.maskBitmap == null &&
                        !coasted.isFullBodyFallback &&
                        (predRect.height() > coastNormH * 1.35f || predRect.width() > coastNormW * 1.35f)
                    ) {
                        fallbackNorms.add(predRect)
                        fallbackAngles.add(coastAngle)
                    }
                } else {
                    fallbackNorms.add(predRect)
                    fallbackAngles.add(coastAngle)
                }
            }
        }

        // Preserve any remaining freshly detected face regions not yet matched
        for (rIdx in rawRegions.indices) {
            if (!usedRawIndices[rIdx]) {
                resolvedRegions.add(rawRegions[rIdx])
            }
        }

        val stabilizedDetection = rawDetection.copy(
            faceRegions = resolvedRegions,
            faceBounds = resolvedRegions.map { it.bounds },
            detectedFacesCount = max(rawDetection.detectedFacesCount, resolvedRegions.size)
        )
        return StabilizedVideoFrame(
            detection = stabilizedDetection,
            fallbackTrackedNorms = fallbackNorms,
            fallbackTrackedAngles = fallbackAngles
        )
    }

    private fun normalizedMatchScore(trackBounds: RectF, candidate: RectF): Float {
        val interL = max(trackBounds.left, candidate.left)
        val interT = max(trackBounds.top, candidate.top)
        val interR = min(trackBounds.right, candidate.right)
        val interB = min(trackBounds.bottom, candidate.bottom)
        val interW = max(0f, interR - interL)
        val interH = max(0f, interB - interT)
        val interArea = interW * interH
        val candArea = (candidate.width() * candidate.height()).coerceAtLeast(1e-6f)
        val trackArea = (trackBounds.width() * trackBounds.height()).coerceAtLeast(1e-6f)
        val unionArea = trackArea + candArea - interArea
        val iou = if (unionArea > 0f) interArea / unionArea else 0f
        val containment = interArea / min(candArea, trackArea)
        val dx = trackBounds.centerX() - candidate.centerX()
        val dy = trackBounds.centerY() - candidate.centerY()
        val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (iou <= 0f && containment <= 0.1f && dist > 0.36f) return 0f
        val proximity = (1f - (dist / 0.44f)).coerceIn(0f, 1f)
        return max(iou * 0.55f + proximity * 0.45f, containment * 0.78f + proximity * 0.22f)
    }

    private fun translateFaceRegion(
        region: DetectedFaceRegion,
        dxPx: Float,
        dyPx: Float,
        frameW: Float,
        frameH: Float,
        overrideAngleDeg: Float? = null
    ): DetectedFaceRegion {
        val targetAngle = overrideAngleDeg ?: region.headEulerAngleZ
        val deltaAngle = targetAngle - region.headEulerAngleZ
        val shouldRotate = abs(deltaAngle) > 1.5f
        if (abs(dxPx) < 0.25f && abs(dyPx) < 0.25f && !shouldRotate && overrideAngleDeg == null) {
            return region
        }

        val cx = (region.bounds.centerX() + dxPx).coerceIn(0f, frameW)
        val cy = (region.bounds.centerY() + dyPx).coerceIn(0f, frameH)
        val rad = if (shouldRotate) Math.toRadians(deltaAngle.toDouble()) else 0.0
        val cosA = if (shouldRotate) kotlin.math.cos(rad).toFloat() else 1f
        val sinA = if (shouldRotate) kotlin.math.sin(rad).toFloat() else 0f

        fun shiftRect(r: RectF): RectF = RectF(
            (r.left + dxPx).coerceIn(0f, frameW),
            (r.top + dyPx).coerceIn(0f, frameH),
            (r.right + dxPx).coerceIn(0f, frameW),
            (r.bottom + dyPx).coerceIn(0f, frameH)
        )
        fun shiftPt(p: PointF): PointF {
            val sx = p.x + dxPx
            val sy = p.y + dyPx
            return if (!shouldRotate) {
                PointF(sx.coerceIn(0f, frameW), sy.coerceIn(0f, frameH))
            } else {
                val rx = sx - cx
                val ry = sy - cy
                PointF(
                    (cx + rx * cosA - ry * sinA).coerceIn(0f, frameW),
                    (cy + rx * sinA + ry * cosA).coerceIn(0f, frameH)
                )
            }
        }
        return region.copy(
            bounds = shiftRect(region.bounds),
            faceContour = region.faceContour.map(::shiftPt),
            leftEyeCenter = region.leftEyeCenter?.let(::shiftPt),
            rightEyeCenter = region.rightEyeCenter?.let(::shiftPt),
            rightEyeOuterCorner = region.rightEyeOuterCorner?.let(::shiftPt),
            leftEyeOuterCorner = region.leftEyeOuterCorner?.let(::shiftPt),
            headEulerAngleZ = targetAngle,
            facialFeaturesBounds = region.facialFeaturesBounds?.let(::shiftRect),
            facialFeaturesContour = region.facialFeaturesContour.map(::shiftPt)
        )
    }

    private fun scaleFaceRegion(
        region: DetectedFaceRegion,
        scaleX: Float,
        scaleY: Float
    ): DetectedFaceRegion {
        if (abs(scaleX - 1f) < 0.01f && abs(scaleY - 1f) < 0.01f) return region
        fun scaleRect(r: RectF): RectF = RectF(
            r.left * scaleX,
            r.top * scaleY,
            r.right * scaleX,
            r.bottom * scaleY
        )
        fun scalePt(p: PointF): PointF = PointF(p.x * scaleX, p.y * scaleY)
        return region.copy(
            bounds = scaleRect(region.bounds),
            faceContour = region.faceContour.map(::scalePt),
            leftEyeCenter = region.leftEyeCenter?.let(::scalePt),
            rightEyeCenter = region.rightEyeCenter?.let(::scalePt),
            rightEyeOuterCorner = region.rightEyeOuterCorner?.let(::scalePt),
            leftEyeOuterCorner = region.leftEyeOuterCorner?.let(::scalePt),
            eyeWidth = region.eyeWidth * scaleX,
            eyeHeight = region.eyeHeight * scaleY,
            facialFeaturesBounds = region.facialFeaturesBounds?.let(::scaleRect),
            facialFeaturesContour = region.facialFeaturesContour.map(::scalePt)
        )
    }
}
