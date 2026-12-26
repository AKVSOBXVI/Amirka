package com.aistudio.ghaddalbasar.khfpzm.ai

import android.graphics.RectF
import kotlin.math.abs

/**
 * Snapshot emitted by [SingleLayerBlurCoordinator] for VSYNC-aligned rendering.
 * Always targets [ActiveBlurLayer.LAYER_A] with unified normalized `[0..1]` bounds per TrackID.
 */
data class SingleLayerFrame(
    val trackId: String,
    val unifiedBounds: RectF,
    val activeLayer: ActiveBlurLayer = ActiveBlurLayer.LAYER_A,
    val layerAAlpha: Float = 1f,
    val velocityX: Float = 0f,
    val velocityY: Float = 0f,
    val isStaticFrozen: Boolean = false,
    val isPredictedHold: Boolean = false,
    val isOverrideLingerieBody: Boolean = false
)

/**
 * Single-layer (`LAYER_A` only) blur coordinator designed to eliminate layer-switching flicker,
 * frame-drop jumps, and empty-space ghost masks:
 * - Strictly requires a real non-blank, non-negative `trackId` and valid finite non-empty bounds.
 * - Freezes exact bounds (`velocity = 0`) inside the static deadzone for zero jitter on still images.
 * - Uses light bounded velocity prediction strictly within [holdTimeoutMs] across transient 1-2 frame misses.
 * - Clears state and returns `null` immediately once [holdTimeoutMs] expires (zero orphan masks in empty space,
 *   even for `OVERRIDE_LINGERIE_BODY`).
 */
class SingleLayerBlurCoordinator(
    private val holdTimeoutMs: Long = DEFAULT_HOLD_TIMEOUT_MS,
    private val staticCenterDeadzone: Float = FocusedGenderBlurEngine.STATIC_CENTER_DEADZONE,
    private val staticSizeDeadzone: Float = FocusedGenderBlurEngine.STATIC_SIZE_DEADZONE,
    private val maxPredictShiftNorm: Float = FocusedGenderBlurEngine.MAX_TEMP_MISS_SHIFT_NORM,
    private val followAlpha: Float = 0.90f
) {
    private val lastBounds = RectF()
    private var hasTarget = false
    private var lastGoodTimestampMs = 0L
    private var velocityX = 0f
    private var velocityY = 0f
    private var isStaticFrozen = false
    private var lastTrackId = ""
    private var lastOverride = false

    fun step(
        trackId: String,
        detectedBounds: RectF?,
        nowMs: Long,
        isStaticFrame: Boolean = false,
        isOverrideLingerieBody: Boolean = false
    ): SingleLayerFrame? {
        if (!isRealTrackId(trackId)) {
            return null
        }

        val validFresh = detectedBounds != null && isValidFiniteNonEmptyRect(detectedBounds)
        if (validFresh) {
            val incoming = clampNormalizedRect(detectedBounds)
            if (!hasTarget || lastTrackId != trackId) {
                lastBounds.set(incoming)
                velocityX = 0f
                velocityY = 0f
                isStaticFrozen = isStaticFrame
                lastTrackId = trackId
                hasTarget = true
                lastGoodTimestampMs = nowMs
                lastOverride = isOverrideLingerieBody
            } else {
                val dx = incoming.centerX() - lastBounds.centerX()
                val dy = incoming.centerY() - lastBounds.centerY()
                val dw = abs(incoming.width() - lastBounds.width())
                val dh = abs(incoming.height() - lastBounds.height())
                val insideDeadzone = isStaticFrame || (
                    abs(dx) < staticCenterDeadzone &&
                        abs(dy) < staticCenterDeadzone &&
                        dw < staticSizeDeadzone &&
                        dh < staticSizeDeadzone
                    )
                if (insideDeadzone) {
                    // Static image / deadzone: completely freeze exact bounds with zero velocity.
                    velocityX = 0f
                    velocityY = 0f
                    isStaticFrozen = true
                } else {
                    val dtSec = ((nowMs - lastGoodTimestampMs).coerceIn(SYNC_INTERVAL_MS, 500L)) / 1000f
                    val rawVx = (dx / dtSec).coerceIn(-3.0f, 3.0f)
                    val rawVy = (dy / dtSec).coerceIn(-3.0f, 3.0f)
                    val reversedX = velocityX * rawVx < 0f
                    val reversedY = velocityY * rawVy < 0f
                    // Immediately flip velocity on back-and-forth reversals to eliminate overshoot lag.
                    velocityX = if (reversedX) rawVx else velocityX * 0.45f + rawVx * 0.55f
                    velocityY = if (reversedY) rawVy else velocityY * 0.45f + rawVy * 0.55f
                    isStaticFrozen = false
                    val alpha = if (reversedX || reversedY) 1.0f else followAlpha.coerceIn(0.10f, 1.0f)
                    val l = (lastBounds.left + (incoming.left - lastBounds.left) * alpha).coerceIn(0f, 1f)
                    val t = (lastBounds.top + (incoming.top - lastBounds.top) * alpha).coerceIn(0f, 1f)
                    val r = (lastBounds.right + (incoming.right - lastBounds.right) * alpha).coerceIn(l, 1f)
                    val b = (lastBounds.bottom + (incoming.bottom - lastBounds.bottom) * alpha).coerceIn(t, 1f)
                    lastBounds.set(l, t, r, b)
                }
                lastGoodTimestampMs = nowMs
                lastOverride = lastOverride || isOverrideLingerieBody
            }

            return SingleLayerFrame(
                trackId = trackId,
                unifiedBounds = RectF(lastBounds),
                activeLayer = ActiveBlurLayer.LAYER_A,
                layerAAlpha = 1f,
                velocityX = velocityX,
                velocityY = velocityY,
                isStaticFrozen = isStaticFrozen,
                isPredictedHold = false,
                isOverrideLingerieBody = lastOverride
            )
        }

        // No valid detection this frame: hold ONLY for the same real TrackID inside holdTimeoutMs.
        if (!hasTarget || lastTrackId != trackId) {
            return null
        }
        val elapsedMs = (nowMs - lastGoodTimestampMs).coerceAtLeast(0L)
        if (elapsedMs > holdTimeoutMs.coerceAtLeast(0L)) {
            reset()
            return null
        }

        val predicted = if (isStaticFrozen || (abs(velocityX) < 1e-4f && abs(velocityY) < 1e-4f)) {
            RectF(lastBounds)
        } else {
            val dtSec = (elapsedMs.coerceAtMost(FocusedGenderBlurEngine.MAX_TEMP_MISS_PREDICT_MS)) / 1000f
            val dx = (velocityX * dtSec).coerceIn(-maxPredictShiftNorm, maxPredictShiftNorm)
            val dy = (velocityY * dtSec).coerceIn(-maxPredictShiftNorm, maxPredictShiftNorm)
            val l = (lastBounds.left + dx).coerceIn(0f, 1f)
            val t = (lastBounds.top + dy).coerceIn(0f, 1f)
            val r = (lastBounds.right + dx).coerceIn(l, 1f)
            val b = (lastBounds.bottom + dy).coerceIn(t, 1f)
            RectF(l, t, r, b)
        }
        if (predicted.width() <= 0f || predicted.height() <= 0f) {
            reset()
            return null
        }

        return SingleLayerFrame(
            trackId = trackId,
            unifiedBounds = predicted,
            activeLayer = ActiveBlurLayer.LAYER_A,
            layerAAlpha = 1f,
            velocityX = if (isStaticFrozen) 0f else velocityX,
            velocityY = if (isStaticFrozen) 0f else velocityY,
            isStaticFrozen = isStaticFrozen,
            isPredictedHold = true,
            isOverrideLingerieBody = lastOverride
        )
    }

    fun reset() {
        lastBounds.setEmpty()
        hasTarget = false
        lastGoodTimestampMs = 0L
        velocityX = 0f
        velocityY = 0f
        isStaticFrozen = false
        lastTrackId = ""
        lastOverride = false
    }

    companion object {
        const val TARGET_SYNC_HZ = 100
        const val SYNC_INTERVAL_MS = 10L
        const val SYNC_INTERVAL_NANOS = 10_000_000L
        const val DEFAULT_HOLD_TIMEOUT_MS = 220L

        fun isRealTrackId(trackId: String): Boolean {
            if (trackId.isBlank()) return false
            val parsed = trackId.toIntOrNull()
            return if (parsed != null) parsed >= 0 else true
        }

        fun isValidFiniteNonEmptyRect(rect: RectF): Boolean =
            rect.left.isFinite() &&
                rect.top.isFinite() &&
                rect.right.isFinite() &&
                rect.bottom.isFinite() &&
                rect.right > rect.left &&
                rect.bottom > rect.top

        private fun clampNormalizedRect(rect: RectF): RectF {
            val l = rect.left.coerceIn(0f, 1f)
            val t = rect.top.coerceIn(0f, 1f)
            val r = rect.right.coerceIn(l, 1f)
            val b = rect.bottom.coerceIn(t, 1f)
            return RectF(l, t, r, b)
        }
    }
}
