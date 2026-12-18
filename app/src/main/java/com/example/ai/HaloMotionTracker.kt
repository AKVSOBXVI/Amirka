package com.example.ai

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import com.example.domain.model.BlurTarget
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class TrackedTargetMotion(
    val trackId: Int,
    val shiftedBounds: RectF,
    val matchError: Float
)

/**
 * Lightweight unoccluded-halo motion estimator for Screen Shield.
 *
 * When the Screen Shield blur overlay stays 100% visible over a face or eyes (never flashing
 * hidden for capture), the pixels strictly *outside* the blur (hairline, jaw/chin, ears,
 * neck, shoulders) remain unblurred in captured frames. If ML Kit misses a frame due to
 * self-occlusion by the visible blur layer, this tracker matches the surrounding halo across
 * frames to track left/right/vertical movement smoothly without ever hiding the overlay.
 */
class HaloMotionTracker(
    private val maxBlindFollowMs: Long = 2600L
) {
    private data class HaloSignature(
        val trackId: Int,
        val bounds: RectF,
        val offsetsX: FloatArray,
        val offsetsY: FloatArray,
        val lumaValues: FloatArray,
        val lumaContrast: Float,
        val blindStartMs: Long
    )

    private val signatures = mutableMapOf<Int, HaloSignature>()

    fun reset() {
        signatures.clear()
    }

    fun evictSignaturesOverlapping(
        rejectedNormalizedBounds: List<RectF>,
        protectedNormalizedBounds: List<RectF> = emptyList()
    ) {
        if (rejectedNormalizedBounds.isEmpty() || signatures.isEmpty()) return
        val iter = signatures.entries.iterator()
        while (iter.hasNext()) {
            val sig = iter.next().value
            val isProtected = protectedNormalizedBounds.any { RectF.intersects(sig.bounds, it) }
            if (isProtected) continue
            val overlapsRejected = rejectedNormalizedBounds.any { rej ->
                val padW = max(rej.width() * 0.45f, 0.06f)
                val padH = max(rej.height() * 0.55f, 0.08f)
                val expanded = RectF(
                    (rej.left - padW).coerceIn(0f, 1f),
                    (rej.top - padH).coerceIn(0f, 1f),
                    (rej.right + padW).coerceIn(0f, 1f),
                    (rej.bottom + padH).coerceIn(0f, 1f)
                )
                RectF.intersects(sig.bounds, expanded)
            }
            if (overlapsRejected) {
                iter.remove()
            }
        }
    }

    /**
     * Records updated halo signatures around confirmed tracked regions using pixels
     * strictly outside [occludedRegions].
     */
    fun updateSignatures(
        bitmap: Bitmap,
        tracks: List<TrackedPersonRegion>,
        occludedRegions: List<RectF>,
        target: BlurTarget
    ) {
        if (bitmap.isRecycled || bitmap.width < 24 || bitmap.height < 24) return
        val activeIds = tracks.map { it.trackId }.toSet()
        signatures.keys.retainAll(activeIds)

        for (track in tracks) {
            if (track.framesMissed > 0) continue
            val sig = buildSignature(
                bitmap = bitmap,
                trackId = track.trackId,
                bounds = track.bounds,
                occludedRegions = occludedRegions,
                target = target,
                blindStartMs = 0L
            )
            if (sig != null) {
                signatures[track.trackId] = sig
            }
        }
    }

    /**
     * Attempts to follow active tracks left/right/up/down via their unblurred surrounding halo
     * when ML Kit returns empty detections during active blur display.
     */
    fun trackViaHalo(
        bitmap: Bitmap,
        occludedRegions: List<RectF>,
        target: BlurTarget,
        nowElapsedMs: Long
    ): List<RectF> {
        if (signatures.isEmpty() || bitmap.isRecycled || bitmap.width < 24 || bitmap.height < 24) {
            return emptyList()
        }
        val followed = mutableListOf<RectF>()
        val updatedSignatures = mutableMapOf<Int, HaloSignature>()

        for ((trackId, sig) in signatures) {
            val blindStart = if (sig.blindStartMs == 0L) nowElapsedMs else sig.blindStartMs
            if (nowElapsedMs - blindStart > maxBlindFollowMs) {
                continue
            }
            if (sig.lumaContrast < MIN_HALO_LUMA_CONTRAST) {
                continue
            }

            var bestDx = 0f
            var bestDy = 0f
            var bestErr = Float.MAX_VALUE

            for (dx in COARSE_DX_STEPS) {
                for (dy in COARSE_DY_STEPS) {
                    val err = evaluateShiftError(bitmap, sig, dx, dy)
                    if (err < bestErr) {
                        bestErr = err
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }

            // Refine around best coarse offset for smooth sub-step L/R tracking
            val baseDx = bestDx
            val baseDy = bestDy
            for (fx in FINE_STEPS) {
                for (fy in FINE_STEPS) {
                    val candDx = baseDx + fx
                    val candDy = baseDy + fy
                    val err = evaluateShiftError(bitmap, sig, candDx, candDy)
                    if (err < bestErr) {
                        bestErr = err
                        bestDx = candDx
                        bestDy = candDy
                    }
                }
            }

            if (bestErr <= MAX_HALO_MATCH_ERROR) {
                val shifted = shiftBoundsClamped(sig.bounds, bestDx, bestDy)
                followed.add(shifted)
                val refreshed = buildSignature(
                    bitmap = bitmap,
                    trackId = trackId,
                    bounds = shifted,
                    occludedRegions = occludedRegions,
                    target = target,
                    blindStartMs = blindStart
                )
                updatedSignatures[trackId] = refreshed ?: sig.copy(bounds = shifted, blindStartMs = blindStart)
            }
        }

        signatures.clear()
        signatures.putAll(updatedSignatures)
        return followed
    }

    private fun buildSignature(
        bitmap: Bitmap,
        trackId: Int,
        bounds: RectF,
        occludedRegions: List<RectF>,
        target: BlurTarget,
        blindStartMs: Long
    ): HaloSignature? {
        val cx = bounds.centerX()
        val cy = bounds.centerY()
        val hw = max(0.03f, bounds.width() * 0.5f)
        val hh = max(0.025f, bounds.height() * 0.5f)

        val candidateOffsets = mutableListOf<Pair<Float, Float>>()
        val rxOuter = hw * 1.48f
        val ryOuter = hh * 1.48f
        val ringAngles = floatArrayOf(0f, 30f, 60f, 120f, 150f, 180f, 210f, 240f, 300f, 330f)
        for (deg in ringAngles) {
            val rad = Math.toRadians(deg.toDouble())
            candidateOffsets.add(
                (kotlin.math.cos(rad).toFloat() * rxOuter) to (kotlin.math.sin(rad).toFloat() * ryOuter)
            )
        }
        if (target == BlurTarget.EYES_ONLY) {
            // Mouth, nose bridge lower tip, and jawline are completely unblurred below the eye strip
            val jawDy1 = hh * 2.2f
            val jawDy2 = hh * 3.1f
            candidateOffsets.add(0f to jawDy1)
            candidateOffsets.add(-hw * 0.55f to jawDy1)
            candidateOffsets.add(hw * 0.55f to jawDy1)
            candidateOffsets.add(0f to jawDy2)
        } else if (target == BlurTarget.FULL_FACE) {
            // Flanking ear/hairline & collar anchors stay unblurred outside the face mask for tight L/R chasing
            candidateOffsets.add(-hw * 1.62f to 0f)
            candidateOffsets.add(hw * 1.62f to 0f)
            candidateOffsets.add(-hw * 1.56f to -hh * 0.45f)
            candidateOffsets.add(hw * 1.56f to -hh * 0.45f)
            candidateOffsets.add(0f to hh * 1.95f)
        }

        val ox = mutableListOf<Float>()
        val oy = mutableListOf<Float>()
        val lumas = mutableListOf<Float>()
        var minLuma = 255f
        var maxLuma = 0f

        for ((dx, dy) in candidateOffsets) {
            val sx = cx + dx
            val sy = cy + dy
            if (sx !in 0.02f..0.98f || sy !in 0.02f..0.98f) continue
            val insideOccluded = occludedRegions.any { occ ->
                sx in (occ.left + 0.005f)..(occ.right - 0.005f) &&
                    sy in (occ.top + 0.005f)..(occ.bottom - 0.005f)
            }
            if (insideOccluded) continue
            val luma = sampleLuma(bitmap, sx, sy)
            ox.add(dx)
            oy.add(dy)
            lumas.add(luma)
            if (luma < minLuma) minLuma = luma
            if (luma > maxLuma) maxLuma = luma
        }

        if (lumas.size < 5) return null
        return HaloSignature(
            trackId = trackId,
            bounds = RectF(bounds),
            offsetsX = ox.toFloatArray(),
            offsetsY = oy.toFloatArray(),
            lumaValues = lumas.toFloatArray(),
            lumaContrast = maxLuma - minLuma,
            blindStartMs = blindStartMs
        )
    }

    private fun evaluateShiftError(
        bitmap: Bitmap,
        sig: HaloSignature,
        dx: Float,
        dy: Float
    ): Float {
        val shiftedCx = sig.bounds.centerX() + dx
        val shiftedCy = sig.bounds.centerY() + dy
        var sumErr = 0f
        var count = 0
        for (i in sig.offsetsX.indices) {
            val sx = (shiftedCx + sig.offsetsX[i]).coerceIn(0f, 1f)
            val sy = (shiftedCy + sig.offsetsY[i]).coerceIn(0f, 1f)
            sumErr += abs(sampleLuma(bitmap, sx, sy) - sig.lumaValues[i])
            count++
        }
        return if (count > 0) sumErr / count else Float.MAX_VALUE
    }

    private fun sampleLuma(bitmap: Bitmap, normX: Float, normY: Float): Float {
        val px = (normX * (bitmap.width - 1)).roundToInt().coerceIn(0, bitmap.width - 1)
        val py = (normY * (bitmap.height - 1)).roundToInt().coerceIn(0, bitmap.height - 1)
        val c = bitmap.getPixel(px, py)
        return 0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)
    }

    private fun shiftBoundsClamped(bounds: RectF, dx: Float, dy: Float): RectF {
        val w = bounds.width()
        val h = bounds.height()
        val left = (bounds.left + dx).coerceIn(0f, (1f - w).coerceAtLeast(0f))
        val top = (bounds.top + dy).coerceIn(0f, (1f - h).coerceAtLeast(0f))
        return RectF(
            left,
            top,
            (left + w).coerceIn(left, 1f),
            (top + h).coerceIn(top, 1f)
        )
    }

    companion object {
        private const val MAX_HALO_MATCH_ERROR = 14.5f
        private const val MIN_HALO_LUMA_CONTRAST = 12.0f
        private val COARSE_DX_STEPS = floatArrayOf(-0.130f, -0.095f, -0.065f, -0.038f, -0.016f, 0f, 0.016f, 0.038f, 0.065f, 0.095f, 0.130f)
        private val COARSE_DY_STEPS = floatArrayOf(-0.032f, 0f, 0.032f)
        private val FINE_STEPS = floatArrayOf(-0.008f, 0f, 0.008f)
    }
}
