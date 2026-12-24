package com.example.shared

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class SharedTrackMatchState {
    MATCHED_LOCKED,
    PENDING_TRIAGE,
    EXCLUDED
}

data class SharedTrackedRegion(
    val trackId: Int,
    val bounds: NormRect,
    val velocityX: Float,
    val velocityY: Float,
    val framesMissed: Int = 0,
    val lastSeenElapsedMs: Long = 0L,
    val prevBounds: NormRect = bounds,
    val lastUpdateElapsedMs: Long = lastSeenElapsedMs,
    val interpolationDurationMs: Float = SharedMotionTracker.TARGET_INTERP_WINDOW_MS,
    val velocityPerSecX: Float = 0f,
    val velocityPerSecY: Float = 0f,
    val lastUpdateElapsedNanos: Long = lastUpdateElapsedMs * 1_000_000L,
    val accelPerSecX: Float = 0f,
    val accelPerSecY: Float = 0f,
    val isLocked: Boolean = false,
    val matchState: SharedTrackMatchState = if (isLocked) {
        SharedTrackMatchState.MATCHED_LOCKED
    } else {
        SharedTrackMatchState.PENDING_TRIAGE
    },
    val isEligibleMatch: Boolean = (matchState != SharedTrackMatchState.EXCLUDED)
) {
    fun interpolateBoundsAt(nowElapsedMs: Long): NormRect =
        interpolateBoundsAtNanos(nowElapsedMs * 1_000_000L)

    fun interpolateBoundsAtNanos(nowElapsedNanos: Long): NormRect {
        val elapsedMs = ((nowElapsedNanos - lastUpdateElapsedNanos).coerceAtLeast(0L) / 1_000_000f)
        val windowMs = interpolationDurationMs.coerceIn(
            SharedMotionTracker.TARGET_SUBFRAME_STEP_MS,
            95f
        )
        val speedMag = max(abs(velocityPerSecX), abs(velocityPerSecY))
        val isStationary = speedMag < SharedMotionTracker.DEADBAND_SPEED_PER_SEC
        val leadFactor = if (framesMissed == 0 && !isStationary) 0.78f else 0f
        val leadCapSec = min(windowMs / 1000f, SharedMotionTracker.MAX_PREDICT_EXTRAPOLATION_SEC)
        return if (elapsedMs <= windowMs) {
            val t = (elapsedMs / windowMs).coerceIn(0f, 1f)
            // Ease-out quadratic ramp for immediate zero-lag movement while stationary targets stay deadband-frozen
            val smoothT = 1f - (1f - t) * (1f - t)
            val elapsedSec = min(elapsedMs / 1000f, SharedMotionTracker.MAX_PREDICT_EXTRAPOLATION_SEC)
            val accelDtSq = 0.5f * elapsedSec * elapsedSec
            val fwdX = if (isStationary) {
                0f
            } else {
                ((velocityPerSecX * elapsedSec + accelPerSecX * accelDtSq) * leadFactor * smoothT)
                    .coerceIn(-SharedMotionTracker.MAX_PREDICT_SHIFT_X, SharedMotionTracker.MAX_PREDICT_SHIFT_X)
            }
            val fwdY = if (isStationary) {
                0f
            } else {
                ((velocityPerSecY * elapsedSec + accelPerSecY * accelDtSq) * leadFactor * smoothT)
                    .coerceIn(-SharedMotionTracker.MAX_PREDICT_SHIFT_Y, SharedMotionTracker.MAX_PREDICT_SHIFT_Y)
            }
            val w = prevBounds.width + (bounds.width - prevBounds.width) * smoothT
            val h = prevBounds.height + (bounds.height - prevBounds.height) * smoothT
            val maxL = (1f - w).coerceAtLeast(0f)
            val maxT = (1f - h).coerceAtLeast(0f)
            val l = (prevBounds.left + (bounds.left - prevBounds.left) * smoothT + fwdX).coerceIn(0f, maxL)
            val top = (prevBounds.top + (bounds.top - prevBounds.top) * smoothT + fwdY).coerceIn(0f, maxT)
            NormRect(
                left = l,
                top = top,
                right = (l + w).coerceIn(l, 1f),
                bottom = (top + h).coerceIn(top, 1f)
            )
        } else if (isStationary) {
            // Stationary target: freeze strictly at detected anchor bounds — zero phantom swinging
            bounds
        } else {
            val extraSec = ((elapsedMs - windowMs) / 1000f).coerceIn(0f, SharedMotionTracker.MAX_PREDICT_EXTRAPOLATION_SEC)
            val damping = exp((-extraSec * 2.8f).toDouble()).toFloat()
            val accelTermSec = min(extraSec, 0.08f)
            val accelHalfDtSq = 0.5f * accelTermSec * accelTermSec
            val w = bounds.width
            val h = bounds.height
            val baseLeadX = velocityPerSecX * leadCapSec * leadFactor
            val baseLeadY = velocityPerSecY * leadCapSec * leadFactor
            val shiftX = (baseLeadX + (velocityPerSecX * extraSec + accelPerSecX * accelHalfDtSq) * damping)
                .coerceIn(-SharedMotionTracker.MAX_PREDICT_SHIFT_X, SharedMotionTracker.MAX_PREDICT_SHIFT_X)
            val shiftY = (baseLeadY + (velocityPerSecY * extraSec + accelPerSecY * accelHalfDtSq) * damping)
                .coerceIn(-SharedMotionTracker.MAX_PREDICT_SHIFT_Y, SharedMotionTracker.MAX_PREDICT_SHIFT_Y)
            val l = (bounds.left + shiftX).coerceIn(0f, (1f - w).coerceAtLeast(0f))
            val top = (bounds.top + shiftY).coerceIn(0f, (1f - h).coerceAtLeast(0f))
            NormRect(
                left = l,
                top = top,
                right = (l + w).coerceIn(l, 1f),
                bottom = (top + h).coerceIn(top, 1f)
            )
        }
    }

    fun predictedBounds(leadScale: Float = 0.76f, padRatio: Float = 0.14f): NormRect {
        val padW = bounds.width * padRatio
        val padH = bounds.height * padRatio
        val shiftX = (velocityX + accelPerSecX * 0.008f) * leadScale
        val shiftY = (velocityY + accelPerSecY * 0.008f) * leadScale
        val left = min(bounds.left, bounds.left + shiftX) - padW
        val top = min(bounds.top, bounds.top + shiftY) - padH
        val right = max(bounds.right, bounds.right + shiftX) + padW
        val bottom = max(bounds.bottom, bounds.bottom + shiftY) + padH
        return NormRect(
            left = left.coerceIn(0f, 1f),
            top = top.coerceIn(0f, 1f),
            right = right.coerceIn(0f, 1f),
            bottom = bottom.coerceIn(0f, 1f)
        )
    }

    fun predictedBoundsAt(
        nowElapsedMs: Long,
        leadScale: Float = 0.76f,
        padRatio: Float = 0.14f
    ): NormRect {
        val interp = interpolateBoundsAt(nowElapsedMs)
        val padW = interp.width * padRatio
        val padH = interp.height * padRatio
        val shiftX = (velocityX + accelPerSecX * 0.008f) * leadScale
        val shiftY = (velocityY + accelPerSecY * 0.008f) * leadScale
        val left = min(interp.left, interp.left + shiftX) - padW
        val top = min(interp.top, interp.top + shiftY) - padH
        val right = max(interp.right, interp.right + shiftX) + padW
        val bottom = max(interp.bottom, interp.bottom + shiftY) + padH
        return NormRect(
            left = left.coerceIn(0f, 1f),
            top = top.coerceIn(0f, 1f),
            right = right.coerceIn(0f, 1f),
            bottom = bottom.coerceIn(0f, 1f)
        )
    }
}

data class SharedSubframeMotionDelta(
    val dxNorm: Float = 0f,
    val dyNorm: Float = 0f,
    val scaleX: Float = 1f,
    val scaleY: Float = 1f,
    val pivotXNorm: Float = 0.5f,
    val pivotYNorm: Float = 0.5f
)

/**
 * Pure Kotlin continuous motion tracker supporting sudden lateral reversals,
 * distance shrink scaling, hold grace windows, and immediate eviction of rejected gender tracks.
 * Ready for shared KMP use across Android, iPhone, and iPad.
 */
class SharedMotionTracker(
    private val maxMissedFrames: Int = 14,
    private val holdGracePeriodMs: Long = 1100L,
    private val strictExpirationTtlMs: Long? = null,
    private val monotonicClockMs: () -> Long = { System.nanoTime() / 1_000_000L }
) {
    private var nextTrackId = 1
    private var lockedTrackId: Int? = null
    private val activeTracks = mutableListOf<SharedTrackedRegion>()
    private val recentlyExpiredTracks = mutableListOf<SharedTrackedRegion>()

    fun reset() {
        activeTracks.clear()
        recentlyExpiredTracks.clear()
        nextTrackId = 1
        lockedTrackId = null
    }

    fun getLockedTrackId(): Int? = lockedTrackId

    fun currentTracks(): List<SharedTrackedRegion> = activeTracks.toList()

    /**
     * Ultra-fast 2000 Hz sub-millisecond temporal interpolation query: evaluates every active
     * track at [nowElapsedMs] or [nowElapsedNanos] without triggering a full ML scan.
     */
    fun interpolateTracksAt(
        nowElapsedMs: Long = monotonicClockMs()
    ): List<SharedTrackedRegion> = interpolateTracksAtNanos(nowElapsedMs * 1_000_000L)

    fun interpolateTracksAtNanos(
        nowElapsedNanos: Long = System.nanoTime()
    ): List<SharedTrackedRegion> {
        if (activeTracks.isEmpty()) return emptyList()
        val nowElapsedMs = nowElapsedNanos / 1_000_000L
        return activeTracks.mapNotNull { track ->
            val elapsedSinceSeen = (nowElapsedMs - track.lastSeenElapsedMs).coerceAtLeast(0L)
            if (holdGracePeriodMs > 0L && elapsedSinceSeen > holdGracePeriodMs) {
                null
            } else {
                track.copy(bounds = track.interpolateBoundsAtNanos(nowElapsedNanos))
            }
        }
    }

    /**
     * Computes timestamp-anchored sub-frame translation & scale offset between [anchorElapsedNanos]
     * (the exact capture timestamp of the source frame used to render the blur overlay) and
     * [nowElapsedNanos] (the live VSync display time), compensating both inference latency and
     * inter-scan target motion without snap-back.
     */
    fun subframeTransformSinceNanos(
        anchorElapsedNanos: Long,
        nowElapsedNanos: Long = System.nanoTime(),
        maxHoldMs: Long = PERSISTENCE_MS
    ): SharedSubframeMotionDelta {
        if (activeTracks.isEmpty() || anchorElapsedNanos <= 0L) {
            return SharedSubframeMotionDelta()
        }
        val effectiveNowNanos = max(anchorElapsedNanos, nowElapsedNanos)
        val nowElapsedMs = effectiveNowNanos / 1_000_000L
        var sumDx = 0f
        var sumDy = 0f
        var sumScaleX = 0f
        var sumScaleY = 0f
        var sumPivotX = 0f
        var sumPivotY = 0f
        var totalWeight = 0f
        for (track in activeTracks) {
            val elapsedSinceSeen = (nowElapsedMs - track.lastSeenElapsedMs).coerceAtLeast(0L)
            if (elapsedSinceSeen > maxHoldMs) continue
            val atAnchor = track.interpolateBoundsAtNanos(anchorElapsedNanos)
            val atNow = track.interpolateBoundsAtNanos(effectiveNowNanos)
            val weight = if (track.trackId == lockedTrackId) 2.5f else 1.0f
            sumDx += (atNow.centerX - atAnchor.centerX) * weight
            sumDy += (atNow.centerY - atAnchor.centerY) * weight
            val sx = if (atAnchor.width > 0.015f) {
                (atNow.width / atAnchor.width).coerceIn(0.84f, 1.22f)
            } else {
                1f
            }
            val sy = if (atAnchor.height > 0.015f) {
                (atNow.height / atAnchor.height).coerceIn(0.84f, 1.22f)
            } else {
                1f
            }
            sumScaleX += sx * weight
            sumScaleY += sy * weight
            sumPivotX += atAnchor.centerX * weight
            sumPivotY += atAnchor.centerY * weight
            totalWeight += weight
        }
        if (totalWeight <= 0f) return SharedSubframeMotionDelta()
        val inv = 1f / totalWeight
        val rawDx = (sumDx * inv).coerceIn(-MAX_PREDICT_SHIFT_X, MAX_PREDICT_SHIFT_X)
        val rawDy = (sumDy * inv).coerceIn(-MAX_PREDICT_SHIFT_Y, MAX_PREDICT_SHIFT_Y)
        val deadDx = if (abs(rawDx) < 0.0035f) 0f else rawDx
        val deadDy = if (abs(rawDy) < 0.0035f) 0f else rawDy
        val rawSx = (sumScaleX * inv).coerceIn(0.92f, 1.12f)
        val rawSy = (sumScaleY * inv).coerceIn(0.92f, 1.12f)
        return SharedSubframeMotionDelta(
            dxNorm = deadDx,
            dyNorm = deadDy,
            scaleX = if (abs(rawSx - 1f) < 0.015f) 1f else rawSx,
            scaleY = if (abs(rawSy - 1f) < 0.015f) 1f else rawSy,
            pivotXNorm = (sumPivotX * inv).coerceIn(0.05f, 0.95f),
            pivotYNorm = (sumPivotY * inv).coerceIn(0.05f, 0.95f)
        )
    }

    fun evictTracksOverlapping(
        rejectedNormalizedBounds: List<NormRect>,
        protectedNormalizedBounds: List<NormRect> = emptyList()
    ) {
        if (rejectedNormalizedBounds.isEmpty()) return
        val shouldEvict: (SharedTrackedRegion) -> Boolean = { track ->
            val protectedByActiveMatch = protectedNormalizedBounds.any { matched ->
                track.bounds.intersects(matched) ||
                    hypot(
                        (track.bounds.centerX - matched.centerX).toDouble(),
                        (track.bounds.centerY - matched.centerY).toDouble()
                    ) < max(0.18, max(track.bounds.width, matched.width) * 1.1)
            }
            if (protectedByActiveMatch) {
                false
            } else {
                rejectedNormalizedBounds.any { rej ->
                    val padW = max(rej.width * 0.45f, 0.06f)
                    val padH = max(rej.height * 0.55f, 0.08f)
                    val expanded = rej.expanded(padW, padH, clampUnit = true)
                    track.bounds.intersects(expanded) ||
                        hypot(
                            (track.bounds.centerX - rej.centerX).toDouble(),
                            (track.bounds.centerY - rej.centerY).toDouble()
                        ) < max(0.18, max(track.bounds.width, rej.width) * 1.1)
                }
            }
        }
        recentlyExpiredTracks.removeAll(shouldEvict)
        if (activeTracks.isEmpty()) return
        activeTracks.removeAll(shouldEvict)
        val lockedId = lockedTrackId
        if (lockedId != null && activeTracks.none { it.trackId == lockedId }) {
            lockedTrackId = activeTracks.firstOrNull()?.trackId
            if (lockedTrackId != null) {
                for (i in activeTracks.indices) {
                    activeTracks[i] = activeTracks[i].copy(isLocked = activeTracks[i].trackId == lockedTrackId)
                }
            }
        }
    }

    fun evictTracksByIds(trackIds: Set<Int>) {
        if (trackIds.isEmpty()) return
        recentlyExpiredTracks.removeAll { it.trackId in trackIds }
        if (activeTracks.isEmpty()) return
        activeTracks.removeAll { it.trackId in trackIds }
        val lockedId = lockedTrackId
        if (lockedId != null && activeTracks.none { it.trackId == lockedId }) {
            lockedTrackId = activeTracks.firstOrNull()?.trackId
            if (lockedTrackId != null) {
                for (i in activeTracks.indices) {
                    activeTracks[i] = activeTracks[i].copy(isLocked = activeTracks[i].trackId == lockedTrackId)
                }
            }
        }
    }

    fun refreshHold(nowElapsedMs: Long = monotonicClockMs()): List<SharedTrackedRegion> {
        for (i in activeTracks.indices) {
            activeTracks[i] = activeTracks[i].copy(
                framesMissed = 0,
                lastSeenElapsedMs = nowElapsedMs
            )
        }
        return activeTracks.toList()
    }

    fun pruneExpiredTracks(nowElapsedMs: Long = monotonicClockMs()): List<SharedTrackedRegion> {
        val ttl = strictExpirationTtlMs ?: return activeTracks.toList()
        activeTracks.removeAll { existing ->
            val elapsedSinceSeen = (nowElapsedMs - existing.lastSeenElapsedMs).coerceAtLeast(0L)
            elapsedSinceSeen >= ttl
        }
        return activeTracks.toList()
    }

    fun update(
        detectedNormalizedBounds: List<NormRect>,
        nowElapsedMs: Long = monotonicClockMs()
    ): List<SharedTrackedRegion> {
        val unmatchedDetections = detectedNormalizedBounds.toMutableList()
        val updatedTracks = mutableListOf<SharedTrackedRegion>()
        val lockedIdBefore = lockedTrackId
        val orderedTracks = if (lockedIdBefore != null) {
            activeTracks.sortedByDescending { it.trackId == lockedIdBefore }
        } else {
            activeTracks.toList()
        }

        for (existing in orderedTracks) {
            val isStickyLocked = existing.trackId == lockedIdBefore
            var bestIdx = -1
            var bestScore = if (isStickyLocked) 0.06f else 0.10f

            for (i in unmatchedDetections.indices) {
                val score = computeMatchScore(existing, unmatchedDetections[i], isStickyLocked)
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }

            if (bestIdx >= 0) {
                val matched = unmatchedDetections.removeAt(bestIdx)
                val dx = matched.centerX - existing.bounds.centerX
                val dy = matched.centerY - existing.bounds.centerY
                val dw = abs(matched.width - existing.bounds.width)
                val dh = abs(matched.height - existing.bounds.height)
                val displacement = max(abs(dx), abs(dy)) + max(dw, dh) * 0.5f

                val alpha = when {
                    existing.framesMissed > 0 || displacement >= 0.012f -> 1.0f
                    displacement < 0.004f -> 0.28f
                    else -> 0.72f
                }

                val smoothedBounds = if (alpha >= 0.99f) {
                    matched
                } else {
                    NormRect(
                        left = existing.bounds.left + (matched.left - existing.bounds.left) * alpha,
                        top = existing.bounds.top + (matched.top - existing.bounds.top) * alpha,
                        right = existing.bounds.right + (matched.right - existing.bounds.right) * alpha,
                        bottom = existing.bounds.bottom + (matched.bottom - existing.bounds.bottom) * alpha
                    )
                }
                val smoothVx = if (dx * existing.velocityX < 0f) {
                    dx
                } else {
                    existing.velocityX * 0.25f + dx * 0.75f
                }
                val smoothVy = if (dy * existing.velocityY < 0f) {
                    dy
                } else {
                    existing.velocityY * 0.25f + dy * 0.75f
                }

                updatedTracks.add(
                    SharedTrackedRegion(
                        trackId = existing.trackId,
                        bounds = smoothedBounds,
                        velocityX = smoothVx.coerceIn(-0.28f, 0.28f),
                        velocityY = smoothVy.coerceIn(-0.24f, 0.24f),
                        framesMissed = 0,
                        lastSeenElapsedMs = nowElapsedMs,
                        isLocked = isStickyLocked
                    )
                )
            } else {
                val elapsedSinceSeen = (nowElapsedMs - existing.lastSeenElapsedMs).coerceAtLeast(0L)
                val shouldKeepTrack = if (strictExpirationTtlMs != null) {
                    if (maxMissedFrames <= 1) {
                        false
                    } else {
                        val effectiveMaxTtl = min(holdGracePeriodMs.coerceAtLeast(200L), strictExpirationTtlMs)
                        val withinTtl = elapsedSinceSeen < effectiveMaxTtl
                        val withinMinAntiFlicker = elapsedSinceSeen < 200L
                        val withinConfirmBudget = existing.framesMissed < maxMissedFrames
                        withinTtl && (withinConfirmBudget || withinMinAntiFlicker)
                    }
                } else {
                    val withinFrameBudget = existing.framesMissed < maxMissedFrames
                    val withinTimeGrace = holdGracePeriodMs > 0L && elapsedSinceSeen < holdGracePeriodMs
                    withinFrameBudget || withinTimeGrace
                }
                if (shouldKeepTrack) {
                    val dampedVx = existing.velocityX * 0.45f
                    val dampedVy = existing.velocityY * 0.45f
                    val heldLeft = (existing.bounds.left + dampedVx).coerceIn(0f, 1f)
                    val heldTop = (existing.bounds.top + dampedVy).coerceIn(0f, 1f)
                    val heldRight = (existing.bounds.right + dampedVx).coerceIn(0f, 1f)
                    val heldBottom = (existing.bounds.bottom + dampedVy).coerceIn(0f, 1f)
                    val coasted = if (heldRight - heldLeft > 0.02f && heldBottom - heldTop > 0.02f) {
                        NormRect(heldLeft, heldTop, heldRight, heldBottom)
                    } else {
                        existing.bounds
                    }
                    updatedTracks.add(
                        existing.copy(
                            bounds = coasted,
                            velocityX = dampedVx,
                            velocityY = dampedVy,
                            framesMissed = existing.framesMissed + 1,
                            isLocked = isStickyLocked
                        )
                    )
                }
            }
        }

        for (newRect in unmatchedDetections) {
            val newId = nextTrackId++
            val shouldLockNew = lockedTrackId == null || updatedTracks.none { it.trackId == lockedTrackId }
            if (shouldLockNew) {
                lockedTrackId = newId
            }
            updatedTracks.add(
                SharedTrackedRegion(
                    trackId = newId,
                    bounds = newRect,
                    velocityX = 0f,
                    velocityY = 0f,
                    framesMissed = 0,
                    lastSeenElapsedMs = nowElapsedMs,
                    isLocked = newId == lockedTrackId
                )
            )
        }

        if (lockedTrackId == null || updatedTracks.none { it.trackId == lockedTrackId }) {
            lockedTrackId = updatedTracks.firstOrNull()?.trackId
        }
        val finalLockedId = lockedTrackId
        val finalized = updatedTracks.map { it.copy(isLocked = it.trackId == finalLockedId) }
            .sortedByDescending { it.isLocked }
        activeTracks.clear()
        activeTracks.addAll(finalized)
        return finalized
    }

    data class SharedPersistenceResult(
        val tracks: List<SharedTrackedRegion>,
        val heldByOcclusion: Boolean,
        val heldByAntiFlicker: Boolean,
        val clearedBySceneCutOrDeparture: Boolean
    )

    /**
     * Live-stream Lock-and-Chase tracking update with:
     * - Hard Target Lock ([lockedTrackId]) stickiness priority so bystanders never steal the lock.
     * - Second-order kinematic prediction (velocity + acceleration).
     * - Adaptive EMA: heavy smoothing when stationary to stop jitter, near-instantaneous tracking
     *   during fast motion or sudden directional reversals so masks never lag behind.
     * - Dual persistence windows up to [PERSISTENCE_MS] (1800ms+), clearing only on [sceneCut] or confirmed departure.
     */
    fun updateWithPersistence(
        detectedNormalizedBounds: List<NormRect>,
        nowElapsedMs: Long = monotonicClockMs(),
        foregroundOcclusionConfirmed: Boolean = false,
        sceneCut: Boolean = false,
        backgroundDepartureConfirmed: Boolean = false,
        antiFlickerGraceMs: Long = 320L,
        occlusionGraceMs: Long = 550L,
        maxHoldMissedFrames: Int = 18,
        nowElapsedNanos: Long = nowElapsedMs * 1_000_000L
    ): SharedPersistenceResult {
        if (sceneCut) {
            reset()
            if (detectedNormalizedBounds.isEmpty()) {
                return SharedPersistenceResult(
                    tracks = emptyList(),
                    heldByOcclusion = false,
                    heldByAntiFlicker = false,
                    clearedBySceneCutOrDeparture = true
                )
            }
        }

        if (detectedNormalizedBounds.isEmpty() && backgroundDepartureConfirmed && !foregroundOcclusionConfirmed) {
            reset()
            return SharedPersistenceResult(
                tracks = emptyList(),
                heldByOcclusion = false,
                heldByAntiFlicker = false,
                clearedBySceneCutOrDeparture = true
            )
        }

        val activeGraceMs = if (foregroundOcclusionConfirmed) {
            occlusionGraceMs.coerceAtLeast(antiFlickerGraceMs)
        } else {
            antiFlickerGraceMs
        }
        val effectiveFrameBudget = when {
            activeGraceMs >= 1000L -> max(max(maxMissedFrames, maxHoldMissedFrames), TARGET_MAX_HOLD_MISSED_FRAMES)
            foregroundOcclusionConfirmed -> max(maxHoldMissedFrames, 18)
            else -> max(maxMissedFrames, 10)
        }

        val unmatchedDetections = detectedNormalizedBounds.toMutableList()
        val updatedTracks = mutableListOf<SharedTrackedRegion>()
        var heldByOcclusion = false
        var heldByAntiFlicker = false

        val lockedIdBefore = lockedTrackId
        val orderedTracks = if (lockedIdBefore != null) {
            activeTracks.sortedByDescending { it.trackId == lockedIdBefore }
        } else {
            activeTracks.toList()
        }

        for (existing in orderedTracks) {
            val isStickyLocked = existing.trackId == lockedIdBefore
            var bestIdx = -1
            var bestScore = if (isStickyLocked) 0.06f else 0.10f

            for (i in unmatchedDetections.indices) {
                val score = computeMatchScore(existing, unmatchedDetections[i], isStickyLocked)
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }

            if (bestIdx >= 0) {
                val matched = unmatchedDetections.removeAt(bestIdx)
                // Velocity + Acceleration Prediction + Adaptive EMA
                val rawDtMs = (nowElapsedMs - existing.lastUpdateElapsedMs).coerceIn(1L, 250L)
                val dtSec = (rawDtMs / 1000f).coerceAtLeast(0.001f)
                val dtSteps = if (existing.framesMissed > 0) 0.60f else (rawDtMs / 16.67f).coerceIn(0.24f, 1.50f)
                val accelLeadX = 0.5f * existing.accelPerSecX * dtSec * dtSec
                val accelLeadY = 0.5f * existing.accelPerSecY * dtSec * dtSec
                val priorShiftX = (existing.velocityX * dtSteps * 0.88f + accelLeadX * 0.60f).coerceIn(-0.24f, 0.24f)
                val priorShiftY = (existing.velocityY * dtSteps * 0.88f + accelLeadY * 0.60f).coerceIn(-0.20f, 0.20f)
                val priorW = existing.bounds.width
                val priorH = existing.bounds.height
                val priorLeft = (existing.bounds.left + priorShiftX).coerceIn(0f, (1f - priorW).coerceAtLeast(0f))
                val priorTop = (existing.bounds.top + priorShiftY).coerceIn(0f, (1f - priorH).coerceAtLeast(0f))
                val priorBounds = NormRect(
                    left = priorLeft,
                    top = priorTop,
                    right = (priorLeft + priorW).coerceIn(priorLeft, 1f),
                    bottom = (priorTop + priorH).coerceIn(priorTop, 1f)
                )

                val dx = matched.centerX - existing.bounds.centerX
                val dy = matched.centerY - existing.bounds.centerY
                val dw = abs(matched.width - existing.bounds.width)
                val dh = abs(matched.height - existing.bounds.height)
                val insideDeadband = existing.framesMissed == 0 &&
                    abs(dx) < DEADBAND_POSITION_NORM &&
                    abs(dy) < DEADBAND_POSITION_NORM &&
                    dw < DEADBAND_POSITION_NORM &&
                    dh < DEADBAND_POSITION_NORM

                if (insideDeadband) {
                    // Hard deadband lock: when the face is stationary, freeze coordinates and zero velocity/accel
                    // so the blur mask never swings or drifts on its own from ML micro-jitter.
                    updatedTracks.add(
                        SharedTrackedRegion(
                            trackId = existing.trackId,
                            bounds = existing.bounds,
                            velocityX = 0f,
                            velocityY = 0f,
                            framesMissed = 0,
                            lastSeenElapsedMs = nowElapsedMs,
                            prevBounds = existing.bounds,
                            lastUpdateElapsedMs = nowElapsedMs,
                            interpolationDurationMs = rawDtMs.toFloat().coerceIn(TARGET_SUBFRAME_STEP_MS, 95f),
                            velocityPerSecX = 0f,
                            velocityPerSecY = 0f,
                            lastUpdateElapsedNanos = nowElapsedNanos,
                            accelPerSecX = 0f,
                            accelPerSecY = 0f,
                            isLocked = isStickyLocked,
                            matchState = SharedTrackMatchState.MATCHED_LOCKED,
                            isEligibleMatch = true
                        )
                    )
                    continue
                }

                val innovX = matched.centerX - priorBounds.centerX
                val innovY = matched.centerY - priorBounds.centerY
                val innovation = max(abs(innovX), abs(innovY)) + max(dw, dh) * 0.5f

                val instVxPerSec = (dx / dtSec).coerceIn(-MAX_VELOCITY_X_PER_SEC, MAX_VELOCITY_X_PER_SEC)
                val instVyPerSec = (dy / dtSec).coerceIn(-MAX_VELOCITY_Y_PER_SEC, MAX_VELOCITY_Y_PER_SEC)
                val prevSpeedPerSec = hypot(existing.velocityPerSecX.toDouble(), existing.velocityPerSecY.toDouble()).toFloat()
                val instSpeedPerSec = hypot(instVxPerSec.toDouble(), instVyPerSec.toDouble()).toFloat()
                val maxSpeedPerSec = max(prevSpeedPerSec, instSpeedPerSec)
                val reversedDirX = dx * existing.velocityX < -0.0005f
                val reversedDirY = dy * existing.velocityY < -0.0005f
                val refW = max(0.03f, priorBounds.width)
                val refH = max(0.03f, priorBounds.height)
                val absInnovX = abs(innovX)
                val absInnovY = abs(innovY)
                val relInnovX = absInnovX / refW
                val relInnovY = absInnovY / refH
                val absSizeDeltaW = dw / refW
                val absSizeDeltaH = dh / refH
                val prevSpeedXPerSec = abs(existing.velocityPerSecX)
                val prevSpeedYPerSec = abs(existing.velocityPerSecY)

                fun adaptiveAxisGain(
                    prevAxisSpeed: Float,
                    instAxisSpeed: Float,
                    axisInnov: Float,
                    axisRelInnov: Float,
                    axisReversed: Boolean,
                    axisSizeDeltaRel: Float
                ): Float = when {
                    existing.framesMissed > 0 || axisReversed || prevAxisSpeed >= 0.20f ||
                        axisInnov >= 0.018f || axisRelInnov >= 0.12f || axisSizeDeltaRel >= 0.16f -> 0.96f
                    (prevAxisSpeed >= 0.07f && instAxisSpeed >= 0.07f) ||
                        axisInnov >= 0.015f || axisRelInnov >= 0.09f -> 0.86f
                    max(prevAxisSpeed, instAxisSpeed) < 0.06f && axisInnov < 0.008f && axisRelInnov < 0.06f -> 0.18f
                    else -> KALMAN_EMA_ALPHA
                }

                // Per-axis High-Alpha Adaptive Tracking: instant zero-lag lock during motion & turns,
                // crisp damping near rest so stationary targets never jitter.
                val gainX = adaptiveAxisGain(prevSpeedXPerSec, abs(instVxPerSec), absInnovX, relInnovX, reversedDirX, absSizeDeltaW)
                val gainY = adaptiveAxisGain(prevSpeedYPerSec, abs(instVyPerSec), absInnovY, relInnovY, reversedDirY, absSizeDeltaH)

                val smoothedBounds = NormRect(
                    left = (priorBounds.left + (matched.left - priorBounds.left) * gainX).coerceIn(0f, 1f),
                    top = (priorBounds.top + (matched.top - priorBounds.top) * gainY).coerceIn(0f, 1f),
                    right = (priorBounds.right + (matched.right - priorBounds.right) * gainX).coerceIn(0f, 1f),
                    bottom = (priorBounds.bottom + (matched.bottom - priorBounds.bottom) * gainY).coerceIn(0f, 1f)
                )
                val velAlphaX = when {
                    reversedDirX || max(prevSpeedXPerSec, abs(instVxPerSec)) >= 0.22f || relInnovX >= 0.12f -> 0.88f
                    max(prevSpeedXPerSec, abs(instVxPerSec)) < DEADBAND_SPEED_PER_SEC && absInnovX < DEADBAND_POSITION_NORM -> 0.18f
                    else -> 0.75f
                }
                val velAlphaY = when {
                    reversedDirY || max(prevSpeedYPerSec, abs(instVyPerSec)) >= 0.22f || relInnovY >= 0.12f -> 0.88f
                    max(prevSpeedYPerSec, abs(instVyPerSec)) < DEADBAND_SPEED_PER_SEC && absInnovY < DEADBAND_POSITION_NORM -> 0.18f
                    else -> 0.75f
                }
                // Immediately flush stale opposing momentum on back-and-forth reversals to eliminate overshoot & lag
                val rawSmoothVx = if (reversedDirX) dx else existing.velocityX * (1f - velAlphaX) + dx * velAlphaX
                val rawSmoothVy = if (reversedDirY) dy else existing.velocityY * (1f - velAlphaY) + dy * velAlphaY
                val rawSmoothVxPerSec = if (reversedDirX) {
                    instVxPerSec
                } else {
                    existing.velocityPerSecX * (1f - velAlphaX) + instVxPerSec * velAlphaX
                }
                val rawSmoothVyPerSec = if (reversedDirY) {
                    instVyPerSec
                } else {
                    existing.velocityPerSecY * (1f - velAlphaY) + instVyPerSec * velAlphaY
                }
                val smoothVxPerSec = if (abs(rawSmoothVxPerSec) < DEADBAND_SPEED_PER_SEC) 0f else rawSmoothVxPerSec.coerceIn(-MAX_VELOCITY_X_PER_SEC, MAX_VELOCITY_X_PER_SEC)
                val smoothVyPerSec = if (abs(rawSmoothVyPerSec) < DEADBAND_SPEED_PER_SEC) 0f else rawSmoothVyPerSec.coerceIn(-MAX_VELOCITY_Y_PER_SEC, MAX_VELOCITY_Y_PER_SEC)
                val smoothVx = if (smoothVxPerSec == 0f) 0f else rawSmoothVx.coerceIn(-0.14f, 0.14f)
                val smoothVy = if (smoothVyPerSec == 0f) 0f else rawSmoothVy.coerceIn(-0.12f, 0.12f)

                val instAxPerSec = ((instVxPerSec - existing.velocityPerSecX) / dtSec).coerceIn(-3.5f, 3.5f)
                val instAyPerSec = ((instVyPerSec - existing.velocityPerSecY) / dtSec).coerceIn(-3.5f, 3.5f)
                val accelAlphaX = if (reversedDirX) 0.65f else 0.30f
                val accelAlphaY = if (reversedDirY) 0.65f else 0.30f
                val rawAx = when {
                    smoothVxPerSec == 0f -> 0f
                    reversedDirX -> (instAxPerSec * 0.65f).coerceIn(-3.5f, 3.5f)
                    maxSpeedPerSec < DEADBAND_SPEED_PER_SEC && innovation < DEADBAND_POSITION_NORM -> 0f
                    else -> (existing.accelPerSecX * (1f - accelAlphaX) + instAxPerSec * accelAlphaX).coerceIn(-3.5f, 3.5f)
                }
                val rawAy = when {
                    smoothVyPerSec == 0f -> 0f
                    reversedDirY -> (instAyPerSec * 0.65f).coerceIn(-3.5f, 3.5f)
                    maxSpeedPerSec < DEADBAND_SPEED_PER_SEC && innovation < DEADBAND_POSITION_NORM -> 0f
                    else -> (existing.accelPerSecY * (1f - accelAlphaY) + instAyPerSec * accelAlphaY).coerceIn(-3.5f, 3.5f)
                }
                val smoothAxPerSec = if (abs(rawAx) < DEADBAND_ACCEL_PER_SEC) 0f else rawAx
                val smoothAyPerSec = if (abs(rawAy) < DEADBAND_ACCEL_PER_SEC) 0f else rawAy
                val anchorPrev = existing.interpolateBoundsAtNanos(nowElapsedNanos)

                updatedTracks.add(
                    SharedTrackedRegion(
                        trackId = existing.trackId,
                        bounds = smoothedBounds,
                        velocityX = smoothVx,
                        velocityY = smoothVy,
                        framesMissed = 0,
                        lastSeenElapsedMs = nowElapsedMs,
                        prevBounds = anchorPrev,
                        lastUpdateElapsedMs = nowElapsedMs,
                        interpolationDurationMs = rawDtMs.toFloat().coerceIn(TARGET_SUBFRAME_STEP_MS, 95f),
                        velocityPerSecX = smoothVxPerSec,
                        velocityPerSecY = smoothVyPerSec,
                        lastUpdateElapsedNanos = nowElapsedNanos,
                        accelPerSecX = smoothAxPerSec,
                        accelPerSecY = smoothAyPerSec,
                        isLocked = isStickyLocked,
                        matchState = SharedTrackMatchState.MATCHED_LOCKED,
                        isEligibleMatch = true
                    )
                )
            } else {
                val elapsedSinceSeen = (nowElapsedMs - existing.lastSeenElapsedMs).coerceAtLeast(0L)
                val withinBudget = elapsedSinceSeen < activeGraceMs && existing.framesMissed < effectiveFrameBudget
                if (withinBudget) {
                    val rawMissDtMs = (nowElapsedMs - existing.lastUpdateElapsedMs).coerceIn(1L, 250L)
                    // True time-constant exponential damping across 30/60/240 FPS so 1800ms hold coasts smoothly without overshooting
                    val tauMs = if (activeGraceMs >= 1000L) 340.0 else 160.0
                    val timeDecay = kotlin.math.exp(-rawMissDtMs / tauMs).toFloat().coerceIn(0.32f, 0.992f)
                    val missDtSec = rawMissDtMs / 1000f
                    val predVxPerSec = existing.velocityPerSecX + existing.accelPerSecX * min(missDtSec, 0.08f)
                    val predVyPerSec = existing.velocityPerSecY + existing.accelPerSecY * min(missDtSec, 0.08f)
                    val dampedVxPerSec = (predVxPerSec * timeDecay).coerceIn(-2.8f, 2.8f)
                    val dampedVyPerSec = (predVyPerSec * timeDecay).coerceIn(-2.4f, 2.4f)
                    val dampedAxPerSec = existing.accelPerSecX * timeDecay * 0.72f
                    val dampedAyPerSec = existing.accelPerSecY * timeDecay * 0.72f
                    val dampedVx = (dampedVxPerSec * (16.67f / 1000f)).coerceIn(-0.30f, 0.30f)
                    val dampedVy = (dampedVyPerSec * (16.67f / 1000f)).coerceIn(-0.26f, 0.26f)
                    val stepVx = dampedVxPerSec * missDtSec + 0.5f * dampedAxPerSec * missDtSec * missDtSec
                    val stepVy = dampedVyPerSec * missDtSec + 0.5f * dampedAyPerSec * missDtSec * missDtSec
                    val rawCenterX = existing.bounds.centerX + stepVx
                    val rawCenterY = existing.bounds.centerY + stepVy
                    val exitingFrameEdge = existing.framesMissed >= 5 && elapsedSinceSeen >= 250L && (
                        ((rawCenterX < 0.015f || existing.bounds.left <= 0.015f) && dampedVx < -0.003f) ||
                            ((rawCenterX > 0.985f || existing.bounds.right >= 0.985f) && dampedVx > 0.003f) ||
                            ((rawCenterY < 0.015f || existing.bounds.top <= 0.015f) && dampedVy < -0.003f) ||
                            ((rawCenterY > 0.985f || existing.bounds.bottom >= 0.985f) && dampedVy > 0.003f)
                        )
                    if (!exitingFrameEdge) {
                        if (foregroundOcclusionConfirmed) {
                            heldByOcclusion = true
                        } else {
                            heldByAntiFlicker = true
                        }
                        val w = existing.bounds.width
                        val h = existing.bounds.height
                        val heldLeft = (existing.bounds.left + stepVx).coerceIn(0f, (1f - w).coerceAtLeast(0f))
                        val heldTop = (existing.bounds.top + stepVy).coerceIn(0f, (1f - h).coerceAtLeast(0f))
                        val coasted = if (w > 0.02f && h > 0.02f) {
                            NormRect(
                                left = heldLeft,
                                top = heldTop,
                                right = (heldLeft + w).coerceIn(heldLeft, 1f),
                                bottom = (heldTop + h).coerceIn(heldTop, 1f)
                            )
                        } else {
                            existing.bounds
                        }
                        updatedTracks.add(
                            existing.copy(
                                bounds = coasted,
                                velocityX = dampedVx,
                                velocityY = dampedVy,
                                framesMissed = existing.framesMissed + 1,
                                prevBounds = existing.bounds,
                                lastUpdateElapsedMs = nowElapsedMs,
                                interpolationDurationMs = rawMissDtMs.toFloat().coerceIn(TARGET_SUBFRAME_STEP_MS, 42f),
                                velocityPerSecX = dampedVxPerSec,
                                velocityPerSecY = dampedVyPerSec,
                                lastUpdateElapsedNanos = nowElapsedNanos,
                                accelPerSecX = dampedAxPerSec,
                                accelPerSecY = dampedAyPerSec,
                                isLocked = isStickyLocked,
                                matchState = if (isStickyLocked) {
                                    SharedTrackMatchState.MATCHED_LOCKED
                                } else {
                                    existing.matchState
                                },
                                isEligibleMatch = true
                            )
                        )
                    } else {
                        recordRecentlyExpired(existing)
                    }
                } else {
                    recordRecentlyExpired(existing)
                }
            }
        }

        if (sceneCut) {
            recentlyExpiredTracks.clear()
        } else {
            recentlyExpiredTracks.removeAll { expired ->
                (nowElapsedMs - expired.lastSeenElapsedMs) > REACQUISITION_MEMORY_MS
            }
        }

        val usedTrackIds = HashSet<Int>(updatedTracks.size).apply {
            for (t in updatedTracks) add(t.trackId)
        }
        for (newRect in unmatchedDetections) {
            // Anti-duplicate guard: if a returning detection overlaps a currently HELD track
            // (framesMissed > 0), update that existing track & keep its trackId instead of
            // spawning a second overlapping mask on top of the old held mask.
            val heldMatchIdx = findOverlappingHeldTrackIndex(updatedTracks, newRect)
            if (heldMatchIdx >= 0) {
                val held = updatedTracks[heldMatchIdx]
                val anchorPrev = held.interpolateBoundsAtNanos(nowElapsedNanos)
                updatedTracks[heldMatchIdx] = held.copy(
                    bounds = newRect,
                    velocityX = 0f,
                    velocityY = 0f,
                    framesMissed = 0,
                    lastSeenElapsedMs = nowElapsedMs,
                    prevBounds = anchorPrev,
                    lastUpdateElapsedMs = nowElapsedMs,
                    interpolationDurationMs = TARGET_INTERP_WINDOW_MS,
                    velocityPerSecX = 0f,
                    velocityPerSecY = 0f,
                    lastUpdateElapsedNanos = nowElapsedNanos,
                    accelPerSecX = 0f,
                    accelPerSecY = 0f,
                    matchState = if (held.isLocked) SharedTrackMatchState.MATCHED_LOCKED else held.matchState,
                    isEligibleMatch = true
                )
                continue
            }

            val reacquiredIdx = if (!sceneCut) findReacquisitionMatchIndex(newRect, nowElapsedMs, usedTrackIds) else -1
            val reacquired = if (reacquiredIdx >= 0) recentlyExpiredTracks.removeAt(reacquiredIdx) else null
            val assignedId = reacquired?.trackId ?: nextTrackId++
            usedTrackIds.add(assignedId)
            val shouldLockNew = lockedTrackId == null || updatedTracks.none { it.trackId == lockedTrackId }
            if (shouldLockNew && (reacquired?.isLocked == true || lockedTrackId == null || updatedTracks.none { it.trackId == lockedTrackId })) {
                lockedTrackId = assignedId
            }
            val isNowLocked = assignedId == lockedTrackId
            updatedTracks.add(
                SharedTrackedRegion(
                    trackId = assignedId,
                    bounds = newRect,
                    velocityX = 0f,
                    velocityY = 0f,
                    framesMissed = 0,
                    lastSeenElapsedMs = nowElapsedMs,
                    prevBounds = reacquired?.bounds ?: newRect,
                    lastUpdateElapsedMs = nowElapsedMs,
                    interpolationDurationMs = TARGET_INTERP_WINDOW_MS,
                    lastUpdateElapsedNanos = nowElapsedNanos,
                    isLocked = isNowLocked || reacquired?.isLocked == true,
                    matchState = when {
                        isNowLocked || reacquired?.isLocked == true -> SharedTrackMatchState.MATCHED_LOCKED
                        reacquired != null -> reacquired.matchState
                        else -> SharedTrackMatchState.PENDING_TRIAGE
                    },
                    isEligibleMatch = true
                )
            )
        }

        // Collapse any residual duplicate tracks covering the same face so only ONE track/mask exists per face.
        val dedupedTracks = deduplicateOverlappingTracks(updatedTracks, lockedTrackId)
        if (lockedTrackId == null || dedupedTracks.none { it.trackId == lockedTrackId }) {
            lockedTrackId = dedupedTracks.firstOrNull()?.trackId
        }
        val finalLockedId = lockedTrackId
        val finalizedTracks = dedupedTracks.map {
            val locked = it.trackId == finalLockedId
            it.copy(
                isLocked = locked,
                matchState = if (locked) SharedTrackMatchState.MATCHED_LOCKED else it.matchState,
                isEligibleMatch = true
            )
        }.sortedByDescending { it.isLocked }
        activeTracks.clear()
        activeTracks.addAll(finalizedTracks)
        return SharedPersistenceResult(
            tracks = finalizedTracks,
            heldByOcclusion = heldByOcclusion,
            heldByAntiFlicker = heldByAntiFlicker,
            clearedBySceneCutOrDeparture = sceneCut || (finalizedTracks.isEmpty() && backgroundDepartureConfirmed)
        )
    }

    private fun findOverlappingHeldTrackIndex(
        tracks: List<SharedTrackedRegion>,
        rect: NormRect
    ): Int {
        var bestIdx = -1
        var bestScore = 0f
        for (i in tracks.indices) {
            val candidate = tracks[i]
            if (candidate.framesMissed <= 0) continue
            val iou = trackIou(candidate.bounds, rect)
            val overlapRatio = trackMinOverlapRatio(candidate.bounds, rect)
            val centerInside = trackContainsPoint(candidate.bounds, rect.centerX, rect.centerY) ||
                trackContainsPoint(rect, candidate.bounds.centerX, candidate.bounds.centerY)
            if (iou >= 0.18f || (centerInside && overlapRatio >= 0.45f)) {
                val score = iou + if (centerInside) 0.25f else 0f + if (candidate.isLocked) 0.15f else 0f
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }
        }
        return bestIdx
    }

    private fun deduplicateOverlappingTracks(
        tracks: List<SharedTrackedRegion>,
        lockedId: Int?
    ): List<SharedTrackedRegion> {
        if (tracks.size <= 1) return tracks
        val prioritized = tracks.sortedWith(
            compareByDescending<SharedTrackedRegion> { it.framesMissed == 0 }
                .thenByDescending { it.trackId == lockedId }
                .thenBy { it.framesMissed }
                .thenBy { it.trackId }
        )
        val kept = ArrayList<SharedTrackedRegion>(prioritized.size)
        for (candidate in prioritized) {
            val dupIdx = kept.indexOfFirst { existing ->
                if (existing.trackId == candidate.trackId) {
                    true
                } else {
                    val iou = trackIou(existing.bounds, candidate.bounds)
                    val overlapRatio = trackMinOverlapRatio(existing.bounds, candidate.bounds)
                    val centerInside = trackContainsPoint(existing.bounds, candidate.bounds.centerX, candidate.bounds.centerY) ||
                        trackContainsPoint(candidate.bounds, existing.bounds.centerX, existing.bounds.centerY)
                    iou >= 0.35f || (centerInside && overlapRatio >= 0.65f)
                }
            }
            if (dupIdx < 0) {
                kept.add(candidate)
            } else if (candidate.trackId == lockedId && kept[dupIdx].trackId != lockedId) {
                // Keep the locked track ID attached to the fresher position instead of spawning a ghost.
                val fresh = kept[dupIdx]
                kept[dupIdx] = fresh.copy(
                    trackId = candidate.trackId,
                    isLocked = true,
                    matchState = SharedTrackMatchState.MATCHED_LOCKED
                )
            }
        }
        return kept
    }

    private fun trackContainsPoint(r: NormRect, x: Float, y: Float): Boolean =
        x >= r.left && x <= r.right && y >= r.top && y <= r.bottom

    private fun trackIou(a: NormRect, b: NormRect): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)
        val iw = max(0f, interR - interL)
        val ih = max(0f, interB - interT)
        val inter = iw * ih
        val union = (a.width * a.height) + (b.width * b.height) - inter
        return if (union > 0f) inter / union else 0f
    }

    private fun trackMinOverlapRatio(a: NormRect, b: NormRect): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)
        val iw = max(0f, interR - interL)
        val ih = max(0f, interB - interT)
        val inter = iw * ih
        val minArea = max(1e-5f, min(a.width * a.height, b.width * b.height))
        return inter / minArea
    }

    private fun recordRecentlyExpired(track: SharedTrackedRegion) {
        if (track.bounds.width <= 0f || track.bounds.height <= 0f) return
        recentlyExpiredTracks.removeAll { it.trackId == track.trackId }
        recentlyExpiredTracks.add(track)
        while (recentlyExpiredTracks.size > MAX_REACQUISITION_MEMORY) {
            recentlyExpiredTracks.removeAt(0)
        }
    }

    private fun findReacquisitionMatchIndex(
        rect: NormRect,
        nowElapsedMs: Long,
        excludeTrackIds: Set<Int>
    ): Int {
        val newArea = max(1e-5f, rect.width * rect.height)
        var bestIdx = -1
        var bestScore = Float.NEGATIVE_INFINITY
        for (i in recentlyExpiredTracks.indices) {
            val candidate = recentlyExpiredTracks[i]
            if (candidate.trackId in excludeTrackIds) continue
            val ageMs = nowElapsedMs - candidate.lastSeenElapsedMs
            if (ageMs < 0L || ageMs > REACQUISITION_MEMORY_MS) continue
            val candArea = max(1e-5f, candidate.bounds.width * candidate.bounds.height)
            val areaRatio = newArea / candArea
            if (areaRatio !in 0.35f..2.85f) continue
            val dist = hypot(
                (rect.centerX - candidate.bounds.centerX).toDouble(),
                (rect.centerY - candidate.bounds.centerY).toDouble()
            )
            val maxDist = max(0.16, max(rect.width, candidate.bounds.width) * 1.35)
            if (dist > maxDist) continue
            val proximity = (1.0 - dist / (maxDist + 1e-4)).toFloat().coerceIn(0f, 1f)
            val sizeSimilarity = (min(newArea, candArea) / max(newArea, candArea)).coerceIn(0f, 1f)
            val lockBonus = if (candidate.isLocked) 0.15f else 0f
            val score = proximity * 0.65f + sizeSimilarity * 0.35f + lockBonus
            if (score > bestScore) {
                bestScore = score
                bestIdx = i
            }
        }
        return bestIdx
    }

    private fun computeMatchScore(
        existing: SharedTrackedRegion,
        b: NormRect,
        isStickyLocked: Boolean = false
    ): Float {
        val a = existing.bounds
        val leadMult = 1f + min(existing.framesMissed, 10) * 0.45f
        val predCx = (a.centerX + existing.velocityX * leadMult + existing.accelPerSecX * 0.004f).coerceIn(0f, 1f)
        val predCy = (a.centerY + existing.velocityY * leadMult + existing.accelPerSecY * 0.004f).coerceIn(0f, 1f)

        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val unionArea = (a.width * a.height) + (b.width * b.height) - interArea
        val iou = if (unionArea > 0f) interArea / unionArea else 0f

        val dxPred = predCx - b.centerX
        val dyPred = predCy - b.centerY
        val distPred = sqrt(dxPred * dxPred + dyPred * dyPred)
        val dxCurr = a.centerX - b.centerX
        val dyCurr = a.centerY - b.centerY
        val distCurr = sqrt(dxCurr * dxCurr + dyCurr * dyCurr)
        val predGate = when {
            isStickyLocked && existing.framesMissed in 1..48 -> 0.68f
            isStickyLocked -> 0.54f
            existing.framesMissed in 1..24 -> 0.56f
            else -> 0.44f
        }
        val currGate = if (isStickyLocked) 0.54f else 0.44f
        if (iou <= 0f && distCurr > currGate && distPred > predGate) return 0f

        val dist = min(distPred, distCurr)
        val scaleDist = max(currGate, predGate)
        val proximity = (1f - (dist / (scaleDist + 0.06f))).coerceIn(0f, 1f)
        val areaA = max(1e-5f, a.width * a.height)
        val areaB = max(1e-5f, b.width * b.height)
        val sizeRatio = min(areaA, areaB) / max(areaA, areaB)
        val stickinessBonus = if (isStickyLocked && (iou > 0.05f || proximity > 0.25f)) 0.18f else 0f
        return if (iou > 0f) {
            iou * 0.48f + proximity * 0.44f + sizeRatio * 0.08f + stickinessBonus
        } else {
            proximity * 0.44f + sizeRatio * 0.06f + stickinessBonus
        }
    }

    companion object {
        /**
         * معدل قراءة وتحديث التتبع والتنبؤ بالحركة: 2000 إطار بالثانية (2000 Hz / 0.5ms step)
         */
        const val SCAN_RATE_HZ = 2000
        const val TARGET_FPS = SCAN_RATE_HZ
        const val PERSISTENCE_MS = 1800L
        const val SCAN_INTERVAL_MS = 1L
        const val SCAN_INTERVAL_NANOS = 1_000_000_000L / SCAN_RATE_HZ
        const val TARGET_FRAME_INTERVAL_MS = SCAN_INTERVAL_MS
        const val TARGET_SUBFRAME_STEP_MS = 1000f / SCAN_RATE_HZ
        const val TARGET_FRAME_INTERVAL_NANOS = SCAN_INTERVAL_NANOS
        const val TARGET_INTERP_WINDOW_MS = 18.0f
        const val KALMAN_EMA_ALPHA = 0.35f
        const val TARGET_HOLD_TIMEOUT_MS = PERSISTENCE_MS
        const val TARGET_MAX_HOLD_MISSED_FRAMES = 3600

        // Strict stationary deadband & bounded prediction caps to prevent self-oscillation/drift
        // while keeping smooth monotonic chase for genuinely fast-moving subjects.
        const val DEADBAND_POSITION_NORM = 0.0085f
        const val DEADBAND_SPEED_PER_SEC = 0.055f
        const val DEADBAND_ACCEL_PER_SEC = 0.25f
        const val MAX_PREDICT_EXTRAPOLATION_SEC = 0.22f
        const val MAX_PREDICT_SHIFT_X = 0.22f
        const val MAX_PREDICT_SHIFT_Y = 0.18f
        const val MAX_VELOCITY_X_PER_SEC = 1.4f
        const val MAX_VELOCITY_Y_PER_SEC = 1.2f
        const val REACQUISITION_MEMORY_MS = 5_000L
        const val MAX_REACQUISITION_MEMORY = 32
    }
}

/**
 * Pure Kotlin perceptual luminance + chroma contextual scene detector usable over any pixel source
 * (Android Bitmap or iOS CVPixelBuffer). Compares successive frames globally and regionally to
 * distinguish static holds, new subject entries, subject disappearance, rapid scrolling, and scene cuts.
 */
data class SharedContextualSignature(
    val gridSize: Int,
    val luma: IntArray,
    val chromaRG: IntArray,
    val chromaBY: IntArray
) {
    init {
        val total = gridSize * gridSize
        require(luma.size == total && chromaRG.size == total && chromaBY.size == total) {
            "Expected $total samples for ${gridSize}x${gridSize} contextual signature"
        }
    }

    fun copy(): SharedContextualSignature = SharedContextualSignature(
        gridSize = gridSize,
        luma = luma.copyOf(),
        chromaRG = chromaRG.copyOf(),
        chromaBY = chromaBY.copyOf()
    )
}

class SharedSceneChangeDetector(
    private val staticThreshold: Float = 3.5f,
    private val sceneCutThreshold: Float = 26.0f
) {
    private var previousSignature: IntArray? = null
    private var previousOutsideSignature: IntArray? = null
    private var previousContextual: SharedContextualSignature? = null

    fun reset() {
        previousSignature = null
        previousOutsideSignature = null
        previousContextual = null
    }

    fun analyzeLuma8x8(luma64: IntArray): SharedSceneChange {
        require(luma64.size == 64) { "Expected 64 luma samples for 8x8 scene grid" }
        val prev = previousSignature
        previousSignature = luma64.copyOf()
        if (prev == null) return SharedSceneChange.SCENE_CUT

        var totalDiff = 0
        var maxCellDiff = 0
        var changedCells = 0
        for (i in 0 until 64) {
            val diff = abs(luma64[i] - prev[i])
            totalDiff += diff
            if (diff > maxCellDiff) maxCellDiff = diff
            if (diff >= 18) changedCells++
        }
        val meanDiff = totalDiff / 64f
        val isStructuralCut = changedCells >= 46 && meanDiff >= 18.0f

        return when {
            meanDiff >= sceneCutThreshold || isStructuralCut -> SharedSceneChange.SCENE_CUT
            meanDiff < staticThreshold && maxCellDiff < 8 -> SharedSceneChange.STATIC
            else -> SharedSceneChange.MOTION
        }
    }

    fun analyzeLuma8x8OutsideRegions(
        luma64: IntArray,
        maskedNormalizedRegions: List<NormRect>
    ): SharedSceneChange {
        require(luma64.size == 64) { "Expected 64 luma samples for 8x8 scene grid" }
        val prev = previousOutsideSignature
        previousOutsideSignature = luma64.copyOf()
        if (prev == null) return SharedSceneChange.MOTION

        var totalDiff = 0
        var maxCellDiff = 0
        var activeCells = 0
        var changedCells = 0
        val cellPad = 0.04f

        for (row in 0 until 8) {
            val cy = (row + 0.5f) / 8f
            for (col in 0 until 8) {
                val cx = (col + 0.5f) / 8f
                val isInsideBlur = maskedNormalizedRegions.any { r ->
                    cx >= (r.left - cellPad) && cx <= (r.right + cellPad) &&
                        cy >= (r.top - cellPad) && cy <= (r.bottom + cellPad)
                }
                if (!isInsideBlur) {
                    val idx = row * 8 + col
                    val diff = abs(luma64[idx] - prev[idx])
                    totalDiff += diff
                    if (diff > maxCellDiff) maxCellDiff = diff
                    if (diff >= 18) changedCells++
                    activeCells++
                }
            }
        }

        if (activeCells == 0) {
            changedCells = 0
            for (i in 0 until 64) {
                val diff = abs(luma64[i] - prev[i])
                totalDiff += diff
                if (diff > maxCellDiff) maxCellDiff = diff
                if (diff >= 18) changedCells++
            }
            activeCells = 64
        }

        val meanDiff = totalDiff.toFloat() / activeCells.toFloat()
        val isStructuralCut = activeCells >= 8 &&
            changedCells >= (activeCells * 0.72f) &&
            meanDiff >= 18.0f
        return when {
            meanDiff >= sceneCutThreshold || isStructuralCut -> SharedSceneChange.SCENE_CUT
            meanDiff < staticThreshold && maxCellDiff < 6 -> SharedSceneChange.STATIC
            else -> SharedSceneChange.MOTION
        }
    }

    /**
     * Full contextual frame comparison using luminance + chrominance on a fine grid,
     * tracking global cuts, background scroll, localized new subject entries, and
     * per-region visual changes for each previously tracked target box.
     */
    fun analyzeContextualDiff(
        current: SharedContextualSignature,
        trackedRegions: List<NormRect>,
        maskedOverlayRegions: List<NormRect> = emptyList()
    ): SharedContextualDiffResult {
        val prev = previousContextual
        previousContextual = current.copy()
        if (prev == null || prev.gridSize != current.gridSize) {
            return SharedContextualDiffResult(
                changeType = SharedSceneChange.SCENE_CUT,
                meanLumaDiff = 255f,
                meanChromaDiff = 255f,
                backgroundScrollDelta = 0f,
                newEntryDetected = true,
                regionVisualChanges = List(trackedRegions.size) { true }
            )
        }

        val g = current.gridSize
        val totalCells = g * g
        val cellPad = 0.035f
        var bgTotalLuma = 0f
        var bgSignedLumaShift = 0f
        var bgTotalChroma = 0f
        var bgCells = 0
        var bgMaxCellDelta = 0f
        var bgHighEntryCells = 0

        val cellCombinedDiff = FloatArray(totalCells)
        val cellSignedLuma = FloatArray(totalCells)
        val cellChromaDiff = FloatArray(totalCells)
        val cellInBg = BooleanArray(totalCells)

        for (row in 0 until g) {
            val cy = (row + 0.5f) / g.toFloat()
            for (col in 0 until g) {
                val cx = (col + 0.5f) / g.toFloat()
                val idx = row * g + col
                val signedLuma = (current.luma[idx] - prev.luma[idx]).toFloat()
                val dLuma = abs(signedLuma)
                val dChroma = (abs(current.chromaRG[idx] - prev.chromaRG[idx]) +
                    abs(current.chromaBY[idx] - prev.chromaBY[idx])) * 0.5f
                val combined = max(dLuma, dChroma * 0.85f)
                cellCombinedDiff[idx] = combined
                cellSignedLuma[idx] = signedLuma
                cellChromaDiff[idx] = dChroma

                val insideOverlayMask = maskedOverlayRegions.any { r ->
                    cx >= (r.left - cellPad) && cx <= (r.right + cellPad) &&
                        cy >= (r.top - cellPad) && cy <= (r.bottom + cellPad)
                }
                if (!insideOverlayMask) {
                    cellInBg[idx] = true
                    bgTotalLuma += dLuma
                    bgSignedLumaShift += signedLuma
                    bgTotalChroma += dChroma
                    bgCells++
                }
            }
        }

        if (bgCells == 0) {
            for (idx in 0 until totalCells) {
                cellInBg[idx] = true
                bgTotalLuma += abs(cellSignedLuma[idx])
                bgSignedLumaShift += cellSignedLuma[idx]
                bgTotalChroma += cellChromaDiff[idx]
                bgCells++
            }
        }

        // Remove global illumination shift (auto-exposure / room lighting change) before checking
        // structural cuts so lighting fluctuations never break continuous video tracking.
        val globalLumaOffset = bgSignedLumaShift / bgCells.coerceAtLeast(1)
        var centeredTotalLuma = 0f
        var centeredChangedCells = 0

        for (row in 0 until g) {
            val cy = (row + 0.5f) / g.toFloat()
            for (col in 0 until g) {
                val cx = (col + 0.5f) / g.toFloat()
                val idx = row * g + col
                if (!cellInBg[idx]) continue

                val centeredDLuma = abs(cellSignedLuma[idx] - globalLumaOffset)
                val dChroma = cellChromaDiff[idx]
                val centeredCombined = max(centeredDLuma, dChroma * 0.85f)
                centeredTotalLuma += centeredDLuma
                if (centeredCombined > bgMaxCellDelta) bgMaxCellDelta = centeredCombined
                if (centeredDLuma >= 16f || dChroma >= 18f) centeredChangedCells++

                val insideTracked = trackedRegions.any { r ->
                    cx >= (r.left - cellPad) && cx <= (r.right + cellPad) &&
                        cy >= (r.top - cellPad) && cy <= (r.bottom + cellPad)
                }
                if (!insideTracked && centeredCombined >= 18f) {
                    bgHighEntryCells++
                }
            }
        }

        val meanLumaDiff = bgTotalLuma / bgCells.coerceAtLeast(1)
        val centeredMeanLumaDiff = centeredTotalLuma / bgCells.coerceAtLeast(1)
        val meanChromaDiff = bgTotalChroma / bgCells.coerceAtLeast(1)
        val meanCombinedDiff = max(centeredMeanLumaDiff, meanChromaDiff * 0.85f)

        val isStructuralCut = bgCells >= 16 &&
            centeredChangedCells >= (bgCells * 0.78f) &&
            meanCombinedDiff >= (sceneCutThreshold * 0.78f)

        val newEntryDetected = bgHighEntryCells >= 2 || (bgHighEntryCells >= 1 && bgMaxCellDelta >= 16f)

        val isChromaSceneCut = (meanChromaDiff >= max(sceneCutThreshold * 1.25f, 36.0f)) ||
            (bgCells >= 16 &&
                centeredChangedCells >= (bgCells * 0.65f) &&
                meanChromaDiff >= (sceneCutThreshold * 0.85f))

        val changeType = when {
            centeredMeanLumaDiff >= sceneCutThreshold ||
                meanLumaDiff >= (sceneCutThreshold * 1.65f) ||
                isChromaSceneCut ||
                isStructuralCut -> SharedSceneChange.SCENE_CUT
            !newEntryDetected &&
                centeredMeanLumaDiff < staticThreshold &&
                meanLumaDiff < (staticThreshold * 2.5f) &&
                meanChromaDiff < (staticThreshold * 1.4f) &&
                bgMaxCellDelta < 7.5f -> SharedSceneChange.STATIC
            else -> SharedSceneChange.MOTION
        }

        val regionChanges = trackedRegions.map { region ->
            var rSum = 0f
            var rCount = 0
            var rChanged = 0
            for (row in 0 until g) {
                val cy = (row + 0.5f) / g.toFloat()
                if (cy < region.top - 0.04f || cy > region.bottom + 0.04f) continue
                for (col in 0 until g) {
                    val cx = (col + 0.5f) / g.toFloat()
                    if (cx < region.left - 0.04f || cx > region.right + 0.04f) continue
                    val d = cellCombinedDiff[row * g + col]
                    rSum += d
                    rCount++
                    if (d >= 10f) rChanged++
                }
            }
            if (rCount == 0) {
                meanCombinedDiff >= 10f
            } else {
                (rSum / rCount) >= 7.5f || rChanged >= max(1, (rCount * 0.35f).toInt())
            }
        }

        return SharedContextualDiffResult(
            changeType = changeType,
            meanLumaDiff = meanLumaDiff,
            meanChromaDiff = meanChromaDiff,
            backgroundScrollDelta = meanCombinedDiff,
            newEntryDetected = newEntryDetected,
            regionVisualChanges = regionChanges
        )
    }
}

data class SharedRoundedBlurMaskSpec(
    val centerX: Float,
    val centerY: Float,
    val halfWidth: Float,
    val halfHeight: Float,
    val cornerRadius: Float,
    val featherWidth: Float,
    val angleDeg: Float = 0f
)

/**
 * Pure Kotlin geometry calculator for feathered rounded-rectangle masks across Android Canvas
 * and Apple CoreImage/Metal renderers.
 */
object SharedBlurGeometryPlanner {

    fun computeRoundedMaskSpec(
        bounds: NormRect,
        angleDeg: Float = 0f
    ): SharedRoundedBlurMaskSpec {
        val safeHw = (bounds.width * 0.485f).coerceAtLeast(2f)
        val safeHh = (bounds.height * 0.485f).coerceAtLeast(2f)
        val minor = min(safeHw, safeHh)
        val cr = (minor * 0.44f).coerceAtLeast(2f)
        val feather = (minor * 0.20f).coerceAtMost(cr * 0.82f).coerceAtLeast(1f)
        return SharedRoundedBlurMaskSpec(
            centerX = bounds.centerX,
            centerY = bounds.centerY,
            halfWidth = safeHw,
            halfHeight = safeHh,
            cornerRadius = cr,
            featherWidth = feather,
            angleDeg = angleDeg
        )
    }

    fun computeNormalizedEyeBand(
        face: SharedFaceCandidate,
        frameWidth: Float,
        frameHeight: Float
    ): Pair<NormRect, Float> {
        val w = frameWidth.coerceAtLeast(1f)
        val h = frameHeight.coerceAtLeast(1f)
        val left = face.leftEye
        val right = face.rightEye
        val yawScale = 1f + (abs(face.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)

        return if (left != null && right != null) {
            val dx = right.x - left.x
            val dy = right.y - left.y
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                .coerceAtLeast(face.bounds.width * 0.34f)
            val midX = (left.x + right.x) * 0.5f
            val midY = (left.y + right.y) * 0.5f
            val halfW = max(dist * 1.24f, face.bounds.width * 0.58f) * yawScale
            val halfH = max(
                dist * 0.36f,
                max(face.eyeHeight * 1.48f, face.bounds.height * 0.145f)
            )
            val angle = if (abs(dx) > 2f) {
                (atan2(dy.toDouble(), dx.toDouble()) * (180.0 / kotlin.math.PI)).toFloat()
                    .coerceIn(-35f, 35f)
            } else {
                face.headEulerAngleZ.coerceIn(-35f, 35f)
            }
            NormRect(
                left = ((midX - halfW) / w).coerceIn(0f, 1f),
                top = ((midY - halfH) / h).coerceIn(0f, 1f),
                right = ((midX + halfW) / w).coerceIn(0f, 1f),
                bottom = ((midY + halfH) / h).coerceIn(0f, 1f)
            ) to angle
        } else if (left != null || right != null) {
            val visibleEye = left ?: right!!
            val halfW = face.bounds.width * 0.58f * yawScale
            val halfH = max(face.eyeHeight * 1.48f, face.bounds.height * 0.145f)
            val shift = if (left != null) face.bounds.width * 0.14f else -face.bounds.width * 0.14f
            val midX = (visibleEye.x + shift).coerceIn(face.bounds.left, face.bounds.right)
            NormRect(
                left = ((midX - halfW) / w).coerceIn(0f, 1f),
                top = ((visibleEye.y - halfH) / h).coerceIn(0f, 1f),
                right = ((midX + halfW) / w).coerceIn(0f, 1f),
                bottom = ((visibleEye.y + halfH) / h).coerceIn(0f, 1f)
            ) to face.headEulerAngleZ.coerceIn(-35f, 35f)
        } else {
            val b = face.bounds
            val eyeY = b.top + b.height * 0.39f
            val halfW = b.width * 0.58f * yawScale
            val halfH = b.height * 0.145f
            NormRect(
                left = ((b.centerX - halfW) / w).coerceIn(0f, 1f),
                top = ((eyeY - halfH) / h).coerceIn(0f, 1f),
                right = ((b.centerX + halfW) / w).coerceIn(0f, 1f),
                bottom = ((eyeY + halfH) / h).coerceIn(0f, 1f)
            ) to face.headEulerAngleZ.coerceIn(-35f, 35f)
        }
    }
}
