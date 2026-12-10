package com.example.shared

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class SharedTrackedRegion(
    val trackId: Int,
    val bounds: NormRect,
    val velocityX: Float,
    val velocityY: Float,
    val framesMissed: Int = 0,
    val lastSeenElapsedMs: Long = 0L
) {
    fun predictedBounds(leadScale: Float = 0.76f, padRatio: Float = 0.14f): NormRect {
        val padW = bounds.width * padRatio
        val padH = bounds.height * padRatio
        val shiftX = velocityX * leadScale
        val shiftY = velocityY * leadScale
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
}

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
    private val activeTracks = mutableListOf<SharedTrackedRegion>()

    fun reset() {
        activeTracks.clear()
        nextTrackId = 1
    }

    fun currentTracks(): List<SharedTrackedRegion> = activeTracks.toList()

    fun evictTracksOverlapping(
        rejectedNormalizedBounds: List<NormRect>,
        protectedNormalizedBounds: List<NormRect> = emptyList()
    ) {
        if (rejectedNormalizedBounds.isEmpty() || activeTracks.isEmpty()) return
        activeTracks.removeAll { track ->
            val protectedByActiveMatch = protectedNormalizedBounds.any { matched ->
                computeMatchScore(track, matched) > 0.20f || track.bounds.intersects(matched)
            }
            if (protectedByActiveMatch) return@removeAll false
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

        for (existing in activeTracks) {
            var bestIdx = -1
            var bestScore = 0.10f

            for (i in unmatchedDetections.indices) {
                val score = computeMatchScore(existing, unmatchedDetections[i])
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
                    existing.framesMissed > 0 || displacement >= 0.025f -> 1.0f
                    displacement < 0.012f -> 0.44f
                    else -> 0.92f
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
                val smoothVx = existing.velocityX * 0.30f + dx * 0.70f
                val smoothVy = existing.velocityY * 0.30f + dy * 0.70f

                updatedTracks.add(
                    SharedTrackedRegion(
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
                val shouldKeepTrack = if (strictExpirationTtlMs != null) {
                    val effectiveMaxTtl = min(holdGracePeriodMs.coerceAtLeast(200L), strictExpirationTtlMs)
                    val withinTtl = elapsedSinceSeen < effectiveMaxTtl
                    val withinMinAntiFlicker = elapsedSinceSeen < 200L
                    val withinConfirmBudget = existing.framesMissed < maxMissedFrames
                    withinTtl && (withinConfirmBudget || withinMinAntiFlicker)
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
                            framesMissed = existing.framesMissed + 1
                        )
                    )
                }
            }
        }

        for (newRect in unmatchedDetections) {
            updatedTracks.add(
                SharedTrackedRegion(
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

    private fun computeMatchScore(existing: SharedTrackedRegion, b: NormRect): Float {
        val a = existing.bounds
        val predCx = (a.centerX + existing.velocityX).coerceIn(0f, 1f)
        val predCy = (a.centerY + existing.velocityY).coerceIn(0f, 1f)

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
        val dist = min(distPred, distCurr)
        val maxDist = if (existing.framesMissed <= 3) 0.40f else 0.32f
        if (iou <= 0f && dist > maxDist) return 0f

        val proximity = (1f - (dist / (maxDist + 0.08f))).coerceIn(0f, 1f)
        val areaA = max(1e-5f, a.width * a.height)
        val areaB = max(1e-5f, b.width * b.height)
        val sizeRatio = min(areaA, areaB) / max(areaA, areaB)
        return if (iou > 0f) {
            iou * 0.48f + proximity * 0.44f + sizeRatio * 0.08f
        } else {
            proximity * 0.44f + sizeRatio * 0.06f
        }
    }
}

/**
 * Pure Kotlin 8x8 perceptual luminance scene detector usable over any pixel source
 * (Android Bitmap or iOS CVPixelBuffer).
 */
class SharedSceneChangeDetector(
    private val staticThreshold: Float = 3.5f,
    private val sceneCutThreshold: Float = 26.0f
) {
    private var previousSignature: IntArray? = null
    private var previousOutsideSignature: IntArray? = null

    fun reset() {
        previousSignature = null
        previousOutsideSignature = null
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
            val halfW = max(dist * 1.05f, face.bounds.width * 0.46f) * yawScale
            val halfH = max(
                dist * 0.38f,
                max(face.eyeHeight * 1.45f, face.bounds.height * 0.145f)
            )
            val angle = if (abs(dx) > 4f) {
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
            val halfW = face.bounds.width * 0.46f * yawScale
            val halfH = max(face.eyeHeight * 1.45f, face.bounds.height * 0.145f)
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
            val halfW = b.width * 0.46f * yawScale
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
