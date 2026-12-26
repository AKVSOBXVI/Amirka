package com.aistudio.ghaddalbasar.khfpzm.guard

import android.graphics.Bitmap
import android.graphics.RectF
import com.aistudio.ghaddalbasar.khfpzm.ai.SingleLayerBlurCoordinator
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

enum class AiFaceGuardAction {
    HOLD_ACTIVE_LAYER,
    TRIGGER_REACQUISITION,
    REBLUR_SELECTED_FACE,
    UPDATE_MASK_POSITION,
    RESIZE_MASK_TO_FACE,
    REASSIGN_TRACK_MASK,
    REMOVE_NON_SELECTED_MASK,
    FREEZE_STATIC_MASK
}

data class AiFaceGuardCommand(
    val action: AiFaceGuardAction,
    val trackId: Int = -1,
    val targetBounds: RectF? = null,
    val reason: String = ""
)

data class FaceGuardObservation(
    val trackId: Int,
    val normBounds: RectF,
    val gender: DetectedGender = DetectedGender.UNKNOWN,
    val confidence: Float = 0.5f,
    val isRevealingOverride: Boolean = false,
    val beardMustacheScore: Float = 0f
)

data class AiFaceGuardSnapshot(
    val timestampMs: Long = 0L,
    val personFilter: PersonFilter = PersonFilter.WOMEN_ONLY,
    val observations: List<FaceGuardObservation> = emptyList(),
    val activeTrackIds: List<Int> = emptyList(),
    val activeBounds: Map<Int, RectF> = emptyMap(),
    val isStaticFrame: Boolean = false,
    val frameBitmap: Bitmap? = null
)

data class AiFaceGuardVerification(
    val isClean: Boolean,
    val remainingIssues: List<AiFaceGuardCommand>
)

/**
 * Independent second auditing AI (single-layer direct blur mode — zero Double Buffering / zero A-B swapping).
 * Audits every frame independently to verify:
 * 1. Every selected face (and every confirmed sensitive override, even under MEN_ONLY / WOMEN_ONLY) is blurred.
 * 2. Every non-selected or invalid TrackID face is NOT blurred.
 * 3. Every active blur mask stays accurately positioned and sized over its own TrackID without drifting or jumping.
 * 4. Static faces remain frozen with zero jitter; temporary detection drops hold the last valid mask inside [holdGraceMs].
 * 5. Departed faces are cleaned up immediately after [holdGraceMs] expires so zero stale masks remain.
 */
class AiFaceGuard(
    private val holdGraceMs: Long = DEFAULT_HOLD_GRACE_MS,
    private val maxCenterDriftNorm: Float = DEFAULT_MAX_CENTER_DRIFT_NORM,
    private val maxScaleDeltaRatio: Float = DEFAULT_MAX_SCALE_DELTA_RATIO,
    private val crossJumpIoUThreshold: Float = DEFAULT_CROSS_JUMP_IOU
) {
    private data class GuardTrackMemory(
        val lastSeenMs: Long,
        val lastBounds: RectF,
        val lastSelected: Boolean,
        val lastOverride: Boolean
    )

    private val trackMemory = HashMap<Int, GuardTrackMemory>()

    fun evaluate(snapshot: AiFaceGuardSnapshot): List<AiFaceGuardCommand> {
        val commands = ArrayList<AiFaceGuardCommand>()
        val nowMs = snapshot.timestampMs
        val obsById = HashMap<Int, FaceGuardObservation>(snapshot.observations.size)

        for (obs in snapshot.observations) {
            if (obs.trackId < 0 || !SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(obs.normBounds)) {
                continue
            }
            obsById[obs.trackId] = obs
            val shouldBlur = isObservationSelected(obs, snapshot.personFilter)
            val latchedOverride = obs.isRevealingOverride || (trackMemory[obs.trackId]?.lastOverride == true)
            trackMemory[obs.trackId] = GuardTrackMemory(
                lastSeenMs = nowMs,
                lastBounds = RectF(obs.normBounds),
                lastSelected = shouldBlur || latchedOverride,
                lastOverride = latchedOverride
            )
        }

        val activeSet = snapshot.activeTrackIds.toSet()

        // 1. Validate every currently rendered mask.
        for (tid in activeSet) {
            if (tid < 0) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.REMOVE_NON_SELECTED_MASK,
                        trackId = tid,
                        reason = "invalid_track_id"
                    )
                )
                continue
            }
            val activeRect = snapshot.activeBounds[tid]
            if (activeRect == null || !SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(activeRect)) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.REMOVE_NON_SELECTED_MASK,
                        trackId = tid,
                        reason = "invalid_mask_bounds"
                    )
                )
                continue
            }

            val obs = obsById[tid]
            if (obs == null) {
                // Temporarily missing from current detection frame: hold inside holdGraceMs, else clean up.
                val mem = trackMemory[tid]
                if (mem == null || !mem.lastSelected) {
                    commands.add(
                        AiFaceGuardCommand(
                            action = AiFaceGuardAction.REMOVE_NON_SELECTED_MASK,
                            trackId = tid,
                            reason = "orphan_untracked_mask"
                        )
                    )
                    trackMemory.remove(tid)
                } else {
                    val elapsed = (nowMs - mem.lastSeenMs).coerceAtLeast(0L)
                    if (elapsed <= holdGraceMs) {
                        commands.add(
                            AiFaceGuardCommand(
                                action = AiFaceGuardAction.HOLD_ACTIVE_LAYER,
                                trackId = tid,
                                targetBounds = RectF(mem.lastBounds),
                                reason = "temporary_detection_delay"
                            )
                        )
                        commands.add(
                            AiFaceGuardCommand(
                                action = AiFaceGuardAction.TRIGGER_REACQUISITION,
                                trackId = tid,
                                targetBounds = RectF(mem.lastBounds),
                                reason = "reacquire_missing_selected_face"
                            )
                        )
                    } else {
                        commands.add(
                            AiFaceGuardCommand(
                                action = AiFaceGuardAction.REMOVE_NON_SELECTED_MASK,
                                trackId = tid,
                                reason = "track_expired_cleanup_stale_mask"
                            )
                        )
                        trackMemory.remove(tid)
                    }
                }
                continue
            }

            val mustBlur = isObservationSelected(obs, snapshot.personFilter) ||
                (trackMemory[tid]?.lastOverride == true)
            if (!mustBlur) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.REMOVE_NON_SELECTED_MASK,
                        trackId = tid,
                        reason = "non_selected_face_blurred"
                    )
                )
                continue
            }

            // Detect cross-face mask jump.
            val ownIoU = computeIoU(activeRect, obs.normBounds)
            val jumpedToOther = obsById.values.any { other ->
                other.trackId != tid &&
                    computeIoU(activeRect, other.normBounds) >= crossJumpIoUThreshold &&
                    ownIoU < 0.25f
            }
            if (jumpedToOther) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.REASSIGN_TRACK_MASK,
                        trackId = tid,
                        targetBounds = RectF(obs.normBounds),
                        reason = "mask_jumped_to_another_face"
                    )
                )
                continue
            }

            if (snapshot.isStaticFrame) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.FREEZE_STATIC_MASK,
                        trackId = tid,
                        targetBounds = RectF(obs.normBounds),
                        reason = "static_deadzone_freeze"
                    )
                )
                continue
            }

            // Check position drift and scale mismatch.
            val centerDrift = hypot(
                (activeRect.centerX() - obs.normBounds.centerX()).toDouble(),
                (activeRect.centerY() - obs.normBounds.centerY()).toDouble()
            ).toFloat()
            val widthDelta = abs(activeRect.width() - obs.normBounds.width()) /
                obs.normBounds.width().coerceAtLeast(1e-3f)
            val heightDelta = abs(activeRect.height() - obs.normBounds.height()) /
                obs.normBounds.height().coerceAtLeast(1e-3f)

            if (widthDelta > maxScaleDeltaRatio || heightDelta > maxScaleDeltaRatio) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.RESIZE_MASK_TO_FACE,
                        trackId = tid,
                        targetBounds = RectF(obs.normBounds),
                        reason = "mask_scale_mismatch"
                    )
                )
            } else if (centerDrift > maxCenterDriftNorm) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.UPDATE_MASK_POSITION,
                        trackId = tid,
                        targetBounds = RectF(obs.normBounds),
                        reason = "mask_position_lag"
                    )
                )
            }
        }

        // 2. Ensure every selected face (including sensitive override) currently has an active mask.
        for (obs in obsById.values) {
            val mustBlur = isObservationSelected(obs, snapshot.personFilter) ||
                (trackMemory[obs.trackId]?.lastOverride == true)
            if (mustBlur && obs.trackId !in activeSet) {
                commands.add(
                    AiFaceGuardCommand(
                        action = AiFaceGuardAction.REBLUR_SELECTED_FACE,
                        trackId = obs.trackId,
                        targetBounds = RectF(obs.normBounds),
                        reason = if (obs.isRevealingOverride) {
                            "missing_sensitive_override_blur"
                        } else {
                            "missing_selected_face_blur"
                        }
                    )
                )
            }
        }

        // Prune expired memory entries so memory never grows unbounded.
        val it = trackMemory.entries.iterator()
        while (it.hasNext()) {
            val entry = it.next()
            if (entry.key !in activeSet && entry.key !in obsById && (nowMs - entry.value.lastSeenMs) > holdGraceMs) {
                it.remove()
            }
        }

        return commands
    }

    /**
     * Re-verifies a repaired frame snapshot; ignores purely informational [AiFaceGuardAction.FREEZE_STATIC_MASK].
     */
    fun verifyAfterRepair(repairedSnapshot: AiFaceGuardSnapshot): AiFaceGuardVerification {
        val remaining = evaluate(repairedSnapshot).filter {
            it.action != AiFaceGuardAction.FREEZE_STATIC_MASK
        }
        return AiFaceGuardVerification(
            isClean = remaining.isEmpty(),
            remainingIssues = remaining
        )
    }

    fun reset() {
        trackMemory.clear()
    }

    companion object {
        const val DEFAULT_HOLD_GRACE_MS = 220L
        const val DEFAULT_MAX_CENTER_DRIFT_NORM = 0.045f
        const val DEFAULT_MAX_SCALE_DELTA_RATIO = 0.18f
        const val DEFAULT_CROSS_JUMP_IOU = 0.35f

        /**
         * Independent selection rule used by AI Face Guard.
         * Sensitive override ALWAYS forces blur regardless of MEN_ONLY / WOMEN_ONLY.
         */
        fun isObservationSelected(obs: FaceGuardObservation, filter: PersonFilter): Boolean {
            if (obs.trackId < 0 || !SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(obs.normBounds)) {
                return false
            }
            if (obs.isRevealingOverride) return true
            return when (filter) {
                PersonFilter.WOMEN_ONLY -> obs.gender == DetectedGender.FEMALE && obs.beardMustacheScore <= 0.08f
                PersonFilter.MEN_ONLY -> obs.gender == DetectedGender.MALE
                PersonFilter.WOMEN_AND_MEN -> obs.gender != DetectedGender.UNKNOWN
            }
        }

        private fun computeIoU(a: RectF, b: RectF): Float {
            val l = max(a.left, b.left)
            val t = max(a.top, b.top)
            val r = min(a.right, b.right)
            val bot = min(a.bottom, b.bottom)
            if (r <= l || bot <= t) return 0f
            val inter = (r - l) * (bot - t)
            val union = (a.width() * a.height() + b.width() * b.height() - inter).coerceAtLeast(1e-6f)
            return (inter / union).coerceIn(0f, 1f)
        }
    }
}
