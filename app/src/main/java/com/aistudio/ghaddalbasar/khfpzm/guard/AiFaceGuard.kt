package com.aistudio.ghaddalbasar.khfpzm.guard

import android.graphics.Bitmap
import android.graphics.RectF
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter

enum class AiFaceGuardAction {
    HOLD_ACTIVE_LAYER,
    TRIGGER_REACQUISITION,
    FORCE_SAFE_AB_SWAP,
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
    val isRevealingOverride: Boolean = false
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

class AiFaceGuard {
    fun evaluate(snapshot: AiFaceGuardSnapshot): List<AiFaceGuardCommand> {
        val commands = ArrayList<AiFaceGuardCommand>()
        for (tid in snapshot.activeTrackIds) {
            if (tid < 0) {
                commands.add(AiFaceGuardCommand(AiFaceGuardAction.REMOVE_NON_SELECTED_MASK, tid, reason = "invalid_track_id"))
            }
        }
        if (snapshot.isStaticFrame) {
            for (obs in snapshot.observations) {
                if (obs.trackId >= 0) {
                    commands.add(AiFaceGuardCommand(AiFaceGuardAction.FREEZE_STATIC_MASK, obs.trackId, obs.normBounds, "static_deadzone"))
                }
            }
        }
        return commands
    }

    fun reset() {}
}
