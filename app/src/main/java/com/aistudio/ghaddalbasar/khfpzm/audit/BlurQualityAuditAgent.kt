package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.Bitmap
import android.graphics.RectF
import com.example.domain.model.PersonFilter
import kotlin.math.max

enum class AuditRepairAction {
    NONE,
    HOLD_ACTIVE_MASK,
    REACQUIRE_TARGET,
    REMOVE_STALE_MASK,
    FREEZE_STATIC_MASK,
    FORCE_OVERRIDE_BODY
}

data class AuditRepairCommand(
    val trackId: Int,
    val action: AuditRepairAction,
    val suggestedBounds: RectF? = null,
    val reason: String = ""
)

data class AuditFrameSnapshot(
    val timestampMs: Long = 0L,
    val personFilter: PersonFilter = PersonFilter.WOMEN_ONLY,
    val activeTrackIds: List<Int> = emptyList(),
    val activeBounds: Map<Int, RectF> = emptyMap(),
    val detectedCandidates: List<CandidateSignal> = emptyList(),
    val isStaticFrame: Boolean = false,
    val frameBitmap: Bitmap? = null
)

object MlKitIndependentFaceSpotter {
    const val MAX_AUDIT_INPUT_SIDE_PX = 480

    fun downscaleForAudit(source: Bitmap, maxSide: Int = MAX_AUDIT_INPUT_SIDE_PX): Bitmap {
        val w = source.width
        val h = source.height
        val longest = max(w, h)
        if (longest <= maxSide || maxSide <= 0) return source
        val scale = maxSide.toFloat() / longest.toFloat()
        val targetW = max(1, (w * scale).toInt())
        val targetH = max(1, (h * scale).toInt())
        return runCatching { Bitmap.createScaledBitmap(source, targetW, targetH, true) }.getOrDefault(source)
    }
}

class BlurQualityAuditAgent {
    fun evaluate(snapshot: AuditFrameSnapshot): List<AuditRepairCommand> {
        val commands = ArrayList<AuditRepairCommand>()
        val candidateIds = snapshot.detectedCandidates.map { it.trackId }.toSet()
        for (tid in snapshot.activeTrackIds) {
            if (tid < 0) {
                commands.add(AuditRepairCommand(tid, AuditRepairAction.REMOVE_STALE_MASK, reason = "invalid_track_id"))
            } else if (snapshot.isStaticFrame && tid in candidateIds) {
                commands.add(AuditRepairCommand(tid, AuditRepairAction.FREEZE_STATIC_MASK, snapshot.activeBounds[tid], "static_frame"))
            }
        }
        return commands
    }

    fun reset() {}
}
