package com.example.shared

import android.graphics.RectF

data class NormRect(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f

    fun toRectF(): RectF = RectF(left, top, right, bottom)

    companion object {
        fun fromRectF(rect: RectF): NormRect = NormRect(
            left = rect.left.coerceIn(0f, 1f),
            top = rect.top.coerceIn(0f, 1f),
            right = rect.right.coerceIn(0f, 1f),
            bottom = rect.bottom.coerceIn(0f, 1f)
        )
    }
}

object SharedMotionTracker {
    const val DEADBAND_SPEED_PER_SEC = 0.015f
    const val MAX_VELOCITY_X_PER_SEC = 3.0f
    const val MAX_VELOCITY_Y_PER_SEC = 3.0f
    const val MAX_PREDICT_EXTRAPOLATION_SEC = 0.12f
    const val MAX_PREDICT_SHIFT_X = 0.06f
    const val MAX_PREDICT_SHIFT_Y = 0.06f
}

enum class DevicePerformanceTier {
    LOW,
    MEDIUM,
    HIGH
}

data class ShieldPipelineMetrics(
    val inferenceMs: Long = 0L,
    val activeTracks: Int = 0,
    val droppedFrames: Int = 0
)

data class ShieldPipelineTelemetry(
    val fps: Float = 0f,
    val latencyMs: Long = 0L,
    val tier: DevicePerformanceTier = DevicePerformanceTier.MEDIUM,
    val metrics: ShieldPipelineMetrics = ShieldPipelineMetrics()
)
