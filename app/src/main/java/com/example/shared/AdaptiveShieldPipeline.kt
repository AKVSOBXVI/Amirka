package com.example.shared

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Coarse hardware capability tier used to adapt live Screen Shield capture and AI inference
 * resolution without changing any user-facing UI or weakening protection continuity.
 */
enum class DevicePerformanceTier {
    LOW,
    BALANCED,
    HIGH
}

/**
 * Immutable snapshot of adaptive capture/AI sizing parameters for the current device tier
 * and observed inference latency.
 */
data class AdaptiveResolutionPlan(
    val tier: DevicePerformanceTier,
    val captureMaxSidePx: Int,
    val mlInputMaxSidePx: Int,
    val reacquisitionMaxSidePx: Int,
    val blurLayerMaxSidePx: Int,
    val provisionalBlurLayerMaxSidePx: Int,
    val minMlEnqueueIntervalMs: Long,
    val idleLoopDelayMs: Long,
    val motionLoopDelayMs: Long
)

/**
 * Snapshot of live Screen Shield pipeline measurements (FPS, latency, drops, blur interruptions).
 */
data class ShieldPipelineMetrics(
    val capturedFrames: Long,
    val processedFrames: Long,
    val droppedStaleFrames: Long,
    val blurInterruptions: Long,
    val emaLatencyMs: Float,
    val lastLatencyMs: Long,
    val peakLatencyMs: Long,
    val p95LatencyMs: Float,
    val effectiveFps: Float,
    val activeMlMaxSidePx: Int
)

/**
 * Pure Kotlin adaptive resolution controller for the Screen Shield pipeline.
 * - Steps input resolution UP toward the tier ceiling when hardware acceleration (GPU/NPU/fast CPU)
 *   keeps inference latency well within budget (sharper face/boundary accuracy & small-target recall).
 * - Steps input resolution DOWN cleanly when latency climbs above budget (preventing lag/stalls
 *   while preserving uninterrupted blur continuity).
 */
class AdaptiveResolutionController(
    val tier: DevicePerformanceTier,
    private val batterySaverActive: Boolean = false
) {
    private val lock = Any()

    private val minMlSide: Int = when {
        batterySaverActive -> 224
        tier == DevicePerformanceTier.LOW -> 224
        else -> 240
    }
    private val maxMlSide: Int = when {
        batterySaverActive -> 288
        tier == DevicePerformanceTier.LOW -> 288
        tier == DevicePerformanceTier.BALANCED -> 320
        else -> 384
    }
    private val targetLatencyHighMs: Float = when {
        batterySaverActive -> 52f
        tier == DevicePerformanceTier.LOW -> 58f
        tier == DevicePerformanceTier.BALANCED -> 46f
        else -> 38f
    }
    private val targetLatencyLowMs: Float = when {
        batterySaverActive -> 26f
        tier == DevicePerformanceTier.LOW -> 28f
        tier == DevicePerformanceTier.BALANCED -> 24f
        else -> 20f
    }

    private var currentMlSide: Int = when {
        batterySaverActive -> 256
        tier == DevicePerformanceTier.LOW -> 256
        tier == DevicePerformanceTier.BALANCED -> 320
        else -> 352
    }.coerceIn(minMlSide, maxMlSide)

    private var emaLatencyMs: Float = 0f
    private var lastAdjustmentMs: Long = 0L
    private var fastStreak: Int = 0
    private var slowStreak: Int = 0

    fun currentPlan(): AdaptiveResolutionPlan = synchronized(lock) {
        val captureMax = when {
            batterySaverActive || tier == DevicePerformanceTier.LOW -> 720
            tier == DevicePerformanceTier.BALANCED -> 864
            else -> 960
        }
        val reacqMax = min(maxMlSide, max(minMlSide, currentMlSide - 16))
        val blurMax = when {
            batterySaverActive || tier == DevicePerformanceTier.LOW -> 224
            currentMlSide >= 352 -> 320
            else -> 288
        }
        val provisionalBlurMax = min(blurMax, 224)
        val minEnqueueMs = when {
            batterySaverActive -> 24L
            tier == DevicePerformanceTier.LOW -> 20L
            else -> 12L
        }
        val idleDelayMs = when {
            batterySaverActive -> 10L
            tier == DevicePerformanceTier.LOW -> 8L
            else -> 6L
        }
        val motionDelayMs = when {
            batterySaverActive -> 6L
            tier == DevicePerformanceTier.LOW -> 5L
            else -> 4L
        }
        AdaptiveResolutionPlan(
            tier = tier,
            captureMaxSidePx = captureMax,
            mlInputMaxSidePx = currentMlSide,
            reacquisitionMaxSidePx = reacqMax,
            blurLayerMaxSidePx = blurMax,
            provisionalBlurLayerMaxSidePx = provisionalBlurMax,
            minMlEnqueueIntervalMs = minEnqueueMs,
            idleLoopDelayMs = idleDelayMs,
            motionLoopDelayMs = motionDelayMs
        )
    }

    fun recordInferenceLatency(latencyMs: Long, nowMs: Long): AdaptiveResolutionPlan = synchronized(lock) {
        val clamped = latencyMs.coerceIn(1L, 1000L).toFloat()
        emaLatencyMs = if (emaLatencyMs <= 0f) clamped else emaLatencyMs * 0.72f + clamped * 0.28f

        if (nowMs - lastAdjustmentMs >= ADJUST_COOLDOWN_MS) {
            if (emaLatencyMs > targetLatencyHighMs) {
                slowStreak++
                fastStreak = 0
                if (slowStreak >= 2 && currentMlSide > minMlSide) {
                    currentMlSide = max(minMlSide, currentMlSide - STEP_PX)
                    lastAdjustmentMs = nowMs
                    slowStreak = 0
                }
            } else if (emaLatencyMs < targetLatencyLowMs) {
                fastStreak++
                slowStreak = 0
                if (fastStreak >= 4 && currentMlSide < maxMlSide) {
                    currentMlSide = min(maxMlSide, currentMlSide + STEP_PX)
                    lastAdjustmentMs = nowMs
                    fastStreak = 0
                }
            } else {
                slowStreak = 0
                fastStreak = 0
            }
        }
        currentPlan()
    }

    fun reset() = synchronized(lock) {
        emaLatencyMs = 0f
        lastAdjustmentMs = 0L
        fastStreak = 0
        slowStreak = 0
    }

    companion object {
        private const val STEP_PX = 32
        private const val ADJUST_COOLDOWN_MS = 650L

        fun resolveDeviceTier(
            isLowRamDevice: Boolean,
            memoryClassMb: Int,
            cpuCores: Int
        ): DevicePerformanceTier = when {
            isLowRamDevice || memoryClassMb < 192 || cpuCores <= 4 -> DevicePerformanceTier.LOW
            memoryClassMb >= 384 && cpuCores >= 8 -> DevicePerformanceTier.HIGH
            else -> DevicePerformanceTier.BALANCED
        }
    }
}

/**
 * Tracks live throughput, inference latency distribution, dropped stale frames, and unintended
 * blur interruptions (where active blur drops and immediately resumes within [INTERRUPTION_WINDOW_MS]).
 */
class ShieldPipelineTelemetry {
    private val lock = Any()
    private val latencyRing = LongArray(RING_SIZE)
    private var ringIdx = 0
    private var ringCount = 0

    private var capturedFrames = 0L
    private var processedFrames = 0L
    private var droppedStaleFrames = 0L
    private var blurInterruptions = 0L

    private var emaLatencyMs = 0f
    private var lastLatencyMs = 0L
    private var peakLatencyMs = 0L
    private var windowStartMs = 0L
    private var windowFrames = 0L
    private var effectiveFps = 0f
    private var activeMlMaxSidePx = 320

    private var hadActiveBlur = false
    private var lastBlurLostMs = -1L

    fun onFrameCaptured() = synchronized(lock) {
        capturedFrames++
    }

    fun onStaleFrameDropped(delta: Long = 1L) = synchronized(lock) {
        if (delta > 0L) droppedStaleFrames += delta
    }

    fun onFrameProcessed(
        latencyMs: Long,
        nowMs: Long,
        hasActiveBlur: Boolean,
        mlMaxSidePx: Int,
        confirmedSceneCut: Boolean = false
    ) = synchronized(lock) {
        val safeLatency = latencyMs.coerceAtLeast(1L)
        processedFrames++
        lastLatencyMs = safeLatency
        if (safeLatency > peakLatencyMs) peakLatencyMs = safeLatency
        emaLatencyMs = if (emaLatencyMs <= 0f) safeLatency.toFloat() else emaLatencyMs * 0.80f + safeLatency * 0.20f
        activeMlMaxSidePx = mlMaxSidePx

        latencyRing[ringIdx] = safeLatency
        ringIdx = (ringIdx + 1) % RING_SIZE
        if (ringCount < RING_SIZE) ringCount++

        if (windowStartMs <= 0L) {
            windowStartMs = nowMs
            windowFrames = 1L
        } else {
            windowFrames++
            val elapsed = nowMs - windowStartMs
            if (elapsed >= FPS_WINDOW_MS) {
                effectiveFps = (windowFrames * 1000f) / elapsed.toFloat().coerceAtLeast(1f)
                windowStartMs = nowMs
                windowFrames = 0L
            }
        }

        if (confirmedSceneCut) {
            hadActiveBlur = hasActiveBlur
            lastBlurLostMs = -1L
        } else {
            if (hadActiveBlur && !hasActiveBlur) {
                lastBlurLostMs = nowMs
            } else if (!hadActiveBlur && hasActiveBlur && lastBlurLostMs >= 0L) {
                val gapMs = abs(nowMs - lastBlurLostMs)
                if (gapMs <= INTERRUPTION_WINDOW_MS) {
                    blurInterruptions++
                }
                lastBlurLostMs = -1L
            }
            hadActiveBlur = hasActiveBlur
        }
    }

    fun snapshot(): ShieldPipelineMetrics = synchronized(lock) {
        val p95 = if (ringCount == 0) {
            0f
        } else {
            val copy = LongArray(ringCount) { latencyRing[it] }
            copy.sort()
            val idx = ((ringCount - 1) * 0.95f).toInt().coerceIn(0, ringCount - 1)
            copy[idx].toFloat()
        }
        ShieldPipelineMetrics(
            capturedFrames = capturedFrames,
            processedFrames = processedFrames,
            droppedStaleFrames = droppedStaleFrames,
            blurInterruptions = blurInterruptions,
            emaLatencyMs = emaLatencyMs,
            lastLatencyMs = lastLatencyMs,
            peakLatencyMs = peakLatencyMs,
            p95LatencyMs = p95,
            effectiveFps = effectiveFps,
            activeMlMaxSidePx = activeMlMaxSidePx
        )
    }

    fun reset() = synchronized(lock) {
        latencyRing.fill(0L)
        ringIdx = 0
        ringCount = 0
        capturedFrames = 0L
        processedFrames = 0L
        droppedStaleFrames = 0L
        blurInterruptions = 0L
        emaLatencyMs = 0f
        lastLatencyMs = 0L
        peakLatencyMs = 0L
        windowStartMs = 0L
        windowFrames = 0L
        effectiveFps = 0f
        hadActiveBlur = false
        lastBlurLostMs = -1L
    }

    companion object {
        private const val RING_SIZE = 64
        private const val FPS_WINDOW_MS = 1_000L
        private const val INTERRUPTION_WINDOW_MS = 1_500L
    }
}
