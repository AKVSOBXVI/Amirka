package com.example.shared

import java.util.concurrent.ConcurrentHashMap

enum class FaceLayerSlot {
    LAYER_A,
    LAYER_B
}

enum class FaceLayerPhase {
    EMPTY,
    PREPARING,
    READY,
    ACTIVE
}

data class BufferedBlurRegion(
    val trackId: Int,
    val bounds: NormRect,
    val angleDeg: Float = 0f,
    val velocityPerSecX: Float = 0f,
    val velocityPerSecY: Float = 0f,
    val isHorizontalBand: Boolean = false,
    val showTrackingIndicator: Boolean = false,
    val confidence: Float = 0.9f
)

data class FaceBlurLayerState<T>(
    val trackId: Int,
    val slot: FaceLayerSlot = FaceLayerSlot.LAYER_A,
    val phase: FaceLayerPhase = FaceLayerPhase.ACTIVE,
    val region: BufferedBlurRegion? = null,
    val payload: T? = null,
    val payloadNormBounds: NormRect? = null,
    val isHorizontalBand: Boolean = false,
    val showTrackingIndicator: Boolean = false,
    val updatedAtMs: Long = 0L
)

data class SwapResult<T>(
    val trackId: Int,
    val activeLayer: FaceBlurLayerState<T>,
    val evictedPayload: T?
)

data class PerFaceBufferHealthSnapshot(
    val activeCount: Int = 0,
    val pendingReadyCount: Int = 0
)

class PerFaceDoubleBufferManager<T> {
    private val layers = ConcurrentHashMap<Int, FaceBlurLayerState<T>>()
    private val pendingPayloads = ConcurrentHashMap<Int, Pair<T, NormRect?>>()

    fun updateRegion(region: BufferedBlurRegion, nowMs: Long) {
        if (region.trackId < 0) return
        val existing = layers[region.trackId]
        layers[region.trackId] = FaceBlurLayerState(
            trackId = region.trackId,
            slot = FaceLayerSlot.LAYER_A,
            phase = FaceLayerPhase.ACTIVE,
            region = region,
            payload = existing?.payload,
            payloadNormBounds = existing?.payloadNormBounds,
            isHorizontalBand = region.isHorizontalBand,
            showTrackingIndicator = region.showTrackingIndicator,
            updatedAtMs = nowMs
        )
    }

    fun stagePayload(trackId: Int, payload: T, normBounds: NormRect?) {
        if (trackId < 0) return
        pendingPayloads[trackId] = payload to normBounds
    }

    fun swapAllReady(nowMs: Long): List<SwapResult<T>> {
        if (pendingPayloads.isEmpty()) return emptyList()
        val swaps = ArrayList<SwapResult<T>>()
        val it = pendingPayloads.entries.iterator()
        while (it.hasNext()) {
            val (tid, pair) = it.next()
            it.remove()
            val prev = layers[tid]
            val updated = (prev ?: FaceBlurLayerState(trackId = tid)).copy(
                slot = FaceLayerSlot.LAYER_A,
                phase = FaceLayerPhase.ACTIVE,
                payload = pair.first,
                payloadNormBounds = pair.second,
                updatedAtMs = nowMs
            )
            layers[tid] = updated
            swaps.add(SwapResult(tid, updated, prev?.payload))
        }
        return swaps
    }

    fun proactiveStepAll(
        nowMs: Long,
        confidenceByTrackId: Map<Int, Float>,
        maxFrameDelayMs: Long = DEFAULT_PROACTIVE_DELAY_MS,
        frameBudgetRemainingMs: Long = 16L
    ): List<SwapResult<T>> = emptyList()

    fun failoverAllDegraded(nowMs: Long): List<SwapResult<T>> = emptyList()

    fun hasAnyPendingReady(): Boolean = pendingPayloads.isNotEmpty()

    fun activeLayersSnapshot(): List<FaceBlurLayerState<T>> = layers.values.toList()

    fun healthSnapshot(): PerFaceBufferHealthSnapshot = PerFaceBufferHealthSnapshot(
        activeCount = layers.size,
        pendingReadyCount = pendingPayloads.size
    )

    fun retainOnly(trackIds: Set<Int>): List<T> {
        val evicted = ArrayList<T>()
        val it = layers.entries.iterator()
        while (it.hasNext()) {
            val (tid, state) = it.next()
            if (tid !in trackIds) {
                it.remove()
                state.payload?.let { evicted.add(it) }
                pendingPayloads.remove(tid)?.first?.let { evicted.add(it) }
            }
        }
        return evicted
    }

    fun clearAll(): List<T> {
        val evicted = ArrayList<T>()
        layers.values.forEach { it.payload?.let { p -> evicted.add(p) } }
        pendingPayloads.values.forEach { evicted.add(it.first) }
        layers.clear()
        pendingPayloads.clear()
        return evicted
    }

    companion object {
        const val DEFAULT_PROACTIVE_DELAY_MS = 45L

        fun deduplicateRegions(regions: List<BufferedBlurRegion>): List<BufferedBlurRegion> {
            val byId = LinkedHashMap<Int, BufferedBlurRegion>(regions.size)
            for (r in regions) {
                if (r.trackId >= 0) byId[r.trackId] = r
            }
            return byId.values.toList()
        }
    }
}
