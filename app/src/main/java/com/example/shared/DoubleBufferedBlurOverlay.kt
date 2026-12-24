package com.example.shared

/**
 * Single tracked blur region stored inside one layer of the Double Buffer.
 * Always tied to a persistent [trackId] and normalized screen coordinates [0..1].
 */
data class BufferedBlurRegion(
    val trackId: Int,
    val bounds: NormRect,
    val angleDeg: Float = 0f,
    val velocityX: Float = 0f,
    val velocityY: Float = 0f,
    val velocityPerSecX: Float = 0f,
    val velocityPerSecY: Float = 0f,
    val accelPerSecX: Float = 0f,
    val accelPerSecY: Float = 0f
)

/**
 * Immutable snapshot of one blur overlay buffer layer (Front or Back).
 */
data class BlurLayerSnapshot<T>(
    val generation: Long = 0L,
    val regions: List<BufferedBlurRegion> = emptyList(),
    val payload: T? = null,
    val isHorizontalBand: Boolean = false,
    val styleName: String = "",
    val intensity: Float = 0.78f,
    val grayscale: Boolean = false,
    val showTrackingIndicator: Boolean = false,
    val updatedAtMs: Long = 0L,
    val isReady: Boolean = false
) {
    val hasActiveBlur: Boolean
        get() = isReady && regions.isNotEmpty()
}

/**
 * Result of staging and attempting an atomic front/back buffer swap.
 */
data class DoubleBufferSwapResult<T>(
    val swapped: Boolean,
    val activeFront: BlurLayerSnapshot<T>,
    val evictedPayload: T? = null,
    val preservedFrontDuringUpdate: Boolean = false
)

/**
 * Thread-safe Double Buffering coordinator for blur overlay rendering:
 * - **Front Buffer** continuously serves the last guaranteed-valid blurred layer & tracked boxes
 *   to every display VSync frame so no raw unblurred frame ever flashes during updates.
 * - **Back Buffer** independently stages the next frame's regions and rendered blur payload.
 * - Only once the Back Buffer is complete & valid does it atomically swap roles with Front.
 * - The replaced buffer's payload is returned ONLY after swap completion (`evictedPayload`) so
 *   callers never recycle an in-use Bitmap while the display thread is drawing it.
 * - Old region boxes from the previous frame are replaced cleanly on swap (no ghost accumulation).
 */
class DoubleBufferedBlurOverlay<T> {
    private val lock = Any()

    @Volatile
    private var frontBuffer: BlurLayerSnapshot<T> = BlurLayerSnapshot()
    private var backBuffer: BlurLayerSnapshot<T> = BlurLayerSnapshot()
    private var nextGeneration: Long = 1L
    private var totalSwaps: Long = 0L
    private var preservedHoldEvents: Long = 0L

    /** Returns the currently displayed Front Buffer snapshot without blocking or mutating it. */
    fun currentFront(): BlurLayerSnapshot<T> = frontBuffer

    /** Returns total number of completed atomic Front <-> Back swaps. */
    fun swapCount(): Long = synchronized(lock) { totalSwaps }

    /** Returns how many times Front stayed visible while Back was incomplete or unconfirmed empty. */
    fun preservedCount(): Long = synchronized(lock) { preservedHoldEvents }

    /**
     * Stages a new update in the Back Buffer WITHOUT altering the Front Buffer.
     * Call [commitSwap] when the Back Buffer is ready to become active atomically.
     */
    fun stageBackBuffer(
        regions: List<BufferedBlurRegion>,
        payload: T?,
        isHorizontalBand: Boolean,
        styleName: String,
        intensity: Float,
        grayscale: Boolean,
        showTrackingIndicator: Boolean,
        updatedAtMs: Long,
        keepFrontPayloadIfNull: Boolean = false,
        ready: Boolean = true
    ): T? = synchronized(lock) {
        val prevBackPayload = backBuffer.payload
        val resolvedPayload = if (payload == null && keepFrontPayloadIfNull && regions.isNotEmpty()) {
            frontBuffer.payload
        } else {
            payload
        }
        backBuffer = BlurLayerSnapshot(
            generation = nextGeneration++,
            regions = regions,
            payload = resolvedPayload,
            isHorizontalBand = isHorizontalBand,
            styleName = styleName,
            intensity = intensity,
            grayscale = grayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = updatedAtMs,
            isReady = ready
        )
        // Return any stale back-buffer payload that is NOT referenced by Front or the new Back.
        if (prevBackPayload != null &&
            prevBackPayload !== frontBuffer.payload &&
            prevBackPayload !== backBuffer.payload
        ) {
            prevBackPayload
        } else {
            null
        }
    }

    /**
     * Atomically swaps Back into Front when Back is ready and either:
     * - Back contains valid blur regions, OR
     * - [allowClear] is true (confirmed disappearance / scene cut / explicit pause or stop).
     *
     * When an unconfirmed empty Back arrives while Front still protects active targets,
     * Front remains untouched so zero unblurred frames leak.
     */
    fun commitSwap(allowClear: Boolean = false): DoubleBufferSwapResult<T> = synchronized(lock) {
        val staged = backBuffer
        val front = frontBuffer
        val canSwap = staged.isReady && (staged.regions.isNotEmpty() || allowClear)
        if (!canSwap) {
            preservedHoldEvents++
            return DoubleBufferSwapResult(
                swapped = false,
                activeFront = front,
                evictedPayload = null,
                preservedFrontDuringUpdate = front.hasActiveBlur
            )
        }

        // Atomic role exchange: Front <-> Back.
        frontBuffer = staged
        backBuffer = BlurLayerSnapshot(
            generation = front.generation,
            regions = emptyList(),
            payload = null,
            isReady = false
        )
        totalSwaps++

        val evicted = if (front.payload != null && front.payload !== staged.payload) {
            front.payload
        } else {
            null
        }
        return DoubleBufferSwapResult(
            swapped = true,
            activeFront = staged,
            evictedPayload = evicted,
            preservedFrontDuringUpdate = false
        )
    }

    /**
     * Convenience single-call stage + atomic swap.
     * Guarantees [evictedPayload] is never the payload referenced by the active Front Buffer.
     */
    fun stageAndSwap(
        regions: List<BufferedBlurRegion>,
        payload: T?,
        isHorizontalBand: Boolean,
        styleName: String,
        intensity: Float,
        grayscale: Boolean,
        showTrackingIndicator: Boolean,
        updatedAtMs: Long,
        keepFrontPayloadIfNull: Boolean = false,
        allowClear: Boolean = false
    ): DoubleBufferSwapResult<T> = synchronized(lock) {
        val discardedStaged = stageBackBuffer(
            regions = regions,
            payload = payload,
            isHorizontalBand = isHorizontalBand,
            styleName = styleName,
            intensity = intensity,
            grayscale = grayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = updatedAtMs,
            keepFrontPayloadIfNull = keepFrontPayloadIfNull,
            ready = true
        )
        val res = commitSwap(allowClear = allowClear)
        // Prefer returning the evicted front payload; if null, surface any discarded staged payload.
        if (res.evictedPayload != null || discardedStaged == null || discardedStaged === frontBuffer.payload) {
            res
        } else {
            res.copy(evictedPayload = discardedStaged)
        }
    }

    /**
     * Explicitly clears both buffers (confirmed stop, pause, scene cut, or departure).
     * Returns distinct payloads so the caller can safely recycle each exactly once.
     */
    fun clearBoth(): List<T> = synchronized(lock) {
        val payloads = mutableListOf<T>()
        frontBuffer.payload?.let { payloads.add(it) }
        backBuffer.payload?.let { bp ->
            if (payloads.none { it === bp }) payloads.add(bp)
        }
        frontBuffer = BlurLayerSnapshot()
        backBuffer = BlurLayerSnapshot()
        payloads
    }
}
