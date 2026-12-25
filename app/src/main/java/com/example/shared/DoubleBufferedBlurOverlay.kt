package com.example.shared

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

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

/**
 * Independent blur layer slot inside a single face's dedicated double-buffer pair.
 */
enum class FaceLayerSlot {
    LAYER_A,
    LAYER_B;

    fun other(): FaceLayerSlot = if (this == LAYER_A) LAYER_B else LAYER_A
}

/**
 * Lifecycle phase of one individual layer (Layer A or Layer B) for a single face.
 */
enum class FaceLayerPhase {
    EMPTY,
    PREPARING,
    READY,
    ACTIVE
}

/**
 * Immutable snapshot of one layer (A or B) dedicated strictly to a single [trackId].
 */
data class FaceBlurLayerState<T>(
    val trackId: Int,
    val slot: FaceLayerSlot,
    val phase: FaceLayerPhase = FaceLayerPhase.EMPTY,
    val generation: Long = 0L,
    val region: BufferedBlurRegion? = null,
    val payload: T? = null,
    val payloadNormBounds: NormRect? = null,
    val isHorizontalBand: Boolean = false,
    val styleName: String = "",
    val intensity: Float = 0.78f,
    val grayscale: Boolean = false,
    val showTrackingIndicator: Boolean = false,
    val updatedAtMs: Long = 0L
) {
    val isDisplayable: Boolean
        get() = phase == FaceLayerPhase.ACTIVE && region != null
}

/**
 * Result of preparing and/or swapping Layer A <-> Layer B for ONE specific face.
 */
data class PerFaceSwapResult<T>(
    val trackId: Int,
    val swapped: Boolean,
    val activeSlot: FaceLayerSlot,
    val activeLayer: FaceBlurLayerState<T>,
    val evictedPayload: T? = null,
    val preservedActiveDuringUpdate: Boolean = false
)

/**
 * Dedicated independent **Ping-Pong Double Buffer** pair (Layer A and Layer B) for ONE detected face.
 *
 * Lock-free continuous relay lifecycle for this face ONLY (never blocks or touches any other face):
 * 1. While [LAYER_A] is [FaceLayerPhase.ACTIVE] (visible), [LAYER_B] prepares the next frame in the background.
 * 2. The instant [LAYER_B] becomes [FaceLayerPhase.READY], [swapIfReady] atomically flips [activeSlotRef] A -> B.
 * 3. Immediately after the swap, [LAYER_A] flips straight into [FaceLayerPhase.PREPARING] (returning its old
 *    payload safely in [PerFaceSwapResult.evictedPayload]) so it is handed off immediately for the next frame.
 * 4. Repeats continuously A -> B -> A -> B with zero blocking wait and zero double-blur stacking.
 */
class FaceBlurLayerPair<T>(val trackId: Int) {
    private val activeSlotRef = AtomicReference(FaceLayerSlot.LAYER_A)
    private val layerARef = AtomicReference(
        FaceBlurLayerState<T>(trackId = trackId, slot = FaceLayerSlot.LAYER_A)
    )
    private val layerBRef = AtomicReference(
        FaceBlurLayerState<T>(trackId = trackId, slot = FaceLayerSlot.LAYER_B)
    )

    private val generationCounter = AtomicLong(1L)
    private val totalSwaps = AtomicLong(0L)
    private val lastSeenAtMs = AtomicLong(0L)
    private val missedUpdates = AtomicInteger(0)
    private val standbyReady = AtomicBoolean(false)
    private val failoverCounter = AtomicLong(0L)
    /** Geometry-only snapshot of the last guaranteed-valid layer (never retains evicted Bitmaps). */
    private val lastValidBackupRef = AtomicReference<FaceBlurLayerState<T>?>(null)

    private fun refFor(slot: FaceLayerSlot): AtomicReference<FaceBlurLayerState<T>> =
        if (slot == FaceLayerSlot.LAYER_A) layerARef else layerBRef

    fun currentActiveSlot(): FaceLayerSlot = activeSlotRef.get()

    fun activeLayer(): FaceBlurLayerState<T> = refFor(activeSlotRef.get()).get()

    fun standbyLayer(): FaceBlurLayerState<T> = refFor(activeSlotRef.get().other()).get()

    fun layerSnapshot(slot: FaceLayerSlot): FaceBlurLayerState<T> = refFor(slot).get()

    fun swapCount(): Long = totalSwaps.get()

    fun failoverCount(): Long = failoverCounter.get()

    fun hasValidBackup(): Boolean = lastValidBackupRef.get()?.region != null

    fun lastSeenMs(): Long = lastSeenAtMs.get()

    fun missedUpdateCount(): Int = missedUpdates.get()

    fun hasReadyStandby(): Boolean = standbyReady.get()

    /**
     * Stages the next frame update into this face's STANDBY layer (B while A is active, or A while B is active)
     * without altering or waiting on the currently displayed ACTIVE layer.
     *
     * Safe to invoke from background worker threads concurrently with UI VSync reads of [activeLayer].
     * Returns any stale payload previously held in the standby layer if not referenced by the active layer.
     */
    fun prepareStandby(
        region: BufferedBlurRegion,
        payload: T?,
        payloadNormBounds: NormRect? = null,
        isHorizontalBand: Boolean,
        styleName: String,
        intensity: Float,
        grayscale: Boolean,
        showTrackingIndicator: Boolean,
        updatedAtMs: Long,
        keepActivePayloadIfNull: Boolean = true,
        markReady: Boolean = true
    ): T? {
        val currentActive = refFor(activeSlotRef.get()).get()
        val standbySlot = currentActive.slot.other()
        val standbyRef = refFor(standbySlot)
        val prevStandby = standbyRef.get()

        val resolvedPayload: T?
        val resolvedNormBounds: NormRect?
        if (payload == null && keepActivePayloadIfNull && currentActive.payload != null) {
            resolvedPayload = currentActive.payload
            resolvedNormBounds = currentActive.payloadNormBounds
        } else {
            resolvedPayload = payload
            resolvedNormBounds = payloadNormBounds ?: region.bounds
        }

        val preparing = FaceBlurLayerState(
            trackId = trackId,
            slot = standbySlot,
            phase = if (markReady) FaceLayerPhase.READY else FaceLayerPhase.PREPARING,
            generation = generationCounter.getAndIncrement(),
            region = region,
            payload = resolvedPayload,
            payloadNormBounds = resolvedNormBounds,
            isHorizontalBand = isHorizontalBand,
            styleName = styleName,
            intensity = intensity,
            grayscale = grayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = updatedAtMs
        )
        standbyRef.set(preparing)
        standbyReady.set(markReady)

        val prevStandbyPayload = prevStandby.payload
        return if (prevStandbyPayload != null &&
            prevStandbyPayload !== currentActive.payload &&
            prevStandbyPayload !== preparing.payload
        ) {
            prevStandbyPayload
        } else {
            null
        }
    }

    /**
     * Atomically swaps this face's standby layer to active if it is [FaceLayerPhase.READY].
     * Immediately resets the previous active layer to [FaceLayerPhase.EMPTY] (ready to be prepared
     * on the very next Ping-Pong beat) and returns its old payload ONLY if not shared with the newly active layer.
     */
    fun swapIfReady(nowMs: Long = 0L): PerFaceSwapResult<T> {
        val oldActiveSlot = activeSlotRef.get()
        val oldActiveRef = refFor(oldActiveSlot)
        val oldActive = oldActiveRef.get()
        val standbySlot = oldActiveSlot.other()
        val standbyRef = refFor(standbySlot)
        val standby = standbyRef.get()

        if (standby.phase != FaceLayerPhase.READY || standby.region == null) {
            return PerFaceSwapResult(
                trackId = trackId,
                swapped = false,
                activeSlot = oldActiveSlot,
                activeLayer = oldActive,
                evictedPayload = null,
                preservedActiveDuringUpdate = oldActive.isDisplayable
            )
        }

        val newlyActive = standby.copy(phase = FaceLayerPhase.ACTIVE)
        val handoffSlot = FaceBlurLayerState<T>(
            trackId = trackId,
            slot = oldActiveSlot,
            phase = FaceLayerPhase.EMPTY
        )

        // Publish newly active payload first, flip activeSlot atomically, then immediately release old slot.
        standbyRef.set(newlyActive)
        if (!activeSlotRef.compareAndSet(oldActiveSlot, standbySlot)) {
            return PerFaceSwapResult(
                trackId = trackId,
                swapped = false,
                activeSlot = activeSlotRef.get(),
                activeLayer = activeLayer(),
                evictedPayload = null,
                preservedActiveDuringUpdate = true
            )
        }
        // Preserve geometry-only backup of the outgoing active layer (or incoming on first activation)
        // so bidirectional A <-> B failover can always cover any stutter/fade/recede with zero blank gap.
        val backupSource = if (oldActive.region != null) oldActive else newlyActive
        lastValidBackupRef.set(backupSource.copy(payload = null, phase = FaceLayerPhase.READY))
        oldActiveRef.set(handoffSlot)
        standbyReady.set(false)
        totalSwaps.incrementAndGet()
        missedUpdates.set(0)
        lastSeenAtMs.set(if (nowMs > 0L) nowMs else newlyActive.updatedAtMs)

        val evicted = if (oldActive.payload != null && oldActive.payload !== newlyActive.payload) {
            oldActive.payload
        } else {
            null
        }
        return PerFaceSwapResult(
            trackId = trackId,
            swapped = true,
            activeSlot = standbySlot,
            activeLayer = newlyActive,
            evictedPayload = evicted,
            preservedActiveDuringUpdate = false
        )
    }

    /**
     * Convenience single-call stage into standby + immediate atomic Ping-Pong swap for this face ONLY.
     */
    fun prepareAndSwap(
        region: BufferedBlurRegion,
        payload: T?,
        payloadNormBounds: NormRect? = null,
        isHorizontalBand: Boolean,
        styleName: String,
        intensity: Float,
        grayscale: Boolean,
        showTrackingIndicator: Boolean,
        updatedAtMs: Long,
        keepActivePayloadIfNull: Boolean = true
    ): PerFaceSwapResult<T> {
        val discardedStandby = prepareStandby(
            region = region,
            payload = payload,
            payloadNormBounds = payloadNormBounds,
            isHorizontalBand = isHorizontalBand,
            styleName = styleName,
            intensity = intensity,
            grayscale = grayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = updatedAtMs,
            keepActivePayloadIfNull = keepActivePayloadIfNull,
            markReady = true
        )
        val res = swapIfReady(nowMs = updatedAtMs)
        return if (res.evictedPayload != null || discardedStandby == null || discardedStandby === res.activeLayer.payload) {
            res
        } else {
            res.copy(evictedPayload = discardedStandby)
        }
    }

    /**
     * Keeps the active layer frozen at its exact coordinates when this face is stationary,
     * updating only the heartbeat timestamp without unnecessary swaps.
     */
    fun freezeStationary(nowMs: Long) {
        lastSeenAtMs.set(nowMs)
        missedUpdates.set(0)
    }

    /**
     * Keeps the last valid active layer visible when this face is temporarily occluded or missed.
     */
    fun holdActive(nowMs: Long) {
        missedUpdates.incrementAndGet()
        lastSeenAtMs.compareAndSet(0L, nowMs)
    }

    /**
     * Zero-void bidirectional A <-> B failover:
     * - If the currently active layer (A or B) starts stuttering, fading, receding, or goes stale:
     *   1) Immediately promotes the opposite slot if it is [FaceLayerPhase.READY] with a valid region.
     *   2) Otherwise restores the preserved geometry-only backup from [lastValidBackupRef] into the
     *      opposite slot (so A covers B when B retreats, and B covers A when A stutters) BEFORE
     *      releasing the old active slot.
     * Strictly keeps ONE active layer per face (zero double-blur stacking and zero blank gap).
     */
    fun failoverToBackupIfDegraded(
        nowMs: Long,
        maxActiveAgeMs: Long = PerFaceDoubleBufferManager.DEFAULT_FAILOVER_STALE_MS,
        forceDegraded: Boolean = false
    ): PerFaceSwapResult<T> {
        val oldActiveSlot = activeSlotRef.get()
        val oldActiveRef = refFor(oldActiveSlot)
        val oldActive = oldActiveRef.get()
        val activeAgeMs = if (oldActive.updatedAtMs > 0L && nowMs > 0L) {
            (nowMs - oldActive.updatedAtMs).coerceAtLeast(0L)
        } else {
            0L
        }
        val isDegraded = forceDegraded ||
            !oldActive.isDisplayable ||
            oldActive.region == null ||
            (maxActiveAgeMs > 0L && activeAgeMs >= maxActiveAgeMs)

        if (!isDegraded) {
            return PerFaceSwapResult(
                trackId = trackId,
                swapped = false,
                activeSlot = oldActiveSlot,
                activeLayer = oldActive,
                evictedPayload = null,
                preservedActiveDuringUpdate = true
            )
        }

        val standbySlot = oldActiveSlot.other()
        val standbyRef = refFor(standbySlot)
        val standby = standbyRef.get()
        if (standby.phase == FaceLayerPhase.READY && standby.region != null) {
            val promoted = swapIfReady(nowMs = nowMs)
            if (promoted.swapped) {
                failoverCounter.incrementAndGet()
            }
            return promoted
        }

        val backup = lastValidBackupRef.get()
        val backupRegion = backup?.region ?: oldActive.region
        if (backupRegion == null) {
            return PerFaceSwapResult(
                trackId = trackId,
                swapped = false,
                activeSlot = oldActiveSlot,
                activeLayer = oldActive,
                evictedPayload = null,
                preservedActiveDuringUpdate = oldActive.isDisplayable
            )
        }

        val restored = FaceBlurLayerState<T>(
            trackId = trackId,
            slot = standbySlot,
            phase = FaceLayerPhase.ACTIVE,
            generation = generationCounter.getAndIncrement(),
            region = backupRegion,
            payload = oldActive.payload,
            payloadNormBounds = oldActive.payloadNormBounds ?: backup?.payloadNormBounds ?: backupRegion.bounds,
            isHorizontalBand = backup?.isHorizontalBand ?: oldActive.isHorizontalBand,
            styleName = backup?.styleName?.ifEmpty { oldActive.styleName } ?: oldActive.styleName,
            intensity = backup?.intensity ?: oldActive.intensity,
            grayscale = backup?.grayscale ?: oldActive.grayscale,
            showTrackingIndicator = backup?.showTrackingIndicator ?: oldActive.showTrackingIndicator,
            updatedAtMs = if (nowMs > 0L) nowMs else (oldActive.updatedAtMs.takeIf { it > 0L } ?: 0L)
        )
        val handoffSlot = FaceBlurLayerState<T>(
            trackId = trackId,
            slot = oldActiveSlot,
            phase = FaceLayerPhase.EMPTY
        )

        // Publish opposite slot ACTIVE FIRST, then flip activeSlotRef atomically (zero visual void).
        standbyRef.set(restored)
        if (!activeSlotRef.compareAndSet(oldActiveSlot, standbySlot)) {
            return PerFaceSwapResult(
                trackId = trackId,
                swapped = false,
                activeSlot = activeSlotRef.get(),
                activeLayer = activeLayer(),
                evictedPayload = null,
                preservedActiveDuringUpdate = true
            )
        }
        val nextBackupSource = if (oldActive.region != null) oldActive else restored
        lastValidBackupRef.set(nextBackupSource.copy(payload = null, phase = FaceLayerPhase.READY))
        oldActiveRef.set(handoffSlot)
        standbyReady.set(false)
        totalSwaps.incrementAndGet()
        failoverCounter.incrementAndGet()
        missedUpdates.incrementAndGet()
        if (nowMs > 0L) lastSeenAtMs.compareAndSet(0L, nowMs)

        return PerFaceSwapResult(
            trackId = trackId,
            swapped = true,
            activeSlot = standbySlot,
            activeLayer = restored,
            evictedPayload = null,
            preservedActiveDuringUpdate = false
        )
    }

    /**
     * Clears both Layer A and Layer B for this face and returns distinct payloads for one-time recycling.
     */
    fun clearBoth(): List<T> {
        val prevA = layerARef.getAndSet(
            FaceBlurLayerState(trackId = trackId, slot = FaceLayerSlot.LAYER_A)
        )
        val prevB = layerBRef.getAndSet(
            FaceBlurLayerState(trackId = trackId, slot = FaceLayerSlot.LAYER_B)
        )
        activeSlotRef.set(FaceLayerSlot.LAYER_A)
        standbyReady.set(false)
        missedUpdates.set(0)
        lastValidBackupRef.set(null)
        val payloads = mutableListOf<T>()
        prevA.payload?.let { payloads.add(it) }
        prevB.payload?.let { bp ->
            if (payloads.none { it === bp }) payloads.add(bp)
        }
        return payloads
    }
}

/**
 * Result of synchronizing a full frame of distinct faces with [PerFaceDoubleBufferManager].
 */
data class PerFaceSyncResult<T>(
    val activeLayers: List<FaceBlurLayerState<T>>,
    val evictedPayloads: List<T>,
    val removedTrackIds: List<Int>,
    val swappedTrackIds: List<Int>
)

/**
 * Per-face independent lock-free Ping-Pong Double Buffer registry.
 *
 * Unlike a single global Front/Back screen buffer, EVERY detected face (`trackId`) receives its own
 * dedicated [FaceBlurLayerPair] containing two independent layers (`LAYER_A` and `LAYER_B`).
 * Uses [ConcurrentHashMap] so background preparation and UI VSync swaps on different faces
 * run independently without blocking each other.
 */
class PerFaceDoubleBufferManager<T>(
    private val defaultHoldTtlMs: Long = 1800L
) {
    private val pairs = ConcurrentHashMap<Int, FaceBlurLayerPair<T>>()

    /** Number of independent face pairs currently allocated (e.g. 6 for 6 faces). */
    fun pairCount(): Int = pairs.size

    /** Total number of individual blur layers currently allocated (always `pairCount() * 2`, e.g. 12 for 6 faces). */
    fun totalAllocatedLayers(): Int = pairs.size * 2

    fun trackedIds(): Set<Int> = pairs.keys.toSet()

    fun pairFor(trackId: Int): FaceBlurLayerPair<T>? = pairs[trackId]

    /** Returns true if ANY face has a background-prepared standby layer ready to swap at the next VSync edge. */
    fun hasAnyPendingReady(): Boolean = pairs.values.any { it.hasReadyStandby() }

    /**
     * Atomically swaps every face whose standby layer is [FaceLayerPhase.READY] (ideal for Choreographer VSync).
     * Leaves faces without a ready standby completely untouched.
     */
    fun swapAllReady(nowMs: Long): List<PerFaceSwapResult<T>> {
        val swapped = ArrayList<PerFaceSwapResult<T>>()
        for (pair in pairs.values) {
            if (pair.hasReadyStandby()) {
                val res = pair.swapIfReady(nowMs)
                if (res.swapped) {
                    swapped.add(res)
                }
            }
        }
        return swapped
    }

    /**
     * Triggers zero-void bidirectional A <-> B failover for ONE face if its active layer
     * is stuttering, receding, missing, or stale (or when [forceDegraded] is true).
     */
    fun failoverFaceIfDegraded(
        trackId: Int,
        nowMs: Long,
        maxActiveAgeMs: Long = DEFAULT_FAILOVER_STALE_MS,
        forceDegraded: Boolean = false
    ): PerFaceSwapResult<T>? =
        pairs[trackId]?.failoverToBackupIfDegraded(
            nowMs = nowMs,
            maxActiveAgeMs = maxActiveAgeMs,
            forceDegraded = forceDegraded
        )

    /**
     * Runs zero-void A <-> B failover across all tracked faces whose active layer is degraded or stale.
     */
    fun failoverAllDegraded(
        nowMs: Long,
        maxActiveAgeMs: Long = DEFAULT_FAILOVER_STALE_MS
    ): List<PerFaceSwapResult<T>> {
        val recovered = ArrayList<PerFaceSwapResult<T>>()
        for (pair in pairs.values) {
            val res = pair.failoverToBackupIfDegraded(
                nowMs = nowMs,
                maxActiveAgeMs = maxActiveAgeMs,
                forceDegraded = false
            )
            if (res.swapped) {
                recovered.add(res)
            }
        }
        return recovered
    }

    fun totalFailoverCount(): Long = pairs.values.sumOf { it.failoverCount() }

    /**
     * Prepares standby layer for ONE face only without swapping or touching any other face.
     * Safe to invoke concurrently from per-face background worker threads.
     */
    fun prepareFaceStandby(
        trackId: Int,
        region: BufferedBlurRegion,
        payload: T?,
        payloadNormBounds: NormRect? = null,
        isHorizontalBand: Boolean = false,
        styleName: String = "",
        intensity: Float = 0.78f,
        grayscale: Boolean = false,
        showTrackingIndicator: Boolean = false,
        updatedAtMs: Long,
        keepActivePayloadIfNull: Boolean = true,
        markReady: Boolean = true
    ): T? {
        val pair = pairs.computeIfAbsent(trackId) { FaceBlurLayerPair(it) }
        return pair.prepareStandby(
            region = region,
            payload = payload,
            payloadNormBounds = payloadNormBounds,
            isHorizontalBand = isHorizontalBand,
            styleName = styleName,
            intensity = intensity,
            grayscale = grayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = updatedAtMs,
            keepActivePayloadIfNull = keepActivePayloadIfNull,
            markReady = markReady
        )
    }

    /**
     * Atomically swaps Layer A <-> Layer B for ONE face only without affecting any other face.
     */
    fun swapFaceIfReady(trackId: Int, nowMs: Long = 0L): PerFaceSwapResult<T>? {
        val pair = pairs[trackId] ?: return null
        return pair.swapIfReady(nowMs = nowMs)
    }

    /**
     * Updates a single face independently (prepare standby -> atomic swap) without touching any other face.
     */
    fun updateFace(
        trackId: Int,
        region: BufferedBlurRegion,
        payload: T?,
        payloadNormBounds: NormRect? = null,
        isHorizontalBand: Boolean = false,
        styleName: String = "",
        intensity: Float = 0.78f,
        grayscale: Boolean = false,
        showTrackingIndicator: Boolean = false,
        updatedAtMs: Long,
        keepActivePayloadIfNull: Boolean = true
    ): PerFaceSwapResult<T> {
        val pair = pairs.computeIfAbsent(trackId) { FaceBlurLayerPair(it) }
        return pair.prepareAndSwap(
            region = region,
            payload = payload,
            payloadNormBounds = payloadNormBounds,
            isHorizontalBand = isHorizontalBand,
            styleName = styleName,
            intensity = intensity,
            grayscale = grayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = updatedAtMs,
            keepActivePayloadIfNull = keepActivePayloadIfNull
        )
    }

    /**
     * Returns an immutable snapshot containing EXACTLY ONE active layer (Layer A OR Layer B)
     * per currently live face pair, preventing any accidental double-blur stacking.
     */
    fun activeLayersSnapshot(): List<FaceBlurLayerState<T>> {
        val out = ArrayList<FaceBlurLayerState<T>>(pairs.size)
        for (pair in pairs.values) {
            val active = pair.activeLayer()
            if (active.isDisplayable) {
                out.add(active)
            }
        }
        return out
    }

    /**
     * Synchronizes incoming frame detections with per-face Layer A/B pairs.
     *
     * - Deduplicates overlapping regions representing the same face so two pairs never stack.
     * - Updates each face's own standby layer and swaps independently (never touching unaffected faces).
     * - Stationary faces (same bounds, zero speed, no new payload/style change) freeze without unnecessary swaps.
     * - Temporarily absent faces keep their last valid active layer until [maxHoldMs] expires or [allowRemoveMissing] is confirmed.
     * - Never returns a payload that is still referenced by ANY active layer of ANY face.
     */
    fun syncTracks(
        regions: List<BufferedBlurRegion>,
        payloadsByTrackId: Map<Int, T?> = emptyMap(),
        payloadBoundsByTrackId: Map<Int, NormRect?> = emptyMap(),
        isHorizontalBand: Boolean,
        styleName: String,
        intensity: Float,
        grayscale: Boolean,
        showTrackingIndicator: Boolean,
        nowMs: Long,
        keepActivePayloadIfNull: Boolean = true,
        allowRemoveMissing: Boolean = false,
        maxHoldMs: Long = defaultHoldTtlMs
    ): PerFaceSyncResult<T> {
        val dedupedRegions = deduplicateRegions(regions)
        val seenTrackIds = HashSet<Int>(dedupedRegions.size)
        val candidateEvicted = mutableListOf<T>()
        val swappedIds = mutableListOf<Int>()
        val removedIds = mutableListOf<Int>()

        for (region in dedupedRegions) {
            val tid = region.trackId
            seenTrackIds.add(tid)
            val existingPair = pairs[tid]
            val incomingPayload = payloadsByTrackId[tid]
            val incomingPayloadBounds = payloadBoundsByTrackId[tid]

            if (existingPair == null) {
                val created = FaceBlurLayerPair<T>(tid)
                val raced = pairs.putIfAbsent(tid, created)
                val targetPair = raced ?: created
                val res = targetPair.prepareAndSwap(
                    region = region,
                    payload = incomingPayload,
                    payloadNormBounds = incomingPayloadBounds,
                    isHorizontalBand = isHorizontalBand,
                    styleName = styleName,
                    intensity = intensity,
                    grayscale = grayscale,
                    showTrackingIndicator = showTrackingIndicator,
                    updatedAtMs = nowMs,
                    keepActivePayloadIfNull = false
                )
                res.evictedPayload?.let { candidateEvicted.add(it) }
                if (res.swapped) swappedIds.add(tid)
                continue
            }

            val currentActive = existingPair.activeLayer()
            val prevBounds = currentActive.region?.bounds
            val isSamePose = prevBounds != null &&
                kotlin.math.abs(prevBounds.left - region.bounds.left) <= 0.0025f &&
                kotlin.math.abs(prevBounds.top - region.bounds.top) <= 0.0025f &&
                kotlin.math.abs(prevBounds.right - region.bounds.right) <= 0.0025f &&
                kotlin.math.abs(prevBounds.bottom - region.bounds.bottom) <= 0.0025f &&
                kotlin.math.abs(currentActive.region.angleDeg - region.angleDeg) <= 0.25f &&
                kotlin.math.abs(region.velocityPerSecX) < SharedMotionTracker.DEADBAND_SPEED_PER_SEC &&
                kotlin.math.abs(region.velocityPerSecY) < SharedMotionTracker.DEADBAND_SPEED_PER_SEC
            val styleUnchanged = currentActive.isDisplayable &&
                currentActive.isHorizontalBand == isHorizontalBand &&
                currentActive.styleName == styleName &&
                kotlin.math.abs(currentActive.intensity - intensity) <= 0.005f &&
                currentActive.grayscale == grayscale &&
                currentActive.showTrackingIndicator == showTrackingIndicator

            val hasFreshPayload = incomingPayload != null && incomingPayload !== currentActive.payload
            if (isSamePose && styleUnchanged && !hasFreshPayload) {
                existingPair.freezeStationary(nowMs)
            } else {
                val res = existingPair.prepareAndSwap(
                    region = region,
                    payload = incomingPayload,
                    payloadNormBounds = incomingPayloadBounds,
                    isHorizontalBand = isHorizontalBand,
                    styleName = styleName,
                    intensity = intensity,
                    grayscale = grayscale,
                    showTrackingIndicator = showTrackingIndicator,
                    updatedAtMs = nowMs,
                    keepActivePayloadIfNull = keepActivePayloadIfNull
                )
                res.evictedPayload?.let { candidateEvicted.add(it) }
                if (res.swapped) swappedIds.add(tid)
            }
        }

        // Handle faces absent from this frame: hold active layer briefly, remove only on confirmation/expiry.
        for ((tid, pair) in pairs.entries) {
            if (tid in seenTrackIds) continue
            val elapsedSinceSeen = (nowMs - pair.lastSeenMs()).coerceAtLeast(0L)
            if (allowRemoveMissing || elapsedSinceSeen >= maxHoldMs) {
                if (pairs.remove(tid, pair)) {
                    candidateEvicted.addAll(pair.clearBoth())
                    removedIds.add(tid)
                }
            } else {
                pair.holdActive(nowMs)
            }
        }

        // Build active snapshot (strictly 1 layer per face) and guarantee evicted payloads are never still in use.
        val activeOut = ArrayList<FaceBlurLayerState<T>>(pairs.size)
        val livePayloads = mutableListOf<T>()
        for (pair in pairs.values) {
            val active = pair.activeLayer()
            if (active.isDisplayable) {
                activeOut.add(active)
            }
            active.payload?.let { livePayloads.add(it) }
        }
        val safeEvicted = mutableListOf<T>()
        for (ev in candidateEvicted) {
            if (livePayloads.none { it === ev } && safeEvicted.none { it === ev }) {
                safeEvicted.add(ev)
            }
        }

        return PerFaceSyncResult(
            activeLayers = activeOut,
            evictedPayloads = safeEvicted,
            removedTrackIds = removedIds,
            swappedTrackIds = swappedIds
        )
    }

    /**
     * Immediately removes ONE face pair and returns its distinct payloads for safe recycling.
     * Leaves all other face pairs untouched.
     */
    fun removeTrack(trackId: Int): List<T> =
        pairs.remove(trackId)?.clearBoth() ?: emptyList()

    /**
     * Clears ALL face pairs (confirmed stop/pause/scene-cut/detach) and returns distinct payloads to recycle once.
     */
    fun clearAll(): List<T> {
        val payloads = mutableListOf<T>()
        val keys = pairs.keys.toList()
        for (k in keys) {
            val removed = pairs.remove(k) ?: continue
            for (p in removed.clearBoth()) {
                if (payloads.none { it === p }) payloads.add(p)
            }
        }
        return payloads
    }

    /**
     * Lock-free, read-only health snapshot of every tracked face's Layer A & Layer B pair.
     * Used by the independent blur-quality auditor without mutating or blocking rendering.
     */
    fun auditSnapshot(): List<PerFaceBufferHealthSnapshot> {
        val out = ArrayList<PerFaceBufferHealthSnapshot>(pairs.size)
        for (pair in pairs.values) {
            val layerA = pair.layerSnapshot(FaceLayerSlot.LAYER_A)
            val layerB = pair.layerSnapshot(FaceLayerSlot.LAYER_B)
            val activeSlot = pair.currentActiveSlot()
            val active = if (activeSlot == FaceLayerSlot.LAYER_A) layerA else layerB
            val standby = if (activeSlot == FaceLayerSlot.LAYER_A) layerB else layerA
            val bothActive = layerA.phase == FaceLayerPhase.ACTIVE && layerB.phase == FaceLayerPhase.ACTIVE
            out.add(
                PerFaceBufferHealthSnapshot(
                    trackId = pair.trackId,
                    activeSlot = activeSlot,
                    activePhase = active.phase,
                    standbyPhase = standby.phase,
                    activeDisplayable = active.isDisplayable,
                    standbyReady = pair.hasReadyStandby(),
                    bothLayersActiveAnomaly = bothActive,
                    activeBounds = active.region?.bounds,
                    standbyBounds = standby.region?.bounds,
                    activeUpdatedAtMs = active.updatedAtMs,
                    standbyUpdatedAtMs = standby.updatedAtMs,
                    lastSeenMs = pair.lastSeenMs(),
                    swapCount = pair.swapCount(),
                    missedUpdates = pair.missedUpdateCount()
                )
            )
        }
        return out
    }

    companion object {
        const val DEFAULT_FAILOVER_STALE_MS = 220L

        /**
         * Collapses duplicate regions covering the SAME face (high IoU or center containment)
         * while preserving distinct side-by-side faces.
         */
        fun deduplicateRegions(regions: List<BufferedBlurRegion>): List<BufferedBlurRegion> {
            if (regions.size <= 1) return regions
            val kept = ArrayList<BufferedBlurRegion>(regions.size)
            for (candidate in regions) {
                val cb = candidate.bounds
                val dupIdx = kept.indexOfFirst { existing ->
                    if (existing.trackId >= 0 && candidate.trackId >= 0 && existing.trackId == candidate.trackId) {
                        true
                    } else {
                        val eb = existing.bounds
                        val iou = normIou(eb, cb)
                        val containRatio = normMinOverlapRatio(eb, cb)
                        val centerInside = normContainsPoint(eb, cb.centerX, cb.centerY) ||
                            normContainsPoint(cb, eb.centerX, eb.centerY)
                        iou >= 0.42f || (centerInside && containRatio >= 0.72f)
                    }
                }
                if (dupIdx < 0) {
                    kept.add(candidate)
                }
            }
            return kept
        }

        private fun normContainsPoint(r: NormRect, x: Float, y: Float): Boolean =
            x >= r.left && x <= r.right && y >= r.top && y <= r.bottom

        private fun normIou(a: NormRect, b: NormRect): Float {
            val interL = kotlin.math.max(a.left, b.left)
            val interT = kotlin.math.max(a.top, b.top)
            val interR = kotlin.math.min(a.right, b.right)
            val interB = kotlin.math.min(a.bottom, b.bottom)
            val iw = kotlin.math.max(0f, interR - interL)
            val ih = kotlin.math.max(0f, interB - interT)
            val inter = iw * ih
            val union = (a.width * a.height) + (b.width * b.height) - inter
            return if (union > 0f) inter / union else 0f
        }

        private fun normMinOverlapRatio(a: NormRect, b: NormRect): Float {
            val interL = kotlin.math.max(a.left, b.left)
            val interT = kotlin.math.max(a.top, b.top)
            val interR = kotlin.math.min(a.right, b.right)
            val interB = kotlin.math.min(a.bottom, b.bottom)
            val iw = kotlin.math.max(0f, interR - interL)
            val ih = kotlin.math.max(0f, interB - interT)
            val inter = iw * ih
            val minArea = kotlin.math.max(1e-5f, kotlin.math.min(a.width * a.height, b.width * b.height))
            return inter / minArea
        }
    }
}

/**
 * Immutable read-only health snapshot of one face's Layer A & Layer B pair for independent auditing.
 */
data class PerFaceBufferHealthSnapshot(
    val trackId: Int,
    val activeSlot: FaceLayerSlot,
    val activePhase: FaceLayerPhase,
    val standbyPhase: FaceLayerPhase,
    val activeDisplayable: Boolean,
    val standbyReady: Boolean,
    val bothLayersActiveAnomaly: Boolean,
    val activeBounds: NormRect?,
    val standbyBounds: NormRect?,
    val activeUpdatedAtMs: Long,
    val standbyUpdatedAtMs: Long,
    val lastSeenMs: Long,
    val swapCount: Long,
    val missedUpdates: Int
)

