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
 * Dedicated independent Double Buffer pair (Layer A and Layer B) for ONE detected face.
 *
 * Lifecycle for this face ONLY (never touches any other face's pair):
 * 1. While [LAYER_A] is [FaceLayerPhase.ACTIVE] (visible), updates stage into [LAYER_B] in the background.
 * 2. When [LAYER_B] is [FaceLayerPhase.READY], [swapIfReady] atomically flips [activeSlot] A -> B.
 * 3. Immediately after the swap, [LAYER_A] is reset to [FaceLayerPhase.EMPTY] (and its old payload is
 *    returned in [PerFaceSwapResult.evictedPayload] for safe post-swap recycling), ready for the next cycle.
 */
class FaceBlurLayerPair<T>(val trackId: Int) {
    private val lock = Any()

    @Volatile
    private var activeSlot: FaceLayerSlot = FaceLayerSlot.LAYER_A
    @Volatile
    private var layerA: FaceBlurLayerState<T> = FaceBlurLayerState(trackId = trackId, slot = FaceLayerSlot.LAYER_A)
    @Volatile
    private var layerB: FaceBlurLayerState<T> = FaceBlurLayerState(trackId = trackId, slot = FaceLayerSlot.LAYER_B)

    private var nextGeneration: Long = 1L
    private var totalSwaps: Long = 0L
    private var lastSeenAtMs: Long = 0L
    private var missedUpdates: Int = 0

    fun currentActiveSlot(): FaceLayerSlot = activeSlot

    fun activeLayer(): FaceBlurLayerState<T> = synchronized(lock) {
        if (activeSlot == FaceLayerSlot.LAYER_A) layerA else layerB
    }

    fun standbyLayer(): FaceBlurLayerState<T> = synchronized(lock) {
        if (activeSlot == FaceLayerSlot.LAYER_A) layerB else layerA
    }

    fun layerSnapshot(slot: FaceLayerSlot): FaceBlurLayerState<T> = synchronized(lock) {
        if (slot == FaceLayerSlot.LAYER_A) layerA else layerB
    }

    fun swapCount(): Long = synchronized(lock) { totalSwaps }

    fun lastSeenMs(): Long = synchronized(lock) { lastSeenAtMs }

    fun missedUpdateCount(): Int = synchronized(lock) { missedUpdates }

    /**
     * Stages the next frame update into the STANDBY layer (B while A is active, or A while B is active)
     * without altering the currently displayed ACTIVE layer.
     *
     * Returns any stale payload previously held in the standby layer if it is not referenced by the active layer.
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
    ): T? = synchronized(lock) {
        val currentActive = if (activeSlot == FaceLayerSlot.LAYER_A) layerA else layerB
        val standbySlot = activeSlot.other()
        val prevStandby = if (standbySlot == FaceLayerSlot.LAYER_A) layerA else layerB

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
            generation = nextGeneration++,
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
        if (standbySlot == FaceLayerSlot.LAYER_A) {
            layerA = preparing
        } else {
            layerB = preparing
        }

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
     * Resets the previous active layer to [FaceLayerPhase.EMPTY] so it is ready to be prepared
     * on the next cycle, and returns its payload ONLY if not shared with the newly active layer.
     */
    fun swapIfReady(nowMs: Long = 0L): PerFaceSwapResult<T> = synchronized(lock) {
        val oldActiveSlot = activeSlot
        val oldActive = if (oldActiveSlot == FaceLayerSlot.LAYER_A) layerA else layerB
        val standbySlot = oldActiveSlot.other()
        val standby = if (standbySlot == FaceLayerSlot.LAYER_A) layerA else layerB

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
        val clearedOld = FaceBlurLayerState<T>(
            trackId = trackId,
            slot = oldActiveSlot,
            phase = FaceLayerPhase.EMPTY
        )

        if (standbySlot == FaceLayerSlot.LAYER_A) {
            layerA = newlyActive
            layerB = clearedOld
        } else {
            layerB = newlyActive
            layerA = clearedOld
        }
        activeSlot = standbySlot
        totalSwaps++
        missedUpdates = 0
        lastSeenAtMs = if (nowMs > 0L) nowMs else newlyActive.updatedAtMs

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
     * Convenience single-call stage into standby + atomic swap for this face ONLY.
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
    ): PerFaceSwapResult<T> = synchronized(lock) {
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
        if (res.evictedPayload != null || discardedStandby == null || discardedStandby === res.activeLayer.payload) {
            res
        } else {
            res.copy(evictedPayload = discardedStandby)
        }
    }

    /**
     * Keeps the active layer frozen at its exact coordinates when this face is stationary,
     * updating only the heartbeat timestamp without unnecessary swaps.
     */
    fun freezeStationary(nowMs: Long) = synchronized(lock) {
        lastSeenAtMs = nowMs
        missedUpdates = 0
    }

    /**
     * Keeps the last valid active layer visible when this face is temporarily occluded or missed.
     */
    fun holdActive(nowMs: Long) = synchronized(lock) {
        missedUpdates++
        if (lastSeenAtMs <= 0L) lastSeenAtMs = nowMs
    }

    /**
     * Clears both Layer A and Layer B for this face and returns distinct payloads for one-time recycling.
     */
    fun clearBoth(): List<T> = synchronized(lock) {
        val payloads = mutableListOf<T>()
        layerA.payload?.let { payloads.add(it) }
        layerB.payload?.let { bp ->
            if (payloads.none { it === bp }) payloads.add(bp)
        }
        layerA = FaceBlurLayerState(trackId = trackId, slot = FaceLayerSlot.LAYER_A)
        layerB = FaceBlurLayerState(trackId = trackId, slot = FaceLayerSlot.LAYER_B)
        activeSlot = FaceLayerSlot.LAYER_A
        missedUpdates = 0
        payloads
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
 * Per-face independent Double Buffer registry.
 *
 * Unlike a single global Front/Back screen buffer, EVERY detected face (`trackId`) receives its own
 * dedicated [FaceBlurLayerPair] containing two independent layers (`LAYER_A` and `LAYER_B`).
 * Example: 6 detected faces => 6 independent pairs => 12 independent blur layers.
 *
 * Swapping Layer A <-> Layer B on Face #1 NEVER affects or disturbs Faces #2..#6.
 */
class PerFaceDoubleBufferManager<T>(
    private val defaultHoldTtlMs: Long = 1800L
) {
    private val lock = Any()
    private val pairs = LinkedHashMap<Int, FaceBlurLayerPair<T>>()

    /** Number of independent face pairs currently allocated (e.g. 6 for 6 faces). */
    fun pairCount(): Int = synchronized(lock) { pairs.size }

    /** Total number of individual blur layers currently allocated (always `pairCount() * 2`, e.g. 12 for 6 faces). */
    fun totalAllocatedLayers(): Int = synchronized(lock) { pairs.size * 2 }

    fun trackedIds(): Set<Int> = synchronized(lock) { pairs.keys.toSet() }

    fun pairFor(trackId: Int): FaceBlurLayerPair<T>? = synchronized(lock) { pairs[trackId] }

    /**
     * Prepares standby layer for ONE face only without swapping or touching any other face.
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
        val pair = synchronized(lock) {
            pairs.getOrPut(trackId) { FaceBlurLayerPair(trackId) }
        }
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
        val pair = synchronized(lock) { pairs[trackId] } ?: return null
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
        val pair = synchronized(lock) {
            pairs.getOrPut(trackId) { FaceBlurLayerPair(trackId) }
        }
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
    fun activeLayersSnapshot(): List<FaceBlurLayerState<T>> = synchronized(lock) {
        val out = ArrayList<FaceBlurLayerState<T>>(pairs.size)
        for (pair in pairs.values) {
            val active = pair.activeLayer()
            if (active.isDisplayable) {
                out.add(active)
            }
        }
        out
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
    ): PerFaceSyncResult<T> = synchronized(lock) {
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
                pairs[tid] = created
                val res = created.prepareAndSwap(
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
        val iter = pairs.entries.iterator()
        while (iter.hasNext()) {
            val (tid, pair) = iter.next()
            if (tid in seenTrackIds) continue
            val elapsedSinceSeen = (nowMs - pair.lastSeenMs()).coerceAtLeast(0L)
            if (allowRemoveMissing || elapsedSinceSeen >= maxHoldMs) {
                candidateEvicted.addAll(pair.clearBoth())
                iter.remove()
                removedIds.add(tid)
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

        PerFaceSyncResult(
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
    fun removeTrack(trackId: Int): List<T> = synchronized(lock) {
        pairs.remove(trackId)?.clearBoth() ?: emptyList()
    }

    /**
     * Clears ALL face pairs (confirmed stop/pause/scene-cut/detach) and returns distinct payloads to recycle once.
     */
    fun clearAll(): List<T> = synchronized(lock) {
        val payloads = mutableListOf<T>()
        for (pair in pairs.values) {
            for (p in pair.clearBoth()) {
                if (payloads.none { it === p }) payloads.add(p)
            }
        }
        pairs.clear()
        payloads
    }

    companion object {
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

