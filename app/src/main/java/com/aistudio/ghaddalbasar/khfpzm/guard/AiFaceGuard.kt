package com.aistudio.ghaddalbasar.khfpzm.guard

import android.graphics.Bitmap
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpot
import com.aistudio.ghaddalbasar.khfpzm.audit.IndependentFaceSpotter
import com.aistudio.ghaddalbasar.khfpzm.audit.MlKitIndependentFaceSpotter
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.shared.FaceLayerPhase
import com.example.shared.NormRect
import com.example.shared.PerFaceBufferHealthSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Per-face selection status maintained strictly by [AiFaceGuard].
 */
enum class FaceGuardSelectionState {
    /** Face matches the user's current selection settings (or supreme safety override) and MUST stay blurred. */
    SELECTED,
    /** Face does NOT match the user's selection settings and MUST NOT receive blur. */
    NON_SELECTED,
    /** Previously [SELECTED] face temporarily missed by detector; keep its last active blur layer alive. */
    HOLD_TEMPORARY
}

/**
 * Classification input describing one detected face alongside the primary pipeline's decision.
 */
data class FaceGuardObservation(
    val rawTrackId: Int,
    val normBounds: NormRect,
    val gender: DetectedGender = DetectedGender.UNKNOWN,
    val isSelectedByPipeline: Boolean,
    val isOverrideLingerieBody: Boolean = false
)

/**
 * Persistent tracked state owned independently by [AiFaceGuard] for ONE face ID.
 */
data class GuardedFaceRecord(
    val guardTrackId: Int,
    val rawTrackId: Int,
    val normBounds: NormRect,
    val selectionState: FaceGuardSelectionState,
    val gender: DetectedGender,
    val isOverrideLingerieBody: Boolean,
    val velocityX: Float = 0f,
    val velocityY: Float = 0f,
    val lastSeenMs: Long,
    val lockedSinceMs: Long,
    val isStaticFrozen: Boolean = false,
    val missedCycles: Int = 0
)

/**
 * Specific defects detected by [AiFaceGuard] during a continuous monitoring cycle.
 */
enum class AiFaceGuardDefect {
    UNBLURRED_SELECTED_FACE,
    BLUR_INTERRUPTED_ON_SELECTED,
    DETECTOR_MISS_HOLD_REQUIRED,
    MASK_POSITION_DRIFT,
    MASK_SCALE_MISMATCH,
    CROSS_FACE_TRACK_JUMP,
    NON_SELECTED_FACE_BLURRED,
    LAYER_AB_SWAP_STALLED,
    DUAL_ACTIVE_LAYERS,
    STATIC_MASK_JITTER
}

/**
 * Prioritized self-healing corrective commands issued immediately to the blur overlay pipeline.
 * Continuity for [FaceGuardSelectionState.SELECTED] faces always outranks cleanup.
 */
enum class AiFaceGuardAction(val priority: Int) {
    /** Keep the currently visible active layer alive; never expose a selected face. */
    HOLD_ACTIVE_LAYER(priority = 100),
    /** Place an emergency protective blur mask onto an uncovered selected face immediately. */
    REBLUR_SELECTED_FACE(priority = 98),
    /** Snap/smooth a drifted mask back onto the moving selected face. */
    UPDATE_MASK_POSITION(priority = 92),
    /** Resize a selected face's mask so it grows/shrinks accurately with distance changes. */
    RESIZE_MASK_TO_FACE(priority = 90),
    /** Re-anchor a mask whose track ID jumped abruptly toward another face. */
    REASSIGN_TRACK_MASK(priority = 88),
    /** Remove a stray mask that is blurring a NON_SELECTED face (never touches selected faces). */
    REMOVE_NON_SELECTED_MASK(priority = 85),
    /** Atomically complete a stalled Layer A <-> B swap ONLY when standby is verified READY. */
    FORCE_SAFE_AB_SWAP(priority = 82),
    /** Trigger a primary detector re-acquisition sweep after missed detections. */
    TRIGGER_REACQUISITION(priority = 72),
    /** Freeze exact mask bounds to stop jitter on a stationary face. */
    FREEZE_STATIC_MASK(priority = 55)
}

/**
 * Immutable read-only frame snapshot fed to [AiFaceGuard].
 * No frame pixels or face crops are ever persisted to disk or sent off-device.
 */
data class AiFaceGuardSnapshot(
    val timestampMs: Long,
    val frameBitmap: Bitmap?,
    val ownsBitmap: Boolean,
    val personFilter: PersonFilter,
    val blurUnknownFallback: Boolean,
    val observations: List<FaceGuardObservation>,
    val activeMasksByTrackId: Map<Int, NormRect>,
    val bufferHealth: List<PerFaceBufferHealthSnapshot>,
    val isStaticScene: Boolean
)

/**
 * Single audited issue report emitted by [AiFaceGuard].
 */
data class AiFaceGuardIssue(
    val issueKey: String,
    val defect: AiFaceGuardDefect,
    val guardTrackId: Int?,
    val expectedBounds: NormRect?,
    val actualBounds: NormRect?,
    val coverageRatio: Float,
    val centerDrift: Float,
    val scaleRatio: Float,
    val detail: String
)

/**
 * Prioritized corrective command returned by [AiFaceGuard].
 */
data class AiFaceGuardCommand(
    val issueKey: String,
    val defect: AiFaceGuardDefect,
    val action: AiFaceGuardAction,
    val trackId: Int?,
    val targetBounds: NormRect?,
    val preserveCurrentActiveLayer: Boolean,
    val requireStandbyReadyBeforeSwap: Boolean,
    val issuedAtMs: Long,
    val reason: String
)

/**
 * Complete result of one [AiFaceGuard] monitoring and auditing cycle.
 */
data class AiFaceGuardCycleResult(
    val auditedAtMs: Long,
    val independentFacesSpotted: Int,
    val guardedFaces: List<GuardedFaceRecord>,
    val issues: List<AiFaceGuardIssue>,
    val commands: List<AiFaceGuardCommand>,
    val verifiedFixedIssueKeys: List<String>,
    val isHealthy: Boolean
)

/**
 * Read-only runtime telemetry exposed by [AiFaceGuard].
 */
data class AiFaceGuardTelemetry(
    val totalCycles: Long = 0L,
    val selectedTrackedCount: Int = 0,
    val nonSelectedTrackedCount: Int = 0,
    val heldDuringMissCount: Int = 0,
    val reacquiredCount: Long = 0L,
    val defectsDetected: Long = 0L,
    val repairsIssued: Long = 0L,
    val verifiedFixes: Long = 0L,
    val nonSelectedBlurPreventedCount: Long = 0L,
    val crossFaceJumpsPrevented: Long = 0L,
    val lastHealthy: Boolean = true
)

/**
 * **AI Face Guard**: internal, standalone, strictly on-device AI auditor for «غض البصر».
 *
 * Guarantees:
 * 1. Knows explicitly which faces are [FaceGuardSelectionState.SELECTED] vs
 *    [FaceGuardSelectionState.NON_SELECTED] against the user's [PersonFilter] settings
 *    (plus supreme revealing-body override safety).
 * 2. Blurs ONLY selected faces — detects and removes stray blur on non-selected faces
 *    without ever removing a mask that overlaps/protects a selected face.
 * 3. Maintains an independent persistent `guardTrackId` per face with velocity smoothing,
 *    distance-aware scaling, stationary dead-zone freeze, and cross-face jump prevention.
 * 4. Preserves blur continuously during temporary detection loss (`HOLD_TEMPORARY`) and
 *    automatically restores the original `guardTrackId` when the face returns.
 * 5. Audits per-face Layer A/B double buffers so no selected face is ever exposed during swaps.
 * 6. Runs locally on Android (`MlKitIndependentFaceSpotter`), saves zero images/crops,
 *    makes zero network calls, and throttles adaptively to preserve battery and frame rate.
 */
class AiFaceGuard(
    private val independentSpotter: IndependentFaceSpotter = MlKitIndependentFaceSpotter(),
    private val ownsSpotter: Boolean = true,
    private val minCoverageRatio: Float = DEFAULT_MIN_COVERAGE_RATIO,
    private val maxCenterDrift: Float = DEFAULT_MAX_CENTER_DRIFT,
    private val minScaleRatio: Float = DEFAULT_MIN_SCALE_RATIO,
    private val maxScaleRatio: Float = DEFAULT_MAX_SCALE_RATIO,
    private val maxStaticJitterDelta: Float = DEFAULT_STATIC_JITTER_DELTA,
    private val holdTtlMs: Long = DEFAULT_HOLD_TTL_MS,
    private val overrideHoldTtlMs: Long = OVERRIDE_HOLD_TTL_MS,
    private val repairCooldownMs: Long = DEFAULT_REPAIR_COOLDOWN_MS,
    private val onRepairCommands: ((List<AiFaceGuardCommand>) -> Unit)? = null
) : AutoCloseable {

    private data class PendingFix(
        val issueKey: String,
        val issuedAtMs: Long
    )

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var snapshotChannel: Channel<AiFaceGuardSnapshot> = createConflatedChannel()
    @Volatile
    private var workerJob: Job? = null
    @Volatile
    private var isClosed = false

    private val nextSyntheticId = AtomicInteger(10_000)
    private val trackedFaces = ConcurrentHashMap<Int, GuardedFaceRecord>()
    private val lastActiveMaskBounds = ConcurrentHashMap<Int, NormRect>()
    private val pendingFixes = ConcurrentHashMap<String, PendingFix>()
    private val lastCommandMsByKey = ConcurrentHashMap<String, Long>()

    private val totalCycles = AtomicLong(0L)
    private val totalReacquired = AtomicLong(0L)
    private val totalDefects = AtomicLong(0L)
    private val totalRepairs = AtomicLong(0L)
    private val totalVerifiedFixes = AtomicLong(0L)
    private val totalNonSelectedPrevented = AtomicLong(0L)
    private val totalCrossFaceJumpsPrevented = AtomicLong(0L)
    private val lastSubmittedAtMs = AtomicLong(0L)
    @Volatile
    private var lastHealthyState = true
    @Volatile
    private var lastFilter: PersonFilter? = null

    private fun createConflatedChannel(): Channel<AiFaceGuardSnapshot> = Channel(
        capacity = Channel.CONFLATED,
        onUndeliveredElement = { dropped ->
            if (dropped.ownsBitmap) {
                dropped.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            }
        }
    )

    fun start() {
        if (isClosed || workerJob?.isActive == true) return
        synchronized(this) {
            if (isClosed || workerJob?.isActive == true) return
            if (snapshotChannel.isClosedForSend) {
                snapshotChannel = createConflatedChannel()
            }
            workerJob = scope.launch {
                for (snapshot in snapshotChannel) {
                    try {
                        val result = auditSnapshot(snapshot)
                        if (result.commands.isNotEmpty()) {
                            onRepairCommands?.invoke(result.commands)
                        }
                    } catch (_: Throwable) {
                        // Never allow an auditor exception to disrupt live blur continuity.
                    } finally {
                        if (snapshot.ownsBitmap) {
                            snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
                        }
                    }
                }
            }
        }
    }

    /** Fast adaptive throttle check so callers skip copying/downscaling skipped frames. */
    fun shouldAcceptSnapshot(timestampMs: Long, isStaticScene: Boolean): Boolean {
        if (isClosed || workerJob?.isActive != true) return false
        val minIntervalMs = resolveAdaptiveIntervalMs(
            isStaticScene = isStaticScene,
            hasPendingRepairs = pendingFixes.isNotEmpty()
        )
        val prev = lastSubmittedAtMs.get()
        return prev == 0L || (timestampMs - prev) >= minIntervalMs
    }

    /** Non-blocking submission; stale unconsumed snapshots are automatically dropped and recycled. */
    fun submitSnapshot(snapshot: AiFaceGuardSnapshot): Boolean {
        if (isClosed || workerJob?.isActive != true) {
            if (snapshot.ownsBitmap) {
                snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            }
            return false
        }
        val minIntervalMs = resolveAdaptiveIntervalMs(
            isStaticScene = snapshot.isStaticScene,
            hasPendingRepairs = pendingFixes.isNotEmpty()
        )
        val prev = lastSubmittedAtMs.get()
        if (prev > 0L && (snapshot.timestampMs - prev) < minIntervalMs) {
            if (snapshot.ownsBitmap) {
                snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            }
            return false
        }
        lastSubmittedAtMs.set(snapshot.timestampMs)
        val ok = snapshotChannel.trySend(snapshot).isSuccess
        if (!ok && snapshot.ownsBitmap) {
            snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
        }
        return ok
    }

    /**
     * Runs one complete AI Face Guard monitoring, tracking, selection-auditing,
     * Layer A/B verification, and self-healing cycle.
     */
    suspend fun auditSnapshot(snapshot: AiFaceGuardSnapshot): AiFaceGuardCycleResult {
        val spottedFaces = if (snapshot.frameBitmap != null && !snapshot.frameBitmap.isRecycled) {
            runCatching { independentSpotter.spotFaces(snapshot.frameBitmap) }
                .getOrDefault(emptyList())
        } else {
            emptyList()
        }
        return evaluate(snapshot = snapshot, spottedFaces = spottedFaces)
    }

    /**
     * Pure deterministic core evaluation (also directly callable from unit/Robolectric tests).
     */
    internal fun evaluate(
        snapshot: AiFaceGuardSnapshot,
        spottedFaces: List<IndependentFaceSpot>
    ): AiFaceGuardCycleResult {
        val nowMs = snapshot.timestampMs
        val issues = ArrayList<AiFaceGuardIssue>()
        val commands = ArrayList<AiFaceGuardCommand>()

        // Re-evaluate non-override records immediately when user switches PersonFilter.
        if (lastFilter != null && lastFilter != snapshot.personFilter) {
            for ((tid, rec) in trackedFaces.entries) {
                if (!rec.isOverrideLingerieBody) {
                    val reEval = resolveSelectionState(
                        obs = FaceGuardObservation(
                            rawTrackId = rec.rawTrackId,
                            normBounds = rec.normBounds,
                            gender = rec.gender,
                            isSelectedByPipeline = false,
                            isOverrideLingerieBody = false
                        ),
                        filter = snapshot.personFilter,
                        blurUnknownFallback = snapshot.blurUnknownFallback
                    )
                    trackedFaces[tid] = rec.copy(
                        selectionState = reEval,
                        missedCycles = 0
                    )
                }
            }
        }
        lastFilter = snapshot.personFilter

        // 1. Update independent per-face tracking registry with anti-jitter, scaling,
        //    cross-face jump protection, and automatic re-association on return.
        val seenGuardIds = HashSet<Int>()
        for (obs in snapshot.observations) {
            val resolvedSelection = resolveSelectionState(
                obs = obs,
                filter = snapshot.personFilter,
                blurUnknownFallback = snapshot.blurUnknownFallback
            )

            val match = matchExistingTrack(
                obs = obs,
                resolvedSelection = resolvedSelection,
                alreadyClaimedIds = seenGuardIds,
                nowMs = nowMs,
                issues = issues,
                commands = commands
            )

            if (match != null) {
                val (prev, wasReacquired) = match
                seenGuardIds.add(prev.guardTrackId)
                if (wasReacquired) {
                    totalReacquired.incrementAndGet()
                }
                val updated = updateRecordMotionAndScale(prev, obs, resolvedSelection, nowMs, snapshot.isStaticScene)
                trackedFaces[prev.guardTrackId] = updated
            } else {
                val newGuardId = if (obs.rawTrackId > 0 && !trackedFaces.containsKey(obs.rawTrackId)) {
                    obs.rawTrackId
                } else {
                    nextSyntheticId.incrementAndGet()
                }
                seenGuardIds.add(newGuardId)
                trackedFaces[newGuardId] = GuardedFaceRecord(
                    guardTrackId = newGuardId,
                    rawTrackId = obs.rawTrackId,
                    normBounds = obs.normBounds,
                    selectionState = resolvedSelection,
                    gender = obs.gender,
                    isOverrideLingerieBody = obs.isOverrideLingerieBody,
                    lastSeenMs = nowMs,
                    lockedSinceMs = nowMs,
                    isStaticFrozen = snapshot.isStaticScene,
                    missedCycles = 0
                )
            }
        }

        // 2. Hold temporarily absent SELECTED faces (never hide blur on brief detection loss!).
        //    Non-selected faces can expire promptly once unseen.
        val iterator = trackedFaces.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val tid = entry.key
            val rec = entry.value
            if (tid in seenGuardIds) continue

            val ageMs = (nowMs - rec.lastSeenMs).coerceAtLeast(0L)
            if (rec.selectionState == FaceGuardSelectionState.NON_SELECTED) {
                if (ageMs >= NON_SELECTED_EXPIRY_MS) {
                    iterator.remove()
                    lastActiveMaskBounds.remove(tid)
                }
                continue
            }

            val maxHold = if (rec.isOverrideLingerieBody) overrideHoldTtlMs else holdTtlMs
            if (ageMs <= maxHold) {
                trackedFaces[tid] = rec.copy(
                    selectionState = FaceGuardSelectionState.HOLD_TEMPORARY,
                    missedCycles = rec.missedCycles + 1
                )
            } else {
                iterator.remove()
                lastActiveMaskBounds.remove(tid)
            }
        }

        // 3. Audit per-face Layer A/B health (zero exposure during swaps + static jitter guard).
        for (health in snapshot.bufferHealth) {
            val tid = health.trackId
            if (health.bothLayersActiveAnomaly) {
                val key = "guard_dual_active_$tid"
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.DUAL_ACTIVE_LAYERS,
                        guardTrackId = tid,
                        expectedBounds = health.activeBounds,
                        actualBounds = health.standbyBounds,
                        coverageRatio = 1f,
                        centerDrift = 0f,
                        scaleRatio = 1f,
                        detail = "Both Layer A and Layer B marked ACTIVE for track=$tid"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.DUAL_ACTIVE_LAYERS,
                    action = if (health.standbyReady) {
                        AiFaceGuardAction.FORCE_SAFE_AB_SWAP
                    } else {
                        AiFaceGuardAction.HOLD_ACTIVE_LAYER
                    },
                    trackId = tid,
                    targetBounds = health.activeBounds ?: health.standbyBounds,
                    preserveActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Resolve dual-active A/B state atomically without exposing face"
                )
            }

            val isSelectedTrack = trackedFaces[tid]?.selectionState in SELECTED_OR_HELD
            if (!health.activeDisplayable && isSelectedTrack) {
                val fallbackBounds = health.standbyBounds ?: trackedFaces[tid]?.normBounds
                val key = "guard_interrupted_$tid"
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.BLUR_INTERRUPTED_ON_SELECTED,
                        guardTrackId = tid,
                        expectedBounds = fallbackBounds,
                        actualBounds = null,
                        coverageRatio = 0f,
                        centerDrift = 1f,
                        scaleRatio = 0f,
                        detail = "Selected track=$tid active blur layer interrupted (standbyReady=${health.standbyReady})"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.BLUR_INTERRUPTED_ON_SELECTED,
                    action = if (health.standbyReady) {
                        AiFaceGuardAction.FORCE_SAFE_AB_SWAP
                    } else {
                        AiFaceGuardAction.REBLUR_SELECTED_FACE
                    },
                    trackId = tid,
                    targetBounds = fallbackBounds,
                    preserveActive = true,
                    requireStandbyReady = health.standbyReady,
                    nowMs = nowMs,
                    reason = "Restore uninterrupted blur on selected face"
                )
            }

            val standbyAgeMs = if (health.standbyUpdatedAtMs > 0L) (nowMs - health.standbyUpdatedAtMs).coerceAtLeast(0L) else 0L
            if ((health.standbyReady || health.standbyPhase == FaceLayerPhase.READY) &&
                standbyAgeMs >= MAX_STANDBY_STALL_MS
            ) {
                val key = "guard_ab_stall_$tid"
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.LAYER_AB_SWAP_STALLED,
                        guardTrackId = tid,
                        expectedBounds = health.standbyBounds ?: health.activeBounds,
                        actualBounds = health.activeBounds,
                        coverageRatio = 1f,
                        centerDrift = 0f,
                        scaleRatio = 1f,
                        detail = "Standby layer stuck READY for ${standbyAgeMs}ms on track=$tid"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.LAYER_AB_SWAP_STALLED,
                    action = AiFaceGuardAction.FORCE_SAFE_AB_SWAP,
                    trackId = tid,
                    targetBounds = health.standbyBounds ?: health.activeBounds,
                    preserveActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Complete stalled Layer A/B swap safely"
                )
            } else if (health.standbyPhase == FaceLayerPhase.PREPARING && standbyAgeMs >= MAX_PREP_DELAY_MS) {
                val key = "guard_ab_prep_hold_$tid"
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.LAYER_AB_SWAP_STALLED,
                    action = AiFaceGuardAction.HOLD_ACTIVE_LAYER,
                    trackId = tid,
                    targetBounds = health.activeBounds,
                    preserveActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Hold active layer while standby is still PREPARING"
                )
            }

            val activeBounds = health.activeBounds
            if (activeBounds != null) {
                val prevBounds = lastActiveMaskBounds[tid]
                if (snapshot.isStaticScene && prevBounds != null) {
                    val jitter = centerDistance(prevBounds, activeBounds)
                    if (jitter > maxStaticJitterDelta) {
                        val key = "guard_jitter_$tid"
                        issues.add(
                            AiFaceGuardIssue(
                                issueKey = key,
                                defect = AiFaceGuardDefect.STATIC_MASK_JITTER,
                                guardTrackId = tid,
                                expectedBounds = prevBounds,
                                actualBounds = activeBounds,
                                coverageRatio = coverageOf(prevBounds, activeBounds),
                                centerDrift = jitter,
                                scaleRatio = scaleRatio(prevBounds, activeBounds),
                                detail = "Static mask jitter=$jitter on track=$tid"
                            )
                        )
                        emitCommand(
                            commands = commands,
                            issueKey = key,
                            defect = AiFaceGuardDefect.STATIC_MASK_JITTER,
                            action = AiFaceGuardAction.FREEZE_STATIC_MASK,
                            trackId = tid,
                            targetBounds = prevBounds,
                            preserveActive = true,
                            requireStandbyReady = true,
                            nowMs = nowMs,
                            reason = "Freeze stationary face mask to eliminate jitter"
                        )
                    }
                }
                lastActiveMaskBounds[tid] = activeBounds
            }
        }

        // Gather all active displayable masks (explicit map + live double-buffer layers).
        val maskPool = LinkedHashMap<Int, NormRect>(snapshot.activeMasksByTrackId)
        for (health in snapshot.bufferHealth) {
            if (health.activeDisplayable && health.activeBounds != null) {
                maskPool.putIfAbsent(health.trackId, health.activeBounds)
            }
        }

        // 4. Primary detector temporary miss while selected faces still exist -> HOLD + REACQUIRE.
        val selectedOrHeldRecords = trackedFaces.values.filter { it.selectionState in SELECTED_OR_HELD }
        if (snapshot.observations.isEmpty() && (selectedOrHeldRecords.isNotEmpty() || spottedFaces.isNotEmpty())) {
            val anyHeldOrActive = selectedOrHeldRecords.isNotEmpty() || maskPool.isNotEmpty()
            if (anyHeldOrActive) {
                val key = "guard_detector_miss_hold"
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.DETECTOR_MISS_HOLD_REQUIRED,
                        guardTrackId = null,
                        expectedBounds = selectedOrHeldRecords.firstOrNull()?.normBounds ?: spottedFaces.firstOrNull()?.normBounds,
                        actualBounds = maskPool.values.firstOrNull(),
                        coverageRatio = if (maskPool.isNotEmpty()) 1f else 0f,
                        centerDrift = 0f,
                        scaleRatio = 1f,
                        detail = "Primary detector missed frame while ${selectedOrHeldRecords.size} selected/held face(s) remain"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.DETECTOR_MISS_HOLD_REQUIRED,
                    action = AiFaceGuardAction.HOLD_ACTIVE_LAYER,
                    trackId = null,
                    targetBounds = null,
                    preserveActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Hold active blur layers during temporary detection miss"
                )
                emitCommand(
                    commands = commands,
                    issueKey = "guard_detector_miss_reacquire",
                    defect = AiFaceGuardDefect.DETECTOR_MISS_HOLD_REQUIRED,
                    action = AiFaceGuardAction.TRIGGER_REACQUISITION,
                    trackId = null,
                    targetBounds = spottedFaces.firstOrNull()?.normBounds,
                    preserveActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Trigger detector re-acquisition sweep immediately"
                )
            }
        }

        // 5. Verify EVERY SELECTED face is covered accurately in position AND scale.
        for (rec in selectedOrHeldRecords) {
            // Skip aggressive position/scale errors for faces merely in HOLD_TEMPORARY without a live spot.
            val liveSpot = if (rec.selectionState == FaceGuardSelectionState.HOLD_TEMPORARY) {
                spottedFaces.firstOrNull { iou(it.normBounds, rec.normBounds) >= 0.25f || centerDistance(it.normBounds, rec.normBounds) <= 0.14f }
            } else {
                null
            }
            val targetBounds = liveSpot?.normBounds ?: rec.normBounds
            val bestMaskEntry = maskPool.entries.maxByOrNull { coverageOf(targetBounds, it.value) }
            val bestMask = bestMaskEntry?.value
            val bestCoverage = if (bestMask != null) coverageOf(targetBounds, bestMask) else 0f
            val bestDrift = if (bestMask != null) centerDistance(targetBounds, bestMask) else 1f
            val bestScale = if (bestMask != null) scaleRatio(targetBounds, bestMask) else 0f

            if (bestMask == null || bestCoverage < 0.20f) {
                val key = "guard_unblurred_${rec.guardTrackId}"
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.UNBLURRED_SELECTED_FACE,
                        guardTrackId = rec.guardTrackId,
                        expectedBounds = targetBounds,
                        actualBounds = bestMask,
                        coverageRatio = bestCoverage,
                        centerDrift = bestDrift,
                        scaleRatio = bestScale,
                        detail = "Selected face track=${rec.guardTrackId} is uncovered (coverage=${(bestCoverage * 100).toInt()}%)"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.UNBLURRED_SELECTED_FACE,
                    action = AiFaceGuardAction.REBLUR_SELECTED_FACE,
                    trackId = rec.rawTrackId.takeIf { it > 0 } ?: rec.guardTrackId,
                    targetBounds = targetBounds,
                    preserveActive = true,
                    requireStandbyReady = false,
                    nowMs = nowMs,
                    reason = "Apply emergency blur immediately to uncovered selected face"
                )
            } else if (rec.selectionState == FaceGuardSelectionState.SELECTED || liveSpot != null) {
                val sizeMismatch = bestScale < minScaleRatio || bestScale > maxScaleRatio
                if (bestCoverage < minCoverageRatio || bestDrift > maxCenterDrift) {
                    val key = "guard_drift_${rec.guardTrackId}"
                    issues.add(
                        AiFaceGuardIssue(
                            issueKey = key,
                            defect = AiFaceGuardDefect.MASK_POSITION_DRIFT,
                            guardTrackId = rec.guardTrackId,
                            expectedBounds = targetBounds,
                            actualBounds = bestMask,
                            coverageRatio = bestCoverage,
                            centerDrift = bestDrift,
                            scaleRatio = bestScale,
                            detail = "Selected face track=${rec.guardTrackId} drifted (drift=$bestDrift, coverage=${(bestCoverage * 100).toInt()}%)"
                        )
                    )
                    emitCommand(
                        commands = commands,
                        issueKey = key,
                        defect = AiFaceGuardDefect.MASK_POSITION_DRIFT,
                        action = AiFaceGuardAction.UPDATE_MASK_POSITION,
                        trackId = bestMaskEntry.key,
                        targetBounds = targetBounds,
                        preserveActive = true,
                        requireStandbyReady = true,
                        nowMs = nowMs,
                        reason = "Re-center mask tightly over moving selected face"
                    )
                } else if (sizeMismatch) {
                    val key = "guard_scale_${rec.guardTrackId}"
                    issues.add(
                        AiFaceGuardIssue(
                            issueKey = key,
                            defect = AiFaceGuardDefect.MASK_SCALE_MISMATCH,
                            guardTrackId = rec.guardTrackId,
                            expectedBounds = targetBounds,
                            actualBounds = bestMask,
                            coverageRatio = bestCoverage,
                            centerDrift = bestDrift,
                            scaleRatio = bestScale,
                            detail = "Selected face track=${rec.guardTrackId} scale mismatch (ratio=$bestScale)"
                        )
                    )
                    emitCommand(
                        commands = commands,
                        issueKey = key,
                        defect = AiFaceGuardDefect.MASK_SCALE_MISMATCH,
                        action = AiFaceGuardAction.RESIZE_MASK_TO_FACE,
                        trackId = bestMaskEntry.key,
                        targetBounds = targetBounds,
                        preserveActive = true,
                        requireStandbyReady = true,
                        nowMs = nowMs,
                        reason = "Resize blur mask to match zoomed/distant selected face"
                    )
                }
            }
        }

        // 6. Verify NON_SELECTED faces do NOT receive stray blur masks!
        //    Safety-first rule: NEVER remove a mask that also protects a SELECTED/HOLD face.
        val nonSelectedRecords = trackedFaces.values.filter { it.selectionState == FaceGuardSelectionState.NON_SELECTED }
        for (nonSel in nonSelectedRecords) {
            for ((maskTrackId, maskBounds) in maskPool.entries) {
                val overlapOnNonSel = coverageOf(nonSel.normBounds, maskBounds)
                if (overlapOnNonSel < NON_SELECTED_OVERLAP_ALERT_RATIO) continue

                val protectsAnySelected = selectedOrHeldRecords.any { sel ->
                    coverageOf(sel.normBounds, maskBounds) >= 0.20f || iou(sel.normBounds, maskBounds) >= 0.15f
                }
                if (protectsAnySelected) continue

                val key = "guard_nonsel_blur_${nonSel.guardTrackId}_$maskTrackId"
                totalNonSelectedPrevented.incrementAndGet()
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.NON_SELECTED_FACE_BLURRED,
                        guardTrackId = nonSel.guardTrackId,
                        expectedBounds = nonSel.normBounds,
                        actualBounds = maskBounds,
                        coverageRatio = overlapOnNonSel,
                        centerDrift = centerDistance(nonSel.normBounds, maskBounds),
                        scaleRatio = scaleRatio(nonSel.normBounds, maskBounds),
                        detail = "Non-selected face track=${nonSel.guardTrackId} covered by stray mask=$maskTrackId (${(overlapOnNonSel * 100).toInt()}%)"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.NON_SELECTED_FACE_BLURRED,
                    action = AiFaceGuardAction.REMOVE_NON_SELECTED_MASK,
                    trackId = maskTrackId,
                    targetBounds = nonSel.normBounds,
                    preserveActive = false,
                    requireStandbyReady = false,
                    nowMs = nowMs,
                    reason = "Remove stray blur from non-selected face while leaving all selected faces protected"
                )
            }
        }

        // 7. Post-repair re-verification.
        val activeIssueKeys = issues.asSequence().map { it.issueKey }.toSet()
        val verifiedFixedKeys = ArrayList<String>()
        for ((key, pending) in pendingFixes.entries) {
            if (key !in activeIssueKeys) {
                pendingFixes.remove(key, pending)
                verifiedFixedKeys.add(key)
                totalVerifiedFixes.incrementAndGet()
            }
        }

        commands.sortByDescending { it.action.priority }
        totalCycles.incrementAndGet()
        totalDefects.addAndGet(issues.size.toLong())
        totalRepairs.addAndGet(commands.size.toLong())
        val healthy = issues.isEmpty()
        lastHealthyState = healthy

        return AiFaceGuardCycleResult(
            auditedAtMs = nowMs,
            independentFacesSpotted = spottedFaces.size,
            guardedFaces = trackedFaces.values.toList(),
            issues = issues,
            commands = commands,
            verifiedFixedIssueKeys = verifiedFixedKeys,
            isHealthy = healthy
        )
    }

    fun telemetry(): AiFaceGuardTelemetry {
        val values = trackedFaces.values
        return AiFaceGuardTelemetry(
            totalCycles = totalCycles.get(),
            selectedTrackedCount = values.count { it.selectionState == FaceGuardSelectionState.SELECTED },
            nonSelectedTrackedCount = values.count { it.selectionState == FaceGuardSelectionState.NON_SELECTED },
            heldDuringMissCount = values.count { it.selectionState == FaceGuardSelectionState.HOLD_TEMPORARY },
            reacquiredCount = totalReacquired.get(),
            defectsDetected = totalDefects.get(),
            repairsIssued = totalRepairs.get(),
            verifiedFixes = totalVerifiedFixes.get(),
            nonSelectedBlurPreventedCount = totalNonSelectedPrevented.get(),
            crossFaceJumpsPrevented = totalCrossFaceJumpsPrevented.get(),
            lastHealthy = lastHealthyState
        )
    }

    fun reset() {
        trackedFaces.clear()
        lastActiveMaskBounds.clear()
        pendingFixes.clear()
        lastCommandMsByKey.clear()
        lastSubmittedAtMs.set(0L)
        lastFilter = null
        lastHealthyState = true
    }

    fun stop() {
        val job = synchronized(this) {
            val cur = workerJob
            workerJob = null
            cur
        }
        job?.cancel()
        snapshotChannel.close()
        reset()
    }

    override fun close() {
        isClosed = true
        stop()
        scope.cancel()
        if (ownsSpotter) {
            runCatching { independentSpotter.close() }
        }
    }

    private fun matchExistingTrack(
        obs: FaceGuardObservation,
        resolvedSelection: FaceGuardSelectionState,
        alreadyClaimedIds: Set<Int>,
        nowMs: Long,
        issues: MutableList<AiFaceGuardIssue>,
        commands: MutableList<AiFaceGuardCommand>
    ): Pair<GuardedFaceRecord, Boolean>? {
        // Direct raw ID match — verify it didn't jump abruptly onto a DIFFERENT face!
        val byRaw = trackedFaces.values.firstOrNull {
            it.guardTrackId !in alreadyClaimedIds &&
                obs.rawTrackId > 0 &&
                (it.rawTrackId == obs.rawTrackId || it.guardTrackId == obs.rawTrackId)
        }
        if (byRaw != null) {
            val dtSec = ((nowMs - byRaw.lastSeenMs).coerceAtLeast(16L) / 1000f).coerceAtMost(0.4f)
            val predBounds = predictBounds(byRaw, dtSec)
            val dist = centerDistance(predBounds, obs.normBounds)
            val closerOther = trackedFaces.values.firstOrNull { other ->
                other.guardTrackId != byRaw.guardTrackId &&
                    other.guardTrackId !in alreadyClaimedIds &&
                    centerDistance(other.normBounds, obs.normBounds) < min(dist * 0.6f, 0.14f)
            }
            if (dist > CROSS_FACE_JUMP_DISTANCE && closerOther != null) {
                totalCrossFaceJumpsPrevented.incrementAndGet()
                val key = "guard_jump_${byRaw.guardTrackId}_${closerOther.guardTrackId}"
                issues.add(
                    AiFaceGuardIssue(
                        issueKey = key,
                        defect = AiFaceGuardDefect.CROSS_FACE_TRACK_JUMP,
                        guardTrackId = byRaw.guardTrackId,
                        expectedBounds = predBounds,
                        actualBounds = obs.normBounds,
                        coverageRatio = coverageOf(predBounds, obs.normBounds),
                        centerDrift = dist,
                        scaleRatio = scaleRatio(byRaw.normBounds, obs.normBounds),
                        detail = "Blocked cross-face track jump from ${byRaw.guardTrackId} onto ${closerOther.guardTrackId}"
                    )
                )
                emitCommand(
                    commands = commands,
                    issueKey = key,
                    defect = AiFaceGuardDefect.CROSS_FACE_TRACK_JUMP,
                    action = AiFaceGuardAction.REASSIGN_TRACK_MASK,
                    trackId = closerOther.guardTrackId,
                    targetBounds = obs.normBounds,
                    preserveActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Prevent blur mask from jumping across faces"
                )
                return closerOther to (closerOther.selectionState == FaceGuardSelectionState.HOLD_TEMPORARY)
            }
            return byRaw to (byRaw.selectionState == FaceGuardSelectionState.HOLD_TEMPORARY)
        }

        // Re-association when a face returns with a NEW raw tracking ID (e.g., after brief occlusion).
        var bestCandidate: GuardedFaceRecord? = null
        var bestScore = Float.MAX_VALUE
        for (rec in trackedFaces.values) {
            if (rec.guardTrackId in alreadyClaimedIds) continue
            val isCompatibleSelection = (rec.selectionState in SELECTED_OR_HELD && resolvedSelection == FaceGuardSelectionState.SELECTED) ||
                (rec.selectionState == FaceGuardSelectionState.NON_SELECTED && resolvedSelection == FaceGuardSelectionState.NON_SELECTED)
            if (!isCompatibleSelection) continue

            val ageMs = (nowMs - rec.lastSeenMs).coerceAtLeast(0L)
            val maxAge = if (rec.isOverrideLingerieBody) overrideHoldTtlMs else holdTtlMs
            if (ageMs > maxAge) continue

            val dtSec = (ageMs / 1000f).coerceAtMost(0.35f)
            val predBounds = predictBounds(rec, dtSec)
            val dist = centerDistance(predBounds, obs.normBounds)
            val ratio = scaleRatio(rec.normBounds, obs.normBounds)
            if (dist <= REASSOCIATION_MAX_DISTANCE && ratio in 0.45f..2.20f && dist < bestScore) {
                bestScore = dist
                bestCandidate = rec
            }
        }
        return bestCandidate?.let { it to true }
    }

    private fun updateRecordMotionAndScale(
        prev: GuardedFaceRecord,
        obs: FaceGuardObservation,
        resolvedSelection: FaceGuardSelectionState,
        nowMs: Long,
        isStaticScene: Boolean
    ): GuardedFaceRecord {
        val dx = abs(obs.normBounds.centerX - prev.normBounds.centerX)
        val dy = abs(obs.normBounds.centerY - prev.normBounds.centerY)
        val dw = abs(obs.normBounds.width - prev.normBounds.width)
        val dh = abs(obs.normBounds.height - prev.normBounds.height)

        val isStationary = isStaticScene ||
            (dx <= STATIONARY_CENTER_DEADZONE &&
                dy <= STATIONARY_CENTER_DEADZONE &&
                dw <= STATIONARY_SIZE_DEADZONE &&
                dh <= STATIONARY_SIZE_DEADZONE)

        if (isStationary && prev.selectionState == resolvedSelection) {
            return prev.copy(
                rawTrackId = obs.rawTrackId,
                selectionState = resolvedSelection,
                gender = if (obs.gender != DetectedGender.UNKNOWN) obs.gender else prev.gender,
                isOverrideLingerieBody = prev.isOverrideLingerieBody || obs.isOverrideLingerieBody,
                velocityX = 0f,
                velocityY = 0f,
                lastSeenMs = nowMs,
                isStaticFrozen = true,
                missedCycles = 0
            )
        }

        val dtSec = ((nowMs - prev.lastSeenMs).coerceAtLeast(16L) / 1000f)
        val rawVx = ((obs.normBounds.centerX - prev.normBounds.centerX) / dtSec).coerceIn(-2.5f, 2.5f)
        val rawVy = ((obs.normBounds.centerY - prev.normBounds.centerY) / dtSec).coerceIn(-2.5f, 2.5f)
        val vx = prev.velocityX * 0.25f + rawVx * 0.75f
        val vy = prev.velocityY * 0.25f + rawVy * 0.75f

        return prev.copy(
            rawTrackId = obs.rawTrackId,
            normBounds = obs.normBounds,
            selectionState = resolvedSelection,
            gender = if (obs.gender != DetectedGender.UNKNOWN) obs.gender else prev.gender,
            isOverrideLingerieBody = prev.isOverrideLingerieBody || obs.isOverrideLingerieBody,
            velocityX = vx,
            velocityY = vy,
            lastSeenMs = nowMs,
            isStaticFrozen = false,
            missedCycles = 0
        )
    }

    private fun resolveSelectionState(
        obs: FaceGuardObservation,
        filter: PersonFilter,
        blurUnknownFallback: Boolean
    ): FaceGuardSelectionState {
        if (obs.isOverrideLingerieBody) return FaceGuardSelectionState.SELECTED
        if (obs.isSelectedByPipeline) return FaceGuardSelectionState.SELECTED
        return when (filter) {
            PersonFilter.WOMEN_AND_MEN -> FaceGuardSelectionState.SELECTED
            PersonFilter.WOMEN_ONLY -> when (obs.gender) {
                DetectedGender.FEMALE -> FaceGuardSelectionState.SELECTED
                DetectedGender.MALE -> FaceGuardSelectionState.NON_SELECTED
                DetectedGender.UNKNOWN -> if (blurUnknownFallback) {
                    FaceGuardSelectionState.SELECTED
                } else {
                    FaceGuardSelectionState.NON_SELECTED
                }
            }
            PersonFilter.MEN_ONLY -> when (obs.gender) {
                DetectedGender.MALE -> FaceGuardSelectionState.SELECTED
                DetectedGender.FEMALE -> FaceGuardSelectionState.NON_SELECTED
                DetectedGender.UNKNOWN -> if (blurUnknownFallback) {
                    FaceGuardSelectionState.SELECTED
                } else {
                    FaceGuardSelectionState.NON_SELECTED
                }
            }
        }
    }

    private fun emitCommand(
        commands: MutableList<AiFaceGuardCommand>,
        issueKey: String,
        defect: AiFaceGuardDefect,
        action: AiFaceGuardAction,
        trackId: Int?,
        targetBounds: NormRect?,
        preserveActive: Boolean,
        requireStandbyReady: Boolean,
        nowMs: Long,
        reason: String
    ) {
        val lastSent = lastCommandMsByKey[issueKey] ?: 0L
        if (lastSent > 0L && (nowMs - lastSent) < repairCooldownMs) return
        lastCommandMsByKey[issueKey] = nowMs
        pendingFixes[issueKey] = PendingFix(issueKey = issueKey, issuedAtMs = nowMs)
        commands.add(
            AiFaceGuardCommand(
                issueKey = issueKey,
                defect = defect,
                action = action,
                trackId = trackId,
                targetBounds = targetBounds,
                preserveCurrentActiveLayer = preserveActive,
                requireStandbyReadyBeforeSwap = requireStandbyReady,
                issuedAtMs = nowMs,
                reason = reason
            )
        )
    }

    companion object {
        const val DEFAULT_MIN_COVERAGE_RATIO = 0.72f
        const val DEFAULT_MAX_CENTER_DRIFT = 0.08f
        const val DEFAULT_MIN_SCALE_RATIO = 0.72f
        const val DEFAULT_MAX_SCALE_RATIO = 1.38f
        const val DEFAULT_STATIC_JITTER_DELTA = 0.015f
        const val DEFAULT_HOLD_TTL_MS = 2_500L
        const val OVERRIDE_HOLD_TTL_MS = 3_600_000L
        const val DEFAULT_REPAIR_COOLDOWN_MS = 85L

        const val STATIC_GUARD_INTERVAL_MS = 260L
        const val MOVING_GUARD_INTERVAL_MS = 110L
        const val REPAIR_VERIFY_INTERVAL_MS = 60L

        private const val MAX_STANDBY_STALL_MS = 180L
        private const val MAX_PREP_DELAY_MS = 450L
        private const val NON_SELECTED_EXPIRY_MS = 450L
        private const val NON_SELECTED_OVERLAP_ALERT_RATIO = 0.30f
        private const val CROSS_FACE_JUMP_DISTANCE = 0.16f
        private const val REASSOCIATION_MAX_DISTANCE = 0.20f
        private const val STATIONARY_CENTER_DEADZONE = 0.008f
        private const val STATIONARY_SIZE_DEADZONE = 0.012f

        private val SELECTED_OR_HELD = setOf(
            FaceGuardSelectionState.SELECTED,
            FaceGuardSelectionState.HOLD_TEMPORARY
        )

        fun resolveAdaptiveIntervalMs(isStaticScene: Boolean, hasPendingRepairs: Boolean): Long = when {
            hasPendingRepairs -> REPAIR_VERIFY_INTERVAL_MS
            isStaticScene -> STATIC_GUARD_INTERVAL_MS
            else -> MOVING_GUARD_INTERVAL_MS
        }

        private fun predictBounds(rec: GuardedFaceRecord, dtSec: Float): NormRect {
            val dx = rec.velocityX * dtSec
            val dy = rec.velocityY * dtSec
            val l = (rec.normBounds.left + dx).coerceIn(0f, 1f)
            val t = (rec.normBounds.top + dy).coerceIn(0f, 1f)
            val r = (rec.normBounds.right + dx).coerceIn(l, 1f)
            val b = (rec.normBounds.bottom + dy).coerceIn(t, 1f)
            return NormRect(l, t, r, b)
        }

        fun coverageOf(target: NormRect, mask: NormRect): Float {
            val l = max(target.left, mask.left)
            val t = max(target.top, mask.top)
            val r = min(target.right, mask.right)
            val b = min(target.bottom, mask.bottom)
            if (r <= l || b <= t) return 0f
            val inter = (r - l) * (b - t)
            val area = (target.width * target.height).coerceAtLeast(1e-6f)
            return (inter / area).coerceIn(0f, 1f)
        }

        fun iou(a: NormRect, b: NormRect): Float {
            val l = max(a.left, b.left)
            val t = max(a.top, b.top)
            val r = min(a.right, b.right)
            val bot = min(a.bottom, b.bottom)
            if (r <= l || bot <= t) return 0f
            val inter = (r - l) * (bot - t)
            val union = ((a.width * a.height) + (b.width * b.height) - inter).coerceAtLeast(1e-6f)
            return (inter / union).coerceIn(0f, 1f)
        }

        fun centerDistance(a: NormRect, b: NormRect): Float = hypot(
            (a.centerX - b.centerX).toDouble(),
            (a.centerY - b.centerY).toDouble()
        ).toFloat()

        fun scaleRatio(target: NormRect, mask: NormRect): Float {
            val targetMax = max(target.width, target.height).coerceAtLeast(1e-5f)
            val maskMax = max(mask.width, mask.height).coerceAtLeast(1e-5f)
            return (maskMax / targetMax).coerceIn(0f, 10f)
        }
    }
}
