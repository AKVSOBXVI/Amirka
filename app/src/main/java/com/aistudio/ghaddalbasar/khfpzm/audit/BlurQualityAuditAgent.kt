package com.aistudio.ghaddalbasar.khfpzm.audit

import android.graphics.Bitmap
import android.os.SystemClock
import com.example.shared.FaceLayerPhase
import com.example.shared.NormRect
import com.example.shared.PerFaceBufferHealthSnapshot
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Defect categories detected by the independent second AI blur-quality auditor.
 */
enum class AuditIssueType {
    UNBLURRED_TARGET_FACE,
    MASK_POSITION_DRIFT,
    MASK_STATIC_JITTER,
    BLUR_INTERRUPTED_OR_MISSING,
    BLUR_UPDATE_DELAYED,
    LAYER_SWAP_STALLED,
    DUAL_ACTIVE_LAYERS_ANOMALY,
    DETECTOR_FAILURE_HOLD
}

/**
 * Prioritized corrective commands emitted by [BlurQualityAuditAgent].
 * Continuity commands always take precedence over teardown or visual tweaks.
 */
enum class AuditRepairAction(val priority: Int) {
    /** Highest priority: keep the currently visible active layer alive until standby is ready. */
    HOLD_ACTIVE_LAYER_DO_NOT_HIDE(priority = 100),
    /** Immediately place an emergency blur mask over an uncovered verified face. */
    REBLUR_UNCOVERED_FACE(priority = 95),
    /** Snap/update a drifted mask to tightly cover the moving face. */
    FORCE_UPDATE_MASK_POSITION(priority = 90),
    /** Swap standby Layer A/B atomically ONLY if standby is verified READY. */
    FORCE_SAFE_LAYER_SWAP(priority = 80),
    /** Trigger primary detector re-acquisition sweep after missed/failed detections. */
    TRIGGER_DETECTOR_REACQUISITION(priority = 70),
    /** Freeze exact mask position when both face and scene are stationary. */
    FREEZE_STATIC_MASK(priority = 50)
}

/**
 * Lightweight face observation returned by the independent secondary spotter.
 */
data class IndependentFaceSpot(
    val spotId: Int,
    val normBounds: NormRect
)

/**
 * Independent secondary face-verification backend decoupled from `PersonDetectorEngine`.
 * Injectable for fast deterministic JVM/Robolectric testing.
 */
interface IndependentFaceSpotter : AutoCloseable {
    suspend fun spotFaces(frameBitmap: Bitmap): List<IndependentFaceSpot>
    override fun close() {}
}

/**
 * Default independent secondary spotter backed by its own fast ML Kit `FaceDetector` instance.
 * Never shares detector instances, caches, or state with `PersonDetectorEngine` or `FocusedGenderBlurEngine`.
 */
class MlKitIndependentFaceSpotter : IndependentFaceSpotter {
    @Volatile
    private var detector: FaceDetector? = null
    @Volatile
    private var closed = false

    private fun getOrCreateDetector(): FaceDetector {
        detector?.let { return it }
        synchronized(this) {
            detector?.let { return it }
            val opts = FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .setMinFaceSize(0.05f)
                .enableTracking()
                .build()
            return FaceDetection.getClient(opts).also { detector = it }
        }
    }

    override suspend fun spotFaces(frameBitmap: Bitmap): List<IndependentFaceSpot> {
        if (closed || frameBitmap.isRecycled || frameBitmap.width < 24 || frameBitmap.height < 24) {
            return emptyList()
        }
        val scaled = downscaleForAudit(frameBitmap, MAX_AUDIT_INPUT_SIDE_PX)
        val shouldRecycleScaled = scaled !== frameBitmap
        return try {
            val faces = getOrCreateDetector().process(InputImage.fromBitmap(scaled, 0)).awaitTask()
            val invW = 1f / scaled.width.toFloat().coerceAtLeast(1f)
            val invH = 1f / scaled.height.toFloat().coerceAtLeast(1f)
            faces.mapIndexed { idx, face ->
                val b = face.boundingBox
                val l = (b.left * invW).coerceIn(0f, 1f)
                val t = (b.top * invH).coerceIn(0f, 1f)
                val r = (b.right * invW).coerceIn(l, 1f)
                val bot = (b.bottom * invH).coerceIn(t, 1f)
                IndependentFaceSpot(
                    spotId = face.trackingId ?: (AUDIT_SPOT_ID_BASE + idx),
                    normBounds = NormRect(l, t, r, bot)
                )
            }
        } finally {
            if (shouldRecycleScaled && !scaled.isRecycled) {
                scaled.recycle()
            }
        }
    }

    override fun close() {
        closed = true
        val d = synchronized(this) {
            val cur = detector
            detector = null
            cur
        }
        runCatching { d?.close() }
    }

    private suspend fun <T> Task<T>.awaitTask(): T = suspendCancellableCoroutine { cont ->
        addOnSuccessListener { result ->
            if (cont.isActive) cont.resume(result)
        }
        addOnFailureListener { error ->
            if (cont.isActive) cont.resumeWithException(error)
        }
        addOnCanceledListener {
            if (cont.isActive) cont.cancel()
        }
    }

    companion object {
        const val MAX_AUDIT_INPUT_SIDE_PX = 360
        private const val AUDIT_SPOT_ID_BASE = 700_000

        fun downscaleForAudit(source: Bitmap, maxSide: Int): Bitmap {
            val w = source.width
            val h = source.height
            val longest = max(w, h)
            if (longest <= maxSide || longest <= 0) return source
            val scale = maxSide.toFloat() / longest.toFloat()
            val nw = (w * scale).roundToInt().coerceAtLeast(24)
            val nh = (h * scale).roundToInt().coerceAtLeast(24)
            return runCatching { Bitmap.createScaledBitmap(source, nw, nh, true) }.getOrDefault(source)
        }
    }
}

/**
 * Immutable read-only snapshot fed to [BlurQualityAuditAgent] from the active shield pipeline.
 */
data class AuditFrameSnapshot(
    val timestampMs: Long,
    val frameBitmap: Bitmap?,
    val ownsBitmap: Boolean,
    val activeMasks: List<NormRect>,
    val activeTrackIds: List<Int>,
    val primaryDetectorFoundCount: Int,
    val bufferHealth: List<PerFaceBufferHealthSnapshot>,
    val isStaticScene: Boolean,
    val strictFilterAllTargetsMode: Boolean = false
)

/**
 * Single detected quality defect returned by an audit cycle.
 */
data class AuditIssueReport(
    val issueKey: String,
    val type: AuditIssueType,
    val trackId: Int?,
    val expectedBounds: NormRect?,
    val actualBounds: NormRect?,
    val coverageRatio: Float,
    val centerDrift: Float,
    val detail: String
)

/**
 * Prioritized repair instruction sent asynchronously back to the blur pipeline.
 */
data class AuditRepairCommand(
    val issueKey: String,
    val type: AuditIssueType,
    val action: AuditRepairAction,
    val trackId: Int?,
    val targetBounds: NormRect?,
    val preserveCurrentActiveLayer: Boolean,
    val requireStandbyReadyBeforeSwap: Boolean,
    val issuedAtMs: Long,
    val attemptNumber: Int,
    val reason: String
)

/**
 * Complete result of one independent audit + post-repair verification cycle.
 */
data class AuditCycleResult(
    val auditedAtMs: Long,
    val independentFacesSpotted: Int,
    val issues: List<AuditIssueReport>,
    val repairCommands: List<AuditRepairCommand>,
    val verifiedFixedIssueKeys: List<String>,
    val pendingVerificationCount: Int,
    val isHealthy: Boolean
)

/**
 * Read-only runtime telemetry snapshot from [BlurQualityAuditAgent].
 */
data class BlurAuditTelemetry(
    val totalCycles: Long = 0L,
    val totalIssuesDetected: Long = 0L,
    val totalRepairCommandsIssued: Long = 0L,
    val totalVerifiedFixes: Long = 0L,
    val totalDroppedStaleSnapshots: Long = 0L,
    val activePendingRepairs: Int = 0,
    val lastCycleMs: Long = 0L,
    val lastHealthy: Boolean = true
)

/**
 * Independent second AI agent dedicated exclusively to continuous blur-quality auditing,
 * Layer A/B double-buffer health monitoring, defect detection, prioritized self-healing
 * repair signaling, and post-repair re-verification.
 *
 * Design guarantees:
 * - Decoupled from `PersonDetectorEngine` and `FocusedGenderBlurEngine`.
 * - Non-blocking lock-free snapshots + `Channel.CONFLATED` so video/blur never stutters.
 * - Continuity first: NEVER instructs hiding an active layer before its standby is verified READY.
 * - Battery/memory aware: adaptive cadence (faster when moving or verifying a repair, slower when static).
 */
class BlurQualityAuditAgent(
    private val independentSpotter: IndependentFaceSpotter = MlKitIndependentFaceSpotter(),
    private val ownsSpotter: Boolean = true,
    private val minCoverageRatio: Float = DEFAULT_MIN_COVERAGE_RATIO,
    private val maxCenterDrift: Float = DEFAULT_MAX_CENTER_DRIFT,
    private val maxStaticJitterDelta: Float = DEFAULT_STATIC_JITTER_DELTA,
    private val maxBlurUpdateDelayMs: Long = DEFAULT_MAX_UPDATE_DELAY_MS,
    private val maxStandbyStallMs: Long = DEFAULT_MAX_STANDBY_STALL_MS,
    private val repairCooldownMs: Long = DEFAULT_REPAIR_COOLDOWN_MS,
    private val onRepairCommands: ((List<AuditRepairCommand>) -> Unit)? = null
) : AutoCloseable {

    private data class PendingVerification(
        val issueKey: String,
        val type: AuditIssueType,
        val trackId: Int?,
        val targetBounds: NormRect?,
        val issuedAtMs: Long,
        val attemptCount: Int
    )

    private data class TrackMotionMemory(
        val lastBounds: NormRect,
        val lastTimestampMs: Long
    )

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var snapshotChannel: Channel<AuditFrameSnapshot> = createConflatedChannel()
    @Volatile
    private var workerJob: Job? = null
    @Volatile
    private var isClosed = false
    private val isAuditingNow = AtomicBoolean(false)

    private val pendingVerifications = ConcurrentHashMap<String, PendingVerification>()
    private val lastRepairSentAtMs = ConcurrentHashMap<String, Long>()
    private val trackMotionMemory = ConcurrentHashMap<Int, TrackMotionMemory>()
    private val lastSpottedFacesRef = java.util.concurrent.atomic.AtomicReference<List<IndependentFaceSpot>>(emptyList())

    private val totalCycles = AtomicLong(0L)
    private val totalIssues = AtomicLong(0L)
    private val totalRepairs = AtomicLong(0L)
    private val totalVerifiedFixes = AtomicLong(0L)
    private val totalDroppedSnapshots = AtomicLong(0L)
    private val lastCycleAtMs = AtomicLong(0L)
    private val lastAuditSubmittedAtMs = AtomicLong(0L)
    @Volatile
    private var lastHealthyState = true

    private fun createConflatedChannel(): Channel<AuditFrameSnapshot> = Channel(
        capacity = Channel.CONFLATED,
        onUndeliveredElement = { dropped ->
            totalDroppedSnapshots.incrementAndGet()
            if (dropped.ownsBitmap) {
                dropped.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            }
        }
    )

    /**
     * Starts the background conflated audit worker if not already running.
     */
    fun start() {
        if (isClosed || workerJob?.isActive == true) return
        synchronized(this) {
            if (isClosed || workerJob?.isActive == true) return
            if (snapshotChannel.isClosedForSend) {
                snapshotChannel = createConflatedChannel()
            }
            workerJob = scope.launch {
                for (snapshot in snapshotChannel) {
                    isAuditingNow.set(true)
                    try {
                        val result = auditSnapshot(snapshot)
                        if (result.repairCommands.isNotEmpty()) {
                            onRepairCommands?.invoke(result.repairCommands)
                        }
                    } catch (_: Throwable) {
                        // Never allow an audit error to disrupt primary blur continuity.
                    } finally {
                        if (snapshot.ownsBitmap) {
                            snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
                        }
                        isAuditingNow.set(false)
                    }
                }
            }
        }
    }

    /**
     * Fast pre-check so callers avoid downscaling/copying a Bitmap when the adaptive cadence skips this frame.
     */
    fun shouldAcceptSnapshot(timestampMs: Long, isStaticScene: Boolean): Boolean {
        if (isClosed || workerJob?.isActive != true) return false
        val minIntervalMs = resolveAdaptiveIntervalMs(
            isStaticScene = isStaticScene,
            hasPendingRepairs = pendingVerifications.isNotEmpty()
        )
        val prevSubmitted = lastAuditSubmittedAtMs.get()
        return prevSubmitted == 0L || (timestampMs - prevSubmitted) >= minIntervalMs
    }

    /**
     * Non-blocking snapshot submission with adaptive battery-friendly throttling.
     * Drops stale frames automatically via `Channel.CONFLATED`.
     */
    fun submitSnapshot(snapshot: AuditFrameSnapshot): Boolean {
        if (isClosed || workerJob?.isActive != true) {
            if (snapshot.ownsBitmap) {
                snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            }
            return false
        }
        val minIntervalMs = resolveAdaptiveIntervalMs(
            isStaticScene = snapshot.isStaticScene,
            hasPendingRepairs = pendingVerifications.isNotEmpty()
        )
        val prevSubmitted = lastAuditSubmittedAtMs.get()
        if (prevSubmitted > 0L && (snapshot.timestampMs - prevSubmitted) < minIntervalMs) {
            if (snapshot.ownsBitmap) {
                snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            }
            return false
        }
        lastAuditSubmittedAtMs.set(snapshot.timestampMs)
        val offered = snapshotChannel.trySend(snapshot).isSuccess
        if (!offered && snapshot.ownsBitmap) {
            snapshot.frameBitmap?.let { if (!it.isRecycled) it.recycle() }
        }
        return offered
    }

    /**
     * Performs a complete independent audit + post-repair verification pass on [snapshot].
     * Safe to call directly in deterministic Robolectric/unit tests.
     */
    suspend fun auditSnapshot(snapshot: AuditFrameSnapshot): AuditCycleResult {
        val nowMs = snapshot.timestampMs
        val spottedFaces = if (snapshot.frameBitmap != null && !snapshot.frameBitmap.isRecycled) {
            runCatching { independentSpotter.spotFaces(snapshot.frameBitmap) }
                .getOrDefault(emptyList())
        } else {
            emptyList()
        }
        return evaluate(snapshot = snapshot, spottedFaces = spottedFaces, nowMs = nowMs)
    }

    /**
     * Core deterministic verification logic comparing independent spotted faces,
     * active blur masks, and per-face Layer A/B double-buffer health snapshots.
     */
    internal fun evaluate(
        snapshot: AuditFrameSnapshot,
        spottedFaces: List<IndependentFaceSpot>,
        nowMs: Long = snapshot.timestampMs
    ): AuditCycleResult {
        val issues = ArrayList<AuditIssueReport>()
        val commands = ArrayList<AuditRepairCommand>()
        val prevSpotted = lastSpottedFacesRef.get()
        if (spottedFaces.isNotEmpty()) {
            lastSpottedFacesRef.set(spottedFaces)
        } else if (snapshot.primaryDetectorFoundCount == 0 && snapshot.bufferHealth.isEmpty()) {
            lastSpottedFacesRef.set(emptyList())
        }

        // 1. Check Layer A / Layer B double-buffer health independently for EVERY face.
        for (health in snapshot.bufferHealth) {
            val tid = health.trackId

            // 1a. Both Layer A and Layer B marked ACTIVE simultaneously (risk of double-blur stacking/conflict).
            if (health.bothLayersActiveAnomaly) {
                val key = "dual_active_$tid"
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.DUAL_ACTIVE_LAYERS_ANOMALY,
                        trackId = tid,
                        expectedBounds = health.activeBounds,
                        actualBounds = health.standbyBounds,
                        coverageRatio = 1f,
                        centerDrift = 0f,
                        detail = "Both LAYER_A and LAYER_B are ACTIVE simultaneously on track=$tid"
                    )
                )
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.DUAL_ACTIVE_LAYERS_ANOMALY,
                    action = if (health.standbyReady) {
                        AuditRepairAction.FORCE_SAFE_LAYER_SWAP
                    } else {
                        AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE
                    },
                    trackId = tid,
                    targetBounds = health.activeBounds ?: health.standbyBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Resolve dual-active layer anomaly atomically without exposing face"
                )
            }

            // 1b. Active layer disappeared / became non-displayable while track is still alive.
            if (!health.activeDisplayable) {
                val key = "missing_active_$tid"
                val fallbackBounds = health.standbyBounds ?: health.activeBounds ?: trackMotionMemory[tid]?.lastBounds
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.BLUR_INTERRUPTED_OR_MISSING,
                        trackId = tid,
                        expectedBounds = fallbackBounds,
                        actualBounds = null,
                        coverageRatio = 0f,
                        centerDrift = 1f,
                        detail = "Active blur layer missing/non-displayable for track=$tid (standbyReady=${health.standbyReady})"
                    )
                )
                // Always prefer safe swap if standby is READY; otherwise hold/reblur immediately.
                val repairAction = if (health.standbyReady) {
                    AuditRepairAction.FORCE_SAFE_LAYER_SWAP
                } else {
                    AuditRepairAction.REBLUR_UNCOVERED_FACE
                }
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.BLUR_INTERRUPTED_OR_MISSING,
                    action = repairAction,
                    trackId = tid,
                    targetBounds = fallbackBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = health.standbyReady,
                    nowMs = nowMs,
                    reason = "Restore uninterrupted blur immediately for track=$tid"
                )
            }

            // 1c. Layer A <-> B swap stall (standby READY or PREPARING too long without completing handoff).
            val standbyUpdatedMs = health.standbyUpdatedAtMs
            val standbyStallMs = if (standbyUpdatedMs > 0L) (nowMs - standbyUpdatedMs).coerceAtLeast(0L) else 0L
            if ((health.standbyReady || health.standbyPhase == FaceLayerPhase.READY) &&
                standbyStallMs >= maxStandbyStallMs
            ) {
                val key = "swap_stall_$tid"
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.LAYER_SWAP_STALLED,
                        trackId = tid,
                        expectedBounds = health.standbyBounds ?: health.activeBounds,
                        actualBounds = health.activeBounds,
                        coverageRatio = 1f,
                        centerDrift = 0f,
                        detail = "Standby layer stayed READY for ${standbyStallMs}ms without swapping on track=$tid"
                    )
                )
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.LAYER_SWAP_STALLED,
                    action = AuditRepairAction.FORCE_SAFE_LAYER_SWAP,
                    trackId = tid,
                    targetBounds = health.standbyBounds ?: health.activeBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Complete delayed atomic A/B swap while preserving active blur until ready"
                )
            } else if (health.standbyPhase == FaceLayerPhase.PREPARING && standbyStallMs >= maxBlurUpdateDelayMs) {
                val key = "prep_delay_$tid"
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.BLUR_UPDATE_DELAYED,
                        trackId = tid,
                        expectedBounds = health.standbyBounds ?: health.activeBounds,
                        actualBounds = health.activeBounds,
                        coverageRatio = 1f,
                        centerDrift = 0f,
                        detail = "Standby layer stuck PREPARING for ${standbyStallMs}ms on track=$tid"
                    )
                )
                // NEVER hide active layer while standby is still PREPARING!
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.BLUR_UPDATE_DELAYED,
                    action = AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE,
                    trackId = tid,
                    targetBounds = health.activeBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Keep current active layer visible until delayed standby finishes preparing"
                )
            }

            // 1d. Update delay while track is still being refreshed/seen.
            val activeAgeMs = if (health.activeUpdatedAtMs > 0L) (nowMs - health.activeUpdatedAtMs).coerceAtLeast(0L) else 0L
            if (health.activeDisplayable &&
                activeAgeMs >= maxBlurUpdateDelayMs &&
                !snapshot.isStaticScene
            ) {
                val key = "update_delay_$tid"
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.BLUR_UPDATE_DELAYED,
                        trackId = tid,
                        expectedBounds = health.activeBounds,
                        actualBounds = health.activeBounds,
                        coverageRatio = 1f,
                        centerDrift = 0f,
                        detail = "Active layer stale for ${activeAgeMs}ms during live motion on track=$tid"
                    )
                )
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.BLUR_UPDATE_DELAYED,
                    action = AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION,
                    trackId = tid,
                    targetBounds = health.activeBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Refresh delayed mask while holding active blur layer"
                )
            }

            // 1e. Static-scene jitter detection (mask shifts while scene & face are stopped).
            val curBounds = health.activeBounds
            if (curBounds != null) {
                val prevMem = trackMotionMemory[tid]
                if (snapshot.isStaticScene && prevMem != null) {
                    val jitter = centerDistance(prevMem.lastBounds, curBounds)
                    if (jitter > maxStaticJitterDelta) {
                        val key = "static_jitter_$tid"
                        issues.add(
                            AuditIssueReport(
                                issueKey = key,
                                type = AuditIssueType.MASK_STATIC_JITTER,
                                trackId = tid,
                                expectedBounds = prevMem.lastBounds,
                                actualBounds = curBounds,
                                coverageRatio = coverageOfTargetByMask(prevMem.lastBounds, curBounds),
                                centerDrift = jitter,
                                detail = "Mask jitter=$jitter detected on static scene for track=$tid"
                            )
                        )
                        maybeEmitRepair(
                            commands = commands,
                            issueKey = key,
                            type = AuditIssueType.MASK_STATIC_JITTER,
                            action = AuditRepairAction.FREEZE_STATIC_MASK,
                            trackId = tid,
                            targetBounds = prevMem.lastBounds,
                            preserveCurrentActive = true,
                            requireStandbyReady = true,
                            nowMs = nowMs,
                            reason = "Freeze mask coordinates to eliminate jitter on stationary face"
                        )
                    }
                }
                trackMotionMemory[tid] = TrackMotionMemory(lastBounds = curBounds, lastTimestampMs = nowMs)
            }
        }

        // 2. Verify independent spotted faces against active blur masks.
        val allMasks = buildList {
            addAll(snapshot.activeMasks)
            for (h in snapshot.bufferHealth) {
                if (h.activeDisplayable && h.activeBounds != null) {
                    add(h.activeBounds)
                }
            }
        }

        val detectorFailedWithLiveTargets = snapshot.primaryDetectorFoundCount == 0 &&
            (spottedFaces.isNotEmpty() || snapshot.bufferHealth.any { it.activeDisplayable })

        if (detectorFailedWithLiveTargets && snapshot.bufferHealth.isNotEmpty()) {
            val key = "detector_fail_hold"
            issues.add(
                AuditIssueReport(
                    issueKey = key,
                    type = AuditIssueType.DETECTOR_FAILURE_HOLD,
                    trackId = null,
                    expectedBounds = spottedFaces.firstOrNull()?.normBounds ?: snapshot.bufferHealth.firstOrNull()?.activeBounds,
                    actualBounds = snapshot.bufferHealth.firstOrNull()?.activeBounds,
                    coverageRatio = if (allMasks.isNotEmpty()) 1f else 0f,
                    centerDrift = 0f,
                    detail = "Primary detector returned 0 while independent spotter=${spottedFaces.size} / heldTracks=${snapshot.bufferHealth.size}"
                )
            )
            maybeEmitRepair(
                commands = commands,
                issueKey = key,
                type = AuditIssueType.DETECTOR_FAILURE_HOLD,
                action = AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE,
                trackId = null,
                targetBounds = null,
                preserveCurrentActive = true,
                requireStandbyReady = true,
                nowMs = nowMs,
                reason = "Hold active blur layers and trigger re-acquisition during primary detector miss"
            )
            maybeEmitRepair(
                commands = commands,
                issueKey = "detector_fail_reacquire",
                type = AuditIssueType.DETECTOR_FAILURE_HOLD,
                action = AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION,
                trackId = null,
                targetBounds = spottedFaces.firstOrNull()?.normBounds,
                preserveCurrentActive = true,
                requireStandbyReady = true,
                nowMs = nowMs,
                reason = "Re-acquire missed face(s) immediately"
            )
        }

        for (spot in spottedFaces) {
            val bestMask = allMasks.maxByOrNull { coverageOfTargetByMask(spot.normBounds, it) }
            val bestCoverage = if (bestMask != null) coverageOfTargetByMask(spot.normBounds, bestMask) else 0f
            val bestDrift = if (bestMask != null) centerDistance(spot.normBounds, bestMask) else 1f

            // Determine whether this spotted face is a tracked/expected target:
            // - In ALL mode, every spotted face MUST be covered.
            // - In gender-filtered modes, any face matching a known mask, previously covered region,
            //   or existing track buffer must stay covered (prevents unblurring selected faces while
            //   avoiding false-positive blurring of intentionally excluded opposite-gender faces).
            val matchesActiveTrack = bestMask != null && (bestCoverage >= 0.12f || bestDrift <= 0.22f)
            val matchesPreviouslyCovered = prevSpotted.any { prev ->
                iou(prev.normBounds, spot.normBounds) >= 0.25f &&
                    allMasks.any { m -> coverageOfTargetByMask(prev.normBounds, m) >= 0.35f }
            }
            val matchesHeldBuffer = snapshot.bufferHealth.any { h ->
                val b = h.activeBounds ?: h.standbyBounds
                b != null && (iou(b, spot.normBounds) >= 0.12f || centerDistance(b, spot.normBounds) <= 0.22f)
            }
            val isExpectedTarget = snapshot.strictFilterAllTargetsMode ||
                matchesActiveTrack ||
                matchesPreviouslyCovered ||
                matchesHeldBuffer

            if (!isExpectedTarget) continue

            val matchedTrackId = snapshot.bufferHealth.firstOrNull { h ->
                val b = h.activeBounds ?: h.standbyBounds
                b != null && (iou(b, spot.normBounds) >= 0.12f || centerDistance(b, spot.normBounds) <= 0.22f)
            }?.trackId

            if (bestMask == null || bestCoverage < 0.20f) {
                val key = "uncovered_${matchedTrackId ?: spot.spotId}"
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.UNBLURRED_TARGET_FACE,
                        trackId = matchedTrackId ?: spot.spotId,
                        expectedBounds = spot.normBounds,
                        actualBounds = bestMask,
                        coverageRatio = bestCoverage,
                        centerDrift = bestDrift,
                        detail = "Independent verifier found uncovered target face (coverage=${(bestCoverage * 100).toInt()}%)"
                    )
                )
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.UNBLURRED_TARGET_FACE,
                    action = AuditRepairAction.REBLUR_UNCOVERED_FACE,
                    trackId = matchedTrackId ?: spot.spotId,
                    targetBounds = spot.normBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = false,
                    nowMs = nowMs,
                    reason = "Target face exposed; apply emergency blur mask immediately"
                )
            } else if (bestCoverage < minCoverageRatio || bestDrift > maxCenterDrift) {
                val key = "drift_${matchedTrackId ?: spot.spotId}"
                issues.add(
                    AuditIssueReport(
                        issueKey = key,
                        type = AuditIssueType.MASK_POSITION_DRIFT,
                        trackId = matchedTrackId ?: spot.spotId,
                        expectedBounds = spot.normBounds,
                        actualBounds = bestMask,
                        coverageRatio = bestCoverage,
                        centerDrift = bestDrift,
                        detail = "Mask drifted from target face (coverage=${(bestCoverage * 100).toInt()}%, drift=$bestDrift)"
                    )
                )
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = AuditIssueType.MASK_POSITION_DRIFT,
                    action = AuditRepairAction.FORCE_UPDATE_MASK_POSITION,
                    trackId = matchedTrackId ?: spot.spotId,
                    targetBounds = spot.normBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = true,
                    nowMs = nowMs,
                    reason = "Re-center mask onto verified moving face without hiding current layer"
                )
            }
        }

        // 3. Post-repair re-verification: confirm previously issued fixes actually resolved the issue!
        val currentIssueKeys = issues.asSequence().map { it.issueKey }.toSet()
        val verifiedFixedKeys = ArrayList<String>()
        for ((key, pending) in pendingVerifications.entries) {
            if (key !in currentIssueKeys) {
                pendingVerifications.remove(key, pending)
                verifiedFixedKeys.add(key)
                totalVerifiedFixes.incrementAndGet()
            } else if ((nowMs - pending.issuedAtMs) >= repairCooldownMs * 2L && pending.attemptCount < MAX_REPAIR_ATTEMPTS) {
                // Issue persisted after repair -> re-issue escalated repair signal.
                maybeEmitRepair(
                    commands = commands,
                    issueKey = key,
                    type = pending.type,
                    action = escalateAction(pending.type),
                    trackId = pending.trackId,
                    targetBounds = pending.targetBounds,
                    preserveCurrentActive = true,
                    requireStandbyReady = pending.type != AuditIssueType.UNBLURRED_TARGET_FACE,
                    nowMs = nowMs,
                    reason = "Post-repair re-verification failed; escalating repair attempt #${pending.attemptCount + 1}"
                )
            }
        }

        // Evict stale track motion memory entries for departed tracks.
        val liveBufferIds = snapshot.bufferHealth.asSequence().map { it.trackId }.toSet()
        for ((tid, mem) in trackMotionMemory.entries) {
            if (tid !in liveBufferIds && (nowMs - mem.lastTimestampMs) > TRACK_MEMORY_TTL_MS) {
                trackMotionMemory.remove(tid, mem)
            }
        }

        commands.sortByDescending { it.action.priority }
        totalCycles.incrementAndGet()
        totalIssues.addAndGet(issues.size.toLong())
        totalRepairs.addAndGet(commands.size.toLong())
        lastCycleAtMs.set(nowMs)
        val healthy = issues.isEmpty()
        lastHealthyState = healthy

        return AuditCycleResult(
            auditedAtMs = nowMs,
            independentFacesSpotted = spottedFaces.size,
            issues = issues,
            repairCommands = commands,
            verifiedFixedIssueKeys = verifiedFixedKeys,
            pendingVerificationCount = pendingVerifications.size,
            isHealthy = healthy
        )
    }

    fun telemetry(): BlurAuditTelemetry = BlurAuditTelemetry(
        totalCycles = totalCycles.get(),
        totalIssuesDetected = totalIssues.get(),
        totalRepairCommandsIssued = totalRepairs.get(),
        totalVerifiedFixes = totalVerifiedFixes.get(),
        totalDroppedStaleSnapshots = totalDroppedSnapshots.get(),
        activePendingRepairs = pendingVerifications.size,
        lastCycleMs = lastCycleAtMs.get(),
        lastHealthy = lastHealthyState
    )

    fun reset() {
        pendingVerifications.clear()
        lastRepairSentAtMs.clear()
        trackMotionMemory.clear()
        lastSpottedFacesRef.set(emptyList())
        lastAuditSubmittedAtMs.set(0L)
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

    private fun maybeEmitRepair(
        commands: MutableList<AuditRepairCommand>,
        issueKey: String,
        type: AuditIssueType,
        action: AuditRepairAction,
        trackId: Int?,
        targetBounds: NormRect?,
        preserveCurrentActive: Boolean,
        requireStandbyReady: Boolean,
        nowMs: Long,
        reason: String
    ) {
        val lastSent = lastRepairSentAtMs[issueKey] ?: 0L
        if (lastSent > 0L && (nowMs - lastSent) < repairCooldownMs) {
            return
        }
        val prevPending = pendingVerifications[issueKey]
        val attempt = (prevPending?.attemptCount ?: 0) + 1
        lastRepairSentAtMs[issueKey] = nowMs
        pendingVerifications[issueKey] = PendingVerification(
            issueKey = issueKey,
            type = type,
            trackId = trackId,
            targetBounds = targetBounds,
            issuedAtMs = nowMs,
            attemptCount = attempt
        )
        commands.add(
            AuditRepairCommand(
                issueKey = issueKey,
                type = type,
                action = action,
                trackId = trackId,
                targetBounds = targetBounds,
                preserveCurrentActiveLayer = preserveCurrentActive,
                requireStandbyReadyBeforeSwap = requireStandbyReady,
                issuedAtMs = nowMs,
                attemptNumber = attempt,
                reason = reason
            )
        )
    }

    private fun escalateAction(type: AuditIssueType): AuditRepairAction = when (type) {
        AuditIssueType.UNBLURRED_TARGET_FACE,
        AuditIssueType.BLUR_INTERRUPTED_OR_MISSING -> AuditRepairAction.REBLUR_UNCOVERED_FACE
        AuditIssueType.MASK_POSITION_DRIFT -> AuditRepairAction.FORCE_UPDATE_MASK_POSITION
        AuditIssueType.LAYER_SWAP_STALLED,
        AuditIssueType.DUAL_ACTIVE_LAYERS_ANOMALY -> AuditRepairAction.FORCE_SAFE_LAYER_SWAP
        AuditIssueType.BLUR_UPDATE_DELAYED,
        AuditIssueType.DETECTOR_FAILURE_HOLD -> AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION
        AuditIssueType.MASK_STATIC_JITTER -> AuditRepairAction.FREEZE_STATIC_MASK
    }

    companion object {
        const val DEFAULT_MIN_COVERAGE_RATIO = 0.72f
        const val DEFAULT_MAX_CENTER_DRIFT = 0.08f
        const val DEFAULT_STATIC_JITTER_DELTA = 0.015f
        const val DEFAULT_MAX_UPDATE_DELAY_MS = 450L
        const val DEFAULT_MAX_STANDBY_STALL_MS = 180L
        const val DEFAULT_REPAIR_COOLDOWN_MS = 90L

        const val STATIC_AUDIT_INTERVAL_MS = 260L
        const val MOVING_AUDIT_INTERVAL_MS = 120L
        const val REPAIR_VERIFY_INTERVAL_MS = 60L

        private const val MAX_REPAIR_ATTEMPTS = 5
        private const val TRACK_MEMORY_TTL_MS = 10_000L

        fun resolveAdaptiveIntervalMs(isStaticScene: Boolean, hasPendingRepairs: Boolean): Long = when {
            hasPendingRepairs -> REPAIR_VERIFY_INTERVAL_MS
            isStaticScene -> STATIC_AUDIT_INTERVAL_MS
            else -> MOVING_AUDIT_INTERVAL_MS
        }

        /**
         * Fraction of [target] area covered by [mask] (`[0f..1f]`).
         */
        fun coverageOfTargetByMask(target: NormRect, mask: NormRect): Float {
            val l = max(target.left, mask.left)
            val t = max(target.top, mask.top)
            val r = min(target.right, mask.right)
            val b = min(target.bottom, mask.bottom)
            if (r <= l || b <= t) return 0f
            val inter = (r - l) * (b - t)
            val targetArea = (target.width * target.height).coerceAtLeast(1e-6f)
            return (inter / targetArea).coerceIn(0f, 1f)
        }

        fun iou(a: NormRect, b: NormRect): Float {
            val l = max(a.left, b.left)
            val t = max(a.top, b.top)
            val r = min(a.right, b.right)
            val bot = min(a.bottom, b.bottom)
            if (r <= l || bot <= t) return 0f
            val inter = (r - l) * (bot - t)
            val areaA = (a.width * a.height).coerceAtLeast(0f)
            val areaB = (b.width * b.height).coerceAtLeast(0f)
            val union = (areaA + areaB - inter).coerceAtLeast(1e-6f)
            return (inter / union).coerceIn(0f, 1f)
        }

        fun centerDistance(a: NormRect, b: NormRect): Float = hypot(
            (a.centerX - b.centerX).toDouble(),
            (a.centerY - b.centerY).toDouble()
        ).toFloat()
    }
}
