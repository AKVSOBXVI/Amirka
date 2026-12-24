package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import com.example.BuildConfig
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFeatureDecision
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFeatureInput
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.LimbBlurRegion
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TrackMatchState
import com.example.domain.model.toAndroid
import com.example.domain.model.toShared
import com.example.shared.SharedGenderHysteresis
import com.example.shared.SharedGenderTrackState
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseDetector
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.Segmenter
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class TrackedGenderState(
    val emaFemaleConf: Float,
    val latchedGender: DetectedGender,
    val hasReliableScore: Boolean,
    val confirmedFrames: Int = 0,
    val lastClassifiedAtMs: Long = 0L,
    val recentVotes: List<DetectedGender> = emptyList(),
    val firstSeenAtMs: Long = lastClassifiedAtMs,
    val isIdentityLocked: Boolean = false,
    val unifiedTrackId: Int? = null,
    val isLikelyJuvenile: Boolean = false,
    val audioConfirmedMatch: Boolean = false
)

class PersonDetectorEngine(
    context: Context? = null,
    private val genderClassifier: GenderClassifier? = context?.applicationContext?.let {
        LiteRtGenderClassifier(it)
    },
    private val subjectSpeciesFilter: SubjectSpeciesFilter? = context?.applicationContext?.let {
        AnimalExclusionFilter(it)
    }
) {

    private val appContext: Context? = context?.applicationContext
    val focusedGenderBlurEngine: FocusedGenderBlurEngine = FocusedGenderBlurEngine(
        context = null,
        genderClassifier = genderClassifier,
        ownsClassifier = false,
        subjectSpeciesFilter = subjectSpeciesFilter,
        ownsSpeciesFilter = false
    )
    @Volatile var lastFocusedBlurMasks: List<com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurMask> = emptyList()
        private set

    @Volatile private var singleSegInitialized = false
    @Volatile private var streamSegInitialized = false
    @Volatile private var fastBoxFaceInitialized = false
    @Volatile private var fastEyeFaceInitialized = false
    @Volatile private var streamFaceInitialized = false
    @Volatile private var accurateFaceInitialized = false
    @Volatile private var singlePoseInitialized = false

    private data class SpatialTrackSnapshot(
        val normCenterX: Float,
        val normCenterY: Float,
        val normWidth: Float,
        val normHeight: Float,
        val isHuman: Boolean?,
        val genderState: TrackedGenderState?,
        val timestampMs: Long
    )

    private val genderTrackStates = object : LinkedHashMap<Int, TrackedGenderState>(160, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, TrackedGenderState>?): Boolean = size > 160
    }
    private val faceHumanCache = object : LinkedHashMap<Int, Boolean>(160, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Boolean>?): Boolean = size > 160
    }
    private val faceAuxBiasCache = object : LinkedHashMap<Int, Float>(160, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Float>?): Boolean = size > 160
    }
    private val faceBeardScoreCache = object : LinkedHashMap<Int, Float>(160, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Float>?): Boolean = size > 160
    }
    private val faceRevealingCache = object : LinkedHashMap<Int, Boolean>(160, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Boolean>?): Boolean = size > 160
    }
    private fun getCachedGenderState(trackId: Int?): TrackedGenderState? =
        trackId?.let { synchronized(genderTrackStates) { genderTrackStates[it] } }

    private fun putCachedGenderState(trackId: Int, state: TrackedGenderState) {
        synchronized(genderTrackStates) { genderTrackStates[trackId] = state }
    }

    private fun getCachedHuman(trackId: Int?): Boolean? =
        trackId?.let { synchronized(faceHumanCache) { faceHumanCache[it] } }

    private fun putCachedHuman(trackId: Int, isHuman: Boolean) {
        synchronized(faceHumanCache) { faceHumanCache[trackId] = isHuman }
    }

    private fun getCachedAuxBias(trackId: Int?): Float =
        trackId?.let { synchronized(faceAuxBiasCache) { faceAuxBiasCache[it] } } ?: 0f

    private fun putCachedAuxBias(trackId: Int, auxBias: Float) {
        synchronized(faceAuxBiasCache) { faceAuxBiasCache[trackId] = auxBias }
    }

    private fun getCachedBeardScore(trackId: Int?): Float =
        trackId?.let { synchronized(faceBeardScoreCache) { faceBeardScoreCache[it] } } ?: 0f

    private fun putCachedBeardScore(trackId: Int, score: Float) {
        synchronized(faceBeardScoreCache) { faceBeardScoreCache[trackId] = score }
    }

    private fun getCachedRevealing(trackId: Int?): Boolean =
        trackId?.let { synchronized(faceRevealingCache) { faceRevealingCache[it] } } == true

    private fun putCachedRevealing(trackId: Int, revealing: Boolean) {
        synchronized(faceRevealingCache) { faceRevealingCache[trackId] = revealing }
    }

    private val recentSpatialStates = ArrayDeque<SpatialTrackSnapshot>(96)
    private var streamScanSeq = 0
    private data class LockedFilterEntry(
        val trackId: Int,
        val normBounds: RectF,
        val lastSeenMs: Long,
        val sessionLocked: Boolean = false
    )

    private val scopedAudioMemory = ScopedAudioConfirmationMemory(SESSION_LOCK_MAX_IDLE_MS)
    private val unifiedAuditEngine = UnifiedAuditEngine(
        gracePeriodMs = 2600L,
        motionAlpha = 0.88f,
        lookaheadSec = 0.032f
    )
    private val lockedFilterTracks = LinkedHashMap<Int, LockedFilterEntry>()
    @Volatile private var lockedFilterTrackId: Int? = null
    @Volatile private var lockedFilterNormBounds: RectF? = null
    @Volatile private var lockedFilterLastSeenMs: Long = 0L

    private fun pruneExpiredLockedTracks(nowMs: Long) {
        synchronized(lockedFilterTracks) {
            val it = lockedFilterTracks.entries.iterator()
            while (it.hasNext()) {
                val entry = it.next().value
                val maxAge = if (entry.sessionLocked) SESSION_LOCK_MAX_IDLE_MS else PersonMotionTracker.PERSISTENCE_MS
                if ((nowMs - entry.lastSeenMs) > maxAge) {
                    it.remove()
                }
            }
        }
    }

    private fun findMatchingLockedTrack(trackingId: Int?, normRect: RectF, nowMs: Long): LockedFilterEntry? {
        pruneExpiredLockedTracks(nowMs)
        synchronized(lockedFilterTracks) {
            if (trackingId != null) {
                lockedFilterTracks[trackingId]?.let { return it }
            }
            var best: LockedFilterEntry? = null
            var bestDist = Double.MAX_VALUE
            for (entry in lockedFilterTracks.values) {
                val b = entry.normBounds
                val intersects = RectF.intersects(b, normRect)
                val dist = hypot(
                    (b.centerX() - normRect.centerX()).toDouble(),
                    (b.centerY() - normRect.centerY()).toDouble()
                )
                val maxReach = max(0.20, max(b.width(), normRect.width()) * 1.25)
                if ((intersects || dist <= maxReach) && dist < bestDist) {
                    bestDist = dist
                    best = entry
                }
            }
            return best
        }
    }

    private fun recordLockedFilterTrack(
        trackId: Int?,
        normRect: RectF,
        nowMs: Long,
        makePrimary: Boolean = false,
        sessionLocked: Boolean = true
    ) {
        if (trackId != null) {
            synchronized(lockedFilterTracks) {
                val existingLocked = lockedFilterTracks[trackId]?.sessionLocked == true
                lockedFilterTracks[trackId] = LockedFilterEntry(
                    trackId = trackId,
                    normBounds = RectF(normRect),
                    lastSeenMs = nowMs,
                    sessionLocked = existingLocked || sessionLocked
                )
                if (lockedFilterTracks.size > 128) {
                    pruneExpiredLockedTracks(nowMs)
                }
                while (lockedFilterTracks.size > 128) {
                    val oldest = lockedFilterTracks.entries.minByOrNull { it.value.lastSeenMs }?.key ?: break
                    lockedFilterTracks.remove(oldest)
                }
            }
        }
        if (makePrimary ||
            lockedFilterTrackId == null ||
            (nowMs - lockedFilterLastSeenMs) > PersonMotionTracker.PERSISTENCE_MS
        ) {
            lockedFilterTrackId = trackId ?: lockedFilterTrackId
            lockedFilterNormBounds = RectF(normRect)
            lockedFilterLastSeenMs = nowMs
        }
    }

    private fun evictLockedFilterTrack(trackId: Int?) {
        scopedAudioMemory.evictTrack(trackId)
        if (trackId != null) {
            synchronized(lockedFilterTracks) {
                lockedFilterTracks.remove(trackId)
            }
        }
        if (trackId != null && trackId == lockedFilterTrackId) {
            val replacement = synchronized(lockedFilterTracks) {
                lockedFilterTracks.values.maxByOrNull { it.lastSeenMs }
            }
            lockedFilterTrackId = replacement?.trackId
            lockedFilterNormBounds = replacement?.normBounds?.let { RectF(it) }
            lockedFilterLastSeenMs = replacement?.lastSeenMs ?: 0L
        }
    }

    private val singleImageSegmenter: Segmenter by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        singleSegInitialized = true
        val options = SelfieSegmenterOptions.Builder()
            .setDetectorMode(SelfieSegmenterOptions.SINGLE_IMAGE_MODE)
            .enableRawSizeMask()
            .build()
        Segmentation.getClient(options)
    }

    private val streamSegmenter: Segmenter by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        streamSegInitialized = true
        val options = SelfieSegmenterOptions.Builder()
            .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
            .enableRawSizeMask()
            .build()
        Segmentation.getClient(options)
    }

    /**
     * Ultra-fast multi-face box detector for real-time video/Screen Shield without contour head overhead,
     * allowing simultaneous rapid detection of multiple faces (both men and women) on the very first frame.
     */
    private val fastBoxFaceDetector: FaceDetector by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        fastBoxFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(MIN_DETECTION_SCALE)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    /**
     * Fast landmark-only detector for real-time EYES_ONLY strip tracking without contour overhead,
     * keeping horizontal eye coordinates responsive on fast-moving faces.
     */
    private val fastEyeLandmarkDetector: FaceDetector by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        fastEyeFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(MIN_DETECTION_SCALE)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    private val streamFaceDetector: FaceDetector by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        streamFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(MIN_DETECTION_SCALE)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    private val accurateFaceDetector: FaceDetector by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        accurateFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(MIN_DETECTION_SCALE)
            .build()
        FaceDetection.getClient(options)
    }

    private val singleImagePoseDetector: PoseDetector by lazy {
        ensureMlKitAccelerationStoreReady(appContext)
        singlePoseInitialized = true
        val options = PoseDetectorOptions.Builder()
            .setDetectorMode(PoseDetectorOptions.SINGLE_IMAGE_MODE)
            .build()
        PoseDetection.getClient(options)
    }

    @Volatile private var reacquisitionUntilMs: Long = 0L

    fun isReacquisitionSweepActive(nowMs: Long = safeElapsedRealtime()): Boolean =
        reacquisitionUntilMs > 0L && nowMs <= reacquisitionUntilMs

    fun triggerReacquisitionSweep(nowMs: Long = safeElapsedRealtime()) {
        reacquisitionUntilMs = nowMs + REACQUISITION_WINDOW_MS
    }

    fun clearReacquisitionSweep() {
        reacquisitionUntilMs = 0L
    }

    fun getLockedFaceBox(): RectF? = lockedFilterNormBounds?.let { RectF(it) }

    fun getLockedUnifiedTrackId(): Int? = lockedFilterTrackId

    fun resetTrackingState() {
        synchronized(genderTrackStates) { genderTrackStates.clear() }
        synchronized(faceHumanCache) { faceHumanCache.clear() }
        synchronized(faceAuxBiasCache) { faceAuxBiasCache.clear() }
        synchronized(faceBeardScoreCache) { faceBeardScoreCache.clear() }
        synchronized(faceRevealingCache) { faceRevealingCache.clear() }
        synchronized(recentSpatialStates) { recentSpatialStates.clear() }
        synchronized(lockedFilterTracks) { lockedFilterTracks.clear() }
        scopedAudioMemory.clear()
        unifiedAuditEngine.clear()
        streamScanSeq = 0
        lockedFilterTrackId = null
        lockedFilterNormBounds = null
        lockedFilterLastSeenMs = 0L
        triggerReacquisitionSweep()
    }

    suspend fun warmUp(
        target: BlurTarget,
        powerProfile: PowerProfile,
        personFilter: PersonFilter
    ) = withContext(Dispatchers.Default) {
        ensureMlKitAccelerationStoreReady(appContext)
        val dummy = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            val image = InputImage.fromBitmap(dummy, 0)
            coroutineScope {
                val genderJob = async { runCatching { genderClassifier?.warmUp() } }
                // Initialize ML Kit native pipelines sequentially after acceleration storage exists
                // so concurrent first-run C++ initialization never races on proto_data_store files.
                runCatching {
                    selectFaceDetector(target, powerProfile, streamMode = true, personFilter = personFilter)
                        .process(image).awaitResult()
                }
                runCatching { streamSegmenter.process(image).awaitResult() }
                runCatching { singleImageSegmenter.process(image).awaitResult() }
                runCatching { singleImagePoseDetector.process(image).awaitResult() }
                runCatching { subjectSpeciesFilter?.warmUp() }
                genderJob.await()
            }
        } finally {
            dummy.recycle()
        }
    }

    private fun selectFaceDetector(
        target: BlurTarget,
        powerProfile: PowerProfile,
        streamMode: Boolean,
        personFilter: PersonFilter = PersonFilter.WOMEN_AND_MEN,
        facialFeaturesOnly: Boolean = false
    ): FaceDetector = when {
        !streamMode -> accurateFaceDetector
        target == BlurTarget.EYES_ONLY || personFilter != PersonFilter.WOMEN_AND_MEN -> fastEyeLandmarkDetector
        else -> fastBoxFaceDetector
    }

    suspend fun detect(
        bitmap: Bitmap,
        target: BlurTarget,
        powerProfile: PowerProfile,
        streamMode: Boolean = false,
        personFilter: PersonFilter = PersonFilter.WOMEN_AND_MEN,
        silhouetteFallbackWhenNoFaces: Boolean = false,
        occludedNormalizedRegions: List<RectF> = emptyList(),
        aiObservationLevel: AiObservationLevel = AiObservationLevel.HUMAN_PRECISION,
        confidenceThreshold: Float = AppSettings.DEFAULT_CONFIDENCE_THRESHOLD,
        immediateClearOnAbsence: Boolean = true,
        blurLimbHandsArms: Boolean = false,
        blurLimbLegsFeet: Boolean = false,
        facialFeaturesOnly: Boolean = false,
        maxScanDimensionPx: Int? = null,
        audioGenderHint: AudioGenderHint = AudioGenderHint.NONE,
        onProvisionalResult: (suspend (DetectionMaskResult) -> Unit)? = null
    ): DetectionMaskResult = withContext(Dispatchers.Default) {
        val start = SystemClock.elapsedRealtime()
        ensureMlKitAccelerationStoreReady(appContext)

        val (minFemConf, maxFemForMale) = StrictPersonFilterEngine.resolveThresholdsForSettings(
            personFilter = personFilter,
            observationLevel = aiObservationLevel,
            confidenceThreshold = confidenceThreshold
        )
        val highScrutiny = aiObservationLevel != AiObservationLevel.FAST_RESPONSE ||
            personFilter != PersonFilter.WOMEN_AND_MEN

        // Adaptive 224-384px inference cap in streamMode for responsive real-time detection,
        // while keeping returned face/eye/contour coordinates accurately rescaled back to caller bitmap size.
        val (iw, ih) = if (streamMode) {
            val streamCap = (maxScanDimensionPx ?: if (isReacquisitionSweepActive(safeElapsedRealtime())) {
                REACQUISITION_MAX_SIDE_PX
            } else {
                FAST_SCAN_MAX_SIDE_PX
            }).coerceIn(224, 384)
            val srcMax = max(bitmap.width.coerceAtLeast(1), bitmap.height.coerceAtLeast(1))
            if (srcMax <= streamCap) {
                bitmap.width.coerceAtLeast(1) to bitmap.height.coerceAtLeast(1)
            } else {
                val scale = streamCap.toFloat() / srcMax.toFloat()
                max(64, (bitmap.width * scale).roundToInt()) to max(64, (bitmap.height * scale).roundToInt())
            }
        } else {
            computeInferenceDimensions(
                srcW = bitmap.width,
                srcH = bitmap.height,
                powerProfile = powerProfile,
                streamMode = false,
                facialFeaturesOnly = facialFeaturesOnly
            )
        }
        val inferBitmap = if (iw != bitmap.width || ih != bitmap.height) {
            Bitmap.createScaledBitmap(bitmap, iw, ih, true)
        } else {
            bitmap
        }

        val invScaleX = bitmap.width.toFloat() / inferBitmap.width.coerceAtLeast(1).toFloat()
        val invScaleY = bitmap.height.toFloat() / inferBitmap.height.coerceAtLeast(1).toFloat()

        val needSegmentation = target == BlurTarget.FULL_PERSON ||
            target == BlurTarget.PERSONS_AND_FACES

        val faceDetector = selectFaceDetector(
            target = target,
            powerProfile = powerProfile,
            streamMode = streamMode,
            personFilter = personFilter,
            facialFeaturesOnly = facialFeaturesOnly
        )
        val segmenter = if (streamMode) streamSegmenter else singleImageSegmenter

        var rawMaskBitmap: Bitmap? = null
        var rawCoverage = 0
        val acceptedRegions = mutableListOf<DetectedFaceRegion>()
        val rejectedBounds = mutableListOf<RectF>()
        val allHumanFaceRegions = mutableListOf<DetectedFaceRegion>()
        val limbRegions = mutableListOf<LimbBlurRegion>()

        try {
            val inputImage = InputImage.fromBitmap(inferBitmap, 0)
            val (faces, initialSegResult) = coroutineScope {
                val facesJob = async {
                    runCatching { faceDetector.process(inputImage).awaitResult() }.getOrDefault(emptyList())
                }
                val segJob = async {
                    if (needSegmentation) {
                        runCatching { segmenter.process(inputImage).awaitResult() }.getOrNull()
                    } else {
                        null
                    }
                }
                facesJob.await() to segJob.await()
            }

            if (initialSegResult != null) {
                val built = buildPersonMaskBitmap(
                    buffer = initialSegResult.buffer,
                    maskW = initialSegResult.width,
                    maskH = initialSegResult.height,
                    targetW = bitmap.width,
                    targetH = bitmap.height
                )
                rawMaskBitmap = built.first
                rawCoverage = built.second
            }

            suspend fun ensureBodyMaskComputed() {
                if (rawMaskBitmap != null) return
                val seg = runCatching { segmenter.process(inputImage).awaitResult() }.getOrNull() ?: return
                val built = buildPersonMaskBitmap(
                    buffer = seg.buffer,
                    maskW = seg.width,
                    maskH = seg.height,
                    targetW = bitmap.width,
                    targetH = bitmap.height
                )
                rawMaskBitmap = built.first
                rawCoverage = built.second
            }

            val nowMs = safeElapsedRealtime()
            val frameW = bitmap.width.coerceAtLeast(1).toFloat()
            val frameH = bitmap.height.coerceAtLeast(1).toFloat()
            var hasAmbiguousFemaleFallback = false

            val candidates = ArrayList<MappedFaceCandidate>(max(faces.size, 4))
            for (face in faces) {
                val mapped = mapMlKitFace(face, invScaleX, invScaleY, frameW, frameH)
                val coherent = hasCoherentFacialLandmarks(face, mapped, invScaleX, invScaleY)
                candidates.add(
                    MappedFaceCandidate(
                        region = mapped,
                        inferFaceWidthPx = face.boundingBox.width().toFloat(),
                        landmarksCoherent = coherent,
                        featurePointCount = mapped.facialFeaturesContour.size
                    )
                )
            }

            if (streamMode && onProvisionalResult != null) {
                emitFastProvisionalResult(
                    bitmap = bitmap,
                    candidates = candidates,
                    rawMaskBitmap = rawMaskBitmap,
                    rawCoverage = rawCoverage,
                    needSegmentation = needSegmentation,
                    silhouetteFallbackWhenNoFaces = silhouetteFallbackWhenNoFaces,
                    personFilter = personFilter,
                    target = target,
                    minFemConf = minFemConf,
                    maxFemForMale = maxFemForMale,
                    nowMs = nowMs,
                    frameW = frameW,
                    frameH = frameH,
                    startElapsedMs = start,
                    audioGenderHint = audioGenderHint,
                    onProvisionalResult = onProvisionalResult
                )
            }

            val scanSeq = if (streamMode) streamScanSeq++ else 0
            val inReacquisitionSweep = streamMode && isReacquisitionSweepActive(nowMs)
            val shouldRunStreamTilePass = if (!streamMode) {
                facialFeaturesOnly ||
                    target == BlurTarget.EYES_ONLY ||
                    target == BlurTarget.FULL_FACE ||
                    target == BlurTarget.PERSONS_AND_FACES ||
                    candidates.isEmpty()
            } else {
                when {
                    // Empty frame: sweep more aggressively so distant women are caught quickly.
                    candidates.isEmpty() -> inReacquisitionSweep || (scanSeq and 1) == 0
                    // Non-empty frame: still run alternating left/right distant tile scans periodically
                    // so small background women behind a close-up person are NOT skipped.
                    powerProfile != PowerProfile.BATTERY_SAVER ->
                        inReacquisitionSweep || (scanSeq % 2) == 0
                    else -> inReacquisitionSweep || (scanSeq % 4) == 0
                }
            }

            if (shouldRunStreamTilePass) {
                augmentWithDistantMultiScaleFaces(
                    bitmap = bitmap,
                    streamMode = streamMode,
                    powerProfile = powerProfile,
                    observationLevel = aiObservationLevel,
                    candidates = candidates
                )
            }
            if (streamMode &&
                candidates.isEmpty() &&
                occludedNormalizedRegions.isNotEmpty() &&
                (inReacquisitionSweep || (scanSeq and 1) == 0)
            ) {
                augmentOccludedRegionsWithUpscaledFaces(
                    bitmap = bitmap,
                    occludedNormalizedRegions = occludedNormalizedRegions,
                    candidates = candidates
                )
            }
            val needsLandmarkRefinement = if (!streamMode) {
                facialFeaturesOnly ||
                    target == BlurTarget.EYES_ONLY ||
                    target == BlurTarget.FULL_FACE ||
                    target == BlurTarget.PERSONS_AND_FACES ||
                    candidates.isEmpty()
            } else {
                (target == BlurTarget.EYES_ONLY &&
                    candidates.any { c ->
                        c.region.leftEyeCenter == null || c.region.rightEyeCenter == null
                    }) ||
                    (powerProfile != PowerProfile.BATTERY_SAVER &&
                        candidates.any { c -> c.inferFaceWidthPx < 72f })
            }
            if (needsLandmarkRefinement) {
                refineCandidatesWithUpscaledLandmarks(
                    bitmap = bitmap,
                    streamMode = streamMode,
                    powerProfile = powerProfile,
                    candidates = candidates
                )
            }

            var audioBoundInCurrentFrame = false
            for (candidate in candidates) {
                val baseRegion = candidate.region
                val landmarksCoherent = candidate.landmarksCoherent
                val normRect = RectF(
                    (baseRegion.bounds.left / frameW).coerceIn(0f, 1f),
                    (baseRegion.bounds.top / frameH).coerceIn(0f, 1f),
                    (baseRegion.bounds.right / frameW).coerceIn(0f, 1f),
                    (baseRegion.bounds.bottom / frameH).coerceIn(0f, 1f)
                )
                val trackingId = if (streamMode) baseRegion.trackingId else null
                val spatialSeed = if (streamMode) findSpatialSnapshot(normRect, nowMs) else null
                val matchedLockedEntry = if (streamMode && personFilter != PersonFilter.WOMEN_AND_MEN) {
                    findMatchingLockedTrack(trackingId, normRect, nowMs)
                } else {
                    null
                }
                val prevLockedTrackId = matchedLockedEntry?.trackId ?: lockedFilterTrackId
                val prevLockedBounds = matchedLockedEntry?.normBounds ?: lockedFilterNormBounds
                val ownTrackGenderState = if (streamMode) getCachedGenderState(trackingId) else null
                val ownBeardScore = if (streamMode) getCachedBeardScore(trackingId) else 0f
                val ownTrackIsOpposite = ownTrackGenderState != null && when (personFilter) {
                    PersonFilter.WOMEN_ONLY ->
                        ownTrackGenderState.latchedGender == DetectedGender.MALE ||
                            ownTrackGenderState.emaFemaleConf <= maxFemForMale
                    PersonFilter.MEN_ONLY ->
                        ownTrackGenderState.latchedGender == DetectedGender.FEMALE ||
                            ownTrackGenderState.emaFemaleConf >= minFemConf
                    PersonFilter.WOMEN_AND_MEN -> false
                }
                val matchesHardLockById = streamMode &&
                    personFilter != PersonFilter.WOMEN_AND_MEN &&
                    !ownTrackIsOpposite &&
                    trackingId != null &&
                    (matchedLockedEntry?.trackId == trackingId ||
                        (prevLockedTrackId != null && trackingId == prevLockedTrackId))
                val ownTrackHasBeardBlock = personFilter == PersonFilter.WOMEN_ONLY &&
                    ownBeardScore >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK &&
                    (ownTrackGenderState?.emaFemaleConf ?: 0f) < 0.78f
                val matchesHardLockByOverlap = streamMode &&
                    personFilter != PersonFilter.WOMEN_AND_MEN &&
                    !ownTrackIsOpposite &&
                    !ownTrackHasBeardBlock &&
                    ownTrackGenderState == null &&
                    prevLockedBounds != null &&
                    (RectF.intersects(prevLockedBounds, normRect) ||
                        hypot(
                            (prevLockedBounds.centerX() - normRect.centerX()).toDouble(),
                            (prevLockedBounds.centerY() - normRect.centerY()).toDouble()
                        ) <= max(0.14, max(prevLockedBounds.width(), normRect.width()) * 0.95))
                val isHardLockedCandidate = matchesHardLockById || matchesHardLockByOverlap

                val cachedHuman = if (streamMode) {
                    getCachedHuman(trackingId) ?: spatialSeed?.isHuman
                } else {
                    null
                }
                val cachedAuxBias = if (streamMode) getCachedAuxBias(trackingId) else 0f

                val prevGenderState = if (streamMode) {
                    ownTrackGenderState
                        ?: if (ownTrackIsOpposite) null else spatialSeed?.genderState?.takeIf { it.hasReliableScore }
                        ?: if (ownTrackIsOpposite) null else getCachedGenderState(matchedLockedEntry?.trackId)
                        ?: getCachedGenderState(prevLockedTrackId?.takeIf { matchesHardLockByOverlap })
                } else {
                    null
                }

                val hasPartialFaceOcclusion = !landmarksCoherent ||
                    baseRegion.leftEyeCenter == null ||
                    baseRegion.rightEyeCenter == null
                val cropIsOccluded = streamMode && (
                    occludedNormalizedRegions.any { occ ->
                        normRect.centerX() in (occ.left - 0.08f)..(occ.right + 0.08f) &&
                            normRect.centerY() in (occ.top - 0.08f)..(occ.bottom + 0.08f)
                    } || (prevGenderState != null && hasPartialFaceOcclusion)
                )

                val minLockedFrames = if (aiObservationLevel == AiObservationLevel.HUMAN_PRECISION) 3 else 2
                val expectedFilterGender = when (personFilter) {
                    PersonFilter.WOMEN_ONLY -> DetectedGender.FEMALE
                    PersonFilter.MEN_ONLY -> DetectedGender.MALE
                    PersonFilter.WOMEN_AND_MEN -> DetectedGender.UNKNOWN
                }
                val femaleLockFloor = (minFemConf - 0.14f).coerceIn(0.56f, 0.68f)
                val hasVerifiedLockUnderOverlay = prevGenderState != null &&
                    (((prevGenderState.isIdentityLocked || prevGenderState.audioConfirmedMatch) &&
                        prevGenderState.confirmedFrames >= 1 &&
                        prevGenderState.latchedGender == expectedFilterGender) ||
                        (prevGenderState.confirmedFrames >= minLockedFrames &&
                            prevGenderState.latchedGender != DetectedGender.UNKNOWN &&
                            ((personFilter == PersonFilter.WOMEN_ONLY &&
                                prevGenderState.latchedGender == DetectedGender.FEMALE &&
                                prevGenderState.emaFemaleConf >= femaleLockFloor &&
                                prevGenderState.recentVotes.none { it == DetectedGender.MALE }) ||
                                prevGenderState.emaFemaleConf >= maxOf(0.74f, minFemConf) ||
                                prevGenderState.emaFemaleConf <= minOf(0.26f, maxFemForMale))) ||
                        (isHardLockedCandidate && prevGenderState.confirmedFrames >= 1 &&
                            prevGenderState.latchedGender == expectedFilterGender))

                val minVerifyFrames = if (aiObservationLevel == AiObservationLevel.HUMAN_PRECISION) 4 else 3
                val skipLockedReinterrogation =
                    shouldSkipReinterrogationForLockedIdentity(
                        streamMode = streamMode,
                        personFilter = personFilter,
                        cachedHuman = cachedHuman,
                        genderState = prevGenderState,
                        hasVerifiedLockUnderOverlay = hasVerifiedLockUnderOverlay,
                        minLockedFrames = minLockedFrames
                    )
                val refreshIntervalMs = resolveFastTriageRefreshIntervalMs(
                    streamMode = streamMode,
                    aiObservationLevel = aiObservationLevel,
                    genderState = prevGenderState,
                    nowMs = nowMs
                )
                val shouldRunHeavyCropAnalysis = !skipLockedReinterrogation &&
                    !(cropIsOccluded && hasVerifiedLockUnderOverlay) &&
                    (cachedHuman == null ||
                        prevGenderState == null ||
                        prevGenderState.confirmedFrames < minVerifyFrames ||
                        (nowMs - prevGenderState.lastClassifiedAtMs) >= refreshIntervalMs)

                var isHuman = cachedHuman ?: true
                var auxBias = cachedAuxBias
                var nextGenderState: TrackedGenderState? = prevGenderState
                var usedBodyAttireFallback = false
                var regionBeardScore = getCachedBeardScore(trackingId)
                var regionRevealingClothing = getCachedRevealing(trackingId)
                var regionChildScore = if (prevGenderState?.isLikelyJuvenile == true) 0.92f else 0f
                var regionBodyFemaleHint = 0f
                var regionBodyMaleHint = 0f
                var regionShoulderToHip: Float? = null
                var regionVisualStats = CropVisualStats()
                val regionVoiceFemale: Float? = if (audioGenderHint.isFresh(nowMs) && audioGenderHint.type == AudioGenderHintType.LIKELY_FEMALE) audioGenderHint.confidence else null
                val regionVoiceMale: Float? = if (audioGenderHint.isFresh(nowMs) && audioGenderHint.type == AudioGenderHintType.LIKELY_MALE) audioGenderHint.confidence else null

                if (shouldRunHeavyCropAnalysis && (subjectSpeciesFilter != null || genderClassifier != null)) {
                    val crop = extractAlignedFaceCrop(bitmap, baseRegion)
                    if (crop != null) {
                        try {
                            regionVisualStats = estimateCropVisualStats(crop)
                            val shouldRefreshSpeciesOrCue = cachedHuman == null ||
                                (personFilter != PersonFilter.WOMEN_AND_MEN &&
                                    (prevGenderState?.confirmedFrames ?: 0) < minVerifyFrames)
                            val activeSpeciesFilter = if (shouldRefreshSpeciesOrCue) subjectSpeciesFilter else null
                            // Fast-path first sighting: skip multi-TTA scrutiny on frame 1 so triage lands well under 1000ms
                            val effectiveHighScrutiny = if (streamMode && prevGenderState == null) false else highScrutiny
                            val (cropAnalysis, initialGenderPrediction) = coroutineScope {
                                val speciesJob = if (activeSpeciesFilter != null) {
                                    async { activeSpeciesFilter.analyzeSubjectCrop(crop) }
                                } else {
                                    null
                                }
                                val genderJob = if (genderClassifier != null && (cachedHuman == null || cachedHuman)) {
                                    async { genderClassifier.classifyFace(crop, highScrutiny = effectiveHighScrutiny) }
                                } else {
                                    null
                                }
                                speciesJob?.await() to genderJob?.await()
                            }

                            if (cropAnalysis != null) {
                                isHuman = !cropAnalysis.isNonHuman
                                auxBias = cropAnalysis.auxiliaryGenderBias
                                if (cropAnalysis.isRevealingClothing) {
                                    regionRevealingClothing = true
                                }
                                if (streamMode && trackingId != null) {
                                    putCachedHuman(trackingId, isHuman)
                                    putCachedAuxBias(trackingId, auxBias)
                                    if (cropAnalysis.isRevealingClothing) {
                                        putCachedRevealing(trackingId, true)
                                    }
                                }
                            }

                            if (isHuman && initialGenderPrediction != null) {
                                val rawPrediction = initialGenderPrediction
                                var totalBias = auxBias
                                val isAngledOrUnclear = abs(baseRegion.headEulerAngleY) >= 18f ||
                                    rawPrediction.isAmbiguous ||
                                    (!streamMode && (!landmarksCoherent || rawPrediction.femaleConfidence in 0.22f..0.78f))
                                // Supreme universal rule: inspect body attire for underwear/nudity/revealing clothing
                                // BEFORE category filtering across ALL filter modes (MEN / WOMEN / ALL) and BOTH genders.
                                val shouldCheckBodyForRevealing =
                                    !streamMode ||
                                        prevGenderState == null ||
                                        regionRevealingClothing ||
                                        personFilter != PersonFilter.WOMEN_AND_MEN ||
                                        rawPrediction.femaleConfidence >= 0.25f

                                if ((isAngledOrUnclear || shouldCheckBodyForRevealing) && subjectSpeciesFilter != null) {
                                    val bodyCrop = extractBodyCropForFace(bitmap, baseRegion)
                                    if (bodyCrop != null) {
                                        try {
                                            val bodyAnalysis = subjectSpeciesFilter.analyzeBodySubjectCrop(bodyCrop)
                                            val isCloseUpFaceCrop = normRect.width() >= 0.30f ||
                                                normRect.height() >= 0.32f ||
                                                (normRect.width() * normRect.height()) >= 0.11f
                                            val bodySilhouette = if (isCloseUpFaceCrop) {
                                                BodySilhouetteHints()
                                            } else {
                                                estimateBodySilhouetteHints(bodyCrop)
                                            }
                                            regionShoulderToHip = bodySilhouette.shoulderToHipRatio
                                            regionBodyFemaleHint = maxOf(
                                                bodySilhouette.bodyFemaleHint,
                                                bodyAnalysis.auxiliaryGenderBias.coerceAtLeast(0f) * 3.0f
                                            ).coerceIn(0f, 1f)
                                            regionBodyMaleHint = maxOf(
                                                if (isCloseUpFaceCrop) 0f else bodySilhouette.bodyMaleHint,
                                                (-bodyAnalysis.auxiliaryGenderBias).coerceAtLeast(0f) * 3.0f
                                            ).coerceIn(0f, 1f)
                                            if (bodyAnalysis.isNonHuman) {
                                                isHuman = false
                                                if (streamMode && trackingId != null) {
                                                    putCachedHuman(trackingId, false)
                                                }
                                            } else {
                                                if (bodyAnalysis.isRevealingClothing) {
                                                    regionRevealingClothing = true
                                                    if (streamMode && trackingId != null) {
                                                        putCachedRevealing(trackingId, true)
                                                    }
                                                }
                                                if (abs(bodyAnalysis.auxiliaryGenderBias) > 0.001f) {
                                                    totalBias = (totalBias + bodyAnalysis.auxiliaryGenderBias).coerceIn(-0.28f, 0.26f)
                                                    if (bodyAnalysis.auxiliaryGenderBias >= 0.10f) {
                                                        usedBodyAttireFallback = true
                                                    }
                                                }
                                            }
                                        } finally {
                                            bodyCrop.recycle()
                                        }
                                    }
                                }

                                if (isHuman) {
                                    val biasedConf = if (abs(totalBias) > 0.001f && rawPrediction.hasModelScore) {
                                        (rawPrediction.femaleConfidence + totalBias).coerceIn(0f, 1f)
                                    } else {
                                        rawPrediction.femaleConfidence
                                    }
                                    // Clean-face (no beard/mustache + smooth lower-face features) acts as a primary female signal
                                    // for every face in the frame; beard/rough features support male classification except under
                                    // the supreme revealing-female BODY override.
                                    val isCloseUpForSignal = normRect.width() >= 0.30f ||
                                        normRect.height() >= 0.32f ||
                                        (normRect.width() * normRect.height()) >= 0.11f
                                    val rawCalibratedConf = applyCleanFaceAndBeardSignal(
                                        rawConf = biasedConf,
                                        hasModelScore = rawPrediction.hasModelScore,
                                        beardScore = regionBeardScore,
                                        visualStats = regionVisualStats,
                                        isRevealingClothing = regionRevealingClothing,
                                        isCloseUpFace = isCloseUpForSignal
                                    )

                                    // Vision-First, Audio-Non-Veto with Scoped Audio Confirmation:
                                    // - Visual gender/shape/landmarks are the decisive primary source.
                                    // - Still images (!streamMode) and silent videos ALWAYS run purely visually.
                                    // - Matching speech binds strictly to the single visually matched target
                                    //   (never generalized onto bystanders) and stays remembered across silence.
                                    // - Opposite/conflicting audio NEVER vetoes, dampens, or drops a visual match.
                                    val scopedAudioAlreadyConfirmed = streamMode &&
                                        personFilter != PersonFilter.WOMEN_AND_MEN &&
                                        scopedAudioMemory.isConfirmedForTarget(
                                            trackId = trackingId,
                                            normLeft = normRect.left,
                                            normTop = normRect.top,
                                            normRight = normRect.right,
                                            normBottom = normRect.bottom,
                                            expectedGender = expectedFilterGender,
                                            nowMs = nowMs
                                        )
                                    val allowFreshAudioForCandidate = streamMode &&
                                        (!audioBoundInCurrentFrame || scopedAudioAlreadyConfirmed)
                                    val effectiveAudioHint = if (allowFreshAudioForCandidate) {
                                        audioGenderHint
                                    } else {
                                        AudioGenderHint.NONE
                                    }
                                    val avFusion = AudioVisualFusionEngine.fuse(
                                        visualFemaleConf = rawCalibratedConf,
                                        hasVisualModelScore = rawPrediction.hasModelScore,
                                        isHuman = isHuman,
                                        personFilter = personFilter,
                                        audioHint = effectiveAudioHint,
                                        nowMs = nowMs,
                                        isLikelyJuvenile = rawPrediction.isLikelyJuvenile,
                                        frameHumanCount = candidates.size.coerceAtLeast(1)
                                    )
                                    if (avFusion.audioConfirmedMatch &&
                                        !avFusion.suppressChildAmbiguity &&
                                        streamMode &&
                                        trackingId != null &&
                                        !audioBoundInCurrentFrame
                                    ) {
                                        audioBoundInCurrentFrame = true
                                        scopedAudioMemory.bindMatch(
                                            trackId = trackingId,
                                            gender = expectedFilterGender,
                                            normLeft = normRect.left,
                                            normTop = normRect.top,
                                            normRight = normRect.right,
                                            normBottom = normRect.bottom,
                                            nowMs = nowMs
                                        )
                                    }
                                    val calibratedConf = avFusion.boostedFemaleConf
                                    val hasActiveLockBeforeChildCheck = hasVerifiedLockUnderOverlay ||
                                        isHardLockedCandidate ||
                                        (prevGenderState?.isIdentityLocked == true &&
                                            prevGenderState.latchedGender == expectedFilterGender) ||
                                        (trackingId != null && unifiedAuditEngine.hasActiveLock(trackingId.toString()))
                                    val childExclusionScore = if (rawPrediction.isLikelyJuvenile) 0.92f else 0f
                                    // Female-First Before Child-Reject: NEVER reject an already locked or visually matched woman as a child.
                                    val isJuvenileBlocked = if (personFilter == PersonFilter.WOMEN_AND_MEN || hasActiveLockBeforeChildCheck) {
                                        false
                                    } else {
                                        val selectedAuditGender = if (personFilter == PersonFilter.WOMEN_ONLY) {
                                            TargetGender.WOMEN
                                        } else {
                                            TargetGender.MEN
                                        }
                                        val targetAcceptanceScore = if (personFilter == PersonFilter.WOMEN_ONLY) {
                                            calibratedConf
                                        } else {
                                            1f - calibratedConf
                                        }
                                        UnifiedAuditEngine.isHardChildBlocked(
                                            childExclusionScore = childExclusionScore,
                                            targetAcceptanceScore = targetAcceptanceScore,
                                            selectedGender = selectedAuditGender,
                                            hasActiveSessionLock = false
                                        )
                                    }
                                    val freshVoiceFemale = if (audioGenderHint.isFresh(nowMs) && audioGenderHint.type == AudioGenderHintType.LIKELY_FEMALE) audioGenderHint.confidence else 0f
                                    val freshVoiceMale = if (audioGenderHint.isFresh(nowMs) && audioGenderHint.type == AudioGenderHintType.LIKELY_MALE) audioGenderHint.confidence else 0f
                                    val clearMaleCueBlock = isVisionFirstMaleCueBlock(
                                        personFilter = personFilter,
                                        beardMustacheScore = rawPrediction.lowerFaceMaleCueScore,
                                        freshVoiceMale = freshVoiceMale,
                                        calibratedConf = calibratedConf
                                    )
                                    val clearFemaleCueBlock = isVisionFirstFemaleCueBlock(
                                        personFilter = personFilter,
                                        freshVoiceFemale = freshVoiceFemale,
                                        calibratedConf = calibratedConf
                                    )

                                    regionBeardScore = rawPrediction.lowerFaceMaleCueScore
                                    regionChildScore = childExclusionScore
                                    if (trackingId != null) {
                                        putCachedBeardScore(trackingId, rawPrediction.lowerFaceMaleCueScore)
                                    }

                                    val suppressLowQualitySingleLock = isJuvenileBlocked ||
                                        clearMaleCueBlock ||
                                        clearFemaleCueBlock ||
                                        shouldSuppressLowQualityLock(
                                            streamMode = streamMode,
                                            aiObservationLevel = aiObservationLevel,
                                            personFilter = personFilter,
                                            landmarksCoherent = landmarksCoherent,
                                            rawPrediction = rawPrediction,
                                            calibratedConf = calibratedConf
                                        )

                                    val calibratedPrediction = when {
                                        suppressLowQualitySingleLock -> rawPrediction.copy(
                                            gender = DetectedGender.UNKNOWN,
                                            femaleConfidence = calibratedConf,
                                            viewsConsistent = false,
                                            isLikelyJuvenile = isJuvenileBlocked || rawPrediction.isLikelyJuvenile
                                        )
                                        abs(totalBias) > 0.001f ||
                                            abs(avFusion.appliedBoostDelta) > 0.001f ||
                                            abs(calibratedConf - rawPrediction.femaleConfidence) > 0.001f -> {
                                            val calibratedGender = when {
                                                !rawPrediction.viewsConsistent && calibratedConf in 0.28f..0.61f -> DetectedGender.UNKNOWN
                                                calibratedConf >= 0.62f -> DetectedGender.FEMALE
                                                calibratedConf <= 0.36f -> DetectedGender.MALE
                                                else -> DetectedGender.UNKNOWN
                                            }
                                            rawPrediction.copy(
                                                gender = calibratedGender,
                                                femaleConfidence = calibratedConf,
                                                isLikelyJuvenile = isJuvenileBlocked || rawPrediction.isLikelyJuvenile
                                            )
                                        }
                                        else -> rawPrediction
                                    }
                                    val avForceLock = (avFusion.shouldForceIdentityLock || scopedAudioAlreadyConfirmed) && !isJuvenileBlocked
                                    val avConfirmedMatch = (avFusion.audioConfirmedMatch || scopedAudioAlreadyConfirmed) && !isJuvenileBlocked

                                    nextGenderState = if (hasVerifiedLockUnderOverlay &&
                                        prevGenderState != null &&
                                        !clearMaleCueBlock &&
                                        (suppressLowQualitySingleLock ||
                                            (prevGenderState.confirmedFrames >= 4 && rawPrediction.isAmbiguous))
                                    ) {
                                        // Motion blur, ambiguous frame, or transient tilt under active lock:
                                        // preserve confirmed lock instead of injecting noisy votes.
                                        prevGenderState.copy(lastClassifiedAtMs = nowMs)
                                    } else {
                                        resolveGenderWithHysteresis(
                                            prevState = prevGenderState,
                                            prediction = calibratedPrediction,
                                            nowMs = nowMs,
                                            headYawDeg = baseRegion.headEulerAngleY,
                                            beardMustacheScore = regionBeardScore,
                                            isRevealingLocked = regionRevealingClothing || (streamMode && getCachedRevealing(trackingId))
                                        )
                                    }

                                    // Instant Multi-Scale Triage (<1s lock): when a new subject clearly matches
                                    // the chosen PersonFilter on first sighting, confirm immediately via tight
                                    // + context verification crops instead of stalling multiple frame cycles.
                                    if (streamMode &&
                                        personFilter != PersonFilter.WOMEN_AND_MEN &&
                                        genderClassifier != null &&
                                        !suppressLowQualitySingleLock &&
                                        !cropIsOccluded &&
                                        calibratedPrediction.viewsConsistent &&
                                        nextGenderState != null &&
                                        nextGenderState.confirmedFrames in 1 until minLockedFrames &&
                                        ((personFilter == PersonFilter.WOMEN_ONLY &&
                                            nextGenderState.latchedGender == DetectedGender.FEMALE &&
                                            calibratedConf >= maxOf(0.75f, minFemConf - 0.02f)) ||
                                            (personFilter == PersonFilter.MEN_ONLY &&
                                                nextGenderState.latchedGender == DetectedGender.MALE &&
                                                calibratedConf <= minOf(0.25f, maxFemForMale + 0.02f)))
                                    ) {
                                        val neededConfirmations = (minLockedFrames - nextGenderState.confirmedFrames).coerceIn(1, 2)
                                        val veryStrongFastMatch = calibratedConf >= 0.80f || calibratedConf <= 0.20f
                                        val verifyScales = if (neededConfirmations >= 2 && !veryStrongFastMatch) {
                                            floatArrayOf(1.10f, 1.48f)
                                        } else {
                                            floatArrayOf(1.45f)
                                        }
                                        val agreeMinFem = maxOf(0.73f, minFemConf - 0.03f)
                                        val agreeMaxMale = minOf(0.27f, maxFemForMale + 0.03f)
                                        for (scaleIdx in verifyScales.indices) {
                                            val verifyCrop = extractAlignedFaceCrop(bitmap, baseRegion, contextScale = verifyScales[scaleIdx]) ?: break
                                            try {
                                                val vPred = genderClassifier.classifyFace(verifyCrop, highScrutiny = true)
                                                if (!vPred.hasModelScore || !vPred.viewsConsistent) break
                                                val vConf = if (abs(totalBias) > 0.001f) {
                                                    (vPred.femaleConfidence + totalBias * 0.65f).coerceIn(0f, 1f)
                                                } else {
                                                    vPred.femaleConfidence
                                                }
                                                val agreesWithFilter = when (personFilter) {
                                                    PersonFilter.WOMEN_ONLY -> vConf >= agreeMinFem
                                                    PersonFilter.MEN_ONLY -> vConf <= agreeMaxMale
                                                    PersonFilter.WOMEN_AND_MEN -> true
                                                }
                                                if (!agreesWithFilter) break
                                                val adjustedVerifyPred = vPred.copy(
                                                    gender = if (personFilter == PersonFilter.WOMEN_ONLY) DetectedGender.FEMALE else DetectedGender.MALE,
                                                    femaleConfidence = vConf
                                                )
                                                nextGenderState = resolveGenderWithHysteresis(
                                                    prevState = nextGenderState,
                                                    prediction = adjustedVerifyPred,
                                                    nowMs = nowMs + scaleIdx + 1L,
                                                    headYawDeg = baseRegion.headEulerAngleY,
                                                    beardMustacheScore = regionBeardScore,
                                                    isRevealingLocked = regionRevealingClothing || (streamMode && getCachedRevealing(trackingId))
                                                )
                                            } finally {
                                                verifyCrop.recycle()
                                            }
                                        }
                                    }

                                    if (streamMode && trackingId != null && nextGenderState != null) {
                                        val femaleLockMin = (minFemConf - 0.14f).coerceIn(0.56f, 0.68f)
                                        val cleanFemaleLock = personFilter == PersonFilter.WOMEN_ONLY &&
                                            nextGenderState.latchedGender == DetectedGender.FEMALE &&
                                            nextGenderState.emaFemaleConf >= femaleLockMin &&
                                            nextGenderState.recentVotes.none { it == DetectedGender.MALE }
                                        val lockedNow = !isJuvenileBlocked && (
                                            avForceLock || (
                                                nextGenderState.confirmedFrames >= minLockedFrames &&
                                                    nextGenderState.latchedGender != DetectedGender.UNKNOWN &&
                                                    (cleanFemaleLock ||
                                                        nextGenderState.emaFemaleConf >= maxOf(0.74f, minFemConf) ||
                                                        nextGenderState.emaFemaleConf <= minOf(0.26f, maxFemForMale))
                                                )
                                            )
                                        val finalizedState = nextGenderState.copy(
                                            isIdentityLocked = if (isJuvenileBlocked && !nextGenderState.isIdentityLocked) false else (nextGenderState.isIdentityLocked || lockedNow),
                                            unifiedTrackId = nextGenderState.unifiedTrackId ?: trackingId,
                                            isLikelyJuvenile = isJuvenileBlocked || rawPrediction.isLikelyJuvenile,
                                            audioConfirmedMatch = nextGenderState.audioConfirmedMatch || avConfirmedMatch
                                        )
                                        nextGenderState = finalizedState
                                        putCachedGenderState(trackingId, finalizedState)
                                    }
                                }
                            }
                        } finally {
                            crop.recycle()
                        }
                    }
                } else if (!isHuman) {
                    continue
                }

                if (!isHuman) {
                    continue
                }

                if (streamMode) {
                    recordSpatialSnapshot(
                        normRect = normRect,
                        isHuman = isHuman,
                        genderState = nextGenderState,
                        nowMs = nowMs
                    )
                }

                val resolvedRegionBase = if (nextGenderState != null) {
                    baseRegion.copy(
                        gender = nextGenderState.latchedGender,
                        femaleConfidence = nextGenderState.emaFemaleConf,
                        beardMustacheScore = regionBeardScore,
                        childScore = regionChildScore,
                        voiceFemaleScore = regionVoiceFemale,
                        voiceMaleScore = regionVoiceMale
                    )
                } else {
                    baseRegion.copy(
                        beardMustacheScore = regionBeardScore,
                        childScore = regionChildScore,
                        voiceFemaleScore = regionVoiceFemale,
                        voiceMaleScore = regionVoiceMale
                    )
                }

                val isUnclearVerifiedFemale = streamMode &&
                    resolvedRegionBase.gender == DetectedGender.FEMALE &&
                    (nextGenderState?.confirmedFrames ?: 0) >= 3 &&
                    (nextGenderState?.emaFemaleConf ?: 0f) >= minFemConf &&
                    (cropIsOccluded || abs(baseRegion.headEulerAngleY) >= 22f || usedBodyAttireFallback ||
                        (nextGenderState?.emaFemaleConf ?: 0.5f) in minFemConf..0.78f)

                val resolvedRegion = resolvedRegionBase

                allHumanFaceRegions.add(resolvedRegion)

                val effectiveRevealing = regionRevealingClothing || (streamMode && getCachedRevealing(trackingId))
                val revealingOverride = maybeBuildRevealingOverrideRegion(
                    revealing = effectiveRevealing,
                    region = resolvedRegion,
                    beardScore = regionBeardScore,
                    frameW = frameW,
                    frameH = frameH,
                    bodyFemaleHint = regionBodyFemaleHint,
                    bodyMaleHint = regionBodyMaleHint,
                    shoulderToHipRatio = regionShoulderToHip,
                    visualStats = regionVisualStats
                )
                if (revealingOverride != null) {
                    if (streamMode && trackingId != null) {
                        putCachedRevealing(trackingId, true)
                    }
                    clearReacquisitionSweep()
                    acceptedRegions.add(0, revealingOverride)
                    continue
                }

                if (personFilter == PersonFilter.WOMEN_AND_MEN) {
                    clearReacquisitionSweep()
                    acceptedRegions.add(
                        resolvedRegion.copy(
                            matchState = TrackMatchState.MATCHED_LOCKED,
                            isEligibleMatch = true
                        )
                    )
                } else {
                    val isCloseUpFace = normRect.width() >= 0.30f ||
                        normRect.height() >= 0.32f ||
                        (normRect.width() * normRect.height()) >= 0.11f
                    val isDistantSmallFace = normRect.width() < 0.16f && normRect.height() < 0.18f
                    val isCloseUpWomenImmediateMatch = personFilter == PersonFilter.WOMEN_ONLY &&
                        isCloseUpFace &&
                        regionBeardScore < 0.30f &&
                        resolvedRegion.femaleConfidence >= 0.50f
                    // Distant/uncertain safe fallback: never leave a blurry, far-away, or sharply turned
                    // non-male face exposed under WOMEN_ONLY when the classifier score is ambiguous.
                    val isDistantUncertainWomenFallback = personFilter == PersonFilter.WOMEN_ONLY &&
                        resolvedRegion.gender != DetectedGender.MALE &&
                        regionBeardScore < 0.22f &&
                        ((isDistantSmallFace && resolvedRegion.femaleConfidence >= 0.46f) ||
                            ((cropIsOccluded || abs(baseRegion.headEulerAngleY) >= 24f) &&
                                resolvedRegion.femaleConfidence >= 0.48f))
                    val accepted = if (streamMode) {
                        isCloseUpWomenImmediateMatch || isDistantUncertainWomenFallback || shouldAcceptStreamTarget(
                            region = resolvedRegion,
                            genderState = nextGenderState,
                            personFilter = personFilter,
                            observationLevel = aiObservationLevel,
                            confidenceThreshold = confidenceThreshold
                        )
                    } else {
                        val singleFemMin = if (isCloseUpFace && regionBeardScore < 0.30f) {
                            0.50f
                        } else {
                            (minFemConf - 0.14f).coerceIn(0.56f, 0.68f)
                        }
                        val singleMaleMax = (maxFemForMale + 0.08f).coerceIn(0.30f, 0.36f)
                        val isSingleImageConfident = when (personFilter) {
                            PersonFilter.WOMEN_ONLY -> resolvedRegion.femaleConfidence >= singleFemMin
                            PersonFilter.MEN_ONLY -> resolvedRegion.femaleConfidence <= singleMaleMax
                            PersonFilter.WOMEN_AND_MEN -> true
                        }
                        isSingleImageConfident &&
                            StrictPersonFilterEngine.resolveStrictGender(
                                region = resolvedRegion,
                                minFemaleConfidence = singleFemMin,
                                maxFemaleConfidenceForMale = singleMaleMax
                            ) != DetectedGender.UNKNOWN
                    }
                    UnifiedAuditEngine.logAudit(
                        "PersonDetectorEngine",
                        "personFilter=$personFilter selectedCategory=$personFilter trackId=${trackingId ?: -1} label=${resolvedRegion.gender} confidence=${((resolvedRegion.femaleConfidence * 100f).toInt() / 100f)} beard=${((regionBeardScore * 100f).toInt() / 100f)} closeUp=$isCloseUpFace accepted=$accepted"
                    )
                    if (accepted) {
                        val effectiveAcceptedConf = when (personFilter) {
                            PersonFilter.WOMEN_ONLY -> maxOf(resolvedRegion.femaleConfidence, minFemConf)
                            PersonFilter.MEN_ONLY -> minOf(resolvedRegion.femaleConfidence, maxFemForMale)
                            PersonFilter.WOMEN_AND_MEN -> resolvedRegion.femaleConfidence
                        }
                        val matchedRegion = resolvedRegion.copy(
                            femaleConfidence = effectiveAcceptedConf,
                            matchState = TrackMatchState.MATCHED_LOCKED,
                            isEligibleMatch = true
                        )
                        if (streamMode && personFilter != PersonFilter.WOMEN_AND_MEN) {
                            recordLockedFilterTrack(
                                trackId = matchedRegion.trackingId,
                                normRect = normRect,
                                nowMs = nowMs,
                                makePrimary = isHardLockedCandidate
                            )
                            clearReacquisitionSweep()
                            if (isHardLockedCandidate) {
                                acceptedRegions.add(0, matchedRegion)
                            } else {
                                acceptedRegions.add(matchedRegion)
                            }
                        } else {
                            clearReacquisitionSweep()
                            acceptedRegions.add(matchedRegion)
                        }
                        if (isUnclearVerifiedFemale && personFilter == PersonFilter.WOMEN_ONLY) {
                            hasAmbiguousFemaleFallback = true
                        }
                    } else {
                        val expectedTargetGender = if (personFilter == PersonFilter.WOMEN_ONLY) {
                            DetectedGender.FEMALE
                        } else {
                            DetectedGender.MALE
                        }
                        val oppositeGender = if (personFilter == PersonFilter.WOMEN_ONLY) {
                            DetectedGender.MALE
                        } else {
                            DetectedGender.FEMALE
                        }
                        val requiredOppositeVotes = if (isHardLockedCandidate) 4 else 2
                        val oppositeVotes = nextGenderState?.recentVotes?.count { it == oppositeGender } ?: 0
                        val confirmedOppositeGender = resolvedRegion.gender == oppositeGender &&
                            (nextGenderState?.confirmedFrames ?: 0) >= requiredOppositeVotes &&
                            oppositeVotes >= requiredOppositeVotes
                        val overlapsActiveTrack = streamMode && occludedNormalizedRegions.any { occ ->
                            val expandedOcc = RectF(
                                (occ.left - 0.10f).coerceIn(0f, 1f),
                                (occ.top - 0.10f).coerceIn(0f, 1f),
                                (occ.right + 0.10f).coerceIn(0f, 1f),
                                (occ.bottom + 0.10f).coerceIn(0f, 1f)
                            )
                            RectF.intersects(expandedOcc, normRect) ||
                                hypot(
                                    (occ.centerX() - normRect.centerX()).toDouble(),
                                    (occ.centerY() - normRect.centerY()).toDouble()
                                ) <= 0.24
                        }
                        val spatialMatchesTarget = streamMode &&
                            spatialSeed?.genderState?.latchedGender == expectedTargetGender &&
                            (spatialSeed.genderState.confirmedFrames >= 1)
                        val priorLockedTarget =
                            (prevGenderState?.latchedGender == expectedTargetGender && prevGenderState.confirmedFrames >= 2) ||
                                (spatialSeed?.genderState?.latchedGender == expectedTargetGender && spatialSeed.genderState.confirmedFrames >= 2) ||
                                (isHardLockedCandidate && prevGenderState?.latchedGender == expectedTargetGender)
                        val matchesTrackMomentum = streamMode &&
                            !confirmedOppositeGender &&
                            (overlapsActiveTrack || spatialMatchesTarget || isHardLockedCandidate)
                        val preserveTransientBlurLock = matchesTrackMomentum &&
                            (resolvedRegion.gender == DetectedGender.UNKNOWN || isHardLockedCandidate) &&
                            priorLockedTarget

                        val provisionalNewTargetMatch = streamMode &&
                            isHuman &&
                            isProvisionalStreamTargetMatch(
                                genderState = nextGenderState,
                                resolvedGender = resolvedRegion.gender,
                                personFilter = personFilter,
                                minFemConf = minFemConf,
                                maxFemForMale = maxFemForMale,
                                confirmedOppositeGender = confirmedOppositeGender,
                                usedBodyAttireFallback = usedBodyAttireFallback
                            )

                        val lockedIdentityIntact = prevGenderState?.isIdentityLocked == true &&
                            prevGenderState.latchedGender == expectedTargetGender &&
                            (isHardLockedCandidate || matchesTrackMomentum)
                        val asymmetricProfile = com.example.shared.SharedStrictFilterEngine.resolveAsymmetricAuditProfile(
                            when (personFilter) {
                                PersonFilter.WOMEN_ONLY -> com.example.shared.SharedPersonFilter.WOMEN_ONLY
                                PersonFilter.MEN_ONLY -> com.example.shared.SharedPersonFilter.MEN_ONLY
                                PersonFilter.WOMEN_AND_MEN -> com.example.shared.SharedPersonFilter.WOMEN_AND_MEN
                            }
                        )
                        val isRevealingTrackLocked = regionRevealingClothing || (streamMode && getCachedRevealing(trackingId))
                        val oppositeMajorityConfirmed = if (isRevealingTrackLocked) {
                            false
                        } else {
                            when (expectedTargetGender) {
                                DetectedGender.FEMALE ->
                                    (nextGenderState?.recentVotes?.count { it == DetectedGender.MALE } ?: 0) >= asymmetricProfile.oppositeVotesToUnlock &&
                                        (nextGenderState?.recentVotes?.count { it == DetectedGender.FEMALE } ?: 0) <= 1 &&
                                        (nextGenderState?.emaFemaleConf ?: 1f) <= asymmetricProfile.unlockEmaLimit &&
                                        (prevGenderState?.isIdentityLocked != true || regionBeardScore >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK)
                                DetectedGender.MALE ->
                                    (nextGenderState?.recentVotes?.count { it == DetectedGender.FEMALE } ?: 0) >= asymmetricProfile.oppositeVotesToUnlock &&
                                        (nextGenderState?.recentVotes?.count { it == DetectedGender.MALE } ?: 0) <= 1 &&
                                        (nextGenderState?.emaFemaleConf ?: 0f) >= asymmetricProfile.unlockEmaLimit
                                DetectedGender.UNKNOWN -> false
                            }
                        }

                        val isCloseUpFaceFallback = normRect.width() >= 0.30f ||
                            normRect.height() >= 0.32f ||
                            (normRect.width() * normRect.height()) >= 0.11f
                        val isCloseUpWomenPreBlur = personFilter == PersonFilter.WOMEN_ONLY &&
                            isCloseUpFaceFallback &&
                            !confirmedOppositeGender &&
                            regionBeardScore < 0.38f &&
                            resolvedRegion.femaleConfidence >= 0.34f
                        if ((lockedIdentityIntact && !oppositeMajorityConfirmed) ||
                            (matchesTrackMomentum && (resolvedRegion.gender == expectedTargetGender || preserveTransientBlurLock)) ||
                            provisionalNewTargetMatch ||
                            isCloseUpWomenPreBlur
                        ) {
                            val isStrictlyLocked = (lockedIdentityIntact && !oppositeMajorityConfirmed) ||
                                matchesTrackMomentum ||
                                isHardLockedCandidate ||
                                isCloseUpWomenPreBlur
                            val acceptedProvisionalOrLocked = resolvedRegion.copy(
                                gender = expectedTargetGender,
                                femaleConfidence = when (expectedTargetGender) {
                                    DetectedGender.FEMALE -> maxOf(
                                        resolvedRegion.femaleConfidence,
                                        prevGenderState?.emaFemaleConf ?: spatialSeed?.genderState?.emaFemaleConf ?: minFemConf,
                                        minFemConf
                                    )
                                    DetectedGender.MALE -> minOf(
                                        resolvedRegion.femaleConfidence,
                                        prevGenderState?.emaFemaleConf ?: spatialSeed?.genderState?.emaFemaleConf ?: maxFemForMale,
                                        maxFemForMale
                                    )
                                    DetectedGender.UNKNOWN -> resolvedRegion.femaleConfidence
                                },
                                matchState = if (isStrictlyLocked) {
                                    TrackMatchState.MATCHED_LOCKED
                                } else {
                                    TrackMatchState.PENDING_TRIAGE
                                },
                                isEligibleMatch = isStrictlyLocked
                            )
                            if (streamMode && personFilter != PersonFilter.WOMEN_AND_MEN && isStrictlyLocked) {
                                recordLockedFilterTrack(
                                    trackId = acceptedProvisionalOrLocked.trackingId,
                                    normRect = normRect,
                                    nowMs = nowMs,
                                    makePrimary = isHardLockedCandidate
                                )
                                if (isHardLockedCandidate) {
                                    acceptedRegions.add(0, acceptedProvisionalOrLocked)
                                } else {
                                    acceptedRegions.add(acceptedProvisionalOrLocked)
                                }
                            } else {
                                // Emit provisional/Pre-Blur match immediately so close-up faces never flash unblurred.
                                acceptedRegions.add(acceptedProvisionalOrLocked)
                            }
                            if (isUnclearVerifiedFemale && personFilter == PersonFilter.WOMEN_ONLY) {
                                hasAmbiguousFemaleFallback = true
                            }
                        } else if (!matchesTrackMomentum || oppositeMajorityConfirmed) {
                            if (BuildConfig.DEBUG && personFilter == PersonFilter.WOMEN_ONLY && isCloseUpFace) {
                                runCatching {
                                    Log.w(
                                        "UnifiedAuditEngine",
                                        "DROP_CLOSE_WOMEN trackId=$trackingId area=${resolvedRegion.bounds.width() * resolvedRegion.bounds.height()} " +
                                            "label=${resolvedRegion.gender} conf=${resolvedRegion.femaleConfidence} threshold=$minFemConf " +
                                            "audioHint=${audioGenderHint.type} preBlur=$isCloseUpWomenPreBlur override=${resolvedRegion.isRevealingBodyOverride}"
                                    )
                                }
                            }
                            if (!isRevealingTrackLocked && matchesHardLockById && confirmedOppositeGender && oppositeMajorityConfirmed) {
                                evictLockedFilterTrack(trackingId ?: prevLockedTrackId)
                            }
                            val overlapsAccepted = acceptedRegions.any { acc ->
                                val interL = max(resolvedRegion.bounds.left, acc.bounds.left)
                                val interT = max(resolvedRegion.bounds.top, acc.bounds.top)
                                val interR = min(resolvedRegion.bounds.right, acc.bounds.right)
                                val interB = min(resolvedRegion.bounds.bottom, acc.bounds.bottom)
                                if (interR > interL && interB > interT) {
                                    val interArea = (interR - interL) * (interB - interT)
                                    val minArea = min(
                                        (resolvedRegion.bounds.width() * resolvedRegion.bounds.height()).coerceAtLeast(1f),
                                        (acc.bounds.width() * acc.bounds.height()).coerceAtLeast(1f)
                                    )
                                    interArea / minArea >= 0.25f
                                } else {
                                    false
                                }
                            }
                            if (!overlapsAccepted) {
                                rejectedBounds.add(RectF(resolvedRegion.bounds))
                            }
                        }
                    }
                }
            }

            if (streamMode && personFilter != PersonFilter.WOMEN_AND_MEN) {
                val selectedAuditGender = if (personFilter == PersonFilter.WOMEN_ONLY) {
                    TargetGender.WOMEN
                } else {
                    TargetGender.MEN
                }
                val auditSignals = acceptedRegions.mapIndexed { idx, r ->
                    val tid = r.trackingId
                    val beardScore = max(r.beardMustacheScore, getCachedBeardScore(tid))
                    val gState = getCachedGenderState(tid)
                    val childScore = max(r.childScore, if (gState?.isLikelyJuvenile == true) 0.92f else 0f)
                    val vFemale = r.voiceFemaleScore
                    val vMale = r.voiceMaleScore
                    val normAuditBounds = RectF(
                        (r.bounds.left / frameW).coerceIn(0f, 1f),
                        (r.bounds.top / frameH).coerceIn(0f, 1f),
                        (r.bounds.right / frameW).coerceIn(0f, 1f),
                        (r.bounds.bottom / frameH).coerceIn(0f, 1f)
                    )
                    val isOverride = r.isRevealingBodyOverride || getCachedRevealing(tid)
                    CandidateSignal(
                        trackId = (tid ?: (100_000 + idx)).toString(),
                        bounds = normAuditBounds,
                        faceScore = 1f,
                        femaleVisualScore = r.femaleConfidence,
                        maleVisualScore = 1f - r.femaleConfidence,
                        beardMustacheScore = beardScore,
                        childScore = childScore,
                        voiceFemaleScore = vFemale,
                        voiceMaleScore = vMale,
                        timestampMs = nowMs,
                        bodyBox = if (isOverride) RectF(normAuditBounds) else null,
                        isRevealingClothing = isOverride
                    )
                }
                unifiedAuditEngine.evaluate(
                    candidates = auditSignals,
                    selectedGender = selectedAuditGender,
                    nowMs = nowMs
                )
            }

            var hasForegroundPersonPresence = acceptedRegions.isNotEmpty()

            val allFaceNormsSnapshot = allHumanFaceRegions.map { r ->
                RectF(
                    (r.bounds.left / frameW).coerceIn(0f, 1f),
                    (r.bounds.top / frameH).coerceIn(0f, 1f),
                    (r.bounds.right / frameW).coerceIn(0f, 1f),
                    (r.bounds.bottom / frameH).coerceIn(0f, 1f)
                )
            }
            val shouldInspectUnmatchedBodyBlobs = personFilter != PersonFilter.WOMEN_AND_MEN &&
                subjectSpeciesFilter != null &&
                (candidates.isEmpty() ||
                    !streamMode ||
                    needSegmentation ||
                    occludedNormalizedRegions.isNotEmpty() ||
                    personFilter == PersonFilter.WOMEN_ONLY) &&
                (silhouetteFallbackWhenNoFaces || occludedNormalizedRegions.isNotEmpty() ||
                    needSegmentation ||
                    personFilter == PersonFilter.WOMEN_ONLY ||
                    target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES)

            if (candidates.isEmpty() &&
                personFilter == PersonFilter.WOMEN_AND_MEN &&
                (silhouetteFallbackWhenNoFaces || occludedNormalizedRegions.isNotEmpty() || needSegmentation)
            ) {
                ensureBodyMaskComputed()
                val mask = rawMaskBitmap
                if (mask != null) {
                    val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(mask, padRatio = 0.04f)
                    if (blobs.isNotEmpty()) {
                        for (normBlob in blobs) {
                            val pixelBlob = RectF(
                                normBlob.left * frameW,
                                normBlob.top * frameH,
                                normBlob.right * frameW,
                                normBlob.bottom * frameH
                            )
                            val confirmedHuman = if (subjectSpeciesFilter != null) {
                                val crop = extractRectCrop(bitmap, pixelBlob)
                                if (crop != null) {
                                    try {
                                        !subjectSpeciesFilter.isNonHumanOrInanimateBlob(crop)
                                    } finally {
                                        crop.recycle()
                                    }
                                } else {
                                    false
                                }
                            } else {
                                rawCoverage >= 2
                            }
                            if (confirmedHuman) {
                                hasForegroundPersonPresence = true
                                val allowBodyEmit = (!streamMode || silhouetteFallbackWhenNoFaces)
                                if (allowBodyEmit && (target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES)) {
                                    acceptedRegions.add(
                                        DetectedFaceRegion(
                                            trackingId = null,
                                            bounds = pixelBlob,
                                            gender = DetectedGender.UNKNOWN,
                                            femaleConfidence = 0.5f,
                                            isFullBodyFallback = true
                                        )
                                    )
                                } else if (allowBodyEmit && target == BlurTarget.FULL_FACE) {
                                    val headBox = computeUpperHeadBustRect(bitmap, pixelBlob)
                                    acceptedRegions.add(
                                        DetectedFaceRegion(
                                            trackingId = null,
                                            bounds = headBox,
                                            gender = DetectedGender.UNKNOWN,
                                            femaleConfidence = 0.5f,
                                            isFullBodyFallback = false
                                        )
                                    )
                                }
                            }
                        }
                    }
                }
            } else if (shouldInspectUnmatchedBodyBlobs && subjectSpeciesFilter != null) {
                ensureBodyMaskComputed()
                val mask = rawMaskBitmap
                if (mask != null) {
                    val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(mask, padRatio = 0.04f)
                    for (normBlob in blobs) {
                        if (allFaceNormsSnapshot.any { RectF.intersects(it, normBlob) }) {
                            continue
                        }
                        val pixelBlob = RectF(
                            normBlob.left * frameW,
                            normBlob.top * frameH,
                            normBlob.right * frameW,
                            normBlob.bottom * frameH
                        )
                        val blobCrop = extractRectCrop(bitmap, pixelBlob) ?: continue
                        try {
                            val isNonHumanBlob = subjectSpeciesFilter.isNonHumanOrInanimateBlob(blobCrop)
                            if (isNonHumanBlob) continue
                            val bodyAnalysis = subjectSpeciesFilter.analyzeBodySubjectCrop(blobCrop)
                            if (bodyAnalysis.isNonHuman) continue

                            val spatialSeed = findSpatialSnapshot(normBlob, nowMs)
                            val latched = spatialSeed?.genderState?.latchedGender
                            val confirmed = spatialSeed?.genderState?.confirmedFrames ?: 0
                            val seedConf = spatialSeed?.genderState?.emaFemaleConf ?: 0.5f
                            val overlapsOccludedTrack = occludedNormalizedRegions.any { occ ->
                                val expandedOcc = RectF(
                                    (occ.left - 0.09f).coerceIn(0f, 1f),
                                    (occ.top - 0.09f).coerceIn(0f, 1f),
                                    (occ.right + 0.09f).coerceIn(0f, 1f),
                                    (occ.bottom + 0.09f).coerceIn(0f, 1f)
                                )
                                RectF.intersects(expandedOcc, normBlob)
                            }

                            val poseHeadRect = if (!streamMode) {
                                detectPoseGuidedHeadBounds(bitmap, pixelBlob)
                            } else {
                                null
                            }

                            val upperHeadRect = computeUpperHeadBustRect(bitmap, pixelBlob)
                            val wantsHeadOnlyTarget = target == BlurTarget.FULL_FACE || target == BlurTarget.EYES_ONLY

                            val seededHeadBounds = if (streamMode && wantsHeadOnlyTarget) {
                                val fromSeed = spatialSeed?.let { seed ->
                                    val candidateRect = RectF(
                                        (seed.normCenterX - seed.normWidth * 0.5f).coerceIn(0f, 1f) * frameW,
                                        (seed.normCenterY - seed.normHeight * 0.5f).coerceIn(0f, 1f) * frameH,
                                        (seed.normCenterX + seed.normWidth * 0.5f).coerceIn(0f, 1f) * frameW,
                                        (seed.normCenterY + seed.normHeight * 0.5f).coerceIn(0f, 1f) * frameH
                                    )
                                    // Keep the seeded FACE anchor intact even if body segmentation dropped the head,
                                    // requiring only horizontal alignment with the auxiliary body blob.
                                    val alignedX = candidateRect.centerX() in
                                        (pixelBlob.left - pixelBlob.width() * 0.35f)..(pixelBlob.right + pixelBlob.width() * 0.35f)
                                    if (alignedX && candidateRect.width() >= 12f && candidateRect.height() >= 12f) {
                                        if (candidateRect.height() > candidateRect.width() * 1.65f) {
                                            PersonMotionTracker.deriveHeadBoxFromBody(candidateRect)
                                        } else {
                                            candidateRect
                                        }
                                    } else {
                                        null
                                    }
                                }
                                fromSeed ?: occludedNormalizedRegions.firstOrNull { occ ->
                                    val occPx = RectF(
                                        occ.left.coerceIn(0f, 1f) * frameW,
                                        occ.top.coerceIn(0f, 1f) * frameH,
                                        occ.right.coerceIn(0f, 1f) * frameW,
                                        occ.bottom.coerceIn(0f, 1f) * frameH
                                    )
                                    val alignedX = occPx.centerX() in
                                        (pixelBlob.left - pixelBlob.width() * 0.35f)..(pixelBlob.right + pixelBlob.width() * 0.35f)
                                    alignedX && occPx.top <= pixelBlob.bottom && occPx.height() <= occPx.width() * 1.65f
                                }?.let { occ ->
                                    RectF(
                                        occ.left.coerceIn(0f, 1f) * frameW,
                                        occ.top.coerceIn(0f, 1f) * frameH,
                                        occ.right.coerceIn(0f, 1f) * frameW,
                                        occ.bottom.coerceIn(0f, 1f) * frameH
                                    )
                                }
                            } else {
                                null
                            }

                            // Pose-guided head crop (when available in still photos) or upper head/bust inspection
                            var headCueBias = 0f
                            var headClassifierPred: GenderPrediction? = null
                            if (!overlapsOccludedTrack && latched == null) {
                                val headCrop = if (poseHeadRect != null) {
                                    extractRectCrop(bitmap, poseHeadRect)
                                } else if (abs(bodyAnalysis.auxiliaryGenderBias) < 0.08f) {
                                    extractRectCrop(bitmap, upperHeadRect)
                                } else {
                                    null
                                }
                                if (headCrop != null) {
                                    try {
                                        val headSpecies = subjectSpeciesFilter.analyzeSubjectCrop(headCrop)
                                        if (!headSpecies.isNonHuman) {
                                            headCueBias = headSpecies.auxiliaryGenderBias
                                            headClassifierPred = genderClassifier?.classifyFace(headCrop, highScrutiny = true)
                                        }
                                    } finally {
                                        headCrop.recycle()
                                    }
                                }
                            }
                            val combinedBodyBias = (bodyAnalysis.auxiliaryGenderBias + headCueBias * 0.85f).coerceIn(-0.28f, 0.28f)

                            val blobOverride = maybeBuildRevealingBlobOverride(
                                isRevealingClothing = bodyAnalysis.isRevealingClothing,
                                hasFace = (poseHeadRect ?: seededHeadBounds) != null,
                                pixelBlob = pixelBlob,
                                combinedBodyBias = combinedBodyBias
                            )
                            if (blobOverride != null) {
                                hasForegroundPersonPresence = true
                                acceptedRegions.add(0, blobOverride)
                            } else if (personFilter == PersonFilter.WOMEN_ONLY) {
                                val priorWomanLocked = latched == DetectedGender.FEMALE &&
                                    confirmed >= 1 &&
                                    seedConf >= maxOf(0.58f, minFemConf - 0.08f)
                                val explicitFemaleBodyOrHijabCue = combinedBodyBias >= if (!streamMode) 0.05f else 0.08f
                                val stillSingleFemMin = (minFemConf - 0.12f).coerceIn(0.64f, 0.72f)
                                val headClassifierFemaleCue = headClassifierPred != null &&
                                    headClassifierPred.hasModelScore &&
                                    combinedBodyBias > -0.06f &&
                                    ((headClassifierPred.viewsConsistent && headClassifierPred.femaleConfidence >= if (!streamMode) stillSingleFemMin else maxOf(0.74f, minFemConf)) ||
                                        (!streamMode && headClassifierPred.femaleConfidence >= 0.72f))
                                val occludedWomanFallback = overlapsOccludedTrack &&
                                    latched != DetectedGender.MALE &&
                                    combinedBodyBias > -0.10f
                                val tightHeadBounds = resolveDualAuditWomanBounds(
                                    wantsHeadOnlyTarget = wantsHeadOnlyTarget,
                                    target = target,
                                    pixelBlob = pixelBlob,
                                    seededHeadBounds = seededHeadBounds,
                                    poseHeadRect = poseHeadRect,
                                    upperHeadRect = upperHeadRect,
                                    shouldTransferToBody = priorWomanLocked || explicitFemaleBodyOrHijabCue || occludedWomanFallback
                                )
                                val isFullBodyRegion = tightHeadBounds === pixelBlob && spatialSeed == null
                                val allowEyeBlobEmit = target != BlurTarget.EYES_ONLY ||
                                    seededHeadBounds != null ||
                                    poseHeadRect != null ||
                                    headClassifierFemaleCue
                                if (priorWomanLocked || explicitFemaleBodyOrHijabCue || headClassifierFemaleCue || occludedWomanFallback) {
                                    hasForegroundPersonPresence = true
                                    if (allowEyeBlobEmit) {
                                        val conf = max(
                                            maxOf(0.76f, minFemConf),
                                            (0.66f + combinedBodyBias).coerceIn(0.74f, 0.95f)
                                        )
                                        acceptedRegions.add(
                                            DetectedFaceRegion(
                                                trackingId = null,
                                                bounds = tightHeadBounds,
                                                gender = DetectedGender.FEMALE,
                                                femaleConfidence = conf,
                                                isFullBodyFallback = isFullBodyRegion
                                            )
                                        )
                                        hasAmbiguousFemaleFallback = true
                                    }
                                } else if (!overlapsOccludedTrack || latched == DetectedGender.MALE || combinedBodyBias <= -0.08f) {
                                    rejectedBounds.add(pixelBlob)
                                }
                            } else {
                                // MEN_ONLY: recover spatially verified locked male subjects or clear male attire/head cues
                                val priorManLocked = latched == DetectedGender.MALE &&
                                    confirmed >= 1 &&
                                    seedConf <= minOf(0.42f, maxFemForMale + 0.08f)
                                val explicitMaleBodyCue = combinedBodyBias <= if (!streamMode) -0.05f else -0.08f
                                val stillSingleMaleMax = (maxFemForMale + 0.12f).coerceIn(0.28f, 0.36f)
                                val headClassifierMaleCue = headClassifierPred != null &&
                                    headClassifierPred.hasModelScore &&
                                    combinedBodyBias < 0.06f &&
                                    ((headClassifierPred.viewsConsistent && headClassifierPred.femaleConfidence <= if (!streamMode) stillSingleMaleMax else minOf(0.26f, maxFemForMale)) ||
                                        (!streamMode && headClassifierPred.femaleConfidence <= 0.28f))
                                val occludedManFallback = overlapsOccludedTrack &&
                                    latched != DetectedGender.FEMALE &&
                                    combinedBodyBias < 0.10f
                                val tightHeadBounds = resolveDualAuditManBounds(
                                    wantsHeadOnlyTarget = wantsHeadOnlyTarget,
                                    target = target,
                                    pixelBlob = pixelBlob,
                                    seededHeadBounds = seededHeadBounds,
                                    poseHeadRect = poseHeadRect,
                                    upperHeadRect = upperHeadRect,
                                    shouldTransferToBody = priorManLocked || explicitMaleBodyCue || occludedManFallback
                                )
                                val isFullBodyRegion = tightHeadBounds === pixelBlob && spatialSeed == null
                                val allowEyeBlobEmit = target != BlurTarget.EYES_ONLY ||
                                    seededHeadBounds != null ||
                                    poseHeadRect != null ||
                                    headClassifierMaleCue
                                if (priorManLocked || explicitMaleBodyCue || headClassifierMaleCue || occludedManFallback) {
                                    hasForegroundPersonPresence = true
                                    if (allowEyeBlobEmit) {
                                        val conf = minOf(
                                            minOf(0.24f, maxFemForMale),
                                            (0.34f + combinedBodyBias).coerceIn(0.05f, 0.26f)
                                        )
                                        acceptedRegions.add(
                                            DetectedFaceRegion(
                                                trackingId = null,
                                                bounds = tightHeadBounds,
                                                gender = DetectedGender.MALE,
                                                femaleConfidence = conf,
                                                isFullBodyFallback = isFullBodyRegion
                                            )
                                        )
                                    }
                                } else if (!overlapsOccludedTrack || latched == DetectedGender.FEMALE || combinedBodyBias >= 0.08f) {
                                    rejectedBounds.add(pixelBlob)
                                }
                            }
                        } finally {
                            blobCrop.recycle()
                        }
                    }
                }
            }
            if ((hasAmbiguousFemaleFallback || (!streamMode && acceptedRegions.isNotEmpty())) &&
                rawMaskBitmap == null &&
                (target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES)
            ) {
                ensureBodyMaskComputed()
            }

            // Also check foreground human presence if an existing tracked target went occluded while other faces exist
            if (streamMode &&
                candidates.isNotEmpty() &&
                occludedNormalizedRegions.isNotEmpty() &&
                !hasForegroundPersonPresence
            ) {
                val acceptedNorms = acceptedRegions.map { r ->
                    RectF(
                        (r.bounds.left / frameW).coerceIn(0f, 1f),
                        (r.bounds.top / frameH).coerceIn(0f, 1f),
                        (r.bounds.right / frameW).coerceIn(0f, 1f),
                        (r.bounds.bottom / frameH).coerceIn(0f, 1f)
                    )
                }
                val rejectedNorms = rejectedBounds.map { rb ->
                    RectF(
                        (rb.left / frameW).coerceIn(0f, 1f),
                        (rb.top / frameH).coerceIn(0f, 1f),
                        (rb.right / frameW).coerceIn(0f, 1f),
                        (rb.bottom / frameH).coerceIn(0f, 1f)
                    )
                }
                val hasUnmatchedOccludedTrack = occludedNormalizedRegions.any { occ ->
                    acceptedNorms.none { RectF.intersects(it, occ) } &&
                        rejectedNorms.none { RectF.intersects(it, occ) }
                }
                if (hasUnmatchedOccludedTrack) {
                    ensureBodyMaskComputed()
                    val mask = rawMaskBitmap
                    if (mask != null) {
                        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(mask, padRatio = 0.04f)
                        hasForegroundPersonPresence = blobs.any { normBlob ->
                            occludedNormalizedRegions.any { RectF.intersects(it, normBlob) } &&
                                (subjectSpeciesFilter == null || run {
                                    val cropRect = RectF(
                                        normBlob.left * frameW,
                                        normBlob.top * frameH,
                                        normBlob.right * frameW,
                                        normBlob.bottom * frameH
                                    )
                                    val crop = extractRectCrop(bitmap, cropRect)
                                    if (crop != null) {
                                        try {
                                            !subjectSpeciesFilter.isNonHumanOrInanimateBlob(crop)
                                        } finally {
                                            crop.recycle()
                                        }
                                    } else {
                                        false
                                    }
                                })
                        }
                    }
                }
            }

            // Closed-world mask hygiene:
            // 1) In WOMEN_ONLY / MEN_ONLY, never let full-person segmentation leak over rejected genders or faceless blobs.
            // 2) Even in WOMEN_AND_MEN, verify faceless segmentation blobs against AnimalExclusionFilter so rooms/walls/pets never blur.
            var finalMaskBitmap = rawMaskBitmap
            var finalCoverage = rawCoverage

            if (finalMaskBitmap != null) {
                if (personFilter != PersonFilter.WOMEN_AND_MEN) {
                    if (acceptedRegions.isEmpty()) {
                        finalMaskBitmap.recycle()
                        finalMaskBitmap = null
                        finalCoverage = 0
                    } else {
                        finalCoverage = restrictMaskToAcceptedSubjects(
                            maskBitmap = finalMaskBitmap,
                            frameW = frameW,
                            frameH = frameH,
                            acceptedBounds = acceptedRegions.map { it.bounds },
                            rejectedBounds = rejectedBounds
                        )
                        if (finalCoverage <= 0) {
                            finalMaskBitmap.recycle()
                            finalMaskBitmap = null
                        }
                    }
                } else if (acceptedRegions.isEmpty() && subjectSpeciesFilter != null) {
                    val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(finalMaskBitmap, padRatio = 0.05f)
                    val nonHuman = if (blobs.isEmpty()) {
                        true
                    } else {
                        blobs.all { normBlob ->
                            val cropRect = RectF(
                                normBlob.left * bitmap.width,
                                normBlob.top * bitmap.height,
                                normBlob.right * bitmap.width,
                                normBlob.bottom * bitmap.height
                            )
                            val blobCrop = extractRectCrop(bitmap, cropRect)
                            if (blobCrop != null) {
                                try {
                                    subjectSpeciesFilter.isNonHumanOrInanimateBlob(blobCrop)
                                } finally {
                                    blobCrop.recycle()
                                }
                            } else {
                                true
                            }
                        }
                    }
                    if (nonHuman) {
                        finalMaskBitmap.recycle()
                        finalMaskBitmap = null
                        finalCoverage = 0
                    }
                }
            }

            // Image Mode limb extraction (hands/arms and/or legs/feet) strictly bound to matched-gender subjects
            if (!streamMode && (blurLimbHandsArms || blurLimbLegsFeet)) {
                if (acceptedRegions.isNotEmpty()) {
                    for (acceptedFace in acceptedRegions) {
                        val extractedForPerson = detectLimbsForAcceptedPerson(
                            bitmap = bitmap,
                            acceptedFace = acceptedFace,
                            allHumanFaces = allHumanFaceRegions,
                            rejectedBounds = rejectedBounds,
                            includeHandsArms = blurLimbHandsArms,
                            includeLegsFeet = blurLimbLegsFeet
                        )
                        limbRegions.addAll(extractedForPerson)
                    }
                } else if (candidates.isEmpty() && personFilter == PersonFilter.WOMEN_AND_MEN) {
                    // Faceless full-body or visible-limbs photo under WOMEN_AND_MEN: confirm human subject first
                    ensureBodyMaskComputed()
                    val mask = rawMaskBitmap
                    val isConfirmedHumanScene = if (mask != null && subjectSpeciesFilter != null) {
                        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(mask, padRatio = 0.05f)
                        blobs.any { normBlob ->
                            val cropRect = RectF(
                                normBlob.left * frameW,
                                normBlob.top * frameH,
                                normBlob.right * frameW,
                                normBlob.bottom * frameH
                            )
                            val blobCrop = extractRectCrop(bitmap, cropRect)
                            if (blobCrop != null) {
                                try {
                                    !subjectSpeciesFilter.isNonHumanOrInanimateBlob(blobCrop)
                                } finally {
                                    blobCrop.recycle()
                                }
                            } else {
                                false
                            }
                        }
                    } else {
                        rawCoverage >= 2 && subjectSpeciesFilter == null
                    }
                    if (isConfirmedHumanScene) {
                        val fullPoseLimbs = detectLimbsInRect(
                            bitmap = bitmap,
                            cropRect = RectF(0f, 0f, frameW, frameH),
                            referenceScalePx = min(frameW, frameH) * 0.14f,
                            gender = DetectedGender.UNKNOWN,
                            femaleConfidence = 0.5f,
                            confirmedHuman = true,
                            includeHandsArms = blurLimbHandsArms,
                            includeLegsFeet = blurLimbLegsFeet
                        )
                        limbRegions.addAll(fullPoseLimbs)
                    }
                }
            }

            lastFocusedBlurMasks = focusedGenderBlurEngine.refineAndFilterMasks(
                regions = acceptedRegions,
                personFilter = personFilter,
                blurTarget = target,
                nowMs = nowMs,
                frameBitmap = bitmap,
                sourceWidthPx = frameW.toInt(),
                sourceHeightPx = frameH.toInt()
            )

            DetectionMaskResult(
                maskBitmap = finalMaskBitmap,
                faceBounds = acceptedRegions.map { it.bounds },
                personCoveragePercent = finalCoverage,
                detectedFacesCount = acceptedRegions.size,
                processingTimeMs = (SystemClock.elapsedRealtime() - start).coerceAtLeast(1L),
                faceRegions = acceptedRegions,
                rejectedFaceBounds = rejectedBounds,
                limbRegions = limbRegions,
                hasForegroundPersonPresence = hasForegroundPersonPresence ||
                    acceptedRegions.isNotEmpty() ||
                    limbRegions.isNotEmpty()
            )
        } finally {
            if (inferBitmap !== bitmap && !inferBitmap.isRecycled) {
                inferBitmap.recycle()
            }
        }
    }

    private suspend fun emitFastProvisionalResult(
        bitmap: Bitmap,
        candidates: List<MappedFaceCandidate>,
        rawMaskBitmap: Bitmap?,
        rawCoverage: Int,
        needSegmentation: Boolean,
        silhouetteFallbackWhenNoFaces: Boolean,
        personFilter: PersonFilter,
        target: BlurTarget,
        minFemConf: Float,
        maxFemForMale: Float,
        nowMs: Long,
        frameW: Float,
        frameH: Float,
        startElapsedMs: Long,
        audioGenderHint: AudioGenderHint = AudioGenderHint.NONE,
        onProvisionalResult: suspend (DetectionMaskResult) -> Unit
    ) {
        if (candidates.isEmpty()) {
            val isBodyMode = target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES
            if (isBodyMode &&
                personFilter == PersonFilter.WOMEN_AND_MEN &&
                (needSegmentation || silhouetteFallbackWhenNoFaces) &&
                rawMaskBitmap != null &&
                rawCoverage >= 2
            ) {
                onProvisionalResult(
                    DetectionMaskResult(
                        maskBitmap = rawMaskBitmap,
                        faceBounds = emptyList(),
                        personCoveragePercent = rawCoverage,
                        detectedFacesCount = 0,
                        processingTimeMs = (SystemClock.elapsedRealtime() - startElapsedMs).coerceAtLeast(1L),
                        faceRegions = emptyList(),
                        hasForegroundPersonPresence = true
                    )
                )
            }
            return
        }

        val provisionalAccepted = ArrayList<DetectedFaceRegion>(candidates.size)
        val expectedGender = when (personFilter) {
            PersonFilter.WOMEN_ONLY -> DetectedGender.FEMALE
            PersonFilter.MEN_ONLY -> DetectedGender.MALE
            PersonFilter.WOMEN_AND_MEN -> DetectedGender.UNKNOWN
        }
        val oppositeGender = when (personFilter) {
            PersonFilter.WOMEN_ONLY -> DetectedGender.MALE
            PersonFilter.MEN_ONLY -> DetectedGender.FEMALE
            PersonFilter.WOMEN_AND_MEN -> DetectedGender.UNKNOWN
        }

        val inSweep = isReacquisitionSweepActive(nowMs)
        val orderedCandidates = if (inSweep && candidates.size > 1) {
            val midX = frameW * 0.5f
            val midY = frameH * 0.5f
            candidates.sortedByDescending { c ->
                val b = c.region.bounds
                val areaNorm = (b.width() * b.height()) / (frameW * frameH).coerceAtLeast(1f)
                val distNorm = hypot(((b.centerX() - midX) / frameW).toDouble(), ((b.centerY() - midY) / frameH).toDouble()).toFloat()
                areaNorm * 2.4f - distNorm * 0.65f
            }
        } else {
            candidates
        }

        for (i in orderedCandidates.indices) {
            val baseRegion = orderedCandidates[i].region
            val tid = baseRegion.trackingId
            val cachedRevealing = getCachedRevealing(tid)
            val cachedBeard = getCachedBeardScore(tid)
            val normRect = RectF(
                (baseRegion.bounds.left / frameW).coerceIn(0f, 1f),
                (baseRegion.bounds.top / frameH).coerceIn(0f, 1f),
                (baseRegion.bounds.right / frameW).coerceIn(0f, 1f),
                (baseRegion.bounds.bottom / frameH).coerceIn(0f, 1f)
            )
            val cachedState = getCachedGenderState(tid)
                ?: findSpatialSnapshot(normRect, nowMs)?.genderState?.takeIf { it.hasReliableScore }
            val cachedFemaleScore = cachedState?.emaFemaleConf ?: 0.5f

            // Supreme rule FIRST in provisional pass: never allow cachedHuman=false, MEN filter, or oppositeGender
            // to suppress or delay a revealing-female BODY override.
            if (cachedRevealing) {
                val estimatedBody = estimateBodyBoxFromFace(baseRegion.bounds, frameW, frameH)
                val revealingDecision = runUnifiedFourStageAudit(
                    trackId = (tid ?: baseRegion.hashCode()).toString(),
                    faceBox = baseRegion.bounds,
                    bodyBox = estimatedBody,
                    beardScore = cachedBeard,
                    femaleScore = cachedFemaleScore,
                    secondaryMaleAudio = false,
                    isRevealingClothing = true,
                    personFilter = personFilter,
                    target = target,
                    hasExistingLock = cachedState?.isIdentityLocked == true,
                    faceRegion = baseRegion
                )
                if (revealingDecision.isFemaleLingerieOverride) {
                    val overrideGender = when {
                        cachedBeard >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK || cachedFemaleScore <= 0.36f -> DetectedGender.MALE
                        cachedFemaleScore >= 0.62f -> DetectedGender.FEMALE
                        else -> cachedState?.latchedGender ?: DetectedGender.UNKNOWN
                    }
                    provisionalAccepted.add(
                        baseRegion.copy(
                            bounds = estimatedBody,
                            gender = overrideGender,
                            femaleConfidence = cachedFemaleScore,
                            isFullBodyFallback = true,
                            isRevealingBodyOverride = true,
                            matchState = TrackMatchState.MATCHED_LOCKED,
                            isEligibleMatch = true
                        )
                    )
                    continue
                }
            }

            val cachedHuman = getCachedHuman(tid)
            if (cachedHuman == false) continue

            if (personFilter == PersonFilter.WOMEN_AND_MEN) {
                provisionalAccepted.add(
                    baseRegion.copy(
                        matchState = TrackMatchState.MATCHED_LOCKED,
                        isEligibleMatch = true
                    )
                )
                continue
            }

            if (cachedState != null && cachedState.latchedGender == expectedGender && cachedState.isIdentityLocked) {
                provisionalAccepted.add(
                    baseRegion.copy(
                        gender = expectedGender,
                        femaleConfidence = if (expectedGender == DetectedGender.FEMALE) {
                            maxOf(cachedState.emaFemaleConf, minFemConf)
                        } else {
                            minOf(cachedState.emaFemaleConf, maxFemForMale)
                        },
                        matchState = TrackMatchState.MATCHED_LOCKED,
                        isEligibleMatch = true
                    )
                )
                continue
            }
            if (cachedState != null && cachedState.latchedGender == oppositeGender && cachedState.confirmedFrames >= 2) {
                continue
            }

            val classifier = genderClassifier
            var cropStats = CropVisualStats()
            val quickPred = if (classifier != null) {
                val crop = extractAlignedFaceCrop(bitmap, baseRegion)
                if (crop != null) {
                    try {
                        cropStats = estimateCropVisualStats(crop)
                        classifier.classifyFace(crop, highScrutiny = false)
                    } finally {
                        crop.recycle()
                    }
                } else {
                    null
                }
            } else {
                null
            }
            val quickConf = if (quickPred?.hasModelScore == true) quickPred.femaleConfidence else 0.5f
            val hasLockedTrack = cachedState?.isIdentityLocked == true
            val isCleanShavenOrFemaleVisual = cachedBeard <= 0.16f
            val provisionalMaleAudio = !cachedRevealing &&
                !hasLockedTrack &&
                !isCleanShavenOrFemaleVisual &&
                audioGenderHint.isFresh(nowMs) &&
                audioGenderHint.type == AudioGenderHintType.LIKELY_MALE &&
                audioGenderHint.confidence >= 0.68f
            val provisionalFemaleAudio = !hasLockedTrack &&
                audioGenderHint.isFresh(nowMs) &&
                audioGenderHint.type == AudioGenderHintType.LIKELY_FEMALE &&
                audioGenderHint.confidence >= 0.68f
            val auditDecision = runUnifiedFourStageAudit(
                trackId = (tid ?: baseRegion.hashCode()).toString(),
                faceBox = baseRegion.bounds,
                bodyBox = if (cachedRevealing) estimateBodyBoxFromFace(baseRegion.bounds, frameW, frameH) else null,
                beardScore = cachedBeard,
                femaleScore = quickConf,
                secondaryMaleAudio = provisionalMaleAudio,
                secondaryFemaleAudio = provisionalFemaleAudio,
                isRevealingClothing = cachedRevealing,
                personFilter = personFilter,
                target = target,
                hasExistingLock = hasLockedTrack,
                faceRegion = baseRegion,
                isLowLight = cropStats.isLowLight,
                lightingAsymmetry = cropStats.lightingAsymmetry,
                skinSmoothnessScore = cropStats.skinSmoothnessScore,
                browProminenceMaleHint = cropStats.browProminenceMaleHint
            )
            if (auditDecision.isFemaleLingerieOverride) {
                val overrideGender = when {
                    cachedBeard >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK || quickConf <= 0.36f -> DetectedGender.MALE
                    quickConf >= 0.62f -> DetectedGender.FEMALE
                    else -> cachedState?.latchedGender ?: DetectedGender.UNKNOWN
                }
                UnifiedAuditEngine.logAudit(
                    "PersonDetectorEngine",
                    "OVERRIDE_LINGERIE_BODY personFilter=$personFilter selectedCategory=$personFilter trackId=${tid ?: -1} label=$overrideGender confidence=${((maxOf(quickConf, auditDecision.confidence) * 100f).toInt() / 100f)}"
                )
                provisionalAccepted.add(
                    baseRegion.copy(
                        bounds = estimateBodyBoxFromFace(baseRegion.bounds, frameW, frameH),
                        gender = overrideGender,
                        femaleConfidence = quickConf,
                        isFullBodyFallback = true,
                        isRevealingBodyOverride = true,
                        matchState = TrackMatchState.MATCHED_LOCKED,
                        isEligibleMatch = true
                    )
                )
            } else if (auditDecision.forceBlur) {
                UnifiedAuditEngine.logAudit(
                    "PersonDetectorEngine",
                    "PROVISIONAL_PRE_BLUR personFilter=$personFilter selectedCategory=$personFilter trackId=${tid ?: -1} label=${auditDecision.sex} confidence=${((auditDecision.confidence * 100f).toInt() / 100f)}"
                )
                provisionalAccepted.add(
                    baseRegion.copy(
                        gender = expectedGender,
                        femaleConfidence = if (expectedGender == DetectedGender.FEMALE) {
                            maxOf(quickConf, minFemConf)
                        } else {
                            minOf(quickConf, maxFemForMale)
                        },
                        matchState = TrackMatchState.MATCHED_LOCKED,
                        isEligibleMatch = true
                    )
                )
            }
        }

        if (provisionalAccepted.isNotEmpty()) {
            onProvisionalResult(
                DetectionMaskResult(
                    maskBitmap = if (needSegmentation) rawMaskBitmap else null,
                    faceBounds = provisionalAccepted.map { it.bounds },
                    personCoveragePercent = rawCoverage,
                    detectedFacesCount = provisionalAccepted.size,
                    processingTimeMs = (SystemClock.elapsedRealtime() - startElapsedMs).coerceAtLeast(1L),
                    faceRegions = provisionalAccepted,
                    hasForegroundPersonPresence = true
                )
            )
        }
    }

    private fun mapMlKitFace(
        face: Face,
        invScaleX: Float,
        invScaleY: Float,
        frameW: Float,
        frameH: Float
    ): DetectedFaceRegion {
        val box = face.boundingBox
        val bounds = RectF(
            (box.left * invScaleX).coerceIn(0f, frameW),
            (box.top * invScaleY).coerceIn(0f, frameH),
            (box.right * invScaleX).coerceIn(0f, frameW),
            (box.bottom * invScaleY).coerceIn(0f, frameH)
        )

        val contourPts = face.getContour(FaceContour.FACE)?.points?.map { pt ->
            PointF(
                (pt.x * invScaleX).coerceIn(0f, frameW),
                (pt.y * invScaleY).coerceIn(0f, frameH)
            )
        } ?: emptyList()

        val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position?.let { pt ->
            PointF(
                (pt.x * invScaleX).coerceIn(0f, frameW),
                (pt.y * invScaleY).coerceIn(0f, frameH)
            )
        }
        val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position?.let { pt ->
            PointF(
                (pt.x * invScaleX).coerceIn(0f, frameW),
                (pt.y * invScaleY).coerceIn(0f, frameH)
            )
        }

        val leftEyeContour = face.getContour(FaceContour.LEFT_EYE)?.points
        val rightEyeContour = face.getContour(FaceContour.RIGHT_EYE)?.points
        val eyeWidth = when {
            leftEyeContour != null && leftEyeContour.isNotEmpty() -> {
                val minX = leftEyeContour.minOf { it.x }
                val maxX = leftEyeContour.maxOf { it.x }
                (maxX - minX) * invScaleX
            }
            rightEyeContour != null && rightEyeContour.isNotEmpty() -> {
                val minX = rightEyeContour.minOf { it.x }
                val maxX = rightEyeContour.maxOf { it.x }
                (maxX - minX) * invScaleX
            }
            else -> bounds.width() * 0.22f
        }
        val eyeHeight = when {
            leftEyeContour != null && leftEyeContour.isNotEmpty() -> {
                val minY = leftEyeContour.minOf { it.y }
                val maxY = leftEyeContour.maxOf { it.y }
                (maxY - minY) * invScaleY
            }
            rightEyeContour != null && rightEyeContour.isNotEmpty() -> {
                val minY = rightEyeContour.minOf { it.y }
                val maxY = rightEyeContour.maxOf { it.y }
                (maxY - minY) * invScaleY
            }
            else -> bounds.height() * 0.09f
        }

        val tiltFromEyes = if (leftEye != null && rightEye != null && abs(rightEye.x - leftEye.x) > 2f) {
            val screenLeftEye = if (leftEye.x <= rightEye.x) leftEye else rightEye
            val screenRightEye = if (leftEye.x <= rightEye.x) rightEye else leftEye
            Math.toDegrees(
                atan2(
                    (screenRightEye.y - screenLeftEye.y).toDouble(),
                    (screenRightEye.x - screenLeftEye.x).toDouble()
                )
            ).toFloat()
        } else {
            // ML Kit headEulerAngleZ > 0 is counter-clockwise in image; negate so positive = clockwise Canvas.rotate
            -face.headEulerAngleZ
        }
        val screenTiltDeg = tiltFromEyes.coerceIn(-55f, 55f)

        val eyeRad = Math.toRadians(screenTiltDeg.toDouble())
        val eyeUx = kotlin.math.cos(eyeRad).toFloat()
        val eyeUy = kotlin.math.sin(eyeRad).toFloat()

        // Extract exact outermost corners (Right Eye Outer Corner -> Left Eye Outer Corner) along tilted eye axis
        val scaledRightEyeContour = rightEyeContour?.map { pt ->
            PointF(
                (pt.x * invScaleX).coerceIn(0f, frameW),
                (pt.y * invScaleY).coerceIn(0f, frameH)
            )
        }
        val scaledLeftEyeContour = leftEyeContour?.map { pt ->
            PointF(
                (pt.x * invScaleX).coerceIn(0f, frameW),
                (pt.y * invScaleY).coerceIn(0f, frameH)
            )
        }

        val (rightOuterCorner, leftOuterCorner) = when {
            !scaledRightEyeContour.isNullOrEmpty() && !scaledLeftEyeContour.isNullOrEmpty() -> {
                val allEyePts = scaledRightEyeContour + scaledLeftEyeContour
                val minProjPt = allEyePts.minBy { it.x * eyeUx + it.y * eyeUy }
                val maxProjPt = allEyePts.maxBy { it.x * eyeUx + it.y * eyeUy }
                val rAvgProj = scaledRightEyeContour.sumOf { (it.x * eyeUx + it.y * eyeUy).toDouble() } / scaledRightEyeContour.size
                val lAvgProj = scaledLeftEyeContour.sumOf { (it.x * eyeUx + it.y * eyeUy).toDouble() } / scaledLeftEyeContour.size
                if (rAvgProj <= lAvgProj) {
                    minProjPt to maxProjPt
                } else {
                    maxProjPt to minProjPt
                }
            }
            rightEye != null && leftEye != null -> {
                val interDist = hypot((leftEye.x - rightEye.x).toDouble(), (leftEye.y - rightEye.y).toDouble()).toFloat()
                val cornerOffset = max(eyeWidth * 0.56f, interDist * 0.28f)
                val rProj = rightEye.x * eyeUx + rightEye.y * eyeUy
                val lProj = leftEye.x * eyeUx + leftEye.y * eyeUy
                val dir = if (rProj <= lProj) 1f else -1f
                PointF(
                    (rightEye.x - dir * eyeUx * cornerOffset).coerceIn(0f, frameW),
                    (rightEye.y - dir * eyeUy * cornerOffset).coerceIn(0f, frameH)
                ) to PointF(
                    (leftEye.x + dir * eyeUx * cornerOffset).coerceIn(0f, frameW),
                    (leftEye.y + dir * eyeUy * cornerOffset).coerceIn(0f, frameH)
                )
            }
            else -> null to null
        }

        val featureContourIds = intArrayOf(
            FaceContour.LEFT_EYEBROW_TOP,
            FaceContour.RIGHT_EYEBROW_TOP,
            FaceContour.LEFT_EYEBROW_BOTTOM,
            FaceContour.RIGHT_EYEBROW_BOTTOM,
            FaceContour.LEFT_EYE,
            FaceContour.RIGHT_EYE,
            FaceContour.NOSE_BRIDGE,
            FaceContour.NOSE_BOTTOM,
            FaceContour.UPPER_LIP_TOP,
            FaceContour.LOWER_LIP_BOTTOM,
            FaceContour.LEFT_CHEEK,
            FaceContour.RIGHT_CHEEK
        )
        val featurePoints = ArrayList<PointF>(64)
        for (contourId in featureContourIds) {
            face.getContour(contourId)?.points?.forEach { pt ->
                featurePoints.add(
                    PointF(
                        (pt.x * invScaleX).coerceIn(0f, frameW),
                        (pt.y * invScaleY).coerceIn(0f, frameH)
                    )
                )
            }
        }
        val landmarkIds = intArrayOf(
            FaceLandmark.LEFT_EYE,
            FaceLandmark.RIGHT_EYE,
            FaceLandmark.NOSE_BASE,
            FaceLandmark.MOUTH_BOTTOM,
            FaceLandmark.MOUTH_LEFT,
            FaceLandmark.MOUTH_RIGHT,
            FaceLandmark.LEFT_CHEEK,
            FaceLandmark.RIGHT_CHEEK
        )
        for (landmarkId in landmarkIds) {
            face.getLandmark(landmarkId)?.position?.let { pt ->
                featurePoints.add(
                    PointF(
                        (pt.x * invScaleX).coerceIn(0f, frameW),
                        (pt.y * invScaleY).coerceIn(0f, frameH)
                    )
                )
            }
        }

        val envelope = buildFacialFeaturesEnvelope(
            faceBounds = bounds,
            faceContour = contourPts,
            featurePoints = featurePoints,
            headEulerAngleZ = screenTiltDeg,
            headEulerAngleY = face.headEulerAngleY
        )

        return DetectedFaceRegion(
            trackingId = face.trackingId,
            bounds = bounds,
            faceContour = contourPts,
            leftEyeCenter = leftEye,
            rightEyeCenter = rightEye,
            rightEyeOuterCorner = rightOuterCorner,
            leftEyeOuterCorner = leftOuterCorner,
            eyeWidth = eyeWidth,
            eyeHeight = eyeHeight,
            headEulerAngleZ = screenTiltDeg,
            headEulerAngleY = face.headEulerAngleY,
            facialFeaturesBounds = envelope.bounds,
            facialFeaturesContour = envelope.contour
        )
    }

    private data class MappedFaceCandidate(
        val region: DetectedFaceRegion,
        val inferFaceWidthPx: Float,
        val landmarksCoherent: Boolean,
        val featurePointCount: Int
    )

    private suspend fun augmentWithDistantMultiScaleFaces(
        bitmap: Bitmap,
        streamMode: Boolean,
        powerProfile: PowerProfile,
        observationLevel: AiObservationLevel,
        candidates: MutableList<MappedFaceCandidate>
    ) {
        val bw = bitmap.width
        val bh = bitmap.height
        if (bw < 160 || bh < 160) return

        val tileNormRects = if (streamMode) {
            if (candidates.isEmpty()) {
                if (powerProfile == PowerProfile.BATTERY_SAVER) {
                    listOf(RectF(0.04f, 0.02f, 0.96f, 0.78f))
                } else {
                    listOf(
                        RectF(0.04f, 0.02f, 0.96f, 0.78f),
                        RectF(0.04f, 0.24f, 0.96f, 0.98f)
                    )
                }
            } else if ((streamScanSeq and 1) == 0) {
                listOf(RectF(0.00f, 0.04f, 0.62f, 0.80f))
            } else {
                listOf(RectF(0.38f, 0.04f, 1.00f, 0.80f))
            }
        } else if (observationLevel == AiObservationLevel.HUMAN_PRECISION || candidates.size <= 2) {
            listOf(
                RectF(0.10f, 0.04f, 0.90f, 0.68f),
                RectF(0.00f, 0.00f, 0.56f, 0.58f),
                RectF(0.44f, 0.00f, 1.00f, 0.58f),
                RectF(0.00f, 0.42f, 0.56f, 1.00f),
                RectF(0.44f, 0.42f, 1.00f, 1.00f)
            )
        } else {
            listOf(RectF(0.10f, 0.04f, 0.90f, 0.68f))
        }

        val minTileInferSide = when {
            streamMode && powerProfile == PowerProfile.HIGH_PRECISION -> 960
            streamMode -> 860
            powerProfile == PowerProfile.HIGH_PRECISION -> 1120
            else -> 960
        }
        val frameW = bw.toFloat()
        val frameH = bh.toFloat()

        for (normTile in tileNormRects) {
            val left = (normTile.left * frameW).roundToInt().coerceIn(0, bw - 1)
            val top = (normTile.top * frameH).roundToInt().coerceIn(0, bh - 1)
            val right = (normTile.right * frameW).roundToInt().coerceIn(left + 1, bw)
            val bottom = (normTile.bottom * frameH).roundToInt().coerceIn(top + 1, bh)
            val tw = right - left
            val th = bottom - top
            if (tw < 96 || th < 96) continue

            val cropped = runCatching { Bitmap.createBitmap(bitmap, left, top, tw, th) }.getOrNull() ?: continue
            val tileMax = max(tw, th)
            val upScale = if (tileMax < minTileInferSide) {
                (minTileInferSide.toFloat() / tileMax.toFloat()).coerceIn(1f, 2.5f)
            } else {
                1f
            }
            val scaledW = max(96, (tw * upScale).roundToInt())
            val scaledH = max(96, (th * upScale).roundToInt())
            val inferTile = if (scaledW != tw || scaledH != th) {
                Bitmap.createScaledBitmap(cropped, scaledW, scaledH, true)
            } else {
                cropped
            }

            try {
                val tileFaces = runCatching {
                    accurateFaceDetector.process(InputImage.fromBitmap(inferTile, 0)).awaitResult()
                }.getOrDefault(emptyList())
                val tileInvX = tw.toFloat() / inferTile.width.coerceAtLeast(1).toFloat()
                val tileInvY = th.toFloat() / inferTile.height.coerceAtLeast(1).toFloat()

                for (tileFace in tileFaces) {
                    val mappedLocal = mapMlKitFace(tileFace, tileInvX, tileInvY, tw.toFloat(), th.toFloat())
                    val mappedFull = offsetRegion(mappedLocal, left.toFloat(), top.toFloat(), frameW, frameH)
                    val coherent = hasCoherentFacialLandmarks(tileFace, mappedLocal, tileInvX, tileInvY)
                    val overlapIdx = findOverlappingCandidateIndex(candidates, mappedFull.bounds)
                    if (overlapIdx < 0) {
                        candidates.add(
                            MappedFaceCandidate(
                                region = mappedFull,
                                inferFaceWidthPx = tileFace.boundingBox.width().toFloat(),
                                landmarksCoherent = coherent,
                                featurePointCount = mappedFull.facialFeaturesContour.size
                            )
                        )
                    } else {
                        val existing = candidates[overlapIdx]
                        if (existing.region.facialFeaturesContour.size < mappedFull.facialFeaturesContour.size &&
                            (mappedFull.leftEyeCenter != null || existing.region.leftEyeCenter == null)
                        ) {
                            candidates[overlapIdx] = existing.copy(
                                region = mappedFull.copy(trackingId = existing.region.trackingId),
                                inferFaceWidthPx = max(existing.inferFaceWidthPx, tileFace.boundingBox.width().toFloat()),
                                landmarksCoherent = coherent || existing.landmarksCoherent,
                                featurePointCount = mappedFull.facialFeaturesContour.size
                            )
                        }
                    }
                }
            } finally {
                if (inferTile !== cropped && !inferTile.isRecycled) inferTile.recycle()
                if (!cropped.isRecycled) cropped.recycle()
            }
        }
    }

    private suspend fun refineCandidatesWithUpscaledLandmarks(
        bitmap: Bitmap,
        streamMode: Boolean,
        powerProfile: PowerProfile,
        candidates: MutableList<MappedFaceCandidate>
    ) {
        if (candidates.isEmpty()) return
        val bw = bitmap.width.toFloat()
        val bh = bitmap.height.toFloat()
        val targetCropSide = if (!streamMode) 288 else 224
        val maxRefinements = if (streamMode) min(candidates.size, 2) else candidates.size
        var refinedCount = 0

        for (i in candidates.indices) {
            if (refinedCount >= maxRefinements) break
            val c = candidates[i]
            val missingFineLandmarks = c.region.facialFeaturesContour.size < 6 ||
                c.region.facialFeaturesBounds == null ||
                c.region.leftEyeCenter == null ||
                c.region.rightEyeCenter == null
            val smallFaceCutoff = if (streamMode) 72f else 145f
            val isSmallDistantFace = c.inferFaceWidthPx < smallFaceCutoff
            if (!missingFineLandmarks && !isSmallDistantFace) continue
            if (streamMode && powerProfile == PowerProfile.BATTERY_SAVER && !missingFineLandmarks) continue

            val b = c.region.bounds
            val fw = b.width().coerceAtLeast(12f)
            val fh = b.height().coerceAtLeast(12f)
            val cropRect = RectF(
                (b.left - fw * 0.36f).coerceIn(0f, bw),
                (b.top - fh * 0.34f).coerceIn(0f, bh),
                (b.right + fw * 0.36f).coerceIn(0f, bw),
                (b.bottom + fh * 0.32f).coerceIn(0f, bh)
            )
            val rawCrop = extractRectCrop(bitmap, cropRect) ?: continue
            val cropMax = max(rawCrop.width, rawCrop.height).coerceAtLeast(1)
            val scale = targetCropSide.toFloat() / cropMax.toFloat()
            val upW = max(64, (rawCrop.width * scale).roundToInt())
            val upH = max(64, (rawCrop.height * scale).roundToInt())
            val upCrop = if (upW != rawCrop.width || upH != rawCrop.height) {
                Bitmap.createScaledBitmap(rawCrop, upW, upH, true)
            } else {
                rawCrop
            }

            try {
                refinedCount++
                val cropFaces = runCatching {
                    accurateFaceDetector.process(InputImage.fromBitmap(upCrop, 0)).awaitResult()
                }.getOrDefault(emptyList())
                if (cropFaces.isEmpty()) continue

                val invX = rawCrop.width.toFloat() / upCrop.width.coerceAtLeast(1).toFloat()
                val invY = rawCrop.height.toFloat() / upCrop.height.coerceAtLeast(1).toFloat()
                val originX = cropRect.left.roundToInt().toFloat()
                val originY = cropRect.top.roundToInt().toFloat()

                val bestMatch = cropFaces
                    .map { f ->
                        val local = mapMlKitFace(f, invX, invY, rawCrop.width.toFloat(), rawCrop.height.toFloat())
                        val full = offsetRegion(local, originX, originY, bw, bh)
                        Triple(f, local, full)
                    }
                    .maxByOrNull { (_, _, full) -> rectIoU(full.bounds, b) }
                    ?: continue

                val (rawFace, localRegion, fullRegion) = bestMatch
                if (rectIoU(fullRegion.bounds, b) < 0.25f) continue

                val improved = fullRegion.facialFeaturesContour.size >= max(6, c.region.facialFeaturesContour.size) ||
                    (fullRegion.leftEyeCenter != null && fullRegion.rightEyeCenter != null &&
                        (c.region.leftEyeCenter == null || c.region.rightEyeCenter == null))
                if (improved) {
                    val coherent = hasCoherentFacialLandmarks(rawFace, localRegion, invX, invY)
                    candidates[i] = c.copy(
                        region = fullRegion.copy(trackingId = c.region.trackingId),
                        inferFaceWidthPx = rawFace.boundingBox.width().toFloat(),
                        landmarksCoherent = coherent || c.landmarksCoherent,
                        featurePointCount = fullRegion.facialFeaturesContour.size
                    )
                }
            } finally {
                if (upCrop !== rawCrop && !upCrop.isRecycled) upCrop.recycle()
                if (!rawCrop.isRecycled) rawCrop.recycle()
            }
        }
    }

    private suspend fun augmentOccludedRegionsWithUpscaledFaces(
        bitmap: Bitmap,
        occludedNormalizedRegions: List<RectF>,
        candidates: MutableList<MappedFaceCandidate>
    ) {
        val bw = bitmap.width.toFloat()
        val bh = bitmap.height.toFloat()
        if (bw < 64f || bh < 64f) return

        var rescuedCount = 0
        for (occ in occludedNormalizedRegions) {
            val occPx = RectF(
                (occ.left * bw).coerceIn(0f, bw),
                (occ.top * bh).coerceIn(0f, bh),
                (occ.right * bw).coerceIn(0f, bw),
                (occ.bottom * bh).coerceIn(0f, bh)
            )
            if (occPx.width() < 6f || occPx.height() < 6f) continue
            val alreadyMatched = candidates.any { c ->
                RectF.intersects(c.region.bounds, occPx) || rectIoU(c.region.bounds, occPx) >= 0.15f
            }
            if (alreadyMatched) continue

            val padW = occPx.width() * 0.35f
            val padH = occPx.height() * 0.35f
            val cropRect = RectF(
                (occPx.left - padW).coerceIn(0f, bw),
                (occPx.top - padH).coerceIn(0f, bh),
                (occPx.right + padW).coerceIn(0f, bw),
                (occPx.bottom + padH).coerceIn(0f, bh)
            )
            val rawCrop = extractRectCrop(bitmap, cropRect) ?: continue
            val cropMax = max(rawCrop.width, rawCrop.height).coerceAtLeast(1)
            val targetSide = 200
            val scale = (targetSide.toFloat() / cropMax.toFloat()).coerceIn(1f, 3.0f)
            val upW = max(64, (rawCrop.width * scale).roundToInt())
            val upH = max(64, (rawCrop.height * scale).roundToInt())
            val upCrop = if (upW != rawCrop.width || upH != rawCrop.height) {
                Bitmap.createScaledBitmap(rawCrop, upW, upH, true)
            } else {
                rawCrop
            }

            try {
                rescuedCount++
                val cropFaces = runCatching {
                    accurateFaceDetector.process(InputImage.fromBitmap(upCrop, 0)).awaitResult()
                }.getOrDefault(emptyList())
                val invX = rawCrop.width.toFloat() / upCrop.width.coerceAtLeast(1).toFloat()
                val invY = rawCrop.height.toFloat() / upCrop.height.coerceAtLeast(1).toFloat()
                val originX = cropRect.left.roundToInt().toFloat()
                val originY = cropRect.top.roundToInt().toFloat()

                for (face in cropFaces) {
                    val localRegion = mapMlKitFace(face, invX, invY, rawCrop.width.toFloat(), rawCrop.height.toFloat())
                    val fullRegion = offsetRegion(localRegion, originX, originY, bw, bh)
                    if (findOverlappingCandidateIndex(candidates, fullRegion.bounds) < 0) {
                        val coherent = hasCoherentFacialLandmarks(face, localRegion, invX, invY)
                        candidates.add(
                            MappedFaceCandidate(
                                region = fullRegion,
                                inferFaceWidthPx = face.boundingBox.width().toFloat(),
                                landmarksCoherent = coherent,
                                featurePointCount = fullRegion.facialFeaturesContour.size
                            )
                        )
                    }
                }
            } finally {
                if (upCrop !== rawCrop && !upCrop.isRecycled) upCrop.recycle()
                if (!rawCrop.isRecycled) rawCrop.recycle()
            }
        }
    }

    private suspend fun detectPoseGuidedHeadBounds(bitmap: Bitmap, pixelBlob: RectF): RectF? {
        val cropped = extractRectCrop(bitmap, pixelBlob) ?: return null
        var poseInput = cropped
        return try {
            val maxCropSide = max(cropped.width, cropped.height)
            if (maxCropSide > 640) {
                val scale = 640f / maxCropSide.toFloat()
                poseInput = Bitmap.createScaledBitmap(
                    cropped,
                    max(64, (cropped.width * scale).roundToInt()),
                    max(64, (cropped.height * scale).roundToInt()),
                    true
                )
            }
            val pose = runCatching {
                singleImagePoseDetector.process(InputImage.fromBitmap(poseInput, 0)).awaitResult()
            }.getOrNull() ?: return null

            val scaleX = cropped.width.toFloat() / poseInput.width.coerceAtLeast(1).toFloat()
            val scaleY = cropped.height.toFloat() / poseInput.height.coerceAtLeast(1).toFloat()
            val offsetX = pixelBlob.left.roundToInt().toFloat()
            val offsetY = pixelBlob.top.roundToInt().toFloat()

            val headTypes = listOf(
                com.google.mlkit.vision.pose.PoseLandmark.NOSE,
                com.google.mlkit.vision.pose.PoseLandmark.LEFT_EYE,
                com.google.mlkit.vision.pose.PoseLandmark.RIGHT_EYE,
                com.google.mlkit.vision.pose.PoseLandmark.LEFT_EAR,
                com.google.mlkit.vision.pose.PoseLandmark.RIGHT_EAR,
                com.google.mlkit.vision.pose.PoseLandmark.LEFT_MOUTH,
                com.google.mlkit.vision.pose.PoseLandmark.RIGHT_MOUTH
            )
            val pts = headTypes.mapNotNull { type ->
                pose.getPoseLandmark(type)?.takeIf { it.inFrameLikelihood >= 0.35f }?.position?.let { pt ->
                    PointF(offsetX + pt.x * scaleX, offsetY + pt.y * scaleY)
                }
            }
            if (pts.size < 2) return null

            val minX = pts.minOf { it.x }
            val maxX = pts.maxOf { it.x }
            val minY = pts.minOf { it.y }
            val maxY = pts.maxOf { it.y }
            val span = max(maxX - minX, maxY - minY).coerceAtLeast(pixelBlob.width() * 0.22f)
            val padX = span * 0.65f
            val padY = span * 0.75f
            RectF(
                (minX - padX).coerceIn(0f, bitmap.width.toFloat()),
                (minY - padY * 1.1f).coerceIn(0f, bitmap.height.toFloat()),
                (maxX + padX).coerceIn(0f, bitmap.width.toFloat()),
                (maxY + padY).coerceIn(0f, bitmap.height.toFloat())
            ).takeIf { it.width() >= 8f && it.height() >= 8f }
        } finally {
            if (poseInput !== cropped && !poseInput.isRecycled) poseInput.recycle()
            if (!cropped.isRecycled) cropped.recycle()
        }
    }

    private fun computeUpperHeadBustRect(bitmap: Bitmap, pixelBlob: RectF): RectF {
        val bw = bitmap.width.toFloat()
        val bh = bitmap.height.toFloat()
        val isBustOrCloseUp = pixelBlob.height() <= pixelBlob.width() * 1.55f
        val headHeight = if (isBustOrCloseUp) {
            min(pixelBlob.height() * 0.72f, pixelBlob.width() * 1.25f)
        } else {
            min(pixelBlob.height() * 0.42f, pixelBlob.width() * 1.20f)
        }
        return RectF(
            pixelBlob.left.coerceIn(0f, bw),
            pixelBlob.top.coerceIn(0f, bh),
            pixelBlob.right.coerceIn(0f, bw),
            (pixelBlob.top + headHeight).coerceIn(min(bh, pixelBlob.top + 8f), pixelBlob.bottom).coerceIn(0f, bh)
        )
    }

    private fun extractUpperHeadBustCrop(bitmap: Bitmap, pixelBlob: RectF): Bitmap? =
        extractRectCrop(bitmap, computeUpperHeadBustRect(bitmap, pixelBlob))

    private fun offsetRegion(
        region: DetectedFaceRegion,
        dx: Float,
        dy: Float,
        frameW: Float,
        frameH: Float
    ): DetectedFaceRegion {
        fun shiftPt(pt: PointF) = PointF(
            (pt.x + dx).coerceIn(0f, frameW),
            (pt.y + dy).coerceIn(0f, frameH)
        )
        fun shiftRect(r: RectF) = RectF(
            (r.left + dx).coerceIn(0f, frameW),
            (r.top + dy).coerceIn(0f, frameH),
            (r.right + dx).coerceIn(0f, frameW),
            (r.bottom + dy).coerceIn(0f, frameH)
        )
        return region.copy(
            bounds = shiftRect(region.bounds),
            faceContour = region.faceContour.map(::shiftPt),
            leftEyeCenter = region.leftEyeCenter?.let(::shiftPt),
            rightEyeCenter = region.rightEyeCenter?.let(::shiftPt),
            rightEyeOuterCorner = region.rightEyeOuterCorner?.let(::shiftPt),
            leftEyeOuterCorner = region.leftEyeOuterCorner?.let(::shiftPt),
            facialFeaturesBounds = region.facialFeaturesBounds?.let(::shiftRect),
            facialFeaturesContour = region.facialFeaturesContour.map(::shiftPt)
        )
    }

    private fun findOverlappingCandidateIndex(
        candidates: List<MappedFaceCandidate>,
        box: RectF
    ): Int {
        for (i in candidates.indices) {
            val existing = candidates[i].region.bounds
            if (rectIoU(existing, box) >= 0.30f) return i
            if (existing.contains(box.centerX(), box.centerY()) &&
                min(existing.width(), box.width()) / max(1f, max(existing.width(), box.width())) >= 0.55f
            ) {
                return i
            }
        }
        return -1
    }

    private fun rectIoU(a: RectF, b: RectF): Float {
        val il = max(a.left, b.left)
        val it = max(a.top, b.top)
        val ir = min(a.right, b.right)
        val ib = min(a.bottom, b.bottom)
        if (ir <= il || ib <= it) return 0f
        val inter = (ir - il) * (ib - it)
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }

    private fun hasCoherentFacialLandmarks(
        face: Face,
        region: DetectedFaceRegion,
        invScaleX: Float,
        invScaleY: Float
    ): Boolean {
        val leftEye = region.leftEyeCenter
        val rightEye = region.rightEyeCenter
        val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position?.let {
            PointF(it.x * invScaleX, it.y * invScaleY)
        }
        val mouth = face.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position?.let {
            PointF(it.x * invScaleX, it.y * invScaleY)
        }
        if (leftEye != null && rightEye != null) {
            val eyeDy = abs(leftEye.y - rightEye.y)
            val eyeDx = abs(leftEye.x - rightEye.x)
            val faceW = region.bounds.width().coerceAtLeast(1f)
            if (eyeDx < faceW * 0.14f) return false
            if (eyeDy > faceW * 0.65f) return false
            val avgEyeY = (leftEye.y + rightEye.y) * 0.5f
            if (nose != null && nose.y < avgEyeY - region.bounds.height() * 0.04f) return false
            if (mouth != null && mouth.y <= (nose?.y ?: avgEyeY)) return false
        }
        return true
    }

    private fun findSpatialSnapshot(normRect: RectF, nowMs: Long): SpatialTrackSnapshot? {
        synchronized(recentSpatialStates) {
            val iter = recentSpatialStates.iterator()
            var best: SpatialTrackSnapshot? = null
            var bestDist = 0.42f
            while (iter.hasNext()) {
                val snap = iter.next()
                if (nowMs - snap.timestampMs > SPATIAL_SNAPSHOT_TTL_MS) {
                    iter.remove()
                    continue
                }
                val dist = hypot(
                    (snap.normCenterX - normRect.centerX()).toDouble(),
                    (snap.normCenterY - normRect.centerY()).toDouble()
                ).toFloat()
                val ratioW = min(snap.normWidth, normRect.width()) / max(1e-4f, max(snap.normWidth, normRect.width()))
                val matchesFaceRect = dist < bestDist && ratioW > 0.25f
                val matchesUpperBodyBlob = normRect.height() >= snap.normHeight * 1.40f &&
                    snap.normCenterX in (normRect.left - normRect.width() * 0.22f)..(normRect.right + normRect.width() * 0.22f) &&
                    snap.normCenterY in (normRect.top - normRect.height() * 0.12f)..(normRect.top + normRect.height() * 0.65f)
                if (matchesFaceRect) {
                    bestDist = dist
                    best = snap
                } else if (matchesUpperBodyBlob) {
                    val xDist = abs(snap.normCenterX - normRect.centerX())
                    if (xDist < bestDist) {
                        bestDist = xDist
                        best = snap
                    }
                }
            }
            return best
        }
    }

    private fun recordSpatialSnapshot(
        normRect: RectF,
        isHuman: Boolean?,
        genderState: TrackedGenderState?,
        nowMs: Long
    ) {
        synchronized(recentSpatialStates) {
            val snap = SpatialTrackSnapshot(
                normCenterX = normRect.centerX(),
                normCenterY = normRect.centerY(),
                normWidth = normRect.width(),
                normHeight = normRect.height(),
                isHuman = isHuman,
                genderState = genderState,
                timestampMs = nowMs
            )
            val ncx = normRect.centerX()
            val ncy = normRect.centerY()
            val existingIdx = recentSpatialStates.indexOfLast { existing ->
                val dist = hypot(
                    (existing.normCenterX - ncx).toDouble(),
                    (existing.normCenterY - ncy).toDouble()
                ).toFloat()
                val ratioW = min(existing.normWidth, normRect.width()) /
                    max(1e-4f, max(existing.normWidth, normRect.width()))
                dist < 0.15f && ratioW > 0.28f
            }
            if (existingIdx >= 0) {
                recentSpatialStates[existingIdx] = snap
                return
            }
            if (recentSpatialStates.size >= 96) {
                recentSpatialStates.removeFirst()
            }
            recentSpatialStates.addLast(snap)
        }
    }

    private fun extractAlignedFaceCrop(
        bitmap: Bitmap,
        region: DetectedFaceRegion,
        contextScale: Float = 1.28f
    ): Bitmap? {
        val bw = bitmap.width
        val bh = bitmap.height
        if (bw < 12 || bh < 12) return null
        val faceSize = max(region.bounds.width(), region.bounds.height())
        if (faceSize < MIN_FACE_CROP_SIZE_PX) return null

        val minFrameSide = min(bw, bh).coerceAtLeast(24)
        val isCloseUpFace = faceSize >= minFrameSide * 0.55f
        val effectiveContextScale = if (isCloseUpFace) contextScale.coerceAtMost(1.06f) else contextScale
        val cropSize = (faceSize * effectiveContextScale).roundToInt().coerceIn(24, if (isCloseUpFace) minFrameSide else max(bw, bh))
        val outSize = cropSize.coerceIn(64, 256)
        val out = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.rgb(128, 128, 128))

        val rollAngleDeg = if (region.leftEyeCenter != null && region.rightEyeCenter != null) {
            val dx = region.rightEyeCenter.x - region.leftEyeCenter.x
            val dy = region.rightEyeCenter.y - region.leftEyeCenter.y
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            if (dist >= 6f) {
                val eyeRoll = Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                (eyeRoll * 0.82f + region.headEulerAngleZ * 0.18f).coerceIn(-55f, 55f)
            } else {
                region.headEulerAngleZ.coerceIn(-55f, 55f)
            }
        } else {
            region.headEulerAngleZ.coerceIn(-55f, 55f)
        }

        val scale = outSize.toFloat() / cropSize.toFloat()
        val matrix = Matrix().apply {
            postTranslate(-region.bounds.centerX(), -region.bounds.centerY())
            if (abs(rollAngleDeg) > 1.5f) {
                postRotate(-rollAngleDeg)
            }
            postScale(scale, scale)
            postTranslate(outSize * 0.5f, outSize * 0.5f)
        }
        canvas.drawBitmap(bitmap, matrix, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
        return out
    }

    private fun extractBodyCropForFace(bitmap: Bitmap, region: DetectedFaceRegion): Bitmap? {
        val bw = bitmap.width.toFloat()
        val bh = bitmap.height.toFloat()
        val b = region.bounds
        val fw = b.width().coerceAtLeast(8f)
        val fh = b.height().coerceAtLeast(8f)
        val bodyRect = RectF(
            (b.centerX() - fw * 1.25f).coerceIn(0f, bw),
            (b.top - fh * 0.55f).coerceIn(0f, bh),
            (b.centerX() + fw * 1.25f).coerceIn(0f, bw),
            (b.bottom + fh * 2.8f).coerceIn(0f, bh)
        )
        return extractRectCrop(bitmap, bodyRect)
    }

    private fun extractRectCrop(bitmap: Bitmap, rect: RectF): Bitmap? {
        val left = rect.left.roundToInt().coerceIn(0, bitmap.width - 1)
        val top = rect.top.roundToInt().coerceIn(0, bitmap.height - 1)
        val right = rect.right.roundToInt().coerceIn(left + 1, bitmap.width)
        val bottom = rect.bottom.roundToInt().coerceIn(top + 1, bitmap.height)
        val w = right - left
        val h = bottom - top
        if (w < MIN_RECT_CROP_PX || h < MIN_RECT_CROP_PX) return null
        return runCatching { Bitmap.createBitmap(bitmap, left, top, w, h) }.getOrNull()
    }

    private fun buildPersonMaskBitmap(
        buffer: java.nio.ByteBuffer,
        maskW: Int,
        maskH: Int,
        targetW: Int,
        targetH: Int
    ): Pair<Bitmap?, Int> {
        if (maskW <= 0 || maskH <= 0) return null to 0
        buffer.rewind()
        val total = maskW * maskH
        val pixels = IntArray(total)
        var fgCount = 0
        for (i in 0 until total) {
            if (!buffer.hasRemaining()) break
            val conf = buffer.float.coerceIn(0f, 1f)
            if (conf >= 0.48f) {
                fgCount++
                val alpha = (((conf - 0.40f) / 0.60f).coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
                pixels[i] = (alpha shl 24) or 0x00FFFFFF
            } else {
                pixels[i] = Color.TRANSPARENT
            }
        }
        val coverage = ((fgCount * 100f) / total.coerceAtLeast(1)).roundToInt().coerceIn(0, 100)
        if (coverage < 1) return null to 0

        val rawBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        rawBmp.setPixels(pixels, 0, maskW, 0, 0, maskW, maskH)
        return if (maskW == targetW && maskH == targetH) {
            rawBmp to coverage
        } else {
            val scaled = Bitmap.createScaledBitmap(rawBmp, targetW, targetH, true)
            if (scaled !== rawBmp) rawBmp.recycle()
            scaled to coverage
        }
    }

    private fun restrictMaskToAcceptedSubjects(
        maskBitmap: Bitmap,
        frameW: Float,
        frameH: Float,
        acceptedBounds: List<RectF>,
        rejectedBounds: List<RectF>
    ): Int {
        val w = maskBitmap.width
        val h = maskBitmap.height
        if (w <= 0 || h <= 0) return 0
        val pixels = IntArray(w * h)
        maskBitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val acceptedNorm = acceptedBounds.map {
            RectF(it.left / frameW, it.top / frameH, it.right / frameW, it.bottom / frameH)
        }
        val rejectedNorm = rejectedBounds.map {
            RectF(it.left / frameW, it.top / frameH, it.right / frameW, it.bottom / frameH)
        }

        var fgCount = 0
        for (y in 0 until h) {
            val ny = y.toFloat() / h
            for (x in 0 until w) {
                val idx = y * w + x
                val alpha = (pixels[idx] ushr 24) and 0xFF
                if (alpha == 0) continue
                val nx = x.toFloat() / w

                val minAccDist = acceptedNorm.minOfOrNull { acc ->
                    val halfBodyW = max(acc.width() * 2.5f, 0.22f)
                    if (nx in (acc.centerX() - halfBodyW)..(acc.centerX() + halfBodyW) && ny >= acc.top - acc.height() * 0.65f) {
                        abs(nx - acc.centerX())
                    } else {
                        Float.MAX_VALUE
                    }
                } ?: Float.MAX_VALUE

                val minRejDist = rejectedNorm.minOfOrNull { rej ->
                    val halfRejW = max(rej.width() * 1.6f, 0.12f)
                    if (nx in (rej.centerX() - halfRejW)..(rej.centerX() + halfRejW) && ny >= rej.top - rej.height() * 0.45f) {
                        abs(nx - rej.centerX())
                    } else {
                        Float.MAX_VALUE
                    }
                } ?: Float.MAX_VALUE

                if (minAccDist == Float.MAX_VALUE || minRejDist < minAccDist) {
                    pixels[idx] = Color.TRANSPARENT
                } else {
                    fgCount++
                }
            }
        }
        maskBitmap.setPixels(pixels, 0, w, 0, 0, w, h)
        return ((fgCount * 100f) / (w * h).coerceAtLeast(1)).roundToInt().coerceIn(0, 100)
    }

    private suspend fun detectLimbsForAcceptedPerson(
        bitmap: Bitmap,
        acceptedFace: DetectedFaceRegion,
        allHumanFaces: List<DetectedFaceRegion>,
        rejectedBounds: List<RectF>,
        includeHandsArms: Boolean,
        includeLegsFeet: Boolean
    ): List<LimbBlurRegion> {
        val frameW = bitmap.width.toFloat()
        val frameH = bitmap.height.toFloat()
        val fw = acceptedFace.bounds.width().coerceAtLeast(16f)
        val fh = acceptedFace.bounds.height().coerceAtLeast(16f)
        val cx = acceptedFace.bounds.centerX()

        var cropLeft = 0f
        var cropRight = frameW
        if (allHumanFaces.size > 1) {
            val leftNeighbor = allHumanFaces
                .filter { it !== acceptedFace && it.bounds.centerX() < cx - fw * 0.65f }
                .maxByOrNull { it.bounds.centerX() }
            val rightNeighbor = allHumanFaces
                .filter { it !== acceptedFace && it.bounds.centerX() > cx + fw * 0.65f }
                .minByOrNull { it.bounds.centerX() }
            if (leftNeighbor != null) {
                cropLeft = ((leftNeighbor.bounds.centerX() + cx) * 0.5f - fw * 0.30f)
                    .coerceIn(0f, (acceptedFace.bounds.left - fw * 0.4f).coerceAtLeast(0f))
            }
            if (rightNeighbor != null) {
                cropRight = ((rightNeighbor.bounds.centerX() + cx) * 0.5f + fw * 0.30f)
                    .coerceIn((acceptedFace.bounds.right + fw * 0.4f).coerceAtMost(frameW), frameW)
            }
        }
        val cropTop = (acceptedFace.bounds.top - fh * 1.4f).coerceIn(0f, frameH * 0.6f)
        val cropRect = RectF(cropLeft, cropTop, cropRight, frameH)

        val rawLimbs = detectLimbsInRect(
            bitmap = bitmap,
            cropRect = cropRect,
            referenceScalePx = max(fw, fh),
            gender = acceptedFace.gender,
            femaleConfidence = acceptedFace.femaleConfidence,
            confirmedHuman = true,
            includeHandsArms = includeHandsArms,
            includeLegsFeet = includeLegsFeet
        )
        if (rawLimbs.isEmpty() || rejectedBounds.isEmpty()) return rawLimbs

        // Strictly prevent limbs near an unselected/rejected gender face from ever leaking into blur
        return rawLimbs.filter { limb ->
            val distToAccepted = abs(limb.centerX - cx)
            val minDistToRejected = rejectedBounds.minOf { rej -> abs(limb.centerX - rej.centerX()) }
            val insideRejected = rejectedBounds.any { rej -> rej.contains(limb.centerX, limb.centerY) }
            !insideRejected && minDistToRejected >= distToAccepted * 0.85f
        }
    }

    private suspend fun detectLimbsInRect(
        bitmap: Bitmap,
        cropRect: RectF,
        referenceScalePx: Float,
        gender: DetectedGender,
        femaleConfidence: Float,
        confirmedHuman: Boolean,
        includeHandsArms: Boolean,
        includeLegsFeet: Boolean
    ): List<LimbBlurRegion> {
        val frameW = bitmap.width.toFloat()
        val frameH = bitmap.height.toFloat()
        val isFullFrame = cropRect.left <= 1f && cropRect.top <= 1f &&
            cropRect.right >= frameW - 1f && cropRect.bottom >= frameH - 1f

        val cropped = if (isFullFrame) {
            bitmap
        } else {
            extractRectCrop(bitmap, cropRect) ?: return emptyList()
        }
        var poseInput = cropped
        try {
            val maxCropSide = max(cropped.width, cropped.height)
            if (maxCropSide > 960) {
                val scale = 960f / maxCropSide.toFloat()
                val pw = max(64, (cropped.width * scale).roundToInt())
                val ph = max(64, (cropped.height * scale).roundToInt())
                poseInput = Bitmap.createScaledBitmap(cropped, pw, ph, true)
            }
            val scaleX = cropped.width.toFloat() / poseInput.width.coerceAtLeast(1).toFloat()
            val scaleY = cropped.height.toFloat() / poseInput.height.coerceAtLeast(1).toFloat()
            val offsetX = if (isFullFrame) 0f else cropRect.left.roundToInt().toFloat()
            val offsetY = if (isFullFrame) 0f else cropRect.top.roundToInt().toFloat()

            val pose = runCatching {
                singleImagePoseDetector.process(InputImage.fromBitmap(poseInput, 0)).awaitResult()
            }.getOrNull() ?: return emptyList()

            val snap = LimbRegionExtractor.fromMlKitPose(
                pose = pose,
                offsetX = offsetX,
                offsetY = offsetY,
                scaleX = scaleX,
                scaleY = scaleY
            )
            return LimbRegionExtractor.extractLimbRegions(
                pose = snap,
                frameWidth = frameW,
                frameHeight = frameH,
                referenceScalePx = referenceScalePx,
                gender = gender,
                femaleConfidence = femaleConfidence,
                confirmedHuman = confirmedHuman,
                includeHandsArms = includeHandsArms,
                includeLegsFeet = includeLegsFeet
            )
        } finally {
            if (poseInput !== cropped && !poseInput.isRecycled) poseInput.recycle()
            if (cropped !== bitmap && !cropped.isRecycled) cropped.recycle()
        }
    }

    fun close() {
        if (singleSegInitialized) runCatching { singleImageSegmenter.close() }
        if (streamSegInitialized) runCatching { streamSegmenter.close() }
        if (fastBoxFaceInitialized) runCatching { fastBoxFaceDetector.close() }
        if (fastEyeFaceInitialized) runCatching { fastEyeLandmarkDetector.close() }
        if (streamFaceInitialized) runCatching { streamFaceDetector.close() }
        if (accurateFaceInitialized) runCatching { accurateFaceDetector.close() }
        if (singlePoseInitialized) runCatching { singleImagePoseDetector.close() }
        runCatching { genderClassifier?.close() }
        runCatching { subjectSpeciesFilter?.close() }
    }

    companion object {
        const val MIN_DETECTION_SCALE = 0.004f
        const val MIN_TARGET_SIZE = MIN_DETECTION_SCALE
        const val MIN_FACE_CROP_SIZE_PX = 6f
        const val MIN_RECT_CROP_PX = 8
        const val STREAM_MIN_FEMALE_CONFIDENCE = 0.70f
        const val STREAM_MAX_FEMALE_FOR_MALE = 0.30f
        const val SINGLE_FRAME_OVERRIDE_FEMALE_CONF = 0.90f
        const val SINGLE_FRAME_OVERRIDE_MALE_CONF = 0.10f
        const val FAST_TRIAGE_WINDOW_MS = 1000L
        const val FAST_TRIAGE_POLL_MS = 45L
        const val FAST_SCAN_MAX_SIDE_PX = 320
        const val REACQUISITION_WINDOW_MS = 1000L
        const val REACQUISITION_MAX_SIDE_PX = 288
        const val SESSION_LOCK_MAX_IDLE_MS = UnifiedAuditEngine.LOCK_RETENTION_MS
        private const val SPATIAL_SNAPSHOT_TTL_MS = UnifiedAuditEngine.LOCK_RETENTION_MS

        private const val ACCEL_DIR_NAME = "com.google.mlkit.acceleration"
        private const val ACCEL_ANALYTICS_FILE_NAME = "com.google.perception.acceleration_analytics_storage_v2"
        private val accelStoreLock = Any()

        /**
         * Returns true once a tracked subject's gender identity is firmly locked under stream mode,
         * preventing redundant re-interrogation crops or classification flicker while moving L/R.
         */
        fun shouldSkipReinterrogationForLockedIdentity(
            streamMode: Boolean,
            personFilter: PersonFilter,
            cachedHuman: Boolean?,
            genderState: TrackedGenderState?,
            hasVerifiedLockUnderOverlay: Boolean,
            minLockedFrames: Int
        ): Boolean {
            if (!streamMode || personFilter == PersonFilter.WOMEN_AND_MEN) return false
            if (cachedHuman != true || genderState == null) return false
            // Continuous appearance-bound lock (No 3-5s drop / No 2s blink): once identity is locked,
            // verified under overlay, or audio-confirmed with confirmedFrames >= 1, skip heavy periodic
            // re-interrogation unconditionally while the subject stays in the scene.
            return (genderState.isIdentityLocked || hasVerifiedLockUnderOverlay || genderState.audioConfirmedMatch) &&
                genderState.latchedGender != DetectedGender.UNKNOWN &&
                genderState.confirmedFrames >= 1
        }

        /**
         * Uses a fast 45ms polling cadence during the initial <= 1000ms triage window so gender
         * matching settles well within 1 second before locking the unified track identity.
         */
        fun resolveFastTriageRefreshIntervalMs(
            streamMode: Boolean,
            aiObservationLevel: AiObservationLevel,
            genderState: TrackedGenderState?,
            nowMs: Long
        ): Long {
            val firstSeen = genderState?.firstSeenAtMs?.takeIf { it > 0L } ?: nowMs
            val insideOneSecondWindow = streamMode && (nowMs - firstSeen) <= FAST_TRIAGE_WINDOW_MS
            return when {
                insideOneSecondWindow -> FAST_TRIAGE_POLL_MS
                aiObservationLevel == AiObservationLevel.HUMAN_PRECISION -> 95L
                else -> 115L
            }
        }

        /**
         * Scales pixel-space detection coordinates from a downscaled fast re-acquisition sweep
         * bitmap back to the caller's full frame dimensions so overlay rendering stays exact.
         */
        fun scaleDetectionResultToDimensions(
            result: DetectionMaskResult,
            sourceWidth: Int,
            sourceHeight: Int,
            targetWidth: Int,
            targetHeight: Int
        ): DetectionMaskResult {
            if (sourceWidth <= 0 || sourceHeight <= 0 || targetWidth <= 0 || targetHeight <= 0) {
                return result
            }
            if (sourceWidth == targetWidth && sourceHeight == targetHeight) {
                return result
            }
            val sx = targetWidth.toFloat() / sourceWidth.toFloat()
            val sy = targetHeight.toFloat() / sourceHeight.toFloat()
            val sUniform = (sx + sy) * 0.5f

            fun scaleRect(r: RectF): RectF = RectF(r.left * sx, r.top * sy, r.right * sx, r.bottom * sy)
            fun scalePoint(p: PointF): PointF = PointF(p.x * sx, p.y * sy)

            return result.copy(
                faceBounds = result.faceBounds.map(::scaleRect),
                rejectedFaceBounds = result.rejectedFaceBounds.map(::scaleRect),
                faceRegions = result.faceRegions.map { region ->
                    region.copy(
                        bounds = scaleRect(region.bounds),
                        faceContour = region.faceContour.map(::scalePoint),
                        leftEyeCenter = region.leftEyeCenter?.let(::scalePoint),
                        rightEyeCenter = region.rightEyeCenter?.let(::scalePoint),
                        rightEyeOuterCorner = region.rightEyeOuterCorner?.let(::scalePoint),
                        leftEyeOuterCorner = region.leftEyeOuterCorner?.let(::scalePoint),
                        eyeWidth = region.eyeWidth * sx,
                        eyeHeight = region.eyeHeight * sy,
                        facialFeaturesBounds = region.facialFeaturesBounds?.let(::scaleRect),
                        facialFeaturesContour = region.facialFeaturesContour.map(::scalePoint)
                    )
                },
                limbRegions = result.limbRegions.map { limb ->
                    val rad = Math.toRadians(limb.angleDeg.toDouble())
                    val cosA = kotlin.math.cos(rad).toFloat()
                    val sinA = kotlin.math.sin(rad).toFloat()
                    val dirScale = kotlin.math.hypot((cosA * sx).toDouble(), (sinA * sy).toDouble()).toFloat()
                        .takeIf { it > 0.001f } ?: sUniform
                    val normScale = kotlin.math.hypot((-sinA * sx).toDouble(), (cosA * sy).toDouble()).toFloat()
                        .takeIf { it > 0.001f } ?: sUniform
                    limb.copy(
                        centerX = limb.centerX * sx,
                        centerY = limb.centerY * sy,
                        halfLength = limb.halfLength * dirScale,
                        halfThickness = limb.halfThickness * normScale
                    )
                }
            )
        }

        internal fun shouldSuppressLowQualityLock(
            streamMode: Boolean,
            aiObservationLevel: AiObservationLevel,
            personFilter: PersonFilter,
            landmarksCoherent: Boolean,
            rawPrediction: GenderPrediction,
            calibratedConf: Float
        ): Boolean {
            if (!streamMode ||
                aiObservationLevel != AiObservationLevel.HUMAN_PRECISION ||
                personFilter == PersonFilter.WOMEN_AND_MEN
            ) {
                return false
            }
            if (!landmarksCoherent && calibratedConf in 0.26f..0.62f) {
                return true
            }
            val strongDirectionalScore = calibratedConf >= 0.72f || calibratedConf <= 0.28f
            return (!rawPrediction.detailQualityOk || rawPrediction.lightingSkewed) &&
                calibratedConf in 0.36f..0.60f &&
                !strongDirectionalScore
        }

        internal fun isVisionFirstMaleCueBlock(
            personFilter: PersonFilter,
            beardMustacheScore: Float,
            freshVoiceMale: Float,
            calibratedConf: Float
        ): Boolean {
            if (personFilter != PersonFilter.WOMEN_ONLY) return false
            val visualBeardBlock = beardMustacheScore >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK && calibratedConf < 0.78f
            // Vision-First: male voice NEVER blocks a clean-shaven/smooth face or female-leaning visual;
            // only assists alongside genuine facial hair on low visual female scores.
            val borderlineAudioAssist = beardMustacheScore >= 0.38f && freshVoiceMale >= 0.68f && calibratedConf < 0.50f
            return visualBeardBlock || borderlineAudioAssist
        }

        internal fun isVisionFirstFemaleCueBlock(
            personFilter: PersonFilter,
            freshVoiceFemale: Float,
            calibratedConf: Float
        ): Boolean {
            if (personFilter != PersonFilter.MEN_ONLY) return false
            val maleScore = 1f - calibratedConf
            val visualFemaleBlock = calibratedConf >= 0.65f && maleScore < 0.70f
            // Secondary audio assists only on borderline visual scores; NEVER drops a clear visual man.
            val borderlineAudioAssist = calibratedConf in 0.56f..0.64f && freshVoiceFemale >= 0.68f && maleScore < 0.58f
            return visualFemaleBlock || borderlineAudioAssist
        }

        private fun applyCleanFaceAndBeardSignal(
            rawConf: Float,
            hasModelScore: Boolean,
            beardScore: Float,
            visualStats: CropVisualStats,
            isRevealingClothing: Boolean,
            isCloseUpFace: Boolean = false
        ): Float {
            if (!hasModelScore) return rawConf.coerceIn(0f, 1f)
            if (isRevealingClothing) {
                val clamped = rawConf.coerceIn(0f, 1f)
                return if (beardScore < UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK && clamped >= 0.48f) {
                    max(clamped, 0.72f)
                } else {
                    clamped
                }
            }
            val clamped = rawConf.coerceIn(0f, 1f)
            val isCleanShavenSmooth = beardScore <= 0.16f &&
                visualStats.skinSmoothnessScore >= 0.56f &&
                visualStats.browProminenceMaleHint < 0.14f
            val minCleanLiftConf = if (isCloseUpFace) 0.34f else 0.42f
            if (isCleanShavenSmooth && clamped >= minCleanLiftConf) {
                val lift = (0.06f + ((visualStats.skinSmoothnessScore - 0.56f).coerceAtLeast(0f) * 0.14f))
                    .coerceIn(0.06f, 0.12f)
                return (clamped + lift).coerceIn(0f, 1f)
            }
            val isBeardedOrRoughMale = beardScore >= 0.32f ||
                (beardScore > 0.16f && visualStats.skinSmoothnessScore <= 0.34f && visualStats.browProminenceMaleHint >= 0.14f)
            if (isBeardedOrRoughMale && clamped < 0.76f) {
                return (clamped - 0.08f).coerceIn(0f, 1f)
            }
            return clamped
        }

        internal fun estimateBodyBoxFromFace(
            faceBox: RectF,
            frameW: Float,
            frameH: Float
        ): RectF {
            val fw = faceBox.width().coerceAtLeast(16f)
            val fh = faceBox.height().coerceAtLeast(16f)
            return RectF(
                (faceBox.left - fw * 1.10f).coerceIn(0f, frameW),
                (faceBox.top - fh * 0.25f).coerceIn(0f, frameH),
                (faceBox.right + fw * 1.10f).coerceIn(0f, frameW),
                (faceBox.bottom + fh * 4.80f).coerceIn(0f, frameH)
            )
        }

        private data class CropVisualStats(
            val isLowLight: Boolean = false,
            val lightingAsymmetry: Float = 0f,
            val skinSmoothnessScore: Float = 0.5f,
            val browProminenceMaleHint: Float = 0f
        )

        private data class BodySilhouetteHints(
            val shoulderToHipRatio: Float? = null,
            val bodyFemaleHint: Float = 0f,
            val bodyMaleHint: Float = 0f
        )

        /**
         * Fast 8x8 sparse luminance probe (<0.06ms, zero allocation):
         * - Detects low-light & side-lighting asymmetry.
         * - Measures skin-tone-agnostic cheek/jaw smoothness using luminance-normalized local gradients
         *   (works equally across fair, wheat, and dark skin tones — never depends on hue).
         * - Estimates subtle brow-ridge prominence relative to mid-face contrast.
         */
        private fun estimateCropVisualStats(crop: Bitmap): CropVisualStats {
            val w = crop.width
            val h = crop.height
            if (w < 8 || h < 8 || crop.isRecycled) return CropVisualStats()
            val grid = 8
            val lumas = FloatArray(grid * grid)
            var leftSum = 0f
            var rightSum = 0f
            var totalSum = 0f
            var idx = 0
            for (gy in 0 until grid) {
                val py = ((gy + 0.5f) / grid * h).toInt().coerceIn(0, h - 1)
                for (gx in 0 until grid) {
                    val px = ((gx + 0.5f) / grid * w).toInt().coerceIn(0, w - 1)
                    val c = crop.getPixel(px, py)
                    val luma = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)) / 255f
                    lumas[idx++] = luma
                    totalSum += luma
                    if (gx < grid / 2) leftSum += luma else rightSum += luma
                }
            }
            val halfCount = (grid * grid / 2).coerceAtLeast(1)
            val leftMean = leftSum / halfCount
            val rightMean = rightSum / halfCount
            val overallMean = totalSum / (grid * grid)
            val asymmetry = abs(leftMean - rightMean).coerceIn(0f, 1f)

            var varSum = 0f
            for (l in lumas) {
                val d = l - overallMean
                varSum += d * d
            }
            val stdLuma = sqrt((varSum / lumas.size).toDouble()).toFloat().coerceAtLeast(0.06f)

            // Normalized gradient in cheek/jaw band (rows 4..6, cols 1..6) for skin-tone-agnostic smoothness.
            var cheekGradSum = 0f
            var cheekGradCount = 0
            for (gy in 4..6) {
                for (gx in 1..6) {
                    val center = lumas[gy * grid + gx]
                    cheekGradSum += abs(center - lumas[gy * grid + (gx - 1)])
                    cheekGradSum += abs(center - lumas[(gy - 1) * grid + gx])
                    cheekGradCount += 2
                }
            }
            val meanNormGrad = (cheekGradSum / cheekGradCount.coerceAtLeast(1)) / stdLuma
            val smoothness = (1f - (meanNormGrad - 0.18f) / 0.85f).coerceIn(0f, 1f)

            // Brow-band vertical luminance drop (rows 1..2 vs rows 2..3, interior cols 1..6).
            var browGradSum = 0f
            var browCount = 0
            for (gx in 1..6) {
                browGradSum += abs(lumas[1 * grid + gx] - lumas[2 * grid + gx])
                browGradSum += abs(lumas[2 * grid + gx] - lumas[3 * grid + gx])
                browCount += 2
            }
            val browNormGrad = (browGradSum / browCount.coerceAtLeast(1)) / stdLuma
            val browProminence = ((browNormGrad - meanNormGrad - 0.18f) * 0.45f).coerceIn(0f, 0.25f)

            return CropVisualStats(
                isLowLight = overallMean < 0.28f,
                lightingAsymmetry = asymmetry,
                skinSmoothnessScore = smoothness,
                browProminenceMaleHint = browProminence
            )
        }

        /**
         * Fast luminance-edge body silhouette estimator (skin-tone-agnostic, zero allocation)
         * comparing upper-torso (shoulder) width spread to lower-torso (waist/hip) width spread.
         */
        private fun estimateBodySilhouetteHints(bodyCrop: Bitmap?): BodySilhouetteHints {
            if (bodyCrop == null || bodyCrop.isRecycled) return BodySilhouetteHints()
            val w = bodyCrop.width
            val h = bodyCrop.height
            if (w < 16 || h < 24) return BodySilhouetteHints()

            fun measureBandSpan(yRatioStart: Float, yRatioEnd: Float): Float {
                val y0 = (h * yRatioStart).toInt().coerceIn(0, h - 1)
                val y1 = (h * yRatioEnd).toInt().coerceIn(y0, h - 1)
                val steps = 3
                var spanSum = 0f
                var valid = 0
                for (s in 0 until steps) {
                    val py = if (steps == 1) y0 else y0 + ((y1 - y0) * s / (steps - 1))
                    val cols = 16
                    var firstEdge = -1
                    var lastEdge = -1
                    var prevLuma = -1f
                    for (gx in 0 until cols) {
                        val px = ((gx + 0.5f) / cols * w).toInt().coerceIn(0, w - 1)
                        val c = bodyCrop.getPixel(px, py)
                        val luma = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)) / 255f
                        if (prevLuma >= 0f && abs(luma - prevLuma) >= 0.08f) {
                            if (firstEdge < 0) firstEdge = gx
                            lastEdge = gx
                        }
                        prevLuma = luma
                    }
                    if (firstEdge >= 0 && lastEdge > firstEdge) {
                        spanSum += (lastEdge - firstEdge).toFloat() / cols
                        valid++
                    }
                }
                return if (valid > 0) spanSum / valid else 0f
            }

            val shoulderSpan = measureBandSpan(0.10f, 0.28f)
            val hipSpan = measureBandSpan(0.54f, 0.78f)
            if (shoulderSpan <= 0.12f || hipSpan <= 0.12f) return BodySilhouetteHints()
            val ratio = (shoulderSpan / hipSpan).coerceIn(0.55f, 1.85f)
            val femaleHint = if (ratio <= 1.06f) ((1.08f - ratio) * 0.75f).coerceIn(0f, 0.30f) else 0f
            val maleHint = if (ratio >= 1.24f) ((ratio - 1.20f) * 0.65f).coerceIn(0f, 0.28f) else 0f
            return BodySilhouetteHints(
                shoulderToHipRatio = ratio,
                bodyFemaleHint = femaleHint,
                bodyMaleHint = maleHint
            )
        }

        private fun runUnifiedFourStageAudit(
            trackId: String,
            faceBox: RectF?,
            bodyBox: RectF?,
            beardScore: Float,
            femaleScore: Float,
            secondaryMaleAudio: Boolean,
            isRevealingClothing: Boolean,
            personFilter: PersonFilter,
            target: BlurTarget,
            hasExistingLock: Boolean,
            faceRegion: DetectedFaceRegion? = null,
            bodyFemaleHint: Float = 0f,
            isLowLight: Boolean = false,
            lightingAsymmetry: Float = 0f,
            skinSmoothnessScore: Float = 0.5f,
            browProminenceMaleHint: Float = 0f,
            bodyMaleHint: Float = 0f,
            shoulderToHipRatio: Float? = null,
            secondaryFemaleAudio: Boolean = false,
            hasExposedLimbs: Boolean = false
        ): AuditFeatureDecision {
            val clampedFemale = femaleScore.coerceIn(0f, 1f)
            val category = if (personFilter == PersonFilter.MEN_ONLY) {
                TargetGender.MEN
            } else {
                TargetGender.WOMEN
            }
            val mode = when (target) {
                BlurTarget.EYES_ONLY -> BlurMode.EYES
                BlurTarget.FULL_FACE -> BlurMode.FACE
                BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> BlurMode.BODY
            }
            val suppressMaleAudio = isRevealingClothing ||
                hasExistingLock ||
                beardScore <= 0.16f
            return UnifiedAuditEngine.evaluateFeatureAudit(
                input = AuditFeatureInput(
                    trackId = trackId,
                    faceBox = faceBox,
                    bodyBox = bodyBox,
                    beardMustacheScore = beardScore,
                    maleVisualScore = (1f - clampedFemale).coerceIn(0f, 1f),
                    femaleVisualScore = clampedFemale,
                    bodyFemaleHint = bodyFemaleHint,
                    secondaryMaleAudio = secondaryMaleAudio && !suppressMaleAudio,
                    secondaryFemaleAudio = secondaryFemaleAudio && !hasExistingLock,
                    isRevealingClothing = isRevealingClothing,
                    faceContour = faceRegion?.faceContour ?: emptyList(),
                    leftEyeCenter = faceRegion?.leftEyeCenter,
                    rightEyeCenter = faceRegion?.rightEyeCenter,
                    eyeWidth = faceRegion?.eyeWidth ?: 0f,
                    eyeHeight = faceRegion?.eyeHeight ?: 0f,
                    headEulerAngleZ = faceRegion?.headEulerAngleZ ?: 0f,
                    headEulerAngleY = faceRegion?.headEulerAngleY ?: 0f,
                    lightingAsymmetry = lightingAsymmetry,
                    isLowLight = isLowLight,
                    skinSmoothnessScore = skinSmoothnessScore,
                    browProminenceMaleHint = browProminenceMaleHint,
                    bodyMaleHint = bodyMaleHint,
                    shoulderToHipRatio = shoulderToHipRatio,
                    hasExposedLimbs = hasExposedLimbs
                ),
                selectedGender = category,
                selectedMode = mode,
                hasExistingLock = hasExistingLock
            )
        }

        private fun maybeBuildRevealingOverrideRegion(
            revealing: Boolean,
            region: DetectedFaceRegion,
            beardScore: Float,
            frameW: Float,
            frameH: Float,
            bodyFemaleHint: Float = 0f,
            bodyMaleHint: Float = 0f,
            shoulderToHipRatio: Float? = null,
            visualStats: CropVisualStats = CropVisualStats()
        ): DetectedFaceRegion? {
            if (!revealing) return null
            val bodyBox = estimateBodyBoxFromFace(region.bounds, frameW, frameH)
            val decision = runUnifiedFourStageAudit(
                trackId = (region.trackingId ?: region.hashCode()).toString(),
                faceBox = region.bounds,
                bodyBox = bodyBox,
                beardScore = beardScore,
                femaleScore = region.femaleConfidence,
                secondaryMaleAudio = (region.voiceMaleScore ?: 0f) >= 0.58f,
                secondaryFemaleAudio = (region.voiceFemaleScore ?: 0f) >= 0.58f,
                isRevealingClothing = true,
                personFilter = PersonFilter.MEN_ONLY,
                target = BlurTarget.FULL_PERSON,
                hasExistingLock = false,
                faceRegion = region,
                bodyFemaleHint = bodyFemaleHint,
                isLowLight = visualStats.isLowLight,
                lightingAsymmetry = visualStats.lightingAsymmetry,
                skinSmoothnessScore = visualStats.skinSmoothnessScore,
                browProminenceMaleHint = visualStats.browProminenceMaleHint,
                bodyMaleHint = bodyMaleHint,
                shoulderToHipRatio = shoulderToHipRatio,
                hasExposedLimbs = true
            )
            if (!decision.isFemaleLingerieOverride) return null
            val overrideGender = when {
                beardScore >= UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK || region.femaleConfidence <= 0.36f -> DetectedGender.MALE
                region.femaleConfidence >= 0.62f -> DetectedGender.FEMALE
                else -> region.gender
            }
            return region.copy(
                bounds = bodyBox,
                gender = overrideGender,
                femaleConfidence = region.femaleConfidence.coerceIn(0f, 1f),
                isFullBodyFallback = true,
                isRevealingBodyOverride = true,
                matchState = TrackMatchState.MATCHED_LOCKED,
                isEligibleMatch = true
            )
        }

        private fun maybeBuildRevealingBlobOverride(
            isRevealingClothing: Boolean,
            hasFace: Boolean,
            pixelBlob: RectF,
            combinedBodyBias: Float
        ): DetectedFaceRegion? {
            if (!isRevealingClothing) return null
            val femaleScore = (0.50f + combinedBodyBias).coerceIn(0f, 1f)
            val beardScore = if (combinedBodyBias <= -0.14f) 0.7f else 0f
            val decision = runUnifiedFourStageAudit(
                trackId = "blob_${pixelBlob.hashCode()}",
                faceBox = if (hasFace) pixelBlob else null,
                bodyBox = pixelBlob,
                beardScore = beardScore,
                femaleScore = femaleScore,
                secondaryMaleAudio = false,
                isRevealingClothing = true,
                personFilter = PersonFilter.MEN_ONLY,
                target = BlurTarget.FULL_PERSON,
                hasExistingLock = false,
                bodyFemaleHint = combinedBodyBias.coerceAtLeast(0f) * 2.5f,
                bodyMaleHint = (-combinedBodyBias).coerceAtLeast(0f) * 2.5f
            )
            if (!decision.isFemaleLingerieOverride) return null
            val overrideGender = when {
                combinedBodyBias <= -0.08f -> DetectedGender.MALE
                combinedBodyBias >= 0.08f -> DetectedGender.FEMALE
                else -> DetectedGender.UNKNOWN
            }
            return DetectedFaceRegion(
                trackingId = null,
                bounds = pixelBlob,
                gender = overrideGender,
                femaleConfidence = femaleScore,
                isFullBodyFallback = true,
                isRevealingBodyOverride = true,
                matchState = TrackMatchState.MATCHED_LOCKED,
                isEligibleMatch = true
            )
        }

        private fun resolveDualAuditWomanBounds(
            wantsHeadOnlyTarget: Boolean,
            target: BlurTarget,
            pixelBlob: RectF,
            seededHeadBounds: RectF?,
            poseHeadRect: RectF?,
            upperHeadRect: RectF,
            shouldTransferToBody: Boolean
        ): RectF {
            val useAutoBodyFallback = wantsHeadOnlyTarget &&
                target != BlurTarget.EYES_ONLY &&
                seededHeadBounds == null &&
                poseHeadRect == null &&
                shouldTransferToBody
            return when {
                !wantsHeadOnlyTarget || useAutoBodyFallback -> pixelBlob
                seededHeadBounds != null -> seededHeadBounds
                poseHeadRect != null -> poseHeadRect
                else -> upperHeadRect
            }
        }

        private fun resolveDualAuditManBounds(
            wantsHeadOnlyTarget: Boolean,
            target: BlurTarget,
            pixelBlob: RectF,
            seededHeadBounds: RectF?,
            poseHeadRect: RectF?,
            upperHeadRect: RectF,
            shouldTransferToBody: Boolean
        ): RectF = resolveDualAuditWomanBounds(
            wantsHeadOnlyTarget = wantsHeadOnlyTarget,
            target = target,
            pixelBlob = pixelBlob,
            seededHeadBounds = seededHeadBounds,
            poseHeadRect = poseHeadRect,
            upperHeadRect = upperHeadRect,
            shouldTransferToBody = shouldTransferToBody
        )

        /**
         * Female-First Before Child-Reject Zero-Leak exclusion guard.
         * Decouples childExclusionScore from target acceptance via [UnifiedAuditEngine]:
         * - NEVER blocks a target with an active SessionLock ([genderState.isIdentityLocked] or [genderState.audioConfirmedMatch]).
         * - NEVER blocks a visually matched woman (emaFemaleConf >= 0.56f) as an uncertain child.
         */
        fun isLikelyChildOrAmbiguousMatch(
            genderState: TrackedGenderState,
            personFilter: PersonFilter
        ): Boolean {
            if (personFilter == PersonFilter.WOMEN_AND_MEN) return false
            if (!genderState.isLikelyJuvenile) return false
            val expectedGender = when (personFilter) {
                PersonFilter.WOMEN_ONLY -> DetectedGender.FEMALE
                PersonFilter.MEN_ONLY -> DetectedGender.MALE
                PersonFilter.WOMEN_AND_MEN -> DetectedGender.UNKNOWN
            }
            val hasActiveLock = (genderState.isIdentityLocked || genderState.audioConfirmedMatch) &&
                genderState.latchedGender == expectedGender
            if (hasActiveLock) return false
            val childExclusionScore = 0.92f
            return when (personFilter) {
                PersonFilter.WOMEN_ONLY -> UnifiedAuditEngine.isHardChildBlocked(
                    childExclusionScore = childExclusionScore,
                    targetAcceptanceScore = genderState.emaFemaleConf,
                    selectedGender = TargetGender.WOMEN,
                    hasActiveSessionLock = false
                )
                PersonFilter.MEN_ONLY -> UnifiedAuditEngine.isHardChildBlocked(
                    childExclusionScore = childExclusionScore,
                    targetAcceptanceScore = 1f - genderState.emaFemaleConf,
                    selectedGender = TargetGender.MEN,
                    hasActiveSessionLock = false
                )
                PersonFilter.WOMEN_AND_MEN -> false
            }
        }

        fun shouldAcceptStreamTarget(
            region: DetectedFaceRegion,
            genderState: TrackedGenderState?,
            personFilter: PersonFilter,
            observationLevel: AiObservationLevel = AiObservationLevel.BALANCED_AUDIT,
            confidenceThreshold: Float = STREAM_MIN_FEMALE_CONFIDENCE
        ): Boolean {
            if (personFilter == PersonFilter.WOMEN_AND_MEN) return true
            val state = genderState ?: return false
            val femaleVotes = state.recentVotes.count { it == DetectedGender.FEMALE }
            val maleVotes = state.recentVotes.count { it == DetectedGender.MALE }
            val (minFemConf, maxFemForMale) = StrictPersonFilterEngine.resolveThresholdsForSettings(
                personFilter = personFilter,
                observationLevel = observationLevel,
                confidenceThreshold = confidenceThreshold
            )
            val strictGender = StrictPersonFilterEngine.resolveStrictGender(
                region = region,
                minFemaleConfidence = minFemConf,
                maxFemaleConfidenceForMale = maxFemForMale
            )
            // Female-First Before Child-Reject: check active SessionLock and clear visual match BEFORE child exclusion.
            if (personFilter == PersonFilter.WOMEN_ONLY) {
                val womenProfile = com.example.shared.SharedStrictFilterEngine.resolveAsymmetricAuditProfile(
                    com.example.shared.SharedPersonFilter.WOMEN_ONLY
                )
                val lockedFemaleHold = (state.isIdentityLocked || state.audioConfirmedMatch) &&
                    state.latchedGender == DetectedGender.FEMALE &&
                    state.confirmedFrames >= 1 &&
                    !(maleVotes >= womenProfile.oppositeVotesToUnlock &&
                        femaleVotes <= 1 &&
                        state.emaFemaleConf <= womenProfile.unlockEmaLimit)
                if (lockedFemaleHold) return true
                // Scoped audio memory fallback: strictly target-bound, zero male votes
                if (state.audioConfirmedMatch &&
                    state.latchedGender == DetectedGender.FEMALE &&
                    state.emaFemaleConf >= 0.56f &&
                    maleVotes == 0
                ) return true
            }
            if (isLikelyChildOrAmbiguousMatch(state, personFilter)) return false
            return when (personFilter) {
                PersonFilter.WOMEN_ONLY -> {
                    val femaleAcceptFloor = (minFemConf - 0.14f).coerceIn(0.56f, 0.68f)
                    // Decoupled visual fallback for dim/angled/silent real women:
                    // only activates when Zero-Leak exclusions (child/ambiguity + maleVotes == 0) are clean.
                    val cleanFemaleIdentity = maleVotes == 0 &&
                        (state.latchedGender == DetectedGender.FEMALE || strictGender == DetectedGender.FEMALE) &&
                        state.emaFemaleConf >= femaleAcceptFloor
                    val decoupledFallbackAccepted = cleanFemaleIdentity && when (observationLevel) {
                        AiObservationLevel.HUMAN_PRECISION ->
                            state.confirmedFrames >= 3 && femaleVotes >= 3
                        AiObservationLevel.BALANCED_AUDIT ->
                            state.confirmedFrames >= 2 && femaleVotes >= 2
                        AiObservationLevel.FAST_RESPONSE ->
                            state.confirmedFrames >= 1
                    }
                    if (decoupledFallbackAccepted) return true
                    if (strictGender != DetectedGender.FEMALE) return false
                    when (observationLevel) {
                        AiObservationLevel.HUMAN_PRECISION -> {
                            val deeplyLocked = state.confirmedFrames >= 4 &&
                                state.latchedGender == DetectedGender.FEMALE
                            val consensusMet = if (deeplyLocked) {
                                femaleVotes >= 1 && (maleVotes <= 1 || femaleVotes >= maleVotes + 2)
                            } else {
                                state.confirmedFrames >= 3 && femaleVotes >= 3 && maleVotes == 0
                            }
                            consensusMet && state.emaFemaleConf >= minFemConf
                        }
                        AiObservationLevel.BALANCED_AUDIT -> {
                            val multiFrameConsensus = state.confirmedFrames >= 2 &&
                                femaleVotes >= 2 &&
                                (maleVotes == 0 || femaleVotes >= maleVotes + 2)
                            val overwhelmingSingleFrame = state.confirmedFrames >= 1 &&
                                state.emaFemaleConf >= maxOf(SINGLE_FRAME_OVERRIDE_FEMALE_CONF, minFemConf + 0.12f) &&
                                maleVotes == 0 &&
                                abs(region.headEulerAngleY) < 20f
                            multiFrameConsensus || overwhelmingSingleFrame
                        }
                        AiObservationLevel.FAST_RESPONSE -> {
                            val deeplyLocked = state.confirmedFrames >= 4 &&
                                state.latchedGender == DetectedGender.FEMALE &&
                                femaleVotes >= maleVotes + 1
                            state.confirmedFrames >= 1 &&
                                state.emaFemaleConf >= minFemConf &&
                                (maleVotes == 0 || deeplyLocked)
                        }
                    }
                }
                PersonFilter.MEN_ONLY -> {
                    val lockedMaleHold = (state.isIdentityLocked || state.audioConfirmedMatch) &&
                        state.latchedGender == DetectedGender.MALE &&
                        state.confirmedFrames >= 1 &&
                        !(femaleVotes >= 6 && maleVotes <= 1 && state.emaFemaleConf >= 0.76f)
                    if (lockedMaleHold) return true
                    if (state.audioConfirmedMatch &&
                        state.latchedGender == DetectedGender.MALE &&
                        state.emaFemaleConf <= minOf(0.30f, maxFemForMale) &&
                        femaleVotes == 0
                    ) return true
                    if (strictGender != DetectedGender.MALE) return false
                    when (observationLevel) {
                        AiObservationLevel.HUMAN_PRECISION -> {
                            val deeplyLocked = state.confirmedFrames >= 4 &&
                                state.latchedGender == DetectedGender.MALE
                            val consensusMet = if (deeplyLocked) {
                                maleVotes >= 1 && (femaleVotes <= 1 || maleVotes >= femaleVotes + 2)
                            } else {
                                state.confirmedFrames >= 3 && maleVotes >= 3 && femaleVotes == 0
                            }
                            consensusMet && state.emaFemaleConf <= maxFemForMale
                        }
                        AiObservationLevel.BALANCED_AUDIT -> {
                            val multiFrameConsensus = state.confirmedFrames >= 2 &&
                                maleVotes >= 2 &&
                                (femaleVotes == 0 || maleVotes >= femaleVotes + 2)
                            val overwhelmingSingleFrame = state.confirmedFrames >= 1 &&
                                state.emaFemaleConf <= minOf(SINGLE_FRAME_OVERRIDE_MALE_CONF, maxFemForMale - 0.12f) &&
                                femaleVotes == 0 &&
                                abs(region.headEulerAngleY) < 20f
                            multiFrameConsensus || overwhelmingSingleFrame
                        }
                        AiObservationLevel.FAST_RESPONSE -> {
                            val deeplyLocked = state.confirmedFrames >= 4 &&
                                state.latchedGender == DetectedGender.MALE &&
                                maleVotes >= femaleVotes + 1
                            state.confirmedFrames >= 1 &&
                                state.emaFemaleConf <= maxFemForMale &&
                                (femaleVotes == 0 || deeplyLocked)
                        }
                    }
                }
                PersonFilter.WOMEN_AND_MEN -> true
            }
        }

        fun ensureMlKitAccelerationStoreReady(context: Context?) {
            if (context == null) return
            synchronized(accelStoreLock) {
                val rootDirs = listOfNotNull(
                    runCatching { context.filesDir }.getOrNull(),
                    runCatching { context.noBackupFilesDir }.getOrNull()
                ).distinctBy { it.absolutePath }
                for (rootDir in rootDirs) {
                    runCatching {
                        if (!rootDir.exists()) {
                            rootDir.mkdirs()
                        }
                        val accelDir = File(rootDir, ACCEL_DIR_NAME)
                        if (accelDir.exists() && !accelDir.isDirectory) {
                            accelDir.delete()
                        }
                        if (!accelDir.exists()) {
                            accelDir.mkdirs()
                        }
                        val analyticsFile = File(accelDir, ACCEL_ANALYTICS_FILE_NAME)
                        if (analyticsFile.exists() && analyticsFile.isDirectory) {
                            analyticsFile.deleteRecursively()
                        }
                        if (!analyticsFile.exists()) {
                            analyticsFile.createNewFile()
                        }
                    }
                }
            }
        }

        fun shouldBlurFace(gender: DetectedGender, filter: PersonFilter): Boolean {
            val dummyRegion = DetectedFaceRegion(
                trackingId = null,
                bounds = RectF(),
                gender = gender,
                femaleConfidence = when (gender) {
                    DetectedGender.FEMALE -> 1f
                    DetectedGender.MALE -> 0f
                    DetectedGender.UNKNOWN -> 0.5f
                }
            )
            val resolved = StrictPersonFilterEngine.resolveStrictGender(dummyRegion)
            return when (filter) {
                PersonFilter.WOMEN_ONLY -> resolved == DetectedGender.FEMALE
                PersonFilter.MEN_ONLY -> resolved == DetectedGender.MALE
                PersonFilter.WOMEN_AND_MEN -> true
            }
        }

        fun filterFacesByPersonFilter(
            faces: List<DetectedFaceRegion>,
            filter: PersonFilter
        ): List<DetectedFaceRegion> {
            return if (filter == PersonFilter.WOMEN_AND_MEN) {
                faces
            } else {
                StrictPersonFilterEngine.filterRegions(faces, filter).acceptedRegions
            }
        }

        fun shouldBlurRegion(region: DetectedFaceRegion, filter: PersonFilter): Boolean {
            val resolved = StrictPersonFilterEngine.resolveStrictGender(region)
            return when (filter) {
                PersonFilter.WOMEN_ONLY -> resolved == DetectedGender.FEMALE
                PersonFilter.MEN_ONLY -> resolved == DetectedGender.MALE
                PersonFilter.WOMEN_AND_MEN -> true
            }
        }

        fun resolveGenderWithHysteresis(
            prevState: TrackedGenderState?,
            prediction: GenderPrediction,
            nowMs: Long = safeElapsedRealtime(),
            headYawDeg: Float = 0f,
            beardMustacheScore: Float? = null,
            isRevealingLocked: Boolean = false
        ): TrackedGenderState {
            val sharedPrev = prevState?.let {
                SharedGenderTrackState(
                    emaFemaleConf = it.emaFemaleConf,
                    latchedGender = it.latchedGender.toShared(),
                    hasReliableScore = it.hasReliableScore,
                    confirmedFrames = it.confirmedFrames,
                    lastClassifiedAtMs = it.lastClassifiedAtMs,
                    recentVotes = it.recentVotes.map { vote -> vote.toShared() }
                )
            }
            val sharedNext = SharedGenderHysteresis.resolveGenderWithHysteresis(
                prevState = sharedPrev,
                femaleConfidence = prediction.femaleConfidence,
                hasModelScore = prediction.hasModelScore,
                viewsConsistent = prediction.viewsConsistent,
                nowMs = nowMs,
                headYawDeg = headYawDeg
            )
            val preservedFirstSeen = prevState?.firstSeenAtMs?.takeIf { it > 0L } ?: nowMs
            val nextLatched = sharedNext.latchedGender.toAndroid()
            val rawFlippedByConsensus = prevState != null &&
                prevState.latchedGender != DetectedGender.UNKNOWN &&
                nextLatched != prevState.latchedGender
            val blockFemaleReverseFlip = rawFlippedByConsensus &&
                prevState?.isIdentityLocked == true &&
                prevState.latchedGender == DetectedGender.FEMALE &&
                (isRevealingLocked ||
                    (beardMustacheScore != null && beardMustacheScore < UnifiedAuditEngine.BEARD_MUSTACHE_ENTRY_BLOCK))
            val effectiveLatched = if (blockFemaleReverseFlip) prevState!!.latchedGender else nextLatched
            val effectiveEma = if (blockFemaleReverseFlip) prevState!!.emaFemaleConf else sharedNext.emaFemaleConf
            val flippedByConsensus = rawFlippedByConsensus && !blockFemaleReverseFlip
            val matchingVotes = sharedNext.recentVotes.count { it == sharedNext.latchedGender }
            val oppositeVotes = sharedNext.recentVotes.count {
                it != com.example.shared.SharedGender.UNKNOWN && it != sharedNext.latchedGender
            }
            val becameLocked = if (flippedByConsensus) {
                false
            } else {
                (prevState?.isIdentityLocked == true) ||
                    (sharedNext.confirmedFrames >= 2 && effectiveLatched != DetectedGender.UNKNOWN &&
                        (effectiveEma >= 0.72f || effectiveEma <= 0.28f)) ||
                    (sharedNext.confirmedFrames >= 3 && effectiveLatched != DetectedGender.UNKNOWN &&
                        matchingVotes >= 3 && oppositeVotes == 0)
            }
            val preserveLockOnSilentOrMissingScore = prevState != null &&
                (prevState.isIdentityLocked || prevState.audioConfirmedMatch) &&
                !flippedByConsensus &&
                !prediction.hasModelScore
            return TrackedGenderState(
                emaFemaleConf = effectiveEma,
                latchedGender = effectiveLatched,
                hasReliableScore = sharedNext.hasReliableScore,
                confirmedFrames = sharedNext.confirmedFrames,
                lastClassifiedAtMs = sharedNext.lastClassifiedAtMs,
                recentVotes = if (blockFemaleReverseFlip) prevState!!.recentVotes else sharedNext.recentVotes.map { it.toAndroid() },
                firstSeenAtMs = preservedFirstSeen,
                isIdentityLocked = when {
                    blockFemaleReverseFlip -> true
                    preserveLockOnSilentOrMissingScore -> prevState.isIdentityLocked
                    prevState?.isIdentityLocked == true && !flippedByConsensus -> true
                    prediction.isLikelyJuvenile && prediction.femaleConfidence in 0.25f..0.55f -> false
                    else -> becameLocked
                },
                unifiedTrackId = prevState?.unifiedTrackId,
                isLikelyJuvenile = if (blockFemaleReverseFlip || preserveLockOnSilentOrMissingScore || (prevState?.isIdentityLocked == true && !flippedByConsensus)) false else prediction.isLikelyJuvenile,
                audioConfirmedMatch = prevState?.audioConfirmedMatch == true
            )
        }

        data class FacialFeaturesEnvelope(
            val bounds: RectF?,
            val contour: List<PointF>
        )

        internal fun buildFacialFeaturesEnvelope(
            faceBounds: RectF,
            faceContour: List<PointF>,
            featurePoints: List<PointF>,
            headEulerAngleZ: Float = 0f,
            headEulerAngleY: Float = 0f
        ): FacialFeaturesEnvelope {
            if (featurePoints.size < 4) {
                return FacialFeaturesEnvelope(bounds = null, contour = emptyList())
            }
            val hasFaceContour = faceContour.size >= 6
            val contourLimitRect = if (hasFaceContour) {
                RectF(
                    faceContour.minOf { it.x },
                    faceContour.minOf { it.y },
                    faceContour.maxOf { it.x },
                    faceContour.maxOf { it.y }
                )
            } else {
                RectF(
                    faceBounds.left + faceBounds.width() * 0.035f,
                    faceBounds.top + faceBounds.height() * 0.06f,
                    faceBounds.right - faceBounds.width() * 0.035f,
                    faceBounds.bottom - faceBounds.height() * 0.02f
                )
            }

            // Pivot stably around the full-face contour center (or faceBounds center) so landmark
            // jitter or partial occlusion cannot pull the mask away from either cheek.
            val pivotX = if (hasFaceContour) {
                faceContour.map { it.x }.average().toFloat()
            } else {
                faceBounds.centerX()
            }
            val pivotY = if (hasFaceContour) {
                faceContour.map { it.y }.average().toFloat()
            } else {
                faceBounds.centerY()
            }

            val rad = Math.toRadians(headEulerAngleZ.toDouble())
            val cosA = kotlin.math.cos(rad).toFloat()
            val sinA = kotlin.math.sin(rad).toFloat()

            // Measure landmark extents in head-tilted local frame (u = cheek-to-cheek, v = brow-to-chin)
            var fUMin = Float.MAX_VALUE
            var fUMax = -Float.MAX_VALUE
            var fVMin = Float.MAX_VALUE
            var fVMax = -Float.MAX_VALUE
            for (pt in featurePoints) {
                val dx = pt.x - pivotX
                val dy = pt.y - pivotY
                val u = dx * cosA + dy * sinA
                val v = -dx * sinA + dy * cosA
                if (u < fUMin) fUMin = u
                if (u > fUMax) fUMax = u
                if (v < fVMin) fVMin = v
                if (v > fVMax) fVMax = v
            }

            val outerRefPoints = if (hasFaceContour) {
                faceContour
            } else {
                listOf(
                    PointF(contourLimitRect.left, contourLimitRect.top),
                    PointF(contourLimitRect.right, contourLimitRect.top),
                    PointF(contourLimitRect.right, contourLimitRect.bottom),
                    PointF(contourLimitRect.left, contourLimitRect.bottom)
                )
            }
            var cUMin = Float.MAX_VALUE
            var cUMax = -Float.MAX_VALUE
            var cVMin = Float.MAX_VALUE
            var cVMax = -Float.MAX_VALUE
            for (pt in outerRefPoints) {
                val dx = pt.x - pivotX
                val dy = pt.y - pivotY
                val u = dx * cosA + dy * sinA
                val v = -dx * sinA + dy * cosA
                if (u < cUMin) cUMin = u
                if (u > cUMax) cUMax = u
                if (v < cVMin) cVMin = v
                if (v > cVMax) cVMax = v
            }

            val cW = (cUMax - cUMin).coerceAtLeast(faceBounds.width() * 0.62f)
            val cH = (cVMax - cVMin).coerceAtLeast(faceBounds.height() * 0.62f)
            val fw = (fUMax - fUMin).coerceAtLeast(cW * 0.48f)
            val fh = (fVMax - fVMin).coerceAtLeast(cH * 0.45f)

            // Safe interior bounds inside the skin perimeter: leaves scalp hair, outer ears, and neck untouched
            val sideSafeInset = if (hasFaceContour) cW * 0.015f else cW * 0.035f
            val topSafeInset = if (hasFaceContour) cH * 0.050f else cH * 0.075f
            val bottomSafeInset = if (hasFaceContour) cH * 0.012f else cH * 0.020f
            val safeUMin = cUMin + sideSafeInset
            val safeUMax = (cUMax - sideSafeInset).coerceAtLeast(safeUMin + 6f)
            val safeVMin = cVMin + topSafeInset
            val safeVMax = (cVMax - bottomSafeInset).coerceAtLeast(safeVMin + 6f)

            // Generous cheek, brow, and chin padding around inner landmarks, plus guaranteed cheek-to-cheek
            // span from the face oval so neither side cheek nor jaw corners are ever exposed.
            val yawExtra = (abs(headEulerAngleY) / 45f).coerceIn(0f, 0.14f)
            val padU = fw * (0.24f + yawExtra)
            val padVTop = fh * 0.18f
            val padVBottom = fh * 0.22f

            val targetUMin = kotlin.math.min(fUMin - padU, cUMin + cW * 0.030f)
                .coerceIn(safeUMin, safeUMax - 4f)
            val targetUMax = kotlin.math.max(fUMax + padU, cUMax - cW * 0.030f)
                .coerceIn(targetUMin + 4f, safeUMax)
            val targetVMin = kotlin.math.min(fVMin - padVTop, cVMin + cH * 0.068f)
                .coerceIn(safeVMin, safeVMax - 4f)
            val targetVMax = kotlin.math.max(fVMax + padVBottom, cVMax - cH * 0.018f)
                .coerceIn(targetVMin + 4f, safeVMax)

            val localW = (targetUMax - targetUMin).coerceAtLeast(6f)
            val localH = (targetVMax - targetVMin).coerceAtLeast(6f)
            val uMid = (targetUMin + targetUMax) * 0.5f
            val vMid = (targetVMin + targetVMax) * 0.5f
            val cxWorld = pivotX + uMid * cosA - vMid * sinA
            val cyWorld = pivotY + uMid * sinA + vMid * cosA

            val localRect = RectF(
                cxWorld - localW * 0.5f,
                cyWorld - localH * 0.5f,
                cxWorld + localW * 0.5f,
                cyWorld + localH * 0.5f
            )
            // Build a continuous anatomical cheek-to-cheek & brow-to-chin contour (no sharp convex-hull chords)
            val envContour = BlurRenderer.buildAnatomicalFaceContourPoints(
                bounds = localRect,
                headEulerAngleZ = headEulerAngleZ
            )
            val envBounds = if (envContour.isNotEmpty()) {
                RectF(
                    envContour.minOf { it.x },
                    envContour.minOf { it.y },
                    envContour.maxOf { it.x },
                    envContour.maxOf { it.y }
                )
            } else {
                localRect
            }
            return FacialFeaturesEnvelope(bounds = envBounds, contour = envContour)
        }


        fun computeInferenceDimensions(
            srcW: Int,
            srcH: Int,
            powerProfile: PowerProfile,
            streamMode: Boolean,
            facialFeaturesOnly: Boolean = false
        ): Pair<Int, Int> {
            val safeW = srcW.coerceAtLeast(1)
            val safeH = srcH.coerceAtLeast(1)
            if (!streamMode) {
                if (facialFeaturesOnly) {
                    val targetMinSide = when (powerProfile) {
                        PowerProfile.HIGH_PRECISION -> 1440
                        PowerProfile.BALANCED -> 1200
                        PowerProfile.BATTERY_SAVER -> 960
                    }
                    val srcMax = max(safeW, safeH)
                    if (srcMax in 64 until targetMinSide) {
                        val upScale = (targetMinSide.toFloat() / srcMax.toFloat()).coerceAtMost(2.4f)
                        return max(64, (safeW * upScale).roundToInt()) to max(64, (safeH * upScale).roundToInt())
                    }
                }
                return safeW to safeH
            }

            val maxInferSide = if (facialFeaturesOnly) {
                when (powerProfile) {
                    PowerProfile.HIGH_PRECISION -> 960
                    PowerProfile.BALANCED -> 880
                    PowerProfile.BATTERY_SAVER -> 720
                }
            } else {
                when (powerProfile) {
                    PowerProfile.HIGH_PRECISION -> 720
                    PowerProfile.BALANCED -> 540
                    PowerProfile.BATTERY_SAVER -> 420
                }
            }
            val srcMax = max(safeW, safeH)
            if (srcMax <= maxInferSide) return safeW to safeH

            val inferScale = maxInferSide.toFloat() / srcMax.toFloat()
            val iw = max(64, (safeW * inferScale).roundToInt())
            val ih = max(64, (safeH * inferScale).roundToInt())
            return iw to ih
        }

        internal fun isProvisionalStreamTargetMatch(
            genderState: TrackedGenderState?,
            resolvedGender: DetectedGender,
            personFilter: PersonFilter,
            minFemConf: Float,
            maxFemForMale: Float,
            confirmedOppositeGender: Boolean,
            usedBodyAttireFallback: Boolean = false
        ): Boolean {
            if (genderState == null || confirmedOppositeGender) return false
            val femaleVotesNow = genderState.recentVotes.count { it == DetectedGender.FEMALE }
            val maleVotesNow = genderState.recentVotes.count { it == DetectedGender.MALE }
            return when (personFilter) {
                PersonFilter.WOMEN_ONLY ->
                    maleVotesNow == 0 &&
                        (genderState.emaFemaleConf >= maxOf(0.64f, minFemConf - 0.12f) ||
                            resolvedGender == DetectedGender.FEMALE ||
                            (usedBodyAttireFallback && genderState.emaFemaleConf >= 0.56f))
                PersonFilter.MEN_ONLY ->
                    femaleVotesNow == 0 &&
                        (genderState.emaFemaleConf <= minOf(0.36f, maxFemForMale + 0.12f) ||
                            resolvedGender == DetectedGender.MALE)
                PersonFilter.WOMEN_AND_MEN -> true
            }
        }

        private fun safeElapsedRealtime(): Long =
            try {
                SystemClock.elapsedRealtime()
            } catch (_: Throwable) {
                System.nanoTime() / 1_000_000L
            }
    }
}

private suspend fun <T> Task<T>.awaitResult(): T = suspendCancellableCoroutine { cont ->
    addOnSuccessListener { res ->
        if (cont.isActive) cont.resume(res)
    }
    addOnFailureListener { err ->
        if (cont.isActive) cont.resumeWithException(err)
    }
    addOnCanceledListener {
        cont.cancel()
    }
}
