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
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.Segmenter
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class TrackedGenderState(
    val emaFemaleConf: Float,
    val latchedGender: DetectedGender,
    val hasReliableScore: Boolean,
    val confirmedFrames: Int = 0,
    val lastClassifiedAtMs: Long = 0L,
    val recentVotes: List<DetectedGender> = emptyList()
)

class PersonDetectorEngine(
    context: Context? = null,
    private val genderClassifier: GenderClassifier? = context?.applicationContext?.let {
        LiteRtGenderClassifier(it)
    },
    private val subjectSpeciesFilter: SubjectSpeciesFilter? = context?.applicationContext?.let {
        AnimalExclusionFilter()
    }
) {

    private val appContext: Context? = context?.applicationContext

    @Volatile private var singleSegInitialized = false
    @Volatile private var streamSegInitialized = false
    @Volatile private var fastBoxFaceInitialized = false
    @Volatile private var fastEyeFaceInitialized = false
    @Volatile private var streamFaceInitialized = false
    @Volatile private var accurateFaceInitialized = false

    private data class SpatialTrackSnapshot(
        val normCenterX: Float,
        val normCenterY: Float,
        val normWidth: Float,
        val normHeight: Float,
        val isHuman: Boolean?,
        val genderState: TrackedGenderState?,
        val timestampMs: Long
    )

    private val genderTrackStates = object : LinkedHashMap<Int, TrackedGenderState>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, TrackedGenderState>?): Boolean = size > 64
    }
    private val faceHumanCache = object : LinkedHashMap<Int, Boolean>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Boolean>?): Boolean = size > 64
    }
    private val faceAuxBiasCache = object : LinkedHashMap<Int, Float>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Float>?): Boolean = size > 64
    }
    private val recentSpatialStates = ArrayDeque<SpatialTrackSnapshot>(24)

    private val singleImageSegmenter: Segmenter by lazy {
        singleSegInitialized = true
        val options = SelfieSegmenterOptions.Builder()
            .setDetectorMode(SelfieSegmenterOptions.SINGLE_IMAGE_MODE)
            .enableRawSizeMask()
            .build()
        Segmentation.getClient(options)
    }

    private val streamSegmenter: Segmenter by lazy {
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
        fastBoxFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.025f)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    /**
     * Fast landmark-only detector for real-time EYES_ONLY strip tracking without contour overhead,
     * keeping horizontal eye coordinates responsive on fast-moving faces.
     */
    private val fastEyeLandmarkDetector: FaceDetector by lazy {
        fastEyeFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.025f)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    private val streamFaceDetector: FaceDetector by lazy {
        streamFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.025f)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    private val accurateFaceDetector: FaceDetector by lazy {
        accurateFaceInitialized = true
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.03f)
            .enableTracking()
            .build()
        FaceDetection.getClient(options)
    }

    fun resetTrackingState() {
        synchronized(genderTrackStates) { genderTrackStates.clear() }
        synchronized(faceHumanCache) { faceHumanCache.clear() }
        synchronized(faceAuxBiasCache) { faceAuxBiasCache.clear() }
        synchronized(recentSpatialStates) { recentSpatialStates.clear() }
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
        personFilter: PersonFilter = PersonFilter.WOMEN_AND_MEN
    ): FaceDetector = when {
        !streamMode -> accurateFaceDetector
        target == BlurTarget.FULL_FACE && powerProfile == PowerProfile.HIGH_PRECISION -> streamFaceDetector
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
        occludedNormalizedRegions: List<RectF> = emptyList()
    ): DetectionMaskResult = withContext(Dispatchers.Default) {
        val start = SystemClock.elapsedRealtime()
        ensureMlKitAccelerationStoreReady(appContext)

        // Downscale inference input in streamMode to maximize FPS and minimize battery drain,
        // while keeping returned face/eye/contour coordinates mapped back to the caller's bitmap size.
        val maxInferSide = when {
            !streamMode -> bitmap.width.coerceAtLeast(bitmap.height)
            powerProfile == PowerProfile.BATTERY_SAVER -> 960
            powerProfile == PowerProfile.BALANCED -> 1480
            else -> 1920
        }

        val srcMax = max(bitmap.width, bitmap.height)
        val inferScale = if (srcMax > maxInferSide) maxInferSide.toFloat() / srcMax.toFloat() else 1f
        val inferBitmap = if (inferScale < 0.99f) {
            Bitmap.createScaledBitmap(
                bitmap,
                max(64, (bitmap.width * inferScale).roundToInt()),
                max(64, (bitmap.height * inferScale).roundToInt()),
                true
            )
        } else {
            bitmap
        }

        val invScaleX = bitmap.width.toFloat() / inferBitmap.width.toFloat()
        val invScaleY = bitmap.height.toFloat() / inferBitmap.height.toFloat()
        val inputImage = InputImage.fromBitmap(inferBitmap, 0)

        val runSegmentation = target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES
        val runFaces = true

        try {
            coroutineScope {
                val segDeferred = if (runSegmentation) {
                    async {
                        val segmenter = if (streamMode) streamSegmenter else singleImageSegmenter
                        val mask = segmenter.process(inputImage).awaitResult()
                        buildMaskBitmap(mask.buffer, mask.width, mask.height)
                    }
                } else {
                    null
                }

                val faceDeferred = if (runFaces) {
                    async {
                        val detector = selectFaceDetector(target, powerProfile, streamMode, personFilter)
                        val faces = detector.process(inputImage).awaitResult()
                        extractFaceRegions(
                            faces = faces,
                            sourceBitmap = bitmap,
                            invScaleX = invScaleX,
                            invScaleY = invScaleY,
                            classifyGender = personFilter != PersonFilter.WOMEN_AND_MEN,
                            streamMode = streamMode,
                            occludedNormalizedRegions = occludedNormalizedRegions
                        )
                    }
                } else {
                    null
                }

                var segResult = segDeferred?.await()
                val allFaces = faceDeferred?.await().orEmpty()

                // Continuous-lock fallback ONLY for WOMEN_AND_MEN when a confirmed face is temporarily sideways;
                // never allow unverified silhouettes when filtering specifically for WOMEN_ONLY or MEN_ONLY.
                if (
                    segResult == null &&
                    silhouetteFallbackWhenNoFaces &&
                    personFilter == PersonFilter.WOMEN_AND_MEN &&
                    (target == BlurTarget.FULL_FACE || target == BlurTarget.EYES_ONLY) &&
                    allFaces.isEmpty()
                ) {
                    val mask = runCatching { streamSegmenter.process(inputImage).awaitResult() }.getOrNull()
                    if (mask != null) {
                        segResult = buildMaskBitmap(mask.buffer, mask.width, mask.height)
                    }
                }

                // Always exclude animals AND inanimate objects (rooms, walls, furniture, etc.)
                val humanOnlyMaskPair = if (segResult?.first != null && subjectSpeciesFilter != null) {
                    excludeNonHumanBlobsFromMask(
                        maskBitmap = segResult.first!!,
                        sourceBitmap = bitmap,
                        verifiedHumanFaces = allFaces
                    )
                } else {
                    segResult
                }

                val filteredFaces = filterFacesByPersonFilter(allFaces, personFilter)
                val rejectedFaces = if (personFilter == PersonFilter.WOMEN_AND_MEN) {
                    emptyList()
                } else {
                    allFaces.filterNot { it in filteredFaces }
                }

                // If user selected Women Only or Men Only:
                // - When faces are present, keep only person blobs associated with matching gender faces.
                // - When NO verified face is detected at all, do not blur unverified silhouettes.
                val finalMaskPair = if (
                    humanOnlyMaskPair?.first != null &&
                    personFilter != PersonFilter.WOMEN_AND_MEN
                ) {
                    if (allFaces.isEmpty() || filteredFaces.isEmpty()) {
                        humanOnlyMaskPair.first?.recycle()
                        null
                    } else {
                        filterSegmentationMaskByFaces(
                            maskBitmap = humanOnlyMaskPair.first!!,
                            imageWidth = bitmap.width.toFloat(),
                            imageHeight = bitmap.height.toFloat(),
                            allFaces = allFaces,
                            matchedFaces = filteredFaces
                        )
                    }
                } else {
                    humanOnlyMaskPair
                }

                val elapsed = SystemClock.elapsedRealtime() - start
                val showFaces = target != BlurTarget.FULL_PERSON || finalMaskPair?.first == null
                val exposedFaceRegions = if (showFaces) filteredFaces else emptyList()

                DetectionMaskResult(
                    maskBitmap = finalMaskPair?.first,
                    faceBounds = exposedFaceRegions.map { it.bounds },
                    personCoveragePercent = finalMaskPair?.second ?: 0,
                    detectedFacesCount = exposedFaceRegions.size,
                    processingTimeMs = elapsed,
                    faceRegions = exposedFaceRegions,
                    rejectedFaceBounds = rejectedFaces.map { it.bounds }
                )
            }
        } finally {
            if (inferBitmap !== bitmap) {
                inferBitmap.recycle()
            }
        }
    }

    private suspend fun extractFaceRegions(
        faces: List<Face>,
        sourceBitmap: Bitmap,
        invScaleX: Float,
        invScaleY: Float,
        classifyGender: Boolean,
        streamMode: Boolean,
        occludedNormalizedRegions: List<RectF> = emptyList()
    ): List<DetectedFaceRegion> = coroutineScope {
        if (faces.isEmpty()) return@coroutineScope emptyList()
        val nowMs = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.nanoTime() / 1_000_000L
        }
        val srcW = sourceBitmap.width.coerceAtLeast(1).toFloat()
        val srcH = sourceBitmap.height.coerceAtLeast(1).toFloat()
        val speciesFilter = subjectSpeciesFilter

        val evaluated = faces.map { face ->
            async {
                val b = face.boundingBox
                val scaledBounds = RectF(
                    (b.left * invScaleX).coerceIn(0f, srcW),
                    (b.top * invScaleY).coerceIn(0f, srcH),
                    (b.right * invScaleX).coerceIn(0f, srcW),
                    (b.bottom * invScaleY).coerceIn(0f, srcH)
                )
                val fw = scaledBounds.width()
                val fh = scaledBounds.height()
                val aspect = if (fh > 0f) fw / fh else 0f
                if (fw < 12f || fh < 12f || aspect !in 0.45f..1.75f) {
                    return@async null
                }

                val contourPoints = face.getContour(FaceContour.FACE)?.points
                    ?.map { PointF(it.x * invScaleX, it.y * invScaleY) }
                    .orEmpty()

                val leftEyeContour = face.getContour(FaceContour.LEFT_EYE)?.points
                    ?.map { PointF(it.x * invScaleX, it.y * invScaleY) }
                    .orEmpty()
                val rightEyeContour = face.getContour(FaceContour.RIGHT_EYE)?.points
                    ?.map { PointF(it.x * invScaleX, it.y * invScaleY) }
                    .orEmpty()

                val leftEyeCenter = contourCentroid(leftEyeContour)
                    ?: face.getLandmark(FaceLandmark.LEFT_EYE)?.position?.let {
                        PointF(it.x * invScaleX, it.y * invScaleY)
                    }
                val rightEyeCenter = contourCentroid(rightEyeContour)
                    ?: face.getLandmark(FaceLandmark.RIGHT_EYE)?.position?.let {
                        PointF(it.x * invScaleX, it.y * invScaleY)
                    }

                val trackId = face.trackingId
                val normLeft = scaledBounds.left / srcW
                val normTop = scaledBounds.top / srcH
                val normRight = scaledBounds.right / srcW
                val normBottom = scaledBounds.bottom / srcH
                val normCx = (normLeft + normRight) * 0.5f
                val normCy = (normTop + normBottom) * 0.5f
                val normW = (normRight - normLeft).coerceAtLeast(1e-4f)
                val normH = (normBottom - normTop).coerceAtLeast(1e-4f)

                var cachedHuman = if (trackId != null) {
                    synchronized(faceHumanCache) { faceHumanCache[trackId] }
                } else {
                    null
                }
                var existingGenderState = if (trackId != null) {
                    synchronized(genderTrackStates) { genderTrackStates[trackId] }
                } else {
                    null
                }

                val faceArea = normW * normH
                val isCoveredByOwnOverlay = occludedNormalizedRegions.any { occ ->
                    val il = max(normLeft, occ.left)
                    val it = max(normTop, occ.top)
                    val ir = min(normRight, occ.right)
                    val ib = min(normBottom, occ.bottom)
                    val interArea = max(0f, ir - il) * max(0f, ib - it)
                    (interArea / faceArea) >= 0.30f
                }

                // Spatial handoff: ONLY inherit prior gender seed when the blur overlay is actively
                // occluding this face (e.g. ML Kit re-issued trackId under active blur). Visible unoccluded
                // faces must be classified fresh from their own pixels so an opposite-gender face is never
                // mis-seeded by a person who previously stood in that position.
                if (streamMode && trackId != null && (cachedHuman == null || (isCoveredByOwnOverlay && existingGenderState == null))) {
                    val spatialSeed = findSpatialSeed(normCx, normCy, normW, normH, nowMs)
                    if (spatialSeed != null) {
                        if (cachedHuman == null && spatialSeed.isHuman != null) {
                            cachedHuman = spatialSeed.isHuman
                            synchronized(faceHumanCache) {
                                faceHumanCache[trackId] = spatialSeed.isHuman
                            }
                        }
                        if (isCoveredByOwnOverlay &&
                            existingGenderState == null &&
                            spatialSeed.genderState != null &&
                            spatialSeed.genderState.confirmedFrames >= 2
                        ) {
                            existingGenderState = spatialSeed.genderState.copy(confirmedFrames = 0)
                            synchronized(genderTrackStates) {
                                genderTrackStates[trackId] = existingGenderState
                            }
                        }
                    }
                }

                if (cachedHuman == false) {
                    return@async null
                }

                val shouldVerifySpecies = speciesFilter != null &&
                    !isCoveredByOwnOverlay &&
                    (!streamMode || trackId == null || cachedHuman == null)

                val lockCleanGenderUnderOverlay = isCoveredByOwnOverlay &&
                    existingGenderState != null &&
                    existingGenderState.hasReliableScore &&
                    existingGenderState.confirmedFrames >= 1 &&
                    (
                        (existingGenderState.latchedGender == DetectedGender.FEMALE && existingGenderState.emaFemaleConf >= 0.60f) ||
                            (existingGenderState.latchedGender == DetectedGender.MALE && existingGenderState.emaFemaleConf <= 0.40f)
                        )

                val classifier = genderClassifier
                val shouldClassifyGender = classifyGender &&
                    classifier != null &&
                    !lockCleanGenderUnderOverlay &&
                    (
                        !streamMode ||
                            trackId == null ||
                            existingGenderState == null ||
                            !existingGenderState.hasReliableScore ||
                            existingGenderState.latchedGender == DetectedGender.UNKNOWN ||
                            existingGenderState.confirmedFrames < 2 ||
                            existingGenderState.emaFemaleConf in 0.34f..0.66f ||
                            (nowMs - existingGenderState.lastClassifiedAtMs) >= 350L
                        )

                var detectedGender = existingGenderState?.latchedGender ?: DetectedGender.UNKNOWN
                var femaleConfidence = existingGenderState?.emaFemaleConf ?: 0.5f
                var latestGenderState = existingGenderState

                if (shouldVerifySpecies || shouldClassifyGender) {
                    val sharedCrop = cropFaceWithMargin(sourceBitmap, scaledBounds, leftEyeCenter, rightEyeCenter)
                    if (sharedCrop != null) {
                        try {
                            val speciesJob = if (shouldVerifySpecies) {
                                async { speciesFilter.analyzeSubjectCrop(sharedCrop) }
                            } else {
                                null
                            }
                            val genderJob = if (shouldClassifyGender) {
                                async { classifier.classifyFace(sharedCrop) }
                            } else {
                                null
                            }

                            val speciesAnalysis = speciesJob?.await()
                            val isAnimal = speciesAnalysis?.isNonHuman ?: false
                            if (trackId != null && speciesAnalysis != null) {
                                synchronized(faceHumanCache) {
                                    faceHumanCache[trackId] = !isAnimal
                                }
                                if (speciesAnalysis.auxiliaryGenderBias != 0f) {
                                    synchronized(faceAuxBiasCache) {
                                        faceAuxBiasCache[trackId] = speciesAnalysis.auxiliaryGenderBias
                                    }
                                }
                            }
                            if (isAnimal) {
                                return@async null
                            }

                            val rawPrediction = genderJob?.await()
                            if (rawPrediction != null) {
                                val auxBias = speciesAnalysis?.auxiliaryGenderBias ?: if (trackId != null) {
                                    synchronized(faceAuxBiasCache) { faceAuxBiasCache[trackId] ?: 0f }
                                } else {
                                    0f
                                }
                                val calibratedPrediction = if (rawPrediction.hasModelScore && auxBias != 0f) {
                                    val nudged = (rawPrediction.femaleConfidence + auxBias).coerceIn(0f, 1f)
                                    rawPrediction.copy(femaleConfidence = nudged)
                                } else {
                                    rawPrediction
                                }
                                val resolved = resolveGenderWithHysteresis(
                                    prevState = existingGenderState,
                                    prediction = calibratedPrediction,
                                    nowMs = nowMs,
                                    headYawDeg = face.headEulerAngleY
                                )
                                if (trackId != null) {
                                    synchronized(genderTrackStates) {
                                        genderTrackStates[trackId] = resolved
                                    }
                                }
                                latestGenderState = resolved
                                femaleConfidence = resolved.emaFemaleConf
                                detectedGender = resolved.latchedGender
                            }
                        } finally {
                            if (sharedCrop !== sourceBitmap) sharedCrop.recycle()
                        }
                    }
                }

                if (streamMode && trackId != null) {
                    recordSpatialSeed(
                        normCx = normCx,
                        normCy = normCy,
                        normW = normW,
                        normH = normH,
                        isHuman = synchronized(faceHumanCache) { faceHumanCache[trackId] } ?: true,
                        genderState = latestGenderState,
                        nowMs = nowMs
                    )
                }

                val allEyePts = leftEyeContour + rightEyeContour
                val eyeW = if (leftEyeContour.isNotEmpty() && rightEyeContour.isNotEmpty()) {
                    val lw = (leftEyeContour.maxOf { it.x } - leftEyeContour.minOf { it.x })
                    val rw = (rightEyeContour.maxOf { it.x } - rightEyeContour.minOf { it.x })
                    max(lw, rw)
                } else {
                    scaledBounds.width() * 0.24f
                }
                val eyeH = if (allEyePts.isNotEmpty()) {
                    (allEyePts.maxOf { it.y } - allEyePts.minOf { it.y }).coerceAtLeast(scaledBounds.height() * 0.10f)
                } else {
                    scaledBounds.height() * 0.14f
                }

                DetectedFaceRegion(
                    trackingId = trackId,
                    bounds = scaledBounds,
                    faceContour = contourPoints,
                    leftEyeCenter = leftEyeCenter,
                    rightEyeCenter = rightEyeCenter,
                    eyeWidth = eyeW,
                    eyeHeight = eyeH,
                    headEulerAngleZ = face.headEulerAngleZ,
                    headEulerAngleY = face.headEulerAngleY,
                    gender = detectedGender,
                    femaleConfidence = femaleConfidence
                )
            }
        }
        evaluated.awaitAll().filterNotNull()
    }

    private fun findSpatialSeed(
        normCx: Float,
        normCy: Float,
        normW: Float,
        normH: Float,
        nowMs: Long
    ): SpatialTrackSnapshot? = synchronized(recentSpatialStates) {
        while (recentSpatialStates.isNotEmpty() && (nowMs - recentSpatialStates.first().timestampMs) > 900L) {
            recentSpatialStates.removeFirst()
        }
        var best: SpatialTrackSnapshot? = null
        var bestDist = Float.MAX_VALUE
        for (snap in recentSpatialStates) {
            val sizeRatio = min(normW, snap.normWidth) / max(1e-4f, max(normW, snap.normWidth))
            if (sizeRatio < 0.55f) continue
            val dist = hypot((normCx - snap.normCenterX).toDouble(), (normCy - snap.normCenterY).toDouble()).toFloat()
            val maxRadius = max(normW, snap.normWidth) * 0.90f
            if (dist <= maxRadius && dist < bestDist) {
                bestDist = dist
                best = snap
            }
        }
        best
    }

    private fun recordSpatialSeed(
        normCx: Float,
        normCy: Float,
        normW: Float,
        normH: Float,
        isHuman: Boolean?,
        genderState: TrackedGenderState?,
        nowMs: Long
    ) = synchronized(recentSpatialStates) {
        while (recentSpatialStates.isNotEmpty() && (nowMs - recentSpatialStates.first().timestampMs) > 900L) {
            recentSpatialStates.removeFirst()
        }
        // Replace close existing snapshot so deque holds distinct recent faces
        val iter = recentSpatialStates.iterator()
        while (iter.hasNext()) {
            val existing = iter.next()
            val d = hypot((normCx - existing.normCenterX).toDouble(), (normCy - existing.normCenterY).toDouble()).toFloat()
            if (d < max(normW, existing.normWidth) * 0.45f) {
                iter.remove()
            }
        }
        if (recentSpatialStates.size >= 24) {
            recentSpatialStates.removeFirst()
        }
        recentSpatialStates.addLast(
            SpatialTrackSnapshot(
                normCenterX = normCx,
                normCenterY = normCy,
                normWidth = normW,
                normHeight = normH,
                isHuman = isHuman,
                genderState = genderState,
                timestampMs = nowMs
            )
        )
    }

    private fun cropFaceWithMargin(
        source: Bitmap,
        bounds: RectF,
        leftEyeCenter: PointF? = null,
        rightEyeCenter: PointF? = null
    ): Bitmap? {
        // Aspect-preserving square framing centered slightly toward forehead/hairline + chin
        val targetW = bounds.width() * 1.44f
        val targetH = bounds.height() * 1.46f
        val side = max(targetW, targetH)
        val cropSize = side.roundToInt()
        if (cropSize < 12) return null

        val halfSide = side * 0.5f
        val focusCx = bounds.centerX()
        val focusCy = bounds.centerY() - bounds.height() * 0.05f

        var eyeTiltDeg = 0f
        if (leftEyeCenter != null && rightEyeCenter != null) {
            val dx = rightEyeCenter.x - leftEyeCenter.x
            val dy = rightEyeCenter.y - leftEyeCenter.y
            if (abs(dx) > 4f) {
                val deg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                if (abs(deg) in 3f..45f) {
                    eyeTiltDeg = deg
                }
            }
        }

        val rawLeft = focusCx - halfSide
        val rawTop = focusCy - halfSide
        val rawRight = focusCx + halfSide
        val rawBottom = focusCy + halfSide
        val needsCanvasPadOrRotate = eyeTiltDeg != 0f ||
            rawLeft < 0f ||
            rawTop < 0f ||
            rawRight > source.width ||
            rawBottom > source.height

        if (needsCanvasPadOrRotate) {
            val paddedOrAligned = runCatching {
                val out = Bitmap.createBitmap(cropSize, cropSize, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(out)
                canvas.drawColor(Color.rgb(128, 128, 128))
                val matrix = Matrix().apply {
                    postTranslate(-focusCx, -focusCy)
                    if (eyeTiltDeg != 0f) {
                        postRotate(-eyeTiltDeg)
                    }
                    postTranslate(cropSize * 0.5f, cropSize * 0.5f)
                }
                canvas.drawBitmap(source, matrix, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
                out
            }.getOrNull()
            if (paddedOrAligned != null) {
                return paddedOrAligned
            }
        }

        val left = rawLeft.roundToInt().coerceIn(0, source.width - 1)
        val top = rawTop.roundToInt().coerceIn(0, source.height - 1)
        val right = rawRight.roundToInt().coerceIn(left + 1, source.width)
        val bottom = rawBottom.roundToInt().coerceIn(top + 1, source.height)
        if (right - left < 12 || bottom - top < 12) return null

        return runCatching {
            Bitmap.createBitmap(source, left, top, right - left, bottom - top)
        }.getOrNull()
    }

    private suspend fun excludeNonHumanBlobsFromMask(
        maskBitmap: Bitmap,
        sourceBitmap: Bitmap,
        verifiedHumanFaces: List<DetectedFaceRegion>
    ): Pair<Bitmap?, Int> {
        val filter = subjectSpeciesFilter ?: return maskBitmap to estimateMaskCoverage(maskBitmap)
        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(maskBitmap, padRatio = 0.04f)
        if (blobs.isEmpty()) return maskBitmap to estimateMaskCoverage(maskBitmap)

        val mw = maskBitmap.width
        val mh = maskBitmap.height
        val srcW = sourceBitmap.width.toFloat()
        val srcH = sourceBitmap.height.toFloat()
        val rejectedBlobs = mutableListOf<RectF>()

        for (blob in blobs) {
            val hasMatchingHumanFace = verifiedHumanFaces.any { face ->
                val padX = face.bounds.width() * 0.5f
                face.bounds.centerX() in (blob.left * srcW - padX)..(blob.right * srcW + padX) &&
                    face.bounds.centerY() in (blob.top * srcH - face.bounds.height() * 0.6f)..(blob.bottom * srcH)
            }
            if (hasMatchingHumanFace) continue

            val cropLeft = (blob.left * srcW).roundToInt().coerceIn(0, sourceBitmap.width - 1)
            val cropTop = (blob.top * srcH).roundToInt().coerceIn(0, sourceBitmap.height - 1)
            val cropRight = (blob.right * srcW).roundToInt().coerceIn(cropLeft + 1, sourceBitmap.width)
            val cropBottom = (blob.bottom * srcH).roundToInt().coerceIn(cropTop + 1, sourceBitmap.height)
            if (cropRight - cropLeft < 18 || cropBottom - cropTop < 18) continue

            val blobCrop = runCatching {
                Bitmap.createBitmap(sourceBitmap, cropLeft, cropTop, cropRight - cropLeft, cropBottom - cropTop)
            }.getOrNull() ?: continue

            val isNonHuman = try {
                filter.isNonHumanOrInanimateBlob(blobCrop)
            } finally {
                if (blobCrop !== sourceBitmap) blobCrop.recycle()
            }
            if (isNonHuman) {
                rejectedBlobs.add(blob)
            }
        }

        if (rejectedBlobs.isEmpty()) {
            return maskBitmap to estimateMaskCoverage(maskBitmap)
        }

        val pixels = IntArray(mw * mh)
        maskBitmap.getPixels(pixels, 0, mw, 0, 0, mw, mh)
        for (blob in rejectedBlobs) {
            val xStart = (blob.left * mw).roundToInt().coerceIn(0, mw - 1)
            val xEnd = (blob.right * mw).roundToInt().coerceIn(xStart, mw - 1)
            val yStart = (blob.top * mh).roundToInt().coerceIn(0, mh - 1)
            val yEnd = (blob.bottom * mh).roundToInt().coerceIn(yStart, mh - 1)
            for (y in yStart..yEnd) {
                val rowOffset = y * mw
                for (x in xStart..xEnd) {
                    pixels[rowOffset + x] = Color.TRANSPARENT
                }
            }
        }

        var remaining = 0
        for (i in pixels.indices) {
            if (((pixels[i] ushr 24) and 0xFF) > 0) remaining++
        }
        val coveragePercent = ((remaining * 100f) / (mw * mh)).toInt().coerceIn(0, 100)
        maskBitmap.recycle()
        if (coveragePercent < 1) {
            return null to 0
        }
        val filtered = Bitmap.createBitmap(mw, mh, Bitmap.Config.ARGB_8888)
        filtered.setPixels(pixels, 0, mw, 0, 0, mw, mh)
        return filtered to coveragePercent
    }

    private fun contourCentroid(points: List<PointF>): PointF? {
        if (points.isEmpty()) return null
        var sumX = 0f
        var sumY = 0f
        for (p in points) {
            sumX += p.x
            sumY += p.y
        }
        return PointF(sumX / points.size, sumY / points.size)
    }

    private fun filterSegmentationMaskByFaces(
        maskBitmap: Bitmap,
        imageWidth: Float,
        imageHeight: Float,
        allFaces: List<DetectedFaceRegion>,
        matchedFaces: List<DetectedFaceRegion>
    ): Pair<Bitmap?, Int> {
        val mw = maskBitmap.width
        val mh = maskBitmap.height
        if (mw <= 0 || mh <= 0 || imageWidth <= 0f || imageHeight <= 0f) return null to 0

        val rejectedFaces = allFaces.filterNot { it in matchedFaces }
        if (rejectedFaces.isEmpty()) {
            // Every detected face matches the filter; keep the full segmentation mask.
            return maskBitmap to estimateMaskCoverage(maskBitmap)
        }

        val pixels = IntArray(mw * mh)
        maskBitmap.getPixels(pixels, 0, mw, 0, 0, mw, mh)

        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(maskBitmap, padRatio = 0.02f)
        // Strict closed-world masking: start ALL columns excluded, and ONLY allow columns
        // strictly owned by a blob that contains a verified matching-gender face.
        val keepColumns = BooleanArray(mw) { false }

        for (blob in blobs) {
            val matchedInBlob = matchedFaces.filter { face ->
                face.bounds.centerX() in (blob.left * imageWidth - face.bounds.width() * 0.65f)..(blob.right * imageWidth + face.bounds.width() * 0.65f) &&
                    face.bounds.top <= blob.bottom * imageHeight + face.bounds.height() * 0.4f
            }
            val rejectedInBlob = rejectedFaces.filter { face ->
                face.bounds.centerX() in (blob.left * imageWidth - face.bounds.width() * 0.65f)..(blob.right * imageWidth + face.bounds.width() * 0.65f) &&
                    face.bounds.top <= blob.bottom * imageHeight + face.bounds.height() * 0.4f
            }
            if (matchedInBlob.isEmpty()) continue

            val startCol = (blob.left * mw).roundToInt().coerceIn(0, mw - 1)
            val endCol = (blob.right * mw).roundToInt().coerceIn(startCol, mw - 1)
            if (rejectedInBlob.isEmpty()) {
                for (c in startCol..endCol) {
                    keepColumns[c] = true
                }
            } else {
                for (c in startCol..endCol) {
                    val colX = (c.toFloat() / mw) * imageWidth
                    val minMatchedDist = matchedInBlob.minOf { abs(colX - it.bounds.centerX()) }
                    val minRejectedDist = rejectedInBlob.minOf { abs(colX - it.bounds.centerX()) }
                    if (minMatchedDist < minRejectedDist * 0.92f) {
                        keepColumns[c] = true
                    }
                }
            }
        }

        var remaining = 0
        for (y in 0 until mh) {
            val rowOffset = y * mw
            for (x in 0 until mw) {
                if (!keepColumns[x]) {
                    pixels[rowOffset + x] = Color.TRANSPARENT
                } else if (((pixels[rowOffset + x] ushr 24) and 0xFF) > 0) {
                    remaining++
                }
            }
        }

        val coveragePercent = ((remaining * 100f) / (mw * mh)).toInt().coerceIn(0, 100)
        if (coveragePercent < 1) {
            maskBitmap.recycle()
            return null to 0
        }

        val filteredMask = Bitmap.createBitmap(mw, mh, Bitmap.Config.ARGB_8888)
        filteredMask.setPixels(pixels, 0, mw, 0, 0, mw, mh)
        maskBitmap.recycle()
        return filteredMask to coveragePercent
    }

    private fun estimateMaskCoverage(maskBitmap: Bitmap): Int {
        val w = maskBitmap.width
        val h = maskBitmap.height
        val total = w * h
        if (total <= 0) return 0
        val pixels = IntArray(total)
        maskBitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        var active = 0
        for (i in 0 until total step 2) {
            if (((pixels[i] ushr 24) and 0xFF) > 0) active += 2
        }
        return ((active * 100f) / total).toInt().coerceIn(0, 100)
    }

    private fun buildMaskBitmap(buffer: ByteBuffer, width: Int, height: Int): Pair<Bitmap?, Int> {
        if (width <= 0 || height <= 0) return null to 0
        buffer.rewind()
        val pixelCount = width * height
        val pixels = IntArray(pixelCount)
        var detectedCount = 0
        var strongHumanCount = 0

        for (i in 0 until pixelCount) {
            val confidence = buffer.float
            if (confidence > 0.54f) {
                detectedCount++
                if (confidence >= 0.72f) strongHumanCount++
                val normalized = ((confidence - 0.54f) / 0.26f).coerceIn(0f, 1f)
                val alpha = (normalized * 255f).toInt()
                pixels[i] = Color.argb(alpha, 255, 255, 255)
            } else {
                pixels[i] = Color.TRANSPARENT
            }
        }

        val coveragePercent = ((detectedCount * 100f) / pixelCount).toInt().coerceIn(0, 100)
        val strongPercent = ((strongHumanCount * 100f) / pixelCount).toInt().coerceIn(0, 100)
        if (coveragePercent < 2 || strongPercent < 2) {
            return null to 0
        }

        val maskBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        maskBitmap.setPixels(pixels, 0, width, 0, 0, width, height)
        return maskBitmap to coveragePercent
    }

    fun close() {
        if (singleSegInitialized) runCatching { singleImageSegmenter.close() }
        if (streamSegInitialized) runCatching { streamSegmenter.close() }
        if (fastBoxFaceInitialized) runCatching { fastBoxFaceDetector.close() }
        if (fastEyeFaceInitialized) runCatching { fastEyeLandmarkDetector.close() }
        if (streamFaceInitialized) runCatching { streamFaceDetector.close() }
        if (accurateFaceInitialized) runCatching { accurateFaceDetector.close() }
        runCatching { genderClassifier?.close() }
        runCatching { subjectSpeciesFilter?.close() }
    }

    companion object {
        private val mlkitStoreLock = Any()

        fun ensureMlKitAccelerationStoreReady(context: Context?) {
            val ctx = context ?: return
            synchronized(mlkitStoreLock) {
                runCatching {
                    val accelDir = File(ctx.filesDir, "com.google.mlkit.acceleration")
                    if (!accelDir.exists()) {
                        accelDir.mkdirs()
                    }
                    val analyticsFile = File(
                        accelDir,
                        "com.google.perception.acceleration_analytics_storage_v2."
                    )
                    if (!analyticsFile.exists()) {
                        analyticsFile.createNewFile()
                    }
                }
            }
        }

        fun resolveGenderWithHysteresis(
            prevState: TrackedGenderState?,
            prediction: GenderPrediction,
            nowMs: Long = 0L,
            headYawDeg: Float = 0f
        ): TrackedGenderState {
            if (!prediction.hasModelScore) {
                return prevState ?: TrackedGenderState(
                    emaFemaleConf = 0.5f,
                    latchedGender = DetectedGender.UNKNOWN,
                    hasReliableScore = false,
                    confirmedFrames = 0,
                    lastClassifiedAtMs = nowMs,
                    recentVotes = emptyList()
                )
            }
            val incoming = prediction.femaleConfidence.coerceIn(0f, 1f)
            val isFrontalPose = abs(headYawDeg) <= 22f
            val poseWeightScale = if (isFrontalPose) 1.0f else 0.45f
            val isConsistentOrStrong = prediction.viewsConsistent || incoming >= 0.72f || incoming <= 0.28f

            val frameVote = when {
                incoming >= 0.58f && (prediction.viewsConsistent || incoming >= 0.68f) -> DetectedGender.FEMALE
                incoming <= 0.42f && (prediction.viewsConsistent || incoming <= 0.32f) -> DetectedGender.MALE
                else -> DetectedGender.UNKNOWN
            }
            val prevVotes = prevState?.recentVotes ?: emptyList()
            val updatedVotes = if (frameVote != DetectedGender.UNKNOWN) {
                (prevVotes + frameVote).takeLast(5)
            } else {
                prevVotes
            }
            val femaleVotes = updatedVotes.count { it == DetectedGender.FEMALE }
            val maleVotes = updatedVotes.count { it == DetectedGender.MALE }

            var nextConf = if (prevState != null && prevState.hasReliableScore) {
                val isStrongIncoming = incoming >= 0.72f || incoming <= 0.28f
                val isWeakIncoming = incoming in 0.42f..0.58f
                val baseAlpha = when {
                    prevState.latchedGender == DetectedGender.UNKNOWN -> 0.72f
                    isStrongIncoming -> 0.54f
                    isWeakIncoming -> 0.22f
                    else -> 0.40f
                }
                val alpha = (baseAlpha * poseWeightScale).coerceIn(0.10f, 0.78f)
                (prevState.emaFemaleConf * (1f - alpha) + incoming * alpha).coerceIn(0f, 1f)
            } else {
                incoming
            }

            var finalVotes = updatedVotes
            val latched = when (prevState?.latchedGender) {
                DetectedGender.FEMALE -> {
                    val softSeedOverride = prevState.confirmedFrames == 0 && incoming <= 0.42f
                    val majorityMaleFlip = maleVotes >= 2 && maleVotes > femaleVotes && nextConf <= 0.44f
                    val fastFirstFlip = prevState.confirmedFrames <= 2 && isFrontalPose && incoming <= 0.34f
                    val strongReversal = incoming <= 0.22f && nextConf <= 0.55f
                    if (softSeedOverride || majorityMaleFlip || fastFirstFlip || strongReversal) {
                        nextConf = min(nextConf, incoming)
                        finalVotes = listOf(DetectedGender.MALE)
                        DetectedGender.MALE
                    } else {
                        DetectedGender.FEMALE
                    }
                }
                DetectedGender.MALE -> {
                    val softSeedOverride = prevState.confirmedFrames == 0 && incoming >= 0.58f
                    val majorityFemaleFlip = femaleVotes >= 2 && femaleVotes > maleVotes && nextConf >= 0.56f
                    val fastFirstFlip = prevState.confirmedFrames <= 2 && isFrontalPose && incoming >= 0.66f
                    val strongReversal = incoming >= 0.78f && nextConf >= 0.45f
                    if (softSeedOverride || majorityFemaleFlip || fastFirstFlip || strongReversal) {
                        nextConf = max(nextConf, incoming)
                        finalVotes = listOf(DetectedGender.FEMALE)
                        DetectedGender.FEMALE
                    } else {
                        DetectedGender.MALE
                    }
                }
                else -> when {
                    // Instant Frame-1 decision ONLY when dual-scale views agree with high confidence;
                    // moderate consistent leans promote after 2 agreeing frames; uncertain scores stay UNKNOWN.
                    (nextConf >= 0.63f && isConsistentOrStrong) ||
                        (femaleVotes >= 2 && maleVotes == 0 && nextConf >= 0.59f) -> DetectedGender.FEMALE
                    (nextConf <= 0.37f && isConsistentOrStrong) ||
                        (maleVotes >= 2 && femaleVotes == 0 && nextConf <= 0.41f) -> DetectedGender.MALE
                    else -> DetectedGender.UNKNOWN
                }
            }

            val nextConfirmed = when {
                latched == DetectedGender.UNKNOWN -> 0
                prevState != null && prevState.latchedGender == latched -> {
                    if (frameVote == latched) (prevState.confirmedFrames + 1).coerceAtMost(100) else prevState.confirmedFrames
                }
                else -> 1
            }
            return TrackedGenderState(
                emaFemaleConf = nextConf,
                latchedGender = latched,
                hasReliableScore = true,
                confirmedFrames = nextConfirmed,
                lastClassifiedAtMs = nowMs,
                recentVotes = finalVotes
            )
        }

        fun shouldBlurFace(gender: DetectedGender, filter: PersonFilter): Boolean = when (filter) {
            PersonFilter.WOMEN_AND_MEN -> true
            PersonFilter.WOMEN_ONLY -> gender == DetectedGender.FEMALE
            PersonFilter.MEN_ONLY -> gender == DetectedGender.MALE
        }

        fun shouldBlurRegion(region: DetectedFaceRegion, filter: PersonFilter): Boolean = when (filter) {
            PersonFilter.WOMEN_AND_MEN -> true
            PersonFilter.WOMEN_ONLY -> region.gender == DetectedGender.FEMALE
            PersonFilter.MEN_ONLY -> region.gender == DetectedGender.MALE
        }

        fun filterFacesByPersonFilter(
            faces: List<DetectedFaceRegion>,
            filter: PersonFilter
        ): List<DetectedFaceRegion> {
            if (filter == PersonFilter.WOMEN_AND_MEN) return faces
            return faces.filter { shouldBlurRegion(it, filter) }
        }
    }
}

private suspend fun <T> Task<T>.awaitResult(): T = suspendCancellableCoroutine { cont ->
    addOnSuccessListener { result ->
        if (cont.isActive) cont.resume(result)
    }
    addOnFailureListener { error ->
        if (cont.isActive) cont.resumeWithException(error)
    }
    addOnCanceledListener {
        cont.cancel()
    }
}
