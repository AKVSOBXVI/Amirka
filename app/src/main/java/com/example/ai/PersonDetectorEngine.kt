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
import com.example.domain.model.StrictPersonFilterEngine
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
            .setMinFaceSize(0.015f)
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
            .setMinFaceSize(0.015f)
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
            .setMinFaceSize(0.015f)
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
            .setMinFaceSize(0.02f)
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

        // Scale inference input appropriately in streamMode so distant/medium faces stay detectable
        // while keeping returned face/eye/contour coordinates mapped back to the caller's bitmap size.
        val maxInferSide = when {
            !streamMode -> bitmap.width.coerceAtLeast(bitmap.height)
            powerProfile == PowerProfile.HIGH_PRECISION -> 1560
            powerProfile == PowerProfile.BALANCED -> 1360
            else -> 1080
        }
        val srcMax = max(bitmap.width, bitmap.height).coerceAtLeast(1)
        val inferScale = if (srcMax > maxInferSide) maxInferSide.toFloat() / srcMax.toFloat() else 1f
        val inferBitmap = if (inferScale < 0.98f) {
            val iw = max(64, (bitmap.width * inferScale).roundToInt())
            val ih = max(64, (bitmap.height * inferScale).roundToInt())
            Bitmap.createScaledBitmap(bitmap, iw, ih, true)
        } else {
            bitmap
        }

        val invScaleX = bitmap.width.toFloat() / inferBitmap.width.coerceAtLeast(1).toFloat()
        val invScaleY = bitmap.height.toFloat() / inferBitmap.height.coerceAtLeast(1).toFloat()

        val needSegmentation = target == BlurTarget.FULL_PERSON ||
            target == BlurTarget.PERSONS_AND_FACES ||
            silhouetteFallbackWhenNoFaces

        val faceDetector = selectFaceDetector(
            target = target,
            powerProfile = powerProfile,
            streamMode = streamMode,
            personFilter = personFilter
        )
        val segmenter = if (streamMode) streamSegmenter else singleImageSegmenter

        var rawMaskBitmap: Bitmap? = null
        var rawCoverage = 0
        val acceptedRegions = mutableListOf<DetectedFaceRegion>()
        val rejectedBounds = mutableListOf<RectF>()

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

            for (face in faces) {
                val baseRegion = mapMlKitFace(face, invScaleX, invScaleY, frameW, frameH)
                val normRect = RectF(
                    (baseRegion.bounds.left / frameW).coerceIn(0f, 1f),
                    (baseRegion.bounds.top / frameH).coerceIn(0f, 1f),
                    (baseRegion.bounds.right / frameW).coerceIn(0f, 1f),
                    (baseRegion.bounds.bottom / frameH).coerceIn(0f, 1f)
                )
                val trackingId = face.trackingId
                val spatialSeed = findSpatialSnapshot(normRect, nowMs)

                val cachedHuman = trackingId?.let { synchronized(faceHumanCache) { faceHumanCache[it] } }
                    ?: spatialSeed?.isHuman
                val cachedAuxBias = trackingId?.let { synchronized(faceAuxBiasCache) { faceAuxBiasCache[it] } } ?: 0f

                val prevGenderState = trackingId?.let { synchronized(genderTrackStates) { genderTrackStates[it] } }
                    ?: spatialSeed?.genderState?.takeIf { it.confirmedFrames >= 2 }

                val cropIsOccluded = occludedNormalizedRegions.any { occ ->
                    normRect.centerX() in occ.left..occ.right &&
                        normRect.centerY() in occ.top..occ.bottom
                }

                val shouldRunHeavyCropAnalysis = !cropIsOccluded &&
                    (cachedHuman == null ||
                        prevGenderState == null ||
                        prevGenderState.confirmedFrames < 3 ||
                        (nowMs - prevGenderState.lastClassifiedAtMs) >= 180L)

                var isHuman = cachedHuman ?: true
                var auxBias = cachedAuxBias
                var nextGenderState: TrackedGenderState? = prevGenderState
                var usedBodyAttireFallback = false

                if (shouldRunHeavyCropAnalysis && (subjectSpeciesFilter != null || genderClassifier != null)) {
                    val crop = extractAlignedFaceCrop(bitmap, baseRegion)
                    if (crop != null) {
                        try {
                            if (subjectSpeciesFilter != null) {
                                val cropAnalysis = subjectSpeciesFilter.analyzeSubjectCrop(crop)
                                isHuman = !cropAnalysis.isNonHuman
                                auxBias = cropAnalysis.auxiliaryGenderBias
                                if (trackingId != null) {
                                    synchronized(faceHumanCache) { faceHumanCache[trackingId] = isHuman }
                                    synchronized(faceAuxBiasCache) { faceAuxBiasCache[trackingId] = auxBias }
                                }
                            }

                            if (isHuman && genderClassifier != null) {
                                val rawPrediction = genderClassifier.classifyFace(crop)
                                var totalBias = auxBias
                                val isAngledOrUnclear = abs(baseRegion.headEulerAngleY) >= 22f || rawPrediction.isAmbiguous

                                if (isAngledOrUnclear && subjectSpeciesFilter != null) {
                                    val bodyCrop = extractBodyCropForFace(bitmap, baseRegion)
                                    if (bodyCrop != null) {
                                        try {
                                            val bodyAnalysis = subjectSpeciesFilter.analyzeBodySubjectCrop(bodyCrop)
                                            if (bodyAnalysis.isNonHuman) {
                                                isHuman = false
                                                if (trackingId != null) {
                                                    synchronized(faceHumanCache) { faceHumanCache[trackingId] = false }
                                                }
                                            } else if (abs(bodyAnalysis.auxiliaryGenderBias) > 0.001f) {
                                                totalBias = (totalBias + bodyAnalysis.auxiliaryGenderBias).coerceIn(-0.28f, 0.26f)
                                                if (bodyAnalysis.auxiliaryGenderBias >= 0.10f) {
                                                    usedBodyAttireFallback = true
                                                }
                                            }
                                        } finally {
                                            bodyCrop.recycle()
                                        }
                                    }
                                }

                                if (isHuman) {
                                    val calibratedPrediction = if (abs(totalBias) > 0.001f && rawPrediction.hasModelScore) {
                                        val calibratedConf = (rawPrediction.femaleConfidence + totalBias).coerceIn(0f, 1f)
                                        val calibratedGender = when {
                                            !rawPrediction.viewsConsistent && calibratedConf in 0.34f..0.66f -> DetectedGender.UNKNOWN
                                            calibratedConf >= 0.62f -> DetectedGender.FEMALE
                                            calibratedConf <= 0.38f -> DetectedGender.MALE
                                            else -> DetectedGender.UNKNOWN
                                        }
                                        rawPrediction.copy(
                                            gender = calibratedGender,
                                            femaleConfidence = calibratedConf
                                        )
                                    } else {
                                        rawPrediction
                                    }
                                    nextGenderState = resolveGenderWithHysteresis(
                                        prevState = prevGenderState,
                                        prediction = calibratedPrediction,
                                        nowMs = nowMs,
                                        headYawDeg = baseRegion.headEulerAngleY
                                    )
                                    if (trackingId != null) {
                                        synchronized(genderTrackStates) {
                                            genderTrackStates[trackingId] = nextGenderState
                                        }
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

                recordSpatialSnapshot(
                    normRect = normRect,
                    isHuman = isHuman,
                    genderState = nextGenderState,
                    nowMs = nowMs
                )

                val resolvedRegionBase = if (nextGenderState != null) {
                    baseRegion.copy(
                        gender = nextGenderState.latchedGender,
                        femaleConfidence = nextGenderState.emaFemaleConf
                    )
                } else {
                    baseRegion
                }

                val isUnclearVerifiedFemale = resolvedRegionBase.gender == DetectedGender.FEMALE &&
                    (cropIsOccluded || abs(baseRegion.headEulerAngleY) >= 22f || usedBodyAttireFallback ||
                        (nextGenderState?.emaFemaleConf ?: 0.5f) in 0.60f..0.72f)

                val resolvedRegion = if (isUnclearVerifiedFemale && target == BlurTarget.FULL_FACE) {
                    // Expand coverage cleanly to cover headscarf/hijab & upper jawline/neck when face angle is unclear
                    val b = resolvedRegionBase.bounds
                    val padW = b.width() * 0.14f
                    val padTop = b.height() * 0.20f
                    val padBottom = b.height() * 0.22f
                    resolvedRegionBase.copy(
                        bounds = RectF(
                            (b.left - padW).coerceIn(0f, frameW),
                            (b.top - padTop).coerceIn(0f, frameH),
                            (b.right + padW).coerceIn(0f, frameW),
                            (b.bottom + padBottom).coerceIn(0f, frameH)
                        )
                    )
                } else {
                    resolvedRegionBase
                }

                if (personFilter == PersonFilter.WOMEN_AND_MEN) {
                    acceptedRegions.add(resolvedRegion)
                } else {
                    val isLockedConfidence = nextGenderState != null &&
                        nextGenderState.confirmedFrames >= 1 &&
                        (nextGenderState.emaFemaleConf >= 0.60f || nextGenderState.emaFemaleConf <= 0.40f)
                    if (isLockedConfidence && shouldBlurRegion(resolvedRegion, personFilter)) {
                        acceptedRegions.add(resolvedRegion)
                        if (isUnclearVerifiedFemale && personFilter == PersonFilter.WOMEN_ONLY) {
                            hasAmbiguousFemaleFallback = true
                        }
                    } else {
                        rejectedBounds.add(RectF(resolvedRegion.bounds))
                    }
                }
            }

            // Closed-world body/attire/spatial fallback when face moves too far, turns away, or shrinks
            if (faces.isEmpty() &&
                personFilter != PersonFilter.WOMEN_AND_MEN &&
                subjectSpeciesFilter != null &&
                (silhouetteFallbackWhenNoFaces || target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES)
            ) {
                ensureBodyMaskComputed()
                val mask = rawMaskBitmap
                if (mask != null) {
                    val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(mask, padRatio = 0.04f)
                    for (normBlob in blobs) {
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

                            if (personFilter == PersonFilter.WOMEN_ONLY) {
                                val priorWomanLocked = latched == DetectedGender.FEMALE && confirmed >= 1
                                val explicitFemaleBodyOrHijabCue = bodyAnalysis.auxiliaryGenderBias >= 0.10f
                                if (priorWomanLocked || explicitFemaleBodyOrHijabCue) {
                                    val conf = max(0.68f, (0.58f + bodyAnalysis.auxiliaryGenderBias).coerceIn(0.66f, 0.90f))
                                    acceptedRegions.add(
                                        DetectedFaceRegion(
                                            trackingId = null,
                                            bounds = pixelBlob,
                                            gender = DetectedGender.FEMALE,
                                            femaleConfidence = conf
                                        )
                                    )
                                    hasAmbiguousFemaleFallback = true
                                } else {
                                    rejectedBounds.add(pixelBlob)
                                }
                            } else {
                                // MEN_ONLY: recover only spatially verified locked male subjects (never guess on unverified blobs)
                                val priorManLocked = latched == DetectedGender.MALE && confirmed >= 1
                                if (priorManLocked) {
                                    acceptedRegions.add(
                                        DetectedFaceRegion(
                                            trackingId = null,
                                            bounds = pixelBlob,
                                            gender = DetectedGender.MALE,
                                            femaleConfidence = min(0.32f, spatialSeed?.genderState?.emaFemaleConf ?: 0.25f)
                                        )
                                    )
                                } else {
                                    rejectedBounds.add(pixelBlob)
                                }
                            }
                        } finally {
                            blobCrop.recycle()
                        }
                    }
                }
            } else if (hasAmbiguousFemaleFallback && rawMaskBitmap == null &&
                (target == BlurTarget.FULL_PERSON || target == BlurTarget.PERSONS_AND_FACES)
            ) {
                ensureBodyMaskComputed()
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

            DetectionMaskResult(
                maskBitmap = finalMaskBitmap,
                faceBounds = acceptedRegions.map { it.bounds },
                personCoveragePercent = finalCoverage,
                detectedFacesCount = acceptedRegions.size,
                processingTimeMs = (SystemClock.elapsedRealtime() - start).coerceAtLeast(1L),
                faceRegions = acceptedRegions,
                rejectedFaceBounds = rejectedBounds
            )
        } finally {
            if (inferBitmap !== bitmap && !inferBitmap.isRecycled) {
                inferBitmap.recycle()
            }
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

        val tiltFromEyes = if (leftEye != null && rightEye != null && abs(rightEye.x - leftEye.x) > 4f) {
            Math.toDegrees(atan2((rightEye.y - leftEye.y).toDouble(), (rightEye.x - leftEye.x).toDouble())).toFloat()
        } else {
            face.headEulerAngleZ
        }

        return DetectedFaceRegion(
            trackingId = face.trackingId,
            bounds = bounds,
            faceContour = contourPts,
            leftEyeCenter = leftEye,
            rightEyeCenter = rightEye,
            eyeWidth = eyeWidth,
            eyeHeight = eyeHeight,
            headEulerAngleZ = tiltFromEyes.coerceIn(-45f, 45f),
            headEulerAngleY = face.headEulerAngleY
        )
    }

    private fun findSpatialSnapshot(normRect: RectF, nowMs: Long): SpatialTrackSnapshot? {
        synchronized(recentSpatialStates) {
            val iter = recentSpatialStates.iterator()
            var best: SpatialTrackSnapshot? = null
            var bestDist = 0.24f
            while (iter.hasNext()) {
                val snap = iter.next()
                if (nowMs - snap.timestampMs > 1600L) {
                    iter.remove()
                    continue
                }
                val dist = hypot(
                    (snap.normCenterX - normRect.centerX()).toDouble(),
                    (snap.normCenterY - normRect.centerY()).toDouble()
                ).toFloat()
                val ratioW = min(snap.normWidth, normRect.width()) / max(1e-4f, max(snap.normWidth, normRect.width()))
                if (dist < bestDist && ratioW > 0.35f) {
                    bestDist = dist
                    best = snap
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
            if (recentSpatialStates.size >= 24) {
                recentSpatialStates.removeFirst()
            }
            recentSpatialStates.addLast(
                SpatialTrackSnapshot(
                    normCenterX = normRect.centerX(),
                    normCenterY = normRect.centerY(),
                    normWidth = normRect.width(),
                    normHeight = normRect.height(),
                    isHuman = isHuman,
                    genderState = genderState,
                    timestampMs = nowMs
                )
            )
        }
    }

    private fun extractAlignedFaceCrop(bitmap: Bitmap, region: DetectedFaceRegion): Bitmap? {
        val bw = bitmap.width
        val bh = bitmap.height
        if (bw < 16 || bh < 16) return null
        val faceSize = max(region.bounds.width(), region.bounds.height())
        if (faceSize < 12f) return null

        val cropSize = (faceSize * 1.44f).roundToInt().coerceIn(32, max(bw, bh))
        val outSize = cropSize.coerceIn(64, 256)
        val out = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.rgb(128, 128, 128))

        val scale = outSize.toFloat() / cropSize.toFloat()
        val matrix = Matrix().apply {
            postTranslate(-region.bounds.centerX(), -region.bounds.centerY())
            if (abs(region.headEulerAngleZ) > 2f) {
                postRotate(-region.headEulerAngleZ)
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
        val fw = b.width().coerceAtLeast(16f)
        val fh = b.height().coerceAtLeast(16f)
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
        if (w < 16 || h < 16) return null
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
                    val halfBodyW = max(acc.width() * 1.9f, 0.14f)
                    if (nx in (acc.centerX() - halfBodyW)..(acc.centerX() + halfBodyW) && ny >= acc.top - acc.height() * 0.45f) {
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
        private const val ACCEL_DIR_NAME = "com.google.mlkit.acceleration"
        private const val ACCEL_ANALYTICS_FILE_NAME = "com.google.perception.acceleration_analytics_storage_v2."

        fun ensureMlKitAccelerationStoreReady(context: Context?) {
            val filesDir = context?.filesDir ?: return
            runCatching {
                val accelDir = File(filesDir, ACCEL_DIR_NAME)
                if (!accelDir.exists()) {
                    accelDir.mkdirs()
                }
                val analyticsFile = File(accelDir, ACCEL_ANALYTICS_FILE_NAME)
                if (!analyticsFile.exists()) {
                    analyticsFile.createNewFile()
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
            headYawDeg: Float = 0f
        ): TrackedGenderState {
            if (!prediction.hasModelScore) {
                return prevState?.copy(lastClassifiedAtMs = nowMs) ?: TrackedGenderState(
                    emaFemaleConf = 0.5f,
                    latchedGender = DetectedGender.UNKNOWN,
                    hasReliableScore = false,
                    confirmedFrames = 0,
                    lastClassifiedAtMs = nowMs
                )
            }

            val rawConf = prediction.femaleConfidence.coerceIn(0f, 1f)
            val absYaw = abs(headYawDeg)
            val isSteepProfile = absYaw >= 28f

            val rawVote = when {
                !prediction.viewsConsistent && rawConf in 0.34f..0.66f -> DetectedGender.UNKNOWN
                rawConf >= 0.59f -> DetectedGender.FEMALE
                rawConf <= 0.41f -> DetectedGender.MALE
                else -> DetectedGender.UNKNOWN
            }

            if (prevState == null || !prevState.hasReliableScore) {
                val canInstantLock = (prediction.viewsConsistent || rawConf >= 0.72f || rawConf <= 0.28f) &&
                    !isSteepProfile
                val latched = when {
                    canInstantLock && rawConf >= 0.63f -> DetectedGender.FEMALE
                    canInstantLock && rawConf <= 0.37f -> DetectedGender.MALE
                    else -> DetectedGender.UNKNOWN
                }
                val confirmed = if (latched != DetectedGender.UNKNOWN) 1 else 0
                val votes = if (rawVote != DetectedGender.UNKNOWN) listOf(rawVote) else emptyList()
                return TrackedGenderState(
                    emaFemaleConf = rawConf,
                    latchedGender = latched,
                    hasReliableScore = true,
                    confirmedFrames = confirmed,
                    lastClassifiedAtMs = nowMs,
                    recentVotes = votes
                )
            }

            val prevLatched = prevState.latchedGender
            val isOppositeStrong = (prevLatched == DetectedGender.FEMALE && rawConf <= 0.18f && !isSteepProfile && prediction.viewsConsistent) ||
                (prevLatched == DetectedGender.MALE && rawConf >= 0.82f && !isSteepProfile && prediction.viewsConsistent)

            val alpha = when {
                isOppositeStrong -> 0.82f
                prevState.confirmedFrames == 0 -> 0.55f
                isSteepProfile -> 0.14f
                rawVote == DetectedGender.UNKNOWN -> 0.20f
                rawVote == prevLatched -> 0.45f
                else -> 0.24f
            }

            val nextEma = (prevState.emaFemaleConf * (1f - alpha) + rawConf * alpha).coerceIn(0f, 1f)
            val updatedVotes = (prevState.recentVotes + rawVote).takeLast(7)
            val femaleVotes = updatedVotes.count { it == DetectedGender.FEMALE }
            val maleVotes = updatedVotes.count { it == DetectedGender.MALE }

            val canSoftSeedOverride = prevState.confirmedFrames == 0 && (
                (prediction.viewsConsistent && (rawConf >= 0.63f || rawConf <= 0.37f)) ||
                    rawConf >= 0.74f ||
                    rawConf <= 0.26f
                )

            val nextLatched = when {
                isOppositeStrong -> if (rawConf >= 0.5f) DetectedGender.FEMALE else DetectedGender.MALE
                prevLatched == DetectedGender.UNKNOWN -> when {
                    canSoftSeedOverride -> if (rawConf >= 0.5f) DetectedGender.FEMALE else DetectedGender.MALE
                    femaleVotes >= 2 && maleVotes == 0 && nextEma >= 0.59f -> DetectedGender.FEMALE
                    maleVotes >= 2 && femaleVotes == 0 && nextEma <= 0.41f -> DetectedGender.MALE
                    femaleVotes >= maleVotes + 2 && nextEma >= 0.61f -> DetectedGender.FEMALE
                    maleVotes >= femaleVotes + 2 && nextEma <= 0.39f -> DetectedGender.MALE
                    else -> DetectedGender.UNKNOWN
                }
                prevLatched == DetectedGender.FEMALE -> {
                    if (maleVotes >= 3 && femaleVotes <= 1 && nextEma <= 0.35f && !isSteepProfile) {
                        DetectedGender.MALE
                    } else {
                        DetectedGender.FEMALE
                    }
                }
                else -> {
                    if (femaleVotes >= 3 && maleVotes <= 1 && nextEma >= 0.65f && !isSteepProfile) {
                        DetectedGender.FEMALE
                    } else {
                        DetectedGender.MALE
                    }
                }
            }

            val nextConfirmed = when {
                nextLatched == DetectedGender.UNKNOWN -> 0
                nextLatched != prevLatched -> 1
                rawVote == nextLatched || !isSteepProfile -> (prevState.confirmedFrames + 1).coerceAtMost(30)
                else -> prevState.confirmedFrames
            }

            return TrackedGenderState(
                emaFemaleConf = nextEma,
                latchedGender = nextLatched,
                hasReliableScore = true,
                confirmedFrames = nextConfirmed,
                lastClassifiedAtMs = nowMs,
                recentVotes = updatedVotes
            )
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
