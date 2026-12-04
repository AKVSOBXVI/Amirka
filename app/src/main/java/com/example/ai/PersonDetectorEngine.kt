package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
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
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class PersonDetectorEngine(
    context: Context? = null,
    private val genderClassifier: GenderClassifier? = context?.applicationContext?.let {
        LiteRtGenderClassifier(it)
    }
) {

    @Volatile private var singleSegInitialized = false
    @Volatile private var streamSegInitialized = false
    @Volatile private var fastBoxFaceInitialized = false
    @Volatile private var fastEyeFaceInitialized = false
    @Volatile private var streamFaceInitialized = false
    @Volatile private var accurateFaceInitialized = false

    private val genderConfidenceEma = object : LinkedHashMap<Int, Float>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Int, Float>?): Boolean = size > 64
    }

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
            .setMinFaceSize(0.03f)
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
            .setMinFaceSize(0.03f)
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
            .setMinFaceSize(0.04f)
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

    suspend fun warmUp(
        target: BlurTarget,
        powerProfile: PowerProfile,
        personFilter: PersonFilter
    ) = withContext(Dispatchers.Default) {
        val dummy = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            val image = InputImage.fromBitmap(dummy, 0)
            coroutineScope {
                val faceJob = async {
                    runCatching {
                        selectFaceDetector(target, powerProfile, streamMode = true).process(image).awaitResult()
                    }
                }
                val segJob = async {
                    runCatching { streamSegmenter.process(image).awaitResult() }
                }
                val genderJob = if (personFilter != PersonFilter.WOMEN_AND_MEN) {
                    async { runCatching { genderClassifier?.warmUp() } }
                } else {
                    null
                }
                faceJob.await()
                segJob.await()
                genderJob?.await()
            }
        } finally {
            dummy.recycle()
        }
    }

    private fun selectFaceDetector(
        target: BlurTarget,
        powerProfile: PowerProfile,
        streamMode: Boolean
    ): FaceDetector = when {
        !streamMode -> accurateFaceDetector
        target == BlurTarget.EYES_ONLY && powerProfile == PowerProfile.HIGH_PRECISION -> streamFaceDetector
        target == BlurTarget.EYES_ONLY -> fastEyeLandmarkDetector
        else -> fastBoxFaceDetector
    }

    suspend fun detect(
        bitmap: Bitmap,
        target: BlurTarget,
        powerProfile: PowerProfile,
        streamMode: Boolean = false,
        personFilter: PersonFilter = PersonFilter.WOMEN_AND_MEN,
        silhouetteFallbackWhenNoFaces: Boolean = false
    ): DetectionMaskResult = withContext(Dispatchers.Default) {
        val start = SystemClock.elapsedRealtime()

        // Downscale inference input in streamMode to maximize FPS and minimize battery drain,
        // while keeping returned face/eye/contour coordinates mapped back to the caller's bitmap size.
        val maxInferSide = when {
            !streamMode -> bitmap.width.coerceAtLeast(bitmap.height)
            powerProfile == PowerProfile.BATTERY_SAVER -> 540
            powerProfile == PowerProfile.BALANCED -> 768
            else -> 960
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
                        val detector = selectFaceDetector(target, powerProfile, streamMode)
                        val faces = detector.process(inputImage).awaitResult()
                        extractFaceRegions(
                            faces = faces,
                            sourceBitmap = bitmap,
                            invScaleX = invScaleX,
                            invScaleY = invScaleY,
                            classifyGender = personFilter != PersonFilter.WOMEN_AND_MEN
                        )
                    }
                } else {
                    null
                }

                var segResult = segDeferred?.await()
                val allFaces = faceDeferred?.await().orEmpty()

                // Continuous-lock fallback: if FULL_FACE or EYES_ONLY temporarily loses a sideways/fast-moving face
                // during live tracking, run stream segmentation on the same scaled frame to stay locked.
                if (
                    segResult == null &&
                    silhouetteFallbackWhenNoFaces &&
                    (target == BlurTarget.FULL_FACE || target == BlurTarget.EYES_ONLY) &&
                    allFaces.isEmpty()
                ) {
                    val mask = runCatching { streamSegmenter.process(inputImage).awaitResult() }.getOrNull()
                    if (mask != null) {
                        segResult = buildMaskBitmap(mask.buffer, mask.width, mask.height)
                    }
                }

                val filteredFaces = filterFacesByPersonFilter(allFaces, personFilter)

                // If user selected Women Only or Men Only and segmentation ran, keep only person blobs
                // associated with matching faces so opposite-gender people remain unblurred.
                val finalMaskPair = if (
                    segResult?.first != null &&
                    personFilter != PersonFilter.WOMEN_AND_MEN &&
                    allFaces.isNotEmpty()
                ) {
                    filterSegmentationMaskByFaces(
                        maskBitmap = segResult.first!!,
                        imageWidth = bitmap.width.toFloat(),
                        imageHeight = bitmap.height.toFloat(),
                        allFaces = allFaces,
                        matchedFaces = filteredFaces
                    )
                } else {
                    segResult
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
                    faceRegions = exposedFaceRegions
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
        classifyGender: Boolean
    ): List<DetectedFaceRegion> {
        if (faces.isEmpty()) return emptyList()
        val results = ArrayList<DetectedFaceRegion>(faces.size)
        for (face in faces) {
            val b = face.boundingBox
            val scaledBounds = RectF(
                (b.left * invScaleX).coerceIn(0f, sourceBitmap.width.toFloat()),
                (b.top * invScaleY).coerceIn(0f, sourceBitmap.height.toFloat()),
                (b.right * invScaleX).coerceIn(0f, sourceBitmap.width.toFloat()),
                (b.bottom * invScaleY).coerceIn(0f, sourceBitmap.height.toFloat())
            )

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

            var detectedGender = DetectedGender.UNKNOWN
            var femaleConfidence = 0.5f

            if (classifyGender && genderClassifier != null && scaledBounds.width() >= 16f && scaledBounds.height() >= 16f) {
                val crop = cropFaceWithMargin(sourceBitmap, scaledBounds)
                if (crop != null) {
                    try {
                        val prediction = genderClassifier.classifyFace(crop)
                        val trackId = face.trackingId
                        val smoothedConf = if (trackId != null && prediction.gender != DetectedGender.UNKNOWN) {
                            synchronized(genderConfidenceEma) {
                                val prev = genderConfidenceEma[trackId]
                                val next = if (prev != null) {
                                    prev * 0.55f + prediction.femaleConfidence * 0.45f
                                } else {
                                    prediction.femaleConfidence
                                }
                                genderConfidenceEma[trackId] = next
                                next
                            }
                        } else {
                            prediction.femaleConfidence
                        }
                        femaleConfidence = smoothedConf
                        detectedGender = if (prediction.gender == DetectedGender.UNKNOWN) {
                            DetectedGender.UNKNOWN
                        } else when {
                            smoothedConf >= 0.56f -> DetectedGender.FEMALE
                            smoothedConf <= 0.44f -> DetectedGender.MALE
                            else -> DetectedGender.UNKNOWN
                        }
                    } finally {
                        if (crop !== sourceBitmap) crop.recycle()
                    }
                }
            }

            results.add(
                DetectedFaceRegion(
                    trackingId = face.trackingId,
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
            )
        }
        return results
    }

    private fun cropFaceWithMargin(source: Bitmap, bounds: RectF): Bitmap? {
        val marginW = bounds.width() * 0.22f
        val marginTop = bounds.height() * 0.28f
        val marginBottom = bounds.height() * 0.18f
        val left = (bounds.left - marginW).roundToInt().coerceIn(0, source.width - 1)
        val top = (bounds.top - marginTop).roundToInt().coerceIn(0, source.height - 1)
        val right = (bounds.right + marginW).roundToInt().coerceIn(left + 1, source.width)
        val bottom = (bounds.bottom + marginBottom).roundToInt().coerceIn(top + 1, source.height)
        val cropW = right - left
        val cropH = bottom - top
        if (cropW < 12 || cropH < 12) return null
        return runCatching {
            Bitmap.createBitmap(source, left, top, cropW, cropH)
        }.getOrNull()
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

        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(maskBitmap)
        val keepColumns = BooleanArray(mw) { true }

        for (blob in blobs) {
            val blobCenterX = blob.centerX() * imageWidth
            val hasMatchedFace = matchedFaces.any { face ->
                face.bounds.centerX() in (blob.left * imageWidth - face.bounds.width() * 0.5f)..(blob.right * imageWidth + face.bounds.width() * 0.5f)
            }
            val hasRejectedFace = rejectedFaces.any { face ->
                face.bounds.centerX() in (blob.left * imageWidth - face.bounds.width() * 0.5f)..(blob.right * imageWidth + face.bounds.width() * 0.5f)
            }
            if (!hasMatchedFace && (hasRejectedFace || matchedFaces.isEmpty() || kotlin.math.abs(blobCenterX - (rejectedFaces.firstOrNull()?.bounds?.centerX() ?: -999f)) < 180f)) {
                val startCol = (blob.left * mw).roundToInt().coerceIn(0, mw - 1)
                val endCol = (blob.right * mw).roundToInt().coerceIn(startCol, mw - 1)
                for (c in startCol..endCol) {
                    keepColumns[c] = false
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

        for (i in 0 until pixelCount) {
            val confidence = buffer.float
            if (confidence > 0.24f) {
                detectedCount++
                val normalized = ((confidence - 0.24f) / 0.28f).coerceIn(0f, 1f)
                val alpha = (normalized * 255f).toInt()
                pixels[i] = Color.argb(alpha, 255, 255, 255)
            } else {
                pixels[i] = Color.TRANSPARENT
            }
        }

        val coveragePercent = ((detectedCount * 100f) / pixelCount).toInt().coerceIn(0, 100)
        if (coveragePercent < 1) {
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
    }

    companion object {
        fun shouldBlurFace(gender: DetectedGender, filter: PersonFilter): Boolean = when (filter) {
            PersonFilter.WOMEN_AND_MEN -> true
            PersonFilter.WOMEN_ONLY -> gender == DetectedGender.FEMALE || gender == DetectedGender.UNKNOWN
            PersonFilter.MEN_ONLY -> gender == DetectedGender.MALE || gender == DetectedGender.UNKNOWN
        }

        fun filterFacesByPersonFilter(
            faces: List<DetectedFaceRegion>,
            filter: PersonFilter
        ): List<DetectedFaceRegion> {
            if (filter == PersonFilter.WOMEN_AND_MEN) return faces
            return faces.filter { shouldBlurFace(it.gender, filter) }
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
