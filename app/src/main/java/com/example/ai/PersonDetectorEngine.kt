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
