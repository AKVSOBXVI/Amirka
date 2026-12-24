package com.aistudio.ghaddalbasar.khfpzm.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import android.os.SystemClock
import com.example.ai.FacialDetailAnalyzer
import com.example.ai.GenderClassifier
import com.example.ai.LiteRtGenderClassifier
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.concurrent.ConcurrentHashMap
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Target mask scope emitted strictly by [FocusedGenderBlurEngine].
 */
enum class FocusedBlurTarget {
    FACIAL_FEATURES,
    FULL_FACE
}

/**
 * Final normalized `[0..1]` blur mask emitted ONLY when a face matches the active
 * gender filter (`WOMEN_ONLY` or `MEN_ONLY`).
 */
data class FocusedBlurMask(
    val trackingId: Int,
    val gender: DetectedGender,
    val emaFemaleProbability: Float,
    val rawFemaleProbability: Float,
    val beardMustacheScore: Float,
    val headEulerAngleZ: Float,
    val headEulerAngleY: Float,
    val fullFaceNormBounds: RectF,
    val targetNormBounds: RectF,
    val targetNormContour: List<PointF>,
    val observationCount: Int
)

/**
 * Result of updating a single face's EMA + multi-frame stability + anti-flip hysteresis state.
 */
data class FocusedClassificationResult(
    val gender: DetectedGender,
    val emaFemaleProbability: Float,
    val observationCount: Int,
    val isConfirmed: Boolean,
    val flipBlockedByHysteresis: Boolean
)

/**
 * Standalone, single-purpose local AI engine dedicated ONLY to:
 * 1. ML Kit face & landmark/contour detection with roll/yaw pose alignment.
 * 2. Single-pass dimension normalization for close-up and distant faces (zero double division).
 * 3. LiteRT gender estimation (`FEMALE` / `MALE`) with beard/mustache micro-texture cue
 *    (distinguishing real hair from shadows; never treating beard absence as female proof).
 * 4. Per-track EMA moving average + multi-frame stability + anti-flip hysteresis.
 * 5. Returning blur masks strictly matching [PersonFilter.WOMEN_ONLY] or [PersonFilter.MEN_ONLY]
 *    for either tight facial features ([FocusedBlurTarget.FACIAL_FEATURES]) or full face
 *    ([FocusedBlurTarget.FULL_FACE]).
 *
 * Intentionally excludes clothing/lingerie rules, audio/voice hints, and 60-minute locks.
 */
class FocusedGenderBlurEngine(
    context: Context? = null,
    private val genderClassifier: GenderClassifier? = context?.applicationContext?.let {
        LiteRtGenderClassifier(it)
    },
    private val ownsClassifier: Boolean = context != null,
    private val accurateMode: Boolean = true,
    private val baseEmaAlpha: Float = 0.38f,
    private val requiredConfirmFrames: Int = 2,
    private val flipConfirmFrames: Int = 3,
    private val trackExpiryMs: Long = 10_000L
) : AutoCloseable {

    private data class FocusedTrackState(
        val emaFemaleProb: Float,
        val confirmedGender: DetectedGender,
        val observationCount: Int,
        val pendingOppositeGender: DetectedGender,
        val pendingOppositeCount: Int,
        val lastBeardScore: Float,
        val lastSeenMs: Long
    )

    private val trackStates = ConcurrentHashMap<Int, FocusedTrackState>()
    @Volatile
    private var faceDetector: FaceDetector? = null
    @Volatile
    private var detectorClosed = false

    private fun getOrCreateDetector(): FaceDetector {
        val existing = faceDetector
        if (existing != null) return existing
        synchronized(this) {
            faceDetector?.let { return it }
            val options = FaceDetectorOptions.Builder()
                .setPerformanceMode(
                    if (accurateMode) FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE
                    else FaceDetectorOptions.PERFORMANCE_MODE_FAST
                )
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .setMinFaceSize(MIN_FACE_SIZE_RATIO)
                .enableTracking()
                .build()
            val client = FaceDetection.getClient(options)
            faceDetector = client
            return client
        }
    }

    /**
     * Full standalone pipeline: ML Kit face detection -> single-pass normalization ->
     * roll/yaw upright alignment -> LiteRT classification + beard cue ->
     * EMA + multi-frame stability + anti-flip hysteresis -> strict gender mask output.
     */
    suspend fun detectAndFilter(
        bitmap: Bitmap,
        personFilter: PersonFilter,
        blurTarget: FocusedBlurTarget = FocusedBlurTarget.FULL_FACE,
        nowMs: Long = SystemClock.elapsedRealtime()
    ): List<FocusedBlurMask> {
        if (detectorClosed || bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) {
            return emptyList()
        }
        evictExpiredTracks(nowMs)

        val detector = getOrCreateDetector()
        val image = InputImage.fromBitmap(bitmap, 0)
        val faces = detector.process(image).awaitTask()
        if (faces.isEmpty()) return emptyList()

        val sourceW = bitmap.width
        val sourceH = bitmap.height
        val classifier = genderClassifier
        val output = ArrayList<FocusedBlurMask>(faces.size)

        for ((index, face) in faces.withIndex()) {
            val trackingId = face.trackingId ?: (index + FALLBACK_TRACK_ID_BASE)
            val boundsPx = RectF(face.boundingBox)
            // Single-pass pixel -> normalized conversion (NO double division).
            val fullFaceNorm = normalizeBoundsOnce(boundsPx, sourceW, sourceH)
            if (fullFaceNorm.width() < MIN_NORM_FACE_DIM || fullFaceNorm.height() < MIN_NORM_FACE_DIM) {
                continue
            }

            val leftEyePx = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
            val rightEyePx = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
            val rollDeg = resolveEyeRollAngleDeg(leftEyePx, rightEyePx, face.headEulerAngleZ)
            val yawDeg = face.headEulerAngleY

            val alignedCrop = alignFaceCrop(
                source = bitmap,
                boundsPx = boundsPx,
                rollDeg = rollDeg,
                yawDeg = yawDeg
            )
            var rawFemaleProb = 0.5f
            var beardScore = 0f
            var skewedLighting = false
            if (alignedCrop != null) {
                try {
                    val detail = analyzeBeardCue(alignedCrop)
                    beardScore = detail.first
                    skewedLighting = detail.second
                    if (classifier != null) {
                        val pred = classifier.classifyFace(alignedCrop, highScrutiny = true)
                        if (pred.hasModelScore) {
                            rawFemaleProb = pred.femaleConfidence.coerceIn(0f, 1f)
                        }
                        beardScore = max(beardScore, pred.lowerFaceMaleCueScore)
                        skewedLighting = skewedLighting || pred.lightingSkewed
                    }
                } finally {
                    if (!alignedCrop.isRecycled) alignedCrop.recycle()
                }
            }

            val classified = updateTrackGender(
                trackingId = trackingId,
                rawFemaleProb = rawFemaleProb,
                beardMustacheScore = beardScore,
                faceNormWidth = fullFaceNorm.width(),
                yawDeg = yawDeg,
                lightingSkewed = skewedLighting,
                nowMs = nowMs
            )

            if (!classified.isConfirmed || !matchesSelectedFilter(classified.gender, personFilter)) {
                continue
            }

            val normContour = extractNormalizedContour(face, sourceW, sourceH)
            val leftEyeNorm = leftEyePx?.let { PointF((it.x / sourceW).coerceIn(0f, 1f), (it.y / sourceH).coerceIn(0f, 1f)) }
            val rightEyeNorm = rightEyePx?.let { PointF((it.x / sourceW).coerceIn(0f, 1f), (it.y / sourceH).coerceIn(0f, 1f)) }
            val targetNormBounds = if (blurTarget == FocusedBlurTarget.FACIAL_FEATURES) {
                extractFacialFeaturesMask(fullFaceNorm, normContour, leftEyeNorm, rightEyeNorm)
            } else {
                fullFaceNorm
            }

            output.add(
                FocusedBlurMask(
                    trackingId = trackingId,
                    gender = classified.gender,
                    emaFemaleProbability = classified.emaFemaleProbability,
                    rawFemaleProbability = rawFemaleProb,
                    beardMustacheScore = beardScore,
                    headEulerAngleZ = rollDeg,
                    headEulerAngleY = yawDeg,
                    fullFaceNormBounds = fullFaceNorm,
                    targetNormBounds = targetNormBounds,
                    targetNormContour = normContour,
                    observationCount = classified.observationCount
                )
            )
        }
        return output
    }

    /**
     * One-line synchronous hook for [PersonDetectorEngine] and [ScreenShieldService]:
     * applies EMA smoothing, multi-frame stability, beard/mustache support, and anti-flip hysteresis
     * to already-normalized [DetectedFaceRegion] detections, returning masks strictly matching [personFilter].
     */
    fun refineAndFilterMasks(
        regions: List<DetectedFaceRegion>,
        personFilter: PersonFilter,
        blurTarget: BlurTarget = BlurTarget.FULL_FACE,
        nowMs: Long = SystemClock.elapsedRealtime()
    ): List<FocusedBlurMask> {
        if (regions.isEmpty()) return emptyList()
        evictExpiredTracks(nowMs)
        val focusedTarget = if (blurTarget == BlurTarget.EYES_ONLY) {
            FocusedBlurTarget.FACIAL_FEATURES
        } else {
            FocusedBlurTarget.FULL_FACE
        }
        val output = ArrayList<FocusedBlurMask>(regions.size)
        for ((index, region) in regions.withIndex()) {
            val tid = region.trackingId ?: (index + FALLBACK_TRACK_ID_BASE)
            val fullNorm = normalizeRegionIfNeeded(region.bounds, isAlreadyNormalized = true, sourceWidthPx = 1, sourceHeightPx = 1)
            val rollDeg = resolveEyeRollAngleDeg(region.leftEyeCenter, region.rightEyeCenter, region.headEulerAngleZ)
            val classified = updateTrackGender(
                trackingId = tid,
                rawFemaleProb = region.femaleConfidence.coerceIn(0f, 1f),
                beardMustacheScore = region.beardMustacheScore.coerceIn(0f, 1f),
                faceNormWidth = fullNorm.width(),
                yawDeg = region.headEulerAngleY,
                lightingSkewed = false,
                nowMs = nowMs
            )
            if (!classified.isConfirmed || !matchesSelectedFilter(classified.gender, personFilter)) {
                continue
            }
            val targetNorm = if (focusedTarget == FocusedBlurTarget.FACIAL_FEATURES) {
                region.facialFeaturesBounds?.let { RectF(it) }
                    ?: extractFacialFeaturesMask(fullNorm, region.faceContour, region.leftEyeCenter, region.rightEyeCenter)
            } else {
                fullNorm
            }
            output.add(
                FocusedBlurMask(
                    trackingId = tid,
                    gender = classified.gender,
                    emaFemaleProbability = classified.emaFemaleProbability,
                    rawFemaleProbability = region.femaleConfidence.coerceIn(0f, 1f),
                    beardMustacheScore = region.beardMustacheScore.coerceIn(0f, 1f),
                    headEulerAngleZ = rollDeg,
                    headEulerAngleY = region.headEulerAngleY,
                    fullFaceNormBounds = fullNorm,
                    targetNormBounds = targetNorm,
                    targetNormContour = if (focusedTarget == FocusedBlurTarget.FACIAL_FEATURES) {
                        region.facialFeaturesContour.ifEmpty { region.faceContour }
                    } else {
                        region.faceContour
                    },
                    observationCount = classified.observationCount
                )
            )
        }
        return output
    }

    /**
     * Per-track EMA moving average + multi-frame stability + beard/mustache support + anti-flip hysteresis.
     */
    fun updateTrackGender(
        trackingId: Int,
        rawFemaleProb: Float,
        beardMustacheScore: Float,
        faceNormWidth: Float = 0.14f,
        yawDeg: Float = 0f,
        lightingSkewed: Boolean = false,
        nowMs: Long = SystemClock.elapsedRealtime()
    ): FocusedClassificationResult {
        val clampedRaw = rawFemaleProb.coerceIn(0f, 1f)
        val clampedBeard = beardMustacheScore.coerceIn(0f, 1f)
        val effectiveAlpha = resolveAdaptiveEmaAlpha(
            baseAlpha = baseEmaAlpha,
            faceNormWidth = faceNormWidth,
            yawDeg = yawDeg,
            lightingSkewed = lightingSkewed
        )

        val prev = trackStates[trackingId]
        val blendedBeard = if (prev != null) {
            prev.lastBeardScore * 0.65f + clampedBeard * 0.35f
        } else {
            clampedBeard
        }

        // Real facial hair acts only as a bounded supporting male cue; zero beard adds ZERO female bias.
        val beardAdjustedProb = if (blendedBeard >= BEARD_CUE_MIN_SUPPORT) {
            (clampedRaw - (blendedBeard * 0.16f).coerceAtMost(0.16f)).coerceIn(0f, 1f)
        } else {
            clampedRaw
        }

        if (prev == null) {
            val frameVote = classifyRawFrameVote(beardAdjustedProb, blendedBeard)
            val strongInstant = (frameVote == DetectedGender.FEMALE && beardAdjustedProb >= STRONG_FEMALE_INSTANT_THRESHOLD && blendedBeard < BEARD_BLOCK_FEMALE_THRESHOLD) ||
                (frameVote == DetectedGender.MALE && (beardAdjustedProb <= STRONG_MALE_INSTANT_THRESHOLD || blendedBeard >= BEARD_BLOCK_FEMALE_THRESHOLD))
            val confirmed = if (strongInstant || requiredConfirmFrames <= 1) frameVote else DetectedGender.UNKNOWN
            val nextState = FocusedTrackState(
                emaFemaleProb = beardAdjustedProb,
                confirmedGender = confirmed,
                observationCount = 1,
                pendingOppositeGender = DetectedGender.UNKNOWN,
                pendingOppositeCount = 0,
                lastBeardScore = blendedBeard,
                lastSeenMs = nowMs
            )
            trackStates[trackingId] = nextState
            return FocusedClassificationResult(
                gender = confirmed,
                emaFemaleProbability = nextState.emaFemaleProb,
                observationCount = 1,
                isConfirmed = confirmed != DetectedGender.UNKNOWN,
                flipBlockedByHysteresis = false
            )
        }

        val newEma = (prev.emaFemaleProb * (1f - effectiveAlpha) + beardAdjustedProb * effectiveAlpha).coerceIn(0f, 1f)
        val newObs = prev.observationCount + 1
        var nextConfirmed = prev.confirmedGender
        var nextOppGender = DetectedGender.UNKNOWN
        var nextOppCount = 0
        var flipBlocked = false

        if (prev.confirmedGender == DetectedGender.UNKNOWN) {
            val vote = classifyRawFrameVote(newEma, blendedBeard)
            if (vote != DetectedGender.UNKNOWN) {
                if (newObs >= requiredConfirmFrames) {
                    nextConfirmed = vote
                } else {
                    nextOppGender = vote
                    nextOppCount = 1
                }
            }
        } else {
            // Anti-flip hysteresis: block single-frame noise and require repeated strong opposing evidence.
            val wantsMaleFlip = prev.confirmedGender == DetectedGender.FEMALE &&
                (beardAdjustedProb <= HYSTERESIS_FLIP_TO_MALE_MAX || blendedBeard >= BEARD_BLOCK_FEMALE_THRESHOLD)
            val wantsFemaleFlip = prev.confirmedGender == DetectedGender.MALE &&
                beardAdjustedProb >= HYSTERESIS_FLIP_TO_FEMALE_MIN &&
                blendedBeard < BEARD_BLOCK_FEMALE_THRESHOLD

            when {
                wantsMaleFlip -> {
                    val count = if (prev.pendingOppositeGender == DetectedGender.MALE) prev.pendingOppositeCount + 1 else 1
                    val strongBeardConfirmed = blendedBeard >= BEARD_BLOCK_FEMALE_THRESHOLD && beardAdjustedProb < 0.72f
                    if (count >= flipConfirmFrames || (strongBeardConfirmed && count >= 2)) {
                        nextConfirmed = DetectedGender.MALE
                    } else {
                        nextOppGender = DetectedGender.MALE
                        nextOppCount = count
                        flipBlocked = true
                    }
                }
                wantsFemaleFlip -> {
                    val count = if (prev.pendingOppositeGender == DetectedGender.FEMALE) prev.pendingOppositeCount + 1 else 1
                    if (count >= flipConfirmFrames && newEma >= HYSTERESIS_FLIP_TO_FEMALE_MIN) {
                        nextConfirmed = DetectedGender.FEMALE
                    } else {
                        nextOppGender = DetectedGender.FEMALE
                        nextOppCount = count
                        flipBlocked = true
                    }
                }
                else -> {
                    val oppositeRaw = classifyRawFrameVote(beardAdjustedProb, blendedBeard)
                    val rawOpposesConfirmed =
                        (prev.confirmedGender == DetectedGender.MALE && clampedRaw >= FEMALE_THRESHOLD) ||
                            (prev.confirmedGender == DetectedGender.FEMALE && clampedRaw <= MALE_THRESHOLD)
                    if ((oppositeRaw != DetectedGender.UNKNOWN && oppositeRaw != prev.confirmedGender) || rawOpposesConfirmed) {
                        flipBlocked = true
                    }
                }
            }
        }

        val updated = FocusedTrackState(
            emaFemaleProb = newEma,
            confirmedGender = nextConfirmed,
            observationCount = newObs,
            pendingOppositeGender = nextOppGender,
            pendingOppositeCount = nextOppCount,
            lastBeardScore = blendedBeard,
            lastSeenMs = nowMs
        )
        trackStates[trackingId] = updated
        return FocusedClassificationResult(
            gender = nextConfirmed,
            emaFemaleProbability = newEma,
            observationCount = newObs,
            isConfirmed = nextConfirmed != DetectedGender.UNKNOWN,
            flipBlockedByHysteresis = flipBlocked
        )
    }

    fun reset() {
        trackStates.clear()
    }

    override fun close() {
        detectorClosed = true
        trackStates.clear()
        val det = synchronized(this) {
            val d = faceDetector
            faceDetector = null
            d
        }
        runCatching { det?.close() }
        if (ownsClassifier) {
            runCatching { genderClassifier?.close() }
        }
    }

    private fun evictExpiredTracks(nowMs: Long) {
        if (trackStates.isEmpty()) return
        for ((tid, state) in trackStates.entries) {
            if ((nowMs - state.lastSeenMs) > trackExpiryMs) {
                trackStates.remove(tid, state)
            }
        }
    }

    private fun analyzeBeardCue(crop128Source: Bitmap): Pair<Float, Boolean> {
        val scaled = if (crop128Source.width == 128 && crop128Source.height == 128) {
            crop128Source
        } else {
            runCatching { Bitmap.createScaledBitmap(crop128Source, 128, 128, true) }.getOrNull()
                ?: return 0f to false
        }
        return try {
            val pixels = IntArray(128 * 128)
            scaled.getPixels(pixels, 0, 128, 0, 0, 128, 128)
            val report = FacialDetailAnalyzer.analyze128x128Pixels(pixels)
            report.lowerFaceMaleCueScore to (report.lightingSkewed || report.shadowLikely)
        } finally {
            if (scaled !== crop128Source && !scaled.isRecycled) {
                scaled.recycle()
            }
        }
    }

    private fun extractNormalizedContour(face: Face, sourceW: Int, sourceH: Int): List<PointF> {
        val oval = face.getContour(FaceContour.FACE)?.points ?: return emptyList()
        if (oval.size < 6 || sourceW <= 0 || sourceH <= 0) return emptyList()
        val invW = 1f / sourceW.toFloat()
        val invH = 1f / sourceH.toFloat()
        return oval.map { pt ->
            PointF((pt.x * invW).coerceIn(0f, 1f), (pt.y * invH).coerceIn(0f, 1f))
        }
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
        private const val MIN_FACE_SIZE_RATIO = 0.04f
        private const val MIN_NORM_FACE_DIM = 0.015f
        private const val FALLBACK_TRACK_ID_BASE = 900_000

        const val FEMALE_THRESHOLD = 0.56f
        const val MALE_THRESHOLD = 0.44f
        const val STRONG_FEMALE_INSTANT_THRESHOLD = 0.80f
        const val STRONG_MALE_INSTANT_THRESHOLD = 0.20f
        const val HYSTERESIS_FLIP_TO_MALE_MAX = 0.34f
        const val HYSTERESIS_FLIP_TO_FEMALE_MIN = 0.68f
        const val BEARD_CUE_MIN_SUPPORT = 0.22f
        const val BEARD_BLOCK_FEMALE_THRESHOLD = 0.42f

        /**
         * Single-pass pixel -> normalized `[0f..1f]` conversion.
         * Never divides by image dimensions more than once.
         */
        fun normalizeBoundsOnce(boundsPx: RectF, sourceWidthPx: Int, sourceHeightPx: Int): RectF {
            if (sourceWidthPx <= 0 || sourceHeightPx <= 0) {
                return RectF(0f, 0f, 0f, 0f)
            }
            val invW = 1f / sourceWidthPx.toFloat()
            val invH = 1f / sourceHeightPx.toFloat()
            val l = (boundsPx.left * invW).coerceIn(0f, 1f)
            val t = (boundsPx.top * invH).coerceIn(0f, 1f)
            val r = (boundsPx.right * invW).coerceIn(l, 1f)
            val b = (boundsPx.bottom * invH).coerceIn(t, 1f)
            return RectF(l, t, r, b)
        }

        /**
         * Explicit guard against accidental double-division when callers pass either pixel or normalized rects.
         */
        fun normalizeRegionIfNeeded(
            rect: RectF,
            isAlreadyNormalized: Boolean,
            sourceWidthPx: Int,
            sourceHeightPx: Int
        ): RectF = if (isAlreadyNormalized) {
            val l = rect.left.coerceIn(0f, 1f)
            val t = rect.top.coerceIn(0f, 1f)
            val r = rect.right.coerceIn(l, 1f)
            val b = rect.bottom.coerceIn(t, 1f)
            RectF(l, t, r, b)
        } else {
            normalizeBoundsOnce(rect, sourceWidthPx, sourceHeightPx)
        }

        /**
         * Computes roll correction angle from eye landmarks, falling back to ML Kit Euler Z.
         */
        fun resolveEyeRollAngleDeg(
            leftEye: PointF?,
            rightEye: PointF?,
            fallbackEulerZ: Float
        ): Float {
            if (leftEye == null || rightEye == null) {
                return fallbackEulerZ.coerceIn(-45f, 45f)
            }
            val dx = rightEye.x - leftEye.x
            val dy = rightEye.y - leftEye.y
            if (abs(dx) < 1e-3f && abs(dy) < 1e-3f) {
                return fallbackEulerZ.coerceIn(-45f, 45f)
            }
            // Ensure left-to-right ordering regardless of mirrored/landmark convention.
            val angleRad = if (dx >= 0f) atan2(dy, dx) else atan2(-dy, -dx)
            return Math.toDegrees(angleRad.toDouble()).toFloat().coerceIn(-45f, 45f)
        }

        /**
         * Extracts an upright, roll-aligned, yaw-aware padded square face crop for LiteRT inference.
         */
        fun alignFaceCrop(
            source: Bitmap,
            boundsPx: RectF,
            rollDeg: Float,
            yawDeg: Float
        ): Bitmap? {
            if (source.isRecycled || source.width < 12 || source.height < 12) return null
            val fw = boundsPx.width().coerceAtLeast(1f)
            val fh = boundsPx.height().coerceAtLeast(1f)
            val yawFactor = 1f + (abs(yawDeg).coerceIn(0f, 45f) / 45f) * 0.14f
            val side = (max(fw, fh) * 1.24f * yawFactor).roundToInt().coerceIn(24, max(source.width, source.height))
            val outSize = min(side, 256).coerceAtLeast(32)
            val out = runCatching {
                Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
            }.getOrNull() ?: return null

            val canvas = Canvas(out)
            val matrix = Matrix().apply {
                postTranslate(-boundsPx.centerX(), -boundsPx.centerY())
                if (abs(rollDeg) >= 1.5f) {
                    postRotate(-rollDeg)
                }
                val scale = outSize.toFloat() / side.toFloat()
                postScale(scale, scale)
                postTranslate(outSize * 0.5f, outSize * 0.5f)
            }
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
            canvas.drawBitmap(source, matrix, paint)
            return out
        }

        /**
         * Derives a tight inner facial-features mask (eyes + nose + mouth) inside normalized face bounds.
         */
        fun extractFacialFeaturesMask(
            faceNormBounds: RectF,
            contour: List<PointF>,
            leftEye: PointF?,
            rightEye: PointF?
        ): RectF {
            val w = faceNormBounds.width()
            val h = faceNormBounds.height()
            if (w <= 0f || h <= 0f) return RectF(faceNormBounds)
            val innerL = (faceNormBounds.left + w * 0.14f).coerceIn(0f, 1f)
            val innerR = (faceNormBounds.right - w * 0.14f).coerceIn(innerL, 1f)
            val innerT = if (leftEye != null && rightEye != null) {
                (min(leftEye.y, rightEye.y) - h * 0.10f).coerceIn(faceNormBounds.top, faceNormBounds.bottom)
            } else {
                (faceNormBounds.top + h * 0.24f).coerceIn(0f, 1f)
            }
            val innerB = if (contour.size >= 6) {
                val maxContourY = contour.maxOf { it.y }
                (maxContourY - h * 0.10f).coerceIn(innerT, faceNormBounds.bottom)
            } else {
                (faceNormBounds.bottom - h * 0.12f).coerceIn(innerT, 1f)
            }
            return RectF(innerL, innerT, innerR, innerB)
        }

        fun resolveAdaptiveEmaAlpha(
            baseAlpha: Float,
            faceNormWidth: Float,
            yawDeg: Float,
            lightingSkewed: Boolean
        ): Float {
            var alpha = baseAlpha.coerceIn(0.15f, 0.70f)
            if (faceNormWidth < 0.08f) alpha *= 0.80f // Dampen jitter on distant small faces.
            if (abs(yawDeg) >= 24f) alpha *= 0.78f    // Dampen noisy side-angle predictions.
            if (lightingSkewed) alpha *= 0.72f        // Dampen skewed lighting/shadow swings.
            return alpha.coerceIn(0.14f, 0.70f)
        }

        fun classifyRawFrameVote(femaleProb: Float, beardScore: Float): DetectedGender = when {
            beardScore >= BEARD_BLOCK_FEMALE_THRESHOLD && femaleProb < 0.78f -> DetectedGender.MALE
            femaleProb >= FEMALE_THRESHOLD -> DetectedGender.FEMALE
            femaleProb <= MALE_THRESHOLD -> DetectedGender.MALE
            else -> DetectedGender.UNKNOWN
        }

        /**
         * Strictly matches the requested filter (`WOMEN_ONLY` or `MEN_ONLY`);
         * never includes unconfirmed/UNKNOWN faces in strict single-gender modes.
         */
        fun matchesSelectedFilter(gender: DetectedGender, personFilter: PersonFilter): Boolean = when (personFilter) {
            PersonFilter.WOMEN_ONLY -> gender == DetectedGender.FEMALE
            PersonFilter.MEN_ONLY -> gender == DetectedGender.MALE
            PersonFilter.WOMEN_AND_MEN -> gender == DetectedGender.FEMALE || gender == DetectedGender.MALE
        }
    }
}
