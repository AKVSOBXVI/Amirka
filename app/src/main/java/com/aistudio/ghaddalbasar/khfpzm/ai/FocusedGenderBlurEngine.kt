package com.aistudio.ghaddalbasar.khfpzm.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import android.os.SystemClock
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurMode
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.ai.FacialDetailAnalyzer
import com.example.ai.GenderClassifier
import com.example.ai.LiteRtGenderClassifier
import com.example.ai.SubjectSpeciesFilter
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
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Target mask scope emitted by [FocusedGenderBlurEngine].
 */
enum class FocusedBlurTarget {
    FACIAL_FEATURES,
    FULL_FACE,
    FULL_BODY
}

/**
 * Preferred feathered mask geometry emitted by [FocusedGenderBlurEngine].
 * Guarantees soft alpha-falloff masks (zero hard rectangular boxes) on live overlay frames.
 */
enum class MaskShapeMode {
    SOFT_FEATHERED_CONTOUR,
    SOFT_FEATHERED_OVAL,
    SOFT_FEATHERED_BODY
}

/**
 * Result of direct torso pixel exposure analysis calibrated against the subject's own face skin.
 */
data class TorsoExposureAssessment(
    val skinExposureRatio: Float,
    val varianceScore: Float,
    val isRevealingByPixels: Boolean
)

/**
 * Final normalized `[0..1]` blur mask emitted by [FocusedGenderBlurEngine].
 * When [isOverrideLingerieBody] is true, [blurMode] is always [BlurMode.BODY],
 * [requiredBlurIntensity] is [FocusedGenderBlurEngine.OVERRIDE_HEAVY_BLUR_INTENSITY] (`1.0f`),
 * and the mask overrides all gender filters (including [PersonFilter.MEN_ONLY]).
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
    val observationCount: Int,
    val blurMode: BlurMode = BlurMode.FACE,
    val isOverrideLingerieBody: Boolean = false,
    val requiredBlurIntensity: Float = DEFAULT_NORMAL_BLUR_INTENSITY,
    val bodyNormBounds: RectF = RectF(fullFaceNormBounds),
    val velocityX: Float = 0f,
    val velocityY: Float = 0f,
    val isStaticFrozen: Boolean = false,
    val isSessionLocked: Boolean = false,
    val lockedSinceMs: Long = 0L,
    val appearanceConfidence: Float = emaFemaleProbability.coerceIn(0f, 1f),
    val isAppearanceUncertain: Boolean = gender == DetectedGender.UNKNOWN,
    val sensitiveReasons: List<String> = emptyList(),
    val decisionReason: String = "",
    val profileMatch: String = "NEUTRAL_PROFILE",
    val maskShapeMode: MaskShapeMode = MaskShapeMode.SOFT_FEATHERED_OVAL,
    val featherFalloffRatio: Float = DEFAULT_FEATHER_FALLOFF_RATIO
) {
    companion object {
        const val DEFAULT_NORMAL_BLUR_INTENSITY = 0.85f
        const val DEFAULT_FEATHER_FALLOFF_RATIO = 0.28f
    }
}

/**
 * Result of updating a single face's EMA + multi-frame stability + anti-flip hysteresis state.
 */
data class FocusedClassificationResult(
    val gender: DetectedGender,
    val emaFemaleProbability: Float,
    val observationCount: Int,
    val isConfirmed: Boolean,
    val flipBlockedByHysteresis: Boolean,
    val isOverrideLingerieBody: Boolean = false,
    val isSessionLocked: Boolean = false
)

/**
 * Standalone, high-precision local AI vision engine for Ghadd Al-Basar (`com.aistudio.ghaddalbasar.khfpzm`).
 *
 * Capabilities:
 * 1. Direct frame visual inspection (ML Kit Face Detection + LiteRT gender classifier + optional
 *    ML Kit Image Labeling + face-calibrated YCbCr torso exposure analysis directly on screen frames).
 * 2. Eye-landmark roll alignment & yaw-aware square crop extraction.
 * 3. Single-pass coordinate normalization for close-up and distant faces (zero double division).
 * 4. Adaptive EMA smoothing + multi-frame confirmation + anti-flip hysteresis with beard/mustache cue
 *    (distinguishing real hair from shadows; zero female bias when clean-shaven).
 * 5. Real-time persistent `TrackID` tracking with spatial re-association, smooth velocity following,
 *    and static-image dead-zone freeze (zero jitter/vibration on still images).
 * 6. 60-minute session lock (`SESSION_LOCK_RETENTION_MS = 3_600_000L`) preserving `TrackID`, gender lock,
 *    and revealing-body escalation across temporary occlusions or head turns.
 * 7. Supreme absolute-priority `OVERRIDE_LINGERIE_BODY` (`BlurMode.BODY`, intensity `1.0f`):
 *    forces heavy, comprehensive full-body blur for revealing/lingerie/underwear/nude attire
 *    EVEN when the user selected [PersonFilter.MEN_ONLY].
 */
class FocusedGenderBlurEngine(
    context: Context? = null,
    private val genderClassifier: GenderClassifier? = context?.applicationContext?.let {
        LiteRtGenderClassifier(it)
    },
    private val ownsClassifier: Boolean = context != null,
    private val subjectSpeciesFilter: SubjectSpeciesFilter? = null,
    private val ownsSpeciesFilter: Boolean = false,
    private val sensitiveContentDetector: SensitiveContentDetector? = SensitiveContentDetector(
        context = context,
        speciesFilter = subjectSpeciesFilter,
        ownsSpeciesFilter = false,
        nsfwClassifier = context?.let { LiteRtOptionalNsfwClassifier(it) },
        ownsNsfwClassifier = context != null
    ),
    private val ownsSensitiveDetector: Boolean = true,
    private val accurateMode: Boolean = true,
    private val baseEmaAlpha: Float = 0.28f,
    private val requiredConfirmFrames: Int = 2,
    private val flipConfirmFrames: Int = 4,
    private val trackExpiryMs: Long = SESSION_LOCK_RETENTION_MS
) : AutoCloseable {

    private data class FocusedTrackState(
        val emaFemaleProb: Float,
        val confirmedGender: DetectedGender,
        val observationCount: Int,
        val pendingOppositeGender: DetectedGender,
        val pendingOppositeCount: Int,
        val lastBeardScore: Float,
        val lockedSinceMs: Long,
        val lastSeenMs: Long,
        val isSessionLocked: Boolean,
        val isOverrideLingerieBody: Boolean,
        val effectiveMode: BlurMode,
        val lastStableBounds: RectF,
        val lastBodyBounds: RectF,
        val velocityX: Float,
        val velocityY: Float,
        val isStaticFrozen: Boolean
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
     * Full direct-frame standalone pipeline:
     * ML Kit face detection -> single-pass normalization -> roll/yaw alignment ->
     * LiteRT gender + beard cue -> direct torso revealing/lingerie check (pixels + ML Kit labels) ->
     * TrackID re-association + static dead-zone freeze + 60-minute session lock ->
     * EMA + anti-flip hysteresis -> supreme `OVERRIDE_LINGERIE_BODY` (`BlurMode.BODY`, intensity `1.0f`)
     * or filter-matched mask output (`WOMEN_ONLY`, `MEN_ONLY`, `WOMEN_AND_MEN`).
     */
    suspend fun detectAndFilter(
        bitmap: Bitmap,
        personFilter: PersonFilter,
        blurTarget: FocusedBlurTarget = FocusedBlurTarget.FULL_FACE,
        nowMs: Long = SystemClock.elapsedRealtime(),
        isStaticFrame: Boolean = false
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
        val speciesFilter = subjectSpeciesFilter
        val claimedIds = HashSet<Int>(faces.size)
        val output = ArrayList<FocusedBlurMask>(faces.size)

        for ((index, face) in faces.withIndex()) {
            val rawTid = face.trackingId ?: (index + FALLBACK_TRACK_ID_BASE)
            val boundsPx = RectF(face.boundingBox)
            // Single-pass pixel -> normalized conversion (NO double division).
            val rawFullFaceNorm = normalizeBoundsOnce(boundsPx, sourceW, sourceH)
            if (rawFullFaceNorm.width() < MIN_NORM_FACE_DIM || rawFullFaceNorm.height() < MIN_NORM_FACE_DIM) {
                continue
            }

            val trackingId = resolvePersistentTrackId(
                incomingId = rawTid,
                normBounds = rawFullFaceNorm,
                claimedIds = claimedIds,
                nowMs = nowMs
            )
            claimedIds.add(trackingId)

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
            var modelFemaleProb: Float? = null
            var hasModelScore = false
            var beardScore = 0f
            var skewedLighting = false
            var shadowLikely = false
            var sharpnessScore = 12f
            if (alignedCrop != null) {
                try {
                    val detail = analyzeBeardCue(alignedCrop)
                    beardScore = detail.first
                    skewedLighting = detail.second
                    if (classifier != null) {
                        val pred = classifier.classifyFace(alignedCrop, highScrutiny = true)
                        if (pred.hasModelScore) {
                            modelFemaleProb = pred.femaleConfidence.coerceIn(0f, 1f)
                            hasModelScore = true
                        }
                        beardScore = max(beardScore, pred.lowerFaceMaleCueScore)
                        skewedLighting = skewedLighting || pred.lightingSkewed
                        shadowLikely = pred.lightingSkewed
                        sharpnessScore = if (!pred.detailQualityOk) 2.5f else 12f
                    }
                } finally {
                    if (!alignedCrop.isRecycled) alignedCrop.recycle()
                }
            }

            // Probabilistic facial appearance analysis: soft structure ratios + shadow-suppressed hair + uncertainty gating.
            val normContour = extractNormalizedContour(face, sourceW, sourceH)
            val leftEyeNorm = leftEyePx?.let { PointF((it.x / sourceW).coerceIn(0f, 1f), (it.y / sourceH).coerceIn(0f, 1f)) }
            val rightEyeNorm = rightEyePx?.let { PointF((it.x / sourceW).coerceIn(0f, 1f), (it.y / sourceH).coerceIn(0f, 1f)) }
            val leftBrowTopNorm = extractNormalizedContourPoints(face, FaceContour.LEFT_EYEBROW_TOP, sourceW, sourceH)
            val rightBrowTopNorm = extractNormalizedContourPoints(face, FaceContour.RIGHT_EYEBROW_TOP, sourceW, sourceH)
            val leftBrowBotNorm = extractNormalizedContourPoints(face, FaceContour.LEFT_EYEBROW_BOTTOM, sourceW, sourceH)
            val rightBrowBotNorm = extractNormalizedContourPoints(face, FaceContour.RIGHT_EYEBROW_BOTTOM, sourceW, sourceH)
            val noseBottomNorm = extractNormalizedContourPoints(face, FaceContour.NOSE_BOTTOM, sourceW, sourceH)
            val leftBrowNorm = leftBrowTopNorm.takeIf { it.isNotEmpty() }?.let { pts ->
                PointF(
                    pts.map { it.x }.average().toFloat(),
                    pts.map { it.y }.average().toFloat()
                )
            }
            val rightBrowNorm = rightBrowTopNorm.takeIf { it.isNotEmpty() }?.let { pts ->
                PointF(
                    pts.map { it.x }.average().toFloat(),
                    pts.map { it.y }.average().toFloat()
                )
            }
            val structureCues = FacialAppearanceAnalyzer.extractStructureCues(
                faceBounds = rawFullFaceNorm,
                faceContour = normContour,
                leftEye = leftEyeNorm,
                rightEye = rightEyeNorm,
                leftEyebrowCenter = leftBrowNorm,
                rightEyebrowCenter = rightBrowNorm,
                leftEyebrowTopContour = leftBrowTopNorm,
                rightEyebrowTopContour = rightBrowTopNorm,
                leftEyebrowBottomContour = leftBrowBotNorm,
                rightEyebrowBottomContour = rightBrowBotNorm,
                noseBottomContour = noseBottomNorm
            )
            val appearanceReport = FacialAppearanceAnalyzer.analyze(
                modelFemaleProbability = modelFemaleProb,
                hasModelScore = hasModelScore,
                structureCues = structureCues,
                facialHairScore = beardScore,
                sharpnessScore = sharpnessScore,
                lightingSkewed = skewedLighting,
                shadowLikely = shadowLikely,
                faceNormWidth = rawFullFaceNorm.width(),
                yawDeg = yawDeg
            )
            val rawFemaleProb = appearanceReport.femaleProbability
            val verifiedBeardScore = appearanceReport.facialHairScore

            // Multi-cue sensitive-content check (NEVER relies on skin color alone!).
            val bodyNormBounds = estimateBodyNormBoundsFromFace(rawFullFaceNorm)
            val bodyPx = RectF(
                (bodyNormBounds.left * sourceW).coerceIn(0f, sourceW.toFloat()),
                (bodyNormBounds.top * sourceH).coerceIn(0f, sourceH.toFloat()),
                (bodyNormBounds.right * sourceW).coerceIn(0f, sourceW.toFloat()),
                (bodyNormBounds.bottom * sourceH).coerceIn(0f, sourceH.toFloat())
            )
            var isRevealingByLabels = false
            if (speciesFilter != null) {
                val bodyCrop = extractCropSafe(bitmap, bodyPx)
                if (bodyCrop != null) {
                    try {
                        val bodyAnalysis = speciesFilter.analyzeBodySubjectCrop(bodyCrop)
                        if (bodyAnalysis.isNonHuman) {
                            continue
                        }
                        isRevealingByLabels = bodyAnalysis.isRevealingClothing
                    } finally {
                        if (!bodyCrop.isRecycled) bodyCrop.recycle()
                    }
                }
            }
            val sensitiveAssessment = sensitiveContentDetector?.evaluateBodyCrop(
                frameBitmap = bitmap,
                faceNormBounds = rawFullFaceNorm,
                bodyNormBounds = bodyNormBounds,
                explicitFlagFromPrimary = isRevealingByLabels
            )
            val isRevealingDetected = sensitiveAssessment?.isSensitive ?: isRevealingByLabels

            val prevState = trackStates[trackingId]
            val overrideActive = isRevealingDetected || (prevState?.isOverrideLingerieBody == true)
            val motion = computeTrackedBounds(
                prev = prevState,
                incomingFaceNorm = rawFullFaceNorm,
                incomingBodyNorm = bodyNormBounds,
                isStaticFrame = isStaticFrame,
                nowMs = nowMs
            )

            val classified = updateTrackGender(
                trackingId = trackingId,
                rawFemaleProb = rawFemaleProb,
                beardMustacheScore = verifiedBeardScore,
                faceNormWidth = motion.faceBounds.width(),
                yawDeg = yawDeg,
                lightingSkewed = skewedLighting,
                nowMs = nowMs,
                isRevealingOverride = overrideActive,
                trackedFaceNormBounds = motion.faceBounds,
                trackedBodyNormBounds = motion.bodyBounds,
                velocityX = motion.vx,
                velocityY = motion.vy,
                isStaticFrozen = motion.isStaticFrozen,
                requestedMode = toBlurMode(blurTarget),
                alreadyEnsembleAdjusted = true
            )

            val orient = appearanceReport.orientationCheck
            val blockedByInversion = personFilter == PersonFilter.WOMEN_ONLY &&
                orient?.inversionSuspected == true
            val blockedByMaleProfile = personFilter == PersonFilter.WOMEN_ONLY &&
                appearanceReport.maleProfileMatched
            val shouldEmit = if (classified.isOverrideLingerieBody) {
                // Absolute highest priority: OVERRIDE_LINGERIE_BODY bypasses MEN_ONLY, MALE_PROFILE, and all filters.
                true
            } else {
                !blockedByInversion &&
                    !blockedByMaleProfile &&
                    classified.isConfirmed &&
                    matchesSelectedFilter(classified.gender, personFilter, verifiedBeardScore)
            }
            val decisionReason = when {
                classified.isOverrideLingerieBody -> "OVERRIDE_LINGERIE_BODY"
                blockedByInversion -> "EXCLUDED_MODEL_ORIENTATION_CONFLICT:${orient?.warningReason}"
                blockedByMaleProfile -> "EXCLUDED_MALE_PROFILE_IN_WOMEN_ONLY"
                else -> resolveDecisionReason(
                    isOverride = false,
                    isConfirmed = classified.isConfirmed,
                    gender = classified.gender,
                    personFilter = personFilter,
                    beardScore = verifiedBeardScore,
                    appearanceReason = appearanceReport.decisionReason
                )
            }
            val rawM = (1f - rawFemaleProb).coerceIn(0f, 1f)
            val emaM = (1f - classified.emaFemaleProbability).coerceIn(0f, 1f)
            UnifiedAuditEngine.logAudit(
                "FocusedGenderBlurEngine",
                "DECISION trackId=$trackingId filter=$personFilter emit=$shouldEmit gender=${classified.gender} profile=${appearanceReport.profileMatch} rawF=${"%.2f".format(rawFemaleProb)} rawM=${"%.2f".format(rawM)} emaF=${"%.2f".format(classified.emaFemaleProbability)} emaM=${"%.2f".format(emaM)} beard=${"%.2f".format(verifiedBeardScore)} orientInversion=${orient?.inversionSuspected ?: false} override=${classified.isOverrideLingerieBody} reason=$decisionReason"
            )
            if (!shouldEmit) continue

            val effectiveMode = if (classified.isOverrideLingerieBody) {
                BlurMode.BODY
            } else {
                toBlurMode(blurTarget)
            }
            val sensitiveReasons = sensitiveAssessment?.triggeredReasons.orEmpty()
            if (classified.isOverrideLingerieBody) {
                UnifiedAuditEngine.logAudit(
                    "FocusedGenderBlurEngine",
                    "OVERRIDE_LINGERIE_BODY trackId=$trackingId filter=$personFilter mode=BODY intensity=${OVERRIDE_HEAVY_BLUR_INTENSITY} label=${classified.gender} reasons=$sensitiveReasons"
                )
            }

            val targetNormBounds = when (effectiveMode) {
                BlurMode.BODY -> motion.bodyBounds
                BlurMode.EYES -> extractFacialFeaturesMask(motion.faceBounds, normContour, leftEyeNorm, rightEyeNorm)
                BlurMode.FACE -> motion.faceBounds
            }
            val emittedContour = if (effectiveMode == BlurMode.BODY) emptyList() else normContour
            val maskShape = resolveMaskShapeMode(effectiveMode, emittedContour)
            val updatedState = trackStates[trackingId]

            output.add(
                FocusedBlurMask(
                    trackingId = trackingId,
                    gender = classified.gender,
                    emaFemaleProbability = classified.emaFemaleProbability,
                    rawFemaleProbability = rawFemaleProb,
                    beardMustacheScore = beardScore,
                    headEulerAngleZ = rollDeg,
                    headEulerAngleY = yawDeg,
                    fullFaceNormBounds = motion.faceBounds,
                    targetNormBounds = targetNormBounds,
                    targetNormContour = emittedContour,
                    observationCount = classified.observationCount,
                    blurMode = effectiveMode,
                    isOverrideLingerieBody = classified.isOverrideLingerieBody,
                    requiredBlurIntensity = if (classified.isOverrideLingerieBody) {
                        OVERRIDE_HEAVY_BLUR_INTENSITY
                    } else {
                        FocusedBlurMask.DEFAULT_NORMAL_BLUR_INTENSITY
                    },
                    bodyNormBounds = motion.bodyBounds,
                    velocityX = motion.vx,
                    velocityY = motion.vy,
                    isStaticFrozen = motion.isStaticFrozen,
                    isSessionLocked = updatedState?.isSessionLocked == true,
                    lockedSinceMs = updatedState?.lockedSinceMs ?: nowMs,
                    appearanceConfidence = appearanceReport.confidence,
                    isAppearanceUncertain = appearanceReport.isUncertain,
                    sensitiveReasons = sensitiveReasons,
                    decisionReason = decisionReason,
                    profileMatch = appearanceReport.profileMatch,
                    maskShapeMode = maskShape,
                    featherFalloffRatio = FocusedBlurMask.DEFAULT_FEATHER_FALLOFF_RATIO
                )
            )
        }
        return output
    }

    /**
     * One-line synchronous hook for [PersonDetectorEngine] and [ScreenShieldService].
     * Optionally inspects [frameBitmap] directly for pixel-level revealing/lingerie torso exposure,
     * preserves persistent `TrackID`s, freezes masks on static frames (zero jitter), enforces
     * 60-minute session locks, and elevates `OVERRIDE_LINGERIE_BODY` (`BlurMode.BODY`, intensity `1.0f`)
     * with absolute highest priority even under [PersonFilter.MEN_ONLY].
     */
    fun refineAndFilterMasks(
        regions: List<DetectedFaceRegion>,
        personFilter: PersonFilter,
        blurTarget: BlurTarget = BlurTarget.FULL_FACE,
        nowMs: Long = SystemClock.elapsedRealtime(),
        frameBitmap: Bitmap? = null,
        sourceWidthPx: Int = frameBitmap?.width ?: 0,
        sourceHeightPx: Int = frameBitmap?.height ?: 0,
        isStaticFrame: Boolean = false
    ): List<FocusedBlurMask> {
        if (regions.isEmpty()) return emptyList()
        evictExpiredTracks(nowMs)

        val defaultMode = when (blurTarget) {
            BlurTarget.EYES_ONLY -> BlurMode.EYES
            BlurTarget.FULL_FACE -> BlurMode.FACE
            BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> BlurMode.BODY
        }
        val claimedIds = HashSet<Int>(regions.size)
        val output = ArrayList<FocusedBlurMask>(regions.size)

        for ((index, region) in regions.withIndex()) {
            val rawTid = region.trackingId ?: (index + FALLBACK_TRACK_ID_BASE)
            val alreadyNormalized = region.bounds.right <= 1.5f && region.bounds.bottom <= 1.5f
            val fullNorm = normalizeRegionIfNeeded(
                rect = region.bounds,
                isAlreadyNormalized = alreadyNormalized,
                sourceWidthPx = if (sourceWidthPx > 0) sourceWidthPx else 1,
                sourceHeightPx = if (sourceHeightPx > 0) sourceHeightPx else 1
            )
            if (fullNorm.width() <= 0f || fullNorm.height() <= 0f) continue
            if (!region.isRevealingBodyOverride && !region.isFullBodyFallback &&
                (fullNorm.width() < MIN_NORM_FACE_DIM || fullNorm.height() < MIN_NORM_FACE_DIM)
            ) {
                continue
            }

            val tid = resolvePersistentTrackId(
                incomingId = rawTid,
                normBounds = fullNorm,
                claimedIds = claimedIds,
                nowMs = nowMs
            )
            claimedIds.add(tid)

            val prevState = trackStates[tid]
            val estimatedBodyNorm = if (region.isFullBodyFallback) {
                RectF(fullNorm)
            } else {
                estimateBodyNormBoundsFromFace(fullNorm)
            }

            // Multi-cue policy: NEVER trigger OVERRIDE_LINGERIE_BODY from skin color alone!
            // Honors explicit multi-cue primary override flag OR already-latched 60-minute session override.
            val overrideActive = region.isRevealingBodyOverride ||
                (prevState?.isOverrideLingerieBody == true)

            val motion = computeTrackedBounds(
                prev = prevState,
                incomingFaceNorm = fullNorm,
                incomingBodyNorm = estimatedBodyNorm,
                isStaticFrame = isStaticFrame,
                nowMs = nowMs
            )

            val rollDeg = resolveEyeRollAngleDeg(region.leftEyeCenter, region.rightEyeCenter, region.headEulerAngleZ)
            val normContourForCues = if (region.faceContour.isNotEmpty() && !alreadyNormalized && sourceWidthPx > 0 && sourceHeightPx > 0) {
                region.faceContour.map { pt ->
                    PointF((pt.x / sourceWidthPx.toFloat()).coerceIn(0f, 1f), (pt.y / sourceHeightPx.toFloat()).coerceIn(0f, 1f))
                }
            } else {
                region.faceContour
            }
            val cueSourceLeftEye = region.leftEyeCenter?.let { pt ->
                if (!alreadyNormalized && sourceWidthPx > 0 && sourceHeightPx > 0) {
                    PointF((pt.x / sourceWidthPx.toFloat()).coerceIn(0f, 1f), (pt.y / sourceHeightPx.toFloat()).coerceIn(0f, 1f))
                } else pt
            }
            val cueSourceRightEye = region.rightEyeCenter?.let { pt ->
                if (!alreadyNormalized && sourceWidthPx > 0 && sourceHeightPx > 0) {
                    PointF((pt.x / sourceWidthPx.toFloat()).coerceIn(0f, 1f), (pt.y / sourceHeightPx.toFloat()).coerceIn(0f, 1f))
                } else pt
            }
            val regionCues = FacialAppearanceAnalyzer.extractStructureCues(
                faceBounds = motion.faceBounds,
                faceContour = normContourForCues,
                leftEye = cueSourceLeftEye,
                rightEye = cueSourceRightEye
            )
            val ensemble = FacialAppearanceAnalyzer.evaluateEnsembleCues(
                cues = regionCues,
                facialHairScore = region.beardMustacheScore.coerceIn(0f, 1f),
                yawDeg = region.headEulerAngleY,
                childScore = region.childScore
            )
            val safeRawFemale = if (region.femaleConfidence.isFinite()) region.femaleConfidence.coerceIn(0f, 1f) else 0.5f
            val safeRawMale = (1f - safeRawFemale).coerceIn(0f, 1f)
            val orientationCheck = FacialAppearanceAnalyzer.checkModelOutputOrientation(
                maleProb = safeRawMale,
                femaleProb = safeRawFemale,
                verifiedFacialHairScore = ensemble.verifiedFacialHairScore,
                femaleCueCount = ensemble.femaleCueCount,
                maleCueCount = ensemble.maleCueCount
            )
            val adjustedProb = (safeRawFemale + ensemble.netProbabilityDelta).coerceIn(0f, 1f)
            val classified = updateTrackGender(
                trackingId = tid,
                rawFemaleProb = adjustedProb,
                beardMustacheScore = ensemble.verifiedFacialHairScore,
                faceNormWidth = motion.faceBounds.width(),
                yawDeg = region.headEulerAngleY,
                lightingSkewed = false,
                nowMs = nowMs,
                isRevealingOverride = overrideActive,
                trackedFaceNormBounds = motion.faceBounds,
                trackedBodyNormBounds = motion.bodyBounds,
                velocityX = motion.vx,
                velocityY = motion.vy,
                isStaticFrozen = motion.isStaticFrozen,
                requestedMode = defaultMode,
                childScore = region.childScore,
                alreadyEnsembleAdjusted = true
            )

            val blockedByInversion = personFilter == PersonFilter.WOMEN_ONLY && orientationCheck.inversionSuspected
            val blockedByMaleProfile = personFilter == PersonFilter.WOMEN_ONLY && ensemble.maleProfileMatched
            val shouldEmit = if (classified.isOverrideLingerieBody) {
                // Supreme priority: always emit OVERRIDE_LINGERIE_BODY even under MEN_ONLY and MALE_PROFILE!
                true
            } else {
                !blockedByInversion &&
                    !blockedByMaleProfile &&
                    classified.isConfirmed &&
                    matchesSelectedFilter(classified.gender, personFilter, ensemble.verifiedFacialHairScore)
            }
            val decisionReason = when {
                classified.isOverrideLingerieBody -> "OVERRIDE_LINGERIE_BODY"
                blockedByInversion -> "EXCLUDED_MODEL_ORIENTATION_CONFLICT:${orientationCheck.warningReason}"
                blockedByMaleProfile -> "EXCLUDED_MALE_PROFILE_IN_WOMEN_ONLY"
                else -> resolveDecisionReason(
                    isOverride = false,
                    isConfirmed = classified.isConfirmed,
                    gender = classified.gender,
                    personFilter = personFilter,
                    beardScore = ensemble.verifiedFacialHairScore,
                    appearanceReason = if (ensemble.isJuvenileCautious) "juvenile_caution" else "ema_track_filter"
                )
            }
            val emaM = (1f - classified.emaFemaleProbability).coerceIn(0f, 1f)
            UnifiedAuditEngine.logAudit(
                "FocusedGenderBlurEngine",
                "DECISION trackId=$tid filter=$personFilter emit=$shouldEmit gender=${classified.gender} profile=${ensemble.profileMatch} rawF=${"%.2f".format(safeRawFemale)} rawM=${"%.2f".format(safeRawMale)} emaF=${"%.2f".format(classified.emaFemaleProbability)} emaM=${"%.2f".format(emaM)} beard=${"%.2f".format(ensemble.verifiedFacialHairScore)} orientInversion=${orientationCheck.inversionSuspected} override=${classified.isOverrideLingerieBody} reason=$decisionReason"
            )
            if (!shouldEmit) continue

            val effectiveMode = if (classified.isOverrideLingerieBody) BlurMode.BODY else defaultMode
            if (classified.isOverrideLingerieBody && prevState?.isOverrideLingerieBody != true) {
                UnifiedAuditEngine.logAudit(
                    "FocusedGenderBlurEngine",
                    "OVERRIDE_LINGERIE_BODY trackId=$tid filter=$personFilter mode=BODY intensity=${OVERRIDE_HEAVY_BLUR_INTENSITY} label=${classified.gender} multiCueOverride=$overrideActive"
                )
            }

            val targetNorm = when (effectiveMode) {
                BlurMode.BODY -> motion.bodyBounds
                BlurMode.EYES -> region.facialFeaturesBounds?.let {
                    normalizeRegionIfNeeded(it, alreadyNormalized, max(sourceWidthPx, 1), max(sourceHeightPx, 1))
                } ?: extractFacialFeaturesMask(motion.faceBounds, region.faceContour, region.leftEyeCenter, region.rightEyeCenter)
                BlurMode.FACE -> motion.faceBounds
            }
            val emittedContour = when (effectiveMode) {
                BlurMode.BODY -> emptyList()
                BlurMode.EYES -> region.facialFeaturesContour.ifEmpty { region.faceContour }
                BlurMode.FACE -> region.faceContour
            }
            val maskShape = resolveMaskShapeMode(effectiveMode, emittedContour)
            val updatedState = trackStates[tid]

            output.add(
                FocusedBlurMask(
                    trackingId = tid,
                    gender = classified.gender,
                    emaFemaleProbability = classified.emaFemaleProbability,
                    rawFemaleProbability = safeRawFemale,
                    beardMustacheScore = region.beardMustacheScore.coerceIn(0f, 1f),
                    headEulerAngleZ = rollDeg,
                    headEulerAngleY = region.headEulerAngleY,
                    fullFaceNormBounds = motion.faceBounds,
                    targetNormBounds = targetNorm,
                    targetNormContour = emittedContour,
                    observationCount = classified.observationCount,
                    blurMode = effectiveMode,
                    isOverrideLingerieBody = classified.isOverrideLingerieBody,
                    requiredBlurIntensity = if (classified.isOverrideLingerieBody) {
                        OVERRIDE_HEAVY_BLUR_INTENSITY
                    } else {
                        FocusedBlurMask.DEFAULT_NORMAL_BLUR_INTENSITY
                    },
                    bodyNormBounds = motion.bodyBounds,
                    velocityX = motion.vx,
                    velocityY = motion.vy,
                    isStaticFrozen = motion.isStaticFrozen,
                    isSessionLocked = updatedState?.isSessionLocked == true,
                    lockedSinceMs = updatedState?.lockedSinceMs ?: nowMs,
                    appearanceConfidence = max(classified.emaFemaleProbability, 1f - classified.emaFemaleProbability),
                    isAppearanceUncertain = classified.gender == DetectedGender.UNKNOWN,
                    sensitiveReasons = if (classified.isOverrideLingerieBody) listOf("multi_cue_sensitive_override") else emptyList(),
                    decisionReason = decisionReason,
                    profileMatch = ensemble.profileMatch,
                    maskShapeMode = maskShape,
                    featherFalloffRatio = FocusedBlurMask.DEFAULT_FEATHER_FALLOFF_RATIO
                )
            )
        }
        return output
    }

    /**
     * Per-track EMA moving average + multi-frame stability + beard/mustache support +
     * anti-flip hysteresis + 60-minute session lock + supreme `OVERRIDE_LINGERIE_BODY` latch.
     */
    fun updateTrackGender(
        trackingId: Int,
        rawFemaleProb: Float,
        beardMustacheScore: Float,
        faceNormWidth: Float = 0.14f,
        yawDeg: Float = 0f,
        lightingSkewed: Boolean = false,
        nowMs: Long = SystemClock.elapsedRealtime(),
        isRevealingOverride: Boolean = false,
        trackedFaceNormBounds: RectF? = null,
        trackedBodyNormBounds: RectF? = null,
        velocityX: Float = 0f,
        velocityY: Float = 0f,
        isStaticFrozen: Boolean = false,
        requestedMode: BlurMode = BlurMode.FACE,
        childScore: Float = 0f,
        alreadyEnsembleAdjusted: Boolean = false
    ): FocusedClassificationResult {
        val clampedRaw = rawFemaleProb.coerceIn(0f, 1f)
        // Exclude side-lighting shadows from facial hair cue completely.
        val clampedBeard = if (lightingSkewed) 0f else beardMustacheScore.coerceIn(0f, 1f)
        val isJuvenileCautious = childScore >= FacialAppearanceAnalyzer.JUVENILE_CAUTION_SCORE
        val effectiveAlpha = resolveAdaptiveEmaAlpha(
            baseAlpha = baseEmaAlpha,
            faceNormWidth = faceNormWidth,
            yawDeg = yawDeg,
            lightingSkewed = lightingSkewed,
            isJuvenile = isJuvenileCautious
        )

        val prev = trackStates[trackingId]?.takeIf { (nowMs - it.lastSeenMs) <= trackExpiryMs }
        val blendedBeard = if (prev != null) {
            prev.lastBeardScore * 0.65f + clampedBeard * 0.35f
        } else {
            clampedBeard
        }

        // Real non-shadow facial hair acts only as a bounded supporting male cue; zero beard adds ZERO female bias.
        // Avoid double-subtracting when caller already ran FacialAppearanceAnalyzer.evaluateEnsembleCues.
        val beardAdjustedProb = if (!alreadyEnsembleAdjusted && !isJuvenileCautious && blendedBeard >= BEARD_CUE_MIN_SUPPORT) {
            (clampedRaw - (blendedBeard * 0.16f).coerceAtMost(0.16f)).coerceIn(0f, 1f)
        } else {
            clampedRaw
        }

        val overrideLatched = isRevealingOverride || (prev?.isOverrideLingerieBody == true)
        val safeFaceBounds = trackedFaceNormBounds?.let { RectF(it) }
            ?: prev?.lastStableBounds?.let { RectF(it) }
            ?: RectF(0f, 0f, 0f, 0f)
        val safeBodyBounds = trackedBodyNormBounds?.let { RectF(it) }
            ?: prev?.lastBodyBounds?.let { RectF(it) }
            ?: estimateBodyNormBoundsFromFace(safeFaceBounds)

        if (prev == null) {
            val frameVote = if (isJuvenileCautious && !overrideLatched && abs(beardAdjustedProb - 0.5f) < 0.40f) {
                DetectedGender.UNKNOWN
            } else {
                classifyRawFrameVote(beardAdjustedProb, blendedBeard)
            }
            val strongInstant = !isJuvenileCautious && (
                (frameVote == DetectedGender.FEMALE && beardAdjustedProb >= STRONG_FEMALE_INSTANT_THRESHOLD && blendedBeard < BEARD_BLOCK_FEMALE_THRESHOLD) ||
                    (frameVote == DetectedGender.MALE && (beardAdjustedProb <= STRONG_MALE_INSTANT_THRESHOLD || blendedBeard >= BEARD_BLOCK_FEMALE_THRESHOLD))
                )
            val confirmed = if (strongInstant || (requiredConfirmFrames <= 1 && !isJuvenileCautious)) frameVote else DetectedGender.UNKNOWN
            val lockedNow = overrideLatched || confirmed != DetectedGender.UNKNOWN
            val nextState = FocusedTrackState(
                emaFemaleProb = beardAdjustedProb,
                confirmedGender = confirmed,
                observationCount = 1,
                pendingOppositeGender = DetectedGender.UNKNOWN,
                pendingOppositeCount = 0,
                lastBeardScore = blendedBeard,
                lockedSinceMs = nowMs,
                lastSeenMs = nowMs,
                isSessionLocked = lockedNow,
                isOverrideLingerieBody = overrideLatched,
                effectiveMode = if (overrideLatched) BlurMode.BODY else requestedMode,
                lastStableBounds = safeFaceBounds,
                lastBodyBounds = safeBodyBounds,
                velocityX = velocityX,
                velocityY = velocityY,
                isStaticFrozen = isStaticFrozen
            )
            trackStates[trackingId] = nextState
            return FocusedClassificationResult(
                gender = confirmed,
                emaFemaleProbability = nextState.emaFemaleProb,
                observationCount = 1,
                isConfirmed = confirmed != DetectedGender.UNKNOWN,
                flipBlockedByHysteresis = false,
                isOverrideLingerieBody = overrideLatched,
                isSessionLocked = lockedNow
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

        val lockedNow = prev.isSessionLocked || overrideLatched || nextConfirmed != DetectedGender.UNKNOWN
        val effectiveMode = if (overrideLatched) BlurMode.BODY else prev.effectiveMode
        val updated = FocusedTrackState(
            emaFemaleProb = newEma,
            confirmedGender = nextConfirmed,
            observationCount = newObs,
            pendingOppositeGender = nextOppGender,
            pendingOppositeCount = nextOppCount,
            lastBeardScore = blendedBeard,
            lockedSinceMs = if (prev.isSessionLocked) prev.lockedSinceMs else nowMs,
            lastSeenMs = nowMs,
            isSessionLocked = lockedNow,
            isOverrideLingerieBody = overrideLatched,
            effectiveMode = effectiveMode,
            lastStableBounds = safeFaceBounds,
            lastBodyBounds = safeBodyBounds,
            velocityX = velocityX,
            velocityY = velocityY,
            isStaticFrozen = isStaticFrozen
        )
        trackStates[trackingId] = updated
        return FocusedClassificationResult(
            gender = nextConfirmed,
            emaFemaleProbability = newEma,
            observationCount = newObs,
            isConfirmed = nextConfirmed != DetectedGender.UNKNOWN,
            flipBlockedByHysteresis = flipBlocked,
            isOverrideLingerieBody = overrideLatched,
            isSessionLocked = lockedNow
        )
    }

    /**
     * Checks whether [trackId] is currently locked under `OVERRIDE_LINGERIE_BODY` (`BlurMode.BODY`).
     */
    fun isTrackOverrideLocked(trackId: Int, nowMs: Long = SystemClock.elapsedRealtime()): Boolean {
        val state = trackStates[trackId] ?: return false
        if ((nowMs - state.lastSeenMs) > trackExpiryMs) {
            trackStates.remove(trackId, state)
            return false
        }
        return state.isOverrideLingerieBody
    }

    /**
     * Returns remaining session lock retention in milliseconds (`0L` if unlocked or expired).
     */
    fun getLockRemainingMs(trackId: Int, nowMs: Long = SystemClock.elapsedRealtime()): Long {
        val state = trackStates[trackId] ?: return 0L
        val elapsed = (nowMs - state.lastSeenMs).coerceAtLeast(0L)
        return (trackExpiryMs - elapsed).coerceAtLeast(0L)
    }

    /**
     * Returns all currently active locked `TrackID`s inside the 60-minute retention window.
     */
    fun getActiveLockedTrackIds(nowMs: Long = SystemClock.elapsedRealtime()): Set<Int> {
        evictExpiredTracks(nowMs)
        return trackStates.entries
            .filter { it.value.isSessionLocked }
            .map { it.key }
            .toSet()
    }

    /**
     * Bounded velocity prediction strictly for temporary missing frames (VSYNC interpolation).
     * - Returns exact frozen bounds (zero drift/shift) when the face/image is stationary (`isStaticFrozen`)
     *   or has zero velocity.
     * - Caps extrapolation duration to [maxPredictMs] and total shift to [MAX_TEMP_MISS_SHIFT_NORM].
     */
    fun predictBoundsForTemporaryMiss(
        trackId: Int,
        nowMs: Long,
        maxPredictMs: Long = MAX_TEMP_MISS_PREDICT_MS
    ): RectF? {
        val state = trackStates[trackId] ?: return null
        if ((nowMs - state.lastSeenMs) > trackExpiryMs) return null
        val base = state.lastStableBounds
        if (base.width() <= 0f || base.height() <= 0f) return null
        if (state.isStaticFrozen || (abs(state.velocityX) < 1e-4f && abs(state.velocityY) < 1e-4f)) {
            return RectF(base)
        }
        val dtMs = (nowMs - state.lastSeenMs).coerceIn(0L, maxPredictMs.coerceAtLeast(0L))
        val dtSec = dtMs / 1000f
        val dx = (state.velocityX * dtSec).coerceIn(-MAX_TEMP_MISS_SHIFT_NORM, MAX_TEMP_MISS_SHIFT_NORM)
        val dy = (state.velocityY * dtSec).coerceIn(-MAX_TEMP_MISS_SHIFT_NORM, MAX_TEMP_MISS_SHIFT_NORM)
        val l = (base.left + dx).coerceIn(0f, 1f)
        val t = (base.top + dy).coerceIn(0f, 1f)
        val r = (base.right + dx).coerceIn(l, 1f)
        val b = (base.bottom + dy).coerceIn(t, 1f)
        return RectF(l, t, r, b)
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
        if (ownsSpeciesFilter) {
            runCatching { subjectSpeciesFilter?.close() }
        }
        if (ownsSensitiveDetector) {
            runCatching { sensitiveContentDetector?.close() }
        }
    }

    private data class TrackedMotionStep(
        val faceBounds: RectF,
        val bodyBounds: RectF,
        val vx: Float,
        val vy: Float,
        val isStaticFrozen: Boolean
    )

    private fun resolvePersistentTrackId(
        incomingId: Int,
        normBounds: RectF,
        claimedIds: Set<Int>,
        nowMs: Long
    ): Int {
        val direct = trackStates[incomingId]
        if (direct != null && (nowMs - direct.lastSeenMs) <= trackExpiryMs && incomingId !in claimedIds) {
            return incomingId
        }
        // Spatial re-association preserves TrackID & 60-minute lock across occlusion/re-detection.
        var bestId = incomingId
        var bestScore = 0f
        for ((tid, state) in trackStates.entries) {
            if (tid in claimedIds) continue
            if ((nowMs - state.lastSeenMs) > trackExpiryMs) continue
            val ref = state.lastStableBounds
            if (ref.width() <= 0f || ref.height() <= 0f) continue
            val iou = computeIoU(ref, normBounds)
            val dist = hypot(
                (ref.centerX() - normBounds.centerX()).toDouble(),
                (ref.centerY() - normBounds.centerY()).toDouble()
            ).toFloat()
            val scaleRatio = max(
                normBounds.width() / ref.width().coerceAtLeast(1e-3f),
                ref.width() / normBounds.width().coerceAtLeast(1e-3f)
            )
            val minIou = if (state.isOverrideLingerieBody) REASSOC_OVERRIDE_MIN_IOU else REASSOC_MIN_IOU
            val maxDist = if (state.isOverrideLingerieBody) REASSOC_OVERRIDE_MAX_CENTER_DIST else REASSOC_MAX_CENTER_DIST
            val maxScale = if (state.isOverrideLingerieBody) 2.1f else 1.8f
            if ((iou >= minIou || (dist <= maxDist && scaleRatio <= maxScale))) {
                val score = iou * 2.0f + (1f - dist).coerceIn(0f, 1f) + if (state.isOverrideLingerieBody) 0.5f else 0f
                if (score > bestScore) {
                    bestScore = score
                    bestId = tid
                }
            }
        }
        return bestId
    }

    private fun computeTrackedBounds(
        prev: FocusedTrackState?,
        incomingFaceNorm: RectF,
        incomingBodyNorm: RectF,
        isStaticFrame: Boolean,
        nowMs: Long
    ): TrackedMotionStep {
        if (prev == null || prev.lastStableBounds.width() <= 0f || prev.lastStableBounds.height() <= 0f) {
            return TrackedMotionStep(
                faceBounds = RectF(incomingFaceNorm),
                bodyBounds = RectF(incomingBodyNorm),
                vx = 0f,
                vy = 0f,
                isStaticFrozen = isStaticFrame
            )
        }
        val prevFace = prev.lastStableBounds
        val dx = incomingFaceNorm.centerX() - prevFace.centerX()
        val dy = incomingFaceNorm.centerY() - prevFace.centerY()
        val dw = abs(incomingFaceNorm.width() - prevFace.width())
        val dh = abs(incomingFaceNorm.height() - prevFace.height())
        val staticLockHit = isStaticFrame || (
            abs(dx) < STATIC_CENTER_DEADZONE &&
                abs(dy) < STATIC_CENTER_DEADZONE &&
                dw < STATIC_SIZE_DEADZONE &&
                dh < STATIC_SIZE_DEADZONE
            )

        if (staticLockHit) {
            // Static image: freeze exact previous mask with zero velocity -> zero jitter/vibration.
            return TrackedMotionStep(
                faceBounds = RectF(prevFace),
                bodyBounds = if (prev.lastBodyBounds.width() > 0f) RectF(prev.lastBodyBounds) else RectF(incomingBodyNorm),
                vx = 0f,
                vy = 0f,
                isStaticFrozen = true
            )
        }

        val dtSec = max(0.016f, ((nowMs - prev.lastSeenMs).coerceIn(16L, 500L)) / 1000f)
        val rawVx = (dx / dtSec).coerceIn(-3.0f, 3.0f)
        val rawVy = (dy / dtSec).coerceIn(-3.0f, 3.0f)
        val smoothVx = prev.velocityX * 0.45f + rawVx * 0.55f
        val smoothVy = prev.velocityY * 0.45f + rawVy * 0.55f
        // Fast responsive attachment so blur sticks to the moving person frame-by-frame.
        val followAlpha = 0.90f
        val blendedFace = RectF(
            (prevFace.left + (incomingFaceNorm.left - prevFace.left) * followAlpha).coerceIn(0f, 1f),
            (prevFace.top + (incomingFaceNorm.top - prevFace.top) * followAlpha).coerceIn(0f, 1f),
            (prevFace.right + (incomingFaceNorm.right - prevFace.right) * followAlpha).coerceIn(0f, 1f),
            (prevFace.bottom + (incomingFaceNorm.bottom - prevFace.bottom) * followAlpha).coerceIn(0f, 1f)
        )
        val prevBody = prev.lastBodyBounds
        val blendedBody = if (prevBody.width() > 0f && prevBody.height() > 0f) {
            RectF(
                (prevBody.left + (incomingBodyNorm.left - prevBody.left) * followAlpha).coerceIn(0f, 1f),
                (prevBody.top + (incomingBodyNorm.top - prevBody.top) * followAlpha).coerceIn(0f, 1f),
                (prevBody.right + (incomingBodyNorm.right - prevBody.right) * followAlpha).coerceIn(0f, 1f),
                (prevBody.bottom + (incomingBodyNorm.bottom - prevBody.bottom) * followAlpha).coerceIn(0f, 1f)
            )
        } else {
            RectF(incomingBodyNorm)
        }
        return TrackedMotionStep(
            faceBounds = blendedFace,
            bodyBounds = blendedBody,
            vx = smoothVx,
            vy = smoothVy,
            isStaticFrozen = false
        )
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

    private fun extractNormalizedContour(face: Face, sourceW: Int, sourceH: Int): List<PointF> =
        extractNormalizedContourPoints(face, FaceContour.FACE, sourceW, sourceH)

    private fun extractNormalizedContourPoints(
        face: Face,
        contourType: Int,
        sourceW: Int,
        sourceH: Int
    ): List<PointF> {
        val pts = face.getContour(contourType)?.points ?: return emptyList()
        if (pts.isEmpty() || sourceW <= 0 || sourceH <= 0) return emptyList()
        val invW = 1f / sourceW.toFloat()
        val invH = 1f / sourceH.toFloat()
        return pts.map { pt ->
            PointF((pt.x * invW).coerceIn(0f, 1f), (pt.y * invH).coerceIn(0f, 1f))
        }
    }

    private fun extractCropSafe(source: Bitmap, rectPx: RectF): Bitmap? {
        if (source.isRecycled || source.width < 16 || source.height < 16) return null
        val l = rectPx.left.roundToInt().coerceIn(0, source.width - 1)
        val t = rectPx.top.roundToInt().coerceIn(0, source.height - 1)
        val r = rectPx.right.roundToInt().coerceIn(l + 1, source.width)
        val b = rectPx.bottom.roundToInt().coerceIn(t + 1, source.height)
        val w = r - l
        val h = b - t
        if (w < 16 || h < 16) return null
        return runCatching { Bitmap.createBitmap(source, l, t, w, h) }.getOrNull()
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

        /** 60-minute session lock retention matching [UnifiedAuditEngine.LOCK_RETENTION_MS]. */
        const val SESSION_LOCK_RETENTION_MS: Long = UnifiedAuditEngine.LOCK_RETENTION_MS

        /** Maximum dense blur intensity forced on every `OVERRIDE_LINGERIE_BODY` (`BlurMode.BODY`) mask. */
        const val OVERRIDE_HEAVY_BLUR_INTENSITY: Float = 1.0f

        const val FEMALE_THRESHOLD = 0.56f
        const val MALE_THRESHOLD = 0.44f
        const val STRONG_FEMALE_INSTANT_THRESHOLD = 0.80f
        const val STRONG_MALE_INSTANT_THRESHOLD = 0.20f
        const val HYSTERESIS_FLIP_TO_MALE_MAX = 0.34f
        const val HYSTERESIS_FLIP_TO_FEMALE_MIN = 0.68f
        const val BEARD_CUE_MIN_SUPPORT = 0.20f
        const val BEARD_BLOCK_FEMALE_THRESHOLD = FacialAppearanceAnalyzer.VERIFIED_FACIAL_HAIR_BLOCK_THRESHOLD

        const val STATIC_CENTER_DEADZONE = 0.009f
        const val STATIC_SIZE_DEADZONE = 0.014f
        const val FIXED_CROP_MARGIN_FACTOR = 1.24f
        const val MAX_TEMP_MISS_PREDICT_MS = 120L
        const val MAX_TEMP_MISS_SHIFT_NORM = 0.06f
        private const val REASSOC_MIN_IOU = 0.28f
        private const val REASSOC_MAX_CENTER_DIST = 0.14f
        private const val REASSOC_OVERRIDE_MIN_IOU = 0.20f
        private const val REASSOC_OVERRIDE_MAX_CENTER_DIST = 0.18f

        fun resolveMaskShapeMode(mode: BlurMode, contour: List<PointF>): MaskShapeMode = when {
            mode == BlurMode.BODY -> MaskShapeMode.SOFT_FEATHERED_BODY
            contour.size >= 6 -> MaskShapeMode.SOFT_FEATHERED_CONTOUR
            else -> MaskShapeMode.SOFT_FEATHERED_OVAL
        }

        const val TORSO_SKIN_EXPOSURE_OVERRIDE_THRESHOLD = 0.54f
        private const val TORSO_MIN_LUMA_VARIANCE = 6.0f

        /**
         * Single-pass pixel -> normalized `[0f..1f]` conversion.
         * Never divides by image dimensions more than once.
         */
        fun normalizeBoundsOnce(boundsPx: RectF, sourceWidthPx: Int, sourceHeightPx: Int): RectF {
            if (sourceWidthPx <= 0 || sourceHeightPx <= 0 ||
                !boundsPx.left.isFinite() || !boundsPx.top.isFinite() ||
                !boundsPx.right.isFinite() || !boundsPx.bottom.isFinite()
            ) {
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
            if (!rect.left.isFinite() || !rect.top.isFinite() ||
                !rect.right.isFinite() || !rect.bottom.isFinite()
            ) {
                RectF(0f, 0f, 0f, 0f)
            } else {
                val l = rect.left.coerceIn(0f, 1f)
                val t = rect.top.coerceIn(0f, 1f)
                val r = rect.right.coerceIn(l, 1f)
                val b = rect.bottom.coerceIn(t, 1f)
                RectF(l, t, r, b)
            }
        } else {
            normalizeBoundsOnce(rect, sourceWidthPx, sourceHeightPx)
        }

        /**
         * Computes an expanded full-body normalized box anchored on normalized face bounds.
         */
        fun estimateBodyNormBoundsFromFace(faceNorm: RectF): RectF {
            val fw = faceNorm.width().coerceAtLeast(0.02f)
            val fh = faceNorm.height().coerceAtLeast(0.02f)
            val l = (faceNorm.left - fw * 1.15f).coerceIn(0f, 1f)
            val t = (faceNorm.top - fh * 0.25f).coerceIn(0f, 1f)
            val r = (faceNorm.right + fw * 1.15f).coerceIn(l, 1f)
            val b = (faceNorm.bottom + fh * 4.90f).coerceIn(t, 1f)
            return RectF(l, t, r, b)
        }

        /**
         * Fast zero-allocation pixel-level torso skin-exposure estimator calibrated against
         * the detected person's own face skin YCbCr statistics so it handles diverse skin tones
         * while rejecting flat beige walls/backgrounds.
         */
        fun estimateTorsoSkinExposure(
            source: Bitmap,
            faceBoundsPx: RectF,
            bodyBoundsPx: RectF
        ): TorsoExposureAssessment {
            if (source.isRecycled || source.width < 32 || source.height < 32) {
                return TorsoExposureAssessment(0f, 0f, false)
            }
            val bw = source.width
            val bh = source.height

            // 1. Sample central face area (inner 50%) to calibrate person's own skin YCbCr cluster.
            val fL = (faceBoundsPx.left + faceBoundsPx.width() * 0.25f).roundToInt().coerceIn(0, bw - 1)
            val fR = (faceBoundsPx.right - faceBoundsPx.width() * 0.25f).roundToInt().coerceIn(fL + 1, bw)
            val fT = (faceBoundsPx.top + faceBoundsPx.height() * 0.25f).roundToInt().coerceIn(0, bh - 1)
            val fB = (faceBoundsPx.bottom - faceBoundsPx.height() * 0.20f).roundToInt().coerceIn(fT + 1, bh)

            var refY = 0f
            var refCb = 0f
            var refCr = 0f
            var refCount = 0
            val fStepX = max(1, (fR - fL) / 8)
            val fStepY = max(1, (fB - fT) / 8)
            var y = fT
            while (y < fB) {
                var x = fL
                while (x < fR) {
                    val p = source.getPixel(x, y)
                    val r = Color.red(p)
                    val g = Color.green(p)
                    val b = Color.blue(p)
                    val cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b
                    val cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b
                    if (cb in 74f..132f && cr in 128f..178f) {
                        refY += 0.299f * r + 0.587f * g + 0.114f * b
                        refCb += cb
                        refCr += cr
                        refCount++
                    }
                    x += fStepX
                }
                y += fStepY
            }
            if (refCount < 6) {
                return TorsoExposureAssessment(0f, 0f, false)
            }
            val meanRefY = refY / refCount
            val meanRefCb = refCb / refCount
            val meanRefCr = refCr / refCount

            // 2. Sample torso band below chin/neck down to mid-torso (avoiding face/neck and background edges).
            val tTop = (faceBoundsPx.bottom + faceBoundsPx.height() * 0.35f).roundToInt().coerceIn(0, bh - 1)
            val tBot = min(
                bodyBoundsPx.bottom.roundToInt(),
                (faceBoundsPx.bottom + faceBoundsPx.height() * 2.55f).roundToInt()
            ).coerceIn(tTop, bh)
            val torsoSpanH = tBot - tTop
            if (torsoSpanH < 12) {
                return TorsoExposureAssessment(0f, 0f, false)
            }
            val halfTorsoW = (faceBoundsPx.width() * 0.85f).coerceAtLeast(10f)
            val tLeft = (faceBoundsPx.centerX() - halfTorsoW).roundToInt().coerceIn(0, bw - 1)
            val tRight = (faceBoundsPx.centerX() + halfTorsoW).roundToInt().coerceIn(tLeft + 1, bw)
            val tStepX = max(1, (tRight - tLeft) / 14)
            val tStepY = max(1, torsoSpanH / 14)

            var skinHits = 0
            var total = 0
            var sumY = 0f
            var sumY2 = 0f
            var ty = tTop
            while (ty < tBot) {
                var tx = tLeft
                while (tx < tRight) {
                    val p = source.getPixel(tx, ty)
                    val r = Color.red(p)
                    val g = Color.green(p)
                    val b = Color.blue(p)
                    val ly = 0.299f * r + 0.587f * g + 0.114f * b
                    val cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b
                    val cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b
                    val matchesSkinBand = cb in 74f..132f && cr in 128f..178f
                    val matchesFaceCluster =
                        abs(cb - meanRefCb) <= 18f &&
                            abs(cr - meanRefCr) <= 18f &&
                            abs(ly - meanRefY) <= 78f
                    if (matchesSkinBand && matchesFaceCluster) {
                        skinHits++
                    }
                    sumY += ly
                    sumY2 += ly * ly
                    total++
                    tx += tStepX
                }
                ty += tStepY
            }
            if (total < 20) {
                return TorsoExposureAssessment(0f, 0f, false)
            }
            val ratio = skinHits.toFloat() / total.toFloat()
            val meanY = sumY / total
            val variance = (sumY2 / total - meanY * meanY).coerceAtLeast(0f)
            val stdDev = kotlin.math.sqrt(variance)
            val revealing = ratio >= TORSO_SKIN_EXPOSURE_OVERRIDE_THRESHOLD && stdDev >= TORSO_MIN_LUMA_VARIANCE
            return TorsoExposureAssessment(
                skinExposureRatio = ratio.coerceIn(0f, 1f),
                varianceScore = stdDev,
                isRevealingByPixels = revealing
            )
        }

        private fun computeIoU(a: RectF, b: RectF): Float {
            val l = max(a.left, b.left)
            val t = max(a.top, b.top)
            val r = min(a.right, b.right)
            val bot = min(a.bottom, b.bottom)
            if (r <= l || bot <= t) return 0f
            val inter = (r - l) * (bot - t)
            val areaA = (a.width() * a.height()).coerceAtLeast(0f)
            val areaB = (b.width() * b.height()).coerceAtLeast(0f)
            val union = (areaA + areaB - inter).coerceAtLeast(1e-6f)
            return (inter / union).coerceIn(0f, 1f)
        }

        private fun toBlurMode(target: FocusedBlurTarget): BlurMode = when (target) {
            FocusedBlurTarget.FACIAL_FEATURES -> BlurMode.EYES
            FocusedBlurTarget.FULL_FACE -> BlurMode.FACE
            FocusedBlurTarget.FULL_BODY -> BlurMode.BODY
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
            val side = (max(fw, fh) * FIXED_CROP_MARGIN_FACTOR * yawFactor).roundToInt().coerceIn(24, max(source.width, source.height))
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
            lightingSkewed: Boolean,
            isJuvenile: Boolean = false
        ): Float {
            var alpha = baseAlpha.coerceIn(0.15f, 0.70f)
            if (faceNormWidth < 0.08f) alpha *= 0.80f // Dampen jitter on distant small faces.
            if (abs(yawDeg) >= 24f) alpha *= 0.78f    // Dampen noisy side-angle predictions.
            if (lightingSkewed) alpha *= 0.72f        // Dampen skewed lighting/shadow swings.
            if (isJuvenile) alpha *= 0.65f            // Extra caution & stability for children.
            return alpha.coerceIn(0.12f, 0.70f)
        }

        fun classifyRawFrameVote(femaleProb: Float, beardScore: Float): DetectedGender = when {
            beardScore >= BEARD_BLOCK_FEMALE_THRESHOLD && femaleProb < 0.78f -> DetectedGender.MALE
            femaleProb >= FEMALE_THRESHOLD -> DetectedGender.FEMALE
            femaleProb <= MALE_THRESHOLD -> DetectedGender.MALE
            else -> DetectedGender.UNKNOWN
        }

        /**
         * Strictly matches the requested filter:
         * - `WOMEN_ONLY`: ONLY confirmed `FEMALE` without confirmed beard/mustache (never `MALE`, never `UNKNOWN`).
         * - `MEN_ONLY`: ONLY confirmed `MALE` (never `FEMALE`, never `UNKNOWN`).
         * - `WOMEN_AND_MEN`: confirmed `FEMALE` or `MALE`.
         * Note: `OVERRIDE_LINGERIE_BODY` bypasses this filter at the call site with absolute priority.
         */
        fun matchesSelectedFilter(
            gender: DetectedGender,
            personFilter: PersonFilter,
            beardMustacheScore: Float = 0f
        ): Boolean = when (personFilter) {
            PersonFilter.WOMEN_ONLY ->
                gender == DetectedGender.FEMALE && beardMustacheScore < BEARD_BLOCK_FEMALE_THRESHOLD
            PersonFilter.MEN_ONLY -> gender == DetectedGender.MALE
            PersonFilter.WOMEN_AND_MEN -> gender == DetectedGender.FEMALE || gender == DetectedGender.MALE
        }

        fun resolveDecisionReason(
            isOverride: Boolean,
            isConfirmed: Boolean,
            gender: DetectedGender,
            personFilter: PersonFilter,
            beardScore: Float,
            appearanceReason: String
        ): String = when {
            isOverride -> "OVERRIDE_LINGERIE_BODY"
            !isConfirmed || gender == DetectedGender.UNKNOWN -> "EXCLUDED_UNKNOWN:$appearanceReason"
            personFilter == PersonFilter.WOMEN_ONLY && beardScore >= BEARD_BLOCK_FEMALE_THRESHOLD -> "EXCLUDED_CONFIRMED_BEARD"
            personFilter == PersonFilter.WOMEN_ONLY && gender == DetectedGender.MALE -> "EXCLUDED_MALE_IN_WOMEN_ONLY"
            personFilter == PersonFilter.WOMEN_ONLY && gender == DetectedGender.FEMALE -> "WOMEN_ONLY_FEMALE_MATCH:$appearanceReason"
            personFilter == PersonFilter.MEN_ONLY && gender == DetectedGender.FEMALE -> "EXCLUDED_FEMALE_IN_MEN_ONLY"
            personFilter == PersonFilter.MEN_ONLY && gender == DetectedGender.MALE -> "MEN_ONLY_MALE_MATCH:$appearanceReason"
            else -> "WOMEN_AND_MEN_MATCH:$appearanceReason"
        }
    }
}
