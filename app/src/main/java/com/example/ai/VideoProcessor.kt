package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.coroutines.coroutineContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

data class VideoMetadataInfo(
    val durationMs: Long,
    val width: Int,
    val height: Int
)

data class VideoProcessResult(
    val outputFile: File,
    val durationMs: Long,
    val totalFrames: Int,
    val detectedPeopleFrames: Int
)

object VideoProcessor {
    const val SCAN_RATE_HZ = PersonMotionTracker.SCAN_RATE_HZ
    const val TARGET_FPS = PersonMotionTracker.TARGET_FPS
    const val TRACKING_TARGET_FPS = TARGET_FPS
    const val PERSISTENCE_MS = PersonMotionTracker.PERSISTENCE_MS

    suspend fun extractMetadata(context: Context, uri: Uri): VideoMetadataInfo = withContext(Dispatchers.IO) {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            val rawW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                ?.toIntOrNull() ?: 720
            val rawH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                ?.toIntOrNull() ?: 1280
            val rot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                ?.toIntOrNull() ?: 0
            val (w, h) = if (rot == 90 || rot == 270) rawH to rawW else rawW to rawH
            VideoMetadataInfo(durationMs = durationMs, width = w, height = h)
        } finally {
            runCatching { retriever.release() }
        }
    }

    suspend fun processAndBlurVideo(
        context: Context,
        sourceUri: Uri,
        settings: AppSettings,
        detector: PersonDetectorEngine,
        onProgress: (progress: Float, currentFrame: Int, totalFrames: Int, detectedFrames: Int) -> Unit
    ): VideoProcessResult = withContext(Dispatchers.Default) {
        val meta = extractMetadata(context, sourceUri)
        val durationMs = meta.durationMs.coerceAtLeast(500L)
        val fps = settings.powerProfile.videoTargetFps
        val frameStepMs = max(33L, 1000L / fps)
        val totalFrames = max(1, (durationMs / frameStepMs).toInt())

        // Align dimensions to 16 for universal H.264 hardware encoder compatibility
        val maxDim = settings.powerProfile.maxVideoDimension
        val srcMax = max(meta.width, meta.height).coerceAtLeast(1)
        val scale = if (srcMax > maxDim) maxDim.toFloat() / srcMax.toFloat() else 1f
        val encWidth = (((meta.width * scale).roundToInt() / 16) * 16).coerceAtLeast(256)
        val encHeight = (((meta.height * scale).roundToInt() / 16) * 16).coerceAtLeast(256)

        val outDir = File(context.cacheDir, "processed").apply { mkdirs() }
        val outFile = File(outDir, "ghadd_video_${System.currentTimeMillis()}.mp4")
        if (outFile.exists()) outFile.delete()

        val retriever = MediaMetadataRetriever()
        val motionTracker = PersonMotionTracker(
            maxMissedFrames = maxOf(settings.effectiveAbsenceConfirmFrames, PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES),
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        val trackFaceCache = VideoTrackFaceCache()
        val haloTracker = HaloMotionTracker(maxBlindFollowMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS)
        val sceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
        val genderStabilizer = TemporalGenderStabilizer(historySize = 5)
        val unifiedAuditEngine = UnifiedAuditEngine(
            gracePeriodMs = 450L,
            motionAlpha = 0.88f,
            lookaheadSec = 0.032f
        )
        val audioHintExtractor = VideoAudioHintExtractor(context)
        if (settings.personFilter != PersonFilter.WOMEN_AND_MEN) {
            runCatching { audioHintExtractor.extractBlocking(sourceUri) }
        }
        detector.resetTrackingState()
        var lastDetection: DetectionMaskResult? = null
        var lastPredictedRects: List<RectF> = emptyList()
        var lastPredictedAngles: List<Float> = emptyList()
        var lastDetectorConfirmedMs = 0L
        var consecutiveEmptyDetectorFrames = 0
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        try {
            retriever.setDataSource(context, sourceUri)

            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, encWidth, encHeight).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, (encWidth * encHeight * 4).coerceIn(1_800_000, 6_000_000))
                setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }

            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val inputSurface = encoder.createInputSurface()
            encoder.start()

            muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            // Check optional AAC audio track
            val audioExtractor = MediaExtractor()
            var audioTrackIndex = -1
            var muxerAudioTrack = -1
            runCatching {
                audioExtractor.setDataSource(context, sourceUri, null)
                for (i in 0 until audioExtractor.trackCount) {
                    val trackFormat = audioExtractor.getTrackFormat(i)
                    val mime = trackFormat.getString(MediaFormat.KEY_MIME) ?: ""
                    if (mime.startsWith("audio/mp4a")) {
                        audioExtractor.selectTrack(i)
                        audioTrackIndex = i
                        muxerAudioTrack = muxer.addTrack(trackFormat)
                        break
                    }
                }
            }

            var muxerVideoTrack = -1
            var firstRawPtsUs = -1L
            var lastMuxedPtsUs = -1L
            val bufferInfo = MediaCodec.BufferInfo()
            val writeInfo = MediaCodec.BufferInfo()

            fun drainEncoder(endOfStream: Boolean) {
                if (endOfStream) {
                    runCatching { encoder.signalEndOfInputStream() }
                }
                var tryAgainCount = 0
                var loops = 0
                val maxLoops = if (endOfStream) 200 else 64
                while (loops < maxLoops) {
                    loops++
                    val outIndex = encoder.dequeueOutputBuffer(bufferInfo, if (endOfStream) 10_000 else 0)
                    when {
                        outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream) break
                            tryAgainCount++
                            if (tryAgainCount >= 25) break
                        }
                        outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (!muxerStarted) {
                                muxerVideoTrack = muxer.addTrack(encoder.outputFormat)
                                muxer.start()
                                muxerStarted = true
                            }
                        }
                        outIndex >= 0 -> {
                            tryAgainCount = 0
                            val encodedData = encoder.getOutputBuffer(outIndex)
                            if (encodedData != null && bufferInfo.size > 0 && muxerStarted) {
                                if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                                    encodedData.position(bufferInfo.offset)
                                    encodedData.limit(bufferInfo.offset + bufferInfo.size)
                                    val rawPts = bufferInfo.presentationTimeUs
                                    if (firstRawPtsUs < 0L) firstRawPtsUs = rawPts
                                    var normalizedPts = (rawPts - firstRawPtsUs).coerceAtLeast(0L)
                                    if (lastMuxedPtsUs >= 0L && normalizedPts <= lastMuxedPtsUs) {
                                        normalizedPts = lastMuxedPtsUs + max(16_667L, frameStepMs * 1000L)
                                    }
                                    lastMuxedPtsUs = normalizedPts
                                    writeInfo.set(bufferInfo.offset, bufferInfo.size, normalizedPts, bufferInfo.flags)
                                    muxer.writeSampleData(muxerVideoTrack, encodedData, writeInfo)
                                }
                            }
                            encoder.releaseOutputBuffer(outIndex, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                break
                            }
                        }
                    }
                }
            }

            var detectedPeopleFrames = 0
            var encodedFrames = 0
            var consecutiveHeavySkips = 0
            var lastInferLatencyMs = 0L
            var lastDetectorRunMs = -1000L
            var smoothedAiIntensity: Float? = null
            for (frameIdx in 0 until totalFrames) {
                coroutineContext.ensureActive()
                val timeUs = frameIdx * frameStepMs * 1000L
                val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (rawFrame != null) {
                    val scaledFrame = if (rawFrame.width != encWidth || rawFrame.height != encHeight) {
                        Bitmap.createScaledBitmap(rawFrame, encWidth, encHeight, true).also {
                            if (it !== rawFrame) rawFrame.recycle()
                        }
                    } else {
                        rawFrame
                    }

                    val frameTimeMs = frameIdx * frameStepMs
                    val diff = sceneAnalyzer.analyzeContextualDiff(
                        bitmap = scaledFrame,
                        trackedNormalizedRegions = lastPredictedRects,
                        maskedOverlayRegions = lastPredictedRects
                    )
                    val sceneChange = diff.changeType
                    if (sceneChange == SceneChangeType.SCENE_CUT) {
                        motionTracker.reset()
                        trackFaceCache.reset()
                        haloTracker.reset()
                        genderStabilizer.clear()
                        unifiedAuditEngine.clear()
                        detector.resetTrackingState()
                        lastDetection?.maskBitmap?.recycle()
                        lastDetection = null
                        lastPredictedRects = emptyList()
                        lastPredictedAngles = emptyList()
                        lastDetectorConfirmedMs = 0L
                        lastDetectorRunMs = -1000L
                        consecutiveEmptyDetectorFrames = 0
                        consecutiveHeavySkips = 0
                        smoothedAiIntensity = null
                    }
                    val hadTrackedBefore = lastPredictedRects.isNotEmpty()
                    val regionOrEntryChanged = diff.newEntryDetected ||
                        diff.backgroundScrollDelta >= 12f ||
                        diff.regionVisualChanges.any { it }

                    val currentVideoTracks = motionTracker.currentTracks()
                    val hasMissedTrack = currentVideoTracks.any { it.framesMissed > 0 }
                    val canStaticHold = false

                    val detection: DetectionMaskResult
                    val predictedRects: List<RectF>
                    val predictedAngles: List<Float>
                    val renderTrackedNorms: List<RectF>
                    val renderTrackedAngles: List<Float>

                    if (canStaticHold && lastDetection != null) {
                        consecutiveHeavySkips = 0
                        val padRatio = if (settings.blurTarget == com.example.domain.model.BlurTarget.EYES_ONLY) 0.08f else PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO
                        val leadScale = if (settings.blurTarget == com.example.domain.model.BlurTarget.EYES_ONLY) 0.84f else 0.82f
                        val held = if (sceneChange == SceneChangeType.STATIC) {
                            motionTracker.refreshHold(frameTimeMs)
                        } else {
                            motionTracker.pruneExpiredTracks(frameTimeMs)
                        }
                        predictedRects = if (sceneChange == SceneChangeType.STATIC) {
                            held.map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio) }
                        } else {
                            motionTracker.interpolateAt(frameTimeMs, leadScale = leadScale, padRatio = padRatio)
                        }
                        predictedAngles = PersonMotionTracker.matchAnglesToPredictedBounds(
                            predictedBounds = predictedRects,
                            detectedBounds = emptyList(),
                            detectedAnglesDeg = emptyList(),
                            previousPredictedBounds = lastPredictedRects,
                            previousAnglesDeg = lastPredictedAngles
                        )
                        val stabilizedHold = trackFaceCache.stabilizeDetectionForTracks(
                            rawDetection = lastDetection,
                            rawExtractedBounds = emptyList(),
                            tracked = held,
                            predictedBounds = predictedRects,
                            predictedAngles = predictedAngles,
                            frameWidth = encWidth,
                            frameHeight = encHeight,
                            leadScale = leadScale,
                            blurTarget = settings.blurTarget
                        )
                        detection = stabilizedHold.detection
                        renderTrackedNorms = stabilizedHold.fallbackTrackedNorms
                        renderTrackedAngles = stabilizedHold.fallbackTrackedAngles
                        lastPredictedRects = predictedRects
                        lastPredictedAngles = predictedAngles
                    } else {
                        consecutiveHeavySkips = 0
                        lastDetection?.maskBitmap?.recycle()
                        lastDetectorRunMs = frameTimeMs
                        val inferStartMs = System.nanoTime() / 1_000_000L
                        val videoScanCap = if (detector.isReacquisitionSweepActive(frameTimeMs)) {
                            PersonDetectorEngine.REACQUISITION_MAX_SIDE_PX
                        } else {
                            PersonDetectorEngine.FAST_SCAN_MAX_SIDE_PX
                        }
                        val rawDetection = detector.detect(
                            bitmap = scaledFrame,
                            target = settings.blurTarget,
                            powerProfile = settings.powerProfile,
                            streamMode = true,
                            personFilter = settings.personFilter,
                            silhouetteFallbackWhenNoFaces = settings.blurTarget != BlurTarget.EYES_ONLY &&
                                settings.personFilter == PersonFilter.WOMEN_AND_MEN,
                            occludedNormalizedRegions = lastPredictedRects,
                            aiObservationLevel = settings.aiObservationLevel,
                            confidenceThreshold = settings.confidenceThreshold,
                            immediateClearOnAbsence = settings.immediateClearOnAbsence,
                            facialFeaturesOnly = false,
                            maxScanDimensionPx = videoScanCap,
                            audioGenderHint = audioHintExtractor.hintAt(frameTimeMs)
                        )
                        lastInferLatencyMs = ((System.nanoTime() / 1_000_000L) - inferStartMs).coerceAtLeast(1L)

                        val (minFemConf, maxFemForMale) = StrictPersonFilterEngine.resolveThresholdsForSettings(
                            personFilter = settings.personFilter,
                            observationLevel = settings.aiObservationLevel,
                            confidenceThreshold = settings.confidenceThreshold
                        )

                        val stabilizedFaces = rawDetection.faceRegions.mapIndexed { idx, region ->
                            val stableTrackKey = region.trackingId ?: (1000 + idx)
                            val stabilized = genderStabilizer.stabilize(region, stableTrackKey)
                            if (stabilized.gender != region.gender && stabilized.gender != com.example.domain.model.DetectedGender.UNKNOWN) {
                                when (stabilized.gender) {
                                    com.example.domain.model.DetectedGender.FEMALE ->
                                        stabilized.copy(femaleConfidence = maxOf(stabilized.femaleConfidence, minFemConf))
                                    com.example.domain.model.DetectedGender.MALE ->
                                        stabilized.copy(femaleConfidence = minOf(stabilized.femaleConfidence, maxFemForMale))
                                    com.example.domain.model.DetectedGender.UNKNOWN -> stabilized
                                }
                            } else {
                                stabilized
                            }
                        }
                        val filterSelection = StrictPersonFilterEngine.filterRegions(
                            regions = stabilizedFaces,
                            personFilter = settings.personFilter,
                            minFemaleConfidence = minFemConf,
                            maxFemaleConfidenceForMale = maxFemForMale
                        )
                        val strictFaces = StrictPersonFilterEngine.filterStrictlyLockedEligible(
                            if (settings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                                stabilizedFaces
                            } else {
                                filterSelection.acceptedRegions
                            }
                        )
                        val oppositeGenderForFilter = when (settings.personFilter) {
                            PersonFilter.WOMEN_ONLY -> com.example.domain.model.DetectedGender.MALE
                            PersonFilter.MEN_ONLY -> com.example.domain.model.DetectedGender.FEMALE
                            PersonFilter.WOMEN_AND_MEN -> com.example.domain.model.DetectedGender.UNKNOWN
                        }
                        val oppositeFilterBounds = if (settings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            emptyList()
                        } else {
                            stabilizedFaces
                                .filter { it.gender == oppositeGenderForFilter && !it.isRevealingBodyOverride }
                                .map { it.bounds }
                        }
                        val rejectedBoundsForEviction = if (settings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            emptyList()
                        } else {
                            (rawDetection.rejectedFaceBounds + oppositeFilterBounds).distinct()
                        }
                        val rejectedBounds = if (settings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            rawDetection.rejectedFaceBounds
                        } else {
                            (rawDetection.rejectedFaceBounds + filterSelection.rejectedBounds).distinct()
                        }

                        val strictDetection = rawDetection.copy(
                            faceRegions = strictFaces,
                            faceBounds = strictFaces.map { it.bounds },
                            detectedFacesCount = strictFaces.size,
                            rejectedFaceBounds = rejectedBounds
                        )

                        val extracted = PersonMotionTracker.extractTargetBounds(
                            result = strictDetection,
                            target = settings.blurTarget,
                            frameWidth = encWidth,
                            frameHeight = encHeight,
                            allowSilhouetteFallback = settings.blurTarget != BlurTarget.EYES_ONLY &&
                                (settings.personFilter == PersonFilter.WOMEN_AND_MEN || strictFaces.isNotEmpty())
                        )
                        val normalizedDetections = extracted.normalizedBounds
                        val rejectedNorm = if (settings.personFilter != PersonFilter.WOMEN_AND_MEN &&
                            rejectedBoundsForEviction.isNotEmpty()
                        ) {
                            rejectedBoundsForEviction.map { rb ->
                                RectF(
                                    (rb.left / encWidth.toFloat()).coerceIn(0f, 1f),
                                    (rb.top / encHeight.toFloat()).coerceIn(0f, 1f),
                                    (rb.right / encWidth.toFloat()).coerceIn(0f, 1f),
                                    (rb.bottom / encHeight.toFloat()).coerceIn(0f, 1f)
                                )
                            }
                        } else {
                            emptyList()
                        }
                        if (rejectedNorm.isNotEmpty()) {
                            motionTracker.evictTracksOverlapping(rejectedNorm, normalizedDetections)
                            haloTracker.evictSignaturesOverlapping(rejectedNorm, normalizedDetections)
                        }

                        if (normalizedDetections.isNotEmpty()) {
                            lastDetectorConfirmedMs = frameTimeMs
                            consecutiveEmptyDetectorFrames = 0
                        } else {
                            consecutiveEmptyDetectorFrames++
                        }

                        val haloBounds = if (normalizedDetections.isEmpty() &&
                            hadTrackedBefore &&
                            lastPredictedRects.isNotEmpty() &&
                            sceneChange != SceneChangeType.SCENE_CUT &&
                            rejectedNorm.isEmpty() &&
                            diff.backgroundScrollDelta < 30f
                        ) {
                            haloTracker.trackViaHalo(
                                bitmap = scaledFrame,
                                occludedRegions = lastPredictedRects,
                                target = settings.blurTarget,
                                nowElapsedMs = frameTimeMs
                            )
                        } else {
                            emptyList()
                        }

                        val foregroundOcclusionConfirmed = strictDetection.hasForegroundPersonPresence || haloBounds.isNotEmpty()
                        val backgroundDepartureConfirmed = normalizedDetections.isEmpty() &&
                            !foregroundOcclusionConfirmed &&
                            rejectedNorm.isNotEmpty() &&
                            motionTracker.currentTracks().isEmpty()

                        val persistence = motionTracker.updateWithPersistence(
                            detectedNormalizedBounds = if (normalizedDetections.isNotEmpty()) normalizedDetections else haloBounds,
                            nowElapsedMs = frameTimeMs,
                            foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
                            sceneCut = sceneChange == SceneChangeType.SCENE_CUT,
                            backgroundDepartureConfirmed = backgroundDepartureConfirmed,
                            antiFlickerGraceMs = if (settings.immediateClearOnAbsence) {
                                PersonMotionTracker.VIDEO_MIN_HOLD_GRACE_MS
                            } else {
                                PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS
                            },
                            occlusionGraceMs = if (settings.immediateClearOnAbsence) {
                                PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS
                            } else {
                                PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS
                            },
                            maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
                        )
                        val trackedAuditSignals = strictFaces.mapIndexed { idx, r ->
                            val normBox = RectF(
                                (r.bounds.left / encWidth.toFloat()).coerceIn(0f, 1f),
                                (r.bounds.top / encHeight.toFloat()).coerceIn(0f, 1f),
                                (r.bounds.right / encWidth.toFloat()).coerceIn(0f, 1f),
                                (r.bounds.bottom / encHeight.toFloat()).coerceIn(0f, 1f)
                            )
                            CandidateSignal(
                                trackId = (r.trackingId ?: (100_000 + idx)).toString(),
                                bounds = normBox,
                                faceScore = 1f,
                                femaleVisualScore = r.femaleConfidence,
                                maleVisualScore = (1f - r.femaleConfidence).coerceIn(0f, 1f),
                                beardMustacheScore = r.beardMustacheScore,
                                childScore = r.childScore,
                                voiceFemaleScore = r.voiceFemaleScore,
                                voiceMaleScore = r.voiceMaleScore,
                                timestampMs = frameTimeMs,
                                bodyBox = if (r.isRevealingBodyOverride) RectF(normBox) else null,
                                isRevealingClothing = r.isRevealingBodyOverride
                            )
                        }
                        val selectedAuditGender = if (settings.personFilter == PersonFilter.MEN_ONLY) {
                            TargetGender.MEN
                        } else {
                            TargetGender.WOMEN
                        }
                        unifiedAuditEngine.evaluate(
                            candidates = trackedAuditSignals,
                            selectedGender = selectedAuditGender,
                            nowMs = frameTimeMs
                        )
                        val trackedRegions = persistence.tracks
                        if (persistence.clearedBySceneCutOrDeparture || trackedRegions.isEmpty()) {
                            haloTracker.reset()
                            trackFaceCache.reset()
                            unifiedAuditEngine.clear()
                            if (trackedRegions.isEmpty()) lastDetectorConfirmedMs = 0L
                        }
                        if (trackedRegions.isNotEmpty() && normalizedDetections.isNotEmpty()) {
                            haloTracker.updateSignatures(
                                bitmap = scaledFrame,
                                tracks = trackedRegions,
                                occludedRegions = lastPredictedRects,
                                target = settings.blurTarget
                            )
                        }

                        val padRatio = if (settings.blurTarget == com.example.domain.model.BlurTarget.EYES_ONLY) 0.08f else PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO
                        val leadScale = if (settings.blurTarget == com.example.domain.model.BlurTarget.EYES_ONLY) 0.84f else 0.82f
                        predictedRects = trackedRegions.map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio) }
                        predictedAngles = if (predictedRects.isEmpty()) {
                            emptyList()
                        } else {
                            PersonMotionTracker.matchAnglesToPredictedBounds(
                                predictedBounds = predictedRects,
                                detectedBounds = normalizedDetections,
                                detectedAnglesDeg = extracted.eyeAnglesDeg,
                                previousPredictedBounds = lastPredictedRects,
                                previousAnglesDeg = lastPredictedAngles
                            )
                        }
                        val stabilized = trackFaceCache.stabilizeDetectionForTracks(
                            rawDetection = strictDetection,
                            rawExtractedBounds = normalizedDetections,
                            tracked = trackedRegions,
                            predictedBounds = predictedRects,
                            predictedAngles = predictedAngles,
                            frameWidth = encWidth,
                            frameHeight = encHeight,
                            leadScale = leadScale,
                            blurTarget = settings.blurTarget
                        )
                        detection = stabilized.detection
                        renderTrackedNorms = stabilized.fallbackTrackedNorms
                        renderTrackedAngles = stabilized.fallbackTrackedAngles
                        lastDetection = strictDetection
                        lastPredictedRects = predictedRects
                        lastPredictedAngles = predictedAngles
                    }

                    if (predictedRects.isNotEmpty() || (detection.hasFilteredTargetPeople && consecutiveEmptyDetectorFrames == 0)) {
                        detectedPeopleFrames++
                    }

                    val rawFrameIntensity = BlurRenderer.resolveEffectiveBlurIntensity(
                        source = scaledFrame,
                        detection = detection,
                        target = settings.blurTarget,
                        baseIntensity = settings.blurIntensity,
                        aiAutoStrengthEnabled = settings.aiAutoBlurStrength,
                        trackedNormalizedRegions = renderTrackedNorms
                    )
                    val effectiveFrameIntensity = if (settings.aiAutoBlurStrength) {
                        val prev = smoothedAiIntensity
                        val next = if (prev == null) rawFrameIntensity else (prev * 0.72f + rawFrameIntensity * 0.28f)
                        smoothedAiIntensity = next
                        next
                    } else {
                        smoothedAiIntensity = null
                        settings.blurIntensity
                    }

                    val processedFrame = BlurRenderer.renderBlurredBitmap(
                        source = scaledFrame,
                        detection = detection,
                        style = settings.blurStyle,
                        target = settings.blurTarget,
                        intensity = effectiveFrameIntensity,
                        trackedNormalizedRegions = renderTrackedNorms,
                        trackedAnglesDeg = renderTrackedAngles,
                        grayscale = settings.grayscaleBlur,
                        tightFacialFeaturesOnly = true,
                        referenceGaussianStyle = true,
                        faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT,
                        aiAutoBlurStrength = false,
                        strictLockedEligibleOnly = true,
                        showTrackingIndicator = false
                    )
                    if (scaledFrame !== processedFrame) scaledFrame.recycle()

                    val canvas = inputSurface.lockCanvas(null)
                    try {
                        canvas.drawColor(android.graphics.Color.BLACK)
                        canvas.drawBitmap(processedFrame, null, Rect(0, 0, encWidth, encHeight), null)
                    } finally {
                        inputSurface.unlockCanvasAndPost(canvas)
                    }
                    encodedFrames++
                    processedFrame.recycle()

                    drainEncoder(false)
                }

                onProgress(
                    ((frameIdx + 1).toFloat() / totalFrames.toFloat()).coerceIn(0f, 1f),
                    frameIdx + 1,
                    totalFrames,
                    detectedPeopleFrames
                )
            }
            lastDetection?.maskBitmap?.recycle()
            lastDetection = null

            drainEncoder(true)

            if (muxerStarted && audioTrackIndex >= 0 && muxerAudioTrack >= 0) {
                runCatching {
                    val audioBuf = ByteBuffer.allocate(256 * 1024)
                    val audioInfo = MediaCodec.BufferInfo()
                    while (true) {
                        coroutineContext.ensureActive()
                        val sampleSize = audioExtractor.readSampleData(audioBuf, 0)
                        if (sampleSize < 0) break
                        audioInfo.offset = 0
                        audioInfo.size = sampleSize
                        audioInfo.presentationTimeUs = audioExtractor.sampleTime
                        audioInfo.flags = audioExtractor.sampleFlags
                        muxer.writeSampleData(muxerAudioTrack, audioBuf, audioInfo)
                        audioExtractor.advance()
                    }
                }
            }
            runCatching { audioExtractor.release() }

            if (!muxerStarted || encodedFrames <= 0) {
                runCatching { outFile.delete() }
                throw IllegalStateException("فشل ترميز إطارات الفيديو؛ لم يُحفظ أي مقطع.")
            }

            VideoProcessResult(
                outputFile = outFile,
                durationMs = durationMs,
                totalFrames = encodedFrames,
                detectedPeopleFrames = detectedPeopleFrames
            )
        } finally {
            runCatching { audioHintExtractor.stop() }
            runCatching { retriever.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            if (muxerStarted) {
                runCatching { muxer?.stop() }
            }
            runCatching { muxer?.release() }
            if (outFile.exists() && outFile.length() <= 1024L) {
                runCatching { outFile.delete() }
            }
        }
    }
}
