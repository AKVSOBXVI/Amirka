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
import com.example.domain.model.AppSettings
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.coroutines.coroutineContext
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
        val motionTracker = PersonMotionTracker(maxMissedFrames = 10, holdGracePeriodMs = 1000L)
        val sceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
        var lastDetection: com.example.domain.model.DetectionMaskResult? = null
        var lastPredictedRects: List<RectF> = emptyList()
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
            val bufferInfo = MediaCodec.BufferInfo()

            fun drainEncoder(endOfStream: Boolean) {
                if (endOfStream) {
                    encoder.signalEndOfInputStream()
                }
                while (true) {
                    val outIndex = encoder.dequeueOutputBuffer(bufferInfo, 10_000)
                    when {
                        outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream) break
                        }
                        outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (!muxerStarted) {
                                muxerVideoTrack = muxer.addTrack(encoder.outputFormat)
                                muxer.start()
                                muxerStarted = true
                            }
                        }
                        outIndex >= 0 -> {
                            val encodedData = encoder.getOutputBuffer(outIndex)
                            if (encodedData != null && bufferInfo.size > 0 && muxerStarted) {
                                if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                                    encodedData.position(bufferInfo.offset)
                                    encodedData.limit(bufferInfo.offset + bufferInfo.size)
                                    muxer.writeSampleData(muxerVideoTrack, encodedData, bufferInfo)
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

                    val sceneChange = sceneAnalyzer.analyze(scaledFrame)
                    if (sceneChange == SceneChangeType.SCENE_CUT) {
                        motionTracker.reset()
                        lastDetection?.maskBitmap?.recycle()
                        lastDetection = null
                        lastPredictedRects = emptyList()
                    }

                    val detection: com.example.domain.model.DetectionMaskResult
                    val predictedRects: List<RectF>

                    if (sceneChange == SceneChangeType.STATIC && lastDetection != null) {
                        detection = lastDetection!!
                        predictedRects = lastPredictedRects
                    } else {
                        lastDetection?.maskBitmap?.recycle()
                        detection = detector.detect(
                            bitmap = scaledFrame,
                            target = settings.blurTarget,
                            powerProfile = settings.powerProfile,
                            streamMode = true,
                            personFilter = settings.personFilter
                        )

                        val normalizedDetections = mutableListOf<RectF>()
                        if (settings.blurTarget != com.example.domain.model.BlurTarget.EYES_ONLY &&
                            settings.blurTarget != com.example.domain.model.BlurTarget.FULL_FACE
                        ) {
                            normalizedDetections.addAll(
                                PersonMotionTracker.extractNormalizedPersonBlobs(
                                    maskBitmap = detection.maskBitmap,
                                    padRatio = 0.20f
                                )
                            )
                        }
                        if (settings.blurTarget != com.example.domain.model.BlurTarget.FULL_PERSON ||
                            detection.maskBitmap == null
                        ) {
                            for (face in detection.faceBounds) {
                                val padW = face.width() * 0.22f
                                val padTop = face.height() * 0.34f
                                val padBottom = face.height() * 0.20f
                                normalizedDetections.add(
                                    RectF(
                                        ((face.left - padW) / encWidth).coerceIn(0f, 1f),
                                        ((face.top - padTop) / encHeight).coerceIn(0f, 1f),
                                        ((face.right + padW) / encWidth).coerceIn(0f, 1f),
                                        ((face.bottom + padBottom) / encHeight).coerceIn(0f, 1f)
                                    )
                                )
                            }
                        }
                        val trackedRegions = motionTracker.update(
                            detectedNormalizedBounds = normalizedDetections,
                            nowElapsedMs = frameIdx * frameStepMs
                        )
                        predictedRects = trackedRegions.map { it.predictedBounds(leadScale = 0.65f, padRatio = 0.14f) }
                        lastDetection = detection
                        lastPredictedRects = predictedRects
                    }

                    if (detection.hasDetectedPeople || predictedRects.isNotEmpty()) {
                        detectedPeopleFrames++
                    }

                    val processedFrame = BlurRenderer.renderBlurredBitmap(
                        source = scaledFrame,
                        detection = detection,
                        style = settings.blurStyle,
                        target = settings.blurTarget,
                        intensity = settings.blurIntensity,
                        trackedNormalizedRegions = predictedRects
                    )
                    if (scaledFrame !== processedFrame) scaledFrame.recycle()

                    val canvas = inputSurface.lockCanvas(null)
                    try {
                        canvas.drawBitmap(processedFrame, null, Rect(0, 0, encWidth, encHeight), null)
                    } finally {
                        inputSurface.unlockCanvasAndPost(canvas)
                    }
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

            VideoProcessResult(
                outputFile = outFile,
                durationMs = durationMs,
                totalFrames = totalFrames,
                detectedPeopleFrames = detectedPeopleFrames
            )
        } finally {
            runCatching { retriever.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            if (muxerStarted) {
                runCatching { muxer?.stop() }
            }
            runCatching { muxer?.release() }
        }
    }
}
