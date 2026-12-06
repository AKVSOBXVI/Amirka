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
        val motionTracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1200L)
        val sceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
        val genderStabilizer = TemporalGenderStabilizer(historySize = 5)
        var lastDetection: DetectionMaskResult? = null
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
                    val scaledFrame = if
