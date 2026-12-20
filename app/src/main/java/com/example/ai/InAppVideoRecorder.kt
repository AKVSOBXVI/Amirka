package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.util.Log
import android.view.Surface
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Decoupled, non-blocking H.264/MP4 cache recorder driven by CameraX ImageAnalysis frames.
 *
 * Root-cause fix for black output video:
 * 1. Composites the live locked blur overlay directly over every camera frame before encoding so
 *    the recorded video contains the exact merged scene shown in preview.
 * 2. Prefers MediaCodec ByteBuffer YUV420 input (COLOR_FormatYUV420Flexible / SemiPlanar / Planar)
 *    with exact rowStride/pixelStride and strictly monotonic CameraX presentationTimeUs timestamps,
 *    eliminating driver-specific black frames from CPU surface.lockCanvas() on hardware encoders.
 *    Falls back cleanly to opaque COLOR_FormatSurface if no YUV ByteBuffer encoder exists.
 * 3. Safe Stop & Flush: stops accepting new frames first, flushes the final queued frame (never
 *    drops it), signals EOS, drains cleanly inside try/finally, and verifies file size > 0,
 *    encodedFrameCount > 0, visibleFrameCount > 0, and non-black decoded sample frame before
 *    returning the file. Stores recordings strictly in app cache (never auto-saves to Gallery).
 */
class InAppVideoRecorder(
    private val context: Context,
    private val onFailure: (Throwable) -> Unit
) {
    private data class PendingFrame(
        val cameraFrame: Bitmap,
        val overlayFrame: Bitmap?,
        val timestampNs: Long
    ) {
        fun recycle() {
            if (!cameraFrame.isRecycled) cameraFrame.recycle()
            if (overlayFrame != null && !overlayFrame.isRecycled) overlayFrame.recycle()
        }
    }

    private enum class EncoderInputMode {
        YUV_BYTE_BUFFER,
        SURFACE
    }

    private val encodeExecutor = Executors.newSingleThreadExecutor()
    private val isRecording = AtomicBoolean(false)
    private val isStopping = AtomicBoolean(false)
    private val handedOff = AtomicBoolean(false)
    private val encodeQueued = AtomicBoolean(false)
    private val pendingFrame = AtomicReference<PendingFrame?>(null)

    private var encoder: MediaCodec? = null
    private var inputMode: EncoderInputMode = EncoderInputMode.YUV_BYTE_BUFFER
    private var inputColorFormat: Int = MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
    private var inputSurface: Surface? = null
    private var muxer: MediaMuxer? = null
    private var muxerStarted = false
    private var muxerTrackIndex = -1
    private var outputFile: File? = null
    private var encWidth = 0
    private var encHeight = 0
    private var encodedFrameCount = 0
    private var visibleFrameCount = 0
    private var firstSensorTsNs = -1L
    private var lastInputPtsUs = -1L
    private var firstRawPtsUs = -1L
    private var lastMuxedPtsUs = -1L

    private var compositedBuffer: Bitmap? = null
    private var compositedPixels: IntArray = IntArray(0)
    private var yPlaneScratch: ByteArray = ByteArray(0)
    private var uPlaneScratch: ByteArray = ByteArray(0)
    private var vPlaneScratch: ByteArray = ByteArray(0)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val bufferInfo = MediaCodec.BufferInfo()
    private val writeBufferInfo = MediaCodec.BufferInfo()

    fun start(): Boolean {
        if (!isRecording.compareAndSet(false, true)) return true
        isStopping.set(false)
        handedOff.set(false)
        encodeQueued.set(false)
        pendingFrame.getAndSet(null)?.recycle()
        encodedFrameCount = 0
        visibleFrameCount = 0
        firstSensorTsNs = -1L
        lastInputPtsUs = -1L
        firstRawPtsUs = -1L
        lastMuxedPtsUs = -1L
        muxerStarted = false
        muxerTrackIndex = -1
        outputFile = runCatching { MediaStorageHelper.createVideoCaptureFile(context) }.getOrNull()
        if (outputFile == null) {
            isRecording.set(false)
            return false
        }
        return true
    }

    /**
     * Enqueues a snapshot of [cameraFrame] and its optional live [overlayBitmap] for composited
     * asynchronous H.264 encoding using a strict Drop-Oldest single-slot queue so CameraX capture
     * and 2000 Hz tracking never stall.
     */
    fun submitFrame(
        cameraFrame: Bitmap,
        overlayBitmap: Bitmap? = null,
        frameTimestampNs: Long = System.nanoTime()
    ) {
        if (!isRecording.get() || isStopping.get() || cameraFrame.isRecycled) return
        if (cameraFrame.width <= 0 || cameraFrame.height <= 0) return

        val camCopy = runCatching { cameraFrame.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull() ?: return
        val ovCopy = if (overlayBitmap != null && !overlayBitmap.isRecycled &&
            overlayBitmap.width > 0 && overlayBitmap.height > 0
        ) {
            runCatching { overlayBitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
        } else {
            null
        }
        val safeTsNs = if (frameTimestampNs > 0L) frameTimestampNs else System.nanoTime()
        val previous = pendingFrame.getAndSet(PendingFrame(camCopy, ovCopy, safeTsNs))
        previous?.recycle()
        if (encodeQueued.compareAndSet(false, true)) {
            encodeExecutor.execute {
                try {
                    while (isRecording.get() && !isStopping.get()) {
                        val next = pendingFrame.get() ?: break
                        // Consume latest frame; loop once more if a newer frame arrived during encode
                        encodePendingFrame(allowWhileStopping = false)
                        if (pendingFrame.get() === next) break
                    }
                } finally {
                    encodeQueued.set(false)
                    // Race guard: if a new frame landed right after clearing encodeQueued, schedule once
                    if (isRecording.get() && !isStopping.get() && pendingFrame.get() != null &&
                        encodeQueued.compareAndSet(false, true)
                    ) {
                        runCatching {
                            encodeExecutor.execute {
                                try {
                                    encodePendingFrame(allowWhileStopping = false)
                                } finally {
                                    encodeQueued.set(false)
                                }
                            }
                        }.onFailure { encodeQueued.set(false) }
                    }
                }
            }
        }
    }

    private fun selectAvcColorFormat(): Pair<EncoderInputMode, Int> {
        return try {
            val codecList = MediaCodecList(MediaCodecList.REGULAR_CODECS)
            val candidates = ArrayList<Int>()
            for (info in codecList.codecInfos) {
                if (!info.isEncoder) continue
                if (!info.supportedTypes.any { it.equals(MediaFormat.MIMETYPE_VIDEO_AVC, ignoreCase = true) }) continue
                val caps = runCatching { info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC) }.getOrNull() ?: continue
                for (cf in caps.colorFormats) {
                    candidates.add(cf)
                }
            }
            when {
                candidates.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible) ->
                    EncoderInputMode.YUV_BYTE_BUFFER to MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                candidates.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar) ->
                    EncoderInputMode.YUV_BYTE_BUFFER to MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar
                candidates.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar) ->
                    EncoderInputMode.YUV_BYTE_BUFFER to MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
                else ->
                    EncoderInputMode.SURFACE to MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
            }
        } catch (_: Throwable) {
            EncoderInputMode.SURFACE to MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
        }
    }

    private fun ensureEncoderInitialized(sampleW: Int, sampleH: Int): Boolean {
        if (encoder != null && muxer != null && (inputMode == EncoderInputMode.YUV_BYTE_BUFFER || inputSurface != null)) {
            return true
        }
        val file = outputFile ?: return false
        val maxSide = 720
        val srcMax = max(sampleW, sampleH).coerceAtLeast(1)
        val scale = if (srcMax > maxSide) maxSide.toFloat() / srcMax.toFloat() else 1f
        encWidth = (((sampleW * scale).roundToInt() / 16) * 16).coerceAtLeast(256)
        encHeight = (((sampleH * scale).roundToInt() / 16) * 16).coerceAtLeast(256)

        val (preferredMode, preferredColor) = selectAvcColorFormat()
        return tryInitEncoder(file, preferredMode, preferredColor) ||
            (preferredMode != EncoderInputMode.SURFACE &&
                tryInitEncoder(file, EncoderInputMode.SURFACE, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface))
    }

    private fun tryInitEncoder(
        file: File,
        mode: EncoderInputMode,
        colorFormat: Int
    ): Boolean {
        var codec: MediaCodec? = null
        var surface: Surface? = null
        var mediaMuxer: MediaMuxer? = null
        return try {
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, encWidth, encHeight).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat)
                setInteger(MediaFormat.KEY_BIT_RATE, (encWidth * encHeight * 5).coerceIn(2_000_000, 6_000_000))
                setInteger(MediaFormat.KEY_FRAME_RATE, 30)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            if (mode == EncoderInputMode.SURFACE) {
                surface = codec.createInputSurface()
            }
            codec.start()

            if (file.exists()) file.delete()
            mediaMuxer = MediaMuxer(file.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            encoder = codec
            inputSurface = surface
            muxer = mediaMuxer
            inputMode = mode
            inputColorFormat = colorFormat

            val totalPx = encWidth * encHeight
            if (compositedBuffer == null || compositedBuffer?.width != encWidth || compositedBuffer?.height != encHeight) {
                compositedBuffer?.recycle()
                compositedBuffer = Bitmap.createBitmap(encWidth, encHeight, Bitmap.Config.ARGB_8888).apply {
                    setHasAlpha(false)
                }
            }
            if (compositedPixels.size != totalPx) {
                compositedPixels = IntArray(totalPx)
            }
            val chromaSize = (encWidth / 2) * (encHeight / 2)
            if (yPlaneScratch.size != totalPx) yPlaneScratch = ByteArray(totalPx)
            if (uPlaneScratch.size != chromaSize) uPlaneScratch = ByteArray(chromaSize)
            if (vPlaneScratch.size != chromaSize) vPlaneScratch = ByteArray(chromaSize)

            Log.d(TAG, "Encoder ready mode=$mode colorFormat=$colorFormat size=${encWidth}x$encHeight")
            true
        } catch (t: Throwable) {
            Log.w(TAG, "Encoder init failed mode=$mode colorFormat=$colorFormat: ${t.message}")
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { surface?.release() }
            runCatching { mediaMuxer?.release() }
            runCatching { file.delete() }
            false
        }
    }

    private fun computeMonotonicPtsUs(timestampNs: Long): Long {
        if (firstSensorTsNs < 0L) {
            firstSensorTsNs = timestampNs
        }
        val rawPtsUs = ((timestampNs - firstSensorTsNs) / 1000L).coerceAtLeast(0L)
        val ptsUs = smoothMonotonicPtsUs(lastInputPtsUs, rawPtsUs)
        lastInputPtsUs = ptsUs
        return ptsUs
    }

    private fun encodePendingFrame(allowWhileStopping: Boolean) {
        val frame = pendingFrame.getAndSet(null) ?: return
        try {
            if (!isRecording.get() && !allowWhileStopping) return
            if (frame.cameraFrame.isRecycled) return
            if (!ensureEncoderInitialized(frame.cameraFrame.width, frame.cameraFrame.height)) return

            val merged = compositedBuffer ?: return
            compositeCameraAndOverlay(
                target = merged,
                cameraFrame = frame.cameraFrame,
                overlayFrame = frame.overlayFrame,
                paint = paint
            )
            merged.getPixels(compositedPixels, 0, encWidth, 0, 0, encWidth, encHeight)
            val isVisible = hasVisibleFrameContent(compositedPixels, encWidth, encHeight)
            if (isVisible) {
                visibleFrameCount++
            }
            val ptsUs = computeMonotonicPtsUs(frame.timestampNs)

            when (inputMode) {
                EncoderInputMode.YUV_BYTE_BUFFER -> {
                    encodeYuvByteBufferFrame(ptsUs)
                }
                EncoderInputMode.SURFACE -> {
                    encodeSurfaceFrame(merged)
                }
            }
            encodedFrameCount++
            drainEncoder(endOfStream = false)
        } catch (t: Throwable) {
            Log.e(TAG, "Frame encode failed: ${t.message}", t)
            releaseInternal(deleteOutput = true)
            isRecording.set(false)
            onFailure(t)
        } finally {
            frame.recycle()
        }
    }

    private fun encodeYuvByteBufferFrame(ptsUs: Long) {
        val codec = encoder ?: return
        val inputIndex = codec.dequeueInputBuffer(15_000L)
        if (inputIndex < 0) return

        val width = encWidth
        val height = encHeight
        argbToYuv420Planar(
            argb = compositedPixels,
            width = width,
            height = height,
            outY = yPlaneScratch,
            outU = uPlaneScratch,
            outV = vPlaneScratch
        )

        val inputImage = runCatching { codec.getInputImage(inputIndex) }.getOrNull()
        if (inputImage != null && inputImage.planes.size >= 3) {
            try {
                writePlane(
                    plane = inputImage.planes[0],
                    src = yPlaneScratch,
                    width = width,
                    height = height
                )
                writePlane(
                    plane = inputImage.planes[1],
                    src = uPlaneScratch,
                    width = width / 2,
                    height = height / 2
                )
                writePlane(
                    plane = inputImage.planes[2],
                    src = vPlaneScratch,
                    width = width / 2,
                    height = height / 2
                )
                val size = yPlaneScratch.size + uPlaneScratch.size + vPlaneScratch.size
                codec.queueInputBuffer(inputIndex, 0, size, ptsUs, 0)
            } finally {
                runCatching { inputImage.close() }
            }
            return
        }

        val inputBuffer: ByteBuffer = codec.getInputBuffer(inputIndex) ?: run {
            codec.queueInputBuffer(inputIndex, 0, 0, ptsUs, 0)
            return
        }
        inputBuffer.clear()
        val required = yPlaneScratch.size + uPlaneScratch.size + vPlaneScratch.size
        if (inputBuffer.capacity() < required) {
            codec.queueInputBuffer(inputIndex, 0, 0, ptsUs, 0)
            return
        }
        inputBuffer.put(yPlaneScratch)
        if (inputColorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar) {
            for (i in uPlaneScratch.indices) {
                inputBuffer.put(uPlaneScratch[i])
                inputBuffer.put(vPlaneScratch[i])
            }
        } else {
            inputBuffer.put(uPlaneScratch)
            inputBuffer.put(vPlaneScratch)
        }
        codec.queueInputBuffer(inputIndex, 0, required, ptsUs, 0)
    }

    private fun writePlane(
        plane: android.media.Image.Plane,
        src: ByteArray,
        width: Int,
        height: Int
    ) {
        val dst = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        dst.clear()
        if (pixelStride == 1 && rowStride == width) {
            dst.put(src, 0, width * height)
            return
        }
        for (row in 0 until height) {
            val rowOffset = row * rowStride
            val srcOffset = row * width
            if (pixelStride == 1) {
                dst.position(rowOffset)
                dst.put(src, srcOffset, width)
            } else {
                for (col in 0 until width) {
                    val dstPos = rowOffset + col * pixelStride
                    if (dstPos < dst.capacity()) {
                        dst.put(dstPos, src[srcOffset + col])
                    }
                }
            }
        }
    }

    private fun encodeSurfaceFrame(merged: Bitmap) {
        val surface = inputSurface ?: return
        val canvas = surface.lockCanvas(null)
        try {
            canvas.drawColor(Color.BLACK)
            canvas.drawBitmap(merged, null, Rect(0, 0, encWidth, encHeight), paint)
        } finally {
            surface.unlockCanvasAndPost(canvas)
        }
    }

    private fun signalEndOfStream() {
        val codec = encoder ?: return
        if (inputMode == EncoderInputMode.SURFACE) {
            runCatching { codec.signalEndOfInputStream() }
        } else {
            var retries = 0
            while (retries < 15) {
                val inputIndex = codec.dequeueInputBuffer(10_000L)
                if (inputIndex >= 0) {
                    val eosPts = (lastInputPtsUs + MIN_FRAME_STEP_US).coerceAtLeast(0L)
                    codec.queueInputBuffer(inputIndex, 0, 0, eosPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    return
                }
                drainEncoder(endOfStream = false)
                retries++
            }
        }
    }

    private fun drainEncoder(endOfStream: Boolean) {
        val codec = encoder ?: return
        val mediaMuxer = muxer ?: return
        if (endOfStream) {
            signalEndOfStream()
        }
        val maxLoops = if (endOfStream) 200 else 64
        var tryAgainCount = 0
        var loops = 0
        while (loops < maxLoops) {
            loops++
            val outIndex = codec.dequeueOutputBuffer(bufferInfo, if (endOfStream) 10_000L else 0L)
            when {
                outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) break
                    tryAgainCount++
                    if (tryAgainCount >= 25) break
                }
                outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxerStarted) {
                        muxerTrackIndex = mediaMuxer.addTrack(codec.outputFormat)
                        mediaMuxer.start()
                        muxerStarted = true
                    }
                }
                outIndex >= 0 -> {
                    tryAgainCount = 0
                    val encodedData = codec.getOutputBuffer(outIndex)
                    if (encodedData != null && bufferInfo.size > 0 && muxerStarted && muxerTrackIndex >= 0) {
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            encodedData.position(bufferInfo.offset)
                            encodedData.limit(bufferInfo.offset + bufferInfo.size)
                            val rawPts = bufferInfo.presentationTimeUs
                            if (firstRawPtsUs < 0L) {
                                firstRawPtsUs = rawPts
                            }
                            var normalizedPts = (rawPts - firstRawPtsUs).coerceAtLeast(0L)
                            if (lastMuxedPtsUs >= 0L && normalizedPts <= lastMuxedPtsUs) {
                                normalizedPts = lastMuxedPtsUs + MIN_FRAME_STEP_US
                            }
                            lastMuxedPtsUs = normalizedPts
                            writeBufferInfo.set(bufferInfo.offset, bufferInfo.size, normalizedPts, bufferInfo.flags)
                            mediaMuxer.writeSampleData(muxerTrackIndex, encodedData, writeBufferInfo)
                        }
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        break
                    }
                }
            }
        }
    }

    /**
     * Safe Stop & Flush:
     * 1. Stops accepting new frames immediately.
     * 2. Encodes & flushes the last queued frame instead of dropping it.
     * 3. Signals EOS and drains pending H.264 output buffers.
     * 4. Releases encoder, surface, and muxer in order inside try/finally.
     * 5. Validates file length > 0, encodedFrameCount > 0, visibleFrameCount > 0, and non-black
     *    decoded sample frame before returning the file.
     */
    fun stop(onFinished: (File?) -> Unit) {
        if (!isRecording.get() || !isStopping.compareAndSet(false, true)) {
            onFinished(null)
            return
        }
        // Halt new submissions before flushing final frame
        isRecording.set(false)
        encodeExecutor.execute {
            var finishedFile: File? = null
            var candidateFile: File? = null
            try {
                // 1. Flush the final queued frame so the ending moment isn't dropped
                encodePendingFrame(allowWhileStopping = true)
                if (encodedFrameCount > 0 && encoder != null) {
                    drainEncoder(endOfStream = true)
                }

                // 2. Capture stats & detach outputFile BEFORE releasing muxer so moov header is
                //    completely flushed to disk before we measure file size or decode frames,
                //    and so no later abortAndRelease() can ever delete a handed-off clip.
                val hadMuxerStarted = muxerStarted
                val totalEncoded = encodedFrameCount
                val totalVisible = visibleFrameCount
                candidateFile = outputFile
                outputFile = null

                // Flush encoder & finalize MP4 moov header (muxer.stop() + muxer.release())
                releaseInternal(deleteOutput = false)

                val fileBytes = candidateFile?.takeIf { it.exists() }?.length() ?: 0L
                val basicValid = validateRecordedStats(
                    muxerStarted = hadMuxerStarted,
                    encodedFrames = totalEncoded,
                    visibleFrames = totalVisible,
                    fileSizeBytes = fileBytes
                )
                if (basicValid && candidateFile != null && hasVisibleDecodedFrame(candidateFile)) {
                    handedOff.set(true)
                    Log.d(
                        TAG,
                        "Recording finalized & handed off: path=${candidateFile.absolutePath} frames=$totalEncoded visible=$totalVisible bytes=$fileBytes"
                    )
                    finishedFile = candidateFile
                } else {
                    Log.w(
                        TAG,
                        "Rejected invalid/black recording: exists=${candidateFile?.exists()} bytes=$fileBytes muxerStarted=$hadMuxerStarted frames=$totalEncoded visible=$totalVisible"
                    )
                    runCatching { candidateFile?.delete() }
                    finishedFile = null
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Safe stop failed: ${t.message}", t)
                outputFile = null
                releaseInternal(deleteOutput = false)
                runCatching { candidateFile?.delete() }
                finishedFile = null
            } finally {
                isRecording.set(false)
                isStopping.set(false)
                onFinished(finishedFile)
            }
        }
    }

    /**
     * Releases encoder resources and shuts down the background executor WITHOUT deleting any
     * finalized/handed-off MP4 file. Use this in DisposableEffect after handing a recorded file
     * to the video preview player.
     */
    fun releaseAfterHandoff() {
        isRecording.set(false)
        isStopping.set(true)
        pendingFrame.getAndSet(null)?.recycle()
        runCatching {
            encodeExecutor.execute {
                releaseInternal(deleteOutput = false)
                encodeExecutor.shutdown()
            }
        }
    }

    fun abortAndRelease() {
        isRecording.set(false)
        isStopping.set(true)
        pendingFrame.getAndSet(null)?.recycle()
        val shouldDelete = canDeleteOnAbort(handedOff.get())
        runCatching {
            encodeExecutor.execute {
                releaseInternal(deleteOutput = shouldDelete)
                encodeExecutor.shutdownNow()
            }
        }
    }

    private fun releaseInternal(deleteOutput: Boolean) {
        try {
            runCatching { encoder?.stop() }
                .onFailure { Log.w(TAG, "encoder.stop() warning: ${it.message}") }
            runCatching { encoder?.release() }
            encoder = null
            runCatching { inputSurface?.release() }
            inputSurface = null
            if (muxerStarted) {
                runCatching { muxer?.stop() }
                    .onFailure { Log.e(TAG, "muxer.stop() failed (moov header may be incomplete): ${it.message}", it) }
            }
            runCatching { muxer?.release() }
            muxer = null
            muxerStarted = false
            muxerTrackIndex = -1
            compositedBuffer?.recycle()
            compositedBuffer = null
        } finally {
            if (deleteOutput) {
                val doomed = outputFile
                if (doomed != null) {
                    Log.d(TAG, "Deleting aborted temp recording: ${doomed.absolutePath}")
                    runCatching { doomed.delete() }
                }
            }
            outputFile = null
        }
    }

    companion object {
        private const val TAG = "GhaddRecorder"
        private const val MIN_FRAME_STEP_US = 16_667L
        private const val TARGET_FRAME_STEP_US = 33_333L
        private const val MAX_SMOOTH_FRAME_STEP_US = 66_667L
        private const val MIN_VALID_FILE_BYTES = 1024L
        private const val BLACK_LUMA_THRESHOLD = 10
        private const val MIN_VISIBLE_SAMPLE_FRACTION = 0.04f

        /**
         * Computes a strictly monotonic, stutter-free presentationTimeUs by clamping transient
         * sensor/scheduling jitter into a smooth playback range [MIN_FRAME_STEP_US, MAX_SMOOTH_FRAME_STEP_US].
         */
        fun smoothMonotonicPtsUs(lastPtsUs: Long, rawPtsUs: Long): Long {
            if (lastPtsUs < 0L) return 0L
            val rawDelta = rawPtsUs - lastPtsUs
            val smoothDelta = when {
                rawDelta <= 0L -> TARGET_FRAME_STEP_US
                rawDelta < MIN_FRAME_STEP_US -> MIN_FRAME_STEP_US
                rawDelta > MAX_SMOOTH_FRAME_STEP_US -> TARGET_FRAME_STEP_US
                else -> rawDelta
            }
            return lastPtsUs + smoothDelta
        }

        /**
         * Composites [cameraFrame] and optional [overlayFrame] onto opaque [target] with unified
         * dimensions so the recorded video matches the live preview exactly.
         */
        fun compositeCameraAndOverlay(
            target: Bitmap,
            cameraFrame: Bitmap,
            overlayFrame: Bitmap?,
            paint: Paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        ) {
            val canvas = Canvas(target)
            val dst = Rect(0, 0, target.width, target.height)
            canvas.drawColor(Color.BLACK)
            if (!cameraFrame.isRecycled && cameraFrame.width > 0 && cameraFrame.height > 0) {
                canvas.drawBitmap(cameraFrame, null, dst, paint)
            }
            if (overlayFrame != null && !overlayFrame.isRecycled && overlayFrame.width > 0 && overlayFrame.height > 0) {
                canvas.drawBitmap(overlayFrame, null, dst, paint)
            }
        }

        /**
         * Returns true when sampled pixels contain non-black visual content.
         */
        fun hasVisibleFrameContent(pixels: IntArray, width: Int, height: Int): Boolean {
            if (pixels.isEmpty() || width <= 0 || height <= 0) return false
            val stepX = max(1, width / 16)
            val stepY = max(1, height / 16)
            var sampled = 0
            var visible = 0
            var y = 0
            while (y < height) {
                val rowOff = y * width
                var x = 0
                while (x < width) {
                    val idx = rowOff + x
                    if (idx < pixels.size) {
                        val c = pixels[idx]
                        val r = (c ushr 16) and 0xFF
                        val g = (c ushr 8) and 0xFF
                        val b = c and 0xFF
                        val luma = (r * 77 + g * 150 + b * 29) ushr 8
                        sampled++
                        if (luma > BLACK_LUMA_THRESHOLD) visible++
                    }
                    x += stepX
                }
                y += stepY
            }
            if (sampled == 0) return false
            return (visible.toFloat() / sampled.toFloat()) >= MIN_VISIBLE_SAMPLE_FRACTION
        }

        fun canDeleteOnAbort(handedOff: Boolean): Boolean = !handedOff

        fun diagnoseLocalVideoSource(
            uriString: String?,
            fileExists: Boolean,
            canRead: Boolean,
            sizeBytes: Long
        ): String? {
            if (uriString.isNullOrBlank()) return "URI فارغ"
            if (uriString.startsWith("file://")) {
                if (!fileExists) return "ملف غير موجود"
                if (!canRead) return "صلاحيات قراءة غير متاحة"
                if (sizeBytes <= 0L) return "حجم الملف صفر بايت"
                if (sizeBytes <= MIN_VALID_FILE_BYTES) return "ملف ناقص أو تالف ($sizeBytes بايت)"
            }
            return null
        }

        fun validateRecordedStats(
            muxerStarted: Boolean,
            encodedFrames: Int,
            visibleFrames: Int,
            fileSizeBytes: Long
        ): Boolean {
            return muxerStarted &&
                encodedFrames > 0 &&
                visibleFrames > 0 &&
                fileSizeBytes > MIN_VALID_FILE_BYTES
        }

        /**
         * Decodes representative frames from [videoFile] using MediaMetadataRetriever to reject
         * 0-frame or completely black MP4 files before displaying them to the user.
         */
        fun hasVisibleDecodedFrame(videoFile: File): Boolean {
            if (!videoFile.exists() || videoFile.length() <= MIN_VALID_FILE_BYTES) {
                Log.w(TAG, "hasVisibleDecodedFrame: missing or too small file=${videoFile.absolutePath} bytes=${videoFile.length()}")
                return false
            }
            val retriever = MediaMetadataRetriever()
            return try {
                retriever.setDataSource(videoFile.absolutePath)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 0L
                val videoW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                    ?.toIntOrNull() ?: 0
                val videoH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                    ?.toIntOrNull() ?: 0
                val rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                    ?.toIntOrNull() ?: 0
                val sampleTimesUs = if (durationMs > 200L) {
                    listOf(0L, (durationMs / 2L) * 1000L)
                } else {
                    listOf(0L)
                }
                for (timeUs in sampleTimesUs) {
                    val bmp = runCatching {
                        retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                            ?: retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                    }.getOrNull() ?: continue
                    try {
                        val safe = if (bmp.config == Bitmap.Config.ARGB_8888) {
                            bmp
                        } else {
                            bmp.copy(Bitmap.Config.ARGB_8888, false)
                        }
                        try {
                            val px = IntArray(safe.width * safe.height)
                            safe.getPixels(px, 0, safe.width, 0, 0, safe.width, safe.height)
                            if (hasVisibleFrameContent(px, safe.width, safe.height)) {
                                Log.d(TAG, "Decoded visible frame ok: ${videoW}x$videoH rot=$rotation dur=${durationMs}ms at=${timeUs / 1000}ms")
                                return true
                            }
                        } finally {
                            if (safe !== bmp && !safe.isRecycled) safe.recycle()
                        }
                    } finally {
                        if (!bmp.isRecycled) bmp.recycle()
                    }
                }
                Log.w(TAG, "All decoded frames black/missing: ${videoW}x$videoH rot=$rotation dur=${durationMs}ms bytes=${videoFile.length()}")
                false
            } catch (t: Throwable) {
                Log.e(TAG, "hasVisibleDecodedFrame failed: ${t.message}", t)
                false
            } finally {
                runCatching { retriever.release() }
            }
        }

        /**
         * Converts ARGB_8888 pixel array into BT.601 limited-range I420 planar Y, U, V planes.
         */
        fun argbToYuv420Planar(
            argb: IntArray,
            width: Int,
            height: Int,
            outY: ByteArray,
            outU: ByteArray,
            outV: ByteArray
        ) {
            val chromaW = width / 2
            var yIdx = 0
            for (j in 0 until height) {
                val rowOff = j * width
                val uvRow = (j / 2) * chromaW
                for (i in 0 until width) {
                    val c = argb[rowOff + i]
                    val r = (c ushr 16) and 0xFF
                    val g = (c ushr 8) and 0xFF
                    val b = c and 0xFF

                    val yVal = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                    outY[yIdx++] = yVal.coerceIn(0, 255).toByte()

                    if ((j and 1) == 0 && (i and 1) == 0) {
                        val uvIdx = uvRow + (i / 2)
                        val uVal = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                        val vVal = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                        outU[uvIdx] = uVal.coerceIn(0, 255).toByte()
                        outV[uvIdx] = vVal.coerceIn(0, 255).toByte()
                    }
                }
            }
        }
    }
}
