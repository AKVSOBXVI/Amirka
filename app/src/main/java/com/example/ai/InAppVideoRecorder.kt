package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Rect
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.view.Surface
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Decoupled, non-blocking H.264/MP4 cache recorder driven by CameraX ImageAnalysis frames.
 * Runs hardware encoding on a dedicated background executor so live ML blur tracking and UI
 * VSync rendering never stall during video capture, and stores recordings strictly in app cache
 * until the user explicitly chooses to export.
 */
class InAppVideoRecorder(
    private val context: Context,
    private val onFailure: (Throwable) -> Unit
) {
    private val encodeExecutor = Executors.newSingleThreadExecutor()
    private val isRecording = AtomicBoolean(false)
    private val isStopping = AtomicBoolean(false)
    private val pendingBitmap = AtomicReference<Bitmap?>(null)

    private var encoder: MediaCodec? = null
    private var inputSurface: Surface? = null
    private var muxer: MediaMuxer? = null
    private var muxerStarted = false
    private var muxerTrackIndex = -1
    private var outputFile: File? = null
    private var encWidth = 0
    private var encHeight = 0
    private var encodedFrameCount = 0
    private var firstRawPtsUs = -1L
    private var lastMuxedPtsUs = -1L
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val bufferInfo = MediaCodec.BufferInfo()
    private val writeBufferInfo = MediaCodec.BufferInfo()

    fun start(): Boolean {
        if (!isRecording.compareAndSet(false, true)) return true
        isStopping.set(false)
        encodedFrameCount = 0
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
     * Enqueues a copy of [frameBitmap] for asynchronous H.264 encoding.
     * Drops superseded queued frames automatically if the hardware encoder is mid-frame so
     * CameraX capture and 2000 Hz tracking never stall.
     */
    fun submitFrame(frameBitmap: Bitmap) {
        if (!isRecording.get() || isStopping.get() || frameBitmap.isRecycled) return
        val copy = runCatching { frameBitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull() ?: return
        val previous = pendingBitmap.getAndSet(copy)
        previous?.recycle()
        encodeExecutor.execute {
            encodePendingFrame()
        }
    }

    private fun ensureEncoderInitialized(sampleW: Int, sampleH: Int): Boolean {
        if (encoder != null && inputSurface != null && muxer != null) return true
        val file = outputFile ?: return false
        return try {
            val maxSide = 720
            val srcMax = max(sampleW, sampleH).coerceAtLeast(1)
            val scale = if (srcMax > maxSide) maxSide.toFloat() / srcMax.toFloat() else 1f
            encWidth = (((sampleW * scale).roundToInt() / 16) * 16).coerceAtLeast(256)
            encHeight = (((sampleH * scale).roundToInt() / 16) * 16).coerceAtLeast(256)

            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, encWidth, encHeight).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, (encWidth * encHeight * 5).coerceIn(2_000_000, 6_000_000))
                setInteger(MediaFormat.KEY_FRAME_RATE, 30)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val surface = codec.createInputSurface()
            codec.start()

            if (file.exists()) file.delete()
            val mediaMuxer = MediaMuxer(file.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            encoder = codec
            inputSurface = surface
            muxer = mediaMuxer
            true
        } catch (t: Throwable) {
            releaseInternal(deleteOutput = true)
            isRecording.set(false)
            onFailure(t)
            false
        }
    }

    private fun encodePendingFrame() {
        val bmp = pendingBitmap.getAndSet(null) ?: return
        try {
            if (!isRecording.get() || isStopping.get() || bmp.isRecycled) return
            if (!ensureEncoderInitialized(bmp.width, bmp.height)) return
            val surface = inputSurface ?: return
            val canvas = surface.lockCanvas(null)
            try {
                canvas.drawBitmap(bmp, null, Rect(0, 0, encWidth, encHeight), paint)
            } finally {
                surface.unlockCanvasAndPost(canvas)
            }
            encodedFrameCount++
            drainEncoder(endOfStream = false)
        } catch (t: Throwable) {
            releaseInternal(deleteOutput = true)
            isRecording.set(false)
            onFailure(t)
        } finally {
            if (!bmp.isRecycled) bmp.recycle()
        }
    }

    private fun drainEncoder(endOfStream: Boolean) {
        val codec = encoder ?: return
        val mediaMuxer = muxer ?: return
        if (endOfStream) {
            runCatching { codec.signalEndOfInputStream() }
        }
        var loops = 0
        while (loops < 64) {
            loops++
            val outIndex = codec.dequeueOutputBuffer(bufferInfo, if (endOfStream) 10_000L else 0L)
            when {
                outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) break
                }
                outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxerStarted) {
                        muxerTrackIndex = mediaMuxer.addTrack(codec.outputFormat)
                        mediaMuxer.start()
                        muxerStarted = true
                    }
                }
                outIndex >= 0 -> {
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
                                normalizedPts = lastMuxedPtsUs + 16_667L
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

    fun stop(onFinished: (File?) -> Unit) {
        if (!isRecording.get() || !isStopping.compareAndSet(false, true)) {
            onFinished(null)
            return
        }
        encodeExecutor.execute {
            pendingBitmap.getAndSet(null)?.recycle()
            var finishedFile: File? = null
            try {
                if (encodedFrameCount > 0 && encoder != null) {
                    drainEncoder(endOfStream = true)
                }
                val out = outputFile
                val valid = muxerStarted && encodedFrameCount > 0 && out != null && out.exists() && out.length() > 1024L
                releaseInternal(deleteOutput = !valid)
                finishedFile = if (valid) out else null
            } catch (_: Throwable) {
                releaseInternal(deleteOutput = true)
                finishedFile = null
            } finally {
                isRecording.set(false)
                isStopping.set(false)
                onFinished(finishedFile)
            }
        }
    }

    fun abortAndRelease() {
        isRecording.set(false)
        isStopping.set(true)
        pendingBitmap.getAndSet(null)?.recycle()
        encodeExecutor.execute {
            releaseInternal(deleteOutput = true)
            encodeExecutor.shutdownNow()
        }
    }

    private fun releaseInternal(deleteOutput: Boolean) {
        runCatching { encoder?.stop() }
        runCatching { encoder?.release() }
        encoder = null
        runCatching { inputSurface?.release() }
        inputSurface = null
        if (muxerStarted) {
            runCatching { muxer?.stop() }
        }
        runCatching { muxer?.release() }
        muxer = null
        muxerStarted = false
        muxerTrackIndex = -1
        if (deleteOutput) {
            runCatching { outputFile?.delete() }
            outputFile = null
        }
    }
}
