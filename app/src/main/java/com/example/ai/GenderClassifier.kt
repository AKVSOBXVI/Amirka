package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.exp

data class GenderPrediction(
    val femaleConfidence: Float,
    val maleConfidence: Float,
    val hasModelScore: Boolean,
    val lowerFaceMaleCueScore: Float = 0f,
    val shadowLikely: Boolean = false
)

enum class InputNormalizationMode {
    ZERO_TO_ONE,
    MINUS_ONE_TO_ONE
}

interface GenderClassifier {
    suspend fun classifyFace(faceBitmap: Bitmap, highScrutiny: Boolean = false): GenderPrediction
    fun close()
}

/**
 * On-device LiteRT gender classifier loading bundled `model_gender_q.tflite`.
 * Normalizes RGB channels and keeps output order `[index 0 = male, index 1 = female]`.
 */
class LiteRtGenderClassifier(
    private val context: Context,
    private val modelAssetName: String = "model_gender_q.tflite",
    private val normalizationMode: InputNormalizationMode = InputNormalizationMode.ZERO_TO_ONE
) : GenderClassifier {

    private var interpreter: Interpreter? = null
    private var inputSize: Int = 128
    private var initialized = false

    @Synchronized
    private fun ensureInitialized() {
        if (initialized) return
        initialized = true
        runCatching {
            val afd = context.assets.openFd(modelAssetName)
            val buffer = FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
            val interp = try {
                val accelOptions = Interpreter.Options().apply {
                    numThreads = 2
                    setUseXNNPACK(true)
                    setCancellable(true)
                }
                Interpreter(buffer, accelOptions)
            } catch (_: Throwable) {
                val cpuOptions = Interpreter.Options().apply { numThreads = 2 }
                Interpreter(buffer, cpuOptions)
            }
            val shape = interp.getInputTensor(0).shape()
            if (shape.size >= 3 && shape[1] in 64..512) {
                inputSize = shape[1]
            }
            interpreter = interp
        }
    }

    override suspend fun classifyFace(faceBitmap: Bitmap, highScrutiny: Boolean): GenderPrediction {
        ensureInitialized()
        val detailScaled = if (faceBitmap.width == 128 && faceBitmap.height == 128) {
            faceBitmap
        } else {
            runCatching { Bitmap.createScaledBitmap(faceBitmap, 128, 128, true) }.getOrNull()
        }
        val detail = if (detailScaled != null) {
            try {
                val px = IntArray(128 * 128)
                detailScaled.getPixels(px, 0, 128, 0, 0, 128, 128)
                FacialDetailAnalyzer.analyze128x128Pixels(px)
            } finally {
                if (detailScaled !== faceBitmap && !detailScaled.isRecycled) detailScaled.recycle()
            }
        } else {
            FacialDetailReport(0f, lightingSkewed = false, shadowLikely = false)
        }

        val interp = interpreter ?: return GenderPrediction(
            femaleConfidence = 0.5f,
            maleConfidence = 0.5f,
            hasModelScore = false,
            lowerFaceMaleCueScore = detail.lowerFaceMaleCueScore,
            shadowLikely = detail.shadowLikely
        )

        return try {
            val scaled = if (faceBitmap.width == inputSize && faceBitmap.height == inputSize) {
                faceBitmap
            } else {
                Bitmap.createScaledBitmap(faceBitmap, inputSize, inputSize, true)
            }
            try {
                val inputBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
                    .order(ByteOrder.nativeOrder())
                val pixels = IntArray(inputSize * inputSize)
                scaled.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
                for (p in pixels) {
                    val r = Color.red(p) / 255f
                    val g = Color.green(p) / 255f
                    val b = Color.blue(p) / 255f
                    if (normalizationMode == InputNormalizationMode.MINUS_ONE_TO_ONE) {
                        inputBuffer.putFloat(r * 2f - 1f)
                        inputBuffer.putFloat(g * 2f - 1f)
                        inputBuffer.putFloat(b * 2f - 1f)
                    } else {
                        inputBuffer.putFloat(r)
                        inputBuffer.putFloat(g)
                        inputBuffer.putFloat(b)
                    }
                }
                inputBuffer.rewind()

                val output = Array(1) { FloatArray(2) }
                synchronized(this) {
                    interp.run(inputBuffer, output)
                }
                val (maleProb, femaleProb) = normalizeTwoClassOutput(output[0])
                GenderPrediction(
                    femaleConfidence = femaleProb,
                    maleConfidence = maleProb,
                    hasModelScore = true,
                    lowerFaceMaleCueScore = detail.lowerFaceMaleCueScore,
                    shadowLikely = detail.shadowLikely
                )
            } finally {
                if (scaled !== faceBitmap && !scaled.isRecycled) scaled.recycle()
            }
        } catch (_: Throwable) {
            GenderPrediction(
                femaleConfidence = 0.5f,
                maleConfidence = 0.5f,
                hasModelScore = false,
                lowerFaceMaleCueScore = detail.lowerFaceMaleCueScore,
                shadowLikely = detail.shadowLikely
            )
        }
    }

    override fun close() {
        runCatching { interpreter?.close() }
        interpreter = null
    }

    companion object {
        fun normalizeTwoClassOutput(raw: FloatArray): Pair<Float, Float> {
            if (raw.size < 2 || !raw[0].isFinite() || !raw[1].isFinite()) return 0.5f to 0.5f
            val a = raw[0]
            val b = raw[1]
            val sum = a + b
            return if (a in 0f..1f && b in 0f..1f && abs(sum - 1f) <= 0.05f) {
                a.coerceIn(0f, 1f) to b.coerceIn(0f, 1f)
            } else {
                val m = maxOf(a, b)
                val ea = exp((a - m).toDouble())
                val eb = exp((b - m).toDouble())
                val denom = (ea + eb).coerceAtLeast(1e-8)
                (ea / denom).toFloat().coerceIn(0f, 1f) to (eb / denom).toFloat().coerceIn(0f, 1f)
            }
        }
    }
}
