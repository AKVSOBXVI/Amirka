package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import com.example.domain.model.DetectedFaceRegion
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.domain.model.StrictPersonFilterEngine
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.LiteRtException
import com.google.ai.edge.litert.TensorBuffer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max

data class GenderPrediction(
    val gender: DetectedGender,
    val femaleConfidence: Float,
    val hasModelScore: Boolean = gender != DetectedGender.UNKNOWN || abs(femaleConfidence - 0.5f) > 0.001f,
    val viewsConsistent: Boolean = true
) {
    val isAmbiguous: Boolean
        get() = !hasModelScore ||
            gender == DetectedGender.UNKNOWN ||
            !viewsConsistent ||
            femaleConfidence in 0.39f..0.61f

    fun matchesFilter(personFilter: PersonFilter): Boolean {
        if (!hasModelScore || gender == DetectedGender.UNKNOWN) return false
        val dummyRegion = DetectedFaceRegion(
            trackingId = null,
            bounds = RectF(),
            gender = gender,
            femaleConfidence = femaleConfidence
        )
        val resolved = StrictPersonFilterEngine.resolveStrictGender(dummyRegion)
        return when (personFilter) {
            PersonFilter.WOMEN_ONLY -> resolved == DetectedGender.FEMALE
            PersonFilter.MEN_ONLY -> resolved == DetectedGender.MALE
            PersonFilter.WOMEN_AND_MEN -> resolved == DetectedGender.FEMALE || resolved == DetectedGender.MALE
        }
    }
}

interface GenderClassifier : AutoCloseable {
    override fun close() {}
    suspend fun warmUp() {}
    suspend fun classifyFace(faceCrop: Bitmap): GenderPrediction
}

class LiteRtGenderClassifier(context: Context) : GenderClassifier {

    private val appContext = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "GhaddLiteRtGenderThread").apply { isDaemon = true }
    }
    private val litertDispatcher = executor.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + litertDispatcher)

    private var compiledModel: CompiledModel? = null
    private val inputs = mutableListOf<TensorBuffer>()
    private val outputs = mutableListOf<TensorBuffer>()
    private var initAttempted = false
    private var modelAvailable = false

    private val pixelBuffer = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
    private val floatInput = FloatArray(INPUT_ELEMS)
    private val reusableInputBitmap = Bitmap.createBitmap(INPUT_WIDTH, INPUT_HEIGHT, Bitmap.Config.ARGB_8888)
    private val reusableCanvas = Canvas(reusableInputBitmap)
    private val resizePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val dstRect = Rect(0, 0, INPUT_WIDTH, INPUT_HEIGHT)

    override suspend fun warmUp() {
        withContext(litertDispatcher) {
            if (!initAttempted) {
                initModelOnExecutor()
            }
        }
    }

    override suspend fun classifyFace(faceCrop: Bitmap): GenderPrediction =
        withContext(litertDispatcher) {
            if (faceCrop.width < 12 || faceCrop.height < 12) {
                return@withContext GenderPrediction(DetectedGender.UNKNOWN, 0.5f, hasModelScore = false)
            }
            if (!initAttempted) {
                initModelOnExecutor()
            }
            val model = compiledModel
            if (!modelAvailable || model == null || inputs.isEmpty() || outputs.isEmpty()) {
                return@withContext GenderPrediction(DetectedGender.UNKNOWN, 0.5f, hasModelScore = false)
            }

            try {
                preprocessFaceBitmap(faceCrop, floatInput)
                var femaleProb = runInferenceForProb(model, floatInput) ?: return@withContext GenderPrediction(
                    DetectedGender.UNKNOWN,
                    0.5f,
                    hasModelScore = false
                )

                var hasScaleDisagreement = false
                if (femaleProb in BORDERLINE_LOW..BORDERLINE_HIGH) {
                    val origProb = femaleProb
                    fillMirroredFromPixelBuffer(floatInput)
                    val mirroredProb = runInferenceForProb(model, floatInput)
                    fillCenterZoomFromPixelBuffer(floatInput)
                    val innerZoomProb = runInferenceForProb(model, floatInput)
                    fillMirroredCenterZoomFromPixelBuffer(floatInput)
                    val innerMirrorProb = runInferenceForProb(model, floatInput)

                    val outerAvg = if (mirroredProb != null) (origProb + mirroredProb) * 0.5f else origProb
                    val innerAvg = when {
                        innerZoomProb != null && innerMirrorProb != null -> (innerZoomProb + innerMirrorProb) * 0.5f
                        innerZoomProb != null -> innerZoomProb
                        innerMirrorProb != null -> innerMirrorProb
                        else -> null
                    }
                    femaleProb = if (innerAvg != null) {
                        if ((outerAvg > 0.54f && innerAvg < 0.46f) || (outerAvg < 0.46f && innerAvg > 0.54f)) {
                            hasScaleDisagreement = true
                        }
                        (outerAvg * 0.48f + innerAvg * 0.52f).coerceIn(0f, 1f)
                    } else {
                        outerAvg.coerceIn(0f, 1f)
                    }
                }

                val gender = when {
                    hasScaleDisagreement && femaleProb in 0.34f..0.66f -> DetectedGender.UNKNOWN
                    femaleProb >= 0.62f -> DetectedGender.FEMALE
                    femaleProb <= 0.38f -> DetectedGender.MALE
                    else -> DetectedGender.UNKNOWN
                }
                GenderPrediction(
                    gender = gender,
                    femaleConfidence = femaleProb,
                    hasModelScore = true,
                    viewsConsistent = !hasScaleDisagreement
                )
            } catch (_: Throwable) {
                GenderPrediction(DetectedGender.UNKNOWN, 0.5f, hasModelScore = false)
            }
        }

    private fun runInferenceForProb(model: CompiledModel, inputData: FloatArray): Float? {
        inputs[0].writeFloat(inputData)
        model.run(inputs, outputs)
        val rawScores = outputs[0].readFloat()
        if (rawScores.size < 2) return null
        val rawMale = rawScores[0]
        val rawFemale = rawScores[1]
        val rawSum = rawMale + rawFemale
        return if (
            rawMale in 0f..1.05f &&
            rawFemale in 0f..1.05f &&
            abs(rawSum - 1f) < 0.15f &&
            rawSum > 1e-5f
        ) {
            (rawFemale / rawSum).coerceIn(0f, 1f)
        } else {
            val m = max(rawMale, rawFemale)
            val expMale = exp((rawMale - m).toDouble()).toFloat()
            val expFemale = exp((rawFemale - m).toDouble()).toFloat()
            val expSum = expMale + expFemale
            if (expSum > 1e-6f) (expFemale / expSum).coerceIn(0f, 1f) else 0.5f
        }
    }

    private fun initModelOnExecutor() {
        initAttempted = true
        try {
            val modelFile = stageModelAsset(appContext, MODEL_ASSET_NAME, MODEL_VERSION)
            val env = sharedEnvironment ?: Environment.create().also { sharedEnvironment = it }

            val loaded = try {
                createAndWarmUp(
                    modelFile = modelFile,
                    accelerator = Accelerator.GPU,
                    env = env
                )
            } catch (_: LiteRtException) {
                createAndWarmUp(
                    modelFile = modelFile,
                    accelerator = Accelerator.CPU,
                    env = env
                )
            }

            compiledModel = loaded
            modelAvailable = loaded != null
        } catch (_: Throwable) {
            closeBuffersAndModel()
            modelAvailable = false
        }
    }

    private fun createAndWarmUp(
        modelFile: File,
        accelerator: Accelerator,
        env: Environment
    ): CompiledModel? {
        val options = CompiledModel.Options(accelerator).apply {
            if (accelerator == Accelerator.CPU) {
                val prefix = "$MODEL_ASSET_NAME-"
                val cache = File(appContext.codeCacheDir, "$prefix$MODEL_VERSION.xnnpack_cache")
                appContext.codeCacheDir.listFiles()?.forEach { file ->
                    if (file.name.startsWith(prefix) && file.name.endsWith(".xnnpack_cache") && file != cache) {
                        file.delete()
                    }
                }
                cpuOptions = CompiledModel.CpuOptions(
                    numThreads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
                    xnnPackFlags = 0x23,
                    xnnPackWeightCachePath = cache.path
                )
            }
        }

        val model = CompiledModel.create(modelFile.path, options, env)
        return try {
            inputs.clear()
            outputs.clear()
            inputs += model.createInputBuffers()
            outputs += model.createOutputBuffers()
            if (inputs.isNotEmpty() && outputs.isNotEmpty()) {
                inputs[0].writeFloat(FloatArray(INPUT_ELEMS))
                model.run(inputs, outputs)
                outputs[0].readFloat()
            }
            model
        } catch (t: Throwable) {
            closeBuffersAndModel(model)
            throw t
        }
    }

    private fun preprocessFaceBitmap(source: Bitmap, out: FloatArray) {
        reusableCanvas.drawColor(Color.rgb(128, 128, 128))
        reusableCanvas.drawBitmap(source, null, dstRect, resizePaint)
        reusableInputBitmap.getPixels(pixelBuffer, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
        var outIdx = 0
        for (i in pixelBuffer.indices) {
            val p = pixelBuffer[i]
            out[outIdx++] = BYTE_TO_NORM[(p ushr 16) and 0xFF]
            out[outIdx++] = BYTE_TO_NORM[(p ushr 8) and 0xFF]
            out[outIdx++] = BYTE_TO_NORM[p and 0xFF]
        }
    }

    private fun fillMirroredFromPixelBuffer(out: FloatArray) {
        var outIdx = 0
        for (y in 0 until INPUT_HEIGHT) {
            val rowStart = y * INPUT_WIDTH
            for (x in INPUT_WIDTH - 1 downTo 0) {
                val p = pixelBuffer[rowStart + x]
                out[outIdx++] = BYTE_TO_NORM[(p ushr 16) and 0xFF]
                out[outIdx++] = BYTE_TO_NORM[(p ushr 8) and 0xFF]
                out[outIdx++] = BYTE_TO_NORM[p and 0xFF]
            }
        }
    }

    private fun fillCenterZoomFromPixelBuffer(out: FloatArray) {
        val minCoord = 0.13f * (INPUT_WIDTH - 1)
        val span = 0.74f * (INPUT_WIDTH - 1)
        val step = span / (INPUT_WIDTH - 1)
        var outIdx = 0
        for (y in 0 until INPUT_HEIGHT) {
            val srcY = (minCoord + y * step).toInt().coerceIn(0, INPUT_HEIGHT - 1)
            val rowStart = srcY * INPUT_WIDTH
            for (x in 0 until INPUT_WIDTH) {
                val srcX = (minCoord + x * step).toInt().coerceIn(0, INPUT_WIDTH - 1)
                val p = pixelBuffer[rowStart + srcX]
                out[outIdx++] = BYTE_TO_NORM[(p ushr 16) and 0xFF]
                out[outIdx++] = BYTE_TO_NORM[(p ushr 8) and 0xFF]
                out[outIdx++] = BYTE_TO_NORM[p and 0xFF]
            }
        }
    }

    private fun fillMirroredCenterZoomFromPixelBuffer(out: FloatArray) {
        val minCoord = 0.13f * (INPUT_WIDTH - 1)
        val span = 0.74f * (INPUT_WIDTH - 1)
        val step = span / (INPUT_WIDTH - 1)
        var outIdx = 0
        for (y in 0 until INPUT_HEIGHT) {
            val srcY = (minCoord + y * step).toInt().coerceIn(0, INPUT_HEIGHT - 1)
            val rowStart = srcY * INPUT_WIDTH
            for (x in INPUT_WIDTH - 1 downTo 0) {
                val srcX = (minCoord + x * step).toInt().coerceIn(0, INPUT_WIDTH - 1)
                val p = pixelBuffer[rowStart + srcX]
                out[outIdx++] = BYTE_TO_NORM[(p ushr 16) and 0xFF]
                out[outIdx++] = BYTE_TO_NORM[(p ushr 8) and 0xFF]
                out[outIdx++] = BYTE_TO_NORM[p and 0xFF]
            }
        }
    }

    private fun stageModelAsset(context: Context, assetName: String, version: String): File {
        val dir = context.noBackupFilesDir ?: context.filesDir
        return File(dir, "$version-$assetName").also { file ->
            if (!file.isFile || file.length() == 0L) {
                dir.listFiles()?.forEach { existing ->
                    if (existing.name.endsWith("-$assetName")) {
                        existing.delete()
                    }
                }
                val tmp = File("${file.path}.tmp")
                context.assets.open(assetName).use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output) }
                }
                check(tmp.renameTo(file))
            }
        }
    }

    private fun closeBuffersAndModel(extraModel: CompiledModel? = null) {
        inputs.forEach { runCatching { it.close() } }
        outputs.forEach { runCatching { it.close() } }
        inputs.clear()
        outputs.clear()
        runCatching { (extraModel ?: compiledModel)?.close() }
        if (extraModel == null) compiledModel = null
    }

    override fun close() {
        runCatching {
            executor.execute {
                closeBuffersAndModel()
                if (!reusableInputBitmap.isRecycled) {
                    reusableInputBitmap.recycle()
                }
            }
        }
        scope.cancel()
        runCatching { executor.shutdown() }
    }

    companion object {
        private const val MODEL_ASSET_NAME = "model_gender_q.tflite"
        private const val MODEL_VERSION = "v1"
        private const val INPUT_WIDTH = 128
        private const val INPUT_HEIGHT = 128
        private const val INPUT_ELEMS = INPUT_WIDTH * INPUT_HEIGHT * 3
        private const val BORDERLINE_LOW = 0.12f
        private const val BORDERLINE_HIGH = 0.88f
        private val BYTE_TO_NORM = FloatArray(256) { it / 255f }

        @Volatile
        private var sharedEnvironment: Environment? = null
    }
}
