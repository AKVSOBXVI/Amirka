package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import com.example.domain.model.toShared
import com.example.shared.SharedStrictFilterEngine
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

data class FacialDetailReport(
    val lowerFaceTextureContrast: Float,
    val lightingAsymmetry: Float,
    val sharpnessScore: Float,
    val detailQualityOk: Boolean,
    val lightingSkewed: Boolean,
    val lowerFaceMaleCueScore: Float,
    val detailBias: Float,
    val isLikelyJuvenileTexture: Boolean = false
)

object FacialDetailAnalyzer {
    private const val SIZE = 128

    fun analyze128x128Pixels(pixels: IntArray): FacialDetailReport {
        if (pixels.size < SIZE * SIZE) {
            return FacialDetailReport(
                lowerFaceTextureContrast = 0f,
                lightingAsymmetry = 0f,
                sharpnessScore = 10f,
                detailQualityOk = true,
                lightingSkewed = false,
                lowerFaceMaleCueScore = 0f,
                detailBias = 0f
            )
        }

        // 1. Bilateral cheek luminance asymmetry (left cheek vs right cheek)
        var leftSum = 0L
        var leftCount = 0
        var rightSum = 0L
        var rightCount = 0
        for (y in 46..78) {
            val row = y * SIZE
            for (x in 30..58) {
                leftSum += luma(pixels[row + x])
                leftCount++
            }
            for (x in 69..97) {
                rightSum += luma(pixels[row + x])
                rightCount++
            }
        }
        val leftMean = if (leftCount > 0) leftSum.toFloat() / leftCount else 128f
        val rightMean = if (rightCount > 0) rightSum.toFloat() / rightCount else 128f
        val lightingAsymmetry = (abs(leftMean - rightMean) / 255f).coerceIn(0f, 1f)

        // 2. Central sharpness via finite-difference gradient energy
        var gradSum = 0L
        var gradCount = 0
        for (y in 28..99 step 2) {
            val row = y * SIZE
            val nextRow = (y + 1) * SIZE
            for (x in 28..99 step 2) {
                val c = luma(pixels[row + x])
                val rx = luma(pixels[row + x + 1])
                val dy = luma(pixels[nextRow + x])
                gradSum += abs(c - rx) + abs(c - dy)
                gradCount++
            }
        }
        val sharpnessScore = if (gradCount > 0) gradSum.toFloat() / gradCount else 0f

        // 3. Upper cheek/forehead smooth reference texture vs lower jaw/chin/upper-lip micro-contrast
        var upperGradSum = 0L
        var upperLumaSum = 0L
        var upperCount = 0
        for (y in 34..54) {
            val row = y * SIZE
            for (x in 38..89) {
                val c = luma(pixels[row + x])
                val rx = luma(pixels[row + x + 1])
                val dx2 = luma(pixels[row + x + 2])
                upperGradSum += abs(c - rx) + abs(c - dx2) / 2
                upperLumaSum += c
                upperCount++
            }
        }
        val upperGradMean = if (upperCount > 0) upperGradSum.toFloat() / upperCount else 1f
        val upperLumaMean = if (upperCount > 0) upperLumaSum.toFloat() / upperCount else 128f

        var lowerGradSum = 0L
        var lowerLumaSum = 0L
        var lowerCount = 0
        for (y in 78..112) {
            val row = y * SIZE
            for (x in 40..87) {
                val c = luma(pixels[row + x])
                val rx = luma(pixels[row + x + 1])
                val dx2 = luma(pixels[row + x + 2])
                lowerGradSum += abs(c - rx) + abs(c - dx2) / 2
                lowerLumaSum += c
                lowerCount++
            }
        }
        val lowerGradMean = if (lowerCount > 0) lowerGradSum.toFloat() / lowerCount else 0f
        val lowerLumaMean = if (lowerCount > 0) lowerLumaSum.toFloat() / lowerCount else 128f

        val textureRatio = lowerGradMean / max(upperGradMean, 2.5f)
        val lowerDarkDrop = ((upperLumaMean - lowerLumaMean) / 255f).coerceIn(0f, 1f)
        val lowerFaceTextureContrast = (textureRatio * 0.45f + lowerDarkDrop * 1.4f).coerceIn(0f, 3f)

        val detailQualityOk = sharpnessScore >= 4.2f && lightingAsymmetry < 0.34f
        val lightingSkewed = lightingAsymmetry >= 0.24f

        // 4. Brow-ridge/eyebrow contrast & outer-jawline angularity (single-pass integer scan, zero allocations)
        var browLumaSum = 0L
        var browGradSum = 0L
        var browCount = 0
        for (y in 24..38 step 2) {
            val row = y * SIZE
            val nextRow = (y + 1) * SIZE
            for (x in 32..95 step 2) {
                val c = luma(pixels[row + x])
                val dy = luma(pixels[nextRow + x])
                browLumaSum += c
                browGradSum += abs(c - dy)
                browCount++
            }
        }
        val browLumaMean = if (browCount > 0) browLumaSum.toFloat() / browCount else upperLumaMean
        val browGradMean = if (browCount > 0) browGradSum.toFloat() / browCount else 0f
        val browRidgeDarkDrop = ((upperLumaMean - browLumaMean) / 255f).coerceIn(0f, 1f)
        val browMaleCue = if (!lightingSkewed && sharpnessScore >= 5.0f && browRidgeDarkDrop >= 0.085f && browGradMean >= 7.5f) {
            ((browRidgeDarkDrop - 0.06f) * 0.45f).coerceIn(0f, 0.07f)
        } else {
            0f
        }

        // Strong jaw/chin micro-contrast & darkening when sharp & evenly lit points toward stubble/beard texture.
        // Dampen under skewed lighting so hijab/chin shadows never masquerade as an explicit beard.
        val unskewedMaleCue = when {
            sharpnessScore < 4.5f -> 0f
            textureRatio >= 1.55f && lowerDarkDrop >= 0.08f ->
                ((textureRatio - 1.35f) * 0.45f + lowerDarkDrop * 1.8f).coerceIn(0f, 1f)
            textureRatio >= 1.38f && lowerGradMean >= 8.5f ->
                ((textureRatio - 1.30f) * 0.38f + lowerDarkDrop * 1.2f).coerceIn(0f, 0.75f)
            else -> 0f
        }
        val rawMaleCue = if (lightingSkewed) (unskewedMaleCue * 0.55f).coerceIn(0f, 1f) else unskewedMaleCue
        val detailBias = if (lightingSkewed) {
            (-rawMaleCue * 0.06f).coerceIn(-0.14f, 0.04f)
        } else if (rawMaleCue > 0.08f || browMaleCue > 0f) {
            (-(rawMaleCue * 0.14f + browMaleCue)).coerceIn(-0.18f, 0.04f)
        } else {
            0f
        }

        // Juvenile/child smoothness cue: very uniform smooth cheek & chin texture with zero stubble/jawline contrast
        val isLikelyJuvenileTexture = sharpnessScore >= 5.0f &&
            !lightingSkewed &&
            rawMaleCue < 0.05f &&
            textureRatio in 0.72f..1.16f &&
            lowerGradMean < 6.2f &&
            lowerDarkDrop < 0.045f

        return FacialDetailReport(
            lowerFaceTextureContrast = lowerFaceTextureContrast,
            lightingAsymmetry = lightingAsymmetry,
            sharpnessScore = sharpnessScore,
            detailQualityOk = detailQualityOk,
            lightingSkewed = lightingSkewed,
            lowerFaceMaleCueScore = rawMaleCue,
            detailBias = detailBias,
            isLikelyJuvenileTexture = isLikelyJuvenileTexture
        )
    }

    private fun luma(argb: Int): Int {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return (r * 30 + g * 59 + b * 11) / 100
    }
}

data class GenderPrediction(
    val gender: DetectedGender,
    val femaleConfidence: Float,
    val hasModelScore: Boolean = gender != DetectedGender.UNKNOWN || abs(femaleConfidence - 0.5f) > 0.001f,
    val viewsConsistent: Boolean = true,
    val detailQualityOk: Boolean = true,
    val lightingSkewed: Boolean = false,
    val lowerFaceMaleCueScore: Float = 0f,
    val isLikelyJuvenile: Boolean = false
) {
    val isAmbiguous: Boolean
        get() = !hasModelScore ||
            gender == DetectedGender.UNKNOWN ||
            !viewsConsistent ||
            femaleConfidence in 0.39f..0.61f ||
            (isLikelyJuvenile && femaleConfidence in 0.16f..0.84f) ||
            ((!detailQualityOk || lightingSkewed) && femaleConfidence in 0.25f..0.78f)

    fun matchesFilter(personFilter: PersonFilter): Boolean =
        SharedStrictFilterEngine.matchesFilter(
            gender = gender.toShared(),
            femaleConfidence = femaleConfidence,
            hasModelScore = hasModelScore,
            personFilter = personFilter.toShared()
        )
}

interface GenderClassifier : AutoCloseable {
    override fun close() {}
    suspend fun warmUp() {}
    suspend fun classifyFace(faceCrop: Bitmap, highScrutiny: Boolean = true): GenderPrediction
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

    override suspend fun classifyFace(faceCrop: Bitmap, highScrutiny: Boolean): GenderPrediction =
        withContext(litertDispatcher) {
            if (faceCrop.width < 12 || faceCrop.height < 12) {
                return@withContext GenderPrediction(DetectedGender.UNKNOWN, 0.5f, hasModelScore = false, detailQualityOk = false)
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
                val detailReport = FacialDetailAnalyzer.analyze128x128Pixels(pixelBuffer)
                var femaleProb = runInferenceForProb(model, floatInput) ?: return@withContext GenderPrediction(
                    DetectedGender.UNKNOWN,
                    0.5f,
                    hasModelScore = false
                )

                var hasScaleDisagreement = false
                if (highScrutiny || femaleProb in BORDERLINE_LOW..BORDERLINE_HIGH) {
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
                        val crossesZeroBoundary = (outerAvg >= 0.52f && innerAvg <= 0.46f) ||
                            (outerAvg <= 0.48f && innerAvg >= 0.54f)
                        val wideDisagreement = abs(outerAvg - innerAvg) >= 0.18f
                        if (crossesZeroBoundary || wideDisagreement) {
                            hasScaleDisagreement = true
                        }
                        (outerAvg * 0.34f + innerAvg * 0.66f + detailReport.detailBias).coerceIn(0f, 1f)
                    } else {
                        (outerAvg + detailReport.detailBias).coerceIn(0f, 1f)
                    }
                } else {
                    femaleProb = (femaleProb + detailReport.detailBias).coerceIn(0f, 1f)
                }

                // Young children/boys frequently produce borderline/inconsistent adult gender scores
                // when facial texture is uniformly smooth and free of adult jawline/stubble contrast.
                val likelyJuvenileFace = detailReport.isLikelyJuvenileTexture &&
                    (hasScaleDisagreement || femaleProb in 0.18f..0.82f)
                val gender = when {
                    likelyJuvenileFace && femaleProb in 0.16f..0.84f -> DetectedGender.UNKNOWN
                    hasScaleDisagreement && femaleProb in 0.26f..0.76f -> DetectedGender.UNKNOWN
                    highScrutiny && (!detailReport.detailQualityOk || detailReport.lightingSkewed) && femaleProb in 0.28f..0.78f ->
                        DetectedGender.UNKNOWN
                    femaleProb >= 0.64f -> DetectedGender.FEMALE
                    femaleProb <= 0.36f -> DetectedGender.MALE
                    else -> DetectedGender.UNKNOWN
                }
                GenderPrediction(
                    gender = gender,
                    femaleConfidence = femaleProb,
                    hasModelScore = true,
                    viewsConsistent = !hasScaleDisagreement,
                    detailQualityOk = detailReport.detailQualityOk,
                    lightingSkewed = detailReport.lightingSkewed,
                    lowerFaceMaleCueScore = detailReport.lowerFaceMaleCueScore,
                    isLikelyJuvenile = likelyJuvenileFace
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
        private const val BORDERLINE_LOW = 0.14f
        private const val BORDERLINE_HIGH = 0.90f
        private val BYTE_TO_NORM = FloatArray(256) { it / 255f }

        @Volatile
        private var sharedEnvironment: Environment? = null
    }
}
