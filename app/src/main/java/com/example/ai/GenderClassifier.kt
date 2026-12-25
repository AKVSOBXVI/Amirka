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
import org.json.JSONObject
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
    val isLikelyJuvenileTexture: Boolean = false,
    val shadowLikely: Boolean = false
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

        // 3. Upper cheek/forehead smooth reference texture & high-frequency micro-texture (1-px Laplacian)
        var upperGradSum = 0L
        var upperMicroSum = 0L
        var upperLumaSum = 0L
        var upperCount = 0
        for (y in 34..54) {
            val row = y * SIZE
            for (x in 38..89) {
                val c = luma(pixels[row + x])
                val lx = luma(pixels[row + x - 1])
                val rx = luma(pixels[row + x + 1])
                val dx2 = luma(pixels[row + x + 2])
                upperGradSum += abs(c - rx) + abs(c - dx2) / 2
                upperMicroSum += abs(2 * c - lx - rx)
                upperLumaSum += c
                upperCount++
            }
        }
        val upperGradMean = if (upperCount > 0) upperGradSum.toFloat() / upperCount else 1f
        val upperMicroMean = if (upperCount > 0) upperMicroSum.toFloat() / upperCount else 1f
        val upperLumaMean = if (upperCount > 0) upperLumaSum.toFloat() / upperCount else 128f

        // Lower jaw/chin + bilateral symmetry & high-frequency hair-stroke energy (separates hair from smooth shadow)
        var lowerGradSum = 0L
        var lowerMicroSum = 0L
        var lowerLumaSum = 0L
        var lowerLeftLuma = 0L
        var lowerRightLuma = 0L
        var lowerLeftCount = 0
        var lowerRightCount = 0
        var lowerCount = 0
        for (y in 78..112) {
            val row = y * SIZE
            for (x in 40..87) {
                val c = luma(pixels[row + x])
                val lx = luma(pixels[row + x - 1])
                val rx = luma(pixels[row + x + 1])
                val dx2 = luma(pixels[row + x + 2])
                lowerGradSum += abs(c - rx) + abs(c - dx2) / 2
                lowerMicroSum += abs(2 * c - lx - rx)
                lowerLumaSum += c
                lowerCount++
                if (x < 64) {
                    lowerLeftLuma += c
                    lowerLeftCount++
                } else {
                    lowerRightLuma += c
                    lowerRightCount++
                }
            }
        }
        val lowerGradMean = if (lowerCount > 0) lowerGradSum.toFloat() / lowerCount else 0f
        val lowerMicroMean = if (lowerCount > 0) lowerMicroSum.toFloat() / lowerCount else 0f
        val lowerLumaMean = if (lowerCount > 0) lowerLumaSum.toFloat() / lowerCount else 128f
        val lowerLeftMean = if (lowerLeftCount > 0) lowerLeftLuma.toFloat() / lowerLeftCount else lowerLumaMean
        val lowerRightMean = if (lowerRightCount > 0) lowerRightLuma.toFloat() / lowerRightCount else lowerLumaMean
        val jawAsymmetry = (abs(lowerLeftMean - lowerRightMean) / 255f).coerceIn(0f, 1f)

        // Upper-lip mustache zone (distinguishes mustache stubble from under-chin vertical shadows)
        var lipMicroSum = 0L
        var lipLumaSum = 0L
        var lipCount = 0
        for (y in 70..84) {
            val row = y * SIZE
            for (x in 48..79) {
                val c = luma(pixels[row + x])
                val lx = luma(pixels[row + x - 1])
                val rx = luma(pixels[row + x + 1])
                lipMicroSum += abs(2 * c - lx - rx)
                lipLumaSum += c
                lipCount++
            }
        }
        val lipMicroMean = if (lipCount > 0) lipMicroSum.toFloat() / lipCount else 0f
        val lipLumaMean = if (lipCount > 0) lipLumaSum.toFloat() / lipCount else upperLumaMean
        val lipMicroRatio = lipMicroMean / max(upperMicroMean, 2.0f)
        val lipDarkDrop = ((upperLumaMean - lipLumaMean) / 255f).coerceIn(0f, 1f)

        val textureRatio = lowerGradMean / max(upperGradMean, 2.5f)
        val microTextureRatio = lowerMicroMean / max(upperMicroMean, 2.0f)
        val lowerDarkDrop = ((upperLumaMean - lowerLumaMean) / 255f).coerceIn(0f, 1f)
        val lowerFaceTextureContrast = (textureRatio * 0.45f + lowerDarkDrop * 1.4f).coerceIn(0f, 3f)

        val detailQualityOk = sharpnessScore >= 4.2f && lightingAsymmetry < 0.34f
        val lightingSkewed = lightingAsymmetry >= 0.24f || jawAsymmetry >= 0.22f

        // Overhead/chin shadow signature: noticeable darkening WITHOUT dense hair-stroke micro-texture.
        val shadowLikely = (lowerDarkDrop >= 0.075f && microTextureRatio < 1.28f && lipMicroRatio < 1.28f) ||
            (lightingAsymmetry >= 0.24f && microTextureRatio < 1.38f)

        // Real facial hair (beard/mustache/stubble) requires high-frequency micro-texture relative to upper cheeks,
        // never smooth lighting shadows alone. Clean-shaven faces yield 0f with ZERO female bias.
        val mustacheBonus = if (!shadowLikely && lipMicroRatio >= 1.38f && lipDarkDrop >= 0.05f) {
            ((lipMicroRatio - 1.28f) * 0.22f).coerceIn(0f, 0.20f)
        } else {
            0f
        }
        val unskewedMaleCue = when {
            sharpnessScore < 4.5f || shadowLikely -> 0f
            textureRatio >= 1.55f && microTextureRatio >= 1.36f && lowerDarkDrop >= 0.08f ->
                ((textureRatio - 1.35f) * 0.42f + lowerDarkDrop * 1.6f + mustacheBonus).coerceIn(0f, 1f)
            textureRatio >= 1.38f && microTextureRatio >= 1.30f && lowerGradMean >= 8.5f ->
                ((textureRatio - 1.30f) * 0.36f + lowerDarkDrop * 1.1f + mustacheBonus).coerceIn(0f, 0.78f)
            lipMicroRatio >= 1.60f && lipDarkDrop >= 0.08f && lowerMicroMean >= 6.0f ->
                (0.32f + mustacheBonus).coerceIn(0f, 0.52f)
            else -> 0f
        }
        val rawMaleCue = if (lightingSkewed) (unskewedMaleCue * 0.50f).coerceIn(0f, 1f) else unskewedMaleCue
        // Strict probabilistic cap: facial hair is a supporting cue only (never decides gender alone),
        // and absence of facial hair contributes 0f (never treated as evidence of female appearance).
        val detailBias = if (lightingSkewed || shadowLikely) {
            (-rawMaleCue * 0.05f).coerceIn(-0.12f, 0f)
        } else if (rawMaleCue > 0.08f) {
            (-rawMaleCue * 0.14f).coerceIn(-0.14f, 0f)
        } else {
            0f
        }

        // Juvenile/child smoothness cue: very uniform smooth cheek & chin texture with zero stubble/jawline contrast
        val isLikelyJuvenileTexture = sharpnessScore >= 5.0f &&
            !lightingSkewed &&
            !shadowLikely &&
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
            isLikelyJuvenileTexture = isLikelyJuvenileTexture,
            shadowLikely = shadowLikely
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

enum class InputNormalizationMode {
    ZERO_TO_ONE,
    MINUS_ONE_TO_ONE
}

data class GenderModelCalibration(
    val inputSize: Int = 128,
    val normalization: InputNormalizationMode = InputNormalizationMode.ZERO_TO_ONE,
    val temperature: Float = 1.0f,
    val maleIndex: Int = LiteRtGenderClassifier.MALE_OUTPUT_INDEX,
    val femaleIndex: Int = LiteRtGenderClassifier.FEMALE_OUTPUT_INDEX,
    val femaleDecisionThreshold: Float = 0.56f,
    val channelOrder: String = "RGB"
)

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
    @Volatile
    var activeAcceleratorName: String = "UNINITIALIZED"
        private set
    @Volatile
    var activeCalibration: GenderModelCalibration = GenderModelCalibration()
        private set

    private var activeInputSize: Int = DEFAULT_INPUT_SIZE
    private var pixelBuffer = IntArray(DEFAULT_INPUT_SIZE * DEFAULT_INPUT_SIZE)
    private var floatInput = FloatArray(DEFAULT_INPUT_SIZE * DEFAULT_INPUT_SIZE * 3)
    private var reusableInputBitmap = Bitmap.createBitmap(DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE, Bitmap.Config.ARGB_8888)
    private var reusableCanvas = Canvas(reusableInputBitmap)
    private val resizePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private var dstRect = Rect(0, 0, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
    private var activeNormLut: FloatArray = BYTE_TO_NORM_0_1
    private val detail128Buffer = IntArray(DETAIL_ANALYSIS_SIZE * DETAIL_ANALYSIS_SIZE)
    private val detail128Bitmap by lazy {
        Bitmap.createBitmap(DETAIL_ANALYSIS_SIZE, DETAIL_ANALYSIS_SIZE, Bitmap.Config.ARGB_8888)
    }
    private val detail128Canvas by lazy { Canvas(detail128Bitmap) }
    private val detail128Rect = Rect(0, 0, DETAIL_ANALYSIS_SIZE, DETAIL_ANALYSIS_SIZE)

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
                val detailPixels = if (activeInputSize == DETAIL_ANALYSIS_SIZE) {
                    pixelBuffer
                } else {
                    detail128Canvas.drawColor(Color.rgb(128, 128, 128))
                    detail128Canvas.drawBitmap(faceCrop, null, detail128Rect, resizePaint)
                    detail128Bitmap.getPixels(
                        detail128Buffer,
                        0,
                        DETAIL_ANALYSIS_SIZE,
                        0,
                        0,
                        DETAIL_ANALYSIS_SIZE,
                        DETAIL_ANALYSIS_SIZE
                    )
                    detail128Buffer
                }
                val detailReport = FacialDetailAnalyzer.analyze128x128Pixels(detailPixels)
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
                // Never flag a clear adult female (>= 0.63f) as juvenile solely due to smooth close-up skin.
                val likelyJuvenileFace = detailReport.isLikelyJuvenileTexture &&
                    femaleProb in 0.18f..0.62f &&
                    (hasScaleDisagreement || femaleProb in 0.22f..0.58f)
                val gender = when {
                    likelyJuvenileFace && femaleProb in 0.18f..0.62f -> DetectedGender.UNKNOWN
                    hasScaleDisagreement && femaleProb in 0.28f..0.62f -> DetectedGender.UNKNOWN
                    highScrutiny && (!detailReport.detailQualityOk || detailReport.lightingSkewed) && femaleProb in 0.28f..0.62f ->
                        DetectedGender.UNKNOWN
                    femaleProb >= 0.62f -> DetectedGender.FEMALE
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
        val cal = activeCalibration
        return applyTemperatureScaling(
            rawScores = rawScores,
            temperature = cal.temperature,
            maleIndex = cal.maleIndex,
            femaleIndex = cal.femaleIndex
        )?.second
    }

    private fun initModelOnExecutor() {
        initAttempted = true
        try {
            loadOptionalCalibrationAsset()
            val modelFile = stageModelAsset(appContext, MODEL_ASSET_NAME, MODEL_VERSION)
            val env = sharedEnvironment ?: Environment.create().also { sharedEnvironment = it }

            var selectedAccel = "UNAVAILABLE"
            val loaded = try {
                createAndWarmUp(
                    modelFile = modelFile,
                    accelerator = Accelerator.GPU,
                    env = env
                )?.also { selectedAccel = "GPU" }
            } catch (_: LiteRtException) {
                createAndWarmUp(
                    modelFile = modelFile,
                    accelerator = Accelerator.CPU,
                    env = env
                )?.also { selectedAccel = "CPU-XNNPACK" }
            }

            compiledModel = loaded
            modelAvailable = loaded != null
            activeAcceleratorName = if (loaded != null) selectedAccel else "UNAVAILABLE"
        } catch (_: Throwable) {
            closeBuffersAndModel()
            modelAvailable = false
            activeAcceleratorName = "UNAVAILABLE"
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
                inputs[0].writeFloat(FloatArray(activeInputSize * activeInputSize * 3))
                model.run(inputs, outputs)
                outputs[0].readFloat()
            }
            model
        } catch (t: Throwable) {
            closeBuffersAndModel(model)
            throw t
        }
    }

    private fun loadOptionalCalibrationAsset() {
        val parsed = runCatching {
            appContext.assets.open(CALIBRATION_ASSET_NAME).bufferedReader().use { it.readText() }
        }.getOrNull()?.let { parseCalibrationJson(it) } ?: return
        activeCalibration = parsed
        activeNormLut = when (parsed.normalization) {
            InputNormalizationMode.ZERO_TO_ONE -> BYTE_TO_NORM_0_1
            InputNormalizationMode.MINUS_ONE_TO_ONE -> BYTE_TO_NORM_M1_1
        }
        if (parsed.inputSize != activeInputSize) {
            val prev = reusableInputBitmap
            activeInputSize = parsed.inputSize
            pixelBuffer = IntArray(activeInputSize * activeInputSize)
            floatInput = FloatArray(activeInputSize * activeInputSize * 3)
            reusableInputBitmap = Bitmap.createBitmap(activeInputSize, activeInputSize, Bitmap.Config.ARGB_8888)
            reusableCanvas = Canvas(reusableInputBitmap)
            dstRect = Rect(0, 0, activeInputSize, activeInputSize)
            if (!prev.isRecycled) prev.recycle()
        }
    }

    private fun preprocessFaceBitmap(source: Bitmap, out: FloatArray) {
        reusableCanvas.drawColor(Color.rgb(128, 128, 128))
        reusableCanvas.drawBitmap(source, null, dstRect, resizePaint)
        reusableInputBitmap.getPixels(pixelBuffer, 0, activeInputSize, 0, 0, activeInputSize, activeInputSize)
        val lut = activeNormLut
        var outIdx = 0
        for (i in pixelBuffer.indices) {
            val p = pixelBuffer[i]
            out[outIdx++] = lut[(p ushr 16) and 0xFF]
            out[outIdx++] = lut[(p ushr 8) and 0xFF]
            out[outIdx++] = lut[p and 0xFF]
        }
    }

    private fun fillMirroredFromPixelBuffer(out: FloatArray) {
        val lut = activeNormLut
        val size = activeInputSize
        var outIdx = 0
        for (y in 0 until size) {
            val rowStart = y * size
            for (x in size - 1 downTo 0) {
                val p = pixelBuffer[rowStart + x]
                out[outIdx++] = lut[(p ushr 16) and 0xFF]
                out[outIdx++] = lut[(p ushr 8) and 0xFF]
                out[outIdx++] = lut[p and 0xFF]
            }
        }
    }

    private fun fillCenterZoomFromPixelBuffer(out: FloatArray) {
        val lut = activeNormLut
        val size = activeInputSize
        val minCoord = 0.13f * (size - 1)
        val span = 0.74f * (size - 1)
        val step = span / (size - 1)
        var outIdx = 0
        for (y in 0 until size) {
            val srcY = (minCoord + y * step).toInt().coerceIn(0, size - 1)
            val rowStart = srcY * size
            for (x in 0 until size) {
                val srcX = (minCoord + x * step).toInt().coerceIn(0, size - 1)
                val p = pixelBuffer[rowStart + srcX]
                out[outIdx++] = lut[(p ushr 16) and 0xFF]
                out[outIdx++] = lut[(p ushr 8) and 0xFF]
                out[outIdx++] = lut[p and 0xFF]
            }
        }
    }

    private fun fillMirroredCenterZoomFromPixelBuffer(out: FloatArray) {
        val lut = activeNormLut
        val size = activeInputSize
        val minCoord = 0.13f * (size - 1)
        val span = 0.74f * (size - 1)
        val step = span / (size - 1)
        var outIdx = 0
        for (y in 0 until size) {
            val srcY = (minCoord + y * step).toInt().coerceIn(0, size - 1)
            val rowStart = srcY * size
            for (x in size - 1 downTo 0) {
                val srcX = (minCoord + x * step).toInt().coerceIn(0, size - 1)
                val p = pixelBuffer[rowStart + srcX]
                out[outIdx++] = lut[(p ushr 16) and 0xFF]
                out[outIdx++] = lut[(p ushr 8) and 0xFF]
                out[outIdx++] = lut[p and 0xFF]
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
        private const val CALIBRATION_ASSET_NAME = "model_gender_calibration.json"
        private const val MODEL_VERSION = "v1"
        private const val DEFAULT_INPUT_SIZE = 128
        private const val DETAIL_ANALYSIS_SIZE = 128
        const val MALE_OUTPUT_INDEX = 0
        const val FEMALE_OUTPUT_INDEX = 1

        fun normalizeChannel(value: Int, mode: InputNormalizationMode): Float {
            val v = value.coerceIn(0, 255)
            return when (mode) {
                InputNormalizationMode.ZERO_TO_ONE -> v / 255f
                InputNormalizationMode.MINUS_ONE_TO_ONE -> (v / 127.5f) - 1f
            }
        }

        /**
         * Normalizes raw 2-class output logits/probabilities from `model_gender_q.tflite`
         * (`index 0 = male`, `index 1 = female`). Returns `(maleProb, femaleProb)` guaranteed
         * to sum to `1.0f` without inverting indices.
         */
        fun normalizeTwoClassOutput(rawScores: FloatArray): Pair<Float, Float>? =
            applyTemperatureScaling(
                rawScores = rawScores,
                temperature = 1.0f,
                maleIndex = MALE_OUTPUT_INDEX,
                femaleIndex = FEMALE_OUTPUT_INDEX
            )

        /**
         * Applies temperature scaling (`z / T`) to raw 2-class logits/probabilities and returns
         * normalized `(maleProb, femaleProb)` guaranteed finite and summing to `1.0f`.
         * For already-normalized probabilities when `T != 1.0f`, transforms via log-probability
         * before scaling so calibration remains mathematically consistent.
         */
        fun applyTemperatureScaling(
            rawScores: FloatArray,
            temperature: Float = 1.0f,
            maleIndex: Int = MALE_OUTPUT_INDEX,
            femaleIndex: Int = FEMALE_OUTPUT_INDEX
        ): Pair<Float, Float>? {
            if (maleIndex == femaleIndex || maleIndex < 0 || femaleIndex < 0) return null
            val maxIdx = max(maleIndex, femaleIndex)
            if (rawScores.size <= maxIdx) return null
            val rawMale = rawScores[maleIndex]
            val rawFemale = rawScores[femaleIndex]
            if (!rawMale.isFinite() || !rawFemale.isFinite() || !temperature.isFinite() || temperature <= 0f) {
                return null
            }
            val safeT = temperature.coerceIn(0.1f, 10.0f)
            val rawSum = rawMale + rawFemale
            val looksLikeProb = rawMale in 0f..1.05f &&
                rawFemale in 0f..1.05f &&
                abs(rawSum - 1f) < 0.15f &&
                rawSum > 1e-5f

            return if (looksLikeProb && abs(safeT - 1.0f) < 0.001f) {
                val maleProb = (rawMale / rawSum).coerceIn(0f, 1f)
                val femaleProb = (1f - maleProb).coerceIn(0f, 1f)
                maleProb to femaleProb
            } else {
                val logitMale = if (looksLikeProb) {
                    kotlin.math.ln((rawMale / rawSum).coerceIn(1e-6f, 1f - 1e-6f))
                } else {
                    rawMale
                }
                val logitFemale = if (looksLikeProb) {
                    kotlin.math.ln((rawFemale / rawSum).coerceIn(1e-6f, 1f - 1e-6f))
                } else {
                    rawFemale
                }
                val scaledMale = logitMale / safeT
                val scaledFemale = logitFemale / safeT
                val m = max(scaledMale, scaledFemale)
                val expMale = exp((scaledMale - m).toDouble()).toFloat()
                val expFemale = exp((scaledFemale - m).toDouble()).toFloat()
                val expSum = expMale + expFemale
                if (expSum > 1e-6f) {
                    val femaleProb = (expFemale / expSum).coerceIn(0f, 1f)
                    val maleProb = (1f - femaleProb).coerceIn(0f, 1f)
                    maleProb to femaleProb
                } else {
                    0.5f to 0.5f
                }
            }
        }

        /**
         * Parses optional `assets/model_gender_calibration.json` emitted by `ml/train_gender_litert.py`.
         * Returns `null` if JSON is malformed or violates RGB / 2-class / dimension contracts.
         */
        fun parseCalibrationJson(jsonText: String): GenderModelCalibration? = runCatching {
            val obj = JSONObject(jsonText)
            val channelOrder = obj.optString("channelOrder", "RGB").uppercase()
            if (channelOrder != "RGB") return null
            val inputSize = obj.optInt("inputSize", DEFAULT_INPUT_SIZE)
            if (inputSize !in setOf(112, 128, 224)) return null
            val normRaw = obj.optString("normalization", "zero_to_one").lowercase()
            val norm = when (normRaw) {
                "zero_to_one", "0..1" -> InputNormalizationMode.ZERO_TO_ONE
                "minus_one_to_one", "-1..1" -> InputNormalizationMode.MINUS_ONE_TO_ONE
                else -> return null
            }
            val temperature = obj.optDouble("temperature", 1.0).toFloat()
            if (!temperature.isFinite() || temperature !in 0.1f..10.0f) return null
            val maleIndex = obj.optInt("maleIndex", MALE_OUTPUT_INDEX)
            val femaleIndex = obj.optInt("femaleIndex", FEMALE_OUTPUT_INDEX)
            if (maleIndex < 0 || femaleIndex < 0 || maleIndex == femaleIndex) return null
            val threshold = obj.optDouble("femaleDecisionThreshold", 0.56).toFloat().coerceIn(0.45f, 0.85f)
            GenderModelCalibration(
                inputSize = inputSize,
                normalization = norm,
                temperature = temperature,
                maleIndex = maleIndex,
                femaleIndex = femaleIndex,
                femaleDecisionThreshold = threshold,
                channelOrder = channelOrder
            )
        }.getOrNull()

        private const val BORDERLINE_LOW = 0.14f
        private const val BORDERLINE_HIGH = 0.90f
        private val BYTE_TO_NORM_0_1 = FloatArray(256) { it / 255f }
        private val BYTE_TO_NORM_M1_1 = FloatArray(256) { (it / 127.5f) - 1f }

        @Volatile
        private var sharedEnvironment: Environment? = null
    }
}
