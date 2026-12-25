package com.aistudio.ghaddalbasar.khfpzm.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import com.example.ai.AnimalExclusionFilter
import com.example.ai.SubjectLabelScore
import com.example.ai.SubjectSpeciesFilter
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File
import kotlin.math.max

data class SensitiveContentAssessment(
    val isSensitive: Boolean,
    val confidence: Float,
    val semanticLabelTriggered: Boolean,
    val nsfwModelScore: Float?,
    val skinExposureSupportRatio: Float,
    val hasCorroboratingGeometry: Boolean,
    val sensitiveNormBounds: RectF?,
    val triggeredReasons: List<String>
) {
    val forceBodyOverride: Boolean
        get() = isSensitive
}

interface LocalNsfwClassifier : AutoCloseable {
    val isModelLoaded: Boolean
    fun scoreBodyCrop(crop: Bitmap): Float?
    override fun close() {}
}

class LiteRtOptionalNsfwClassifier(
    context: Context?,
    private val assetName: String = DEFAULT_ASSET_NAME
) : LocalNsfwClassifier {

    @Volatile
    private var compiledModel: CompiledModel? = null
    @Volatile
    private var inputBuffers: List<TensorBuffer>? = null
    @Volatile
    private var outputBuffers: List<TensorBuffer>? = null
    @Volatile
    private var attemptedLoad = false

    private val appContext = context?.applicationContext

    override val isModelLoaded: Boolean
        get() {
            ensureLoaded()
            return compiledModel != null
        }

    private fun ensureLoaded() {
        if (attemptedLoad || compiledModel != null) return
        synchronized(this) {
            if (attemptedLoad || compiledModel != null) return
            attemptedLoad = true
            val ctx = appContext ?: return
            val assetList = runCatching { ctx.assets.list("").orEmpty() }.getOrDefault(emptyArray())
            if (assetName !in assetList) {
                return
            }
            runCatching {
                val modelFile = File(ctx.filesDir, assetName)
                if (!modelFile.exists()) {
                    ctx.assets.open(assetName).use { input ->
                        modelFile.outputStream().use { out -> input.copyTo(out) }
                    }
                }
                val env = Environment.create()
                val options = CompiledModel.Options(Accelerator.CPU)
                val model = CompiledModel.create(modelFile.absolutePath, options, env)
                inputBuffers = model.createInputBuffers()
                outputBuffers = model.createOutputBuffers()
                compiledModel = model
            }
        }
    }

    override fun scoreBodyCrop(crop: Bitmap): Float? {
        ensureLoaded()
        val model = compiledModel ?: return null
        val inBufs = inputBuffers ?: return null
        val outBufs = outputBuffers ?: return null
        if (crop.isRecycled || crop.width < 16 || crop.height < 16 || inBufs.isEmpty() || outBufs.isEmpty()) {
            return null
        }
        return runCatching {
            val scaled = if (crop.width == INPUT_SIZE && crop.height == INPUT_SIZE) {
                crop
            } else {
                Bitmap.createScaledBitmap(crop, INPUT_SIZE, INPUT_SIZE, true)
            }
            try {
                val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
                scaled.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
                val rgb = FloatArray(INPUT_SIZE * INPUT_SIZE * 3)
                var j = 0
                for (p in pixels) {
                    rgb[j++] = ((p shr 16) and 0xFF) / 255f
                    rgb[j++] = ((p shr 8) and 0xFF) / 255f
                    rgb[j++] = (p and 0xFF) / 255f
                }
                inBufs[0].writeFloat(rgb)
                model.run(inBufs, outBufs)
                val probs = outBufs[0].readFloat()
                if (probs.isEmpty()) null else probs.maxOrNull()?.coerceIn(0f, 1f)
            } finally {
                if (scaled !== crop && !scaled.isRecycled) scaled.recycle()
            }
        }.getOrNull()
    }

    override fun close() {
        val m = synchronized(this) {
            val cur = compiledModel
            compiledModel = null
            inputBuffers = null
            outputBuffers = null
            cur
        }
        runCatching { m?.close() }
    }

    companion object {
        const val DEFAULT_ASSET_NAME = "model_nsfw_q.tflite"
        private const val INPUT_SIZE = 224
    }
}

class SensitiveContentDetector(
    context: Context? = null,
    private val speciesFilter: SubjectSpeciesFilter? = null,
    private val ownsSpeciesFilter: Boolean = false,
    private val nsfwClassifier: LocalNsfwClassifier? = context?.let { LiteRtOptionalNsfwClassifier(it) },
    private val ownsNsfwClassifier: Boolean = context != null
) : AutoCloseable {

    val hasBundledNsfwModel: Boolean
        get() = nsfwClassifier?.isModelLoaded == true

    suspend fun evaluateBodyCrop(
        frameBitmap: Bitmap,
        faceNormBounds: RectF,
        bodyNormBounds: RectF,
        semanticLabelsOverride: List<SubjectLabelScore>? = null,
        explicitFlagFromPrimary: Boolean = false
    ): SensitiveContentAssessment {
        var labelTriggered = false
        var nsfwScore: Float? = null
        val reasons = ArrayList<String>(4)

        if (explicitFlagFromPrimary) {
            labelTriggered = true
            reasons.add("primary_revealing_attire_flag")
        }

        if (semanticLabelsOverride != null) {
            if (AnimalExclusionFilter.isRevealingAttireLabels(semanticLabelsOverride)) {
                labelTriggered = true
                reasons.add("mlkit_revealing_label")
            }
        }

        val needsBodyCrop = !frameBitmap.isRecycled && (
            (semanticLabelsOverride == null && speciesFilter != null) ||
                (nsfwClassifier != null && nsfwClassifier.isModelLoaded)
            )
        if (needsBodyCrop) {
            val crop = extractNormalizedCrop(frameBitmap, bodyNormBounds)
            if (crop != null) {
                try {
                    if (semanticLabelsOverride == null && speciesFilter != null) {
                        val analysis = speciesFilter.analyzeBodySubjectCrop(crop)
                        if (!analysis.isNonHuman && analysis.isRevealingClothing) {
                            labelTriggered = true
                            reasons.add("mlkit_body_attire_label")
                        }
                    }
                    if (nsfwClassifier != null && nsfwClassifier.isModelLoaded) {
                        nsfwScore = nsfwClassifier.scoreBodyCrop(crop)
                        if (nsfwScore != null && nsfwScore >= NSFW_MODEL_THRESHOLD) {
                            reasons.add("litert_nsfw_model")
                        }
                    }
                } finally {
                    if (!crop.isRecycled) crop.recycle()
                }
            }
        }

        val skinSupport = if (!frameBitmap.isRecycled && frameBitmap.width >= 32 && frameBitmap.height >= 32) {
            val fw = frameBitmap.width.toFloat()
            val fh = frameBitmap.height.toFloat()
            FocusedGenderBlurEngine.estimateTorsoSkinExposure(
                source = frameBitmap,
                faceBoundsPx = RectF(
                    faceNormBounds.left * fw,
                    faceNormBounds.top * fh,
                    faceNormBounds.right * fw,
                    faceNormBounds.bottom * fh
                ),
                bodyBoundsPx = RectF(
                    bodyNormBounds.left * fw,
                    bodyNormBounds.top * fh,
                    bodyNormBounds.right * fw,
                    bodyNormBounds.bottom * fh
                )
            )
        } else {
            TorsoExposureAssessment(0f, 0f, false)
        }

        val hasGeometry = hasValidTorsoGeometry(faceNormBounds, bodyNormBounds)
        return fuseSignals(
            labelTriggered = labelTriggered,
            nsfwModelScore = nsfwScore,
            skinSupportRatio = skinSupport.skinExposureRatio,
            skinTextureStdDev = skinSupport.varianceScore,
            hasValidBodyGeometry = hasGeometry,
            bodyNormBounds = bodyNormBounds,
            initialReasons = reasons
        )
    }

    override fun close() {
        if (ownsSpeciesFilter) {
            runCatching { speciesFilter?.close() }
        }
        if (ownsNsfwClassifier) {
            runCatching { nsfwClassifier?.close() }
        }
    }

    private fun extractNormalizedCrop(source: Bitmap, normRect: RectF): Bitmap? {
        if (source.isRecycled || source.width < 16 || source.height < 16) return null
        val w = source.width
        val h = source.height
        val l = (normRect.left * w).toInt().coerceIn(0, w - 1)
        val t = (normRect.top * h).toInt().coerceIn(0, h - 1)
        val r = (normRect.right * w).toInt().coerceIn(l + 1, w)
        val b = (normRect.bottom * h).toInt().coerceIn(t + 1, h)
        if ((r - l) < 16 || (b - t) < 16) return null
        return runCatching { Bitmap.createBitmap(source, l, t, r - l, b - t) }.getOrNull()
    }

    companion object {
        const val NSFW_MODEL_THRESHOLD = 0.72f
        const val CORROBORATING_SKIN_RATIO_MIN = 0.58f
        const val CORROBORATING_TEXTURE_MIN = 6.0f

        fun fuseSignals(
            labelTriggered: Boolean,
            nsfwModelScore: Float?,
            skinSupportRatio: Float,
            skinTextureStdDev: Float,
            hasValidBodyGeometry: Boolean,
            bodyNormBounds: RectF,
            initialReasons: List<String> = emptyList()
        ): SensitiveContentAssessment {
            val reasons = initialReasons.distinct().toMutableList()
            val clampedSkin = skinSupportRatio.coerceIn(0f, 1f)
            val skinSupports = clampedSkin >= CORROBORATING_SKIN_RATIO_MIN &&
                skinTextureStdDev >= CORROBORATING_TEXTURE_MIN &&
                hasValidBodyGeometry

            val strongModel = nsfwModelScore != null && nsfwModelScore >= NSFW_MODEL_THRESHOLD
            val corroboratedBorderlineModel = nsfwModelScore != null && nsfwModelScore >= 0.52f && skinSupports
            if (corroboratedBorderlineModel && "corroborated_model_plus_exposure" !in reasons) {
                reasons.add("corroborated_model_plus_exposure")
            }

            val isSensitive = hasValidBodyGeometry && (
                labelTriggered ||
                    strongModel ||
                    corroboratedBorderlineModel
                )

            val modelScoreVal = (nsfwModelScore ?: 0f).coerceIn(0f, 1f)
            val confidence = when {
                strongModel && labelTriggered -> max(modelScoreVal, 0.96f)
                strongModel -> modelScoreVal
                labelTriggered && skinSupports -> 0.92f
                labelTriggered -> 0.85f
                corroboratedBorderlineModel -> (modelScoreVal * 0.75f + clampedSkin * 0.25f).coerceIn(0f, 0.95f)
                else -> modelScoreVal.coerceIn(0f, 0.50f)
            }

            return SensitiveContentAssessment(
                isSensitive = isSensitive,
                confidence = confidence,
                semanticLabelTriggered = labelTriggered,
                nsfwModelScore = nsfwModelScore,
                skinExposureSupportRatio = clampedSkin,
                hasCorroboratingGeometry = hasValidBodyGeometry,
                sensitiveNormBounds = if (isSensitive) RectF(bodyNormBounds) else null,
                triggeredReasons = reasons
            )
        }

        fun hasValidTorsoGeometry(faceNormBounds: RectF, bodyNormBounds: RectF): Boolean {
            if (bodyNormBounds.width() < 0.04f || bodyNormBounds.height() < 0.08f) return false
            if (faceNormBounds.width() <= 0f || faceNormBounds.height() <= 0f) return true
            return bodyNormBounds.height() >= faceNormBounds.height() * 1.4f &&
                bodyNormBounds.width() >= faceNormBounds.width() * 0.8f
        }
    }
}
