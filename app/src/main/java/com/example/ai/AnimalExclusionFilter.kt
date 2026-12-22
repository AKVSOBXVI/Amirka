package com.example.ai

import android.content.Context
import android.graphics.Bitmap
import com.example.shared.SharedSpeciesFilterRules
import com.example.shared.SharedSubjectLabel
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeler
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

data class SubjectLabelScore(
    val text: String,
    val confidence: Float
)

data class SubjectCropAnalysis(
    val isNonHuman: Boolean,
    val auxiliaryGenderBias: Float = 0f,
    val isRevealingAttire: Boolean = false
)

interface SubjectSpeciesFilter : AutoCloseable {
    override fun close() {}
    suspend fun warmUp() {}
    suspend fun isAnimalOrNonHuman(cropBitmap: Bitmap): Boolean
    suspend fun analyzeSubjectCrop(cropBitmap: Bitmap): SubjectCropAnalysis =
        SubjectCropAnalysis(isNonHuman = isAnimalOrNonHuman(cropBitmap), auxiliaryGenderBias = 0f)
    suspend fun analyzeBodySubjectCrop(bodyCrop: Bitmap): SubjectCropAnalysis =
        analyzeSubjectCrop(bodyCrop)
    suspend fun isNonHumanOrInanimateBlob(cropBitmap: Bitmap): Boolean = isAnimalOrNonHuman(cropBitmap)
}

/**
 * On-device ML Kit image-labeling verifier that strictly blocks BOTH animals/pets AND
 * inanimate objects (house interiors, rooms, walls, furniture, appliances, vehicles, plants)
 * so only genuine human subjects can receive blur overlays, while extracting zero-extra-cost
 * auxiliary facial-hair/attire cues when available.
 */
class AnimalExclusionFilter(
    private val context: Context? = null
) : SubjectSpeciesFilter {

    @Volatile
    private var labelerInitialized = false

    private val imageLabeler: ImageLabeler by lazy {
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(context)
        labelerInitialized = true
        val options = ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.35f)
            .build()
        ImageLabeling.getClient(options)
    }

    override suspend fun warmUp() {
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(context)
        val dummy = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            runCatching { imageLabeler.process(InputImage.fromBitmap(dummy, 0)).awaitTask() }
        } finally {
            dummy.recycle()
        }
    }

    override suspend fun isAnimalOrNonHuman(cropBitmap: Bitmap): Boolean =
        analyzeSubjectCrop(cropBitmap).isNonHuman

    override suspend fun analyzeSubjectCrop(cropBitmap: Bitmap): SubjectCropAnalysis {
        if (cropBitmap.isRecycled || cropBitmap.width < 16 || cropBitmap.height < 16) {
            return SubjectCropAnalysis(isNonHuman = false, auxiliaryGenderBias = 0f)
        }
        return runCatching {
            val labels = imageLabeler.process(InputImage.fromBitmap(cropBitmap, 0)).awaitTask()
            val mapped = labels.map { SubjectLabelScore(it.text, it.confidence) }
            val nonHuman = isNonHumanOrInanimateLabels(mapped, isSegmentationBlobWithoutFace = false)
            SubjectCropAnalysis(
                isNonHuman = nonHuman,
                auxiliaryGenderBias = if (nonHuman) 0f else computeAuxiliaryGenderBias(mapped)
            )
        }.getOrDefault(SubjectCropAnalysis(isNonHuman = false, auxiliaryGenderBias = 0f))
    }

    override suspend fun analyzeBodySubjectCrop(bodyCrop: Bitmap): SubjectCropAnalysis {
        if (bodyCrop.isRecycled || bodyCrop.width < 16 || bodyCrop.height < 16) {
            return SubjectCropAnalysis(isNonHuman = false, auxiliaryGenderBias = 0f)
        }
        return runCatching {
            val labels = imageLabeler.process(InputImage.fromBitmap(bodyCrop, 0)).awaitTask()
            val mapped = labels.map { SubjectLabelScore(it.text, it.confidence) }
            val nonHuman = isNonHumanOrInanimateLabels(mapped, isSegmentationBlobWithoutFace = false)
            SubjectCropAnalysis(
                isNonHuman = nonHuman,
                auxiliaryGenderBias = if (nonHuman) 0f else computeBodyAuxiliaryGenderBias(mapped),
                isRevealingAttire = !nonHuman && (hasRevealingAttireLabels(mapped) || isExposedTorsoOrLegSkin(bodyCrop))
            )
        }.getOrDefault(SubjectCropAnalysis(isNonHuman = false, auxiliaryGenderBias = 0f, isRevealingAttire = false))
    }

    override suspend fun isNonHumanOrInanimateBlob(cropBitmap: Bitmap): Boolean =
        classifyCropAsNonHuman(cropBitmap, isSegmentationBlobWithoutFace = true)

    private suspend fun classifyCropAsNonHuman(
        cropBitmap: Bitmap,
        isSegmentationBlobWithoutFace: Boolean
    ): Boolean {
        if (cropBitmap.isRecycled || cropBitmap.width < 16 || cropBitmap.height < 16) {
            return false
        }
        return runCatching {
            val labels = imageLabeler.process(InputImage.fromBitmap(cropBitmap, 0)).awaitTask()
            val mapped = labels.map { SubjectLabelScore(it.text, it.confidence) }
            isNonHumanOrInanimateLabels(mapped, isSegmentationBlobWithoutFace)
        }.getOrDefault(false)
    }

    override fun close() {
        if (labelerInitialized) {
            runCatching { imageLabeler.close() }
        }
    }

    companion object {
        fun computeAuxiliaryGenderBias(labels: List<SubjectLabelScore>): Float =
            SharedSpeciesFilterRules.computeAuxiliaryGenderBias(
                labels.map { SharedSubjectLabel(it.text, it.confidence) }
            )

        fun computeBodyAuxiliaryGenderBias(labels: List<SubjectLabelScore>): Float =
            SharedSpeciesFilterRules.computeBodyAuxiliaryGenderBias(
                labels.map { SharedSubjectLabel(it.text, it.confidence) }
            )

        fun isAnimalOrNonHumanLabels(labels: List<SubjectLabelScore>): Boolean =
            isNonHumanOrInanimateLabels(labels, isSegmentationBlobWithoutFace = false)

        fun isNonHumanOrInanimateLabels(
            labels: List<SubjectLabelScore>,
            isSegmentationBlobWithoutFace: Boolean = false
        ): Boolean = SharedSpeciesFilterRules.isNonHumanOrInanimateLabels(
            labels = labels.map { SharedSubjectLabel(it.text, it.confidence) },
            isSegmentationBlobWithoutFace = isSegmentationBlobWithoutFace
        )

        fun hasRevealingAttireLabels(labels: List<SubjectLabelScore>): Boolean =
            SharedSpeciesFilterRules.hasRevealingAttireLabels(
                labels.map { SharedSubjectLabel(it.text, it.confidence) }
            )

        /**
         * Conservative on-device YCbCr skin exposure check over:
         * 1) Central torso/midriff/upper-leg band (underwear, crop top, shorts, swimsuit, exposed legs)
         * 2) Bilateral side arm/shoulder bands (heavily exposed arms/shoulders)
         */
        fun isExposedTorsoOrLegSkin(bodyCrop: Bitmap): Boolean {
            if (bodyCrop.isRecycled || bodyCrop.width < 24 || bodyCrop.height < 40) return false
            val w = bodyCrop.width
            val h = bodyCrop.height

            fun bandSkinRatio(x0f: Float, x1f: Float, y0f: Float, y1f: Float): Float {
                val startX = (w * x0f).toInt().coerceIn(0, w - 1)
                val endX = (w * x1f).toInt().coerceIn(startX + 1, w)
                val startY = (h * y0f).toInt().coerceIn(0, h - 1)
                val endY = (h * y1f).toInt().coerceIn(startY + 1, h)
                val stepX = ((endX - startX) / 10).coerceAtLeast(1)
                val stepY = ((endY - startY) / 12).coerceAtLeast(1)
                var skin = 0
                var total = 0
                var y = startY
                while (y < endY) {
                    var x = startX
                    while (x < endX) {
                        val argb = bodyCrop.getPixel(x, y)
                        val r = (argb ushr 16) and 0xFF
                        val g = (argb ushr 8) and 0xFF
                        val b = argb and 0xFF
                        val yLuma = 0.299f * r + 0.587f * g + 0.114f * b
                        if (yLuma in 45f..238f) {
                            val cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b
                            val cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b
                            if (cb in 77f..127f && cr in 133f..173f) {
                                skin++
                            }
                        }
                        total++
                        x += stepX
                    }
                    y += stepY
                }
                return if (total < 24) 0f else skin.toFloat() / total.toFloat()
            }

            val torsoOrLegRatio = bandSkinRatio(0.20f, 0.80f, 0.36f, 0.94f)
            if (torsoOrLegRatio >= 0.28f) return true
            val leftArmRatio = bandSkinRatio(0.04f, 0.24f, 0.24f, 0.78f)
            val rightArmRatio = bandSkinRatio(0.76f, 0.96f, 0.24f, 0.78f)
            return ((leftArmRatio + rightArmRatio) * 0.5f) >= 0.38f
        }
    }
}

private suspend fun <T> Task<T>.awaitTask(): T = suspendCancellableCoroutine { cont ->
    addOnSuccessListener { res ->
        if (cont.isActive) cont.resume(res)
    }
    addOnFailureListener { err ->
        if (cont.isActive) cont.resumeWithException(err)
    }
    addOnCanceledListener {
        cont.cancel()
    }
}
