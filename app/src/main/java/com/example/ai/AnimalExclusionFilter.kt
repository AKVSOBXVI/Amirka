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
    val isRevealingClothing: Boolean = false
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
                auxiliaryGenderBias = if (nonHuman) 0f else computeAuxiliaryGenderBias(mapped),
                isRevealingClothing = !nonHuman && isRevealingAttireLabels(mapped)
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
                isRevealingClothing = !nonHuman && isRevealingAttireLabels(mapped)
            )
        }.getOrDefault(SubjectCropAnalysis(isNonHuman = false, auxiliaryGenderBias = 0f))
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

        fun isRevealingAttireLabels(labels: List<SubjectLabelScore>): Boolean =
            SharedSpeciesFilterRules.isRevealingAttireLabels(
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
