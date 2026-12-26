package com.example.ai

import android.graphics.Bitmap
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

data class BodySubjectAnalysis(
    val isHuman: Boolean = true,
    val isRevealingClothing: Boolean = false,
    val matchedLabels: List<String> = emptyList()
)

/**
 * On-device ML Kit image-labeling filter separating humans from animals/objects
 * and flagging revealing/swimwear/lingerie clothing labels for OVERRIDE_LINGERIE_BODY.
 */
class SubjectSpeciesFilter {
    private val labeler by lazy {
        ImageLabeling.getClient(
            ImageLabelerOptions.Builder()
                .setConfidenceThreshold(0.55f)
                .build()
        )
    }

    suspend fun analyzeBodySubjectCrop(bitmap: Bitmap): BodySubjectAnalysis {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) {
            return BodySubjectAnalysis()
        }
        return runCatching {
            val labels = labeler.process(InputImage.fromBitmap(bitmap, 0)).awaitResult()
            val names = labels.map { it.text.lowercase() }
            val hasAnimal = names.any { it in ANIMAL_LABELS }
            val hasPerson = names.any { it in PERSON_LABELS }
            val hasRevealing = names.any { it in REVEALING_LABELS }
            BodySubjectAnalysis(
                isHuman = hasPerson || !hasAnimal,
                isRevealingClothing = hasRevealing,
                matchedLabels = names
            )
        }.getOrDefault(BodySubjectAnalysis())
    }

    fun close() {
        runCatching { labeler.close() }
    }

    private suspend fun <T> Task<T>.awaitResult(): T = suspendCancellableCoroutine { cont ->
        addOnSuccessListener { if (cont.isActive) cont.resume(it) }
        addOnFailureListener { if (cont.isActive) cont.resumeWithException(it) }
        addOnCanceledListener { cont.cancel() }
    }

    companion object {
        private val ANIMAL_LABELS = setOf("cat", "dog", "bird", "animal", "pet", "horse", "deer")
        private val PERSON_LABELS = setOf("person", "human", "face", "man", "woman", "selfie", "portrait", "clothing")
        private val REVEALING_LABELS = setOf("swimwear", "bikini", "lingerie", "underwear", "bra", "swimsuit", "undergarment")
    }
}
