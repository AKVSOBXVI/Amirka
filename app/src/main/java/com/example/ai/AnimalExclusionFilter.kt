package com.example.ai

import android.graphics.Bitmap
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeler
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.max

data class SubjectLabelScore(
    val text: String,
    val confidence: Float
)

interface SubjectSpeciesFilter : AutoCloseable {
    suspend fun warmUp() {}
    suspend fun isAnimalOrNonHuman(cropBitmap: Bitmap): Boolean
}

/**
 * On-device ML Kit image-labeling verifier that prevents blurring animals, pets,
 * and non-human subjects even when a generic foreground segmenter or face detector
 * outputs a candidate region over a moving pet or animal.
 */
class AnimalExclusionFilter : SubjectSpeciesFilter {

    @Volatile
    private var labelerInitialized = false

    private val imageLabeler: ImageLabeler by lazy {
        labelerInitialized = true
        val options = ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.35f)
            .build()
        ImageLabeling.getClient(options)
    }

    override suspend fun warmUp() {
        val dummy = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            runCatching { imageLabeler.process(InputImage.fromBitmap(dummy, 0)).awaitTask() }
        } finally {
            dummy.recycle()
        }
    }

    override suspend fun isAnimalOrNonHuman(cropBitmap: Bitmap): Boolean {
        if (cropBitmap.isRecycled || cropBitmap.width < 16 || cropBitmap.height < 16) {
            return false
        }
        return runCatching {
            val labels = imageLabeler.process(InputImage.fromBitmap(cropBitmap, 0)).awaitTask()
            val mapped = labels.map { SubjectLabelScore(it.text, it.confidence) }
            isAnimalOrNonHumanLabels(mapped)
        }.getOrDefault(false)
    }

    override fun close() {
        if (labelerInitialized) {
            runCatching { imageLabeler.close() }
        }
    }

    companion object {
        private val TOKEN_SPLIT_REGEX = Regex("[^a-z0-9]+")

        private val SPECIFIC_ANIMAL_TOKENS = setOf(
            "animal", "animals", "pet", "pets", "dog", "dogs", "cat", "cats",
            "puppy", "puppies", "kitten", "kittens", "bird", "birds", "horse", "horses",
            "pony", "cow", "cows", "cattle", "sheep", "goat", "deer", "bear", "lion",
            "tiger", "wolf", "fox", "rabbit", "bunny", "hamster", "squirrel", "monkey",
            "primate", "ape", "carnivore", "carnivores", "feline", "canine", "canidae",
            "felidae", "reptile", "turtle", "tortoise", "snake", "lizard", "fish",
            "insect", "butterfly", "bee", "duck", "owl", "eagle", "hawk", "chicken",
            "rooster", "livestock", "paw", "snout", "whiskers", "feather", "feathers",
            "beak", "hoof", "hound", "terrier", "retriever", "poodle", "bulldog",
            "plush", "stuffed", "teddy", "wildlife", "fauna"
        )

        private val BROAD_NON_HUMAN_TOKENS = setOf(
            "mammal", "mammals", "vertebrate", "vertebrates", "organism", "creature"
        )

        private val HUMAN_EVIDENCE_TOKENS = setOf(
            "person", "human", "face", "head", "hair", "beard", "mustache", "smile",
            "selfie", "man", "woman", "girl", "boy", "child", "people", "portrait",
            "clothing", "clothes", "shirt", "dress", "jacket", "outerwear", "coat",
            "hijab", "headscarf", "scarf", "glasses", "sunglasses", "eyewear",
            "eyebrow", "forehead", "cheek", "chin", "neck", "shoulder", "hand",
            "arm", "skin", "crowd", "fashion"
        )

        fun isAnimalOrNonHumanLabels(labels: List<SubjectLabelScore>): Boolean {
            if (labels.isEmpty()) return false

            var maxSpecificAnimalConf = 0f
            var maxBroadAnimalConf = 0f
            var maxHumanConf = 0f

            for (label in labels) {
                val conf = label.confidence.coerceIn(0f, 1f)
                if (conf < 0.35f) continue
                val tokens = label.text.lowercase()
                    .split(TOKEN_SPLIT_REGEX)
                    .filter { it.isNotEmpty() }

                val hasSpecificAnimal = tokens.any { it in SPECIFIC_ANIMAL_TOKENS }
                val hasBroadAnimal = tokens.any { it in BROAD_NON_HUMAN_TOKENS }
                val hasHumanEvidence = tokens.any { it in HUMAN_EVIDENCE_TOKENS }

                if (hasSpecificAnimal) {
                    maxSpecificAnimalConf = max(maxSpecificAnimalConf, conf)
                }
                if (hasBroadAnimal) {
                    maxBroadAnimalConf = max(maxBroadAnimalConf, conf)
                }
                if (hasHumanEvidence) {
                    maxHumanConf = max(maxHumanConf, conf)
                }
            }

            if (maxSpecificAnimalConf >= 0.62f && maxHumanConf < 0.72f) {
                return true
            }
            if (maxSpecificAnimalConf >= 0.42f && maxHumanConf < maxSpecificAnimalConf + 0.10f) {
                return true
            }
            if (maxBroadAnimalConf >= 0.58f && maxHumanConf == 0f) {
                return true
            }
            return false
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
