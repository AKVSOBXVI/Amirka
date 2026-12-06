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

data class SubjectCropAnalysis(
    val isNonHuman: Boolean,
    val auxiliaryGenderBias: Float = 0f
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
                auxiliaryGenderBias = if (nonHuman) 0f else computeBodyAuxiliaryGenderBias(mapped)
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

        private val INANIMATE_OBJECT_TOKENS = setOf(
            "room", "house", "home", "building", "wall", "floor", "flooring", "ceiling",
            "roof", "door", "window", "curtain", "drape", "blind", "furniture", "chair",
            "couch", "sofa", "table", "desk", "bed", "pillow", "cushion", "mattress",
            "cabinet", "closet", "wardrobe", "drawer", "shelf", "bookshelf", "lamp",
            "lampshade", "chandelier", "light", "lighting", "carpet", "rug", "wood",
            "brick", "concrete", "stone", "tile", "glass", "mirror", "television",
            "tv", "monitor", "screen", "laptop", "computer", "keyboard", "appliance",
            "refrigerator", "oven", "stove", "sink", "toilet", "bathtub", "kitchen",
            "bathroom", "bedroom", "living", "office", "hallway", "corridor", "stairs",
            "staircase", "architecture", "interior", "exterior", "property", "estate",
            "plant", "tree", "flower", "flowerpot", "houseplant", "grass", "sky",
            "cloud", "water", "car", "vehicle", "truck", "bus", "bicycle", "motorcycle",
            "bottle", "cup", "mug", "plate", "bowl", "food", "fruit", "vegetable",
            "book", "paper", "box", "bag", "statue", "sculpture", "painting", "art",
            "picture", "frame", "clock", "vase", "toy", "electronics", "gadget"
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
            "arm", "skin", "crowd", "fashion", "eye", "nose", "mouth", "ear",
            "suit", "necktie", "tie", "tuxedo", "skirt", "gown", "blouse", "abaya"
        )

        private val STRONG_MALE_CUE_TOKENS = setOf(
            "beard", "mustache", "goatee", "whiskers"
        )

        private val BODY_MALE_CUE_TOKENS = setOf(
            "beard", "mustache", "goatee", "whiskers", "suit", "necktie", "tie", "tuxedo"
        )

        private val MODERATE_MALE_CUE_TOKENS = setOf(
            "man", "men", "boy", "gentleman"
        )

        private val STRONG_FEMALE_CUE_TOKENS = setOf(
            "hijab", "headscarf", "veil", "lipstick"
        )

        private val BODY_FEMALE_CUE_TOKENS = setOf(
            "hijab", "headscarf", "veil", "lipstick", "dress", "gown", "skirt", "miniskirt", "blouse", "abaya", "handbag", "earrings"
        )

        private val MODERATE_FEMALE_CUE_TOKENS = setOf(
            "woman", "women", "girl", "lady"
        )

        fun computeAuxiliaryGenderBias(labels: List<SubjectLabelScore>): Float {
            if (labels.isEmpty()) return 0f
            var maleBias = 0f
            var femaleBias = 0f

            for (label in labels) {
                val conf = label.confidence.coerceIn(0f, 1f)
                if (conf < 0.52f) continue
                val normalized = label.text.lowercase()
                val tokens = normalized.split(TOKEN_SPLIT_REGEX).filter { it.isNotEmpty() }

                if (normalized.contains("facial hair") || tokens.any { it in STRONG_MALE_CUE_TOKENS }) {
                    maleBias = max(maleBias, 0.24f * conf)
                } else if (tokens.any { it in MODERATE_MALE_CUE_TOKENS } && conf >= 0.62f) {
                    maleBias = max(maleBias, 0.14f * conf)
                }

                if (tokens.any { it in STRONG_FEMALE_CUE_TOKENS }) {
                    femaleBias = max(femaleBias, 0.16f * conf)
                } else if (tokens.any { it in MODERATE_FEMALE_CUE_TOKENS } && conf >= 0.62f) {
                    femaleBias = max(femaleBias, 0.14f * conf)
                }
            }
            return (femaleBias - maleBias).coerceIn(-0.24f, 0.20f)
        }

        fun computeBodyAuxiliaryGenderBias(labels: List<SubjectLabelScore>): Float {
            if (labels.isEmpty()) return 0f
            var maleBias = 0f
            var femaleBias = 0f

            for (label in labels) {
                val conf = label.confidence.coerceIn(0f, 1f)
                if (conf < 0.54f) continue
                val normalized = label.text.lowercase()
                val tokens = normalized.split(TOKEN_SPLIT_REGEX).filter { it.isNotEmpty() }

                if (normalized.contains("facial hair") || tokens.any { it in BODY_MALE_CUE_TOKENS }) {
                    maleBias = max(maleBias, 0.22f * conf)
                } else if (tokens.any { it in MODERATE_MALE_CUE_TOKENS } && conf >= 0.60f) {
                    maleBias = max(maleBias, 0.18f * conf)
                }

                if (tokens.any { it in BODY_FEMALE_CUE_TOKENS }) {
                    femaleBias = max(femaleBias, 0.20f * conf)
                } else if (tokens.any { it in MODERATE_FEMALE_CUE_TOKENS } && conf >= 0.60f) {
                    femaleBias = max(femaleBias, 0.18f * conf)
                }
            }
            return (femaleBias - maleBias).coerceIn(-0.24f, 0.22f)
        }

        fun isAnimalOrNonHumanLabels(labels: List<SubjectLabelScore>): Boolean =
            isNonHumanOrInanimateLabels(labels, isSegmentationBlobWithoutFace = false)

        fun isNonHumanOrInanimateLabels(
            labels: List<SubjectLabelScore>,
            isSegmentationBlobWithoutFace: Boolean = false
        ): Boolean {
            if (labels.isEmpty()) return false

            var maxSpecificAnimalConf = 0f
            var maxInanimateConf = 0f
            var maxBroadAnimalConf = 0f
            var maxHumanConf = 0f

            for (label in labels) {
                val conf = label.confidence.coerceIn(0f, 1f)
                if (conf < 0.35f) continue
                val tokens = label.text.lowercase()
                    .split(TOKEN_SPLIT_REGEX)
                    .filter { it.isNotEmpty() }

                val hasSpecificAnimal = tokens.any { it in SPECIFIC_ANIMAL_TOKENS }
                val hasInanimate = tokens.any { it in INANIMATE_OBJECT_TOKENS }
                val hasBroadAnimal = tokens.any { it in BROAD_NON_HUMAN_TOKENS }
                val hasHumanEvidence = tokens.any { it in HUMAN_EVIDENCE_TOKENS }

                if (hasSpecificAnimal) {
                    maxSpecificAnimalConf = max(maxSpecificAnimalConf, conf)
                }
                if (hasInanimate) {
                    maxInanimateConf = max(maxInanimateConf, conf)
                }
                if (hasBroadAnimal) {
                    maxBroadAnimalConf = max(maxBroadAnimalConf, conf)
                }
                if (hasHumanEvidence) {
                    maxHumanConf = max(maxHumanConf, conf)
                }
            }

            if (maxSpecificAnimalConf >= 0.58f && maxHumanConf < 0.75f) {
                return true
            }
            if (maxSpecificAnimalConf >= 0.38f && maxHumanConf < maxSpecificAnimalConf + 0.14f) {
                return true
            }
            if (maxInanimateConf >= 0.40f && maxHumanConf < maxInanimateConf + 0.12f) {
                return true
            }
            if (maxBroadAnimalConf >= 0.52f && maxHumanConf == 0f) {
                return true
            }
            if (isSegmentationBlobWithoutFace && maxHumanConf < 0.42f) {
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
