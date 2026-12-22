package com.example.shared

import kotlin.math.abs
import kotlin.math.max

/**
 * Pure Kotlin single-source-of-truth for strict gender classification, multi-frame hysteresis,
 * temporal majority stabilization, and animal/inanimate subject exclusion.
 * Shared identically by Android and iOS/iPadOS targets.
 */
object SharedStrictFilterEngine {
    const val DEFAULT_MIN_FEMALE_CONFIDENCE = 0.62f
    const val DEFAULT_MAX_FEMALE_FOR_MALE = 0.38f

    fun resolveThresholds(
        personFilter: SharedPersonFilter,
        observationLevel: SharedObservationLevel,
        confidenceThreshold: Float
    ): Pair<Float, Float> {
        if (personFilter == SharedPersonFilter.WOMEN_AND_MEN) {
            return DEFAULT_MIN_FEMALE_CONFIDENCE to DEFAULT_MAX_FEMALE_FOR_MALE
        }
        val base = confidenceThreshold.coerceIn(0.55f, 0.90f)
        val minFem = when (observationLevel) {
            SharedObservationLevel.FAST_RESPONSE -> (base - 0.04f).coerceIn(0.58f, 0.90f)
            SharedObservationLevel.BALANCED_AUDIT -> base.coerceIn(0.62f, 0.92f)
            SharedObservationLevel.HUMAN_PRECISION -> (base + 0.03f).coerceIn(0.70f, 0.94f)
        }
        val maxFemForMale = (1f - minFem).coerceIn(0.06f, 0.42f)
        return minFem to maxFemForMale
    }

    /**
     * Asymmetric precision profile making WOMEN_ONLY audit, juvenile rejection, audio-visual
     * matching, and session-lock stabilization strictly stronger than MEN_ONLY while preserving
     * Zero-Leak exclusion on both modes.
     */
    data class AsymmetricAuditProfile(
        val audioMatchMinVisualConf: Float,
        val audioForceLockThreshold: Float,
        val juvenileStrictBound: Float,
        val oppositeVotesToUnlock: Int,
        val unlockEmaLimit: Float,
        val stabilizerOppositeToFlip: Int,
        val sessionLockMaxIdleMs: Long
    )

    fun resolveAsymmetricAuditProfile(personFilter: SharedPersonFilter): AsymmetricAuditProfile =
        when (personFilter) {
            SharedPersonFilter.WOMEN_ONLY -> AsymmetricAuditProfile(
                audioMatchMinVisualConf = 0.53f,
                audioForceLockThreshold = 0.64f,
                juvenileStrictBound = 0.84f,
                oppositeVotesToUnlock = 8,
                unlockEmaLimit = 0.22f,
                stabilizerOppositeToFlip = 7,
                sessionLockMaxIdleMs = Long.MAX_VALUE / 4L
            )
            SharedPersonFilter.MEN_ONLY -> AsymmetricAuditProfile(
                audioMatchMinVisualConf = 0.42f,
                audioForceLockThreshold = 0.26f,
                juvenileStrictBound = 0.13f,
                oppositeVotesToUnlock = 7,
                unlockEmaLimit = 0.78f,
                stabilizerOppositeToFlip = 5,
                sessionLockMaxIdleMs = Long.MAX_VALUE / 8L
            )
            SharedPersonFilter.WOMEN_AND_MEN -> AsymmetricAuditProfile(
                audioMatchMinVisualConf = 0.50f,
                audioForceLockThreshold = 0.50f,
                juvenileStrictBound = 0.50f,
                oppositeVotesToUnlock = 6,
                unlockEmaLimit = 0.50f,
                stabilizerOppositeToFlip = 5,
                sessionLockMaxIdleMs = Long.MAX_VALUE / 8L
            )
        }

    fun resolveStrictGender(
        gender: SharedGender,
        femaleConfidence: Float,
        minFemaleConfidence: Float = DEFAULT_MIN_FEMALE_CONFIDENCE,
        maxFemaleConfidenceForMale: Float = DEFAULT_MAX_FEMALE_FOR_MALE
    ): SharedGender {
        val conf = femaleConfidence.coerceIn(0f, 1f)
        return when (gender) {
            SharedGender.FEMALE -> if (conf >= minFemaleConfidence) SharedGender.FEMALE else SharedGender.UNKNOWN
            SharedGender.MALE -> if (conf <= maxFemaleConfidenceForMale) SharedGender.MALE else SharedGender.UNKNOWN
            SharedGender.UNKNOWN -> when {
                conf >= minFemaleConfidence -> SharedGender.FEMALE
                conf <= maxFemaleConfidenceForMale -> SharedGender.MALE
                else -> SharedGender.UNKNOWN
            }
        }
    }

    fun matchesFilter(
        gender: SharedGender,
        femaleConfidence: Float,
        hasModelScore: Boolean,
        personFilter: SharedPersonFilter,
        minFemaleConfidence: Float = DEFAULT_MIN_FEMALE_CONFIDENCE,
        maxFemaleConfidenceForMale: Float = DEFAULT_MAX_FEMALE_FOR_MALE
    ): Boolean {
        if (!hasModelScore || gender == SharedGender.UNKNOWN) return false
        val resolved = resolveStrictGender(
            gender = gender,
            femaleConfidence = femaleConfidence,
            minFemaleConfidence = minFemaleConfidence,
            maxFemaleConfidenceForMale = maxFemaleConfidenceForMale
        )
        return when (personFilter) {
            SharedPersonFilter.WOMEN_ONLY -> resolved == SharedGender.FEMALE
            SharedPersonFilter.MEN_ONLY -> resolved == SharedGender.MALE
            SharedPersonFilter.WOMEN_AND_MEN ->
                resolved == SharedGender.FEMALE || resolved == SharedGender.MALE
        }
    }

    fun filterRegions(
        regions: List<SharedFaceCandidate>,
        personFilter: SharedPersonFilter,
        minFemaleConfidence: Float = DEFAULT_MIN_FEMALE_CONFIDENCE,
        maxFemaleConfidenceForMale: Float = DEFAULT_MAX_FEMALE_FOR_MALE
    ): SharedFilteredSelection {
        val accepted = ArrayList<SharedFaceCandidate>(regions.size)
        val rejected = ArrayList<NormRect>()

        for (region in regions) {
            val resolvedGender = resolveStrictGender(
                gender = region.gender,
                femaleConfidence = region.femaleConfidence,
                minFemaleConfidence = minFemaleConfidence,
                maxFemaleConfidenceForMale = maxFemaleConfidenceForMale
            )
            val matches = when (personFilter) {
                SharedPersonFilter.WOMEN_ONLY -> resolvedGender == SharedGender.FEMALE
                SharedPersonFilter.MEN_ONLY -> resolvedGender == SharedGender.MALE
                SharedPersonFilter.WOMEN_AND_MEN ->
                    resolvedGender == SharedGender.FEMALE || resolvedGender == SharedGender.MALE
            }
            if (matches) {
                accepted.add(region.copy(gender = resolvedGender))
            } else {
                rejected.add(region.bounds)
            }
        }

        return SharedFilteredSelection(acceptedRegions = accepted, rejectedBounds = rejected)
    }
}

class SharedTemporalGenderStabilizer(
    private val historySize: Int = 7
) {
    private val historyByKey = HashMap<String, ArrayDeque<SharedGender>>()
    private val lockedGenderByKey = HashMap<String, SharedGender>()
    private val lastBoundsByKey = HashMap<String, NormRect>()
    private var nextSpatialSeq = 0

    private fun resolveStabilizerKey(region: SharedFaceCandidate, indexFallback: Int): String {
        region.trackingId?.let { tid ->
            val key = "id_$tid"
            lastBoundsByKey[key] = region.bounds
            return key
        }
        val b = region.bounds
        val sizeRef = maxOf(b.width, b.height, 0.08f)
        val maxDist = maxOf(sizeRef * 1.45f, if (b.right <= 1.05f && b.bottom <= 1.05f) 0.22f else 95f)
        var bestKey: String? = null
        var bestScore = Float.MAX_VALUE
        for ((k, prev) in lastBoundsByKey) {
            if (!k.startsWith("sp_")) continue
            val dx = b.centerX - prev.centerX
            val dy = b.centerY - prev.centerY
            val dist = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
            val maxPrevRef = maxOf(prev.width, prev.height, 0.08f)
            val sizeRatio = kotlin.math.min(sizeRef, maxPrevRef) / maxOf(sizeRef, maxPrevRef, 1e-4f)
            if (dist <= maxDist && sizeRatio >= 0.38f && dist < bestScore) {
                bestScore = dist
                bestKey = k
            }
        }
        val resolvedKey = bestKey ?: "sp_${nextSpatialSeq++}_$indexFallback"
        lastBoundsByKey[resolvedKey] = b
        if (lastBoundsByKey.size > 160) {
            val staleKey = lastBoundsByKey.keys.firstOrNull { it != resolvedKey }
            if (staleKey != null) {
                lastBoundsByKey.remove(staleKey)
                historyByKey.remove(staleKey)
                lockedGenderByKey.remove(staleKey)
            }
        }
        return resolvedKey
    }

    fun stabilize(region: SharedFaceCandidate, indexFallback: Int): SharedFaceCandidate {
        val key = resolveStabilizerKey(region, indexFallback)

        val queue = historyByKey.getOrPut(key) { ArrayDeque(historySize) }
        if (queue.size >= historySize) {
            queue.removeFirst()
        }
        queue.addLast(region.gender)

        val femaleCount = queue.count { it == SharedGender.FEMALE }
        val maleCount = queue.count { it == SharedGender.MALE }
        val locked = lockedGenderByKey[key]

        val stabilizedGender = when {
            locked == SharedGender.FEMALE -> {
                // Permanent SessionLock retention: locked FEMALE requires overwhelming sustained consensus
                // to flip, preventing any 2-5s drops during long videos.
                if (maleCount >= 7 && femaleCount <= 1) {
                    lockedGenderByKey[key] = SharedGender.MALE
                    SharedGender.MALE
                } else {
                    SharedGender.FEMALE
                }
            }
            locked == SharedGender.MALE -> {
                if (femaleCount >= 5 && maleCount <= 1) {
                    lockedGenderByKey[key] = SharedGender.FEMALE
                    SharedGender.FEMALE
                } else {
                    SharedGender.MALE
                }
            }
            femaleCount > maleCount && femaleCount >= 2 -> {
                if (femaleCount >= 3 && maleCount == 0 || femaleCount >= maleCount + 2) {
                    lockedGenderByKey[key] = SharedGender.FEMALE
                }
                SharedGender.FEMALE
            }
            maleCount > femaleCount && maleCount >= 2 -> {
                if (maleCount >= 3 && femaleCount == 0 || maleCount >= femaleCount + 2) {
                    lockedGenderByKey[key] = SharedGender.MALE
                }
                SharedGender.MALE
            }
            region.gender != SharedGender.UNKNOWN -> region.gender
            else -> SharedGender.UNKNOWN
        }

        return region.copy(gender = stabilizedGender)
    }

    fun clear() {
        historyByKey.clear()
        lockedGenderByKey.clear()
        lastBoundsByKey.clear()
        nextSpatialSeq = 0
    }
}

data class SharedGenderTrackState(
    val emaFemaleConf: Float,
    val latchedGender: SharedGender,
    val hasReliableScore: Boolean,
    val confirmedFrames: Int = 0,
    val lastClassifiedAtMs: Long = 0L,
    val recentVotes: List<SharedGender> = emptyList()
)

object SharedGenderHysteresis {

    fun resolveGenderWithHysteresis(
        prevState: SharedGenderTrackState?,
        femaleConfidence: Float,
        hasModelScore: Boolean,
        viewsConsistent: Boolean = true,
        nowMs: Long = 0L,
        headYawDeg: Float = 0f
    ): SharedGenderTrackState {
        if (!hasModelScore) {
            return prevState?.copy(lastClassifiedAtMs = nowMs) ?: SharedGenderTrackState(
                emaFemaleConf = 0.5f,
                latchedGender = SharedGender.UNKNOWN,
                hasReliableScore = false,
                confirmedFrames = 0,
                lastClassifiedAtMs = nowMs
            )
        }

        val rawConf = femaleConfidence.coerceIn(0f, 1f)
        val absYaw = abs(headYawDeg)
        val isSteepProfile = absYaw >= 28f

        val rawVote = when {
            !viewsConsistent && rawConf in 0.34f..0.66f -> SharedGender.UNKNOWN
            rawConf >= 0.59f -> SharedGender.FEMALE
            rawConf <= 0.41f -> SharedGender.MALE
            else -> SharedGender.UNKNOWN
        }

        if (prevState == null || !prevState.hasReliableScore) {
            val canInstantLock = (viewsConsistent || rawConf >= 0.72f || rawConf <= 0.28f) &&
                !isSteepProfile
            val latched = when {
                canInstantLock && rawConf >= 0.62f -> SharedGender.FEMALE
                canInstantLock && rawConf <= 0.38f -> SharedGender.MALE
                else -> SharedGender.UNKNOWN
            }
            val confirmed = if (latched != SharedGender.UNKNOWN) 1 else 0
            val votes = if (rawVote != SharedGender.UNKNOWN) listOf(rawVote) else emptyList()
            return SharedGenderTrackState(
                emaFemaleConf = rawConf,
                latchedGender = latched,
                hasReliableScore = true,
                confirmedFrames = confirmed,
                lastClassifiedAtMs = nowMs,
                recentVotes = votes
            )
        }

        val prevLatched = prevState.latchedGender
        val isDeeplyLocked = prevState.confirmedFrames >= 3 && prevLatched != SharedGender.UNKNOWN
        val updatedVotes = if (isDeeplyLocked && rawVote == SharedGender.UNKNOWN) {
            prevState.recentVotes
        } else {
            (prevState.recentVotes + rawVote).takeLast(9)
        }
        val femaleVotes = updatedVotes.count { it == SharedGender.FEMALE }
        val maleVotes = updatedVotes.count { it == SharedGender.MALE }
        val sustainedOppositeVotes = when (prevLatched) {
            SharedGender.FEMALE -> maleVotes >= 3 && femaleVotes <= 1 && !isSteepProfile && viewsConsistent
            SharedGender.MALE -> femaleVotes >= 3 && maleVotes <= 1 && !isSteepProfile && viewsConsistent
            SharedGender.UNKNOWN -> false
        }
        // Strict majority-vote hysteresis: 1-2 noisy opposite readings barely move EMA;
        // only sustained opposite consensus (3+ opposite vs <=1 matching) ramps convergence.
        val alpha = when {
            prevState.confirmedFrames == 0 -> 0.55f
            isDeeplyLocked && rawVote == SharedGender.UNKNOWN -> 0.02f
            rawVote != prevLatched && rawVote != SharedGender.UNKNOWN && sustainedOppositeVotes -> 0.28f
            isDeeplyLocked && rawVote != prevLatched -> 0.05f
            prevLatched != SharedGender.UNKNOWN && rawVote == SharedGender.UNKNOWN -> 0.08f
            prevLatched != SharedGender.UNKNOWN && rawVote != prevLatched -> 0.10f
            isSteepProfile -> 0.12f
            rawVote == SharedGender.UNKNOWN -> 0.18f
            rawVote == prevLatched -> 0.45f
            else -> 0.20f
        }

        val nextEma = (prevState.emaFemaleConf * (1f - alpha) + rawConf * alpha).coerceIn(0f, 1f)

        val canSoftSeedOverride = prevState.confirmedFrames == 0 && (
            (viewsConsistent && (rawConf >= 0.62f || rawConf <= 0.38f)) ||
                rawConf >= 0.74f ||
                rawConf <= 0.26f
            )

        val nextLatched = when {
            prevLatched == SharedGender.UNKNOWN -> when {
                canSoftSeedOverride -> if (rawConf >= 0.5f) SharedGender.FEMALE else SharedGender.MALE
                femaleVotes >= 2 && maleVotes == 0 && nextEma >= 0.59f -> SharedGender.FEMALE
                maleVotes >= 2 && femaleVotes == 0 && nextEma <= 0.41f -> SharedGender.MALE
                femaleVotes >= maleVotes + 2 && nextEma >= 0.61f -> SharedGender.FEMALE
                maleVotes >= femaleVotes + 2 && nextEma <= 0.39f -> SharedGender.MALE
                else -> SharedGender.UNKNOWN
            }
            prevLatched == SharedGender.FEMALE -> {
                // Asymmetric deep lock: WOMEN_ONLY holds longer (7 vs 6) against transient profile/lighting noise
                val shouldReverse = if (isDeeplyLocked) {
                    maleVotes >= 7 && femaleVotes <= 1 && nextEma <= 0.24f && !isSteepProfile && viewsConsistent
                } else {
                    maleVotes >= 5 && femaleVotes <= 1 && nextEma <= 0.25f && !isSteepProfile
                }
                if (shouldReverse) SharedGender.MALE else SharedGender.FEMALE
            }
            else -> {
                val shouldReverse = if (isDeeplyLocked) {
                    femaleVotes >= 6 && maleVotes <= 1 && nextEma >= 0.76f && !isSteepProfile && viewsConsistent
                } else {
                    femaleVotes >= 4 && maleVotes <= 1 && nextEma >= 0.70f && !isSteepProfile
                }
                if (shouldReverse) SharedGender.FEMALE else SharedGender.MALE
            }
        }

        val nextConfirmed = when {
            nextLatched == SharedGender.UNKNOWN -> 0
            nextLatched != prevLatched -> 1
            rawVote == nextLatched || !isSteepProfile -> (prevState.confirmedFrames + 1).coerceAtMost(30)
            else -> prevState.confirmedFrames
        }

        return SharedGenderTrackState(
            emaFemaleConf = nextEma,
            latchedGender = nextLatched,
            hasReliableScore = true,
            confirmedFrames = nextConfirmed,
            lastClassifiedAtMs = nowMs,
            recentVotes = updatedVotes
        )
    }
}

object SharedSpeciesFilterRules {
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
        "female", "male", "lady", "gentleman", "torso", "leg", "legs", "foot", "feet",
        "clothing", "clothes", "apparel", "shirt", "dress", "jacket", "outerwear", "coat",
        "sleeve", "pants", "trousers", "jeans", "hijab", "headscarf", "scarf",
        "glasses", "sunglasses", "eyewear", "eyebrow", "forehead", "cheek", "chin",
        "neck", "shoulder", "hand", "arm", "skin", "crowd", "fashion", "eye",
        "nose", "mouth", "ear", "suit", "necktie", "tie", "tuxedo", "skirt",
        "gown", "blouse", "abaya", "cardigan", "tunic", "blazer",
        "hairstyle", "braid", "ponytail", "heels", "stiletto", "leggings", "tights",
        "purse", "clutch", "shawl", "niqab", "khimar", "chador", "burqa",
        "swimsuit", "bikini", "camisole", "brassiere", "lingerie",
        "makeup", "eyeliner", "mascara", "earrings", "necklace", "kaftan", "jilbab"
    )

    private val STRONG_MALE_CUE_TOKENS = setOf(
        "beard", "mustache", "goatee", "whiskers", "stubble"
    )

    private val BODY_MALE_CUE_TOKENS = setOf(
        "beard", "mustache", "goatee", "whiskers", "stubble", "suit", "necktie", "tie", "tuxedo", "blazer", "menswear", "masculine"
    )

    private val MODERATE_MALE_CUE_TOKENS = setOf(
        "man", "men", "male", "boy", "gentleman", "guy", "dude", "menswear"
    )

    private val STRONG_FEMALE_CUE_TOKENS = setOf(
        "hijab", "headscarf", "veil", "lipstick", "makeup", "eyeliner", "mascara", "earrings"
    )

    private val BODY_FEMALE_CUE_TOKENS = setOf(
        "hijab", "headscarf", "veil", "lipstick", "makeup", "eyeliner", "mascara",
        "dress", "gown", "skirt", "miniskirt", "blouse", "abaya", "jilbab", "kaftan",
        "handbag", "earrings", "necklace", "female", "feminine", "cardigan", "tunic", "sundress",
        "hairstyle", "braid", "ponytail", "bangs", "heels", "stiletto", "leggings", "tights",
        "purse", "clutch", "shawl", "niqab", "khimar", "chador", "burqa",
        "swimsuit", "bikini", "camisole"
    )

    private val MODERATE_FEMALE_CUE_TOKENS = setOf(
        "woman", "women", "girl", "lady"
    )

    private val REVEALING_ATTIRE_TOKENS = setOf(
        "swimsuit", "swimwear", "bikini", "lingerie", "brassiere", "bra",
        "underwear", "undergarment", "camisole", "miniskirt", "shorts",
        "midriff", "abdomen", "belly", "stomach", "cleavage", "thigh",
        "bare", "strapless", "corset", "bodysuit", "leotard", "hotpants",
        "leggings", "tights", "crop", "undies", "panties", "sleeveless",
        "calf", "knee", "backless"
    )

    fun hasRevealingAttireLabels(labels: List<SharedSubjectLabel>): Boolean {
        if (labels.isEmpty()) return false
        var exposedLimbSignals = 0
        for (label in labels) {
            val conf = label.confidence.coerceIn(0f, 1f)
            if (conf < 0.46f) continue
            val normalized = label.text.lowercase()
            if (normalized.contains("crop top") ||
                normalized.contains("mini skirt") ||
                normalized.contains("hot pants") ||
                normalized.contains("tank top") ||
                normalized.contains("swim suit") ||
                normalized.contains("bathing suit") ||
                normalized.contains("bare arm") ||
                normalized.contains("bare leg") ||
                normalized.contains("bare shoulder")
            ) {
                return true
            }
            val tokens = normalized.split(TOKEN_SPLIT_REGEX).filter { it.isNotEmpty() }
            if (tokens.any { it in REVEALING_ATTIRE_TOKENS }) {
                return true
            }
            if (conf >= 0.52f && tokens.any { it == "arm" || it == "forearm" || it == "shoulder" || it == "leg" || it == "legs" }) {
                exposedLimbSignals++
            }
        }
        return exposedLimbSignals >= 2
    }

    fun computeAuxiliaryGenderBias(labels: List<SharedSubjectLabel>): Float {
        if (labels.isEmpty()) return 0f
        var maleBias = 0f
        var femaleBias = 0f

        for (label in labels) {
            val conf = label.confidence.coerceIn(0f, 1f)
            if (conf < 0.48f) continue
            val normalized = label.text.lowercase()
            val tokens = normalized.split(TOKEN_SPLIT_REGEX).filter { it.isNotEmpty() }

            if (normalized.contains("facial hair") || tokens.any { it in STRONG_MALE_CUE_TOKENS }) {
                maleBias = max(maleBias, 0.28f * conf)
            } else if (tokens.any { it in MODERATE_MALE_CUE_TOKENS } && conf >= 0.50f) {
                maleBias = max(maleBias, 0.22f * conf)
            }

            if (tokens.any { it in STRONG_FEMALE_CUE_TOKENS } && conf >= 0.52f) {
                femaleBias = max(femaleBias, 0.18f * conf)
            } else if (tokens.any { it in MODERATE_FEMALE_CUE_TOKENS } && conf >= 0.56f) {
                femaleBias = max(femaleBias, 0.16f * conf)
            }
        }
        return (femaleBias - maleBias).coerceIn(-0.28f, 0.22f)
    }

    fun computeBodyAuxiliaryGenderBias(labels: List<SharedSubjectLabel>): Float {
        if (labels.isEmpty()) return 0f
        var maleBias = 0f
        var femaleBias = 0f

        for (label in labels) {
            val conf = label.confidence.coerceIn(0f, 1f)
            if (conf < 0.50f) continue
            val normalized = label.text.lowercase()
            val tokens = normalized.split(TOKEN_SPLIT_REGEX).filter { it.isNotEmpty() }

            if (normalized.contains("facial hair") || tokens.any { it in BODY_MALE_CUE_TOKENS }) {
                maleBias = max(maleBias, 0.22f * conf)
            } else if (tokens.any { it in MODERATE_MALE_CUE_TOKENS } && conf >= 0.54f) {
                maleBias = max(maleBias, 0.18f * conf)
            }

            if (tokens.any { it in BODY_FEMALE_CUE_TOKENS }) {
                femaleBias = max(femaleBias, 0.20f * conf)
            } else if (tokens.any { it in MODERATE_FEMALE_CUE_TOKENS } && conf >= 0.54f) {
                femaleBias = max(femaleBias, 0.18f * conf)
            }
        }
        return (femaleBias - maleBias).coerceIn(-0.24f, 0.22f)
    }

    fun isNonHumanOrInanimateLabels(
        labels: List<SharedSubjectLabel>,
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

            if (tokens.any { it in SPECIFIC_ANIMAL_TOKENS }) {
                maxSpecificAnimalConf = max(maxSpecificAnimalConf, conf)
            }
            if (tokens.any { it in INANIMATE_OBJECT_TOKENS }) {
                maxInanimateConf = max(maxInanimateConf, conf)
            }
            if (tokens.any { it in BROAD_NON_HUMAN_TOKENS }) {
                maxBroadAnimalConf = max(maxBroadAnimalConf, conf)
            }
            if (tokens.any { it in HUMAN_EVIDENCE_TOKENS }) {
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
