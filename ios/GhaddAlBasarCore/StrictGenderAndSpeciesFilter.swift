import CoreGraphics
import Foundation

public enum DetectedGender: String, Sendable {
    case female
    case male
    case unknown
}

public enum PersonFilter: String, Sendable {
    case womenOnly
    case menOnly
    case womenAndMen
}

public enum BlurTarget: String, Sendable {
    case eyesOnly
    case fullFace
    case personsAndFaces
    case fullPerson
}

public enum BlurStyle: String, Sendable {
    case gaussian
    case pixelate
    case frostedSolid
}

public struct SubjectLabelScore: Sendable {
    public let text: String
    public let confidence: Float

    public init(text: String, confidence: Float) {
        self.text = text
        self.confidence = confidence
    }
}

public struct DetectedFaceRegion: Sendable {
    public let trackingId: Int?
    public let bounds: CGRect
    public let leftEyeCenter: CGPoint?
    public let rightEyeCenter: CGPoint?
    public let eyeHeight: CGFloat
    public let headYawDegrees: Float
    public let headRollDegrees: Float
    public var gender: DetectedGender
    public var femaleConfidence: Float
    public var hasModelScore: Bool
    public var viewsConsistent: Bool

    public init(
        trackingId: Int? = nil,
        bounds: CGRect,
        leftEyeCenter: CGPoint? = nil,
        rightEyeCenter: CGPoint? = nil,
        eyeHeight: CGFloat = 0,
        headYawDegrees: Float = 0,
        headRollDegrees: Float = 0,
        gender: DetectedGender = .unknown,
        femaleConfidence: Float = 0.5,
        hasModelScore: Bool = true,
        viewsConsistent: Bool = true
    ) {
        self.trackingId = trackingId
        self.bounds = bounds
        self.leftEyeCenter = leftEyeCenter
        self.rightEyeCenter = rightEyeCenter
        self.eyeHeight = eyeHeight
        self.headYawDegrees = headYawDegrees
        self.headRollDegrees = headRollDegrees
        self.gender = gender
        self.femaleConfidence = femaleConfidence
        self.hasModelScore = hasModelScore
        self.viewsConsistent = viewsConsistent
    }
}

/// Exact Swift counterpart of `SharedStrictFilterEngine` in `com.example.shared`.
public enum StrictPersonFilterEngine {
    public static let defaultMinFemaleConfidence: Float = 0.62
    public static let defaultMaxFemaleForMale: Float = 0.38

    public static func resolveStrictGender(
        region: DetectedFaceRegion,
        minFemaleConfidence: Float = defaultMinFemaleConfidence,
        maxFemaleConfidenceForMale: Float = defaultMaxFemaleForMale
    ) -> DetectedGender {
        let conf = min(max(region.femaleConfidence, 0.0), 1.0)
        switch region.gender {
        case .female:
            return conf >= minFemaleConfidence ? .female : .unknown
        case .male:
            return conf <= maxFemaleConfidenceForMale ? .male : .unknown
        case .unknown:
            if conf >= minFemaleConfidence { return .female }
            if conf <= maxFemaleConfidenceForMale { return .male }
            return .unknown
        }
    }

    public static func matchesFilter(
        region: DetectedFaceRegion,
        personFilter: PersonFilter,
        minFemaleConfidence: Float = defaultMinFemaleConfidence,
        maxFemaleConfidenceForMale: Float = defaultMaxFemaleForMale
    ) -> Bool {
        guard region.hasModelScore, region.gender != .unknown else { return false }
        let resolved = resolveStrictGender(
            region: region,
            minFemaleConfidence: minFemaleConfidence,
            maxFemaleConfidenceForMale: maxFemaleConfidenceForMale
        )
        switch personFilter {
        case .womenOnly:
            return resolved == .female
        case .menOnly:
            return resolved == .male
        case .womenAndMen:
            return resolved == .female || resolved == .male
        }
    }

    public static func filterRegions(
        _ regions: [DetectedFaceRegion],
        personFilter: PersonFilter,
        minFemaleConfidence: Float = defaultMinFemaleConfidence,
        maxFemaleConfidenceForMale: Float = defaultMaxFemaleForMale
    ) -> (accepted: [DetectedFaceRegion], rejectedBounds: [CGRect]) {
        var accepted: [DetectedFaceRegion] = []
        var rejected: [CGRect] = []

        for var region in regions {
            let resolved = resolveStrictGender(
                region: region,
                minFemaleConfidence: minFemaleConfidence,
                maxFemaleConfidenceForMale: maxFemaleConfidenceForMale
            )
            let matches: Bool
            switch personFilter {
            case .womenOnly:
                matches = resolved == .female
            case .menOnly:
                matches = resolved == .male
            case .womenAndMen:
                matches = resolved == .female || resolved == .male
            }
            if matches {
                region.gender = resolved
                accepted.append(region)
            } else {
                rejected.append(region.bounds)
            }
        }
        return (accepted, rejected)
    }
}

/// Exact Swift counterpart of `SharedGenderTrackState` & `SharedGenderHysteresis`.
public struct GenderTrackState: Sendable, Equatable {
    public let emaFemaleConf: Float
    public let latchedGender: DetectedGender
    public let hasReliableScore: Bool
    public let confirmedFrames: Int
    public let lastClassifiedAtMs: Int64
    public let recentVotes: [DetectedGender]

    public init(
        emaFemaleConf: Float,
        latchedGender: DetectedGender,
        hasReliableScore: Bool,
        confirmedFrames: Int = 0,
        lastClassifiedAtMs: Int64 = 0,
        recentVotes: [DetectedGender] = []
    ) {
        self.emaFemaleConf = emaFemaleConf
        self.latchedGender = latchedGender
        self.hasReliableScore = hasReliableScore
        self.confirmedFrames = confirmedFrames
        self.lastClassifiedAtMs = lastClassifiedAtMs
        self.recentVotes = recentVotes
    }
}

public enum GenderHysteresis {
    public static func resolveGenderWithHysteresis(
        prevState: GenderTrackState?,
        femaleConfidence: Float,
        hasModelScore: Bool,
        viewsConsistent: Bool = true,
        nowMs: Int64 = 0,
        headYawDegrees: Float = 0
    ) -> GenderTrackState {
        if !hasModelScore {
            if let prev = prevState {
                return GenderTrackState(
                    emaFemaleConf: prev.emaFemaleConf,
                    latchedGender: prev.latchedGender,
                    hasReliableScore: prev.hasReliableScore,
                    confirmedFrames: prev.confirmedFrames,
                    lastClassifiedAtMs: nowMs,
                    recentVotes: prev.recentVotes
                )
            }
            return GenderTrackState(
                emaFemaleConf: 0.5,
                latchedGender: .unknown,
                hasReliableScore: false,
                confirmedFrames: 0,
                lastClassifiedAtMs: nowMs
            )
        }

        let rawConf = min(max(femaleConfidence, 0.0), 1.0)
        let isSteepProfile = abs(headYawDegrees) >= 28.0

        let rawVote: DetectedGender
        if !viewsConsistent && rawConf >= 0.34 && rawConf <= 0.66 {
            rawVote = .unknown
        } else if rawConf >= 0.59 {
            rawVote = .female
        } else if rawConf <= 0.41 {
            rawVote = .male
        } else {
            rawVote = .unknown
        }

        guard let prev = prevState, prev.hasReliableScore else {
            let canInstantLock = (viewsConsistent || rawConf >= 0.72 || rawConf <= 0.28) && !isSteepProfile
            let latched: DetectedGender
            if canInstantLock && rawConf >= 0.62 {
                latched = .female
            } else if canInstantLock && rawConf <= 0.38 {
                latched = .male
            } else {
                latched = .unknown
            }
            return GenderTrackState(
                emaFemaleConf: rawConf,
                latchedGender: latched,
                hasReliableScore: true,
                confirmedFrames: latched == .unknown ? 0 : 1,
                lastClassifiedAtMs: nowMs,
                recentVotes: rawVote == .unknown ? [] : [rawVote]
            )
        }

        let prevLatched = prev.latchedGender
        let isOppositeStrong = (prevLatched == .female && rawConf <= 0.18 && !isSteepProfile && viewsConsistent) ||
            (prevLatched == .male && rawConf >= 0.82 && !isSteepProfile && viewsConsistent)

        let alpha: Float
        if isOppositeStrong {
            alpha = 0.82
        } else if prev.confirmedFrames == 0 {
            alpha = 0.55
        } else if isSteepProfile {
            alpha = 0.14
        } else if rawVote == .unknown {
            alpha = 0.20
        } else if rawVote == prevLatched {
            alpha = 0.45
        } else {
            alpha = 0.24
        }

        let nextEma = min(max(prev.emaFemaleConf * (1.0 - alpha) + rawConf * alpha, 0.0), 1.0)
        let updatedVotes = Array((prev.recentVotes + [rawVote]).suffix(7))
        let femaleVotes = updatedVotes.filter { $0 == .female }.count
        let maleVotes = updatedVotes.filter { $0 == .male }.count

        let canSoftSeedOverride = prev.confirmedFrames == 0 && (
            (viewsConsistent && (rawConf >= 0.62 || rawConf <= 0.38)) ||
                rawConf >= 0.74 ||
                rawConf <= 0.26
        )

        let nextLatched: DetectedGender
        if isOppositeStrong {
            nextLatched = rawConf >= 0.5 ? .female : .male
        } else if prevLatched == .unknown {
            if canSoftSeedOverride {
                nextLatched = rawConf >= 0.5 ? .female : .male
            } else if femaleVotes >= 2 && maleVotes == 0 && nextEma >= 0.59 {
                nextLatched = .female
            } else if maleVotes >= 2 && femaleVotes == 0 && nextEma <= 0.41 {
                nextLatched = .male
            } else if femaleVotes >= maleVotes + 2 && nextEma >= 0.61 {
                nextLatched = .female
            } else if maleVotes >= femaleVotes + 2 && nextEma <= 0.39 {
                nextLatched = .male
            } else {
                nextLatched = .unknown
            }
        } else if prevLatched == .female {
            nextLatched = (maleVotes >= 3 && femaleVotes <= 1 && nextEma <= 0.35 && !isSteepProfile) ? .male : .female
        } else {
            nextLatched = (femaleVotes >= 3 && maleVotes <= 1 && nextEma >= 0.65 && !isSteepProfile) ? .female : .male
        }

        let nextConfirmed: Int
        if nextLatched == .unknown {
            nextConfirmed = 0
        } else if nextLatched != prevLatched {
            nextConfirmed = 1
        } else if rawVote == nextLatched || !isSteepProfile {
            nextConfirmed = min(prev.confirmedFrames + 1, 30)
        } else {
            nextConfirmed = prev.confirmedFrames
        }

        return GenderTrackState(
            emaFemaleConf: nextEma,
            latchedGender: nextLatched,
            hasReliableScore: true,
            confirmedFrames: nextConfirmed,
            lastClassifiedAtMs: nowMs,
            recentVotes: updatedVotes
        )
    }
}

/// Exact Swift counterpart of `SharedTemporalGenderStabilizer`.
public final class TemporalGenderStabilizer {
    private let historySize: Int
    private var historyByKey: [String: [DetectedGender]] = [:]

    public init(historySize: Int = 5) {
        self.historySize = historySize
    }

    public func stabilize(_ region: DetectedFaceRegion, indexFallback: Int) -> DetectedFaceRegion {
        let key: String
        if let id = region.trackingId {
            key = "id_\(id)"
        } else {
            key = "pos_\(Int(region.bounds.midX / 60))_\(Int(region.bounds.midY / 60))_\(indexFallback)"
        }

        var queue = historyByKey[key] ?? []
        if queue.count >= historySize {
            queue.removeFirst()
        }
        queue.append(region.gender)
        historyByKey[key] = queue

        let femaleCount = queue.filter { $0 == .female }.count
        let maleCount = queue.filter { $0 == .male }.count

        let stabilized: DetectedGender
        if femaleCount > maleCount && femaleCount >= 2 {
            stabilized = .female
        } else if maleCount > femaleCount && maleCount >= 2 {
            stabilized = .male
        } else if region.gender != .unknown {
            stabilized = region.gender
        } else {
            stabilized = .unknown
        }

        var updated = region
        updated.gender = stabilized
        return updated
    }

    public func clear() {
        historyByKey.removeAll()
    }
}

/// Exact Swift counterpart of `SharedSpeciesFilterRules`.
public enum AnimalAndInanimateExclusionFilter {
    private static let animalTokens: Set<String> = [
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
    ]

    private static let inanimateTokens: Set<String> = [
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
    ]

    private static let broadNonHumanTokens: Set<String> = [
        "mammal", "mammals", "vertebrate", "vertebrates", "organism", "creature"
    ]

    private static let humanTokens: Set<String> = [
        "person", "human", "face", "head", "hair", "beard", "mustache", "smile",
        "selfie", "man", "woman", "girl", "boy", "child", "people", "portrait",
        "clothing", "clothes", "shirt", "dress", "jacket", "outerwear", "coat",
        "hijab", "headscarf", "scarf", "glasses", "sunglasses", "eyewear",
        "eyebrow", "forehead", "cheek", "chin", "neck", "shoulder", "hand",
        "arm", "skin", "crowd", "fashion", "eye", "nose", "mouth", "ear",
        "suit", "necktie", "tie", "tuxedo", "skirt", "gown", "blouse", "abaya"
    ]

    private static let strongMaleCueTokens: Set<String> = ["beard", "mustache", "goatee", "whiskers"]
    private static let bodyMaleCueTokens: Set<String> = ["beard", "mustache", "goatee", "whiskers", "suit", "necktie", "tie", "tuxedo"]
    private static let moderateMaleCueTokens: Set<String> = ["man", "men", "boy", "gentleman"]

    private static let strongFemaleCueTokens: Set<String> = ["hijab", "headscarf", "veil", "lipstick"]
    private static let bodyFemaleCueTokens: Set<String> = ["hijab", "headscarf", "veil", "lipstick", "dress", "gown", "skirt", "miniskirt", "blouse", "abaya", "handbag", "earrings"]
    private static let moderateFemaleCueTokens: Set<String> = ["woman", "women", "girl", "lady"]

    public static func computeAuxiliaryGenderBias(labels: [SubjectLabelScore]) -> Float {
        guard !labels.isEmpty else { return 0 }
        var maleBias: Float = 0
        var femaleBias: Float = 0

        for label in labels {
            let conf = min(max(label.confidence, 0), 1)
            if conf < 0.52 { continue }
            let normalized = label.text.lowercased()
            let tokens = normalized
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }

            if normalized.contains("facial hair") || tokens.contains(where: { strongMaleCueTokens.contains($0) }) {
                maleBias = max(maleBias, 0.24 * conf)
            } else if tokens.contains(where: { moderateMaleCueTokens.contains($0) }) && conf >= 0.62 {
                maleBias = max(maleBias, 0.14 * conf)
            }

            if tokens.contains(where: { strongFemaleCueTokens.contains($0) }) {
                femaleBias = max(femaleBias, 0.16 * conf)
            } else if tokens.contains(where: { moderateFemaleCueTokens.contains($0) }) && conf >= 0.62 {
                femaleBias = max(femaleBias, 0.14 * conf)
            }
        }
        return min(max(femaleBias - maleBias, -0.24), 0.20)
    }

    public static func computeBodyAuxiliaryGenderBias(labels: [SubjectLabelScore]) -> Float {
        guard !labels.isEmpty else { return 0 }
        var maleBias: Float = 0
        var femaleBias: Float = 0

        for label in labels {
            let conf = min(max(label.confidence, 0), 1)
            if conf < 0.54 { continue }
            let normalized = label.text.lowercased()
            let tokens = normalized
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }

            if normalized.contains("facial hair") || tokens.contains(where: { bodyMaleCueTokens.contains($0) }) {
                maleBias = max(maleBias, 0.22 * conf)
            } else if tokens.contains(where: { moderateMaleCueTokens.contains($0) }) && conf >= 0.60 {
                maleBias = max(maleBias, 0.18 * conf)
            }

            if tokens.contains(where: { bodyFemaleCueTokens.contains($0) }) {
                femaleBias = max(femaleBias, 0.20 * conf)
            } else if tokens.contains(where: { moderateFemaleCueTokens.contains($0) }) && conf >= 0.60 {
                femaleBias = max(femaleBias, 0.18 * conf)
            }
        }
        return min(max(femaleBias - maleBias, -0.24), 0.22)
    }

    public static func isNonHumanOrInanimate(
        labels: [SubjectLabelScore],
        isSegmentationBlobWithoutFace: Bool = false
    ) -> Bool {
        guard !labels.isEmpty else { return false }

        var maxAnimal: Float = 0
        var maxInanimate: Float = 0
        var maxBroad: Float = 0
        var maxHuman: Float = 0

        for label in labels {
            let conf = min(max(label.confidence, 0), 1)
            if conf < 0.35 { continue }
            let tokens = label.text.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }

            if tokens.contains(where: { animalTokens.contains($0) }) { maxAnimal = max(maxAnimal, conf) }
            if tokens.contains(where: { inanimateTokens.contains($0) }) { maxInanimate = max(maxInanimate, conf) }
            if tokens.contains(where: { broadNonHumanTokens.contains($0) }) { maxBroad = max(maxBroad, conf) }
            if tokens.contains(where: { humanTokens.contains($0) }) { maxHuman = max(maxHuman, conf) }
        }

        if maxAnimal >= 0.58 && maxHuman < 0.75 { return true }
        if maxAnimal >= 0.38 && maxHuman < maxAnimal + 0.14 { return true }
        if maxInanimate >= 0.40 && maxHuman < maxInanimate + 0.12 { return true }
        if maxBroad >= 0.52 && maxHuman == 0 { return true }
        if isSegmentationBlobWithoutFace && maxHuman < 0.42 { return true }
        return false
    }
}
