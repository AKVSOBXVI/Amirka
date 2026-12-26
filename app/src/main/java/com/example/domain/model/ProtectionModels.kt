package com.example.domain.model

import android.graphics.PointF
import android.graphics.RectF
import kotlin.math.abs

enum class PersonFilter(val displayNameAr: String) {
    WOMEN_ONLY("النساء فقط"),
    MEN_ONLY("الرجال فقط"),
    WOMEN_AND_MEN("النساء والرجال")
}

enum class BlurTarget(val displayNameAr: String) {
    EYES_ONLY("منطقة العينين"),
    FULL_FACE("الوجه بالكامل"),
    FULL_PERSON("الشخص بالكامل"),
    PERSONS_AND_FACES("الأشخاص والوجوه")
}

enum class BlurStyle(val displayNameAr: String) {
    GAUSSIAN("ضبابي ناعم"),
    PIXELATE("فسيفساء"),
    FROSTED_SOLID("تعتيم متكامل"),
    SOLID_GRAY("رمادي صلب"),
    SOLID_BLACK("أسود صلب")
}

enum class PowerProfile(val displayNameAr: String) {
    BATTERY_SAVER("توفير البطارية"),
    BALANCED("متوازن"),
    MAX_SPEED("أقصى سرعة")
}

enum class DetectedGender {
    FEMALE,
    MALE,
    UNKNOWN
}

enum class TrackMatchState {
    MATCHED_LOCKED,
    PENDING_TRIAGE,
    EXCLUDED
}

enum class ScreenShieldStatus {
    STOPPED,
    RUNNING,
    PAUSED,
    ERROR
}

data class DetectedFaceRegion(
    val trackingId: Int?,
    val bounds: RectF,
    val faceContour: List<PointF> = emptyList(),
    val leftEyeCenter: PointF? = null,
    val rightEyeCenter: PointF? = null,
    val rightEyeOuterCorner: PointF? = null,
    val leftEyeOuterCorner: PointF? = null,
    val eyeWidth: Float = 0f,
    val eyeHeight: Float = 0f,
    val headEulerAngleZ: Float = 0f,
    val headEulerAngleY: Float = 0f,
    val gender: DetectedGender = DetectedGender.UNKNOWN,
    val femaleConfidence: Float = 0.5f,
    val facialFeaturesBounds: RectF? = null,
    val facialFeaturesContour: List<PointF> = emptyList(),
    val isFullBodyFallback: Boolean = false,
    val matchState: TrackMatchState = TrackMatchState.PENDING_TRIAGE,
    val isEligibleMatch: Boolean = false,
    val beardMustacheScore: Float = 0f,
    val childScore: Float = 0f,
    val voiceFemaleScore: Float? = null,
    val voiceMaleScore: Float? = null,
    val isRevealingBodyOverride: Boolean = false
) {
    val isLockedEligible: Boolean
        get() = isEligibleMatch && matchState == TrackMatchState.MATCHED_LOCKED
}

data class StrictFilterResult(
    val approvedFaces: List<DetectedFaceRegion>,
    val rejectedBounds: List<RectF>,
    val hasRevealingOverride: Boolean = false
)

data class AppSettings(
    val personFilter: PersonFilter = PersonFilter.WOMEN_ONLY,
    val blurTarget: BlurTarget = BlurTarget.FULL_FACE,
    val blurStyle: BlurStyle = BlurStyle.GAUSSIAN,
    val blurIntensity: Float = 0.85f,
    val grayscaleBlur: Boolean = false,
    val powerProfile: PowerProfile = PowerProfile.BALANCED,
    val showTrackingIndicator: Boolean = false,
    val autoShieldEnabled: Boolean = false,
    val protectedPackages: Set<String> = emptySet(),
    val photosProtected: Int = 0,
    val videosProtected: Int = 0,
    val elementsBlurred: Int = 0,
    val shieldStatus: ScreenShieldStatus = ScreenShieldStatus.STOPPED
)

object StrictPersonFilterEngine {
    fun filterFaces(
        faces: List<DetectedFaceRegion>,
        personFilter: PersonFilter
    ): StrictFilterResult {
        val approved = ArrayList<DetectedFaceRegion>(faces.size)
        val rejected = ArrayList<RectF>()
        var hasOverride = false
        for (face in faces) {
            if (face.trackingId == null || face.trackingId < 0) {
                rejected.add(face.bounds)
                continue
            }
            if (face.isRevealingBodyOverride) {
                hasOverride = true
                approved.add(face.copy(isEligibleMatch = true, matchState = TrackMatchState.MATCHED_LOCKED))
                continue
            }
            val match = when (personFilter) {
                PersonFilter.WOMEN_ONLY -> face.gender == DetectedGender.FEMALE && face.beardMustacheScore <= 0.08f
                PersonFilter.MEN_ONLY -> face.gender == DetectedGender.MALE
                PersonFilter.WOMEN_AND_MEN -> face.gender != DetectedGender.UNKNOWN
            }
            if (match) {
                approved.add(face.copy(isEligibleMatch = true, matchState = TrackMatchState.MATCHED_LOCKED))
            } else {
                rejected.add(face.bounds)
            }
        }
        return StrictFilterResult(approved, rejected, hasOverride)
    }

    fun isEligible(
        gender: DetectedGender,
        personFilter: PersonFilter,
        isRevealingOverride: Boolean = false,
        beardMustacheScore: Float = 0f
    ): Boolean {
        if (isRevealingOverride) return true
        return when (personFilter) {
            PersonFilter.WOMEN_ONLY -> gender == DetectedGender.FEMALE && beardMustacheScore <= 0.08f
            PersonFilter.MEN_ONLY -> gender == DetectedGender.MALE
            PersonFilter.WOMEN_AND_MEN -> gender != DetectedGender.UNKNOWN
        }
    }
}

class TemporalGenderStabilizer(
    private val expiryMs: Long = 3_600_000L
) {
    private data class TrackMemory(
        var smoothedFemaleProb: Float,
        var lastGender: DetectedGender,
        var lastSeenMs: Long,
        var isRevealingOverride: Boolean = false
    )

    private val tracks = HashMap<Int, TrackMemory>()

    fun update(
        trackingId: Int,
        femaleProb: Float,
        nowMs: Long,
        beardMustacheScore: Float = 0f,
        isRevealingOverride: Boolean = false
    ): DetectedGender {
        evictExpired(nowMs)
        val clamped = femaleProb.coerceIn(0f, 1f)
        val existing = tracks[trackingId]
        val smoothed = if (existing == null) clamped else existing.smoothedFemaleProb * 0.45f + clamped * 0.55f
        val override = isRevealingOverride || (existing?.isRevealingOverride == true)
        val gender = when {
            beardMustacheScore > 0.25f -> DetectedGender.MALE
            smoothed > 0.54f && beardMustacheScore <= 0.08f -> DetectedGender.FEMALE
            smoothed < 0.46f -> DetectedGender.MALE
            existing != null && abs(smoothed - 0.5f) < 0.04f -> existing.lastGender
            else -> DetectedGender.UNKNOWN
        }
        tracks[trackingId] = TrackMemory(smoothed, gender, nowMs, override)
        return gender
    }

    fun getSmoothedProbability(trackingId: Int): Float? = tracks[trackingId]?.smoothedFemaleProb

    fun isOverrideLocked(trackingId: Int): Boolean = tracks[trackingId]?.isRevealingOverride == true

    fun evictExpired(nowMs: Long) {
        val it = tracks.entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            if (nowMs - e.value.lastSeenMs > expiryMs) it.remove()
        }
    }

    fun clear() = tracks.clear()
}
