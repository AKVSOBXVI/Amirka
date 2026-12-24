package com.example.domain.model

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import androidx.annotation.Keep
import com.example.shared.NormPoint
import com.example.shared.NormRect
import com.example.shared.SharedFaceCandidate
import com.example.shared.SharedGender
import com.example.shared.SharedObservationLevel
import com.example.shared.SharedPersonFilter
import com.example.shared.SharedStrictFilterEngine
import com.example.shared.SharedTemporalGenderStabilizer
import com.google.firebase.Timestamp
import com.google.firebase.firestore.DocumentId
import com.google.firebase.firestore.IgnoreExtraProperties
import com.google.firebase.firestore.ServerTimestamp

import kotlin.math.roundToInt

enum class BlurStyle(val titleAr: String, val subtitleAr: String) {
    GAUSSIAN("ضبابي ناعم", "تمويه غاوسي سلس يحافظ على هدوء الصورة"),
    PIXELATE("بيكسلات", "نقاط فسيفساء دقيقة لإخفاء الملامح"),
    SOLID_BLACK("لون أسود", "تعتيم أسود كامل دون أي تفاصيل"),
    SOLID_GRAY("لون رمادي", "تعتيم رمادي هادئ دون أي تفاصيل"),
    FROSTED_SOLID("تعتيم كامل", "غطاء متكامل بلون هادئ دون أي تفاصيل");

    companion object {
        val primaryStyles: List<BlurStyle> = listOf(GAUSSIAN, PIXELATE, SOLID_BLACK, SOLID_GRAY)
    }
}

enum class BlurTarget(val titleAr: String, val subtitleAr: String) {
    EYES_ONLY("تمويه الأعين", "تمويه ضبابي حقيقي يمتد بنعومة من بداية العين اليمنى إلى نهاية العين اليسرى"),
    FULL_FACE("الوجه بالكامل", "تمويه متدرج يتبع شكل الوجه الطبيعي دون مربعات أو إطارات"),
    PERSONS_AND_FACES("الأشخاص والوجوه", "أعلى تغطية: يجمع بين تحديد الجسم وتمويه الوجوه"),
    FULL_PERSON("الأشخاص بالكامل", "تحديد جسم الشخص كاملاً وعزله عن الخلفية")
}

enum class PersonFilter(val titleAr: String, val shortHintAr: String) {
    WOMEN_ONLY("النساء فقط", "تطبيق التمويه على النساء فقط حسب التقدير البصري للوجه"),
    MEN_ONLY("الرجال فقط", "تطبيق التمويه على الرجال فقط حسب التقدير البصري للوجه"),
    WOMEN_AND_MEN("النساء والرجال معاً", "تطبيق التمويه على جميع الأشخاص المكتشفين")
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

/**
 * نتيجة الفلترة الصارمة حسب خيار المستخدم (النساء فقط / الرجال فقط / كلاهما)
 * مع عزل العناصر غير المطابقة أو غير المؤكدة في rejectedBounds.
 */
data class FilteredFaceSelection(
    val acceptedRegions: List<DetectedFaceRegion>,
    val rejectedBounds: List<RectF>
) {
    val acceptedBounds: List<RectF>
        get() = acceptedRegions.map { it.bounds }
}

enum class LimbCategory {
    HAND_ARM,
    LEG_FOOT
}

data class LimbBlurRegion(
    val centerX: Float,
    val centerY: Float,
    val halfLength: Float,
    val halfThickness: Float,
    val angleDeg: Float,
    val category: LimbCategory,
    val gender: DetectedGender = DetectedGender.UNKNOWN,
    val femaleConfidence: Float = 0.5f,
    val confirmedHuman: Boolean = (gender != DetectedGender.UNKNOWN)
) {
    fun boundingRect(): RectF {
        val rad = Math.toRadians(angleDeg.toDouble())
        val cosA = kotlin.math.abs(kotlin.math.cos(rad)).toFloat()
        val sinA = kotlin.math.abs(kotlin.math.sin(rad)).toFloat()
        val extX = halfLength * cosA + halfThickness * sinA
        val extY = halfLength * sinA + halfThickness * cosA
        return RectF(centerX - extX, centerY - extY, centerX + extX, centerY + extY)
    }
}

internal fun DetectedGender.toShared(): SharedGender = when (this) {
    DetectedGender.FEMALE -> SharedGender.FEMALE
    DetectedGender.MALE -> SharedGender.MALE
    DetectedGender.UNKNOWN -> SharedGender.UNKNOWN
}

internal fun SharedGender.toAndroid(): DetectedGender = when (this) {
    SharedGender.FEMALE -> DetectedGender.FEMALE
    SharedGender.MALE -> DetectedGender.MALE
    SharedGender.UNKNOWN -> DetectedGender.UNKNOWN
}

internal fun PersonFilter.toShared(): SharedPersonFilter = when (this) {
    PersonFilter.WOMEN_ONLY -> SharedPersonFilter.WOMEN_ONLY
    PersonFilter.MEN_ONLY -> SharedPersonFilter.MEN_ONLY
    PersonFilter.WOMEN_AND_MEN -> SharedPersonFilter.WOMEN_AND_MEN
}

internal fun RectF.toNormRect(): NormRect = NormRect(left, top, right, bottom)
internal fun NormRect.toRectF(): RectF = RectF(left, top, right, bottom)

internal fun AiObservationLevel.toShared(): SharedObservationLevel = when (this) {
    AiObservationLevel.FAST_RESPONSE -> SharedObservationLevel.FAST_RESPONSE
    AiObservationLevel.BALANCED_AUDIT -> SharedObservationLevel.BALANCED_AUDIT
    AiObservationLevel.HUMAN_PRECISION -> SharedObservationLevel.HUMAN_PRECISION
}

/**
 * محرك فلترة صارم يمنع الخلط بين الرجل والمرأة والجمادات والحيوانات،
 * ويعتمد على عتبات ثقة واضحة مشتركة مع iOS و iPadOS لتقليل الأخطاء العشوائية.
 */
object StrictPersonFilterEngine {

    fun resolveThresholdsForSettings(
        personFilter: PersonFilter,
        observationLevel: AiObservationLevel,
        confidenceThreshold: Float
    ): Pair<Float, Float> = SharedStrictFilterEngine.resolveThresholds(
        personFilter = personFilter.toShared(),
        observationLevel = observationLevel.toShared(),
        confidenceThreshold = confidenceThreshold
    )

    /**
     * يحسم نوع الوجه اعتماداً على التصنيف والاحتمالية مع عتبة أمان صارمة.
     */
    fun resolveStrictGender(
        region: DetectedFaceRegion,
        minFemaleConfidence: Float = SharedStrictFilterEngine.DEFAULT_MIN_FEMALE_CONFIDENCE,
        maxFemaleConfidenceForMale: Float = SharedStrictFilterEngine.DEFAULT_MAX_FEMALE_FOR_MALE
    ): DetectedGender = SharedStrictFilterEngine.resolveStrictGender(
        gender = region.gender.toShared(),
        femaleConfidence = region.femaleConfidence,
        minFemaleConfidence = minFemaleConfidence,
        maxFemaleConfidenceForMale = maxFemaleConfidenceForMale
    ).toAndroid()

    /**
     * يفلتر الوجوه المكتشفة بحيث يُمَوَّه فقط ما يطابق PersonFilter المحدد بدقة.
     */
    fun filterRegions(
        regions: List<DetectedFaceRegion>,
        personFilter: PersonFilter,
        minFemaleConfidence: Float = SharedStrictFilterEngine.DEFAULT_MIN_FEMALE_CONFIDENCE,
        maxFemaleConfidenceForMale: Float = SharedStrictFilterEngine.DEFAULT_MAX_FEMALE_FOR_MALE,
        blurUnknownFallback: Boolean = false
    ): FilteredFaceSelection {
        val accepted = ArrayList<DetectedFaceRegion>(regions.size)
        val rejected = ArrayList<RectF>()

        for (region in regions) {
            if (region.isRevealingBodyOverride) {
                accepted.add(region.copy(isFullBodyFallback = true))
                continue
            }

            val resolvedGender = resolveStrictGender(
                region = region,
                minFemaleConfidence = minFemaleConfidence,
                maxFemaleConfidenceForMale = maxFemaleConfidenceForMale
            )

            val matchesFilter = when (personFilter) {
                PersonFilter.WOMEN_ONLY ->
                    resolvedGender == DetectedGender.FEMALE ||
                        (blurUnknownFallback && resolvedGender == DetectedGender.UNKNOWN && region.beardMustacheScore < 0.22f)
                PersonFilter.MEN_ONLY ->
                    resolvedGender == DetectedGender.MALE ||
                        (blurUnknownFallback && resolvedGender == DetectedGender.UNKNOWN)
                PersonFilter.WOMEN_AND_MEN ->
                    resolvedGender == DetectedGender.FEMALE ||
                        resolvedGender == DetectedGender.MALE ||
                        (blurUnknownFallback && resolvedGender == DetectedGender.UNKNOWN)
            }

            if (matchesFilter) {
                accepted.add(region.copy(gender = resolvedGender))
            } else {
                rejected.add(RectF(region.bounds))
            }
        }

        return FilteredFaceSelection(
            acceptedRegions = accepted,
            rejectedBounds = rejected
        )
    }

    fun filterLimbRegions(
        limbs: List<LimbBlurRegion>,
        personFilter: PersonFilter,
        minFemaleConfidence: Float = SharedStrictFilterEngine.DEFAULT_MIN_FEMALE_CONFIDENCE,
        maxFemaleConfidenceForMale: Float = SharedStrictFilterEngine.DEFAULT_MAX_FEMALE_FOR_MALE
    ): List<LimbBlurRegion> {
        if (limbs.isEmpty()) return emptyList()
        return limbs.filter { limb ->
            val resolved = SharedStrictFilterEngine.resolveStrictGender(
                gender = limb.gender.toShared(),
                femaleConfidence = limb.femaleConfidence,
                minFemaleConfidence = minFemaleConfidence,
                maxFemaleConfidenceForMale = maxFemaleConfidenceForMale
            ).toAndroid()
            when (personFilter) {
                PersonFilter.WOMEN_ONLY -> resolved == DetectedGender.FEMALE
                PersonFilter.MEN_ONLY -> resolved == DetectedGender.MALE
                PersonFilter.WOMEN_AND_MEN ->
                    resolved == DetectedGender.FEMALE || resolved == DetectedGender.MALE || limb.confirmedHuman
            }
        }
    }

    /**
     * Zero-leak eligibility gate: returns only subjects that both match the selected
     * filter and are firmly locked (isLockedEligible == true).
     */
    fun filterStrictlyLockedEligible(
        regions: List<DetectedFaceRegion>
    ): List<DetectedFaceRegion> = regions.filter { it.isLockedEligible }
}

/**
 * مثبت زمني لتقليل تذبذب التصنيف عبر الإطارات المتتالية في الفيديو والشاشة المباشرة (مرتبط بالنواة المشتركة).
 */
class TemporalGenderStabilizer(
    historySize: Int = 5
) {
    private val shared = SharedTemporalGenderStabilizer(historySize)

    fun stabilize(region: DetectedFaceRegion, indexFallback: Int): DetectedFaceRegion {
        val candidate = SharedFaceCandidate(
            trackingId = region.trackingId,
            bounds = region.bounds.toNormRect(),
            leftEye = region.leftEyeCenter?.let { NormPoint(it.x, it.y) },
            rightEye = region.rightEyeCenter?.let { NormPoint(it.x, it.y) },
            eyeHeight = region.eyeHeight,
            headEulerAngleZ = region.headEulerAngleZ,
            headEulerAngleY = region.headEulerAngleY,
            gender = region.gender.toShared(),
            femaleConfidence = region.femaleConfidence
        )
        val stabilized = shared.stabilize(candidate, indexFallback)
        return region.copy(gender = stabilized.gender.toAndroid())
    }

    fun clear() {
        shared.clear()
    }
}

enum class PowerProfile(
    val titleAr: String,
    val subtitleAr: String,
    val maxImageDimension: Int,
    val videoTargetFps: Int,
    val maxVideoDimension: Int,
    val shieldIntervalMs: Long
) {
    BATTERY_SAVER(
        titleAr = "موفر للبطارية",
        subtitleAr = "أقل استهلاك للطاقة (دقة 1080px • 12 إطار/ث)",
        maxImageDimension = 1080,
        videoTargetFps = 12,
        maxVideoDimension = 720,
        shieldIntervalMs = 60L
    ),
    BALANCED(
        titleAr = "متوازن (موصى به)",
        subtitleAr = "توازن مثالي بين السرعة والدقة (1440px • 18 إطار/ث)",
        maxImageDimension = 1440,
        videoTargetFps = 18,
        maxVideoDimension = 960,
        shieldIntervalMs = 32L
    ),
    HIGH_PRECISION(
        titleAr = "دقة عالية",
        subtitleAr = "أقصى وضوح واكتشاف للوجوه البعيدة (1920px • 24 إطار/ث)",
        maxImageDimension = 1920,
        videoTargetFps = 24,
        maxVideoDimension = 1080,
        shieldIntervalMs = 16L
    )
}

enum class AiObservationLevel(
    val titleAr: String,
    val subtitleAr: String,
    val requiredConsecutiveFrames: Int,
    val ttlMs: Long,
    val absenceConfirmFrames: Int
) {
    FAST_RESPONSE(
        titleAr = "استجابة سريعة",
        subtitleAr = "تمويه فوري بمجرد الرصد الأولي",
        requiredConsecutiveFrames = 1,
        ttlMs = 360L,
        absenceConfirmFrames = 3
    ),
    BALANCED_AUDIT(
        titleAr = "تدقيق متوازن",
        subtitleAr = "يتحقق من اتساق الملامح عبر إطارين قبل التثبيت",
        requiredConsecutiveFrames = 2,
        ttlMs = 320L,
        absenceConfirmFrames = 3
    ),
    HUMAN_PRECISION(
        titleAr = "رؤية بشرية دقيقة (فقط الهدف)",
        subtitleAr = "مقارنة سياقية عميقة وتثبيت متعدد الإطارات لمنع تمويه الرجال بالخطأ",
        requiredConsecutiveFrames = 3,
        ttlMs = 260L,
        absenceConfirmFrames = 2
    )
}

enum class ThemePreference(val titleAr: String) {
    SYSTEM("تلقائي حسب النظام"),
    LIGHT("الوضع الفاتح"),
    DARK("الوضع الداكن")
}

data class AppSettings(
    val blurStyle: BlurStyle = BlurStyle.GAUSSIAN,
    val blurTarget: BlurTarget = BlurTarget.FULL_FACE,
    val personFilter: PersonFilter = PersonFilter.WOMEN_AND_MEN,
    val blurIntensity: Float = 0.78f,
    val grayscaleBlur: Boolean = false,
    val powerProfile: PowerProfile = PowerProfile.BALANCED,
    val themePreference: ThemePreference = ThemePreference.DARK,
    val autoScanBrowser: Boolean = true,
    val autoTriggerProtectedApps: Boolean = true,
    val nonPersonalizedAdsOnly: Boolean = false,
    val enabledProtectedApps: Set<String> = DEFAULT_PROTECTED_IDS,
    val aiObservationLevel: AiObservationLevel = AiObservationLevel.HUMAN_PRECISION,
    val confidenceThreshold: Float = 0.75f,
    val immediateClearOnAbsence: Boolean = true,
    val blurImageHands: Boolean = true,
    val blurImageLegs: Boolean = true,
    val aiAutoBlurStrength: Boolean = true,
    val showTrackingIndicator: Boolean = false,
    val autoShieldPackages: Set<String> = emptySet(),
    val blurUnknownFallback: Boolean = true
) {
    val blurStrengthLevel: Int
        get() = intensityToLevel(blurIntensity)

    val effectiveAbsenceConfirmFrames: Int
        get() = if (immediateClearOnAbsence) 1 else aiObservationLevel.absenceConfirmFrames

    val effectiveStaleBoxTtlMs: Long
        get() = if (immediateClearOnAbsence) 200L else aiObservationLevel.ttlMs

    companion object {
        const val MIN_CONFIDENCE_THRESHOLD = 0.55f
        const val MAX_CONFIDENCE_THRESHOLD = 0.90f
        const val DEFAULT_CONFIDENCE_THRESHOLD = 0.75f
        val DEFAULT_PROTECTED_IDS = setOf(
            "tiktok", "instagram", "youtube", "telegram",
            "facebook", "snapchat", "whatsapp", "x"
        )

        fun intensityToLevel(intensity: Float): Int {
            val norm = ((intensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
            return (norm * 9f).roundToInt().coerceIn(0, 9) + 1
        }

        fun levelToIntensity(level: Int): Float {
            val clamped = level.coerceIn(1, 10)
            return (0.25f + (clamped - 1) * (0.75f / 9f)).coerceIn(0.25f, 1.0f)
        }
    }
}

enum class ProtectedAppCategory(val titleAr: String) {
    SHORT_VIDEO("منصات الفيديو والمقاطع القصيرة"),
    SOCIAL_CHAT("التواصل والمراسلة"),
    BROWSER("المتصفحات المثبتة")
}

data class ProtectedAppEntry(
    val id: String,
    val displayNameAr: String,
    val category: ProtectedAppCategory,
    val installedPackage: String?,
    val installedLabel: String?,
    val isEnabled: Boolean,
    val supportsContinuousReels: Boolean,
    val caveatNoteAr: String? = null
) {
    val isInstalled: Boolean get() = installedPackage != null
}

data class AutoShieldAppCandidate(
    val packageName: String,
    val label: String,
    val isSelected: Boolean,
    val isKnownProtected: Boolean = false
)

data class ProcessingStats(
    val photosProtected: Int = 0,
    val videosProtected: Int = 0,
    val browserScansProtected: Int = 0,
    val peopleBlurredTotal: Int = 0
)

data class DetectionMaskResult(
    val maskBitmap: Bitmap?,
    val faceBounds: List<RectF>,
    val personCoveragePercent: Int,
    val detectedFacesCount: Int,
    val processingTimeMs: Long,
    val faceRegions: List<DetectedFaceRegion> = emptyList(),
    val rejectedFaceBounds: List<RectF> = emptyList(),
    val limbRegions: List<LimbBlurRegion> = emptyList(),
    val hasForegroundPersonPresence: Boolean = false
) {
    val hasDetectedPeople: Boolean
        get() = detectedFacesCount > 0 || faceRegions.isNotEmpty() || limbRegions.isNotEmpty() || personCoveragePercent >= 2

    val hasFilteredTargetPeople: Boolean
        get() = faceRegions.isNotEmpty() || faceBounds.isNotEmpty() || limbRegions.isNotEmpty()
}

sealed interface ImageStudioState {
    data object Empty : ImageStudioState
    data object Loading : ImageStudioState
    data class Ready(
        val sourceUriString: String,
        val originalBitmap: Bitmap,
        val blurredBitmap: Bitmap,
        val detection: DetectionMaskResult,
        val savedSuccessfully: Boolean = false,
        val isCameraCapture: Boolean = false
    ) : ImageStudioState
    data class Error(val messageAr: String) : ImageStudioState
}

sealed interface VideoStudioState {
    data object Empty : VideoStudioState
    data class Selected(
        val sourceUriString: String,
        val durationMs: Long,
        val width: Int,
        val height: Int
    ) : VideoStudioState
    data class Processing(
        val sourceUriString: String,
        val progress: Float,
        val currentFrame: Int,
        val totalFrames: Int,
        val detectedPeopleFrames: Int
    ) : VideoStudioState
    data class Completed(
        val sourceUriString: String,
        val outputFilePath: String,
        val durationMs: Long,
        val detectedPeopleFrames: Int,
        val totalFrames: Int,
        val savedToGallery: Boolean = false
    ) : VideoStudioState
    data class Error(val messageAr: String, val sourceUriString: String? = null) : VideoStudioState
}

sealed interface ScreenShieldStatus {
    data object Inactive : ScreenShieldStatus
    data class Active(
        val isPaused: Boolean,
        val detectedRegions: Int,
        val lastScanMs: Long,
        val isAutoLocked: Boolean = false,
        val isManualSession: Boolean = true,
        val foregroundPackage: String? = null
    ) : ScreenShieldStatus
    data class Error(val messageAr: String) : ScreenShieldStatus
}

@Keep
@IgnoreExtraProperties
data class UserAccountProfile(
    @DocumentId val id: String = "",
    val userId: String = "",
    val email: String? = null,
    val displayName: String? = null,
    @ServerTimestamp val createdAt: Timestamp? = null,
    @ServerTimestamp val updatedAt: Timestamp? = null
)

sealed interface AccountUiState {
    data object Loading : AccountUiState
    data class Ready(val profile: UserAccountProfile) : AccountUiState
    data class Error(val messageAr: String) : AccountUiState
}
