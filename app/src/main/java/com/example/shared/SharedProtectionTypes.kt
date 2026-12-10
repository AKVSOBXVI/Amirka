package com.example.shared

import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin cross-platform models (zero Android SDK dependencies).
 * Ready to compile unchanged in Kotlin Multiplatform (`commonMain`) for Android, iPhone, and iPad.
 */
data class NormPoint(
    val x: Float,
    val y: Float
)

data class NormRect(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
    val isEmpty: Boolean get() = right <= left || bottom <= top

    fun intersects(other: NormRect): Boolean =
        left < other.right && right > other.left && top < other.bottom && bottom > other.top

    fun coercedInUnit(): NormRect = NormRect(
        left = left.coerceIn(0f, 1f),
        top = top.coerceIn(0f, 1f),
        right = right.coerceIn(0f, 1f),
        bottom = bottom.coerceIn(0f, 1f)
    )

    fun expanded(padW: Float, padH: Float, clampUnit: Boolean = false): NormRect {
        val r = NormRect(left - padW, top - padH, right + padW, bottom + padH)
        return if (clampUnit) r.coercedInUnit() else r
    }

    companion object {
        val ZERO = NormRect(0f, 0f, 0f, 0f)
    }
}

enum class SharedGender {
    FEMALE,
    MALE,
    UNKNOWN
}

enum class SharedPersonFilter {
    WOMEN_ONLY,
    MEN_ONLY,
    WOMEN_AND_MEN
}

enum class SharedBlurTarget {
    EYES_ONLY,
    FULL_FACE,
    PERSONS_AND_FACES,
    FULL_PERSON
}

enum class SharedBlurStyle {
    GAUSSIAN,
    PIXELATE,
    SOLID_BLACK,
    SOLID_GRAY,
    FROSTED_SOLID
}

enum class SharedSceneChange {
    STATIC,
    MOTION,
    SCENE_CUT
}

enum class SharedObservationLevel(
    val requiredConsecutiveFrames: Int,
    val ttlMs: Long,
    val absenceConfirmFrames: Int
) {
    FAST_RESPONSE(requiredConsecutiveFrames = 1, ttlMs = 360L, absenceConfirmFrames = 3),
    BALANCED_AUDIT(requiredConsecutiveFrames = 2, ttlMs = 320L, absenceConfirmFrames = 3),
    HUMAN_PRECISION(requiredConsecutiveFrames = 3, ttlMs = 260L, absenceConfirmFrames = 2)
}

data class SharedContextualDiffResult(
    val changeType: SharedSceneChange,
    val meanLumaDiff: Float,
    val meanChromaDiff: Float,
    val backgroundScrollDelta: Float,
    val newEntryDetected: Boolean,
    val regionVisualChanges: List<Boolean> = emptyList()
)

data class SharedFacialDetailSignals(
    val lowerFaceTextureContrast: Float = 0f,
    val lightingAsymmetry: Float = 0f,
    val sharpnessScore: Float = 10f
) {
    val detailQualityOk: Boolean
        get() = sharpnessScore >= 4.2f && lightingAsymmetry < 0.34f
}

data class SharedSubjectLabel(
    val text: String,
    val confidence: Float
)

data class SharedFaceCandidate(
    val trackingId: Int?,
    val bounds: NormRect,
    val leftEye: NormPoint? = null,
    val rightEye: NormPoint? = null,
    val eyeHeight: Float = 0f,
    val headEulerAngleZ: Float = 0f,
    val headEulerAngleY: Float = 0f,
    val gender: SharedGender = SharedGender.UNKNOWN,
    val femaleConfidence: Float = 0.5f,
    val hasModelScore: Boolean = true,
    val viewsConsistent: Boolean = true
)

data class SharedFilteredSelection(
    val acceptedRegions: List<SharedFaceCandidate>,
    val rejectedBounds: List<NormRect>
)

enum class TargetDevicePlatform(val displayNameAr: String) {
    ANDROID("أندرويد"),
    IPHONE("آيفون (iOS)"),
    IPAD("آيباد (iPadOS)")
}

/**
 * Explicit capability contract distinguishing Android vs iPhone/iPadOS OS boundaries.
 * iOS & iPadOS strictly disallow drawing system-wide floating blur overlays over other apps,
 * while supporting full-precision local Photo, Video, Share Extension, and In-App Browser protection.
 */
data class PlatformFeatureMatrix(
    val platform: TargetDevicePlatform,
    val supportsPhotoLibraryBlur: Boolean,
    val supportsVideoFileBlur: Boolean,
    val supportsInAppProtectedBrowser: Boolean,
    val supportsShareExtension: Boolean,
    val supportsSystemWideScreenOverlay: Boolean,
    val supportsBroadcastFrameInspection: Boolean,
    val supportsAdaptiveSplitLayout: Boolean,
    val platformNotesAr: String,
    val overlayRestrictionReasonAr: String = "",
    val supportedAlternativesAr: List<String> = emptyList()
) {
    companion object {
        fun forPlatform(platform: TargetDevicePlatform): PlatformFeatureMatrix = when (platform) {
            TargetDevicePlatform.ANDROID -> PlatformFeatureMatrix(
                platform = TargetDevicePlatform.ANDROID,
                supportsPhotoLibraryBlur = true,
                supportsVideoFileBlur = true,
                supportsInAppProtectedBrowser = true,
                supportsShareExtension = true,
                supportsSystemWideScreenOverlay = true,
                supportsBroadcastFrameInspection = true,
                supportsAdaptiveSplitLayout = true,
                platformNotesAr = "يدعم أندرويد جميع المزايا محلياً بما فيها «درع الشاشة» فوق التطبيقات المدعومة.",
                overlayRestrictionReasonAr = "",
                supportedAlternativesAr = listOf(
                    "معالجة الصور والفيديوهات المختارة محلياً",
                    "المتصفح المدمج المحمي داخل التطبيق",
                    "خيار الوسيط (درع الشاشة) فوق التطبيقات المدعومة"
                )
            )
            TargetDevicePlatform.IPHONE -> PlatformFeatureMatrix(
                platform = TargetDevicePlatform.IPHONE,
                supportsPhotoLibraryBlur = true,
                supportsVideoFileBlur = true,
                supportsInAppProtectedBrowser = true,
                supportsShareExtension = true,
                supportsSystemWideScreenOverlay = false,
                supportsBroadcastFrameInspection = true,
                supportsAdaptiveSplitLayout = false,
                platformNotesAr = "«درع الشاشة» فوق سائر التطبيقات غير متاح في iOS بقيد من النظام؛ والبدائل المدعومة على iPhone هي معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج.",
                overlayRestrictionReasonAr = "«درع الشاشة» فوق سائر التطبيقات غير متاح في iOS بقيد من النظام بسبب العزل الأمني (Sandbox).",
                supportedAlternativesAr = listOf(
                    "معالجة الصور والفيديوهات المختارة محلياً (PHPicker + Apple Vision)",
                    "إضافة المشاركة (Share Extension) للوسائط والروابط من Safari أو تطبيق الصور",
                    "المتصفح المدمج المحمي داخل التطبيق (WKWebView)"
                )
            )
            TargetDevicePlatform.IPAD -> PlatformFeatureMatrix(
                platform = TargetDevicePlatform.IPAD,
                supportsPhotoLibraryBlur = true,
                supportsVideoFileBlur = true,
                supportsInAppProtectedBrowser = true,
                supportsShareExtension = true,
                supportsSystemWideScreenOverlay = false,
                supportsBroadcastFrameInspection = true,
                supportsAdaptiveSplitLayout = true,
                platformNotesAr = "«درع الشاشة» فوق سائر التطبيقات غير متاح في iPadOS بقيد من النظام؛ والبدائل المدعومة على iPad هي معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج مع Split View و Stage Manager.",
                overlayRestrictionReasonAr = "«درع الشاشة» فوق سائر التطبيقات غير متاح في iPadOS بقيد من النظام بسبب العزل الأمني (Sandbox).",
                supportedAlternativesAr = listOf(
                    "معالجة الصور والفيديوهات المختارة محلياً (PHPicker + Apple Vision)",
                    "إضافة المشاركة (Share Extension) للوسائط والروابط من Safari أو التطبيقات الأخرى",
                    "المتصفح المدمج المحمي داخل التطبيق (WKWebView) مع Split View و Stage Manager"
                )
            )
        }
    }
}
