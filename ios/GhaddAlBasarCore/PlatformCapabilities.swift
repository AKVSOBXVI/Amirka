import Foundation
#if canImport(UIKit)
import UIKit
#endif

/// Mirrors `TargetDevicePlatform` and `PlatformFeatureMatrix` from `com.example.shared`.
/// Reflects actual Apple iOS/iPadOS sandbox boundaries honestly.
public enum AppleDeviceFormFactor: String, Codable, Sendable {
    case iPhone
    case iPad

    #if canImport(UIKit)
    @MainActor
    public static var current: AppleDeviceFormFactor {
        UIDevice.current.userInterfaceIdiom == .pad ? .iPad : .iPhone
    }
    #endif
}

public struct ApplePlatformCapabilities: Sendable, Equatable {
    public let formFactor: AppleDeviceFormFactor
    public let supportsPhotoLibraryBlur: Bool
    public let supportsVideoFileBlur: Bool
    public let supportsInAppProtectedBrowser: Bool
    public let supportsShareExtension: Bool
    /// Strictly `false` on iOS & iPadOS: Apple prohibits floating overlays over third-party apps.
    public let supportsSystemWideScreenOverlay: Bool
    /// `RPBroadcastUploadExtension` can inspect frames in memory/record blurred output, not overlay other apps.
    public let supportsBroadcastExtensionProcessing: Bool
    public let supportsSplitViewAndStageManager: Bool
    public let overlayRestrictionReasonAr: String
    public let supportedAlternativesAr: [String]
    public let localizedGuidanceAr: String

    public static func forDevice(_ formFactor: AppleDeviceFormFactor) -> ApplePlatformCapabilities {
        switch formFactor {
        case .iPhone:
            return ApplePlatformCapabilities(
                formFactor: .iPhone,
                supportsPhotoLibraryBlur: true,
                supportsVideoFileBlur: true,
                supportsInAppProtectedBrowser: true,
                supportsShareExtension: true,
                supportsSystemWideScreenOverlay: false,
                supportsBroadcastExtensionProcessing: true,
                supportsSplitViewAndStageManager: false,
                overlayRestrictionReasonAr: "«درع الشاشة» فوق سائر التطبيقات غير متاح في iOS بقيد من النظام بسبب العزل الأمني (Sandbox).",
                supportedAlternativesAr: [
                    "معالجة الصور والفيديوهات المختارة محلياً (PHPicker + Apple Vision)",
                    "إضافة المشاركة (Share Extension) للوسائط والروابط",
                    "المتصفح المدمج المحمي داخل التطبيق (WKWebView)"
                ],
                localizedGuidanceAr: "«درع الشاشة» فوق سائر التطبيقات غير متاح في iOS بقيد من النظام؛ والبدائل المدعومة على iPhone هي معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج."
            )
        case .iPad:
            return ApplePlatformCapabilities(
                formFactor: .iPad,
                supportsPhotoLibraryBlur: true,
                supportsVideoFileBlur: true,
                supportsInAppProtectedBrowser: true,
                supportsShareExtension: true,
                supportsSystemWideScreenOverlay: false,
                supportsBroadcastExtensionProcessing: true,
                supportsSplitViewAndStageManager: true,
                overlayRestrictionReasonAr: "«درع الشاشة» فوق سائر التطبيقات غير متاح في iPadOS بقيد من النظام بسبب العزل الأمني (Sandbox).",
                supportedAlternativesAr: [
                    "معالجة الصور والفيديوهات المختارة محلياً (PHPicker + Apple Vision)",
                    "إضافة المشاركة (Share Extension) للوسائط والروابط",
                    "المتصفح المدمج المحمي مع Split View و Stage Manager"
                ],
                localizedGuidanceAr: "«درع الشاشة» فوق سائر التطبيقات غير متاح في iPadOS بقيد من النظام؛ والبدائل المدعومة على iPad هي معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج مع Split View و Stage Manager."
            )
        }
    }
}
