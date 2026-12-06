# دليل دعم iPhone و iPad (iOS / iPadOS) — غضّ البصر

تم فصل منطق التمييز والفلترة والتتبع وتحليل المشهد عن واجهات أندرويد داخل حزمة Kotlin خالصة (`com.example.shared`) خالية تماماً من أي استيرادات خاصة بأندرويد، مع توفير وحدات Swift مرجعية مطابقة في `ios/GhaddAlBasarCore/` لتسريع الربط مع Xcode أو عبر Flutter / Kotlin Multiplatform (KMP).

---

## 1. البنية المشتركة المُجهّزة (`com.example.shared`)

جميع قواعد الدقة القصوى التالية أصبحت معزولة في طبقة مستقلة يمكن تصديرها مباشرة كـ **KMP XCFramework** لنظام iOS/iPadOS أو ربطها مع **Flutter MethodChannel**:

| الملف المشترك | الوظيفة الأساسية |
|---|---|
| `app/src/main/java/com/example/shared/SharedProtectionTypes.kt` | نماذج الهندسة (`NormRect`, `NormPoint`)، فئات الفلترة، ومصفوفة القدرات الفعلية لكل منصة (`PlatformFeatureMatrix` لأجهزة Android / iPhone / iPad). |
| `app/src/main/java/com/example/shared/SharedFilteringAndSpeciesEngine.kt` | `SharedStrictFilterEngine` (عتبات `>= 0.62` أنثى و`<= 0.38` ذكر)، `SharedGenderHysteresis` (تثبيت إطاري + تصويت أغلبية + حماية الزوايا الجانبية `yaw >= 28°`)، `SharedTemporalGenderStabilizer`، و`SharedSpeciesFilterRules` (استبعاد الحيوانات والجمادات + إشارات اللباس والحجاب واللحية). |
| `app/src/main/java/com/example/shared/SharedMotionAndBlurPlanner.kt` | `SharedMotionTracker` (تتبع IoU + سرعة + grace `1100ms` + الحفاظ على التتبع عند الابتعاد وتقلص الحجم والحركات الفجائية)، `SharedSceneChangeDetector` (تحليل `8x8 Luma` لكشف التبدل الحقيقي للمشاهد)، و`SharedBlurGeometryPlanner` (هندسة المستطيل دائري الحواف الناعم). |

---

## 2. ما يعمل فعلياً على iPhone و iPad vs ما لا يسمح به نظام iOS

| الميزة | Android | iPhone (iOS) | iPad (iPadOS) | التفاصيل التقنية في Apple |
|---|---|---|---|---|
| **حماية الصور المحلية** | مدعوم بالكامل | **مدعوم بالكامل** | **مدعوم بالكامل** | استخدام `PHPickerViewController` + Apple `Vision` + `model_gender_q.tflite` + `CoreImage`. |
| **معالجة وتصدير الفيديو** | مدعوم بالكامل | **مدعوم بالكامل** | **مدعوم بالكامل** | `AVAssetReader` / `AVAssetWriter` + `Vision` + `SharedMotionTracker` دون تقطيع. |
| **المتصفح الآمن المدمج** | مدعوم بالكامل | **مدعوم بالكامل** | **مدعوم بالكامل** | `WKWebView` مع فحص إطاري مستمر وطبقة تمويه مستطيلة دائرية الحواف داخل حدود التطبيق. |
| **إضافة المشاركة (Share Extension)** | مدعوم | **مدعوم بالكامل** | **مدعوم بالكامل** | استقبال الصور والفيديو والروابط من Safari أو TikTok أو Instagram أو Telegram ومعالجتها فورياً داخل التطبيق أو الإضافة. |
| **تعدد المهام والشاشات الكبيرة** | مدعوم | قياسي | **مدعوم (Split View / Stage Manager)** | واجهة متكيفة عبر `NavigationSplitView` وفحص `horizontalSizeClass == .regular`. |
| **درع الشاشة فوق سائر التطبيقات** | **مدعوم** (`TYPE_APPLICATION_OVERLAY`) | **غير متاح في iOS بقيد النظام** | **غير متاح في iPadOS بقيد النظام** | يمنع عزل التطبيقات (Sandbox) في Apple رسم أي طبقة تمويه فوق تطبيقات أخرى؛ البدائل المدعومة هي معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج (ومحاولات استغلال PiP مرفوضة في App Store). |
| **فحص بث الشاشة (`ReplayKit`)** | عبر `MediaProjection` | متاح للتحليل/التسجيل فقط | متاح للتحليل/التسجيل فقط | `RPBroadcastUploadExtension` يستقبل الإطارات في الذاكرة لتسجيل نسخة مموهة أو حفظها، دون إمكانية رسم غطاء فوق شاشة التطبيقات الأخرى. |

---

## 3. الوحدات المرجعية في `ios/GhaddAlBasarCore/` وخيارات الربط

تم تجهيز 3 وحدات Swift مطابقة بالكامل لمنطق `com.example.shared`:
- `PlatformCapabilities.swift`: مصفوفة قدرات `iPhone` و`iPad` (`overlayRestrictionReasonAr` و`supportedAlternativesAr`).
- `StrictGenderAndSpeciesFilter.swift`: `StrictPersonFilterEngine` (`>= 0.62` أنثى و`<= 0.38` ذكر، مع `matchesFilter`)، `GenderHysteresis` (تثبيت إطاري + تصويت أغلبية + حماية زوايا الجانب `yaw >= 28°`)، `TemporalGenderStabilizer`، و`AnimalAndInanimateExclusionFilter` (استبعاد الحيوانات والجمادات + إشارات اللباس والحجاب واللحية).
- `VisionGenderBlurEngine.swift`: `SceneChangeDetector`، `AppleMotionTracker` (تتبع مستمر + `evictTracksOverlapping` لإسقاط غير المطابق فوراً)، `BlurGeometryPlanner`، `RoundedRectBlurRenderer` (تمويه مستطيل دائري الحواف ناعم عبر `CoreImage`)، ومنسّق الإطارات `AppleMediaFramePipeline`.

### الخيار أ: Kotlin Multiplatform (KMP) + SwiftUI (الأقوى — مشاركة 100% للخوارزميات)
1. تحويل حزمة `com.example.shared` إلى وحدة KMP (`shared`) تبني `GhaddShared.xcframework`.
2. في Xcode (مشروع iOS / iPadOS):
   - استخدام ملفات `ios/GhaddAlBasarCore/` المرجعية.
   - نسخ نموذج التصنيف الموجود جاهزاً في المشروع `app/src/main/assets/model_gender_q.tflite` إلى حزمة Xcode (`Bundle.main`).
   - استبدال ML Kit بـ Apple `Vision`:
     - `VNDetectFaceLandmarksRequest` (بديل Face Detection + مواقع العينين والزوايا `yaw`/`roll`)
     - `VNGeneratePersonSegmentationRequest` (بديل Selfie Segmentation)
     - `VNClassifyImageRequest` (بديل Image Labeling لتغذية `AnimalAndInanimateExclusionFilter`)
   - تشغيل التمويه في GPU عبر `CoreImage` (`CIGaussianBlur` + `CIBlendWithMask` مع حواف ناعمة بنفس نسب `BlurGeometryPlanner`).

### الخيار ب: Flutter (UI مشترك + Native Swift/Kotlin Channels)
1. واجهة Flutter متجاوبة لـ iPhone و iPad (`LayoutBuilder` / `NavigationRail` على iPad).
2. استدعاء `com.example.shared` + `PersonDetectorEngine` على أندرويد عبر `MethodChannel`، واستدعاء `AppleMediaFramePipeline` على iPhone/iPad عبر نفس القناة، مع استخدام `PlatformFeatureMatrix.forPlatform(...)` لإخفاء خيار «درع الشاشة فوق التطبيقات» في iOS وإظهار البدائل المدعومة: معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج.
