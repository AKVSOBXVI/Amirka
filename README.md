# تطبيق غضّ البصر (Ghadd Al-Basar)

تطبيق Android أصلي (Kotlin + Jetpack Compose) للتمويه البصري المحلي وحماية الخصوصية على الجهاز.

## التنزيل المباشر لهواتف Android (APK)

بعد رفع المشروع إلى الفرع `main` واكتمال البناء التلقائي في **GitHub Actions**، يصبح ملف APK جاهزاً للتنزيل المباشر من أي هاتف Android عبر الرابط التالي بدون أي إضافات أو تطبيقات خارجية:

- **رابط التنزيل المباشر لملف APK:**  
  https://github.com/AKVSOBXVI/Amirka/releases/latest/download/GhaddAlBasar.apk
- **صفحة التنزيل على الويب (عند تفعيل GitHub Pages):**  
  https://akvsobxvi.github.io/Amirka/

## بناء ملف APK محلياً

يمكن بناء حزمة APK القابلة للتثبيت مباشرة على أجهزة Android عبر Gradle بدون تعديل أي ملفات:

```bash
./gradlew :app:assembleDebug
```

أو لتجهيز حزمة APK مع صفحة التنزيل للمتصفح معاً:

```bash
./gradlew :app:prepareBrowserApkPackage
```

مخرجات البناء:
- ملف APK المباشر: `app/build/outputs/apk/debug/app-debug.apk`
- حزمة صفحة التنزيل: `app/build/outputs/browser-apk/GhaddAlBasar.apk` و `index.html`

## البناء والنشر التلقائي عبر GitHub

عند دفع التغييرات إلى الفرع `main`، يقوم سير العمل `.github/workflows/build-apk.yml` تلقائياً بما يلي:
1. استعادة أو تجهيز مفتاح التوقيع وبناء ملف `GhaddAlBasar.apk`.
2. نشر الملف تلقائياً في **GitHub Releases** على الرابط المباشر الدائم أعلاه.
3. تجهيز ونشر صفحة التنزيل (`index.html` + `GhaddAlBasar.apk`) في **GitHub Pages**، بالإضافة إلى رفع الملف ضمن **Actions Artifacts**.
