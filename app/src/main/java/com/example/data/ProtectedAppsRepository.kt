package com.example.data

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.drawable.Drawable
import android.net.Uri
import android.os.Build
import com.example.domain.model.AutoShieldAppCandidate
import com.example.domain.model.ProtectedAppCategory
import com.example.domain.model.ProtectedAppEntry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class ProtectedAppsRepository(private val context: Context) {

    private data class KnownAppSpec(
        val id: String,
        val displayNameAr: String,
        val category: ProtectedAppCategory,
        val candidatePackages: List<String>,
        val supportsContinuousReels: Boolean,
        val caveatNoteAr: String? = null
    )

    private val knownApps = listOf(
        KnownAppSpec(
            id = "tiktok",
            displayNameAr = "TikTok",
            category = ProtectedAppCategory.SHORT_VIDEO,
            candidatePackages = listOf("com.zhiliaoapp.musically", "com.ss.android.ugc.trill"),
            supportsContinuousReels = true
        ),
        KnownAppSpec(
            id = "instagram",
            displayNameAr = "Instagram",
            category = ProtectedAppCategory.SHORT_VIDEO,
            candidatePackages = listOf("com.instagram.android"),
            supportsContinuousReels = true
        ),
        KnownAppSpec(
            id = "youtube",
            displayNameAr = "YouTube",
            category = ProtectedAppCategory.SHORT_VIDEO,
            candidatePackages = listOf("com.google.android.youtube"),
            supportsContinuousReels = true,
            caveatNoteAr = "يعمل مع المقاطع العادية وShorts، بينما تمنع نظامياً مقاطع DRM المدفوعة."
        ),
        KnownAppSpec(
            id = "telegram",
            displayNameAr = "Telegram",
            category = ProtectedAppCategory.SOCIAL_CHAT,
            candidatePackages = listOf("org.telegram.messenger", "org.telegram.messenger.web"),
            supportsContinuousReels = true,
            caveatNoteAr = "المحادثات السرية تفعّل حماية الشاشة FLAG_SECURE ولا يمكن التقاطها."
        ),
        KnownAppSpec(
            id = "facebook",
            displayNameAr = "Facebook",
            category = ProtectedAppCategory.SOCIAL_CHAT,
            candidatePackages = listOf("com.facebook.katana", "com.facebook.lite"),
            supportsContinuousReels = true
        ),
        KnownAppSpec(
            id = "snapchat",
            displayNameAr = "Snapchat",
            category = ProtectedAppCategory.SOCIAL_CHAT,
            candidatePackages = listOf("com.snapchat.android"),
            supportsContinuousReels = true,
            caveatNoteAr = "قد يمنع Snapchat التقاط بعض الشاشات المحمية أو يرسل إشعار لقطة شاشة عند تفعيل درع أندرويد."
        ),
        KnownAppSpec(
            id = "whatsapp",
            displayNameAr = "WhatsApp",
            category = ProtectedAppCategory.SOCIAL_CHAT,
            candidatePackages = listOf("com.whatsapp", "com.whatsapp.w4b"),
            supportsContinuousReels = false,
            caveatNoteAr = "تمنع ميزة «العرض لمرة واحدة» التقاط الشاشة على مستوى النظام."
        ),
        KnownAppSpec(
            id = "x",
            displayNameAr = "X",
            category = ProtectedAppCategory.SOCIAL_CHAT,
            candidatePackages = listOf("com.twitter.android"),
            supportsContinuousReels = true
        )
    )

    suspend fun loadApps(enabledIds: Set<String>): List<ProtectedAppEntry> = withContext(Dispatchers.IO) {
        val pm = context.packageManager
        val result = mutableListOf<ProtectedAppEntry>()

        for (spec in knownApps) {
            var matchedPkg: String? = null
            var matchedLabel: String? = null
            for (pkg in spec.candidatePackages) {
                val appInfo = runCatching {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        pm.getApplicationInfo(pkg, PackageManager.ApplicationInfoFlags.of(0))
                    } else {
                        @Suppress("DEPRECATION")
                        pm.getApplicationInfo(pkg, 0)
                    }
                }.getOrNull()
                if (appInfo != null) {
                    matchedPkg = pkg
                    matchedLabel = pm.getApplicationLabel(appInfo).toString()
                    break
                }
            }

            result.add(
                ProtectedAppEntry(
                    id = spec.id,
                    displayNameAr = spec.displayNameAr,
                    category = spec.category,
                    installedPackage = matchedPkg,
                    installedLabel = matchedLabel,
                    isEnabled = enabledIds.contains(spec.id),
                    supportsContinuousReels = spec.supportsContinuousReels,
                    caveatNoteAr = spec.caveatNoteAr
                )
            )
        }

        // Discover installed browsers via Google Play compliant HTTPS intent query
        val browserIntent = Intent(Intent.ACTION_VIEW, Uri.parse("https://example.com")).apply {
            addCategory(Intent.CATEGORY_BROWSABLE)
        }
        val resolvedBrowsers = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.queryIntentActivities(
                    browserIntent,
                    PackageManager.ResolveInfoFlags.of(PackageManager.MATCH_ALL.toLong())
                )
            } else {
                @Suppress("DEPRECATION")
                pm.queryIntentActivities(browserIntent, PackageManager.MATCH_ALL)
            }
        }.getOrDefault(emptyList())

        val seenBrowserPackages = mutableSetOf<String>()
        for (resolveInfo in resolvedBrowsers) {
            val pkg = resolveInfo.activityInfo?.packageName ?: continue
            if (pkg == context.packageName || !seenBrowserPackages.add(pkg)) continue
            val label = resolveInfo.loadLabel(pm).toString().ifBlank { pkg }
            val browserId = "browser_$pkg"
            result.add(
                ProtectedAppEntry(
                    id = browserId,
                    displayNameAr = label,
                    category = ProtectedAppCategory.BROWSER,
                    installedPackage = pkg,
                    installedLabel = label,
                    isEnabled = enabledIds.contains(browserId),
                    supportsContinuousReels = true,
                    caveatNoteAr = "التصفح الخفي في بعض المتصفحات يمنع التقاط الشاشة؛ البديل المضمون هو المتصفح المحمي داخل التطبيق."
                )
            )
        }

        result
    }

    suspend fun loadLaunchableApps(selectedPackages: Set<String>): List<AutoShieldAppCandidate> =
        withContext(Dispatchers.IO) {
            val pm = context.packageManager
            val knownPackageSet = knownApps.flatMap { it.candidatePackages }.toSet()
            val launcherIntent = Intent(Intent.ACTION_MAIN).apply {
                addCategory(Intent.CATEGORY_LAUNCHER)
            }
            val resolved = runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    pm.queryIntentActivities(
                        launcherIntent,
                        PackageManager.ResolveInfoFlags.of(0L)
                    )
                } else {
                    @Suppress("DEPRECATION")
                    pm.queryIntentActivities(launcherIntent, 0)
                }
            }.getOrDefault(emptyList())

            val seen = mutableSetOf<String>()
            val candidates = mutableListOf<AutoShieldAppCandidate>()

            for (info in resolved) {
                val pkg = info.activityInfo?.packageName ?: continue
                if (pkg == context.packageName || !seen.add(pkg)) continue
                val label = runCatching { info.loadLabel(pm).toString() }.getOrNull().orEmpty().ifBlank { pkg }
                candidates.add(
                    AutoShieldAppCandidate(
                        packageName = pkg,
                        label = label,
                        isSelected = selectedPackages.contains(pkg),
                        isKnownProtected = knownPackageSet.contains(pkg)
                    )
                )
            }

            // Ensure any previously saved package names stay visible even if package visibility changed.
            for (pkg in selectedPackages) {
                if (pkg == context.packageName || !seen.add(pkg)) continue
                candidates.add(
                    AutoShieldAppCandidate(
                        packageName = pkg,
                        label = pkg,
                        isSelected = true,
                        isKnownProtected = knownPackageSet.contains(pkg)
                    )
                )
            }

            candidates.sortedWith(
                compareByDescending<AutoShieldAppCandidate> { it.isSelected }
                    .thenByDescending { it.isKnownProtected }
                    .thenBy { it.label.lowercase() }
            )
        }

    fun loadAppIcon(packageName: String): Drawable? {
        return runCatching {
            context.packageManager.getApplicationIcon(packageName)
        }.getOrNull()
    }

    fun launchInstalledApp(packageName: String): Boolean {
        val intent = context.packageManager.getLaunchIntentForPackage(packageName) ?: return false
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return runCatching {
            context.startActivity(intent)
            true
        }.getOrDefault(false)
    }
}
