package com.example.ui.screens

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.drawable.Drawable
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.Apps
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Language
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.PhoneIphone
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.domain.model.ProtectedAppCategory
import com.example.domain.model.ProtectedAppEntry
import com.example.domain.model.ScreenShieldStatus
import com.example.ui.components.CompactEmeraldCtaButton
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.InfoBannerCard
import com.example.ui.components.SectionHeader

import android.app.Activity
import android.content.Context
import android.media.projection.MediaProjectionManager
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import com.example.service.ForegroundAppWatchdog
import com.example.service.ScreenShieldService

@Composable
fun ProtectedAppsScreen(
    apps: List<ProtectedAppEntry>,
    shieldStatus: ScreenShieldStatus,
    isExpandedScreen: Boolean,
    loadIcon: (String) -> Drawable?,
    onToggleApp: (String, Boolean) -> Unit,
    onLaunchApp: (String) -> Unit,
    onUninstalledAppClick: (ProtectedAppEntry) -> Unit,
    onRefreshApps: () -> Unit,
    onOpenScreenShieldSetup: () -> Unit,
    onOpenInternalBrowser: () -> Unit,
    autoTriggerEnabled: Boolean = true,
    onAutoTriggerChange: (Boolean) -> Unit = {},
    autoShieldSelectedCount: Int = 0,
    onOpenAutoShieldSelector: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                onRefreshApps()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val context = LocalContext.current
    var hasUsageAccess by remember {
        mutableStateOf(ForegroundAppWatchdog.hasUsageStatsPermission(context))
    }
    DisposableEffect(lifecycleOwner, context) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasUsageAccess = ForegroundAppWatchdog.hasUsageStatsPermission(context)
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    val isShieldRunning = shieldStatus is ScreenShieldStatus.Active && !shieldStatus.isPaused
    val isAutoLocked = shieldStatus is ScreenShieldStatus.Active && shieldStatus.isAutoLocked
    val installedCount = remember(apps) { apps.count { it.isInstalled } }
    var pendingLaunchPkg by remember { mutableStateOf<String?>(null) }

    val mediaProjectionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val pkg = pendingLaunchPkg
        pendingLaunchPkg = null
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            ScreenShieldService.start(
                context = context,
                resultCode = result.resultCode,
                data = result.data!!,
                manualStart = false,
                initialTargetPackage = pkg
            )
        }
        if (pkg != null) {
            onLaunchApp(pkg)
        }
    }

    val handleProtectedAppLaunch: (ProtectedAppEntry) -> Unit = { entry ->
        val pkg = entry.installedPackage
        if (pkg != null) {
            val shouldRequestProjection = autoTriggerEnabled &&
                entry.isEnabled &&
                shieldStatus is ScreenShieldStatus.Inactive &&
                Settings.canDrawOverlays(context)
            if (shouldRequestProjection) {
                pendingLaunchPkg = pkg
                val launchedConsent = runCatching {
                    val manager = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                    mediaProjectionLauncher.launch(manager.createScreenCaptureIntent())
                }.isSuccess
                if (!launchedConsent) {
                    pendingLaunchPkg = null
                    onLaunchApp(pkg)
                }
            } else {
                onLaunchApp(pkg)
            }
        }
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .testTag("protected_apps_screen"),
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // Shield Status Header
        item {
            EmeraldCardSurface(
                modifier = Modifier.fillMaxWidth(),
                highlighted = isShieldRunning,
                containerColor = if (isShieldRunning) {
                    MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.68f)
                } else {
                    MaterialTheme.colorScheme.surfaceContainerLow
                }
            ) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = if (isShieldRunning) {
                                    MaterialTheme.colorScheme.primaryContainer
                                } else {
                                    MaterialTheme.colorScheme.surfaceContainerHigh
                                }
                            ) {
                                Icon(
                                    imageVector = if (isShieldRunning) Icons.Rounded.Shield else Icons.Rounded.Apps,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier
                                        .padding(12.dp)
                                        .size(26.dp)
                                )
                            }
                            Column {
                                Text(
                                    text = if (isShieldRunning) {
                                        "الحماية المستمرة نشطة الآن"
                                    } else {
                                        "درع الشاشة غير مفعّل بعد"
                                    },
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.Bold
                                )
                                Text(
                                    text = if (isShieldRunning) {
                                        "يتم فحص المقاطع المتتالية تلقائياً عند الانتقال بينها في TikTok وReels وShorts"
                                    } else {
                                        "التطبيقات المثبتة: $installedCount • فعّل الدرع لتعمل الحماية فوق التطبيقات المختارة"
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }

                        IconButton(
                            onClick = onRefreshApps,
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("refresh_apps_button")
                        ) {
                            Icon(Icons.Rounded.Refresh, contentDescription = "تحديث قائمة التطبيقات")
                        }
                    }

                    if (!isShieldRunning) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.Start
                        ) {
                            CompactEmeraldCtaButton(
                                text = "تشغيل خيار الوسيط",
                                icon = Icons.Rounded.PlayArrow,
                                onClick = onOpenScreenShieldSetup,
                                modifier = Modifier.testTag("apps_activate_shield_button")
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "التشغيل التلقائي عند فتح التطبيقات",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                text = "يستأنف الدرع أو يطلب التفعيل الفوري عند فتح أي تطبيق مفعّل في القائمة",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Spacer(modifier = Modifier.width(8.dp))
                        Switch(
                            checked = autoTriggerEnabled,
                            onCheckedChange = { enabled ->
                                onAutoTriggerChange(enabled)
                                if (enabled && !hasUsageAccess) {
                                    ForegroundAppWatchdog.openUsageAccessSettings(context)
                                }
                            },
                            modifier = Modifier.testTag("auto_trigger_apps_switch")
                        )
                    }

                    Surface(
                        onClick = onOpenAutoShieldSelector,
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.surfaceContainer,
                        modifier = Modifier
                            .fillMaxWidth()
                            .minimumInteractiveComponentSize()
                            .testTag("open_auto_shield_selector_button")
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Lock,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(20.dp)
                            )
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "إدارة التطبيقات المستهدفة (Auto-Shield)",
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.Bold
                                )
                                Text(
                                    text = when {
                                        isAutoLocked -> "الحماية مقفلة حالياً • الإيقاف من داخل غضّ البصر فقط"
                                        !hasUsageAccess -> "اضغط لاختيار التطبيقات • يتطلب منح Usage Access"
                                        autoShieldSelectedCount > 0 -> "تطبيقات محددة للتشغيل والقفل التلقائي: $autoShieldSelectedCount"
                                        else -> "اختر التطبيقات التي يُفعّل فيها التمويه تلقائياً مع قفل الإيقاف"
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Icon(
                                imageVector = Icons.Rounded.Settings,
                                contentDescription = "فتح قائمة Auto-Shield",
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }
                }
            }
        }

        // Built-in Protected Browser Spotlight
        item {
            EmeraldCardSurface(
                onClick = onOpenInternalBrowser,
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(22.dp)
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.primaryContainer
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Language,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier
                                .padding(12.dp)
                                .size(22.dp)
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "متصفح غضّ البصر المحمي (مجاني دائماً)",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "يمسح الصفحات ويموّه الأشخاص تلقائياً مجاناً وبلا حدود.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    FilledTonalButton(
                        onClick = onOpenInternalBrowser,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("apps_open_internal_browser")
                    ) {
                        Text("فتح")
                    }
                }
            }
        }

        // Categorized Installed Apps & Browsers
        ProtectedAppCategory.entries.forEach { category ->
            val categoryApps = apps.filter { it.category == category }
            item {
                SectionHeader(
                    title = category.titleAr,
                    subtitle = when (category) {
                        ProtectedAppCategory.SHORT_VIDEO -> "يدعم اكتشاف الانتقال بين المقاطع المتتالية وبدء تحليل جديد فوراً"
                        ProtectedAppCategory.SOCIAL_CHAT -> "مع احترام الشاشات المحمية أمنياً داخل بعض التطبيقات"
                        ProtectedAppCategory.BROWSER -> if (categoryApps.isEmpty()) {
                            "لم يتم رصد متصفحات خارجية عبر استعلام النظام"
                        } else {
                            "المتصفحات المثبتة على جهازك"
                        }
                    }
                )
            }

            if (isExpandedScreen && categoryApps.isNotEmpty()) {
                val rows = categoryApps.chunked(2)
                items(rows.size) { rowIdx ->
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        rows[rowIdx].forEach { app ->
                            ProtectedAppTile(
                                app = app,
                                isShieldRunning = isShieldRunning,
                                loadIcon = loadIcon,
                                onToggle = { enabled -> onToggleApp(app.id, enabled) },
                                onLaunch = { handleProtectedAppLaunch(app) },
                                onUninstalledClick = { onUninstalledAppClick(app) },
                                modifier = Modifier.weight(1f)
                            )
                        }
                        if (rows[rowIdx].size == 1) {
                            Spacer(modifier = Modifier.weight(1f))
                        }
                    }
                }
            } else {
                items(categoryApps.size, key = { index -> categoryApps[index].id }) { index ->
                    val app = categoryApps[index]
                    ProtectedAppTile(
                        app = app,
                        isShieldRunning = isShieldRunning,
                        loadIcon = loadIcon,
                        onToggle = { enabled -> onToggleApp(app.id, enabled) },
                        onLaunch = { handleProtectedAppLaunch(app) },
                        onUninstalledClick = { onUninstalledAppClick(app) }
                    )
                }
            }
        }

        // Honest Platform Disclosures
        item {
            InfoBannerCard(
                title = "شفافية التوافق على Android و iPhone / iPad",
                body = "• على Android: تُعرض التطبيقات المثبتة فعلياً باستخدام <queries> المتوافق مع Google Play، وتعمل الحماية فوقها فقط عند تشغيل «درع الشاشة» وتُستثنى شاشات FLAG_SECURE السرية أو DRM.\n" +
                    "• على iPhone و iPad: «درع الشاشة» فوق التطبيقات الأخرى (مثل TikTok وInstagram وSnapchat) غير متاح بقيد من نظام iOS، بينما البدائل المدعومة هناك هي معالجة الصور والفيديوهات المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج.",
                icon = Icons.Rounded.PhoneIphone,
                isWarning = true
            )
        }

        item { Spacer(modifier = Modifier.height(12.dp)) }
    }
}

@Composable
private fun ProtectedAppTile(
    app: ProtectedAppEntry,
    isShieldRunning: Boolean,
    loadIcon: (String) -> Drawable?,
    onToggle: (Boolean) -> Unit,
    onLaunch: () -> Unit,
    onUninstalledClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val iconBitmap = remember(app.installedPackage) {
        app.installedPackage?.let { pkg ->
            loadIcon(pkg)?.let { drawableToBitmap(it) }
        }
    }

    val statusLabel = when {
        !app.isInstalled -> "غير مثبّت على الجهاز"
        !app.isEnabled -> "مستثنى من الحماية"
        isShieldRunning -> "الحماية نشطة فوق التطبيق"
        else -> "مثبّت • بانتظار تشغيل الدرع"
    }

    val badgeColor = when {
        !app.isInstalled -> MaterialTheme.colorScheme.surfaceContainerHigh
        !app.isEnabled -> MaterialTheme.colorScheme.surfaceContainerHigh
        isShieldRunning -> MaterialTheme.colorScheme.primaryContainer
        else -> MaterialTheme.colorScheme.secondaryContainer
    }

    val badgeTextColor = when {
        !app.isInstalled -> MaterialTheme.colorScheme.onSurfaceVariant
        !app.isEnabled -> MaterialTheme.colorScheme.onSurfaceVariant
        isShieldRunning -> MaterialTheme.colorScheme.onPrimaryContainer
        else -> MaterialTheme.colorScheme.onSecondaryContainer
    }

    EmeraldCardSurface(
        onClick = {
            if (app.isInstalled) {
                onLaunch()
            } else {
                onUninstalledClick()
            }
        },
        highlighted = isShieldRunning && app.isInstalled && app.isEnabled,
        modifier = modifier
            .fillMaxWidth()
            .testTag("protected_app_card_${app.id}"),
        shape = RoundedCornerShape(22.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                if (iconBitmap != null) {
                    Image(
                        bitmap = iconBitmap.asImageBitmap(),
                        contentDescription = app.displayNameAr,
                        modifier = Modifier
                            .size(46.dp)
                            .clip(RoundedCornerShape(14.dp))
                    )
                } else {
                    Box(
                        modifier = Modifier
                            .size(46.dp)
                            .clip(RoundedCornerShape(14.dp))
                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.12f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = app.displayNameAr.take(2),
                            style = MaterialTheme.typography.titleMedium,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        text = app.installedLabel ?: app.displayNameAr,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold
                    )
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = badgeColor
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = if (isShieldRunning && app.isInstalled && app.isEnabled) {
                                    Icons.Rounded.CheckCircle
                                } else {
                                    Icons.Rounded.Info
                                },
                                contentDescription = null,
                                tint = badgeTextColor,
                                modifier = Modifier.size(13.dp)
                            )
                            Text(
                                text = statusLabel,
                                style = MaterialTheme.typography.labelSmall,
                                color = badgeTextColor
                            )
                        }
                    }
                }

                Switch(
                    checked = app.isEnabled,
                    onCheckedChange = onToggle,
                    enabled = app.isInstalled,
                    modifier = Modifier.testTag("protected_app_switch_${app.id}")
                )
            }

            if (app.caveatNoteAr != null && app.isInstalled) {
                Row(
                    verticalAlignment = Alignment.Top,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.WarningAmber,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.tertiary,
                        modifier = Modifier
                            .padding(top = 2.dp)
                            .size(15.dp)
                    )
                    Text(
                        text = app.caveatNoteAr,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            if (app.isInstalled) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = if (app.supportsContinuousReels) {
                            "فحص تلقائي للمقاطع المتتالية عند تشغيل الدرع"
                        } else {
                            "فحص محتوى الشاشة عند التفعيل"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.weight(1f)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    FilledTonalButton(
                        onClick = onLaunch,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("launch_app_${app.id}")
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.OpenInNew,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("فتح")
                    }
                }
            }
        }
    }
}

private fun drawableToBitmap(drawable: Drawable): Bitmap {
    val w = drawable.intrinsicWidth.coerceIn(48, 128)
    val h = drawable.intrinsicHeight.coerceIn(48, 128)
    val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(bitmap)
    drawable.setBounds(0, 0, canvas.width, canvas.height)
    drawable.draw(canvas)
    return bitmap
}
