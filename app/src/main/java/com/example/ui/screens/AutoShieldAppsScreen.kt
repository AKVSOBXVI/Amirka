package com.example.ui.screens

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.drawable.Drawable
import androidx.activity.compose.BackHandler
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
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Apps
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.R
import com.example.domain.model.AutoShieldAppCandidate
import com.example.domain.model.ScreenShieldStatus
import com.example.service.ForegroundAppWatchdog
import com.example.ui.components.CompactEmeraldCtaButton
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.InfoBannerCard

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AutoShieldAppsScreen(
    candidates: List<AutoShieldAppCandidate>,
    autoShieldEnabled: Boolean,
    shieldStatus: ScreenShieldStatus,
    loadIcon: (String) -> Drawable?,
    onToggleAutoShieldEnabled: (Boolean) -> Unit,
    onTogglePackage: (String, Boolean) -> Unit,
    onRefreshCandidates: () -> Unit,
    onOpenShieldSetup: () -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasUsageAccess by remember {
        mutableStateOf(ForegroundAppWatchdog.hasUsageStatsPermission(context))
    }
    var searchQuery by remember { mutableStateOf("") }

    BackHandler(onBack = onBack)

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasUsageAccess = ForegroundAppWatchdog.hasUsageStatsPermission(context)
                onRefreshCandidates()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val selectedCount = remember(candidates) { candidates.count { it.isSelected } }
    val filteredCandidates = remember(candidates, searchQuery) {
        val q = searchQuery.trim()
        if (q.isEmpty()) {
            candidates
        } else {
            candidates.filter {
                it.label.contains(q, ignoreCase = true) ||
                    it.packageName.contains(q, ignoreCase = true)
            }
        }
    }

    val isShieldActive = shieldStatus is ScreenShieldStatus.Active

    Scaffold(
        modifier = modifier
            .fillMaxSize()
            .testTag("auto_shield_apps_screen"),
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color.Transparent,
                    scrolledContainerColor = MaterialTheme.colorScheme.surfaceContainerLow
                ),
                navigationIcon = {
                    IconButton(
                        onClick = onBack,
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("auto_shield_back_button")
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                            contentDescription = "رجوع"
                        )
                    }
                },
                title = {
                    Text(
                        text = stringResource(R.string.auto_shield_title),
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                },
                actions = {
                    IconButton(
                        onClick = {
                            hasUsageAccess = ForegroundAppWatchdog.hasUsageStatsPermission(context)
                            onRefreshCandidates()
                        },
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("auto_shield_refresh_button")
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Refresh,
                            contentDescription = "تحديث التطبيقات"
                        )
                    }
                }
            )
        }
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            item {
                EmeraldCardSurface(
                    modifier = Modifier.fillMaxWidth(),
                    highlighted = autoShieldEnabled && hasUsageAccess
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(
                                modifier = Modifier.weight(1f),
                                verticalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Text(
                                    text = stringResource(R.string.auto_shield_toggle_title),
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.Bold
                                )
                                Text(
                                    text = "المحدد حالياً: $selectedCount تطبيق • يعمل بفاصل اقتصادي للبطارية (750ms) ويتوقف تلقائياً عند انطفاء الشاشة.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Spacer(modifier = Modifier.width(8.dp))
                            Switch(
                                checked = autoShieldEnabled,
                                onCheckedChange = { enabled ->
                                    onToggleAutoShieldEnabled(enabled)
                                    if (enabled && !hasUsageAccess) {
                                        ForegroundAppWatchdog.openUsageAccessSettings(context)
                                    }
                                },
                                modifier = Modifier.testTag("auto_shield_master_switch")
                            )
                        }

                        Surface(
                            shape = RoundedCornerShape(14.dp),
                            color = MaterialTheme.colorScheme.surfaceContainer,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Row(
                                modifier = Modifier.padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Lock,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(18.dp)
                                )
                                Text(
                                    text = "قفل الحماية: أثناء وجودك داخل أي تطبيق محدد يُقفل الإيقاف السريع والإشعار؛ والإيقاف يتم من داخل «غضّ البصر» فقط.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
            }

            item {
                EmeraldCardSurface(
                    modifier = Modifier.fillMaxWidth(),
                    containerColor = if (hasUsageAccess) {
                        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.5f)
                    } else {
                        MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.35f)
                    }
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(14.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Icon(
                            imageVector = if (hasUsageAccess) Icons.Rounded.CheckCircle else Icons.Rounded.WarningAmber,
                            contentDescription = null,
                            tint = if (hasUsageAccess) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.tertiary
                            }
                        )
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = if (hasUsageAccess) {
                                    "صلاحية مراقبة التطبيقات (Usage Access) مفعّلة"
                                } else {
                                    "صلاحية Usage Access مطلوبة للتشغيل التلقائي"
                                },
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                text = if (hasUsageAccess) {
                                    "سيتم رصد فتح التطبيقات المختارة وقفل الإيقاف تلقائياً."
                                } else {
                                    "افتح الإعدادات واختر «غضّ البصر» لمنح صلاحية الوصول إلى استخدام التطبيقات."
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        if (!hasUsageAccess) {
                            OutlinedButton(
                                onClick = { ForegroundAppWatchdog.openUsageAccessSettings(context) },
                                shape = RoundedCornerShape(12.dp),
                                modifier = Modifier
                                    .minimumInteractiveComponentSize()
                                    .testTag("open_usage_access_button")
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Settings,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("الإعدادات")
                            }
                        }
                    }
                }
            }

            if (!isShieldActive) {
                item {
                    EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                        Column(
                            modifier = Modifier.padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Text(
                                text = "لبدء الحماية التلقائية، فعّل جلسة درع الشاشة مرة واحدة (بسبب شرط موافقة أندرويد على التقاط الشاشة).",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            CompactEmeraldCtaButton(
                                text = "تشغيل درع الشاشة الآن",
                                icon = Icons.Rounded.Shield,
                                onClick = onOpenShieldSetup,
                                modifier = Modifier.testTag("auto_shield_start_service_button")
                            )
                        }
                    }
                }
            }

            item {
                OutlinedTextField(
                    value = searchQuery,
                    onValueChange = { searchQuery = it },
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("auto_shield_search_input"),
                    placeholder = { Text("ابحث باسم التطبيق أو اسم الحزمة (packageName)") },
                    leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null) },
                    trailingIcon = {
                        if (searchQuery.isNotEmpty()) {
                            IconButton(
                                onClick = { searchQuery = "" },
                                modifier = Modifier.minimumInteractiveComponentSize()
                            ) {
                                Icon(Icons.Rounded.Close, contentDescription = "مسح البحث")
                            }
                        }
                    },
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp)
                )
            }

            if (filteredCandidates.isEmpty()) {
                item {
                    InfoBannerCard(
                        title = "لا توجد تطبيقات مطابقة",
                        body = "جرّب تعديل كلمة البحث أو اضغط تحديث لإعادة قراءة التطبيقات المثبتة.",
                        icon = Icons.Rounded.Apps
                    )
                }
            } else {
                items(
                    items = filteredCandidates,
                    key = { it.packageName }
                ) { app ->
                    AutoShieldCandidateRow(
                        app = app,
                        loadIcon = loadIcon,
                        onToggle = { selected -> onTogglePackage(app.packageName, selected) }
                    )
                }
            }

            item { Spacer(modifier = Modifier.height(16.dp)) }
        }
    }
}

@Composable
private fun AutoShieldCandidateRow(
    app: AutoShieldAppCandidate,
    loadIcon: (String) -> Drawable?,
    onToggle: (Boolean) -> Unit
) {
    val iconBitmap = remember(app.packageName) {
        loadIcon(app.packageName)?.let { autoShieldDrawableToBitmap(it) }
    }

    EmeraldCardSurface(
        onClick = { onToggle(!app.isSelected) },
        highlighted = app.isSelected,
        modifier = Modifier
            .fillMaxWidth()
            .testTag("auto_shield_item_${app.packageName}"),
        shape = RoundedCornerShape(18.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (iconBitmap != null) {
                Image(
                    bitmap = iconBitmap.asImageBitmap(),
                    contentDescription = app.label,
                    modifier = Modifier
                        .size(42.dp)
                        .clip(RoundedCornerShape(12.dp))
                )
            } else {
                Box(
                    modifier = Modifier
                        .size(42.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.12f)),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = app.label.take(2),
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
            }

            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                Text(
                    text = app.label,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = app.packageName,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Switch(
                checked = app.isSelected,
                onCheckedChange = onToggle,
                modifier = Modifier.testTag("auto_shield_switch_${app.packageName}")
            )
        }
    }
}

private fun autoShieldDrawableToBitmap(drawable: Drawable): Bitmap {
    val w = drawable.intrinsicWidth.coerceIn(48, 128)
    val h = drawable.intrinsicHeight.coerceIn(48, 128)
    val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(bitmap)
    drawable.setBounds(0, 0, canvas.width, canvas.height)
    drawable.draw(canvas)
    return bitmap
}
