package com.example.ui.screens

import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Logout
import androidx.compose.material.icons.rounded.AccountCircle
import androidx.compose.material.icons.rounded.BatteryChargingFull
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.Devices
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.PhoneAndroid
import androidx.compose.material.icons.rounded.PhoneIphone
import androidx.compose.material.icons.rounded.Policy
import androidx.compose.material.icons.rounded.PrivacyTip
import androidx.compose.material.icons.rounded.SettingsApplications
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.ads.AdConsentUiState
import com.example.ads.UnityAdsUiState
import com.example.domain.model.AccountUiState
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ThemePreference
import com.example.shared.PlatformFeatureMatrix
import com.example.shared.TargetDevicePlatform
import com.example.ui.components.BlurControlsCard
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.InfoBannerCard
import com.example.ui.components.SectionHeader
import com.example.ui.components.WrappingFlowRow

@Composable
fun SettingsPlatformsScreen(
    settings: AppSettings,
    accountState: AccountUiState,
    adConsentState: AdConsentUiState,
    unityAdsState: UnityAdsUiState = UnityAdsUiState(),
    isExpandedScreen: Boolean,
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onPowerProfileChange: (PowerProfile) -> Unit,
    onThemePreferenceChange: (ThemePreference) -> Unit,
    onNonPersonalizedAdsChange: (Boolean) -> Unit,
    onOpenAdPrivacyOptions: () -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit = {},
    onAiObservationLevelChange: (AiObservationLevel) -> Unit = {},
    onConfidenceThresholdChange: (Float) -> Unit = {},
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit = {},
    onAiAutoBlurStrengthChange: (Boolean) -> Unit = {},
    onShowTrackingIndicatorChange: (Boolean) -> Unit = {},
    onSignOut: (() -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current

    val settingsPane: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
            SectionHeader(
                title = if (onSignOut == null) "وضع التشغيل" else "الحساب",
                subtitle = if (onSignOut == null) {
                    "دخول مباشر بدون تسجيل دخول — جميع الميزات مجانية وبلا حدود"
                } else {
                    "بيانات حساب Google المسجّل — جميع الميزات مجانية وبلا حدود"
                }
            )

            AccountCard(
                accountState = accountState,
                onSignOut = onSignOut
            )

            SectionHeader(
                title = stringResource(R.string.ad_settings_title),
                subtitle = stringResource(R.string.ad_settings_subtitle)
            )

            AdSettingsCard(
                nonPersonalizedAdsOnly = settings.nonPersonalizedAdsOnly,
                adConsentState = adConsentState,
                unityAdsState = unityAdsState,
                onNonPersonalizedAdsChange = onNonPersonalizedAdsChange,
                onOpenAdPrivacyOptions = onOpenAdPrivacyOptions
            )

            SectionHeader(
                title = "الأداء والمظهر",
                subtitle = "اضبط استهلاك البطارية ومظهر التطبيق وجودة التمويه"
            )

            BlurControlsCard(
                blurStyle = settings.blurStyle,
                blurTarget = settings.blurTarget,
                personFilter = settings.personFilter,
                blurIntensity = settings.blurIntensity,
                onBlurStyleChange = onBlurStyleChange,
                onBlurTargetChange = onBlurTargetChange,
                onPersonFilterChange = onPersonFilterChange,
                onBlurIntensityChange = onBlurIntensityChange,
                grayscaleBlur = settings.grayscaleBlur,
                onGrayscaleBlurChange = onGrayscaleBlurChange,
                aiObservationLevel = settings.aiObservationLevel,
                onAiObservationLevelChange = onAiObservationLevelChange,
                confidenceThreshold = settings.confidenceThreshold,
                onConfidenceThresholdChange = onConfidenceThresholdChange,
                immediateClearOnAbsence = settings.immediateClearOnAbsence,
                onImmediateClearOnAbsenceChange = onImmediateClearOnAbsenceChange,
                aiAutoBlurStrength = settings.aiAutoBlurStrength,
                onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                showTrackingIndicator = settings.showTrackingIndicator,
                onShowTrackingIndicatorChange = onShowTrackingIndicatorChange
            )

            EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.BatteryChargingFull,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            text = "وضع الأداء واستهلاك البطارية",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    PowerProfile.entries.forEach { profile ->
                        val selected = settings.powerProfile == profile
                        Surface(
                            onClick = { onPowerProfileChange(profile) },
                            shape = RoundedCornerShape(16.dp),
                            color = if (selected) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.surfaceContainer
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .minimumInteractiveComponentSize()
                                .testTag("power_profile_${profile.name.lowercase()}")
                        ) {
                            Row(
                                modifier = Modifier.padding(14.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = profile.titleAr,
                                        style = MaterialTheme.typography.labelLarge,
                                        fontWeight = FontWeight.Bold
                                    )
                                    Text(
                                        text = profile.subtitleAr,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                                if (selected) {
                                    Icon(
                                        imageVector = Icons.Rounded.CheckCircle,
                                        contentDescription = "محدد",
                                        tint = MaterialTheme.colorScheme.primary
                                    )
                                }
                            }
                        }
                    }
                }
            }

            EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.DarkMode,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            text = "مظهر الواجهة",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    WrappingFlowRow(
                        horizontalSpacing = 8.dp,
                        verticalSpacing = 8.dp
                    ) {
                        ThemePreference.entries.forEach { pref ->
                            FilterChip(
                                selected = settings.themePreference == pref,
                                onClick = { onThemePreferenceChange(pref) },
                                label = { Text(pref.titleAr) },
                                border = null,
                                colors = FilterChipDefaults.filterChipColors(
                                    containerColor = MaterialTheme.colorScheme.surfaceContainer,
                                    selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                    selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer
                                ),
                                modifier = Modifier
                                    .minimumInteractiveComponentSize()
                                    .testTag("theme_${pref.name.lowercase()}")
                            )
                        }
                    }
                }
            }
        }
    }

    val compatibilityPane: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
            SectionHeader(
                title = "التوافق والمنصات",
                subtitle = "دليل صريح لقدرات أندرويد وiPhone/iPad والشركات المصنّعة"
            )

            EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PhoneAndroid,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            text = "توافق أجهزة أندرويد",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    OemCompatItem(
                        brand = "Samsung (One UI)",
                        detail = "دعم كامل للمعالج والمتصفح ودرع الشاشة. في حال توقف الدرع بالخلفية، استثنِ التطبيق من وضع السكون العميق."
                    )
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.2f))
                    OemCompatItem(
                        brand = "Xiaomi (MIUI / HyperOS)",
                        detail = "يفضّل تفعيل التشغيل التلقائي ومنح إذن النوافذ المنبثقة إذا استخدمت درع الشاشة."
                    )
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.2f))
                    OemCompatItem(
                        brand = "Huawei (EMUI / HarmonyOS)",
                        detail = "نماذج الذكاء الاصطناعي مدمجة محلياً داخل التطبيق وتعمل بكفاءة تامة حتى بدون خدمات Google Play."
                    )
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.2f))
                    OemCompatItem(
                        brand = "Oppo (ColorOS) و Infinix (XOS)",
                        detail = "لأطول استقرار أثناء عمل الدرع، اختر «عدم التحسين» من إعدادات البطارية للتطبيق."
                    )

                    OutlinedButton(
                        onClick = {
                            runCatching {
                                val intent = Intent(
                                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                    Uri.parse("package:${context.packageName}")
                                )
                                context.startActivity(intent)
                            }
                        },
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .minimumInteractiveComponentSize()
                            .testTag("open_system_app_settings")
                    ) {
                        Icon(Icons.Rounded.SettingsApplications, contentDescription = null)
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("فتح إعدادات التطبيق والبطارية في النظام")
                    }
                }
            }

            val iphoneCaps = remember { PlatformFeatureMatrix.forPlatform(TargetDevicePlatform.IPHONE) }
            val ipadCaps = remember { PlatformFeatureMatrix.forPlatform(TargetDevicePlatform.IPAD) }

            EmeraldCardSurface(
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag("ios_ipados_support_card")
            ) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PhoneIphone,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.tertiary
                        )
                        Text(
                            text = "نطاق الدعم على iPhone و iPad",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    Text(
                        text = "• ${iphoneCaps.overlayRestrictionReasonAr}\n" +
                            "• البدائل المدعومة فعلياً على iPhone وiPad هي:\n" +
                            "  1) ${iphoneCaps.supportedAlternativesAr.getOrElse(0) { "معالجة الصور والفيديوهات المختارة محلياً (PHPicker + Apple Vision)" }}.\n" +
                            "  2) ${iphoneCaps.supportedAlternativesAr.getOrElse(1) { "إضافة المشاركة (Share Extension) للوسائط والروابط" }}.\n" +
                            "  3) ${ipadCaps.supportedAlternativesAr.getOrElse(2) { "المتصفح المدمج المحمي (WKWebView) مع دعم Split View و Stage Manager على iPad" }}.\n" +
                            "• تستخدم النواة المشتركة (com.example.shared و GhaddAlBasarCore) نفس قواعد الدقة الصارمة في التمييز بين المرأة والرجل، ومنع تغطية الفئة غير المختارة، واستبعاد الحيوانات والجمادات، والتتبع المستمر بلا تقطيع.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            InfoBannerCard(
                title = "معلومة تقنية حول هذه النسخة",
                body = "هذه النسخة مبنية أصلياً بلغة Kotlin و Jetpack Compose لنظام Android (الهواتف والأجهزة اللوحية) مع نماذج ML Kit و LiteRT المدمجة محلياً. كما جرى فصل منطق الفلترة والتتبع في حزمة مشتركة (com.example.shared) مع وحدات Swift مرجعية (GhaddAlBasarCore) لتسهيل تشغيل البدائل المدعومة على iPhone وiPad عبر KMP/SwiftUI أو Flutter.",
                icon = Icons.Rounded.Devices
            )

            InfoBannerCard(
                title = "حدود الاكتشاف الذكي",
                body = "يكتشف المحرك المحلي الأشخاص والوجوه والعيون ويتتبع حركتها لتمويه مناطق ظهورهم فقط مع إبقاء الخلفية واضحة، دون إرسال أي صور أو فيديوهات إلى خوادم خارجية.",
                icon = Icons.Rounded.Info
            )
        }
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .testTag("settings_screen"),
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp)
    ) {
        if (isExpandedScreen) {
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(16.dp),
                    verticalAlignment = Alignment.Top
                ) {
                    Column(modifier = Modifier.weight(1f)) { settingsPane() }
                    Column(modifier = Modifier.weight(1f)) { compatibilityPane() }
                }
            }
        } else {
            item { settingsPane() }
            item { compatibilityPane() }
        }
        item { Spacer(modifier = Modifier.height(12.dp)) }
    }
}

@Composable
private fun AccountCard(
    accountState: AccountUiState,
    onSignOut: (() -> Unit)?
) {
    val profile = (accountState as? AccountUiState.Ready)?.profile
    EmeraldCardSurface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("account_settings_card")
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = MaterialTheme.colorScheme.primaryContainer
                ) {
                    Icon(
                        imageVector = Icons.Rounded.AccountCircle,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier
                            .padding(10.dp)
                            .size(26.dp)
                    )
                }
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = profile?.displayName ?: "وصول مباشر بدون تسجيل دخول",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = profile?.email ?: when (accountState) {
                            AccountUiState.Loading -> "جارٍ تهيئة الوضع المحلي..."
                            is AccountUiState.Error -> accountState.messageAr
                            else -> "تعمل جميع ميزات الحماية محلياً على جهازك"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            Surface(
                shape = RoundedCornerShape(14.dp),
                color = MaterialTheme.colorScheme.surfaceContainer,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "التصفح والوسائط وخيار الوسيط",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        text = "مجاني بالكامل وبلا حدود",
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
            }

            if (onSignOut != null) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.Start,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    OutlinedButton(
                        onClick = onSignOut,
                        shape = RoundedCornerShape(50),
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("sign_out_button")
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.Logout,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(stringResource(R.string.sign_out))
                    }
                }
            }
        }
    }
}

@Composable
private fun AdSettingsCard(
    nonPersonalizedAdsOnly: Boolean,
    adConsentState: AdConsentUiState,
    unityAdsState: UnityAdsUiState,
    onNonPersonalizedAdsChange: (Boolean) -> Unit,
    onOpenAdPrivacyOptions: () -> Unit
) {
    EmeraldCardSurface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("ad_settings_card")
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.PrivacyTip,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary
                )
                Text(
                    text = "إعدادات الإعلانات والخصوصية (Unity Ads)",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
            }

            Text(
                text = "• لا توجد أي إعلانات بانر صغيرة في أعلى أو أسفل الشاشة، ولا تظهر أي إعلانات أثناء التمويه أو الحفظ أو التصدير.\n" +
                    "• يُعرض إعلان بيني بواجهة كاملة (BP_Interstitial_Android) حصراً عند الإغلاق أو الخروج أو إيقاف التشغيل عندما يكون جاهزاً، دون تعطيل الإغلاق عند انقطاع الإنترنت.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            Surface(
                shape = RoundedCornerShape(14.dp),
                color = MaterialTheme.colorScheme.surfaceContainer,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(end = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        Text(
                            text = "إعلانات غير مخصصة (خصوصية أعلى)",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.SemiBold
                        )
                        Text(
                            text = "تقليل تتبع التخصيص عند عرض الإعلان عند الإغلاق أو الإيقاف.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(
                        checked = nonPersonalizedAdsOnly,
                        onCheckedChange = onNonPersonalizedAdsChange,
                        modifier = Modifier.testTag("ad_non_personalized_switch")
                    )
                }
            }

            Text(
                text = unityAdsState.statusMessageAr,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            if (adConsentState.isPrivacyOptionsRequired) {
                OutlinedButton(
                    onClick = onOpenAdPrivacyOptions,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .minimumInteractiveComponentSize()
                        .testTag("ad_privacy_options_button")
                ) {
                    Icon(Icons.Rounded.Policy, contentDescription = null)
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("إدارة موافقة الخصوصية (Google UMP)")
                }
            }
        }
    }
}

@Composable
private fun OemCompatItem(brand: String, detail: String) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(
            text = brand,
            style = MaterialTheme.typography.labelLarge,
            fontWeight = FontWeight.Bold
        )
        Text(
            text = detail,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}
