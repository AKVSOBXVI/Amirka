package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.ui.components.ChipWrapRow
import com.example.ui.components.EmeraldChoiceChip
import com.example.ui.components.GhaddScreenHeader
import com.example.ui.components.ltrToken
import kotlin.math.roundToInt

@Composable
fun SettingsScreen(
    settings: AppSettings,
    onFilterChange: (PersonFilter) -> Unit,
    onTargetChange: (BlurTarget) -> Unit,
    onStyleChange: (BlurStyle) -> Unit,
    onIntensityChange: (Float) -> Unit,
    onGrayscaleChange: (Boolean) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        GhaddScreenHeader(
            title = "الإعدادات والتوافق",
            subtitle = "تحكم كامل في الفلاتر والخصوصية"
        )

        SettingCard(title = stringResource(R.string.person_filter_title)) {
            ChipWrapRow(horizontalSpacing = 8.dp, verticalSpacing = 8.dp) {
                PersonFilter.entries.forEach { filter ->
                    EmeraldChoiceChip(
                        selected = settings.personFilter == filter,
                        label = filter.displayNameAr,
                        onClick = { onFilterChange(filter) },
                        modifier = Modifier.testTag("settings_filter_${filter.name.lowercase()}")
                    )
                }
            }
        }

        SettingCard(title = stringResource(R.string.blur_target_title)) {
            ChipWrapRow(horizontalSpacing = 8.dp, verticalSpacing = 8.dp) {
                BlurTarget.entries.forEach { target ->
                    EmeraldChoiceChip(
                        selected = settings.blurTarget == target,
                        label = target.displayNameAr,
                        onClick = { onTargetChange(target) },
                        modifier = Modifier.testTag("settings_target_${target.name.lowercase()}")
                    )
                }
            }
        }

        SettingCard(title = stringResource(R.string.blur_style_title)) {
            ChipWrapRow(horizontalSpacing = 8.dp, verticalSpacing = 8.dp) {
                BlurStyle.entries.forEach { style ->
                    EmeraldChoiceChip(
                        selected = settings.blurStyle == style,
                        label = style.displayNameAr,
                        onClick = { onStyleChange(style) },
                        modifier = Modifier.testTag("settings_style_${style.name.lowercase()}")
                    )
                }
            }
        }

        SettingCard(title = "${stringResource(R.string.blur_intensity_title)} (${(settings.blurIntensity * 100).roundToInt()}%)") {
            Slider(
                value = settings.blurIntensity,
                onValueChange = onIntensityChange,
                valueRange = 0.25f..1.0f,
                colors = SliderDefaults.colors(
                    thumbColor = MaterialTheme.colorScheme.primary,
                    activeTrackColor = MaterialTheme.colorScheme.primary,
                    inactiveTrackColor = MaterialTheme.colorScheme.outline
                ),
                modifier = Modifier.testTag("settings_intensity_slider")
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "تمويه أحادي اللون ${ltrToken("(Grayscale)")}",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f).padding(end = 8.dp)
                )
                Switch(
                    checked = settings.grayscaleBlur,
                    onCheckedChange = onGrayscaleChange,
                    colors = SwitchDefaults.colors(
                        checkedThumbColor = MaterialTheme.colorScheme.onPrimary,
                        checkedTrackColor = MaterialTheme.colorScheme.primary,
                        uncheckedThumbColor = MaterialTheme.colorScheme.onSurfaceVariant,
                        uncheckedTrackColor = MaterialTheme.colorScheme.surface,
                        uncheckedBorderColor = MaterialTheme.colorScheme.outline
                    ),
                    modifier = Modifier.testTag("settings_grayscale_switch")
                )
            }
        }

        SettingCard(title = "التوافق والصلاحيات") {
            Text(
                text = "يدعم درع الشاشة إذن الظهور فوق التطبيقات وصلاحية الوصول للاستخدام ${ltrToken("(Usage Access)")} لتحسين رصد التطبيقات المحمية محلياً دون إرسال أي بيانات خارج الجهاز.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        SettingCard(title = "إعلانات ${ltrToken("Unity Ads")}") {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "إعلانات غير مخصصة",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                    maxLines = 1
                )
                Surface(
                    shape = RoundedCornerShape(50.dp),
                    color = MaterialTheme.colorScheme.primary.copy(alpha = 0.20f),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.55f))
                ) {
                    Text(
                        text = ltrToken(stringResource(R.string.unity_ads_interstitial_placement)),
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.onBackground,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        maxLines = 1
                    )
                }
            }
            Text(
                text = "بدون أي إعلانات بانر صغيرة؛ يُعرض إعلان بيني فقط عند الإيقاف عبر ${ltrToken("(BP_Interstitial_Android)")}.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .border(1.dp, MaterialTheme.colorScheme.outline, RoundedCornerShape(16.dp)),
            color = MaterialTheme.colorScheme.surface,
            shape = RoundedCornerShape(16.dp)
        ) {
            Text(
                text = stringResource(R.string.gender_accuracy_disclaimer),
                modifier = Modifier.padding(14.dp),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

@Composable
private fun SettingCard(title: String, content: @Composable () -> Unit) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, MaterialTheme.colorScheme.outline, RoundedCornerShape(18.dp)),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceVariant
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            content()
        }
    }
}
