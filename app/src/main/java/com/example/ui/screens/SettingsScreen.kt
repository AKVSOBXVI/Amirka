package com.example.ui.screens

import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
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
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = stringResource(R.string.nav_settings),
            style = MaterialTheme.typography.headlineSmall,
            color = MaterialTheme.colorScheme.onBackground
        )

        SettingCard(title = stringResource(R.string.person_filter_title)) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PersonFilter.entries.forEach { filter ->
                    FilterChip(
                        selected = settings.personFilter == filter,
                        onClick = { onFilterChange(filter) },
                        label = { Text(filter.displayNameAr) },
                        modifier = Modifier.testTag("settings_filter_${filter.name.lowercase()}")
                    )
                }
            }
        }

        SettingCard(title = stringResource(R.string.blur_target_title)) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(BlurTarget.FULL_FACE, BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES).forEach { target ->
                    FilterChip(
                        selected = settings.blurTarget == target,
                        onClick = { onTargetChange(target) },
                        label = { Text(target.displayNameAr) },
                        modifier = Modifier.testTag("settings_target_${target.name.lowercase()}")
                    )
                }
            }
        }

        SettingCard(title = stringResource(R.string.blur_style_title)) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(BlurStyle.GAUSSIAN, BlurStyle.PIXELATE, BlurStyle.FROSTED_SOLID).forEach { style ->
                    FilterChip(
                        selected = settings.blurStyle == style,
                        onClick = { onStyleChange(style) },
                        label = { Text(style.displayNameAr) },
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
                modifier = Modifier.testTag("settings_intensity_slider")
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("تمويه أحادي اللون (Grayscale)", style = MaterialTheme.typography.bodyMedium)
                Switch(
                    checked = settings.grayscaleBlur,
                    onCheckedChange = onGrayscaleChange,
                    modifier = Modifier.testTag("settings_grayscale_switch")
                )
            }
        }

        SettingCard(title = stringResource(R.string.ad_settings_title)) {
            Text(
                text = stringResource(R.string.ad_settings_subtitle),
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
                color = MaterialTheme.colorScheme.onSurface
            )
            content()
        }
    }
}
