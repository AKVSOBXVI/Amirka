package com.example.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp

private val GhaddDarkScheme = darkColorScheme(
    primary = EmeraldPrimary,
    onPrimary = ObsidianBg,
    primaryContainer = EmeraldContainer,
    onPrimaryContainer = SoftWhite,
    secondary = TealAccent,
    onSecondary = ObsidianBg,
    background = ObsidianBg,
    onBackground = SoftWhite,
    surface = ObsidianSurface,
    onSurface = SoftWhite,
    surfaceVariant = ObsidianCard,
    onSurfaceVariant = MutedSlate,
    outline = ObsidianBorder,
    error = CoralDanger,
    onError = SoftWhite
)

private val GhaddShapes = Shapes(
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(24.dp)
)

@Composable
fun GhaddAlBasarTheme(content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
        MaterialTheme(
            colorScheme = GhaddDarkScheme,
            typography = GhaddTypography,
            shapes = GhaddShapes,
            content = content
        )
    }
}
