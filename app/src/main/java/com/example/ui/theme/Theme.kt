package com.example.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

@Immutable
data class EmeraldTokens(
    val isDark: Boolean,
    val backdropTop: Color,
    val backdropBottom: Color,
    val glowEmerald: Color,
    val ctaStart: Color,
    val ctaEnd: Color,
    val ctaContent: Color,
    val borderHighlight: Color,
    val borderMuted: Color,
    val heroCardStart: Color,
    val heroCardEnd: Color,
    val shadowTint: Color
)

private val DarkEmeraldTokens = EmeraldTokens(
    isDark = true,
    backdropTop = DarkBackdropTop,
    backdropBottom = DarkBackdropBottom,
    glowEmerald = DarkGlowEmerald,
    ctaStart = DarkDeepButtonStart,
    ctaEnd = DarkDeepButtonEnd,
    ctaContent = DarkOnPrimary,
    borderHighlight = DarkCardBorderHighlight,
    borderMuted = DarkCardBorderMuted,
    heroCardStart = Color(0xFF0D1713),
    heroCardEnd = Color(0xFF000000),
    shadowTint = Color(0xFF000000)
)

private val LightEmeraldTokens = EmeraldTokens(
    isDark = false,
    backdropTop = LightBackdropTop,
    backdropBottom = LightBackdropBottom,
    glowEmerald = LightGlowEmerald,
    ctaStart = LightDeepButtonStart,
    ctaEnd = LightDeepButtonEnd,
    ctaContent = Color.White,
    borderHighlight = LightCardBorderHighlight,
    borderMuted = LightCardBorderMuted,
    heroCardStart = Color(0xFF0D4432),
    heroCardEnd = Color(0xFF06251B),
    shadowTint = Color(0xFF0A2E22)
)

val LocalEmeraldTokens = staticCompositionLocalOf { DarkEmeraldTokens }

object GhaddTheme {
    val tokens: EmeraldTokens
        @Composable get() = LocalEmeraldTokens.current
}

private val LightColorScheme = lightColorScheme(
    primary = EmeraldPrimary,
    onPrimary = EmeraldOnPrimary,
    primaryContainer = EmeraldContainer,
    onPrimaryContainer = EmeraldOnContainer,
    secondary = SlateSecondary,
    onSecondary = SlateOnSecondary,
    secondaryContainer = SlateContainer,
    onSecondaryContainer = SlateOnContainer,
    tertiary = GoldTertiary,
    onTertiary = GoldOnTertiary,
    tertiaryContainer = GoldContainer,
    onTertiaryContainer = GoldOnContainer,
    background = LightBackground,
    onBackground = LightOnBackground,
    surface = LightSurface,
    onSurface = LightOnSurface,
    surfaceVariant = LightSurfaceVariant,
    onSurfaceVariant = LightOnSurfaceVariant,
    surfaceContainerLow = LightSurfaceContainerLow,
    surfaceContainer = LightSurfaceContainer,
    surfaceContainerHigh = LightSurfaceContainerHigh,
    outline = LightOutline,
    outlineVariant = LightOutlineVariant,
    error = ErrorRed,
    errorContainer = ErrorContainer
)

private val DarkColorScheme = darkColorScheme(
    primary = DarkPrimary,
    onPrimary = DarkOnPrimary,
    primaryContainer = DarkPrimaryContainer,
    onPrimaryContainer = DarkOnPrimaryContainer,
    secondary = DarkSecondary,
    onSecondary = DarkOnSecondary,
    secondaryContainer = DarkSecondaryContainer,
    onSecondaryContainer = DarkOnSecondaryContainer,
    tertiary = DarkTertiary,
    onTertiary = DarkOnTertiary,
    tertiaryContainer = DarkTertiaryContainer,
    onTertiaryContainer = DarkOnTertiaryContainer,
    background = DarkBackground,
    onBackground = DarkOnBackground,
    surface = DarkSurface,
    onSurface = DarkOnSurface,
    surfaceVariant = DarkSurfaceVariant,
    onSurfaceVariant = DarkOnSurfaceVariant,
    surfaceContainerLow = DarkSurfaceContainerLow,
    surfaceContainer = DarkSurfaceContainer,
    surfaceContainerHigh = DarkSurfaceContainerHigh,
    outline = DarkOutline,
    outlineVariant = DarkOutlineVariant,
    error = DarkErrorRed,
    errorContainer = DarkErrorContainer
)

val AppShapes = Shapes(
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(18.dp),
    large = RoundedCornerShape(24.dp),
    extraLarge = RoundedCornerShape(28.dp)
)

@Composable
fun GhaddAlBasarTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val colorScheme = if (darkTheme) DarkColorScheme else LightColorScheme
    val tokens = if (darkTheme) DarkEmeraldTokens else LightEmeraldTokens

    CompositionLocalProvider(LocalEmeraldTokens provides tokens) {
        MaterialTheme(
            colorScheme = colorScheme,
            typography = AppTypography,
            shapes = AppShapes,
            content = content
        )
    }
}
