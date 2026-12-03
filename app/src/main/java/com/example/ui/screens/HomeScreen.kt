package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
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
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.rounded.Apps
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Groups
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Language
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.domain.model.ProcessingStats
import com.example.domain.model.ScreenShieldStatus
import com.example.ui.components.CompactEmeraldCtaButton
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.PrivacyBadgePill
import com.example.ui.components.SectionHeader
import com.example.ui.theme.GhaddTheme

@Composable
fun HomeScreen(
    stats: ProcessingStats,
    shieldStatus: ScreenShieldStatus,
    installedProtectedAppsCount: Int,
    isExpandedScreen: Boolean,
    onOpenPhotoStudio: () -> Unit,
    onOpenVideoStudio: () -> Unit,
    onOpenProtectedApps: () -> Unit,
    onOpenProtectedBrowser: () -> Unit,
    onOpenScreenShield: () -> Unit,
    modifier: Modifier = Modifier
) {
    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .testTag("home_screen"),
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp)
    ) {
        item {
            if (isExpandedScreen) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(16.dp),
                    verticalAlignment = Alignment.Top
                ) {
                    HeroBanner(
                        shieldStatus = shieldStatus,
                        onPrimaryClick = onOpenPhotoStudio,
                        modifier = Modifier.weight(1.25f)
                    )
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        InlineStatsStrip(stats = stats)
                        ShieldStatusRow(
                            shieldStatus = shieldStatus,
                            installedProtectedAppsCount = installedProtectedAppsCount,
                            onClick = onOpenScreenShield
                        )
                    }
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    HeroBanner(
                        shieldStatus = shieldStatus,
                        onPrimaryClick = onOpenPhotoStudio
                    )
                    ShieldStatusRow(
                        shieldStatus = shieldStatus,
                        installedProtectedAppsCount = installedProtectedAppsCount,
                        onClick = onOpenScreenShield
                    )
                    InlineStatsStrip(stats = stats)
                }
            }
        }

        item {
            SectionHeader(
                title = stringResource(R.string.quick_actions_title),
                subtitle = "أدوات التمويه الذكي ومعالجة الوسائط محلياً"
            )
        }

        if (isExpandedScreen) {
            item {
                Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        ActionTile(
                            title = stringResource(R.string.action_blur_photo),
                            description = stringResource(R.string.action_blur_photo_desc),
                            icon = Icons.Rounded.Image,
                            tint = MaterialTheme.colorScheme.primary,
                            testTag = "home_action_photo",
                            onClick = onOpenPhotoStudio,
                            modifier = Modifier.weight(1f)
                        )
                        ActionTile(
                            title = stringResource(R.string.action_blur_video),
                            description = stringResource(R.string.action_blur_video_desc),
                            icon = Icons.Rounded.Movie,
                            tint = MaterialTheme.colorScheme.secondary,
                            testTag = "home_action_video",
                            onClick = onOpenVideoStudio,
                            modifier = Modifier.weight(1f)
                        )
                        ActionTile(
                            title = stringResource(R.string.action_safe_browser),
                            description = stringResource(R.string.action_safe_browser_desc),
                            icon = Icons.Rounded.Language,
                            tint = MaterialTheme.colorScheme.tertiary,
                            testTag = "home_action_browser",
                            onClick = onOpenProtectedBrowser,
                            modifier = Modifier.weight(1f)
                        )
                        ActionTile(
                            title = stringResource(R.string.action_screen_shield),
                            description = stringResource(R.string.action_screen_shield_desc),
                            icon = Icons.Rounded.Layers,
                            tint = MaterialTheme.colorScheme.primary,
                            testTag = "home_action_shield",
                            onClick = onOpenScreenShield,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    AppsShortcutBanner(
                        installedProtectedAppsCount = installedProtectedAppsCount,
                        onClick = onOpenProtectedApps
                    )
                }
            }
        } else {
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    ActionTile(
                        title = stringResource(R.string.action_blur_photo),
                        description = stringResource(R.string.action_blur_photo_desc),
                        icon = Icons.Rounded.Image,
                        tint = MaterialTheme.colorScheme.primary,
                        testTag = "home_action_photo",
                        onClick = onOpenPhotoStudio,
                        modifier = Modifier.weight(1f)
                    )
                    ActionTile(
                        title = stringResource(R.string.action_blur_video),
                        description = stringResource(R.string.action_blur_video_desc),
                        icon = Icons.Rounded.Movie,
                        tint = MaterialTheme.colorScheme.secondary,
                        testTag = "home_action_video",
                        onClick = onOpenVideoStudio,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    ActionTile(
                        title = stringResource(R.string.action_safe_browser),
                        description = stringResource(R.string.action_safe_browser_desc),
                        icon = Icons.Rounded.Language,
                        tint = MaterialTheme.colorScheme.tertiary,
                        testTag = "home_action_browser",
                        onClick = onOpenProtectedBrowser,
                        modifier = Modifier.weight(1f)
                    )
                    ActionTile(
                        title = stringResource(R.string.action_screen_shield),
                        description = stringResource(R.string.action_screen_shield_desc),
                        icon = Icons.Rounded.Layers,
                        tint = MaterialTheme.colorScheme.primary,
                        testTag = "home_action_shield",
                        onClick = onOpenScreenShield,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
            item {
                AppsShortcutBanner(
                    installedProtectedAppsCount = installedProtectedAppsCount,
                    onClick = onOpenProtectedApps
                )
            }
        }

        item { Spacer(modifier = Modifier.height(6.dp)) }
    }
}

@Composable
private fun HeroBanner(
    shieldStatus: ScreenShieldStatus,
    onPrimaryClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val tokens = GhaddTheme.tokens
    val isShieldActive = shieldStatus is ScreenShieldStatus.Active && !shieldStatus.isPaused

    EmeraldCardSurface(
        onClick = onPrimaryClick,
        highlighted = true,
        containerColor = Color.Transparent,
        shape = RoundedCornerShape(28.dp),
        modifier = modifier
            .fillMaxWidth()
            .testTag("hero_banner_card")
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .background(
                    Brush.linearGradient(
                        colors = listOf(tokens.heroCardStart, tokens.heroCardEnd)
                    )
                )
                .drawBehind {
                    drawCircle(
                        brush = Brush.radialGradient(
                            colors = listOf(
                                tokens.glowEmerald.copy(alpha = 0.22f),
                                Color.Transparent
                            ),
                            center = Offset(size.width * 0.14f, size.height * 0.26f),
                            radius = size.width * 0.55f
                        ),
                        radius = size.width * 0.55f,
                        center = Offset(size.width * 0.14f, size.height * 0.26f)
                    )
                }
                .padding(20.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        PrivacyBadgePill(text = stringResource(R.string.hero_badge))
                        Text(
                            text = stringResource(R.string.hero_title),
                            style = MaterialTheme.typography.headlineSmall,
                            fontWeight = FontWeight.Bold,
                            color = Color.White
                        )
                        Text(
                            text = stringResource(R.string.hero_desc),
                            style = MaterialTheme.typography.bodySmall,
                            color = Color(0xFFCDE5DA),
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    Spacer(modifier = Modifier.width(12.dp))
                    Surface(
                        shape = RoundedCornerShape(22.dp),
                        color = Color.Black,
                        border = BorderStroke(
                            1.dp,
                            if (isShieldActive) {
                                MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                            } else {
                                Color.White.copy(alpha = 0.16f)
                            }
                        ),
                        modifier = Modifier
                            .height(106.dp)
                            .aspectRatio(1086f / 1448f)
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.ghadd_official_logo),
                            contentDescription = stringResource(R.string.app_name),
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(8.dp)
                        )
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.Start,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CompactEmeraldCtaButton(
                        text = "ابدأ التمويه",
                        icon = Icons.Rounded.AutoFixHigh,
                        onClick = onPrimaryClick,
                        modifier = Modifier.testTag("hero_start_button")
                    )
                }
            }
        }
    }
}

@Composable
private fun InlineStatsStrip(stats: ProcessingStats) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        StatCardCell(
            value = stats.photosProtected.toString(),
            label = stringResource(R.string.stats_photos_label),
            icon = Icons.Rounded.PhotoLibrary,
            accent = MaterialTheme.colorScheme.primary,
            modifier = Modifier.weight(1f)
        )
        StatCardCell(
            value = stats.videosProtected.toString(),
            label = stringResource(R.string.stats_videos_label),
            icon = Icons.Rounded.VideoLibrary,
            accent = MaterialTheme.colorScheme.secondary,
            modifier = Modifier.weight(1f)
        )
        StatCardCell(
            value = stats.peopleBlurredTotal.toString(),
            label = stringResource(R.string.stats_people_label),
            icon = Icons.Rounded.Groups,
            accent = MaterialTheme.colorScheme.tertiary,
            modifier = Modifier.weight(1f)
        )
    }
}

@Composable
private fun StatCardCell(
    value: String,
    label: String,
    icon: ImageVector,
    accent: Color,
    modifier: Modifier = Modifier
) {
    EmeraldCardSurface(
        modifier = modifier,
        shape = RoundedCornerShape(20.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Surface(
                shape = CircleShape,
                color = accent.copy(alpha = 0.14f)
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = accent,
                    modifier = Modifier
                        .padding(8.dp)
                        .size(18.dp)
                )
            }
            Text(
                text = value,
                style = MaterialTheme.typography.headlineSmall.copy(
                    fontFeatureSettings = "tnum"
                ),
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun ShieldStatusRow(
    shieldStatus: ScreenShieldStatus,
    installedProtectedAppsCount: Int,
    onClick: () -> Unit
) {
    val isActive = shieldStatus is ScreenShieldStatus.Active && !shieldStatus.isPaused
    val statusText = when (shieldStatus) {
        ScreenShieldStatus.Inactive -> "متوقف حالياً • $installedProtectedAppsCount تطبيق مثبّت جاهز للمراقبة"
        is ScreenShieldStatus.Active -> if (shieldStatus.isPaused) {
            "درع الشاشة متوقف مؤقتاً — اضغط للاستئناف"
        } else {
            "يعمل الآن • تتبع مستمر (${shieldStatus.detectedRegions} مناطق محمية)"
        }
        is ScreenShieldStatus.Error -> shieldStatus.messageAr
    }

    EmeraldCardSurface(
        onClick = onClick,
        highlighted = isActive,
        shape = RoundedCornerShape(22.dp),
        containerColor = if (isActive) {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.72f)
        } else {
            MaterialTheme.colorScheme.surfaceContainerLow
        },
        modifier = Modifier
            .fillMaxWidth()
            .testTag("home_shield_status_card")
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = if (isActive) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.primaryContainer
                }
            ) {
                Icon(
                    imageVector = if (isActive) Icons.Rounded.Shield else Icons.Rounded.PlayArrow,
                    contentDescription = null,
                    tint = if (isActive) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.primary,
                    modifier = Modifier
                        .padding(11.dp)
                        .size(22.dp)
                )
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = if (isActive) "خيار الوسيط (درع الشاشة) نشط" else "تشغيل خيار الوسيط (درع الشاشة)",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = statusText,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Surface(
                shape = RoundedCornerShape(50),
                color = MaterialTheme.colorScheme.primary.copy(alpha = 0.14f),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.30f))
            ) {
                Text(
                    text = if (isActive) "إدارة" else "تفعيل",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                )
            }
        }
    }
}

@Composable
private fun ActionTile(
    title: String,
    description: String,
    icon: ImageVector,
    tint: Color,
    testTag: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    EmeraldCardSurface(
        onClick = onClick,
        shape = RoundedCornerShape(22.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = modifier.testTag(testTag)
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = tint.copy(alpha = 0.14f),
                    border = BorderStroke(1.dp, tint.copy(alpha = 0.25f))
                ) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = tint,
                        modifier = Modifier
                            .padding(10.dp)
                            .size(22.dp)
                    )
                }
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.ArrowForward,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f),
                    modifier = Modifier.size(18.dp)
                )
            }
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = description,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun AppsShortcutBanner(
    installedProtectedAppsCount: Int,
    onClick: () -> Unit
) {
    EmeraldCardSurface(
        onClick = onClick,
        shape = RoundedCornerShape(22.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        modifier = Modifier
            .fillMaxWidth()
            .testTag("home_action_apps")
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = MaterialTheme.colorScheme.primaryContainer
            ) {
                Icon(
                    imageVector = Icons.Rounded.Apps,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier
                        .padding(10.dp)
                        .size(22.dp)
                )
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "التطبيقات المحمية",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "TikTok وInstagram وYouTube والمتصفحات ($installedProtectedAppsCount مثبّت)",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Icon(
                imageVector = Icons.AutoMirrored.Rounded.ArrowForward,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(20.dp)
            )
        }
    }
}
