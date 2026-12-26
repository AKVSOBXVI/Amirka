package com.example.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Shield
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.PhotoLibrary
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Shield
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.ui.screens.HomeScreen
import com.example.ui.screens.MediaStudioScreen
import com.example.ui.screens.ProtectionShieldScreen
import com.example.ui.screens.SettingsScreen

enum class AppTab(
    val labelRes: Int,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector,
    val testTag: String
) {
    HOME(R.string.nav_home, Icons.Filled.Home, Icons.Outlined.Home, "nav_home"),
    STUDIO(R.string.nav_studio, Icons.Filled.PhotoLibrary, Icons.Outlined.PhotoLibrary, "nav_studio"),
    SHIELD(R.string.nav_shield, Icons.Filled.Shield, Icons.Outlined.Shield, "nav_shield"),
    SETTINGS(R.string.nav_settings, Icons.Filled.Settings, Icons.Outlined.Settings, "nav_settings")
}

@Composable
fun GhaddAlBasarApp(viewModel: GhaddViewModel) {
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val shieldStatus by viewModel.shieldStatus.collectAsStateWithLifecycle()
    val studioState by viewModel.studioState.collectAsStateWithLifecycle()
    var currentTab by rememberSaveable { mutableStateOf(AppTab.HOME) }

    Scaffold(
        contentWindowInsets = WindowInsets.safeDrawing,
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            Column {
                HorizontalDivider(
                    thickness = 1.dp,
                    color = MaterialTheme.colorScheme.outline.copy(alpha = 0.7f)
                )
                NavigationBar(
                    containerColor = MaterialTheme.colorScheme.surface,
                    tonalElevation = 0.dp
                ) {
                    AppTab.entries.forEach { tab ->
                        val selected = tab == currentTab
                        NavigationBarItem(
                            selected = selected,
                            onClick = { currentTab = tab },
                            icon = {
                                Icon(
                                    imageVector = if (selected) tab.selectedIcon else tab.unselectedIcon,
                                    contentDescription = stringResource(tab.labelRes)
                                )
                            },
                            label = {
                                Text(
                                    text = stringResource(tab.labelRes),
                                    maxLines = 1
                                )
                            },
                            colors = NavigationBarItemDefaults.colors(
                                selectedIconColor = MaterialTheme.colorScheme.primary,
                                selectedTextColor = MaterialTheme.colorScheme.onBackground,
                                indicatorColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.22f),
                                unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant
                            ),
                            modifier = Modifier.testTag(tab.testTag)
                        )
                    }
                }
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            when (currentTab) {
                AppTab.HOME -> HomeScreen(
                    settings = settings,
                    shieldStatus = shieldStatus,
                    onOpenStudio = { currentTab = AppTab.STUDIO },
                    onOpenShield = { currentTab = AppTab.SHIELD },
                    onOpenSettings = { currentTab = AppTab.SETTINGS }
                )
                AppTab.STUDIO -> MediaStudioScreen(
                    settings = settings,
                    state = studioState,
                    onPickPhotoUri = viewModel::loadAndBlurImage,
                    onFilterChange = viewModel::setPersonFilter,
                    onSave = viewModel::saveBlurredToGallery,
                    onShare = viewModel::shareBlurredImage
                )
                AppTab.SHIELD -> ProtectionShieldScreen(
                    settings = settings,
                    status = shieldStatus
                )
                AppTab.SETTINGS -> SettingsScreen(
                    settings = settings,
                    onFilterChange = viewModel::setPersonFilter,
                    onTargetChange = viewModel::setBlurTarget,
                    onStyleChange = viewModel::setBlurStyle,
                    onIntensityChange = viewModel::setBlurIntensity,
                    onGrayscaleChange = viewModel::setGrayscale
                )
            }
        }
    }
}
