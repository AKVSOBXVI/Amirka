package com.example.ui

import android.app.Activity
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.outlined.Apps
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Shield
import androidx.compose.material.icons.rounded.Apps
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.material3.windowsizeclass.WindowSizeClass
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.domain.model.ScreenShieldStatus
import com.example.ui.screens.AutoShieldAppsScreen
import com.example.ui.screens.HomeScreen
import com.example.ui.screens.ProtectedAppsScreen
import com.example.ui.screens.ProtectionShieldScreen
import com.example.ui.screens.SettingsPlatformsScreen
import com.example.ui.screens.ShieldTab
import com.example.ui.screens.StudioMode
import com.example.ui.theme.GhaddTheme
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.absoluteValue

private object PageIndex {
    const val HOME = 0
    const val SHIELD = 1
    const val APPS = 2
    const val SETTINGS = 3
}

private data class NavDestinationItem(
    val pageIndex: Int,
    val labelRes: Int,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector,
    val testTag: String
)

private val navItems = listOf(
    NavDestinationItem(
        pageIndex = PageIndex.HOME,
        labelRes = R.string.nav_home,
        selectedIcon = Icons.Rounded.Home,
        unselectedIcon = Icons.Outlined.Home,
        testTag = "nav_home"
    ),
    NavDestinationItem(
        pageIndex = PageIndex.SHIELD,
        labelRes = R.string.nav_shield,
        selectedIcon = Icons.Rounded.Shield,
        unselectedIcon = Icons.Outlined.Shield,
        testTag = "nav_shield"
    ),
    NavDestinationItem(
        pageIndex = PageIndex.APPS,
        labelRes = R.string.nav_apps,
        selectedIcon = Icons.Rounded.Apps,
        unselectedIcon = Icons.Outlined.Apps,
        testTag = "nav_apps"
    ),
    NavDestinationItem(
        pageIndex = PageIndex.SETTINGS,
        labelRes = R.string.nav_settings,
        selectedIcon = Icons.Rounded.Settings,
        unselectedIcon = Icons.Outlined.Settings,
        testTag = "nav_settings"
    )
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GhaddAlBasarApp(
    viewModel: GhaddViewModel,
    windowSizeClass: WindowSizeClass,
    onSignOut: (() -> Unit)? = null,
    showSplashInitially: Boolean = false
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val pagerState = rememberPagerState(initialPage = PageIndex.HOME, pageCount = { navItems.size })
    var activeNavJob by remember { mutableStateOf<Job?>(null) }

    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val stats by viewModel.stats.collectAsStateWithLifecycle()
    val accountState by viewModel.accountState.collectAsStateWithLifecycle()
    val adConsentState by viewModel.adConsentState.collectAsStateWithLifecycle()
    val unityAdsState by viewModel.unityAdsState.collectAsStateWithLifecycle()
    val protectedApps by viewModel.protectedApps.collectAsStateWithLifecycle()
    val autoShieldCandidates by viewModel.autoShieldCandidates.collectAsStateWithLifecycle()
    val imageState by viewModel.imageStudioState.collectAsStateWithLifecycle()
    val videoState by viewModel.videoStudioState.collectAsStateWithLifecycle()
    val liveVideoRegions by viewModel.liveVideoRegions.collectAsStateWithLifecycle()
    val liveVideoOverlayBitmap by viewModel.liveVideoOverlayBitmap.collectAsStateWithLifecycle()
    val liveCameraOverlayBitmap by viewModel.liveCameraOverlayBitmap.collectAsStateWithLifecycle()
    val liveCameraRegionsCount by viewModel.liveCameraRegionsCount.collectAsStateWithLifecycle()
    val shieldStatus by viewModel.shieldStatus.collectAsStateWithLifecycle()
    val browserOverlayBitmap by viewModel.browserOverlayBitmap.collectAsStateWithLifecycle()
    val browserIsScanning by viewModel.browserIsScanning.collectAsStateWithLifecycle()
    val browserStatsText by viewModel.browserStatsText.collectAsStateWithLifecycle()

    var studioMode by rememberSaveable { mutableStateOf(StudioMode.PHOTO) }
    var shieldTab by rememberSaveable { mutableStateOf(ShieldTab.MEDIA) }
    var showSplash by rememberSaveable { mutableStateOf(showSplashInitially) }
    var showAutoShieldPicker by rememberSaveable { mutableStateOf(false) }

    val snackbarHostState = remember { SnackbarHostState() }
    LaunchedEffect(Unit) {
        launch {
            delay(650L)
            viewModel.initializeUnityAds()
        }
        viewModel.uiMessages.collect { message ->
            snackbarHostState.showSnackbar(message)
        }
    }

    val useNavRail = windowSizeClass.widthSizeClass == WindowWidthSizeClass.Expanded
    val isExpandedContent = windowSizeClass.widthSizeClass == WindowWidthSizeClass.Expanded ||
        windowSizeClass.widthSizeClass == WindowWidthSizeClass.Medium
    val installedProtectedAppsCount = remember(protectedApps) {
        protectedApps.count { it.isInstalled }
    }

    fun navigateToPage(index: Int) {
        if (pagerState.currentPage == index && pagerState.currentPageOffsetFraction == 0f) return
        activeNavJob?.cancel()
        activeNavJob = scope.launch {
            if (kotlin.math.abs(pagerState.currentPage - index) == 1) {
                pagerState.animateScrollToPage(
                    page = index,
                    animationSpec = tween(durationMillis = 220, easing = FastOutSlowInEasing)
                )
            } else {
                pagerState.scrollToPage(index)
            }
        }
    }

    BackHandler(enabled = pagerState.currentPage != PageIndex.HOME) {
        navigateToPage(PageIndex.HOME)
    }

    BackHandler(enabled = pagerState.currentPage == PageIndex.HOME && !showSplash) {
        val activity = context as? Activity
        if (activity != null) {
            viewModel.exitAppWithInterstitialIfReady(activity) {
                activity.finish()
            }
        }
    }

    val tokens = GhaddTheme.tokens

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(
                Brush.verticalGradient(
                    colors = listOf(tokens.backdropTop, tokens.backdropBottom)
                )
            )
            .drawBehind {
                drawCircle(
                    brush = Brush.radialGradient(
                        colors = listOf(
                            tokens.glowEmerald.copy(alpha = if (tokens.isDark) 0.14f else 0.08f),
                            Color.Transparent
                        ),
                        center = Offset(size.width * 0.5f, size.height * 0.08f),
                        radius = size.maxDimension * 0.55f
                    ),
                    radius = size.maxDimension * 0.55f,
                    center = Offset(size.width * 0.5f, size.height * 0.08f)
                )
            }
    ) {
        Row(modifier = Modifier.fillMaxSize()) {
            if (useNavRail) {
                NavigationRail(
                    modifier = Modifier
                        .fillMaxHeight()
                        .windowInsetsPadding(WindowInsets.safeDrawing),
                    containerColor = MaterialTheme.colorScheme.surfaceContainerLow.copy(alpha = 0.92f)
                ) {
                    Spacer(modifier = Modifier.weight(0.15f))
                    Surface(
                        shape = RoundedCornerShape(14.dp),
                        color = Color.Black,
                        border = BorderStroke(1.dp, tokens.borderMuted),
                        modifier = Modifier
                            .padding(bottom = 14.dp)
                            .size(46.dp)
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.ghadd_official_logo),
                            contentDescription = stringResource(R.string.app_name),
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(4.dp)
                        )
                    }
                    navItems.forEach { item ->
                        val selected = pagerState.currentPage == item.pageIndex
                        NavigationRailItem(
                            selected = selected,
                            onClick = { navigateToPage(item.pageIndex) },
                            icon = {
                                Icon(
                                    imageVector = if (selected) item.selectedIcon else item.unselectedIcon,
                                    contentDescription = stringResource(item.labelRes)
                                )
                            },
                            label = { Text(stringResource(item.labelRes)) },
                            colors = NavigationRailItemDefaults.colors(
                                selectedIconColor = MaterialTheme.colorScheme.primary,
                                selectedTextColor = MaterialTheme.colorScheme.primary,
                                indicatorColor = MaterialTheme.colorScheme.primaryContainer
                            ),
                            modifier = Modifier.testTag(item.testTag)
                        )
                    }
                    Spacer(modifier = Modifier.weight(1f))
                }
            }

            Scaffold(
                modifier = Modifier.weight(1f),
                containerColor = Color.Transparent,
                contentWindowInsets = WindowInsets.safeDrawing,
                snackbarHost = { SnackbarHost(hostState = snackbarHostState) },
                topBar = {
                    val currentPage = pagerState.currentPage
                    val shieldRunning = shieldStatus is ScreenShieldStatus.Active &&
                        !(shieldStatus as ScreenShieldStatus.Active).isPaused

                    CenterAlignedTopAppBar(
                        colors = TopAppBarDefaults.centerAlignedTopAppBarColors(
                            containerColor = Color.Transparent,
                            scrolledContainerColor = MaterialTheme.colorScheme.surfaceContainerLow.copy(alpha = 0.92f)
                        ),
                        navigationIcon = {
                            if (currentPage != PageIndex.HOME) {
                                IconButton(
                                    onClick = { navigateToPage(PageIndex.HOME) },
                                    modifier = Modifier
                                        .minimumInteractiveComponentSize()
                                        .testTag("top_back_to_home")
                                ) {
                                    Icon(
                                        imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                        contentDescription = "العودة إلى الرئيسية"
                                    )
                                }
                            } else {
                                Surface(
                                    shape = RoundedCornerShape(12.dp),
                                    color = Color.Black,
                                    border = BorderStroke(1.dp, tokens.borderMuted),
                                    modifier = Modifier
                                        .padding(start = 12.dp)
                                        .size(38.dp)
                                ) {
                                    Image(
                                        painter = painterResource(id = R.drawable.ghadd_official_logo),
                                        contentDescription = stringResource(R.string.app_name),
                                        contentScale = ContentScale.Fit,
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .padding(3.dp)
                                    )
                                }
                            }
                        },
                        title = {
                            val titleText = when (currentPage) {
                                PageIndex.SHIELD -> stringResource(R.string.shield_title)
                                PageIndex.APPS -> "التطبيقات المحمية"
                                PageIndex.SETTINGS -> "الإعدادات والتوافق"
                                else -> stringResource(R.string.app_name)
                            }
                            Text(
                                text = titleText,
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.Bold
                            )
                        },
                        actions = {

                            Surface(
                                onClick = {
                                    shieldTab = ShieldTab.OVERLAY
                                    navigateToPage(PageIndex.SHIELD)
                                },
                                shape = RoundedCornerShape(50),
                                color = if (shieldRunning) {
                                    MaterialTheme.colorScheme.primary
                                } else {
                                    MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.78f)
                                },
                                border = BorderStroke(
                                    1.dp,
                                    if (shieldRunning) {
                                        Color.Transparent
                                    } else {
                                        tokens.borderHighlight.copy(alpha = 0.38f)
                                    }
                                ),
                                modifier = Modifier
                                    .padding(end = 12.dp)
                                    .minimumInteractiveComponentSize()
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                                ) {
                                    if (shieldRunning) {
                                        Box(
                                            modifier = Modifier
                                                .size(7.dp)
                                                .background(MaterialTheme.colorScheme.onPrimary, CircleShape)
                                        )
                                    } else {
                                        Icon(
                                            imageVector = Icons.Rounded.Lock,
                                            contentDescription = "حالة الخصوصية المحلية",
                                            tint = MaterialTheme.colorScheme.primary,
                                            modifier = Modifier.size(13.dp)
                                        )
                                    }
                                    Text(
                                        text = if (shieldRunning) "الدرع نشط" else "محلي",
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.Bold,
                                        color = if (shieldRunning) {
                                            MaterialTheme.colorScheme.onPrimary
                                        } else {
                                            MaterialTheme.colorScheme.onPrimaryContainer
                                        }
                                    )
                                }
                            }
                        }
                    )
                },
                bottomBar = {
                    if (!useNavRail) {
                        Column {
                            HorizontalDivider(
                                color = tokens.borderHighlight.copy(alpha = 0.16f),
                                thickness = 1.dp
                            )
                            NavigationBar(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerLow.copy(alpha = 0.96f),
                                tonalElevation = 0.dp
                            ) {
                                navItems.forEach { item ->
                                    val selected = pagerState.currentPage == item.pageIndex
                                    NavigationBarItem(
                                        selected = selected,
                                        onClick = { navigateToPage(item.pageIndex) },
                                        icon = {
                                            Icon(
                                                imageVector = if (selected) item.selectedIcon else item.unselectedIcon,
                                                contentDescription = stringResource(item.labelRes)
                                            )
                                        },
                                        label = {
                                            Text(
                                                text = stringResource(item.labelRes),
                                                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
                                            )
                                        },
                                        colors = NavigationBarItemDefaults.colors(
                                            selectedIconColor = MaterialTheme.colorScheme.primary,
                                            selectedTextColor = MaterialTheme.colorScheme.primary,
                                            unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                            unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                            indicatorColor = MaterialTheme.colorScheme.primaryContainer
                                        ),
                                        modifier = Modifier.testTag(item.testTag)
                                    )
                                }
                            }
                        }
                    }
                }
            ) { innerPadding ->
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(innerPadding),
                    contentAlignment = Alignment.TopCenter
                ) {
                    val contentModifier = if (isExpandedContent) {
                        Modifier
                            .fillMaxSize()
                            .widthIn(max = 1120.dp)
                    } else {
                        Modifier.fillMaxSize()
                    }

                    HorizontalPager(
                        state = pagerState,
                        beyondViewportPageCount = 0,
                        modifier = contentModifier.testTag("main_horizontal_pager")
                    ) { page ->
                        val pageOffset = ((pagerState.currentPage - page) + pagerState.currentPageOffsetFraction).absoluteValue
                        val pageModifier = Modifier
                            .fillMaxSize()
                            .graphicsLayer {
                                val clamped = pageOffset.coerceIn(0f, 1f)
                                alpha = 1f - (clamped * 0.18f)
                                val scale = 1f - (clamped * 0.025f)
                                scaleX = scale
                                scaleY = scale
                            }

                        Box(modifier = pageModifier) {
                            when (page) {
                                PageIndex.HOME -> HomeScreen(
                                    stats = stats,
                                    shieldStatus = shieldStatus,
                                    installedProtectedAppsCount = installedProtectedAppsCount,
                                    isExpandedScreen = isExpandedContent,
                                    onOpenPhotoStudio = {
                                        shieldTab = ShieldTab.MEDIA
                                        studioMode = StudioMode.PHOTO
                                        navigateToPage(PageIndex.SHIELD)
                                    },
                                    onOpenVideoStudio = {
                                        shieldTab = ShieldTab.MEDIA
                                        studioMode = StudioMode.VIDEO
                                        navigateToPage(PageIndex.SHIELD)
                                    },
                                    onOpenProtectedApps = {
                                        navigateToPage(PageIndex.APPS)
                                    },
                                    onOpenProtectedBrowser = {
                                        shieldTab = ShieldTab.BROWSER
                                        navigateToPage(PageIndex.SHIELD)
                                    },
                                    onOpenScreenShield = {
                                        shieldTab = ShieldTab.OVERLAY
                                        navigateToPage(PageIndex.SHIELD)
                                    }
                                )

                                PageIndex.SHIELD -> ProtectionShieldScreen(
                                    selectedTab = shieldTab,
                                    onTabChange = { shieldTab = it },
                                    studioMode = studioMode,
                                    onStudioModeChange = { studioMode = it },
                                    settings = settings,
                                    imageState = imageState,
                                    videoState = videoState,
                                    liveVideoRegions = liveVideoRegions,
                                    liveVideoOverlayBitmap = liveVideoOverlayBitmap,
                                    liveCameraOverlayBitmap = liveCameraOverlayBitmap,
                                    liveCameraRegionsCount = liveCameraRegionsCount,
                                    shieldStatus = shieldStatus,
                                    browserOverlayBitmap = browserOverlayBitmap,
                                    browserIsScanning = browserIsScanning,
                                    browserStatsText = browserStatsText,
                                    isExpandedScreen = isExpandedContent,
                                    onImageSelected = viewModel::loadAndBlurImage,
                                    onClearImagePreview = viewModel::clearImagePreview,
                                    onScanLiveCameraFrame = viewModel::scanLiveCameraFrame,
                                    onScanLiveCameraFrameSynced = viewModel::scanLiveCameraFrameSynced,
                                    onReportLiveCameraFrameTimestamp = viewModel::reportLiveCameraFrameTimestamp,
                                    onResetLiveCameraTracking = viewModel::resetLiveCameraTracking,
                                    canScanLiveCameraFrame = viewModel::canScanLiveCameraFrame,
                                    onSampleLiveCameraSubframeDelta = viewModel::sampleLiveCameraSubframeDelta,
                                    onSampleLiveCameraSubframeTransform = viewModel::sampleLiveCameraSubframeTransform,
                                    onSaveImage = { viewModel.saveProcessedImage(context as? Activity) },
                                    onCaptureCameraPhoto = viewModel::captureAndBlurCameraPhoto,
                                    onCreateShareImageUri = viewModel::createShareImageUri,
                                    onVideoSelected = viewModel::selectVideo,
                                    onScanLiveVideoFrame = viewModel::scanLiveVideoFrame,
                                    onScanLiveVideoFrameSynced = viewModel::scanLiveVideoFrameSynced,
                                    onReportLiveVideoFrameTimestamp = viewModel::reportLiveVideoFrameTimestamp,
                                    onResetLiveVideoTracking = viewModel::resetLiveVideoTracking,
                                    onSampleLiveVideoSubframeDelta = viewModel::sampleLiveVideoSubframeDelta,
                                    onSampleLiveVideoSubframeTransform = viewModel::sampleLiveVideoSubframeTransform,
                                    onReportLiveCameraAudioHint = viewModel::reportLiveCameraAudioHint,
                                    onReportLiveVideoAudioHint = viewModel::reportLiveVideoAudioHint,
                                    onStartVideoBlur = {
                                        if (shieldTab == ShieldTab.MEDIA && studioMode == StudioMode.VIDEO) {
                                            viewModel.startVideoBlurring(
                                                autoSaveToGallery = true,
                                                activity = context as? Activity
                                            )
                                        }
                                    },
                                    onCancelVideoBlur = viewModel::cancelVideoProcessing,
                                    onSaveVideo = {
                                        if (shieldTab == ShieldTab.MEDIA && studioMode == StudioMode.VIDEO) {
                                            viewModel.saveProcessedVideo(context as? Activity)
                                        }
                                    },
                                    onGetShareVideoUri = viewModel::getShareVideoUri,
                                    onBlurStyleChange = viewModel::setBlurStyle,
                                    onBlurTargetChange = viewModel::setBlurTarget,
                                    onPersonFilterChange = viewModel::setPersonFilter,
                                    onBlurIntensityChange = viewModel::setBlurIntensity,
                                    onAutoScanBrowserChange = viewModel::setAutoScanBrowser,
                                    onScanBrowserSnapshot = viewModel::scanBrowserSnapshot,
                                    onClearBrowserOverlays = viewModel::clearBrowserOverlays,
                                    onStopShield = {
                                        viewModel.stopShieldAndShowAdIfReady(context as? Activity)
                                    },
                                    onGrayscaleBlurChange = viewModel::setGrayscaleBlur,
                                    onAiObservationLevelChange = viewModel::setAiObservationLevel,
                                    onConfidenceThresholdChange = viewModel::setConfidenceThreshold,
                                    onImmediateClearOnAbsenceChange = viewModel::setImmediateClearOnAbsence,
                                    onBlurImageHandsChange = viewModel::setBlurImageHands,
                                    onBlurImageLegsChange = viewModel::setBlurImageLegs,
                                    onAiAutoBlurStrengthChange = viewModel::setAiAutoBlurStrength,
                                    onShowTrackingIndicatorChange = viewModel::setShowTrackingIndicator,
                                    canScanLiveVideoFrame = viewModel::canScanLiveVideoFrame
                                )

                                PageIndex.APPS -> ProtectedAppsScreen(
                                    apps = protectedApps,
                                    shieldStatus = shieldStatus,
                                    isExpandedScreen = isExpandedContent,
                                    loadIcon = viewModel::getAppIcon,
                                    onToggleApp = viewModel::toggleProtectedApp,
                                    onLaunchApp = viewModel::launchProtectedApp,
                                    onUninstalledAppClick = { app ->
                                        viewModel.showInfoMessage(
                                            "تطبيق ${app.displayNameAr} غير مثبّت على هذا الجهاز؛ يمكنك استخدام متصفح غضّ البصر المحمي الآن."
                                        )
                                    },
                                    onRefreshApps = viewModel::refreshProtectedApps,
                                    onOpenScreenShieldSetup = {
                                        shieldTab = ShieldTab.OVERLAY
                                        navigateToPage(PageIndex.SHIELD)
                                    },
                                    onOpenInternalBrowser = {
                                        shieldTab = ShieldTab.BROWSER
                                        navigateToPage(PageIndex.SHIELD)
                                    },
                                    autoTriggerEnabled = settings.autoTriggerProtectedApps,
                                    onAutoTriggerChange = viewModel::setAutoTriggerProtectedApps,
                                    autoShieldSelectedCount = settings.autoShieldPackages.size,
                                    onOpenAutoShieldSelector = { showAutoShieldPicker = true }
                                )

                                PageIndex.SETTINGS -> SettingsPlatformsScreen(
                                    settings = settings,
                                    accountState = accountState,
                                    adConsentState = adConsentState,
                                    unityAdsState = unityAdsState,
                                    isExpandedScreen = isExpandedContent,
                                    onBlurStyleChange = viewModel::setBlurStyle,
                                    onBlurTargetChange = viewModel::setBlurTarget,
                                    onPersonFilterChange = viewModel::setPersonFilter,
                                    onBlurIntensityChange = viewModel::setBlurIntensity,
                                    onPowerProfileChange = viewModel::setPowerProfile,
                                    onThemePreferenceChange = viewModel::setThemePreference,
                                    onNonPersonalizedAdsChange = viewModel::setNonPersonalizedAdsOnly,
                                    onOpenAdPrivacyOptions = {
                                        (context as? Activity)?.let(viewModel::openAdPrivacyOptions)
                                    },
                                    onGrayscaleBlurChange = viewModel::setGrayscaleBlur,
                                    onAiObservationLevelChange = viewModel::setAiObservationLevel,
                                    onConfidenceThresholdChange = viewModel::setConfidenceThreshold,
                                    onImmediateClearOnAbsenceChange = viewModel::setImmediateClearOnAbsence,
                                    onAiAutoBlurStrengthChange = viewModel::setAiAutoBlurStrength,
                                    onShowTrackingIndicatorChange = viewModel::setShowTrackingIndicator,
                                    onSignOut = onSignOut
                                )
                            }
                        }
                    }
                }
            }
        }

        AnimatedVisibility(
            visible = showAutoShieldPicker,
            exit = fadeOut(animationSpec = tween(durationMillis = 180, easing = FastOutSlowInEasing))
        ) {
            AutoShieldAppsScreen(
                candidates = autoShieldCandidates,
                autoShieldEnabled = settings.autoTriggerProtectedApps,
                shieldStatus = shieldStatus,
                loadIcon = viewModel::getAppIcon,
                onToggleAutoShieldEnabled = viewModel::setAutoTriggerProtectedApps,
                onTogglePackage = viewModel::toggleAutoShieldPackage,
                onRefreshCandidates = viewModel::refreshAutoShieldCandidates,
                onOpenShieldSetup = {
                    showAutoShieldPicker = false
                    shieldTab = ShieldTab.OVERLAY
                    navigateToPage(PageIndex.SHIELD)
                },
                onBack = { showAutoShieldPicker = false }
            )
        }

        AnimatedVisibility(
            visible = showSplash,
            exit = fadeOut(animationSpec = tween(durationMillis = 300, easing = FastOutSlowInEasing))
        ) {
            GhaddSplashOverlay(
                onFinish = { showSplash = false }
            )
        }
    }
}

@Composable
fun GhaddSplashOverlay(
    onFinish: () -> Unit
) {
    var logoVisible by remember { mutableStateOf(false) }
    val logoAlpha = remember { Animatable(0.01f) }
    val logoScale = remember { Animatable(0.95f) }

    LaunchedEffect(Unit) {
        logoVisible = true
        launch {
            logoAlpha.animateTo(
                targetValue = 1f,
                animationSpec = tween(durationMillis = 550, easing = FastOutSlowInEasing)
            )
        }
        launch {
            logoScale.animateTo(
                targetValue = 1f,
                animationSpec = tween(durationMillis = 650, easing = FastOutSlowInEasing)
            )
        }
        delay(2000L)
        onFinish()
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .testTag("splash_screen"),
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = onFinish
                )
        )

        val ratio = 1086f / 1448f
        val targetWidthByW = (maxWidth * 0.60f).coerceIn(140.dp, 280.dp)
        val targetHeightByH = (maxHeight * 0.56f).coerceIn(180.dp, 380.dp)
        val finalWidth = minOf(targetWidthByW, targetHeightByH * ratio)

        if (logoVisible || logoAlpha.value > 0f) {
            Image(
                painter = painterResource(id = R.drawable.ghadd_official_logo),
                contentDescription = stringResource(R.string.app_name),
                contentScale = ContentScale.Fit,
                modifier = Modifier
                    .size(width = finalWidth, height = finalWidth / ratio)
                    .graphicsLayer {
                        alpha = logoAlpha.value
                        scaleX = logoScale.value
                        scaleY = logoScale.value
                    }
                    .testTag("splash_logo_image")
            )
        }
    }
}
