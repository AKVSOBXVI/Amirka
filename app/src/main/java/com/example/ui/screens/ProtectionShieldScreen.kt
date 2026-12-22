package com.example.ui.screens

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas as AndroidCanvas
import android.graphics.RectF
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.view.View
import android.view.ViewGroup
import com.example.ai.AudioGenderHint
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Language
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.ImageStudioState
import com.example.domain.model.PersonFilter
import com.example.domain.model.ScreenShieldStatus
import com.example.domain.model.VideoStudioState
import com.example.service.ForegroundAppWatchdog
import com.example.service.ScreenShieldService
import com.example.shared.SharedSubframeMotionDelta
import com.example.ui.components.CompactEmeraldCtaButton
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.GhaddShieldEyeEmblem
import com.example.ui.components.InfoBannerCard
import com.example.ui.theme.GhaddTheme
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive

enum class ShieldTab { MEDIA, BROWSER, OVERLAY }

@Composable
fun ProtectionShieldScreen(
    selectedTab: ShieldTab,
    onTabChange: (ShieldTab) -> Unit,
    studioMode: StudioMode,
    onStudioModeChange: (StudioMode) -> Unit,
    settings: AppSettings,
    imageState: ImageStudioState,
    videoState: VideoStudioState,
    liveVideoRegions: List<RectF>,
    liveVideoOverlayBitmap: Bitmap?,
    liveCameraOverlayBitmap: Bitmap? = null,
    liveCameraRegionsCount: Int = 0,
    shieldStatus: ScreenShieldStatus,
    browserOverlayBitmap: Bitmap?,
    browserIsScanning: Boolean,
    browserStatsText: String,
    isExpandedScreen: Boolean,
    onImageSelected: (Uri) -> Unit,
    onClearImagePreview: () -> Unit = {},
    onScanLiveCameraFrame: (Bitmap) -> Unit = { it.recycle() },
    onResetLiveCameraTracking: () -> Unit = {},
    canScanLiveCameraFrame: () -> Boolean = { true },
    onSaveImage: () -> Unit = {},
    onCaptureCameraPhoto: (Bitmap) -> Unit = { it.recycle() },
    onCreateShareImageUri: suspend () -> Uri? = { null },
    onVideoSelected: (Uri) -> Unit,
    onScanLiveVideoFrame: (Bitmap) -> Unit,
    onResetLiveVideoTracking: () -> Unit,
    onStartVideoBlur: () -> Unit = {},
    onCancelVideoBlur: () -> Unit = {},
    onSaveVideo: () -> Unit = {},
    onGetShareVideoUri: () -> Uri? = { null },
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onAutoScanBrowserChange: (Boolean) -> Unit,
    onScanBrowserSnapshot: (Bitmap, Int, Int) -> Unit,
    onClearBrowserOverlays: () -> Unit,
    onStopShield: () -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit = {},
    onAiObservationLevelChange: (AiObservationLevel) -> Unit = {},
    onConfidenceThresholdChange: (Float) -> Unit = {},
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit = {},
    onBlurImageHandsChange: (Boolean) -> Unit = {},
    onBlurImageLegsChange: (Boolean) -> Unit = {},
    onAiAutoBlurStrengthChange: (Boolean) -> Unit = {},
    onShowTrackingIndicatorChange: (Boolean) -> Unit = {},
    canScanLiveVideoFrame: () -> Boolean = { true },
    onSampleLiveCameraSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onSampleLiveVideoSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveCameraFrameTimestamp: (Long) -> Unit = {},
    onReportLiveVideoFrameTimestamp: (Long) -> Unit = {},
    onScanLiveCameraFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanLiveCameraFrame(bmp) },
    onScanLiveVideoFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanLiveVideoFrame(bmp) },
    onSampleLiveCameraSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleLiveCameraSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    },
    onSampleLiveVideoSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleLiveVideoSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    },
    onReportLiveCameraAudioHint: (AudioGenderHint) -> Unit = {},
    onReportLiveVideoAudioHint: (AudioGenderHint) -> Unit = {},
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 20.dp)
            .testTag("protection_screen")
    ) {
        Spacer(modifier = Modifier.height(10.dp))

        // Clean 3-pill mode switcher for the Protection Hub
        val tokens = GhaddTheme.tokens
        Surface(
            shape = RoundedCornerShape(18.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            border = BorderStroke(1.dp, tokens.borderMuted.copy(alpha = 0.65f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(5.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                ProtectionPillTab(
                    label = "الوسائط",
                    icon = Icons.Rounded.AutoFixHigh,
                    selected = selectedTab == ShieldTab.MEDIA,
                    onClick = { onTabChange(ShieldTab.MEDIA) },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("shield_media_tab")
                )
                ProtectionPillTab(
                    label = "المتصفح",
                    icon = Icons.Rounded.Language,
                    selected = selectedTab == ShieldTab.BROWSER,
                    onClick = { onTabChange(ShieldTab.BROWSER) },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("shield_browser_tab")
                )
                ProtectionPillTab(
                    label = "الوسيط",
                    icon = Icons.Rounded.Layers,
                    selected = selectedTab == ShieldTab.OVERLAY,
                    onClick = { onTabChange(ShieldTab.OVERLAY) },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("shield_overlay_tab")
                )
            }
        }

        Spacer(modifier = Modifier.height(14.dp))

        Box(modifier = Modifier.weight(1f)) {
            AnimatedContent(
                targetState = selectedTab,
                transitionSpec = {
                    fadeIn(tween(180)) togetherWith fadeOut(tween(120))
                },
                label = "shield_subtab_transition"
            ) { tab ->
                when (tab) {
                    ShieldTab.MEDIA -> MediaStudioScreen(
                        selectedMode = studioMode,
                        onModeChange = onStudioModeChange,
                        settings = settings,
                        imageState = imageState,
                        videoState = videoState,
                        liveVideoRegions = liveVideoRegions,
                        liveVideoOverlayBitmap = liveVideoOverlayBitmap,
                        liveCameraOverlayBitmap = liveCameraOverlayBitmap,
                        liveCameraRegionsCount = liveCameraRegionsCount,
                        isExpandedScreen = isExpandedScreen,
                        onImageSelected = onImageSelected,
                        onClearImagePreview = onClearImagePreview,
                        onSaveImage = onSaveImage,
                        onCaptureCameraPhoto = onCaptureCameraPhoto,
                        onScanLiveCameraFrame = onScanLiveCameraFrame,
                        onResetLiveCameraTracking = onResetLiveCameraTracking,
                        canScanLiveCameraFrame = canScanLiveCameraFrame,
                        onVideoSelected = onVideoSelected,
                        onScanLiveVideoFrame = onScanLiveVideoFrame,
                        onResetLiveVideoTracking = onResetLiveVideoTracking,
                        onStartVideoBlur = onStartVideoBlur,
                        onCancelVideoBlur = onCancelVideoBlur,
                        onSaveVideo = onSaveVideo,
                        onBlurStyleChange = onBlurStyleChange,
                        onBlurTargetChange = onBlurTargetChange,
                        onPersonFilterChange = onPersonFilterChange,
                        onBlurIntensityChange = onBlurIntensityChange,
                        onGrayscaleBlurChange = onGrayscaleBlurChange,
                        onAiObservationLevelChange = onAiObservationLevelChange,
                        onConfidenceThresholdChange = onConfidenceThresholdChange,
                        onImmediateClearOnAbsenceChange = onImmediateClearOnAbsenceChange,
                        onBlurImageHandsChange = onBlurImageHandsChange,
                        onBlurImageLegsChange = onBlurImageLegsChange,
                        onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                        onShowTrackingIndicatorChange = onShowTrackingIndicatorChange,
                        canScanLiveVideoFrame = canScanLiveVideoFrame,
                        onSampleLiveCameraSubframeDelta = onSampleLiveCameraSubframeDelta,
                        onSampleLiveVideoSubframeDelta = onSampleLiveVideoSubframeDelta,
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp,
                        onReportLiveVideoFrameTimestamp = onReportLiveVideoFrameTimestamp,
                        onScanLiveCameraFrameSynced = onScanLiveCameraFrameSynced,
                        onScanLiveVideoFrameSynced = onScanLiveVideoFrameSynced,
                        onSampleLiveCameraSubframeTransform = onSampleLiveCameraSubframeTransform,
                        onSampleLiveVideoSubframeTransform = onSampleLiveVideoSubframeTransform,
                        onReportLiveCameraAudioHint = onReportLiveCameraAudioHint,
                        onReportLiveVideoAudioHint = onReportLiveVideoAudioHint
                    )

                    ShieldTab.BROWSER -> ProtectedBrowserPane(
                        autoScanEnabled = settings.autoScanBrowser,
                        browserOverlayBitmap = browserOverlayBitmap,
                        browserIsScanning = browserIsScanning,
                        browserStatsText = browserStatsText,
                        scanIntervalMs = settings.powerProfile.shieldIntervalMs,
                        onAutoScanChange = onAutoScanBrowserChange,
                        onScanSnapshot = onScanBrowserSnapshot,
                        onClearOverlays = onClearBrowserOverlays
                    )

                    ShieldTab.OVERLAY -> AndroidOverlayShieldPane(
                        shieldStatus = shieldStatus,
                        isExpandedScreen = isExpandedScreen,
                        onStopShield = onStopShield
                    )
                }
            }
        }
    }
}

@Composable
private fun ProtectionPillTab(
    label: String,
    icon: ImageVector,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(14.dp),
        color = if (selected) MaterialTheme.colorScheme.primaryContainer else Color.Transparent,
        contentColor = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = modifier.minimumInteractiveComponentSize()
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(imageVector = icon, contentDescription = null, modifier = Modifier.size(17.dp))
            Spacer(modifier = Modifier.width(5.dp))
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@SuppressLint("SetJavaScriptEnabled")
@Composable
private fun ProtectedBrowserPane(
    autoScanEnabled: Boolean,
    browserOverlayBitmap: Bitmap?,
    browserIsScanning: Boolean,
    browserStatsText: String,
    scanIntervalMs: Long,
    onAutoScanChange: (Boolean) -> Unit,
    onScanSnapshot: (Bitmap, Int, Int) -> Unit,
    onClearOverlays: () -> Unit
) {
    val focusManager = LocalFocusManager.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var urlInput by remember { mutableStateOf("https://ar.wikipedia.org") }
    var lastLoadedUrl by remember { mutableStateOf("https://ar.wikipedia.org") }
    var webViewRef by remember { mutableStateOf<WebView?>(null) }
    var webViewEpoch by remember { mutableIntStateOf(0) }
    var rendererCrashed by remember { mutableStateOf(false) }
    var autoRecoveryAttempts by remember { mutableIntStateOf(0) }

    var lastScrollScanTimeMs by remember { mutableStateOf(0L) }

    fun captureAndScanWebView(force: Boolean = false) {
        if (rendererCrashed || (!force && browserIsScanning)) return
        val wv = webViewRef ?: return
        if (!wv.isAttachedToWindow ||
            wv.windowToken == null ||
            wv.visibility != View.VISIBLE ||
            wv.width <= 0 ||
            wv.height <= 0
        ) {
            return
        }
        val scale = 0.30f
        val bmpW = (wv.width * scale).toInt().coerceAtLeast(160)
        val bmpH = (wv.height * scale).toInt().coerceAtLeast(240)
        val bmp = runCatching {
            Bitmap.createBitmap(bmpW, bmpH, Bitmap.Config.ARGB_8888)
        }.getOrNull() ?: return

        val drawn = runCatching {
            val canvas = AndroidCanvas(bmp)
            canvas.scale(bmpW.toFloat() / wv.width.toFloat(), bmpH.toFloat() / wv.height.toFloat())
            wv.draw(canvas)
        }.isSuccess
        if (!drawn) {
            if (!bmp.isRecycled) bmp.recycle()
            return
        }
        onScanSnapshot(bmp, wv.width, wv.height)
    }

    DisposableEffect(lifecycleOwner, webViewRef) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_PAUSE -> runCatching { webViewRef?.onPause() }
                Lifecycle.Event.ON_RESUME -> runCatching { webViewRef?.onResume() }
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(autoScanEnabled, scanIntervalMs, webViewRef, rendererCrashed) {
        while (isActive && autoScanEnabled && !rendererCrashed && webViewRef != null) {
            delay(16L)
            captureAndScanWebView()
        }
    }

    fun navigateToInput() {
        focusManager.clearFocus()
        val trimmed = urlInput.trim()
        if (trimmed.isEmpty()) return
        val targetUrl = when {
            trimmed.startsWith("https://") -> trimmed
            trimmed.startsWith("http://") -> "https://" + trimmed.removePrefix("http://")
            trimmed.contains(".") && !trimmed.contains(" ") -> "https://$trimmed"
            else -> "https://duckduckgo.com/?q=${Uri.encode(trimmed)}"
        }
        urlInput = targetUrl
        lastLoadedUrl = targetUrl
        onClearOverlays()
        if (rendererCrashed) {
            rendererCrashed = false
            autoRecoveryAttempts = 0
            webViewEpoch += 1
        } else {
            webViewRef?.loadUrl(targetUrl)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(bottom = 12.dp)
            .testTag("protected_browser_pane"),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            IconButton(
                onClick = { webViewRef?.goBack() },
                modifier = Modifier.minimumInteractiveComponentSize()
            ) {
                Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "رجوع")
            }
            OutlinedTextField(
                value = urlInput,
                onValueChange = { urlInput = it },
                singleLine = true,
                placeholder = { Text("أدخل رابط موقع HTTPS أو ابحث") },
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Go),
                keyboardActions = KeyboardActions(onGo = { navigateToInput() }),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .weight(1f)
                    .testTag("browser_url_input")
            )
            IconButton(
                onClick = { navigateToInput() },
                modifier = Modifier
                    .minimumInteractiveComponentSize()
                    .testTag("browser_go_button")
            ) {
                Icon(Icons.Rounded.Search, contentDescription = "انتقال")
            }
            IconButton(
                onClick = {
                    if (rendererCrashed) {
                        rendererCrashed = false
                        autoRecoveryAttempts = 0
                        webViewEpoch += 1
                    } else {
                        webViewRef?.reload()
                    }
                },
                modifier = Modifier.minimumInteractiveComponentSize()
            ) {
                Icon(Icons.Rounded.Refresh, contentDescription = "تحديث")
            }
        }

        Surface(
            shape = RoundedCornerShape(18.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = if (autoScanEnabled) "المسح والتمويه التلقائي مفعّل" else "المسح اليدوي",
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = if (browserIsScanning) "جارٍ فحص الصفحة محلياً..." else browserStatsText,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilledTonalButton(
                        onClick = { captureAndScanWebView(force = true) },
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("browser_scan_now_button")
                    ) {
                        Text("مسح الآن", style = MaterialTheme.typography.labelMedium)
                    }
                    Switch(
                        checked = autoScanEnabled,
                        onCheckedChange = onAutoScanChange,
                        modifier = Modifier.testTag("browser_auto_scan_switch")
                    )
                }
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .clip(RoundedCornerShape(20.dp))
        ) {
            if (rendererCrashed) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    modifier = Modifier.fillMaxSize()
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(24.dp),
                        verticalArrangement = Arrangement.Center,
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.WarningAmber,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.tertiary,
                            modifier = Modifier.size(36.dp)
                        )
                        Spacer(modifier = Modifier.height(10.dp))
                        Text(
                            text = "توقّف محرك المتصفح مؤقتاً",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            text = "أنهى النظام عملية العرض لتحرير الذاكرة. يمكنك إعادة تشغيل المتصفح المحمي فوراً.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center
                        )
                        Spacer(modifier = Modifier.height(14.dp))
                        Button(
                            onClick = {
                                rendererCrashed = false
                                autoRecoveryAttempts = 0
                                webViewEpoch += 1
                            },
                            modifier = Modifier.minimumInteractiveComponentSize()
                        ) {
                            Text("إعادة تشغيل المتصفح")
                        }
                    }
                }
            } else {
                key(webViewEpoch) {
                    AndroidView(
                        factory = { ctx ->
                            WebView(ctx).apply {
                                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                                    setRendererPriorityPolicy(WebView.RENDERER_PRIORITY_IMPORTANT, false)
                                }
                                settings.javaScriptEnabled = true
                                settings.domStorageEnabled = true
                                settings.allowFileAccess = false
                                settings.allowContentAccess = false
                                webViewClient = object : WebViewClient() {
                                    override fun shouldOverrideUrlLoading(
                                        view: WebView?,
                                        request: WebResourceRequest?
                                    ): Boolean {
                                        val scheme = request?.url?.scheme ?: return false
                                        return scheme != "https"
                                    }

                                    override fun onPageStarted(
                                        view: WebView?,
                                        url: String?,
                                        favicon: Bitmap?
                                    ) {
                                        super.onPageStarted(view, url, favicon)
                                        onClearOverlays()
                                    }

                                    override fun onPageFinished(view: WebView?, url: String?) {
                                        super.onPageFinished(view, url)
                                        url?.let {
                                            urlInput = it
                                            lastLoadedUrl = it
                                        }
                                        autoRecoveryAttempts = 0
                                        if (autoScanEnabled && !rendererCrashed && view != null && view === webViewRef && view.isAttachedToWindow) {
                                            view.postDelayed({
                                                if (!rendererCrashed && view === webViewRef && view.isAttachedToWindow) {
                                                    captureAndScanWebView()
                                                }
                                            }, 60L)
                                        }
                                    }

                                    override fun onRenderProcessGone(
                                        view: WebView?,
                                        detail: RenderProcessGoneDetail?
                                    ): Boolean {
                                        if (view === webViewRef) {
                                            webViewRef = null
                                        }
                                        runCatching {
                                            view?.stopLoading()
                                            view?.onPause()
                                            view?.loadUrl("about:blank")
                                            view?.clearHistory()
                                            view?.removeAllViews()
                                            (view?.parent as? ViewGroup)?.removeView(view)
                                            view?.destroy()
                                        }
                                        if (autoRecoveryAttempts < 2) {
                                            autoRecoveryAttempts += 1
                                            rendererCrashed = false
                                            webViewEpoch += 1
                                        } else {
                                            rendererCrashed = true
                                        }
                                        return true
                                    }
                                }
                                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                                    setOnScrollChangeListener { _, _, _, _, _ ->
                                        if (autoScanEnabled && !rendererCrashed && !browserIsScanning) {
                                            val now = System.nanoTime() / 1_000_000L
                                            if (now - lastScrollScanTimeMs >= 90L) {
                                                lastScrollScanTimeMs = now
                                                captureAndScanWebView()
                                            }
                                        }
                                    }
                                }
                                loadUrl(lastLoadedUrl)
                                webViewRef = this
                            }
                        },
                        onRelease = { wv ->
                            if (webViewRef === wv) {
                                webViewRef = null
                            }
                            runCatching {
                                wv.stopLoading()
                                wv.onPause()
                                wv.loadUrl("about:blank")
                                wv.clearHistory()
                                wv.removeAllViews()
                                (wv.parent as? ViewGroup)?.removeView(wv)
                                wv.destroy()
                            }
                        },
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }

            if (browserOverlayBitmap != null && !browserOverlayBitmap.isRecycled) {
                Image(
                    bitmap = browserOverlayBitmap.asImageBitmap(),
                    contentDescription = "طبقة التمويه الانتقائي على الصفحة",
                    contentScale = ContentScale.FillBounds,
                    modifier = Modifier.fillMaxSize()
                )
            }
        }
    }
}

@Composable
private fun AndroidOverlayShieldPane(
    shieldStatus: ScreenShieldStatus,
    isExpandedScreen: Boolean,
    onStopShield: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasOverlayPermission by remember { mutableStateOf(Settings.canDrawOverlays(context)) }
    var hasUsageAccess by remember { mutableStateOf(ForegroundAppWatchdog.hasUsageStatsPermission(context)) }
    var hasNotificationPermission by remember {
        mutableStateOf(
            Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
                ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.POST_NOTIFICATIONS
                ) == PackageManager.PERMISSION_GRANTED
        )
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasOverlayPermission = Settings.canDrawOverlays(context)
                hasUsageAccess = ForegroundAppWatchdog.hasUsageStatsPermission(context)
                hasNotificationPermission =
                    Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
                        ContextCompat.checkSelfPermission(
                            context,
                            Manifest.permission.POST_NOTIFICATIONS
                        ) == PackageManager.PERMISSION_GRANTED
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val notificationLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasNotificationPermission = granted
    }

    val mediaProjectionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            ScreenShieldService.start(context, result.resultCode, result.data!!)
        }
    }

    val openOverlaySettings: () -> Unit = {
        runCatching {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:${context.packageName}")
            )
            context.startActivity(intent)
        }
    }

    val controlsColumn: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
            ShieldStatusCard(
                shieldStatus = shieldStatus,
                canStart = hasOverlayPermission,
                onStartShield = {
                    if (!hasOverlayPermission) {
                        openOverlaySettings()
                    } else {
                        runCatching {
                            val manager = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                            mediaProjectionLauncher.launch(manager.createScreenCaptureIntent())
                        }
                    }
                },
                onTogglePause = { ScreenShieldService.togglePause(context, fromGhaddApp = true) },
                onStopShield = onStopShield
            )

            EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text(
                        text = "الأذونات المطلوبة لدرع الشاشة",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )

                    PermissionStepRow(
                        title = "1. إذن الظهور فوق التطبيقات الأخرى",
                        subtitle = "لعرض طبقة التمويه دون اعتراض نقراتك أو منع استخدام التطبيقات.",
                        granted = hasOverlayPermission,
                        actionText = "فتح الإعدادات",
                        onAction = openOverlaySettings
                    )

                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        PermissionStepRow(
                            title = "2. إذن الإشعارات الدائمة",
                            subtitle = "لعرض حالة الدرع وقفل الإيقاف في شريط الإشعارات أثناء عمله.",
                            granted = hasNotificationPermission,
                            actionText = "منح الإذن",
                            onAction = {
                                runCatching {
                                    notificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                                }
                            }
                        )
                    }

                    PermissionStepRow(
                        title = "3. صلاحية مراقبة التطبيقات (Usage Access)",
                        subtitle = "لتفعيل التمويه تلقائياً وقفل الإيقاف عند فتح التطبيقات المختارة (Auto-Shield).",
                        granted = hasUsageAccess,
                        actionText = "فتح الإعدادات",
                        onAction = {
                            ForegroundAppWatchdog.openUsageAccessSettings(context)
                        }
                    )
                }
            }
        }
    }

    val transparencyColumn: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            InfoBannerCard(
                title = "قيود النظام الواقعية (شفافية كاملة)",
                body = "• يحمي أندرويد التطبيقات البنكية ومشغلات الفيديو المحمية (DRM / FLAG_SECURE)، ولا يمكن التقاطها أو تمويهها.\n• يطلب أندرويد موافقتك في نافذة التقاط الشاشة عند بدء كل جلسة.\n• «درع الشاشة» فوق سائر التطبيقات غير متاح في iOS / iPadOS بقيد من النظام، وتتوفر هناك البدائل المدعومة: معالجة الوسائط المختارة محلياً، وإضافة المشاركة، والمتصفح المدمج.",
                icon = Icons.Rounded.WarningAmber,
                isWarning = true
            )
            InfoBannerCard(
                title = "طبقة آمنة لا تعترض اللمس",
                body = "تستخدم طبقة الدرع راية FLAG_NOT_TOUCHABLE لتمرير جميع نقراتك وتمريرك مباشرة للتطبيقات دون أي تعطيل.",
                icon = Icons.Rounded.Security
            )
        }
    }

    LazyColumn(
        modifier = Modifier
            .fillMaxSize()
            .testTag("overlay_shield_pane"),
        contentPadding = PaddingValues(bottom = 24.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        if (isExpandedScreen) {
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(16.dp),
                    verticalAlignment = Alignment.Top
                ) {
                    Box(modifier = Modifier.weight(1f)) { controlsColumn() }
                    Box(modifier = Modifier.weight(1f)) { transparencyColumn() }
                }
            }
        } else {
            item { controlsColumn() }
            item { transparencyColumn() }
        }
    }
}

@Composable
private fun ShieldStatusCard(
    shieldStatus: ScreenShieldStatus,
    canStart: Boolean,
    onStartShield: () -> Unit,
    onTogglePause: () -> Unit,
    onStopShield: () -> Unit
) {
    val isActive = shieldStatus is ScreenShieldStatus.Active

    EmeraldCardSurface(
        modifier = Modifier.fillMaxWidth(),
        highlighted = isActive
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                GhaddShieldEyeEmblem(
                    modifier = Modifier.size(54.dp),
                    isActive = isActive
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = when (shieldStatus) {
                            ScreenShieldStatus.Inactive -> "خيار الوسيط (درع الشاشة) غير نشط"
                            is ScreenShieldStatus.Active -> if (shieldStatus.isPaused) {
                                "خيار الوسيط متوقف مؤقتاً"
                            } else {
                                "خيار الوسيط يعمل الآن"
                            }
                            is ScreenShieldStatus.Error -> "تعذر تشغيل خيار الوسيط"
                        },
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = when (shieldStatus) {
                            ScreenShieldStatus.Inactive -> "يعمل مجاناً وبلا حدود فوق التطبيقات الأخرى دون أي إعلانات أثناء التمويه."
                            is ScreenShieldStatus.Active -> {
                                val lockTag = if (shieldStatus.isAutoLocked) " • مقفل تلقائياً" else ""
                                "مناطق محمية: ${shieldStatus.detectedRegions} • زمن الفحص: ${shieldStatus.lastScanMs} مللي ثانية$lockTag"
                            }
                            is ScreenShieldStatus.Error -> shieldStatus.messageAr
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            if (shieldStatus is ScreenShieldStatus.Active) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.Start),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    FilledTonalButton(
                        onClick = onTogglePause,
                        shape = RoundedCornerShape(50),
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("shield_pause_button")
                    ) {
                        Icon(
                            imageVector = if (shieldStatus.isPaused) Icons.Rounded.PlayArrow else Icons.Rounded.Pause,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(if (shieldStatus.isPaused) "استئناف" else "إيقاف مؤقت")
                    }
                    CompactEmeraldCtaButton(
                        text = "إيقاف غضّ البصر",
                        icon = Icons.Rounded.Stop,
                        isDanger = true,
                        onClick = onStopShield,
                        modifier = Modifier.testTag("shield_stop_button")
                    )
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.Start),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CompactEmeraldCtaButton(
                        text = if (canStart) "تشغيل غضّ البصر" else "منح إذن الظهور",
                        icon = Icons.Rounded.PlayArrow,
                        onClick = onStartShield,
                        modifier = Modifier.testTag("shield_start_button")
                    )
                }
            }
        }
    }
}

@Composable
private fun PermissionStepRow(
    title: String,
    subtitle: String,
    granted: Boolean,
    actionText: String,
    onAction: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = MaterialTheme.colorScheme.surfaceContainer,
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Icon(
                imageVector = if (granted) Icons.Rounded.CheckCircle else Icons.Rounded.Info,
                contentDescription = null,
                tint = if (granted) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.tertiary
            )
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            if (!granted) {
                OutlinedButton(
                    onClick = onAction,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.minimumInteractiveComponentSize()
                ) {
                    Text(actionText)
                }
            }
        }
    }
}
