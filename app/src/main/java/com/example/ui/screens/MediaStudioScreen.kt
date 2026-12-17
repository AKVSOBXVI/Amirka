package com.example.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import android.net.Uri
import android.util.Size
import android.view.TextureView
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Save
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import com.example.R
import com.example.ai.PersonMotionTracker
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.ImageStudioState
import com.example.domain.model.PersonFilter
import com.example.domain.model.VideoStudioState
import com.example.ui.components.BlurControlsCard
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.InfoBannerCard
import com.example.ui.components.PrivacyBadgePill
import com.example.ui.theme.GhaddTheme
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import java.util.concurrent.Executors
import kotlin.math.roundToInt

enum class StudioMode { PHOTO, VIDEO }

@Composable
fun MediaStudioScreen(
    selectedMode: StudioMode,
    onModeChange: (StudioMode) -> Unit,
    settings: AppSettings,
    imageState: ImageStudioState,
    videoState: VideoStudioState,
    liveVideoRegions: List<RectF>,
    liveVideoOverlayBitmap: Bitmap?,
    liveCameraOverlayBitmap: Bitmap? = null,
    liveCameraRegionsCount: Int = 0,
    isExpandedScreen: Boolean,
    onImageSelected: (Uri) -> Unit,
    onClearImagePreview: () -> Unit = {},
    onSaveImage: () -> Unit = {},
    onCaptureCameraPhoto: (Bitmap) -> Unit = { it.recycle() },
    onScanLiveCameraFrame: (Bitmap) -> Unit = { it.recycle() },
    onResetLiveCameraTracking: () -> Unit = {},
    canScanLiveCameraFrame: () -> Boolean = { true },
    onVideoSelected: (Uri) -> Unit,
    onScanLiveVideoFrame: (Bitmap) -> Unit,
    onResetLiveVideoTracking: () -> Unit,
    onStartVideoBlur: () -> Unit = {},
    onCancelVideoBlur: () -> Unit = {},
    onSaveVideo: () -> Unit = {},
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit = {},
    onAiObservationLevelChange: (AiObservationLevel) -> Unit = {},
    onConfidenceThresholdChange: (Float) -> Unit = {},
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit = {},
    onBlurImageHandsChange: (Boolean) -> Unit = {},
    onBlurImageLegsChange: (Boolean) -> Unit = {},
    onAiAutoBlurStrengthChange: (Boolean) -> Unit = {},
    canScanLiveVideoFrame: () -> Boolean = { true },
    onSampleLiveCameraSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onSampleLiveVideoSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveCameraFrameTimestamp: (Long) -> Unit = {},
    onReportLiveVideoFrameTimestamp: (Long) -> Unit = {},
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current

    var isLiveCameraActive by remember { mutableStateOf(false) }
    var cameraPermissionDenied by remember { mutableStateOf(false) }
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val imagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            isLiveCameraActive = false
            cameraPermissionDenied = false
            onResetLiveCameraTracking()
            onImageSelected(uri)
        }
    }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (granted) {
            cameraPermissionDenied = false
            isLiveCameraActive = true
        } else {
            cameraPermissionDenied = true
            isLiveCameraActive = false
        }
    }

    val videoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            onResetLiveVideoTracking()
            onVideoSelected(uri)
        }
    }

    var pendingCaptureVideoUri by remember { mutableStateOf<Uri?>(null) }
    val videoCaptureLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CaptureVideo()
    ) { success ->
        val capturedUri = pendingCaptureVideoUri
        pendingCaptureVideoUri = null
        if (success && capturedUri != null) {
            onResetLiveVideoTracking()
            onVideoSelected(capturedUri)
        }
    }

    fun launchVideoCaptureFlow() {
        runCatching {
            val uri = com.example.ai.MediaStorageHelper.createVideoCaptureUri(context)
            pendingCaptureVideoUri = uri
            videoCaptureLauncher.launch(uri)
        }.onFailure {
            pendingCaptureVideoUri = null
        }
    }

    val videoCameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (granted) {
            cameraPermissionDenied = false
            launchVideoCaptureFlow()
        } else {
            cameraPermissionDenied = true
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .testTag("media_studio_screen")
    ) {
        // Sub-mode Pill Selector (Photos vs Video)
        val tokens = GhaddTheme.tokens
        Surface(
            shape = RoundedCornerShape(16.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            border = BorderStroke(1.dp, tokens.borderMuted.copy(alpha = 0.65f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                SubModePill(
                    label = stringResource(R.string.tab_photo),
                    icon = Icons.Rounded.Image,
                    selected = selectedMode == StudioMode.PHOTO,
                    onClick = { onModeChange(StudioMode.PHOTO) },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("photo_mode_tab")
                )
                SubModePill(
                    label = stringResource(R.string.tab_video),
                    icon = Icons.Rounded.Movie,
                    selected = selectedMode == StudioMode.VIDEO,
                    onClick = {
                        isLiveCameraActive = false
                        onResetLiveCameraTracking()
                        onModeChange(StudioMode.VIDEO)
                    },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("video_mode_tab")
                )
            }
        }

        Spacer(modifier = Modifier.height(14.dp))

        Box(modifier = Modifier.weight(1f)) {
            AnimatedContent(
                targetState = selectedMode,
                transitionSpec = {
                    fadeIn(tween(180)) togetherWith fadeOut(tween(120))
                },
                label = "media_mode_transition"
            ) { mode ->
                when (mode) {
                    StudioMode.PHOTO -> PhotoStudioContent(
                        imageState = imageState,
                        settings = settings,
                        isExpandedScreen = isExpandedScreen,
                        isLiveCameraActive = isLiveCameraActive,
                        hasCameraPermission = hasCameraPermission,
                        cameraPermissionDenied = cameraPermissionDenied,
                        liveCameraOverlayBitmap = liveCameraOverlayBitmap,
                        liveCameraRegionsCount = liveCameraRegionsCount,
                        onPickPhoto = {
                            runCatching {
                                imagePicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            }
                        },
                        onToggleLiveCamera = {
                            if (isLiveCameraActive) {
                                isLiveCameraActive = false
                                onResetLiveCameraTracking()
                            } else {
                                val grantedNow = ContextCompat.checkSelfPermission(
                                    context,
                                    Manifest.permission.CAMERA
                                ) == PackageManager.PERMISSION_GRANTED
                                hasCameraPermission = grantedNow
                                if (grantedNow) {
                                    cameraPermissionDenied = false
                                    isLiveCameraActive = true
                                } else {
                                    runCatching {
                                        cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                                    }
                                }
                            }
                        },
                        onRequestCameraPermission = {
                            runCatching {
                                cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                            }
                        },
                        onDismissCameraPermissionWarning = {
                            cameraPermissionDenied = false
                        },
                        onScanLiveCameraFrame = onScanLiveCameraFrame,
                        onResetLiveCameraTracking = onResetLiveCameraTracking,
                        canScanLiveCameraFrame = canScanLiveCameraFrame,
                        onClearImagePreview = onClearImagePreview,
                        onSaveImage = onSaveImage,
                        onCaptureCameraPhoto = { capturedBmp ->
                            isLiveCameraActive = false
                            onResetLiveCameraTracking()
                            onCaptureCameraPhoto(capturedBmp)
                        },
                        onReopenLiveCamera = {
                            onClearImagePreview()
                            val grantedNow = ContextCompat.checkSelfPermission(
                                context,
                                Manifest.permission.CAMERA
                            ) == PackageManager.PERMISSION_GRANTED
                            hasCameraPermission = grantedNow
                            if (grantedNow) {
                                cameraPermissionDenied = false
                                isLiveCameraActive = true
                            } else {
                                runCatching {
                                    cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                                }
                            }
                        },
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
                        onSampleLiveCameraSubframeDelta = onSampleLiveCameraSubframeDelta,
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp
                    )

                    StudioMode.VIDEO -> VideoStudioContent(
                        isVideoModeActive = selectedMode == StudioMode.VIDEO,
                        videoState = videoState,
                        settings = settings,
                        liveVideoRegions = liveVideoRegions,
                        liveVideoOverlayBitmap = liveVideoOverlayBitmap,
                        isExpandedScreen = isExpandedScreen,
                        onPickVideo = {
                            onResetLiveVideoTracking()
                            runCatching {
                                videoPicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly)
                                )
                            }
                        },
                        onRecordVideo = {
                            val grantedNow = ContextCompat.checkSelfPermission(
                                context,
                                Manifest.permission.CAMERA
                            ) == PackageManager.PERMISSION_GRANTED
                            hasCameraPermission = grantedNow
                            if (grantedNow) {
                                launchVideoCaptureFlow()
                            } else {
                                runCatching {
                                    videoCameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                                }
                            }
                        },
                        onScanLiveVideoFrame = onScanLiveVideoFrame,
                        onResetLiveVideoTracking = onResetLiveVideoTracking,
                        onStartVideoBlur = {
                            if (selectedMode == StudioMode.VIDEO) {
                                onStartVideoBlur()
                            }
                        },
                        onCancelVideoBlur = onCancelVideoBlur,
                        onSaveVideo = {
                            if (selectedMode == StudioMode.VIDEO) {
                                onSaveVideo()
                            }
                        },
                        onBlurStyleChange = onBlurStyleChange,
                        onBlurTargetChange = onBlurTargetChange,
                        onPersonFilterChange = onPersonFilterChange,
                        onBlurIntensityChange = onBlurIntensityChange,
                        onGrayscaleBlurChange = onGrayscaleBlurChange,
                        onAiObservationLevelChange = onAiObservationLevelChange,
                        onConfidenceThresholdChange = onConfidenceThresholdChange,
                        onImmediateClearOnAbsenceChange = onImmediateClearOnAbsenceChange,
                        onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                        canScanLiveVideoFrame = canScanLiveVideoFrame,
                        onSampleLiveVideoSubframeDelta = onSampleLiveVideoSubframeDelta,
                        onReportLiveVideoFrameTimestamp = onReportLiveVideoFrameTimestamp
                    )
                }
            }
        }
    }
}

@Composable
private fun SubModePill(
    label: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(12.dp),
        color = if (selected) MaterialTheme.colorScheme.surface else Color.Transparent,
        contentColor = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = modifier.minimumInteractiveComponentSize()
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(imageVector = icon, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(modifier = Modifier.width(6.dp))
            Text(
                text = label,
                style = MaterialTheme.typography.labelLarge,
                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
            )
        }
    }
}

@Composable
private fun PhotoStudioContent(
    imageState: ImageStudioState,
    settings: AppSettings,
    isExpandedScreen: Boolean,
    isLiveCameraActive: Boolean,
    hasCameraPermission: Boolean,
    cameraPermissionDenied: Boolean,
    liveCameraOverlayBitmap: Bitmap?,
    liveCameraRegionsCount: Int,
    onPickPhoto: () -> Unit,
    onToggleLiveCamera: () -> Unit,
    onRequestCameraPermission: () -> Unit,
    onDismissCameraPermissionWarning: () -> Unit,
    onScanLiveCameraFrame: (Bitmap) -> Unit,
    onResetLiveCameraTracking: () -> Unit,
    canScanLiveCameraFrame: () -> Boolean,
    onClearImagePreview: () -> Unit,
    onSaveImage: () -> Unit,
    onCaptureCameraPhoto: (Bitmap) -> Unit,
    onReopenLiveCamera: () -> Unit,
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit,
    onAiObservationLevelChange: (AiObservationLevel) -> Unit,
    onConfidenceThresholdChange: (Float) -> Unit,
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit,
    onBlurImageHandsChange: (Boolean) -> Unit,
    onBlurImageLegsChange: (Boolean) -> Unit,
    onAiAutoBlurStrengthChange: (Boolean) -> Unit,
    onSampleLiveCameraSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveCameraFrameTimestamp: (Long) -> Unit = {}
) {
    if (isExpandedScreen) {
        Row(
            modifier = Modifier.fillMaxSize(),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            LazyColumn(
                modifier = Modifier.weight(1.2f),
                contentPadding = PaddingValues(bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                item {
                    PhotoPreviewPane(
                        imageState = imageState,
                        isLiveCameraActive = isLiveCameraActive,
                        hasCameraPermission = hasCameraPermission,
                        cameraPermissionDenied = cameraPermissionDenied,
                        liveCameraOverlayBitmap = liveCameraOverlayBitmap,
                        liveCameraRegionsCount = liveCameraRegionsCount,
                        onPickPhoto = onPickPhoto,
                        onToggleLiveCamera = onToggleLiveCamera,
                        onRequestCameraPermission = onRequestCameraPermission,
                        onDismissCameraPermissionWarning = onDismissCameraPermissionWarning,
                        onScanLiveCameraFrame = onScanLiveCameraFrame,
                        onResetLiveCameraTracking = onResetLiveCameraTracking,
                        canScanLiveCameraFrame = canScanLiveCameraFrame,
                        onClearImagePreview = onClearImagePreview,
                        onSaveImage = onSaveImage,
                        onCaptureCameraPhoto = onCaptureCameraPhoto,
                        onReopenLiveCamera = onReopenLiveCamera,
                        onSampleLiveCameraSubframeDelta = onSampleLiveCameraSubframeDelta,
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp
                    )
                }
            }
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .testTag("photo_studio_list"),
                contentPadding = PaddingValues(bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                item {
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
                        showImageLimbOptions = true,
                        blurImageHands = settings.blurImageHands,
                        onBlurImageHandsChange = onBlurImageHandsChange,
                        blurImageLegs = settings.blurImageLegs,
                        onBlurImageLegsChange = onBlurImageLegsChange,
                        aiAutoBlurStrength = settings.aiAutoBlurStrength,
                        onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange
                    )
                }
                item {
                    InfoBannerCard(
                        title = "معالجة في الذاكرة فقط — بدون حفظ",
                        body = "تعمل معاينة الصور والكاميرا داخل الذاكرة المؤقتة (RAM) على جهازك فقط دون التقاط أو حفظ أي صور أو ملفات.",
                        icon = Icons.Rounded.AutoFixHigh
                    )
                }
            }
        }
    } else {
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .testTag("photo_studio_list"),
            contentPadding = PaddingValues(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            item {
                PhotoPreviewPane(
                    imageState = imageState,
                    isLiveCameraActive = isLiveCameraActive,
                    hasCameraPermission = hasCameraPermission,
                    cameraPermissionDenied = cameraPermissionDenied,
                    liveCameraOverlayBitmap = liveCameraOverlayBitmap,
                    liveCameraRegionsCount = liveCameraRegionsCount,
                    onPickPhoto = onPickPhoto,
                    onToggleLiveCamera = onToggleLiveCamera,
                    onRequestCameraPermission = onRequestCameraPermission,
                    onDismissCameraPermissionWarning = onDismissCameraPermissionWarning,
                    onScanLiveCameraFrame = onScanLiveCameraFrame,
                    onResetLiveCameraTracking = onResetLiveCameraTracking,
                        canScanLiveCameraFrame = canScanLiveCameraFrame,
                        onClearImagePreview = onClearImagePreview,
                        onSaveImage = onSaveImage,
                        onCaptureCameraPhoto = onCaptureCameraPhoto,
                        onReopenLiveCamera = onReopenLiveCamera,
                        onSampleLiveCameraSubframeDelta = onSampleLiveCameraSubframeDelta,
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp
                    )
                }
            item {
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
                    showImageLimbOptions = true,
                    blurImageHands = settings.blurImageHands,
                    onBlurImageHandsChange = onBlurImageHandsChange,
                    blurImageLegs = settings.blurImageLegs,
                    onBlurImageLegsChange = onBlurImageLegsChange,
                    aiAutoBlurStrength = settings.aiAutoBlurStrength,
                    onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange
                )
            }
        }
    }
}

@Composable
private fun PhotoPreviewPane(
    imageState: ImageStudioState,
    isLiveCameraActive: Boolean,
    hasCameraPermission: Boolean,
    cameraPermissionDenied: Boolean,
    liveCameraOverlayBitmap: Bitmap?,
    liveCameraRegionsCount: Int,
    onPickPhoto: () -> Unit,
    onToggleLiveCamera: () -> Unit,
    onRequestCameraPermission: () -> Unit,
    onDismissCameraPermissionWarning: () -> Unit,
    onScanLiveCameraFrame: (Bitmap) -> Unit,
    onResetLiveCameraTracking: () -> Unit,
    canScanLiveCameraFrame: () -> Boolean,
    onClearImagePreview: () -> Unit,
    onSaveImage: () -> Unit,
    onCaptureCameraPhoto: (Bitmap) -> Unit,
    onReopenLiveCamera: () -> Unit,
    onSampleLiveCameraSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveCameraFrameTimestamp: (Long) -> Unit = {}
) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Button(
                onClick = onPickPhoto,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .weight(1f)
                    .minimumInteractiveComponentSize()
                    .testTag("pick_photo_button")
            ) {
                Icon(Icons.Rounded.PhotoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(6.dp))
                Text(stringResource(R.string.pick_photo_btn))
            }
            FilledTonalButton(
                onClick = onToggleLiveCamera,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .weight(1f)
                    .minimumInteractiveComponentSize()
                    .testTag("take_photo_button")
            ) {
                Icon(
                    imageVector = if (isLiveCameraActive) Icons.Rounded.Close else Icons.Rounded.CameraAlt,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(if (isLiveCameraActive) "إغلاق الكاميرا" else stringResource(R.string.take_photo_btn))
            }
        }

        if (isLiveCameraActive && hasCameraPermission) {
            LiveCameraBlurPreviewBox(
                overlayBitmap = liveCameraOverlayBitmap,
                regionsCount = liveCameraRegionsCount,
                canScanFrame = canScanLiveCameraFrame,
                onScanFrame = onScanLiveCameraFrame,
                onResetTracking = onResetLiveCameraTracking,
                onCapturePhoto = onCaptureCameraPhoto,
                onClose = onToggleLiveCamera,
                onSampleSubframeDelta = onSampleLiveCameraSubframeDelta,
                onReportFrameTimestamp = onReportLiveCameraFrameTimestamp
            )
            return@Column
        }

        if (cameraPermissionDenied) {
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag("camera_permission_denied_card"),
                shape = RoundedCornerShape(20.dp),
                color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.tertiary.copy(alpha = 0.35f))
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "إذن الكاميرا مطلوب للمعاينة الفورية",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = "تُعالج إطارات الكاميرا مباشرة في الذاكرة لتمويه الملامح دون التقاط أو حفظ أي صور.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Button(
                            onClick = onRequestCameraPermission,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("grant_camera_permission_button")
                        ) {
                            Text("منح الإذن")
                        }
                        OutlinedButton(
                            onClick = onDismissCameraPermissionWarning,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.minimumInteractiveComponentSize()
                        ) {
                            Text("إغلاق")
                        }
                    }
                }
            }
        }

        when (imageState) {
            ImageStudioState.Empty -> {
                EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(26.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Surface(
                            shape = RoundedCornerShape(20.dp),
                            color = MaterialTheme.colorScheme.primaryContainer
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.PhotoLibrary,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier
                                    .padding(18.dp)
                                    .size(36.dp)
                            )
                        }
                        Text(
                            text = "معاينة وتمويه فوري في الذاكرة فقط",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            textAlign = TextAlign.Center
                        )
                        Text(
                            text = "اختر صورة أو اضغط «التقاط صور» للمعاينة بضبابية ناعمة تغطي كامل الوجه في الذاكرة دون التقاط أو حفظ أي ملفات.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center
                        )
                        PrivacyBadgePill(
                            text = "في الذاكرة فقط • بدون حفظ أو التقاط صور",
                            modifier = Modifier.testTag("in_memory_only_badge")
                        )
                    }
                }
            }

            ImageStudioState.Loading -> {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(24.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(36.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        CircularProgressIndicator()
                        Text(
                            text = "جارٍ اكتشاف الملامح وتطبيق الضبابية في الذاكرة...",
                            style = MaterialTheme.typography.bodyMedium
                        )
                    }
                }
            }

            is ImageStudioState.Error -> {
                InfoBannerCard(
                    title = "تعذر فتح الصورة",
                    body = imageState.messageAr,
                    icon = Icons.Rounded.Close,
                    isWarning = true
                )
            }

            is ImageStudioState.Ready -> {
                var showOriginalHold by remember { mutableStateOf(false) }
                var showOriginalToggle by remember { mutableStateOf(false) }
                val showingOriginal = showOriginalHold || showOriginalToggle

                val displayBitmap = if (showingOriginal) {
                    imageState.originalBitmap
                } else {
                    imageState.blurredBitmap
                }

                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(24.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(18.dp))
                                .background(Color.Black.copy(alpha = 0.08f))
                                .pointerInput(Unit) {
                                    detectTapGestures(
                                        onPress = {
                                            showOriginalHold = true
                                            tryAwaitRelease()
                                            showOriginalHold = false
                                        }
                                    )
                                }
                        ) {
                            Image(
                                bitmap = displayBitmap.asImageBitmap(),
                                contentDescription = if (showingOriginal) "الصورة الأصلية" else "الصورة المموّهة",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(320.dp)
                            )

                            Surface(
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(10.dp),
                                shape = RoundedCornerShape(50),
                                color = Color.Black.copy(alpha = 0.65f)
                            ) {
                                Text(
                                    text = if (showingOriginal) "الأصلية" else "ملامح محمية في الذاكرة",
                                    color = Color.White,
                                    style = MaterialTheme.typography.labelSmall,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                )
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            val detection = imageState.detection
                            val limbSummary = if (detection.limbRegions.isNotEmpty()) {
                                " • الأطراف: ${detection.limbRegions.size}"
                            } else {
                                ""
                            }
                            Text(
                                text = if (detection.hasDetectedPeople) {
                                    "الوجوه: ${detection.detectedFacesCount}$limbSummary • ${detection.processingTimeMs} مللي ثانية"
                                } else {
                                    "لم يتم رصد أشخاص في الصورة (${detection.processingTimeMs} مللي ثانية)"
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.weight(1f)
                            )
                            OutlinedButton(
                                onClick = { showOriginalToggle = !showOriginalToggle },
                                shape = RoundedCornerShape(14.dp),
                                modifier = Modifier
                                    .minimumInteractiveComponentSize()
                                    .testTag("toggle_compare_photo")
                            ) {
                                Icon(
                                    imageVector = if (showingOriginal) Icons.Rounded.VisibilityOff else Icons.Rounded.Compare,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(if (showingOriginal) "إظهار المموّهة" else "مقارنة")
                            }
                        }

                        var showSaveImageConfirmDialog by remember(imageState.sourceUriString) { mutableStateOf(false) }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Button(
                                onClick = { showSaveImageConfirmDialog = true },
                                shape = RoundedCornerShape(14.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .minimumInteractiveComponentSize()
                                    .testTag("save_image_button")
                            ) {
                                Icon(
                                    imageVector = if (imageState.savedSuccessfully) {
                                        Icons.Rounded.CheckCircle
                                    } else {
                                        Icons.Rounded.Save
                                    },
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    if (imageState.savedSuccessfully) {
                                        "تم الحفظ في المعرض ✓"
                                    } else {
                                        "حفظ الصورة"
                                    }
                                )
                            }

                            OutlinedButton(
                                onClick = onClearImagePreview,
                                shape = RoundedCornerShape(14.dp),
                                modifier = Modifier
                                    .minimumInteractiveComponentSize()
                                    .testTag("clear_photo_preview_button")
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Close,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("مسح المعاينة")
                            }
                        }

                        if (imageState.isCameraCapture) {
                            OutlinedButton(
                                onClick = onReopenLiveCamera,
                                shape = RoundedCornerShape(14.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .minimumInteractiveComponentSize()
                                    .testTag("retake_camera_photo_button")
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Refresh,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text("التقاط جديد بالكاميرا")
                            }
                        }

                        PrivacyBadgePill(
                            text = if (imageState.savedSuccessfully) {
                                "تم حفظ نسخة مموّهة في Pictures/GhaddAlBasar"
                            } else {
                                "معالجة بالذاكرة فقط • دون حفظ ما لم تختر الحفظ"
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag("in_memory_only_badge")
                        )

                        if (showSaveImageConfirmDialog) {
                            AlertDialog(
                                onDismissRequest = { showSaveImageConfirmDialog = false },
                                modifier = Modifier.testTag("confirm_save_image_dialog"),
                                title = { Text("حفظ الصورة المموّهة") },
                                text = {
                                    Text(
                                        "سيتم حفظ نسخة من الصورة المموّهة بالتعديلات الحالية في معرض الصور (مجلد Pictures/GhaddAlBasar). لن يتم حفظ أي ملفات تلقائياً بدون تأكيدك."
                                    )
                                },
                                confirmButton = {
                                    Button(
                                        onClick = {
                                            showSaveImageConfirmDialog = false
                                            onSaveImage()
                                        },
                                        modifier = Modifier.testTag("confirm_save_image_button")
                                    ) {
                                        Text("تأكيد الحفظ")
                                    }
                                },
                                dismissButton = {
                                    TextButton(
                                        onClick = { showSaveImageConfirmDialog = false },
                                        modifier = Modifier.testTag("cancel_save_image_button")
                                    ) {
                                        Text("إلغاء")
                                    }
                                }
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun LiveCameraBlurPreviewBox(
    overlayBitmap: Bitmap?,
    regionsCount: Int,
    canScanFrame: () -> Boolean,
    onScanFrame: (Bitmap) -> Unit,
    onResetTracking: () -> Unit,
    onCapturePhoto: (Bitmap) -> Unit,
    onClose: () -> Unit,
    onSampleSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportFrameTimestamp: (Long) -> Unit = {}
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var lensFacing by remember { mutableIntStateOf(CameraSelector.LENS_FACING_FRONT) }
    var activeLensFacing by remember { mutableIntStateOf(CameraSelector.LENS_FACING_FRONT) }
    var isPaused by remember { mutableStateOf(false) }
    var isCapturingPhoto by remember { mutableStateOf(false) }
    var previewAspectRatio by remember { mutableFloatStateOf(3f / 4f) }
    var cameraError by remember { mutableStateOf<String?>(null) }
    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }
    var imageCaptureRef by remember { mutableStateOf<ImageCapture?>(null) }
    var camWidthPx by remember { mutableIntStateOf(0) }
    var camHeightPx by remember { mutableIntStateOf(0) }
    var camSubframeDxNorm by remember { mutableFloatStateOf(0f) }
    var camSubframeDyNorm by remember { mutableFloatStateOf(0f) }

    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    val latestCameraOverlay by rememberUpdatedState(overlayBitmap)
    val hasActiveCameraOverlay = overlayBitmap != null && !overlayBitmap.isRecycled
    LaunchedEffect(isPaused, hasActiveCameraOverlay) {
        if (isPaused || !hasActiveCameraOverlay) {
            camSubframeDxNorm = 0f
            camSubframeDyNorm = 0f
            return@LaunchedEffect
        }
        while (isActive) {
            withFrameNanos {
                val activeOverlay = latestCameraOverlay
                if (activeOverlay == null || activeOverlay.isRecycled) {
                    if (camSubframeDxNorm != 0f || camSubframeDyNorm != 0f) {
                        camSubframeDxNorm = 0f
                        camSubframeDyNorm = 0f
                    }
                } else {
                    val (dx, dy) = onSampleSubframeDelta()
                    if (kotlin.math.abs(dx - camSubframeDxNorm) > 0.0001f ||
                        kotlin.math.abs(dy - camSubframeDyNorm) > 0.0001f
                    ) {
                        camSubframeDxNorm = dx
                        camSubframeDyNorm = dy
                    }
                }
            }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            analysisExecutor.shutdownNow()
            onResetTracking()
        }
    }

    DisposableEffect(previewViewRef, lensFacing, lifecycleOwner, isPaused) {
        val pv = previewViewRef
        if (pv == null) {
            onDispose {}
        } else {
            var disposed = false
            var boundProvider: ProcessCameraProvider? = null
            val providerFuture = runCatching { ProcessCameraProvider.getInstance(context) }.getOrNull()
            if (providerFuture == null) {
                cameraError = "تعذر تهيئة الكاميرا لخيار التقاط صور على هذا الجهاز."
                onDispose {}
            } else {
                val mainExecutor = ContextCompat.getMainExecutor(context)
                providerFuture.addListener({
                    if (disposed) return@addListener
                    try {
                        val cameraProvider = providerFuture.get()
                        boundProvider = cameraProvider
                        cameraProvider.unbindAll()

                        val requestedSelector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
                        val actualLensFacing = if (cameraProvider.hasCamera(requestedSelector)) {
                            lensFacing
                        } else {
                            if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                                CameraSelector.LENS_FACING_BACK
                            } else {
                                CameraSelector.LENS_FACING_FRONT
                            }
                        }
                        activeLensFacing = actualLensFacing
                        val selector = CameraSelector.Builder().requireLensFacing(actualLensFacing).build()

                        val resolutionSelector = ResolutionSelector.Builder()
                            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(640, 480),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                )
                            )
                            .build()

                        val preview = Preview.Builder()
                            .setResolutionSelector(resolutionSelector)
                            .build()
                            .also { it.surfaceProvider = pv.surfaceProvider }

                        val imageAnalysis = ImageAnalysis.Builder()
                            .setResolutionSelector(resolutionSelector)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                            .build()

                        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
                            try {
                                if (disposed || isPaused || !canScanFrame()) {
                                    return@setAnalyzer
                                }
                                val rawBmp = imageProxy.toBitmap()
                                val rotation = imageProxy.imageInfo.rotationDegrees
                                val isFront = actualLensFacing == CameraSelector.LENS_FACING_FRONT
                                val oriented = if (rotation != 0 || isFront) {
                                    val matrix = Matrix().apply {
                                        if (rotation != 0) postRotate(rotation.toFloat())
                                        if (isFront) postScale(-1f, 1f)
                                    }
                                    Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true)
                                        .also { if (it !== rawBmp) rawBmp.recycle() }
                                } else {
                                    rawBmp
                                }
                                if (oriented.width > 0 && oriented.height > 0) {
                                    val ratio = oriented.width.toFloat() / oriented.height.toFloat()
                                    if (kotlin.math.abs(ratio - previewAspectRatio) > 0.03f) {
                                        mainExecutor.execute {
                                            if (!disposed) previewAspectRatio = ratio
                                        }
                                    }
                                    onReportFrameTimestamp(imageProxy.imageInfo.timestamp / 1_000_000L)
                                    onScanFrame(oriented)
                                } else {
                                    oriented.recycle()
                                }
                            } catch (_: Throwable) {
                                // Ignore transient camera frame conversion errors without crashing preview
                            } finally {
                                imageProxy.close()
                            }
                        }

                        val imageCapture = ImageCapture.Builder()
                            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                            .setResolutionSelector(resolutionSelector)
                            .build()

                        val boundWithCapture = runCatching {
                            val groupWithCapture = UseCaseGroup.Builder().apply {
                                pv.viewPort?.let { setViewPort(it) }
                                addUseCase(preview)
                                addUseCase(imageAnalysis)
                                addUseCase(imageCapture)
                            }.build()
                            cameraProvider.bindToLifecycle(lifecycleOwner, selector, groupWithCapture)
                            true
                        }.getOrDefault(false)

                        if (boundWithCapture) {
                            imageCaptureRef = imageCapture
                        } else {
                            cameraProvider.unbindAll()
                            val fallbackGroup = UseCaseGroup.Builder().apply {
                                pv.viewPort?.let { setViewPort(it) }
                                addUseCase(preview)
                                addUseCase(imageAnalysis)
                            }.build()
                            cameraProvider.bindToLifecycle(lifecycleOwner, selector, fallbackGroup)
                            imageCaptureRef = null
                        }
                        cameraError = null
                    } catch (_: Throwable) {
                        imageCaptureRef = null
                        cameraError = "الكاميرا غير متاحة أو قيد الاستخدام حالياً."
                    }
                }, mainExecutor)

                onDispose {
                    disposed = true
                    imageCaptureRef = null
                    runCatching { boundProvider?.unbindAll() }
                }
            }
        }
    }

    fun captureCurrentFrameInMemory() {
        if (isCapturingPhoto) return
        val pv = previewViewRef
        val mainExecutor = ContextCompat.getMainExecutor(context)
        val cap = imageCaptureRef

        fun fallbackFromPreviewBitmap() {
            val previewBmp = pv?.bitmap?.let { bmp ->
                runCatching { bmp.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
            }
            isCapturingPhoto = false
            if (previewBmp != null && !previewBmp.isRecycled) {
                onCapturePhoto(previewBmp)
            }
        }

        if (cap == null) {
            isCapturingPhoto = true
            fallbackFromPreviewBitmap()
            return
        }

        isCapturingPhoto = true
        cap.takePicture(
            analysisExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val capturedBmp = try {
                        val rawBmp = image.toBitmap()
                        val rotation = image.imageInfo.rotationDegrees
                        val isFront = activeLensFacing == CameraSelector.LENS_FACING_FRONT
                        if (rotation != 0 || isFront) {
                            val matrix = Matrix().apply {
                                if (rotation != 0) postRotate(rotation.toFloat())
                                if (isFront) postScale(-1f, 1f)
                            }
                            Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true)
                                .also { if (it !== rawBmp) rawBmp.recycle() }
                        } else {
                            rawBmp
                        }
                    } catch (_: Throwable) {
                        null
                    } finally {
                        image.close()
                    }
                    mainExecutor.execute {
                        if (capturedBmp != null && !capturedBmp.isRecycled && capturedBmp.width > 0 && capturedBmp.height > 0) {
                            isCapturingPhoto = false
                            onCapturePhoto(capturedBmp)
                        } else {
                            fallbackFromPreviewBitmap()
                        }
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    mainExecutor.execute {
                        fallbackFromPreviewBitmap()
                    }
                }
            }
        )
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("live_camera_preview_card"),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (cameraError != null) {
                InfoBannerCard(
                    title = "معاينة الكاميرا",
                    body = cameraError.orEmpty(),
                    icon = Icons.Rounded.CameraAlt,
                    isWarning = true
                )
            } else {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(previewAspectRatio.coerceIn(0.56f, 1.5f))
                        .clip(RoundedCornerShape(18.dp))
                        .background(Color.Black)
                        .onSizeChanged {
                            camWidthPx = it.width
                            camHeightPx = it.height
                        }
                ) {
                    AndroidView(
                        factory = { ctx ->
                            PreviewView(ctx).apply {
                                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                                scaleType = PreviewView.ScaleType.FIT_CENTER
                                previewViewRef = this
                            }
                        },
                        update = { pv ->
                            previewViewRef = pv
                        },
                        modifier = Modifier.fillMaxSize()
                    )

                    if (!isPaused && overlayBitmap != null && !overlayBitmap.isRecycled) {
                        Image(
                            bitmap = overlayBitmap.asImageBitmap(),
                            contentDescription = "طبقة ضبابية فورية على ملامح الوجه",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .graphicsLayer {
                                    translationX = camSubframeDxNorm * camWidthPx
                                    translationY = camSubframeDyNorm * camHeightPx
                                }
                        )
                    }

                    Surface(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(10.dp),
                        shape = RoundedCornerShape(50),
                        color = Color.Black.copy(alpha = 0.65f)
                    ) {
                        Text(
                            text = if (isPaused) {
                                "متوقف مؤقتاً"
                            } else {
                                "تمويه فوري بالذاكرة • ملامح: $regionsCount"
                            },
                            color = Color.White,
                            style = MaterialTheme.typography.labelSmall,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                        )
                    }

                    Row(
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .fillMaxWidth()
                            .padding(10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        FilledTonalIconButton(
                            onClick = {
                                onResetTracking()
                                lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                                    CameraSelector.LENS_FACING_BACK
                                } else {
                                    CameraSelector.LENS_FACING_FRONT
                                }
                            },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("flip_camera_button")
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Cameraswitch,
                                contentDescription = "تبديل الكاميرا"
                            )
                        }

                        Button(
                            onClick = { captureCurrentFrameInMemory() },
                            enabled = !isCapturingPhoto && !isPaused,
                            shape = RoundedCornerShape(50),
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("capture_camera_photo_button")
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.CameraAlt,
                                contentDescription = "التقاط صورة",
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(if (isCapturingPhoto) "جارٍ المعالجة..." else "التقاط صورة")
                        }

                        Row(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            FilledTonalIconButton(
                                onClick = {
                                    isPaused = !isPaused
                                    if (isPaused) onResetTracking()
                                },
                                modifier = Modifier
                                    .minimumInteractiveComponentSize()
                                    .testTag("pause_camera_preview_button")
                            ) {
                                Icon(
                                    imageVector = if (isPaused) Icons.Rounded.PlayArrow else Icons.Rounded.Pause,
                                    contentDescription = if (isPaused) "استئناف المعاينة" else "إيقاف مؤقت"
                                )
                            }

                            FilledTonalIconButton(
                                onClick = onClose,
                                modifier = Modifier
                                    .minimumInteractiveComponentSize()
                                    .testTag("close_camera_preview_button")
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Close,
                                    contentDescription = "إغلاق الكاميرا"
                                )
                            }
                        }
                    }
                }
            }

            PrivacyBadgePill(
                text = "معالجة فورية في الذاكرة • لا يُحفظ أي ملف إلا عند اختيارك الحفظ",
                modifier = Modifier.testTag("in_memory_only_badge")
            )
        }
    }
}

@Composable
private fun VideoStudioContent(
    isVideoModeActive: Boolean,
    videoState: VideoStudioState,
    settings: AppSettings,
    liveVideoRegions: List<RectF>,
    liveVideoOverlayBitmap: Bitmap?,
    isExpandedScreen: Boolean,
    onPickVideo: () -> Unit,
    onRecordVideo: () -> Unit,
    onScanLiveVideoFrame: (Bitmap) -> Unit,
    onResetLiveVideoTracking: () -> Unit,
    onStartVideoBlur: () -> Unit,
    onCancelVideoBlur: () -> Unit,
    onSaveVideo: () -> Unit,
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit,
    onAiObservationLevelChange: (AiObservationLevel) -> Unit,
    onConfidenceThresholdChange: (Float) -> Unit,
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit,
    onAiAutoBlurStrengthChange: (Boolean) -> Unit,
    canScanLiveVideoFrame: () -> Boolean = { true },
    onSampleLiveVideoSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveVideoFrameTimestamp: (Long) -> Unit = {}
) {
    val activeVideoContent: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = onPickVideo,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .weight(1f)
                        .minimumInteractiveComponentSize()
                        .testTag("pick_video_button")
                ) {
                    Icon(Icons.Rounded.VideoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(stringResource(R.string.pick_video_btn))
                }
                FilledTonalButton(
                    onClick = onRecordVideo,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .weight(1f)
                        .minimumInteractiveComponentSize()
                        .testTag("record_video_button")
                ) {
                    Icon(Icons.Rounded.CameraAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("تصوير فيديو")
                }
            }

            when (videoState) {
                VideoStudioState.Empty -> {
                    EmeraldCardSurface(modifier = Modifier.fillMaxWidth()) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(26.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            Surface(
                                shape = RoundedCornerShape(20.dp),
                                color = MaterialTheme.colorScheme.secondaryContainer
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Movie,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier
                                        .padding(18.dp)
                                        .size(36.dp)
                                )
                            }
                            Text(
                                text = "معاينة الفيديو بالتمويه الفوري في الذاكرة",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                                textAlign = TextAlign.Center
                            )
                            Text(
                                text = "يتتبع المحرك ملامح الوجه أثناء التشغيل لتطبيق ضبابية ناعمة بالذاكرة فقط دون تصدير أو حفظ أي ملفات.",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                textAlign = TextAlign.Center
                            )
                            PrivacyBadgePill(
                                text = "في الذاكرة فقط • بدون تصدير أو حفظ ملفات",
                                modifier = Modifier.testTag("in_memory_only_badge")
                            )
                        }
                    }
                }

                is VideoStudioState.Selected,
                is VideoStudioState.Processing,
                is VideoStudioState.Completed -> {
                    val sourceUriString = when (videoState) {
                        is VideoStudioState.Selected -> videoState.sourceUriString
                        is VideoStudioState.Processing -> videoState.sourceUriString
                        is VideoStudioState.Completed -> videoState.sourceUriString
                    }
                    val durationMs = when (videoState) {
                        is VideoStudioState.Selected -> videoState.durationMs
                        is VideoStudioState.Completed -> videoState.durationMs
                        else -> 0L
                    }
                    val dimensionsLabel = if (videoState is VideoStudioState.Selected) {
                        " • الأبعاد: ${videoState.width}×${videoState.height}"
                    } else {
                        ""
                    }
                    var liveTrackingEnabled by remember { mutableStateOf(true) }
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(24.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerLow
                    ) {
                        Column(
                            modifier = Modifier.padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Shield,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Text(
                                        text = "تتبع وتمويه فوري للملامح أثناء التشغيل",
                                        style = MaterialTheme.typography.labelLarge
                                    )
                                }
                                Switch(
                                    checked = liveTrackingEnabled,
                                    onCheckedChange = {
                                        liveTrackingEnabled = it
                                        if (!it) onResetLiveVideoTracking()
                                    }
                                )
                            }

                            LiveTrackedVideoPreviewBox(
                                uri = Uri.parse(sourceUriString),
                                liveTrackingEnabled = liveTrackingEnabled,
                                overlayBitmap = liveVideoOverlayBitmap,
                                scanIntervalMs = PersonMotionTracker.TARGET_FRAME_INTERVAL_MS,
                                maxCaptureSide = when (settings.powerProfile) {
                                    com.example.domain.model.PowerProfile.HIGH_PRECISION -> 960
                                    com.example.domain.model.PowerProfile.BALANCED -> 780
                                    com.example.domain.model.PowerProfile.BATTERY_SAVER -> 600
                                },
                                canScanFrame = canScanLiveVideoFrame,
                                onScanFrame = onScanLiveVideoFrame,
                                onResetTracking = onResetLiveVideoTracking,
                                onSampleSubframeDelta = onSampleLiveVideoSubframeDelta,
                                onReportFrameTimestamp = onReportLiveVideoFrameTimestamp
                            )

                            var showSaveVideoConfirmDialog by remember(sourceUriString) { mutableStateOf(false) }
                            LaunchedEffect(isVideoModeActive) {
                                if (!isVideoModeActive) {
                                    showSaveVideoConfirmDialog = false
                                }
                            }

                            Text(
                                text = "المدة: ${(durationMs / 1000f).roundToInt()} ثانية$dimensionsLabel • المناطق المتتبعة: ${liveVideoRegions.size}",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )

                            if (isVideoModeActive) {
                                when (videoState) {
                                    is VideoStudioState.Processing -> {
                                        Surface(
                                            shape = RoundedCornerShape(16.dp),
                                            color = MaterialTheme.colorScheme.surfaceContainerHigh,
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .testTag("video_save_progress_card")
                                        ) {
                                            Column(
                                                modifier = Modifier.padding(12.dp),
                                                verticalArrangement = Arrangement.spacedBy(8.dp)
                                            ) {
                                                Text(
                                                    text = "جارٍ تجهيز وتصدير الفيديو المموّه... ${(videoState.progress * 100f).roundToInt()}%",
                                                    style = MaterialTheme.typography.labelLarge,
                                                    fontWeight = FontWeight.SemiBold
                                                )
                                                LinearProgressIndicator(
                                                    progress = { videoState.progress.coerceIn(0f, 1f) },
                                                    modifier = Modifier.fillMaxWidth()
                                                )
                                                Text(
                                                    text = "الإطار ${videoState.currentFrame} من ${videoState.totalFrames}",
                                                    style = MaterialTheme.typography.bodySmall,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                                )
                                                OutlinedButton(
                                                    onClick = onCancelVideoBlur,
                                                    shape = RoundedCornerShape(12.dp),
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .minimumInteractiveComponentSize()
                                                        .testTag("cancel_video_save_button")
                                                ) {
                                                    Text("إلغاء المعالجة")
                                                }
                                            }
                                        }
                                    }

                                    is VideoStudioState.Selected,
                                    is VideoStudioState.Completed -> {
                                        val savedToGallery = (videoState as? VideoStudioState.Completed)?.savedToGallery == true
                                        Button(
                                            onClick = { showSaveVideoConfirmDialog = true },
                                            shape = RoundedCornerShape(14.dp),
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .minimumInteractiveComponentSize()
                                                .testTag("save_video_button")
                                        ) {
                                            Icon(
                                                imageVector = if (savedToGallery) {
                                                    Icons.Rounded.CheckCircle
                                                } else {
                                                    Icons.Rounded.Save
                                                },
                                                contentDescription = null,
                                                modifier = Modifier.size(18.dp)
                                            )
                                            Spacer(modifier = Modifier.width(6.dp))
                                            Text(
                                                if (savedToGallery) {
                                                    "تم تصدير الفيديو ✓"
                                                } else {
                                                    "تصدير الفيديو"
                                                }
                                            )
                                        }
                                    }
                                }
                            }

                            val badgeText = if (videoState is VideoStudioState.Completed && videoState.savedToGallery) {
                                "تم تصدير الفيديو المموّه وحفظه في Movies/GhaddAlBasar"
                            } else {
                                "معالجة فورية بالذاكرة فقط • بدون تصدير أو حفظ ما لم تختر التصدير"
                            }
                            PrivacyBadgePill(
                                text = badgeText,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .testTag(
                                        if (videoState is VideoStudioState.Completed && videoState.savedToGallery) {
                                            "video_saved_status_badge"
                                        } else {
                                            "in_memory_only_badge"
                                        }
                                    )
                            )

                            if (isVideoModeActive && showSaveVideoConfirmDialog) {
                                AlertDialog(
                                    onDismissRequest = { showSaveVideoConfirmDialog = false },
                                    modifier = Modifier.testTag("confirm_save_video_dialog"),
                                    title = { Text("تصدير الفيديو المموّه") },
                                    text = {
                                        Text(
                                            "سيتم تصدير الفيديو مع التمويه الضبابي المتتبع لملامح وميلان الوجه وحفظه في مجلد الأفلام (Movies/GhaddAlBasar). لن تُحفظ أي ملفات تلقائياً بدون طلبك."
                                        )
                                    },
                                    confirmButton = {
                                        Button(
                                            onClick = {
                                                showSaveVideoConfirmDialog = false
                                                val completed = videoState as? VideoStudioState.Completed
                                                if (completed != null && !completed.savedToGallery) {
                                                    onSaveVideo()
                                                } else {
                                                    onStartVideoBlur()
                                                }
                                            },
                                            modifier = Modifier.testTag("confirm_save_video_button")
                                        ) {
                                            Text("تأكيد التصدير")
                                        }
                                    },
                                    dismissButton = {
                                        TextButton(
                                            onClick = { showSaveVideoConfirmDialog = false },
                                            modifier = Modifier.testTag("cancel_save_video_button")
                                        ) {
                                            Text("إلغاء")
                                        }
                                    }
                                )
                            }
                        }
                    }
                }

                is VideoStudioState.Error -> {
                    InfoBannerCard(
                        title = "تعذر فتح الفيديو",
                        body = videoState.messageAr,
                        icon = Icons.Rounded.Close,
                        isWarning = true
                    )
                }
            }
        }
    }

    if (isExpandedScreen) {
        Row(
            modifier = Modifier.fillMaxSize(),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            LazyColumn(
                modifier = Modifier.weight(1.2f),
                contentPadding = PaddingValues(bottom = 24.dp)
            ) {
                item { activeVideoContent() }
            }
            LazyColumn(
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                item {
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
                        onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange
                    )
                }
            }
        }
    } else {
        LazyColumn(
            modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            item { activeVideoContent() }
            item {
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
                    onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange
                )
            }
        }
    }
}

@Composable
private fun LiveTrackedVideoPreviewBox(
    uri: Uri,
    liveTrackingEnabled: Boolean,
    overlayBitmap: Bitmap?,
    scanIntervalMs: Long,
    maxCaptureSide: Int = 680,
    canScanFrame: () -> Boolean,
    onScanFrame: (Bitmap) -> Unit,
    onResetTracking: () -> Unit,
    onSampleSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportFrameTimestamp: (Long) -> Unit = {}
) {
    val context = LocalContext.current
    var isPlaying by remember(uri) { mutableStateOf(true) }
    var textureViewRef by remember { mutableStateOf<TextureView?>(null) }
    var boxWidthPx by remember { mutableIntStateOf(0) }
    var boxHeightPx by remember { mutableIntStateOf(0) }
    var subframeDxNorm by remember { mutableFloatStateOf(0f) }
    var subframeDyNorm by remember { mutableFloatStateOf(0f) }

    LaunchedEffect(uri) {
        onResetTracking()
    }

    val latestVideoOverlay by rememberUpdatedState(overlayBitmap)
    val hasActiveVideoOverlay = overlayBitmap != null && !overlayBitmap.isRecycled
    LaunchedEffect(liveTrackingEnabled, isPlaying, hasActiveVideoOverlay) {
        if (!liveTrackingEnabled || !isPlaying || !hasActiveVideoOverlay) {
            subframeDxNorm = 0f
            subframeDyNorm = 0f
            return@LaunchedEffect
        }
        while (isActive) {
            withFrameNanos {
                val activeOverlay = latestVideoOverlay
                if (activeOverlay == null || activeOverlay.isRecycled) {
                    if (subframeDxNorm != 0f || subframeDyNorm != 0f) {
                        subframeDxNorm = 0f
                        subframeDyNorm = 0f
                    }
                } else {
                    val (dx, dy) = onSampleSubframeDelta()
                    if (kotlin.math.abs(dx - subframeDxNorm) > 0.0001f ||
                        kotlin.math.abs(dy - subframeDyNorm) > 0.0001f
                    ) {
                        subframeDxNorm = dx
                        subframeDyNorm = dy
                    }
                }
            }
        }
    }

    val exoPlayer = remember(uri) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(uri))
            repeatMode = ExoPlayer.REPEAT_MODE_ALL
            prepare()
            playWhenReady = true
        }
    }

    DisposableEffect(exoPlayer) {
        val listener = object : androidx.media3.common.Player.Listener {
            override fun onPositionDiscontinuity(
                oldPosition: androidx.media3.common.Player.PositionInfo,
                newPosition: androidx.media3.common.Player.PositionInfo,
                reason: Int
            ) {
                if (reason == androidx.media3.common.Player.DISCONTINUITY_REASON_SEEK ||
                    reason == androidx.media3.common.Player.DISCONTINUITY_REASON_AUTO_TRANSITION ||
                    reason == androidx.media3.common.Player.DISCONTINUITY_REASON_REMOVE
                ) {
                    onResetTracking()
                }
            }

            override fun onPlaybackStateChanged(playbackState: Int) {
                if (playbackState == androidx.media3.common.Player.STATE_ENDED ||
                    playbackState == androidx.media3.common.Player.STATE_IDLE
                ) {
                    onResetTracking()
                }
            }
        }
        exoPlayer.addListener(listener)
        onDispose {
            exoPlayer.removeListener(listener)
            exoPlayer.release()
            onResetTracking()
        }
    }

    LaunchedEffect(liveTrackingEnabled, isPlaying, textureViewRef, scanIntervalMs, maxCaptureSide) {
        val tv = textureViewRef ?: return@LaunchedEffect
        val effectiveScanStepMs = scanIntervalMs.coerceAtLeast(PersonMotionTracker.TARGET_FRAME_INTERVAL_MS)
        while (isActive && liveTrackingEnabled && isPlaying) {
            val submitted = if (tv.isAvailable && tv.width > 0 && tv.height > 0 && canScanFrame()) {
                val rawW = tv.width.coerceAtLeast(360)
                val rawH = tv.height.coerceAtLeast(240)
                val capScale = (maxCaptureSide.toFloat() / maxOf(rawW, rawH).toFloat()).coerceAtMost(1f)
                val capW = (rawW * capScale).roundToInt().coerceAtLeast(360)
                val capH = (rawH * capScale).roundToInt().coerceAtLeast(240)
                val frameTimestampMs = runCatching { exoPlayer.currentPosition.coerceAtLeast(0L) }.getOrDefault(-1L)
                val frame = runCatching { tv.getBitmap(capW, capH) }.getOrNull()
                if (frame != null) {
                    if (frameTimestampMs >= 0L) {
                        onReportFrameTimestamp(frameTimestampMs)
                    }
                    onScanFrame(frame)
                    true
                } else {
                    false
                }
            } else {
                false
            }
            delay(if (submitted) effectiveScanStepMs else 6L)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(16f / 10f)
            .clip(RoundedCornerShape(16.dp))
            .background(Color.Black)
            .onSizeChanged {
                boxWidthPx = it.width
                boxHeightPx = it.height
            }
    ) {
        AndroidView(
            factory = { ctx ->
                TextureView(ctx).also { tv ->
                    textureViewRef = tv
                    exoPlayer.setVideoTextureView(tv)
                }
            },
            update = { tv ->
                textureViewRef = tv
            },
            modifier = Modifier.fillMaxSize()
        )

        if (liveTrackingEnabled && overlayBitmap != null && !overlayBitmap.isRecycled) {
            Image(
                bitmap = overlayBitmap.asImageBitmap(),
                contentDescription = "تمويه ملامح الأشخاص المتتبعين",
                contentScale = ContentScale.FillBounds,
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        translationX = subframeDxNorm * boxWidthPx
                        translationY = subframeDyNorm * boxHeightPx
                    }
            )
        }

        FilledTonalIconButton(
            onClick = {
                if (isPlaying) {
                    exoPlayer.pause()
                } else {
                    exoPlayer.play()
                }
                isPlaying = !isPlaying
            },
            modifier = Modifier
                .align(Alignment.BottomStart)
                .padding(8.dp)
                .minimumInteractiveComponentSize()
        ) {
            Icon(
                imageVector = if (isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                contentDescription = if (isPlaying) "إيقاف مؤقت" else "تشغيل"
            )
        }
    }
}
