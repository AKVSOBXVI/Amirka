package com.example.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Log
import android.util.Size
import android.view.TextureView
import java.io.File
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
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Save
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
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
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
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
import androidx.media3.common.PlaybackException
import androidx.media3.common.VideoSize
import androidx.media3.exoplayer.ExoPlayer
import com.example.R
import com.example.ai.AudioGenderHint
import com.example.ai.AudioGenderHintType
import com.example.ai.InAppVideoRecorder
import com.example.ai.LiveAudioVadHintSource
import com.example.ai.PersonMotionTracker
import com.example.ai.VideoAudioHintExtractor
import com.example.ai.VideoPlaybackHealthAction
import com.example.ai.VideoPlaybackHealthGuard
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.ImageStudioState
import com.example.domain.model.PersonFilter
import com.example.domain.model.VideoStudioState
import com.example.shared.SharedSubframeMotionDelta
import com.example.ui.components.BlurControlsCard
import com.example.ui.components.EmeraldCardSurface
import com.example.ui.components.InfoBannerCard
import com.example.ui.components.PrivacyBadgePill
import com.example.ui.theme.GhaddTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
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
    val context = LocalContext.current

    var isLiveCameraActive by remember { mutableStateOf(false) }
    var isLiveVideoRecorderActive by remember { mutableStateOf(false) }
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
            onResetLiveCameraTracking()
            isLiveVideoRecorderActive = true
        } else {
            cameraPermissionDenied = true
            isLiveVideoRecorderActive = false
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
                    onClick = {
                        isLiveVideoRecorderActive = false
                        onResetLiveCameraTracking()
                        onModeChange(StudioMode.PHOTO)
                    },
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
                        onShowTrackingIndicatorChange = onShowTrackingIndicatorChange,
                        onSampleLiveCameraSubframeDelta = onSampleLiveCameraSubframeDelta,
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp,
                        onScanLiveCameraFrameSynced = onScanLiveCameraFrameSynced,
                        onSampleLiveCameraSubframeTransform = onSampleLiveCameraSubframeTransform
                    )

                    StudioMode.VIDEO -> VideoStudioContent(
                        isVideoModeActive = selectedMode == StudioMode.VIDEO,
                        videoState = videoState,
                        settings = settings,
                        liveVideoRegions = liveVideoRegions,
                        liveVideoOverlayBitmap = liveVideoOverlayBitmap,
                        isLiveVideoRecorderActive = isLiveVideoRecorderActive,
                        hasCameraPermission = hasCameraPermission,
                        cameraPermissionDenied = cameraPermissionDenied,
                        liveRecorderOverlayBitmap = liveCameraOverlayBitmap,
                        liveRecorderRegionsCount = liveCameraRegionsCount,
                        isExpandedScreen = isExpandedScreen,
                        onPickVideo = {
                            isLiveVideoRecorderActive = false
                            onResetLiveCameraTracking()
                            onResetLiveVideoTracking()
                            runCatching {
                                videoPicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly)
                                )
                            }
                        },
                        onRecordVideo = {
                            if (isLiveVideoRecorderActive) {
                                isLiveVideoRecorderActive = false
                                onResetLiveCameraTracking()
                            } else {
                                val grantedNow = ContextCompat.checkSelfPermission(
                                    context,
                                    Manifest.permission.CAMERA
                                ) == PackageManager.PERMISSION_GRANTED
                                hasCameraPermission = grantedNow
                                if (grantedNow) {
                                    cameraPermissionDenied = false
                                    onResetLiveCameraTracking()
                                    isLiveVideoRecorderActive = true
                                } else {
                                    runCatching {
                                        videoCameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                                    }
                                }
                            }
                        },
                        onDismissCameraPermissionWarning = {
                            cameraPermissionDenied = false
                        },
                        onRequestCameraPermission = {
                            runCatching {
                                videoCameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                            }
                        },
                        onFallbackSystemVideoCapture = {
                            isLiveVideoRecorderActive = false
                            onResetLiveCameraTracking()
                            launchVideoCaptureFlow()
                        },
                        onVideoRecordedFile = { file ->
                            isLiveVideoRecorderActive = false
                            onResetLiveCameraTracking()
                            onResetLiveVideoTracking()
                            onVideoSelected(Uri.fromFile(file))
                        },
                        onCloseVideoRecorder = {
                            isLiveVideoRecorderActive = false
                            onResetLiveCameraTracking()
                        },
                        onScanLiveRecorderFrameSynced = onScanLiveCameraFrameSynced,
                        canScanLiveRecorderFrame = canScanLiveCameraFrame,
                        onResetLiveRecorderTracking = onResetLiveCameraTracking,
                        onSampleLiveRecorderSubframeTransform = onSampleLiveCameraSubframeTransform,
                        onScanLiveVideoFrame = onScanLiveVideoFrame,
                        onScanLiveVideoFrameSynced = onScanLiveVideoFrameSynced,
                        onResetLiveVideoTracking = onResetLiveVideoTracking,
                        onReportLiveCameraAudioHint = onReportLiveCameraAudioHint,
                        onReportLiveVideoAudioHint = onReportLiveVideoAudioHint,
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
                        onShowTrackingIndicatorChange = onShowTrackingIndicatorChange,
                        canScanLiveVideoFrame = canScanLiveVideoFrame,
                        onSampleLiveVideoSubframeDelta = onSampleLiveVideoSubframeDelta,
                        onSampleLiveVideoSubframeTransform = onSampleLiveVideoSubframeTransform,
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
    onShowTrackingIndicatorChange: (Boolean) -> Unit = {},
    onSampleLiveCameraSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveCameraFrameTimestamp: (Long) -> Unit = {},
    onScanLiveCameraFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanLiveCameraFrame(bmp) },
    onSampleLiveCameraSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleLiveCameraSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    }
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
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp,
                        onScanLiveCameraFrameSynced = onScanLiveCameraFrameSynced,
                        onSampleLiveCameraSubframeTransform = onSampleLiveCameraSubframeTransform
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
                        onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                        showTrackingIndicator = settings.showTrackingIndicator,
                        onShowTrackingIndicatorChange = onShowTrackingIndicatorChange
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
                        onReportLiveCameraFrameTimestamp = onReportLiveCameraFrameTimestamp,
                        onScanLiveCameraFrameSynced = onScanLiveCameraFrameSynced,
                        onSampleLiveCameraSubframeTransform = onSampleLiveCameraSubframeTransform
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
                    onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                    showTrackingIndicator = settings.showTrackingIndicator,
                    onShowTrackingIndicatorChange = onShowTrackingIndicatorChange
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
    onReportLiveCameraFrameTimestamp: (Long) -> Unit = {},
    onScanLiveCameraFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanLiveCameraFrame(bmp) },
    onSampleLiveCameraSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleLiveCameraSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    }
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
                onScanFrameSynced = onScanLiveCameraFrameSynced,
                onResetTracking = onResetLiveCameraTracking,
                onCapturePhoto = onCaptureCameraPhoto,
                onClose = onToggleLiveCamera,
                onSampleSubframeDelta = onSampleLiveCameraSubframeDelta,
                onSampleSubframeTransform = onSampleLiveCameraSubframeTransform,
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
    onReportFrameTimestamp: (Long) -> Unit = {},
    onScanFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanFrame(bmp) },
    onSampleSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    }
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
    var camTransform by remember { mutableStateOf(SharedSubframeMotionDelta()) }

    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    val latestCameraOverlay by rememberUpdatedState(overlayBitmap)
    val hasActiveCameraOverlay = overlayBitmap != null && !overlayBitmap.isRecycled
    LaunchedEffect(isPaused, hasActiveCameraOverlay) {
        if (!hasActiveCameraOverlay) {
            camTransform = SharedSubframeMotionDelta()
            return@LaunchedEffect
        }
        if (isPaused) {
            return@LaunchedEffect
        }
        while (isActive) {
            withFrameNanos {
                val activeOverlay = latestCameraOverlay
                if (activeOverlay == null || activeOverlay.isRecycled) {
                    if (camTransform.dxNorm != 0f || camTransform.dyNorm != 0f) {
                        camTransform = SharedSubframeMotionDelta()
                    }
                } else {
                    val sampled = onSampleSubframeTransform()
                    if (abs(sampled.dxNorm - camTransform.dxNorm) > 0.0001f ||
                        abs(sampled.dyNorm - camTransform.dyNorm) > 0.0001f ||
                        abs(sampled.scaleX - camTransform.scaleX) > 0.001f ||
                        abs(sampled.scaleY - camTransform.scaleY) > 0.001f
                    ) {
                        camTransform = sampled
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
                                    val captureWallNanos = System.nanoTime()
                                    val sensorTsMs = imageProxy.imageInfo.timestamp / 1_000_000L
                                    val ratio = oriented.width.toFloat() / oriented.height.toFloat()
                                    if (abs(ratio - previewAspectRatio) > 0.03f) {
                                        mainExecutor.execute {
                                            if (!disposed) previewAspectRatio = ratio
                                        }
                                    }
                                    onReportFrameTimestamp(sensorTsMs)
                                    onScanFrameSynced(oriented, sensorTsMs, captureWallNanos)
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
                                    transformOrigin = TransformOrigin(camTransform.pivotXNorm, camTransform.pivotYNorm)
                                    scaleX = camTransform.scaleX
                                    scaleY = camTransform.scaleY
                                    translationX = camTransform.dxNorm * camWidthPx
                                    translationY = camTransform.dyNorm * camHeightPx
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
    isLiveVideoRecorderActive: Boolean = false,
    hasCameraPermission: Boolean = false,
    cameraPermissionDenied: Boolean = false,
    liveRecorderOverlayBitmap: Bitmap? = null,
    liveRecorderRegionsCount: Int = 0,
    isExpandedScreen: Boolean,
    onPickVideo: () -> Unit,
    onRecordVideo: () -> Unit,
    onDismissCameraPermissionWarning: () -> Unit = {},
    onRequestCameraPermission: () -> Unit = {},
    onFallbackSystemVideoCapture: () -> Unit = {},
    onVideoRecordedFile: (java.io.File) -> Unit = {},
    onCloseVideoRecorder: () -> Unit = {},
    onScanLiveRecorderFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> bmp.recycle() },
    canScanLiveRecorderFrame: () -> Boolean = { true },
    onResetLiveRecorderTracking: () -> Unit = {},
    onSampleLiveRecorderSubframeTransform: () -> SharedSubframeMotionDelta = { SharedSubframeMotionDelta() },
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
    onShowTrackingIndicatorChange: (Boolean) -> Unit = {},
    canScanLiveVideoFrame: () -> Boolean = { true },
    onSampleLiveVideoSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportLiveVideoFrameTimestamp: (Long) -> Unit = {},
    onScanLiveVideoFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanLiveVideoFrame(bmp) },
    onSampleLiveVideoSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleLiveVideoSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    },
    onReportLiveCameraAudioHint: (AudioGenderHint) -> Unit = {},
    onReportLiveVideoAudioHint: (AudioGenderHint) -> Unit = {}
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
                    Icon(
                        imageVector = if (isLiveVideoRecorderActive) Icons.Rounded.Close else Icons.Rounded.CameraAlt,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(if (isLiveVideoRecorderActive) "إغلاق التصوير" else "تصوير فيديو")
                }
            }

            if (isLiveVideoRecorderActive && hasCameraPermission) {
                LiveVideoRecorderBox(
                    overlayBitmap = liveRecorderOverlayBitmap,
                    regionsCount = liveRecorderRegionsCount,
                    canScanFrame = canScanLiveRecorderFrame,
                    onScanFrameSynced = onScanLiveRecorderFrameSynced,
                    onResetTracking = onResetLiveRecorderTracking,
                    onSampleSubframeTransform = onSampleLiveRecorderSubframeTransform,
                    onAudioHintUpdate = onReportLiveCameraAudioHint,
                    onVideoRecordedFile = onVideoRecordedFile,
                    onFallbackSystemCapture = onFallbackSystemVideoCapture,
                    onClose = onCloseVideoRecorder
                )
            } else {
                if (cameraPermissionDenied) {
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("video_camera_permission_denied_card"),
                        shape = RoundedCornerShape(20.dp),
                        color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f),
                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.tertiary.copy(alpha = 0.35f))
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Text(
                                text = "إذن الكاميرا مطلوب لتصوير الفيديو بالتمويه الفوري",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold
                            )
                            Text(
                                text = "تُعالَج الإطارات محلياً بالذاكرة لتطبيق الضبابية بسلاسة أثناء التصوير وبعده دون حفظ ملفات في المعرض إلا عند التصدير.",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                Button(
                                    onClick = onRequestCameraPermission,
                                    shape = RoundedCornerShape(14.dp),
                                    modifier = Modifier.minimumInteractiveComponentSize()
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
                                trackedRegionsCount = liveVideoRegions.size,
                                scanIntervalMs = PersonMotionTracker.TARGET_FRAME_INTERVAL_MS,
                                maxCaptureSide = com.example.ai.PersonDetectorEngine.FAST_SCAN_MAX_SIDE_PX,
                                canScanFrame = canScanLiveVideoFrame,
                                onScanFrame = onScanLiveVideoFrame,
                                onScanFrameSynced = onScanLiveVideoFrameSynced,
                                onResetTracking = onResetLiveVideoTracking,
                                onSampleSubframeDelta = onSampleLiveVideoSubframeDelta,
                                onSampleSubframeTransform = onSampleLiveVideoSubframeTransform,
                                onReportFrameTimestamp = onReportLiveVideoFrameTimestamp,
                                onAudioHintUpdate = onReportLiveVideoAudioHint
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
                        onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                        showTrackingIndicator = settings.showTrackingIndicator,
                        onShowTrackingIndicatorChange = onShowTrackingIndicatorChange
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
                    onAiAutoBlurStrengthChange = onAiAutoBlurStrengthChange,
                    showTrackingIndicator = settings.showTrackingIndicator,
                    onShowTrackingIndicatorChange = onShowTrackingIndicatorChange
                )
            }
        }
    }
}

@Composable
private fun LiveVideoRecorderBox(
    overlayBitmap: Bitmap?,
    regionsCount: Int,
    canScanFrame: () -> Boolean,
    onScanFrameSynced: (Bitmap, Long, Long) -> Unit,
    onResetTracking: () -> Unit,
    onSampleSubframeTransform: () -> SharedSubframeMotionDelta,
    onAudioHintUpdate: (AudioGenderHint) -> Unit = {},
    onVideoRecordedFile: (java.io.File) -> Unit,
    onFallbackSystemCapture: () -> Unit,
    onClose: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var lensFacing by remember { mutableIntStateOf(CameraSelector.LENS_FACING_FRONT) }
    var isRecording by remember { mutableStateOf(false) }
    var isFinalizing by remember { mutableStateOf(false) }
    var handedOffCompletedFile by remember { mutableStateOf(false) }
    var elapsedSec by remember { mutableIntStateOf(0) }
    var previewAspectRatio by remember { mutableFloatStateOf(3f / 4f) }
    var cameraError by remember { mutableStateOf<String?>(null) }
    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }
    var boxWidthPx by remember { mutableIntStateOf(0) }
    var boxHeightPx by remember { mutableIntStateOf(0) }
    var recorderTransform by remember { mutableStateOf(SharedSubframeMotionDelta()) }
    var activeMicHint by remember { mutableStateOf(AudioGenderHint.NONE) }
    var hasMicPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val liveAudioVad = remember(context) { LiveAudioVadHintSource(context) }
    val micPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasMicPermission = granted
        if (granted) {
            liveAudioVad.start()
        }
    }

    LaunchedEffect(Unit) {
        if (hasMicPermission) {
            liveAudioVad.start()
        } else {
            runCatching { micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO) }
        }
    }

    LaunchedEffect(hasMicPermission) {
        if (!hasMicPermission) {
            activeMicHint = AudioGenderHint.NONE
            onAudioHintUpdate(AudioGenderHint.NONE)
            return@LaunchedEffect
        }
        liveAudioVad.start()
        while (isActive) {
            val h = liveAudioVad.currentHint()
            if (h != activeMicHint) {
                activeMicHint = h
                onAudioHintUpdate(h)
            }
            delay(180L)
        }
    }

    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val scanExecutor = remember { Executors.newSingleThreadExecutor() }
    val pendingScanBusy = remember { java.util.concurrent.atomic.AtomicBoolean(false) }
    val pendingScanFrame = remember { java.util.concurrent.atomic.AtomicReference<Triple<Bitmap, Long, Long>?>(null) }
    val recorder = remember(context) {
        InAppVideoRecorder(context) {
            ContextCompat.getMainExecutor(context).execute {
                isRecording = false
                isFinalizing = false
                cameraError = "تعذر بدء مسجل الفيديو الداخلي على هذا الجهاز."
            }
        }
    }

    val latestOverlay by rememberUpdatedState(overlayBitmap)
    val latestIsRecording by rememberUpdatedState(isRecording && !isFinalizing)
    val hasActiveOverlay = overlayBitmap != null && !overlayBitmap.isRecycled

    LaunchedEffect(isRecording) {
        if (!isRecording) {
            elapsedSec = 0
            return@LaunchedEffect
        }
        val startedMs = System.nanoTime() / 1_000_000L
        while (isActive && isRecording) {
            elapsedSec = (((System.nanoTime() / 1_000_000L) - startedMs) / 1000L).toInt().coerceAtLeast(0)
            delay(250L)
        }
    }

    LaunchedEffect(hasActiveOverlay) {
        if (!hasActiveOverlay) {
            recorderTransform = SharedSubframeMotionDelta()
            return@LaunchedEffect
        }
        while (isActive) {
            withFrameNanos {
                val activeOverlay = latestOverlay
                if (activeOverlay == null || activeOverlay.isRecycled) {
                    if (recorderTransform.dxNorm != 0f || recorderTransform.dyNorm != 0f) {
                        recorderTransform = SharedSubframeMotionDelta()
                    }
                } else {
                    val sampled = onSampleSubframeTransform()
                    if (abs(sampled.dxNorm - recorderTransform.dxNorm) > 0.0001f ||
                        abs(sampled.dyNorm - recorderTransform.dyNorm) > 0.0001f ||
                        abs(sampled.scaleX - recorderTransform.scaleX) > 0.001f ||
                        abs(sampled.scaleY - recorderTransform.scaleY) > 0.001f
                    ) {
                        recorderTransform = sampled
                    }
                }
            }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            liveAudioVad.stop()
            onAudioHintUpdate(AudioGenderHint.NONE)
            if (handedOffCompletedFile) {
                Log.d("GhaddVideo", "Recorder disposed after valid handoff — preserving MP4 file")
                recorder.releaseAfterHandoff()
            } else {
                recorder.abortAndRelease()
            }
            pendingScanFrame.getAndSet(null)?.first?.let { if (!it.isRecycled) it.recycle() }
            scanExecutor.shutdownNow()
            analysisExecutor.shutdownNow()
            onResetTracking()
        }
    }

    DisposableEffect(previewViewRef, lensFacing, lifecycleOwner) {
        val pv = previewViewRef
        if (pv == null) {
            onDispose {}
        } else {
            var disposed = false
            var boundProvider: ProcessCameraProvider? = null
            val providerFuture = runCatching { ProcessCameraProvider.getInstance(context) }.getOrNull()
            if (providerFuture == null) {
                cameraError = "تعذر تهيئة الكاميرا لتصوير الفيديو المباشر."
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
                        } else if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                            CameraSelector.LENS_FACING_BACK
                        } else {
                            CameraSelector.LENS_FACING_FRONT
                        }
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
                                if (disposed) return@setAnalyzer
                                val recordingNow = latestIsRecording
                                val shouldScan = canScanFrame()
                                if (!recordingNow && !shouldScan) return@setAnalyzer

                                val captureWallNanos = System.nanoTime()
                                val sensorTsNs = imageProxy.imageInfo.timestamp.takeIf { it > 0L } ?: captureWallNanos
                                val sensorTsMs = sensorTsNs / 1_000_000L
                                val rawBmp = imageProxy.toBitmap()
                                val rotation = imageProxy.imageInfo.rotationDegrees
                                val isFront = actualLensFacing == CameraSelector.LENS_FACING_FRONT
                                val oriented = if (rotation != 0 || isFront) {
                                    val matrix = Matrix().apply {
                                        if (rotation != 0) postRotate(rotation.toFloat())
                                        if (isFront) {
                                            val cx = if (rotation == 90 || rotation == 270) rawBmp.height * 0.5f else rawBmp.width * 0.5f
                                            val cy = if (rotation == 90 || rotation == 270) rawBmp.width * 0.5f else rawBmp.height * 0.5f
                                            postScale(-1f, 1f, cx, cy)
                                        }
                                    }
                                    Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true)
                                        .also { if (it !== rawBmp) rawBmp.recycle() }
                                } else {
                                    rawBmp
                                }
                                if (oriented.width > 0 && oriented.height > 0) {
                                    val ratio = oriented.width.toFloat() / oriented.height.toFloat()
                                    if (abs(ratio - previewAspectRatio) > 0.03f) {
                                        mainExecutor.execute {
                                            if (!disposed) previewAspectRatio = ratio
                                        }
                                    }
                                    if (recordingNow) {
                                        // Record the exact merged frame (camera + clean locked blur overlay)
                                        // on the decoupled encoder thread so analysis never stalls recording.
                                        val activeOverlaySnapshot = latestOverlay?.takeUnless { it.isRecycled }
                                        recorder.submitFrame(
                                            cameraFrame = oriented,
                                            overlayBitmap = activeOverlaySnapshot,
                                            frameTimestampNs = sensorTsNs
                                        )
                                    }
                                    if (shouldScan) {
                                        // Strict Drop-Oldest dispatch onto dedicated scanExecutor so
                                        // CameraX analysisExecutor keeps feeding smooth 30fps frames to recorder.
                                        val old = pendingScanFrame.getAndSet(Triple(oriented, sensorTsMs, captureWallNanos))
                                        old?.first?.let { if (!it.isRecycled) it.recycle() }
                                        if (pendingScanBusy.compareAndSet(false, true)) {
                                            runCatching {
                                                scanExecutor.execute {
                                                    try {
                                                        while (!disposed) {
                                                            val item = pendingScanFrame.getAndSet(null) ?: break
                                                            if (!item.first.isRecycled) {
                                                                onScanFrameSynced(item.first, item.second, item.third)
                                                            }
                                                        }
                                                    } catch (_: Throwable) {
                                                        // Keep scan loop alive on transient frame errors
                                                    } finally {
                                                        pendingScanBusy.set(false)
                                                    }
                                                }
                                            }.onFailure { pendingScanBusy.set(false) }
                                        }
                                    } else {
                                        oriented.recycle()
                                    }
                                } else {
                                    oriented.recycle()
                                }
                            } catch (_: Throwable) {
                                // Ignore transient conversion failure without breaking capture
                            } finally {
                                imageProxy.close()
                            }
                        }

                        val group = UseCaseGroup.Builder().apply {
                            pv.viewPort?.let { setViewPort(it) }
                            addUseCase(preview)
                            addUseCase(imageAnalysis)
                        }.build()
                        cameraProvider.bindToLifecycle(lifecycleOwner, selector, group)
                        cameraError = null
                    } catch (_: Throwable) {
                        cameraError = "الكاميرا غير متاحة أو قيد الاستخدام حالياً."
                    }
                }, mainExecutor)

                onDispose {
                    disposed = true
                    runCatching { boundProvider?.unbindAll() }
                }
            }
        }
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("live_video_recorder_card"),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (cameraError != null) {
                InfoBannerCard(
                    title = "تصوير الفيديو المباشر",
                    body = cameraError.orEmpty(),
                    icon = Icons.Rounded.Videocam,
                    isWarning = true
                )
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Button(
                        onClick = onFallbackSystemCapture,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.minimumInteractiveComponentSize()
                    ) {
                        Text("استخدام كاميرا النظام")
                    }
                    OutlinedButton(
                        onClick = onClose,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.minimumInteractiveComponentSize()
                    ) {
                        Text("إغلاق")
                    }
                }
            } else {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(previewAspectRatio.coerceIn(0.56f, 1.6f))
                        .clip(RoundedCornerShape(18.dp))
                        .background(Color.Black)
                        .onSizeChanged {
                            boxWidthPx = it.width
                            boxHeightPx = it.height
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
                        update = { pv -> previewViewRef = pv },
                        modifier = Modifier.fillMaxSize()
                    )

                    if (overlayBitmap != null && !overlayBitmap.isRecycled) {
                        Image(
                            bitmap = overlayBitmap.asImageBitmap(),
                            contentDescription = "طبقة ضبابية فورية أثناء تصوير الفيديو",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .graphicsLayer {
                                    transformOrigin = TransformOrigin(recorderTransform.pivotXNorm, recorderTransform.pivotYNorm)
                                    scaleX = recorderTransform.scaleX
                                    scaleY = recorderTransform.scaleY
                                    translationX = recorderTransform.dxNorm * boxWidthPx
                                    translationY = recorderTransform.dyNorm * boxHeightPx
                                }
                        )
                    }

                    val timerFormatted = String.format(
                        Locale.US,
                        "%02d:%02d",
                        elapsedSec / 60,
                        elapsedSec % 60
                    )
                    Surface(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(10.dp),
                        shape = RoundedCornerShape(50),
                        color = if (isRecording) {
                            Color(0xFFB71C1C).copy(alpha = 0.85f)
                        } else {
                            Color.Black.copy(alpha = 0.65f)
                        }
                    ) {
                        Text(
                            text = if (isRecording) {
                                "جارٍ التصوير $timerFormatted • ملامح: $regionsCount"
                            } else {
                                "تمويه مباشر للتصوير • ملامح: $regionsCount"
                            },
                            color = Color.White,
                            style = MaterialTheme.typography.labelSmall,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                        )
                    }

                    val micLabel = activeMicHint.arabicStatusLabel()
                    if (micLabel.isNotBlank()) {
                        Surface(
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(10.dp)
                                .testTag("live_recorder_audio_hint_badge"),
                            shape = RoundedCornerShape(50),
                            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.88f)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.GraphicEq,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                    modifier = Modifier.size(14.dp)
                                )
                                Text(
                                    text = micLabel,
                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    style = MaterialTheme.typography.labelSmall
                                )
                            }
                        }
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
                                if (!isRecording && !isFinalizing) {
                                    onResetTracking()
                                    lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                                        CameraSelector.LENS_FACING_BACK
                                    } else {
                                        CameraSelector.LENS_FACING_FRONT
                                    }
                                }
                            },
                            enabled = !isRecording && !isFinalizing,
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("flip_video_camera_button")
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Cameraswitch,
                                contentDescription = "تبديل الكاميرا"
                            )
                        }

                        Button(
                            onClick = {
                                if (isFinalizing) return@Button
                                if (!isRecording) {
                                    if (recorder.start()) {
                                        isRecording = true
                                    } else {
                                        onFallbackSystemCapture()
                                    }
                                } else {
                                    isRecording = false
                                    isFinalizing = true
                                    val mainExecutor = ContextCompat.getMainExecutor(context)
                                    recorder.stop { file ->
                                        mainExecutor.execute {
                                            isFinalizing = false
                                            if (file != null && file.exists() && file.length() > 1024L) {
                                                handedOffCompletedFile = true
                                                Log.d(
                                                    "GhaddVideo",
                                                    "Passing finalized recording to preview: path=${file.absolutePath} bytes=${file.length()} canRead=${file.canRead()}"
                                                )
                                                onVideoRecordedFile(file)
                                            } else {
                                                Log.e(
                                                    "GhaddVideo",
                                                    "Recorder stop returned invalid file: file=${file?.absolutePath} exists=${file?.exists()} bytes=${file?.length()}"
                                                )
                                                cameraError = "لم يُحفظ مقطع صالح أو ظهرت إطارات سوداء؛ جرّب التصوير لمدة أطول قليلاً."
                                            }
                                        }
                                    }
                                }
                            },
                            enabled = !isFinalizing,
                            shape = RoundedCornerShape(50),
                            colors = if (isRecording) {
                                ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)
                            } else {
                                ButtonDefaults.buttonColors()
                            },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("toggle_video_recording_button")
                        ) {
                            Icon(
                                imageVector = if (isRecording) Icons.Rounded.Stop else Icons.Rounded.Videocam,
                                contentDescription = if (isRecording) "إيقاف التصوير" else "بدء التصوير",
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                when {
                                    isFinalizing -> "جارٍ التجهيز..."
                                    isRecording -> "إيقاف وإنهاء"
                                    else -> "بدء التصوير"
                                }
                            )
                        }

                        FilledTonalIconButton(
                            onClick = {
                                recorder.abortAndRelease()
                                onClose()
                            },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("close_video_recorder_button")
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Close,
                                contentDescription = "إغلاق التصوير"
                            )
                        }
                    }
                }
            }

            PrivacyBadgePill(
                text = "تمويه متزامن مع زمن الإطار بالذاكرة • لا يُحفظ في المعرض إلا عند اختيارك التصدير",
                modifier = Modifier.testTag("in_memory_only_badge")
            )
        }
    }
}

@Composable
private fun LiveTrackedVideoPreviewBox(
    uri: Uri,
    liveTrackingEnabled: Boolean,
    overlayBitmap: Bitmap?,
    trackedRegionsCount: Int = 0,
    scanIntervalMs: Long,
    maxCaptureSide: Int = 512,
    canScanFrame: () -> Boolean,
    onScanFrame: (Bitmap) -> Unit,
    onResetTracking: () -> Unit,
    onSampleSubframeDelta: () -> Pair<Float, Float> = { 0f to 0f },
    onReportFrameTimestamp: (Long) -> Unit = {},
    onAudioHintUpdate: (AudioGenderHint) -> Unit = {},
    onScanFrameSynced: (Bitmap, Long, Long) -> Unit = { bmp, _, _ -> onScanFrame(bmp) },
    onSampleSubframeTransform: () -> SharedSubframeMotionDelta = {
        val (dx, dy) = onSampleSubframeDelta()
        SharedSubframeMotionDelta(dxNorm = dx, dyNorm = dy)
    }
) {
    val context = LocalContext.current
    var isPlaying by remember(uri) { mutableStateOf(true) }
    var textureViewRef by remember { mutableStateOf<TextureView?>(null) }
    var boxWidthPx by remember { mutableIntStateOf(0) }
    var boxHeightPx by remember { mutableIntStateOf(0) }
    var videoAspectRatio by remember(uri) { mutableFloatStateOf(4f / 3f) }
    var lastCapturedMediaTsMs by remember(uri) { mutableLongStateOf(-1L) }
    var subframeTransform by remember { mutableStateOf(SharedSubframeMotionDelta()) }

    // Playback health recovery & multi-step source fallback:
    // 0: Original URI in ExoPlayer
    // 1: Re-open via FileProvider URI (if file://) or fresh ExoPlayer
    // 2: MediaMetadataRetriever in-memory frame playback + live tracking fallback
    var retryNonce by remember(uri) { mutableIntStateOf(0) }
    var useFileProviderFallback by remember(uri) { mutableStateOf(false) }
    var useRetrieverFallback by remember(uri) { mutableStateOf(false) }
    var retrieverFrameBitmap by remember(uri) { mutableStateOf<Bitmap?>(null) }
    var hasRetriedPlayer by remember(uri) { mutableStateOf(false) }
    var firstFrameRendered by remember(uri, retryNonce) { mutableStateOf(false) }
    var consecutiveBlackFrames by remember(uri, retryNonce) { mutableIntStateOf(0) }
    var playerErrorMessage by remember(uri, retryNonce) { mutableStateOf<String?>(null) }
    var playbackErrorUiText by remember(uri) { mutableStateOf<String?>(null) }
    var videoWidthPx by remember(uri) { mutableIntStateOf(0) }
    var videoHeightPx by remember(uri) { mutableIntStateOf(0) }
    var videoRotationDeg by remember(uri) { mutableIntStateOf(0) }
    var waitStartMs by remember(uri, retryNonce) { mutableLongStateOf(System.nanoTime() / 1_000_000L) }
    var activeAudioHint by remember(uri) { mutableStateOf(AudioGenderHint.NONE) }
    var surfaceReadyTick by remember { mutableIntStateOf(0) }

    val effectiveUri = remember(uri, useFileProviderFallback) {
        if (useFileProviderFallback && uri.scheme == "file" && !uri.path.isNullOrBlank()) {
            val f = File(uri.path!!)
            if (f.exists() && f.length() > 0L) {
                runCatching {
                    com.example.ai.MediaStorageHelper.createShareFileUri(context, f)
                }.getOrElse { uri }
            } else {
                uri
            }
        } else {
            uri
        }
    }

    // Immediate source validation + Logcat diagnosis + first-frame instant tracking bootstrap
    val videoAudioExtractor = remember(context) { VideoAudioHintExtractor(context) }
    LaunchedEffect(uri) {
        val rawPath = uri.path
        val localFile = if (uri.scheme == "file" && !rawPath.isNullOrBlank()) File(rawPath) else null
        val diag = InAppVideoRecorder.diagnoseLocalVideoSource(
            uriString = uri.toString(),
            fileExists = localFile?.exists() ?: true,
            canRead = localFile?.canRead() ?: true,
            sizeBytes = localFile?.length() ?: 2048L
        )
        if (diag != null) {
            Log.e("GhaddVideo", "Invalid video source uri=$uri reason=$diag path=$rawPath exists=${localFile?.exists()} bytes=${localFile?.length()}")
            playbackErrorUiText = "تعذّر فتح مصدر الفيديو: $diag"
        } else {
            Log.d("GhaddVideo", "Opening valid video source uri=$uri scheme=${uri.scheme} exists=${localFile?.exists()} bytes=${localFile?.length()}")
            // Kick off immediate first-frame scan via MediaMetadataRetriever so trackedRegionsCount populates right away
            if (liveTrackingEnabled) {
                val bootstrap = withContext(Dispatchers.IO) {
                    val mmr = MediaMetadataRetriever()
                    try {
                        if (localFile != null && localFile.exists()) {
                            mmr.setDataSource(localFile.absolutePath)
                        } else {
                            mmr.setDataSource(context, uri)
                        }
                        val w = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
                        val h = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
                        val rot = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
                        val frame = mmr.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                            ?: mmr.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST)
                        Triple(Triple(w, h, rot), frame, null as String?)
                    } catch (t: Throwable) {
                        Triple(Triple(0, 0, 0), null, t.message ?: t.javaClass.simpleName)
                    } finally {
                        runCatching { mmr.release() }
                    }
                }
                val (dims, firstBmp, mmrErr) = bootstrap
                if (dims.first > 0 && dims.second > 0) {
                    videoWidthPx = dims.first
                    videoHeightPx = dims.second
                    videoRotationDeg = dims.third
                    val effW = if (dims.third == 90 || dims.third == 270) dims.second else dims.first
                    val effH = if (dims.third == 90 || dims.third == 270) dims.first else dims.second
                    videoAspectRatio = (effW.toFloat() / effH.coerceAtLeast(1).toFloat()).coerceIn(0.56f, 1.85f)
                }
                if (firstBmp != null && !firstBmp.isRecycled) {
                    Log.d("GhaddVideo", "Bootstrap first frame decoded ok (${firstBmp.width}x${firstBmp.height}, rot=${dims.third}) -> immediate scan")
                    val scaled = com.example.ai.MediaStorageHelper.scaleBitmapIfNeeded(firstBmp, maxCaptureSide)
                    if (scaled !== firstBmp && !firstBmp.isRecycled) firstBmp.recycle()
                    onReportFrameTimestamp(0L)
                    onScanFrameSynced(scaled, 0L, System.nanoTime())
                } else if (mmrErr != null) {
                    Log.w("GhaddVideo", "Bootstrap first-frame MMR decode warning: $mmrErr uri=$uri")
                }
            }
        }
    }

    DisposableEffect(uri) {
        onResetTracking()
        videoAudioExtractor.startForUri(uri)
        onDispose {
            videoAudioExtractor.stop()
            onAudioHintUpdate(AudioGenderHint.NONE)
            retrieverFrameBitmap?.takeIf { !it.isRecycled }?.recycle()
            retrieverFrameBitmap = null
        }
    }

    val latestVideoOverlay by rememberUpdatedState(overlayBitmap)
    val latestTrackedCount by rememberUpdatedState(trackedRegionsCount)
    val hasActiveVideoOverlay = overlayBitmap != null && !overlayBitmap.isRecycled
    LaunchedEffect(liveTrackingEnabled, isPlaying, hasActiveVideoOverlay) {
        if (!liveTrackingEnabled || !hasActiveVideoOverlay) {
            subframeTransform = SharedSubframeMotionDelta()
            return@LaunchedEffect
        }
        if (!isPlaying) {
            return@LaunchedEffect
        }
        while (isActive) {
            withFrameNanos {
                val activeOverlay = latestVideoOverlay
                if (activeOverlay == null || activeOverlay.isRecycled) {
                    if (subframeTransform.dxNorm != 0f || subframeTransform.dyNorm != 0f) {
                        subframeTransform = SharedSubframeMotionDelta()
                    }
                } else {
                    val sampled = onSampleSubframeTransform()
                    if (abs(sampled.dxNorm - subframeTransform.dxNorm) > 0.0001f ||
                        abs(sampled.dyNorm - subframeTransform.dyNorm) > 0.0001f ||
                        abs(sampled.scaleX - subframeTransform.scaleX) > 0.001f ||
                        abs(sampled.scaleY - subframeTransform.scaleY) > 0.001f
                    ) {
                        subframeTransform = sampled
                    }
                }
            }
        }
    }

    // Only build ExoPlayer when NOT in MediaMetadataRetriever fallback mode and source is valid
    val exoPlayer = remember(effectiveUri, retryNonce, useRetrieverFallback) {
        if (useRetrieverFallback) {
            null
        } else {
            Log.d("GhaddVideo", "Creating ExoPlayer uri=$effectiveUri retry=$retryNonce fileProvider=$useFileProviderFallback")
            ExoPlayer.Builder(context).build().apply {
                setMediaItem(MediaItem.fromUri(effectiveUri))
                repeatMode = ExoPlayer.REPEAT_MODE_ALL
                prepare()
                playWhenReady = true
            }
        }
    }

    // Always bind the active TextureView whenever uri/exoPlayer/surface changes
    LaunchedEffect(exoPlayer, textureViewRef, surfaceReadyTick, retryNonce) {
        val player = exoPlayer ?: return@LaunchedEffect
        val tv = textureViewRef ?: return@LaunchedEffect
        runCatching {
            player.clearVideoTextureView(tv)
            player.setVideoTextureView(tv)
            if (isPlaying && !player.isPlaying) {
                player.play()
            }
            Log.d("GhaddVideo", "Bound TextureView (${tv.width}x${tv.height}, avail=${tv.isAvailable}) to ExoPlayer retry=$retryNonce")
        }.onFailure { err ->
            Log.e("GhaddVideo", "Failed to bind TextureView: ${err.message}", err)
        }
    }

    DisposableEffect(exoPlayer) {
        val player = exoPlayer ?: return@DisposableEffect onDispose {}
        val listener = object : androidx.media3.common.Player.Listener {
            override fun onVideoSizeChanged(videoSize: VideoSize) {
                if (videoSize.width > 0 && videoSize.height > 0) {
                    videoWidthPx = videoSize.width
                    videoHeightPx = videoSize.height
                    @Suppress("DEPRECATION")
                    val rot = videoSize.unappliedRotationDegrees
                    videoRotationDeg = rot
                    val aspect = (videoSize.width.toFloat() * videoSize.pixelWidthHeightRatio) /
                        videoSize.height.toFloat()
                    videoAspectRatio = aspect.coerceIn(0.56f, 1.85f)
                    Log.d("GhaddVideo", "Video size ready: ${videoSize.width}x${videoSize.height} rot=$rot aspect=$videoAspectRatio")
                }
            }

            override fun onRenderedFirstFrame() {
                firstFrameRendered = true
                consecutiveBlackFrames = 0
                playbackErrorUiText = null
                playerErrorMessage = null
                Log.d("GhaddVideo", "First video frame rendered (${videoWidthPx}x${videoHeightPx}, rot=$videoRotationDeg)")
            }

            override fun onPlayerError(error: PlaybackException) {
                val rootCause = generateSequence<Throwable>(error) { it.cause }.lastOrNull()
                val causeDetail = rootCause?.let { "${it.javaClass.simpleName}: ${it.message}" } ?: error.errorCodeName
                val msg = "${error.message ?: error.errorCodeName} ($causeDetail)"
                playerErrorMessage = msg
                Log.e("GhaddVideo", "ExoPlayer error code=${error.errorCodeName} uri=$effectiveUri detail=$msg", error)
            }

            override fun onPositionDiscontinuity(
                oldPosition: androidx.media3.common.Player.PositionInfo,
                newPosition: androidx.media3.common.Player.PositionInfo,
                reason: Int
            ) {
                if (reason == androidx.media3.common.Player.DISCONTINUITY_REASON_SEEK ||
                    reason == androidx.media3.common.Player.DISCONTINUITY_REASON_AUTO_TRANSITION ||
                    reason == androidx.media3.common.Player.DISCONTINUITY_REASON_REMOVE
                ) {
                    lastCapturedMediaTsMs = -1L
                    onResetTracking()
                }
            }

            override fun onPlaybackStateChanged(playbackState: Int) {
                if (playbackState == androidx.media3.common.Player.STATE_ENDED ||
                    playbackState == androidx.media3.common.Player.STATE_IDLE
                ) {
                    lastCapturedMediaTsMs = -1L
                    onResetTracking()
                }
            }
        }
        player.addListener(listener)
        onDispose {
            val tv = textureViewRef
            player.removeListener(listener)
            if (tv != null) {
                runCatching { player.clearVideoTextureView(tv) }
            }
            player.release()
        }
    }

    // Health watchdog: Step 1 -> reopen with FileProvider URI; Step 2 -> MediaMetadataRetriever fallback
    LaunchedEffect(exoPlayer, isPlaying, retryNonce, firstFrameRendered, consecutiveBlackFrames, playerErrorMessage, useRetrieverFallback) {
        if (useRetrieverFallback) return@LaunchedEffect
        while (isActive) {
            val elapsedMs = (System.nanoTime() / 1_000_000L) - waitStartMs
            val action = VideoPlaybackHealthGuard.evaluate(
                firstFrameRendered = firstFrameRendered,
                elapsedWaitingMs = if (isPlaying) elapsedMs else 0L,
                consecutiveBlackFrames = consecutiveBlackFrames,
                hasRetried = hasRetriedPlayer,
                playerError = playerErrorMessage
            )
            when (action) {
                VideoPlaybackHealthAction.RETRY -> {
                    Log.w(
                        "GhaddVideo",
                        "Triggering ExoPlayer FileProvider/reopen recovery: firstFrame=$firstFrameRendered blackFrames=$consecutiveBlackFrames tracked=$latestTrackedCount err=$playerErrorMessage"
                    )
                    hasRetriedPlayer = true
                    useFileProviderFallback = (uri.scheme == "file")
                    consecutiveBlackFrames = 0
                    lastCapturedMediaTsMs = -1L
                    retryNonce++
                    return@LaunchedEffect
                }
                VideoPlaybackHealthAction.ERROR -> {
                    Log.w(
                        "GhaddVideo",
                        "Switching to MediaMetadataRetriever in-memory playback fallback after ExoPlayer error: err=$playerErrorMessage uri=$uri"
                    )
                    useRetrieverFallback = true
                    return@LaunchedEffect
                }
                VideoPlaybackHealthAction.OK -> Unit
            }
            delay(350L)
        }
    }

    // MediaMetadataRetriever in-memory frame playback & tracking fallback (survives ExoPlayer Source errors)
    LaunchedEffect(useRetrieverFallback, uri, isPlaying, liveTrackingEnabled, maxCaptureSide) {
        if (!useRetrieverFallback) return@LaunchedEffect
        val localFile = if (uri.scheme == "file" && !uri.path.isNullOrBlank()) File(uri.path!!) else null
        withContext(Dispatchers.IO) {
            val mmr = MediaMetadataRetriever()
            try {
                if (localFile != null && localFile.exists()) {
                    mmr.setDataSource(localFile.absolutePath)
                } else {
                    mmr.setDataSource(context, uri)
                }
                val durationMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull()?.coerceAtLeast(1000L) ?: 1000L
                val w = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 640
                val h = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 480
                val rot = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
                withContext(Dispatchers.Main) {
                    videoWidthPx = w
                    videoHeightPx = h
                    videoRotationDeg = rot
                    val effW = if (rot == 90 || rot == 270) h else w
                    val effH = if (rot == 90 || rot == 270) w else h
                    videoAspectRatio = (effW.toFloat() / effH.coerceAtLeast(1).toFloat()).coerceIn(0.56f, 1.85f)
                    playbackErrorUiText = null
                }
                var cursorMs = 0L
                val stepMs = 100L
                var decodedAny = false
                while (isActive) {
                    if (isPlaying) {
                        val bmp = runCatching {
                            mmr.getFrameAtTime(cursorMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                                ?: mmr.getFrameAtTime(cursorMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                        }.getOrNull()
                        if (bmp != null && !bmp.isRecycled) {
                            decodedAny = true
                            val audioHint = videoAudioExtractor.hintAt(cursorMs)
                            withContext(Dispatchers.Main) {
                                val old = retrieverFrameBitmap
                                retrieverFrameBitmap = bmp
                                if (old != null && old !== bmp && !old.isRecycled) old.recycle()
                                if (audioHint != activeAudioHint) {
                                    activeAudioHint = audioHint
                                    onAudioHintUpdate(audioHint)
                                }
                            }
                            if (liveTrackingEnabled && canScanFrame()) {
                                val scanCopy = com.example.ai.MediaStorageHelper.scaleBitmapIfNeeded(
                                    bmp.copy(Bitmap.Config.ARGB_8888, false),
                                    maxCaptureSide
                                )
                                onReportFrameTimestamp(cursorMs)
                                onScanFrameSynced(scanCopy, cursorMs, System.nanoTime())
                            }
                        } else if (!decodedAny) {
                            Log.e("GhaddVideo", "MMR fallback could not decode frame at ${cursorMs}ms uri=$uri")
                            withContext(Dispatchers.Main) {
                                playbackErrorUiText = "تعذّر عرض إطارات الفيديو (${playerErrorMessage ?: "فشل فك الترميز"})."
                            }
                            break
                        }
                        cursorMs = (cursorMs + stepMs) % durationMs
                    }
                    delay(stepMs)
                }
            } catch (t: Throwable) {
                Log.e("GhaddVideo", "MMR fallback failed: ${t.message} uri=$uri path=${localFile?.absolutePath} exists=${localFile?.exists()} bytes=${localFile?.length()}", t)
                val diag = InAppVideoRecorder.diagnoseLocalVideoSource(
                    uriString = uri.toString(),
                    fileExists = localFile?.exists() ?: true,
                    canRead = localFile?.canRead() ?: true,
                    sizeBytes = localFile?.length() ?: 0L
                ) ?: t.message ?: "خطأ قراءة/فك ترميز"
                withContext(Dispatchers.Main) {
                    playbackErrorUiText = "تعذّر عرض إطارات الفيديو ($diag)."
                }
            } finally {
                runCatching { mmr.release() }
            }
        }
    }

    LaunchedEffect(exoPlayer, liveTrackingEnabled, isPlaying, textureViewRef, scanIntervalMs, maxCaptureSide, retryNonce, useRetrieverFallback) {
        if (useRetrieverFallback) return@LaunchedEffect
        val player = exoPlayer ?: return@LaunchedEffect
        val tv = textureViewRef ?: return@LaunchedEffect
        var zeroLogCounter = 0
        while (isActive && liveTrackingEnabled && isPlaying) {
            var submitted = false
            if (tv.isAvailable && tv.width > 0 && tv.height > 0 && canScanFrame()) {
                val frameTimestampMs = runCatching { player.currentPosition.coerceAtLeast(0L) }.getOrDefault(-1L)
                // Query non-blocking background audio gender hint synced to media timestamp
                val audioHint = videoAudioExtractor.hintAt(frameTimestampMs)
                if (audioHint != activeAudioHint) {
                    activeAudioHint = audioHint
                    onAudioHintUpdate(audioHint)
                }

                val sameFrameStalled = frameTimestampMs >= 0L &&
                    frameTimestampMs == lastCapturedMediaTsMs &&
                    latestVideoOverlay != null
                if (!sameFrameStalled) {
                    val rawW = tv.width.coerceAtLeast(360)
                    val rawH = tv.height.coerceAtLeast(240)
                    val capScale = (maxCaptureSide.toFloat() / maxOf(rawW, rawH).toFloat()).coerceAtMost(1f)
                    val capW = (rawW * capScale).roundToInt().coerceAtLeast(288)
                    val capH = (rawH * capScale).roundToInt().coerceAtLeast(200)
                    val captureWallNanos = System.nanoTime()
                    val frame = runCatching { tv.getBitmap(capW, capH) }.getOrNull()
                    if (frame != null) {
                        val px = IntArray(frame.width * frame.height)
                        frame.getPixels(px, 0, frame.width, 0, 0, frame.width, frame.height)
                        val isVisible = InAppVideoRecorder.hasVisibleFrameContent(px, frame.width, frame.height)
                        if (!isVisible) {
                            consecutiveBlackFrames++
                            zeroLogCounter++
                            if (zeroLogCounter % 5 == 1) {
                                Log.w(
                                    "GhaddVideo",
                                    "Sampled black frame #$consecutiveBlackFrames size=${frame.width}x${frame.height} video=${videoWidthPx}x${videoHeightPx} rot=$videoRotationDeg ts=${frameTimestampMs}ms tracked=$latestTrackedCount"
                                )
                            }
                            frame.recycle()
                        } else {
                            consecutiveBlackFrames = 0
                            firstFrameRendered = true
                            playbackErrorUiText = null
                            if (latestTrackedCount == 0) {
                                zeroLogCounter++
                                if (zeroLogCounter % 15 == 1) {
                                    Log.d(
                                        "GhaddVideo",
                                        "Visible frame ${frame.width}x${frame.height} (rot=$videoRotationDeg) ts=${frameTimestampMs}ms tracked=0 audio=${audioHint.type}"
                                    )
                                }
                            } else {
                                zeroLogCounter = 0
                            }
                            if (frameTimestampMs >= 0L) {
                                lastCapturedMediaTsMs = frameTimestampMs
                                onReportFrameTimestamp(frameTimestampMs)
                            }
                            onScanFrameSynced(frame, frameTimestampMs, captureWallNanos)
                            submitted = true
                        }
                    }
                }
            }
            delay(if (submitted) PersonMotionTracker.TARGET_FRAME_INTERVAL_MS else 8L)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(videoAspectRatio)
            .clip(RoundedCornerShape(16.dp))
            .background(Color.Black)
            .onSizeChanged {
                boxWidthPx = it.width
                boxHeightPx = it.height
            }
    ) {
        if (useRetrieverFallback) {
            val fallbackBmp = retrieverFrameBitmap
            if (fallbackBmp != null && !fallbackBmp.isRecycled) {
                Image(
                    bitmap = fallbackBmp.asImageBitmap(),
                    contentDescription = "معاينة الفيديو عبر القارئ الاحتياطي",
                    contentScale = ContentScale.FillBounds,
                    modifier = Modifier.fillMaxSize()
                )
            }
        } else {
            AndroidView(
                factory = { ctx ->
                    TextureView(ctx).also { tv ->
                        tv.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                                lastCapturedMediaTsMs = -1L
                                surfaceReadyTick++
                            }

                            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
                                lastCapturedMediaTsMs = -1L
                                surfaceReadyTick++
                            }

                            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean = true

                            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
                        }
                        textureViewRef = tv
                        exoPlayer?.let { p -> runCatching { p.setVideoTextureView(tv) } }
                    }
                },
                update = { tv ->
                    if (textureViewRef !== tv) {
                        textureViewRef = tv
                    }
                    if (tv.isAvailable) {
                        exoPlayer?.let { p -> runCatching { p.setVideoTextureView(tv) } }
                    }
                },
                modifier = Modifier.fillMaxSize()
            )
        }

        if (liveTrackingEnabled && overlayBitmap != null && !overlayBitmap.isRecycled && playbackErrorUiText == null) {
            Image(
                bitmap = overlayBitmap.asImageBitmap(),
                contentDescription = "تمويه ملامح الأشخاص المتتبعين",
                contentScale = ContentScale.FillBounds,
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        transformOrigin = TransformOrigin(subframeTransform.pivotXNorm, subframeTransform.pivotYNorm)
                        scaleX = subframeTransform.scaleX
                        scaleY = subframeTransform.scaleY
                        translationX = subframeTransform.dxNorm * boxWidthPx
                        translationY = subframeTransform.dyNorm * boxHeightPx
                    }
            )
        }

        val audioBadgeLabel = activeAudioHint.arabicStatusLabel()
        if (audioBadgeLabel.isNotBlank() && playbackErrorUiText == null) {
            Surface(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(8.dp)
                    .testTag("video_audio_hint_badge"),
                shape = RoundedCornerShape(50),
                color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.88f)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.GraphicEq,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.size(14.dp)
                    )
                    Text(
                        text = audioBadgeLabel,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                        style = MaterialTheme.typography.labelSmall
                    )
                }
            }
        }

        val errorUi = playbackErrorUiText
        if (errorUi != null) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.88f))
                    .padding(16.dp)
                    .testTag("video_playback_error_overlay"),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(
                    text = errorUi,
                    color = Color.White,
                    style = MaterialTheme.typography.bodySmall,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(10.dp))
                FilledTonalButton(
                    onClick = {
                        hasRetriedPlayer = false
                        useFileProviderFallback = false
                        useRetrieverFallback = false
                        playbackErrorUiText = null
                        playerErrorMessage = null
                        consecutiveBlackFrames = 0
                        lastCapturedMediaTsMs = -1L
                        onResetTracking()
                        retryNonce++
                    },
                    modifier = Modifier
                        .minimumInteractiveComponentSize()
                        .testTag("retry_video_preview_button")
                ) {
                    Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("إعادة المحاولة")
                }
            }
        } else {
            FilledTonalIconButton(
                onClick = {
                    exoPlayer?.let { p ->
                        if (isPlaying) p.pause() else p.play()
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
}
