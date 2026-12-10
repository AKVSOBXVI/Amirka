package com.example.ui.screens

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.RectF
import android.net.Uri
import android.view.TextureView
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material.icons.rounded.VisibilityOff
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
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.example.R
import com.example.ai.MediaStorageHelper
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
import kotlinx.coroutines.launch
import java.io.File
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
    isExpandedScreen: Boolean,
    onImageSelected: (Uri) -> Unit,
    onSaveImage: () -> Unit,
    onCreateShareImageUri: suspend () -> Uri?,
    onVideoSelected: (Uri) -> Unit,
    onScanLiveVideoFrame: (Bitmap) -> Unit,
    onResetLiveVideoTracking: () -> Unit,
    onStartVideoBlur: () -> Unit,
    onCancelVideoBlur: () -> Unit,
    onSaveVideo: () -> Unit,
    onGetShareVideoUri: () -> Uri?,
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
    canScanLiveVideoFrame: () -> Boolean = { true },
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var pendingCameraUri by remember { mutableStateOf<Uri?>(null) }

    val imagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) onImageSelected(uri)
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicture()
    ) { success ->
        if (success) {
            pendingCameraUri?.let(onImageSelected)
        }
    }

    val videoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) onVideoSelected(uri)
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
                    onClick = { onModeChange(StudioMode.VIDEO) },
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
                        onPickPhoto = {
                            runCatching {
                                imagePicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            }
                        },
                        onTakePhoto = {
                            runCatching {
                                val captureUri = MediaStorageHelper.createCameraCaptureUri(context)
                                pendingCameraUri = captureUri
                                cameraLauncher.launch(captureUri)
                            }
                        },
                        onSaveImage = onSaveImage,
                        onShareImage = {
                            scope.launch {
                                val shareUri = onCreateShareImageUri() ?: return@launch
                                runCatching {
                                    val intent = Intent(Intent.ACTION_SEND).apply {
                                        type = "image/jpeg"
                                        putExtra(Intent.EXTRA_STREAM, shareUri)
                                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                    }
                                    context.startActivity(Intent.createChooser(intent, "مشاركة الصورة المحمية"))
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
                        onBlurImageLegsChange = onBlurImageLegsChange
                    )

                    StudioMode.VIDEO -> VideoStudioContent(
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
                        onScanLiveVideoFrame = onScanLiveVideoFrame,
                        onResetLiveVideoTracking = onResetLiveVideoTracking,
                        onStartVideoBlur = onStartVideoBlur,
                        onCancelVideoBlur = onCancelVideoBlur,
                        onSaveVideo = onSaveVideo,
                        onShareVideo = {
                            val shareUri = onGetShareVideoUri() ?: return@VideoStudioContent
                            runCatching {
                                val intent = Intent(Intent.ACTION_SEND).apply {
                                    type = "video/mp4"
                                    putExtra(Intent.EXTRA_STREAM, shareUri)
                                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                }
                                context.startActivity(Intent.createChooser(intent, "مشاركة الفيديو المحمي"))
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
                        canScanLiveVideoFrame = canScanLiveVideoFrame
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
    onPickPhoto: () -> Unit,
    onTakePhoto: () -> Unit,
    onSaveImage: () -> Unit,
    onShareImage: () -> Unit,
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit,
    onAiObservationLevelChange: (AiObservationLevel) -> Unit,
    onConfidenceThresholdChange: (Float) -> Unit,
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit,
    onBlurImageHandsChange: (Boolean) -> Unit,
    onBlurImageLegsChange: (Boolean) -> Unit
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
                        onPickPhoto = onPickPhoto,
                        onTakePhoto = onTakePhoto,
                        onSaveImage = onSaveImage,
                        onShareImage = onShareImage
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
                        onBlurImageLegsChange = onBlurImageLegsChange
                    )
                }
                item {
                    InfoBannerCard(
                        title = "خصوصية كاملة دون اتصال",
                        body = "يعمل محرك الاكتشاف والتمويه على معالج جهازك مباشرة دون مغادرة الصورة لذاكرة الهاتف.",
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
                    onPickPhoto = onPickPhoto,
                    onTakePhoto = onTakePhoto,
                    onSaveImage = onSaveImage,
                    onShareImage = onShareImage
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
                    onBlurImageLegsChange = onBlurImageLegsChange
                )
            }
        }
    }
}

@Composable
private fun PhotoPreviewPane(
    imageState: ImageStudioState,
    onPickPhoto: () -> Unit,
    onTakePhoto: () -> Unit,
    onSaveImage: () -> Unit,
    onShareImage: () -> Unit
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
                onClick = onTakePhoto,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .weight(1f)
                    .minimumInteractiveComponentSize()
                    .testTag("take_photo_button")
            ) {
                Icon(Icons.Rounded.CameraAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(6.dp))
                Text(stringResource(R.string.take_photo_btn))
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
                            text = "اختر صورة للتمويه الفوري",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            textAlign = TextAlign.Center
                        )
                        Text(
                            text = "يموّه الذكاء الاصطناعي المحلي الأشخاص فقط مع إبقاء الخلفية واضحة دون مغادرة الصورة جهازك.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center
                        )
                        PrivacyBadgePill("أداة اختيار نظامية بدون أذونات تخزين")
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
                            text = "جارٍ اكتشاف الأشخاص وتطبيق التمويه محلياً...",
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
                                    text = if (showingOriginal) "الأصلية" else "محمية بالتمويه",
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
                                    "الوجوه: ${detection.detectedFacesCount}$limbSummary • تغطية الجسم: ${detection.personCoveragePercent}% • ${detection.processingTimeMs} مللي ثانية"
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

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Button(
                                onClick = onSaveImage,
                                shape = RoundedCornerShape(16.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .minimumInteractiveComponentSize()
                                    .testTag("save_photo_button")
                            ) {
                                Icon(
                                    imageVector = if (imageState.savedSuccessfully) Icons.Rounded.CheckCircle else Icons.Rounded.Download,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    if (imageState.savedSuccessfully) "تم الحفظ" else stringResource(R.string.save_result_btn)
                                )
                            }
                            FilledTonalButton(
                                onClick = onShareImage,
                                shape = RoundedCornerShape(16.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .minimumInteractiveComponentSize()
                                    .testTag("share_photo_button")
                            ) {
                                Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(stringResource(R.string.share_result_btn))
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun VideoStudioContent(
    videoState: VideoStudioState,
    settings: AppSettings,
    liveVideoRegions: List<RectF>,
    liveVideoOverlayBitmap: Bitmap?,
    isExpandedScreen: Boolean,
    onPickVideo: () -> Unit,
    onScanLiveVideoFrame: (Bitmap) -> Unit,
    onResetLiveVideoTracking: () -> Unit,
    onStartVideoBlur: () -> Unit,
    onCancelVideoBlur: () -> Unit,
    onSaveVideo: () -> Unit,
    onShareVideo: () -> Unit,
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    onGrayscaleBlurChange: (Boolean) -> Unit,
    onAiObservationLevelChange: (AiObservationLevel) -> Unit,
    onConfidenceThresholdChange: (Float) -> Unit,
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit,
    canScanLiveVideoFrame: () -> Boolean = { true }
) {
    val activeVideoContent: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(
                onClick = onPickVideo,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .minimumInteractiveComponentSize()
                    .testTag("pick_video_button")
            ) {
                Icon(Icons.Rounded.VideoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text(stringResource(R.string.pick_video_btn))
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
                                text = "تتبع وتمويه الأشخاص في الفيديو محلياً",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                                textAlign = TextAlign.Center
                            )
                            Text(
                                text = "يتتبع المحرك حركة الأشخاص إطاراً بإطار لتمويه منطقة ظهورهم فقط مع إبقاء باقي المشهد واضحاً، مع معاينة حية وتصدير MP4.",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                textAlign = TextAlign.Center
                            )
                            PrivacyBadgePill("وضع البطارية الحالي: ${settings.powerProfile.titleAr}")
                        }
                    }
                }

                is VideoStudioState.Selected -> {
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
                                        text = "تتبع وتمويه فوري أثناء التشغيل",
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
                                uri = Uri.parse(videoState.sourceUriString),
                                liveTrackingEnabled = liveTrackingEnabled,
                                overlayBitmap = liveVideoOverlayBitmap,
                                scanIntervalMs = (settings.powerProfile.shieldIntervalMs / 3L).coerceIn(20L, 48L),
                                canScanFrame = canScanLiveVideoFrame,
                                onScanFrame = onScanLiveVideoFrame,
                                onResetTracking = onResetLiveVideoTracking
                            )

                            Text(
                                text = "المدة: ${(videoState.durationMs / 1000f).roundToInt()} ثانية • الأبعاد: ${videoState.width}×${videoState.height} • المناطق المتتبعة: ${liveVideoRegions.size}",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Button(
                                onClick = onStartVideoBlur,
                                shape = RoundedCornerShape(16.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .minimumInteractiveComponentSize()
                                    .testTag("start_video_blur_button")
                            ) {
                                Icon(Icons.Rounded.AutoFixHigh, contentDescription = null)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text("تصدير فيديو مموّه نهائياً (MP4)")
                            }
                        }
                    }
                }

                is VideoStudioState.Processing -> {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(24.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerLow
                    ) {
                        Column(
                            modifier = Modifier.padding(20.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = "جارٍ تمويه الفيديو محلياً...",
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.Bold
                                )
                                Text(
                                    text = "${(videoState.progress * 100).roundToInt()}%",
                                    style = MaterialTheme.typography.titleMedium,
                                    color = MaterialTheme.colorScheme.primary,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                            LinearProgressIndicator(
                                progress = { videoState.progress },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(8.dp)
                                    .clip(RoundedCornerShape(50))
                            )
                            Text(
                                text = "الإطار ${videoState.currentFrame} من ${videoState.totalFrames} • إطارات تم رصد أشخاص فيها: ${videoState.detectedPeopleFrames}",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            OutlinedButton(
                                onClick = onCancelVideoBlur,
                                shape = RoundedCornerShape(16.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .minimumInteractiveComponentSize()
                                    .testTag("cancel_video_blur_button")
                            ) {
                                Icon(Icons.Rounded.Close, contentDescription = null)
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(stringResource(R.string.cancel_processing_btn))
                            }
                        }
                    }
                }

                is VideoStudioState.Completed -> {
                    val outputUri = remember(videoState.outputFilePath) {
                        Uri.fromFile(File(videoState.outputFilePath))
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
                            Surface(
                                shape = RoundedCornerShape(14.dp),
                                color = MaterialTheme.colorScheme.primaryContainer
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 12.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.CheckCircle,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary
                                    )
                                    Text(
                                        text = "اكتملت الحماية • تم تمويه ${videoState.detectedPeopleFrames} من أصل ${videoState.totalFrames} إطار",
                                        style = MaterialTheme.typography.labelLarge
                                    )
                                }
                            }
                            VideoPlayerBox(uri = outputUri)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                Button(
                                    onClick = onSaveVideo,
                                    shape = RoundedCornerShape(16.dp),
                                    modifier = Modifier
                                        .weight(1f)
                                        .minimumInteractiveComponentSize()
                                        .testTag("save_video_button")
                                ) {
                                    Icon(
                                        imageVector = if (videoState.savedToGallery) Icons.Rounded.CheckCircle else Icons.Rounded.Download,
                                        contentDescription = null,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(if (videoState.savedToGallery) "تم الحفظ" else stringResource(R.string.save_result_btn))
                                }
                                FilledTonalButton(
                                    onClick = onShareVideo,
                                    shape = RoundedCornerShape(16.dp),
                                    modifier = Modifier
                                        .weight(1f)
                                        .minimumInteractiveComponentSize()
                                        .testTag("share_video_button")
                                ) {
                                    Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(stringResource(R.string.share_result_btn))
                                }
                            }
                        }
                    }
                }

                is VideoStudioState.Error -> {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        InfoBannerCard(
                            title = "تعذر معالجة الفيديو",
                            body = videoState.messageAr,
                            icon = Icons.Rounded.Close,
                            isWarning = true
                        )
                        if (videoState.sourceUriString != null) {
                            OutlinedButton(
                                onClick = onStartVideoBlur,
                                shape = RoundedCornerShape(16.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .minimumInteractiveComponentSize()
                            ) {
                                Text("إعادة المحاولة")
                            }
                        }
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
                        onImmediateClearOnAbsenceChange = onImmediateClearOnAbsenceChange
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
                    onImmediateClearOnAbsenceChange = onImmediateClearOnAbsenceChange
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
    canScanFrame: () -> Boolean,
    onScanFrame: (Bitmap) -> Unit,
    onResetTracking: () -> Unit
) {
    val context = LocalContext.current
    var isPlaying by remember(uri) { mutableStateOf(true) }
    var textureViewRef by remember { mutableStateOf<TextureView?>(null) }

    LaunchedEffect(uri) {
        onResetTracking()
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
                onResetTracking()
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

    LaunchedEffect(liveTrackingEnabled, isPlaying, textureViewRef, scanIntervalMs) {
        val tv = textureViewRef ?: return@LaunchedEffect
        while (isActive && liveTrackingEnabled && isPlaying) {
            if (tv.isAvailable && tv.width > 0 && tv.height > 0 && canScanFrame()) {
                val frame = runCatching { tv.getBitmap(360, 240) }.getOrNull()
                if (frame != null) {
                    onScanFrame(frame)
                }
            }
            delay(scanIntervalMs)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(16f / 10f)
            .clip(RoundedCornerShape(16.dp))
            .background(Color.Black)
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
                contentDescription = "تمويه الأشخاص المتتبعين",
                contentScale = ContentScale.FillBounds,
                modifier = Modifier.fillMaxSize()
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

@Composable
private fun VideoPlayerBox(uri: Uri) {
    val context = LocalContext.current
    val exoPlayer = remember(uri) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(uri))
            prepare()
        }
    }

    DisposableEffect(exoPlayer) {
        onDispose {
            exoPlayer.release()
        }
    }

    AndroidView(
        factory = { ctx ->
            PlayerView(ctx).apply {
                player = exoPlayer
                useController = true
            }
        },
        update = { playerView ->
            playerView.player = exoPlayer
        },
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(16f / 10f)
            .clip(RoundedCornerShape(16.dp))
            .background(Color.Black)
    )
}
