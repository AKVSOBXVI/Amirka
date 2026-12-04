package com.example.ui

import android.app.Activity
import android.app.Application
import android.graphics.Bitmap
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.ads.AdConsentUiState
import com.example.ads.AdMobManager
import com.example.ai.BlurRenderer
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.MediaStorageHelper
import com.example.ai.PersonDetectorEngine
import com.example.ai.PersonMotionTracker
import com.example.ai.SceneChangeType
import com.example.ai.VideoProcessor
import com.example.data.AccountRepository
import com.example.data.LocalAccountRepository
import com.example.data.ProtectedAppsRepository
import com.example.data.SettingsRepository
import com.example.domain.model.AccountUiState
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.ImageStudioState
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ProcessingStats
import com.example.domain.model.ProtectedAppEntry
import com.example.domain.model.ScreenShieldStatus
import com.example.domain.model.ThemePreference
import com.example.domain.model.UserAccountProfile
import com.example.domain.model.VideoStudioState
import com.example.service.ScreenShieldService
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class GhaddViewModel(
    application: Application,
    private val currentUserId: String = LocalAccountRepository.LOCAL_USER_ID,
    private val accountRepository: AccountRepository = LocalAccountRepository(),
    private val adMobManager: AdMobManager = AdMobManager(application.applicationContext),
    private val fallbackAccountProfile: UserAccountProfile? = LocalAccountRepository.defaultProfile()
) : AndroidViewModel(application) {

    private val appContext = application.applicationContext
    private val settingsRepo = SettingsRepository(appContext)
    private val protectedAppsRepo = ProtectedAppsRepository(appContext)
    private val detector = PersonDetectorEngine(appContext)

    val settings: StateFlow<AppSettings> = settingsRepo.settingsFlow.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5000),
        initialValue = AppSettings()
    )

    val stats: StateFlow<ProcessingStats> = settingsRepo.statsFlow.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5000),
        initialValue = ProcessingStats()
    )

    val accountState: StateFlow<AccountUiState> = accountRepository
        .observeAccount(currentUserId)
        .map<_, AccountUiState> { profile ->
            val resolved = profile ?: fallbackAccountProfile
            if (resolved != null) {
                AccountUiState.Ready(resolved)
            } else {
                AccountUiState.Loading
            }
        }
        .catch { e ->
            if (e is CancellationException) throw e
            val fallback = fallbackAccountProfile
            if (fallback != null) {
                emit(AccountUiState.Ready(fallback))
            } else {
                emit(AccountUiState.Error("تعذر تحميل بيانات الحساب."))
            }
        }
        .stateIn(
            scope = viewModelScope,
            started = SharingStarted.WhileSubscribed(5000),
            initialValue = fallbackAccountProfile?.let { AccountUiState.Ready(it) } ?: AccountUiState.Loading
        )

    val adConsentState: StateFlow<AdConsentUiState> = adMobManager.consentState

    val shieldStatus: StateFlow<ScreenShieldStatus> = ScreenShieldService.status

    private val _imageStudioState = MutableStateFlow<ImageStudioState>(ImageStudioState.Empty)
    val imageStudioState: StateFlow<ImageStudioState> = _imageStudioState.asStateFlow()

    private val _videoStudioState = MutableStateFlow<VideoStudioState>(VideoStudioState.Empty)
    val videoStudioState: StateFlow<VideoStudioState> = _videoStudioState.asStateFlow()

    private val _browserRegions = MutableStateFlow<List<RectF>>(emptyList())
    val browserRegions: StateFlow<List<RectF>> = _browserRegions.asStateFlow()

    private val _browserIsScanning = MutableStateFlow(false)
    val browserIsScanning: StateFlow<Boolean> = _browserIsScanning.asStateFlow()

    private val _browserStatsText = MutableStateFlow("تصفح مجاني بلا حدود • جاهز للفحص المحلي")
    val browserStatsText: StateFlow<String> = _browserStatsText.asStateFlow()

    private val _browserOverlayBitmap = MutableStateFlow<Bitmap?>(null)
    val browserOverlayBitmap: StateFlow<Bitmap?> = _browserOverlayBitmap.asStateFlow()

    private val _protectedApps = MutableStateFlow<List<ProtectedAppEntry>>(emptyList())
    val protectedApps: StateFlow<List<ProtectedAppEntry>> = _protectedApps.asStateFlow()

    private val _uiMessages = MutableSharedFlow<String>(extraBufferCapacity = 4)
    val uiMessages = _uiMessages.asSharedFlow()

    init {
        viewModelScope.launch {
            settingsRepo.settingsFlow
                .map { it.enabledProtectedApps }
                .distinctUntilChanged()
                .collectLatest { enabledIds ->
                    _protectedApps.value = protectedAppsRepo.loadApps(enabledIds)
                }
        }

        viewModelScope.launch {
            settingsRepo.settingsFlow
                .map { it.nonPersonalizedAdsOnly }
                .distinctUntilChanged()
                .collectLatest { nonPersonalized ->
                    adMobManager.setNonPersonalizedAdsOnly(nonPersonalized)
                }
        }

        viewModelScope.launch {
            ScreenShieldService.status.collect { status ->
                adMobManager.onProtectionActiveChanged(status is ScreenShieldStatus.Active)
            }
        }
    }

    fun setNonPersonalizedAdsOnly(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateNonPersonalizedAdsOnly(enabled)
        }
    }

    fun openAdPrivacyOptions(activity: Activity) {
        adMobManager.showPrivacyOptionsForm(activity) { errorMsg ->
            if (errorMsg != null) {
                _uiMessages.tryEmit(errorMsg)
            } else {
                _uiMessages.tryEmit("تم تحديث تفضيلات خصوصية الإعلانات.")
            }
        }
    }

    /**
     * Stops protection immediately with zero delay or ad dependency,
     * then shows a preloaded interstitial ad strictly AFTER stop if one is ready.
     */
    fun stopShieldAndShowAdIfReady(activity: Activity?) {
        ScreenShieldService.stop(appContext)
        adMobManager.showInterstitialAfterStopIfReady(
            activity = activity,
            isProtectionStillActive = false
        )
    }

    fun refreshProtectedApps() {
        viewModelScope.launch {
            _protectedApps.value = protectedAppsRepo.loadApps(settings.value.enabledProtectedApps)
        }
    }

    fun toggleProtectedApp(appId: String, enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.setProtectedAppEnabled(appId, enabled)
        }
    }

    fun getAppIcon(packageName: String): Drawable? = protectedAppsRepo.loadAppIcon(packageName)

    fun launchProtectedApp(packageName: String) {
        val launched = protectedAppsRepo.launchInstalledApp(packageName)
        if (!launched) {
            _uiMessages.tryEmit("تعذر فتح التطبيق المختار.")
        }
    }

    fun showInfoMessage(message: String) {
        _uiMessages.tryEmit(message)
    }

    private var currentImageJob: Job? = null
    private var currentVideoJob: Job? = null
    private var currentBrowserScanJob: Job? = null

    private var cachedSourceBitmap: Bitmap? = null
    private var cachedDetection: DetectionMaskResult? = null
    private var cachedSourceUri: String? = null
    private var cachedTargetUsed: BlurTarget? = null

    fun setBlurStyle(style: BlurStyle) {
        viewModelScope.launch {
            settingsRepo.updateBlurStyle(style)
            rerenderCurrentImageIfReady(style = style)
        }
    }

    fun setBlurTarget(target: BlurTarget) {
        viewModelScope.launch {
            settingsRepo.updateBlurTarget(target)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(target = target, personFilter = settings.value.personFilter)
            }
        }
    }

    fun setPersonFilter(filter: PersonFilter) {
        viewModelScope.launch {
            settingsRepo.updatePersonFilter(filter)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(target = settings.value.blurTarget, personFilter = filter)
            }
        }
    }

    fun setBlurIntensity(intensity: Float) {
        viewModelScope.launch {
            settingsRepo.updateBlurIntensity(intensity)
            rerenderCurrentImageIfReady(intensity = intensity)
        }
    }

    fun setPowerProfile(profile: PowerProfile) {
        viewModelScope.launch {
            settingsRepo.updatePowerProfile(profile)
        }
    }

    fun setThemePreference(pref: ThemePreference) {
        viewModelScope.launch {
            settingsRepo.updateThemePreference(pref)
        }
    }

    fun setAutoScanBrowser(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateAutoScanBrowser(enabled)
            if (!enabled) {
                _browserRegions.value = emptyList()
                _browserStatsText.value = "الفحص التلقائي متوقف (التصفح مجاني دائماً)"
            }
        }
    }

    fun loadAndBlurImage(uri: Uri) {
        currentImageJob?.cancel()
        currentImageJob = viewModelScope.launch {
            _imageStudioState.value = ImageStudioState.Loading
            try {
                val activeSettings = settings.value
                val decoded = MediaStorageHelper.decodeScaledBitmap(
                    context = appContext,
                    uri = uri,
                    maxDimension = activeSettings.powerProfile.maxImageDimension
                )
                if (decoded == null) {
                    _imageStudioState.value = ImageStudioState.Error("تعذر قراءة الصورة المختارة.")
                    return@launch
                }

                val detection = detector.detect(
                    bitmap = decoded,
                    target = activeSettings.blurTarget,
                    powerProfile = activeSettings.powerProfile,
                    streamMode = false,
                    personFilter = activeSettings.personFilter
                )

                val blurred = withContext(Dispatchers.Default) {
                    BlurRenderer.renderBlurredBitmap(
                        source = decoded,
                        detection = detection,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity
                    )
                }

                cachedSourceBitmap = decoded
                cachedDetection = detection
                cachedSourceUri = uri.toString()
                cachedTargetUsed = activeSettings.blurTarget

                _imageStudioState.value = ImageStudioState.Ready(
                    sourceUriString = uri.toString(),
                    originalBitmap = decoded,
                    blurredBitmap = blurred,
                    detection = detection,
                    savedSuccessfully = false
                )

                if (detection.hasDetectedPeople) {
                    settingsRepo.recordPhotoProtected(
                        maxOf(detection.detectedFacesCount, if (detection.personCoveragePercent > 0) 1 else 0)
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _imageStudioState.value = ImageStudioState.Error(
                    "حدث خطأ أثناء معالجة الصورة محلياً."
                )
            }
        }
    }

    private suspend fun reprocessImageWithSettings(target: BlurTarget, personFilter: PersonFilter) {
        val src = cachedSourceBitmap ?: return
        val uri = cachedSourceUri ?: return
        val activeSettings = settings.value
        val detection = detector.detect(
            bitmap = src,
            target = target,
            powerProfile = activeSettings.powerProfile,
            streamMode = false,
            personFilter = personFilter
        )
        val blurred = withContext(Dispatchers.Default) {
            BlurRenderer.renderBlurredBitmap(
                source = src,
                detection = detection,
                style = activeSettings.blurStyle,
                target = target,
                intensity = activeSettings.blurIntensity
            )
        }
        cachedDetection = detection
        cachedTargetUsed = target
        _imageStudioState.value = ImageStudioState.Ready(
            sourceUriString = uri,
            originalBitmap = src,
            blurredBitmap = blurred,
            detection = detection,
            savedSuccessfully = false
        )
    }

    private suspend fun rerenderCurrentImageIfReady(
        style: BlurStyle = settings.value.blurStyle,
        intensity: Float = settings.value.blurIntensity
    ) {
        val current = _imageStudioState.value as? ImageStudioState.Ready ?: return
        val target = cachedTargetUsed ?: settings.value.blurTarget
        val blurred = withContext(Dispatchers.Default) {
            BlurRenderer.renderBlurredBitmap(
                source = current.originalBitmap,
                detection = current.detection,
                style = style,
                target = target,
                intensity = intensity
            )
        }
        _imageStudioState.value = current.copy(
            blurredBitmap = blurred,
            savedSuccessfully = false
        )
    }

    fun saveProcessedImage() {
        val current = _imageStudioState.value as? ImageStudioState.Ready ?: return
        viewModelScope.launch {
            val savedUri = MediaStorageHelper.saveImageToGallery(appContext, current.blurredBitmap)
            if (savedUri != null) {
                _imageStudioState.value = current.copy(savedSuccessfully = true)
                _uiMessages.tryEmit("تم حفظ الصورة المموّهة في المعرض بنجاح.")
            } else {
                _uiMessages.tryEmit("تعذر حفظ الصورة في المعرض.")
            }
        }
    }

    suspend fun createShareImageUri(): Uri? {
        val current = _imageStudioState.value as? ImageStudioState.Ready ?: return null
        return MediaStorageHelper.createShareImageUri(appContext, current.blurredBitmap)
    }

    fun selectVideo(uri: Uri) {
        currentVideoJob?.cancel()
        viewModelScope.launch {
            try {
                val info = VideoProcessor.extractMetadata(appContext, uri)
                _videoStudioState.value = VideoStudioState.Selected(
                    sourceUriString = uri.toString(),
                    durationMs = info.durationMs,
                    width = info.width,
                    height = info.height
                )
            } catch (e: Exception) {
                _videoStudioState.value = VideoStudioState.Error("تعذر قراءة بيانات الفيديو المختار.")
            }
        }
    }

    fun startVideoBlurring() {
        val currentUriString = when (val state = _videoStudioState.value) {
            is VideoStudioState.Selected -> state.sourceUriString
            is VideoStudioState.Completed -> state.sourceUriString
            is VideoStudioState.Error -> state.sourceUriString
            else -> null
        } ?: return

        val uri = Uri.parse(currentUriString)
        currentVideoJob?.cancel()
        currentVideoJob = viewModelScope.launch {
            val activeSettings = settings.value
            _videoStudioState.value = VideoStudioState.Processing(
                sourceUriString = currentUriString,
                progress = 0f,
                currentFrame = 0,
                totalFrames = 1,
                detectedPeopleFrames = 0
            )
            try {
                val result = VideoProcessor.processAndBlurVideo(
                    context = appContext,
                    sourceUri = uri,
                    settings = activeSettings,
                    detector = detector
                ) { progress, currentFrame, totalFrames, detectedFrames ->
                    _videoStudioState.value = VideoStudioState.Processing(
                        sourceUriString = currentUriString,
                        progress = progress,
                        currentFrame = currentFrame,
                        totalFrames = totalFrames,
                        detectedPeopleFrames = detectedFrames
                    )
                }

                _videoStudioState.value = VideoStudioState.Completed(
                    sourceUriString = currentUriString,
                    outputFilePath = result.outputFile.absolutePath,
                    durationMs = result.durationMs,
                    detectedPeopleFrames = result.detectedPeopleFrames,
                    totalFrames = result.totalFrames,
                    savedToGallery = false
                )

                settingsRepo.recordVideoProtected(result.detectedPeopleFrames)
                _uiMessages.tryEmit("اكتملت معالجة الفيديو محلياً بنجاح.")
            } catch (e: CancellationException) {
                val meta = runCatching { VideoProcessor.extractMetadata(appContext, uri) }.getOrNull()
                if (meta != null) {
                    _videoStudioState.value = VideoStudioState.Selected(
                        sourceUriString = currentUriString,
                        durationMs = meta.durationMs,
                        width = meta.width,
                        height = meta.height
                    )
                } else {
                    _videoStudioState.value = VideoStudioState.Empty
                }
                _uiMessages.tryEmit("تم إلغاء معالجة الفيديو.")
            } catch (e: Exception) {
                _videoStudioState.value = VideoStudioState.Error(
                    messageAr = "تعذر إتمام ترميز الفيديو على هذا الجهاز. جرّب تقليل الدقة في وضع توفير البطارية.",
                    sourceUriString = currentUriString
                )
            }
        }
    }

    fun cancelVideoProcessing() {
        currentVideoJob?.cancel()
    }

    fun saveProcessedVideo() {
        val completed = _videoStudioState.value as? VideoStudioState.Completed ?: return
        viewModelScope.launch {
            val saved = MediaStorageHelper.saveVideoToGallery(appContext, File(completed.outputFilePath))
            if (saved != null) {
                _videoStudioState.value = completed.copy(savedToGallery = true)
                _uiMessages.tryEmit("تم حفظ الفيديو في مجلد الأفلام بنجاح.")
            } else {
                _uiMessages.tryEmit("تعذر حفظ الفيديو في المعرض.")
            }
        }
    }

    fun getShareVideoUri(): Uri? {
        val completed = _videoStudioState.value as? VideoStudioState.Completed ?: return null
        val file = File(completed.outputFilePath)
        return if (file.exists()) MediaStorageHelper.createShareFileUri(appContext, file) else null
    }

    private val _liveVideoRegions = MutableStateFlow<List<RectF>>(emptyList())
    val liveVideoRegions: StateFlow<List<RectF>> = _liveVideoRegions.asStateFlow()

    private val _liveVideoOverlayBitmap = MutableStateFlow<Bitmap?>(null)
    val liveVideoOverlayBitmap: StateFlow<Bitmap?> = _liveVideoOverlayBitmap.asStateFlow()

    private var isLiveVideoScanning = false
    private val liveVideoTracker = PersonMotionTracker(maxMissedFrames = 10, holdGracePeriodMs = 1000L)
    private val liveVideoSceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
    private val browserTracker = PersonMotionTracker(maxMissedFrames = 10, holdGracePeriodMs = 1000L)
    private val browserSceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 2.0f, sceneCutThreshold = 42.0f)

    fun resetLiveVideoTracking() {
        liveVideoTracker.reset()
        liveVideoSceneAnalyzer.reset()
        _liveVideoRegions.value = emptyList()
        _liveVideoOverlayBitmap.value = null
    }

    fun scanLiveVideoFrame(frameBitmap: Bitmap) {
        if (isLiveVideoScanning) {
            frameBitmap.recycle()
            return
        }
        isLiveVideoScanning = true
        viewModelScope.launch {
            try {
                val sceneChange = liveVideoSceneAnalyzer.analyze(frameBitmap)
                if (sceneChange == SceneChangeType.STATIC && _liveVideoOverlayBitmap.value != null) {
                    return@launch
                }

                val activeSettings = settings.value
                val hadOverlay = _liveVideoOverlayBitmap.value != null
                val result = detector.detect(
                    bitmap = frameBitmap,
                    target = activeSettings.blurTarget,
                    powerProfile = activeSettings.powerProfile,
                    streamMode = true,
                    personFilter = activeSettings.personFilter,
                    silhouetteFallbackWhenNoFaces = hadOverlay
                )

                val normalized = mutableListOf<RectF>()
                if (activeSettings.blurTarget == BlurTarget.FULL_PERSON ||
                    activeSettings.blurTarget == BlurTarget.PERSONS_AND_FACES
                ) {
                    normalized.addAll(
                        PersonMotionTracker.extractNormalizedPersonBlobs(
                            maskBitmap = result.maskBitmap,
                            padRatio = 0.20f
                        )
                    )
                }
                if (activeSettings.blurTarget != BlurTarget.FULL_PERSON || result.maskBitmap == null) {
                    if (result.faceBounds.isNotEmpty()) {
                        for (face in result.faceBounds) {
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            normalized.add(
                                RectF(
                                    ((face.left - padW) / frameBitmap.width).coerceIn(0f, 1f),
                                    ((face.top - padTop) / frameBitmap.height).coerceIn(0f, 1f),
                                    ((face.right + padW) / frameBitmap.width).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / frameBitmap.height).coerceIn(0f, 1f)
                                )
                            )
                        }
                    } else if (activeSettings.blurTarget == BlurTarget.FULL_FACE && hadOverlay && result.maskBitmap != null) {
                        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(
                            maskBitmap = result.maskBitmap,
                            padRatio = 0.16f
                        )
                        for (blob in blobs) {
                            val isCloseUpOrBust = blob.height() <= blob.width() * 1.55f
                            val headHeight = if (isCloseUpOrBust) {
                                minOf(blob.height() * 0.78f, blob.width() * 1.25f)
                            } else {
                                minOf(blob.height() * 0.40f, blob.width() * 1.20f)
                            }
                            normalized.add(
                                RectF(
                                    blob.left,
                                    blob.top,
                                    blob.right,
                                    (blob.top + headHeight).coerceIn(blob.top + 0.04f, blob.bottom)
                                )
                            )
                        }
                    }
                }
                if (sceneChange == SceneChangeType.SCENE_CUT && normalized.isNotEmpty()) {
                    liveVideoTracker.reset()
                }
                val tracked = liveVideoTracker.update(normalized)
                val predicted = tracked.map { it.predictedBounds(leadScale = 0.65f, padRatio = 0.16f) }

                val overlay = withContext(Dispatchers.Default) {
                    BlurRenderer.renderSelectiveOverlayOnly(
                        source = frameBitmap,
                        detection = result,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity,
                        trackedNormalizedRegions = predicted
                    )
                }
                result.maskBitmap?.recycle()
                _liveVideoRegions.value = predicted
                _liveVideoOverlayBitmap.value = overlay
            } finally {
                frameBitmap.recycle()
                isLiveVideoScanning = false
            }
        }
    }

    fun scanBrowserSnapshot(snapshotBitmap: Bitmap, viewWidth: Int, viewHeight: Int) {
        if (_browserIsScanning.value) {
            snapshotBitmap.recycle()
            return
        }
        currentBrowserScanJob?.cancel()
        currentBrowserScanJob = viewModelScope.launch {
            _browserIsScanning.value = true
            try {
                val sceneChange = browserSceneAnalyzer.analyze(snapshotBitmap)
                if (sceneChange == SceneChangeType.STATIC && _browserOverlayBitmap.value != null) {
                    return@launch
                }

                val activeSettings = settings.value
                val result = detector.detect(
                    bitmap = snapshotBitmap,
                    target = activeSettings.blurTarget,
                    powerProfile = activeSettings.powerProfile,
                    streamMode = true,
                    personFilter = activeSettings.personFilter
                )
                if (sceneChange == SceneChangeType.SCENE_CUT) {
                    browserTracker.reset()
                }

                val normalized = mutableListOf<RectF>()
                if (activeSettings.blurTarget != BlurTarget.FULL_PERSON || result.maskBitmap == null) {
                    for (face in result.faceBounds) {
                        val padW = face.width() * 0.22f
                        val padTop = face.height() * 0.34f
                        val padBottom = face.height() * 0.20f
                        normalized.add(
                            RectF(
                                ((face.left - padW) / snapshotBitmap.width).coerceIn(0f, 1f),
                                ((face.top - padTop) / snapshotBitmap.height).coerceIn(0f, 1f),
                                ((face.right + padW) / snapshotBitmap.width).coerceIn(0f, 1f),
                                ((face.bottom + padBottom) / snapshotBitmap.height).coerceIn(0f, 1f)
                            )
                        )
                    }
                }
                if ((activeSettings.blurTarget == BlurTarget.FULL_PERSON ||
                        activeSettings.blurTarget == BlurTarget.PERSONS_AND_FACES) &&
                    result.maskBitmap != null
                ) {
                    normalized.addAll(
                        PersonMotionTracker.extractNormalizedPersonBlobs(
                            maskBitmap = result.maskBitmap,
                            padRatio = 0.20f
                        )
                    )
                }
                val tracked = browserTracker.update(normalized)
                val predictedNorm = tracked.map { it.predictedBounds(leadScale = 0.45f, padRatio = 0.14f) }
                val rects = predictedNorm.map { pred ->
                    RectF(
                        pred.left * viewWidth,
                        pred.top * viewHeight,
                        pred.right * viewWidth,
                        pred.bottom * viewHeight
                    )
                }

                val overlay = withContext(Dispatchers.Default) {
                    BlurRenderer.renderSelectiveOverlayOnly(
                        source = snapshotBitmap,
                        detection = result,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity,
                        trackedNormalizedRegions = predictedNorm
                    )
                }
                result.maskBitmap?.recycle()
                _browserRegions.value = rects
                _browserOverlayBitmap.value = overlay
                if (rects.isNotEmpty()) {
                    settingsRepo.recordBrowserScanProtected(rects.size)
                }
                _browserStatsText.value = if (rects.isEmpty()) {
                    "تصفح مجاني بلا حدود • لا أشخاص في العرض (${result.processingTimeMs} مللي ثانية)"
                } else {
                    "تصفح مجاني • تم تمويه ${rects.size} منطقة (${result.processingTimeMs} مللي ثانية)"
                }
            } finally {
                snapshotBitmap.recycle()
                _browserIsScanning.value = false
            }
        }
    }

    fun clearBrowserOverlays() {
        browserTracker.reset()
        browserSceneAnalyzer.reset()
        _browserRegions.value = emptyList()
        _browserOverlayBitmap.value = null
        _browserStatsText.value = "تصفح مجاني بلا حدود • جاهز للفحص المحلي"
    }

    override fun onCleared() {
        super.onCleared()
        detector.close()
    }

    companion object {
        fun factory(
            application: Application,
            userId: String = LocalAccountRepository.LOCAL_USER_ID,
            accountRepository: AccountRepository = LocalAccountRepository(),
            adMobManager: AdMobManager = AdMobManager(application.applicationContext),
            fallbackAccountProfile: UserAccountProfile? = LocalAccountRepository.defaultProfile()
        ): ViewModelProvider.Factory = object : ViewModelProvider.Factory {
            @Suppress("UNCHECKED_CAST")
            override fun <T : ViewModel> create(modelClass: Class<T>): T {
                return GhaddViewModel(
                    application = application,
                    currentUserId = userId,
                    accountRepository = accountRepository,
                    adMobManager = adMobManager,
                    fallbackAccountProfile = fallbackAccountProfile
                ) as T
            }
        }
    }
}
