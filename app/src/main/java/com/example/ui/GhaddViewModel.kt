package com.example.ui

import android.app.Activity
import android.app.Application
import android.graphics.Bitmap
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.ads.AdConsentUiState
import com.example.ads.AdMobManager
import com.example.ads.UnityAdsManager
import com.example.ads.UnityAdsUiState
import com.example.ads.UnityInterstitialPolicy
import com.example.ai.AudioGenderHint
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import com.example.ai.BlurRenderer
import com.example.ai.FaceMaskShape
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.HaloMotionTracker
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
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.DetectedGender
import com.example.domain.model.DetectionMaskResult
import com.example.domain.model.ImageStudioState
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ProcessingStats
import com.example.domain.model.ProtectedAppEntry
import com.example.domain.model.ScreenShieldStatus
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
import com.example.domain.model.ThemePreference
import com.example.domain.model.UserAccountProfile
import com.example.domain.model.VideoStudioState
import com.example.service.ScreenShieldService
import com.example.shared.SharedSubframeMotionDelta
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
import kotlinx.coroutines.delay
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

class GhaddViewModel(
    application: Application,
    private val currentUserId: String = LocalAccountRepository.LOCAL_USER_ID,
    private val accountRepository: AccountRepository = LocalAccountRepository(),
    private val adMobManager: AdMobManager = AdMobManager(application.applicationContext),
    private val unityAdsManager: UnityAdsManager = UnityAdsManager(application.applicationContext),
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
    val unityAdsState: StateFlow<UnityAdsUiState> = unityAdsManager.adsState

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
                    unityAdsManager.setNonPersonalizedAdsOnly(nonPersonalized)
                }
        }

        viewModelScope.launch {
            ScreenShieldService.status.collect { status ->
                val active = status is ScreenShieldStatus.Active
                adMobManager.onProtectionActiveChanged(active)
                unityAdsManager.onProtectionActiveChanged(active)
            }
        }

        viewModelScope.launch(Dispatchers.Default) {
            val initial = settings.value
            runCatching {
                detector.warmUp(initial.blurTarget, initial.powerProfile, initial.personFilter)
            }
        }
    }

    fun initializeUnityAds() {
        unityAdsManager.initialize()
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
     * يوقف الدرع فوراً دون أي تأخير، ثم يعرض الإعلان البيني الكامل (BP_Interstitial_Android)
     * فقط إذا كان جاهزاً في الخلفية ودون تعطيل التوقف أبداً عند انقطاع الإنترنت.
     */
    fun stopShieldAndShowAdIfReady(activity: Activity?) {
        ScreenShieldService.stop(appContext)
        unityAdsManager.onProtectionActiveChanged(false)
        unityAdsManager.showInterstitialIfReady(
            activity = activity,
            cooldownMs = UnityInterstitialPolicy.DEFAULT_COOLDOWN_MS
        )
    }

    /**
     * يُستدعى عند إغلاق التطبيق أو الخروج منه لعرض الإعلان البيني الكامل إن كان جاهزاً،
     * أو إتمام الخروج فوراً بسلاسة إذا لم يكن جاهزاً أو لا يوجد إنترنت.
     */
    fun exitAppWithInterstitialIfReady(
        activity: Activity?,
        onExitReady: () -> Unit
    ) {
        unityAdsManager.showInterstitialIfReady(
            activity = activity,
            cooldownMs = UnityInterstitialPolicy.DEFAULT_COOLDOWN_MS,
            onFinished = onExitReady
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

    fun setAutoTriggerProtectedApps(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateAutoTriggerProtectedApps(enabled)
        }
    }

    fun getAppIcon(packageName: String): Drawable? = protectedAppsRepo.loadAppIcon(packageName)

    fun launchProtectedApp(packageName: String) {
        val activeSettings = settings.value
        val matchingEntry = _protectedApps.value.firstOrNull { it.installedPackage == packageName }
        val shouldAutoTrigger = activeSettings.autoTriggerProtectedApps &&
            (matchingEntry == null || matchingEntry.isEnabled)

        if (shouldAutoTrigger) {
            val currentStatus = ScreenShieldService.status.value
            if (currentStatus is ScreenShieldStatus.Active && currentStatus.isPaused) {
                ScreenShieldService.togglePause(appContext)
                _uiMessages.tryEmit("تم استئناف درع غضّ البصر تلقائياً قبل فتح ${matchingEntry?.displayNameAr ?: "التطبيق"}.")
            }
        }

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
    private var cachedIsCameraCapture: Boolean = false
    private var lastSelectedVideo: VideoStudioState.Selected? = null

    private fun invalidateCompletedVideoIfNeeded() {
        val completed = _videoStudioState.value as? VideoStudioState.Completed ?: return
        runCatching { File(completed.outputFilePath).delete() }
        val selected = lastSelectedVideo?.takeIf { it.sourceUriString == completed.sourceUriString }
        _videoStudioState.value = selected ?: VideoStudioState.Selected(
            sourceUriString = completed.sourceUriString,
            durationMs = completed.durationMs,
            width = 0,
            height = 0
        )
    }

    fun setBlurStyle(style: BlurStyle) {
        viewModelScope.launch {
            settingsRepo.updateBlurStyle(style)
            rerenderCurrentImageIfReady(style = style)
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setBlurTarget(target: BlurTarget) {
        viewModelScope.launch {
            settingsRepo.updateBlurTarget(target)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(target = target, personFilter = settings.value.personFilter)
            }
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setPersonFilter(filter: PersonFilter) {
        viewModelScope.launch {
            settingsRepo.updatePersonFilter(filter)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(target = settings.value.blurTarget, personFilter = filter)
            }
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setBlurIntensity(intensity: Float) {
        viewModelScope.launch {
            settingsRepo.updateBlurIntensity(intensity, manualOverride = true)
            rerenderCurrentImageIfReady(intensity = intensity, aiAutoBlurStrength = false)
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setAiAutoBlurStrength(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateAiAutoBlurStrength(enabled)
            rerenderCurrentImageIfReady(aiAutoBlurStrength = enabled)
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setGrayscaleBlur(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateGrayscaleBlur(enabled)
            rerenderCurrentImageIfReady(grayscale = enabled)
            invalidateCompletedVideoIfNeeded()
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

    fun setAiObservationLevel(level: AiObservationLevel) {
        viewModelScope.launch {
            settingsRepo.updateAiObservationLevel(level)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(
                    target = settings.value.blurTarget,
                    personFilter = settings.value.personFilter,
                    aiObservationLevel = level
                )
            }
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setConfidenceThreshold(threshold: Float) {
        viewModelScope.launch {
            settingsRepo.updateConfidenceThreshold(threshold)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(
                    target = settings.value.blurTarget,
                    personFilter = settings.value.personFilter,
                    confidenceThreshold = threshold
                )
            }
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setImmediateClearOnAbsence(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateImmediateClearOnAbsence(enabled)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(
                    target = settings.value.blurTarget,
                    personFilter = settings.value.personFilter,
                    immediateClearOnAbsence = enabled
                )
            }
            invalidateCompletedVideoIfNeeded()
        }
    }

    fun setShowTrackingIndicator(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateShowTrackingIndicator(enabled)
        }
    }

    fun setBlurImageHands(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateBlurImageHands(enabled)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(
                    target = settings.value.blurTarget,
                    personFilter = settings.value.personFilter,
                    blurImageHands = enabled
                )
            }
        }
    }

    fun setBlurImageLegs(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepo.updateBlurImageLegs(enabled)
            val uri = cachedSourceUri
            if (_imageStudioState.value is ImageStudioState.Ready && uri != null) {
                reprocessImageWithSettings(
                    target = settings.value.blurTarget,
                    personFilter = settings.value.personFilter,
                    blurImageLegs = enabled
                )
            }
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
                    personFilter = activeSettings.personFilter,
                    silhouetteFallbackWhenNoFaces = activeSettings.blurTarget != BlurTarget.EYES_ONLY,
                    aiObservationLevel = activeSettings.aiObservationLevel,
                    confidenceThreshold = activeSettings.confidenceThreshold,
                    immediateClearOnAbsence = activeSettings.immediateClearOnAbsence,
                    blurLimbHandsArms = activeSettings.blurImageHands,
                    blurLimbLegsFeet = activeSettings.blurImageLegs,
                    facialFeaturesOnly = true
                )

                val blurred = withContext(Dispatchers.Default) {
                    BlurRenderer.renderBlurredBitmap(
                        source = decoded,
                        detection = detection,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity,
                        grayscale = activeSettings.grayscaleBlur,
                        tightFacialFeaturesOnly = true,
                        referenceGaussianStyle = true,
                        faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT,
                        aiAutoBlurStrength = activeSettings.aiAutoBlurStrength
                    )
                }

                cachedSourceBitmap = decoded
                cachedDetection = detection
                cachedSourceUri = uri.toString()
                cachedTargetUsed = activeSettings.blurTarget
                cachedIsCameraCapture = false

                _imageStudioState.value = ImageStudioState.Ready(
                    sourceUriString = uri.toString(),
                    originalBitmap = decoded,
                    blurredBitmap = blurred,
                    detection = detection,
                    savedSuccessfully = false,
                    isCameraCapture = false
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

    fun captureAndBlurCameraPhoto(capturedBitmap: Bitmap) {
        currentImageJob?.cancel()
        currentImageJob = viewModelScope.launch {
            _imageStudioState.value = ImageStudioState.Loading
            var workingBitmap: Bitmap? = null
            try {
                val activeSettings = settings.value
                val scaled = withContext(Dispatchers.Default) {
                    MediaStorageHelper.scaleBitmapIfNeeded(
                        bitmap = capturedBitmap,
                        maxDimension = activeSettings.powerProfile.maxImageDimension
                    )
                }
                if (scaled !== capturedBitmap && !capturedBitmap.isRecycled) {
                    capturedBitmap.recycle()
                }
                workingBitmap = scaled

                val detection = detector.detect(
                    bitmap = scaled,
                    target = activeSettings.blurTarget,
                    powerProfile = activeSettings.powerProfile,
                    streamMode = false,
                    personFilter = activeSettings.personFilter,
                    silhouetteFallbackWhenNoFaces = activeSettings.blurTarget != BlurTarget.EYES_ONLY,
                    aiObservationLevel = activeSettings.aiObservationLevel,
                    confidenceThreshold = activeSettings.confidenceThreshold,
                    immediateClearOnAbsence = activeSettings.immediateClearOnAbsence,
                    blurLimbHandsArms = activeSettings.blurImageHands,
                    blurLimbLegsFeet = activeSettings.blurImageLegs,
                    facialFeaturesOnly = true
                )

                val blurred = withContext(Dispatchers.Default) {
                    BlurRenderer.renderBlurredBitmap(
                        source = scaled,
                        detection = detection,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity,
                        grayscale = activeSettings.grayscaleBlur,
                        tightFacialFeaturesOnly = false,
                        referenceGaussianStyle = true,
                        faceMaskShape = FaceMaskShape.PERIPHERAL_FACE_SOFT,
                        aiAutoBlurStrength = activeSettings.aiAutoBlurStrength
                    )
                }

                val memoryKey = "memory://camera_capture_${System.currentTimeMillis()}"
                cachedSourceBitmap = scaled
                cachedDetection = detection
                cachedSourceUri = memoryKey
                cachedTargetUsed = activeSettings.blurTarget
                cachedIsCameraCapture = true

                _imageStudioState.value = ImageStudioState.Ready(
                    sourceUriString = memoryKey,
                    originalBitmap = scaled,
                    blurredBitmap = blurred,
                    detection = detection,
                    savedSuccessfully = false,
                    isCameraCapture = true
                )

                if (detection.hasDetectedPeople) {
                    settingsRepo.recordPhotoProtected(
                        maxOf(detection.detectedFacesCount, if (detection.personCoveragePercent > 0) 1 else 0)
                    )
                }
            } catch (e: CancellationException) {
                if (workingBitmap != null && workingBitmap !== cachedSourceBitmap && !workingBitmap.isRecycled) {
                    workingBitmap.recycle()
                }
                throw e
            } catch (e: Exception) {
                if (!capturedBitmap.isRecycled) capturedBitmap.recycle()
                _imageStudioState.value = ImageStudioState.Error(
                    "حدث خطأ أثناء معالجة الصورة الملتقطة في الذاكرة."
                )
            }
        }
    }

    private suspend fun reprocessImageWithSettings(
        target: BlurTarget,
        personFilter: PersonFilter,
        aiObservationLevel: AiObservationLevel = settings.value.aiObservationLevel,
        confidenceThreshold: Float = settings.value.confidenceThreshold,
        immediateClearOnAbsence: Boolean = settings.value.immediateClearOnAbsence,
        blurImageHands: Boolean = settings.value.blurImageHands,
        blurImageLegs: Boolean = settings.value.blurImageLegs
    ) {
        val src = cachedSourceBitmap ?: return
        val uri = cachedSourceUri ?: return
        val activeSettings = settings.value
        val isCameraCapture = cachedIsCameraCapture
        val faceMaskShape = if (isCameraCapture) {
            FaceMaskShape.PERIPHERAL_FACE_SOFT
        } else {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        }
        val detection = detector.detect(
            bitmap = src,
            target = target,
            powerProfile = activeSettings.powerProfile,
            streamMode = false,
            personFilter = personFilter,
            silhouetteFallbackWhenNoFaces = target != BlurTarget.EYES_ONLY,
            aiObservationLevel = aiObservationLevel,
            confidenceThreshold = confidenceThreshold,
            immediateClearOnAbsence = immediateClearOnAbsence,
            blurLimbHandsArms = blurImageHands,
            blurLimbLegsFeet = blurImageLegs,
            facialFeaturesOnly = !isCameraCapture
        )
        val blurred = withContext(Dispatchers.Default) {
            BlurRenderer.renderBlurredBitmap(
                source = src,
                detection = detection,
                style = activeSettings.blurStyle,
                target = target,
                intensity = activeSettings.blurIntensity,
                grayscale = activeSettings.grayscaleBlur,
                tightFacialFeaturesOnly = !isCameraCapture,
                referenceGaussianStyle = true,
                faceMaskShape = faceMaskShape,
                aiAutoBlurStrength = activeSettings.aiAutoBlurStrength
            )
        }
        cachedDetection = detection
        cachedTargetUsed = target
        _imageStudioState.value = ImageStudioState.Ready(
            sourceUriString = uri,
            originalBitmap = src,
            blurredBitmap = blurred,
            detection = detection,
            savedSuccessfully = false,
            isCameraCapture = isCameraCapture
        )
    }

    private suspend fun rerenderCurrentImageIfReady(
        style: BlurStyle = settings.value.blurStyle,
        intensity: Float = settings.value.blurIntensity,
        grayscale: Boolean = settings.value.grayscaleBlur,
        aiAutoBlurStrength: Boolean = settings.value.aiAutoBlurStrength
    ) {
        val current = _imageStudioState.value as? ImageStudioState.Ready ?: return
        val target = cachedTargetUsed ?: settings.value.blurTarget
        val faceMaskShape = if (current.isCameraCapture) {
            FaceMaskShape.PERIPHERAL_FACE_SOFT
        } else {
            FaceMaskShape.FACIAL_FEATURES_TIGHT
        }
        val blurred = withContext(Dispatchers.Default) {
            BlurRenderer.renderBlurredBitmap(
                source = current.originalBitmap,
                detection = current.detection,
                style = style,
                target = target,
                intensity = intensity,
                grayscale = grayscale,
                tightFacialFeaturesOnly = !current.isCameraCapture,
                referenceGaussianStyle = true,
                faceMaskShape = faceMaskShape,
                aiAutoBlurStrength = aiAutoBlurStrength
            )
        }
        _imageStudioState.value = current.copy(
            blurredBitmap = blurred,
            savedSuccessfully = false
        )
    }

    fun clearImagePreview() {
        currentImageJob?.cancel()
        cachedSourceBitmap = null
        cachedDetection = null
        cachedSourceUri = null
        cachedTargetUsed = null
        cachedIsCameraCapture = false
        _imageStudioState.value = ImageStudioState.Empty
    }

    fun saveProcessedImage(@Suppress("UNUSED_PARAMETER") activity: Activity? = null) {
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
                val selected = VideoStudioState.Selected(
                    sourceUriString = uri.toString(),
                    durationMs = info.durationMs,
                    width = info.width,
                    height = info.height
                )
                lastSelectedVideo = selected
                _videoStudioState.value = selected
            } catch (e: Exception) {
                _videoStudioState.value = VideoStudioState.Error("تعذر قراءة بيانات الفيديو المختار.")
            }
        }
    }

    fun startVideoBlurring(
        autoSaveToGallery: Boolean = false,
        @Suppress("UNUSED_PARAMETER") activity: Activity? = null
    ) {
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

                var savedToGallery = false
                if (autoSaveToGallery) {
                    val savedUri = MediaStorageHelper.saveVideoToGallery(appContext, result.outputFile)
                    savedToGallery = savedUri != null
                }

                _videoStudioState.value = VideoStudioState.Completed(
                    sourceUriString = currentUriString,
                    outputFilePath = result.outputFile.absolutePath,
                    durationMs = result.durationMs,
                    detectedPeopleFrames = result.detectedPeopleFrames,
                    totalFrames = result.totalFrames,
                    savedToGallery = savedToGallery
                )

                settingsRepo.recordVideoProtected(result.detectedPeopleFrames)
                if (autoSaveToGallery) {
                    if (savedToGallery) {
                        _uiMessages.tryEmit("تم حفظ الفيديو في مجلد الأفلام بنجاح.")
                    } else {
                        _uiMessages.tryEmit("اكتملت المعالجة، لكن تعذر حفظ الفيديو في المعرض.")
                    }
                } else {
                    _uiMessages.tryEmit("اكتملت معالجة الفيديو محلياً بنجاح.")
                }
            } catch (e: CancellationException) {
                val meta = runCatching { VideoProcessor.extractMetadata(appContext, uri) }.getOrNull()
                if (meta != null) {
                    val selected = VideoStudioState.Selected(
                        sourceUriString = currentUriString,
                        durationMs = meta.durationMs,
                        width = meta.width,
                        height = meta.height
                    )
                    lastSelectedVideo = selected
                    _videoStudioState.value = selected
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

    fun saveProcessedVideo(@Suppress("UNUSED_PARAMETER") activity: Activity? = null) {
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

    private val _liveCameraOverlayBitmap = MutableStateFlow<Bitmap?>(null)
    val liveCameraOverlayBitmap: StateFlow<Bitmap?> = _liveCameraOverlayBitmap.asStateFlow()

    private val _liveCameraRegionsCount = MutableStateFlow(0)
    val liveCameraRegionsCount: StateFlow<Int> = _liveCameraRegionsCount.asStateFlow()

    private data class PendingFrameScan(
        val frameBitmap: Bitmap,
        val frameTimestampMs: Long,
        val captureWallNanos: Long
    )

    private data class PendingBrowserScan(
        val snapshotBitmap: Bitmap,
        val viewWidth: Int,
        val viewHeight: Int
    )

    private val isLiveVideoScanning = AtomicBoolean(false)
    private val isLiveCameraScanning = AtomicBoolean(false)
    private val isBrowserScanWorkerRunning = AtomicBoolean(false)
    private val latestLiveVideoFrame = AtomicReference<PendingFrameScan?>(null)
    private val latestLiveCameraFrame = AtomicReference<PendingFrameScan?>(null)
    private val latestBrowserFrame = AtomicReference<PendingBrowserScan?>(null)
    private val lastLiveVideoQueuedNanos = AtomicLong(0L)
    private val lastLiveCameraQueuedNanos = AtomicLong(0L)
    private val liveVideoQueueDroppedCount = AtomicLong(0L)
    private val liveCameraQueueDroppedCount = AtomicLong(0L)
    private var lastLiveNonEmptyMs = 0L
    private var lastLiveDetectorRunMs = 0L
    private var lastLiveInferMs = 0L
    private var liveConsecutiveSkips = 0
    private var liveConsecutiveEmpty = 0
    private var consecutiveLiveVideoSceneCutFrames = 0
    @Volatile
    private var liveVideoOverlayAnchorNanos = 0L
    private var videoMediaToWallOffsetNanos = Long.MIN_VALUE
    private var lastLiveCameraNonEmptyMs = 0L
    private var lastLiveCameraDetectorRunMs = 0L
    private var lastLiveCameraInferMs = 0L
    private var liveCameraConsecutiveSkips = 0
    private var liveCameraConsecutiveEmpty = 0
    private var consecutiveLiveCameraSceneCutFrames = 0
    @Volatile
    private var liveCameraOverlayAnchorNanos = 0L
    @Volatile
    private var pendingLiveCameraTimestampMs = -1L
    private var lastLiveCameraTimestampMs = -1L
    @Volatile
    private var pendingLiveVideoTimestampMs = -1L
    @Volatile
    private var latestLiveVideoAudioHint: AudioGenderHint = AudioGenderHint.NONE
    @Volatile
    private var latestLiveCameraAudioHint: AudioGenderHint = AudioGenderHint.NONE
    private var lastLiveVideoTimestampMs = -1L
    private var lastBrowserNonEmptyMs = 0L
    private var lastBrowserDetectorRunMs = 0L
    private var lastBrowserInferMs = 0L
    private var browserConsecutiveSkips = 0
    private var browserConsecutiveEmpty = 0
    private var lastLiveAbsenceFrames = AppSettings().effectiveAbsenceConfirmFrames
    private var lastLiveTtlMs = AppSettings().effectiveStaleBoxTtlMs
    private var liveVideoTracker = PersonMotionTracker(
        maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
        holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
        strictExpirationTtlMs = null
    )
    private val liveVideoFaceCache = com.example.ai.VideoTrackFaceCache()
    private val liveVideoHaloTracker = HaloMotionTracker(maxBlindFollowMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS)
    private val liveVideoSceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
    private val liveVideoGenderStabilizer = TemporalGenderStabilizer(historySize = 5)
    private val liveVideoUnifiedAuditEngine = UnifiedAuditEngine(
        gracePeriodMs = 2600L,
        motionAlpha = 0.88f,
        lookaheadSec = 0.032f
    )
    private var lastLiveVideoSettingsSignature: String? = null
    private var lastLiveAnglesDeg: List<Float> = emptyList()
    private var smoothedLiveVideoAiIntensity: Float? = null

    private var lastLiveCameraAbsenceFrames = AppSettings().effectiveAbsenceConfirmFrames
    private var lastLiveCameraTtlMs = AppSettings().effectiveStaleBoxTtlMs
    private var liveCameraTracker = PersonMotionTracker(
        maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
        holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
        strictExpirationTtlMs = null
    )
    private val liveCameraFaceCache = com.example.ai.VideoTrackFaceCache()
    private val liveCameraHaloTracker = HaloMotionTracker(maxBlindFollowMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS)
    private val liveCameraSceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
    private val liveCameraGenderStabilizer = TemporalGenderStabilizer(historySize = 5)
    private val liveCameraUnifiedAuditEngine = UnifiedAuditEngine(
        gracePeriodMs = 2600L,
        motionAlpha = 0.88f,
        lookaheadSec = 0.032f
    )
    private var lastLiveCameraNormalizedRegions: List<RectF> = emptyList()
    private var lastLiveCameraAnglesDeg: List<Float> = emptyList()
    private var lastLiveCameraSettingsSignature: String? = null
    private var smoothedLiveCameraAiIntensity: Float? = null

    private var lastBrowserAbsenceFrames = AppSettings().effectiveAbsenceConfirmFrames
    private var lastBrowserTtlMs = AppSettings().effectiveStaleBoxTtlMs
    private var browserTracker = PersonMotionTracker(
        maxMissedFrames = 18,
        holdGracePeriodMs = PersonMotionTracker.OCCLUSION_PERSISTENCE_GRACE_MS,
        strictExpirationTtlMs = null
    )
    private val browserSceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 2.0f, sceneCutThreshold = 26.0f)
    private var lastBrowserNormalizedRegions: List<RectF> = emptyList()

    fun canScanLiveVideoFrame(): Boolean =
        !isLiveVideoScanning.get() || (System.nanoTime() - lastLiveVideoQueuedNanos.get()) >= 8_000_000L

    fun canScanLiveCameraFrame(): Boolean =
        !isLiveCameraScanning.get() || (System.nanoTime() - lastLiveCameraQueuedNanos.get()) >= 8_000_000L

    fun sampleLiveVideoSubframeDelta(): Pair<Float, Float> {
        val anchorNanos = liveVideoOverlayAnchorNanos
        if (anchorNanos <= 0L || _liveVideoRegions.value.isEmpty()) return 0f to 0f
        return liveVideoTracker.subframeDeltaFromAnchorNanos(anchorNanos, System.nanoTime())
    }

    fun sampleLiveVideoSubframeTransform(): SharedSubframeMotionDelta {
        val anchorNanos = liveVideoOverlayAnchorNanos
        if (anchorNanos <= 0L || _liveVideoRegions.value.isEmpty()) return SharedSubframeMotionDelta()
        return liveVideoTracker.subframeTransformFromAnchorNanos(anchorNanos, System.nanoTime())
    }

    fun sampleLiveCameraSubframeDelta(): Pair<Float, Float> {
        val anchorNanos = liveCameraOverlayAnchorNanos
        if (anchorNanos <= 0L || _liveCameraRegionsCount.value <= 0) return 0f to 0f
        return liveCameraTracker.subframeDeltaFromAnchorNanos(anchorNanos, System.nanoTime())
    }

    fun sampleLiveCameraSubframeTransform(): SharedSubframeMotionDelta {
        val anchorNanos = liveCameraOverlayAnchorNanos
        if (anchorNanos <= 0L || _liveCameraRegionsCount.value <= 0) return SharedSubframeMotionDelta()
        return liveCameraTracker.subframeTransformFromAnchorNanos(anchorNanos, System.nanoTime())
    }

    fun reportLiveVideoFrameTimestamp(timestampMs: Long) {
        if (timestampMs >= 0L) {
            pendingLiveVideoTimestampMs = timestampMs
        }
    }

    fun reportLiveCameraFrameTimestamp(timestampMs: Long) {
        if (timestampMs >= 0L) {
            pendingLiveCameraTimestampMs = timestampMs
        }
    }

    fun reportLiveVideoAudioHint(hint: AudioGenderHint) {
        latestLiveVideoAudioHint = hint
    }

    fun reportLiveCameraAudioHint(hint: AudioGenderHint) {
        latestLiveCameraAudioHint = hint
    }

    fun resetLiveCameraTracking() {
        latestLiveCameraFrame.getAndSet(null)?.let { dropped ->
            if (!dropped.frameBitmap.isRecycled) dropped.frameBitmap.recycle()
        }
        liveCameraTracker.reset()
        liveCameraFaceCache.reset()
        liveCameraHaloTracker.reset()
        liveCameraSceneAnalyzer.reset()
        liveCameraGenderStabilizer.clear()
        liveCameraUnifiedAuditEngine.clear()
        detector.resetTrackingState()
        liveCameraOverlayAnchorNanos = 0L
        pendingLiveCameraTimestampMs = -1L
        lastLiveCameraTimestampMs = -1L
        lastLiveCameraNonEmptyMs = 0L
        lastLiveCameraDetectorRunMs = 0L
        liveCameraConsecutiveSkips = 0
        liveCameraConsecutiveEmpty = 0
        lastLiveCameraNormalizedRegions = emptyList()
        lastLiveCameraAnglesDeg = emptyList()
        lastLiveCameraSettingsSignature = null
        smoothedLiveCameraAiIntensity = null
        _liveCameraRegionsCount.value = 0
        _liveCameraOverlayBitmap.value = null
    }

    fun scanLiveCameraFrame(frameBitmap: Bitmap) {
        scanLiveCameraFrameSynced(
            frameBitmap = frameBitmap,
            frameTimestampMs = pendingLiveCameraTimestampMs,
            captureWallNanos = System.nanoTime()
        )
    }

    fun scanLiveCameraFrameSynced(
        frameBitmap: Bitmap,
        frameTimestampMs: Long,
        captureWallNanos: Long = System.nanoTime()
    ) {
        val captureNanos = captureWallNanos.takeIf { it > 0L } ?: System.nanoTime()
        val capturedFrameTsMs = if (frameTimestampMs >= 0L) frameTimestampMs else pendingLiveCameraTimestampMs
        lastLiveCameraQueuedNanos.set(System.nanoTime())
        val superseded = latestLiveCameraFrame.getAndSet(
            PendingFrameScan(
                frameBitmap = frameBitmap,
                frameTimestampMs = capturedFrameTsMs,
                captureWallNanos = captureNanos
            )
        )
        if (superseded != null) {
            liveCameraQueueDroppedCount.incrementAndGet()
            if (!superseded.frameBitmap.isRecycled) superseded.frameBitmap.recycle()
        }
        if (isLiveCameraScanning.compareAndSet(false, true)) {
            launchLiveCameraDrainLoop()
        }
    }

    private fun launchLiveCameraDrainLoop() {
        viewModelScope.launch(Dispatchers.Default) {
            try {
                while (true) {
                    val pending = latestLiveCameraFrame.getAndSet(null) ?: break
                    processSingleLiveCameraFrame(
                        frameBitmap = pending.frameBitmap,
                        capturedFrameTsMs = pending.frameTimestampMs,
                        captureNanos = pending.captureWallNanos
                    )
                }
            } finally {
                isLiveCameraScanning.set(false)
                if (latestLiveCameraFrame.get() != null && isLiveCameraScanning.compareAndSet(false, true)) {
                    launchLiveCameraDrainLoop()
                }
            }
        }
    }

    private suspend fun processSingleLiveCameraFrame(
        frameBitmap: Bitmap,
        capturedFrameTsMs: Long,
        captureNanos: Long
    ) {
        try {
                val nowMs = captureNanos / 1_000_000L
                if (capturedFrameTsMs >= 0L) {
                    lastLiveCameraTimestampMs = capturedFrameTsMs
                }
                val activeSettings = settings.value
                val absenceFrames = activeSettings.effectiveAbsenceConfirmFrames
                val ttlMs = activeSettings.effectiveStaleBoxTtlMs
                if (absenceFrames != lastLiveCameraAbsenceFrames || ttlMs != lastLiveCameraTtlMs) {
                    lastLiveCameraAbsenceFrames = absenceFrames
                    lastLiveCameraTtlMs = ttlMs
                    liveCameraTracker = PersonMotionTracker(
                        maxMissedFrames = maxOf(absenceFrames, PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES),
                        holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                        strictExpirationTtlMs = null
                    )
                }

                val diff = withContext(Dispatchers.Default) {
                    liveCameraSceneAnalyzer.analyzeContextualDiff(
                        bitmap = frameBitmap,
                        trackedNormalizedRegions = lastLiveCameraNormalizedRegions,
                        maskedOverlayRegions = lastLiveCameraNormalizedRegions
                    )
                }
                val sceneChange = diff.changeType
                val confirmedCameraSceneCut = if (sceneChange == SceneChangeType.SCENE_CUT) {
                    consecutiveLiveCameraSceneCutFrames++
                    liveCameraTracker.currentTracks().isEmpty() || consecutiveLiveCameraSceneCutFrames >= 2
                } else {
                    consecutiveLiveCameraSceneCutFrames = 0
                    false
                }
                if (confirmedCameraSceneCut) {
                    consecutiveLiveCameraSceneCutFrames = 0
                    liveCameraTracker.reset()
                    liveCameraFaceCache.reset()
                    liveCameraHaloTracker.reset()
                    liveCameraGenderStabilizer.clear()
                    liveCameraUnifiedAuditEngine.clear()
                    detector.resetTrackingState()
                    lastLiveCameraNonEmptyMs = 0L
                    lastLiveCameraDetectorRunMs = 0L
                    liveCameraConsecutiveSkips = 0
                    liveCameraConsecutiveEmpty = 0
                    lastLiveCameraNormalizedRegions = emptyList()
                    lastLiveCameraAnglesDeg = emptyList()
                    smoothedLiveCameraAiIntensity = null
                    _liveCameraRegionsCount.value = 0
                    _liveCameraOverlayBitmap.value = null
                }

                val settingsSignature = "${activeSettings.blurStyle.name}|${activeSettings.blurTarget.name}|" +
                    "${activeSettings.personFilter.name}|${activeSettings.blurIntensity}|${activeSettings.aiAutoBlurStrength}|${activeSettings.grayscaleBlur}|" +
                    "${activeSettings.aiObservationLevel.name}|${activeSettings.confidenceThreshold}|" +
                    "${activeSettings.immediateClearOnAbsence}|${activeSettings.powerProfile.name}|${activeSettings.showTrackingIndicator}"
                val settingsChanged = settingsSignature != lastLiveCameraSettingsSignature
                lastLiveCameraSettingsSignature = settingsSignature

                val regionOrEntryChanged = settingsChanged ||
                    diff.newEntryDetected ||
                    diff.backgroundScrollDelta >= 12f ||
                    diff.regionVisualChanges.any { it }

                val currentCameraTracks = liveCameraTracker.currentTracks()
                val hasMissedCameraTrack = currentCameraTracks.any { it.framesMissed > 0 }
                val hasMovingCameraTrack = currentCameraTracks.any {
                    abs(it.velocityX) > 0.002f || abs(it.velocityY) > 0.002f
                }
                val inCameraReacquireSweep = detector.isReacquisitionSweepActive(nowMs)
                liveCameraConsecutiveSkips = 0
                val hadOverlay = !confirmedCameraSceneCut && _liveCameraOverlayBitmap.value != null
                lastLiveCameraDetectorRunMs = nowMs

                suspend fun applyCameraDetection(
                    rawResult: DetectionMaskResult,
                    isProvisional: Boolean
                ) {

                val (minFemConf, maxFemForMale) = StrictPersonFilterEngine.resolveThresholdsForSettings(
                    personFilter = activeSettings.personFilter,
                    observationLevel = activeSettings.aiObservationLevel,
                    confidenceThreshold = activeSettings.confidenceThreshold
                )
                val stabilizedFaces = rawResult.faceRegions.mapIndexed { idx, region ->
                    val stabilizedRegion = liveCameraGenderStabilizer.stabilize(region, idx)
                    if (stabilizedRegion.gender != region.gender && stabilizedRegion.gender != DetectedGender.UNKNOWN) {
                        when (stabilizedRegion.gender) {
                            DetectedGender.FEMALE ->
                                stabilizedRegion.copy(femaleConfidence = maxOf(stabilizedRegion.femaleConfidence, minFemConf))
                            DetectedGender.MALE ->
                                stabilizedRegion.copy(femaleConfidence = minOf(stabilizedRegion.femaleConfidence, maxFemForMale))
                            DetectedGender.UNKNOWN -> stabilizedRegion
                        }
                    } else {
                        stabilizedRegion
                    }
                }
                val filterSelection = StrictPersonFilterEngine.filterRegions(
                    regions = stabilizedFaces,
                    personFilter = activeSettings.personFilter,
                    minFemaleConfidence = minFemConf,
                    maxFemaleConfidenceForMale = maxFemForMale
                )
                val rawStrictFaces = StrictPersonFilterEngine.filterStrictlyLockedEligible(
                    if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                        stabilizedFaces
                    } else {
                        filterSelection.acceptedRegions
                    }
                )
                val vetoedCameraBounds = mutableListOf<RectF>()
                val strictFaces = if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN && rawStrictFaces.isNotEmpty()) {
                    val selectedAuditGender = if (activeSettings.personFilter == PersonFilter.WOMEN_ONLY) {
                        TargetGender.WOMEN
                    } else {
                        TargetGender.MEN
                    }
                    val camHint = latestLiveCameraAudioHint
                    val camVoiceFemale = if (camHint.isFresh(nowMs) && camHint.type == com.example.ai.AudioGenderHintType.LIKELY_FEMALE) camHint.confidence else null
                    val camVoiceMale = if (camHint.isFresh(nowMs) && camHint.type == com.example.ai.AudioGenderHintType.LIKELY_MALE) camHint.confidence else null
                    val auditOutput = liveCameraUnifiedAuditEngine.evaluate(
                        candidates = rawStrictFaces.mapIndexed { idx, r ->
                            CandidateSignal(
                                trackId = (r.trackingId ?: (200_000 + idx)).toString(),
                                bounds = RectF(r.bounds),
                                faceScore = 1f,
                                femaleVisualScore = r.femaleConfidence,
                                maleVisualScore = 1f - r.femaleConfidence,
                                beardMustacheScore = r.beardMustacheScore,
                                childScore = r.childScore,
                                voiceFemaleScore = r.voiceFemaleScore ?: camVoiceFemale,
                                voiceMaleScore = r.voiceMaleScore ?: camVoiceMale,
                                timestampMs = nowMs
                            )
                        },
                        selectedGender = selectedAuditGender,
                        nowMs = nowMs
                    )
                    val vetoedIds = auditOutput.vetoedTrackIds
                    if (vetoedIds.isNotEmpty()) {
                        val vetoedIntIds = vetoedIds.mapNotNull { it.toIntOrNull() }.toHashSet()
                        if (vetoedIntIds.isNotEmpty()) {
                            liveCameraTracker.evictTracksByIds(vetoedIntIds)
                        }
                    }
                    val survivingIds = auditOutput.activeTargets.map { it.trackId }.toHashSet()
                    val kept = rawStrictFaces.filterIndexed { idx, r ->
                        val tidStr = (r.trackingId ?: (200_000 + idx)).toString()
                        if (!vetoedIds.contains(tidStr) && survivingIds.contains(tidStr)) {
                            true
                        } else {
                            vetoedCameraBounds.add(RectF(r.bounds))
                            false
                        }
                    }
                    liveCameraUnifiedAuditEngine.predictAt(nowMs)
                    kept
                } else {
                    rawStrictFaces
                }
                val oppositeCameraGender = when (activeSettings.personFilter) {
                    PersonFilter.WOMEN_ONLY -> DetectedGender.MALE
                    PersonFilter.MEN_ONLY -> DetectedGender.FEMALE
                    PersonFilter.WOMEN_AND_MEN -> DetectedGender.UNKNOWN
                }
                val oppositeCameraBounds = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                    emptyList()
                } else {
                    stabilizedFaces.filter { it.gender == oppositeCameraGender }.map { it.bounds }
                }
                val rejectedForCameraEviction = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                    emptyList()
                } else {
                    (rawResult.rejectedFaceBounds + oppositeCameraBounds + vetoedCameraBounds).distinct()
                }
                val combinedRejectedBounds = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                    rawResult.rejectedFaceBounds
                } else {
                    (rawResult.rejectedFaceBounds + filterSelection.rejectedBounds + vetoedCameraBounds).distinct()
                }
                val result = rawResult.copy(
                    faceRegions = strictFaces,
                    faceBounds = strictFaces.map { it.bounds },
                    detectedFacesCount = strictFaces.size,
                    rejectedFaceBounds = combinedRejectedBounds
                )

                val extracted = PersonMotionTracker.extractTargetBounds(
                    result = result,
                    target = activeSettings.blurTarget,
                    frameWidth = frameBitmap.width,
                    frameHeight = frameBitmap.height,
                    allowSilhouetteFallback = activeSettings.blurTarget != BlurTarget.EYES_ONLY &&
                        (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN || strictFaces.isNotEmpty())
                )
                val normalized = extracted.normalizedBounds
                val rejectedNorm = if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN && rejectedForCameraEviction.isNotEmpty()) {
                    val fw = frameBitmap.width.coerceAtLeast(1).toFloat()
                    val fh = frameBitmap.height.coerceAtLeast(1).toFloat()
                    rejectedForCameraEviction.map { rb ->
                        RectF(
                            (rb.left / fw).coerceIn(0f, 1f),
                            (rb.top / fh).coerceIn(0f, 1f),
                            (rb.right / fw).coerceIn(0f, 1f),
                            (rb.bottom / fh).coerceIn(0f, 1f)
                        )
                    }
                } else {
                    emptyList()
                }
                if (isProvisional && normalized.isEmpty()) {
                    return
                }
                if (!isProvisional && rejectedNorm.isNotEmpty()) {
                    liveCameraTracker.evictTracksOverlapping(rejectedNorm, normalized)
                    liveCameraHaloTracker.evictSignaturesOverlapping(rejectedNorm, normalized)
                }

                if (!isProvisional) {
                    if (normalized.isNotEmpty()) {
                        lastLiveCameraNonEmptyMs = nowMs
                        liveCameraConsecutiveEmpty = 0
                    } else {
                        liveCameraConsecutiveEmpty++
                    }
                }

                val haloBounds = if (!isProvisional &&
                    normalized.isEmpty() &&
                    hadOverlay &&
                    lastLiveCameraNormalizedRegions.isNotEmpty() &&
                    !confirmedCameraSceneCut &&
                    rejectedNorm.isEmpty() &&
                    diff.backgroundScrollDelta < 30f
                ) {
                    liveCameraHaloTracker.trackViaHalo(
                        bitmap = frameBitmap,
                        occludedRegions = lastLiveCameraNormalizedRegions,
                        target = activeSettings.blurTarget,
                        nowElapsedMs = nowMs
                    )
                } else {
                    emptyList()
                }

                val foregroundOcclusionConfirmed = result.hasForegroundPersonPresence || haloBounds.isNotEmpty()
                val backgroundDepartureConfirmed = !isProvisional &&
                    normalized.isEmpty() &&
                    !foregroundOcclusionConfirmed &&
                    rejectedNorm.isNotEmpty() &&
                    liveCameraTracker.currentTracks().isEmpty()

                val persistence = liveCameraTracker.updateWithPersistence(
                    detectedNormalizedBounds = if (normalized.isNotEmpty()) normalized else haloBounds,
                    nowElapsedMs = nowMs,
                    foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
                    sceneCut = confirmedCameraSceneCut,
                    backgroundDepartureConfirmed = backgroundDepartureConfirmed,
                    antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                    occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                    maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
                    nowElapsedNanos = captureNanos
                )

                val tracked = persistence.tracks
                if (!isProvisional && (persistence.clearedBySceneCutOrDeparture || tracked.isEmpty())) {
                    liveCameraHaloTracker.reset()
                    liveCameraFaceCache.reset()
                    if (tracked.isEmpty()) lastLiveCameraNonEmptyMs = 0L
                }
                if (!isProvisional && tracked.isNotEmpty() && normalized.isNotEmpty()) {
                    liveCameraHaloTracker.updateSignatures(
                        bitmap = frameBitmap,
                        tracks = tracked,
                        occludedRegions = lastLiveCameraNormalizedRegions,
                        target = activeSettings.blurTarget
                    )
                }

                val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else 0.16f
                val leadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.84f else 0.82f
                val predicted = tracked.map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio) }

                val previousCameraRegions = lastLiveCameraNormalizedRegions
                val previousCameraAngles = lastLiveCameraAnglesDeg
                val predictedAngles = when {
                    predicted.isEmpty() -> emptyList()
                    else -> PersonMotionTracker.matchAnglesToPredictedBounds(
                        predictedBounds = predicted,
                        detectedBounds = normalized,
                        detectedAnglesDeg = extracted.eyeAnglesDeg,
                        previousPredictedBounds = previousCameraRegions,
                        previousAnglesDeg = previousCameraAngles
                    )
                }

                val stabilized = liveCameraFaceCache.stabilizeDetectionForTracks(
                    rawDetection = result,
                    rawExtractedBounds = normalized,
                    tracked = tracked,
                    predictedBounds = predicted,
                    predictedAngles = predictedAngles,
                    frameWidth = frameBitmap.width,
                    frameHeight = frameBitmap.height,
                    leadScale = leadScale,
                    blurTarget = activeSettings.blurTarget
                )

                val reuseStaticCameraOverlay = !isProvisional &&
                    !settingsChanged &&
                    sceneChange == SceneChangeType.STATIC &&
                    !regionOrEntryChanged &&
                    hadOverlay &&
                    predicted.isNotEmpty() &&
                    tracked.none { abs(it.velocityX) > 0.002f || abs(it.velocityY) > 0.002f } &&
                    previousCameraRegions.size == predicted.size &&
                    previousCameraRegions.zip(predicted).all { (prev, next) ->
                        abs(prev.centerX() - next.centerX()) < 0.002f &&
                            abs(prev.centerY() - next.centerY()) < 0.002f &&
                            abs(prev.width() - next.width()) < 0.004f &&
                            abs(prev.height() - next.height()) < 0.004f
                    } &&
                    (activeSettings.blurTarget != BlurTarget.EYES_ONLY ||
                        (previousCameraAngles.size == predictedAngles.size &&
                            previousCameraAngles.zip(predictedAngles).all { (a, b) -> abs(a - b) < 1.5f }))

                if (reuseStaticCameraOverlay) {
                    if (!isProvisional) result.maskBitmap?.recycle()
                    if (liveCameraOverlayAnchorNanos <= 0L) {
                        liveCameraOverlayAnchorNanos = captureNanos
                    }
                    _liveCameraRegionsCount.value = predicted.size
                } else {
                    lastLiveCameraNormalizedRegions = predicted
                    lastLiveCameraAnglesDeg = predictedAngles
                    val overlay = if (predicted.isEmpty()) {
                        null
                    } else {
                        withContext(Dispatchers.Default) {
                            val rawCameraIntensity = BlurRenderer.resolveEffectiveBlurIntensity(
                                source = frameBitmap,
                                detection = stabilized.detection,
                                target = activeSettings.blurTarget,
                                baseIntensity = activeSettings.blurIntensity,
                                aiAutoStrengthEnabled = activeSettings.aiAutoBlurStrength,
                                trackedNormalizedRegions = stabilized.fallbackTrackedNorms
                            )
                            val effectiveCameraIntensity = if (activeSettings.aiAutoBlurStrength) {
                                val prev = smoothedLiveCameraAiIntensity
                                val next = if (prev == null) rawCameraIntensity else (prev * 0.72f + rawCameraIntensity * 0.28f)
                                smoothedLiveCameraAiIntensity = next
                                next
                            } else {
                                smoothedLiveCameraAiIntensity = null
                                activeSettings.blurIntensity
                            }
                            BlurRenderer.renderSelectiveOverlayOnly(
                                source = frameBitmap,
                                detection = stabilized.detection,
                                style = activeSettings.blurStyle,
                                target = activeSettings.blurTarget,
                                intensity = effectiveCameraIntensity,
                                trackedNormalizedRegions = stabilized.fallbackTrackedNorms,
                                trackedAnglesDeg = stabilized.fallbackTrackedAngles,
                                grayscale = activeSettings.grayscaleBlur,
                                tightFacialFeaturesOnly = false,
                                referenceGaussianStyle = true,
                                faceMaskShape = FaceMaskShape.PERIPHERAL_FACE_SOFT,
                                aiAutoBlurStrength = false,
                                strictLockedEligibleOnly = true,
                                showTrackingIndicator = false
                            )
                        }
                    }
                    if (!isProvisional) result.maskBitmap?.recycle()
                    liveCameraOverlayAnchorNanos = captureNanos
                    _liveCameraRegionsCount.value = predicted.size
                    _liveCameraOverlayBitmap.value = overlay
                }
                }

                val inferStart = System.nanoTime() / 1_000_000L
                val camScanCap = if (inCameraReacquireSweep) {
                    PersonDetectorEngine.REACQUISITION_MAX_SIDE_PX
                } else {
                    PersonDetectorEngine.FAST_SCAN_MAX_SIDE_PX
                }
                val sweepCamBitmap = if (maxOf(frameBitmap.width, frameBitmap.height) > camScanCap) {
                    MediaStorageHelper.scaleBitmapIfNeeded(frameBitmap, camScanCap)
                } else {
                    frameBitmap
                }
                val sweepCamWidth = sweepCamBitmap.width
                val sweepCamHeight = sweepCamBitmap.height
                val rawResult = try {
                    detector.detect(
                        bitmap = sweepCamBitmap,
                        target = activeSettings.blurTarget,
                        powerProfile = activeSettings.powerProfile,
                        streamMode = true,
                        personFilter = activeSettings.personFilter,
                        silhouetteFallbackWhenNoFaces = activeSettings.blurTarget != BlurTarget.EYES_ONLY &&
                            activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN,
                        occludedNormalizedRegions = lastLiveCameraNormalizedRegions,
                        aiObservationLevel = activeSettings.aiObservationLevel,
                        confidenceThreshold = activeSettings.confidenceThreshold,
                        immediateClearOnAbsence = activeSettings.immediateClearOnAbsence,
                        facialFeaturesOnly = false,
                        maxScanDimensionPx = camScanCap,
                        audioGenderHint = latestLiveCameraAudioHint,
                        onProvisionalResult = { provisional ->
                            val scaledProvisional = PersonDetectorEngine.scaleDetectionResultToDimensions(
                                result = provisional,
                                sourceWidth = sweepCamWidth,
                                sourceHeight = sweepCamHeight,
                                targetWidth = frameBitmap.width,
                                targetHeight = frameBitmap.height
                            )
                            applyCameraDetection(scaledProvisional, isProvisional = true)
                        }
                    )
                } finally {
                    if (sweepCamBitmap !== frameBitmap && !sweepCamBitmap.isRecycled) sweepCamBitmap.recycle()
                }
                val scaledResult = PersonDetectorEngine.scaleDetectionResultToDimensions(
                    result = rawResult,
                    sourceWidth = sweepCamWidth,
                    sourceHeight = sweepCamHeight,
                    targetWidth = frameBitmap.width,
                    targetHeight = frameBitmap.height
                )
                lastLiveCameraInferMs = ((System.nanoTime() / 1_000_000L) - inferStart).coerceAtLeast(1L)
                val camEligibleCount = scaledResult.faceRegions.count { it.isLockedEligible }
                val camLockState = when {
                    camEligibleCount > 0 -> "LOCKED"
                    detector.isReacquisitionSweepActive() -> "SEARCHING"
                    else -> "IDLE"
                }
                Log.d(
                    "GhaddPerf",
                    "detectMs=$lastLiveCameraInferMs queueDropped=${liveCameraQueueDroppedCount.get()} eligibleCount=$camEligibleCount lockState=$camLockState"
                )
                applyCameraDetection(scaledResult, isProvisional = false)
            } finally {
                frameBitmap.recycle()
            }
    }

    fun resetLiveVideoTracking() {
        latestLiveVideoFrame.getAndSet(null)?.let { dropped ->
            if (!dropped.frameBitmap.isRecycled) dropped.frameBitmap.recycle()
        }
        liveVideoTracker.reset()
        liveVideoFaceCache.reset()
        liveVideoHaloTracker.reset()
        liveVideoSceneAnalyzer.reset()
        liveVideoGenderStabilizer.clear()
        liveVideoUnifiedAuditEngine.clear()
        detector.resetTrackingState()
        liveVideoOverlayAnchorNanos = 0L
        videoMediaToWallOffsetNanos = Long.MIN_VALUE
        pendingLiveVideoTimestampMs = -1L
        lastLiveVideoTimestampMs = -1L
        lastLiveNonEmptyMs = 0L
        lastLiveDetectorRunMs = 0L
        liveConsecutiveSkips = 0
        liveConsecutiveEmpty = 0
        consecutiveLiveVideoSceneCutFrames = 0
        lastLiveAnglesDeg = emptyList()
        smoothedLiveVideoAiIntensity = null
        latestLiveVideoAudioHint = AudioGenderHint.NONE
        _liveVideoRegions.value = emptyList()
        _liveVideoOverlayBitmap.value = null
    }

    fun scanLiveVideoFrame(frameBitmap: Bitmap) {
        scanLiveVideoFrameSynced(
            frameBitmap = frameBitmap,
            frameTimestampMs = pendingLiveVideoTimestampMs,
            captureWallNanos = System.nanoTime()
        )
    }

    fun scanLiveVideoFrameSynced(
        frameBitmap: Bitmap,
        frameTimestampMs: Long,
        captureWallNanos: Long = System.nanoTime()
    ) {
        val captureNanos = captureWallNanos.takeIf { it > 0L } ?: System.nanoTime()
        val capturedFrameTsMs = if (frameTimestampMs >= 0L) frameTimestampMs else pendingLiveVideoTimestampMs
        lastLiveVideoQueuedNanos.set(System.nanoTime())
        val superseded = latestLiveVideoFrame.getAndSet(
            PendingFrameScan(
                frameBitmap = frameBitmap,
                frameTimestampMs = capturedFrameTsMs,
                captureWallNanos = captureNanos
            )
        )
        if (superseded != null) {
            liveVideoQueueDroppedCount.incrementAndGet()
            if (!superseded.frameBitmap.isRecycled) superseded.frameBitmap.recycle()
        }
        if (isLiveVideoScanning.compareAndSet(false, true)) {
            launchLiveVideoDrainLoop()
        }
    }

    private fun launchLiveVideoDrainLoop() {
        viewModelScope.launch(Dispatchers.Default) {
            try {
                while (true) {
                    val pending = latestLiveVideoFrame.getAndSet(null) ?: break
                    processSingleLiveVideoFrame(
                        frameBitmap = pending.frameBitmap,
                        capturedFrameTsMs = pending.frameTimestampMs,
                        captureNanos = pending.captureWallNanos
                    )
                }
            } finally {
                isLiveVideoScanning.set(false)
                if (latestLiveVideoFrame.get() != null && isLiveVideoScanning.compareAndSet(false, true)) {
                    launchLiveVideoDrainLoop()
                }
            }
        }
    }

    private suspend fun processSingleLiveVideoFrame(
        frameBitmap: Bitmap,
        capturedFrameTsMs: Long,
        captureNanos: Long
    ) {
        try {
                val prevTsMs = lastLiveVideoTimestampMs
                var effectiveCaptureNanos = captureNanos
                if (capturedFrameTsMs >= 0L) {
                    val soughtOrLooped = prevTsMs >= 0L && (
                        capturedFrameTsMs + 400L < prevTsMs ||
                            (capturedFrameTsMs - prevTsMs) > 12_000L
                        )
                    if (soughtOrLooped) {
                        // Video looped or sought: immediately clear stale tracks & re-anchor clock
                        liveVideoTracker.reset()
                        liveVideoFaceCache.reset()
                        liveVideoHaloTracker.reset()
                        liveVideoSceneAnalyzer.reset()
                        liveVideoGenderStabilizer.clear()
                        liveVideoUnifiedAuditEngine.clear()
                        detector.resetTrackingState()
                        liveVideoOverlayAnchorNanos = 0L
                        videoMediaToWallOffsetNanos = Long.MIN_VALUE
                        lastLiveNonEmptyMs = 0L
                        lastLiveDetectorRunMs = 0L
                        _liveVideoRegions.value = emptyList()
                        _liveVideoOverlayBitmap.value = null
                    }
                    if (videoMediaToWallOffsetNanos == Long.MIN_VALUE) {
                        videoMediaToWallOffsetNanos = captureNanos - capturedFrameTsMs * 1_000_000L
                    } else {
                        val mappedNanos = capturedFrameTsMs * 1_000_000L + videoMediaToWallOffsetNanos
                        val clockDriftNanos = captureNanos - mappedNanos
                        if (kotlin.math.abs(clockDriftNanos) > 85_000_000L) {
                            // Re-align gradually after playback pause/stall without losing track momentum
                            videoMediaToWallOffsetNanos = captureNanos - capturedFrameTsMs * 1_000_000L
                            effectiveCaptureNanos = captureNanos
                        } else {
                            videoMediaToWallOffsetNanos += (clockDriftNanos * 0.25).toLong()
                            effectiveCaptureNanos = mappedNanos
                        }
                    }
                    if (prevTsMs >= 0L &&
                        capturedFrameTsMs == prevTsMs &&
                        _liveVideoOverlayBitmap.value != null &&
                        _liveVideoRegions.value.isNotEmpty()
                    ) {
                        // Same media timestamp (paused / duplicate surface read): hold without drift
                        liveVideoTracker.refreshHold(effectiveCaptureNanos / 1_000_000L)
                        return
                    }
                    lastLiveVideoTimestampMs = capturedFrameTsMs
                }
                val nowMs = effectiveCaptureNanos / 1_000_000L
                val activeSettings = settings.value
                val absenceFrames = activeSettings.effectiveAbsenceConfirmFrames
                val ttlMs = activeSettings.effectiveStaleBoxTtlMs
                if (absenceFrames != lastLiveAbsenceFrames || ttlMs != lastLiveTtlMs) {
                    lastLiveAbsenceFrames = absenceFrames
                    lastLiveTtlMs = ttlMs
                    liveVideoTracker = PersonMotionTracker(
                        maxMissedFrames = maxOf(absenceFrames, PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES),
                        holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                        strictExpirationTtlMs = null
                    )
                }

                val diff = withContext(Dispatchers.Default) {
                    liveVideoSceneAnalyzer.analyzeContextualDiff(
                        bitmap = frameBitmap,
                        trackedNormalizedRegions = _liveVideoRegions.value,
                        maskedOverlayRegions = _liveVideoRegions.value
                    )
                }
                val sceneChange = diff.changeType
                val confirmedVideoSceneCut = if (sceneChange == SceneChangeType.SCENE_CUT) {
                    consecutiveLiveVideoSceneCutFrames++
                    liveVideoTracker.currentTracks().isEmpty() || consecutiveLiveVideoSceneCutFrames >= 2
                } else {
                    consecutiveLiveVideoSceneCutFrames = 0
                    false
                }
                if (confirmedVideoSceneCut) {
                    consecutiveLiveVideoSceneCutFrames = 0
                    liveVideoTracker.reset()
                    liveVideoFaceCache.reset()
                    liveVideoHaloTracker.reset()
                    liveVideoGenderStabilizer.clear()
                    liveVideoUnifiedAuditEngine.clear()
                    detector.resetTrackingState()
                    lastLiveNonEmptyMs = 0L
                    lastLiveDetectorRunMs = 0L
                    liveConsecutiveSkips = 0
                    liveConsecutiveEmpty = 0
                    lastLiveAnglesDeg = emptyList()
                    smoothedLiveVideoAiIntensity = null
                    _liveVideoRegions.value = emptyList()
                    _liveVideoOverlayBitmap.value = null
                }

                val liveSettingsSignature = "${activeSettings.blurStyle.name}|${activeSettings.blurTarget.name}|" +
                    "${activeSettings.personFilter.name}|${activeSettings.blurIntensity}|${activeSettings.aiAutoBlurStrength}|${activeSettings.grayscaleBlur}|" +
                    "${activeSettings.aiObservationLevel.name}|${activeSettings.confidenceThreshold}|" +
                    "${activeSettings.immediateClearOnAbsence}|${activeSettings.powerProfile.name}|${activeSettings.showTrackingIndicator}"
                val liveSettingsChanged = liveSettingsSignature != lastLiveVideoSettingsSignature
                lastLiveVideoSettingsSignature = liveSettingsSignature

                val regionOrEntryChanged = liveSettingsChanged ||
                    diff.newEntryDetected ||
                    diff.backgroundScrollDelta >= 12f ||
                    diff.regionVisualChanges.any { it }

                val currentLiveTracks = liveVideoTracker.currentTracks()
                val hasMissedLiveTrack = currentLiveTracks.any { it.framesMissed > 0 }
                val hasMovingLiveTrack = currentLiveTracks.any {
                    abs(it.velocityX) > 0.002f || abs(it.velocityY) > 0.002f
                }
                val inVideoReacquireSweep = detector.isReacquisitionSweepActive(nowMs)

                liveConsecutiveSkips = 0
                val hadOverlay = !confirmedVideoSceneCut && _liveVideoOverlayBitmap.value != null
                lastLiveDetectorRunMs = nowMs

                suspend fun applyVideoDetection(
                    rawResult: DetectionMaskResult,
                    isProvisional: Boolean
                ) {

                val (minFemConf, maxFemForMale) = StrictPersonFilterEngine.resolveThresholdsForSettings(
                    personFilter = activeSettings.personFilter,
                    observationLevel = activeSettings.aiObservationLevel,
                    confidenceThreshold = activeSettings.confidenceThreshold
                )
                val stabilizedFaces = rawResult.faceRegions.mapIndexed { idx, region ->
                    val stabilizedRegion = liveVideoGenderStabilizer.stabilize(region, idx)
                    if (stabilizedRegion.gender != region.gender && stabilizedRegion.gender != DetectedGender.UNKNOWN) {
                        when (stabilizedRegion.gender) {
                            DetectedGender.FEMALE ->
                                stabilizedRegion.copy(femaleConfidence = maxOf(stabilizedRegion.femaleConfidence, minFemConf))
                            DetectedGender.MALE ->
                                stabilizedRegion.copy(femaleConfidence = minOf(stabilizedRegion.femaleConfidence, maxFemForMale))
                            DetectedGender.UNKNOWN -> stabilizedRegion
                        }
                    } else {
                        stabilizedRegion
                    }
                }
                val filterSelection = StrictPersonFilterEngine.filterRegions(
                    regions = stabilizedFaces,
                    personFilter = activeSettings.personFilter,
                    minFemaleConfidence = minFemConf,
                    maxFemaleConfidenceForMale = maxFemForMale
                )
                val rawStrictFaces = StrictPersonFilterEngine.filterStrictlyLockedEligible(
                    if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                        stabilizedFaces
                    } else {
                        filterSelection.acceptedRegions
                    }
                )
                val vetoedLiveBounds = mutableListOf<RectF>()
                val strictFaces = if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN && rawStrictFaces.isNotEmpty()) {
                    val selectedAuditGender = if (activeSettings.personFilter == PersonFilter.WOMEN_ONLY) {
                        TargetGender.WOMEN
                    } else {
                        TargetGender.MEN
                    }
                    val vidHint = latestLiveVideoAudioHint
                    val vidVoiceFemale = if (vidHint.isFresh(nowMs) && vidHint.type == com.example.ai.AudioGenderHintType.LIKELY_FEMALE) vidHint.confidence else null
                    val vidVoiceMale = if (vidHint.isFresh(nowMs) && vidHint.type == com.example.ai.AudioGenderHintType.LIKELY_MALE) vidHint.confidence else null
                    val auditOutput = liveVideoUnifiedAuditEngine.evaluate(
                        candidates = rawStrictFaces.mapIndexed { idx, r ->
                            CandidateSignal(
                                trackId = (r.trackingId ?: (300_000 + idx)).toString(),
                                bounds = RectF(r.bounds),
                                faceScore = 1f,
                                femaleVisualScore = r.femaleConfidence,
                                maleVisualScore = 1f - r.femaleConfidence,
                                beardMustacheScore = r.beardMustacheScore,
                                childScore = r.childScore,
                                voiceFemaleScore = r.voiceFemaleScore ?: vidVoiceFemale,
                                voiceMaleScore = r.voiceMaleScore ?: vidVoiceMale,
                                timestampMs = nowMs
                            )
                        },
                        selectedGender = selectedAuditGender,
                        nowMs = nowMs
                    )
                    val vetoedIds = auditOutput.vetoedTrackIds
                    if (vetoedIds.isNotEmpty()) {
                        val vetoedIntIds = vetoedIds.mapNotNull { it.toIntOrNull() }.toHashSet()
                        if (vetoedIntIds.isNotEmpty()) {
                            liveVideoTracker.evictTracksByIds(vetoedIntIds)
                        }
                    }
                    val survivingIds = auditOutput.activeTargets.map { it.trackId }.toHashSet()
                    val kept = rawStrictFaces.filterIndexed { idx, r ->
                        val tidStr = (r.trackingId ?: (300_000 + idx)).toString()
                        if (!vetoedIds.contains(tidStr) && survivingIds.contains(tidStr)) {
                            true
                        } else {
                            vetoedLiveBounds.add(RectF(r.bounds))
                            false
                        }
                    }
                    liveVideoUnifiedAuditEngine.predictAt(nowMs)
                    kept
                } else {
                    rawStrictFaces
                }
                val oppositeLiveGender = when (activeSettings.personFilter) {
                    PersonFilter.WOMEN_ONLY -> DetectedGender.MALE
                    PersonFilter.MEN_ONLY -> DetectedGender.FEMALE
                    PersonFilter.WOMEN_AND_MEN -> DetectedGender.UNKNOWN
                }
                val oppositeLiveBounds = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                    emptyList()
                } else {
                    stabilizedFaces.filter { it.gender == oppositeLiveGender }.map { it.bounds }
                }
                val rejectedForLiveEviction = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                    emptyList()
                } else {
                    (rawResult.rejectedFaceBounds + oppositeLiveBounds + vetoedLiveBounds).distinct()
                }
                val combinedRejectedBounds = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                    rawResult.rejectedFaceBounds
                } else {
                    (rawResult.rejectedFaceBounds + filterSelection.rejectedBounds + vetoedLiveBounds).distinct()
                }
                val result = rawResult.copy(
                    faceRegions = strictFaces,
                    faceBounds = strictFaces.map { it.bounds },
                    detectedFacesCount = strictFaces.size,
                    rejectedFaceBounds = combinedRejectedBounds
                )

                val extracted = PersonMotionTracker.extractTargetBounds(
                    result = result,
                    target = activeSettings.blurTarget,
                    frameWidth = frameBitmap.width,
                    frameHeight = frameBitmap.height,
                    allowSilhouetteFallback = activeSettings.blurTarget != BlurTarget.EYES_ONLY &&
                        (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN ||
                            strictFaces.isNotEmpty() ||
                            (rejectedForLiveEviction.isEmpty() && liveVideoTracker.currentTracks().isNotEmpty()))
                )
                val normalized = extracted.normalizedBounds
                val rejectedNorm = if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN && rejectedForLiveEviction.isNotEmpty()) {
                    val fw = frameBitmap.width.coerceAtLeast(1).toFloat()
                    val fh = frameBitmap.height.coerceAtLeast(1).toFloat()
                    rejectedForLiveEviction.map { rb ->
                        RectF((rb.left / fw).coerceIn(0f, 1f), (rb.top / fh).coerceIn(0f, 1f), (rb.right / fw).coerceIn(0f, 1f), (rb.bottom / fh).coerceIn(0f, 1f))
                    }
                } else {
                    emptyList()
                }
                if (isProvisional && normalized.isEmpty()) {
                    return
                }
                if (!isProvisional && rejectedNorm.isNotEmpty()) {
                    liveVideoTracker.evictTracksOverlapping(rejectedNorm, normalized)
                    liveVideoHaloTracker.evictSignaturesOverlapping(rejectedNorm, normalized)
                }

                if (!isProvisional) {
                    if (normalized.isNotEmpty()) {
                        lastLiveNonEmptyMs = nowMs
                        liveConsecutiveEmpty = 0
                    } else {
                        liveConsecutiveEmpty++
                    }
                }

                val haloBounds = if (!isProvisional &&
                    normalized.isEmpty() &&
                    hadOverlay &&
                    _liveVideoRegions.value.isNotEmpty() &&
                    !confirmedVideoSceneCut &&
                    rejectedNorm.isEmpty() &&
                    diff.backgroundScrollDelta < 30f
                ) {
                    liveVideoHaloTracker.trackViaHalo(
                        bitmap = frameBitmap,
                        occludedRegions = _liveVideoRegions.value,
                        target = activeSettings.blurTarget,
                        nowElapsedMs = nowMs
                    )
                } else {
                    emptyList()
                }

                val foregroundOcclusionConfirmed = result.hasForegroundPersonPresence || haloBounds.isNotEmpty()
                val backgroundDepartureConfirmed = !isProvisional &&
                    normalized.isEmpty() &&
                    !foregroundOcclusionConfirmed &&
                    rejectedNorm.isNotEmpty() &&
                    liveVideoTracker.currentTracks().isEmpty()

                val persistence = liveVideoTracker.updateWithPersistence(
                    detectedNormalizedBounds = if (normalized.isNotEmpty()) normalized else haloBounds,
                    nowElapsedMs = nowMs,
                    foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
                    sceneCut = confirmedVideoSceneCut,
                    backgroundDepartureConfirmed = backgroundDepartureConfirmed,
                    antiFlickerGraceMs = PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS,
                    occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                    maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
                    nowElapsedNanos = effectiveCaptureNanos
                )

                val tracked = persistence.tracks
                if (!isProvisional && (persistence.clearedBySceneCutOrDeparture || tracked.isEmpty())) {
                    liveVideoHaloTracker.reset()
                    liveVideoFaceCache.reset()
                    if (tracked.isEmpty()) lastLiveNonEmptyMs = 0L
                }
                if (!isProvisional && tracked.isNotEmpty() && normalized.isNotEmpty()) {
                    liveVideoHaloTracker.updateSignatures(
                        bitmap = frameBitmap,
                        tracks = tracked,
                        occludedRegions = _liveVideoRegions.value,
                        target = activeSettings.blurTarget
                    )
                }

                val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else 0.16f
                val leadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.84f else 0.82f
                val predicted = tracked.map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio) }

                val previousLiveRegions = _liveVideoRegions.value
                val previousLiveAngles = lastLiveAnglesDeg
                val predictedLiveAngles = if (predicted.isEmpty()) {
                    emptyList()
                } else {
                    PersonMotionTracker.matchAnglesToPredictedBounds(
                        predictedBounds = predicted,
                        detectedBounds = normalized,
                        detectedAnglesDeg = extracted.eyeAnglesDeg,
                        previousPredictedBounds = previousLiveRegions,
                        previousAnglesDeg = previousLiveAngles
                    )
                }
                lastLiveAnglesDeg = predictedLiveAngles

                val stabilized = liveVideoFaceCache.stabilizeDetectionForTracks(
                    rawDetection = result,
                    rawExtractedBounds = normalized,
                    tracked = tracked,
                    predictedBounds = predicted,
                    predictedAngles = predictedLiveAngles,
                    frameWidth = frameBitmap.width,
                    frameHeight = frameBitmap.height,
                    leadScale = leadScale,
                    blurTarget = activeSettings.blurTarget
                )

                val reuseStaticVideoOverlay = !isProvisional &&
                    !liveSettingsChanged &&
                    sceneChange == SceneChangeType.STATIC &&
                    !regionOrEntryChanged &&
                    hadOverlay &&
                    predicted.isNotEmpty() &&
                    tracked.none { abs(it.velocityX) > 0.002f || abs(it.velocityY) > 0.002f } &&
                    previousLiveRegions.size == predicted.size &&
                    previousLiveRegions.zip(predicted).all { (prev, next) ->
                        abs(prev.centerX() - next.centerX()) < 0.002f &&
                            abs(prev.centerY() - next.centerY()) < 0.002f &&
                            abs(prev.width() - next.width()) < 0.004f &&
                            abs(prev.height() - next.height()) < 0.004f
                    } &&
                    (activeSettings.blurTarget != BlurTarget.EYES_ONLY ||
                        (previousLiveAngles.size == predictedLiveAngles.size &&
                            previousLiveAngles.zip(predictedLiveAngles).all { (a, b) -> abs(a - b) < 1.5f }))

                if (reuseStaticVideoOverlay) {
                    if (!isProvisional) result.maskBitmap?.recycle()
                    if (liveVideoOverlayAnchorNanos <= 0L) {
                        liveVideoOverlayAnchorNanos = effectiveCaptureNanos
                    }
                    _liveVideoRegions.value = predicted
                } else {
                    val overlay = if (predicted.isEmpty()) {
                        null
                    } else {
                        withContext(Dispatchers.Default) {
                            val rawVideoIntensity = BlurRenderer.resolveEffectiveBlurIntensity(
                                source = frameBitmap,
                                detection = stabilized.detection,
                                target = activeSettings.blurTarget,
                                baseIntensity = activeSettings.blurIntensity,
                                aiAutoStrengthEnabled = activeSettings.aiAutoBlurStrength,
                                trackedNormalizedRegions = stabilized.fallbackTrackedNorms
                            )
                            val effectiveVideoIntensity = if (activeSettings.aiAutoBlurStrength) {
                                val prev = smoothedLiveVideoAiIntensity
                                val next = if (prev == null) rawVideoIntensity else (prev * 0.72f + rawVideoIntensity * 0.28f)
                                smoothedLiveVideoAiIntensity = next
                                next
                            } else {
                                smoothedLiveVideoAiIntensity = null
                                activeSettings.blurIntensity
                            }
                            BlurRenderer.renderSelectiveOverlayOnly(
                                source = frameBitmap,
                                detection = stabilized.detection,
                                style = activeSettings.blurStyle,
                                target = activeSettings.blurTarget,
                                intensity = effectiveVideoIntensity,
                                trackedNormalizedRegions = stabilized.fallbackTrackedNorms,
                                trackedAnglesDeg = stabilized.fallbackTrackedAngles,
                                grayscale = activeSettings.grayscaleBlur,
                                tightFacialFeaturesOnly = true,
                                referenceGaussianStyle = true,
                                faceMaskShape = FaceMaskShape.FACIAL_FEATURES_TIGHT,
                                aiAutoBlurStrength = false,
                                strictLockedEligibleOnly = true,
                                showTrackingIndicator = false
                            )
                        }
                    }
                    if (!isProvisional) result.maskBitmap?.recycle()
                    liveVideoOverlayAnchorNanos = effectiveCaptureNanos
                    _liveVideoRegions.value = predicted
                    _liveVideoOverlayBitmap.value = overlay
                }
                }

                val inferStart = System.nanoTime() / 1_000_000L
                val videoScanCap = if (inVideoReacquireSweep) {
                    PersonDetectorEngine.REACQUISITION_MAX_SIDE_PX
                } else {
                    PersonDetectorEngine.FAST_SCAN_MAX_SIDE_PX
                }
                val sweepVideoBitmap = if (maxOf(frameBitmap.width, frameBitmap.height) > videoScanCap) {
                    MediaStorageHelper.scaleBitmapIfNeeded(frameBitmap, videoScanCap)
                } else {
                    frameBitmap
                }
                val sweepVideoWidth = sweepVideoBitmap.width
                val sweepVideoHeight = sweepVideoBitmap.height
                val rawResult = try {
                    detector.detect(
                        bitmap = sweepVideoBitmap,
                        target = activeSettings.blurTarget,
                        powerProfile = activeSettings.powerProfile,
                        streamMode = true,
                        personFilter = activeSettings.personFilter,
                        silhouetteFallbackWhenNoFaces = activeSettings.blurTarget != BlurTarget.EYES_ONLY &&
                            activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN,
                        occludedNormalizedRegions = _liveVideoRegions.value,
                        aiObservationLevel = activeSettings.aiObservationLevel,
                        confidenceThreshold = activeSettings.confidenceThreshold,
                        immediateClearOnAbsence = activeSettings.immediateClearOnAbsence,
                        facialFeaturesOnly = false,
                        maxScanDimensionPx = videoScanCap,
                        audioGenderHint = latestLiveVideoAudioHint,
                        onProvisionalResult = { provisional ->
                            val scaledProvisional = PersonDetectorEngine.scaleDetectionResultToDimensions(
                                result = provisional,
                                sourceWidth = sweepVideoWidth,
                                sourceHeight = sweepVideoHeight,
                                targetWidth = frameBitmap.width,
                                targetHeight = frameBitmap.height
                            )
                            applyVideoDetection(scaledProvisional, isProvisional = true)
                        }
                    )
                } finally {
                    if (sweepVideoBitmap !== frameBitmap && !sweepVideoBitmap.isRecycled) sweepVideoBitmap.recycle()
                }
                val scaledResult = PersonDetectorEngine.scaleDetectionResultToDimensions(
                    result = rawResult,
                    sourceWidth = sweepVideoWidth,
                    sourceHeight = sweepVideoHeight,
                    targetWidth = frameBitmap.width,
                    targetHeight = frameBitmap.height
                )
                lastLiveInferMs = ((System.nanoTime() / 1_000_000L) - inferStart).coerceAtLeast(1L)
                val videoEligibleCount = scaledResult.faceRegions.count { it.isLockedEligible }
                val videoLockState = when {
                    videoEligibleCount > 0 -> "LOCKED"
                    detector.isReacquisitionSweepActive() -> "SEARCHING"
                    else -> "IDLE"
                }
                Log.d(
                    "GhaddPerf",
                    "detectMs=$lastLiveInferMs queueDropped=${liveVideoQueueDroppedCount.get()} eligibleCount=$videoEligibleCount lockState=$videoLockState"
                )
                applyVideoDetection(scaledResult, isProvisional = false)
            } finally {
                frameBitmap.recycle()
            }
    }

    fun scanBrowserSnapshot(snapshotBitmap: Bitmap, viewWidth: Int, viewHeight: Int) {
        val superseded = latestBrowserFrame.getAndSet(
            PendingBrowserScan(
                snapshotBitmap = snapshotBitmap,
                viewWidth = viewWidth,
                viewHeight = viewHeight
            )
        )
        if (superseded != null && !superseded.snapshotBitmap.isRecycled) {
            superseded.snapshotBitmap.recycle()
        }
        if (isBrowserScanWorkerRunning.compareAndSet(false, true)) {
            launchBrowserScanDrainLoop()
        }
    }

    private fun launchBrowserScanDrainLoop() {
        currentBrowserScanJob = viewModelScope.launch(Dispatchers.Default) {
            _browserIsScanning.value = true
            try {
                while (true) {
                    val pending = latestBrowserFrame.getAndSet(null) ?: break
                    processSingleBrowserSnapshot(
                        snapshotBitmap = pending.snapshotBitmap,
                        viewWidth = pending.viewWidth,
                        viewHeight = pending.viewHeight
                    )
                }
            } finally {
                _browserIsScanning.value = false
                isBrowserScanWorkerRunning.set(false)
                if (latestBrowserFrame.get() != null && isBrowserScanWorkerRunning.compareAndSet(false, true)) {
                    launchBrowserScanDrainLoop()
                }
            }
        }
    }

    private suspend fun processSingleBrowserSnapshot(
        snapshotBitmap: Bitmap,
        viewWidth: Int,
        viewHeight: Int
    ) {
            try {
                val nowMs = System.nanoTime() / 1_000_000L
                val activeSettings = settings.value
                val absenceFrames = activeSettings.effectiveAbsenceConfirmFrames
                val ttlMs = activeSettings.effectiveStaleBoxTtlMs
                if (absenceFrames != lastBrowserAbsenceFrames || ttlMs != lastBrowserTtlMs) {
                    lastBrowserAbsenceFrames = absenceFrames
                    lastBrowserTtlMs = ttlMs
                    browserTracker = PersonMotionTracker(
                        maxMissedFrames = maxOf(absenceFrames, 18),
                        holdGracePeriodMs = PersonMotionTracker.OCCLUSION_PERSISTENCE_GRACE_MS,
                        strictExpirationTtlMs = null
                    )
                }

                val diff = withContext(Dispatchers.Default) {
                    browserSceneAnalyzer.analyzeContextualDiff(
                        bitmap = snapshotBitmap,
                        trackedNormalizedRegions = lastBrowserNormalizedRegions
                    )
                }
                val sceneChange = diff.changeType
                if (sceneChange == SceneChangeType.SCENE_CUT) {
                    browserTracker.reset()
                    detector.resetTrackingState()
                    lastBrowserNonEmptyMs = 0L
                    lastBrowserDetectorRunMs = 0L
                    browserConsecutiveSkips = 0
                    browserConsecutiveEmpty = 0
                    lastBrowserNormalizedRegions = emptyList()
                    _browserRegions.value = emptyList()
                    _browserOverlayBitmap.value = null
                }

                val regionOrEntryChanged = diff.newEntryDetected ||
                    diff.backgroundScrollDelta >= 12f ||
                    diff.regionVisualChanges.any { it }

                val currentBrowserTracks = browserTracker.currentTracks()
                val hasMissedBrowserTrack = currentBrowserTracks.any { it.framesMissed > 0 }
                val hasMovingBrowserTrack = currentBrowserTracks.any {
                    abs(it.velocityX) > 0.002f || abs(it.velocityY) > 0.002f
                }
                val browserStaticHoldMs = if (activeSettings.immediateClearOnAbsence) 60L else 110L
                val isStaticHold = sceneChange == SceneChangeType.STATIC &&
                    !regionOrEntryChanged &&
                    !hasMissedBrowserTrack &&
                    !hasMovingBrowserTrack &&
                    _browserOverlayBitmap.value != null &&
                    lastBrowserDetectorRunMs > 0L &&
                    (nowMs - lastBrowserDetectorRunMs) < browserStaticHoldMs

                if (isStaticHold) {
                    browserConsecutiveSkips = 0
                    browserTracker.refreshHold(nowMs)
                    return
                }

                browserConsecutiveSkips = 0
                lastBrowserDetectorRunMs = nowMs
                val inferStart = System.nanoTime() / 1_000_000L
                val result = detector.detect(
                    bitmap = snapshotBitmap,
                    target = activeSettings.blurTarget,
                    powerProfile = activeSettings.powerProfile,
                    streamMode = true,
                    personFilter = activeSettings.personFilter,
                    silhouetteFallbackWhenNoFaces = activeSettings.blurTarget != BlurTarget.EYES_ONLY,
                    occludedNormalizedRegions = lastBrowserNormalizedRegions,
                    aiObservationLevel = activeSettings.aiObservationLevel,
                    confidenceThreshold = activeSettings.confidenceThreshold,
                    immediateClearOnAbsence = activeSettings.immediateClearOnAbsence,
                    facialFeaturesOnly = true
                )
                lastBrowserInferMs = ((System.nanoTime() / 1_000_000L) - inferStart).coerceAtLeast(1L)

                val extracted = PersonMotionTracker.extractTargetBounds(
                    result = result,
                    target = activeSettings.blurTarget,
                    frameWidth = snapshotBitmap.width,
                    frameHeight = snapshotBitmap.height,
                    allowSilhouetteFallback = activeSettings.blurTarget != BlurTarget.EYES_ONLY
                )
                val normalized = extracted.normalizedBounds
                val rejectedNormBrowser = if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN && result.rejectedFaceBounds.isNotEmpty()) {
                    val sw = snapshotBitmap.width.coerceAtLeast(1).toFloat()
                    val sh = snapshotBitmap.height.coerceAtLeast(1).toFloat()
                    result.rejectedFaceBounds.map { rb ->
                        RectF((rb.left / sw).coerceIn(0f, 1f), (rb.top / sh).coerceIn(0f, 1f), (rb.right / sw).coerceIn(0f, 1f), (rb.bottom / sh).coerceIn(0f, 1f))
                    }
                } else {
                    emptyList()
                }
                if (rejectedNormBrowser.isNotEmpty()) {
                    browserTracker.evictTracksOverlapping(rejectedNormBrowser, normalized)
                }

                if (normalized.isNotEmpty()) {
                    lastBrowserNonEmptyMs = nowMs
                    browserConsecutiveEmpty = 0
                } else {
                    browserConsecutiveEmpty++
                }

                val foregroundOcclusionConfirmed = result.hasForegroundPersonPresence
                val backgroundDepartureConfirmed = normalized.isEmpty() &&
                    !foregroundOcclusionConfirmed &&
                    (diff.backgroundScrollDelta >= 12f || rejectedNormBrowser.isNotEmpty())

                val persistence = browserTracker.updateWithPersistence(
                    detectedNormalizedBounds = normalized,
                    nowElapsedMs = nowMs,
                    foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
                    sceneCut = sceneChange == SceneChangeType.SCENE_CUT,
                    backgroundDepartureConfirmed = backgroundDepartureConfirmed,
                    antiFlickerGraceMs = if (activeSettings.immediateClearOnAbsence) 280L else PersonMotionTracker.ANTI_FLICKER_GRACE_MS,
                    occlusionGraceMs = PersonMotionTracker.OCCLUSION_PERSISTENCE_GRACE_MS
                )
                val tracked = persistence.tracks
                val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO
                val finalPredictedNorm = tracked.map { it.predictedBounds(leadScale = 0.68f, padRatio = padRatio) }

                if (finalPredictedNorm.isEmpty()) {
                    lastBrowserNonEmptyMs = 0L
                }

                val previousBrowserNorm = lastBrowserNormalizedRegions
                lastBrowserNormalizedRegions = finalPredictedNorm

                val rects = finalPredictedNorm.map { pred ->
                    RectF(
                        pred.left * viewWidth,
                        pred.top * viewHeight,
                        pred.right * viewWidth,
                        pred.bottom * viewHeight
                    )
                }

                val reuseStaticBrowserOverlay = sceneChange == SceneChangeType.STATIC &&
                    !regionOrEntryChanged &&
                    _browserOverlayBitmap.value != null &&
                    finalPredictedNorm.isNotEmpty() &&
                    previousBrowserNorm.size == finalPredictedNorm.size &&
                    previousBrowserNorm.zip(finalPredictedNorm).all { (prev, next) ->
                        abs(prev.centerX() - next.centerX()) < 0.004f &&
                            abs(prev.centerY() - next.centerY()) < 0.004f &&
                            abs(prev.width() - next.width()) < 0.008f &&
                            abs(prev.height() - next.height()) < 0.008f
                    }

                if (reuseStaticBrowserOverlay) {
                    result.maskBitmap?.recycle()
                    _browserRegions.value = rects
                } else {
                    val overlay = if (finalPredictedNorm.isEmpty()) {
                        null
                    } else {
                        withContext(Dispatchers.Default) {
                            BlurRenderer.renderSelectiveOverlayOnly(
                                source = snapshotBitmap,
                                detection = result,
                                style = activeSettings.blurStyle,
                                target = activeSettings.blurTarget,
                                intensity = activeSettings.blurIntensity,
                                trackedNormalizedRegions = finalPredictedNorm,
                                grayscale = activeSettings.grayscaleBlur,
                                faceMaskShape = FaceMaskShape.SQUARE_BOX,
                                aiAutoBlurStrength = activeSettings.aiAutoBlurStrength
                            )
                        }
                    }
                    result.maskBitmap?.recycle()
                    _browserRegions.value = rects
                    _browserOverlayBitmap.value = overlay
                }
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
            }
    }

    fun clearBrowserOverlays() {
        latestBrowserFrame.getAndSet(null)?.let { dropped ->
            if (!dropped.snapshotBitmap.isRecycled) dropped.snapshotBitmap.recycle()
        }
        browserTracker.reset()
        browserSceneAnalyzer.reset()
        detector.resetTrackingState()
        lastBrowserNonEmptyMs = 0L
        lastBrowserDetectorRunMs = 0L
        browserConsecutiveSkips = 0
        browserConsecutiveEmpty = 0
        lastBrowserNormalizedRegions = emptyList()
        _browserRegions.value = emptyList()
        _browserOverlayBitmap.value = null
        _browserStatsText.value = "تصفح مجاني بلا حدود • جاهز للفحص المحلي"
    }

    override fun onCleared() {
        super.onCleared()
        latestLiveVideoFrame.getAndSet(null)?.let {
            if (!it.frameBitmap.isRecycled) it.frameBitmap.recycle()
        }
        latestLiveCameraFrame.getAndSet(null)?.let {
            if (!it.frameBitmap.isRecycled) it.frameBitmap.recycle()
        }
        latestBrowserFrame.getAndSet(null)?.let {
            if (!it.snapshotBitmap.isRecycled) it.snapshotBitmap.recycle()
        }
        detector.close()
    }

    companion object {
        const val SCAN_RATE_HZ = PersonMotionTracker.SCAN_RATE_HZ
        const val SCAN_INTERVAL_MS = PersonMotionTracker.SCAN_INTERVAL_MS
        const val SCAN_INTERVAL_NANOS = PersonMotionTracker.SCAN_INTERVAL_NANOS
        const val TARGET_FPS = PersonMotionTracker.TARGET_FPS
        const val PERSISTENCE_MS = PersonMotionTracker.PERSISTENCE_MS
        const val TARGET_FRAME_INTERVAL_MS = SCAN_INTERVAL_MS
        const val TARGET_FRAME_INTERVAL_NANOS = SCAN_INTERVAL_NANOS

        fun factory(
            application: Application,
            userId: String = LocalAccountRepository.LOCAL_USER_ID,
            accountRepository: AccountRepository = LocalAccountRepository(),
            adMobManager: AdMobManager = AdMobManager(application.applicationContext),
            unityAdsManager: UnityAdsManager = UnityAdsManager(application.applicationContext),
            fallbackAccountProfile: UserAccountProfile? = LocalAccountRepository.defaultProfile()
        ): ViewModelProvider.Factory = object : ViewModelProvider.Factory {
            @Suppress("UNCHECKED_CAST")
            override fun <T : ViewModel> create(modelClass: Class<T>): T {
                return GhaddViewModel(
                    application = application,
                    currentUserId = userId,
                    accountRepository = accountRepository,
                    adMobManager = adMobManager,
                    unityAdsManager = unityAdsManager,
                    fallbackAccountProfile = fallbackAccountProfile
                ) as T
            }
        }
    }
}
