package com.example.service

import android.app.Activity
import android.app.ActivityManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.ComposeShader
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.PointF
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.DisplayMetrics
import android.util.Log
import android.view.Choreographer
import android.view.Gravity
import android.view.View
import com.aistudio.ghaddalbasar.khfpzm.audit.CandidateSignal
import com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender
import com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine
import android.view.WindowManager
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.content.IntentCompat
import com.example.MainActivity
import com.example.R
import com.example.ai.BlurRenderer
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.HaloMotionTracker
import com.example.ai.PersonDetectorEngine
import com.example.ai.PersonMotionTracker
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedGenderBlurEngine
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditFrameSnapshot
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditRepairAction
import com.aistudio.ghaddalbasar.khfpzm.audit.AuditRepairCommand
import com.aistudio.ghaddalbasar.khfpzm.audit.BlurQualityAuditAgent
import com.aistudio.ghaddalbasar.khfpzm.audit.MlKitIndependentFaceSpotter
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuard
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardAction
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardCommand
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardSnapshot
import com.aistudio.ghaddalbasar.khfpzm.guard.FaceGuardObservation
import com.example.ai.SceneChangeType
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ScreenShieldStatus
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
import com.example.shared.AdaptiveResolutionController
import com.example.shared.BufferedBlurRegion
import com.example.shared.DevicePerformanceTier
import com.example.shared.FaceBlurLayerState
import com.example.shared.NormRect
import com.example.shared.PerFaceBufferHealthSnapshot
import com.example.shared.PerFaceDoubleBufferManager
import com.example.shared.ShieldPipelineMetrics
import com.example.shared.ShieldPipelineTelemetry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

class ScreenShieldService : Service() {

    companion object {
        const val SCAN_RATE_HZ = PersonMotionTracker.SCAN_RATE_HZ
        const val SCAN_INTERVAL_MS = PersonMotionTracker.SCAN_INTERVAL_MS
        const val SCAN_INTERVAL_NANOS = PersonMotionTracker.SCAN_INTERVAL_NANOS
        const val TARGET_FPS = PersonMotionTracker.TARGET_FPS
        const val PERSISTENCE_MS = PersonMotionTracker.PERSISTENCE_MS
        const val TARGET_FRAME_INTERVAL_MS = SCAN_INTERVAL_MS
        const val TARGET_FRAME_INTERVAL_NANOS = SCAN_INTERVAL_NANOS

        const val ACTION_START = "com.example.service.ACTION_START_SHIELD"
        const val ACTION_STOP = "com.example.service.ACTION_STOP_SHIELD"
        const val ACTION_TOGGLE_PAUSE = "com.example.service.ACTION_TOGGLE_PAUSE"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"
        const val EXTRA_MANUAL_START = "extra_manual_start"
        const val EXTRA_FROM_GHADD_APP = "extra_from_ghadd_app"
        const val EXTRA_INITIAL_TARGET_PACKAGE = "extra_initial_target_package"

        private const val CHANNEL_ID = "ghadd_screen_shield_channel"
        private const val NOTIFICATION_ID = 4019
        private const val LOCKED_NOTICE_COOLDOWN_MS = 1800L
        private const val STATUS_PUBLISH_THROTTLE_MS = 250L
        private const val TELEMETRY_PUBLISH_INTERVAL_MS = 400L

        private val _status = MutableStateFlow<ScreenShieldStatus>(ScreenShieldStatus.Inactive)
        val status: StateFlow<ScreenShieldStatus> = _status.asStateFlow()

        private val _telemetry = MutableStateFlow<ShieldPipelineMetrics?>(null)
        val telemetry: StateFlow<ShieldPipelineMetrics?> = _telemetry.asStateFlow()

        fun start(
            context: Context,
            resultCode: Int,
            data: Intent,
            manualStart: Boolean = true,
            initialTargetPackage: String? = null
        ) {
            val intent = Intent(context, ScreenShieldService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_RESULT_CODE, resultCode)
                putExtra(EXTRA_RESULT_DATA, data)
                putExtra(EXTRA_MANUAL_START, manualStart)
                if (!initialTargetPackage.isNullOrBlank()) {
                    putExtra(EXTRA_INITIAL_TARGET_PACKAGE, initialTargetPackage)
                }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stop(context: Context, fromGhaddApp: Boolean = false) {
            val intent = Intent(context, ScreenShieldService::class.java).apply {
                action = ACTION_STOP
                putExtra(EXTRA_FROM_GHADD_APP, fromGhaddApp)
            }
            context.startService(intent)
        }

        fun togglePause(context: Context, fromGhaddApp: Boolean = false) {
            val intent = Intent(context, ScreenShieldService::class.java).apply {
                action = ACTION_TOGGLE_PAUSE
                putExtra(EXTRA_FROM_GHADD_APP, fromGhaddApp)
            }
            context.startService(intent)
        }
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())

    private var settingsRepo: SettingsRepository? = null
    private var currentSettings = AppSettings()
    private lateinit var detector: PersonDetectorEngine

    private var motionTracker = PersonMotionTracker(
        maxMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES,
        holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
        strictExpirationTtlMs = null
    )
    private var haloTracker = HaloMotionTracker(
        maxBlindFollowMs = maxOf(PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS, currentSettings.effectiveStaleBoxTtlMs)
    )
    private val genderStabilizer = TemporalGenderStabilizer(historySize = 5)
    private lateinit var focusedGenderBlurEngine: FocusedGenderBlurEngine
    private val unifiedAuditEngine = UnifiedAuditEngine(
        gracePeriodMs = 2600L,
        motionAlpha = 0.88f,
        lookaheadSec = 0.032f
    )
    private val blurQualityAuditor = BlurQualityAuditAgent(
        onRepairCommands = { commands -> handleAuditRepairCommands(commands) }
    )
    private val aiFaceGuard = AiFaceGuard(
        onRepairCommands = { commands -> handleAiFaceGuardCommands(commands) }
    )
    @Volatile
    private var lastFaceGuardObservations: List<FaceGuardObservation> = emptyList()
    @Volatile
    private var lastConfidenceByTrackId: Map<Int, Float> = emptyMap()
    private val sceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
    private val passiveOutsideAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.4f, sceneCutThreshold = 42.0f)

    private var deviceTier: DevicePerformanceTier = DevicePerformanceTier.BALANCED
    private var adaptiveController = AdaptiveResolutionController(deviceTier, batterySaverActive = false)
    private val pipelineTelemetry = ShieldPipelineTelemetry()
    private val lastTelemetryPublishMsAtomic = AtomicLong(0L)
    private val lastStatusPublishMsAtomic = AtomicLong(0L)
    @Volatile
    private var lastPublishedRegions: Int = -1
    @Volatile
    private var lastPublishedPaused: Boolean = false
    @Volatile
    private var lastPublishedLocked: Boolean = false

    private fun resolveDeviceTier(): DevicePerformanceTier {
        val am = getSystemService(ACTIVITY_SERVICE) as? ActivityManager
        val isLowRam = am?.isLowRamDevice == true
        val memClassMb = am?.memoryClass ?: 256
        val cpuCores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        return AdaptiveResolutionController.resolveDeviceTier(
            isLowRamDevice = isLowRam,
            memoryClassMb = memClassMb,
            cpuCores = cpuCores
        )
    }

    private fun reconfigureTrackersForSettings(s: AppSettings) {
        val absenceFrames = maxOf(s.effectiveAbsenceConfirmFrames, PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES)
        motionTracker = PersonMotionTracker(
            maxMissedFrames = absenceFrames,
            holdGracePeriodMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
            strictExpirationTtlMs = null
        )
        haloTracker = HaloMotionTracker(
            maxBlindFollowMs = maxOf(PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS, s.effectiveStaleBoxTtlMs)
        )
        adaptiveController = AdaptiveResolutionController(
            tier = deviceTier,
            batterySaverActive = s.powerProfile == PowerProfile.BATTERY_SAVER
        )
    }

    private var windowManager: WindowManager? = null
    private var overlayView: ShieldOverlayView? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private data class PendingMlFrame(
        val bitmap: Bitmap,
        val sceneChange: SceneChangeType,
        val backgroundScrollDelta: Float,
        val activeRegionsSnapshot: List<RectF>,
        val capturedAtMs: Long,
        val settingsSnapshot: AppSettings
    )

    private var scanJob: Job? = null
    private var mlWorkerJob: Job? = null

    private var frameChannel = Channel<Unit>(Channel.CONFLATED)
    private var mlWorkChannel = Channel<PendingMlFrame>(
        capacity = Channel.CONFLATED,
        onUndeliveredElement = { dropped ->
            mlQueueDroppedCount.incrementAndGet()
            pipelineTelemetry.onStaleFrameDropped()
            if (!dropped.bitmap.isRecycled) dropped.bitmap.recycle()
        }
    )
    private val mlQueueDroppedCount = AtomicLong(0L)
    private val isMlWorkerBusy = AtomicBoolean(false)
    private val lastDetectorRunMsAtomic = AtomicLong(0L)
    private val captureScratchLock = Any()
    private var reusableRawBitmap: Bitmap? = null
    private var reusableTightBitmap: Bitmap? = null
    private var reusableTightCanvas: Canvas? = null
    private val tightCopyPaint = Paint().apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC)
    }
    private val tightSrcRect = Rect()
    private val tightDstRect = Rect()
    private var shieldStyleScratchBitmap: Bitmap? = null
    private var shieldStyleScratchCanvas: Canvas? = null
    private val shieldStyleScalePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC)
    }
    private val shieldStyleSrcRect = Rect()
    private val shieldStyleDstRect = Rect()

    @Volatile
    private var hasActiveDetections: Boolean = false

    @Volatile
    private var hasLockedOverlayBitmap: Boolean = false

    @Volatile
    private var activeNormalizedRegions: List<RectF> = emptyList()

    @Volatile
    private var activeEyeAnglesDeg: List<Float> = emptyList()

    private var screenWidth = 1080
    private var screenHeight = 1920
    private var screenDensity = DisplayMetrics.DENSITY_DEFAULT
    private var captureWidth = 480
    private var captureHeight = 853
    private var isPaused = false
    @Volatile
    private var isManualSession = true
    @Volatile
    private var isAutoLocked = false
    @Volatile
    private var currentForegroundPackage: String? = null
    @Volatile
    private var isScreenInteractive = true
    private var watchdogJob: Job? = null
    private var lastLockedNoticeMs = 0L

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            mainHandler.post {
                stopShieldInternal()
            }
        }
    }

    private val screenStateReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> {
                    isScreenInteractive = false
                    stopForegroundWatchdog()
                    resetAllTrackingAndOverlay(resetScenes = true)
                }
                Intent.ACTION_SCREEN_ON -> {
                    isScreenInteractive = true
                    if (mediaProjection != null) {
                        startForegroundWatchdog()
                    }
                }
            }
        }
    }
    private var screenReceiverRegistered = false

    override fun onCreate() {
        super.onCreate()
        deviceTier = resolveDeviceTier()
        adaptiveController = AdaptiveResolutionController(deviceTier, batterySaverActive = false)
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(applicationContext)
        detector = PersonDetectorEngine(applicationContext)
        focusedGenderBlurEngine = detector.focusedGenderBlurEngine
        settingsRepo = SettingsRepository(applicationContext)
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        isScreenInteractive = ForegroundAppWatchdog.isScreenInteractive(applicationContext)
        createNotificationChannel()
        runCatching {
            val filter = IntentFilter().apply {
                addAction(Intent.ACTION_SCREEN_OFF)
                addAction(Intent.ACTION_SCREEN_ON)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                registerReceiver(screenStateReceiver, filter, RECEIVER_NOT_EXPORTED)
            } else {
                registerReceiver(screenStateReceiver, filter)
            }
            screenReceiverRegistered = true
        }
        serviceScope.launch {
            settingsRepo?.settingsFlow?.collect { updated ->
                currentSettings = updated
                if (mediaProjection != null && !updated.autoTriggerProtectedApps && isAutoLocked) {
                    isAutoLocked = false
                    publishActiveStatus(
                        detectedRegions = activeNormalizedRegions.size,
                        lastScanMs = (_status.value as? ScreenShieldStatus.Active)?.lastScanMs ?: 0L
                    )
                    updateNotification()
                }
            }
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        setupDisplayMetrics()
        resetAllTrackingAndOverlay(resetScenes = true)
    }

    private fun resetAllTrackingAndOverlay(resetScenes: Boolean = false) {
        hasActiveDetections = false
        hasLockedOverlayBitmap = false
        activeNormalizedRegions = emptyList()
        activeEyeAnglesDeg = emptyList()
        lastDetectorRunMsAtomic.set(0L)
        motionTracker.reset()
        haloTracker.reset()
        genderStabilizer.clear()
        unifiedAuditEngine.clear()
        detector.resetTrackingState()
        if (resetScenes) {
            sceneAnalyzer.reset()
            passiveOutsideAnalyzer.reset()
        }
        mainHandler.post { overlayView?.clearOverlay() }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                val fromGhaddApp = intent.getBooleanExtra(EXTRA_FROM_GHADD_APP, false)
                if (!fromGhaddApp && isStopLockedNow()) {
                    showStopBlockedNotice()
                    updateNotification()
                    return START_STICKY
                }
                stopShieldInternal()
                return START_NOT_STICKY
            }
            ACTION_TOGGLE_PAUSE -> {
                val fromGhaddApp = intent.getBooleanExtra(EXTRA_FROM_GHADD_APP, false)
                if (!fromGhaddApp && !isPaused && isStopLockedNow()) {
                    showStopBlockedNotice()
                    updateNotification()
                    return START_STICKY
                }
                setShieldPaused(!isPaused)
                return START_STICKY
            }
            ACTION_START -> {
                if (!Settings.canDrawOverlays(this)) {
                    _status.value = ScreenShieldStatus.Error("يرجى تفعيل إذن الظهور فوق التطبيقات أولاً.")
                    stopSelf()
                    return START_NOT_STICKY
                }
                val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
                val resultData = IntentCompat.getParcelableExtra(intent, EXTRA_RESULT_DATA, Intent::class.java)
                if (resultCode != Activity.RESULT_OK || resultData == null) {
                    _status.value = ScreenShieldStatus.Error("لم يتم منح إذن التقاط الشاشة.")
                    stopSelf()
                    return START_NOT_STICKY
                }

                isManualSession = intent.getBooleanExtra(EXTRA_MANUAL_START, true)
                val initialPkg = intent.getStringExtra(EXTRA_INITIAL_TARGET_PACKAGE)
                if (!initialPkg.isNullOrBlank()) {
                    currentForegroundPackage = initialPkg
                    isAutoLocked = currentSettings.autoTriggerProtectedApps &&
                        currentSettings.autoShieldPackages.contains(initialPkg)
                } else {
                    isAutoLocked = false
                }
                isPaused = false

                startForegroundWithType()
                setupDisplayMetrics()
                attachOverlayWindow()
                startMediaProjection(resultCode, resultData)
            }
        }
        return START_STICKY
    }

    private fun setShieldPaused(paused: Boolean) {
        if (isPaused == paused) return
        isPaused = paused
        mainHandler.post {
            if (isPaused) {
                overlayView?.clearOverlay()
            }
            overlayView?.visibility = if (isPaused) View.GONE else View.VISIBLE
        }
        if (isPaused) {
            hasActiveDetections = false
            hasLockedOverlayBitmap = false
            activeNormalizedRegions = emptyList()
            activeEyeAnglesDeg = emptyList()
            lastDetectorRunMsAtomic.set(0L)
            motionTracker.reset()
            haloTracker.reset()
            genderStabilizer.clear()
            unifiedAuditEngine.clear()
            sceneAnalyzer.reset()
            passiveOutsideAnalyzer.reset()
        }
        publishActiveStatus(
            detectedRegions = activeNormalizedRegions.size,
            lastScanMs = (_status.value as? ScreenShieldStatus.Active)?.lastScanMs ?: 0L
        )
        updateNotification()
    }

    private fun publishActiveStatus(detectedRegions: Int, lastScanMs: Long, force: Boolean = false) {
        if (mediaProjection == null) return
        val nowMs = SystemClock.elapsedRealtime()
        val stateChanged = force ||
            detectedRegions != lastPublishedRegions ||
            isPaused != lastPublishedPaused ||
            isAutoLocked != lastPublishedLocked
        if (!stateChanged && (nowMs - lastStatusPublishMsAtomic.get()) < STATUS_PUBLISH_THROTTLE_MS) {
            return
        }
        lastStatusPublishMsAtomic.set(nowMs)
        lastPublishedRegions = detectedRegions
        lastPublishedPaused = isPaused
        lastPublishedLocked = isAutoLocked
        _status.value = ScreenShieldStatus.Active(
            isPaused = isPaused,
            detectedRegions = detectedRegions,
            lastScanMs = lastScanMs,
            isAutoLocked = isAutoLocked,
            isManualSession = isManualSession,
            foregroundPackage = currentForegroundPackage
        )
    }

    private fun isStopLockedNow(): Boolean {
        val observed = ForegroundAppWatchdog.queryForegroundPackage(applicationContext)
        if (observed != null) {
            currentForegroundPackage = observed
            if (observed == packageName) {
                isAutoLocked = false
                return false
            }
            if (currentSettings.autoTriggerProtectedApps &&
                currentSettings.autoShieldPackages.contains(observed)
            ) {
                isAutoLocked = true
                return true
            }
        }
        return isAutoLocked && currentForegroundPackage != packageName
    }

    private fun showStopBlockedNotice() {
        val now = SystemClock.elapsedRealtime()
        if (now - lastLockedNoticeMs < LOCKED_NOTICE_COOLDOWN_MS) return
        lastLockedNoticeMs = now
        val message = getString(R.string.auto_shield_stop_blocked_toast)
        mainHandler.post {
            Toast.makeText(applicationContext, message, Toast.LENGTH_SHORT).show()
        }
    }

    private fun startForegroundWatchdog() {
        if (!isScreenInteractive || mediaProjection == null) return
        watchdogJob?.cancel()
        watchdogJob = serviceScope.launch(Dispatchers.Default) {
            while (isActive && isScreenInteractive && mediaProjection != null) {
                val activeSettings = currentSettings
                if (activeSettings.autoTriggerProtectedApps &&
                    activeSettings.autoShieldPackages.isNotEmpty() &&
                    ForegroundAppWatchdog.hasUsageStatsPermission(applicationContext)
                ) {
                    val observed = ForegroundAppWatchdog.queryForegroundPackage(applicationContext)
                    val transition = ForegroundAppWatchdog.evaluateTransition(
                        observedPackage = observed,
                        ownPackageName = packageName,
                        autoShieldEnabled = activeSettings.autoTriggerProtectedApps,
                        targetPackages = activeSettings.autoShieldPackages,
                        isManualSession = isManualSession,
                        currentlyPaused = isPaused,
                        currentlyAutoLocked = isAutoLocked
                    )
                    applyWatchdogTransition(transition)
                }
                delay(ForegroundAppWatchdog.POLL_INTERVAL_MS)
            }
        }
    }

    private fun stopForegroundWatchdog() {
        watchdogJob?.cancel()
        watchdogJob = null
    }

    private fun applyWatchdogTransition(transition: WatchdogTransition) {
        when (transition) {
            WatchdogTransition.NoChange -> Unit
            is WatchdogTransition.InOwnApp -> {
                currentForegroundPackage = transition.foregroundPackage
                if (transition.shouldUnlock) {
                    isAutoLocked = false
                    publishActiveStatus(
                        detectedRegions = activeNormalizedRegions.size,
                        lastScanMs = (_status.value as? ScreenShieldStatus.Active)?.lastScanMs ?: 0L
                    )
                    updateNotification()
                }
            }
            is WatchdogTransition.EnterTargetApp -> {
                currentForegroundPackage = transition.foregroundPackage
                var changed = false
                if (transition.shouldLock) {
                    isAutoLocked = true
                    changed = true
                }
                if (transition.shouldResumeBlur) {
                    setShieldPaused(false)
                    changed = false
                }
                if (changed) {
                    publishActiveStatus(
                        detectedRegions = activeNormalizedRegions.size,
                        lastScanMs = (_status.value as? ScreenShieldStatus.Active)?.lastScanMs ?: 0L
                    )
                    updateNotification()
                }
            }
            is WatchdogTransition.ExitTargetApp -> {
                currentForegroundPackage = transition.foregroundPackage
                var changed = false
                if (transition.shouldUnlock) {
                    isAutoLocked = false
                    changed = true
                }
                if (transition.shouldPauseAutoBlur) {
                    setShieldPaused(true)
                    changed = false
                }
                if (changed) {
                    publishActiveStatus(
                        detectedRegions = activeNormalizedRegions.size,
                        lastScanMs = (_status.value as? ScreenShieldStatus.Active)?.lastScanMs ?: 0L
                    )
                    updateNotification()
                }
            }
        }
    }

    private fun startForegroundWithType() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun setupDisplayMetrics() {
        val metrics = resources.displayMetrics
        screenWidth = metrics.widthPixels.coerceAtLeast(360)
        screenHeight = metrics.heightPixels.coerceAtLeast(640)
        screenDensity = metrics.densityDpi

        val maxSide = max(screenWidth, screenHeight).toFloat()
        val capSide = adaptiveController.currentPlan().captureMaxSidePx.toFloat()
        val scale = (capSide / maxSide).coerceAtMost(1f)
        captureWidth = ((screenWidth * scale).roundToInt() / 2 * 2).coerceAtLeast(360)
        captureHeight = ((screenHeight * scale).roundToInt() / 2 * 2).coerceAtLeast(360)
    }

    private fun attachOverlayWindow() {
        if (overlayView != null) return
        val view = ShieldOverlayView(this)
        val layoutType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            layoutType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
                WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
        }
        runCatching {
            windowManager?.addView(view, params)
            overlayView = view
        }.onFailure {
            _status.value = ScreenShieldStatus.Error("تعذر إنشاء طبقة الحماية فوق التطبيقات.")
            stopShieldInternal()
        }
    }

    private fun startMediaProjection(resultCode: Int, data: Intent) {
        val mgr = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = mgr.getMediaProjection(resultCode, data) ?: run {
            _status.value = ScreenShieldStatus.Error("تعذر بدء التقاط الشاشة.")
            stopShieldInternal()
            return
        }
        mediaProjection = projection
        projection.registerCallback(projectionCallback, mainHandler)

        val thread = HandlerThread("GhaddShieldCaptureThread").apply { start() }
        captureThread = thread
        captureHandler = Handler(thread.looper)

        frameChannel = Channel(Channel.CONFLATED)
        // Triple-buffered ImageReader reduces compositor stalls while acquireLatestImage() still drains to the newest frame only.
        val reader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 3)
        imageReader = reader
        reader.setOnImageAvailableListener({
            frameChannel.trySend(Unit)
        }, captureHandler)

        virtualDisplay = projection.createVirtualDisplay(
            "GhaddScreenShieldDisplay",
            captureWidth,
            captureHeight,
            screenDensity,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            captureHandler
        )

        publishActiveStatus(detectedRegions = 0, lastScanMs = 0L)
        updateNotification()
        startScanLoop()
        startForegroundWatchdog()
    }

    private fun startScanLoop() {
        scanJob?.cancel()
        mlWorkerJob?.cancel()
        mlWorkChannel.close()
        mlWorkChannel = Channel(
            capacity = Channel.CONFLATED,
            onUndeliveredElement = { dropped ->
                mlQueueDroppedCount.incrementAndGet()
                pipelineTelemetry.onStaleFrameDropped()
                if (!dropped.bitmap.isRecycled) dropped.bitmap.recycle()
            }
        )
        mlQueueDroppedCount.set(0L)
        pipelineTelemetry.reset()
        lastTelemetryPublishMsAtomic.set(0L)
        lastStatusPublishMsAtomic.set(0L)
        lastPublishedRegions = -1
        isMlWorkerBusy.set(false)
        hasLockedOverlayBitmap = false
        lastDetectorRunMsAtomic.set(0L)

        val initSettings = currentSettings
        reconfigureTrackersForSettings(initSettings)
        blurQualityAuditor.start()
        aiFaceGuard.start()
        _telemetry.value = pipelineTelemetry.snapshot()

        mlWorkerJob = serviceScope.launch(Dispatchers.Default) {
            var lastRenderedStyle = initSettings.blurStyle
            var lastRenderedIntensity = initSettings.blurIntensity
            var lastRenderedGrayscale = initSettings.grayscaleBlur
            var lastRenderedAutoStrength = initSettings.aiAutoBlurStrength
            var smoothedShieldAiIntensity: Float? = null
            var lastNonEmptyDetectionMs = 0L
            var consecutiveEmptyDetectorScans = 0
            var previousPredictedNorm: List<RectF> = emptyList()

            for (pending in mlWorkChannel) {
                if (!isActive) {
                    if (!pending.bitmap.isRecycled) pending.bitmap.recycle()
                    break
                }
                if (isPaused) {
                    if (!pending.bitmap.isRecycled) pending.bitmap.recycle()
                    continue
                }
                isMlWorkerBusy.set(true)
                val frameBitmap = pending.bitmap
                try {
                    val activeSettings = pending.settingsSnapshot
                    val nowMs = pending.capturedAtMs
                    lastDetectorRunMsAtomic.set(nowMs)
                    val isFullSceneCut = pending.sceneChange == SceneChangeType.SCENE_CUT
                    val hadActive = hasActiveDetections && !isFullSceneCut

                    suspend fun processShieldDetection(
                        rawDetection: com.example.domain.model.DetectionMaskResult,
                        isProvisional: Boolean
                    ) {
                        if (isPaused || !isActive) {
                            if (!isProvisional) rawDetection.maskBitmap?.recycle()
                            return
                        }

                        val (minFemConf, maxFemForMale) = StrictPersonFilterEngine.resolveThresholdsForSettings(
                            personFilter = activeSettings.personFilter,
                            observationLevel = activeSettings.aiObservationLevel,
                            confidenceThreshold = activeSettings.confidenceThreshold
                        )

                        val stabilizedRegions = rawDetection.faceRegions.mapIndexed { idx, region ->
                            val stabilized = genderStabilizer.stabilize(region, idx)
                            if (stabilized.gender != region.gender && stabilized.gender != com.example.domain.model.DetectedGender.UNKNOWN) {
                                when (stabilized.gender) {
                                    com.example.domain.model.DetectedGender.FEMALE ->
                                        stabilized.copy(femaleConfidence = maxOf(stabilized.femaleConfidence, minFemConf))
                                    com.example.domain.model.DetectedGender.MALE ->
                                        stabilized.copy(femaleConfidence = minOf(stabilized.femaleConfidence, maxFemForMale))
                                    com.example.domain.model.DetectedGender.UNKNOWN -> stabilized
                                }
                            } else {
                                stabilized
                            }
                        }
                        val focusedMasks = focusedGenderBlurEngine.refineAndFilterMasks(
                            regions = stabilizedRegions,
                            personFilter = activeSettings.personFilter,
                            blurTarget = activeSettings.blurTarget,
                            nowMs = nowMs,
                            frameBitmap = frameBitmap,
                            sourceWidthPx = frameBitmap.width,
                            sourceHeightPx = frameBitmap.height,
                            isStaticFrame = pending.sceneChange == SceneChangeType.STATIC
                        )
                        if (!isProvisional) {
                            lastConfidenceByTrackId = focusedMasks.associate {
                                it.trackingId to it.appearanceConfidence
                            }
                        }
                        val overrideTrackIds = focusedMasks
                            .asSequence()
                            .filter { it.isOverrideLingerieBody }
                            .map { it.trackingId }
                            .toSet()
                        val overrideMaskByTrackId = focusedMasks
                            .asSequence()
                            .filter { it.isOverrideLingerieBody }
                            .associateBy { it.trackingId }
                        val fwPx = frameBitmap.width.toFloat().coerceAtLeast(1f)
                        val fhPx = frameBitmap.height.toFloat().coerceAtLeast(1f)
                        val promotedStabilized = stabilizedRegions.mapIndexed { idx, region ->
                            val tid = region.trackingId ?: (900_000 + idx)
                            val regionNorm = RectF(
                                (region.bounds.left / fwPx).coerceIn(0f, 1f),
                                (region.bounds.top / fhPx).coerceIn(0f, 1f),
                                (region.bounds.right / fwPx).coerceIn(0f, 1f),
                                (region.bounds.bottom / fhPx).coerceIn(0f, 1f)
                            )
                            val overrideMask = overrideMaskByTrackId[tid] ?: focusedMasks.firstOrNull { m ->
                                m.isOverrideLingerieBody &&
                                    RectF.intersects(m.fullFaceNormBounds, regionNorm)
                            }
                            if (overrideMask != null) {
                                val bodyPx = RectF(
                                    (overrideMask.bodyNormBounds.left * fwPx).coerceIn(0f, fwPx),
                                    (overrideMask.bodyNormBounds.top * fhPx).coerceIn(0f, fhPx),
                                    (overrideMask.bodyNormBounds.right * fwPx).coerceIn(0f, fwPx),
                                    (overrideMask.bodyNormBounds.bottom * fhPx).coerceIn(0f, fhPx)
                                )
                                region.copy(
                                    bounds = bodyPx,
                                    isRevealingBodyOverride = true,
                                    isFullBodyFallback = true,
                                    matchState = com.example.domain.model.TrackMatchState.MATCHED_LOCKED,
                                    isEligibleMatch = true
                                )
                            } else {
                                region
                            }
                        }
                        val hasRevealingBodyOverride = overrideTrackIds.isNotEmpty() ||
                            promotedStabilized.any { it.isRevealingBodyOverride }
                        val filterSelection = StrictPersonFilterEngine.filterRegions(
                            regions = promotedStabilized,
                            personFilter = activeSettings.personFilter,
                            minFemaleConfidence = minFemConf,
                            maxFemaleConfidenceForMale = maxFemForMale,
                            blurUnknownFallback = (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN)
                        )
                        val baseFiltered = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            promotedStabilized
                        } else {
                            filterSelection.acceptedRegions
                        }
                        val lockedFiltered = StrictPersonFilterEngine.filterStrictlyLockedEligible(baseFiltered)
                        val overrideOnly = promotedStabilized.filter { it.isRevealingBodyOverride }
                        val filteredRegions = (lockedFiltered + overrideOnly).distinctBy {
                            it.trackingId ?: it.hashCode()
                        }
                        if (!isProvisional) {
                            val selectedKeys = filteredRegions.asSequence()
                                .map { it.trackingId ?: it.hashCode() }
                                .toSet()
                            lastFaceGuardObservations = promotedStabilized.mapIndexed { idx, reg ->
                                val key = reg.trackingId ?: reg.hashCode()
                                val tid = reg.trackingId ?: (900_000 + idx)
                                val nl = (reg.bounds.left / fwPx).coerceIn(0f, 1f)
                                val nt = (reg.bounds.top / fhPx).coerceIn(0f, 1f)
                                val nr = (reg.bounds.right / fwPx).coerceIn(nl, 1f)
                                val nb = (reg.bounds.bottom / fhPx).coerceIn(nt, 1f)
                                FaceGuardObservation(
                                    rawTrackId = tid,
                                    normBounds = NormRect(nl, nt, nr, nb),
                                    gender = reg.gender,
                                    isSelectedByPipeline = key in selectedKeys,
                                    isOverrideLingerieBody = reg.isRevealingBodyOverride
                                )
                            }
                        }
                        val oppositeShieldGender = when (activeSettings.personFilter) {
                            PersonFilter.WOMEN_ONLY -> com.example.domain.model.DetectedGender.MALE
                            PersonFilter.MEN_ONLY -> com.example.domain.model.DetectedGender.FEMALE
                            PersonFilter.WOMEN_AND_MEN -> com.example.domain.model.DetectedGender.UNKNOWN
                        }
                        val oppositeShieldBounds = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            emptyList()
                        } else {
                            promotedStabilized
                                .filter { it.gender == oppositeShieldGender && !it.isRevealingBodyOverride }
                                .map { it.bounds }
                        }
                        val rejectedForShieldEviction = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            emptyList()
                        } else {
                            (rawDetection.rejectedFaceBounds + oppositeShieldBounds).distinct()
                        }
                        val allRejected = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                            rawDetection.rejectedFaceBounds
                        } else {
                            (rawDetection.rejectedFaceBounds + filterSelection.rejectedBounds).distinct()
                        }

                        val result = rawDetection.copy(
                            faceRegions = filteredRegions,
                            faceBounds = filteredRegions.map { it.bounds },
                            detectedFacesCount = filteredRegions.size,
                            rejectedFaceBounds = allRejected
                        )

                        val allowBodySilhouette = activeSettings.blurTarget != BlurTarget.EYES_ONLY &&
                            (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN || filteredRegions.isNotEmpty())
                        val extracted = PersonMotionTracker.extractTargetBounds(
                            result = result,
                            target = activeSettings.blurTarget,
                            frameWidth = frameBitmap.width,
                            frameHeight = frameBitmap.height,
                            allowSilhouetteFallback = allowBodySilhouette
                        )

                        if (isProvisional && extracted.normalizedBounds.isEmpty()) {
                            return
                        }

                        val rejectedNormBounds = rejectedForShieldEviction.map { rb ->
                            RectF(
                                (rb.left / frameBitmap.width.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f),
                                (rb.top / frameBitmap.height.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f),
                                (rb.right / frameBitmap.width.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f),
                                (rb.bottom / frameBitmap.height.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f)
                            )
                        }

                        if (!isProvisional &&
                            activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN &&
                            rejectedNormBounds.isNotEmpty()
                        ) {
                            motionTracker.evictTracksOverlapping(rejectedNormBounds, extracted.normalizedBounds)
                            haloTracker.evictSignaturesOverlapping(rejectedNormBounds, extracted.normalizedBounds)
                        }

                        if (!isProvisional) {
                            if (extracted.normalizedBounds.isNotEmpty()) {
                                lastNonEmptyDetectionMs = nowMs
                                consecutiveEmptyDetectorScans = 0
                                detector.clearReacquisitionSweep()
                            } else {
                                consecutiveEmptyDetectorScans++
                                if (consecutiveEmptyDetectorScans >= 2 && hadActive) {
                                    detector.triggerReacquisitionSweep(nowMs)
                                }
                            }
                        }

                        val haloBounds = if (!isProvisional &&
                            extracted.normalizedBounds.isEmpty() &&
                            hadActive &&
                            pending.activeRegionsSnapshot.isNotEmpty() &&
                            !isFullSceneCut &&
                            rejectedNormBounds.isEmpty() &&
                            pending.backgroundScrollDelta < 18f
                        ) {
                            haloTracker.trackViaHalo(
                                bitmap = frameBitmap,
                                occludedRegions = pending.activeRegionsSnapshot,
                                target = activeSettings.blurTarget,
                                nowElapsedMs = nowMs
                            )
                        } else {
                            emptyList()
                        }

                        val foregroundOcclusionConfirmed = result.hasForegroundPersonPresence || haloBounds.isNotEmpty()
                        val hasRemainingTracks = motionTracker.currentTracks().isNotEmpty()
                        val backgroundDepartureConfirmed = !isProvisional &&
                            extracted.normalizedBounds.isEmpty() &&
                            !foregroundOcclusionConfirmed &&
                            ((!hasRemainingTracks && pending.backgroundScrollDelta >= 18f) ||
                                (!hasRemainingTracks && rejectedNormBounds.isNotEmpty()) ||
                                (!activeSettings.immediateClearOnAbsence &&
                                    consecutiveEmptyDetectorScans >= 12 &&
                                    pending.backgroundScrollDelta >= 28f))

                        val trackingInputBounds = if (extracted.normalizedBounds.isNotEmpty()) {
                            extracted.normalizedBounds
                        } else {
                            haloBounds
                        }

                        val persistence = motionTracker.updateWithPersistence(
                            detectedNormalizedBounds = trackingInputBounds,
                            nowElapsedMs = nowMs,
                            foregroundOcclusionConfirmed = foregroundOcclusionConfirmed,
                            sceneCut = false,
                            backgroundDepartureConfirmed = backgroundDepartureConfirmed,
                            antiFlickerGraceMs = maxOf(
                                PERSISTENCE_MS,
                                PersonMotionTracker.VIDEO_ANTI_FLICKER_GRACE_MS
                            ),
                            occlusionGraceMs = PersonMotionTracker.VIDEO_OCCLUSION_GRACE_MS,
                            maxHoldMissedFrames = PersonMotionTracker.VIDEO_MAX_HOLD_MISSED_FRAMES
                        )

                        val tracked = persistence.tracks
                        if (!isProvisional && (persistence.clearedBySceneCutOrDeparture || tracked.isEmpty())) {
                            haloTracker.reset()
                            if (persistence.clearedBySceneCutOrDeparture) {
                                genderStabilizer.clear()
                            }
                            previousPredictedNorm = emptyList()
                        }
                        if (!isProvisional && tracked.isNotEmpty() && extracted.normalizedBounds.isNotEmpty()) {
                            haloTracker.updateSignatures(
                                bitmap = frameBitmap,
                                tracks = tracked,
                                occludedRegions = pending.activeRegionsSnapshot,
                                target = activeSettings.blurTarget
                            )
                        }

                        val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) {
                            0.08f
                        } else {
                            PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO
                        }
                        val leadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.84f else 0.82f
                        val isBand = activeSettings.blurTarget == BlurTarget.EYES_ONLY
                        val predictedNorm = tracked.map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio) }
                        val velocities = if (predictedNorm.size == tracked.size) {
                            tracked.map { it.velocityX to it.velocityY }
                        } else {
                            emptyList()
                        }
                        val velocitiesPerSec = if (predictedNorm.size == tracked.size) {
                            tracked.map { it.velocityPerSecX to it.velocityPerSecY }
                        } else {
                            emptyList()
                        }
                        val accelPerSec = if (predictedNorm.size == tracked.size) {
                            tracked.map { it.accelPerSecX to it.accelPerSecY }
                        } else {
                            emptyList()
                        }
                        val trackIds = tracked.map { it.trackId }
                        val activeWatchdogMs = maxOf(2600L, PERSISTENCE_MS + 800L)

                        val styleChanged = activeSettings.blurStyle != lastRenderedStyle ||
                            activeSettings.aiAutoBlurStrength != lastRenderedAutoStrength ||
                            (!activeSettings.aiAutoBlurStrength &&
                                abs(activeSettings.blurIntensity - lastRenderedIntensity) > 0.04f) ||
                            activeSettings.grayscaleBlur != lastRenderedGrayscale

                        val maxDisp = computeMaxDisplacement(previousPredictedNorm, predictedNorm)
                        val hasAnyVelocity = tracked.any { abs(it.velocityX) > 0.002f || abs(it.velocityY) > 0.002f }
                        val overrideNeedsStrongerLayer = hasRevealingBodyOverride && lastRenderedIntensity < 0.99f
                        val reuseStaticLayer = !isProvisional &&
                            hasLockedOverlayBitmap &&
                            !styleChanged &&
                            !overrideNeedsStrongerLayer &&
                            pending.sceneChange == SceneChangeType.STATIC &&
                            maxDisp < 0.003f &&
                            !hasAnyVelocity &&
                            predictedNorm.isNotEmpty()

                        val shouldRenderBlurLayer = predictedNorm.isNotEmpty() && !reuseStaticLayer
                        hasActiveDetections = predictedNorm.isNotEmpty()
                        activeNormalizedRegions = predictedNorm

                        val rawShieldIntensity = if (shouldRenderBlurLayer) {
                            BlurRenderer.resolveEffectiveBlurIntensity(
                                source = frameBitmap,
                                detection = result,
                                target = activeSettings.blurTarget,
                                baseIntensity = activeSettings.blurIntensity,
                                aiAutoStrengthEnabled = activeSettings.aiAutoBlurStrength,
                                trackedNormalizedRegions = predictedNorm
                            )
                        } else {
                            lastRenderedIntensity
                        }
                        val effectiveShieldIntensity = if (hasRevealingBodyOverride && shouldRenderBlurLayer) {
                            // Supreme OVERRIDE_LINGERIE_BODY rule: force maximum dense full-body blur (1.0f).
                            FocusedGenderBlurEngine.OVERRIDE_HEAVY_BLUR_INTENSITY
                        } else if (activeSettings.aiAutoBlurStrength && shouldRenderBlurLayer) {
                            val prev = smoothedShieldAiIntensity
                            val next = if (prev == null) rawShieldIntensity else (prev * 0.72f + rawShieldIntensity * 0.28f)
                            smoothedShieldAiIntensity = next
                            next
                        } else {
                            if (!activeSettings.aiAutoBlurStrength) smoothedShieldAiIntensity = null
                            if (shouldRenderBlurLayer) activeSettings.blurIntensity else lastRenderedIntensity
                        }

                        val isSolidStyle = isSolidOverlayStyle(activeSettings.blurStyle)
                        val blurPlan = adaptiveController.currentPlan()
                        val styledLayer = if (shouldRenderBlurLayer && !isSolidStyle) {
                            val styleSource = downscaleForShieldBlurLayer(
                                source = frameBitmap,
                                maxSide = if (isProvisional) {
                                    blurPlan.provisionalBlurLayerMaxSidePx
                                } else {
                                    blurPlan.blurLayerMaxSidePx
                                }
                            )
                            BlurRenderer.createStyledBackgroundLayer(
                                source = styleSource,
                                style = activeSettings.blurStyle,
                                intensity = effectiveShieldIntensity,
                                grayscale = activeSettings.grayscaleBlur,
                                referenceGaussianStyle = true,
                                target = activeSettings.blurTarget
                            )
                        } else {
                            null
                        }
                        if (!isProvisional) {
                            rawDetection.maskBitmap?.recycle()
                        }

                        val trackRotationAngles = isBand || activeSettings.blurTarget == BlurTarget.FULL_FACE
                        val angles = if (trackRotationAngles && extracted.eyeAnglesDeg.size == predictedNorm.size) {
                            extracted.eyeAnglesDeg
                        } else if (trackRotationAngles && activeEyeAnglesDeg.size == predictedNorm.size) {
                            activeEyeAnglesDeg
                        } else {
                            List(predictedNorm.size) { 0f }
                        }
                        activeEyeAnglesDeg = angles
                        previousPredictedNorm = predictedNorm

                        if (predictedNorm.isEmpty()) {
                            hasLockedOverlayBitmap = false
                        } else if (styledLayer != null || isSolidStyle) {
                            hasLockedOverlayBitmap = true
                        }

                        lastRenderedStyle = activeSettings.blurStyle
                        lastRenderedIntensity = effectiveShieldIntensity
                        lastRenderedGrayscale = activeSettings.grayscaleBlur
                        lastRenderedAutoStrength = activeSettings.aiAutoBlurStrength

                        // Off-UI-Thread Per-Face Ping-Pong Prep: slice each face's cropped bitmap
                        // right here on the background worker so the UI thread only performs an atomic swap!
                        val preSlicedByTrackId = HashMap<Int, Pair<Bitmap, NormRect>>(predictedNorm.size)
                        if (styledLayer != null && !styledLayer.isRecycled && predictedNorm.isNotEmpty()) {
                            for (i in predictedNorm.indices) {
                                val tid = trackIds.getOrElse(i) { -(i + 1) }
                                val r = predictedNorm[i]
                                val (cropBmp, cropNorm) = ShieldOverlayView.sliceFaceBitmap(
                                    styledLayer,
                                    NormRect(r.left, r.top, r.right, r.bottom)
                                )
                                if (cropBmp != null) {
                                    preSlicedByTrackId[tid] = cropBmp to cropNorm
                                }
                            }
                            if (preSlicedByTrackId.isNotEmpty() && !styledLayer.isRecycled) {
                                styledLayer.recycle()
                            }
                        }
                        val handoffFullBitmap = if (preSlicedByTrackId.isEmpty()) styledLayer else null

                        mainHandler.post {
                            val view = overlayView
                            if (view == null) {
                                for ((bmp, _) in preSlicedByTrackId.values) {
                                    if (!bmp.isRecycled) bmp.recycle()
                                }
                                if (handoffFullBitmap != null && !handoffFullBitmap.isRecycled) {
                                    handoffFullBitmap.recycle()
                                }
                            } else {
                                view.updateTrackConfidences(lastConfidenceByTrackId)
                                view.updateTargets(
                                    normalizedRects = predictedNorm,
                                    anglesDeg = angles,
                                    isHorizontalBand = isBand,
                                    blurStyle = lastRenderedStyle,
                                    blurIntensity = lastRenderedIntensity,
                                    grayscaleBlur = lastRenderedGrayscale,
                                    styledBitmap = handoffFullBitmap,
                                    keepExistingBitmapIfNull = !isSolidStyle && handoffFullBitmap == null && preSlicedByTrackId.isEmpty() && predictedNorm.isNotEmpty(),
                                    normalizedVelocities = velocities,
                                    normalizedVelocitiesPerSec = velocitiesPerSec,
                                    normalizedAccelPerSec = accelPerSec,
                                    trackIds = trackIds,
                                    watchdogTtlMs = activeWatchdogMs,
                                    normalizedContours = emptyList(),
                                    keepExistingContours = !isBand,
                                    keepExistingAngles = isBand && extracted.eyeAnglesDeg.size != predictedNorm.size,
                                    showTrackingIndicator = activeSettings.showTrackingIndicator,
                                    preSlicedFaceBitmaps = preSlicedByTrackId
                                )
                            }
                        }
                    }

                    val detectStartMs = SystemClock.elapsedRealtime()
                    val adaptivePlan = adaptiveController.currentPlan()
                    val scanCapPx = if (detector.isReacquisitionSweepActive(detectStartMs)) {
                        adaptivePlan.reacquisitionMaxSidePx
                    } else {
                        adaptivePlan.mlInputMaxSidePx
                    }
                    val rawDetection = detector.detect(
                        bitmap = frameBitmap,
                        target = activeSettings.blurTarget,
                        powerProfile = activeSettings.powerProfile,
                        streamMode = true,
                        personFilter = activeSettings.personFilter,
                        silhouetteFallbackWhenNoFaces = activeSettings.blurTarget != BlurTarget.EYES_ONLY &&
                            activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN,
                        occludedNormalizedRegions = pending.activeRegionsSnapshot,
                        aiObservationLevel = activeSettings.aiObservationLevel,
                        confidenceThreshold = activeSettings.confidenceThreshold,
                        immediateClearOnAbsence = activeSettings.immediateClearOnAbsence,
                        facialFeaturesOnly = false,
                        maxScanDimensionPx = scanCapPx,
                        onProvisionalResult = { provisional ->
                            processShieldDetection(provisional, isProvisional = true)
                        }
                    )
                    processShieldDetection(rawDetection, isProvisional = false)
                    val auditNowMs = SystemClock.elapsedRealtime()
                    submitFrameToQualityAuditor(
                        frameBitmap = frameBitmap,
                        activeSettings = activeSettings,
                        primaryDetectedCount = rawDetection.detectedFacesCount,
                        isStaticScene = pending.sceneChange == SceneChangeType.STATIC,
                        nowMs = auditNowMs
                    )
                    submitFrameToAiFaceGuard(
                        frameBitmap = frameBitmap,
                        activeSettings = activeSettings,
                        observations = lastFaceGuardObservations,
                        isStaticScene = pending.sceneChange == SceneChangeType.STATIC,
                        nowMs = auditNowMs
                    )
                    val detectDoneMs = SystemClock.elapsedRealtime()
                    val detectLatencyMs = (detectDoneMs - detectStartMs).coerceAtLeast(1L)
                    val updatedPlan = adaptiveController.recordInferenceLatency(detectLatencyMs, detectDoneMs)
                    pipelineTelemetry.onFrameProcessed(
                        latencyMs = detectLatencyMs,
                        nowMs = detectDoneMs,
                        hasActiveBlur = hasActiveDetections,
                        mlMaxSidePx = updatedPlan.mlInputMaxSidePx,
                        confirmedSceneCut = isFullSceneCut
                    )
                    if ((detectDoneMs - lastTelemetryPublishMsAtomic.get()) >= TELEMETRY_PUBLISH_INTERVAL_MS) {
                        lastTelemetryPublishMsAtomic.set(detectDoneMs)
                        _telemetry.value = pipelineTelemetry.snapshot()
                    }
                } finally {
                    if (!frameBitmap.isRecycled) frameBitmap.recycle()
                    isMlWorkerBusy.set(false)
                }
            }
            shieldStyleScratchBitmap?.let { if (!it.isRecycled) it.recycle() }
            shieldStyleScratchBitmap = null
            shieldStyleScratchCanvas = null
        }

        scanJob = serviceScope.launch {
            var lastFilter = initSettings.personFilter
            var lastTarget = initSettings.blurTarget
            var lastObsLevel = initSettings.aiObservationLevel
            var lastConfThreshold = initSettings.confidenceThreshold
            var lastImmediateClear = initSettings.immediateClearOnAbsence
            var lastPowerProfile = initSettings.powerProfile
            var lastStyleSig = buildStyleSignature(initSettings)
            var lastUiPushMs = 0L
            var lastUiPushedNorm: List<RectF> = emptyList()
            var lastMlDispatchMs = 0L
            var consecutiveSceneCutFrames = 0

            try {
                while (isActive) {
                    val activeSettings = currentSettings
                    val filterChanged = activeSettings.personFilter != lastFilter
                    val targetChanged = activeSettings.blurTarget != lastTarget
                    val obsChanged = activeSettings.aiObservationLevel != lastObsLevel
                    val confChanged = abs(activeSettings.confidenceThreshold - lastConfThreshold) > 0.01f
                    val immediateClearChanged = activeSettings.immediateClearOnAbsence != lastImmediateClear
                    val powerProfileChanged = activeSettings.powerProfile != lastPowerProfile

                    if (powerProfileChanged && !(filterChanged || targetChanged || obsChanged || confChanged || immediateClearChanged)) {
                        lastPowerProfile = activeSettings.powerProfile
                        adaptiveController = AdaptiveResolutionController(
                            tier = deviceTier,
                            batterySaverActive = activeSettings.powerProfile == PowerProfile.BATTERY_SAVER
                        )
                    }

                    if (filterChanged || targetChanged || obsChanged || confChanged || immediateClearChanged) {
                        lastFilter = activeSettings.personFilter
                        lastTarget = activeSettings.blurTarget
                        lastObsLevel = activeSettings.aiObservationLevel
                        lastConfThreshold = activeSettings.confidenceThreshold
                        lastImmediateClear = activeSettings.immediateClearOnAbsence
                        lastPowerProfile = activeSettings.powerProfile
                        reconfigureTrackersForSettings(activeSettings)
                        motionTracker.reset()
                        haloTracker.reset()
                        genderStabilizer.clear()
                        unifiedAuditEngine.clear()
                        detector.resetTrackingState()
                        sceneAnalyzer.reset()
                        passiveOutsideAnalyzer.reset()
                        hasActiveDetections = false
                        hasLockedOverlayBitmap = false
                        activeNormalizedRegions = emptyList()
                        activeEyeAnglesDeg = emptyList()
                        lastDetectorRunMsAtomic.set(0L)
                        mainHandler.post { overlayView?.clearOverlay() }
                    }

                    if (isPaused) {
                        delay(250L)
                        continue
                    }

                    val styleSig = buildStyleSignature(activeSettings)
                    val styleChanged = styleSig != lastStyleSig
                    if (styleChanged) {
                        lastStyleSig = styleSig
                    }

                    withTimeoutOrNull(4L) {
                        frameChannel.receive()
                    }

                    val loopStart = SystemClock.elapsedRealtime()
                    val nowNanos = System.nanoTime()
                    val frameBitmap = acquireLatestFrameBitmap()

                    var dispatchBitmap: Bitmap? = null
                    var dispatchedSceneChange = SceneChangeType.STATIC
                    var dispatchedScrollDelta = 0f

                    val loopPlan = adaptiveController.currentPlan()
                    if (frameBitmap != null) {
                        pipelineTelemetry.onFrameCaptured()
                        val maskedRegions = if (hasActiveDetections) activeNormalizedRegions else emptyList()
                        val diff = sceneAnalyzer.analyzeContextualDiff(
                            bitmap = frameBitmap,
                            trackedNormalizedRegions = activeNormalizedRegions,
                            maskedOverlayRegions = maskedRegions
                        )
                        dispatchedSceneChange = diff.changeType
                        dispatchedScrollDelta = diff.backgroundScrollDelta
                        val isFullSceneCut = dispatchedSceneChange == SceneChangeType.SCENE_CUT

                        val confirmedFullSceneCut = if (isFullSceneCut) {
                            consecutiveSceneCutFrames++
                            !hasActiveDetections || consecutiveSceneCutFrames >= 2
                        } else {
                            consecutiveSceneCutFrames = 0
                            false
                        }
                        if (isFullSceneCut && !confirmedFullSceneCut) {
                            dispatchedSceneChange = SceneChangeType.MOTION
                        }
                        if (confirmedFullSceneCut && hasActiveDetections) {
                            consecutiveSceneCutFrames = 0
                            motionTracker.reset()
                            haloTracker.reset()
                            genderStabilizer.clear()
                            unifiedAuditEngine.clear()
                            detector.resetTrackingState()
                            hasActiveDetections = false
                            hasLockedOverlayBitmap = false
                            activeNormalizedRegions = emptyList()
                            activeEyeAnglesDeg = emptyList()
                            lastDetectorRunMsAtomic.set(0L)
                            mainHandler.post { overlayView?.clearOverlay() }
                        }

                        val shouldEnqueueNow = !isMlWorkerBusy.get() ||
                            dispatchedSceneChange != SceneChangeType.STATIC ||
                            diff.newEntryDetected ||
                            diff.backgroundScrollDelta >= 8f ||
                            diff.regionVisualChanges.any { it } ||
                            (loopStart - lastMlDispatchMs) >= loopPlan.minMlEnqueueIntervalMs

                        if (shouldEnqueueNow) {
                            val inReacquireSweep = detector.isReacquisitionSweepActive(loopStart)
                            lastMlDispatchMs = loopStart
                            val mlMaxSide = if (inReacquireSweep) {
                                loopPlan.reacquisitionMaxSidePx
                            } else {
                                loopPlan.mlInputMaxSidePx
                            }
                            dispatchBitmap = cloneForMlWorker(frameBitmap, maxSide = mlMaxSide)
                        }
                    }

                    if (dispatchBitmap != null) {
                        val sent = mlWorkChannel.trySend(
                            PendingMlFrame(
                                bitmap = dispatchBitmap,
                                sceneChange = dispatchedSceneChange,
                                backgroundScrollDelta = dispatchedScrollDelta,
                                activeRegionsSnapshot = activeNormalizedRegions,
                                capturedAtMs = loopStart,
                                settingsSnapshot = activeSettings
                            )
                        )
                        if (sent.isFailure) {
                            mlQueueDroppedCount.incrementAndGet()
                            pipelineTelemetry.onStaleFrameDropped()
                            if (!dispatchBitmap.isRecycled) dispatchBitmap.recycle()
                        }
                    }

                    // Continuous 2000Hz-cadence prediction updates independent of ML worker inference latency
                    val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) {
                        0.08f
                    } else {
                        PersonMotionTracker.DEFAULT_SAFETY_PADDING_RATIO
                    }
                    val leadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.84f else 0.82f
                    val isBand = activeSettings.blurTarget == BlurTarget.EYES_ONLY
                    val uiWatchdogTtlMs = maxOf(2600L, PERSISTENCE_MS + 800L)

                    val interpolatedTracks = if (hasActiveDetections) {
                        motionTracker.interpolateTrackedRegionsAtNanos(
                            nowElapsedNanos = nowNanos,
                            leadScale = leadScale,
                            padRatio = padRatio
                        )
                    } else {
                        emptyList()
                    }

                    if (hasActiveDetections && interpolatedTracks.isEmpty()) {
                        hasActiveDetections = false
                        hasLockedOverlayBitmap = false
                        activeNormalizedRegions = emptyList()
                        activeEyeAnglesDeg = emptyList()
                        mainHandler.post { overlayView?.clearOverlay() }
                    } else if (interpolatedTracks.isNotEmpty()) {
                        val predictedNorm = interpolatedTracks.map { it.bounds }
                        activeNormalizedRegions = predictedNorm
                        val hasVelocity = hasSignificantVelocity(interpolatedTracks)
                        val uiMoved = hasSignificantFrameDelta(lastUiPushedNorm, predictedNorm)
                        if (hasVelocity || uiMoved || dispatchedSceneChange != SceneChangeType.STATIC) {
                            lastUiPushMs = loopStart
                            lastUiPushedNorm = predictedNorm
                            val vel = interpolatedTracks.map { it.velocityX to it.velocityY }
                            val velSec = interpolatedTracks.map { it.velocityPerSecX to it.velocityPerSecY }
                            val accelSec = interpolatedTracks.map { it.accelPerSecX to it.accelPerSecY }
                            val trackIds = interpolatedTracks.map { it.trackId }
                            val trackRotationAngles = isBand || activeSettings.blurTarget == BlurTarget.FULL_FACE
                            val angles = if (trackRotationAngles && activeEyeAnglesDeg.size == predictedNorm.size) {
                                activeEyeAnglesDeg
                            } else {
                                List(predictedNorm.size) { 0f }
                            }
                            val isSolidStyle = isSolidOverlayStyle(activeSettings.blurStyle)
                            mainHandler.post {
                                overlayView?.updateTargets(
                                    normalizedRects = predictedNorm,
                                    anglesDeg = angles,
                                    isHorizontalBand = isBand,
                                    blurStyle = activeSettings.blurStyle,
                                    blurIntensity = activeSettings.blurIntensity,
                                    grayscaleBlur = activeSettings.grayscaleBlur,
                                    styledBitmap = null,
                                    keepExistingBitmapIfNull = !isSolidStyle,
                                    normalizedVelocities = vel,
                                    normalizedVelocitiesPerSec = velSec,
                                    normalizedAccelPerSec = accelSec,
                                    trackIds = trackIds,
                                    watchdogTtlMs = uiWatchdogTtlMs,
                                    normalizedContours = emptyList(),
                                    keepExistingContours = !isBand,
                                    keepExistingAngles = isBand,
                                    showTrackingIndicator = activeSettings.showTrackingIndicator
                                )
                            }
                        } else if (loopStart - lastUiPushMs >= 30L) {
                            lastUiPushMs = loopStart
                            mainHandler.post { overlayView?.touchHeartbeat() }
                        }
                    }

                    val elapsed = (SystemClock.elapsedRealtime() - loopStart).coerceAtLeast(1L)
                    publishActiveStatus(
                        detectedRegions = activeNormalizedRegions.size,
                        lastScanMs = elapsed
                    )

                    val loopDelayMs = if (hasActiveDetections || dispatchedSceneChange != SceneChangeType.STATIC) {
                        loopPlan.motionLoopDelayMs
                    } else {
                        loopPlan.idleLoopDelayMs
                    }
                    delay(loopDelayMs)
                }
            } finally {
                releaseCaptureScratchBitmaps()
            }
        }
    }

    private fun buildStyleSignature(s: AppSettings): String =
        "${s.blurStyle.name}|${s.blurIntensity}|${s.aiAutoBlurStrength}|${s.grayscaleBlur}|${s.blurTarget.name}|${s.showTrackingIndicator}"

    private fun computeMaxDisplacement(prev: List<RectF>, next: List<RectF>): Float {
        if (prev.size != next.size || prev.isEmpty()) return 1f
        var maxD = 0f
        for (i in prev.indices) {
            val a = prev[i]
            val b = next[i]
            val d = maxOf(
                abs(a.left - b.left),
                abs(a.top - b.top),
                abs(a.right - b.right),
                abs(a.bottom - b.bottom)
            )
            if (d > maxD) maxD = d
        }
        return maxD
    }

    private fun hasSignificantVelocity(tracks: List<com.example.ai.TrackedPersonRegion>): Boolean {
        val threshold = com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC
        for (i in tracks.indices) {
            val t = tracks[i]
            if (abs(t.velocityPerSecX) >= threshold || abs(t.velocityPerSecY) >= threshold) {
                return true
            }
        }
        return false
    }

    private fun hasSignificantFrameDelta(prev: List<RectF>, next: List<RectF>): Boolean {
        if (prev.size != next.size) return true
        for (i in prev.indices) {
            val a = prev[i]
            val b = next[i]
            if (abs(b.centerX() - a.centerX()) >= 0.003f ||
                abs(b.centerY() - a.centerY()) >= 0.003f ||
                abs(b.width() - a.width()) >= 0.004f ||
                abs(b.height() - a.height()) >= 0.004f
            ) {
                return true
            }
        }
        return false
    }

    private fun cloneForMlWorker(source: Bitmap, maxSide: Int): Bitmap? {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return null
        val curMax = max(source.width, source.height)
        return runCatching {
            if (curMax > maxSide) {
                val scale = maxSide.toFloat() / curMax.toFloat()
                val w = (source.width * scale).roundToInt().coerceAtLeast(64)
                val h = (source.height * scale).roundToInt().coerceAtLeast(64)
                Bitmap.createScaledBitmap(source, w, h, true)
            } else {
                source.copy(Bitmap.Config.ARGB_8888, false)
            }
        }.getOrNull()
    }

    private fun downscaleForShieldBlurLayer(source: Bitmap, maxSide: Int): Bitmap {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return source
        val curMax = max(source.width, source.height)
        if (curMax <= maxSide) return source
        val scale = maxSide.toFloat() / curMax.toFloat()
        val w = (source.width * scale).roundToInt().coerceAtLeast(64)
        val h = (source.height * scale).roundToInt().coerceAtLeast(64)
        return runCatching {
            var scratch = shieldStyleScratchBitmap
            var canvas = shieldStyleScratchCanvas
            if (scratch == null || scratch.isRecycled || scratch.width != w || scratch.height != h) {
                if (scratch != null && !scratch.isRecycled) scratch.recycle()
                scratch = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                canvas = Canvas(scratch)
                shieldStyleScratchBitmap = scratch
                shieldStyleScratchCanvas = canvas
            } else if (canvas == null) {
                canvas = Canvas(scratch)
                shieldStyleScratchCanvas = canvas
            }
            shieldStyleSrcRect.set(0, 0, source.width, source.height)
            shieldStyleDstRect.set(0, 0, w, h)
            canvas.drawBitmap(source, shieldStyleSrcRect, shieldStyleDstRect, shieldStyleScalePaint)
            scratch
        }.getOrDefault(source)
    }

    private fun isSolidOverlayStyle(style: BlurStyle): Boolean =
        style == BlurStyle.FROSTED_SOLID || style == BlurStyle.SOLID_BLACK || style == BlurStyle.SOLID_GRAY

    private fun releaseCaptureScratchBitmaps() {
        synchronized(captureScratchLock) {
            reusableRawBitmap?.let { if (!it.isRecycled) it.recycle() }
            reusableRawBitmap = null
            reusableTightBitmap?.let { if (!it.isRecycled) it.recycle() }
            reusableTightBitmap = null
            reusableTightCanvas = null
            shieldStyleScratchBitmap?.let { if (!it.isRecycled) it.recycle() }
            shieldStyleScratchBitmap = null
            shieldStyleScratchCanvas = null
        }
    }

    private fun acquireLatestFrameBitmap(): Bitmap? {
        val reader = imageReader ?: return null
        var latest: Image? = null
        while (true) {
            val next = runCatching { reader.acquireLatestImage() }.getOrNull() ?: break
            latest?.close()
            latest = next
        }
        val image = latest ?: return null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            if (pixelStride <= 0) return null
            val rowStride = plane.rowStride
            val rowPadding = (rowStride - pixelStride * image.width).coerceAtLeast(0)
            val paddedWidth = image.width + rowPadding / pixelStride
            val imgH = image.height
            synchronized(captureScratchLock) {
                var raw = reusableRawBitmap
                if (raw == null || raw.isRecycled || raw.width != paddedWidth || raw.height != imgH) {
                    if (raw != null && !raw.isRecycled) raw.recycle()
                    raw = Bitmap.createBitmap(paddedWidth, imgH, Bitmap.Config.ARGB_8888)
                    reusableRawBitmap = raw
                }
                buffer.rewind()
                raw.copyPixelsFromBuffer(buffer)
                if (paddedWidth == image.width) {
                    raw
                } else {
                    var tight = reusableTightBitmap
                    if (tight == null || tight.isRecycled || tight.width != image.width || tight.height != imgH) {
                        if (tight != null && !tight.isRecycled) tight.recycle()
                        tight = Bitmap.createBitmap(image.width, imgH, Bitmap.Config.ARGB_8888)
                        reusableTightBitmap = tight
                        reusableTightCanvas = Canvas(tight)
                    }
                    tightSrcRect.set(0, 0, image.width, imgH)
                    tightDstRect.set(0, 0, image.width, imgH)
                    reusableTightCanvas?.drawBitmap(raw, tightSrcRect, tightDstRect, tightCopyPaint)
                    tight
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { image.close() }
        }
    }

    private fun stopShieldInternal() {
        stopForegroundWatchdog()
        isAutoLocked = false
        isManualSession = true
        currentForegroundPackage = null
        val scanJobToCancel = scanJob
        scanJob = null
        scanJobToCancel?.cancel()
        val mlJobToCancel = mlWorkerJob
        mlWorkerJob = null
        mlJobToCancel?.cancel()
        mlWorkChannel.close()
        isMlWorkerBusy.set(false)
        if (scanJobToCancel == null) {
            releaseCaptureScratchBitmaps()
        }
        hasActiveDetections = false
        hasLockedOverlayBitmap = false
        activeNormalizedRegions = emptyList()
        activeEyeAnglesDeg = emptyList()
        lastDetectorRunMsAtomic.set(0L)
        motionTracker.reset()
        haloTracker.reset()
        genderStabilizer.clear()
        if (::focusedGenderBlurEngine.isInitialized) {
            focusedGenderBlurEngine.reset()
        }
        blurQualityAuditor.stop()
        aiFaceGuard.stop()
        lastFaceGuardObservations = emptyList()
        lastConfidenceByTrackId = emptyMap()
        sceneAnalyzer.reset()
        passiveOutsideAnalyzer.reset()

        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.setOnImageAvailableListener(null, null) }
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching { mediaProjection?.unregisterCallback(projectionCallback) }
        runCatching { mediaProjection?.stop() }
        mediaProjection = null
        runCatching { captureThread?.quitSafely() }
        captureThread = null
        captureHandler = null

        val view = overlayView
        overlayView = null
        if (view != null) {
            view.clearOverlay()
            runCatching { windowManager?.removeViewImmediate(view) }
        }

        _telemetry.value = pipelineTelemetry.snapshot()
        _status.value = ScreenShieldStatus.Inactive
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
        stopSelf()
    }

    private fun submitFrameToQualityAuditor(
        frameBitmap: Bitmap,
        activeSettings: AppSettings,
        primaryDetectedCount: Int,
        isStaticScene: Boolean,
        nowMs: Long
    ) {
        if (isPaused || frameBitmap.isRecycled) return
        if (!blurQualityAuditor.shouldAcceptSnapshot(nowMs, isStaticScene)) return
        val bufferHealth = overlayView?.auditBufferSnapshot().orEmpty()
        val masks = activeNormalizedRegions.map { r ->
            NormRect(
                r.left.coerceIn(0f, 1f),
                r.top.coerceIn(0f, 1f),
                r.right.coerceIn(0f, 1f),
                r.bottom.coerceIn(0f, 1f)
            )
        }
        val scaled = MlKitIndependentFaceSpotter.downscaleForAudit(
            source = frameBitmap,
            maxSide = MlKitIndependentFaceSpotter.MAX_AUDIT_INPUT_SIDE_PX
        )
        val ownedCopy = if (scaled !== frameBitmap) {
            scaled
        } else {
            runCatching { frameBitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
        }
        blurQualityAuditor.submitSnapshot(
            AuditFrameSnapshot(
                timestampMs = nowMs,
                frameBitmap = ownedCopy,
                ownsBitmap = ownedCopy != null,
                activeMasks = masks,
                activeTrackIds = bufferHealth.map { it.trackId },
                primaryDetectorFoundCount = primaryDetectedCount,
                bufferHealth = bufferHealth,
                isStaticScene = isStaticScene,
                strictFilterAllTargetsMode = activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN
            )
        )
    }

    private fun handleAuditRepairCommands(commands: List<AuditRepairCommand>) {
        if (isPaused || commands.isEmpty()) return
        val ordered = commands.sortedByDescending { it.action.priority }
        val needsSweep = ordered.any {
            it.action == AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION ||
                it.action == AuditRepairAction.REBLUR_UNCOVERED_FACE ||
                it.action == AuditRepairAction.FORCE_UPDATE_MASK_POSITION
        }
        if (needsSweep) {
            runCatching { detector.triggerReacquisitionSweep(SystemClock.elapsedRealtime()) }
        }
        mainHandler.post {
            val view = overlayView ?: return@post
            for (cmd in ordered) {
                when (cmd.action) {
                    AuditRepairAction.HOLD_ACTIVE_LAYER_DO_NOT_HIDE -> {
                        view.extendWatchdogForAudit()
                    }
                    AuditRepairAction.FORCE_SAFE_LAYER_SWAP -> {
                        view.triggerAuditSafeSwap(cmd.trackId)
                    }
                    AuditRepairAction.REBLUR_UNCOVERED_FACE,
                    AuditRepairAction.FORCE_UPDATE_MASK_POSITION -> {
                        view.applyAuditEmergencyMask(
                            trackId = cmd.trackId,
                            bounds = cmd.targetBounds,
                            preserveExisting = cmd.preserveCurrentActiveLayer
                        )
                    }
                    AuditRepairAction.FREEZE_STATIC_MASK -> {
                        view.freezeAuditStaticMask(cmd.trackId, cmd.targetBounds)
                    }
                    AuditRepairAction.TRIGGER_DETECTOR_REACQUISITION -> {
                        view.extendWatchdogForAudit()
                    }
                }
            }
        }
    }

    private fun submitFrameToAiFaceGuard(
        frameBitmap: Bitmap,
        activeSettings: AppSettings,
        observations: List<FaceGuardObservation>,
        isStaticScene: Boolean,
        nowMs: Long
    ) {
        if (isPaused || frameBitmap.isRecycled) return
        if (!aiFaceGuard.shouldAcceptSnapshot(nowMs, isStaticScene)) return
        val bufferHealth = overlayView?.auditBufferSnapshot().orEmpty()
        val masksByTrack = LinkedHashMap<Int, NormRect>(bufferHealth.size)
        for (h in bufferHealth) {
            if (h.activeDisplayable && h.activeBounds != null) {
                masksByTrack[h.trackId] = h.activeBounds
            }
        }
        val scaled = MlKitIndependentFaceSpotter.downscaleForAudit(
            source = frameBitmap,
            maxSide = MlKitIndependentFaceSpotter.MAX_AUDIT_INPUT_SIDE_PX
        )
        val ownedCopy = if (scaled !== frameBitmap) {
            scaled
        } else {
            runCatching { frameBitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
        }
        aiFaceGuard.submitSnapshot(
            AiFaceGuardSnapshot(
                timestampMs = nowMs,
                frameBitmap = ownedCopy,
                ownsBitmap = ownedCopy != null,
                personFilter = activeSettings.personFilter,
                blurUnknownFallback = (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN),
                observations = observations,
                activeMasksByTrackId = masksByTrack,
                bufferHealth = bufferHealth,
                isStaticScene = isStaticScene
            )
        )
    }

    private fun handleAiFaceGuardCommands(commands: List<AiFaceGuardCommand>) {
        if (isPaused || commands.isEmpty()) return
        val ordered = commands.sortedByDescending { it.action.priority }
        val needsSweep = ordered.any {
            it.action == AiFaceGuardAction.TRIGGER_REACQUISITION ||
                it.action == AiFaceGuardAction.REBLUR_SELECTED_FACE ||
                it.action == AiFaceGuardAction.UPDATE_MASK_POSITION ||
                it.action == AiFaceGuardAction.RESIZE_MASK_TO_FACE ||
                it.action == AiFaceGuardAction.REASSIGN_TRACK_MASK
        }
        if (needsSweep) {
            runCatching { detector.triggerReacquisitionSweep(SystemClock.elapsedRealtime()) }
        }
        mainHandler.post {
            val view = overlayView ?: return@post
            for (cmd in ordered) {
                when (cmd.action) {
                    AiFaceGuardAction.HOLD_ACTIVE_LAYER,
                    AiFaceGuardAction.TRIGGER_REACQUISITION -> {
                        view.extendWatchdogForAudit()
                    }
                    AiFaceGuardAction.FORCE_SAFE_AB_SWAP -> {
                        view.triggerAuditSafeSwap(cmd.trackId)
                    }
                    AiFaceGuardAction.REBLUR_SELECTED_FACE,
                    AiFaceGuardAction.UPDATE_MASK_POSITION,
                    AiFaceGuardAction.RESIZE_MASK_TO_FACE,
                    AiFaceGuardAction.REASSIGN_TRACK_MASK -> {
                        view.applyAuditEmergencyMask(
                            trackId = cmd.trackId,
                            bounds = cmd.targetBounds,
                            preserveExisting = cmd.preserveCurrentActiveLayer
                        )
                    }
                    AiFaceGuardAction.REMOVE_NON_SELECTED_MASK -> {
                        view.removeAuditNonSelectedMask(cmd.trackId)
                    }
                    AiFaceGuardAction.FREEZE_STATIC_MASK -> {
                        view.freezeAuditStaticMask(cmd.trackId, cmd.targetBounds)
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        if (screenReceiverRegistered) {
            runCatching { unregisterReceiver(screenStateReceiver) }
            screenReceiverRegistered = false
        }
        stopForegroundWatchdog()
        val activeScan = scanJob
        scanJob = null
        activeScan?.cancel()
        val activeMl = mlWorkerJob
        mlWorkerJob = null
        activeMl?.cancel()
        mlWorkChannel.close()
        isMlWorkerBusy.set(false)
        if (activeScan == null) {
            releaseCaptureScratchBitmaps()
        }
        serviceScope.cancel()
        runCatching { blurQualityAuditor.close() }
        runCatching { aiFaceGuard.close() }
        runCatching { detector.close() }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                CHANNEL_ID,
                "درع غض البصر الفوري",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "إشعار استمرار عمل الحماية المحلية للشاشة"
            }
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(): Notification {
        val openAppIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val pauseIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ScreenShieldService::class.java).apply {
                action = ACTION_TOGGLE_PAUSE
                putExtra(EXTRA_FROM_GHADD_APP, false)
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, ScreenShieldService::class.java).apply {
                action = ACTION_STOP
                putExtra(EXTRA_FROM_GHADD_APP, false)
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val lockedInTargetApp = isAutoLocked && currentForegroundPackage != packageName
        if (lockedInTargetApp) {
            return NotificationCompat.Builder(this, CHANNEL_ID)
                .setSmallIcon(R.drawable.ic_launcher_foreground)
                .setContentTitle(getString(R.string.auto_shield_locked_title))
                .setContentText(getString(R.string.auto_shield_locked_text))
                .setStyle(NotificationCompat.BigTextStyle().bigText(getString(R.string.auto_shield_locked_text)))
                .setOngoing(true)
                .setAutoCancel(false)
                .setContentIntent(openAppIntent)
                .addAction(0, getString(R.string.auto_shield_open_app), openAppIntent)
                .build()
        }

        val pauseTitle = if (isPaused) "استئناف" else "إيقاف مؤقت"
        val statusText = when {
            isPaused && !isManualSession -> "المراقب التلقائي جاهز — بانتظار فتح تطبيق مستهدف"
            isPaused -> "الحماية متوقفة مؤقتاً"
            else -> "درع الشاشة نشط محلياً"
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(statusText)
            .setOngoing(true)
            .setAutoCancel(false)
            .setContentIntent(openAppIntent)
            .addAction(0, pauseTitle, pauseIntent)
            .addAction(0, "إيقاف", stopIntent)
            .build()
    }

    private fun updateNotification() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification())
    }
}

object ShieldOverlayRenderer {

    class OverlayRenderScratch {
        val layerRect = RectF()
        val roundRect = RectF()
        val roundRectPath = Path()
        val contourOuterPath = Path()
        val contourStepPath = Path()
        val contourMaskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        val srcInXfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_IN)
        val contourScreenPts = ArrayList<PointF>(40)
        val contourBounds = RectF()
        val edgeColorsInward = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(120, 255, 255, 255),
            Color.argb(232, 255, 255, 255),
            Color.WHITE
        )
        val edgeStopsInward = FloatArray(4)
        val edgeColorsOutward = intArrayOf(
            Color.WHITE,
            Color.argb(232, 255, 255, 255),
            Color.argb(120, 255, 255, 255),
            Color.TRANSPARENT
        )
        val edgeStopsOutward = FloatArray(4)
        val cornerColors = intArrayOf(
            Color.WHITE,
            Color.WHITE,
            Color.argb(232, 255, 255, 255),
            Color.argb(120, 255, 255, 255),
            Color.TRANSPARENT
        )
        val cornerStops = FloatArray(5)
        val eyeHorizStops = FloatArray(12)
        val eyeHorizColors = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(16, 255, 255, 255),
            Color.argb(58, 255, 255, 255),
            Color.argb(126, 255, 255, 255),
            Color.argb(196, 255, 255, 255),
            Color.WHITE,
            Color.WHITE,
            Color.argb(196, 255, 255, 255),
            Color.argb(126, 255, 255, 255),
            Color.argb(58, 255, 255, 255),
            Color.argb(16, 255, 255, 255),
            Color.TRANSPARENT
        )
        val eyeVertColors = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(62, 255, 255, 255),
            Color.argb(182, 255, 255, 255),
            Color.WHITE,
            Color.WHITE,
            Color.argb(182, 255, 255, 255),
            Color.argb(62, 255, 255, 255),
            Color.TRANSPARENT
        )
        val eyeVertStops = floatArrayOf(0f, 0.08f, 0.16f, 0.27f, 0.73f, 0.84f, 0.92f, 1f)
        val eyeGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        val eyeGlowVertMaskColors = intArrayOf(
            Color.TRANSPARENT,
            Color.argb(90, 255, 255, 255),
            Color.WHITE,
            Color.WHITE,
            Color.argb(90, 255, 255, 255),
            Color.TRANSPARENT
        )
        val eyeGlowVertMaskStops = floatArrayOf(0f, 0.16f, 0.34f, 0.66f, 0.84f, 1f)
        val eyeGlowHorizStops = floatArrayOf(0f, 0.12f, 0.26f, 0.50f, 0.74f, 0.88f, 1f)
        val eyeGlowHorizColors = intArrayOf(
            Color.argb(0, 255, 248, 234),
            Color.argb(14, 255, 248, 234),
            Color.argb(46, 255, 248, 234),
            Color.argb(74, 255, 248, 234),
            Color.argb(46, 255, 248, 234),
            Color.argb(14, 255, 248, 234),
            Color.argb(0, 255, 248, 234)
        )

        var cachedEyeOuterHw: Float = -1f
        var cachedEyeSafeHh: Float = -1f
        var eyeGlowComposeShader: Shader? = null
        var eyeHorizMaskShader: Shader? = null
        var eyeVertMaskShader: Shader? = null

        var cachedRectHw: Float = -1f
        var cachedRectHh: Float = -1f
        var rectEdgeTopShader: Shader? = null
        var rectEdgeBottomShader: Shader? = null
        var rectEdgeLeftShader: Shader? = null
        var rectEdgeRightShader: Shader? = null
        var rectCornerTLShader: Shader? = null
        var rectCornerTRShader: Shader? = null
        var rectCornerBLShader: Shader? = null
        var rectCornerBRShader: Shader? = null

        fun ensureEyeShaders(outerHw: Float, safeHh: Float, hStops: FloatArray) {
            if (eyeGlowComposeShader != null &&
                eyeHorizMaskShader != null &&
                eyeVertMaskShader != null &&
                abs(outerHw - cachedEyeOuterHw) <= 0.5f &&
                abs(safeHh - cachedEyeSafeHh) <= 0.5f
            ) {
                return
            }
            cachedEyeOuterHw = outerHw
            cachedEyeSafeHh = safeHh
            val hGlowShader = LinearGradient(
                -outerHw, 0f, outerHw, 0f,
                eyeGlowHorizColors, eyeGlowHorizStops, Shader.TileMode.CLAMP
            )
            val vGlowShader = LinearGradient(
                0f, -safeHh, 0f, safeHh,
                eyeGlowVertMaskColors, eyeGlowVertMaskStops, Shader.TileMode.CLAMP
            )
            eyeGlowComposeShader = ComposeShader(hGlowShader, vGlowShader, PorterDuff.Mode.MULTIPLY)
            eyeHorizMaskShader = LinearGradient(
                -outerHw, 0f, outerHw, 0f,
                eyeHorizColors, hStops, Shader.TileMode.CLAMP
            )
            eyeVertMaskShader = LinearGradient(
                0f, -safeHh, 0f, safeHh,
                eyeVertColors, eyeVertStops, Shader.TileMode.CLAMP
            )
        }

        fun ensureRoundedRectShaders(
            safeHw: Float,
            safeHh: Float,
            innerW: Float,
            innerH: Float,
            cr: Float,
            solidRatio: Float,
            mid1: Float,
            mid2: Float
        ) {
            if (rectCornerTLShader != null &&
                abs(safeHw - cachedRectHw) <= 0.5f &&
                abs(safeHh - cachedRectHh) <= 0.5f
            ) {
                return
            }
            cachedRectHw = safeHw
            cachedRectHh = safeHh
            edgeStopsInward[0] = 0f
            edgeStopsInward[1] = 1f - mid2
            edgeStopsInward[2] = 1f - mid1
            edgeStopsInward[3] = 1f - solidRatio

            edgeStopsOutward[0] = solidRatio
            edgeStopsOutward[1] = mid1
            edgeStopsOutward[2] = mid2
            edgeStopsOutward[3] = 1f

            rectEdgeTopShader = LinearGradient(
                0f, -safeHh, 0f, -innerH,
                edgeColorsInward, edgeStopsInward, Shader.TileMode.CLAMP
            )
            rectEdgeBottomShader = LinearGradient(
                0f, innerH, 0f, safeHh,
                edgeColorsOutward, edgeStopsOutward, Shader.TileMode.CLAMP
            )
            rectEdgeLeftShader = LinearGradient(
                -safeHw, 0f, -innerW, 0f,
                edgeColorsInward, edgeStopsInward, Shader.TileMode.CLAMP
            )
            rectEdgeRightShader = LinearGradient(
                innerW, 0f, safeHw, 0f,
                edgeColorsOutward, edgeStopsOutward, Shader.TileMode.CLAMP
            )

            cornerStops[0] = 0f
            cornerStops[1] = solidRatio
            cornerStops[2] = mid1
            cornerStops[3] = mid2
            cornerStops[4] = 1f

            rectCornerTLShader = RadialGradient(-innerW, -innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
            rectCornerTRShader = RadialGradient(innerW, -innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
            rectCornerBLShader = RadialGradient(-innerW, innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
            rectCornerBRShader = RadialGradient(innerW, innerH, cr, cornerColors, cornerStops, Shader.TileMode.CLAMP)
        }
    }

    private val CONTOUR_FEATHER_SCALES = floatArrayOf(1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f)
    private val CONTOUR_FEATHER_ALPHAS = intArrayOf(24, 58, 98, 148, 204, 255)

    private fun fillBlurredSrcRect(
        layerRect: RectF,
        viewW: Float,
        viewH: Float,
        blurredBmp: Bitmap,
        normBounds: NormRect?,
        outSrc: Rect
    ) {
        val bw = blurredBmp.width
        val bh = blurredBmp.height
        val safeViewW = viewW.coerceAtLeast(1f)
        val safeViewH = viewH.coerceAtLeast(1f)
        val nl = layerRect.left / safeViewW
        val nt = layerRect.top / safeViewH
        val nr = layerRect.right / safeViewW
        val nb = layerRect.bottom / safeViewH
        if (normBounds != null && normBounds.width > 0.001f && normBounds.height > 0.001f) {
            val uL = ((nl - normBounds.left) / normBounds.width).coerceIn(0f, 1f)
            val uT = ((nt - normBounds.top) / normBounds.height).coerceIn(0f, 1f)
            val uR = ((nr - normBounds.left) / normBounds.width).coerceIn(0f, 1f)
            val uB = ((nb - normBounds.top) / normBounds.height).coerceIn(0f, 1f)
            val srcL = (uL * bw).roundToInt().coerceIn(0, (bw - 1).coerceAtLeast(0))
            val srcT = (uT * bh).roundToInt().coerceIn(0, (bh - 1).coerceAtLeast(0))
            val srcR = (uR * bw).roundToInt().coerceIn((srcL + 1).coerceAtMost(bw), bw)
            val srcB = (uB * bh).roundToInt().coerceIn((srcT + 1).coerceAtMost(bh), bh)
            outSrc.set(srcL, srcT, srcR, srcB)
        } else {
            outSrc.set(
                (nl * bw).roundToInt().coerceIn(0, (bw - 1).coerceAtLeast(0)),
                (nt * bh).roundToInt().coerceIn(0, (bh - 1).coerceAtLeast(0)),
                (nr * bw).roundToInt().coerceIn(1, bw),
                (nb * bh).roundToInt().coerceIn(1, bh)
            )
        }
    }

    fun drawBlurredRegion(
        canvas: Canvas,
        rect: RectF,
        viewW: Float,
        viewH: Float,
        blurredBmp: Bitmap?,
        baseColor: Int,
        centerAlpha: Int,
        bitmapPaint: Paint,
        maskDstInPaint: Paint,
        fallbackPaint: Paint,
        srcRect: Rect,
        gradMatrix: Matrix,
        isHorizontalBand: Boolean = false,
        angleDeg: Float = 0f,
        scratch: OverlayRenderScratch? = null,
        contourPoints: List<PointF> = emptyList(),
        useSquareBoxMask: Boolean = false,
        blurredBmpNormBounds: NormRect? = null
    ) {
        val s = scratch ?: OverlayRenderScratch()

        if (!isHorizontalBand && useSquareBoxMask) {
            drawSquareBoxRegion(
                canvas = canvas,
                rect = rect,
                viewW = viewW,
                viewH = viewH,
                blurredBmp = blurredBmp,
                baseColor = baseColor,
                centerAlpha = centerAlpha,
                bitmapPaint = bitmapPaint,
                maskDstInPaint = maskDstInPaint,
                fallbackPaint = fallbackPaint,
                srcRect = srcRect,
                s = s,
                blurredBmpNormBounds = blurredBmpNormBounds
            )
            return
        }

        if (!isHorizontalBand && contourPoints.size >= 6) {
            drawFeatheredContourRegion(
                canvas = canvas,
                contourPoints = contourPoints,
                viewW = viewW,
                viewH = viewH,
                blurredBmp = blurredBmp,
                baseColor = baseColor,
                centerAlpha = centerAlpha,
                bitmapPaint = bitmapPaint,
                fallbackPaint = fallbackPaint,
                srcRect = srcRect,
                s = s,
                blurredBmpNormBounds = blurredBmpNormBounds
            )
            return
        }

        if (rect.width() <= 1f || rect.height() <= 1f) return

        val cx = rect.centerX()
        val cy = rect.centerY()
        val safeHw = (rect.width() * 0.485f).coerceAtLeast(2f)
        val safeHh = (rect.height() * 0.485f).coerceAtLeast(2f)
        val effectiveAngle = if (isHorizontalBand) angleDeg else 0f

        if (isHorizontalBand) {
            val outerHw = safeHw
            val bandCr = (min(outerHw, safeHh) * 0.65f).coerceAtLeast(2f)
            val rad = Math.toRadians(effectiveAngle.toDouble())
            val cosA = abs(cos(rad)).toFloat()
            val sinA = abs(sin(rad)).toFloat()
            val rotHalfW = outerHw * cosA + safeHh * sinA + 1f
            val rotHalfH = outerHw * sinA + safeHh * cosA + 1f
            val maxW = if (viewW > 0f) viewW else cx + rotHalfW
            val maxH = if (viewH > 0f) viewH else cy + rotHalfH

            val layerRect = s.layerRect
            layerRect.set(
                (cx - rotHalfW).coerceAtLeast(0f),
                (cy - rotHalfH).coerceAtLeast(0f),
                (cx + rotHalfW).coerceAtMost(maxW),
                (cy + rotHalfH).coerceAtMost(maxH)
            )
            if (layerRect.width() <= 1f || layerRect.height() <= 1f) return

            val roundRectPath = s.roundRectPath
            roundRectPath.reset()
            s.roundRect.set(-outerHw, -safeHh, outerHw, safeHh)
            roundRectPath.addRoundRect(s.roundRect, bandCr, bandCr, Path.Direction.CW)
            if (effectiveAngle != 0f || cx != 0f || cy != 0f) {
                gradMatrix.reset()
                if (effectiveAngle != 0f) gradMatrix.postRotate(effectiveAngle)
                gradMatrix.postTranslate(cx, cy)
                roundRectPath.transform(gradMatrix)
            }

            // Feather the outer 36% of each side as a smooth horizontal smudge tail while keeping eyes opaque
            val r = 0.66f
            val solidFrac = 0.54f
            val wingSpan = 1f - r
            val hStops = s.eyeHorizStops
            hStops[0] = 0f
            hStops[1] = 0.5f - 0.5f * (r + wingSpan * 0.82f)
            hStops[2] = 0.5f - 0.5f * (r + wingSpan * 0.55f)
            hStops[3] = 0.5f - 0.5f * (r + wingSpan * 0.26f)
            hStops[4] = 0.5f - 0.5f * r
            hStops[5] = 0.5f - 0.5f * solidFrac
            hStops[6] = 1f - hStops[5]
            hStops[7] = 1f - hStops[4]
            hStops[8] = 1f - hStops[3]
            hStops[9] = 1f - hStops[2]
            hStops[10] = 1f - hStops[1]
            hStops[11] = 1f

            val saveCount = canvas.saveLayer(layerRect, null)
            try {
                canvas.save()
                canvas.clipPath(roundRectPath)
                if (blurredBmp != null && !blurredBmp.isRecycled && viewW > 0f && viewH > 0f) {
                    fillBlurredSrcRect(layerRect, viewW, viewH, blurredBmp, blurredBmpNormBounds, srcRect)
                    canvas.drawBitmap(blurredBmp, srcRect, layerRect, bitmapPaint)
                } else {
                    fallbackPaint.color = Color.argb(
                        centerAlpha.coerceIn(0, 255),
                        Color.red(baseColor),
                        Color.green(baseColor),
                        Color.blue(baseColor)
                    )
                    canvas.drawRect(layerRect, fallbackPaint)
                }

                canvas.save()
                canvas.translate(cx, cy)
                if (effectiveAngle != 0f) {
                    canvas.rotate(effectiveAngle)
                }

                // Localized horizontal soft luminous streak strictly inside the eye-band layer
                // before horizontal+vertical DST_IN masks clip & fade both blur and glow cleanly to zero.
                s.ensureEyeShaders(outerHw, safeHh, hStops)
                s.eyeGlowPaint.shader = s.eyeGlowComposeShader
                canvas.drawRect(-outerHw, -safeHh, outerHw, safeHh, s.eyeGlowPaint)
                s.eyeGlowPaint.shader = null

                maskDstInPaint.shader = s.eyeHorizMaskShader
                canvas.drawRect(-outerHw - 1f, -safeHh - 1f, outerHw + 1f, safeHh + 1f, maskDstInPaint)

                maskDstInPaint.shader = s.eyeVertMaskShader
                canvas.drawRect(-outerHw - 1f, -safeHh - 1f, outerHw + 1f, safeHh + 1f, maskDstInPaint)
                canvas.restore()
                canvas.restore()
                maskDstInPaint.shader = null
            } finally {
                canvas.restoreToCount(saveCount)
            }
            return
        }

        val minor = min(safeHw, safeHh)
        val cr = (minor * 0.44f).coerceAtLeast(2f)
        val feather = (minor * 0.20f).coerceAtMost(cr * 0.82f).coerceAtLeast(1f)
        val innerW = (safeHw - cr).coerceAtLeast(0f)
        val innerH = (safeHh - cr).coerceAtLeast(0f)

        val solidRatio = ((cr - feather) / cr).coerceIn(0.15f, 0.88f)
        val mid1 = solidRatio + (1f - solidRatio) * 0.45f
        val mid2 = solidRatio + (1f - solidRatio) * 0.78f

        val rad = Math.toRadians(effectiveAngle.toDouble())
        val cosA = abs(cos(rad)).toFloat()
        val sinA = abs(sin(rad)).toFloat()
        val rotHalfW = safeHw * cosA + safeHh * sinA + 1f
        val rotHalfH = safeHw * sinA + safeHh * cosA + 1f
        val maxW = if (viewW > 0f) viewW else cx + rotHalfW
        val maxH = if (viewH > 0f) viewH else cy + rotHalfH

        val layerRect = s.layerRect
        layerRect.set(
            (cx - rotHalfW).coerceAtLeast(0f),
            (cy - rotHalfH).coerceAtLeast(0f),
            (cx + rotHalfW).coerceAtMost(maxW),
            (cy + rotHalfH).coerceAtMost(maxH)
        )
        if (layerRect.width() <= 1f || layerRect.height() <= 1f) return

        val roundRectPath = s.roundRectPath
        roundRectPath.reset()
        s.roundRect.set(-safeHw, -safeHh, safeHw, safeHh)
        roundRectPath.addRoundRect(s.roundRect, cr, cr, Path.Direction.CW)
        if (effectiveAngle != 0f || cx != 0f || cy != 0f) {
            gradMatrix.reset()
            if (effectiveAngle != 0f) gradMatrix.postRotate(effectiveAngle)
            gradMatrix.postTranslate(cx, cy)
            roundRectPath.transform(gradMatrix)
        }

        val saveCount = canvas.saveLayer(layerRect, null)
        try {
            canvas.save()
            canvas.clipPath(roundRectPath)

            if (blurredBmp != null && !blurredBmp.isRecycled && viewW > 0f && viewH > 0f) {
                fillBlurredSrcRect(layerRect, viewW, viewH, blurredBmp, blurredBmpNormBounds, srcRect)
                canvas.drawBitmap(blurredBmp, srcRect, layerRect, bitmapPaint)
            } else {
                fallbackPaint.color = Color.argb(
                    centerAlpha.coerceIn(0, 255),
                    Color.red(baseColor),
                    Color.green(baseColor),
                    Color.blue(baseColor)
                )
                canvas.drawRect(layerRect, fallbackPaint)
            }

            canvas.save()
            canvas.translate(cx, cy)
            if (effectiveAngle != 0f) {
                canvas.rotate(effectiveAngle)
            }

            s.ensureRoundedRectShaders(
                safeHw = safeHw,
                safeHh = safeHh,
                innerW = innerW,
                innerH = innerH,
                cr = cr,
                solidRatio = solidRatio,
                mid1 = mid1,
                mid2 = mid2
            )

            if (innerW > 0.2f) {
                maskDstInPaint.shader = s.rectEdgeTopShader
                canvas.drawRect(-innerW, -safeHh, innerW, -innerH, maskDstInPaint)

                maskDstInPaint.shader = s.rectEdgeBottomShader
                canvas.drawRect(-innerW, innerH, innerW, safeHh, maskDstInPaint)
            }
            if (innerH > 0.2f) {
                maskDstInPaint.shader = s.rectEdgeLeftShader
                canvas.drawRect(-safeHw, -innerH, -innerW, innerH, maskDstInPaint)

                maskDstInPaint.shader = s.rectEdgeRightShader
                canvas.drawRect(innerW, -innerH, safeHw, innerH, maskDstInPaint)
            }

            maskDstInPaint.shader = s.rectCornerTLShader
            canvas.drawRect(-safeHw, -safeHh, -innerW, -innerH, maskDstInPaint)

            maskDstInPaint.shader = s.rectCornerTRShader
            canvas.drawRect(innerW, -safeHh, safeHw, -innerH, maskDstInPaint)

            maskDstInPaint.shader = s.rectCornerBLShader
            canvas.drawRect(-safeHw, innerH, -innerW, safeHh, maskDstInPaint)

            maskDstInPaint.shader = s.rectCornerBRShader
            canvas.drawRect(innerW, innerH, safeHw, safeHh, maskDstInPaint)

            canvas.restore()
            canvas.restore()
            maskDstInPaint.shader = null
        } finally {
            canvas.restoreToCount(saveCount)
        }
    }

    private fun drawFeatheredContourRegion(
        canvas: Canvas,
        contourPoints: List<PointF>,
        viewW: Float,
        viewH: Float,
        blurredBmp: Bitmap?,
        baseColor: Int,
        centerAlpha: Int,
        bitmapPaint: Paint,
        fallbackPaint: Paint,
        srcRect: Rect,
        s: OverlayRenderScratch,
        blurredBmpNormBounds: NormRect? = null
    ) {
        var minX = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        for (pt in contourPoints) {
            if (pt.x < minX) minX = pt.x
            if (pt.x > maxX) maxX = pt.x
            if (pt.y < minY) minY = pt.y
            if (pt.y > maxY) maxY = pt.y
        }
        val maxW = if (viewW > 0f) viewW else maxX + 2f
        val maxH = if (viewH > 0f) viewH else maxY + 2f
        val layerRect = s.layerRect
        layerRect.set(
            (minX - 1f).coerceAtLeast(0f),
            (minY - 1f).coerceAtLeast(0f),
            (maxX + 1f).coerceAtMost(maxW),
            (maxY + 1f).coerceAtMost(maxH)
        )
        if (layerRect.width() <= 1f || layerRect.height() <= 1f) return

        val cx = (minX + maxX) * 0.5f
        val cy = (minY + maxY) * 0.5f
        val outerScale = 1.12f
        BlurRenderer.buildSmoothClosedContourPath(
            points = contourPoints,
            centerX = cx,
            centerY = cy,
            scaleX = outerScale,
            scaleY = outerScale,
            outPath = s.contourOuterPath
        )

        val saveCount = canvas.saveLayer(layerRect, null)
        try {
            canvas.save()
            canvas.clipPath(s.contourOuterPath)

            s.contourMaskPaint.xfermode = null
            for (i in CONTOUR_FEATHER_SCALES.indices) {
                val stepScale = outerScale * CONTOUR_FEATHER_SCALES[i]
                BlurRenderer.buildSmoothClosedContourPath(
                    points = contourPoints,
                    centerX = cx,
                    centerY = cy,
                    scaleX = stepScale,
                    scaleY = stepScale,
                    outPath = s.contourStepPath
                )
                s.contourMaskPaint.color = Color.argb(CONTOUR_FEATHER_ALPHAS[i], 255, 255, 255)
                canvas.drawPath(s.contourStepPath, s.contourMaskPaint)
            }

            if (blurredBmp != null && !blurredBmp.isRecycled && viewW > 0f && viewH > 0f) {
                fillBlurredSrcRect(layerRect, viewW, viewH, blurredBmp, blurredBmpNormBounds, srcRect)
                val prevXfer = bitmapPaint.xfermode
                bitmapPaint.xfermode = s.srcInXfermode
                canvas.drawBitmap(blurredBmp, srcRect, layerRect, bitmapPaint)
                bitmapPaint.xfermode = prevXfer
            } else {
                val prevXfer = fallbackPaint.xfermode
                fallbackPaint.xfermode = s.srcInXfermode
                fallbackPaint.color = Color.argb(
                    centerAlpha.coerceIn(0, 255),
                    Color.red(baseColor),
                    Color.green(baseColor),
                    Color.blue(baseColor)
                )
                canvas.drawRect(layerRect, fallbackPaint)
                fallbackPaint.xfermode = prevXfer
            }

            canvas.restore()
        } finally {
            canvas.restoreToCount(saveCount)
        }
    }

    private fun drawSquareBoxRegion(
        canvas: Canvas,
        rect: RectF,
        viewW: Float,
        viewH: Float,
        blurredBmp: Bitmap?,
        baseColor: Int,
        centerAlpha: Int,
        bitmapPaint: Paint,
        maskDstInPaint: Paint,
        fallbackPaint: Paint,
        srcRect: Rect,
        s: OverlayRenderScratch,
        blurredBmpNormBounds: NormRect? = null
    ) {
        if (rect.width() <= 1f || rect.height() <= 1f) return
        val w = rect.width().coerceAtLeast(4f)
        val h = rect.height().coerceAtLeast(4f)
        val makeSquare = h <= w * 1.48f
        val hw = if (makeSquare) max(w, h) * 0.5f else w * 0.5f
        val hh = if (makeSquare) max(w, h) * 0.5f else h * 0.5f
        val cx = rect.centerX()
        val cy = rect.centerY()

        val maxW = if (viewW > 0f) viewW else cx + hw + 1f
        val maxH = if (viewH > 0f) viewH else cy + hh + 1f
        val layerRect = s.layerRect
        layerRect.set(
            (cx - hw).coerceAtLeast(0f),
            (cy - hh).coerceAtLeast(0f),
            (cx + hw).coerceAtMost(maxW),
            (cy + hh).coerceAtMost(maxH)
        )
        if (layerRect.width() <= 1f || layerRect.height() <= 1f) return

        val cr = (min(layerRect.width(), layerRect.height()) * 0.06f).coerceIn(2f, 12f)
        val roundRectPath = s.roundRectPath
        roundRectPath.reset()
        roundRectPath.addRoundRect(layerRect, cr, cr, Path.Direction.CW)

        val saveCount = canvas.saveLayer(layerRect, null)
        try {
            canvas.save()
            canvas.clipPath(roundRectPath)
            if (blurredBmp != null && !blurredBmp.isRecycled && viewW > 0f && viewH > 0f) {
                fillBlurredSrcRect(layerRect, viewW, viewH, blurredBmp, blurredBmpNormBounds, srcRect)
                canvas.drawBitmap(blurredBmp, srcRect, layerRect, bitmapPaint)
            } else {
                fallbackPaint.color = Color.argb(
                    centerAlpha.coerceIn(0, 255),
                    Color.red(baseColor),
                    Color.green(baseColor),
                    Color.blue(baseColor)
                )
                canvas.drawRect(layerRect, fallbackPaint)
            }
            canvas.restore()
            maskDstInPaint.shader = null
        } finally {
            canvas.restoreToCount(saveCount)
        }
    }
}

private class ShieldOverlayView(context: Context) : View(context) {

    private val baseTargetRectPool = mutableListOf<RectF>()
    private val displayRectPool = mutableListOf<RectF>()
    private val prevDisplaySnapshot = mutableListOf<RectF>()
    private val prevBaseSnapshot = mutableListOf<RectF>()
    private val prevVelSecXSnapshot = mutableListOf<Float>()
    private val prevVelSecYSnapshot = mutableListOf<Float>()
    private val prevTrackIdSnapshot = mutableListOf<Int>()
    private val prevAngleSnapshot = mutableListOf<Float>()
    private val trackIdPool = mutableListOf<Int>()
    private val velocityXPool = mutableListOf<Float>()
    private val velocityYPool = mutableListOf<Float>()
    private val velocityPerSecXPool = mutableListOf<Float>()
    private val velocityPerSecYPool = mutableListOf<Float>()
    private val accelPerSecXPool = mutableListOf<Float>()
    private val accelPerSecYPool = mutableListOf<Float>()
    private val targetAnglePool = mutableListOf<Float>()
    private val displayAnglePool = mutableListOf<Float>()
    private var activeRectCount = 0

    private var targetNormalizedContours: List<List<PointF>> = emptyList()
    private var isBandMode: Boolean = false
    private var currentStyle: BlurStyle = BlurStyle.GAUSSIAN
    private var currentIntensity: Float = 0.78f
    private var currentGrayscale: Boolean = false
    private var showTrackingIndicator: Boolean = false
    // Per-face independent Double Buffering:
    // EVERY detected face (trackId) owns its own dedicated Layer A & Layer B pair (e.g. 6 faces = 12 layers).
    // Swapping one face A <-> B never affects any other face, and each face draws ONLY its single active layer.
    private val perFaceBuffers = PerFaceDoubleBufferManager<Bitmap>()
    @Volatile
    private var trackConfidences: Map<Int, Float> = emptyMap()
    private val contoursByTrackId = mutableMapOf<Int, List<PointF>>()

    private val grayscaleFilter = ColorMatrixColorFilter(
        ColorMatrix().apply { setSaturation(0f) }
    )
    private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
    }
    private val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val srcRect = Rect()
    private val screenRectScratch = RectF()
    private val gradMatrix = Matrix()
    private val renderScratch = ShieldOverlayRenderer.OverlayRenderScratch()

    private var lastConfirmedUiMs: Long = 0L
    private var lastConfirmedNanos: Long = 0L
    private var lastStepUptimeNanos: Long = 0L
    private var activeWatchdogTtlMs: Long = DEFAULT_OVERLAY_WATCHDOG_TTL_MS
    private var vsyncScheduled = false

    private val choreographer: Choreographer? = runCatching { Choreographer.getInstance() }.getOrNull()
    private val vsyncCallback = Choreographer.FrameCallback { frameTimeNanos ->
        vsyncScheduled = false
        stepLerpAndInvalidate(frameTimeNanos)
    }
    private val animTick = Runnable {
        vsyncScheduled = false
        stepLerpAndInvalidate(System.nanoTime())
    }

    private val staleWatchdogRunnable = object : Runnable {
        override fun run() {
            if (activeRectCount <= 0) return
            val elapsed = (SystemClock.uptimeMillis() - lastConfirmedUiMs).coerceAtLeast(0L)
            if (elapsed > activeWatchdogTtlMs) {
                clearOverlay()
            } else {
                postDelayed(this, OVERLAY_WATCHDOG_CHECK_MS)
            }
        }
    }

    private fun scheduleNextAnimFrame() {
        if (vsyncScheduled || (activeRectCount <= 0 && !perFaceBuffers.hasAnyPendingReady())) return
        vsyncScheduled = true
        val ch = choreographer
        if (ch != null) {
            ch.postFrameCallback(vsyncCallback)
        } else {
            postDelayed(animTick, ScreenShieldService.SCAN_INTERVAL_MS)
        }
    }

    private fun cancelAnimFrame() {
        vsyncScheduled = false
        choreographer?.removeFrameCallback(vsyncCallback)
        removeCallbacks(animTick)
    }

    fun touchHeartbeat() {
        if (activeRectCount > 0) {
            lastConfirmedUiMs = SystemClock.uptimeMillis()
        }
    }

    fun updateTargets(
        normalizedRects: List<RectF>,
        anglesDeg: List<Float>,
        isHorizontalBand: Boolean,
        blurStyle: BlurStyle,
        blurIntensity: Float,
        grayscaleBlur: Boolean,
        styledBitmap: Bitmap?,
        keepExistingBitmapIfNull: Boolean = false,
        normalizedVelocities: List<Pair<Float, Float>> = emptyList(),
        normalizedVelocitiesPerSec: List<Pair<Float, Float>> = emptyList(),
        normalizedAccelPerSec: List<Pair<Float, Float>> = emptyList(),
        trackIds: List<Int> = emptyList(),
        watchdogTtlMs: Long = DEFAULT_OVERLAY_WATCHDOG_TTL_MS,
        normalizedContours: List<List<PointF>> = emptyList(),
        keepExistingContours: Boolean = false,
        keepExistingAngles: Boolean = false,
        showTrackingIndicator: Boolean = false,
        preSlicedFaceBitmaps: Map<Int, Pair<Bitmap, NormRect>> = emptyMap()
    ) {
        // Build deduplicated per-face regions so two masks never stack on the same face.
        val rawStagedRegions = List(normalizedRects.size) { i ->
            val r = normalizedRects[i]
            val v = normalizedVelocities.getOrNull(i)
            val vs = normalizedVelocitiesPerSec.getOrNull(i)
            val acc = normalizedAccelPerSec.getOrNull(i)
            BufferedBlurRegion(
                trackId = trackIds.getOrElse(i) { -(i + 1) },
                bounds = NormRect(r.left, r.top, r.right, r.bottom),
                angleDeg = anglesDeg.getOrElse(i) { 0f },
                velocityX = v?.first ?: 0f,
                velocityY = v?.second ?: 0f,
                velocityPerSecX = vs?.first ?: 0f,
                velocityPerSecY = vs?.second ?: 0f,
                accelPerSecX = acc?.first ?: 0f,
                accelPerSecY = acc?.second ?: 0f
            )
        }
        val stagedRegions = PerFaceDoubleBufferManager.deduplicateRegions(rawStagedRegions)

        // Prefer off-UI-thread pre-sliced per-face bitmaps from mlWorkerJob (zero UI-thread cropping!);
        // fall back to local slicing only if a caller passed a raw full-screen styledBitmap directly.
        val perFacePayloads = HashMap<Int, Bitmap?>(stagedRegions.size)
        val perFacePayloadBounds = HashMap<Int, NormRect?>(stagedRegions.size)
        if (preSlicedFaceBitmaps.isNotEmpty()) {
            val activeIds = stagedRegions.map { it.trackId }.toHashSet()
            for ((tid, pair) in preSlicedFaceBitmaps) {
                val (bmp, norm) = pair
                if (tid in activeIds && !bmp.isRecycled) {
                    perFacePayloads[tid] = bmp
                    perFacePayloadBounds[tid] = norm
                } else if (!bmp.isRecycled) {
                    bmp.recycle()
                }
            }
        } else if (styledBitmap != null && !styledBitmap.isRecycled && stagedRegions.isNotEmpty()) {
            for (region in stagedRegions) {
                val (cropBmp, cropNorm) = sliceFaceBitmap(styledBitmap, region.bounds)
                if (cropBmp != null) {
                    perFacePayloads[region.trackId] = cropBmp
                    perFacePayloadBounds[region.trackId] = cropNorm
                }
            }
        }

        val nowUiMs = SystemClock.uptimeMillis()
        val syncResult = perFaceBuffers.syncTracks(
            regions = stagedRegions,
            payloadsByTrackId = perFacePayloads,
            payloadBoundsByTrackId = perFacePayloadBounds,
            isHorizontalBand = isHorizontalBand,
            styleName = blurStyle.name,
            intensity = blurIntensity,
            grayscale = grayscaleBlur,
            showTrackingIndicator = showTrackingIndicator,
            nowMs = nowUiMs,
            keepActivePayloadIfNull = keepExistingBitmapIfNull,
            allowRemoveMissing = true,
            maxHoldMs = watchdogTtlMs.coerceIn(120L, 3200L)
        )
        // Recycle the temporary full-screen source bitmap strictly after per-face crops are staged.
        if (styledBitmap != null && !styledBitmap.isRecycled) {
            val activeRefs = syncResult.activeLayers.mapNotNull { it.payload }
            if (activeRefs.none { it === styledBitmap }) {
                styledBitmap.recycle()
            }
        }
        // Recycle ONLY evicted standby/old payloads that are no longer referenced by ANY active face layer.
        for (oldBitmap in syncResult.evictedPayloads) {
            if (!oldBitmap.isRecycled) {
                oldBitmap.recycle()
            }
        }
        for (removedTid in syncResult.removedTrackIds) {
            contoursByTrackId.remove(removedTid)
        }
        if (!keepExistingContours) {
            for (i in normalizedRects.indices) {
                val tid = trackIds.getOrElse(i) { -(i + 1) }
                val contour = normalizedContours.getOrNull(i)
                if (contour != null && contour.size >= 6) {
                    contoursByTrackId[tid] = contour
                }
            }
        }

        val prevCount = activeRectCount
        prevDisplaySnapshot.clear()
        prevBaseSnapshot.clear()
        prevVelSecXSnapshot.clear()
        prevVelSecYSnapshot.clear()
        prevTrackIdSnapshot.clear()
        prevAngleSnapshot.clear()
        for (i in 0 until prevCount) {
            prevDisplaySnapshot.add(RectF(displayRectPool[i]))
            prevBaseSnapshot.add(RectF(baseTargetRectPool[i]))
            prevVelSecXSnapshot.add(velocityPerSecXPool[i])
            prevVelSecYSnapshot.add(velocityPerSecYPool[i])
            prevTrackIdSnapshot.add(trackIdPool[i])
            prevAngleSnapshot.add(displayAnglePool[i])
        }

        val activeLayers = syncResult.activeLayers
        val newCount = activeLayers.size
        while (baseTargetRectPool.size < newCount) baseTargetRectPool.add(RectF())
        while (displayRectPool.size < newCount) displayRectPool.add(RectF())
        while (trackIdPool.size < newCount) trackIdPool.add(-1)
        while (velocityXPool.size < newCount) velocityXPool.add(0f)
        while (velocityYPool.size < newCount) velocityYPool.add(0f)
        while (velocityPerSecXPool.size < newCount) velocityPerSecXPool.add(0f)
        while (velocityPerSecYPool.size < newCount) velocityPerSecYPool.add(0f)
        while (accelPerSecXPool.size < newCount) accelPerSecXPool.add(0f)
        while (accelPerSecYPool.size < newCount) accelPerSecYPool.add(0f)
        while (targetAnglePool.size < newCount) targetAnglePool.add(0f)
        while (displayAnglePool.size < newCount) displayAnglePool.add(0f)

        val usedPrev = BooleanArray(prevCount)
        for (i in 0 until newCount) {
            val layerState = activeLayers[i]
            val layerRegion = layerState.region ?: continue
            val nb = layerRegion.bounds
            val targetRect = RectF(nb.left, nb.top, nb.right, nb.bottom)
            baseTargetRectPool[i].set(targetRect)

            val tid = layerState.trackId
            trackIdPool[i] = tid

            val vx = layerRegion.velocityX
            val vy = layerRegion.velocityY
            velocityXPool[i] = vx
            velocityYPool[i] = vy

            velocityPerSecXPool[i] = layerRegion.velocityPerSecX
            velocityPerSecYPool[i] = layerRegion.velocityPerSecY

            accelPerSecXPool[i] = layerRegion.accelPerSecX
            accelPerSecYPool[i] = layerRegion.accelPerSecY

            val inAngle = layerRegion.angleDeg

            // Match existing smoothly displayed overlay rect/angle by trackId first, then spatial proximity,
            // so adding/dropping another face never causes active masks to snap or jump!
            var matchedPrevIdx = -1
            if (tid >= 0) {
                for (p in 0 until prevCount) {
                    if (!usedPrev[p] && prevTrackIdSnapshot[p] == tid) {
                        matchedPrevIdx = p
                        break
                    }
                }
            }
            if (matchedPrevIdx < 0 && prevCount > 0) {
                var bestDist = 0.30f
                for (p in 0 until prevCount) {
                    if (usedPrev[p]) continue
                    val prev = prevDisplaySnapshot[p]
                    val dx = prev.centerX() - targetRect.centerX()
                    val dy = prev.centerY() - targetRect.centerY()
                    val dist = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
                    if (dist < bestDist) {
                        bestDist = dist
                        matchedPrevIdx = p
                    }
                }
            }

            if (matchedPrevIdx >= 0) {
                usedPrev[matchedPrevIdx] = true
                val prevRect = prevDisplaySnapshot[matchedPrevIdx]
                val prevBase = prevBaseSnapshot[matchedPrevIdx]
                val prevVxSec = prevVelSecXSnapshot[matchedPrevIdx]
                val prevVySec = prevVelSecYSnapshot[matchedPrevIdx]
                val centerDx = abs(targetRect.centerX() - prevBase.centerX())
                val centerDy = abs(targetRect.centerY() - prevBase.centerY())
                val widthDelta = abs(targetRect.width() - prevBase.width())
                val heightDelta = abs(targetRect.height() - prevBase.height())
                val curVxSec = velocityPerSecXPool[i]
                val curVySec = velocityPerSecYPool[i]
                val directionReversed =
                    (prevVxSec * curVxSec < 0f && abs(curVxSec) >= com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC) ||
                        (prevVySec * curVySec < 0f && abs(curVySec) >= com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC)
                val isMovingNow =
                    abs(curVxSec) >= com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC ||
                        abs(curVySec) >= com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC ||
                        centerDx >= 0.004f ||
                        centerDy >= 0.004f ||
                        widthDelta >= 0.006f ||
                        heightDelta >= 0.006f ||
                        directionReversed
                if (isMovingNow) {
                    // Zero-Lag Motion Lock: immediately align onto fresh frame pose & direction on movement
                    baseTargetRectPool[i].set(targetRect)
                    val seedAlpha = if (directionReversed) 1.0f else 0.96f
                    displayRectPool[i].set(
                        prevRect.left + (targetRect.left - prevRect.left) * seedAlpha,
                        prevRect.top + (targetRect.top - prevRect.top) * seedAlpha,
                        prevRect.right + (targetRect.right - prevRect.right) * seedAlpha,
                        prevRect.bottom + (targetRect.bottom - prevRect.bottom) * seedAlpha
                    )
                } else {
                    // Stationary Lock: freeze anchor, display rect, velocity, and angle with zero jitter
                    baseTargetRectPool[i].set(prevRect)
                    displayRectPool[i].set(prevRect)
                    velocityXPool[i] = 0f
                    velocityYPool[i] = 0f
                    velocityPerSecXPool[i] = 0f
                    velocityPerSecYPool[i] = 0f
                    accelPerSecXPool[i] = 0f
                    accelPerSecYPool[i] = 0f
                }
                val prevAng = prevAngleSnapshot[matchedPrevIdx]
                displayAnglePool[i] = if (isMovingNow && !keepExistingAngles) inAngle else prevAng
                targetAnglePool[i] = if (!isMovingNow || keepExistingAngles) prevAng else inAngle
            } else {
                displayRectPool[i].set(targetRect)
                targetAnglePool[i] = inAngle
                displayAnglePool[i] = inAngle
            }
        }

        activeRectCount = newCount
        activeWatchdogTtlMs = watchdogTtlMs.coerceIn(120L, 3200L)
        if (!keepExistingContours) {
            targetNormalizedContours = normalizedContours
        }
        isBandMode = isHorizontalBand
        currentStyle = blurStyle
        currentIntensity = blurIntensity
        currentGrayscale = grayscaleBlur
        this.showTrackingIndicator = showTrackingIndicator
        bitmapPaint.colorFilter = if (grayscaleBlur) grayscaleFilter else null

        if (activeRectCount == 0) {
            lastConfirmedUiMs = 0L
            lastConfirmedNanos = 0L
            lastStepUptimeNanos = 0L
            targetNormalizedContours = emptyList()
            contoursByTrackId.clear()
            cancelAnimFrame()
            removeCallbacks(staleWatchdogRunnable)
            for (old in perFaceBuffers.clearAll()) {
                if (!old.isRecycled) old.recycle()
            }
            invalidate()
            return
        }

        lastConfirmedUiMs = SystemClock.uptimeMillis()
        val nowNanos = System.nanoTime()
        lastConfirmedNanos = nowNanos
        if (lastStepUptimeNanos <= 0L) {
            lastStepUptimeNanos = nowNanos
        }
        removeCallbacks(staleWatchdogRunnable)
        postDelayed(staleWatchdogRunnable, OVERLAY_WATCHDOG_CHECK_MS)

        val keepAnimating = stepLerpTowardTargets(lastConfirmedUiMs, nowNanos)
        invalidate()
        if (keepAnimating) {
            scheduleNextAnimFrame()
        } else {
            cancelAnimFrame()
        }
    }

    fun clearOverlay() {
        activeRectCount = 0
        lastConfirmedUiMs = 0L
        lastConfirmedNanos = 0L
        lastStepUptimeNanos = 0L
        targetNormalizedContours = emptyList()
        trackConfidences = emptyMap()
        contoursByTrackId.clear()
        for (old in perFaceBuffers.clearAll()) {
            if (!old.isRecycled) old.recycle()
        }
        cancelAnimFrame()
        removeCallbacks(staleWatchdogRunnable)
        invalidate()
    }

    override fun onDetachedFromWindow() {
        clearOverlay()
        super.onDetachedFromWindow()
    }

    companion object {
        private const val DEFAULT_OVERLAY_WATCHDOG_TTL_MS = 1950L
        private const val OVERLAY_WATCHDOG_CHECK_MS = 50L

        /**
         * Slices a padded independent face-crop Bitmap for a single face's Layer A or Layer B.
         * Safe to call off the UI thread (used inside mlWorkerJob to keep Ping-Pong swaps instant).
         */
        fun sliceFaceBitmap(source: Bitmap, normBounds: NormRect): Pair<Bitmap?, NormRect> {
            val sw = source.width
            val sh = source.height
            if (sw <= 1 || sh <= 1 || source.isRecycled) return null to normBounds
            val padX = (normBounds.width * 0.14f).coerceAtLeast(0.015f)
            val padY = (normBounds.height * 0.14f).coerceAtLeast(0.015f)
            val cL = (normBounds.left - padX).coerceIn(0f, 1f)
            val cT = (normBounds.top - padY).coerceIn(0f, 1f)
            val cR = (normBounds.right + padX).coerceIn(cL + 0.005f, 1f).coerceAtMost(1f)
            val cB = (normBounds.bottom + padY).coerceIn(cT + 0.005f, 1f).coerceAtMost(1f)
            val pxL = (cL * sw).toInt().coerceIn(0, sw - 1)
            val pxT = (cT * sh).toInt().coerceIn(0, sh - 1)
            val pxR = (cR * sw).roundToInt().coerceIn(pxL + 1, sw)
            val pxB = (cB * sh).roundToInt().coerceIn(pxT + 1, sh)
            val actualNorm = NormRect(
                pxL.toFloat() / sw,
                pxT.toFloat() / sh,
                pxR.toFloat() / sw,
                pxB.toFloat() / sh
            )
            val cropped = runCatching {
                Bitmap.createBitmap(source, pxL, pxT, pxR - pxL, pxB - pxT)
            }.getOrNull()
            return cropped to actualNorm
        }
    }

    private fun stepLerpAndInvalidate(frameTimeNanos: Long) {
        val now = SystemClock.uptimeMillis()
        // VSync-aligned lock-free Ping-Pong handoff: flip ANY face whose standby layer finished preparing.
        val readySwaps = perFaceBuffers.swapAllReady(now)
        for (res in readySwaps) {
            val evicted = res.evictedPayload
            if (evicted != null && !evicted.isRecycled && evicted !== res.activeLayer.payload) {
                evicted.recycle()
            }
        }
        // Proactive equal-bounds Layer A <-> B handoff before visible stutter, confidence drop, delay, or frame-budget pressure.
        val stepElapsedMs = ((System.nanoTime() - frameTimeNanos).coerceAtLeast(0L)) / 1_000_000L
        val frameBudgetRemainingMs = (16L - stepElapsedMs).coerceAtLeast(0L)
        val proactiveSwaps = perFaceBuffers.proactiveStepAll(
            nowMs = now,
            confidenceByTrackId = trackConfidences,
            maxFrameDelayMs = PerFaceDoubleBufferManager.DEFAULT_PROACTIVE_DELAY_MS,
            frameBudgetRemainingMs = frameBudgetRemainingMs
        )
        // Zero-void bidirectional A <-> B failover: if an active layer goes stale/fades/recedes,
        // immediately promote standby or restore last valid backup into the opposite slot.
        val failoverSwaps = perFaceBuffers.failoverAllDegraded(now)
        if (activeRectCount == 0 && readySwaps.isEmpty() && proactiveSwaps.isEmpty() && failoverSwaps.isEmpty()) return
        val keepAnimating = stepLerpTowardTargets(now, frameTimeNanos)
        invalidate()
        if (keepAnimating || perFaceBuffers.hasAnyPendingReady()) {
            scheduleNextAnimFrame()
        }
    }

    private fun stepLerpTowardTargets(nowUptimeMs: Long, nowNanos: Long = System.nanoTime()): Boolean {
        var anySignificantDelta = false
        val sinceConfirmMs = if (lastConfirmedNanos > 0L) {
            ((nowNanos - lastConfirmedNanos).coerceAtLeast(0L) / 1_000_000f)
        } else {
            (nowUptimeMs - lastConfirmedUiMs).coerceAtLeast(0L).toFloat()
        }
        val dtMs = if (lastStepUptimeNanos > 0L) {
            ((nowNanos - lastStepUptimeNanos).coerceIn(ScreenShieldService.SCAN_INTERVAL_NANOS, 34_000_000L) / 1_000_000.0)
        } else {
            PersonMotionTracker.TARGET_SUBFRAME_STEP_MS.toDouble()
        }
        lastStepUptimeNanos = nowNanos

        // Deadband-gated short extrapolation (max 85ms / +/-6% frame): prevents phantom swinging while
        // keeping the mask locked tightly to live face movement across PERSISTENCE_MS (1800ms) hold.
        val rawSinceSec = (sinceConfirmMs / 1000f).coerceAtLeast(0f)
        val coastSec = rawSinceSec.coerceIn(0f, com.example.shared.SharedMotionTracker.MAX_PREDICT_EXTRAPOLATION_SEC)
        val accelSec = min(coastSec, 0.05f)
        val accelHalfDtSq = 0.5f * accelSec * accelSec
        val damping = kotlin.math.exp(-rawSinceSec * 2.8).toFloat()

        val angleAlpha = (1.0 - kotlin.math.exp(-dtMs / 18.0)).toFloat().coerceIn(0.03f, 0.88f)

        for (i in 0 until activeRectCount) {
            val cur = displayRectPool[i]
            val base = baseTargetRectPool[i]
            val rawVx = velocityPerSecXPool[i].coerceIn(
                -com.example.shared.SharedMotionTracker.MAX_VELOCITY_X_PER_SEC,
                com.example.shared.SharedMotionTracker.MAX_VELOCITY_X_PER_SEC
            )
            val rawVy = velocityPerSecYPool[i].coerceIn(
                -com.example.shared.SharedMotionTracker.MAX_VELOCITY_Y_PER_SEC,
                com.example.shared.SharedMotionTracker.MAX_VELOCITY_Y_PER_SEC
            )
            val vxSec = if (abs(rawVx) < com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC) 0f else rawVx
            val vySec = if (abs(rawVy) < com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC) 0f else rawVy
            val axSec = if (vxSec == 0f) 0f else accelPerSecXPool.getOrElse(i) { 0f }.coerceIn(-3.5f, 3.5f)
            val aySec = if (vySec == 0f) 0f else accelPerSecYPool.getOrElse(i) { 0f }.coerceIn(-3.5f, 3.5f)
            val shiftX = if (vxSec == 0f) {
                0f
            } else {
                ((vxSec * coastSec + axSec * accelHalfDtSq) * damping).coerceIn(
                    -com.example.shared.SharedMotionTracker.MAX_PREDICT_SHIFT_X,
                    com.example.shared.SharedMotionTracker.MAX_PREDICT_SHIFT_X
                )
            }
            val shiftY = if (vySec == 0f) {
                0f
            } else {
                ((vySec * coastSec + aySec * accelHalfDtSq) * damping).coerceIn(
                    -com.example.shared.SharedMotionTracker.MAX_PREDICT_SHIFT_Y,
                    com.example.shared.SharedMotionTracker.MAX_PREDICT_SHIFT_Y
                )
            }
            val bw = base.width()
            val bh = base.height()
            val dstL = (base.left + shiftX).coerceIn(0f, (1f - bw).coerceAtLeast(0f))
            val dstT = (base.top + shiftY).coerceIn(0f, (1f - bh).coerceAtLeast(0f))
            val dstR = (dstL + bw).coerceIn(dstL, 1f)
            val dstB = (dstT + bh).coerceIn(dstT, 1f)

            val delta = max(
                max(abs(dstL - cur.left), abs(dstR - cur.right)),
                max(abs(dstT - cur.top), abs(dstB - cur.bottom))
            )
            val targetAng = targetAnglePool[i]
            val curAng = displayAnglePool[i]
            val angDiff = abs(targetAng - curAng)
            val speedMag = abs(vxSec) + abs(vySec)
            val adaptiveTauMs = when {
                abs(vxSec) >= 0.16f || speedMag >= 0.20f || delta >= 0.016f -> 1.2
                abs(vxSec) >= 0.06f || speedMag >= 0.07f || delta >= 0.008f -> 3.2
                else -> 8.0
            }
            val posAlpha = (1.0 - kotlin.math.exp(-dtMs / adaptiveTauMs)).toFloat().coerceIn(0.08f, 0.99f)
            if (delta > 0.0012f || angDiff > 0.25f || (damping > 0.08f && speedMag > com.example.shared.SharedMotionTracker.DEADBAND_SPEED_PER_SEC)) {
                anySignificantDelta = true
            }
            if (delta <= 0.0012f && speedMag == 0f) {
                // Snap cleanly to anchor at rest so there is zero residual wobble
                cur.set(dstL, dstT, dstR, dstB)
            } else {
                cur.set(
                    cur.left + (dstL - cur.left) * posAlpha,
                    cur.top + (dstT - cur.top) * posAlpha,
                    cur.right + (dstR - cur.right) * posAlpha,
                    cur.bottom + (dstB - cur.bottom) * posAlpha
                )
            }
            displayAnglePool[i] = if (angDiff <= 0.25f) targetAng else curAng + (targetAng - curAng) * angleAlpha
        }
        return anySignificantDelta
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val activeLayers = perFaceBuffers.activeLayersSnapshot()
        if (activeLayers.isEmpty()) return
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 1f || vh <= 1f) return
        // Direct Frame-Synced Pose: update mask coordinates on the exact draw frame with zero Animator lag
        val drawNanos = System.nanoTime()
        if (lastConfirmedNanos > 0L && activeRectCount > 0) {
            stepLerpTowardTargets(SystemClock.uptimeMillis(), drawNanos)
        }

        val intensityNorm = ((currentIntensity.coerceIn(0.25f, 1.0f) - 0.25f) / 0.75f).coerceIn(0f, 1f)
        val (baseColor, centerAlpha, styleAllowsBitmap) = when (currentStyle) {
            BlurStyle.SOLID_BLACK -> Triple(
                Color.rgb(8, 10, 12),
                (232f + intensityNorm * 23f).roundToInt().coerceIn(232, 255),
                false
            )
            BlurStyle.SOLID_GRAY -> Triple(
                Color.rgb(108, 114, 120),
                (224f + intensityNorm * 31f).roundToInt().coerceIn(224, 255),
                false
            )
            BlurStyle.FROSTED_SOLID -> Triple(
                Color.rgb(22, 30, 34),
                (218f + intensityNorm * 37f).roundToInt().coerceIn(218, 255),
                false
            )
            BlurStyle.GAUSSIAN, BlurStyle.PIXELATE -> Triple(
                Color.rgb(22, 30, 34),
                (218f + intensityNorm * 37f).roundToInt().coerceIn(218, 255),
                true
            )
        }

        // Draw EXACTLY ONE active layer (Layer A OR Layer B) per independent face pair.
        for (layerState in activeLayers) {
            val layerRegion = layerState.region ?: continue
            var poolIdx = -1
            for (p in 0 until activeRectCount) {
                if (trackIdPool[p] == layerState.trackId) {
                    poolIdx = p
                    break
                }
            }
            val nLeft: Float
            val nTop: Float
            val nRight: Float
            val nBottom: Float
            val nCx: Float
            val nCy: Float
            val baseCx: Float
            val baseCy: Float
            val angle: Float
            if (poolIdx >= 0) {
                val n = displayRectPool[poolIdx]
                val baseN = baseTargetRectPool[poolIdx]
                nLeft = n.left
                nTop = n.top
                nRight = n.right
                nBottom = n.bottom
                nCx = n.centerX()
                nCy = n.centerY()
                baseCx = baseN.centerX()
                baseCy = baseN.centerY()
                angle = displayAnglePool[poolIdx]
            } else {
                val nb = layerRegion.bounds
                nLeft = nb.left
                nTop = nb.top
                nRight = nb.right
                nBottom = nb.bottom
                nCx = nb.centerX
                nCy = nb.centerY
                baseCx = nCx
                baseCy = nCy
                angle = layerRegion.angleDeg
            }

            screenRectScratch.set(
                (nLeft * vw).coerceIn(0f, vw),
                (nTop * vh).coerceIn(0f, vh),
                (nRight * vw).coerceIn(0f, vw),
                (nBottom * vh).coerceIn(0f, vh)
            )
            val normContour = if (!isBandMode) {
                contoursByTrackId[layerState.trackId] ?: emptyList()
            } else {
                emptyList()
            }
            val screenContour = if (normContour.size >= 6) {
                val shiftX = nCx - baseCx
                val shiftY = nCy - baseCy
                val pts = renderScratch.contourScreenPts
                pts.clear()
                for (pt in normContour) {
                    pts.add(
                        PointF(
                            ((pt.x + shiftX) * vw).coerceIn(0f, vw),
                            ((pt.y + shiftY) * vh).coerceIn(0f, vh)
                        )
                    )
                }
                pts
            } else {
                emptyList()
            }
            val faceBmp = if (styleAllowsBitmap) layerState.payload else null
            ShieldOverlayRenderer.drawBlurredRegion(
                canvas = canvas,
                rect = screenRectScratch,
                viewW = vw,
                viewH = vh,
                blurredBmp = faceBmp,
                baseColor = baseColor,
                centerAlpha = centerAlpha,
                bitmapPaint = bitmapPaint,
                maskDstInPaint = maskDstInPaint,
                fallbackPaint = fallbackPaint,
                srcRect = srcRect,
                gradMatrix = gradMatrix,
                isHorizontalBand = layerState.isHorizontalBand,
                angleDeg = angle,
                scratch = renderScratch,
                contourPoints = screenContour,
                useSquareBoxMask = false,
                blurredBmpNormBounds = if (faceBmp != null) layerState.payloadNormBounds else null
            )
            if (layerState.showTrackingIndicator || showTrackingIndicator) {
                BlurRenderer.drawTrackingLockIndicator(
                    canvas = canvas,
                    rect = screenRectScratch,
                    angleDeg = angle,
                    isLockedEligible = true,
                    showBadge = !layerState.isHorizontalBand && screenRectScratch.width() >= 84f
                )
            }
        }
    }

    fun updateTrackConfidences(confidences: Map<Int, Float>) {
        trackConfidences = confidences
    }

    /** Lock-free read-only snapshot of every face's Layer A/B state for the independent auditor. */
    fun auditBufferSnapshot(): List<PerFaceBufferHealthSnapshot> = perFaceBuffers.auditSnapshot()

    /** Keeps active blur layers visible while an audit repair or re-acquisition is running. */
    fun extendWatchdogForAudit() {
        val now = SystemClock.uptimeMillis()
        lastConfirmedUiMs = now
        activeWatchdogTtlMs = maxOf(activeWatchdogTtlMs, DEFAULT_OVERLAY_WATCHDOG_TTL_MS + 1_200L)
        removeCallbacks(staleWatchdogRunnable)
        if (activeRectCount > 0) {
            postDelayed(staleWatchdogRunnable, OVERLAY_WATCHDOG_CHECK_MS)
        }
    }

    /** Swaps Layer A <-> B atomically for [trackId] (or all ready tracks) ONLY if standby is READY. */
    fun triggerAuditSafeSwap(trackId: Int?) {
        val now = SystemClock.uptimeMillis()
        if (trackId != null) {
            val res = perFaceBuffers.swapFaceIfReady(trackId, now)
            if (res?.swapped == true) {
                val evicted = res.evictedPayload
                if (evicted != null && !evicted.isRecycled && evicted !== res.activeLayer.payload) {
                    evicted.recycle()
                }
                invalidate()
            } else {
                val recovered = perFaceBuffers.failoverFaceIfDegraded(trackId, now, forceDegraded = false)
                if (recovered?.swapped == true) {
                    invalidate()
                }
            }
        } else {
            val swapped = perFaceBuffers.swapAllReady(now)
            for (res in swapped) {
                val evicted = res.evictedPayload
                if (evicted != null && !evicted.isRecycled && evicted !== res.activeLayer.payload) {
                    evicted.recycle()
                }
            }
            val recovered = perFaceBuffers.failoverAllDegraded(now)
            if (swapped.isNotEmpty() || recovered.isNotEmpty()) invalidate()
        }
    }

    /**
     * Immediately places or repositions a protective blur mask for an uncovered/drifted face
     * while preserving all currently active blur layers (never exposes faces during repair).
     */
    fun applyAuditEmergencyMask(trackId: Int?, bounds: NormRect?, preserveExisting: Boolean) {
        if (bounds == null) return
        val tid = trackId ?: -999_001
        val now = SystemClock.uptimeMillis()
        val rect = RectF(
            bounds.left.coerceIn(0f, 1f),
            bounds.top.coerceIn(0f, 1f),
            bounds.right.coerceIn(0f, 1f),
            bounds.bottom.coerceIn(0f, 1f)
        )
        if (rect.width() < 0.015f || rect.height() < 0.015f) return

        val existingIdx = (0 until activeRectCount).firstOrNull { idx ->
            trackIdPool.getOrNull(idx) == tid
        }
        if (existingIdx != null) {
            baseTargetRectPool[existingIdx].set(rect)
            displayRectPool[existingIdx].set(rect)
            velocityPerSecXPool[existingIdx] = 0f
            velocityPerSecYPool[existingIdx] = 0f
        } else if (preserveExisting || activeRectCount == 0) {
            if (activeRectCount < baseTargetRectPool.size) {
                baseTargetRectPool[activeRectCount].set(rect)
                displayRectPool[activeRectCount].set(rect)
                trackIdPool[activeRectCount] = tid
                velocityXPool[activeRectCount] = 0f
                velocityYPool[activeRectCount] = 0f
                velocityPerSecXPool[activeRectCount] = 0f
                velocityPerSecYPool[activeRectCount] = 0f
                accelPerSecXPool[activeRectCount] = 0f
                accelPerSecYPool[activeRectCount] = 0f
                targetAnglePool[activeRectCount] = 0f
                displayAnglePool[activeRectCount] = 0f
            } else {
                baseTargetRectPool.add(RectF(rect))
                displayRectPool.add(RectF(rect))
                trackIdPool.add(tid)
                velocityXPool.add(0f)
                velocityYPool.add(0f)
                velocityPerSecXPool.add(0f)
                velocityPerSecYPool.add(0f)
                accelPerSecXPool.add(0f)
                accelPerSecYPool.add(0f)
                targetAnglePool.add(0f)
                displayAnglePool.add(0f)
            }
            activeRectCount++
        }
        // Keep active layer alive inside perFaceBuffers using existing payload when available.
        val region = BufferedBlurRegion(trackId = tid, bounds = bounds)
        perFaceBuffers.updateFace(
            trackId = tid,
            region = region,
            payload = null,
            payloadNormBounds = bounds,
            isHorizontalBand = isBandMode,
            styleName = currentStyle.name,
            intensity = currentIntensity,
            grayscale = currentGrayscale,
            showTrackingIndicator = showTrackingIndicator,
            updatedAtMs = now,
            keepActivePayloadIfNull = true
        )
        lastConfirmedUiMs = now
        invalidate()
    }

    /** Freezes exact mask coordinates for a stationary face to stop static jitter. */
    fun freezeAuditStaticMask(trackId: Int?, bounds: NormRect?) {
        if (trackId == null || bounds == null) return
        val idx = (0 until activeRectCount).firstOrNull { trackIdPool.getOrNull(it) == trackId } ?: return
        baseTargetRectPool[idx].set(bounds.left, bounds.top, bounds.right, bounds.bottom)
        displayRectPool[idx].set(bounds.left, bounds.top, bounds.right, bounds.bottom)
        velocityPerSecXPool[idx] = 0f
        velocityPerSecYPool[idx] = 0f
        accelPerSecXPool[idx] = 0f
        accelPerSecYPool[idx] = 0f
        invalidate()
    }

    /**
     * Safely removes a single stray blur mask belonging strictly to a NON_SELECTED face
     * without disturbing any selected face's Layer A/B pair or clearing the screen.
     */
    fun removeAuditNonSelectedMask(trackId: Int?) {
        if (trackId == null) return
        val evicted = perFaceBuffers.removeTrack(trackId)
        for (bmp in evicted) {
            if (!bmp.isRecycled) bmp.recycle()
        }
        val idx = (0 until activeRectCount).firstOrNull { trackIdPool.getOrNull(it) == trackId } ?: run {
            invalidate()
            return
        }
        val last = activeRectCount - 1
        for (i in idx until last) {
            baseTargetRectPool[i].set(baseTargetRectPool[i + 1])
            displayRectPool[i].set(displayRectPool[i + 1])
            trackIdPool[i] = trackIdPool[i + 1]
            velocityXPool[i] = velocityXPool[i + 1]
            velocityYPool[i] = velocityYPool[i + 1]
            velocityPerSecXPool[i] = velocityPerSecXPool[i + 1]
            velocityPerSecYPool[i] = velocityPerSecYPool[i + 1]
            accelPerSecXPool[i] = accelPerSecXPool[i + 1]
            accelPerSecYPool[i] = accelPerSecYPool[i + 1]
            targetAnglePool[i] = targetAnglePool[i + 1]
            displayAnglePool[i] = displayAnglePool[i + 1]
        }
        activeRectCount = last.coerceAtLeast(0)
        invalidate()
    }
}
