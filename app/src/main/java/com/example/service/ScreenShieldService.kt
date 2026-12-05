package com.example.service

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ComposeShader
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.RenderEffect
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
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import androidx.core.content.IntentCompat
import com.example.MainActivity
import com.example.R
import com.example.ai.BlurRenderer
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.HaloMotionTracker
import com.example.ai.PersonDetectorEngine
import com.example.ai.PersonMotionTracker
import com.example.ai.SceneChangeType
import com.example.ai.TrackedPersonRegion
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ScreenShieldStatus
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class ScreenShieldService : Service() {

    companion object {
        const val ACTION_START = "com.example.service.ACTION_START_SHIELD"
        const val ACTION_STOP = "com.example.service.ACTION_STOP_SHIELD"
        const val ACTION_TOGGLE_PAUSE = "com.example.service.ACTION_TOGGLE_PAUSE"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"

        private const val CHANNEL_ID = "ghadd_screen_shield_channel"
        private const val NOTIFICATION_ID = 4019

        private val _status = MutableStateFlow<ScreenShieldStatus>(ScreenShieldStatus.Inactive)
        val status: StateFlow<ScreenShieldStatus> = _status.asStateFlow()

        fun start(context: Context, resultCode: Int, data: Intent) {
            val intent = Intent(context, ScreenShieldService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_RESULT_CODE, resultCode)
                putExtra(EXTRA_RESULT_DATA, data)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stop(context: Context) {
            val intent = Intent(context, ScreenShieldService::class.java).apply {
                action = ACTION_STOP
            }
            context.startService(intent)
        }

        fun togglePause(context: Context) {
            val intent = Intent(context, ScreenShieldService::class.java).apply {
                action = ACTION_TOGGLE_PAUSE
            }
            context.startService(intent)
        }
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())

    private var settingsRepo: SettingsRepository? = null
    private var currentSettings = AppSettings()
    private lateinit var detector: PersonDetectorEngine

    private var windowManager: WindowManager? = null
    private var overlayView: ShieldOverlayView? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var scanJob: Job? = null

    @Volatile
    private var frameSignal: CompletableDeferred<Unit>? = null

    @Volatile
    private var hasActiveDetections: Boolean = false

    @Volatile
    private var activeNormalizedRegions: List<RectF> = emptyList()

    private var screenWidth = 1080
    private var screenHeight = 1920
    private var screenDensity = DisplayMetrics.DENSITY_DEFAULT
    private var captureWidth = 480
    private var captureHeight = 853
    private var isPaused = false

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            mainHandler.post {
                stopShieldInternal()
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        detector = PersonDetectorEngine(applicationContext)
        settingsRepo = SettingsRepository(applicationContext)
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        createNotificationChannel()
        serviceScope.launch {
            settingsRepo?.settingsFlow?.collect { updated ->
                currentSettings = updated
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopShieldInternal()
                return START_NOT_STICKY
            }
            ACTION_TOGGLE_PAUSE -> {
                isPaused = !isPaused
                mainHandler.post {
                    if (isPaused) {
                        overlayView?.clearOverlay()
                    }
                    overlayView?.visibility = if (isPaused) View.GONE else View.VISIBLE
                }
                if (isPaused) {
                    hasActiveDetections = false
                    activeNormalizedRegions = emptyList()
                    motionTracker.reset()
                    haloTracker.reset()
                    sceneAnalyzer.reset()
                    passiveOutsideAnalyzer.reset()
                }
                val current = _status.value
                if (current is ScreenShieldStatus.Active) {
                    _status.value = current.copy(isPaused = isPaused)
                }
                updateNotification()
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

                startForegroundWithType()
                setupDisplayMetrics()
                attachOverlayWindow()
                startMediaProjection(resultCode, resultData)
            }
        }
        return START_STICKY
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

        val minScreenDim = max(1, minOf(screenWidth, screenHeight))
        val targetMinCapture = min(640, minScreenDim).toFloat()
        val scale = targetMinCapture / minScreenDim.toFloat()
        captureWidth = max(320, (screenWidth * scale).roundToInt())
        captureHeight = max(560, (screenHeight * scale).roundToInt())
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
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
        }

        runCatching {
            windowManager?.addView(view, params)
            overlayView = view
        }.onFailure {
            _status.value = ScreenShieldStatus.Error("تعذر عرض طبقة الحماية فوق الشاشة.")
            stopShieldInternal()
        }
    }

    private fun startMediaProjection(resultCode: Int, resultData: Intent) {
        val manager = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = manager.getMediaProjection(resultCode, resultData)
        if (projection == null) {
            _status.value = ScreenShieldStatus.Error("تعذر تهيئة جلسة حماية الشاشة.")
            stopShieldInternal()
            return
        }
        mediaProjection = projection
        projection.registerCallback(projectionCallback, mainHandler)

        val thread = HandlerThread("GhaddCaptureThread").apply { start() }
        captureThread = thread
        val handler = Handler(thread.looper)
        captureHandler = handler

        val reader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 3)
        reader.setOnImageAvailableListener({
            frameSignal?.complete(Unit)
        }, handler)
        imageReader = reader

        virtualDisplay = projection.createVirtualDisplay(
            "GhaddScreenShield",
            captureWidth,
            captureHeight,
            screenDensity,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            handler
        )

        _status.value = ScreenShieldStatus.Active(isPaused = false, detectedRegions = 0, lastScanMs = 0L)
        serviceScope.launch {
            val s = currentSettings
            detector.warmUp(s.blurTarget, s.powerProfile, s.personFilter)
        }
        startScanLoop()
    }

    private fun startScanLoop() {
        scanJob?.cancel()
        scanJob = serviceScope.launch {
            while (isActive) {
                val loopStartMs = SystemClock.elapsedRealtime()
                val settingsSnapshot = currentSettings
                if (!isPaused) {
                    runSingleScreenScan()
                }
                val scanDurationMs = SystemClock.elapsedRealtime() - loopStartMs
                val targetPeriodMs = if (hasActiveDetections) {
                    when (settingsSnapshot.powerProfile) {
                        PowerProfile.BATTERY_SAVER -> 55L
                        PowerProfile.BALANCED -> 40L
                        PowerProfile.HIGH_PRECISION -> 32L
                    }
                } else {
                    when (settingsSnapshot.powerProfile) {
                        PowerProfile.BATTERY_SAVER -> 75L
                        PowerProfile.BALANCED -> 38L
                        PowerProfile.HIGH_PRECISION -> 22L
                    }
                }
                val sleepMs = (targetPeriodMs - scanDurationMs).coerceAtLeast(14L)
                delay(sleepMs)
            }
        }
    }

    // 1100ms Hold grace period inside the 800-1200ms window keeps blur solid across missed frames
    private val motionTracker = PersonMotionTracker(maxMissedFrames = 4, holdGracePeriodMs = 1100L)
    private val haloTracker = HaloMotionTracker(maxBlindFollowMs = 2600L)
    private val sceneAnalyzer = FrameSceneAnalyzer(
        staticThreshold = 1.6f,
        sceneCutThreshold = 42.0f
    )
    private val passiveOutsideAnalyzer = FrameSceneAnalyzer(
        staticThreshold = 1.3f,
        sceneCutThreshold = 34.0f
    )
    @Volatile
    private var lastScannedPersonFilter: PersonFilter? = null
    @Volatile
    private var lastScannedBlurTarget: BlurTarget? = null

    private suspend fun runSingleScreenScan() {
        val reader = imageReader ?: return
        val activeOverlay = overlayView
        val hadActiveOverlay = activeOverlay?.hasActiveContent() == true
        val activeSettings = currentSettings
        val filterChanged = lastScannedPersonFilter != null && lastScannedPersonFilter != activeSettings.personFilter
        val targetChanged = lastScannedBlurTarget != null && lastScannedBlurTarget != activeSettings.blurTarget
        lastScannedPersonFilter = activeSettings.personFilter
        lastScannedBlurTarget = activeSettings.blurTarget
        if (filterChanged || targetChanged) {
            motionTracker.reset()
            haloTracker.reset()
            activeNormalizedRegions = emptyList()
        }

        // Acquire the latest screen frame directly WITHOUT ever hiding the overlay window
        val existingImage = runCatching { reader.acquireLatestImage() }.getOrNull()
        val image: Image? = if (existingImage != null) {
            existingImage
        } else {
            val signal = CompletableDeferred<Unit>()
            frameSignal = signal
            withTimeoutOrNull(32L) { signal.await() }
            frameSignal = null
            runCatching { reader.acquireLatestImage() }.getOrNull()
        }

        // Never drop held regions/overlay when SurfaceFlinger has not emitted a fresh frame yet
        if (image == null) {
            if (hadActiveOverlay && !filterChanged && !targetChanged) {
                motionTracker.refreshHold(SystemClock.elapsedRealtime())
            }
            return
        }

        val nowMs = SystemClock.elapsedRealtime()
        val bitmap = try {
            imageToBitmap(image)
        } finally {
            image.close()
        } ?: return

        var blurredFrameForOverlay: Bitmap? = null
        var bodyOverlayBitmap: Bitmap? = null
        try {
            val sceneChange = sceneAnalyzer.analyze(bitmap)
            val outsideChange = if (hadActiveOverlay && activeNormalizedRegions.isNotEmpty()) {
                passiveOutsideAnalyzer.analyzeOutsideRegions(bitmap, activeNormalizedRegions)
            } else {
                sceneChange
            }

            // Static/paused screen: keep existing blur continuously displayed and refresh Hold timer
            if (hadActiveOverlay &&
                !filterChanged &&
                !targetChanged &&
                sceneChange == SceneChangeType.STATIC &&
                outsideChange == SceneChangeType.STATIC
            ) {
                motionTracker.refreshHold(nowMs)
                return
            }

            val result = detector.detect(
                bitmap = bitmap,
                target = activeSettings.blurTarget,
                powerProfile = activeSettings.powerProfile,
                streamMode = true,
                personFilter = activeSettings.personFilter,
                silhouetteFallbackWhenNoFaces = hadActiveOverlay &&
                    !filterChanged &&
                    activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN,
                occludedNormalizedRegions = if (hadActiveOverlay && !filterChanged) {
                    activeNormalizedRegions
                } else {
                    emptyList()
                }
            )

            val extracted = PersonMotionTracker.extractTargetBounds(
                result = result,
                target = activeSettings.blurTarget,
                frameWidth = bitmap.width,
                frameHeight = bitmap.height,
                allowSilhouetteFallback = hadActiveOverlay &&
                    !filterChanged &&
                    activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN
            )
            val normalizedDetections = extracted.normalizedBounds
            val detectedAnglesDeg = extracted.eyeAnglesDeg
            val rejectedNormBounds = if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN) {
                val bw = bitmap.width.coerceAtLeast(1).toFloat()
                val bh = bitmap.height.coerceAtLeast(1).toFloat()
                result.rejectedFaceBounds.map { rb ->
                    RectF(
                        (rb.left / bw).coerceIn(0f, 1f),
                        (rb.top / bh).coerceIn(0f, 1f),
                        (rb.right / bw).coerceIn(0f, 1f),
                        (rb.bottom / bh).coerceIn(0f, 1f)
                    )
                }
            } else {
                emptyList()
            }

            val predPadRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else 0.16f
            val predLeadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.75f else 0.72f

            // Never let stale Hold tracks or Halo tracking cover a face belonging to the excluded gender
            if (rejectedNormBounds.isNotEmpty()) {
                motionTracker.evictTracksOverlapping(rejectedNormBounds, normalizedDetections)
                haloTracker.evictSignaturesOverlapping(rejectedNormBounds, normalizedDetections)
            }

            val isFullSceneCut = sceneChange == SceneChangeType.SCENE_CUT && outsideChange == SceneChangeType.SCENE_CUT
            val tracked: List<TrackedPersonRegion> = if (normalizedDetections.isNotEmpty()) {
                if (isFullSceneCut) {
                    val existingTracks = motionTracker.currentTracks()
                    val overlapsExisting = existingTracks.any { oldTrack ->
                        normalizedDetections.any { det ->
                            RectF.intersects(oldTrack.bounds, det) ||
                                hypot(
                                    (oldTrack.bounds.centerX() - det.centerX()).toDouble(),
                                    (oldTrack.bounds.centerY() - det.centerY()).toDouble()
                                ) < 0.35
                        }
                    }
                    if (!overlapsExisting) {
                        motionTracker.reset()
                        haloTracker.reset()
                    }
                }
                val updated = motionTracker.update(normalizedDetections, nowElapsedMs = nowMs)
                val updatedPredNorm = updated.map { it.predictedBounds(leadScale = predLeadScale, padRatio = predPadRatio) }
                haloTracker.updateSignatures(
                    bitmap = bitmap,
                    tracks = updated,
                    occludedRegions = updatedPredNorm,
                    target = activeSettings.blurTarget
                )
                updated
            } else if (isFullSceneCut && rejectedNormBounds.isNotEmpty()) {
                // Scene cut straight onto an excluded-gender person: clear all prior holds immediately
                motionTracker.reset()
                haloTracker.reset()
                detector.resetTrackingState()
                emptyList()
            } else if (hadActiveOverlay &&
                !filterChanged &&
                !targetChanged &&
                motionTracker.currentTracks().isNotEmpty() &&
                outsideChange == SceneChangeType.STATIC
            ) {
                // Stationary subject under the visible blur: refresh Hold so blur never drops out
                motionTracker.refreshHold(nowMs)
            } else if (hadActiveOverlay &&
                !filterChanged &&
                !targetChanged &&
                !isFullSceneCut &&
                motionTracker.currentTracks().isNotEmpty()
            ) {
                // Follow unblurred surrounding halo (hairline/jaw/neck/shoulders) L/R while overlay stays visible
                val haloFollowed = haloTracker.trackViaHalo(
                    bitmap = bitmap,
                    occludedRegions = activeNormalizedRegions,
                    target = activeSettings.blurTarget,
                    nowElapsedMs = nowMs
                )
                if (haloFollowed.isNotEmpty()) {
                    motionTracker.update(haloFollowed, nowElapsedMs = nowMs)
                } else {
                    motionTracker.update(emptyList(), nowElapsedMs = nowMs)
                }
            } else {
                // Only clear once the 1100ms Hold grace period genuinely expires
                motionTracker.update(emptyList(), nowElapsedMs = nowMs)
            }

            if (tracked.isEmpty()) {
                haloTracker.reset()
            }

            val trackIds = tracked.map { it.trackId }
            val predictedNorm = tracked.map { track ->
                track.predictedBounds(leadScale = predLeadScale, padRatio = predPadRatio)
            }
            val regions = predictedNorm.map { pred ->
                RectF(
                    pred.left * screenWidth,
                    pred.top * screenHeight,
                    pred.right * screenWidth,
                    pred.bottom * screenHeight
                )
            }
            val regionAngles = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY && detectedAnglesDeg.size == normalizedDetections.size) {
                tracked.map { track ->
                    var bestAngle = 0f
                    var bestDist = 0.25f
                    for (i in normalizedDetections.indices) {
                        val det = normalizedDetections[i]
                        val d = hypot(
                            (det.centerX() - track.bounds.centerX()).toDouble(),
                            (det.centerY() - track.bounds.centerY()).toDouble()
                        ).toFloat()
                        if (d < bestDist) {
                            bestDist = d
                            bestAngle = detectedAnglesDeg[i]
                        }
                    }
                    bestAngle
                }
            } else {
                List(regions.size) { 0f }
            }

            val shouldRenderBlurLayer = regions.isNotEmpty() || result.hasDetectedPeople
            if (shouldRenderBlurLayer) {
                val styledLayer = BlurRenderer.createStyledBackgroundLayer(
                    source = bitmap,
                    style = activeSettings.blurStyle,
                    intensity = activeSettings.blurIntensity
                )
                blurredFrameForOverlay = styledLayer

                if (activeSettings.blurTarget == BlurTarget.FULL_PERSON ||
                    activeSettings.blurTarget == BlurTarget.PERSONS_AND_FACES
                ) {
                    bodyOverlayBitmap = BlurRenderer.renderSelectiveOverlayOnly(
                        source = bitmap,
                        detection = result,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity,
                        trackedNormalizedRegions = predictedNorm,
                        precomputedStyledLayer = styledLayer
                    )
                }
            }

            result.maskBitmap?.recycle()

            hasActiveDetections = regions.isNotEmpty() || result.hasDetectedPeople
            activeNormalizedRegions = predictedNorm
            val elapsed = SystemClock.elapsedRealtime() - nowMs
            val frameForUi = blurredFrameForOverlay
            val bodyForUi = bodyOverlayBitmap
            // Ownership transfers to ShieldOverlayView on the main thread
            blurredFrameForOverlay = null
            bodyOverlayBitmap = null

            withContext(Dispatchers.Main) {
                val view = overlayView
                if (!isPaused && view != null) {
                    view.updateOverlayFrame(
                        newRegions = regions,
                        newTrackIds = trackIds,
                        newAnglesDeg = regionAngles,
                        style = activeSettings.blurStyle,
                        target = activeSettings.blurTarget,
                        intensity = activeSettings.blurIntensity,
                        blurredFrame = frameForUi,
                        bodyMaskOverlay = bodyForUi
                    )
                } else {
                    frameForUi?.recycle()
                    bodyForUi?.recycle()
                }
            }
            _status.value = ScreenShieldStatus.Active(
                isPaused = isPaused,
                detectedRegions = regions.size,
                lastScanMs = elapsed
            )
        } finally {
            blurredFrameForOverlay?.recycle()
            bodyOverlayBitmap?.recycle()
            bitmap.recycle()
        }
    }

    private fun imageToBitmap(image: Image): Bitmap? {
        val plane = image.planes.firstOrNull() ?: return null
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * image.width
        val paddedBitmap = Bitmap.createBitmap(
            image.width + rowPadding / pixelStride,
            image.height,
            Bitmap.Config.ARGB_8888
        )
        paddedBitmap.copyPixelsFromBuffer(buffer)
        val cropped = Bitmap.createBitmap(paddedBitmap, 0, 0, image.width, image.height)
        if (cropped !== paddedBitmap) paddedBitmap.recycle()
        return cropped
    }

    private fun stopShieldInternal() {
        scanJob?.cancel()
        scanJob = null
        frameSignal?.cancel()
        frameSignal = null
        hasActiveDetections = false
        activeNormalizedRegions = emptyList()
        lastScannedPersonFilter = null
        motionTracker.reset()
        haloTracker.reset()
        sceneAnalyzer.reset()
        passiveOutsideAnalyzer.reset()
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching {
            mediaProjection?.unregisterCallback(projectionCallback)
            mediaProjection?.stop()
        }
        mediaProjection = null
        runCatching { captureThread?.quitSafely() }
        captureThread = null
        captureHandler = null

        mainHandler.post {
            overlayView?.let { view ->
                view.release()
                runCatching { windowManager?.removeView(view) }
            }
            overlayView = null
        }

        _status.value = ScreenShieldStatus.Inactive
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.shield_notif_channel_name),
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = getString(R.string.shield_notif_channel_desc)
            }
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(channel)
        }
    }

    private fun updateNotification() {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIFICATION_ID, buildNotification())
    }

    private fun buildNotification(): Notification {
        val openAppIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ScreenShieldService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val pauseIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, ScreenShieldService::class.java).apply { action = ACTION_TOGGLE_PAUSE },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val pauseLabel = if (isPaused) {
            getString(R.string.shield_notif_resume)
        } else {
            getString(R.string.shield_notif_pause)
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(getString(R.string.shield_notif_title))
            .setContentText(
                if (isPaused) "الدرع متوقف مؤقتاً" else getString(R.string.shield_notif_text)
            )
            .setOngoing(true)
            .setContentIntent(openAppIntent)
            .addAction(0, pauseLabel, pauseIntent)
            .addAction(0, getString(R.string.shield_notif_stop), stopIntent)
            .build()
    }

    override fun onDestroy() {
        super.onDestroy()
        detector.close()
        serviceScope.cancel()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private class ShieldOverlayView(context: Context) : View(context) {
        private var targetRegions: List<RectF> = emptyList()
        private var targetTrackIds: List<Int> = emptyList()
        private var targetAngles: List<Float> = emptyList()
        private var interpolatedRegions: MutableList<RectF> = mutableListOf()
        private var interpolatedTrackIds: MutableList<Int> = mutableListOf()
        private var interpolatedAngles: MutableList<Float> = mutableListOf()
        private var blurredFrameBitmap: Bitmap? = null
        private var bodyOverlayBitmap: Bitmap? = null
        private var currentStyle: BlurStyle = BlurStyle.GAUSSIAN
        private var currentTarget: BlurTarget = BlurTarget.FULL_FACE
        private var currentIntensity: Float = AppSettings().blurIntensity

        private var baseColor: Int = Color.rgb(18, 28, 30)
        private var centerAlpha: Int = 236
        private var lastAppliedRenderEffectKey: Int = -1
        private var isInterpolating: Boolean = false

        private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        private val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        private val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        }
        private val srcRect = Rect()
        private val gradMatrix = Matrix()

        private val interpolationRunnable = object : Runnable {
            override fun run() {
                if (!isInterpolating) return
                val targets = targetRegions
                if (targets.isEmpty() || interpolatedRegions.size != targets.size) {
                    isInterpolating = false
                    invalidate()
                    return
                }

                var needsAnotherFrame = false
                val lerpFactor = 0.62f
                for (i in targets.indices) {
                    val current = interpolatedRegions[i]
                    val target = targets[i]
                    val dl = target.left - current.left
                    val dt = target.top - current.top
                    val dr = target.right - current.right
                    val db = target.bottom - current.bottom
                    val targetAng = targetAngles.getOrElse(i) { 0f }
                    val currentAng = interpolatedAngles.getOrElse(i) { targetAng }
                    val dAng = targetAng - currentAng
                    val maxDelta = max(max(abs(dl), abs(dt)), max(abs(dr), abs(db)))
                    if (maxDelta > 0.75f || abs(dAng) > 0.4f) {
                        current.set(
                            current.left + dl * lerpFactor,
                            current.top + dt * lerpFactor,
                            current.right + dr * lerpFactor,
                            current.bottom + db * lerpFactor
                        )
                        if (i < interpolatedAngles.size) {
                            interpolatedAngles[i] = currentAng + dAng * lerpFactor
                        }
                        needsAnotherFrame = true
                    } else {
                        current.set(target)
                        if (i < interpolatedAngles.size) {
                            interpolatedAngles[i] = targetAng
                        }
                    }
                }
                invalidate()
                if (needsAnotherFrame) {
                    postOnAnimation(this)
                } else {
                    isInterpolating = false
                }
            }
        }

        fun hasActiveContent(): Boolean {
            return targetRegions.isNotEmpty() || interpolatedRegions.isNotEmpty() || bodyOverlayBitmap != null
        }

        private fun recycleSafelyAfterDraw(bitmap: Bitmap?) {
            if (bitmap == null || bitmap.isRecycled) return
            postDelayed({
                runCatching {
                    if (!bitmap.isRecycled) bitmap.recycle()
                }
            }, 120L)
        }

        fun clearOverlay() {
            isInterpolating = false
            removeCallbacks(interpolationRunnable)
            targetRegions = emptyList()
            targetTrackIds = emptyList()
            targetAngles = emptyList()
            interpolatedRegions.clear()
            interpolatedTrackIds.clear()
            interpolatedAngles.clear()
            val oldBlurred = blurredFrameBitmap
            blurredFrameBitmap = null
            val oldBody = bodyOverlayBitmap
            bodyOverlayBitmap = null
            recycleSafelyAfterDraw(oldBlurred)
            recycleSafelyAfterDraw(oldBody)
            invalidate()
        }

        fun release() {
            isInterpolating = false
            removeCallbacks(interpolationRunnable)
            targetRegions = emptyList()
            targetTrackIds = emptyList()
            targetAngles = emptyList()
            interpolatedRegions.clear()
            interpolatedTrackIds.clear()
            interpolatedAngles.clear()
            blurredFrameBitmap?.let { if (!it.isRecycled) it.recycle() }
            blurredFrameBitmap = null
            bodyOverlayBitmap?.let { if (!it.isRecycled) it.recycle() }
            bodyOverlayBitmap = null
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                setRenderEffect(null)
            }
        }

        fun updateOverlayFrame(
            newRegions: List<RectF>,
            newTrackIds: List<Int>,
            newAnglesDeg: List<Float>,
            style: BlurStyle,
            target: BlurTarget,
            intensity: Float,
            blurredFrame: Bitmap?,
            bodyMaskOverlay: Bitmap?
        ) {
            currentStyle = style
            currentTarget = target
            currentIntensity = intensity.coerceIn(0.25f, 1.0f)

            // Defer recycling replaced bitmaps until RenderThread finishes any pending frame draw
            if (blurredFrame !== blurredFrameBitmap) {
                val old = blurredFrameBitmap
                blurredFrameBitmap = blurredFrame
                recycleSafelyAfterDraw(old)
            }
            if (bodyMaskOverlay !== bodyOverlayBitmap) {
                val oldBody = bodyOverlayBitmap
                bodyOverlayBitmap = bodyMaskOverlay
                recycleSafelyAfterDraw(oldBody)
            }

            when (style) {
                BlurStyle.GAUSSIAN -> {
                    baseColor = Color.rgb(18, 28, 30)
                    centerAlpha = (195 + (currentIntensity * 55f)).roundToInt().coerceIn(195, 252)
                }
                BlurStyle.PIXELATE -> {
                    baseColor = Color.rgb(16, 30, 28)
                    centerAlpha = (210 + (currentIntensity * 42f)).roundToInt().coerceIn(210, 252)
                }
                BlurStyle.FROSTED_SOLID -> {
                    baseColor = Color.rgb(10, 40, 36)
                    centerAlpha = (225 + (currentIntensity * 30f)).roundToInt().coerceIn(225, 255)
                }
            }

            applyHardwareRenderEffectIfSupported()
            updateTargetsWithInterpolation(newRegions, newTrackIds, newAnglesDeg)
            if ((newRegions.isNotEmpty() || bodyOverlayBitmap != null) && visibility != VISIBLE) {
                visibility = VISIBLE
            }
            invalidate()
        }

        private fun applyHardwareRenderEffectIfSupported() {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
            val norm = ((currentIntensity - 0.25f) / 0.75f).coerceIn(0f, 1f)
            val edgeBlurPx = when (currentTarget) {
                BlurTarget.EYES_ONLY -> 8f + norm * 8f
                else -> 10f + norm * 14f
            }
            val key = (edgeBlurPx.roundToInt() * 31) + currentTarget.ordinal
            if (key == lastAppliedRenderEffectKey) return
            lastAppliedRenderEffectKey = key
            setRenderEffect(
                RenderEffect.createBlurEffect(
                    edgeBlurPx,
                    edgeBlurPx,
                    Shader.TileMode.DECAL
                )
            )
        }

        private fun updateTargetsWithInterpolation(
            newRegions: List<RectF>,
            newTrackIds: List<Int>,
            newAnglesDeg: List<Float>
        ) {
            val nextTargets = newRegions.map { RectF(it) }
            val nextIds = nextTargets.indices.map { idx -> newTrackIds.getOrElse(idx) { -1 - idx } }
            val nextAngles = nextTargets.indices.map { idx -> newAnglesDeg.getOrElse(idx) { 0f } }
            if (nextTargets.isEmpty()) {
                targetRegions = emptyList()
                targetTrackIds = emptyList()
                targetAngles = emptyList()
                interpolatedRegions.clear()
                interpolatedTrackIds.clear()
                interpolatedAngles.clear()
                isInterpolating = false
                removeCallbacks(interpolationRunnable)
                return
            }

            val previous = interpolatedRegions.toMutableList()
            val prevIds = interpolatedTrackIds.toMutableList()
            val prevAngles = interpolatedAngles.toMutableList()
            val matchedStarts = mutableListOf<RectF>()
            val matchedStartAngles = mutableListOf<Float>()
            val refDim = min(width, height).coerceAtLeast(720)
            val maxMatchDist = refDim * 0.45f
            val snapJumpDist = refDim * 0.28f

            for (targetIdx in nextTargets.indices) {
                val target = nextTargets[targetIdx]
                val targetId = nextIds[targetIdx]
                val targetAngle = nextAngles[targetIdx]

                // Prefer exact persistent trackId lock so L/R video motion stays glued to the same person
                val idMatchIdx = if (targetId >= 0) prevIds.indexOf(targetId) else -1
                if (idMatchIdx >= 0) {
                    matchedStarts.add(RectF(previous.removeAt(idMatchIdx)))
                    prevIds.removeAt(idMatchIdx)
                    matchedStartAngles.add(prevAngles.removeAt(idMatchIdx))
                    continue
                }

                var bestIdx = -1
                var bestDist = maxMatchDist
                for (i in previous.indices) {
                    val candidate = previous[i]
                    val dist = hypot(
                        (candidate.centerX() - target.centerX()).toDouble(),
                        (candidate.centerY() - target.centerY()).toDouble()
                    ).toFloat()
                    val overlaps = RectF.intersects(candidate, target)
                    if ((overlaps || dist < maxMatchDist) && dist < bestDist) {
                        bestDist = dist
                        bestIdx = i
                    }
                }
                if (bestIdx >= 0 && bestDist <= snapJumpDist) {
                    matchedStarts.add(RectF(previous.removeAt(bestIdx)))
                    prevIds.removeAt(bestIdx)
                    matchedStartAngles.add(prevAngles.removeAt(bestIdx))
                } else {
                    if (bestIdx >= 0) {
                        previous.removeAt(bestIdx)
                        prevIds.removeAt(bestIdx)
                        prevAngles.removeAt(bestIdx)
                    }
                    // Brand-new entrant or large jump: render immediately at target with zero lerp delay
                    matchedStarts.add(RectF(target))
                    matchedStartAngles.add(targetAngle)
                }
            }

            targetRegions = nextTargets
            targetTrackIds = nextIds
            targetAngles = nextAngles
            interpolatedRegions = matchedStarts
            interpolatedTrackIds = nextIds.toMutableList()
            interpolatedAngles = matchedStartAngles
            val needsSmoothing = targetRegions.indices.any { i ->
                val c = interpolatedRegions[i]
                val t = targetRegions[i]
                val ca = interpolatedAngles[i]
                val ta = targetAngles[i]
                abs(t.left - c.left) > 0.75f ||
                    abs(t.top - c.top) > 0.75f ||
                    abs(t.right - c.right) > 0.75f ||
                    abs(t.bottom - c.bottom) > 0.75f ||
                    abs(ta - ca) > 0.4f
            }
            if (needsSmoothing && !isInterpolating) {
                isInterpolating = true
                postOnAnimation(interpolationRunnable)
            } else if (!needsSmoothing) {
                isInterpolating = false
                removeCallbacks(interpolationRunnable)
            }
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val viewW = width.toFloat()
            val viewH = height.toFloat()
            if (viewW <= 0f || viewH <= 0f) return

            val bodyBmp = bodyOverlayBitmap
            val showBodyMask = (currentTarget == BlurTarget.FULL_PERSON || currentTarget == BlurTarget.PERSONS_AND_FACES)
            if (showBodyMask && bodyBmp != null && !bodyBmp.isRecycled) {
                val dst = RectF(0f, 0f, viewW, viewH)
                canvas.drawBitmap(bodyBmp, null, dst, bitmapPaint)
            }

            val blurredBmp = blurredFrameBitmap
            val isHorizontalEyeStrip = currentTarget == BlurTarget.EYES_ONLY
            for (i in interpolatedRegions.indices) {
                val rect = interpolatedRegions[i]
                val angle = if (isHorizontalEyeStrip) interpolatedAngles.getOrElse(i) { 0f } else 0f
                ShieldOverlayRenderer.drawBlurredRegion(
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
                    gradMatrix = gradMatrix,
                    isHorizontalBand = isHorizontalEyeStrip,
                    angleDeg = angle
                )
            }
        }
    }
}

internal object ShieldOverlayRenderer {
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
        angleDeg: Float = 0f
    ) {
        if (rect.width() <= 2f || rect.height() <= 2f) return
        val rx = (rect.width() * 0.5f).coerceAtLeast(2f)
        val ry = (rect.height() * 0.5f).coerceAtLeast(2f)

        val shouldRotate = abs(angleDeg) > 0.4f
        if (shouldRotate) {
            canvas.save()
            canvas.rotate(angleDeg, rect.centerX(), rect.centerY())
        }
        try {
            if (blurredBmp != null && !blurredBmp.isRecycled && blurredBmp.width > 0 && blurredBmp.height > 0) {
                val scaleX = blurredBmp.width.toFloat() / viewW
                val scaleY = blurredBmp.height.toFloat() / viewH
                val srcLeft = (rect.left * scaleX).roundToInt().coerceIn(0, blurredBmp.width - 1)
                val srcTop = (rect.top * scaleY).roundToInt().coerceIn(0, blurredBmp.height - 1)
                val srcRight = (rect.right * scaleX).roundToInt().coerceIn(srcLeft + 1, blurredBmp.width)
                val srcBottom = (rect.bottom * scaleY).roundToInt().coerceIn(srcTop + 1, blurredBmp.height)
                srcRect.set(srcLeft, srcTop, srcRight, srcBottom)

                val layerBounds = RectF(rect.left - 2f, rect.top - 2f, rect.right + 2f, rect.bottom + 2f)
                val layerId = canvas.saveLayer(layerBounds, null)
                canvas.drawBitmap(blurredBmp, srcRect, rect, bitmapPaint)

                val featherMask: Shader = if (isHorizontalBand) {
                    buildHorizontalStripShader(rect, opaqueAlpha = 255, r = 0, g = 0, b = 0)
                } else {
                    RadialGradient(
                        0f,
                        0f,
                        1f,
                        intArrayOf(
                            Color.BLACK,
                            Color.BLACK,
                            Color.argb(215, 0, 0, 0),
                            Color.argb(80, 0, 0, 0),
                            Color.TRANSPARENT
                        ),
                        floatArrayOf(0f, 0.50f, 0.74f, 0.90f, 0.98f),
                        Shader.TileMode.CLAMP
                    ).also { grad ->
                        gradMatrix.reset()
                        gradMatrix.postScale(rx, ry)
                        gradMatrix.postTranslate(rect.centerX(), rect.centerY())
                        grad.setLocalMatrix(gradMatrix)
                    }
                }
                maskDstInPaint.shader = featherMask
                // Mask across the FULL layerBounds rectangle so all 4 corners become completely TRANSPARENT
                canvas.drawRect(layerBounds, maskDstInPaint)
                canvas.restoreToCount(layerId)
            } else {
                val r = Color.red(baseColor)
                val g = Color.green(baseColor)
                val b = Color.blue(baseColor)
                if (isHorizontalBand) {
                    fallbackPaint.shader = buildHorizontalStripShader(rect, opaqueAlpha = centerAlpha, r = r, g = g, b = b)
                    canvas.drawRect(rect, fallbackPaint)
                } else {
                    val grad = RadialGradient(
                        0f,
                        0f,
                        1f,
                        intArrayOf(
                            Color.argb(centerAlpha, r, g, b),
                            Color.argb((centerAlpha * 0.92f).toInt(), r, g, b),
                            Color.argb((centerAlpha * 0.45f).toInt(), r, g, b),
                            Color.TRANSPARENT
                        ),
                        floatArrayOf(0f, 0.54f, 0.80f, 0.98f),
                        Shader.TileMode.CLAMP
                    )
                    gradMatrix.reset()
                    gradMatrix.postScale(rx, ry)
                    gradMatrix.postTranslate(rect.centerX(), rect.centerY())
                    grad.setLocalMatrix(gradMatrix)
                    fallbackPaint.shader = grad
                    canvas.drawOval(rect, fallbackPaint)
                }
            }
        } finally {
            if (shouldRotate) {
                canvas.restore()
            }
        }
    }

    private fun buildHorizontalStripShader(
        rect: RectF,
        opaqueAlpha: Int,
        r: Int,
        g: Int,
        b: Int
    ): Shader {
        val midAlpha = (opaqueAlpha * 0.74f).roundToInt().coerceIn(0, 255)
        val solidColor = Color.argb(opaqueAlpha, r, g, b)
        val softColor = Color.argb(midAlpha, r, g, b)
        val horizGrad = LinearGradient(
            rect.left,
            rect.centerY(),
            rect.right,
            rect.centerY(),
            intArrayOf(
                Color.TRANSPARENT,
                softColor,
                solidColor,
                solidColor,
                softColor,
                Color.TRANSPARENT
            ),
            floatArrayOf(0.02f, 0.16f, 0.25f, 0.75f, 0.84f, 0.98f),
            Shader.TileMode.CLAMP
        )
        val vertGrad = LinearGradient(
            rect.centerX(),
            rect.top,
            rect.centerX(),
            rect.bottom,
            intArrayOf(
                Color.TRANSPARENT,
                Color.argb(190, 255, 255, 255),
                Color.WHITE,
                Color.WHITE,
                Color.argb(190, 255, 255, 255),
                Color.TRANSPARENT
            ),
            floatArrayOf(0.03f, 0.22f, 0.34f, 0.66f, 0.78f, 0.97f),
            Shader.TileMode.CLAMP
        )
        return ComposeShader(horizGrad, vertGrad, PorterDuff.Mode.MULTIPLY)
    }
}
