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
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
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
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ScreenShieldStatus
import com.example.domain.model.StrictPersonFilterEngine
import com.example.domain.model.TemporalGenderStabilizer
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
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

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

    private val motionTracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1100L)
    private val haloTracker = HaloMotionTracker(maxBlindFollowMs = 2600L)
    private val genderStabilizer = TemporalGenderStabilizer(historySize = 5)
    private val sceneAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.6f, sceneCutThreshold = 42.0f)
    private val passiveOutsideAnalyzer = FrameSceneAnalyzer(staticThreshold = 1.4f, sceneCutThreshold = 34.0f)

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
                    genderStabilizer.clear()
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

        val maxSide = max(screenWidth, screenHeight).toFloat()
        val scale = (640f / maxSide).coerceAtMost(1f)
        captureWidth = ((screenWidth * scale).roundToInt() / 2 * 2).coerceAtLeast(240)
        captureHeight = ((screenHeight * scale).roundToInt() / 2 * 2).coerceAtLeast(240)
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
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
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

        val reader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 2)
        imageReader = reader
        reader.setOnImageAvailableListener({
            frameSignal?.complete(Unit)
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

        _status.value = ScreenShieldStatus.Active(
            isPaused = isPaused,
            detectedRegions = 0,
            lastScanMs = 0L
        )
        updateNotification()
        startScanLoop()
    }

    private fun startScanLoop() {
        scanJob?.cancel()
        scanJob = serviceScope.launch {
            val initSettings = currentSettings
            runCatching {
                detector.warmUp(
                    target = initSettings.blurTarget,
                    powerProfile = initSettings.powerProfile,
                    personFilter = initSettings.personFilter
                )
            }

            var lastFilter = initSettings.personFilter
            var lastTarget = initSettings.blurTarget
            var lastRenderedStyle = initSettings.blurStyle

            while (isActive) {
                val activeSettings = currentSettings
                val filterChanged = activeSettings.personFilter != lastFilter
                val targetChanged = activeSettings.blurTarget != lastTarget
                if (filterChanged || targetChanged) {
                    lastFilter = activeSettings.personFilter
                    lastTarget = activeSettings.blurTarget
                    motionTracker.reset()
                    haloTracker.reset()
                    genderStabilizer.clear()
                    detector.resetTrackingState()
                    hasActiveDetections = false
                    activeNormalizedRegions = emptyList()
                    mainHandler.post { overlayView?.clearOverlay() }
                }

                if (isPaused) {
                    delay(120L)
                    continue
                }

                val signal = CompletableDeferred<Unit>()
                frameSignal = signal
                withTimeoutOrNull(14L) {
                    signal.await()
                }

                val frameBitmap = acquireLatestFrameBitmap()
                if (frameBitmap == null) {
                    delay(12L)
                    continue
                }

                val loopStart = SystemClock.elapsedRealtime()
                try {
                    val sceneChange = if (hasActiveDetections && activeNormalizedRegions.isNotEmpty()) {
                        passiveOutsideAnalyzer.analyzeOutsideRegions(frameBitmap, activeNormalizedRegions)
                    } else {
                        sceneAnalyzer.analyze(frameBitmap)
                    }
                    val isFullSceneCut = sceneChange == SceneChangeType.SCENE_CUT

                    if (sceneChange == SceneChangeType.STATIC && hasActiveDetections && activeNormalizedRegions.isNotEmpty()) {
                        val held = motionTracker.refreshHold(loopStart)
                        val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else 0.16f
                        val heldNorm = held.map { it.predictedBounds(leadScale = 0.55f, padRatio = padRatio) }
                        activeNormalizedRegions = heldNorm
                        _status.value = ScreenShieldStatus.Active(
                            isPaused = false,
                            detectedRegions = heldNorm.size,
                            lastScanMs = (SystemClock.elapsedRealtime() - loopStart).coerceAtLeast(1L)
                        )
                        delay(18L)
                        continue
                    }

                    val hadActive = hasActiveDetections
                    val rawDetection = detector.detect(
                        bitmap = frameBitmap,
                        target = activeSettings.blurTarget,
                        powerProfile = activeSettings.powerProfile,
                        streamMode = true,
                        personFilter = activeSettings.personFilter,
                        silhouetteFallbackWhenNoFaces = hadActive &&
                            (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN ||
                                activeSettings.personFilter == PersonFilter.WOMEN_ONLY),
                        occludedNormalizedRegions = activeNormalizedRegions
                    )

                    val fw = frameBitmap.width.coerceAtLeast(1).toFloat()
                    val fh = frameBitmap.height.coerceAtLeast(1).toFloat()
                    val rawFaceNorm = rawDetection.faceRegions.map { r ->
                        RectF(
                            (r.bounds.left / fw).coerceIn(0f, 1f),
                            (r.bounds.top / fh).coerceIn(0f, 1f),
                            (r.bounds.right / fw).coerceIn(0f, 1f),
                            (r.bounds.bottom / fh).coerceIn(0f, 1f)
                        )
                    }
                    val overlapsPreviousOnCut = activeNormalizedRegions.any { prev ->
                        rawFaceNorm.any { curr -> RectF.intersects(prev, curr) }
                    }
                    if (isFullSceneCut && (!overlapsPreviousOnCut || rawDetection.rejectedFaceBounds.isNotEmpty())) {
                        motionTracker.reset()
                        haloTracker.reset()
                        genderStabilizer.clear()
                        hasActiveDetections = false
                        activeNormalizedRegions = emptyList()
                        mainHandler.post { overlayView?.clearOverlay() }
                    }

                    val stabilizedRegions = rawDetection.faceRegions.mapIndexed { idx, region ->
                        val stabilized = genderStabilizer.stabilize(region, idx)
                        if (stabilized.gender != region.gender && stabilized.gender != com.example.domain.model.DetectedGender.UNKNOWN) {
                            when (stabilized.gender) {
                                com.example.domain.model.DetectedGender.FEMALE ->
                                    stabilized.copy(femaleConfidence = maxOf(stabilized.femaleConfidence, 0.62f))
                                com.example.domain.model.DetectedGender.MALE ->
                                    stabilized.copy(femaleConfidence = minOf(stabilized.femaleConfidence, 0.38f))
                                com.example.domain.model.DetectedGender.UNKNOWN -> stabilized
                            }
                        } else {
                            stabilized
                        }
                    }
                    val filterSelection = StrictPersonFilterEngine.filterRegions(
                        regions = stabilizedRegions,
                        personFilter = activeSettings.personFilter
                    )
                    val filteredRegions = if (activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN) {
                        stabilizedRegions
                    } else {
                        filterSelection.acceptedRegions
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

                    val extracted = PersonMotionTracker.extractTargetBounds(
                        result = result,
                        target = activeSettings.blurTarget,
                        frameWidth = frameBitmap.width,
                        frameHeight = frameBitmap.height,
                        allowSilhouetteFallback = hadActive &&
                            activeSettings.personFilter == PersonFilter.WOMEN_AND_MEN
                    )

                    val rejectedNormBounds = allRejected.map { rb ->
                        RectF(
                            (rb.left / fw).coerceIn(0f, 1f),
                            (rb.top / fh).coerceIn(0f, 1f),
                            (rb.right / fw).coerceIn(0f, 1f),
                            (rb.bottom / fh).coerceIn(0f, 1f)
                        )
                    }

                    if (isFullSceneCut && rejectedNormBounds.isNotEmpty()) {
                        motionTracker.reset()
                        haloTracker.reset()
                        genderStabilizer.clear()
                    } else if (activeSettings.personFilter != PersonFilter.WOMEN_AND_MEN &&
                        rejectedNormBounds.isNotEmpty()
                    ) {
                        motionTracker.evictTracksOverlapping(rejectedNormBounds, extracted.normalizedBounds)
                        haloTracker.evictSignaturesOverlapping(rejectedNormBounds, extracted.normalizedBounds)
                    }

                    val boundsForTracking = if (extracted.normalizedBounds.isNotEmpty()) {
                        extracted.normalizedBounds
                    } else if (hadActive && activeNormalizedRegions.isNotEmpty()) {
                        haloTracker.trackViaHalo(
                            bitmap = frameBitmap,
                            occludedRegions = activeNormalizedRegions,
                            target = activeSettings.blurTarget,
                            nowElapsedMs = loopStart
                        )
                    } else {
                        emptyList()
                    }

                    val tracked = motionTracker.update(boundsForTracking, loopStart)
                    if (extracted.normalizedBounds.isNotEmpty()) {
                        haloTracker.updateSignatures(
                            bitmap = frameBitmap,
                            tracks = tracked,
                            occludedRegions = activeNormalizedRegions,
                            target = activeSettings.blurTarget
                        )
                    }

                    val padRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else 0.16f
                    val leadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.78f else 0.72f
                    val predictedNorm = tracked.map { it.predictedBounds(leadScale = leadScale, padRatio = padRatio) }

                    val shouldRenderBlurLayer = result.hasFilteredTargetPeople || predictedNorm.isNotEmpty()
                    hasActiveDetections = result.hasFilteredTargetPeople || predictedNorm.isNotEmpty()
                    activeNormalizedRegions = predictedNorm

                    val styledLayer = if (shouldRenderBlurLayer && activeSettings.blurStyle != BlurStyle.FROSTED_SOLID) {
                        BlurRenderer.createStyledBackgroundLayer(
                            source = frameBitmap,
                            style = activeSettings.blurStyle,
                            intensity = activeSettings.blurIntensity
                        )
                    } else {
                        null
                    }
                    rawDetection.maskBitmap?.recycle()

                    val isBand = activeSettings.blurTarget == BlurTarget.EYES_ONLY
                    val angles = if (isBand && extracted.eyeAnglesDeg.size == predictedNorm.size) {
                        extracted.eyeAnglesDeg
                    } else {
                        List(predictedNorm.size) { 0f }
                    }

                    lastRenderedStyle = activeSettings.blurStyle
                    mainHandler.post {
                        overlayView?.updateTargets(
                            normalizedRects = predictedNorm,
                            anglesDeg = angles,
                            isHorizontalBand = isBand,
                            blurStyle = lastRenderedStyle,
                            blurIntensity = activeSettings.blurIntensity,
                            styledBitmap = styledLayer
                        )
                    }

                    val elapsed = (SystemClock.elapsedRealtime() - loopStart).coerceAtLeast(1L)
                    _status.value = ScreenShieldStatus.Active(
                        isPaused = false,
                        detectedRegions = predictedNorm.size,
                        lastScanMs = elapsed
                    )

                    val cadenceDelay = when (activeSettings.powerProfile) {
                        PowerProfile.HIGH_PRECISION -> 10L
                        PowerProfile.BALANCED -> 16L
                        PowerProfile.BATTERY_SAVER -> 24L
                    }
                    delay(cadenceDelay)
                } finally {
                    if (!frameBitmap.isRecycled) {
                        frameBitmap.recycle()
                    }
                }
            }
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
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * image.width
            val paddedWidth = image.width + rowPadding / pixelStride
            val raw = Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888)
            buffer.rewind()
            raw.copyPixelsFromBuffer(buffer)
            if (paddedWidth == image.width) {
                raw
            } else {
                Bitmap.createBitmap(raw, 0, 0, image.width, image.height).also {
                    raw.recycle()
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { image.close() }
        }
    }

    private fun stopShieldInternal() {
        scanJob?.cancel()
        scanJob = null
        hasActiveDetections = false
        activeNormalizedRegions = emptyList()
        motionTracker.reset()
        haloTracker.reset()
        genderStabilizer.clear()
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

        _status.value = ScreenShieldStatus.Inactive
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
        stopSelf()
    }

    override fun onDestroy() {
        scanJob?.cancel()
        serviceScope.cancel()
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
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val pauseIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ScreenShieldService::class.java).apply { action = ACTION_TOGGLE_PAUSE },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, ScreenShieldService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val pauseTitle = if (isPaused) "استئناف" else "إيقاف مؤقت"
        val statusText = if (isPaused) "الحماية متوقفة مؤقتاً" else "درع الشاشة نشط محلياً"

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(statusText)
            .setOngoing(true)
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
        if (rect.width() <= 1f || rect.height() <= 1f) return

        val cx = rect.centerX()
        val cy = rect.centerY()
        val safeHw = (rect.width() * 0.485f).coerceAtLeast(2f)
        val safeHh = (rect.height() * 0.485f).coerceAtLeast(2f)
        val effectiveAngle = if (isHorizontalBand) angleDeg else 0f

        val capRx: Float
        val capRy: Float
        if (safeHw > safeHh * 1.18f) {
            capRx = min(safeHw, safeHh * 1.24f)
            capRy = safeHh
        } else if (safeHh > safeHw * 1.18f) {
            capRx = safeHw
            capRy = min(safeHh, safeHw * 1.24f)
        } else {
            capRx = safeHw
            capRy = safeHh
        }

        val rad = Math.toRadians(effectiveAngle.toDouble())
        val cosA = abs(cos(rad)).toFloat()
        val sinA = abs(sin(rad)).toFloat()
        val rotHalfW = safeHw * cosA + safeHh * sinA + 1f
        val rotHalfH = safeHw * sinA + safeHh * cosA + 1f
        val maxW = if (viewW > 0f) viewW else cx + rotHalfW
        val maxH = if (viewH > 0f) viewH else cy + rotHalfH
        val layerRect = RectF(
            (cx - rotHalfW).coerceAtLeast(0f),
            (cy - rotHalfH).coerceAtLeast(0f),
            (cx + rotHalfW).coerceAtMost(maxW),
            (cy + rotHalfH).coerceAtMost(maxH)
        )
        if (layerRect.width() <= 1f || layerRect.height() <= 1f) return

        val pillPath = Path().apply {
            addRoundRect(RectF(-safeHw, -safeHh, safeHw, safeHh), capRx, capRy, Path.Direction.CW)
        }
        if (effectiveAngle != 0f || cx != 0f || cy != 0f) {
            gradMatrix.reset()
            if (effectiveAngle != 0f) gradMatrix.postRotate(effectiveAngle)
            gradMatrix.postTranslate(cx, cy)
            pillPath.transform(gradMatrix)
        }

        val saveCount = canvas.saveLayer(layerRect, null)
        try {
            canvas.save()
            canvas.clipPath(pillPath)

            if (blurredBmp != null && !blurredBmp.isRecycled && viewW > 0f && viewH > 0f) {
                srcRect.set(
                    ((layerRect.left / viewW) * blurredBmp.width).roundToInt().coerceIn(0, blurredBmp.width - 1),
                    ((layerRect.top / viewH) * blurredBmp.height).roundToInt().coerceIn(0, blurredBmp.height - 1),
                    ((layerRect.right / viewW) * blurredBmp.width).roundToInt().coerceIn(1, blurredBmp.width),
                    ((layerRect.bottom / viewH) * blurredBmp.height).roundToInt().coerceIn(1, blurredBmp.height)
                )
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

            val colors = intArrayOf(
                Color.WHITE,
                Color.WHITE,
                Color.argb(232, 255, 255, 255),
                Color.argb(120, 255, 255, 255),
                Color.TRANSPARENT
            )
            val stops = floatArrayOf(0f, 0.68f, 0.84f, 0.94f, 1f)

            canvas.save()
            canvas.translate(cx, cy)
            if (effectiveAngle != 0f) {
                canvas.rotate(effectiveAngle)
            }

            if (safeHw > safeHh * 1.18f) {
                val spanX = (safeHw - capRx).coerceAtLeast(0f)
                val capGrad = RadialGradient(0f, 0f, 1f, colors, stops, Shader.TileMode.CLAMP)

                gradMatrix.reset()
                gradMatrix.setScale(capRx, capRy)
                gradMatrix.postTranslate(-spanX, 0f)
                capGrad.setLocalMatrix(gradMatrix)
                maskDstInPaint.shader = capGrad
                canvas.save()
                canvas.clipRect(-safeHw, -capRy, -spanX, capRy)
                canvas.drawOval(-spanX - capRx, -capRy, -spanX + capRx, capRy, maskDstInPaint)
                canvas.restore()

                gradMatrix.reset()
                gradMatrix.setScale(capRx, capRy)
                gradMatrix.postTranslate(spanX, 0f)
                capGrad.setLocalMatrix(gradMatrix)
                maskDstInPaint.shader = capGrad
                canvas.save()
                canvas.clipRect(spanX, -capRy, safeHw, capRy)
                canvas.drawOval(spanX - capRx, -capRy, spanX + capRx, capRy, maskDstInPaint)
                canvas.restore()

                if (spanX > 0.5f) {
                    maskDstInPaint.shader = LinearGradient(
                        0f, -capRy, 0f, capRy,
                        intArrayOf(
                            Color.TRANSPARENT,
                            Color.argb(120, 255, 255, 255),
                            Color.argb(232, 255, 255, 255),
                            Color.WHITE,
                            Color.WHITE,
                            Color.argb(232, 255, 255, 255),
                            Color.argb(120, 255, 255, 255),
                            Color.TRANSPARENT
                        ),
                        floatArrayOf(0f, 0.03f, 0.08f, 0.16f, 0.84f, 0.92f, 0.97f, 1f),
                        Shader.TileMode.CLAMP
                    )
                    canvas.drawRect(-spanX, -capRy, spanX, capRy, maskDstInPaint)
                }
            } else if (safeHh > safeHw * 1.18f) {
                val spanY = (safeHh - capRy).coerceAtLeast(0f)
                val capGrad = RadialGradient(0f, 0f, 1f, colors, stops, Shader.TileMode.CLAMP)

                gradMatrix.reset()
                gradMatrix.setScale(capRx, capRy)
                gradMatrix.postTranslate(0f, -spanY)
                capGrad.setLocalMatrix(gradMatrix)
                maskDstInPaint.shader = capGrad
                canvas.save()
                canvas.clipRect(-capRx, -safeHh, capRx, -spanY)
                canvas.drawOval(-capRx, -spanY - capRy, capRx, -spanY + capRy, maskDstInPaint)
                canvas.restore()

                gradMatrix.reset()
                gradMatrix.setScale(capRx, capRy)
                gradMatrix.postTranslate(0f, spanY)
                capGrad.setLocalMatrix(gradMatrix)
                maskDstInPaint.shader = capGrad
                canvas.save()
                canvas.clipRect(-capRx, spanY, capRx, safeHh)
                canvas.drawOval(-capRx, spanY - capRy, capRx, spanY + capRy, maskDstInPaint)
                canvas.restore()

                if (spanY > 0.5f) {
                    maskDstInPaint.shader = LinearGradient(
                        -capRx, 0f, capRx, 0f,
                        intArrayOf(
                            Color.TRANSPARENT,
                            Color.argb(120, 255, 255, 255),
                            Color.argb(232, 255, 255, 255),
                            Color.WHITE,
                            Color.WHITE,
                            Color.argb(232, 255, 255, 255),
                            Color.argb(120, 255, 255, 255),
                            Color.TRANSPARENT
                        ),
                        floatArrayOf(0f, 0.03f, 0.08f, 0.16f, 0.84f, 0.92f, 0.97f, 1f),
                        Shader.TileMode.CLAMP
                    )
                    canvas.drawRect(-capRx, -spanY, capRx, spanY, maskDstInPaint)
                }
            } else {
                val ovalGrad = RadialGradient(0f, 0f, 1f, colors, stops, Shader.TileMode.CLAMP)
                gradMatrix.reset()
                gradMatrix.setScale(safeHw, safeHh)
                ovalGrad.setLocalMatrix(gradMatrix)
                maskDstInPaint.shader = ovalGrad
                canvas.drawOval(-safeHw, -safeHh, safeHw, safeHh, maskDstInPaint)
            }

            canvas.restore()
            canvas.restore()
            maskDstInPaint.shader = null
        } finally {
            canvas.restoreToCount(saveCount)
        }
    }
}

private class ShieldOverlayView(context: Context) : View(context) {

    private var targetRects: List<RectF> = emptyList()
    private var displayRects: MutableList<RectF> = mutableListOf()
    private var targetAngles: List<Float> = emptyList()
    private var isBandMode: Boolean = false
    private var currentStyle: BlurStyle = BlurStyle.GAUSSIAN
    private var currentIntensity: Float = 0.78f
    private var styledBitmap: Bitmap? = null

    private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val maskDstInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
    }
    private val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val srcRect = Rect()
    private val gradMatrix = Matrix()

    private val animTick = Runnable { stepLerpAndInvalidate() }

    fun updateTargets(
        normalizedRects: List<RectF>,
        anglesDeg: List<Float>,
        isHorizontalBand: Boolean,
        blurStyle: BlurStyle,
        blurIntensity: Float,
        styledBitmap: Bitmap?
    ) {
        val oldBitmap = this.styledBitmap
        this.styledBitmap = styledBitmap
        if (oldBitmap != null && oldBitmap !== styledBitmap && !oldBitmap.isRecycled) {
            oldBitmap.recycle()
        }

        targetRects = normalizedRects.map { RectF(it) }
        targetAngles = anglesDeg
        isBandMode = isHorizontalBand
        currentStyle = blurStyle
        currentIntensity = blurIntensity

        if (targetRects.isEmpty()) {
            displayRects.clear()
            removeCallbacks(animTick)
            invalidate()
            return
        }

        if (displayRects.size != targetRects.size) {
            displayRects = targetRects.map { RectF(it) }.toMutableList()
        } else {
            stepLerpTowardTargets()
        }

        invalidate()
        removeCallbacks(animTick)
        postOnAnimation(animTick)
    }

    fun clearOverlay() {
        targetRects = emptyList()
        displayRects.clear()
        val old = styledBitmap
        styledBitmap = null
        if (old != null && !old.isRecycled) old.recycle()
        removeCallbacks(animTick)
        invalidate()
    }

    private fun stepLerpAndInvalidate() {
        if (targetRects.isEmpty() || displayRects.size != targetRects.size) return
        val moved = stepLerpTowardTargets()
        invalidate()
        if (moved) {
            postOnAnimation(animTick)
        }
    }

    private fun stepLerpTowardTargets(): Boolean {
        var anySignificantDelta = false
        for (i in targetRects.indices) {
            val cur = displayRects[i]
            val dst = targetRects[i]
            val delta = max(
                max(abs(dst.left - cur.left), abs(dst.right - cur.right)),
                max(abs(dst.top - cur.top), abs(dst.bottom - cur.bottom))
            )
            if (delta > 0.002f) {
                anySignificantDelta = true
            }
            val factor = if (delta >= 0.08f) 0.72f else 0.52f
            cur.set(
                cur.left + (dst.left - cur.left) * factor,
                cur.top + (dst.top - cur.top) * factor,
                cur.right + (dst.right - cur.right) * factor,
                cur.bottom + (dst.bottom - cur.bottom) * factor
            )
        }
        return anySignificantDelta
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (displayRects.isEmpty()) return
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 1f || vh <= 1f) return

        val baseColor = Color.rgb(15, 58, 52)
        val centerAlpha = ((205f + currentIntensity.coerceIn(0.25f, 1f) * 50f).roundToInt()).coerceIn(205, 255)
        val bmp = if (currentStyle == BlurStyle.FROSTED_SOLID) null else styledBitmap

        for (i in displayRects.indices) {
            val n = displayRects[i]
            val screenRect = RectF(
                (n.left * vw).coerceIn(0f, vw),
                (n.top * vh).coerceIn(0f, vh),
                (n.right * vw).coerceIn(0f, vw),
                (n.bottom * vh).coerceIn(0f, vh)
            )
            val angle = targetAngles.getOrElse(i) { 0f }
            ShieldOverlayRenderer.drawBlurredRegion(
                canvas = canvas,
                rect = screenRect,
                viewW = vw,
                viewH = vh,
                blurredBmp = bmp,
                baseColor = baseColor,
                centerAlpha = centerAlpha,
                bitmapPaint = bitmapPaint,
                maskDstInPaint = maskDstInPaint,
                fallbackPaint = fallbackPaint,
                srcRect = srcRect,
                gradMatrix = gradMatrix,
                isHorizontalBand = isBandMode,
                angleDeg = angle
            )
        }
    }
}
