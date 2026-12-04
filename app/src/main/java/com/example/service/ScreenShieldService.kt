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
import android.view.Choreographer
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import androidx.core.content.IntentCompat
import com.example.MainActivity
import com.example.R
import com.example.ai.BlurRenderer
import com.example.ai.FrameSceneAnalyzer
import com.example.ai.PersonDetectorEngine
import com.example.ai.PersonMotionTracker
import com.example.ai.SceneChangeType
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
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
                    motionTracker.reset()
                    sceneAnalyzer.reset()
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

        val scale = 480f / max(1, minOf(screenWidth, screenHeight))
        captureWidth = max(240, (screenWidth * scale).roundToInt())
        captureHeight = max(420, (screenHeight * scale).roundToInt())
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
        reader.setOnImageAvailableListener({ _ ->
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
                    settingsSnapshot.powerProfile.shieldIntervalMs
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

    private val motionTracker = PersonMotionTracker(maxMissedFrames = 7, holdGracePeriodMs = 900L)
    private val sceneAnalyzer = FrameSceneAnalyzer(
        staticThreshold = 1.6f,
        sceneCutThreshold = 42.0f
    )
    private var lastFullScanTimestampMs = 0L

    private suspend fun runSingleScreenScan() {
        val reader = imageReader ?: return
        val activeOverlay = overlayView
        val hadActiveOverlay = activeOverlay?.hasActiveContent() == true

        val image: Image? = if (hadActiveOverlay) {
            try {
                val hideCommitted = CompletableDeferred<Unit>()
                mainHandler.postAtFrontOfQueue {
                    val view = overlayView
                    if (view != null) {
                        view.setProbeHidden(true)
                        Choreographer.getInstance().postFrameCallback {
                            // Runs right after TraversalRunnable submits the INVISIBLE layer state
                            mainHandler.post { hideCommitted.complete(Unit) }
                        }
                    } else {
                        hideCommitted.complete(Unit)
                    }
                }
                withTimeoutOrNull(36L) { hideCommitted.await() }
                // Drain stale buffers that still had the overlay visible BEFORE waiting for a clean frame
                runCatching { reader.acquireLatestImage()?.close() }
                val signal = CompletableDeferred<Unit>()
                frameSignal = signal
                withTimeoutOrNull(45L) { signal.await() }
                runCatching { reader.acquireLatestImage() }.getOrNull()
            } finally {
                frameSignal = null
                mainHandler.postAtFrontOfQueue {
                    if (!isPaused) overlayView?.setProbeHidden(false)
                }
            }
        } else {
            val existing = runCatching { reader.acquireLatestImage() }.getOrNull()
            if (existing != null) {
                existing
            } else {
                val signal = CompletableDeferred<Unit>()
                frameSignal = signal
                withTimeoutOrNull(45L) { signal.await() }
                frameSignal = null
                runCatching { reader.acquireLatestImage() }.getOrNull()
            }
        }

        // Never drop held regions/overlay when SurfaceFlinger has not emitted a fresh frame yet
        if (image == null) return

        val nowMs = SystemClock.elapsedRealtime()
        val bitmap = try {
            imageToBitmap(image)
        } finally {
            image.close()
        } ?: return

        var blurredFrameForOverlay: Bitmap? = null
        var bodyOverlayBitmap: Bitmap? = null
        try {
            val activeSettings = currentSettings
            val sceneChange = sceneAnalyzer.analyze(bitmap)
            if (
                sceneChange == SceneChangeType.STATIC &&
                hadActiveOverlay &&
                (nowMs - lastFullScanTimestampMs) < 45L
            ) {
                return
            }

            val result = detector.detect(
                bitmap = bitmap,
                target = activeSettings.blurTarget,
                powerProfile = activeSettings.powerProfile,
                streamMode = true,
                personFilter = activeSettings.personFilter,
                silhouetteFallbackWhenNoFaces = hadActiveOverlay
            )
            lastFullScanTimestampMs = SystemClock.elapsedRealtime()

            val normalizedDetections = mutableListOf<RectF>()
            when (activeSettings.blurTarget) {
                BlurTarget.EYES_ONLY -> {
                    for (region in result.faceRegions) {
                        val left = region.leftEyeCenter
                        val right = region.rightEyeCenter
                        if (left != null && right != null) {
                            val dist = hypot((right.x - left.x).toDouble(), (right.y - left.y).toDouble()).toFloat()
                                .coerceAtLeast(region.bounds.width() * 0.28f)
                            val rx = max(dist * 0.48f, region.eyeWidth * 1.25f)
                            val ry = max(dist * 0.30f, region.eyeHeight * 1.45f)
                            normalizedDetections.add(
                                RectF(
                                    ((left.x - rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((left.y - ry) / bitmap.height).coerceIn(0f, 1f),
                                    ((left.x + rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((left.y + ry) / bitmap.height).coerceIn(0f, 1f)
                                )
                            )
                            normalizedDetections.add(
                                RectF(
                                    ((right.x - rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((right.y - ry) / bitmap.height).coerceIn(0f, 1f),
                                    ((right.x + rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((right.y + ry) / bitmap.height).coerceIn(0f, 1f)
                                )
                            )
                        } else {
                            val b = region.bounds
                            val eyeY = b.top + b.height() * 0.39f
                            val rx = b.width() * 0.25f
                            val ry = b.height() * 0.18f
                            val leftX = b.left + b.width() * 0.33f
                            val rightX = b.left + b.width() * 0.67f
                            normalizedDetections.add(
                                RectF(
                                    ((leftX - rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((eyeY - ry) / bitmap.height).coerceIn(0f, 1f),
                                    ((leftX + rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((eyeY + ry) / bitmap.height).coerceIn(0f, 1f)
                                )
                            )
                            normalizedDetections.add(
                                RectF(
                                    ((rightX - rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((eyeY - ry) / bitmap.height).coerceIn(0f, 1f),
                                    ((rightX + rx) / bitmap.width).coerceIn(0f, 1f),
                                    ((eyeY + ry) / bitmap.height).coerceIn(0f, 1f)
                                )
                            )
                        }
                    }
                }

                BlurTarget.FULL_FACE -> {
                    if (result.faceBounds.isNotEmpty()) {
                        for (face in result.faceBounds) {
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            normalizedDetections.add(
                                RectF(
                                    ((face.left - padW) / bitmap.width).coerceIn(0f, 1f),
                                    ((face.top - padTop) / bitmap.height).coerceIn(0f, 1f),
                                    ((face.right + padW) / bitmap.width).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / bitmap.height).coerceIn(0f, 1f)
                                )
                            )
                        }
                    } else if (hadActiveOverlay && result.maskBitmap != null) {
                        // Track head/upper silhouette if the person turns sideways temporarily
                        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(
                            maskBitmap = result.maskBitmap,
                            padRatio = 0.16f
                        )
                        for (blob in blobs) {
                            val headHeight = min(blob.height() * 0.42f, blob.width() * 1.15f)
                            normalizedDetections.add(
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

                BlurTarget.FULL_PERSON, BlurTarget.PERSONS_AND_FACES -> {
                    if (result.maskBitmap != null) {
                        normalizedDetections.addAll(
                            PersonMotionTracker.extractNormalizedPersonBlobs(
                                maskBitmap = result.maskBitmap,
                                padRatio = 0.20f
                            )
                        )
                    }
                    if (activeSettings.blurTarget == BlurTarget.PERSONS_AND_FACES || result.maskBitmap == null) {
                        for (face in result.faceBounds) {
                            val padW = face.width() * 0.22f
                            val padTop = face.height() * 0.34f
                            val padBottom = face.height() * 0.20f
                            normalizedDetections.add(
                                RectF(
                                    ((face.left - padW) / bitmap.width).coerceIn(0f, 1f),
                                    ((face.top - padTop) / bitmap.height).coerceIn(0f, 1f),
                                    ((face.right + padW) / bitmap.width).coerceIn(0f, 1f),
                                    ((face.bottom + padBottom) / bitmap.height).coerceIn(0f, 1f)
                                )
                            )
                        }
                    }
                }
            }

            // Only reset stale tracks on a hard scene cut when new detections replace them cleanly
            if (sceneChange == SceneChangeType.SCENE_CUT && normalizedDetections.isNotEmpty()) {
                motionTracker.reset()
            }

            val tracked = motionTracker.update(normalizedDetections, nowElapsedMs = nowMs)
            val predictedNorm = tracked.map { track ->
                track.predictedBounds(leadScale = 0.65f, padRatio = 0.16f)
            }
            val regions = predictedNorm.map { pred ->
                RectF(
                    pred.left * screenWidth,
                    pred.top * screenHeight,
                    pred.right * screenWidth,
                    pred.bottom * screenHeight
                )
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
        private var interpolatedRegions: MutableList<RectF> = mutableListOf()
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
                val lerpFactor = 0.48f
                for (i in targets.indices) {
                    val current = interpolatedRegions[i]
                    val target = targets[i]
                    val dl = target.left - current.left
                    val dt = target.top - current.top
                    val dr = target.right - current.right
                    val db = target.bottom - current.bottom
                    val maxDelta = max(max(abs(dl), abs(dt)), max(abs(dr), abs(db)))
                    if (maxDelta > 0.75f) {
                        current.set(
                            current.left + dl * lerpFactor,
                            current.top + dt * lerpFactor,
                            current.right + dr * lerpFactor,
                            current.bottom + db * lerpFactor
                        )
                        needsAnotherFrame = true
                    } else {
                        current.set(target)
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

        fun setProbeHidden(hidden: Boolean) {
            visibility = if (hidden) INVISIBLE else VISIBLE
        }

        fun clearOverlay() {
            isInterpolating = false
            removeCallbacks(interpolationRunnable)
            targetRegions = emptyList()
            interpolatedRegions.clear()
            blurredFrameBitmap?.recycle()
            blurredFrameBitmap = null
            bodyOverlayBitmap?.recycle()
            bodyOverlayBitmap = null
            invalidate()
        }

        fun release() {
            clearOverlay()
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                setRenderEffect(null)
            }
        }

        fun updateOverlayFrame(
            newRegions: List<RectF>,
            style: BlurStyle,
            target: BlurTarget,
            intensity: Float,
            blurredFrame: Bitmap?,
            bodyMaskOverlay: Bitmap?
        ) {
            currentStyle = style
            currentTarget = target
            currentIntensity = intensity.coerceIn(0.25f, 1.0f)

            // Replace bitmaps safely on main thread
            if (blurredFrame !== blurredFrameBitmap) {
                blurredFrameBitmap?.recycle()
                blurredFrameBitmap = blurredFrame
            }
            if (bodyMaskOverlay !== bodyOverlayBitmap) {
                bodyOverlayBitmap?.recycle()
                bodyOverlayBitmap = bodyMaskOverlay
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
            updateTargetsWithInterpolation(newRegions)
            if ((newRegions.isNotEmpty() || bodyOverlayBitmap != null) && visibility != VISIBLE) {
                visibility = VISIBLE
            }
            invalidate()
        }

        private fun applyHardwareRenderEffectIfSupported() {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
            val norm = ((currentIntensity - 0.25f) / 0.75f).coerceIn(0f, 1f)
            val edgeBlurPx = when (currentTarget) {
                BlurTarget.EYES_ONLY -> 5f + norm * 6f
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

        private fun updateTargetsWithInterpolation(newRegions: List<RectF>) {
            val nextTargets = newRegions.map { RectF(it) }
            if (nextTargets.isEmpty()) {
                targetRegions = emptyList()
                interpolatedRegions.clear()
                isInterpolating = false
                removeCallbacks(interpolationRunnable)
                return
            }

            val previous = interpolatedRegions.toMutableList()
            val matchedStarts = mutableListOf<RectF>()
            val refDim = min(width, height).coerceAtLeast(720)
            val maxMatchDist = refDim * 0.34f
            val snapJumpDist = refDim * 0.22f

            for (target in nextTargets) {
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
                } else {
                    if (bestIdx >= 0) previous.removeAt(bestIdx)
                    // Brand-new entrant or large jump: render immediately at target with zero lerp delay
                    matchedStarts.add(RectF(target))
                }
            }

            targetRegions = nextTargets
            interpolatedRegions = matchedStarts
            val needsSmoothing = targetRegions.indices.any { i ->
                val c = interpolatedRegions[i]
                val t = targetRegions[i]
                abs(t.left - c.left) > 0.75f ||
                    abs(t.top - c.top) > 0.75f ||
                    abs(t.right - c.right) > 0.75f ||
                    abs(t.bottom - c.bottom) > 0.75f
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
            val canDrawBlurred = blurredBmp != null && !blurredBmp.isRecycled && blurredBmp.width > 0 && blurredBmp.height > 0

            val r = Color.red(baseColor)
            val g = Color.green(baseColor)
            val b = Color.blue(baseColor)

            for (rect in interpolatedRegions) {
                if (rect.width() <= 2f || rect.height() <= 2f) continue

                if (canDrawBlurred && blurredBmp != null) {
                    val scaleX = blurredBmp.width.toFloat() / viewW
                    val scaleY = blurredBmp.height.toFloat() / viewH
                    val srcLeft = (rect.left * scaleX).roundToInt().coerceIn(0, blurredBmp.width - 1)
                    val srcTop = (rect.top * scaleY).roundToInt().coerceIn(0, blurredBmp.height - 1)
                    val srcRight = (rect.right * scaleX).roundToInt().coerceIn(srcLeft + 1, blurredBmp.width)
                    val srcBottom = (rect.bottom * scaleY).roundToInt().coerceIn(srcTop + 1, blurredBmp.height)
                    srcRect.set(srcLeft, srcTop, srcRight, srcBottom)

                    val layerId = canvas.saveLayer(rect, null)
                    canvas.drawBitmap(blurredBmp, srcRect, rect, bitmapPaint)

                    val rx = (rect.width() * 0.5f).coerceAtLeast(2f)
                    val ry = (rect.height() * 0.5f).coerceAtLeast(2f)
                    val featherMask = RadialGradient(
                        0f,
                        0f,
                        1f,
                        intArrayOf(
                            Color.BLACK,
                            Color.BLACK,
                            Color.argb(200, 0, 0, 0),
                            Color.TRANSPARENT
                        ),
                        floatArrayOf(0f, 0.62f, 0.85f, 1f),
                        Shader.TileMode.CLAMP
                    )
                    gradMatrix.reset()
                    gradMatrix.postScale(rx, ry)
                    gradMatrix.postTranslate(rect.centerX(), rect.centerY())
                    featherMask.setLocalMatrix(gradMatrix)
                    maskDstInPaint.shader = featherMask
                    canvas.drawOval(rect, maskDstInPaint)
                    canvas.restoreToCount(layerId)
                } else {
                    val rx = (rect.width() * 0.5f).coerceAtLeast(2f)
                    val ry = (rect.height() * 0.5f).coerceAtLeast(2f)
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
                        floatArrayOf(0f, 0.58f, 0.84f, 1f),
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
        }
    }
}
