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
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.atan2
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

    private val probeImageRef = AtomicReference<Image?>(null)

    @Volatile
    private var frameSignal: CompletableDeferred<Unit>? = null

    @Volatile
    private var probeSignal: CompletableDeferred<Unit>? = null

    @Volatile
    private var probeCommitNs: Long = Long.MAX_VALUE

    @Volatile
    private var isProbeWaitingForPostHideFrame: Boolean = false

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
                    lastCleanProbeTimestampMs = 0L
                    motionTracker.reset()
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
        reader.setOnImageAvailableListener({ r ->
            if (isProbeWaitingForPostHideFrame) {
                val img = runCatching { r.acquireLatestImage() }.getOrNull() ?: return@setOnImageAvailableListener
                val commitNs = probeCommitNs
                val sinceCommitMs = if (commitNs == Long.MAX_VALUE) {
                    -1L
                } else {
                    (System.nanoTime() - commitNs) / 1_000_000L
                }
                if (commitNs == Long.MAX_VALUE || sinceCommitMs < 4L) {
                    // Discard any in-flight pre-hide blurred frame so ML Kit never sees self-occlusion
                    img.close()
                    return@setOnImageAvailableListener
                }
                // Clean post-hide frame arrived: immediately re-enable blur drawing on Main thread
                isProbeWaitingForPostHideFrame = false
                mainHandler.postAtFrontOfQueue {
                    if (!isPaused) overlayView?.setProbeHidden(false)
                }
                probeImageRef.getAndSet(img)?.close()
                probeSignal?.complete(Unit)
            } else {
                frameSignal?.complete(Unit)
            }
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

    private val motionTracker = PersonMotionTracker(maxMissedFrames = 14, holdGracePeriodMs = 1200L)
    private val sceneAnalyzer = FrameSceneAnalyzer(
        staticThreshold = 1.6f,
        sceneCutThreshold = 42.0f
    )
    private val passiveOutsideAnalyzer = FrameSceneAnalyzer(
        staticThreshold = 1.3f,
        sceneCutThreshold = 34.0f
    )
    private var lastCleanProbeTimestampMs = 0L

    private suspend fun runSingleScreenScan() {
        val reader = imageReader ?: return
        val activeOverlay = overlayView
        val hadActiveOverlay = activeOverlay?.hasActiveContent() == true
        val nowCheckMs = SystemClock.elapsedRealtime()
        val activeSettings = currentSettings

        if (hadActiveOverlay) {
            val activeProbeMinIntervalMs = when (activeSettings.powerProfile) {
                PowerProfile.BATTERY_SAVER -> 125L
                PowerProfile.BALANCED -> 82L
                PowerProfile.HIGH_PRECISION -> 60L
            }
            val staticReprobeMs = when (activeSettings.powerProfile) {
                PowerProfile.BATTERY_SAVER -> 440L
                PowerProfile.BALANCED -> 360L
                PowerProfile.HIGH_PRECISION -> 280L
            }
            val sinceLastProbeMs = (nowCheckMs - lastCleanProbeTimestampMs).coerceAtLeast(0L)

            // Grab passive frame WITHOUT hiding the overlay to see if background/video is static or cut
            val passiveImage = runCatching { reader.acquireLatestImage() }.getOrNull()
            val passiveChange = if (passiveImage != null) {
                val passiveBmp = try {
                    imageToBitmap(passiveImage)
                } finally {
                    passiveImage.close()
                }
                if (passiveBmp != null) {
                    try {
                        passiveOutsideAnalyzer.analyzeOutsideRegions(passiveBmp, activeNormalizedRegions)
                    } finally {
                        passiveBmp.recycle()
                    }
                } else {
                    SceneChangeType.MOTION
                }
            } else {
                // No new frame rendered since last cycle (e.g. paused video)
                SceneChangeType.STATIC
            }

            val shouldSkipHideProbe = when (passiveChange) {
                SceneChangeType.SCENE_CUT -> false
                SceneChangeType.STATIC -> sinceLastProbeMs < staticReprobeMs
                SceneChangeType.MOTION -> sinceLastProbeMs < activeProbeMinIntervalMs
            }
            if (shouldSkipHideProbe) {
                return
            }
        }

        val image: Image? = if (hadActiveOverlay) {
            captureCleanPostHideFrame(reader)
        } else {
            val existing = runCatching { reader.acquireLatestImage() }.getOrNull()
            if (existing != null) {
                existing
            } else {
                val signal = CompletableDeferred<Unit>()
                frameSignal = signal
                withTimeoutOrNull(36L) { signal.await() }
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
            val sceneChange = sceneAnalyzer.analyze(bitmap)
            lastCleanProbeTimestampMs = nowMs

            val result = detector.detect(
                bitmap = bitmap,
                target = activeSettings.blurTarget,
                powerProfile = activeSettings.powerProfile,
                streamMode = true,
                personFilter = activeSettings.personFilter,
                silhouetteFallbackWhenNoFaces = hadActiveOverlay
            )

            val normalizedDetections = mutableListOf<RectF>()
            val detectedAnglesDeg = mutableListOf<Float>()
            when (activeSettings.blurTarget) {
                BlurTarget.EYES_ONLY -> {
                    if (result.faceRegions.isNotEmpty()) {
                        for (region in result.faceRegions) {
                            val left = region.leftEyeCenter
                            val right = region.rightEyeCenter
                            val yawScale = 1f + (abs(region.headEulerAngleY) / 90f).coerceIn(0f, 0.28f)
                            if (left != null && right != null) {
                                val dx = right.x - left.x
                                val dy = right.y - left.y
                                val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                                    .coerceAtLeast(region.bounds.width() * 0.34f)
                                val midX = (left.x + right.x) * 0.5f
                                val midY = (left.y + right.y) * 0.5f
                                val halfW = max(dist * 1.05f, region.bounds.width() * 0.46f) * yawScale
                                val halfH = max(
                                    dist * 0.38f,
                                    max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f)
                                )
                                val angle = if (abs(dx) > 4f) {
                                    Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                                        .coerceIn(-35f, 35f)
                                } else {
                                    region.headEulerAngleZ.coerceIn(-35f, 35f)
                                }
                                normalizedDetections.add(
                                    RectF(
                                        ((midX - halfW) / bitmap.width).coerceIn(0f, 1f),
                                        ((midY - halfH) / bitmap.height).coerceIn(0f, 1f),
                                        ((midX + halfW) / bitmap.width).coerceIn(0f, 1f),
                                        ((midY + halfH) / bitmap.height).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(angle)
                            } else if (left != null || right != null) {
                                val visibleEye = left ?: right!!
                                val halfW = region.bounds.width() * 0.46f * yawScale
                                val halfH = max(region.eyeHeight * 1.45f, region.bounds.height() * 0.145f)
                                val shift = if (left != null) region.bounds.width() * 0.14f else -region.bounds.width() * 0.14f
                                val midX = (visibleEye.x + shift).coerceIn(region.bounds.left, region.bounds.right)
                                normalizedDetections.add(
                                    RectF(
                                        ((midX - halfW) / bitmap.width).coerceIn(0f, 1f),
                                        ((visibleEye.y - halfH) / bitmap.height).coerceIn(0f, 1f),
                                        ((midX + halfW) / bitmap.width).coerceIn(0f, 1f),
                                        ((visibleEye.y + halfH) / bitmap.height).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-35f, 35f))
                            } else {
                                val b = region.bounds
                                val eyeY = b.top + b.height() * 0.39f
                                val halfW = b.width() * 0.46f * yawScale
                                val halfH = b.height() * 0.145f
                                normalizedDetections.add(
                                    RectF(
                                        ((b.centerX() - halfW) / bitmap.width).coerceIn(0f, 1f),
                                        ((eyeY - halfH) / bitmap.height).coerceIn(0f, 1f),
                                        ((b.centerX() + halfW) / bitmap.width).coerceIn(0f, 1f),
                                        ((eyeY + halfH) / bitmap.height).coerceIn(0f, 1f)
                                    )
                                )
                                detectedAnglesDeg.add(region.headEulerAngleZ.coerceIn(-35f, 35f))
                            }
                        }
                    } else if (hadActiveOverlay && result.maskBitmap != null) {
                        // Track upper head eye-strip if the person turns sideways temporarily
                        val blobs = PersonMotionTracker.extractNormalizedPersonBlobs(
                            maskBitmap = result.maskBitmap,
                            padRatio = 0.08f
                        )
                        for (blob in blobs) {
                            val isCloseUpOrBust = blob.height() <= blob.width() * 1.55f
                            val headHeight = if (isCloseUpOrBust) {
                                min(blob.height() * 0.78f, blob.width() * 1.25f)
                            } else {
                                min(blob.height() * 0.40f, blob.width() * 1.20f)
                            }
                            val eyeTop = (blob.top + headHeight * 0.22f).coerceIn(0f, 1f)
                            val eyeBottom = (blob.top + headHeight * 0.50f).coerceIn(eyeTop + 0.03f, 1f)
                            normalizedDetections.add(
                                RectF(blob.left, eyeTop, blob.right, eyeBottom)
                            )
                            detectedAnglesDeg.add(0f)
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
                            val isCloseUpOrBust = blob.height() <= blob.width() * 1.55f
                            val headHeight = if (isCloseUpOrBust) {
                                min(blob.height() * 0.78f, blob.width() * 1.25f)
                            } else {
                                min(blob.height() * 0.40f, blob.width() * 1.20f)
                            }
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
            val predPadRatio = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.08f else 0.16f
            val predLeadScale = if (activeSettings.blurTarget == BlurTarget.EYES_ONLY) 0.75f else 0.72f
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

    private suspend fun captureCleanPostHideFrame(reader: ImageReader): Image? {
        // Drain stale queued buffers BEFORE hiding so we never delete our own post-hide frame
        runCatching { reader.acquireLatestImage()?.close() }
        probeImageRef.getAndSet(null)?.close()

        val committed = CompletableDeferred<Unit>()
        val signal = CompletableDeferred<Unit>()
        probeCommitNs = Long.MAX_VALUE
        probeSignal = signal
        isProbeWaitingForPostHideFrame = true

        var capturedImage: Image? = null
        try {
            mainHandler.postAtFrontOfQueue {
                val view = overlayView
                if (view != null) {
                    view.setProbeHidden(true)
                    Choreographer.getInstance().postFrameCallback {
                        mainHandler.post {
                            probeCommitNs = System.nanoTime()
                            committed.complete(Unit)
                        }
                    }
                } else {
                    probeCommitNs = System.nanoTime()
                    committed.complete(Unit)
                }
            }

            withTimeoutOrNull(26L) { committed.await() }
            if (probeCommitNs == Long.MAX_VALUE) {
                probeCommitNs = System.nanoTime()
            }

            withTimeoutOrNull(34L) { signal.await() }
            isProbeWaitingForPostHideFrame = false
            capturedImage = probeImageRef.getAndSet(null)
                ?: runCatching { reader.acquireLatestImage() }.getOrNull()
            return capturedImage
        } finally {
            isProbeWaitingForPostHideFrame = false
            probeSignal = null
            if (capturedImage == null) {
                probeImageRef.getAndSet(null)?.close()
            }
            mainHandler.postAtFrontOfQueue {
                if (!isPaused) overlayView?.setProbeHidden(false)
            }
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
        isProbeWaitingForPostHideFrame = false
        probeSignal?.cancel()
        probeSignal = null
        probeImageRef.getAndSet(null)?.close()
        frameSignal?.cancel()
        frameSignal = null
        hasActiveDetections = false
        activeNormalizedRegions = emptyList()
        motionTracker.reset()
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
        private var targetAngles: List<Float> = emptyList()
        private var interpolatedRegions: MutableList<RectF> = mutableListOf()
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
        private var isProbeHidden: Boolean = false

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
                val lerpFactor = 0.58f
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

        fun setProbeHidden(hidden: Boolean) {
            if (isProbeHidden == hidden) return
            isProbeHidden = hidden
            invalidate()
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
            isProbeHidden = false
            removeCallbacks(interpolationRunnable)
            targetRegions = emptyList()
            targetAngles = emptyList()
            interpolatedRegions.clear()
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
            isProbeHidden = false
            removeCallbacks(interpolationRunnable)
            targetRegions = emptyList()
            targetAngles = emptyList()
            interpolatedRegions.clear()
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
            updateTargetsWithInterpolation(newRegions, newAnglesDeg)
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
            newAnglesDeg: List<Float>
        ) {
            val nextTargets = newRegions.map { RectF(it) }
            val nextAngles = nextTargets.indices.map { idx -> newAnglesDeg.getOrElse(idx) { 0f } }
            if (nextTargets.isEmpty()) {
                targetRegions = emptyList()
                targetAngles = emptyList()
                interpolatedRegions.clear()
                interpolatedAngles.clear()
                isInterpolating = false
                removeCallbacks(interpolationRunnable)
                return
            }

            val previous = interpolatedRegions.toMutableList()
            val prevAngles = interpolatedAngles.toMutableList()
            val matchedStarts = mutableListOf<RectF>()
            val matchedStartAngles = mutableListOf<Float>()
            val refDim = min(width, height).coerceAtLeast(720)
            val maxMatchDist = refDim * 0.40f
            val snapJumpDist = refDim * 0.22f

            for (targetIdx in nextTargets.indices) {
                val target = nextTargets[targetIdx]
                val targetAngle = nextAngles[targetIdx]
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
                    matchedStartAngles.add(prevAngles.removeAt(bestIdx))
                } else {
                    if (bestIdx >= 0) {
                        previous.removeAt(bestIdx)
                        prevAngles.removeAt(bestIdx)
                    }
                    // Brand-new entrant or large jump: render immediately at target with zero lerp delay
                    matchedStarts.add(RectF(target))
                    matchedStartAngles.add(targetAngle)
                }
            }

            targetRegions = nextTargets
            targetAngles = nextAngles
            interpolatedRegions = matchedStarts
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
            if (isProbeHidden) return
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
