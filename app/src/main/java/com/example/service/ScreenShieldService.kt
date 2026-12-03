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
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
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
import com.example.ai.PersonDetectorEngine
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.ScreenShieldStatus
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
import kotlin.math.max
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

    private var screenWidth = 1080
    private var screenHeight = 1920
    private var screenDensity = DisplayMetrics.DENSITY_DEFAULT
    private var captureWidth = 360
    private var captureHeight = 640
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
                    overlayView?.updateRegions(emptyList(), currentSettings.blurStyle)
                    overlayView?.visibility = if (isPaused) View.GONE else View.VISIBLE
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

        val scale = 360f / max(1, minOf(screenWidth, screenHeight))
        captureWidth = max(180, (screenWidth * scale).roundToInt())
        captureHeight = max(320, (screenHeight * scale).roundToInt())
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
        captureHandler = Handler(thread.looper)

        val reader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 2)
        imageReader = reader

        virtualDisplay = projection.createVirtualDisplay(
            "GhaddScreenShield",
            captureWidth,
            captureHeight,
            screenDensity,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            captureHandler
        )

        _status.value = ScreenShieldStatus.Active(isPaused = false, detectedRegions = 0, lastScanMs = 0L)
        startScanLoop()
    }

    private fun startScanLoop() {
        scanJob?.cancel()
        scanJob = serviceScope.launch {
            while (isActive) {
                val interval = currentSettings.powerProfile.shieldIntervalMs
                if (!isPaused) {
                    runSingleScreenScan()
                }
                delay(interval)
            }
        }
    }

    private val motionTracker = com.example.ai.PersonMotionTracker(maxMissedFrames = 1)
    private val sceneAnalyzer = com.example.ai.FrameSceneAnalyzer(
        staticThreshold = 3.5f,
        sceneCutThreshold = 25.0f
    )
    private var lastFullScanTimestampMs = 0L

    private suspend fun runSingleScreenScan() {
        val reader = imageReader ?: return
        // Briefly hide overlay for 18ms so MediaProjection sees clean underlying screen content
        mainHandler.post { overlayView?.visibility = View.INVISIBLE }
        delay(20L)

        val image: Image? = runCatching { reader.acquireLatestImage() }.getOrNull()
        mainHandler.post { if (!isPaused) overlayView?.visibility = View.VISIBLE }

        if (image == null) return

        val nowMs = SystemClock.elapsedRealtime()
        val bitmap = try {
            imageToBitmap(image)
        } finally {
            image.close()
        } ?: return

        try {
            val sceneChange = sceneAnalyzer.analyze(bitmap)
            if (sceneChange == com.example.ai.SceneChangeType.SCENE_CUT) {
                // User swiped to a new TikTok / Reel / Short: clear stale blur immediately
                motionTracker.reset()
                mainHandler.post {
                    overlayView?.updateRegions(emptyList(), currentSettings.blurStyle)
                }
            } else if (
                sceneChange == com.example.ai.SceneChangeType.STATIC &&
                (nowMs - lastFullScanTimestampMs) < 1200L
            ) {
                // Frame hasn't changed meaningfully; skip redundant ML Kit inference to save battery
                return
            }

            val result = detector.detect(
                bitmap = bitmap,
                target = currentSettings.blurTarget,
                powerProfile = currentSettings.powerProfile,
                streamMode = true,
                personFilter = currentSettings.personFilter
            )
            lastFullScanTimestampMs = SystemClock.elapsedRealtime()

            val normalizedDetections = mutableListOf<RectF>()
            val isEyesOnly = currentSettings.blurTarget == BlurTarget.EYES_ONLY
            if (isEyesOnly) {
                for (region in result.faceRegions) {
                    val left = region.leftEyeCenter
                    val right = region.rightEyeCenter
                    if (left != null && right != null) {
                        val dist = kotlin.math.hypot((right.x - left.x).toDouble(), (right.y - left.y).toDouble()).toFloat()
                            .coerceAtLeast(region.bounds.width() * 0.28f)
                        val rx = max(dist * 0.42f, region.eyeWidth * 1.15f)
                        val ry = max(dist * 0.26f, region.eyeHeight * 1.35f)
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
                        val rx = b.width() * 0.23f
                        val ry = b.height() * 0.16f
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
            } else {
                for (face in result.faceBounds) {
                    val padW = face.width() * 0.22f
                    val padH = face.height() * 0.26f
                    normalizedDetections.add(
                        RectF(
                            ((face.left - padW) / bitmap.width).coerceIn(0f, 1f),
                            ((face.top - padH) / bitmap.height).coerceIn(0f, 1f),
                            ((face.right + padW) / bitmap.width).coerceIn(0f, 1f),
                            ((face.bottom + padH) / bitmap.height).coerceIn(0f, 1f)
                        )
                    )
                }

                if (currentSettings.blurTarget != BlurTarget.FULL_FACE && result.maskBitmap != null) {
                    normalizedDetections.addAll(
                        com.example.ai.PersonMotionTracker.extractNormalizedPersonBlobs(result.maskBitmap)
                    )
                }
            }
            result.maskBitmap?.recycle()

            val tracked = motionTracker.update(normalizedDetections)
            val regions = tracked.map { track ->
                val pred = track.predictedBounds(leadScale = 0.65f, padRatio = 0.04f)
                RectF(
                    pred.left * screenWidth,
                    pred.top * screenHeight,
                    pred.right * screenWidth,
                    pred.bottom * screenHeight
                )
            }

            val elapsed = SystemClock.elapsedRealtime() - nowMs
            mainHandler.post {
                if (!isPaused) {
                    overlayView?.updateRegions(regions, currentSettings.blurStyle)
                }
            }
            _status.value = ScreenShieldStatus.Active(
                isPaused = isPaused,
                detectedRegions = regions.size,
                lastScanMs = elapsed
            )
        } finally {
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

    private fun extractMaskBoundingBox(mask: Bitmap): RectF? {
        val w = mask.width
        val h = mask.height
        val pixels = IntArray(w * h)
        mask.getPixels(pixels, 0, w, 0, 0, w, h)
        var minX = w
        var minY = h
        var maxX = -1
        var maxY = -1
        for (y in 0 until h step 2) {
            val rowOffset = y * w
            for (x in 0 until w step 2) {
                val alpha = (pixels[rowOffset + x] ushr 24) and 0xFF
                if (alpha > 85) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        return if (maxX > minX && maxY > minY) {
            RectF(minX.toFloat(), minY.toFloat(), maxX.toFloat(), maxY.toFloat())
        } else {
            null
        }
    }

    private fun stopShieldInternal() {
        scanJob?.cancel()
        scanJob = null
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
        private var regions: List<RectF> = emptyList()
        private var baseColor: Int = Color.rgb(12, 46, 41)
        private var centerAlpha: Int = 242

        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            maskFilter = BlurMaskFilter(26f, BlurMaskFilter.Blur.NORMAL)
        }

        init {
            setLayerType(LAYER_TYPE_SOFTWARE, null)
        }

        fun updateRegions(newRegions: List<RectF>, style: BlurStyle) {
            regions = newRegions
            when (style) {
                BlurStyle.GAUSSIAN -> {
                    baseColor = Color.rgb(20, 44, 41)
                    centerAlpha = 232
                }
                BlurStyle.PIXELATE -> {
                    baseColor = Color.rgb(16, 34, 32)
                    centerAlpha = 240
                }
                BlurStyle.FROSTED_SOLID -> {
                    baseColor = Color.rgb(10, 40, 36)
                    centerAlpha = 248
                }
            }
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val r = Color.red(baseColor)
            val g = Color.green(baseColor)
            val b = Color.blue(baseColor)
            for (rect in regions) {
                val rx = (rect.width() * 0.5f).coerceAtLeast(2f)
                val ry = (rect.height() * 0.5f).coerceAtLeast(2f)
                val cx = rect.centerX()
                val cy = rect.centerY()
                val grad = android.graphics.RadialGradient(
                    0f,
                    0f,
                    1f,
                    intArrayOf(
                        Color.argb(centerAlpha, r, g, b),
                        Color.argb((centerAlpha * 0.85f).toInt(), r, g, b),
                        Color.argb((centerAlpha * 0.35f).toInt(), r, g, b),
                        Color.TRANSPARENT
                    ),
                    floatArrayOf(0f, 0.52f, 0.80f, 1f),
                    android.graphics.Shader.TileMode.CLAMP
                )
                val matrix = android.graphics.Matrix().apply {
                    postScale(rx, ry)
                    postTranslate(cx, cy)
                }
                grad.setLocalMatrix(matrix)
                fillPaint.shader = grad
                canvas.drawOval(rect, fillPaint)
            }
        }
    }
}
