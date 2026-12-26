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
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.util.DisplayMetrics
import android.view.Choreographer
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import com.aistudio.ghaddalbasar.khfpzm.ai.FocusedBlurMask
import com.aistudio.ghaddalbasar.khfpzm.ai.SingleLayerBlurCoordinator
import com.aistudio.ghaddalbasar.khfpzm.ai.SingleLayerFrame
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuard
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardAction
import com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardSnapshot
import com.aistudio.ghaddalbasar.khfpzm.guard.FaceGuardObservation
import com.example.MainActivity
import com.example.R
import com.example.ai.PersonDetectorEngine
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.ScreenShieldStatus
import com.example.shared.AdaptiveResolutionController
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Single-command live Screen Shield overlay service:
 * - Captures screen frames via MediaProjection off the render thread.
 * - Detects and filters targets via [PersonDetectorEngine] + [FocusedGenderBlurEngine]
 *   with isolated Female/Male auditors and OVERRIDE_LINGERIE_BODY priority.
 * - Renders soft feathered Gaussian masks on ONE layer (`LAYER_A`) synchronized via
 *   a ~100 Hz VSYNC-aligned loop with dead-zone freeze, reversal snap, and zero ghost masks.
 */
class ScreenShieldService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var settingsRepository: SettingsRepository
    private var detector: PersonDetectorEngine? = null
    private var settings: AppSettings = AppSettings()
    private var settingsJob: Job? = null

    private var windowManager: WindowManager? = null
    private var overlayView: SingleLayerBlurOverlayView? = null
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private val isProcessingFrame = AtomicBoolean(false)
    private var isPaused = false

    private val coordinators = ConcurrentHashMap<String, SingleLayerBlurCoordinator>()
    private val activeOverrideById = ConcurrentHashMap<String, Boolean>()
    private val aiFaceGuard = AiFaceGuard()
    private val adaptiveResolution = AdaptiveResolutionController(baseWidth = 960, minWidth = 360)
    @Volatile
    private var lastInferenceMs: Long = 0L

    override fun onCreate() {
        super.onCreate()
        settingsRepository = SettingsRepository(applicationContext)
        detector = PersonDetectorEngine(applicationContext)
        windowManager = getSystemService(WindowManager::class.java)
        createNotificationChannel()

        settingsJob = scope.launch {
            settingsRepository.settingsFlow.collect { updated ->
                settings = updated
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopShield()
                return START_NOT_STICKY
            }
            ACTION_TOGGLE_PAUSE -> {
                isPaused = !isPaused
                _statusFlow.value = if (isPaused) ScreenShieldStatus.PAUSED else ScreenShieldStatus.RUNNING
                if (isPaused) {
                    coordinators.clear()
                    mainHandler.post { overlayView?.clearMasks() }
                }
                updateNotification()
                return START_STICKY
            }
            else -> {
                startForegroundCompat()
                val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
                val dataIntent: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent?.getParcelableExtra(EXTRA_RESULT_DATA)
                }
                if (resultCode == Activity.RESULT_OK && dataIntent != null) {
                    attachOverlayIfNeeded()
                    startProjection(resultCode, dataIntent)
                    isPaused = false
                    _statusFlow.value = ScreenShieldStatus.RUNNING
                } else {
                    _statusFlow.value = ScreenShieldStatus.ERROR
                    stopShield()
                }
            }
        }
        return START_STICKY
    }

    private fun startForegroundCompat() {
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

    private fun attachOverlayIfNeeded() {
        if (overlayView != null) return
        val wm = windowManager ?: return
        val view = SingleLayerBlurOverlayView(this)
        val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
        }
        runCatching {
            wm.addView(view, params)
            overlayView = view
        }
    }

    private fun startProjection(resultCode: Int, data: Intent) {
        stopProjection()
        val mgr = getSystemService(MediaProjectionManager::class.java) ?: return
        val projection = mgr.getMediaProjection(resultCode, data) ?: return
        mediaProjection = projection
        projection.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                mainHandler.post { stopShield() }
            }
        }, mainHandler)

        val dm = getSystemService(DisplayManager::class.java)
        val display = dm?.getDisplay(android.view.Display.DEFAULT_DISPLAY)
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        display?.getRealMetrics(metrics)
        val w = metrics.widthPixels.coerceAtLeast(360)
        val h = metrics.heightPixels.coerceAtLeast(640)
        val density = metrics.densityDpi.coerceAtLeast(160)

        // Downscale capture slightly for crisp real-time ML throughput while keeping overlay full-screen.
        val scale = if (max(w, h) > 960) 960f / max(w, h).toFloat() else 1f
        val capW = max(180, (w * scale).roundToInt())
        val capH = max(320, (h * scale).roundToInt())

        val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
        imageReader = reader
        reader.setOnImageAvailableListener({ ir ->
            val image = runCatching { ir.acquireLatestImage() }.getOrNull() ?: return@setOnImageAvailableListener
            if (isPaused || !isProcessingFrame.compareAndSet(false, true)) {
                image.close()
                return@setOnImageAvailableListener
            }
            val bitmap = try {
                val plane = image.planes[0]
                val rowStride = plane.rowStride
                val pixelStride = plane.pixelStride
                val rowPadding = rowStride - pixelStride * image.width
                val raw = Bitmap.createBitmap(
                    image.width + rowPadding / pixelStride,
                    image.height,
                    Bitmap.Config.ARGB_8888
                )
                raw.copyPixelsFromBuffer(plane.buffer)
                if (rowPadding > 0) {
                    val cropped = Bitmap.createBitmap(raw, 0, 0, image.width, image.height)
                    if (cropped !== raw) raw.recycle()
                    cropped
                } else {
                    raw
                }
            } catch (_: Throwable) {
                null
            } finally {
                image.close()
            }

            if (bitmap == null) {
                isProcessingFrame.set(false)
                return@setOnImageAvailableListener
            }

            val currentSettings = settings
            scope.launch {
                try {
                    val engine = detector ?: return@launch
                    val startMs = SystemClock.elapsedRealtime()
                    val result = runCatching {
                        engine.detectMasks(
                            bitmap = bitmap,
                            personFilter = currentSettings.personFilter,
                            blurTarget = currentSettings.blurTarget,
                            isStaticFrame = false,
                            nowMs = startMs
                        )
                    }.getOrNull() ?: return@launch
                    val elapsedMs = (SystemClock.elapsedRealtime() - startMs).coerceAtLeast(0L)
                    lastInferenceMs = elapsedMs
                    adaptiveResolution.recommendWidth(elapsedMs)
                    applyDetectedMasks(result.masks, currentSettings)
                } finally {
                    if (!bitmap.isRecycled) bitmap.recycle()
                    isProcessingFrame.set(false)
                }
            }
        }, mainHandler)

        virtualDisplay = projection.createVirtualDisplay(
            "GhaddScreenShield",
            capW,
            capH,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            mainHandler
        )
    }

    private fun applyDetectedMasks(masks: List<FocusedBlurMask>, currentSettings: AppSettings) {
        val nowMs = SystemClock.elapsedRealtime()
        val freshById = LinkedHashMap<String, FocusedBlurMask>(masks.size)
        for (mask in masks) {
            val tid = mask.trackingId
            if (!SingleLayerBlurCoordinator.isRealTrackId(tid.toString())) continue
            if (!SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(mask.targetNormBounds)) continue
            freshById[tid.toString()] = mask
        }

        val activeFrames = ArrayList<SingleLayerFrame>(freshById.size + coordinators.size)
        val guardObservations = ArrayList<FaceGuardObservation>(freshById.size)
        for ((tid, mask) in freshById) {
            guardObservations.add(
                FaceGuardObservation(
                    trackId = mask.trackingId,
                    normBounds = mask.targetNormBounds,
                    gender = mask.gender,
                    confidence = mask.appearanceConfidence,
                    isRevealingOverride = mask.isOverrideLingerieBody,
                    beardMustacheScore = mask.beardMustacheScore
                )
            )
            val coord = coordinators.getOrPut(tid) { SingleLayerBlurCoordinator() }
            activeOverrideById[tid] = mask.isOverrideLingerieBody
            val frame = coord.step(
                trackId = tid,
                detectedBounds = mask.targetNormBounds,
                nowMs = nowMs,
                isStaticFrame = mask.isStaticFrozen,
                isOverrideLingerieBody = mask.isOverrideLingerieBody
            )
            if (frame != null) activeFrames.add(frame)
        }

        val it = coordinators.entries.iterator()
        while (it.hasNext()) {
            val (tid, coord) = it.next()
            if (tid in freshById) continue
            val frame = coord.step(
                trackId = tid,
                detectedBounds = null,
                nowMs = nowMs,
                isOverrideLingerieBody = activeOverrideById[tid] == true
            )
            if (frame != null) {
                activeFrames.add(frame)
            } else {
                it.remove()
                activeOverrideById.remove(tid)
            }
        }

        // Independent second auditing AI (single-layer mode; zero A/B switching).
        val activeIds = activeFrames.mapNotNull { it.trackId.toIntOrNull() }
        val activeBounds = activeFrames.mapNotNull { frame ->
            frame.trackId.toIntOrNull()?.let { it to frame.unifiedBounds }
        }.toMap()
        val guardCommands = aiFaceGuard.evaluate(
            AiFaceGuardSnapshot(
                timestampMs = nowMs,
                personFilter = currentSettings.personFilter,
                observations = guardObservations,
                activeTrackIds = activeIds,
                activeBounds = activeBounds,
                isStaticFrame = false
            )
        )
        val repairedFrames = applyGuardCommands(activeFrames, guardCommands)

        mainHandler.post {
            overlayView?.updateMasks(
                frames = repairedFrames,
                style = currentSettings.blurStyle,
                intensity = currentSettings.blurIntensity
            )
        }
    }

    private fun applyGuardCommands(
        frames: List<SingleLayerFrame>,
        commands: List<com.aistudio.ghaddalbasar.khfpzm.guard.AiFaceGuardCommand>
    ): List<SingleLayerFrame> {
        if (commands.isEmpty()) return frames
        val byId = LinkedHashMap<String, SingleLayerFrame>(frames.size)
        for (f in frames) byId[f.trackId] = f
        for (cmd in commands) {
            val key = cmd.trackId.toString()
            when (cmd.action) {
                AiFaceGuardAction.REMOVE_NON_SELECTED_MASK -> {
                    byId.remove(key)
                    coordinators.remove(key)
                    activeOverrideById.remove(key)
                }
                AiFaceGuardAction.REBLUR_SELECTED_FACE,
                AiFaceGuardAction.UPDATE_MASK_POSITION,
                AiFaceGuardAction.RESIZE_MASK_TO_FACE,
                AiFaceGuardAction.REASSIGN_TRACK_MASK -> {
                    val target = cmd.targetBounds ?: continue
                    if (cmd.trackId >= 0 && SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(target)) {
                        val existing = byId[key]
                        byId[key] = (existing ?: SingleLayerFrame(trackId = key, unifiedBounds = RectF(target)))
                            .copy(
                                unifiedBounds = RectF(target),
                                isOverrideLingerieBody = existing?.isOverrideLingerieBody == true ||
                                    activeOverrideById[key] == true
                            )
                    }
                }
                AiFaceGuardAction.FREEZE_STATIC_MASK -> {
                    val existing = byId[key] ?: continue
                    byId[key] = existing.copy(velocityX = 0f, velocityY = 0f, isStaticFrozen = true)
                }
                AiFaceGuardAction.HOLD_ACTIVE_LAYER,
                AiFaceGuardAction.TRIGGER_REACQUISITION -> Unit
            }
        }
        return byId.values.toList()
    }

    private fun stopProjection() {
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching { mediaProjection?.stop() }
        mediaProjection = null
    }

    private fun stopShield() {
        stopProjection()
        coordinators.clear()
        activeOverrideById.clear()
        aiFaceGuard.reset()
        adaptiveResolution.reset()
        detector?.resetTrackingState()
        overlayView?.let { v ->
            v.clearMasks()
            runCatching { windowManager?.removeView(v) }
        }
        overlayView = null
        _statusFlow.value = ScreenShieldStatus.STOPPED
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        settingsJob?.cancel()
        scope.cancel()
        stopProjection()
        overlayView?.let { v -> runCatching { windowManager?.removeView(v) } }
        overlayView = null
        runCatching { detector?.close() }
        detector = null
        _statusFlow.value = ScreenShieldStatus.STOPPED
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.shield_notif_channel_name),
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = getString(R.string.shield_notif_channel_desc)
            }
            getSystemService(NotificationManager::class.java)?.createNotificationChannel(channel)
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
            Intent(this, ScreenShieldService::class.java).setAction(ACTION_TOGGLE_PAUSE),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, ScreenShieldService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(getString(R.string.shield_notif_title))
            .setContentText(getString(R.string.shield_notif_text))
            .setContentIntent(openAppIntent)
            .setOngoing(true)
            .addAction(0, getString(if (isPaused) R.string.shield_notif_resume else R.string.shield_notif_pause), pauseIntent)
            .addAction(0, getString(R.string.shield_notif_stop), stopIntent)
            .build()
    }

    private fun updateNotification() {
        getSystemService(NotificationManager::class.java)?.notify(NOTIFICATION_ID, buildNotification())
    }

    companion object {
        const val ACTION_START = "com.example.service.ACTION_START_SHIELD"
        const val ACTION_STOP = "com.example.service.ACTION_STOP_SHIELD"
        const val ACTION_TOGGLE_PAUSE = "com.example.service.ACTION_TOGGLE_PAUSE"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"
        private const val CHANNEL_ID = "ghadd_shield_channel"
        private const val NOTIFICATION_ID = 4401

        private val _statusFlow = MutableStateFlow(ScreenShieldStatus.STOPPED)
        val statusFlow: StateFlow<ScreenShieldStatus> = _statusFlow.asStateFlow()
    }
}

/**
 * Single-layer (`LAYER_A` only) overlay View synchronized via Choreographer (~100 Hz max cadence).
 * Draws soft feathered Gaussian-style radial masks with zero square box borders and zero orphan masks.
 */
private class SingleLayerBlurOverlayView(context: Context) : View(context) {
    private var frames: List<SingleLayerFrame> = emptyList()
    private var blurStyle: BlurStyle = BlurStyle.GAUSSIAN
    private var blurIntensity: Float = 0.85f
    private var lastUpdateUptimeMs: Long = 0L
    private var lastDrawUptimeMs: Long = 0L
    private var vsyncActive = false
    private val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val drawRect = RectF()
    private val choreographer: Choreographer? = runCatching { Choreographer.getInstance() }.getOrNull()

    private val vsyncCallback = Choreographer.FrameCallback {
        vsyncActive = false
        if (frames.isEmpty()) return@FrameCallback
        val now = SystemClock.uptimeMillis()
        val elapsed = (now - lastUpdateUptimeMs).coerceAtLeast(0L)
        if (elapsed > OVERLAY_TTL_MS) {
            clearMasks()
            return@FrameCallback
        }
        if ((now - lastDrawUptimeMs) >= SingleLayerBlurCoordinator.SYNC_INTERVAL_MS) {
            lastDrawUptimeMs = now
            invalidate()
        }
        if (frames.any { !it.isStaticFrozen }) {
            scheduleFrame()
        }
    }

    fun updateMasks(frames: List<SingleLayerFrame>, style: BlurStyle, intensity: Float) {
        this.frames = frames.filter {
            SingleLayerBlurCoordinator.isRealTrackId(it.trackId) &&
                SingleLayerBlurCoordinator.isValidFiniteNonEmptyRect(it.unifiedBounds)
        }
        this.blurStyle = style
        this.blurIntensity = intensity.coerceIn(0.25f, 1.0f)
        val now = SystemClock.uptimeMillis()
        this.lastUpdateUptimeMs = if (this.frames.isEmpty()) 0L else now
        this.lastDrawUptimeMs = now
        invalidate()
        if (this.frames.isNotEmpty() && this.frames.any { !it.isStaticFrozen }) {
            scheduleFrame()
        }
    }

    fun clearMasks() {
        frames = emptyList()
        lastUpdateUptimeMs = 0L
        lastDrawUptimeMs = 0L
        vsyncActive = false
        choreographer?.removeFrameCallback(vsyncCallback)
        invalidate()
    }

    private fun scheduleFrame() {
        if (vsyncActive) return
        vsyncActive = true
        val ch = choreographer
        if (ch != null) {
            ch.postFrameCallback(vsyncCallback)
        } else {
            postInvalidateDelayed(SingleLayerBlurCoordinator.SYNC_INTERVAL_MS)
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val snapshot = frames
        if (snapshot.isEmpty()) return
        val elapsed = (SystemClock.uptimeMillis() - lastUpdateUptimeMs).coerceAtLeast(0L)
        if (lastUpdateUptimeMs > 0L && elapsed > OVERLAY_TTL_MS) return

        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 1f || vh <= 1f) return

        val dtSec = (elapsed.coerceAtMost(120L)) / 1000f
        for (frame in snapshot) {
            val b = frame.unifiedBounds
            val shiftX = if (frame.isStaticFrozen) 0f else (frame.velocityX * dtSec).coerceIn(-0.06f, 0.06f)
            val shiftY = if (frame.isStaticFrozen) 0f else (frame.velocityY * dtSec).coerceIn(-0.06f, 0.06f)
            val l = ((b.left + shiftX) * vw).coerceIn(0f, vw)
            val t = ((b.top + shiftY) * vh).coerceIn(0f, vh)
            val r = ((b.right + shiftX) * vw).coerceIn(l, vw)
            val bt = ((b.bottom + shiftY) * vh).coerceIn(t, vh)
            drawRect.set(l, t, r, bt)
            if (drawRect.width() <= 1f || drawRect.height() <= 1f) continue

            val intensity = if (frame.isOverrideLingerieBody) 1.0f else blurIntensity
            val centerAlpha = when (blurStyle) {
                BlurStyle.FROSTED_SOLID, BlurStyle.SOLID_BLACK, BlurStyle.SOLID_GRAY ->
                    (230f + intensity * 25f).roundToInt().coerceIn(230, 255)
                BlurStyle.PIXELATE ->
                    (218f + intensity * 37f).roundToInt().coerceIn(218, 255)
                BlurStyle.GAUSSIAN ->
                    (210f + intensity * 45f).roundToInt().coerceIn(210, 255)
            }
            val baseColor = when (blurStyle) {
                BlurStyle.SOLID_BLACK -> Color.rgb(10, 12, 14)
                BlurStyle.SOLID_GRAY -> Color.rgb(104, 112, 118)
                BlurStyle.FROSTED_SOLID -> Color.rgb(28, 42, 48)
                BlurStyle.PIXELATE -> Color.rgb(34, 48, 52)
                BlurStyle.GAUSSIAN -> Color.rgb(18, 28, 32)
            }
            val cx = drawRect.centerX()
            val cy = drawRect.centerY()
            val rad = max(drawRect.width(), drawRect.height()) * 0.62f
            val shaderKey = ShaderCacheKey(
                cx = cx.roundToInt(),
                cy = cy.roundToInt(),
                rad = rad.roundToInt(),
                color = baseColor,
                alpha = centerAlpha
            )
            val cached = shaderCache[frame.trackId]
            val shader = if (cached != null && cached.key == shaderKey) {
                cached.shader
            } else {
                RadialGradient(
                    cx,
                    cy,
                    rad,
                    intArrayOf(
                        Color.argb(centerAlpha, Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor)),
                        Color.argb((centerAlpha * 0.90f).roundToInt(), Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor)),
                        Color.argb((centerAlpha * 0.48f).roundToInt(), Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor)),
                        Color.argb(0, Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor))
                    ),
                    floatArrayOf(0f, 0.56f, 0.80f, 1f),
                    Shader.TileMode.CLAMP
                ).also { newShader ->
                    shaderCache[frame.trackId] = CachedShader(shaderKey, newShader)
                }
            }
            maskPaint.shader = shader
            canvas.drawOval(drawRect, maskPaint)
        }
        if (shaderCache.size > snapshot.size * 2) {
            val activeIds = snapshot.mapTo(HashSet(snapshot.size)) { it.trackId }
            shaderCache.keys.retainAll(activeIds)
        }
    }

    private data class ShaderCacheKey(val cx: Int, val cy: Int, val rad: Int, val color: Int, val alpha: Int)
    private data class CachedShader(val key: ShaderCacheKey, val shader: RadialGradient)
    private val shaderCache = HashMap<String, CachedShader>()

    override fun onDetachedFromWindow() {
        shaderCache.clear()
        clearMasks()
        super.onDetachedFromWindow()
    }

    companion object {
        private const val OVERLAY_TTL_MS = 1_200L
    }
}
