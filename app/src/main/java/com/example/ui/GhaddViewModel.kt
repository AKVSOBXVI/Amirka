package com.example.ui

import android.app.Application
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.ai.BlurRenderer
import com.example.ai.PersonDetectorEngine
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ScreenShieldStatus
import com.example.service.ScreenShieldService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

data class StudioUiState(
    val originalBitmap: Bitmap? = null,
    val blurredBitmap: Bitmap? = null,
    val isProcessing: Boolean = false,
    val detectedCount: Int = 0,
    val hasOverride: Boolean = false,
    val message: String? = null
)

class GhaddViewModel(application: Application) : AndroidViewModel(application) {
    private val settingsRepository = SettingsRepository(application)
    private val detectorEngine = PersonDetectorEngine(application)

    val settings: StateFlow<AppSettings> = settingsRepository.settingsFlow
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), AppSettings())

    val shieldStatus: StateFlow<ScreenShieldStatus> = ScreenShieldService.statusFlow

    private val _studioState = MutableStateFlow(StudioUiState())
    val studioState: StateFlow<StudioUiState> = _studioState.asStateFlow()
    private var reprocessJob: Job? = null

    fun setPersonFilter(filter: PersonFilter) {
        viewModelScope.launch {
            settingsRepository.updatePersonFilter(filter)
            reprocessCurrentBitmapIfAny(filter = filter)
        }
    }

    fun setBlurTarget(target: BlurTarget) {
        viewModelScope.launch {
            settingsRepository.updateBlurTarget(target)
            reprocessCurrentBitmapIfAny(target = target)
        }
    }

    fun setBlurStyle(style: BlurStyle) {
        viewModelScope.launch {
            settingsRepository.updateBlurStyle(style)
            reprocessCurrentBitmapIfAny(style = style)
        }
    }

    fun setBlurIntensity(intensity: Float) {
        viewModelScope.launch {
            settingsRepository.updateBlurIntensity(intensity)
            reprocessCurrentBitmapIfAny(intensity = intensity)
        }
    }

    fun setPowerProfile(profile: PowerProfile) {
        viewModelScope.launch { settingsRepository.updatePowerProfile(profile) }
    }

    fun setGrayscale(enabled: Boolean) {
        viewModelScope.launch {
            settingsRepository.updateGrayscale(enabled)
            reprocessCurrentBitmapIfAny(grayscale = enabled)
        }
    }

    fun setTrackingIndicator(enabled: Boolean) {
        viewModelScope.launch { settingsRepository.updateTrackingIndicator(enabled) }
    }

    fun loadAndBlurImage(uri: Uri) {
        viewModelScope.launch {
            _studioState.value = _studioState.value.copy(isProcessing = true, message = null)
            val decoded = withContext(Dispatchers.IO) { decodeBitmap(getApplication(), uri) }
            if (decoded == null) {
                _studioState.value = _studioState.value.copy(
                    isProcessing = false,
                    message = "تعذر قراءة الصورة المختارة"
                )
                return@launch
            }
            processBitmap(decoded, settings.value, incrementStats = true)
        }
    }

    private fun reprocessCurrentBitmapIfAny(
        filter: PersonFilter = settings.value.personFilter,
        target: BlurTarget = settings.value.blurTarget,
        style: BlurStyle = settings.value.blurStyle,
        intensity: Float = settings.value.blurIntensity,
        grayscale: Boolean = settings.value.grayscaleBlur
    ) {
        val original = _studioState.value.originalBitmap ?: return
        val overrideSettings = settings.value.copy(
            personFilter = filter,
            blurTarget = target,
            blurStyle = style,
            blurIntensity = intensity,
            grayscaleBlur = grayscale
        )
        reprocessJob?.cancel()
        reprocessJob = viewModelScope.launch {
            processBitmap(original, overrideSettings, incrementStats = false)
        }
    }

    private suspend fun processBitmap(
        original: Bitmap,
        activeSettings: AppSettings,
        incrementStats: Boolean
    ) {
        _studioState.value = _studioState.value.copy(originalBitmap = original, isProcessing = true, message = null)
        val outcome = withContext(Dispatchers.Default) {
            detectorEngine.resetTrackingState()
            val result = detectorEngine.detectMasks(
                bitmap = original,
                personFilter = activeSettings.personFilter,
                blurTarget = activeSettings.blurTarget,
                isStaticFrame = true
            )
            val blurred = if (result.blurNormRects.isNotEmpty()) {
                BlurRenderer.renderBlurredBitmap(
                    source = original,
                    normalizedRects = result.blurNormRects,
                    style = activeSettings.blurStyle,
                    intensity = if (result.hasOverride) 1.0f else activeSettings.blurIntensity,
                    grayscale = activeSettings.grayscaleBlur
                )
            } else {
                original.copy(Bitmap.Config.ARGB_8888, false)
            }
            result to blurred
        }
        val (result, blurred) = outcome
        if (incrementStats) {
            settingsRepository.incrementProtectedPhoto(result.blurredCount)
        }
        val msg = when {
            result.hasOverride -> "تم تطبيق تمويه الجسم الكامل الإجباري (OVERRIDE)"
            result.blurredCount == 0 -> "لم يتم رصد وجوه مطابقة للفلتر المختار"
            else -> "تم تمويه ${result.blurredCount} هدف بدقة محلية"
        }
        _studioState.value = StudioUiState(
            originalBitmap = original,
            blurredBitmap = blurred,
            isProcessing = false,
            detectedCount = result.blurredCount,
            hasOverride = result.hasOverride,
            message = msg
        )
    }

    fun saveBlurredToGallery() {
        val bmp = _studioState.value.blurredBitmap ?: return
        viewModelScope.launch {
            val saved = withContext(Dispatchers.IO) {
                runCatching {
                    val context = getApplication<Application>()
                    val values = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, "ghadd_${System.currentTimeMillis()}.jpg")
                        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/GhaddAlBasar")
                        }
                    }
                    val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                        ?: return@runCatching false
                    context.contentResolver.openOutputStream(uri)?.use { out ->
                        bmp.compress(Bitmap.CompressFormat.JPEG, 92, out)
                    } ?: false
                }.getOrDefault(false)
            }
            _studioState.value = _studioState.value.copy(
                message = if (saved) "تم حفظ الصورة في المعرض" else "تعذر حفظ الصورة"
            )
        }
    }

    fun shareBlurredImage(context: Context) {
        val bmp = _studioState.value.blurredBitmap ?: return
        viewModelScope.launch {
            val uri = withContext(Dispatchers.IO) {
                runCatching {
                    val dir = File(context.cacheDir, "shared").apply { mkdirs() }
                    val file = File(dir, "ghadd_share_${System.currentTimeMillis()}.jpg")
                    FileOutputStream(file).use { out ->
                        bmp.compress(Bitmap.CompressFormat.JPEG, 92, out)
                    }
                    FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
                }.getOrNull()
            } ?: return@launch

            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "image/jpeg"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            runCatching {
                context.startActivity(Intent.createChooser(intent, "مشاركة الصورة المموّهة"))
            }.onFailure {
                _studioState.value = _studioState.value.copy(message = "لا يوجد تطبيق متاح للمشاركة")
            }
        }
    }

    private fun decodeBitmap(context: Context, uri: Uri): Bitmap? = runCatching {
        val raw = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = true
            }
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
        }
        val maxDim = 1440
        val processed = if (maxOf(raw.width, raw.height) > maxDim) {
            val scale = maxDim.toFloat() / maxOf(raw.width, raw.height).toFloat()
            Bitmap.createScaledBitmap(raw, (raw.width * scale).toInt().coerceAtLeast(1), (raw.height * scale).toInt().coerceAtLeast(1), true)
        } else {
            raw.copy(Bitmap.Config.ARGB_8888, true)
        }
        if (processed !== raw && !raw.isRecycled) raw.recycle()
        processed
    }.getOrNull()

    override fun onCleared() {
        detectorEngine.close()
        super.onCleared()
    }
}
