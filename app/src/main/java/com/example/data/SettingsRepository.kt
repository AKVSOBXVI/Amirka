package com.example.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.core.stringSetPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.ghaddSettingsDataStore: DataStore<Preferences> by preferencesDataStore(name = "ghadd_settings")

class SettingsRepository(private val context: Context) {

    val settingsFlow: Flow<AppSettings> = context.ghaddSettingsDataStore.data.map { prefs ->
        AppSettings(
            personFilter = prefs[KEY_PERSON_FILTER]?.let { runCatching { PersonFilter.valueOf(it) }.getOrNull() }
                ?: PersonFilter.WOMEN_ONLY,
            blurTarget = prefs[KEY_BLUR_TARGET]?.let { runCatching { BlurTarget.valueOf(it) }.getOrNull() }
                ?: BlurTarget.FULL_FACE,
            blurStyle = prefs[KEY_BLUR_STYLE]?.let { runCatching { BlurStyle.valueOf(it) }.getOrNull() }
                ?: BlurStyle.GAUSSIAN,
            blurIntensity = (prefs[KEY_BLUR_INTENSITY] ?: 0.85f).coerceIn(0.25f, 1.0f),
            grayscaleBlur = prefs[KEY_GRAYSCALE] ?: false,
            powerProfile = prefs[KEY_POWER_PROFILE]?.let { runCatching { PowerProfile.valueOf(it) }.getOrNull() }
                ?: PowerProfile.BALANCED,
            showTrackingIndicator = prefs[KEY_TRACK_INDICATOR] ?: false,
            autoShieldEnabled = prefs[KEY_AUTO_SHIELD] ?: false,
            protectedPackages = prefs[KEY_PROTECTED_PKGS] ?: emptySet(),
            photosProtected = prefs[KEY_PHOTOS_COUNT] ?: 0,
            videosProtected = prefs[KEY_VIDEOS_COUNT] ?: 0,
            elementsBlurred = prefs[KEY_ELEMENTS_COUNT] ?: 0
        )
    }

    suspend fun updatePersonFilter(filter: PersonFilter) {
        context.ghaddSettingsDataStore.edit { it[KEY_PERSON_FILTER] = filter.name }
    }

    suspend fun updateBlurTarget(target: BlurTarget) {
        context.ghaddSettingsDataStore.edit { it[KEY_BLUR_TARGET] = target.name }
    }

    suspend fun updateBlurStyle(style: BlurStyle) {
        context.ghaddSettingsDataStore.edit { it[KEY_BLUR_STYLE] = style.name }
    }

    suspend fun updateBlurIntensity(intensity: Float) {
        context.ghaddSettingsDataStore.edit { it[KEY_BLUR_INTENSITY] = intensity.coerceIn(0.25f, 1.0f) }
    }

    suspend fun updatePowerProfile(profile: PowerProfile) {
        context.ghaddSettingsDataStore.edit { it[KEY_POWER_PROFILE] = profile.name }
    }

    suspend fun updateGrayscale(enabled: Boolean) {
        context.ghaddSettingsDataStore.edit { it[KEY_GRAYSCALE] = enabled }
    }

    suspend fun updateTrackingIndicator(enabled: Boolean) {
        context.ghaddSettingsDataStore.edit { it[KEY_TRACK_INDICATOR] = enabled }
    }

    suspend fun updateAutoShield(enabled: Boolean) {
        context.ghaddSettingsDataStore.edit { it[KEY_AUTO_SHIELD] = enabled }
    }

    suspend fun incrementProtectedPhoto(elementsCount: Int) {
        context.ghaddSettingsDataStore.edit { prefs ->
            prefs[KEY_PHOTOS_COUNT] = (prefs[KEY_PHOTOS_COUNT] ?: 0) + 1
            prefs[KEY_ELEMENTS_COUNT] = (prefs[KEY_ELEMENTS_COUNT] ?: 0) + elementsCount.coerceAtLeast(0)
        }
    }

    companion object {
        private val KEY_PERSON_FILTER = stringPreferencesKey("person_filter")
        private val KEY_BLUR_TARGET = stringPreferencesKey("blur_target")
        private val KEY_BLUR_STYLE = stringPreferencesKey("blur_style")
        private val KEY_BLUR_INTENSITY = floatPreferencesKey("blur_intensity")
        private val KEY_GRAYSCALE = booleanPreferencesKey("grayscale_blur")
        private val KEY_POWER_PROFILE = stringPreferencesKey("power_profile")
        private val KEY_TRACK_INDICATOR = booleanPreferencesKey("tracking_indicator")
        private val KEY_AUTO_SHIELD = booleanPreferencesKey("auto_shield_enabled")
        private val KEY_PROTECTED_PKGS = stringSetPreferencesKey("protected_packages")
        private val KEY_PHOTOS_COUNT = intPreferencesKey("photos_protected")
        private val KEY_VIDEOS_COUNT = intPreferencesKey("videos_protected")
        private val KEY_ELEMENTS_COUNT = intPreferencesKey("elements_blurred")
    }
}
