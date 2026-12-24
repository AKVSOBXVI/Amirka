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
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.domain.model.PowerProfile
import com.example.domain.model.ProcessingStats
import com.example.domain.model.ThemePreference
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.privacyDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "ghadd_al_basar_prefs"
)

class SettingsRepository(private val context: Context) {

    private object Keys {
        val BLUR_STYLE = stringPreferencesKey("blur_style")
        val BLUR_TARGET = stringPreferencesKey("blur_target")
        val PERSON_FILTER = stringPreferencesKey("person_filter")
        val BLUR_INTENSITY = floatPreferencesKey("blur_intensity")
        val GRAYSCALE_BLUR = booleanPreferencesKey("grayscale_blur")
        val POWER_PROFILE = stringPreferencesKey("power_profile")
        val THEME_PREF = stringPreferencesKey("theme_pref")
        val AUTO_SCAN_BROWSER = booleanPreferencesKey("auto_scan_browser")
        val AUTO_TRIGGER_PROTECTED_APPS = booleanPreferencesKey("auto_trigger_protected_apps")
        val NON_PERSONALIZED_ADS_ONLY = booleanPreferencesKey("non_personalized_ads_only")
        val ENABLED_PROTECTED_APPS = stringSetPreferencesKey("enabled_protected_apps")
        val AUTO_SHIELD_PACKAGES = stringSetPreferencesKey("auto_shield_packages")
        val AI_OBSERVATION_LEVEL = stringPreferencesKey("ai_observation_level")
        val CONFIDENCE_THRESHOLD = floatPreferencesKey("confidence_threshold")
        val IMMEDIATE_CLEAR_ON_ABSENCE = booleanPreferencesKey("immediate_clear_on_absence")
        val BLUR_IMAGE_HANDS = booleanPreferencesKey("blur_image_hands")
        val BLUR_IMAGE_LEGS = booleanPreferencesKey("blur_image_legs")
        val AI_AUTO_BLUR_STRENGTH = booleanPreferencesKey("ai_auto_blur_strength")
        val SHOW_TRACKING_INDICATOR = booleanPreferencesKey("show_tracking_indicator")
        val BLUR_UNKNOWN_FALLBACK = booleanPreferencesKey("blur_unknown_fallback")

        val PHOTOS_PROTECTED = intPreferencesKey("photos_protected")
        val VIDEOS_PROTECTED = intPreferencesKey("videos_protected")
        val BROWSER_SCANS_PROTECTED = intPreferencesKey("browser_scans_protected")
        val PEOPLE_BLURRED = intPreferencesKey("people_blurred")
    }

    val settingsFlow: Flow<AppSettings> = context.privacyDataStore.data.map { prefs ->
        AppSettings(
            blurStyle = prefs[Keys.BLUR_STYLE]?.let { name ->
                BlurStyle.entries.firstOrNull { it.name == name }
            } ?: BlurStyle.GAUSSIAN,
            blurTarget = prefs[Keys.BLUR_TARGET]?.let { name ->
                BlurTarget.entries.firstOrNull { it.name == name }
            } ?: BlurTarget.FULL_FACE,
            personFilter = prefs[Keys.PERSON_FILTER]?.let { name ->
                PersonFilter.entries.firstOrNull { it.name == name }
            } ?: PersonFilter.WOMEN_AND_MEN,
            blurIntensity = prefs[Keys.BLUR_INTENSITY]?.coerceIn(0.25f, 1.0f) ?: 0.78f,
            grayscaleBlur = prefs[Keys.GRAYSCALE_BLUR] ?: false,
            powerProfile = prefs[Keys.POWER_PROFILE]?.let { name ->
                PowerProfile.entries.firstOrNull { it.name == name }
            } ?: PowerProfile.BALANCED,
            themePreference = prefs[Keys.THEME_PREF]?.let { name ->
                ThemePreference.entries.firstOrNull { it.name == name }
            } ?: ThemePreference.DARK,
            autoScanBrowser = prefs[Keys.AUTO_SCAN_BROWSER] ?: true,
            autoTriggerProtectedApps = prefs[Keys.AUTO_TRIGGER_PROTECTED_APPS] ?: true,
            nonPersonalizedAdsOnly = prefs[Keys.NON_PERSONALIZED_ADS_ONLY] ?: false,
            enabledProtectedApps = prefs[Keys.ENABLED_PROTECTED_APPS] ?: AppSettings.DEFAULT_PROTECTED_IDS,
            aiObservationLevel = prefs[Keys.AI_OBSERVATION_LEVEL]?.let { name ->
                AiObservationLevel.entries.firstOrNull { it.name == name }
            } ?: AiObservationLevel.HUMAN_PRECISION,
            confidenceThreshold = prefs[Keys.CONFIDENCE_THRESHOLD]?.coerceIn(
                AppSettings.MIN_CONFIDENCE_THRESHOLD,
                AppSettings.MAX_CONFIDENCE_THRESHOLD
            ) ?: AppSettings.DEFAULT_CONFIDENCE_THRESHOLD,
            immediateClearOnAbsence = prefs[Keys.IMMEDIATE_CLEAR_ON_ABSENCE] ?: true,
            blurImageHands = prefs[Keys.BLUR_IMAGE_HANDS] ?: true,
            blurImageLegs = prefs[Keys.BLUR_IMAGE_LEGS] ?: true,
            aiAutoBlurStrength = prefs[Keys.AI_AUTO_BLUR_STRENGTH] ?: true,
            showTrackingIndicator = prefs[Keys.SHOW_TRACKING_INDICATOR] ?: false,
            autoShieldPackages = prefs[Keys.AUTO_SHIELD_PACKAGES] ?: emptySet(),
            blurUnknownFallback = prefs[Keys.BLUR_UNKNOWN_FALLBACK] ?: true
        )
    }

    val statsFlow: Flow<ProcessingStats> = context.privacyDataStore.data.map { prefs ->
        ProcessingStats(
            photosProtected = prefs[Keys.PHOTOS_PROTECTED] ?: 0,
            videosProtected = prefs[Keys.VIDEOS_PROTECTED] ?: 0,
            browserScansProtected = prefs[Keys.BROWSER_SCANS_PROTECTED] ?: 0,
            peopleBlurredTotal = prefs[Keys.PEOPLE_BLURRED] ?: 0
        )
    }

    suspend fun updateBlurStyle(style: BlurStyle) {
        context.privacyDataStore.edit { it[Keys.BLUR_STYLE] = style.name }
    }

    suspend fun updateBlurTarget(target: BlurTarget) {
        context.privacyDataStore.edit { it[Keys.BLUR_TARGET] = target.name }
    }

    suspend fun updatePersonFilter(filter: PersonFilter) {
        context.privacyDataStore.edit { it[Keys.PERSON_FILTER] = filter.name }
    }

    suspend fun updateBlurIntensity(intensity: Float, manualOverride: Boolean = true) {
        context.privacyDataStore.edit {
            it[Keys.BLUR_INTENSITY] = intensity.coerceIn(0.25f, 1.0f)
            if (manualOverride) {
                it[Keys.AI_AUTO_BLUR_STRENGTH] = false
            }
        }
    }

    suspend fun updateAiAutoBlurStrength(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.AI_AUTO_BLUR_STRENGTH] = enabled }
    }

    suspend fun updateGrayscaleBlur(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.GRAYSCALE_BLUR] = enabled }
    }

    suspend fun updatePowerProfile(profile: PowerProfile) {
        context.privacyDataStore.edit { it[Keys.POWER_PROFILE] = profile.name }
    }

    suspend fun updateThemePreference(pref: ThemePreference) {
        context.privacyDataStore.edit { it[Keys.THEME_PREF] = pref.name }
    }

    suspend fun updateAutoScanBrowser(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.AUTO_SCAN_BROWSER] = enabled }
    }

    suspend fun updateAutoTriggerProtectedApps(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.AUTO_TRIGGER_PROTECTED_APPS] = enabled }
    }

    suspend fun updateNonPersonalizedAdsOnly(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.NON_PERSONALIZED_ADS_ONLY] = enabled }
    }

    suspend fun setProtectedAppEnabled(appId: String, enabled: Boolean) {
        context.privacyDataStore.edit { prefs ->
            val current = prefs[Keys.ENABLED_PROTECTED_APPS] ?: AppSettings.DEFAULT_PROTECTED_IDS
            prefs[Keys.ENABLED_PROTECTED_APPS] = if (enabled) current + appId else current - appId
        }
    }

    suspend fun setAutoShieldPackageSelected(packageName: String, selected: Boolean) {
        if (packageName.isBlank()) return
        context.privacyDataStore.edit { prefs ->
            val current = prefs[Keys.AUTO_SHIELD_PACKAGES] ?: emptySet()
            prefs[Keys.AUTO_SHIELD_PACKAGES] = if (selected) current + packageName else current - packageName
        }
    }

    suspend fun setAutoShieldPackages(packages: Set<String>) {
        context.privacyDataStore.edit { prefs ->
            prefs[Keys.AUTO_SHIELD_PACKAGES] = packages.filter { it.isNotBlank() }.toSet()
        }
    }

    suspend fun updateAiObservationLevel(level: AiObservationLevel) {
        context.privacyDataStore.edit { it[Keys.AI_OBSERVATION_LEVEL] = level.name }
    }

    suspend fun updateConfidenceThreshold(threshold: Float) {
        context.privacyDataStore.edit {
            it[Keys.CONFIDENCE_THRESHOLD] = threshold.coerceIn(
                AppSettings.MIN_CONFIDENCE_THRESHOLD,
                AppSettings.MAX_CONFIDENCE_THRESHOLD
            )
        }
    }

    suspend fun updateImmediateClearOnAbsence(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.IMMEDIATE_CLEAR_ON_ABSENCE] = enabled }
    }

    suspend fun updateShowTrackingIndicator(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.SHOW_TRACKING_INDICATOR] = enabled }
    }

    suspend fun updateBlurUnknownFallback(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.BLUR_UNKNOWN_FALLBACK] = enabled }
    }

    suspend fun updateBlurImageHands(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.BLUR_IMAGE_HANDS] = enabled }
    }

    suspend fun updateBlurImageLegs(enabled: Boolean) {
        context.privacyDataStore.edit { it[Keys.BLUR_IMAGE_LEGS] = enabled }
    }

    suspend fun recordPhotoProtected(detectedItems: Int) {
        context.privacyDataStore.edit { prefs ->
            prefs[Keys.PHOTOS_PROTECTED] = (prefs[Keys.PHOTOS_PROTECTED] ?: 0) + 1
            prefs[Keys.PEOPLE_BLURRED] = (prefs[Keys.PEOPLE_BLURRED] ?: 0) + detectedItems.coerceAtLeast(1)
        }
    }

    suspend fun recordVideoProtected(detectedFrames: Int) {
        context.privacyDataStore.edit { prefs ->
            prefs[Keys.VIDEOS_PROTECTED] = (prefs[Keys.VIDEOS_PROTECTED] ?: 0) + 1
            prefs[Keys.PEOPLE_BLURRED] = (prefs[Keys.PEOPLE_BLURRED] ?: 0) + detectedFrames.coerceAtLeast(1)
        }
    }

    suspend fun recordBrowserScanProtected(detectedItems: Int) {
        context.privacyDataStore.edit { prefs ->
            prefs[Keys.BROWSER_SCANS_PROTECTED] = (prefs[Keys.BROWSER_SCANS_PROTECTED] ?: 0) + 1
            if (detectedItems > 0) {
                prefs[Keys.PEOPLE_BLURRED] = (prefs[Keys.PEOPLE_BLURRED] ?: 0) + detectedItems
            }
        }
    }
}
