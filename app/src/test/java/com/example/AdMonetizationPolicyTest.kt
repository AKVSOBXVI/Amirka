package com.example

import com.example.ads.AdStopDecisionPolicy
import com.example.domain.model.AppSettings
import com.example.domain.model.ProcessingStats
import com.example.domain.model.UserAccountProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AdMonetizationPolicyTest {

    @Test
    fun stoppingProtection_isAlwaysAllowedImmediately_evenWhenNoAdIsAvailable() {
        assertTrue(AdStopDecisionPolicy.canStopProtection(isAdLoaded = false))
        assertTrue(AdStopDecisionPolicy.canStopProtection(isAdLoaded = true))
    }

    @Test
    fun adsNeverDisplayOnStartOrWhileProtectionIsActive() {
        assertFalse(AdStopDecisionPolicy.shouldShowAdDuringProtection())
        assertFalse(
            AdStopDecisionPolicy.shouldShowAdAfterStop(
                isProtectionStillActive = true,
                isAdLoaded = true,
                hasLiveActivity = true
            )
        )
    }

    @Test
    fun postStopAdShowsOnlyWhenProtectionStoppedAndAdIsReadyInForegroundActivity() {
        // Ad not loaded -> skip silently, never block user
        assertFalse(
            AdStopDecisionPolicy.shouldShowAdAfterStop(
                isProtectionStillActive = false,
                isAdLoaded = false,
                hasLiveActivity = true
            )
        )
        // Not in foreground Activity (e.g., notification action) -> do not show background interstitial
        assertFalse(
            AdStopDecisionPolicy.shouldShowAdAfterStop(
                isProtectionStillActive = false,
                isAdLoaded = true,
                hasLiveActivity = false
            )
        )
        // Protection stopped + ad preloaded + live Activity -> show ad cleanly
        assertTrue(
            AdStopDecisionPolicy.shouldShowAdAfterStop(
                isProtectionStillActive = false,
                isAdLoaded = true,
                hasLiveActivity = true
            )
        )
    }

    @Test
    fun userAccountAndSettings_haveNoSubscriptionLimits_andSupportAdPrivacyPreference() {
        val profile = UserAccountProfile(
            id = "uid_free",
            userId = "uid_free",
            email = "user@example.com",
            displayName = "Ghadd User"
        )
        val defaultSettings = AppSettings()
        val npaSettings = defaultSettings.copy(nonPersonalizedAdsOnly = true)
        val stats = ProcessingStats(photosProtected = 10, videosProtected = 5, browserScansProtected = 50)

        assertEquals("uid_free", profile.userId)
        assertFalse(defaultSettings.nonPersonalizedAdsOnly)
        assertTrue(npaSettings.nonPersonalizedAdsOnly)
        assertEquals(50, stats.browserScansProtected)
    }
}
