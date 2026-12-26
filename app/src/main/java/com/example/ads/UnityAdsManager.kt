package com.example.ads

import android.app.Activity
import android.content.Context
import com.example.R
import com.unity3d.ads.IUnityAdsInitializationListener
import com.unity3d.ads.IUnityAdsLoadListener
import com.unity3d.ads.IUnityAdsShowListener
import com.unity3d.ads.UnityAds
import com.unity3d.ads.UnityAdsShowOptions

/**
 * Interstitial-only Unity Ads manager (zero banner ads).
 * Uses game ID and placement defined in strings.xml.
 */
object UnityAdsManager {
    private var initialized = false
    private var adLoaded = false

    fun initialize(context: Context) {
        if (initialized) return
        initialized = true
        val gameId = runCatching { context.getString(R.string.unity_ads_game_id) }.getOrDefault("")
        if (gameId.isBlank()) return
        runCatching {
            UnityAds.initialize(
                context.applicationContext,
                gameId,
                false,
                object : IUnityAdsInitializationListener {
                    override fun onInitializationComplete() {
                        loadInterstitial(context)
                    }

                    override fun onInitializationFailed(
                        error: UnityAds.UnityAdsInitializationError?,
                        message: String?
                    ) {
                        adLoaded = false
                    }
                }
            )
        }
    }

    fun loadInterstitial(context: Context) {
        val placement = runCatching { context.getString(R.string.unity_ads_interstitial_placement) }.getOrDefault("")
        if (placement.isBlank()) return
        runCatching {
            UnityAds.load(
                placement,
                object : IUnityAdsLoadListener {
                    override fun onUnityAdsAdLoaded(placementId: String?) {
                        adLoaded = true
                    }

                    override fun onUnityAdsFailedToLoad(
                        placementId: String?,
                        error: UnityAds.UnityAdsLoadError?,
                        message: String?
                    ) {
                        adLoaded = false
                    }
                }
            )
        }
    }

    fun showInterstitialIfReady(activity: Activity, onDismissed: () -> Unit = {}) {
        val appContext = activity.applicationContext
        val placement = runCatching { appContext.getString(R.string.unity_ads_interstitial_placement) }.getOrDefault("")
        if (!adLoaded || placement.isBlank()) {
            onDismissed()
            return
        }
        adLoaded = false
        runCatching {
            UnityAds.show(
                activity,
                placement,
                UnityAdsShowOptions(),
                object : IUnityAdsShowListener {
                    override fun onUnityAdsShowFailure(
                        placementId: String?,
                        error: UnityAds.UnityAdsShowError?,
                        message: String?
                    ) {
                        loadInterstitial(appContext)
                        onDismissed()
                    }

                    override fun onUnityAdsShowStart(placementId: String?) {}
                    override fun onUnityAdsShowClick(placementId: String?) {}
                    override fun onUnityAdsShowComplete(
                        placementId: String?,
                        state: UnityAds.UnityAdsShowCompletionState?
                    ) {
                        loadInterstitial(appContext)
                        onDismissed()
                    }
                }
            )
        }.onFailure { onDismissed() }
    }
}
