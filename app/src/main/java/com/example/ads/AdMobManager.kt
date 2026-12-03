package com.example.ads

import android.app.Activity
import android.content.Context
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.example.R
import com.google.ads.mediation.admob.AdMobAdapter
import com.google.android.gms.ads.AdError
import com.google.android.gms.ads.AdRequest
import com.google.android.gms.ads.FullScreenContentCallback
import com.google.android.gms.ads.LoadAdError
import com.google.android.gms.ads.MobileAds
import com.google.android.gms.ads.interstitial.InterstitialAd
import com.google.android.gms.ads.interstitial.InterstitialAdLoadCallback
import com.google.android.ump.ConsentInformation
import com.google.android.ump.ConsentRequestParameters
import com.google.android.ump.UserMessagingPlatform
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.atomic.AtomicBoolean

data class AdConsentUiState(
    val canRequestAds: Boolean = false,
    val isPrivacyOptionsRequired: Boolean = false,
    val isInitialized: Boolean = false,
    val isInterstitialReady: Boolean = false,
    val nonPersonalizedAdsOnly: Boolean = false,
    val statusMessageAr: String = "جارٍ تهيئة إعدادات الإعلانات..."
)

object AdStopDecisionPolicy {
    /** Stopping protection is ALWAYS immediate and completely independent of ads. */
    fun canStopProtection(isAdLoaded: Boolean): Boolean = true

    /** Never show ads when starting protection or while protection/blurring is running. */
    fun shouldShowAdDuringProtection(): Boolean = false

    /** Only show a preloaded interstitial AFTER protection stops, if an ad is available in a foreground Activity. */
    fun shouldShowAdAfterStop(
        isProtectionStillActive: Boolean,
        isAdLoaded: Boolean,
        hasLiveActivity: Boolean
    ): Boolean = !isProtectionStillActive && isAdLoaded && hasLiveActivity
}

open class AdMobManager(context: Context) {

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private val mobileAdsInitialized = AtomicBoolean(false)
    private val adUnitId: String = appContext.getString(R.string.admob_interstitial_unit_id)

    private var consentInformation: ConsentInformation? = null
    private var interstitialAd: InterstitialAd? = null
    private var isLoadingInterstitial = false
    private var isProtectionActive = false
    private var nonPersonalizedAdsOnly = false

    private val _consentState = MutableStateFlow(AdConsentUiState())
    open val consentState: StateFlow<AdConsentUiState> = _consentState.asStateFlow()

    open fun gatherConsentAndInitialize(activity: Activity) {
        if (activity.isFinishing || activity.isDestroyed) return

        runCatching {
            val info = UserMessagingPlatform.getConsentInformation(activity)
            consentInformation = info

            val params = ConsentRequestParameters.Builder()
                .setTagForUnderAgeOfConsent(false)
                .build()

            info.requestConsentInfoUpdate(
                activity,
                params,
                {
                    if (activity.isFinishing || activity.isDestroyed) return@requestConsentInfoUpdate
                    UserMessagingPlatform.loadAndShowConsentFormIfRequired(activity) { loadAndShowError ->
                        if (loadAndShowError != null) {
                            Log.w(TAG, "UMP consent form warning: ${loadAndShowError.message}")
                        }
                        refreshConsentFlagsAndInitializeIfAllowed()
                    }
                },
                { requestConsentError ->
                    Log.w(TAG, "UMP consent info update warning: ${requestConsentError.message}")
                    refreshConsentFlagsAndInitializeIfAllowed()
                }
            )

            // Also check immediately in case consent was already obtained in a prior session
            if (info.canRequestAds()) {
                refreshConsentFlagsAndInitializeIfAllowed()
            }
        }.onFailure { err ->
            Log.w(TAG, "UMP initialization skipped: ${err.message}")
            _consentState.update {
                it.copy(
                    canRequestAds = false,
                    isPrivacyOptionsRequired = false,
                    statusMessageAr = "التطبيق مجاني؛ الإعلانات غير متاحة على هذا الجهاز حالياً."
                )
            }
        }
    }

    private fun refreshConsentFlagsAndInitializeIfAllowed() {
        val info = consentInformation ?: return
        val canRequest = runCatching { info.canRequestAds() }.getOrDefault(false)
        val privacyRequired = runCatching {
            info.privacyOptionsRequirementStatus == ConsentInformation.PrivacyOptionsRequirementStatus.REQUIRED
        }.getOrDefault(false)

        _consentState.update {
            it.copy(
                canRequestAds = canRequest,
                isPrivacyOptionsRequired = privacyRequired,
                statusMessageAr = if (canRequest) {
                    "الإعلانات مفعّلة وفق خيارات الموافقة (تُعرض فقط بعد إيقاف الحماية)"
                } else {
                    "تُحترم تفضيلات الخصوصية؛ لن تُطلب إعلانات حتى تكتمل الموافقة"
                }
            )
        }

        if (canRequest) {
            initializeMobileAdsOnce()
        }
    }

    private fun initializeMobileAdsOnce() {
        if (mobileAdsInitialized.getAndSet(true)) {
            if (!isProtectionActive) {
                preloadInterstitial()
            }
            return
        }

        runCatching {
            MobileAds.initialize(appContext) {
                _consentState.update { it.copy(isInitialized = true) }
                if (!isProtectionActive) {
                    preloadInterstitial()
                }
            }
        }.onFailure { err ->
            mobileAdsInitialized.set(false)
            Log.w(TAG, "MobileAds.initialize failed: ${err.message}")
        }
    }

    open fun showPrivacyOptionsForm(
        activity: Activity,
        onCompleted: (errorMessageAr: String?) -> Unit
    ) {
        if (activity.isFinishing || activity.isDestroyed) {
            onCompleted("تعذر فتح نموذج الخصوصية من السياق الحالي.")
            return
        }
        runCatching {
            UserMessagingPlatform.showPrivacyOptionsForm(activity) { formError ->
                refreshConsentFlagsAndInitializeIfAllowed()
                if (formError != null) {
                    onCompleted("تعذر تحديث خيارات الخصوصية: ${formError.message}")
                } else {
                    onCompleted(null)
                }
            }
        }.onFailure {
            onCompleted("خيارات موافقة Google غير متاحة في منطقتك أو على هذا الجهاز حالياً.")
        }
    }

    open fun setNonPersonalizedAdsOnly(enabled: Boolean) {
        if (nonPersonalizedAdsOnly == enabled) return
        nonPersonalizedAdsOnly = enabled
        _consentState.update { it.copy(nonPersonalizedAdsOnly = enabled) }
        // Discard stale preloaded ad so the next preload honors the updated privacy setting
        interstitialAd = null
        _consentState.update { it.copy(isInterstitialReady = false) }
        if (!isProtectionActive && _consentState.value.canRequestAds && mobileAdsInitialized.get()) {
            preloadInterstitial()
        }
    }

    open fun onProtectionActiveChanged(active: Boolean) {
        isProtectionActive = active
        // Never preload or interrupt while blurring/protection is active; preload quietly once inactive
        if (!active && _consentState.value.canRequestAds && mobileAdsInitialized.get() && interstitialAd == null) {
            preloadInterstitial()
        }
    }

    open fun preloadInterstitial() {
        mainHandler.post {
            if (isProtectionActive || isLoadingInterstitial || interstitialAd != null) return@post
            if (!_consentState.value.canRequestAds || !mobileAdsInitialized.get()) return@post
            if (adUnitId.isBlank()) return@post

            isLoadingInterstitial = true
            val requestBuilder = AdRequest.Builder()
            if (nonPersonalizedAdsOnly) {
                val npaExtras = Bundle().apply { putString("npa", "1") }
                requestBuilder.addNetworkExtrasBundle(AdMobAdapter::class.java, npaExtras)
            }

            runCatching {
                InterstitialAd.load(
                    appContext,
                    adUnitId,
                    requestBuilder.build(),
                    object : InterstitialAdLoadCallback() {
                        override fun onAdLoaded(ad: InterstitialAd) {
                            isLoadingInterstitial = false
                            interstitialAd = ad
                            _consentState.update { it.copy(isInterstitialReady = true) }
                        }

                        override fun onAdFailedToLoad(loadAdError: LoadAdError) {
                            isLoadingInterstitial = false
                            interstitialAd = null
                            _consentState.update { it.copy(isInterstitialReady = false) }
                            Log.d(TAG, "Interstitial unavailable (${loadAdError.code}): ${loadAdError.message}")
                        }
                    }
                )
            }.onFailure {
                isLoadingInterstitial = false
                interstitialAd = null
                _consentState.update { it.copy(isInterstitialReady = false) }
            }
        }
    }

    /**
     * Called strictly AFTER protection has been stopped.
     * Returns true only if a preloaded ad was immediately shown; returns false silently if no ad is ready.
     */
    open fun showInterstitialAfterStopIfReady(
        activity: Activity?,
        isProtectionStillActive: Boolean = false
    ): Boolean {
        val hasLiveActivity = activity != null && !activity.isFinishing && !activity.isDestroyed
        val ad = interstitialAd
        if (!AdStopDecisionPolicy.shouldShowAdAfterStop(
                isProtectionStillActive = isProtectionStillActive,
                isAdLoaded = ad != null,
                hasLiveActivity = hasLiveActivity
            )
        ) {
            // Silently do nothing; preload for future natural stop if consent allows
            if (!isProtectionStillActive && ad == null) {
                preloadInterstitial()
            }
            return false
        }

        val readyAd = ad ?: return false
        val targetActivity = activity ?: return false

        interstitialAd = null
        _consentState.update { it.copy(isInterstitialReady = false) }

        readyAd.fullScreenContentCallback = object : FullScreenContentCallback() {
            override fun onAdDismissedFullScreenContent() {
                if (!isProtectionActive) {
                    preloadInterstitial()
                }
            }

            override fun onAdFailedToShowFullScreenContent(adError: AdError) {
                Log.w(TAG, "Interstitial failed to show: ${adError.message}")
                if (!isProtectionActive) {
                    preloadInterstitial()
                }
            }
        }

        return runCatching {
            readyAd.show(targetActivity)
            true
        }.getOrDefault(false)
    }

    companion object {
        private const val TAG = "AdMobManager"
    }
}
