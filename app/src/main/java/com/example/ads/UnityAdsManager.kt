package com.example.ads

import android.app.Activity
import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import com.unity3d.ads.IUnityAdsInitializationListener
import com.unity3d.ads.IUnityAdsLoadListener
import com.unity3d.ads.IUnityAdsShowListener
import com.unity3d.ads.UnityAds
import com.unity3d.ads.UnityAdsShowOptions
import com.unity3d.ads.metadata.MetaData
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.atomic.AtomicBoolean

/**
 * إعدادات ومعرّفات إعلانات Unity Ads الحقيقية لتطبيق غضّ البصر.
 *
 * يُستخدم الإعلان البيني ذو الواجهة الكاملة فقط عند الإغلاق أو الإيقاف،
 * دون أي إعلانات بانر صغيرة في أعلى أو أسفل الشاشة.
 *
 * ملاحظة النشر النهائي:
 * غيّر [TEST_MODE] من `true` إلى `false` قبل رفع النسخة النهائية على Google Play.
 */
object UnityAdsConfig {
    const val ANDROID_GAME_ID = "800498267"
    const val INTERSTITIAL_PLACEMENT_ID = "BP_Interstitial_Android"

    /**
     * true  = وضع الاختبار (مفعّل حالياً للفحص والتجربة).
     * false = وضع الإنتاج الحقيقي (غيّرها إلى false قبل النشر النهائي).
     */
    const val TEST_MODE = true
}

data class UnityAdsUiState(
    val isInitialized: Boolean = false,
    val isInitializing: Boolean = false,
    val isInterstitialReady: Boolean = false,
    val isTestMode: Boolean = UnityAdsConfig.TEST_MODE,
    val nonPersonalizedAdsOnly: Boolean = false,
    val statusMessageAr: String = "جارٍ تهيئة الإعلان البيني..."
)

object UnityInterstitialPolicy {
    const val DEFAULT_COOLDOWN_MS = 25_000L

    fun canShowInterstitial(
        isSdkInitialized: Boolean,
        isInterstitialReady: Boolean,
        isProtectionActive: Boolean,
        hasLiveActivity: Boolean,
        nowElapsedMs: Long,
        lastShownElapsedMs: Long,
        cooldownMs: Long = DEFAULT_COOLDOWN_MS,
        bypassCooldown: Boolean = false
    ): Boolean {
        if (!isSdkInitialized || !isInterstitialReady || isProtectionActive || !hasLiveActivity) {
            return false
        }
        if (bypassCooldown || lastShownElapsedMs <= 0L) {
            return true
        }
        return (nowElapsedMs - lastShownElapsedMs) >= cooldownMs
    }
}

open class UnityAdsManager(
    context: Context,
    private val elapsedClockMs: () -> Long = {
        try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.nanoTime() / 1_000_000L
        }
    }
) {
    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private val initializeStarted = AtomicBoolean(false)

    @Volatile
    private var isLoadingInterstitial = false

    @Volatile
    private var isShowingInterstitial = false

    @Volatile
    private var isProtectionActive = false

    @Volatile
    private var nonPersonalizedAdsOnly = false

    @Volatile
    private var lastShownElapsedMs = 0L

    @Volatile
    private var consecutiveLoadFailures = 0

    private val _adsState = MutableStateFlow(UnityAdsUiState())
    open val adsState: StateFlow<UnityAdsUiState> = _adsState.asStateFlow()

    open fun initialize() {
        mainHandler.post {
            if (isRobolectricTestHarness()) {
                _adsState.update {
                    it.copy(
                        isInitialized = false,
                        isInitializing = false,
                        statusMessageAr = "التطبيق في وضع الاستعداد المحلي."
                    )
                }
                return@post
            }

            val supported = runCatching { UnityAds.isSupported }.getOrDefault(false)
            if (!supported) {
                _adsState.update {
                    it.copy(
                        isInitialized = false,
                        isInitializing = false,
                        statusMessageAr = "الإعلانات غير مدعومة على هذا الجهاز حالياً."
                    )
                }
                return@post
            }

            val alreadyReady = runCatching { UnityAds.isInitialized }.getOrDefault(false)
            if (alreadyReady) {
                _adsState.update {
                    it.copy(
                        isInitialized = true,
                        isInitializing = false,
                        statusMessageAr = buildStatusText(initialized = true)
                    )
                }
                preloadInterstitial()
                return@post
            }

            if (!initializeStarted.compareAndSet(false, true)) return@post

            _adsState.update {
                it.copy(
                    isInitializing = true,
                    statusMessageAr = "جارٍ تهيئة Unity Ads..."
                )
            }

            applyPrivacyMetaData(nonPersonalizedAdsOnly)

            runCatching {
                UnityAds.initialize(
                    appContext,
                    UnityAdsConfig.ANDROID_GAME_ID,
                    UnityAdsConfig.TEST_MODE,
                    object : IUnityAdsInitializationListener {
                        override fun onInitializationComplete() {
                            consecutiveLoadFailures = 0
                            _adsState.update {
                                it.copy(
                                    isInitialized = true,
                                    isInitializing = false,
                                    statusMessageAr = buildStatusText(initialized = true)
                                )
                            }
                            preloadInterstitial()
                        }

                        override fun onInitializationFailed(
                            error: UnityAds.UnityAdsInitializationError,
                            message: String
                        ) {
                            initializeStarted.set(false)
                            Log.w(TAG, "Unity Ads init failed ($error): $message")
                            _adsState.update {
                                it.copy(
                                    isInitialized = false,
                                    isInitializing = false,
                                    statusMessageAr = "تعذر الاتصال بـ Unity Ads حالياً (يعمل التطبيق بكامل ميزاته محلياً)."
                                )
                            }
                        }
                    }
                )
            }.onFailure { err ->
                initializeStarted.set(false)
                Log.w(TAG, "UnityAds.initialize exception: ${err.message}")
                _adsState.update {
                    it.copy(
                        isInitialized = false,
                        isInitializing = false,
                        statusMessageAr = "Unity Ads في وضع الاستعداد المحلي."
                    )
                }
            }
        }
    }

    open fun setNonPersonalizedAdsOnly(enabled: Boolean) {
        if (nonPersonalizedAdsOnly == enabled) return
        nonPersonalizedAdsOnly = enabled
        _adsState.update { it.copy(nonPersonalizedAdsOnly = enabled) }
        applyPrivacyMetaData(enabled)
    }

    open fun onProtectionActiveChanged(active: Boolean) {
        isProtectionActive = active
        // Preload quietly in the background so the fullscreen ad is ready immediately on stop/close.
        if (_adsState.value.isInitialized && !_adsState.value.isInterstitialReady) {
            preloadInterstitial()
        }
    }

    open fun preloadInterstitial() {
        mainHandler.post {
            if (isRobolectricTestHarness()) return@post
            val sdkReady = runCatching { UnityAds.isInitialized }.getOrDefault(false)
            if (!sdkReady) {
                if (!initializeStarted.get()) {
                    initialize()
                }
                return@post
            }
            if (isLoadingInterstitial || _adsState.value.isInterstitialReady || isShowingInterstitial) {
                return@post
            }

            isLoadingInterstitial = true
            runCatching {
                UnityAds.load(
                    UnityAdsConfig.INTERSTITIAL_PLACEMENT_ID,
                    object : IUnityAdsLoadListener {
                        override fun onUnityAdsAdLoaded(placementId: String) {
                            isLoadingInterstitial = false
                            consecutiveLoadFailures = 0
                            _adsState.update { it.copy(isInterstitialReady = true) }
                        }

                        override fun onUnityAdsFailedToLoad(
                            placementId: String,
                            error: UnityAds.UnityAdsLoadError,
                            message: String
                        ) {
                            isLoadingInterstitial = false
                            consecutiveLoadFailures++
                            _adsState.update { it.copy(isInterstitialReady = false) }
                            Log.d(TAG, "Interstitial failed to load ($error): $message")
                            if (consecutiveLoadFailures <= 2) {
                                mainHandler.postDelayed({ preloadInterstitial() }, 12_000L)
                            }
                        }
                    }
                )
            }.onFailure { err ->
                isLoadingInterstitial = false
                _adsState.update { it.copy(isInterstitialReady = false) }
                Log.w(TAG, "UnityAds.load exception: ${err.message}")
            }
        }
    }

    /**
     * يعرض الإعلان البيني ذو الواجهة الكاملة [UnityAdsConfig.INTERSTITIAL_PLACEMENT_ID]
     * حصراً عند الإغلاق أو الإيقاف إذا كان جاهزاً فقط، دون تعطيل الخروج أو الإيقاف أبداً
     * عند عدم توفر الإنترنت أو عدم جاهزية الإعلان.
     */
    open fun showInterstitialIfReady(
        activity: Activity?,
        cooldownMs: Long = UnityInterstitialPolicy.DEFAULT_COOLDOWN_MS,
        bypassCooldown: Boolean = false,
        onFinished: (() -> Unit)? = null
    ): Boolean {
        val hasLiveActivity = activity != null && !activity.isFinishing && !activity.isDestroyed
        val sdkReady = _adsState.value.isInitialized && runCatching { UnityAds.isInitialized }.getOrDefault(false)
        val canShow = !isShowingInterstitial && UnityInterstitialPolicy.canShowInterstitial(
            isSdkInitialized = sdkReady,
            isInterstitialReady = _adsState.value.isInterstitialReady,
            isProtectionActive = isProtectionActive,
            hasLiveActivity = hasLiveActivity,
            nowElapsedMs = elapsedClockMs(),
            lastShownElapsedMs = lastShownElapsedMs,
            cooldownMs = cooldownMs,
            bypassCooldown = bypassCooldown
        )

        if (!canShow) {
            if (!_adsState.value.isInterstitialReady) {
                consecutiveLoadFailures = 0
                preloadInterstitial()
            }
            onFinished?.invoke()
            return false
        }

        val targetActivity = activity ?: run {
            onFinished?.invoke()
            return false
        }

        isShowingInterstitial = true
        _adsState.update { it.copy(isInterstitialReady = false) }

        val started = runCatching {
            UnityAds.show(
                targetActivity,
                UnityAdsConfig.INTERSTITIAL_PLACEMENT_ID,
                UnityAdsShowOptions(),
                object : IUnityAdsShowListener {
                    override fun onUnityAdsShowFailure(
                        placementId: String,
                        error: UnityAds.UnityAdsShowError,
                        message: String
                    ) {
                        isShowingInterstitial = false
                        Log.w(TAG, "UnityAds show failed ($error): $message")
                        onFinished?.invoke()
                        preloadInterstitial()
                    }

                    override fun onUnityAdsShowStart(placementId: String) {
                        lastShownElapsedMs = elapsedClockMs()
                    }

                    override fun onUnityAdsShowClick(placementId: String) = Unit

                    override fun onUnityAdsShowComplete(
                        placementId: String,
                        state: UnityAds.UnityAdsShowCompletionState
                    ) {
                        isShowingInterstitial = false
                        lastShownElapsedMs = elapsedClockMs()
                        onFinished?.invoke()
                        preloadInterstitial()
                    }
                }
            )
            true
        }.getOrElse { err ->
            isShowingInterstitial = false
            Log.w(TAG, "UnityAds.show threw: ${err.message}")
            onFinished?.invoke()
            preloadInterstitial()
            false
        }

        return started
    }

    private fun applyPrivacyMetaData(nonPersonalizedOnly: Boolean) {
        if (isRobolectricTestHarness()) return
        runCatching {
            val gdpr = MetaData(appContext)
            gdpr["gdpr.consent"] = !nonPersonalizedOnly
            gdpr.commit()

            val privacy = MetaData(appContext)
            privacy["privacy.consent"] = !nonPersonalizedOnly
            privacy.commit()
        }
    }

    private fun buildStatusText(initialized: Boolean): String {
        if (!initialized) return "جارٍ تهيئة Unity Ads..."
        val modeLabel = if (UnityAdsConfig.TEST_MODE) "وضع الاختبار (Test Mode)" else "وضع الإنتاج"
        return "Unity Ads جاهز ($modeLabel) • إعلان بواجهة كاملة عند الإغلاق أو الإيقاف فقط"
    }

    private fun isRobolectricTestHarness(): Boolean {
        return Build.FINGERPRINT.equals("robolectric", ignoreCase = true) ||
            Build.HARDWARE.equals("robolectric", ignoreCase = true)
    }

    companion object {
        private const val TAG = "UnityAdsManager"
    }
}
