package com.example

import android.graphics.Color as AndroidColor
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.windowsizeclass.ExperimentalMaterial3WindowSizeClassApi
import androidx.compose.material3.windowsizeclass.calculateWindowSizeClass
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.unit.LayoutDirection
import androidx.core.view.WindowCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.ads.AdMobManager
import com.example.ads.UnityAdsManager
import com.example.ai.PersonDetectorEngine
import com.example.data.LocalAccountRepository
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.ThemePreference
import com.example.ui.GhaddAlBasarApp
import com.example.ui.GhaddSplashOverlay
import com.example.ui.GhaddViewModel
import com.example.ui.auth.AuthViewModel
import com.example.ui.theme.GhaddAlBasarTheme

class MainActivity : ComponentActivity() {

    @OptIn(ExperimentalMaterial3WindowSizeClassApi::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(applicationContext)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT)
        )
        setContent {
            val windowSizeClass = calculateWindowSizeClass(this)
            val appContext = applicationContext
            val settingsRepo = remember { SettingsRepository(appContext) }
            val settings by settingsRepo.settingsFlow.collectAsStateWithLifecycle(initialValue = AppSettings())

            val darkTheme = when (settings.themePreference) {
                ThemePreference.SYSTEM -> isSystemInDarkTheme()
                ThemePreference.LIGHT -> false
                ThemePreference.DARK -> true
            }

            // Retain AuthViewModel disabled so no AutoSignIn / CredentialManager flow runs on launch.
            @Suppress("UNUSED_VARIABLE")
            val authViewModel: AuthViewModel = viewModel()

            var showSplash by rememberSaveable { mutableStateOf(true) }
            var mountMainContent by remember { mutableStateOf(!showSplash) }
            val adMobManager = remember { AdMobManager(appContext) }
            val unityAdsManager = remember { UnityAdsManager(appContext) }

            LaunchedEffect(darkTheme) {
                val controller = WindowCompat.getInsetsController(window, window.decorView)
                controller.isAppearanceLightStatusBars = !darkTheme
                controller.isAppearanceLightNavigationBars = !darkTheme
            }

            LaunchedEffect(Unit) {
                unityAdsManager.initialize()
                if (!mountMainContent) {
                    withFrameNanos { }
                    kotlinx.coroutines.delay(80L)
                    mountMainContent = true
                }
            }

            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = darkTheme) {
                    Box(modifier = Modifier.fillMaxSize()) {
                        if (mountMainContent) {
                            val localRepository = remember { LocalAccountRepository() }
                            val localProfile = remember { LocalAccountRepository.defaultProfile() }
                            val viewModel: GhaddViewModel = viewModel(
                                key = LocalAccountRepository.LOCAL_USER_ID,
                                factory = GhaddViewModel.factory(
                                    application = application,
                                    userId = LocalAccountRepository.LOCAL_USER_ID,
                                    accountRepository = localRepository,
                                    adMobManager = adMobManager,
                                    unityAdsManager = unityAdsManager,
                                    fallbackAccountProfile = localProfile
                                )
                            )
                            GhaddAlBasarApp(
                                viewModel = viewModel,
                                windowSizeClass = windowSizeClass,
                                onSignOut = null,
                                showSplashInitially = false
                            )
                        }

                        AnimatedVisibility(
                            visible = showSplash,
                            exit = fadeOut(
                                animationSpec = tween(durationMillis = 300, easing = FastOutSlowInEasing)
                            )
                        ) {
                            GhaddSplashOverlay(
                                onFinish = { showSplash = false }
                            )
                        }
                    }
                }
            }
        }
    }
}
