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
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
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
import com.example.data.FirestoreAccountRepository
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.ThemePreference
import com.example.ui.GhaddAlBasarApp
import com.example.ui.GhaddSplashOverlay
import com.example.ui.GhaddViewModel
import com.example.ui.auth.AuthScreen
import com.example.ui.auth.attemptAutoSignIn
import com.example.ui.auth.authStateFlow
import com.example.ui.auth.signOutGoogleAccount
import com.example.ui.theme.GhaddAlBasarTheme
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.auth.auth
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {

    @OptIn(ExperimentalMaterial3WindowSizeClassApi::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (FirebaseApp.getApps(applicationContext).isEmpty()) {
            runCatching { FirebaseApp.initializeApp(applicationContext) }
        }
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

            val hasFirebase = FirebaseApp.getApps(appContext).isNotEmpty()
            val currentUser by remember(hasFirebase) {
                if (hasFirebase) Firebase.auth.authStateFlow() else flowOf(null)
            }.collectAsStateWithLifecycle(
                initialValue = if (hasFirebase) runCatching { Firebase.auth.currentUser }.getOrNull() else null
            )
            var showSplash by rememberSaveable { mutableStateOf(true) }
            var mountMainContent by remember { mutableStateOf(!showSplash) }
            val adMobManager = remember { AdMobManager(appContext) }
            val scope = rememberCoroutineScope()

            LaunchedEffect(darkTheme) {
                val controller = WindowCompat.getInsetsController(window, window.decorView)
                controller.isAppearanceLightStatusBars = !darkTheme
                controller.isAppearanceLightNavigationBars = !darkTheme
            }

            LaunchedEffect(Unit) {
                if (!mountMainContent) {
                    withFrameNanos { }
                    kotlinx.coroutines.delay(80L)
                    mountMainContent = true
                }
            }

            LaunchedEffect(showSplash) {
                if (!showSplash) {
                    runCatching { attemptAutoSignIn(this@MainActivity) }
                    adMobManager.gatherConsentAndInitialize(this@MainActivity)
                }
            }

            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = darkTheme) {
                    Box(modifier = Modifier.fillMaxSize()) {
                        if (mountMainContent) {
                            val user = currentUser
                            if (user == null) {
                                AuthScreen()
                            } else {
                                key(user.uid) {
                                    val accountRepository = remember(user.uid) {
                                        FirestoreAccountRepository(appContext)
                                    }
                                    LaunchedEffect(user.uid) {
                                        runCatching {
                                            accountRepository.ensureAccountInitialized(user)
                                        }
                                    }
                                    val viewModel: GhaddViewModel = viewModel(
                                        key = user.uid,
                                        factory = GhaddViewModel.factory(
                                            application = application,
                                            userId = user.uid,
                                            accountRepository = accountRepository,
                                            adMobManager = adMobManager
                                        )
                                    )
                                    GhaddAlBasarApp(
                                        viewModel = viewModel,
                                        windowSizeClass = windowSizeClass,
                                        onSignOut = {
                                            scope.launch {
                                                signOutGoogleAccount(this@MainActivity)
                                            }
                                        },
                                        showSplashInitially = false
                                    )
                                }
                            }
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
