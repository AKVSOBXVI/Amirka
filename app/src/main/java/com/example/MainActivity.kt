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
import androidx.compose.runtime.DisposableEffect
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
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.ads.AdMobManager
import com.example.data.FirestoreAccountRepository
import com.example.data.SettingsRepository
import com.example.domain.model.AppSettings
import com.example.domain.model.ThemePreference
import com.example.domain.model.UserAccountProfile
import com.example.ui.GhaddAlBasarApp
import com.example.ui.GhaddSplashOverlay
import com.example.ui.GhaddViewModel
import com.example.ui.auth.AppAuthRoute
import com.example.ui.auth.AuthScreen
import com.example.ui.auth.attemptAutoSignIn
import com.example.ui.auth.resolveAppAuthRoute
import com.example.ui.auth.signOutGoogleAccount
import com.example.ui.theme.GhaddAlBasarTheme
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.auth.auth
import kotlinx.coroutines.CancellationException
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
            val lifecycleOwner = LocalLifecycleOwner.current
            val settingsRepo = remember { SettingsRepository(appContext) }
            val settings by settingsRepo.settingsFlow.collectAsStateWithLifecycle(initialValue = AppSettings())

            val darkTheme = when (settings.themePreference) {
                ThemePreference.SYSTEM -> isSystemInDarkTheme()
                ThemePreference.LIGHT -> false
                ThemePreference.DARK -> true
            }

            val hasFirebase = remember { FirebaseApp.getApps(appContext).isNotEmpty() }
            var currentUser by remember {
                mutableStateOf<FirebaseUser?>(
                    if (hasFirebase) runCatching { Firebase.auth.currentUser }.getOrNull() else null
                )
            }

            // Keep AuthStateListener continuously attached even when Credential Manager / Play Services
            // temporarily pauses or stops MainActivity during Google account selection.
            DisposableEffect(hasFirebase) {
                if (!hasFirebase) {
                    onDispose { }
                } else {
                    val auth = Firebase.auth
                    currentUser = auth.currentUser
                    val listener = FirebaseAuth.AuthStateListener { firebaseAuth ->
                        currentUser = firebaseAuth.currentUser
                    }
                    auth.addAuthStateListener(listener)
                    onDispose { auth.removeAuthStateListener(listener) }
                }
            }

            // Also synchronize persisted Firebase session whenever Activity resumes after external auth UI.
            DisposableEffect(lifecycleOwner, hasFirebase) {
                if (!hasFirebase) {
                    onDispose { }
                } else {
                    val observer = LifecycleEventObserver { _, event ->
                        if (event == Lifecycle.Event.ON_RESUME) {
                            val latestUser = runCatching { Firebase.auth.currentUser }.getOrNull()
                            if (currentUser?.uid != latestUser?.uid) {
                                currentUser = latestUser
                            }
                        }
                    }
                    lifecycleOwner.lifecycle.addObserver(observer)
                    onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
                }
            }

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

            LaunchedEffect(showSplash, hasFirebase) {
                if (!showSplash) {
                    adMobManager.gatherConsentAndInitialize(this@MainActivity)
                    if (hasFirebase && currentUser == null) {
                        launch {
                            val signedIn = runCatching { attemptAutoSignIn(this@MainActivity) }
                                .getOrDefault(false)
                            if (signedIn) {
                                currentUser = runCatching { Firebase.auth.currentUser }.getOrNull()
                            }
                        }
                    }
                }
            }

            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = darkTheme) {
                    Box(modifier = Modifier.fillMaxSize()) {
                        if (mountMainContent) {
                            val user = currentUser
                            when (resolveAppAuthRoute(user?.uid)) {
                                AppAuthRoute.AUTH -> {
                                    AuthScreen(
                                        onAuthSuccess = { signedInUser ->
                                            currentUser = signedInUser
                                        }
                                    )
                                }

                                AppAuthRoute.HOME -> {
                                    val authenticatedUser = user!!
                                    key(authenticatedUser.uid) {
                                        val accountRepository = remember(authenticatedUser.uid) {
                                            FirestoreAccountRepository(appContext)
                                        }
                                        LaunchedEffect(authenticatedUser.uid) {
                                            try {
                                                accountRepository.ensureAccountInitialized(authenticatedUser)
                                            } catch (e: CancellationException) {
                                                throw e
                                            } catch (_: Exception) {
                                                // Missing or offline Firestore profile must never block Home Screen access.
                                            }
                                        }
                                        val fallbackProfile = remember(
                                            authenticatedUser.uid,
                                            authenticatedUser.email,
                                            authenticatedUser.displayName
                                        ) {
                                            UserAccountProfile(
                                                id = authenticatedUser.uid,
                                                userId = authenticatedUser.uid,
                                                email = authenticatedUser.email,
                                                displayName = authenticatedUser.displayName
                                            )
                                        }
                                        val viewModel: GhaddViewModel = viewModel(
                                            key = authenticatedUser.uid,
                                            factory = GhaddViewModel.factory(
                                                application = application,
                                                userId = authenticatedUser.uid,
                                                accountRepository = accountRepository,
                                                adMobManager = adMobManager,
                                                fallbackAccountProfile = fallbackProfile
                                            )
                                        )
                                        GhaddAlBasarApp(
                                            viewModel = viewModel,
                                            windowSizeClass = windowSizeClass,
                                            onSignOut = {
                                                scope.launch {
                                                    signOutGoogleAccount(this@MainActivity)
                                                    currentUser = null
                                                }
                                            },
                                            showSplashInitially = false
                                        )
                                    }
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
