package com.example.ui.auth

import android.app.Activity
import android.app.Application
import android.content.Context
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.auth.auth
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class AuthUiState(
    val isSigningIn: Boolean = false,
    val errorMessage: String? = null,
    val statusMessage: String? = null
)

/**
 * Activity-scoped authentication ViewModel so Credential Manager calls and Firebase
 * credential exchange survive configuration changes / Activity pauses and never drop
 * the authenticated session transition to [AppAuthRoute.HOME].
 */
class AuthViewModel(
    application: Application
) : AndroidViewModel(application) {

    private val appContext = application.applicationContext

    val hasFirebase: Boolean = runCatching {
        if (FirebaseApp.getApps(appContext).isEmpty()) {
            FirebaseApp.initializeApp(appContext)
        }
        FirebaseApp.getApps(appContext).isNotEmpty()
    }.getOrDefault(false)

    private val firebaseAuth: FirebaseAuth? = if (hasFirebase) {
        runCatching { Firebase.auth }.getOrNull()
    } else {
        null
    }

    private val _currentUser = MutableStateFlow<FirebaseUser?>(firebaseAuth?.currentUser)
    val currentUser: StateFlow<FirebaseUser?> = _currentUser.asStateFlow()

    private val _uiState = MutableStateFlow(AuthUiState())
    val uiState: StateFlow<AuthUiState> = _uiState.asStateFlow()

    private var autoSignInAttempted = false
    private var userExplicitlySignedOut = false
    private var autoSignInJob: Job? = null
    private var signInJob: Job? = null

    private val authStateListener = FirebaseAuth.AuthStateListener { auth ->
        val latest = auth.currentUser
        _currentUser.value = latest
        if (latest != null) {
            Log.i(TAG, "AuthStateListener received authenticated user uid=${latest.uid}")
            _uiState.update { it.copy(isSigningIn = false, errorMessage = null, statusMessage = null) }
        }
    }

    init {
        firebaseAuth?.addAuthStateListener(authStateListener)
    }

    fun syncSession() {
        val latest = firebaseAuth?.currentUser
        if (_currentUser.value?.uid != latest?.uid) {
            _currentUser.value = latest
        }
        if (latest != null) {
            _uiState.update { it.copy(isSigningIn = false, errorMessage = null, statusMessage = null) }
        }
    }

    fun attemptAutoSignInOnce(activity: Activity) {
        if (!hasFirebase || autoSignInAttempted || userExplicitlySignedOut) return
        if (activity.isFinishing || activity.isDestroyed) return
        if (_currentUser.value != null || _uiState.value.isSigningIn) return
        autoSignInAttempted = true

        autoSignInJob = viewModelScope.launch {
            val signedIn = runCatching { attemptAutoSignIn(activity) }.getOrDefault(false)
            if (signedIn) {
                val user = firebaseAuth?.currentUser
                if (user != null) {
                    _currentUser.value = user
                    _uiState.update {
                        it.copy(isSigningIn = false, errorMessage = null, statusMessage = null)
                    }
                }
            }
        }
    }

    fun signInWithGoogle(activity: Activity) {
        if (_uiState.value.isSigningIn) return

        val existingUser = firebaseAuth?.currentUser
        if (existingUser != null) {
            _currentUser.value = existingUser
            _uiState.update { it.copy(isSigningIn = false, errorMessage = null, statusMessage = null) }
            return
        }

        userExplicitlySignedOut = false
        autoSignInAttempted = true
        _uiState.value = AuthUiState(isSigningIn = true)

        val pendingAutoJob = autoSignInJob
        autoSignInJob = null
        val previousSignInJob = signInJob

        signInJob = viewModelScope.launch {
            try {
                pendingAutoJob?.cancelAndJoin()
                previousSignInJob?.cancelAndJoin()
                when (val outcome = signInWithGoogleInteractive(activity)) {
                    is GoogleSignInOutcome.Success -> {
                        _currentUser.value = outcome.user
                        _uiState.value = AuthUiState(isSigningIn = false)
                    }

                    is GoogleSignInOutcome.Cancelled -> {
                        val recovered = firebaseAuth?.currentUser
                        if (recovered != null) {
                            _currentUser.value = recovered
                            _uiState.value = AuthUiState(isSigningIn = false)
                        } else {
                            Log.w(
                                TAG,
                                "Interactive sign-in cancelled [stage=${outcome.stage.logName}] [code=${outcome.errorCode}] msg=${outcome.rawMessage}"
                            )
                            _uiState.value = AuthUiState(
                                isSigningIn = false,
                                statusMessage = formatCancelledStatusMessage(outcome)
                            )
                        }
                    }

                    is GoogleSignInOutcome.Error -> {
                        Log.e(
                            TAG,
                            "Interactive sign-in failed [stage=${outcome.stage.logName}] [code=${outcome.errorCode}] msg=${outcome.rawMessage}"
                        )
                        _uiState.value = AuthUiState(
                            isSigningIn = false,
                            errorMessage = outcome.messageAr
                        )
                    }
                }
            } finally {
                if (_uiState.value.isSigningIn) {
                    _uiState.update { it.copy(isSigningIn = false) }
                }
            }
        }
    }

    fun signOut(context: Context) {
        userExplicitlySignedOut = true
        autoSignInAttempted = true
        autoSignInJob?.cancel()
        autoSignInJob = null
        signInJob?.cancel()
        signInJob = null
        _uiState.value = AuthUiState()
        viewModelScope.launch {
            signOutGoogleAccount(context)
            _currentUser.value = null
        }
    }

    override fun onCleared() {
        super.onCleared()
        firebaseAuth?.removeAuthStateListener(authStateListener)
    }

    companion object {
        private const val TAG = "GhaddAuthVM"
    }
}
