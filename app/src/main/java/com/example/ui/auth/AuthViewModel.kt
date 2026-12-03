package com.example.ui.auth

import android.app.Activity
import android.app.Application
import android.content.Context
import androidx.lifecycle.AndroidViewModel
import com.google.firebase.auth.FirebaseUser
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

data class AuthUiState(
    val isSigningIn: Boolean = false,
    val errorMessage: String? = null,
    val statusMessage: String? = null
)

/**
 * AuthViewModel configured for direct home access without Google Sign-In,
 * AutoSignIn, or Credential Manager prompts.
 */
class AuthViewModel(
    application: Application
) : AndroidViewModel(application) {

    val isAuthRequired: Boolean = false

    private val _currentRoute = MutableStateFlow(AppAuthRoute.HOME)
    val currentRoute: StateFlow<AppAuthRoute> = _currentRoute.asStateFlow()

    private val _currentUser = MutableStateFlow<FirebaseUser?>(null)
    val currentUser: StateFlow<FirebaseUser?> = _currentUser.asStateFlow()

    private val _uiState = MutableStateFlow(AuthUiState())
    val uiState: StateFlow<AuthUiState> = _uiState.asStateFlow()

    fun syncSession() {
        _currentRoute.value = AppAuthRoute.HOME
        _uiState.value = AuthUiState()
    }

    @Suppress("UNUSED_PARAMETER")
    fun attemptAutoSignInOnce(activity: Activity) {
        // Disabled: the app enters directly into the Home screen without Google Sign-In.
    }

    @Suppress("UNUSED_PARAMETER")
    fun signInWithGoogle(activity: Activity) {
        _currentRoute.value = AppAuthRoute.HOME
        _uiState.value = AuthUiState()
    }

    @Suppress("UNUSED_PARAMETER")
    fun signOut(context: Context) {
        _currentRoute.value = AppAuthRoute.HOME
        _uiState.value = AuthUiState()
    }
}
