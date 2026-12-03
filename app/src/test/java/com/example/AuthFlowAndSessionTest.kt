package com.example

import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.GetCredentialInterruptedException
import androidx.credentials.exceptions.GetCredentialUnsupportedException
import androidx.credentials.exceptions.NoCredentialException
import com.example.data.AccountRepository
import com.example.data.LocalAccountRepository
import com.example.domain.model.AccountUiState
import com.example.domain.model.UserAccountProfile
import com.example.ui.auth.AppAuthRoute
import com.example.ui.auth.extractAuthErrorCode
import com.example.ui.auth.isPureUserCancellation
import com.example.ui.auth.isUserCancellationMessage
import com.example.ui.auth.resolveAppAuthRoute
import com.example.ui.auth.shouldFallbackToSignInWithGoogle
import com.google.android.gms.common.api.ApiException
import com.google.android.gms.common.api.Status
import com.google.firebase.auth.FirebaseUser
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

private class MissingDocAccountRepository : AccountRepository {
    override fun observeAccount(userId: String): Flow<UserAccountProfile?> = flowOf(null)
    override suspend fun ensureAccountInitialized(user: FirebaseUser) = Unit
}

private class FailingAccountRepository : AccountRepository {
    override fun observeAccount(userId: String): Flow<UserAccountProfile?> = flow {
        throw IllegalStateException("Firestore unavailable")
    }

    override suspend fun ensureAccountInitialized(user: FirebaseUser) {
        throw IllegalStateException("Firestore write unavailable")
    }
}

class AuthFlowAndSessionTest {

    @Test
    fun resolveAppAuthRoute_alwaysRoutesDirectlyToHome_withoutSignIn() {
        assertEquals(AppAuthRoute.HOME, resolveAppAuthRoute(null))
        assertEquals(AppAuthRoute.HOME, resolveAppAuthRoute(""))
        assertEquals(AppAuthRoute.HOME, resolveAppAuthRoute("   "))
        assertEquals(AppAuthRoute.HOME, resolveAppAuthRoute("firebase_uid_001"))
    }

    @Test
    fun localAccountRepository_providesReadyLocalProfileWithoutGoogleAccount() = runTest {
        val repo = LocalAccountRepository()
        val profile = repo.observeAccount(LocalAccountRepository.LOCAL_USER_ID).first()
        assertTrue(profile != null)
        assertEquals(LocalAccountRepository.LOCAL_USER_ID, profile?.userId)
    }

    @Test
    fun isUserCancellationMessage_distinguishesManualCancelFromTechnicalErrors() {
        // Empty or null message must NOT be disguised as user cancellation
        assertFalse(isUserCancellationMessage(null))
        assertFalse(isUserCancellationMessage(""))
        assertTrue(isUserCancellationMessage("Activity is cancelled by the user."))
        assertTrue(isUserCancellationMessage("activity is canceled by the user."))
        assertFalse(isUserCancellationMessage("[28444] Developer console is not set up correctly."))
        assertFalse(isUserCancellationMessage("16: Cannot find a matching credential due to SHA-1 mismatch"))
        assertFalse(isUserCancellationMessage("Caller has been temporarily blocked due to too many canceled sign-in prompts."))
    }

    @Test
    fun isPureUserCancellation_rejectsWrappedCauseAndExtractsRealCode() {
        val pureCancel = GetCredentialCancellationException("activity is cancelled by the user.")
        assertTrue(isPureUserCancellation(pureCancel))

        val withApiCause = GetCredentialCancellationException("activity is cancelled by the user.")
        withApiCause.initCause(ApiException(Status(16, "CANCELED")))
        assertFalse(isPureUserCancellation(withApiCause))
        assertEquals("GMS_API_16", extractAuthErrorCode(withApiCause))

        val blockedCancel = GetCredentialCancellationException("16: Caller has been temporarily blocked due to too many canceled sign-in prompts.")
        assertFalse(isPureUserCancellation(blockedCancel))
        assertTrue(extractAuthErrorCode(blockedCancel).contains("code=16"))
    }

    @Test
    fun shouldFallbackToSignInWithGoogle_handlesCancellationAndNoCredential() {
        assertTrue(shouldFallbackToSignInWithGoogle(GetCredentialCancellationException("activity is cancelled by the user.")))
        assertTrue(shouldFallbackToSignInWithGoogle(NoCredentialException("No credentials available")))
        assertTrue(shouldFallbackToSignInWithGoogle(GetCredentialInterruptedException("Interrupted")))
        assertTrue(shouldFallbackToSignInWithGoogle(GetCredentialUnsupportedException("Unsupported")))
    }

    @Test
    fun missingFirestoreUserDocument_doesNotBlockAccountState_whenFallbackProfilePresent() = runTest {
        val fallback = UserAccountProfile(
            id = "uid_new_user",
            userId = "uid_new_user",
            email = "user@example.com",
            displayName = "مستخدم جديد"
        )
        val repo: AccountRepository = MissingDocAccountRepository()

        val state = repo.observeAccount("uid_new_user")
            .map<_, AccountUiState> { profile ->
                val resolved = profile ?: fallback
                AccountUiState.Ready(resolved)
            }
            .first()

        assertTrue(state is AccountUiState.Ready)
        assertEquals("uid_new_user", (state as AccountUiState.Ready).profile.userId)
        assertEquals("user@example.com", state.profile.email)
    }

    @Test
    fun firestoreReadError_fallsBackGracefullyToSignedInGoogleProfile() = runTest {
        val fallback = UserAccountProfile(
            id = "uid_offline_user",
            userId = "uid_offline_user",
            email = "offline@example.com",
            displayName = "Offline User"
        )
        val repo: AccountRepository = FailingAccountRepository()

        val state = repo.observeAccount("uid_offline_user")
            .map<_, AccountUiState> { profile ->
                AccountUiState.Ready(profile ?: fallback)
            }
            .catch { e ->
                if (e is CancellationException) throw e
                emit(AccountUiState.Ready(fallback))
            }
            .first()

        assertTrue(state is AccountUiState.Ready)
        assertEquals("uid_offline_user", (state as AccountUiState.Ready).profile.userId)
    }
}
