package com.example.ui.auth

import android.content.Context
import android.util.Log
import androidx.credentials.ClearCredentialStateRequest
import androidx.credentials.CredentialManager
import androidx.credentials.CustomCredential
import androidx.credentials.GetCredentialRequest
import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.GetCredentialException
import androidx.credentials.exceptions.NoCredentialException
import com.example.BuildConfig
import com.google.android.libraries.identity.googleid.GetGoogleIdOption
import com.google.android.libraries.identity.googleid.GetSignInWithGoogleOption
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential
import com.google.firebase.Firebase
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.auth.GoogleAuthProvider
import com.google.firebase.auth.auth
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext

private const val AUTH_TAG = "GhaddAuth"

fun com.google.firebase.auth.FirebaseAuth.authStateFlow(): Flow<FirebaseUser?> = callbackFlow {
    val listener = com.google.firebase.auth.FirebaseAuth.AuthStateListener { firebaseAuth ->
        trySend(firebaseAuth.currentUser)
    }
    addAuthStateListener(listener)
    awaitClose { removeAuthStateListener(listener) }
}

sealed interface GoogleSignInOutcome {
    data class Success(val user: FirebaseUser) : GoogleSignInOutcome
    data object Cancelled : GoogleSignInOutcome
    data class Error(val messageAr: String) : GoogleSignInOutcome
}

/**
 * Silent Credential Manager sign-in on startup using [GetGoogleIdOption]
 * with `setFilterByAuthorizedAccounts(true)`.
 */
suspend fun attemptAutoSignIn(context: Context): Boolean {
    if (Firebase.auth.currentUser != null) return true
    val serverClientId = resolveDefaultWebClientId(context) ?: return false

    val credentialManager = CredentialManager.create(context)
    val googleIdOption = GetGoogleIdOption.Builder()
        .setFilterByAuthorizedAccounts(true)
        .setServerClientId(serverClientId)
        .setAutoSelectEnabled(true)
        .build()

    val request = GetCredentialRequest.Builder()
        .addCredentialOption(googleIdOption)
        .build()

    return try {
        val result = credentialManager.getCredential(context = context, request = request)
        val credential = result.credential
        if (credential is CustomCredential &&
            credential.type == GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL
        ) {
            val googleIdTokenCredential = GoogleIdTokenCredential.createFrom(credential.data)
            val firebaseCred = GoogleAuthProvider.getCredential(googleIdTokenCredential.idToken, null)
            Firebase.auth.signInWithCredential(firebaseCred).await()
            true
        } else {
            false
        }
    } catch (e: CancellationException) {
        throw e
    } catch (_: NoCredentialException) {
        false
    } catch (_: GetCredentialException) {
        false
    }
}

/**
 * Interactive Google Sign-In flow triggered by the user tapping the Sign in with Google button.
 */
suspend fun signInWithGoogleInteractive(context: Context): GoogleSignInOutcome {
    val serverClientId = resolveDefaultWebClientId(context)
        ?: return GoogleSignInOutcome.Error("تعذر العثور على إعدادات عميل Google Web. تأكد من إضافة ملف google-services.json الصحيح.")

    val credentialManager = CredentialManager.create(context)
    val signInOption = GetSignInWithGoogleOption.Builder(serverClientId).build()
    val request = GetCredentialRequest.Builder()
        .addCredentialOption(signInOption)
        .build()

    return try {
        val result = credentialManager.getCredential(context = context, request = request)
        val credential = result.credential
        if (credential is CustomCredential &&
            credential.type == GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL
        ) {
            val tokenCredential = GoogleIdTokenCredential.createFrom(credential.data)
            val firebaseCred = GoogleAuthProvider.getCredential(tokenCredential.idToken, null)
            val authResult = Firebase.auth.signInWithCredential(firebaseCred).await()
            val user = authResult.user
            if (user != null) {
                GoogleSignInOutcome.Success(user)
            } else {
                GoogleSignInOutcome.Error("تعذر إتمام تسجيل الدخول بحساب Google.")
            }
        } else {
            GoogleSignInOutcome.Error("نوع بيانات الاعتماد المستلم غير مدعوم.")
        }
    } catch (e: CancellationException) {
        throw e
    } catch (_: GetCredentialCancellationException) {
        GoogleSignInOutcome.Cancelled
    } catch (e: NoCredentialException) {
        Log.w(AUTH_TAG, "No Google credential available on device", e)
        GoogleSignInOutcome.Error("لا يوجد حساب Google متاح أو مهيأ على هذا الجهاز.")
    } catch (e: GetCredentialException) {
        Log.e(AUTH_TAG, "CredentialManager error", e)
        GoogleSignInOutcome.Error("تعذر تسجيل الدخول عبر Google (${e.message ?: "خطأ اتصال"}). تأكد من توفر خدمات Google Play واتصال الإنترنت.")
    } catch (e: Exception) {
        Log.e(AUTH_TAG, "Firebase Google sign-in error", e)
        GoogleSignInOutcome.Error("حدث خطأ أثناء توثيق حساب Google.")
    }
}

/**
 * Signs out of both Firebase Auth and Credential Manager state under NonCancellable.
 */
suspend fun signOutGoogleAccount(context: Context) {
    withContext(NonCancellable) {
        runCatching { Firebase.auth.signOut() }
        runCatching {
            CredentialManager.create(context)
                .clearCredentialState(ClearCredentialStateRequest())
        }
    }
}

@Suppress("DiscouragedApi")
internal fun resolveDefaultWebClientId(context: Context): String? {
    val reflectiveResId = runCatching {
        Class.forName("com.example.R\$string")
            .getField("default_web_client_id")
            .getInt(null)
    }.getOrDefault(0)

    if (reflectiveResId != 0) {
        val value = runCatching { context.getString(reflectiveResId) }
            .getOrNull()
            ?.trim()
            ?.takeIf { it.isNotEmpty() && it.endsWith(".apps.googleusercontent.com") }
        if (value != null) return value
    }

    val candidatePackages = listOfNotNull(
        context.packageName,
        context.applicationContext?.packageName,
        BuildConfig.APPLICATION_ID
    ).distinct()

    for (pkg in candidatePackages) {
        val resId = context.resources.getIdentifier("default_web_client_id", "string", pkg)
        if (resId != 0) {
            val value = runCatching { context.getString(resId) }
                .getOrNull()
                ?.trim()
                ?.takeIf { it.isNotEmpty() && it.endsWith(".apps.googleusercontent.com") }
            if (value != null) return value
        }
    }

    return null
}
