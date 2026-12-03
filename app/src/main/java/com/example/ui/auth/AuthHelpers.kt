package com.example.ui.auth

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.MutableContextWrapper
import android.util.Log
import androidx.credentials.ClearCredentialStateRequest
import androidx.credentials.Credential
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
import com.google.android.libraries.identity.googleid.GoogleIdTokenParsingException
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.auth.FirebaseAuthException
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.auth.GoogleAuthProvider
import com.google.firebase.auth.auth
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

private const val AUTH_TAG = "GhaddAuth"
private val interactiveSignInInProgress = AtomicBoolean(false)

enum class AppAuthRoute {
    AUTH,
    HOME
}

internal fun resolveAppAuthRoute(authenticatedUserId: String?): AppAuthRoute =
    if (authenticatedUserId.isNullOrBlank()) AppAuthRoute.AUTH else AppAuthRoute.HOME

internal tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}

internal fun isUserCancellationMessage(message: String?): Boolean {
    val normalized = message?.trim()?.lowercase().orEmpty()
    if (normalized.isEmpty()) return true
    if (normalized.contains("[") || normalized.contains("developer") || normalized.contains("sha") ||
        normalized.contains("config") || normalized.contains("sync account") ||
        normalized.contains("error") || normalized.contains("16:")
    ) {
        return false
    }
    return normalized.contains("cancel")
}

internal fun extractGoogleIdToken(credential: Credential): String? = when (credential) {
    is GoogleIdTokenCredential -> credential.idToken
    is CustomCredential -> {
        if (credential.type == GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL) {
            GoogleIdTokenCredential.createFrom(credential.data).idToken
        } else {
            null
        }
    }
    else -> null
}

fun com.google.firebase.auth.FirebaseAuth.authStateFlow(): Flow<FirebaseUser?> = callbackFlow {
    trySend(currentUser)
    val listener = com.google.firebase.auth.FirebaseAuth.AuthStateListener { firebaseAuth ->
        trySend(firebaseAuth.currentUser)
    }
    addAuthStateListener(listener)
    awaitClose { removeAuthStateListener(listener) }
}.distinctUntilChanged { old, new -> old?.uid == new?.uid }

sealed interface GoogleSignInOutcome {
    data class Success(val user: FirebaseUser) : GoogleSignInOutcome
    data object Cancelled : GoogleSignInOutcome
    data class Error(val messageAr: String) : GoogleSignInOutcome
}

private fun ensureFirebaseInitialized(context: Context): Boolean = runCatching {
    val appCtx = context.applicationContext ?: context
    if (FirebaseApp.getApps(appCtx).isEmpty()) {
        FirebaseApp.initializeApp(appCtx)
    }
    FirebaseApp.getApps(appCtx).isNotEmpty()
}.getOrDefault(false)

/**
 * Silent Credential Manager sign-in on startup using [GetGoogleIdOption]
 * with `setFilterByAuthorizedAccounts(true)`.
 */
suspend fun attemptAutoSignIn(context: Context): Boolean {
    if (!ensureFirebaseInitialized(context)) return false
    if (Firebase.auth.currentUser != null) return true
    if (interactiveSignInInProgress.get()) return false
    val serverClientId = resolveDefaultWebClientId(context) ?: return false

    val activityOrContext = context.findActivity() ?: context
    val credentialContext = MutableContextWrapper(activityOrContext)
    val credentialManager = CredentialManager.create(credentialContext)
    val googleIdOption = GetGoogleIdOption.Builder()
        .setFilterByAuthorizedAccounts(true)
        .setServerClientId(serverClientId)
        .setAutoSelectEnabled(true)
        .build()

    val request = GetCredentialRequest.Builder()
        .addCredentialOption(googleIdOption)
        .build()

    return try {
        val result = credentialManager.getCredential(context = credentialContext, request = request)
        val idToken = extractGoogleIdToken(result.credential) ?: return false
        val firebaseCred = GoogleAuthProvider.getCredential(idToken, null)
        withContext(NonCancellable) {
            val authResult = Firebase.auth.signInWithCredential(firebaseCred).await()
            (authResult.user ?: Firebase.auth.currentUser) != null
        }
    } catch (e: CancellationException) {
        throw e
    } catch (_: NoCredentialException) {
        false
    } catch (e: GetCredentialException) {
        Log.w(AUTH_TAG, "Silent auto sign-in skipped: ${e.message}")
        false
    } catch (e: Exception) {
        Log.w(AUTH_TAG, "Silent auto sign-in failed: ${e.message}")
        false
    }
}

/**
 * Interactive Google Sign-In flow triggered by the user tapping the Sign in with Google button.
 */
suspend fun signInWithGoogleInteractive(context: Context): GoogleSignInOutcome {
    if (!ensureFirebaseInitialized(context)) {
        return GoogleSignInOutcome.Error("تعذر تهيئة Firebase Authentication في هذه النسخة.")
    }

    Firebase.auth.currentUser?.let { existingUser ->
        return GoogleSignInOutcome.Success(existingUser)
    }

    val serverClientId = resolveDefaultWebClientId(context)
        ?: return GoogleSignInOutcome.Error("تعذر العثور على إعدادات عميل Google Web. تأكد من إضافة ملف google-services.json الصحيح.")

    val activityOrContext = context.findActivity() ?: context
    val credentialContext = MutableContextWrapper(activityOrContext)
    val credentialManager = CredentialManager.create(credentialContext)
    val signInOption = GetSignInWithGoogleOption.Builder(serverClientId).build()
    val request = GetCredentialRequest.Builder()
        .addCredentialOption(signInOption)
        .build()

    interactiveSignInInProgress.set(true)
    return try {
        val result = credentialManager.getCredential(context = credentialContext, request = request)
        val idToken = extractGoogleIdToken(result.credential)
        if (idToken.isNullOrBlank()) {
            GoogleSignInOutcome.Error("نوع بيانات الاعتماد المستلم غير مدعوم.")
        } else {
            val firebaseCred = GoogleAuthProvider.getCredential(idToken, null)
            val user = withContext(NonCancellable) {
                val authResult = Firebase.auth.signInWithCredential(firebaseCred).await()
                authResult.user ?: Firebase.auth.currentUser
            }
            if (user != null) {
                GoogleSignInOutcome.Success(user)
            } else {
                GoogleSignInOutcome.Error("تعذر إتمام تسجيل الدخول بحساب Google.")
            }
        }
    } catch (e: CancellationException) {
        throw e
    } catch (e: GoogleIdTokenParsingException) {
        Log.e(AUTH_TAG, "Invalid Google ID token received", e)
        GoogleSignInOutcome.Error("تعذر قراءة رمز التحقق من Google. حاول مرة أخرى.")
    } catch (e: GetCredentialCancellationException) {
        Log.w(AUTH_TAG, "Google Sign-In flow cancelled or dismissed: ${e.message}", e)
        Firebase.auth.currentUser?.let { existingUser ->
            GoogleSignInOutcome.Success(existingUser)
        } ?: if (isUserCancellationMessage(e.message)) {
            GoogleSignInOutcome.Cancelled
        } else {
            GoogleSignInOutcome.Error(
                "تعذر إتمام التوثيق عبر خدمات Google Play (${e.message}). تأكد من تطابق بصمة التطبيق SHA-1 في Firebase وإعدادات حساب Google."
            )
        }
    } catch (e: NoCredentialException) {
        Log.w(AUTH_TAG, "No Google credential available on device", e)
        GoogleSignInOutcome.Error("لا يوجد حساب Google متاح أو مهيأ على هذا الجهاز.")
    } catch (e: GetCredentialException) {
        Log.e(AUTH_TAG, "CredentialManager error", e)
        GoogleSignInOutcome.Error("تعذر تسجيل الدخول عبر Google (${e.message ?: "خطأ اتصال"}). تأكد من توفر خدمات Google Play واتصال الإنترنت.")
    } catch (e: FirebaseAuthException) {
        Log.e(AUTH_TAG, "FirebaseAuth error (${e.errorCode}): ${e.message}", e)
        GoogleSignInOutcome.Error("تعذر توثيق حساب Google مع Firebase (${e.errorCode}).")
    } catch (e: Exception) {
        Log.e(AUTH_TAG, "Firebase Google sign-in error", e)
        GoogleSignInOutcome.Error("حدث خطأ أثناء توثيق حساب Google: ${e.localizedMessage ?: "خطأ غير متوقع"}")
    } finally {
        interactiveSignInInProgress.set(false)
    }
}

/**
 * Signs out of both Firebase Auth and Credential Manager state under NonCancellable.
 */
suspend fun signOutGoogleAccount(context: Context) {
    withContext(NonCancellable) {
        runCatching { Firebase.auth.signOut() }
        runCatching {
            CredentialManager.create(context.applicationContext)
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
