package com.example.ui.auth

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.util.Log
import androidx.credentials.ClearCredentialStateRequest
import androidx.credentials.Credential
import androidx.credentials.CredentialManager
import androidx.credentials.CustomCredential
import androidx.credentials.GetCredentialRequest
import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.GetCredentialException
import androidx.credentials.exceptions.GetCredentialInterruptedException
import androidx.credentials.exceptions.GetCredentialUnsupportedException
import androidx.credentials.exceptions.NoCredentialException
import com.example.BuildConfig
import com.example.R
import com.google.android.gms.common.api.ApiException
import com.google.android.libraries.identity.googleid.GetGoogleIdOption
import com.google.android.libraries.identity.googleid.GetSignInWithGoogleOption
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential
import com.google.android.libraries.identity.googleid.GoogleIdTokenParsingException
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.FirebaseException
import com.google.firebase.auth.FirebaseAuthException
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.auth.GoogleAuthProvider
import com.google.firebase.auth.auth
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.isActive
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

private const val AUTH_TAG = "GhaddAuth"
private val interactiveSignInInProgress = AtomicBoolean(false)

enum class AppAuthRoute {
    AUTH,
    HOME
}

enum class AuthStage(val labelAr: String, val logName: String) {
    FIREBASE_INIT("تهيئة Firebase Auth", "FIREBASE_INIT"),
    CLIENT_CONFIG("قراءة معرّف Google Web Client", "CLIENT_CONFIG"),
    OPEN_CREDENTIAL_SHEET("فتح نافذة اختيار حساب Google واستلام بيانات الاعتماد", "OPEN_CREDENTIAL_SHEET"),
    EXTRACT_ID_TOKEN("استلام رمز Google ID Token", "EXTRACT_ID_TOKEN"),
    FIREBASE_AUTH("التوثيق عبر Firebase Auth", "FIREBASE_AUTH")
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
    if (normalized.isEmpty()) return false
    val nonCancelIndicators = listOf(
        "[", "]", "16:", "10:", "7:", "8:", "12500", "12501", "12502", "28444",
        "developer", "sha", "config", "sync", "blocked", "reauth", "token",
        "credential", "timeout", "network", "internal", "failed", "error",
        "denied", "invalid", "missing", "unsupported", "interrupted", "play services"
    )
    if (nonCancelIndicators.any { normalized.contains(it) }) {
        return false
    }
    return normalized.contains("activity is cancelled by the user") ||
        normalized.contains("activity is canceled by the user") ||
        normalized.contains("canceled by the user") ||
        normalized.contains("cancelled by the user") ||
        normalized.contains("user canceled") ||
        normalized.contains("user cancelled") ||
        normalized == "canceled" ||
        normalized == "cancelled"
}

internal fun isPureUserCancellation(exception: GetCredentialCancellationException): Boolean {
    if (exception.cause != null) return false
    return isUserCancellationMessage(exception.message)
}

internal fun extractAuthErrorCode(throwable: Throwable): String {
    val causeChain = generateSequence(throwable) { it.cause }.toList()
    causeChain.filterIsInstance<FirebaseAuthException>().firstOrNull()?.let { authEx ->
        return authEx.errorCode
    }
    causeChain.filterIsInstance<ApiException>().firstOrNull()?.let { apiEx ->
        return "GMS_API_${apiEx.statusCode}"
    }
    if (throwable is GetCredentialException) {
        val statusCodeMatch = Regex("""(?:^|\b)(\d{1,5})(?:\s*:|\])""").find(throwable.message.orEmpty())
        val shortType = throwable.type.substringAfterLast('.')
        return if (statusCodeMatch != null) {
            "$shortType (code=${statusCodeMatch.groupValues[1]})"
        } else {
            shortType
        }
    }
    return throwable::class.java.simpleName
}

internal fun formatCancelledStatusMessage(outcome: GoogleSignInOutcome.Cancelled): String = buildString {
    append("تم إغلاق نافذة اختيار حساب Google قبل إتمام الدخول. اضغط على الزر للمحاولة مرة أخرى.")
    append("\nالمرحلة: ").append(outcome.stage.labelAr)
    append("\nالرمز: ").append(outcome.errorCode)
    outcome.rawMessage?.takeIf { it.isNotBlank() }?.let { msg ->
        append("\nالتفاصيل: ").append(msg)
    }
}

private fun formatDetailedErrorMessage(
    summaryAr: String,
    stage: AuthStage,
    errorCode: String,
    rawMessage: String?
): String = buildString {
    append(summaryAr)
    append("\nالمرحلة: ").append(stage.labelAr)
    append("\nرمز الخطأ: ").append(errorCode)
    rawMessage?.takeIf { it.isNotBlank() }?.let { msg ->
        append("\nالتفاصيل: ").append(msg)
    }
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
    data class Cancelled(
        val stage: AuthStage,
        val errorCode: String,
        val rawMessage: String?
    ) : GoogleSignInOutcome
    data class Error(
        val stage: AuthStage,
        val errorCode: String,
        val rawMessage: String?,
        val messageAr: String
    ) : GoogleSignInOutcome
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
    val activity = context.findActivity() ?: return false
    if (activity.isFinishing || activity.isDestroyed) return false
    val serverClientId = resolveDefaultWebClientId(context) ?: return false

    val credentialManager = CredentialManager.create(activity)
    val googleIdOption = GetGoogleIdOption.Builder()
        .setFilterByAuthorizedAccounts(true)
        .setServerClientId(serverClientId)
        .setAutoSelectEnabled(true)
        .build()

    val request = GetCredentialRequest.Builder()
        .addCredentialOption(googleIdOption)
        .build()

    var currentStage = AuthStage.OPEN_CREDENTIAL_SHEET
    return try {
        val result = credentialManager.getCredential(context = activity, request = request)
        currentStage = AuthStage.EXTRACT_ID_TOKEN
        val idToken = extractGoogleIdToken(result.credential) ?: return false
        currentStage = AuthStage.FIREBASE_AUTH
        val firebaseCred = GoogleAuthProvider.getCredential(idToken, null)
        withContext(NonCancellable) {
            val authResult = Firebase.auth.signInWithCredential(firebaseCred).await()
            (authResult.user ?: Firebase.auth.currentUser) != null
        }
    } catch (e: CancellationException) {
        if (!currentCoroutineContext().isActive) throw e
        Log.w(
            AUTH_TAG,
            "Silent auto sign-in cancelled by SDK [stage=${currentStage.logName}] [type=${e::class.java.name}]: ${e.message}",
            e
        )
        false
    } catch (_: NoCredentialException) {
        false
    } catch (e: GetCredentialException) {
        Log.w(
            AUTH_TAG,
            "Silent auto sign-in skipped [stage=${currentStage.logName}] [code=${extractAuthErrorCode(e)}]: ${e.message}"
        )
        false
    } catch (e: Exception) {
        Log.w(
            AUTH_TAG,
            "Silent auto sign-in failed [stage=${currentStage.logName}] [code=${extractAuthErrorCode(e)}]: ${e.message}",
            e
        )
        false
    }
}

/**
 * Interactive Google Sign-In flow triggered by the user tapping the Sign in with Google button.
 * Keeps strictly one credential option per [GetCredentialRequest], starting with
 * [GetGoogleIdOption] (`filterByAuthorizedAccounts = false`) and falling back to
 * [GetSignInWithGoogleOption] if [GetGoogleIdOption] fails with cancellation/no-credential/interruption.
 */
suspend fun signInWithGoogleInteractive(context: Context): GoogleSignInOutcome {
    var currentStage = AuthStage.FIREBASE_INIT
    if (!ensureFirebaseInitialized(context)) {
        val msg = formatDetailedErrorMessage(
            summaryAr = "تعذر تهيئة Firebase Authentication في هذه النسخة.",
            stage = currentStage,
            errorCode = "FIREBASE_INIT_FAILED",
            rawMessage = "FirebaseApp.initializeApp returned empty app list"
        )
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [code=FIREBASE_INIT_FAILED] $msg")
        return GoogleSignInOutcome.Error(currentStage, "FIREBASE_INIT_FAILED", null, msg)
    }

    Firebase.auth.currentUser?.let { existingUser ->
        return GoogleSignInOutcome.Success(existingUser)
    }

    currentStage = AuthStage.CLIENT_CONFIG
    val serverClientId = resolveDefaultWebClientId(context)
    if (serverClientId == null) {
        val msg = formatDetailedErrorMessage(
            summaryAr = "تعذر العثور على إعدادات عميل Google Web. تأكد من إضافة ملف google-services.json الصحيح.",
            stage = currentStage,
            errorCode = "MISSING_DEFAULT_WEB_CLIENT_ID",
            rawMessage = "R.string.default_web_client_id could not be resolved"
        )
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [code=MISSING_DEFAULT_WEB_CLIENT_ID] $msg")
        return GoogleSignInOutcome.Error(currentStage, "MISSING_DEFAULT_WEB_CLIENT_ID", null, msg)
    }

    currentStage = AuthStage.OPEN_CREDENTIAL_SHEET
    val activity = context.findActivity()
    if (activity == null || activity.isFinishing || activity.isDestroyed) {
        val raw = "activity=$activity finishing=${activity?.isFinishing} destroyed=${activity?.isDestroyed}"
        val msg = formatDetailedErrorMessage(
            summaryAr = "تعذر بدء نافذة تسجيل الدخول من السياق الحالي. أعد فتح التطبيق وحاول مرة أخرى.",
            stage = currentStage,
            errorCode = "INVALID_ACTIVITY_CONTEXT",
            rawMessage = raw
        )
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [code=INVALID_ACTIVITY_CONTEXT] $raw")
        return GoogleSignInOutcome.Error(currentStage, "INVALID_ACTIVITY_CONTEXT", raw, msg)
    }

    val credentialManager = CredentialManager.create(activity)
    val primaryGoogleIdOption = GetGoogleIdOption.Builder()
        .setFilterByAuthorizedAccounts(false)
        .setServerClientId(serverClientId)
        .setAutoSelectEnabled(false)
        .build()
    val primaryRequest = GetCredentialRequest.Builder()
        .addCredentialOption(primaryGoogleIdOption)
        .build()

    interactiveSignInInProgress.set(true)
    return try {
        val result = try {
            Log.i(AUTH_TAG, "[stage=${currentStage.logName}] Launching GetGoogleIdOption (filterByAuthorizedAccounts=false) via CredentialManager with Activity=${activity::class.java.simpleName}")
            credentialManager.getCredential(context = activity, request = primaryRequest)
        } catch (primaryEx: GetCredentialException) {
            if (shouldFallbackToSignInWithGoogle(primaryEx)) {
                val primaryCode = extractAuthErrorCode(primaryEx)
                Log.w(
                    AUTH_TAG,
                    "[stage=${currentStage.logName}] Primary GetGoogleIdOption failed [type=${primaryEx::class.java.name}] [code=$primaryCode] msg=${primaryEx.message}; falling back to GetSignInWithGoogleOption",
                    primaryEx
                )
                val fallbackSignInOption = GetSignInWithGoogleOption.Builder(serverClientId).build()
                val fallbackRequest = GetCredentialRequest.Builder()
                    .addCredentialOption(fallbackSignInOption)
                    .build()
                credentialManager.getCredential(context = activity, request = fallbackRequest)
            } else {
                throw primaryEx
            }
        }

        currentStage = AuthStage.EXTRACT_ID_TOKEN
        Log.i(AUTH_TAG, "[stage=${currentStage.logName}] Credential received type=${result.credential.type}")
        val idToken = extractGoogleIdToken(result.credential)
        if (idToken.isNullOrBlank()) {
            val raw = "Unexpected credential class=${result.credential::class.java.name}, type=${result.credential.type}"
            Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [code=UNSUPPORTED_CREDENTIAL] $raw")
            GoogleSignInOutcome.Error(
                stage = currentStage,
                errorCode = "UNSUPPORTED_CREDENTIAL",
                rawMessage = raw,
                messageAr = formatDetailedErrorMessage(
                    summaryAr = "نوع بيانات الاعتماد المستلم غير مدعوم.",
                    stage = currentStage,
                    errorCode = "UNSUPPORTED_CREDENTIAL",
                    rawMessage = raw
                )
            )
        } else {
            currentStage = AuthStage.FIREBASE_AUTH
            Log.i(AUTH_TAG, "[stage=${currentStage.logName}] Google ID token extracted; signing into Firebase Auth")
            val firebaseCred = GoogleAuthProvider.getCredential(idToken, null)
            val user = withContext(NonCancellable) {
                val authResult = Firebase.auth.signInWithCredential(firebaseCred).await()
                authResult.user ?: Firebase.auth.currentUser
            }
            if (user != null) {
                Log.i(AUTH_TAG, "[stage=${currentStage.logName}] Firebase signInWithCredential succeeded uid=${user.uid}")
                GoogleSignInOutcome.Success(user)
            } else {
                val raw = "FirebaseAuth returned null user after signInWithCredential"
                Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [code=FIREBASE_NULL_USER] $raw")
                GoogleSignInOutcome.Error(
                    stage = currentStage,
                    errorCode = "FIREBASE_NULL_USER",
                    rawMessage = raw,
                    messageAr = formatDetailedErrorMessage(
                        summaryAr = "تعذر إتمام تسجيل الدخول بحساب Google.",
                        stage = currentStage,
                        errorCode = "FIREBASE_NULL_USER",
                        rawMessage = raw
                    )
                )
            }
        }
    } catch (e: CancellationException) {
        if (!currentCoroutineContext().isActive) {
            Log.w(AUTH_TAG, "[stage=${currentStage.logName}] Sign-in coroutine cancelled by caller", e)
            throw e
        }
        val code = extractAuthErrorCode(e)
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [code=$code] SDK/Task cancelled: ${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "توقفت عملية التوثيق بسبب إلغاء مهمة الاتصال بخدمات Google أو Firebase.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } catch (e: GoogleIdTokenParsingException) {
        val code = extractAuthErrorCode(e)
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [code=$code] Invalid Google ID token: ${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "تعذر قراءة رمز التحقق من Google.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } catch (e: GetCredentialCancellationException) {
        val code = extractAuthErrorCode(e)
        Log.w(
            AUTH_TAG,
            "[stage=${currentStage.logName}] [type=${e::class.java.name}] [credType=${e.type}] [code=$code] fullMessage=${e.message}",
            e
        )
        val recoveredUser = Firebase.auth.currentUser
        if (recoveredUser != null) {
            GoogleSignInOutcome.Success(recoveredUser)
        } else if (isPureUserCancellation(e)) {
            GoogleSignInOutcome.Cancelled(
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        } else {
            GoogleSignInOutcome.Error(
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message,
                messageAr = formatDetailedErrorMessage(
                    summaryAr = "تعذر إتمام التوثيق عبر خدمات Google Play (راجع بصمة SHA-1 وإعدادات OAuth / حساب Google).",
                    stage = currentStage,
                    errorCode = code,
                    rawMessage = e.message
                )
            )
        }
    } catch (e: NoCredentialException) {
        val code = extractAuthErrorCode(e)
        Log.w(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [credType=${e.type}] [code=$code] fullMessage=${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "لا يوجد حساب Google متاح أو مفعّل لهذا التطبيق على هذا الجهاز.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } catch (e: GetCredentialException) {
        val code = extractAuthErrorCode(e)
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [credType=${e.type}] [code=$code] fullMessage=${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "تعذر تسجيل الدخول عبر Google. تأكد من تحديث خدمات Google Play واتصال الإنترنت.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } catch (e: FirebaseAuthException) {
        val code = e.errorCode
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [code=$code] fullMessage=${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "تعذر توثيق حساب Google مع Firebase Auth.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } catch (e: FirebaseException) {
        val code = extractAuthErrorCode(e)
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [code=$code] fullMessage=${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "تعذر إتمام الاتصال بخدمة Firebase.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } catch (e: Exception) {
        val code = extractAuthErrorCode(e)
        Log.e(AUTH_TAG, "[stage=${currentStage.logName}] [type=${e::class.java.name}] [code=$code] fullMessage=${e.message}", e)
        GoogleSignInOutcome.Error(
            stage = currentStage,
            errorCode = code,
            rawMessage = e.message,
            messageAr = formatDetailedErrorMessage(
                summaryAr = "حدث خطأ غير متوقع أثناء توثيق حساب Google.",
                stage = currentStage,
                errorCode = code,
                rawMessage = e.message
            )
        )
    } finally {
        interactiveSignInInProgress.set(false)
    }
}

internal fun shouldFallbackToSignInWithGoogle(exception: GetCredentialException): Boolean =
    exception is GetCredentialCancellationException ||
        exception is NoCredentialException ||
        exception is GetCredentialInterruptedException ||
        exception is GetCredentialUnsupportedException

/**
 * Signs out of both Firebase Auth and Credential Manager state under NonCancellable.
 */
suspend fun signOutGoogleAccount(context: Context) {
    withContext(NonCancellable) {
        runCatching { Firebase.auth.signOut() }
        runCatching {
            CredentialManager.create(context.findActivity() ?: context)
                .clearCredentialState(ClearCredentialStateRequest())
        }
    }
}

@Suppress("DiscouragedApi")
internal fun resolveDefaultWebClientId(context: Context): String? {
    val directValue = runCatching { context.getString(R.string.default_web_client_id) }
        .getOrNull()
        ?.trim()
        ?.takeIf { it.isNotEmpty() }
    if (directValue != null) return directValue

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
                ?.takeIf { it.isNotEmpty() }
            if (value != null) return value
        }
    }

    return null
}
