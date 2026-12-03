package com.example.data

import android.util.Log
import com.google.firebase.Firebase
import com.google.firebase.auth.auth
import org.json.JSONObject

enum class FirestoreOperationType {
    CREATE,
    UPDATE,
    DELETE,
    GET,
    LIST,
    WRITE
}

object FirestoreErrorHandler {
    private const val TAG = "GhaddFirestoreError"

    fun logFirestoreError(
        error: Throwable,
        operationType: FirestoreOperationType,
        path: String
    ) {
        val currentUser = runCatching { Firebase.auth.currentUser }.getOrNull()
        val payload = JSONObject().apply {
            put("error", error.message ?: error.javaClass.simpleName)
            put("operationType", operationType.name.lowercase())
            put("path", path)
            put("isSignedIn", currentUser != null)
            put("uid", currentUser?.uid ?: JSONObject.NULL)
        }
        Log.e(TAG, "Firestore Error: $payload", error)
    }
}
