package com.example.data

import android.content.Context
import com.example.R
import com.example.domain.model.UserAccountProfile
import com.google.firebase.auth.FirebaseUser
import com.google.firebase.firestore.DocumentSnapshot
import com.google.firebase.firestore.FieldValue
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.firestore.FirebaseFirestoreException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.tasks.await

interface AccountRepository {
    fun observeAccount(userId: String): Flow<UserAccountProfile?>
    suspend fun ensureAccountInitialized(user: FirebaseUser)
}

class LocalAccountRepository : AccountRepository {
    override fun observeAccount(userId: String): Flow<UserAccountProfile?> =
        flowOf(defaultProfile())

    override suspend fun ensureAccountInitialized(user: FirebaseUser) = Unit

    companion object {
        const val LOCAL_USER_ID = "local_guest_user"

        fun defaultProfile(): UserAccountProfile = UserAccountProfile(
            id = LOCAL_USER_ID,
            userId = LOCAL_USER_ID,
            email = null,
            displayName = "وصول مباشر بدون تسجيل دخول"
        )
    }
}

class FirestoreAccountRepository(context: Context) : AccountRepository {

    private val appContext = context.applicationContext
    private val databaseId: String = appContext.getString(R.string.firestore_database_id)
    private val db: FirebaseFirestore by lazy {
        FirebaseFirestore.getInstance(databaseId)
    }

    override fun observeAccount(userId: String): Flow<UserAccountProfile?> = callbackFlow {
        require(userId.isNotBlank()) { "User ID must not be blank" }
        val path = "users/$userId"
        val registration = db.collection(USERS_COLLECTION)
            .document(userId)
            .addSnapshotListener { snapshot, error ->
                if (error != null) {
                    FirestoreErrorHandler.logFirestoreError(error, FirestoreOperationType.GET, path)
                    close(error)
                    return@addSnapshotListener
                }
                val profile = snapshot?.toObject(
                    UserAccountProfile::class.java,
                    DocumentSnapshot.ServerTimestampBehavior.ESTIMATE
                )
                trySend(profile)
            }
        awaitClose { registration.remove() }
    }

    override suspend fun ensureAccountInitialized(user: FirebaseUser) {
        val uid = user.uid
        require(uid.isNotBlank()) { "Authenticated UID must not be blank" }
        val path = "users/$uid"
        val docRef = db.collection(USERS_COLLECTION).document(uid)
        try {
            val existingSnap = docRef.get().await()
            if (!existingSnap.exists()) {
                val createPayload = buildMap<String, Any> {
                    put("userId", uid)
                    user.email?.takeIf { it.isNotBlank() && it.length <= 254 }?.let { put("email", it) }
                    user.displayName?.takeIf { it.isNotBlank() && it.length <= 120 }?.let { put("displayName", it) }
                    put("createdAt", FieldValue.serverTimestamp())
                    put("updatedAt", FieldValue.serverTimestamp())
                }
                docRef.set(createPayload).await()
            } else {
                val currentEmail = existingSnap.getString("email")
                val currentName = existingSnap.getString("displayName")
                val newEmail = user.email?.takeIf { it.isNotBlank() && it.length <= 254 }
                val newName = user.displayName?.takeIf { it.isNotBlank() && it.length <= 120 }
                val updates = mutableMapOf<String, Any>()
                if (newEmail != null && newEmail != currentEmail) {
                    updates["email"] = newEmail
                }
                if (newName != null && newName != currentName) {
                    updates["displayName"] = newName
                }
                if (updates.isNotEmpty()) {
                    updates["updatedAt"] = FieldValue.serverTimestamp()
                    docRef.update(updates).await()
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: FirebaseFirestoreException) {
            FirestoreErrorHandler.logFirestoreError(e, FirestoreOperationType.WRITE, path)
            throw e
        }
    }

    companion object {
        private const val USERS_COLLECTION = "users"
    }
}
