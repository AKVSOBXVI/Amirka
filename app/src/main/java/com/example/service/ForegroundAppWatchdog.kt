package com.example.service

import android.app.AppOpsManager
import android.app.usage.UsageEvents
import android.app.usage.UsageStatsManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.provider.Settings

/**
 * Lightweight, battery-aware UsageStats foreground app helper for Auto-Shield.
 * Checks active foreground package only while the screen is interactive,
 * ignores transient system UI / keyboard overlays, and enforces safe Usage Access checks.
 */
object ForegroundAppWatchdog {

    /** Conservative polling interval when screen is ON (500ms–1000ms range). */
    const val POLL_INTERVAL_MS = 750L

    /** Lookback window for UsageEvents queries so recent app switches are always seen. */
    const val EVENT_LOOKBACK_MS = 6_000L

    private val TRANSIENT_SYSTEM_PACKAGES = setOf(
        "android",
        "com.android.systemui",
        "com.android.inputmethod.latin",
        "com.google.android.inputmethod.latin",
        "com.samsung.android.honeyboard",
        "com.swiftkey.languageprovider",
        "com.touchtype.swiftkey",
        "com.google.android.permissioncontroller",
        "com.android.permissioncontroller"
    )

    fun hasUsageStatsPermission(context: Context): Boolean {
        val appOps = context.getSystemService(Context.APP_OPS_SERVICE) as? AppOpsManager ?: return false
        val mode = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                appOps.unsafeCheckOpNoThrow(
                    AppOpsManager.OPSTR_GET_USAGE_STATS,
                    Process.myUid(),
                    context.packageName
                )
            } else {
                @Suppress("DEPRECATION")
                appOps.checkOpNoThrow(
                    AppOpsManager.OPSTR_GET_USAGE_STATS,
                    Process.myUid(),
                    context.packageName
                )
            }
        }.getOrDefault(AppOpsManager.MODE_IGNORED)
        return mode == AppOpsManager.MODE_ALLOWED
    }

    fun openUsageAccessSettings(context: Context): Boolean {
        val directIntent = Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS).apply {
            data = Uri.parse("package:${context.packageName}")
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val openedDirect = runCatching {
            context.startActivity(directIntent)
            true
        }.getOrDefault(false)
        if (openedDirect) return true

        val generalIntent = Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return runCatching {
            context.startActivity(generalIntent)
            true
        }.getOrDefault(false)
    }

    fun isScreenInteractive(context: Context): Boolean {
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return true
        return pm.isInteractive
    }

    fun isTransientSystemPackage(packageName: String?): Boolean {
        if (packageName.isNullOrBlank()) return true
        return TRANSIENT_SYSTEM_PACKAGES.contains(packageName) ||
            packageName.contains("inputmethod", ignoreCase = true)
    }

    /**
     * Queries the most recent resumed foreground package via UsageStatsManager.
     * Returns null if permission is missing, no recent event exists, or only transient UI appeared.
     */
    fun queryForegroundPackage(
        context: Context,
        lookbackMs: Long = EVENT_LOOKBACK_MS
    ): String? {
        if (!hasUsageStatsPermission(context)) return null
        val usm = context.getSystemService(Context.USAGE_STATS_SERVICE) as? UsageStatsManager ?: return null
        val now = System.currentTimeMillis()
        val start = (now - lookbackMs).coerceAtLeast(0L)
        val events = runCatching { usm.queryEvents(start, now) }.getOrNull() ?: return null

        val event = UsageEvents.Event()
        var latestPkg: String? = null
        var latestTimestamp = -1L

        while (events.hasNextEvent()) {
            events.getNextEvent(event)
            val isForegroundEvent = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                event.eventType == UsageEvents.Event.ACTIVITY_RESUMED
            } else {
                @Suppress("DEPRECATION")
                event.eventType == UsageEvents.Event.MOVE_TO_FOREGROUND
            }
            if (!isForegroundEvent) continue
            val pkg = event.packageName ?: continue
            if (isTransientSystemPackage(pkg)) continue
            if (event.timeStamp >= latestTimestamp) {
                latestTimestamp = event.timeStamp
                latestPkg = pkg
            }
        }
        return latestPkg
    }

    /**
     * Evaluates the Auto-Shield state transition for a newly observed foreground package.
     * Pure helper so transition rules are easy to reason about and unit-test.
     */
    fun evaluateTransition(
        observedPackage: String?,
        ownPackageName: String,
        autoShieldEnabled: Boolean,
        targetPackages: Set<String>,
        isManualSession: Boolean,
        currentlyPaused: Boolean,
        currentlyAutoLocked: Boolean
    ): WatchdogTransition {
        if (observedPackage.isNullOrBlank()) return WatchdogTransition.NoChange

        // User is inside Ghadd Al-Basar itself: unlock stop/pause controls immediately.
        if (observedPackage == ownPackageName) {
            return WatchdogTransition.InOwnApp(
                foregroundPackage = observedPackage,
                shouldUnlock = currentlyAutoLocked
            )
        }

        val isTarget = autoShieldEnabled && targetPackages.contains(observedPackage)
        return if (isTarget) {
            WatchdogTransition.EnterTargetApp(
                foregroundPackage = observedPackage,
                shouldResumeBlur = currentlyPaused,
                shouldLock = !currentlyAutoLocked
            )
        } else {
            val shouldPauseAuto = !isManualSession && !currentlyPaused && currentlyAutoLocked
            WatchdogTransition.ExitTargetApp(
                foregroundPackage = observedPackage,
                shouldUnlock = currentlyAutoLocked,
                shouldPauseAutoBlur = shouldPauseAuto
            )
        }
    }
}

sealed interface WatchdogTransition {
    data object NoChange : WatchdogTransition
    data class InOwnApp(
        val foregroundPackage: String,
        val shouldUnlock: Boolean
    ) : WatchdogTransition
    data class EnterTargetApp(
        val foregroundPackage: String,
        val shouldResumeBlur: Boolean,
        val shouldLock: Boolean
    ) : WatchdogTransition
    data class ExitTargetApp(
        val foregroundPackage: String,
        val shouldUnlock: Boolean,
        val shouldPauseAutoBlur: Boolean
    ) : WatchdogTransition
}
