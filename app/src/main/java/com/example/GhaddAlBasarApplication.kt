package com.example

import android.app.Application
import android.content.Context
import android.os.Build
import com.example.ai.PersonDetectorEngine
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class GhaddAlBasarApplication : Application() {

    override fun attachBaseContext(base: Context) {
        super.attachBaseContext(base)
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(base)
        runOnceStartupSanitize(base)
    }

    override fun onCreate() {
        super.onCreate()
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(this)
        runOnceStartupSanitize(this)
    }

    companion object {
        private val startupSanitized = AtomicBoolean(false)

        private val SEED_FILE_NAMES = setOf(
            "variations_seed",
            "variations_seed_new"
        )

        private val TRANSIENT_GPU_CACHE_DIRS = setOf(
            "GPUCache",
            "DawnCache",
            "DawnGraphiteCache",
            "DawnWebGPUCache",
            "ShaderCache",
            "GrShaderCache"
        )

        private fun runOnceStartupSanitize(context: Context?) {
            if (context == null) return
            if (startupSanitized.compareAndSet(false, true)) {
                cleanCorruptedWebViewSeedFiles(context)
            }
        }

        /**
         * Removes empty or unsigned Chromium WebView variations seed files, cleans stale
         * GPU/shader caches, and ensures Chromium SimpleCache (`cache/WebView/Default/HTTP Cache/Code Cache/js`)
         * directories exist and are readable/writable before WebView or Ads initialize.
         */
        fun cleanCorruptedWebViewSeedFiles(context: Context?) {
            val ctx = context ?: return
            runCatching {
                val dataRoot = ctx.filesDir?.parentFile
                    ?: ctx.applicationInfo?.dataDir?.let(::File)
                if (dataRoot != null && dataRoot.exists() && dataRoot.isDirectory) {
                    val webViewDirs = dataRoot.listFiles { file ->
                        file.isDirectory && file.name.startsWith("app_webview")
                    } ?: emptyArray()

                    for (webViewDir in webViewDirs) {
                        var removedAnySeed = false
                        for (seedName in SEED_FILE_NAMES) {
                            val seedFile = File(webViewDir, seedName)
                            if (seedFile.exists() && seedFile.isFile && isEmptyOrMissingSignatureSeed(seedFile)) {
                                if (seedFile.delete()) {
                                    removedAnySeed = true
                                }
                            }
                        }
                        if (removedAnySeed) {
                            val stampFile = File(webViewDir, "variations_seed_stamp")
                            if (stampFile.exists() && stampFile.isFile) {
                                stampFile.delete()
                            }
                        }
                        cleanTransientGpuCachesInside(webViewDir)
                        val defaultProfileDir = File(webViewDir, "Default")
                        if (defaultProfileDir.isDirectory) {
                            cleanTransientGpuCachesInside(defaultProfileDir)
                        }
                    }
                }

                ensureWebViewSimpleCacheDirectoriesReady(ctx)
            }
        }

        internal fun ensureWebViewSimpleCacheDirectoriesReady(ctx: Context) {
            val cacheRoot = ctx.cacheDir ?: return
            if (cacheRoot.exists() && !cacheRoot.isDirectory) {
                cacheRoot.delete()
            }
            if (!cacheRoot.exists()) {
                cacheRoot.mkdirs()
            }
            applyOwnerRwxPermissions(cacheRoot)

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
                runCatching {
                    ctx.codeCacheDir?.let { codeDir ->
                        if (codeDir.exists() && !codeDir.isDirectory) codeDir.delete()
                        if (!codeDir.exists()) codeDir.mkdirs()
                        applyOwnerRwxPermissions(codeDir)
                    }
                }
            }

            val webViewCacheDir = File(cacheRoot, "WebView")
            if (webViewCacheDir.exists() && !webViewCacheDir.isDirectory) {
                webViewCacheDir.delete()
            }
            if (webViewCacheDir.isDirectory) {
                cleanTransientGpuCachesInside(webViewCacheDir)
                val defaultCacheDir = File(webViewCacheDir, "Default")
                if (defaultCacheDir.isDirectory) {
                    cleanTransientGpuCachesInside(defaultCacheDir)
                }
            }

            // Repair or cleanly recreate the Simple Cache directory hierarchy before Chromium starts
            val defaultDir = File(webViewCacheDir, "Default")
            val httpCacheDir = File(defaultDir, "HTTP Cache")
            val codeCacheDir = File(httpCacheDir, "Code Cache")

            val staleCodeSubdirs = listOf("js", "wasm")
            for (subName in staleCodeSubdirs) {
                val subDir = File(codeCacheDir, subName)
                if (subDir.exists()) {
                    // Purge stale/corrupt SimpleCache js/wasm entries so SimpleBackendImpl never
                    // hits an unreadable index-dir or UID mismatch on recreated emulator containers.
                    subDir.deleteRecursively()
                }
            }

            val requiredDirs = listOf(
                webViewCacheDir,
                defaultDir,
                httpCacheDir,
                File(httpCacheDir, "Cache"),
                codeCacheDir,
                File(codeCacheDir, "js"),
                File(codeCacheDir, "wasm")
            )
            for (dir in requiredDirs) {
                if (dir.exists() && !dir.isDirectory) {
                    dir.delete()
                }
                if (!dir.exists()) {
                    dir.mkdirs()
                }
                applyOwnerRwxPermissions(dir)
                if (!dir.isDirectory || !dir.canRead() || !dir.canWrite()) {
                    dir.deleteRecursively()
                    dir.mkdirs()
                    applyOwnerRwxPermissions(dir)
                }
            }
        }

        private fun applyOwnerRwxPermissions(dir: File) {
            runCatching {
                dir.setReadable(true, true)
                dir.setWritable(true, true)
                dir.setExecutable(true, true)
            }
        }

        private fun cleanTransientGpuCachesInside(parentDir: File) {
            for (cacheDirName in TRANSIENT_GPU_CACHE_DIRS) {
                val target = File(parentDir, cacheDirName)
                if (target.exists()) {
                    target.deleteRecursively()
                }
            }
        }

        internal fun isEmptyOrMissingSignatureSeed(file: File): Boolean {
            if (!file.exists() || !file.isFile) return false
            val size = file.length()
            if (size <= 0L) return true
            return runCatching {
                val bytes = file.readBytes()
                !hasNonEmptySignatureField(bytes)
            }.getOrDefault(true)
        }

        private fun hasNonEmptySignatureField(bytes: ByteArray): Boolean {
            if (bytes.isEmpty()) return false
            var idx = 0
            while (idx < bytes.size) {
                val (tag, nextIdx) = readVarint(bytes, idx) ?: return false
                idx = nextIdx
                val fieldNumber = tag ushr 3
                val wireType = (tag and 0x07L).toInt()
                if (fieldNumber <= 0L) return false
                when (wireType) {
                    0 -> { // Varint
                        val (_, afterVarint) = readVarint(bytes, idx) ?: return false
                        idx = afterVarint
                    }
                    1 -> { // 64-bit
                        if (idx + 8 > bytes.size) return false
                        idx += 8
                    }
                    2 -> { // Length-delimited
                        val (len, afterLen) = readVarint(bytes, idx) ?: return false
                        if (len < 0L || len > bytes.size - afterLen) return false
                        if (fieldNumber == 1L && len > 0L) {
                            return true
                        }
                        idx = afterLen + len.toInt()
                    }
                    5 -> { // 32-bit
                        if (idx + 4 > bytes.size) return false
                        idx += 4
                    }
                    else -> return false
                }
            }
            return false
        }

        private fun readVarint(bytes: ByteArray, start: Int): Pair<Long, Int>? {
            var result = 0L
            var shift = 0
            var idx = start
            while (idx < bytes.size && shift <= 63) {
                val b = bytes[idx].toInt() and 0xFF
                result = result or ((b.toLong() and 0x7FL) shl shift)
                idx++
                if ((b and 0x80) == 0) {
                    return result to idx
                }
                shift += 7
            }
            return null
        }
    }
}
