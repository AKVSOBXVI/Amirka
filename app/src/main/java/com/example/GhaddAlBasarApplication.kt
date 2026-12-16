package com.example

import android.app.Application
import android.content.Context
import com.example.ai.PersonDetectorEngine
import java.io.File

class GhaddAlBasarApplication : Application() {

    override fun attachBaseContext(base: Context) {
        super.attachBaseContext(base)
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(base)
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(this)
        cleanCorruptedWebViewSeedFiles(base)
        cleanCorruptedWebViewSeedFiles(this)
    }

    override fun onCreate() {
        super.onCreate()
        PersonDetectorEngine.ensureMlKitAccelerationStoreReady(this)
        cleanCorruptedWebViewSeedFiles(this)
    }

    companion object {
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

        /**
         * Removes empty or unsigned Chromium WebView variations seed files and stale GPU/shader
         * caches before WebView / Ads initialization so `variations_seed_loader.cc` and
         * `aw_browser_terminator.cc` do not fail on stale emulator state.
         */
        fun cleanCorruptedWebViewSeedFiles(context: Context?) {
            val ctx = context ?: return
            runCatching {
                val dataRoot = ctx.filesDir?.parentFile
                    ?: ctx.applicationInfo?.dataDir?.let(::File)
                    ?: return
                if (!dataRoot.exists() || !dataRoot.isDirectory) return

                val webViewDirs = dataRoot.listFiles { file ->
                    file.isDirectory && file.name.startsWith("app_webview")
                } ?: return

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

                val webViewCacheDir = ctx.cacheDir?.let { File(it, "WebView") }
                if (webViewCacheDir != null && webViewCacheDir.isDirectory) {
                    cleanTransientGpuCachesInside(webViewCacheDir)
                    val defaultCacheDir = File(webViewCacheDir, "Default")
                    if (defaultCacheDir.isDirectory) {
                        cleanTransientGpuCachesInside(defaultCacheDir)
                    }
                }
            }
        }

        private fun cleanTransientGpuCachesInside(parentDir: File) {
            for (cacheDirName in TRANSIENT_GPU_CACHE_DIRS) {
                val target = File(parentDir, cacheDirName)
                if (target.exists() && target.isDirectory) {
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
