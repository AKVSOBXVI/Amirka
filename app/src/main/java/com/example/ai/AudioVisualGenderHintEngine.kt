package com.example.ai

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import android.util.Log
import androidx.core.content.ContextCompat
import com.example.domain.model.DetectedGender
import com.example.domain.model.PersonFilter
import java.nio.ByteOrder
import java.util.TreeMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sqrt

enum class AudioGenderHintType {
    UNKNOWN,
    LIKELY_FEMALE,
    LIKELY_MALE,
    LIKELY_CHILD
}

data class AudioGenderHint(
    val type: AudioGenderHintType = AudioGenderHintType.UNKNOWN,
    val f0Hz: Float = 0f,
    val confidence: Float = 0f,
    val isSpeechActive: Boolean = false,
    val timestampMs: Long = 0L,
    val source: String = "none"
) {
    fun isFresh(nowMs: Long, persistenceMs: Long = DEFAULT_PERSISTENCE_MS): Boolean {
        if (type == AudioGenderHintType.UNKNOWN || confidence <= 0f) return false
        return if (timestampMs <= 0L || nowMs <= 0L) true else abs(nowMs - timestampMs) <= persistenceMs
    }

    fun arabicStatusLabel(): String = when (type) {
        AudioGenderHintType.LIKELY_FEMALE -> "تأكيد صوتي: صوت نسائي داعم للقفل (${f0Hz.toInt()}Hz)"
        AudioGenderHintType.LIKELY_MALE -> "تأكيد صوتي: صوت رجالي داعم للقفل (${f0Hz.toInt()}Hz)"
        AudioGenderHintType.LIKELY_CHILD -> "تدقيق صوتي: نبرة طفل (${f0Hz.toInt()}Hz) — مستبعد"
        AudioGenderHintType.UNKNOWN -> if (isSpeechActive) "تدقيق صوتي متدفق..." else ""
    }

    companion object {
        const val DEFAULT_PERSISTENCE_MS = 1800L
        val NONE = AudioGenderHint()
    }
}

data class AudioVisualFusionResult(
    val boostedFemaleConf: Float,
    val audioConfirmedMatch: Boolean,
    val shouldForceIdentityLock: Boolean,
    val suppressChildAmbiguity: Boolean,
    val appliedBoostDelta: Float,
    val audioConflictDampened: Boolean = false
)

/**
 * Pure Kotlin non-blocking dual fusion between vision shape/landmark gender score and streaming
 * voice gender cue.
 *
 * Rules (Vision-First, Audio-Non-Veto):
 * - Visual gender/shape/landmark classification is always the primary decisive authority.
 * - Still images and silent videos ALWAYS run immediately on visual shape & strict audit.
 * - Visual tracking NEVER waits for audio.
 * - Matching speech positively boosts confidence and reinforces the Unified Track ID lock.
 * - Opposite voice, conflicting background audio, silence, or child speech NEVER veto, dampen,
 *   flip, or drop a visually matching target ("بنت" under WOMEN_ONLY or "رجل" under MEN_ONLY).
 * - High-pitched child speech never cancels blur on a visually adult face.
 */
object AudioVisualFusionEngine {
    const val MIN_AUDIO_CONF_FOR_BOOST = 0.55f
    const val MIN_AUDIO_CONF_FOR_CONFLICT = 0.70f
    const val MAX_AUDIO_BOOST = 0.12f
    const val CONFLICT_DAMPEN_DELTA = 0.08f

    fun fuse(
        visualFemaleConf: Float,
        hasVisualModelScore: Boolean,
        isHuman: Boolean,
        personFilter: PersonFilter,
        audioHint: AudioGenderHint,
        nowMs: Long = 0L,
        isLikelyJuvenile: Boolean = false,
        frameHumanCount: Int = 1
    ): AudioVisualFusionResult {
        val baseConf = visualFemaleConf.coerceIn(0f, 1f)
        // Female-First Before Child-Reject: decouple childExclusionScore from femaleAcceptanceScore
        // via UnifiedAuditEngine so visually matched women (>= 0.56f) are NEVER blocked as ambiguous children,
        // and audio is NEVER allowed to cancel or block blur on a visually matched face.
        val childExclusionScore = if (isLikelyJuvenile) 0.92f else 0f
        val visualJuvenileAmbiguous = when (personFilter) {
            PersonFilter.WOMEN_ONLY -> com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine.isHardChildBlocked(
                childExclusionScore = childExclusionScore,
                targetAcceptanceScore = baseConf,
                selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.WOMEN,
                hasActiveSessionLock = false
            )
            PersonFilter.MEN_ONLY -> com.aistudio.ghaddalbasar.khfpzm.audit.UnifiedAuditEngine.isHardChildBlocked(
                childExclusionScore = childExclusionScore,
                targetAcceptanceScore = 1f - baseConf,
                selectedGender = com.aistudio.ghaddalbasar.khfpzm.audit.TargetGender.MEN,
                hasActiveSessionLock = false
            )
            PersonFilter.WOMEN_AND_MEN -> false
        }

        if (!isHuman || !hasVisualModelScore || personFilter == PersonFilter.WOMEN_AND_MEN) {
            return AudioVisualFusionResult(
                boostedFemaleConf = baseConf,
                audioConfirmedMatch = false,
                shouldForceIdentityLock = false,
                suppressChildAmbiguity = visualJuvenileAmbiguous,
                appliedBoostDelta = 0f,
                audioConflictDampened = false
            )
        }

        // Silent videos, still images, missing/stale/child audio: return visual score untouched
        if (!audioHint.isFresh(nowMs) ||
            audioHint.type == AudioGenderHintType.UNKNOWN ||
            audioHint.type == AudioGenderHintType.LIKELY_CHILD ||
            audioHint.confidence < MIN_AUDIO_CONF_FOR_BOOST
        ) {
            return AudioVisualFusionResult(
                boostedFemaleConf = baseConf,
                audioConfirmedMatch = false,
                shouldForceIdentityLock = false,
                suppressChildAmbiguity = visualJuvenileAmbiguous,
                appliedBoostDelta = 0f,
                audioConflictDampened = false
            )
        }

        val scaledBoost = (0.05f + 0.07f * audioHint.confidence.coerceIn(0f, 1f))
            .coerceAtMost(MAX_AUDIO_BOOST)
        val isSingleSpeakerScene = frameHumanCount <= 1

        val profile = com.example.shared.SharedStrictFilterEngine.resolveAsymmetricAuditProfile(
            when (personFilter) {
                PersonFilter.WOMEN_ONLY -> com.example.shared.SharedPersonFilter.WOMEN_ONLY
                PersonFilter.MEN_ONLY -> com.example.shared.SharedPersonFilter.MEN_ONLY
                PersonFilter.WOMEN_AND_MEN -> com.example.shared.SharedPersonFilter.WOMEN_AND_MEN
            }
        )

        return when (personFilter) {
            PersonFilter.WOMEN_ONLY -> {
                when {
                    audioHint.type == AudioGenderHintType.LIKELY_FEMALE &&
                        !isLikelyJuvenile &&
                        baseConf >= profile.audioMatchMinVisualConf -> {
                        val boosted = (baseConf + scaledBoost).coerceIn(0f, 1f)
                        AudioVisualFusionResult(
                            boostedFemaleConf = boosted,
                            audioConfirmedMatch = true,
                            shouldForceIdentityLock = boosted >= profile.audioForceLockThreshold,
                            suppressChildAmbiguity = false,
                            appliedBoostDelta = boosted - baseConf,
                            audioConflictDampened = false
                        )
                    }
                    else -> {
                        // Vision-First, Audio-Non-Veto: opposite voice NEVER dampens/drops a visual match,
                        // and matching voice NEVER flips a male or ambiguous face into a match (Zero-Leak).
                        AudioVisualFusionResult(
                            boostedFemaleConf = baseConf,
                            audioConfirmedMatch = false,
                            shouldForceIdentityLock = false,
                            suppressChildAmbiguity = visualJuvenileAmbiguous,
                            appliedBoostDelta = 0f,
                            audioConflictDampened = false
                        )
                    }
                }
            }
            PersonFilter.MEN_ONLY -> {
                when {
                    audioHint.type == AudioGenderHintType.LIKELY_MALE &&
                        !isLikelyJuvenile &&
                        baseConf <= profile.audioMatchMinVisualConf -> {
                        val boosted = (baseConf - scaledBoost).coerceIn(0f, 1f)
                        AudioVisualFusionResult(
                            boostedFemaleConf = boosted,
                            audioConfirmedMatch = true,
                            shouldForceIdentityLock = boosted <= profile.audioForceLockThreshold,
                            suppressChildAmbiguity = false,
                            appliedBoostDelta = boosted - baseConf,
                            audioConflictDampened = false
                        )
                    }
                    else -> {
                        // Vision-First, Audio-Non-Veto: opposite voice NEVER dampens/drops a visual match,
                        // and matching voice NEVER flips a female or ambiguous face into a match (Zero-Leak).
                        AudioVisualFusionResult(
                            boostedFemaleConf = baseConf,
                            audioConfirmedMatch = false,
                            shouldForceIdentityLock = false,
                            suppressChildAmbiguity = visualJuvenileAmbiguous,
                            appliedBoostDelta = 0f,
                            audioConflictDampened = false
                        )
                    }
                }
            }
            PersonFilter.WOMEN_AND_MEN -> AudioVisualFusionResult(
                boostedFemaleConf = baseConf,
                audioConfirmedMatch = false,
                shouldForceIdentityLock = false,
                suppressChildAmbiguity = false,
                appliedBoostDelta = 0f,
                audioConflictDampened = false
            )
        }
    }
}

/**
 * Scoped Audio Confirmation Memory: binds a voice gender confirmation strictly to the exact
 * visual target track that matched it during the session — NEVER generalizing or broadcasting
 * the boost onto bystanders, and NEVER dropping the confirmed target's lock when audio goes
 * silent or switches to an opposite voice.
 */
class ScopedAudioConfirmationMemory(
    private val maxIdleMs: Long = DEFAULT_SESSION_AUDIO_MEMORY_MS
) {
    data class ScopedAudioBinding(
        val trackId: Int,
        val gender: DetectedGender,
        val centerX: Float,
        val centerY: Float,
        val width: Float,
        val height: Float,
        val confirmedAtMs: Long,
        val lastSeenMs: Long
    )

    private val bindingsByTrackId = LinkedHashMap<Int, ScopedAudioBinding>()

    @Synchronized
    fun bindMatch(
        trackId: Int,
        gender: DetectedGender,
        normLeft: Float,
        normTop: Float,
        normRight: Float,
        normBottom: Float,
        nowMs: Long
    ) {
        if (gender == DetectedGender.UNKNOWN) return
        pruneExpiredLocked(nowMs)
        val existing = bindingsByTrackId[trackId]
        bindingsByTrackId[trackId] = ScopedAudioBinding(
            trackId = trackId,
            gender = gender,
            centerX = (normLeft + normRight) * 0.5f,
            centerY = (normTop + normBottom) * 0.5f,
            width = (normRight - normLeft).coerceAtLeast(0.01f),
            height = (normBottom - normTop).coerceAtLeast(0.01f),
            confirmedAtMs = existing?.confirmedAtMs ?: nowMs,
            lastSeenMs = nowMs
        )
        while (bindingsByTrackId.size > 128) {
            val oldest = bindingsByTrackId.entries.minByOrNull { it.value.lastSeenMs }?.key ?: break
            bindingsByTrackId.remove(oldest)
        }
    }

    @Synchronized
    fun isConfirmedForTarget(
        trackId: Int?,
        normLeft: Float,
        normTop: Float,
        normRight: Float,
        normBottom: Float,
        expectedGender: DetectedGender,
        nowMs: Long
    ): Boolean {
        if (expectedGender == DetectedGender.UNKNOWN) return false
        pruneExpiredLocked(nowMs)
        if (trackId != null) {
            val byId = bindingsByTrackId[trackId]
            if (byId != null && byId.gender == expectedGender) {
                bindingsByTrackId[trackId] = byId.copy(
                    centerX = (normLeft + normRight) * 0.5f,
                    centerY = (normTop + normBottom) * 0.5f,
                    width = (normRight - normLeft).coerceAtLeast(0.01f),
                    height = (normBottom - normTop).coerceAtLeast(0.01f),
                    lastSeenMs = nowMs
                )
                return true
            }
        }
        val cx = (normLeft + normRight) * 0.5f
        val cy = (normTop + normBottom) * 0.5f
        val w = (normRight - normLeft).coerceAtLeast(0.01f)
        for ((key, binding) in bindingsByTrackId) {
            if (binding.gender != expectedGender) continue
            val dist = kotlin.math.hypot((cx - binding.centerX).toDouble(), (cy - binding.centerY).toDouble())
            val maxReach = kotlin.math.max(0.14, kotlin.math.max(w, binding.width).toDouble() * 1.15)
            if (dist <= maxReach) {
                bindingsByTrackId[key] = binding.copy(
                    centerX = cx,
                    centerY = cy,
                    width = w,
                    height = (normBottom - normTop).coerceAtLeast(0.01f),
                    lastSeenMs = nowMs
                )
                return true
            }
        }
        return false
    }

    @Synchronized
    fun evictTrack(trackId: Int?) {
        if (trackId != null) {
            bindingsByTrackId.remove(trackId)
        }
    }

    @Synchronized
    fun clear() {
        bindingsByTrackId.clear()
    }

    @Synchronized
    fun activeCount(nowMs: Long): Int {
        pruneExpiredLocked(nowMs)
        return bindingsByTrackId.size
    }

    private fun pruneExpiredLocked(nowMs: Long) {
        if (nowMs <= 0L) return
        val it = bindingsByTrackId.entries.iterator()
        while (it.hasNext()) {
            val entry = it.next().value
            if (nowMs > entry.lastSeenMs && (nowMs - entry.lastSeenMs) > maxIdleMs) {
                it.remove()
            }
        }
    }

    companion object {
        const val DEFAULT_SESSION_AUDIO_MEMORY_MS = Long.MAX_VALUE / 4L
    }
}

/**
 * Pure Kotlin Streaming VAD + Autocorrelation F0 Pitch Gender Hint Analyzer.
 *
 * Uses energy-based Voice Activity Detection, zero-crossing noise rejection, and normalized
 * autocorrelation pitch estimation over 80–360 Hz to distinguish:
 * - Adult Male (85–155 Hz)
 * - Overlap / Caution Zone (156–184 Hz) -> UNKNOWN
 * - Adult Female (185–265 Hz)
 * - Young Child / Boy High Pitch (266–360 Hz) -> LIKELY_CHILD (blocks false blur)
 */
class VoiceGenderAnalyzer(
    private val minConsistentFrames: Int = 3,
    private val historyCapacity: Int = 9,
    private val sourceLabel: String = "audio"
) {
    private val recentTypes = ArrayDeque<AudioGenderHintType>(historyCapacity)
    private val recentF0 = ArrayDeque<Float>(historyCapacity)
    private var lastHint: AudioGenderHint = AudioGenderHint.NONE
    private var emaF0Hz: Float = 0f

    @Synchronized
    fun reset() {
        recentTypes.clear()
        recentF0.clear()
        lastHint = AudioGenderHint.NONE
        emaF0Hz = 0f
    }

    @Synchronized
    fun currentHint(nowMs: Long, persistenceMs: Long = AudioGenderHint.DEFAULT_PERSISTENCE_MS): AudioGenderHint {
        return if (lastHint.isFresh(nowMs, persistenceMs)) {
            lastHint
        } else {
            AudioGenderHint.NONE
        }
    }

    @Synchronized
    fun analyzePcm16(
        samples: ShortArray,
        length: Int = samples.size,
        sampleRateHz: Int,
        timestampMs: Long
    ): AudioGenderHint {
        if (length < 256 || sampleRateHz < 8000) {
            return currentHint(timestampMs)
        }

        // 1. Streaming VAD: RMS energy + zero-crossing rate sanity check
        var sumSq = 0.0
        var zeroCrossings = 0
        var prevSign = samples[0] >= 0
        for (i in 0 until length) {
            val s = samples[i].toDouble() / 32768.0
            sumSq += s * s
            val curSign = samples[i] >= 0
            if (curSign != prevSign) {
                zeroCrossings++
                prevSign = curSign
            }
        }
        val rms = sqrt(sumSq / length.toDouble()).toFloat()
        val rmsDb = if (rms > 1e-6f) 20f * log10(rms.toDouble()).toFloat() else -96f
        val zcr = zeroCrossings.toFloat() / length.toFloat()

        // Reject silence and broadband unvoiced hiss/noise
        val isSpeechActive = rmsDb >= VAD_MIN_RMS_DB && zcr in VAD_MIN_ZCR..VAD_MAX_ZCR
        if (!isSpeechActive) {
            val held = currentHint(timestampMs)
            return if (held.type != AudioGenderHintType.UNKNOWN) {
                held.copy(isSpeechActive = false)
            } else {
                AudioGenderHint(
                    type = AudioGenderHintType.UNKNOWN,
                    isSpeechActive = false,
                    timestampMs = timestampMs,
                    source = sourceLabel
                )
            }
        }

        // 2. Normalized Autocorrelation F0 estimation (80 Hz .. 360 Hz)
        val minLag = (sampleRateHz / MAX_F0_HZ).coerceAtLeast(16)
        val maxLag = (sampleRateHz / MIN_F0_HZ).coerceAtMost(length / 2 - 1)
        if (maxLag <= minLag) {
            return AudioGenderHint(
                type = AudioGenderHintType.UNKNOWN,
                isSpeechActive = true,
                timestampMs = timestampMs,
                source = sourceLabel
            )
        }

        var mean = 0.0
        for (i in 0 until length) mean += samples[i].toDouble()
        mean /= length.toDouble()

        val corrLen = length - maxLag
        var bestLag = -1
        var bestNormCorr = 0.0
        var energy0 = 0.0
        for (i in 0 until corrLen) {
            val v = samples[i].toDouble() - mean
            energy0 += v * v
        }
        if (energy0 <= 1e-4) {
            return currentHint(timestampMs)
        }

        val lagCount = maxLag - minLag + 1
        val corrValues = DoubleArray(lagCount)
        for (lag in minLag..maxLag) {
            var num = 0.0
            var energyLag = 0.0
            var i = 0
            while (i < corrLen) {
                val a = samples[i].toDouble() - mean
                val b = samples[i + lag].toDouble() - mean
                num += a * b
                energyLag += b * b
                i += 1
            }
            val denom = sqrt(energy0 * energyLag)
            if (denom > 1e-4) {
                val normCorr = num / denom
                corrValues[lag - minLag] = normCorr
                if (normCorr > bestNormCorr) {
                    bestNormCorr = normCorr
                    bestLag = lag
                }
            }
        }

        // Prevent octave-halving error (e.g., reading a 310 Hz child pitch as 155 Hz):
        // pick the earliest strong local peak within 92% of the global autocorrelation maximum.
        if (bestNormCorr >= MIN_VOICED_CORRELATION) {
            val peakFloor = bestNormCorr * 0.92
            for (idx in 1 until lagCount - 1) {
                val v = corrValues[idx]
                if (v >= peakFloor && v >= corrValues[idx - 1] && v >= corrValues[idx + 1]) {
                    bestLag = minLag + idx
                    bestNormCorr = v
                    break
                }
            }
        }

        if (bestLag <= 0 || bestNormCorr < MIN_VOICED_CORRELATION) {
            return AudioGenderHint(
                type = lastHint.takeIf { it.isFresh(timestampMs) }?.type ?: AudioGenderHintType.UNKNOWN,
                f0Hz = emaF0Hz,
                confidence = lastHint.takeIf { it.isFresh(timestampMs) }?.confidence?.times(0.85f) ?: 0f,
                isSpeechActive = true,
                timestampMs = timestampMs,
                source = sourceLabel
            )
        }

        val f0Hz = (sampleRateHz.toFloat() / bestLag.toFloat()).coerceIn(MIN_F0_HZ.toFloat(), MAX_F0_HZ.toFloat())
        val frameType = classifyPitchBand(f0Hz)

        if (recentTypes.size >= historyCapacity) recentTypes.removeFirst()
        recentTypes.addLast(frameType)
        if (recentF0.size >= historyCapacity) recentF0.removeFirst()
        recentF0.addLast(f0Hz)

        emaF0Hz = if (emaF0Hz <= 0f) f0Hz else emaF0Hz * 0.65f + f0Hz * 0.35f

        val maleVotes = recentTypes.count { it == AudioGenderHintType.LIKELY_MALE }
        val femaleVotes = recentTypes.count { it == AudioGenderHintType.LIKELY_FEMALE }
        val childVotes = recentTypes.count { it == AudioGenderHintType.LIKELY_CHILD }
        val total = recentTypes.size.coerceAtLeast(1)

        val resolvedType = when {
            childVotes >= minConsistentFrames && childVotes >= femaleVotes && childVotes >= maleVotes ->
                AudioGenderHintType.LIKELY_CHILD
            femaleVotes >= minConsistentFrames && femaleVotes >= maleVotes + 1 ->
                AudioGenderHintType.LIKELY_FEMALE
            maleVotes >= minConsistentFrames && maleVotes >= femaleVotes + 1 ->
                AudioGenderHintType.LIKELY_MALE
            else -> AudioGenderHintType.UNKNOWN
        }

        val winnerVotes = when (resolvedType) {
            AudioGenderHintType.LIKELY_CHILD -> childVotes
            AudioGenderHintType.LIKELY_FEMALE -> femaleVotes
            AudioGenderHintType.LIKELY_MALE -> maleVotes
            AudioGenderHintType.UNKNOWN -> 0
        }
        val periodicityFactor = ((bestNormCorr.toFloat() - MIN_VOICED_CORRELATION) / (1f - MIN_VOICED_CORRELATION))
            .coerceIn(0f, 1f)
        val voteRatio = winnerVotes.toFloat() / total.toFloat()
        val confidence = if (resolvedType == AudioGenderHintType.UNKNOWN) {
            0f
        } else {
            (0.45f + 0.35f * voteRatio + 0.20f * periodicityFactor).coerceIn(0f, 0.96f)
        }

        val hint = AudioGenderHint(
            type = resolvedType,
            f0Hz = emaF0Hz,
            confidence = confidence,
            isSpeechActive = true,
            timestampMs = timestampMs,
            source = sourceLabel
        )
        if (resolvedType != AudioGenderHintType.UNKNOWN) {
            lastHint = hint
        }
        return hint
    }

    companion object {
        private const val MIN_F0_HZ = 80
        private const val MAX_F0_HZ = 360
        private const val MALE_MAX_HZ = 155f
        private const val FEMALE_MIN_HZ = 185f
        private const val FEMALE_MAX_HZ = 265f
        private const val CHILD_MIN_HZ = 266f
        private const val VAD_MIN_RMS_DB = -40f
        private const val VAD_MIN_ZCR = 0.004f
        private const val VAD_MAX_ZCR = 0.26f
        private const val MIN_VOICED_CORRELATION = 0.42f

        fun classifyPitchBand(f0Hz: Float): AudioGenderHintType = when {
            f0Hz in 82f..MALE_MAX_HZ -> AudioGenderHintType.LIKELY_MALE
            f0Hz in FEMALE_MIN_HZ..FEMALE_MAX_HZ -> AudioGenderHintType.LIKELY_FEMALE
            f0Hz >= CHILD_MIN_HZ && f0Hz <= MAX_F0_HZ.toFloat() -> AudioGenderHintType.LIKELY_CHILD
            else -> AudioGenderHintType.UNKNOWN
        }
    }
}

enum class VideoPlaybackHealthAction {
    OK,
    RETRY,
    ERROR
}

/**
 * Pure Kotlin watchdog helper for Media Studio video preview recovery.
 * Detects silent black screens / unattached surfaces and triggers a single automatic retry
 * before showing a clear Arabic error state.
 */
object VideoPlaybackHealthGuard {
    const val FIRST_FRAME_TIMEOUT_MS = 1800L
    const val MAX_CONSECUTIVE_BLACK_FRAMES = 4

    fun evaluate(
        firstFrameRendered: Boolean,
        elapsedWaitingMs: Long,
        consecutiveBlackFrames: Int,
        hasRetried: Boolean,
        playerError: String?
    ): VideoPlaybackHealthAction {
        if (!playerError.isNullOrBlank()) {
            return if (!hasRetried) VideoPlaybackHealthAction.RETRY else VideoPlaybackHealthAction.ERROR
        }
        if (firstFrameRendered && consecutiveBlackFrames < MAX_CONSECUTIVE_BLACK_FRAMES) {
            return VideoPlaybackHealthAction.OK
        }
        val stalled = !firstFrameRendered && elapsedWaitingMs >= FIRST_FRAME_TIMEOUT_MS
        val blackOutput = consecutiveBlackFrames >= MAX_CONSECUTIVE_BLACK_FRAMES
        if (stalled || blackOutput) {
            return if (!hasRetried) VideoPlaybackHealthAction.RETRY else VideoPlaybackHealthAction.ERROR
        }
        return VideoPlaybackHealthAction.OK
    }
}

/**
 * Background non-blocking audio hint extractor for recorded/picked videos using MediaExtractor +
 * MediaCodec. Requires ZERO microphone permission and indexes short PCM windows into memory so
 * playback can query `hintAt(mediaTimestampMs)` in O(log N) with zero latency.
 */
class VideoAudioHintExtractor(
    private val context: Context
) {
    private val timeline = TreeMap<Long, AudioGenderHint>()
    private val active = AtomicBoolean(false)
    private val currentHintRef = AtomicReference(AudioGenderHint.NONE)
    @Volatile
    private var activeUri: Uri? = null

    fun startForUri(uri: Uri) {
        if (activeUri == uri && active.get()) return
        stop()
        activeUri = uri
        active.set(true)
        synchronized(timeline) { timeline.clear() }
        currentHintRef.set(AudioGenderHint.NONE)

        thread(name = "GhaddVideoAudioHint", isDaemon = true, priority = Thread.NORM_PRIORITY - 1) {
            extractInBackground(uri)
        }
    }

    /**
     * Synchronously indexes audio gender hints for [uri] into memory (no microphone permission
     * required). Gracefully leaves the timeline empty for silent videos.
     */
    fun extractBlocking(uri: Uri) {
        stop()
        activeUri = uri
        active.set(true)
        synchronized(timeline) { timeline.clear() }
        currentHintRef.set(AudioGenderHint.NONE)
        extractInBackground(uri)
    }

    fun hintAt(mediaTimestampMs: Long): AudioGenderHint {
        if (mediaTimestampMs < 0L) return currentHintRef.get()
        synchronized(timeline) {
            val floor = timeline.floorEntry(mediaTimestampMs)?.value
            if (floor != null && abs(mediaTimestampMs - floor.timestampMs) <= AudioGenderHint.DEFAULT_PERSISTENCE_MS) {
                return floor
            }
            val ceil = timeline.ceilingEntry(mediaTimestampMs)?.value
            if (ceil != null && abs(ceil.timestampMs - mediaTimestampMs) <= 450L) {
                return ceil
            }
        }
        return AudioGenderHint.NONE
    }

    fun stop() {
        active.set(false)
        activeUri = null
        synchronized(timeline) { timeline.clear() }
        currentHintRef.set(AudioGenderHint.NONE)
    }

    private fun extractInBackground(uri: Uri) {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            var audioTrackIndex = -1
            var audioFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    audioFormat = fmt
                    break
                }
            }
            if (audioTrackIndex < 0 || audioFormat == null) {
                Log.d(TAG, "No audio track found in video uri=$uri")
                return
            }

            extractor.selectTrack(audioTrackIndex)
            val mime = audioFormat.getString(MediaFormat.KEY_MIME) ?: return
            val sampleRate = runCatching { audioFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE) }.getOrDefault(16000)
            val channelCount = runCatching { audioFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT) }.getOrDefault(1).coerceAtLeast(1)

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(audioFormat, null, null, 0)
            codec.start()

            val analyzer = VoiceGenderAnalyzer(minConsistentFrames = 2, sourceLabel = "video_audio")
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var loopCount = 0

            val windowTargetSamples = (sampleRate * 0.045f).toInt().coerceIn(512, 2048)
            val monoAccumulator = ShortArray(windowTargetSamples)
            var accPos = 0

            while (active.get() && !outputDone && loopCount < 6000) {
                loopCount++
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(8_000L)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        if (inBuf != null) {
                            val sampleSize = extractor.readSampleData(inBuf, 0)
                            if (sampleSize < 0) {
                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                val ptsUs = extractor.sampleTime.coerceAtLeast(0L)
                                codec.queueInputBuffer(inIdx, 0, sampleSize, ptsUs, 0)
                                extractor.advance()
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, 8_000L)
                when {
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && info.size >= 2) {
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            outBuf.order(ByteOrder.LITTLE_ENDIAN)
                            val shortCount = info.size / 2
                            val frameMs = (info.presentationTimeUs / 1000L).coerceAtLeast(0L)
                            var i = 0
                            while (i < shortCount) {
                                var sum = 0
                                var ch = 0
                                while (ch < channelCount && i < shortCount) {
                                    sum += outBuf.short.toInt()
                                    i++
                                    ch++
                                }
                                val mono = (sum / ch.coerceAtLeast(1)).toShort()
                                monoAccumulator[accPos++] = mono
                                if (accPos >= windowTargetSamples) {
                                    val hint = analyzer.analyzePcm16(
                                        samples = monoAccumulator,
                                        length = accPos,
                                        sampleRateHz = sampleRate,
                                        timestampMs = frameMs
                                    )
                                    accPos = 0
                                    if (hint.type != AudioGenderHintType.UNKNOWN) {
                                        synchronized(timeline) {
                                            timeline[frameMs] = hint
                                        }
                                        currentHintRef.set(hint)
                                    }
                                }
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER && inputDone -> {
                        // Drain finish
                        break
                    }
                }
            }
            Log.d(TAG, "Indexed ${synchronized(timeline) { timeline.size }} audio gender hint windows for $uri")
        } catch (t: Throwable) {
            Log.w(TAG, "Video audio hint extraction skipped: ${t.message}")
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
        }
    }

    companion object {
        private const val TAG = "GhaddAudioHint"
    }
}

/**
 * Optional streaming microphone VAD source for Media Studio live video recording.
 * Uses Drop-Oldest single-slot semantics and fails silently when RECORD_AUDIO is not granted.
 */
class LiveAudioVadHintSource(
    private val context: Context
) {
    private val running = AtomicBoolean(false)
    private val latestHint = AtomicReference(AudioGenderHint.NONE)
    private val analyzer = VoiceGenderAnalyzer(minConsistentFrames = 3, sourceLabel = "live_mic")
    private var workerThread: Thread? = null

    fun currentHint(nowMs: Long = System.nanoTime() / 1_000_000L): AudioGenderHint {
        val h = latestHint.get()
        return if (h.isFresh(nowMs)) h else AudioGenderHint.NONE
    }

    @SuppressLint("MissingPermission")
    fun start() {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            return
        }
        if (!running.compareAndSet(false, true)) return
        analyzer.reset()
        latestHint.set(AudioGenderHint.NONE)

        workerThread = thread(name = "GhaddLiveAudioVad", isDaemon = true, priority = Thread.NORM_PRIORITY - 1) {
            var recorder: AudioRecord? = null
            try {
                val sampleRate = 16000
                val minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                )
                if (minBuf <= 0) return@thread
                val frameSamples = 720 // ~45ms streaming window
                val bufBytes = maxOf(minBuf, frameSamples * 4)
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufBytes
                )
                if (recorder.state != AudioRecord.STATE_INITIALIZED) return@thread
                recorder.startRecording()

                val pcm = ShortArray(frameSamples)
                while (running.get()) {
                    val read = recorder.read(pcm, 0, pcm.size)
                    if (read >= 256) {
                        val nowMs = System.nanoTime() / 1_000_000L
                        val hint = analyzer.analyzePcm16(
                            samples = pcm,
                            length = read,
                            sampleRateHz = sampleRate,
                            timestampMs = nowMs
                        )
                        latestHint.set(hint)
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "Live mic VAD stopped: ${t.message}")
            } finally {
                runCatching { recorder?.stop() }
                runCatching { recorder?.release() }
                running.set(false)
            }
        }
    }

    fun stop() {
        running.set(false)
        workerThread?.interrupt()
        workerThread = null
        latestHint.set(AudioGenderHint.NONE)
    }

    companion object {
        private const val TAG = "GhaddLiveAudioVad"
    }
}
