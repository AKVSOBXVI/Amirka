package com.example.shared

class AdaptiveResolutionController(
    private val baseWidth: Int = 720,
    private val minWidth: Int = 360
) {
    private var currentWidth = baseWidth

    fun recommendWidth(lastInferenceMs: Long): Int {
        currentWidth = when {
            lastInferenceMs > 65L -> (currentWidth - 96).coerceAtLeast(minWidth)
            lastInferenceMs < 28L -> (currentWidth + 64).coerceAtMost(baseWidth)
            else -> currentWidth
        }
        return currentWidth
    }

    fun reset() {
        currentWidth = baseWidth
    }
}
