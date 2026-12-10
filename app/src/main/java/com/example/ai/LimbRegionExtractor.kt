package com.example.ai

import com.example.domain.model.DetectedGender
import com.example.domain.model.LimbBlurRegion
import com.example.domain.model.LimbCategory
import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseLandmark
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class LimbPoint(
    val x: Float,
    val y: Float,
    val likelihood: Float
)

data class ExtractedPoseSnapshot(
    val leftShoulder: LimbPoint? = null,
    val rightShoulder: LimbPoint? = null,
    val leftElbow: LimbPoint? = null,
    val rightElbow: LimbPoint? = null,
    val leftWrist: LimbPoint? = null,
    val rightWrist: LimbPoint? = null,
    val leftPinky: LimbPoint? = null,
    val rightPinky: LimbPoint? = null,
    val leftIndex: LimbPoint? = null,
    val rightIndex: LimbPoint? = null,
    val leftThumb: LimbPoint? = null,
    val rightThumb: LimbPoint? = null,
    val leftHip: LimbPoint? = null,
    val rightHip: LimbPoint? = null,
    val leftKnee: LimbPoint? = null,
    val rightKnee: LimbPoint? = null,
    val leftAnkle: LimbPoint? = null,
    val rightAnkle: LimbPoint? = null,
    val leftHeel: LimbPoint? = null,
    val rightHeel: LimbPoint? = null,
    val leftFootIndex: LimbPoint? = null,
    val rightFootIndex: LimbPoint? = null
)

/**
 * Pure geometry & confidence-gated extractor that converts pose skeleton landmarks into tight,
 * angled limb blur capsules (hands/arms and legs/feet) strictly bound to the matched person's gender.
 */
object LimbRegionExtractor {

    const val DEFAULT_MIN_LANDMARK_LIKELIHOOD = 0.52f

    fun fromMlKitPose(
        pose: Pose,
        offsetX: Float = 0f,
        offsetY: Float = 0f,
        scaleX: Float = 1f,
        scaleY: Float = 1f
    ): ExtractedPoseSnapshot {
        fun landmark(type: Int): LimbPoint? {
            val lm = pose.getPoseLandmark(type) ?: return null
            return LimbPoint(
                x = offsetX + lm.position.x * scaleX,
                y = offsetY + lm.position.y * scaleY,
                likelihood = lm.inFrameLikelihood
            )
        }
        return ExtractedPoseSnapshot(
            leftShoulder = landmark(PoseLandmark.LEFT_SHOULDER),
            rightShoulder = landmark(PoseLandmark.RIGHT_SHOULDER),
            leftElbow = landmark(PoseLandmark.LEFT_ELBOW),
            rightElbow = landmark(PoseLandmark.RIGHT_ELBOW),
            leftWrist = landmark(PoseLandmark.LEFT_WRIST),
            rightWrist = landmark(PoseLandmark.RIGHT_WRIST),
            leftPinky = landmark(PoseLandmark.LEFT_PINKY),
            rightPinky = landmark(PoseLandmark.RIGHT_PINKY),
            leftIndex = landmark(PoseLandmark.LEFT_INDEX),
            rightIndex = landmark(PoseLandmark.RIGHT_INDEX),
            leftThumb = landmark(PoseLandmark.LEFT_THUMB),
            rightThumb = landmark(PoseLandmark.RIGHT_THUMB),
            leftHip = landmark(PoseLandmark.LEFT_HIP),
            rightHip = landmark(PoseLandmark.RIGHT_HIP),
            leftKnee = landmark(PoseLandmark.LEFT_KNEE),
            rightKnee = landmark(PoseLandmark.RIGHT_KNEE),
            leftAnkle = landmark(PoseLandmark.LEFT_ANKLE),
            rightAnkle = landmark(PoseLandmark.RIGHT_ANKLE),
            leftHeel = landmark(PoseLandmark.LEFT_HEEL),
            rightHeel = landmark(PoseLandmark.RIGHT_HEEL),
            leftFootIndex = landmark(PoseLandmark.LEFT_FOOT_INDEX),
            rightFootIndex = landmark(PoseLandmark.RIGHT_FOOT_INDEX)
        )
    }

    fun extractLimbRegions(
        pose: ExtractedPoseSnapshot,
        frameWidth: Float,
        frameHeight: Float,
        referenceScalePx: Float,
        gender: DetectedGender,
        femaleConfidence: Float,
        confirmedHuman: Boolean = (gender != DetectedGender.UNKNOWN),
        includeHandsArms: Boolean,
        includeLegsFeet: Boolean,
        minLikelihood: Float = DEFAULT_MIN_LANDMARK_LIKELIHOOD
    ): List<LimbBlurRegion> {
        if (!includeHandsArms && !includeLegsFeet) return emptyList()
        if (frameWidth <= 4f || frameHeight <= 4f) return emptyList()

        val maxDim = max(frameWidth, frameHeight)
        val minDim = min(frameWidth, frameHeight)

        fun LimbPoint?.valid(): LimbPoint? {
            if (this == null) return null
            if (likelihood < minLikelihood) return null
            if (!x.isFinite() || !y.isFinite()) return null
            if (x < -frameWidth * 0.08f || x > frameWidth * 1.08f) return null
            if (y < -frameHeight * 0.08f || y > frameHeight * 1.08f) return null
            return this
        }

        val ls = pose.leftShoulder.valid()
        val rs = pose.rightShoulder.valid()
        val shoulderSpan = if (ls != null && rs != null) {
            hypot((rs.x - ls.x).toDouble(), (rs.y - ls.y).toDouble()).toFloat()
        } else {
            0f
        }
        val baseUnit = maxOf(
            referenceScalePx.coerceAtLeast(16f),
            shoulderSpan * 0.48f,
            minDim * 0.045f
        )

        val regions = mutableListOf<LimbBlurRegion>()

        fun addSegment(
            a: LimbPoint?,
            b: LimbPoint?,
            category: LimbCategory,
            startTrimRatio: Float = 0f,
            endPadRatio: Float = 0.08f,
            thicknessFactor: Float = 0.24f,
            minHalfThick: Float = baseUnit * 0.18f,
            maxHalfThick: Float = baseUnit * 0.42f
        ) {
            val p1 = a.valid() ?: return
            val p2 = b.valid() ?: return
            val dx = p2.x - p1.x
            val dy = p2.y - p1.y
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            if (dist < 6f || dist > maxDim * 0.80f) return

            val sx = p1.x + dx * startTrimRatio
            val sy = p1.y + dy * startTrimRatio
            val ex = p2.x + dx * endPadRatio
            val ey = p2.y + dy * endPadRatio

            val segDx = ex - sx
            val segDy = ey - sy
            val segLen = hypot(segDx.toDouble(), segDy.toDouble()).toFloat()
            if (segLen < 6f) return

            val halfThick = (dist * thicknessFactor).coerceIn(minHalfThick, maxHalfThick)
            val halfLen = max(segLen * 0.5f + halfThick * 0.35f, halfThick * 1.05f)
            val cx = ((sx + ex) * 0.5f).coerceIn(0f, frameWidth)
            val cy = ((sy + ey) * 0.5f).coerceIn(0f, frameHeight)
            val angleDeg = Math.toDegrees(atan2(segDy.toDouble(), segDx.toDouble())).toFloat()

            regions.add(
                LimbBlurRegion(
                    centerX = cx,
                    centerY = cy,
                    halfLength = halfLen,
                    halfThickness = halfThick,
                    angleDeg = angleDeg,
                    category = category,
                    gender = gender,
                    femaleConfidence = femaleConfidence,
                    confirmedHuman = confirmedHuman
                )
            )
        }

        fun addHandCluster(
            elbow: LimbPoint?,
            wrist: LimbPoint?,
            pinky: LimbPoint?,
            index: LimbPoint?,
            thumb: LimbPoint?
        ) {
            val wPt = wrist.valid() ?: return
            val ePt = elbow.valid()
            val fingerPts = listOfNotNull(pinky.valid(), index.valid(), thumb.valid())
            if (fingerPts.isNotEmpty()) {
                val avgTipX = fingerPts.map { it.x }.average().toFloat()
                val avgTipY = fingerPts.map { it.y }.average().toFloat()
                val tipPt = LimbPoint(avgTipX, avgTipY, 1f)
                val distToTip = hypot((tipPt.x - wPt.x).toDouble(), (tipPt.y - wPt.y).toDouble()).toFloat()
                if (distToTip >= 4f && distToTip < maxDim * 0.35f) {
                    val spread = fingerPts.maxOf { pt ->
                        hypot((pt.x - avgTipX).toDouble(), (pt.y - avgTipY).toDouble()).toFloat()
                    }
                    val halfThick = max(spread * 1.15f, baseUnit * 0.24f)
                        .coerceIn(baseUnit * 0.20f, baseUnit * 0.44f)
                    val cx = ((wPt.x + tipPt.x) * 0.5f).coerceIn(0f, frameWidth)
                    val cy = ((wPt.y + tipPt.y) * 0.5f).coerceIn(0f, frameHeight)
                    val halfLen = max(distToTip * 0.72f, halfThick * 1.15f)
                    val angleDeg = Math.toDegrees(atan2((tipPt.y - wPt.y).toDouble(), (tipPt.x - wPt.x).toDouble())).toFloat()
                    regions.add(
                        LimbBlurRegion(
                            centerX = cx,
                            centerY = cy,
                            halfLength = halfLen,
                            halfThickness = halfThick,
                            angleDeg = angleDeg,
                            category = LimbCategory.HAND_ARM,
                            gender = gender,
                            femaleConfidence = femaleConfidence,
                            confirmedHuman = confirmedHuman
                        )
                    )
                    return
                }
            }
            // Fallback palm capsule when fingers aren't individually confident
            val handRadius = (baseUnit * 0.26f).coerceIn(8f, maxDim * 0.08f)
            val (hx, hy, angle) = if (ePt != null) {
                val dx = wPt.x - ePt.x
                val dy = wPt.y - ePt.y
                val forearmLen = hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(1f)
                val shift = min(forearmLen * 0.18f, handRadius * 0.8f)
                Triple(
                    (wPt.x + (dx / forearmLen) * shift).coerceIn(0f, frameWidth),
                    (wPt.y + (dy / forearmLen) * shift).coerceIn(0f, frameHeight),
                    Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                )
            } else {
                Triple(wPt.x.coerceIn(0f, frameWidth), wPt.y.coerceIn(0f, frameHeight), 0f)
            }
            regions.add(
                LimbBlurRegion(
                    centerX = hx,
                    centerY = hy,
                    halfLength = handRadius * 1.20f,
                    halfThickness = handRadius * 0.90f,
                    angleDeg = angle,
                    category = LimbCategory.HAND_ARM,
                    gender = gender,
                    femaleConfidence = femaleConfidence,
                    confirmedHuman = confirmedHuman
                )
            )
        }

        fun addFootCluster(
            knee: LimbPoint?,
            ankle: LimbPoint?,
            heel: LimbPoint?,
            footIndex: LimbPoint?
        ) {
            val aPt = ankle.valid()
            val hPt = heel.valid()
            val fPt = footIndex.valid()
            when {
                hPt != null && fPt != null -> addSegment(
                    a = hPt,
                    b = fPt,
                    category = LimbCategory.LEG_FOOT,
                    startTrimRatio = -0.10f,
                    endPadRatio = 0.14f,
                    thicknessFactor = 0.34f,
                    minHalfThick = baseUnit * 0.20f,
                    maxHalfThick = baseUnit * 0.46f
                )
                aPt != null && fPt != null -> addSegment(
                    a = aPt,
                    b = fPt,
                    category = LimbCategory.LEG_FOOT,
                    startTrimRatio = -0.08f,
                    endPadRatio = 0.16f,
                    thicknessFactor = 0.36f,
                    minHalfThick = baseUnit * 0.20f,
                    maxHalfThick = baseUnit * 0.46f
                )
                aPt != null && knee.valid() != null -> {
                    val kPt = knee.valid()!!
                    val dx = aPt.x - kPt.x
                    val dy = aPt.y - kPt.y
                    val shinLen = hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(1f)
                    val radius = (baseUnit * 0.26f).coerceIn(8f, maxDim * 0.08f)
                    regions.add(
                        LimbBlurRegion(
                            centerX = (aPt.x + (dx / shinLen) * min(shinLen * 0.10f, radius)).coerceIn(0f, frameWidth),
                            centerY = (aPt.y + (dy / shinLen) * min(shinLen * 0.10f, radius)).coerceIn(0f, frameHeight),
                            halfLength = radius * 1.15f,
                            halfThickness = radius * 0.85f,
                            angleDeg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat(),
                            category = LimbCategory.LEG_FOOT,
                            gender = gender,
                            femaleConfidence = femaleConfidence,
                            confirmedHuman = confirmedHuman
                        )
                    )
                }
            }
        }

        if (includeHandsArms) {
            // Left arm & hand (trim slightly past shoulder joint so torso/neck stay clean)
            addSegment(
                a = pose.leftShoulder,
                b = pose.leftElbow,
                category = LimbCategory.HAND_ARM,
                startTrimRatio = 0.14f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.22f,
                minHalfThick = baseUnit * 0.20f,
                maxHalfThick = baseUnit * 0.38f
            )
            addSegment(
                a = pose.leftElbow,
                b = pose.leftWrist,
                category = LimbCategory.HAND_ARM,
                startTrimRatio = -0.04f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.20f,
                minHalfThick = baseUnit * 0.18f,
                maxHalfThick = baseUnit * 0.34f
            )
            addHandCluster(
                elbow = pose.leftElbow,
                wrist = pose.leftWrist,
                pinky = pose.leftPinky,
                index = pose.leftIndex,
                thumb = pose.leftThumb
            )

            // Right arm & hand
            addSegment(
                a = pose.rightShoulder,
                b = pose.rightElbow,
                category = LimbCategory.HAND_ARM,
                startTrimRatio = 0.14f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.22f,
                minHalfThick = baseUnit * 0.20f,
                maxHalfThick = baseUnit * 0.38f
            )
            addSegment(
                a = pose.rightElbow,
                b = pose.rightWrist,
                category = LimbCategory.HAND_ARM,
                startTrimRatio = -0.04f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.20f,
                minHalfThick = baseUnit * 0.18f,
                maxHalfThick = baseUnit * 0.34f
            )
            addHandCluster(
                elbow = pose.rightElbow,
                wrist = pose.rightWrist,
                pinky = pose.rightPinky,
                index = pose.rightIndex,
                thumb = pose.rightThumb
            )
        }

        if (includeLegsFeet) {
            // Left thigh, shin & foot
            addSegment(
                a = pose.leftHip,
                b = pose.leftKnee,
                category = LimbCategory.LEG_FOOT,
                startTrimRatio = 0.08f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.23f,
                minHalfThick = baseUnit * 0.26f,
                maxHalfThick = baseUnit * 0.50f
            )
            addSegment(
                a = pose.leftKnee,
                b = pose.leftAnkle,
                category = LimbCategory.LEG_FOOT,
                startTrimRatio = -0.04f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.19f,
                minHalfThick = baseUnit * 0.22f,
                maxHalfThick = baseUnit * 0.42f
            )
            addFootCluster(
                knee = pose.leftKnee,
                ankle = pose.leftAnkle,
                heel = pose.leftHeel,
                footIndex = pose.leftFootIndex
            )

            // Right thigh, shin & foot
            addSegment(
                a = pose.rightHip,
                b = pose.rightKnee,
                category = LimbCategory.LEG_FOOT,
                startTrimRatio = 0.08f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.23f,
                minHalfThick = baseUnit * 0.26f,
                maxHalfThick = baseUnit * 0.50f
            )
            addSegment(
                a = pose.rightKnee,
                b = pose.rightAnkle,
                category = LimbCategory.LEG_FOOT,
                startTrimRatio = -0.04f,
                endPadRatio = 0.06f,
                thicknessFactor = 0.19f,
                minHalfThick = baseUnit * 0.22f,
                maxHalfThick = baseUnit * 0.42f
            )
            addFootCluster(
                knee = pose.rightKnee,
                ankle = pose.rightAnkle,
                heel = pose.rightHeel,
                footIndex = pose.rightFootIndex
            )
        }

        return regions
    }
}
