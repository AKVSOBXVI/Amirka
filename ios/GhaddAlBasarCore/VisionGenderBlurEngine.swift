import CoreGraphics
import CoreImage
import Foundation
#if canImport(Vision)
import Vision
#endif

public enum SceneChangeType: Sendable {
    case `static`
    case motion
    case sceneCut
}

/// Reference GPU-accelerated Apple Vision + CoreImage renderer matching Android's rounded-rectangle
/// heavy frosted blur style and smooth motion tracking for iPhone & iPad Photo/Video/Browser Studio.
public struct TrackedNormalizedRegion: Sendable {
    public let trackId: Int
    public var bounds: CGRect
    public var velocityX: CGFloat
    public var velocityY: CGFloat
    public var framesMissed: Int
    public var lastSeenTimestamp: TimeInterval

    public func predictedBounds(leadScale: CGFloat = 0.76, padRatio: CGFloat = 0.14) -> CGRect {
        let padW = bounds.width * padRatio
        let padH = bounds.height * padRatio
        let shiftX = velocityX * leadScale
        let shiftY = velocityY * leadScale
        let minX = max(0, min(bounds.minX, bounds.minX + shiftX) - padW)
        let minY = max(0, min(bounds.minY, bounds.minY + shiftY) - padH)
        let maxX = min(1, max(bounds.maxX, bounds.maxX + shiftX) + padW)
        let maxY = min(1, max(bounds.maxY, bounds.maxY + shiftY) + padH)
        return CGRect(x: minX, y: minY, width: max(0, maxX - minX), height: max(0, maxY - minY))
    }
}

/// Exact Swift counterpart of `SharedMotionTracker`.
public final class AppleMotionTracker {
    private let maxMissedFrames: Int
    private let holdGraceSeconds: TimeInterval
    private var nextTrackId = 1
    private var activeTracks: [TrackedNormalizedRegion] = []

    public init(maxMissedFrames: Int = 14, holdGraceSeconds: TimeInterval = 1.1) {
        self.maxMissedFrames = maxMissedFrames
        self.holdGraceSeconds = holdGraceSeconds
    }

    public func reset() {
        activeTracks.removeAll()
        nextTrackId = 1
    }

    public func currentTracks() -> [TrackedNormalizedRegion] {
        activeTracks
    }

    public func refreshHold(timestamp: TimeInterval) -> [TrackedNormalizedRegion] {
        for idx in activeTracks.indices {
            activeTracks[idx].framesMissed = 0
            activeTracks[idx].lastSeenTimestamp = timestamp
        }
        return activeTracks
    }

    public func evictTracksOverlapping(
        rejectedBounds: [CGRect],
        protectedBounds: [CGRect] = []
    ) {
        guard !rejectedBounds.isEmpty, !activeTracks.isEmpty else { return }
        activeTracks.removeAll { track in
            let protectedByActiveMatch = protectedBounds.contains { matched in
                matchScore(existing: track, candidate: matched) > 0.20 || track.bounds.intersects(matched)
            }
            if protectedByActiveMatch { return false }
            return rejectedBounds.contains { rej in
                let padW = max(rej.width * 0.45, 0.06)
                let padH = max(rej.height * 0.55, 0.08)
                let expanded = CGRect(
                    x: max(0, rej.minX - padW),
                    y: max(0, rej.minY - padH),
                    width: min(1, rej.maxX + padW) - max(0, rej.minX - padW),
                    height: min(1, rej.maxY + padH) - max(0, rej.minY - padH)
                )
                let centerDist = hypot(track.bounds.midX - rej.midX, track.bounds.midY - rej.midY)
                return track.bounds.intersects(expanded) ||
                    centerDist < max(0.18, max(track.bounds.width, rej.width) * 1.1)
            }
        }
    }

    public func update(detectedBounds: [CGRect], timestamp: TimeInterval) -> [TrackedNormalizedRegion] {
        var unmatched = detectedBounds
        var updated: [TrackedNormalizedRegion] = []

        for existing in activeTracks {
            var bestIdx = -1
            var bestScore: CGFloat = 0.10

            for (idx, candidate) in unmatched.enumerated() {
                let score = matchScore(existing: existing, candidate: candidate)
                if score > bestScore {
                    bestScore = score
                    bestIdx = idx
                }
            }

            if bestIdx >= 0 {
                let matched = unmatched.remove(at: bestIdx)
                let dx = matched.midX - existing.bounds.midX
                let dy = matched.midY - existing.bounds.midY
                let dw = abs(matched.width - existing.bounds.width)
                let dh = abs(matched.height - existing.bounds.height)
                let displacement = max(abs(dx), abs(dy)) + max(dw, dh) * 0.5
                let alpha: CGFloat = (existing.framesMissed > 0 || displacement >= 0.025) ? 1.0 : (displacement < 0.012 ? 0.44 : 0.92)

                let nextBounds = alpha >= 0.99 ? matched : CGRect(
                    x: existing.bounds.minX + (matched.minX - existing.bounds.minX) * alpha,
                    y: existing.bounds.minY + (matched.minY - existing.bounds.minY) * alpha,
                    width: existing.bounds.width + (matched.width - existing.bounds.width) * alpha,
                    height: existing.bounds.height + (matched.height - existing.bounds.height) * alpha
                )
                let vx = min(max(existing.velocityX * 0.30 + dx * 0.70, -0.24), 0.24)
                let vy = min(max(existing.velocityY * 0.30 + dy * 0.70, -0.20), 0.20)
                updated.append(
                    TrackedNormalizedRegion(
                        trackId: existing.trackId,
                        bounds: nextBounds,
                        velocityX: vx,
                        velocityY: vy,
                        framesMissed: 0,
                        lastSeenTimestamp: timestamp
                    )
                )
            } else {
                let elapsed = max(0, timestamp - existing.lastSeenTimestamp)
                if existing.framesMissed < maxMissedFrames || elapsed < holdGraceSeconds {
                    let dampedVx = existing.velocityX * 0.5
                    let dampedVy = existing.velocityY * 0.5
                    let heldLeft = min(max(existing.bounds.minX + dampedVx, 0), 1)
                    let heldTop = min(max(existing.bounds.minY + dampedVy, 0), 1)
                    let heldRight = min(max(existing.bounds.maxX + dampedVx, 0), 1)
                    let heldBottom = min(max(existing.bounds.maxY + dampedVy, 0), 1)
                    let coasted = (heldRight - heldLeft > 0.02 && heldBottom - heldTop > 0.02)
                        ? CGRect(x: heldLeft, y: heldTop, width: heldRight - heldLeft, height: heldBottom - heldTop)
                        : existing.bounds
                    updated.append(
                        TrackedNormalizedRegion(
                            trackId: existing.trackId,
                            bounds: coasted,
                            velocityX: dampedVx,
                            velocityY: dampedVy,
                            framesMissed: existing.framesMissed + 1,
                            lastSeenTimestamp: existing.lastSeenTimestamp
                        )
                    )
                }
            }
        }

        for rect in unmatched {
            updated.append(
                TrackedNormalizedRegion(
                    trackId: nextTrackId,
                    bounds: rect,
                    velocityX: 0,
                    velocityY: 0,
                    framesMissed: 0,
                    lastSeenTimestamp: timestamp
                )
            )
            nextTrackId += 1
        }

        activeTracks = updated
        return updated
    }

    private func matchScore(existing: TrackedNormalizedRegion, candidate b: CGRect) -> CGFloat {
        let a = existing.bounds
        let inter = a.intersection(b)
        let interArea = inter.isNull ? 0 : (inter.width * inter.height)
        let unionArea = (a.width * a.height) + (b.width * b.height) - interArea
        let iou = unionArea > 0 ? interArea / unionArea : 0

        let predCx = min(max(a.midX + existing.velocityX, 0), 1)
        let predCy = min(max(a.midY + existing.velocityY, 0), 1)
        let distPred = hypot(predCx - b.midX, predCy - b.midY)
        let distCurr = hypot(a.midX - b.midX, a.midY - b.midY)
        let dist = min(distPred, distCurr)
        let maxDist: CGFloat = existing.framesMissed <= 3 ? 0.40 : 0.32
        if iou <= 0 && dist > maxDist { return 0 }

        let proximity = min(max(1 - (dist / (maxDist + 0.08)), 0), 1)
        let areaA = max(1e-5, a.width * a.height)
        let areaB = max(1e-5, b.width * b.height)
        let sizeRatio = min(areaA, areaB) / max(areaA, areaB)
        return iou > 0 ? (iou * 0.48 + proximity * 0.44 + sizeRatio * 0.08) : (proximity * 0.44 + sizeRatio * 0.06)
    }
}

/// Exact Swift counterpart of `SharedSceneChangeDetector`.
public final class SceneChangeDetector {
    private let staticThreshold: Float
    private let sceneCutThreshold: Float
    private var previousSignature: [Int]?
    private var previousOutsideSignature: [Int]?

    public init(staticThreshold: Float = 3.5, sceneCutThreshold: Float = 26.0) {
        self.staticThreshold = staticThreshold
        self.sceneCutThreshold = sceneCutThreshold
    }

    public func reset() {
        previousSignature = nil
        previousOutsideSignature = nil
    }

    public func analyzeLuma8x8(_ luma64: [Int]) -> SceneChangeType {
        precondition(luma64.count == 64, "Expected 64 luma samples for 8x8 scene grid")
        let prev = previousSignature
        previousSignature = luma64
        guard let prev else { return .sceneCut }

        var totalDiff = 0
        var maxCellDiff = 0
        for i in 0..<64 {
            let diff = abs(luma64[i] - prev[i])
            totalDiff += diff
            if diff > maxCellDiff { maxCellDiff = diff }
        }
        let meanDiff = Float(totalDiff) / 64.0
        if meanDiff >= sceneCutThreshold { return .sceneCut }
        if meanDiff < staticThreshold && maxCellDiff < 8 { return .static }
        return .motion
    }

    public func analyzeLuma8x8OutsideRegions(
        _ luma64: [Int],
        maskedNormalizedRegions: [CGRect]
    ) -> SceneChangeType {
        precondition(luma64.count == 64, "Expected 64 luma samples for 8x8 scene grid")
        let prev = previousOutsideSignature
        previousOutsideSignature = luma64
        guard let prev else { return .motion }

        var totalDiff = 0
        var maxCellDiff = 0
        var activeCells = 0
        let cellPad: CGFloat = 0.04

        for row in 0..<8 {
            let cy = (CGFloat(row) + 0.5) / 8.0
            for col in 0..<8 {
                let cx = (CGFloat(col) + 0.5) / 8.0
                let isInsideBlur = maskedNormalizedRegions.contains { r in
                    cx >= (r.minX - cellPad) && cx <= (r.maxX + cellPad) &&
                        cy >= (r.minY - cellPad) && cy <= (r.maxY + cellPad)
                }
                if !isInsideBlur {
                    let idx = row * 8 + col
                    let diff = abs(luma64[idx] - prev[idx])
                    totalDiff += diff
                    if diff > maxCellDiff { maxCellDiff = diff }
                    activeCells += 1
                }
            }
        }

        if activeCells == 0 {
            for i in 0..<64 {
                let diff = abs(luma64[i] - prev[i])
                totalDiff += diff
                if diff > maxCellDiff { maxCellDiff = diff }
            }
            activeCells = 64
        }

        let meanDiff = Float(totalDiff) / Float(activeCells)
        if meanDiff >= sceneCutThreshold { return .sceneCut }
        if meanDiff < staticThreshold && maxCellDiff < 6 { return .static }
        return .motion
    }
}

public struct RoundedBlurMaskSpec: Sendable, Equatable {
    public let centerX: CGFloat
    public let centerY: CGFloat
    public let halfWidth: CGFloat
    public let halfHeight: CGFloat
    public let cornerRadius: CGFloat
    public let featherWidth: CGFloat
    public let angleDegrees: Float
}

/// Exact Swift counterpart of `SharedBlurGeometryPlanner`.
public enum BlurGeometryPlanner {
    public static func computeRoundedMaskSpec(
        bounds: CGRect,
        angleDegrees: Float = 0
    ) -> RoundedBlurMaskSpec {
        let safeHw = max(bounds.width * 0.485, 2.0)
        let safeHh = max(bounds.height * 0.485, 2.0)
        let minor = min(safeHw, safeHh)
        let cr = max(minor * 0.44, 2.0)
        let feather = max(min(minor * 0.20, cr * 0.82), 1.0)
        return RoundedBlurMaskSpec(
            centerX: bounds.midX,
            centerY: bounds.midY,
            halfWidth: safeHw,
            halfHeight: safeHh,
            cornerRadius: cr,
            featherWidth: feather,
            angleDegrees: angleDegrees
        )
    }

    public static func computeNormalizedEyeBand(
        face: DetectedFaceRegion,
        frameWidth: CGFloat,
        frameHeight: CGFloat
    ) -> (bounds: CGRect, angleDegrees: Float) {
        let w = max(frameWidth, 1.0)
        let h = max(frameHeight, 1.0)
        let yawScale = 1.0 + CGFloat(min(max(abs(face.headYawDegrees) / 90.0, 0), 0.28))

        if let left = face.leftEyeCenter, let right = face.rightEyeCenter {
            let dx = right.x - left.x
            let dy = right.y - left.y
            let dist = max(hypot(dx, dy), face.bounds.width * 0.34)
            let midX = (left.x + right.x) * 0.5
            let midY = (left.y + right.y) * 0.5
            let halfW = max(dist * 1.05, face.bounds.width * 0.46) * yawScale
            let halfH = max(dist * 0.38, max(face.eyeHeight * 1.45, face.bounds.height * 0.145))
            let angle: Float
            if abs(dx) > 4.0 {
                angle = min(max(Float(atan2(dy, dx) * 180.0 / .pi), -35.0), 35.0)
            } else {
                angle = min(max(face.headRollDegrees, -35.0), 35.0)
            }
            let minX = min(max((midX - halfW) / w, 0), 1)
            let minY = min(max((midY - halfH) / h, 0), 1)
            let maxX = min(max((midX + halfW) / w, 0), 1)
            let maxY = min(max((midY + halfH) / h, 0), 1)
            return (CGRect(x: minX, y: minY, width: max(0, maxX - minX), height: max(0, maxY - minY)), angle)
        } else if let visibleEye = face.leftEyeCenter ?? face.rightEyeCenter {
            let isLeft = face.leftEyeCenter != nil
            let halfW = face.bounds.width * 0.46 * yawScale
            let halfH = max(face.eyeHeight * 1.45, face.bounds.height * 0.145)
            let shift = isLeft ? face.bounds.width * 0.14 : -face.bounds.width * 0.14
            let midX = min(max(visibleEye.x + shift, face.bounds.minX), face.bounds.maxX)
            let minX = min(max((midX - halfW) / w, 0), 1)
            let minY = min(max((visibleEye.y - halfH) / h, 0), 1)
            let maxX = min(max((midX + halfW) / w, 0), 1)
            let maxY = min(max((visibleEye.y + halfH) / h, 0), 1)
            let angle = min(max(face.headRollDegrees, -35.0), 35.0)
            return (CGRect(x: minX, y: minY, width: max(0, maxX - minX), height: max(0, maxY - minY)), angle)
        } else {
            let b = face.bounds
            let eyeY = b.minY + b.height * 0.39
            let halfW = b.width * 0.46 * yawScale
            let halfH = b.height * 0.145
            let minX = min(max((b.midX - halfW) / w, 0), 1)
            let minY = min(max((eyeY - halfH) / h, 0), 1)
            let maxX = min(max((b.midX + halfW) / w, 0), 1)
            let maxY = min(max((eyeY + halfH) / h, 0), 1)
            let angle = min(max(face.headRollDegrees, -35.0), 35.0)
            return (CGRect(x: minX, y: minY, width: max(0, maxX - minX), height: max(0, maxY - minY)), angle)
        }
    }
}

public enum RoundedRectBlurRenderer {
    /// Renders Android-parity feathered rounded-rectangle heavy Gaussian blur over normalized target boxes.
    public static func render(
        source: CIImage,
        normalizedBoxes: [CGRect],
        style: BlurStyle,
        intensity: Float
    ) -> CIImage {
        guard !normalizedBoxes.isEmpty else { return source }
        let extent = source.extent
        let radius = Double(28.0 + ((min(max(intensity, 0.25), 1.0) - 0.25) / 0.75) * 92.0)

        let styled: CIImage
        switch style {
        case .gaussian:
            let blurred = source
                .clampedToExtent()
                .applyingGaussianBlur(sigma: radius * 0.45)
                .cropped(to: extent)
            let veil = CIImage(color: CIColor(red: 22/255.0, green: 30/255.0, blue: 34/255.0, alpha: 0.28))
                .cropped(to: extent)
            styled = veil.composited(over: blurred)
        case .pixelate:
            let scale = max(8.0, Double(intensity) * 34.0)
            styled = source
                .applyingFilter("CIPixellate", parameters: [kCIInputScaleKey: scale])
                .cropped(to: extent)
        case .frostedSolid:
            styled = CIImage(color: CIColor(red: 24/255.0, green: 32/255.0, blue: 36/255.0, alpha: 0.94))
                .cropped(to: extent)
        }

        guard let (maskCG, avgFeatherSigma) = buildFeatheredRoundedMask(size: extent.size, normalizedBoxes: normalizedBoxes) else {
            return source
        }
        let featheredMask = CIImage(cgImage: maskCG)
            .clampedToExtent()
            .applyingGaussianBlur(sigma: avgFeatherSigma)
            .cropped(to: extent)
        return styled.applyingFilter(
            "CIBlendWithMask",
            parameters: [
                kCIInputBackgroundImageKey: source,
                kCIInputMaskImageKey: featheredMask
            ]
        )
    }

    private static func buildFeatheredRoundedMask(
        size: CGSize,
        normalizedBoxes: [CGRect]
    ) -> (image: CGImage, featherSigma: Double)? {
        let w = Int(size.width.rounded())
        let h = Int(size.height.rounded())
        guard w > 0, h > 0, let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else {
            return nil
        }

        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        ctx.setFillColor(gray: 1.0, alpha: 1.0)

        var maxFeather: CGFloat = 2.0
        for norm in normalizedBoxes {
            let pixelRect = CGRect(
                x: norm.minX * CGFloat(w),
                y: (1.0 - norm.maxY) * CGFloat(h),
                width: norm.width * CGFloat(w),
                height: norm.height * CGFloat(h)
            )
            let spec = BlurGeometryPlanner.computeRoundedMaskSpec(bounds: pixelRect)
            maxFeather = max(maxFeather, spec.featherWidth)
            let drawRect = CGRect(
                x: spec.centerX - spec.halfWidth,
                y: spec.centerY - spec.halfHeight,
                width: spec.halfWidth * 2.0,
                height: spec.halfHeight * 2.0
            )
            let path = CGPath(
                roundedRect: drawRect,
                cornerWidth: spec.cornerRadius,
                cornerHeight: spec.cornerRadius,
                transform: nil
            )
            ctx.addPath(path)
            ctx.fillPath()
        }
        guard let cgImage = ctx.makeImage() else { return nil }
        return (cgImage, Double(max(2.0, maxFeather * 0.45)))
    }
}

/// High-precision frame coordinator for iPhone & iPad Photo/Video/Share-Extension/WKWebView pipelines.
/// Mirrors Android's strict filtering, animal/inanimate exclusion, scene-cut state reset, and zero-flicker tracking.
public final class AppleMediaFramePipeline {
    private let sceneDetector = SceneChangeDetector()
    private let genderStabilizer = TemporalGenderStabilizer()
    private let motionTracker = AppleMotionTracker()
    private var trackStatesById: [Int: GenderTrackState] = [:]
    private var lastActiveFilter: PersonFilter?

    public init() {}

    public func reset() {
        sceneDetector.reset()
        genderStabilizer.clear()
        motionTracker.reset()
        trackStatesById.removeAll()
    }

    public func processFrame(
        source: CIImage,
        luma8x8: [Int],
        rawHumanFaces: [DetectedFaceRegion],
        sceneLabels: [SubjectLabelScore],
        personFilter: PersonFilter,
        blurStyle: BlurStyle,
        blurIntensity: Float,
        timestamp: TimeInterval,
        streamMode: Bool = true
    ) -> CIImage {
        if let prevFilter = lastActiveFilter, prevFilter != personFilter {
            reset()
        }
        lastActiveFilter = personFilter

        if streamMode {
            let currentBoxes = motionTracker.currentTracks().map(\.bounds)
            let sceneChange = currentBoxes.isEmpty
                ? sceneDetector.analyzeLuma8x8(luma8x8)
                : sceneDetector.analyzeLuma8x8OutsideRegions(luma8x8, maskedNormalizedRegions: currentBoxes)
            if sceneChange == .sceneCut {
                genderStabilizer.clear()
                motionTracker.reset()
                trackStatesById.removeAll()
            }
        } else {
            reset()
        }

        if AnimalAndInanimateExclusionFilter.isNonHumanOrInanimate(labels: sceneLabels) {
            return source
        }

        let nowMs = Int64(timestamp * 1000.0)
        var stabilizedCandidates: [DetectedFaceRegion] = []
        for (idx, raw) in rawHumanFaces.enumerated() {
            var candidate = raw
            if streamMode, let tid = raw.trackingId {
                let nextState = GenderHysteresis.resolveGenderWithHysteresis(
                    prevState: trackStatesById[tid],
                    femaleConfidence: raw.femaleConfidence,
                    hasModelScore: raw.hasModelScore,
                    viewsConsistent: raw.viewsConsistent,
                    nowMs: nowMs,
                    headYawDegrees: raw.headYawDegrees
                )
                trackStatesById[tid] = nextState
                candidate.gender = nextState.latchedGender
                candidate.femaleConfidence = nextState.emaFemaleConf
            }
            let stabilized = streamMode ? genderStabilizer.stabilize(candidate, indexFallback: idx) : candidate
            stabilizedCandidates.append(stabilized)
        }

        let filtered = StrictPersonFilterEngine.filterRegions(stabilizedCandidates, personFilter: personFilter)
        let targetBoxes: [CGRect]
        if streamMode {
            let tracked = motionTracker.update(detectedBounds: filtered.accepted.map(\.bounds), timestamp: timestamp)
            motionTracker.evictTracksOverlapping(
                rejectedBounds: filtered.rejectedBounds,
                protectedBounds: filtered.accepted.map(\.bounds)
            )
            let active = motionTracker.currentTracks()
            targetBoxes = (active.isEmpty ? tracked : active).map { $0.predictedBounds() }
        } else {
            targetBoxes = filtered.accepted.map(\.bounds)
        }

        return RoundedRectBlurRenderer.render(
            source: source,
            normalizedBoxes: targetBoxes,
            style: blurStyle,
            intensity: blurIntensity
        )
    }
}
