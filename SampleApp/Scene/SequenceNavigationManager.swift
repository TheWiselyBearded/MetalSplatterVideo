import Foundation
import SwiftUI
import os

#if os(visionOS)
import CompositorServices
#endif

#if os(iOS) || os(macOS)
typealias MetalKitRendererType = MetalKitSceneRenderer
#endif

protocol SequenceNavigable {
    func navigateSequenceFrame(forward: Bool) async
    func setInterpolation(lowerFrame: Int, upperFrame: Int, t: Float) async
    func prefetchFrames(_ frameIndices: [Int]) async
    func hasEnoughBuffer(currentFrame: Int) async -> Bool  // For backpressure
    var sequenceFrameCount: Int { get }
    var currentFrame: Int { get }
}

#if os(visionOS)
extension VisionSceneRenderer: SequenceNavigable {
    var sequenceFrameCount: Int {
        sequenceManager?.frameCount ?? 0
    }
    var currentFrame: Int {
        currentKeyframeIndex
    }
}
#endif

#if os(iOS) || os(macOS)
extension MetalKitSceneRenderer: SequenceNavigable {
    var sequenceFrameCount: Int {
        sequenceManager?.frameCount ?? 0
    }
    var currentFrame: Int {
        currentKeyframeIndex
    }
}
#endif

@MainActor
class SequenceNavigationManager: ObservableObject {
    static let shared = SequenceNavigationManager()

    private static let log = Logger(subsystem: Bundle.main.bundleIdentifier!,
                                    category: "SequenceNavigationManager")

    @Published var isAutoPlaying = false
    @Published var shouldShowControls = false

    /// Playback speed: frames per second for smooth interpolation
    @Published var playbackFPS: Float = 30.0

    #if os(visionOS)
    private var visionRenderer: VisionSceneRenderer?
    private var autoPlayTask: Task<Void, Never>?
    #endif

    #if os(iOS) || os(macOS)
    private var metalKitRenderer: MetalKitSceneRenderer?
    private var autoPlayTask: Task<Void, Never>?
    #endif
    
    #if os(visionOS)
    func setVisionRenderer(_ renderer: VisionSceneRenderer?) {
        visionRenderer = renderer
        if renderer == nil {
            stopAutoPlay()
        }
    }
    #endif
    
    #if os(iOS) || os(macOS)
    func setMetalKitRenderer(_ renderer: MetalKitSceneRenderer?) {
        metalKitRenderer = renderer
    }
    #endif
    
    func navigateForward() {
        Task {
            #if os(visionOS)
            await visionRenderer?.navigateSequenceFrame(forward: true)
            #endif
            #if os(iOS) || os(macOS)
            await metalKitRenderer?.navigateSequenceFrame(forward: true)
            #endif
        }
    }
    
    func navigateBackward() {
        Task {
            #if os(visionOS)
            await visionRenderer?.navigateSequenceFrame(forward: false)
            #endif
            #if os(iOS) || os(macOS)
            await metalKitRenderer?.navigateSequenceFrame(forward: false)
            #endif
        }
    }
    
    func toggleAutoPlay() {
        isAutoPlaying.toggle()
        if isAutoPlaying {
            startAutoPlay()
        } else {
            stopAutoPlay()
        }
    }

    private func startAutoPlay() {
        stopAutoPlay()

        #if os(visionOS)
        guard let renderer = visionRenderer else { return }
        let frameCount = renderer.sequenceFrameCount
        guard frameCount > 1 else { return }

        autoPlayTask = Task {
            // Preload first few frames before starting playback
            Self.log.info("⏳ Preloading initial keyframes...")
            await renderer.prefetchFrames([0, 1, 2])
            try? await Task.sleep(nanoseconds: 50_000_000)  // 50ms to let prefetch start

            await runContinuousPlayback(renderer: renderer, frameCount: frameCount)
        }
        #endif

        #if os(iOS) || os(macOS)
        guard let renderer = metalKitRenderer else { return }
        let frameCount = renderer.sequenceFrameCount
        guard frameCount > 1 else { return }

        autoPlayTask = Task {
            // Preload first few frames before starting playback
            Self.log.info("⏳ Preloading initial keyframes...")
            await renderer.prefetchFrames([0, 1, 2])
            try? await Task.sleep(nanoseconds: 50_000_000)  // 50ms to let prefetch start

            await runContinuousPlayback(renderer: renderer, frameCount: frameCount)
        }
        #endif
    }

    /// Continuous time-based playback with smooth interpolation (gsplay-style)
    /// Uses BACKPRESSURE to prevent unbounded task spawning that caused 672% CPU spike.
    private func runContinuousPlayback(renderer: SequenceNavigable, frameCount: Int) async {
        Self.log.info("🎬 Starting continuous playback: \(frameCount) frames at \(self.playbackFPS) FPS")

        var playbackTime: Float = Float(renderer.currentFrame)  // Start at current frame
        var lastUpdateTime = Date()

        // Target update interval (~60Hz for smooth interpolation)
        let updateInterval: UInt64 = 16_000_000  // 16ms in nanoseconds

        while !Task.isCancelled && isAutoPlaying {
            let now = Date()
            let deltaTime = Float(now.timeIntervalSince(lastUpdateTime))
            lastUpdateTime = now

            // Advance playback time based on FPS setting
            playbackTime += deltaTime * playbackFPS

            // Wrap around for looping
            while playbackTime >= Float(frameCount) {
                playbackTime -= Float(frameCount)
            }

            // Calculate which two keyframes to interpolate between
            let lowerFrame = Int(playbackTime) % frameCount
            let upperFrame = (lowerFrame + 1) % frameCount
            let t = playbackTime - Float(lowerFrame)

            // Set interpolation state on the renderer (non-blocking)
            await renderer.setInterpolation(lowerFrame: lowerFrame, upperFrame: upperFrame, t: t)

            // BACKPRESSURE: Only request prefetch if buffer isn't full
            // This prevents the unbounded task spawning that caused 672% CPU spike
            let hasBuffer = await renderer.hasEnoughBuffer(currentFrame: lowerFrame)
            if !hasBuffer {
                let prefetch1 = (upperFrame + 1) % frameCount
                let prefetch2 = (prefetch1 + 1) % frameCount
                await renderer.prefetchFrames([prefetch1, prefetch2])
            }

            // Wait for next update cycle
            try? await Task.sleep(nanoseconds: updateInterval)
        }

        Self.log.info("⏹️ Stopped continuous playback")
    }

    private func stopAutoPlay() {
        autoPlayTask?.cancel()
        autoPlayTask = nil
    }
}

