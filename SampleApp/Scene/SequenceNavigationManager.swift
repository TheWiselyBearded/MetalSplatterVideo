import Foundation
import SwiftUI

#if os(visionOS)
import CompositorServices
#endif

#if os(iOS) || os(macOS)
typealias MetalKitRendererType = MetalKitSceneRenderer
#endif

protocol SequenceNavigable {
    func navigateSequenceFrame(forward: Bool) async
}

#if os(visionOS)
extension VisionSceneRenderer: SequenceNavigable {}
#endif

#if os(iOS) || os(macOS)
extension MetalKitSceneRenderer: SequenceNavigable {}
#endif

@MainActor
class SequenceNavigationManager: ObservableObject {
    static let shared = SequenceNavigationManager()
    
    @Published var isAutoPlaying = false
    @Published var shouldShowControls = false
    
    #if os(visionOS)
    private var visionRenderer: VisionSceneRenderer?
    private var autoPlayTask: Task<Void, Never>?
    #endif
    
    #if os(iOS) || os(macOS)
    private var metalKitRenderer: MetalKitSceneRenderer?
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
    
    #if os(visionOS)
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
        guard visionRenderer != nil else { return }

        autoPlayTask = Task {
            while !Task.isCancelled && isAutoPlaying {
                // Navigate to next frame
                #if os(visionOS)
                await visionRenderer?.navigateSequenceFrame(forward: true)
                #endif

                guard !Task.isCancelled && isAutoPlaying else { break }

                // Wait for frame to be ready before advancing again
                // This replaces fixed 150ms delay with adaptive timing
                await waitForFrameReady()
            }
        }
    }

    private func waitForFrameReady() async {
        // Phase 2 optimization: Callback-based notification with polling fallback
        // Uses callback when available, falls back to polling if race condition occurs

        #if os(visionOS)
        guard let renderer = visionRenderer else { return }

        // Check if already ready (fast path)
        if renderer.isFrameReady {
            try? await Task.sleep(for: .milliseconds(50))
            return
        }

        // Set up callback-based wait with timeout
        // We use a class to safely track if continuation was resumed
        final class ContinuationState: @unchecked Sendable {
            var resumed = false
            let lock = NSLock()

            func tryResume(_ continuation: CheckedContinuation<Void, Never>) -> Bool {
                lock.lock()
                defer { lock.unlock() }
                if !resumed {
                    resumed = true
                    continuation.resume()
                    return true
                }
                return false
            }
        }

        let state = ContinuationState()
        let startTime = Date()
        let timeout: TimeInterval = 2.0

        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            // Set callback
            renderer.onFrameReady = { [weak state] in
                _ = state?.tryResume(continuation)
            }

            // Start timeout/polling task
            Task {
                while Date().timeIntervalSince(startTime) < timeout {
                    // Check if callback already fired
                    if state.resumed { return }

                    // Also check isFrameReady in case callback was set after frame ready
                    if renderer.isFrameReady {
                        _ = state.tryResume(continuation)
                        return
                    }

                    // Reduced polling interval since callback should usually fire
                    try? await Task.sleep(for: .milliseconds(50))
                }

                // Timeout - resume anyway
                _ = state.tryResume(continuation)
            }
        }

        // Clear the callback
        renderer.onFrameReady = nil

        // Small delay for smooth playback
        try? await Task.sleep(for: .milliseconds(50))
        #endif
    }
    
    private func stopAutoPlay() {
        autoPlayTask?.cancel()
        autoPlayTask = nil
    }
    #endif
}

