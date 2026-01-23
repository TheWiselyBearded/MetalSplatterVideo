#if os(iOS) || os(macOS)

import Metal
import MetalKit
import MetalSplatter
import os
import SampleBoxRenderer
import simd
import SwiftUI

class MetalKitSceneRenderer: NSObject, MTKViewDelegate {
    private static let log =
        Logger(subsystem: Bundle.main.bundleIdentifier!,
               category: "MetalKitSceneRenderer")

    let metalKitView: MTKView
    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    var model: ModelIdentifier?
    var modelRenderer: (any ModelRenderer)?

    let inFlightSemaphore = DispatchSemaphore(value: Constants.maxSimultaneousRenders)

    var lastRotationUpdateTimestamp: Date? = nil
    var rotation: Angle = .zero

    var drawableSize: CGSize = .zero
    
    // Sequence management - KEYFRAME CACHE (gsplay-style interpolation)
    // LRU cache of loaded keyframes for smooth interpolation between frames
    var sequenceManager: SplatSequenceManager?
    private var keyframeCache: [Int: SplatRenderer] = [:]  // frameIndex → loaded renderer
    private var keyframeLRU: [Int] = []  // LRU order: oldest first
    private let maxKeyframeCacheSize = 4  // gsplay uses 4-frame cache

    // Interpolation state (internal for protocol access)
    var currentKeyframeIndex: Int = 0   // Lower frame for interpolation
    var nextKeyframeIndex: Int = 0      // Upper frame for interpolation
    var interpolationFactor: Float = 0.0  // t ∈ [0, 1] between frames

    private var isNavigating = false

    // Render tracking for debugging
    private var renderCounter: UInt64 = 0

    // Frame readiness tracking
    private var frameReady = false

    // Frame loading synchronization - track which frames are currently being loaded
    private var framesBeingLoaded: Set<Int> = []
    private let loadingLock = NSLock()

    // GPU synchronization
    private let gpuSyncQueue = DispatchQueue(label: "com.metalsplatter.gpuSync", qos: .userInitiated)
    private var lastRenderCommandBuffer: MTLCommandBuffer?
    private let commandBufferLock = NSLock()

    init?(_ metalKitView: MTKView) {
        self.device = metalKitView.device!
        guard let queue = self.device.makeCommandQueue() else { return nil }
        self.commandQueue = queue
        self.metalKitView = metalKitView
        metalKitView.colorPixelFormat = MTLPixelFormat.bgra8Unorm_srgb
        metalKitView.depthStencilPixelFormat = MTLPixelFormat.depth32Float
        metalKitView.sampleCount = 1
        metalKitView.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    }
    
    deinit {
        stopSequence()
        Task { @MainActor in
            SequenceNavigationManager.shared.setMetalKitRenderer(nil)
        }
    }

    func load(_ model: ModelIdentifier?) async throws {
        guard model != self.model else { return }
        
        // Clean up previous sequence
        stopSequence()
        self.model = model

        modelRenderer = nil
        switch model {
        case .gaussianSplat(let url):
            let splat = try await SplatRenderer(device: device,
                                                colorFormat: metalKitView.colorPixelFormat,
                                                depthFormat: metalKitView.depthStencilPixelFormat,
                                                sampleCount: metalKitView.sampleCount,
                                                maxViewCount: 1,
                                                maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            try await splat.read(from: url)
            modelRenderer = splat
        case .gaussianSplatSequence(let directoryURL):
            let manager = try SplatSequenceManager(directoryURL: directoryURL)
            self.sequenceManager = manager

            // Load the first keyframe into cache
            try await loadKeyframeIntoCache(frameIndex: 0)

            // Set initial state
            currentKeyframeIndex = 0
            nextKeyframeIndex = 0
            interpolationFactor = 0.0
            frameReady = true
            modelRenderer = keyframeCache[0]

            // Register for keyboard navigation
            Task { @MainActor in
                SequenceNavigationManager.shared.setMetalKitRenderer(self)
            }
        case .compressedPlySequence(let directoryURL):
            // Force compressed format - skip detection
            let manager = try SplatSequenceManager(directoryURL: directoryURL, forceCompressedFormat: true)
            self.sequenceManager = manager

            // Load the first keyframe into cache
            try await loadKeyframeIntoCache(frameIndex: 0)

            // Set initial state
            currentKeyframeIndex = 0
            nextKeyframeIndex = 0
            interpolationFactor = 0.0
            frameReady = true
            modelRenderer = keyframeCache[0]

            // Register for keyboard navigation
            Task { @MainActor in
                SequenceNavigationManager.shared.setMetalKitRenderer(self)
            }
        case .sampleBox:
            modelRenderer = try! await SampleBoxRenderer(device: device,
                                                         colorFormat: metalKitView.colorPixelFormat,
                                                         depthFormat: metalKitView.depthStencilPixelFormat,
                                                         sampleCount: metalKitView.sampleCount,
                                                         maxViewCount: 1,
                                                         maxSimultaneousRenders: Constants.maxSimultaneousRenders)
        case .none:
            break
        }
    }
    
    private func stopSequence() {
        sequenceManager = nil
        keyframeCache.removeAll()
        keyframeLRU.removeAll()
        currentKeyframeIndex = 0
        nextKeyframeIndex = 0
        interpolationFactor = 0.0
        frameReady = false
    }

    /// Load a keyframe into the cache
    private func loadKeyframeIntoCache(frameIndex: Int) async throws {
        guard let manager = sequenceManager else { return }

        // Check if already cached
        if keyframeCache[frameIndex] != nil {
            // Update LRU: move to end (most recently used)
            keyframeLRU.removeAll { $0 == frameIndex }
            keyframeLRU.append(frameIndex)
            return
        }

        // Evict oldest if cache is full
        if keyframeCache.count >= maxKeyframeCacheSize {
            evictOldestKeyframe()
        }

        // Create new renderer for this keyframe
        let renderer = try SplatRenderer(device: device,
                                        colorFormat: metalKitView.colorPixelFormat,
                                        depthFormat: metalKitView.depthStencilPixelFormat,
                                        sampleCount: metalKitView.sampleCount,
                                        maxViewCount: 1,
                                        maxSimultaneousRenders: Constants.maxSimultaneousRenders)

        // Get the URL for this frame
        let allURLs = manager.allFileURLs
        guard frameIndex < allURLs.count else {
            Self.log.error("Frame index \(frameIndex) out of bounds (count: \(allURLs.count))")
            return
        }

        let url = allURLs[frameIndex]
        Self.log.info("📦 Loading keyframe \(frameIndex) into cache: \(url.lastPathComponent)")

        try await renderer.read(from: url)

        // Add to cache
        keyframeCache[frameIndex] = renderer
        keyframeLRU.append(frameIndex)

        Self.log.info("✅ Cached keyframe \(frameIndex) (\(renderer.splatCount) points) | Cache size: \(self.keyframeCache.count)/\(self.maxKeyframeCacheSize)")
    }

    /// Evict the oldest keyframe from the cache
    private func evictOldestKeyframe() {
        guard !keyframeLRU.isEmpty else { return }

        // Don't evict frames currently being rendered
        let protectedIndices = Set([currentKeyframeIndex, nextKeyframeIndex])

        // Find oldest unprotected frame
        for (i, frameIndex) in keyframeLRU.enumerated() {
            if !protectedIndices.contains(frameIndex) {
                keyframeLRU.remove(at: i)
                keyframeCache.removeValue(forKey: frameIndex)
                Self.log.info("🗑️ Evicted keyframe \(frameIndex) from cache")
                return
            }
        }

        // If all frames are protected, evict the oldest anyway
        let oldestIndex = keyframeLRU.removeFirst()
        keyframeCache.removeValue(forKey: oldestIndex)
        Self.log.warning("⚠️ Force-evicted protected keyframe \(oldestIndex)")
    }

    /// Light-weight GPU sync for interpolation state changes
    private func waitForGPUSync() async {
        await withCheckedContinuation { continuation in
            gpuSyncQueue.async {
                self.commandBufferLock.lock()
                let buffer = self.lastRenderCommandBuffer
                self.commandBufferLock.unlock()

                buffer?.waitUntilCompleted()
                continuation.resume()
            }
        }
    }


    func navigateSequenceFrame(forward: Bool) async {
        guard !isNavigating else {
            Self.log.warning("Navigation already in progress, skipping")
            return
        }

        guard let manager = sequenceManager else { return }

        isNavigating = true
        defer { isNavigating = false }

        let navigationStartTime = Date()
        let frameCount = manager.frameCount

        // Calculate target frame index
        let targetFrameIndex: Int
        if forward {
            targetFrameIndex = (currentKeyframeIndex + 1) % frameCount
        } else {
            targetFrameIndex = (currentKeyframeIndex - 1 + frameCount) % frameCount
        }

        Self.log.info("🔄 NAVIGATION: Frame \(currentKeyframeIndex + 1) → \(targetFrameIndex + 1)/\(frameCount)")

        do {
            // Load target keyframe if not cached
            if keyframeCache[targetFrameIndex] == nil {
                Self.log.info("⏳ Loading keyframe \(targetFrameIndex)...")
                try await loadKeyframeIntoCache(frameIndex: targetFrameIndex)
            }

            // Get current camera position from the active keyframe for sorting
            let currentRenderer = keyframeCache[currentKeyframeIndex]
            let cameraPosition = currentRenderer?.cameraWorldPosition ?? SIMD3<Float>(0, 0, -5)
            let cameraForward = currentRenderer?.cameraWorldForward ?? SIMD3<Float>(0, 0, 1)

            // Sort the target keyframe for current camera position BEFORE switching
            // This prevents flickering from unsorted splats on first render
            if let targetRenderer = keyframeCache[targetFrameIndex] {
                await targetRenderer.sortForCamera(position: cameraPosition, forward: cameraForward)
            }

            // Also prefetch the next frame for smooth playback
            let prefetchIndex = forward
                ? (targetFrameIndex + 1) % frameCount
                : (targetFrameIndex - 1 + frameCount) % frameCount
            if keyframeCache[prefetchIndex] == nil {
                // Load in background without blocking
                Task {
                    do {
                        try await self.loadKeyframeIntoCache(frameIndex: prefetchIndex)
                    } catch {
                        Self.log.warning("Prefetch failed for frame \(prefetchIndex): \(error.localizedDescription)")
                    }
                }
            }

            // Wait for GPU to finish with current buffers
            await waitForGPUSync()

            // Update interpolation state
            currentKeyframeIndex = targetFrameIndex
            nextKeyframeIndex = targetFrameIndex
            interpolationFactor = 0.0

            // Update sequence manager position
            manager.reset()
            for _ in 0..<targetFrameIndex {
                manager.advanceToNextFrame()
            }

            frameReady = true

            let totalNavTime = -navigationStartTime.timeIntervalSinceNow
            Self.log.info("✅ NAVIGATION COMPLETE: Frame \(targetFrameIndex + 1)/\(frameCount) | Time: \(String(format: "%.3f", totalNavTime))s | Cache: \(self.keyframeCache.count)/\(self.maxKeyframeCacheSize)")
        } catch {
            Self.log.error("❌ NAVIGATION FAILED: \(error.localizedDescription)")
        }
    }

    /// Set interpolation between two keyframes (NON-BLOCKING)
    /// Updates state based on which frames are cached:
    /// - Both cached: Full interpolation
    /// - Only lower cached: Show lower frame (no interpolation)
    /// - Neither cached: Keep current state, trigger prefetch
    func setInterpolation(lowerFrame: Int, upperFrame: Int, t: Float) async {
        guard sequenceManager != nil else { return }

        let lowerCached = keyframeCache[lowerFrame] != nil
        let upperCached = keyframeCache[upperFrame] != nil

        // Trigger prefetch for uncached frames (non-blocking background load)
        if !lowerCached || !upperCached {
            await prefetchFrames([lowerFrame, upperFrame])
        }

        // Get current camera position for sorting new frames
        let currentRenderer = keyframeCache[currentKeyframeIndex]
        let cameraPosition = currentRenderer?.cameraWorldPosition ?? SIMD3<Float>(0, 0, -5)
        let cameraForward = currentRenderer?.cameraWorldForward ?? SIMD3<Float>(0, 0, 1)

        // Update state based on what's available
        if lowerCached {
            // Sort the frame if we're switching to a different one
            if lowerFrame != currentKeyframeIndex, let targetRenderer = keyframeCache[lowerFrame] {
                await targetRenderer.sortForCamera(position: cameraPosition, forward: cameraForward)
            }
            currentKeyframeIndex = lowerFrame
            if upperCached {
                // Both frames ready - enable interpolation
                nextKeyframeIndex = upperFrame
                interpolationFactor = max(0, min(1, t))
            } else {
                // Only lower frame ready - show it without interpolation
                nextKeyframeIndex = lowerFrame
                interpolationFactor = 0.0
            }
        } else {
            // Neither requested frame is cached - find the best available cached frame
            // This ensures playback shows progress even when loading can't keep up
            var bestFrame: Int? = nil
            for cachedFrame in keyframeCache.keys {
                // Prefer highest cached frame <= lowerFrame (closest to target without going past)
                if cachedFrame <= lowerFrame {
                    if bestFrame == nil || cachedFrame > bestFrame! {
                        bestFrame = cachedFrame
                    }
                }
            }
            // If no frame <= lowerFrame is cached, use highest cached frame as fallback
            if bestFrame == nil {
                bestFrame = keyframeCache.keys.max()
            }

            if let best = bestFrame, best != currentKeyframeIndex {
                // Sort the frame before switching to it
                if let targetRenderer = keyframeCache[best] {
                    await targetRenderer.sortForCamera(position: cameraPosition, forward: cameraForward)
                }
                currentKeyframeIndex = best
                nextKeyframeIndex = best
                interpolationFactor = 0.0
            }
        }
    }

    /// Prefetch frames into cache in background (non-blocking)
    /// Prevents duplicate loading of the same frame
    func prefetchFrames(_ frameIndices: [Int]) async {
        guard sequenceManager != nil else { return }

        for frameIndex in frameIndices {
            // Check if already cached or currently being loaded
            loadingLock.lock()
            let alreadyCached = keyframeCache[frameIndex] != nil
            let alreadyLoading = framesBeingLoaded.contains(frameIndex)
            if !alreadyCached && !alreadyLoading {
                framesBeingLoaded.insert(frameIndex)
            }
            loadingLock.unlock()

            // Skip if cached or already loading
            if alreadyCached || alreadyLoading { continue }

            // Load in background without blocking
            Task.detached(priority: .userInitiated) { [weak self] in
                guard let self else { return }
                do {
                    try await self.loadKeyframeIntoCache(frameIndex: frameIndex)
                } catch {
                    // Silently ignore prefetch failures
                }
                // Remove from loading set when done
                self.loadingLock.lock()
                self.framesBeingLoaded.remove(frameIndex)
                self.loadingLock.unlock()
            }
        }
    }

    private var viewport: ModelRendererViewportDescriptor {
        let projectionMatrix = matrix_perspective_right_hand(fovyRadians: Float(Constants.fovy.radians),
                                                             aspectRatio: Float(drawableSize.width / drawableSize.height),
                                                             nearZ: 0.1,
                                                             farZ: 100.0)

        let rotationMatrix = matrix4x4_rotation(radians: Float(rotation.radians),
                                                axis: Constants.rotationAxis)
        
        // Use a closer position for compressed PLY sequences to center them better in front of the user
        let zOffset: Float
        if case .compressedPlySequence = model {
            zOffset = -3.0  // Closer position for compressed PLY sequences
        } else {
            zOffset = Constants.modelCenterZ
        }
        
        let translationMatrix = matrix4x4_translation(0.0, 0.0, zOffset)
        // Turn common 3D GS PLY files rightside-up. This isn't generally meaningful, it just
        // happens to be a useful default for the most common datasets at the moment.
        let commonUpCalibration = matrix4x4_rotation(radians: .pi, axis: SIMD3<Float>(0, 0, 1))

        let viewport = MTLViewport(originX: 0, originY: 0, width: drawableSize.width, height: drawableSize.height, znear: 0, zfar: 1)

        return ModelRendererViewportDescriptor(viewport: viewport,
                                               projectionMatrix: projectionMatrix,
                                               viewMatrix: translationMatrix * rotationMatrix * commonUpCalibration,
                                               screenSize: SIMD2(x: Int(drawableSize.width), y: Int(drawableSize.height)))
    }

    private func updateRotation() {
        let now = Date()
        defer {
            lastRotationUpdateTimestamp = now
        }

        guard let lastRotationUpdateTimestamp else { return }
        rotation += Constants.rotationPerSecond * now.timeIntervalSince(lastRotationUpdateTimestamp)
    }

    func draw(in view: MTKView) {
        renderCounter += 1
        let renderNumber = renderCounter
        
        guard let drawable = view.currentDrawable else { return }

        _ = inFlightSemaphore.wait(timeout: DispatchTime.distantFuture)

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            inFlightSemaphore.signal()
            return
        }

        let semaphore = inFlightSemaphore
        commandBuffer.addCompletedHandler { (_ commandBuffer)-> Swift.Void in
            semaphore.signal()
        }

        updateRotation()

        // KEYFRAME INTERPOLATION: Get the cached keyframes for rendering
        let renderer: SplatRenderer?
        let currentKeyframe = keyframeCache[currentKeyframeIndex]
        let nextKeyframe = keyframeCache[nextKeyframeIndex]

        if let current = currentKeyframe, current.splatCount > 0 {
            // Set up interpolation
            let shouldInterpolate = nextKeyframe != nil && nextKeyframeIndex != currentKeyframeIndex

            // Use the current keyframe renderer directly
            renderer = current
            current.useInterpolation = shouldInterpolate
            current.interpolationFactor = interpolationFactor

            if let next = nextKeyframe, shouldInterpolate {
                current.splatBufferNext = next.splatMTLBuffer
            } else {
                current.splatBufferNext = nil
            }

            // Logging removed for performance - was generating ~60 logs/second
        } else if let model = modelRenderer as? SplatRenderer, model.splatCount > 0 {
            // Fallback for non-sequence models
            renderer = model
        } else {
            // No valid renderer - skip
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }

        guard let renderer = renderer else {
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }

        do {
            try renderer.render(viewports: [viewport],
                                colorTexture: view.multisampleColorTexture ?? drawable.texture,
                                colorStoreAction: view.multisampleColorTexture == nil ? .store : .multisampleResolve,
                                depthTexture: view.depthStencilTexture,
                                rasterizationRateMap: nil,
                                renderTargetArrayLength: 0,
                                to: commandBuffer)
            // Logging removed for performance
        } catch {
            Self.log.error("Render failed: \(error.localizedDescription)")
        }

        commandBuffer.present(drawable)

        commandBuffer.commit()

        // Track this command buffer for efficient GPU sync
        commandBufferLock.lock()
        lastRenderCommandBuffer = commandBuffer
        commandBufferLock.unlock()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
    }
}

#endif // os(iOS) || os(macOS)
